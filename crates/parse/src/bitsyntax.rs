// r[impl lina.bitsyntax.syntax]
// r[impl lina.bitsyntax.match]
//! Bit-syntax construction and pattern matching (`<<seg, ...>>`).
//!
//! Parses BEAM/Gleam-style bit and byte segments into typed descriptors and
//! desugars them directly into ordinary Lina AST calling `std::bytes` helpers.
//! No new `ExprKind` or `PatKind` variants are introduced, so every compiler
//! backend handles bit-syntax uniformly without new opcodes.
//!
//! Supported segment options (separated by `-` after `:`):
//! - fixed width literal: `x:8`, `x:16`, `x:32`, `x:64` (or any `1..=64` for `int`)
//! - `size(n)`: fixed literal or dynamic expression/binding width
//! - `unit(u)`: multiplier in bits (`1..=256`; default `1` for int/float, `8` for bytes)
//! - `big` / `little` / `native`: byte/bit endianness (default `big`)
//! - `unsigned` / `signed`: integer signedness (default `unsigned`)
//! - `int` / `float` / `utf8` / `bytes` / `binary`: segment kind (default `int`)
//!
//! A trailing `rest:bytes` or `rest:binary` (or `rest:utf8`) segment without a
//! fixed size binds the remaining zero-copy `Bytes` sub-slice (or UTF-8 tail).

use crate::{
    Access, Argument, Block, Call, Equality, EqualityOp, Evaluation, EvaluationOp, Expr, ExprKind,
    Ident, Let, Literal, Logical, LogicalOp, MatchCase, NodeId, Parser, Stmt, StmtKind,
    components::{Pat, PatKind},
    errors::Misdirection,
    lex::{TokKind, TyKw},
};
use shared::Location;

/// Byte and bit ordering for multi-byte numeric bit-syntax segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Endian {
    #[default]
    Big,
    Little,
    Native,
}

impl Endian {
    /// Whether this ordering is big-endian on the current target.
    pub const fn is_big(self) -> bool {
        match self {
            Self::Big => true,
            Self::Little => false,
            Self::Native => cfg!(target_endian = "big"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Big => "big",
            Self::Little => "little",
            Self::Native => "native",
        }
    }
}

/// Interpretation of a bit-syntax segment payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SegmentType {
    #[default]
    Int,
    Float,
    Utf8,
    Bytes,
}

impl SegmentType {
    pub const fn default_unit(self) -> u16 {
        match self {
            Self::Bytes | Self::Utf8 => 8,
            Self::Int | Self::Float => 1,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
            Self::Utf8 => "utf8",
            Self::Bytes => "bytes",
        }
    }
}

/// Signedness flag for integer bit-syntax segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Signedness {
    #[default]
    Unsigned,
    Signed,
}

impl Signedness {
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::Signed)
    }
}

/// Size specification of a single bit-syntax segment (in `unit` multiples).
#[derive(Debug, Clone, PartialEq)]
pub enum SegmentSize {
    /// No explicit size: 8 bits for `int`, 64 for `float`, full length for literals,
    /// or trailing rest for `bytes`/`utf8` in match position.
    Default,
    /// Constant size literal (`x:16` or `x:size(16)`).
    Fixed(u64),
    /// Dynamic runtime expression/variable (`x:size(n)`).
    Dynamic(Expr),
    /// Unsized trailing remainder (`rest:bytes`, `rest:binary`, or `rest:utf8`).
    Rest,
}

/// Value or pattern inside one bit-syntax segment.
#[derive(Debug, Clone, PartialEq)]
pub enum BitValue {
    Expr(Expr),
    Ident(Ident),
    Wildcard(Location),
    LiteralInt(i64),
    LiteralStr(String),
}

/// One parsed segment inside `<< ... >>`.
#[derive(Debug, Clone, PartialEq)]
pub struct BitSegment {
    pub value: BitValue,
    pub seg_type: SegmentType,
    pub endian: Endian,
    pub signedness: Signedness,
    pub size: SegmentSize,
    pub unit: u16,
    pub location: Location,
}

impl BitSegment {
    /// Effective constant bit width if statically known (`None` for dynamic or rest).
    pub fn static_bit_width(&self) -> Option<u64> {
        match (&self.seg_type, &self.size) {
            (SegmentType::Int, SegmentSize::Default) => Some(8),
            (SegmentType::Float, SegmentSize::Default) => Some(64),
            (SegmentType::Utf8, SegmentSize::Default) => match &self.value {
                BitValue::LiteralStr(s) => (s.len() as u64).checked_mul(8),
                _ => None,
            },
            (SegmentType::Bytes, SegmentSize::Default | SegmentSize::Rest) => None,
            (_, SegmentSize::Fixed(n)) => n.checked_mul(u64::from(self.unit)),
            (_, SegmentSize::Dynamic(_)) | (_, SegmentSize::Rest) => None,
        }
    }

    /// True when this segment consumes the rest of the input buffer.
    pub fn is_rest(&self) -> bool {
        matches!(self.size, SegmentSize::Rest)
    }

    /// Effective constant unit count when matching/constructing `bytes` or `utf8`.
    pub fn static_byte_len(&self) -> Option<u64> {
        self.static_bit_width()
            .and_then(|bits| if bits % 8 == 0 { Some(bits / 8) } else { None })
    }
}

/// Whether a `<< ... >>` form appeared in expression or pattern position.
#[derive(Debug, Clone, PartialEq)]
pub enum BitSyntaxForm {
    Construct(Vec<BitSegment>),
    Match(Vec<BitSegment>),
}

/// Structured validation error for invalid bit-syntax segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitSyntaxError {
    pub message: String,
    pub label: String,
    pub location: Location,
}

/// Validate bit widths, units, endian/signedness combinations, and rest placement.
pub fn validate_bit_segments(segments: &[BitSegment], is_match: bool) -> Vec<BitSyntaxError> {
    let mut errors = Vec::new();
    let last_idx = segments.len().saturating_sub(1);
    for (idx, seg) in segments.iter().enumerate() {
        if seg.unit == 0 || seg.unit > 256 {
            errors.push(BitSyntaxError {
                message: format!("invalid bit-syntax unit({})", seg.unit),
                label: "unit must be in 1..=256".into(),
                location: seg.location,
            });
            continue;
        }
        if is_match && seg.is_rest() && idx != last_idx {
            errors.push(BitSyntaxError {
                message: "trailing rest segment must be last in `<< ... >>`".into(),
                label: "move this unsized segment to the end or give it `size(n)`".into(),
                location: seg.location,
            });
        }
        if seg.is_rest()
            && !is_match
            && matches!(seg.seg_type, SegmentType::Int | SegmentType::Float)
        {
            errors.push(BitSyntaxError {
                message: format!(
                    "unsized `{}` segment is not valid here",
                    seg.seg_type.as_str()
                ),
                label: "give numeric segments a fixed or dynamic bit width".into(),
                location: seg.location,
            });
        }
        if let Some(bits) = seg.static_bit_width() {
            match seg.seg_type {
                SegmentType::Int if bits == 0 || bits > 64 => {
                    errors.push(BitSyntaxError {
                        message: format!("invalid integer bit width {bits}"),
                        label: "integer segments must be between 1 and 64 bits".into(),
                        location: seg.location,
                    });
                }
                SegmentType::Float if bits != 32 && bits != 64 => {
                    errors.push(BitSyntaxError {
                        message: format!("invalid float bit width {bits}"),
                        label: "float segments must be 32 or 64 bits".into(),
                        location: seg.location,
                    });
                }
                SegmentType::Bytes | SegmentType::Utf8 if bits % 8 != 0 => {
                    errors.push(BitSyntaxError {
                        message: format!(
                            "`{}` segment width {bits} bits is not byte-aligned",
                            seg.seg_type.as_str()
                        ),
                        label: "use a multiple of 8 bits (default unit is 8 for bytes/utf8)".into(),
                        location: seg.location,
                    });
                }
                _ => {}
            }
        }
    }
    errors
}

// r[impl lina.int.range]
fn parse_hex_i64(text: &str) -> Option<i64> {
    let raw = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if raw.contains('_') {
        u64::from_str_radix(&raw.replace('_', ""), 16)
            .ok()
            .map(|v| v as i64)
    } else {
        u64::from_str_radix(raw, 16).ok().map(|v| v as i64)
    }
}

fn synth_expr(kind: ExprKind, loc: Location) -> Expr {
    Expr::new(kind, loc)
}

fn synth_ident(name: &str, loc: Location) -> Expr {
    synth_expr(ExprKind::Ident(Ident::new(name, loc)), loc)
}

fn synth_int(v: i64, loc: Location) -> Expr {
    synth_expr(ExprKind::Literal(Literal::Int(v)), loc)
}

fn synth_bool(v: bool, loc: Location) -> Expr {
    let lit = if v { Literal::True } else { Literal::False };
    synth_expr(ExprKind::Literal(lit), loc)
}

fn synth_str(s: &str, loc: Location) -> Expr {
    synth_expr(ExprKind::Literal(Literal::String(s.to_string())), loc)
}

fn synth_bytes_fn(name: &str, args: Vec<Expr>, loc: Location) -> Expr {
    let std_id = synth_ident("std", loc);
    let std_bytes = synth_expr(
        ExprKind::Access(Access::DoubleColon {
            left: std_id,
            right: Ident::new("bytes", loc),
        }),
        loc,
    );
    let callee = synth_expr(
        ExprKind::Access(Access::DoubleColon {
            left: std_bytes,
            right: Ident::new(name, loc),
        }),
        loc,
    );
    let arguments = args
        .into_iter()
        .map(|value| Argument { name: None, value })
        .collect();
    synth_expr(ExprKind::Call(Call::new(callee, arguments)), loc)
}

fn synth_let(name: &str, right: Expr, loc: Location) -> Stmt {
    let pat = Pat::new(PatKind::Ident(Ident::new(name, loc)), loc);
    Stmt::new(
        StmtKind::Let(Let {
            left: pat,
            annotation: None,
            right,
            else_branch: None,
        }),
        NodeId::new(),
        loc,
    )
}

fn synth_and(lhs: Expr, rhs: Expr, loc: Location) -> Expr {
    synth_expr(
        ExprKind::Logical(Logical::new(lhs, LogicalOp::And, rhs)),
        loc,
    )
}

fn synth_add(lhs: Expr, rhs: Expr, loc: Location) -> Expr {
    synth_expr(
        ExprKind::Evaluation(Evaluation::new(lhs, EvaluationOp::Plus, rhs)),
        loc,
    )
}

fn synth_mul(lhs: Expr, rhs: Expr, loc: Location) -> Expr {
    synth_expr(
        ExprKind::Evaluation(Evaluation::new(lhs, EvaluationOp::Multiply, rhs)),
        loc,
    )
}

fn synth_cmp(lhs: Expr, op: EqualityOp, rhs: Expr, loc: Location) -> Expr {
    synth_expr(ExprKind::Equality(Equality::new(lhs, op, rhs)), loc)
}

fn segment_bit_width_expr(seg: &BitSegment, loc: Location) -> Option<Expr> {
    match &seg.size {
        SegmentSize::Rest => None,
        SegmentSize::Dynamic(expr) => {
            if seg.unit == 1 {
                Some(expr.clone())
            } else {
                Some(synth_mul(
                    expr.clone(),
                    synth_int(i64::from(seg.unit), loc),
                    loc,
                ))
            }
        }
        SegmentSize::Fixed(_) | SegmentSize::Default => {
            seg.static_bit_width().map(|b| synth_int(b as i64, loc))
        }
    }
}

fn segment_byte_len_expr(seg: &BitSegment, loc: Location) -> Option<Expr> {
    match &seg.size {
        SegmentSize::Rest => None,
        SegmentSize::Dynamic(expr) => {
            if seg.unit == 8 {
                Some(expr.clone())
            } else if seg.unit % 8 == 0 {
                Some(synth_mul(
                    expr.clone(),
                    synth_int(i64::from(seg.unit / 8), loc),
                    loc,
                ))
            } else {
                Some(synth_expr(
                    ExprKind::Evaluation(Evaluation::new(
                        synth_mul(expr.clone(), synth_int(i64::from(seg.unit), loc), loc),
                        EvaluationOp::Div,
                        synth_int(8, loc),
                    )),
                    loc,
                ))
            }
        }
        SegmentSize::Fixed(_) | SegmentSize::Default => {
            seg.static_byte_len().map(|b| synth_int(b as i64, loc))
        }
    }
}

fn segment_value_expr(seg: &BitSegment) -> Expr {
    match &seg.value {
        BitValue::Expr(e) => e.clone(),
        BitValue::Ident(id) => synth_expr(ExprKind::Ident(id.clone()), id.location),
        BitValue::Wildcard(loc) => synth_int(0, *loc),
        BitValue::LiteralInt(n) => synth_int(*n, seg.location),
        BitValue::LiteralStr(s) => synth_str(s, seg.location),
    }
}

/// Desugar a construction `<<seg, ...>>` into `std::bytes` calls.
///
/// Byte-aligned segments pack into one `std::bytes::bit_build([...])` call;
/// sub-byte segments thread the exact bit cursor via `bit_append_int` /
/// `bit_append_bytes` without mutable fixtures.
pub fn desugar_construct(segments: &[BitSegment], loc: Location) -> Expr {
    if segments.is_empty() {
        return synth_bytes_fn("zeros", vec![synth_int(0, loc)], loc);
    }

    let mut all_byte_aligned = true;
    let mut bit_cursor: u64 = 0;
    for seg in segments {
        match seg.seg_type {
            SegmentType::Utf8 | SegmentType::Bytes => {
                if bit_cursor % 8 != 0 {
                    all_byte_aligned = false;
                }
                if let Some(b) = seg.static_bit_width() {
                    if b % 8 != 0 {
                        all_byte_aligned = false;
                    }
                    bit_cursor = bit_cursor.saturating_add(b);
                } else if matches!(seg.size, SegmentSize::Dynamic(_)) && seg.unit != 8 {
                    all_byte_aligned = false;
                }
            }
            SegmentType::Int | SegmentType::Float => {
                if let Some(b) = seg.static_bit_width() {
                    if b % 8 != 0 || bit_cursor % 8 != 0 {
                        all_byte_aligned = false;
                    }
                    bit_cursor = bit_cursor.saturating_add(b);
                } else {
                    all_byte_aligned = false;
                }
            }
        }
    }

    if all_byte_aligned {
        let mut parts = Vec::with_capacity(segments.len());
        for seg in segments {
            let sl = seg.location;
            let val = segment_value_expr(seg);
            let packed = match seg.seg_type {
                SegmentType::Int => {
                    let width = seg.static_bit_width().unwrap_or(8) as i64;
                    synth_bytes_fn(
                        "bit_pack_int",
                        vec![
                            val,
                            synth_int(width, sl),
                            synth_bool(seg.endian.is_big(), sl),
                            synth_bool(seg.signedness.is_signed(), sl),
                        ],
                        sl,
                    )
                }
                SegmentType::Float => {
                    let width = seg.static_bit_width().unwrap_or(64) as i64;
                    synth_bytes_fn(
                        "bit_pack_float",
                        vec![
                            val,
                            synth_int(width, sl),
                            synth_bool(seg.endian.is_big(), sl),
                        ],
                        sl,
                    )
                }
                SegmentType::Utf8 => synth_bytes_fn("bit_pack_utf8", vec![val], sl),
                SegmentType::Bytes => {
                    let expected =
                        segment_byte_len_expr(seg, sl).unwrap_or_else(|| synth_int(-1, sl));
                    synth_bytes_fn("bit_pack_bytes", vec![val, expected], sl)
                }
            };
            parts.push(packed);
        }
        return synth_bytes_fn(
            "bit_build",
            vec![synth_expr(ExprKind::Literal(Literal::Array(parts)), loc)],
            loc,
        );
    }

    // Sub-byte / dynamic-width construction path.
    let mut acc_name = format!("__bit_acc_{}", loc.span().start());
    let mut off_name = format!("__bit_pos_{}", loc.span().start());
    let mut stmts = vec![
        synth_let(
            &acc_name,
            synth_bytes_fn("zeros", vec![synth_int(0, loc)], loc),
            loc,
        ),
        synth_let(&off_name, synth_int(0, loc), loc),
    ];
    for (idx, seg) in segments.iter().enumerate() {
        let sl = seg.location;
        let acc = synth_ident(&acc_name, sl);
        let pos = synth_ident(&off_name, sl);
        let val = segment_value_expr(seg);
        let next_acc_name = format!("__bit_acc_{}_{idx}", loc.span().start());
        let next_off_name = format!("__bit_pos_{}_{idx}", loc.span().start());
        let (next_acc, delta_bits) = match seg.seg_type {
            SegmentType::Int => {
                let width = segment_bit_width_expr(seg, sl).unwrap_or_else(|| synth_int(8, sl));
                let call = synth_bytes_fn(
                    "bit_append_int",
                    vec![
                        acc,
                        pos.clone(),
                        val,
                        width.clone(),
                        synth_bool(seg.endian.is_big(), sl),
                    ],
                    sl,
                );
                (call, width)
            }
            SegmentType::Float => {
                let width = seg.static_bit_width().unwrap_or(64) as i64;
                let packed = synth_bytes_fn(
                    "bit_pack_float",
                    vec![
                        val,
                        synth_int(width, sl),
                        synth_bool(seg.endian.is_big(), sl),
                    ],
                    sl,
                );
                (
                    synth_bytes_fn("bit_append_bytes", vec![acc, pos.clone(), packed], sl),
                    synth_int(width, sl),
                )
            }
            SegmentType::Utf8 => {
                let packed = synth_bytes_fn("bit_pack_utf8", vec![val], sl);
                let chunk_name = format!("__bit_utf8_{}_{idx}", loc.span().start());
                stmts.push(synth_let(&chunk_name, packed, sl));
                let chunk_ref = synth_ident(&chunk_name, sl);
                let byte_len = synth_bytes_fn("len", vec![chunk_ref.clone()], sl);
                let call =
                    synth_bytes_fn("bit_append_bytes", vec![acc, pos.clone(), chunk_ref], sl);
                (call, synth_mul(byte_len, synth_int(8, sl), sl))
            }
            SegmentType::Bytes => {
                let expected = segment_byte_len_expr(seg, sl).unwrap_or_else(|| synth_int(-1, sl));
                let packed = synth_bytes_fn("bit_pack_bytes", vec![val, expected], sl);
                let chunk_name = format!("__bit_raw_{}_{idx}", loc.span().start());
                stmts.push(synth_let(&chunk_name, packed, sl));
                let chunk_ref = synth_ident(&chunk_name, sl);
                let byte_len = synth_bytes_fn("len", vec![chunk_ref.clone()], sl);
                let call =
                    synth_bytes_fn("bit_append_bytes", vec![acc, pos.clone(), chunk_ref], sl);
                (call, synth_mul(byte_len, synth_int(8, sl), sl))
            }
        };
        if idx + 1 == segments.len() {
            return synth_expr(
                ExprKind::Block(Block {
                    body: stmts,
                    yielded_expr: Some(next_acc),
                }),
                loc,
            );
        }
        stmts.push(synth_let(&next_acc_name, next_acc, sl));
        stmts.push(synth_let(
            &next_off_name,
            synth_add(pos, delta_bits, sl),
            sl,
        ));
        acc_name = next_acc_name;
        off_name = next_off_name;
    }
    synth_bytes_fn("zeros", vec![synth_int(0, loc)], loc)
}

/// Build the lowered guard + body for one `<<...>> [if g] => body` match arm.
pub fn desugar_match_arm(
    scrutinee_name: &str,
    segments: &[BitSegment],
    user_guard: Option<Expr>,
    body: Expr,
    loc: Location,
) -> MatchCase {
    let pat = Pat::new(PatKind::Ident(Ident::new(scrutinee_name, loc)), loc);
    let mut guard_checks: Vec<Expr> = Vec::new();
    let mut guard_lets: Vec<Stmt> = Vec::new();
    let mut body_lets: Vec<Stmt> = Vec::new();

    let mut off_expr = synth_int(0, loc);
    let mut static_off: Option<u64> = Some(0);
    let seed = loc.span().start();

    for (idx, seg) in segments.iter().enumerate() {
        let sl = seg.location;
        let buf = synth_ident(scrutinee_name, sl);
        let cur_off = match static_off {
            Some(bits) => synth_int(bits as i64, sl),
            None => off_expr.clone(),
        };

        let mut advance_by: Option<Expr> = None;
        let mut advance_static: Option<u64> = None;

        match seg.seg_type {
            SegmentType::Int => {
                let width_expr =
                    segment_bit_width_expr(seg, sl).unwrap_or_else(|| synth_int(8, sl));
                if matches!(seg.size, SegmentSize::Dynamic(_)) {
                    let w_name = format!("__bit_w_{seed}_{idx}");
                    guard_lets.push(synth_let(&w_name, width_expr.clone(), sl));
                    body_lets.push(synth_let(&w_name, width_expr, sl));
                    let w_ref = synth_ident(&w_name, sl);
                    guard_checks.push(synth_and(
                        synth_cmp(
                            w_ref.clone(),
                            EqualityOp::GreaterOrEqual,
                            synth_int(1, sl),
                            sl,
                        ),
                        synth_cmp(
                            w_ref.clone(),
                            EqualityOp::LessOrEqual,
                            synth_int(64, sl),
                            sl,
                        ),
                        sl,
                    ));
                    guard_checks.push(synth_bytes_fn(
                        "bit_has_bits",
                        vec![buf.clone(), cur_off.clone(), w_ref.clone()],
                        sl,
                    ));
                    if let BitValue::LiteralInt(expected) = seg.value {
                        guard_checks.push(synth_bytes_fn(
                            "bit_eq_int",
                            vec![
                                buf.clone(),
                                cur_off.clone(),
                                w_ref.clone(),
                                synth_bool(seg.endian.is_big(), sl),
                                synth_bool(seg.signedness.is_signed(), sl),
                                synth_int(expected, sl),
                            ],
                            sl,
                        ));
                    } else if let BitValue::Ident(ident) = &seg.value {
                        let read_call = synth_bytes_fn(
                            "bit_extract_int",
                            vec![
                                buf,
                                cur_off.clone(),
                                w_ref.clone(),
                                synth_bool(seg.endian.is_big(), sl),
                                synth_bool(seg.signedness.is_signed(), sl),
                            ],
                            sl,
                        );
                        body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                        guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                    }
                    advance_by = Some(w_ref);
                    advance_static = None;
                } else {
                    let bits = seg.static_bit_width().unwrap_or(8);
                    guard_checks.push(synth_bytes_fn(
                        "bit_has_bits",
                        vec![buf.clone(), cur_off.clone(), synth_int(bits as i64, sl)],
                        sl,
                    ));
                    if let BitValue::LiteralInt(expected) = seg.value {
                        guard_checks.push(synth_bytes_fn(
                            "bit_eq_int",
                            vec![
                                buf,
                                cur_off.clone(),
                                synth_int(bits as i64, sl),
                                synth_bool(seg.endian.is_big(), sl),
                                synth_bool(seg.signedness.is_signed(), sl),
                                synth_int(expected, sl),
                            ],
                            sl,
                        ));
                    } else if let BitValue::Ident(ident) = &seg.value {
                        let read_call = synth_bytes_fn(
                            "bit_extract_int",
                            vec![
                                buf,
                                cur_off.clone(),
                                synth_int(bits as i64, sl),
                                synth_bool(seg.endian.is_big(), sl),
                                synth_bool(seg.signedness.is_signed(), sl),
                            ],
                            sl,
                        );
                        body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                        guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                    }
                    advance_by = Some(synth_int(bits as i64, sl));
                    advance_static = Some(bits);
                }
            }
            SegmentType::Float => {
                let bits = seg.static_bit_width().unwrap_or(64);
                guard_checks.push(synth_bytes_fn(
                    "bit_has_bits",
                    vec![buf.clone(), cur_off.clone(), synth_int(bits as i64, sl)],
                    sl,
                ));
                if let BitValue::Ident(ident) = &seg.value {
                    let read_call = synth_bytes_fn(
                        "bit_extract_float",
                        vec![
                            buf,
                            cur_off.clone(),
                            synth_int(bits as i64, sl),
                            synth_bool(seg.endian.is_big(), sl),
                        ],
                        sl,
                    );
                    body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                    guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                }
                advance_by = Some(synth_int(bits as i64, sl));
                advance_static = Some(bits);
            }
            SegmentType::Utf8 => match &seg.value {
                BitValue::LiteralStr(s) => {
                    guard_checks.push(synth_bytes_fn(
                        "bit_eq_utf8",
                        vec![buf, cur_off.clone(), synth_str(s, sl)],
                        sl,
                    ));
                    let bits = (s.len() as u64).saturating_mul(8);
                    advance_by = Some(synth_int(bits as i64, sl));
                    advance_static = Some(bits);
                }
                BitValue::Ident(ident) => {
                    if let Some(byte_len_expr) = segment_byte_len_expr(seg, sl) {
                        let len_name = format!("__bit_n_{seed}_{idx}");
                        guard_lets.push(synth_let(&len_name, byte_len_expr.clone(), sl));
                        body_lets.push(synth_let(&len_name, byte_len_expr, sl));
                        let len_ref = synth_ident(&len_name, sl);
                        guard_checks.push(synth_cmp(
                            len_ref.clone(),
                            EqualityOp::GreaterOrEqual,
                            synth_int(0, sl),
                            sl,
                        ));
                        guard_checks.push(synth_bytes_fn(
                            "bit_is_utf8",
                            vec![buf.clone(), cur_off.clone(), len_ref.clone()],
                            sl,
                        ));
                        let read_call = synth_bytes_fn(
                            "bit_extract_utf8",
                            vec![buf, cur_off.clone(), len_ref.clone()],
                            sl,
                        );
                        body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                        guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                        advance_by = Some(synth_mul(len_ref, synth_int(8, sl), sl));
                        advance_static = seg.static_bit_width();
                    } else {
                        guard_checks.push(synth_bytes_fn(
                            "bit_is_utf8_rest",
                            vec![buf.clone(), cur_off.clone()],
                            sl,
                        ));
                        let read_call =
                            synth_bytes_fn("bit_extract_utf8_rest", vec![buf, cur_off.clone()], sl);
                        body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                        guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                    }
                }
                _ => {
                    if let Some(byte_len_expr) = segment_byte_len_expr(seg, sl) {
                        let len_name = format!("__bit_n_{seed}_{idx}");
                        guard_lets.push(synth_let(&len_name, byte_len_expr.clone(), sl));
                        body_lets.push(synth_let(&len_name, byte_len_expr, sl));
                        let len_ref = synth_ident(&len_name, sl);
                        guard_checks.push(synth_bytes_fn(
                            "bit_is_utf8",
                            vec![buf, cur_off.clone(), len_ref.clone()],
                            sl,
                        ));
                        advance_by = Some(synth_mul(len_ref, synth_int(8, sl), sl));
                        advance_static = seg.static_bit_width();
                    } else {
                        guard_checks.push(synth_bytes_fn(
                            "bit_is_utf8_rest",
                            vec![buf, cur_off.clone()],
                            sl,
                        ));
                    }
                }
            },
            SegmentType::Bytes => {
                if let Some(byte_len_expr) = segment_byte_len_expr(seg, sl) {
                    let len_name = format!("__bit_n_{seed}_{idx}");
                    guard_lets.push(synth_let(&len_name, byte_len_expr.clone(), sl));
                    body_lets.push(synth_let(&len_name, byte_len_expr, sl));
                    let len_ref = synth_ident(&len_name, sl);
                    guard_checks.push(synth_cmp(
                        len_ref.clone(),
                        EqualityOp::GreaterOrEqual,
                        synth_int(0, sl),
                        sl,
                    ));
                    guard_checks.push(synth_bytes_fn(
                        "bit_has_bits",
                        vec![
                            buf.clone(),
                            cur_off.clone(),
                            synth_mul(len_ref.clone(), synth_int(8, sl), sl),
                        ],
                        sl,
                    ));
                    if let BitValue::Ident(ident) = &seg.value {
                        let read_call = synth_bytes_fn(
                            "bit_extract_bytes",
                            vec![buf, cur_off.clone(), len_ref.clone()],
                            sl,
                        );
                        body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                        guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                    }
                    advance_by = Some(synth_mul(len_ref, synth_int(8, sl), sl));
                    advance_static = seg.static_bit_width();
                } else if let BitValue::Ident(ident) = &seg.value {
                    let read_call =
                        synth_bytes_fn("bit_extract_rest", vec![buf, cur_off.clone()], sl);
                    body_lets.push(synth_let(&ident.lexeme, read_call.clone(), ident.location));
                    guard_lets.push(synth_let(&ident.lexeme, read_call, ident.location));
                }
            }
        }

        if let Some(delta) = advance_by {
            match (static_off, advance_static) {
                (Some(base), Some(step)) => {
                    static_off = base.checked_add(step);
                    off_expr = synth_int(static_off.unwrap_or(0) as i64, sl);
                }
                _ => {
                    let next_name = format!("__bit_off_{seed}_{idx}");
                    let next_expr = synth_add(cur_off, delta, sl);
                    guard_lets.push(synth_let(&next_name, next_expr.clone(), sl));
                    body_lets.push(synth_let(&next_name, next_expr, sl));
                    off_expr = synth_ident(&next_name, sl);
                    static_off = None;
                }
            }
        }
    }

    if let Some(ug) = user_guard {
        guard_checks.push(ug);
    }

    let guard_expr = guard_checks
        .into_iter()
        .reduce(|a, b| synth_and(a, b, loc))
        .unwrap_or_else(|| synth_bool(true, loc));

    let guard = if guard_lets.is_empty() {
        Some(guard_expr)
    } else {
        Some(synth_expr(
            ExprKind::Block(Block {
                body: guard_lets,
                yielded_expr: Some(guard_expr),
            }),
            loc,
        ))
    };

    let wrapped_body = if body_lets.is_empty() {
        body
    } else {
        synth_expr(
            ExprKind::Block(Block {
                body: body_lets,
                yielded_expr: Some(body),
            }),
            loc,
        )
    };

    MatchCase::new(pat, guard, wrapped_body)
}

impl<'s> Parser<'s> {
    /// Parse a `<<seg, ...>>` bit-syntax construction expression and desugar it.
    pub(crate) fn bit_construct_expr(&mut self) -> Expr {
        let start = self.next_start();
        let segments = self.parse_bit_segments(false);
        let loc = self.location(start);
        for err in validate_bit_segments(&segments, false) {
            self.error(Misdirection {
                src: self.src(),
                at: err.location.into(),
                msg: err.message,
                label: err.label,
            });
        }
        desugar_construct(&segments, loc)
    }

    /// Parse a `<<seg, ...>> [if guard] => body` match arm and desugar it.
    pub(crate) fn bit_match_arm(&mut self, start: usize) -> MatchCase {
        let segments = self.parse_bit_segments(true);
        let loc = self.location(start);
        for err in validate_bit_segments(&segments, true) {
            self.error(Misdirection {
                src: self.src(),
                at: err.location.into(),
                msg: err.message,
                label: err.label,
            });
        }
        let user_guard = self.eat(TokKind::If).then(|| self.expr());
        let mut guards = std::mem::take(&mut self.range_guards);
        guards.extend(user_guard);
        let combined_user_guard = guards.into_iter().reduce(|a, b| synth_and(a, b, loc));
        self.expect(TokKind::FatArrow);
        let body_is_block = self.at(TokKind::LeftBrace);
        let body = self.expr();
        if !self.eat(TokKind::Comma) && !body_is_block && !self.at(TokKind::RightBrace) {
            self.expect(TokKind::Comma);
        }
        let scrutinee_name = format!("__bits_{start}");
        desugar_match_arm(&scrutinee_name, &segments, combined_user_guard, body, loc)
    }

    fn parse_bit_segments(&mut self, is_match: bool) -> Vec<BitSegment> {
        self.expect(TokKind::DoubleLeftCaret);
        let mut segments = Vec::new();
        while !self.at(TokKind::DoubleRightCaret) && !self.at(TokKind::Eof) {
            let before = self.next;
            let seg = self.parse_one_bit_segment(is_match);
            segments.push(seg);
            if !self.eat(TokKind::Comma) {
                break;
            }
            if self.next == before && !self.at(TokKind::Eof) {
                self.advance();
            }
        }
        self.expect(TokKind::DoubleRightCaret);
        segments
    }

    fn parse_one_bit_segment(&mut self, is_match: bool) -> BitSegment {
        let seg_start = self.next_start();
        let value = self.parse_bit_value(is_match);
        let mut seg_type = match value {
            BitValue::LiteralStr(_) => SegmentType::Utf8,
            _ => SegmentType::Int,
        };
        let mut endian = Endian::Big;
        let mut signedness = Signedness::Unsigned;
        let mut size = SegmentSize::Default;
        let mut explicit_unit: Option<u16> = None;

        if self.eat(TokKind::Colon) {
            loop {
                let opt_start = self.next_start();
                match self.peek() {
                    TokKind::Int(n) if n >= 0 => {
                        self.advance();
                        size = SegmentSize::Fixed(n as u64);
                    }
                    TokKind::Int(n) => {
                        self.advance();
                        self.error(Misdirection {
                            src: self.src(),
                            at: self.location(opt_start).into(),
                            msg: format!("invalid negative bit-syntax width {n}"),
                            label: "width must be a positive integer".into(),
                        });
                        size = SegmentSize::Fixed(0);
                    }
                    TokKind::TyKw(TyKw::Int) => {
                        self.advance();
                        seg_type = SegmentType::Int;
                    }
                    TokKind::TyKw(TyKw::Float) => {
                        self.advance();
                        seg_type = SegmentType::Float;
                    }
                    TokKind::Ident(raw) => {
                        self.advance();
                        let parts: Vec<&str> = raw.split("-").collect();
                        let mut bad = false;
                        for (pi, part) in parts.iter().enumerate() {
                            let is_last = pi + 1 == parts.len();
                            match *part {
                                "int" => seg_type = SegmentType::Int,
                                "float" => seg_type = SegmentType::Float,
                                "utf8" => seg_type = SegmentType::Utf8,
                                "bytes" | "binary" => seg_type = SegmentType::Bytes,
                                "big" => endian = Endian::Big,
                                "little" => endian = Endian::Little,
                                "native" => endian = Endian::Native,
                                "unsigned" => signedness = Signedness::Unsigned,
                                "signed" => signedness = Signedness::Signed,
                                "size" if is_last => {
                                    if self.expect(TokKind::LeftParenthesis) {
                                        match self.peek() {
                                            TokKind::Int(n)
                                                if n >= 0
                                                    && self.nth(1) == TokKind::RightParenthesis =>
                                            {
                                                self.advance();
                                                size = SegmentSize::Fixed(n as u64);
                                            }
                                            _ => {
                                                let expr = self.expr();
                                                size = SegmentSize::Dynamic(expr);
                                            }
                                        }
                                        self.expect(TokKind::RightParenthesis);
                                    }
                                }
                                "unit" if is_last => {
                                    if self.expect(TokKind::LeftParenthesis) {
                                        if let TokKind::Int(u) = self.peek() {
                                            self.advance();
                                            explicit_unit =
                                                Some(u.clamp(0, u16::MAX as i64) as u16);
                                        } else {
                                            self.error(Misdirection {
                                                src: self.src(),
                                                at: self.location(opt_start).into(),
                                                msg: "expected integer literal inside `unit(...)`"
                                                    .into(),
                                                label:
                                                    "supply a constant unit multiplier in 1..=256"
                                                        .into(),
                                            });
                                        }
                                        self.expect(TokKind::RightParenthesis);
                                    }
                                }
                                _ => {
                                    if let Ok(n) = part.parse::<u64>() {
                                        size = SegmentSize::Fixed(n);
                                    } else {
                                        self.error(Misdirection {
                                            src: self.src(),
                                            at: self.location(opt_start).into(),
                                            msg: format!("unknown bit-syntax specifier `{part}`"),
                                            label: "use a width, `size(n)`, `unit(u)`, `big`/`little`/`native`, `signed`/`unsigned`, `int`, `float`, `utf8`, or `bytes`".into(),
                                        });
                                        bad = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if bad {
                            break;
                        }
                    }
                    _ => {
                        self.error(Misdirection {
                            src: self.src(),
                            at: self.location(opt_start).into(),
                            msg: format!("unknown bit-syntax specifier `{}`", self.peek()),
                            label: "use a width, `size(n)`, `unit(u)`, `big`/`little`/`native`, `signed`/`unsigned`, `int`, `float`, `utf8`, or `bytes`".into(),
                        });
                        break;
                    }
                }
                if !self.eat(TokKind::Minus) {
                    break;
                }
            }
        }

        let unit = explicit_unit.unwrap_or_else(|| seg_type.default_unit());
        if matches!(size, SegmentSize::Default) && matches!(seg_type, SegmentType::Bytes) {
            size = SegmentSize::Rest;
        } else if is_match
            && matches!(size, SegmentSize::Default)
            && matches!(seg_type, SegmentType::Utf8)
            && !matches!(value, BitValue::LiteralStr(_))
        {
            size = SegmentSize::Rest;
        }

        BitSegment {
            value,
            seg_type,
            endian,
            signedness,
            size,
            unit,
            location: self.location(seg_start),
        }
    }

    fn parse_bit_value(&mut self, is_match: bool) -> BitValue {
        let start = self.next_start();
        match self.peek() {
            TokKind::Int(n) => {
                self.advance();
                BitValue::LiteralInt(n)
            }
            TokKind::Hex(h) => {
                self.advance();
                if let Some(n) = parse_hex_i64(h) {
                    BitValue::LiteralInt(n)
                } else {
                    self.error(Misdirection {
                        src: self.src(),
                        at: self.location(start).into(),
                        msg: format!("invalid hex literal `{h}` in bit-syntax segment"),
                        label: "use a valid 64-bit hex integer".into(),
                    });
                    BitValue::LiteralInt(0)
                }
            }
            TokKind::Minus if matches!(self.nth(1), TokKind::Int(_)) => {
                self.advance();
                let TokKind::Int(n) = self.advance().kind else {
                    unreachable!();
                };
                BitValue::LiteralInt(-n)
            }
            TokKind::String(raw) => {
                self.advance();
                BitValue::LiteralStr(crate::lex::unescape_str(raw, &['"']))
            }
            TokKind::Ident("_") if is_match => {
                self.advance();
                BitValue::Wildcard(self.location(start))
            }
            TokKind::Ident(_) if is_match => {
                let id = self.require_ident();
                BitValue::Ident(id)
            }
            TokKind::LeftParenthesis => {
                self.advance();
                let expr = self.expr();
                self.expect(TokKind::RightParenthesis);
                BitValue::Expr(expr)
            }
            _ => {
                let expr = self.primary();
                let expr = self.chain_accesses(expr);
                BitValue::Expr(expr)
            }
        }
    }
}
