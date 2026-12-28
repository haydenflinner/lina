//! End-to-end integration tests for typed zero-copy storage (`shared::zc` and `std::zc`):
//! - Two representations (`capnp_rel` vs `arrow_col`) of one unchanged Lina struct type
//! - Read-only OS file mapping (`MAP_PRIVATE` vs `MAP_SHARED` immutable refusal of writable files)
//! - Two-process single-writer direct shared storage + immutable reader snapshots with
//!   safe publication, pinning/backpressure (`NoFreeSlot`), and slot reclamation
//! - Zero payload copy & zero full reconstruction verification
//! - Lifetime safety (derived `Bytes` subview pins `SlotGuard` even after view close!)
//! - Malformed inputs (bounds, alignment, version, UTF-8, offsets, bitmap, cycles/overlap)
//! - External `FormatReader` adapter proving existing formats need no conversion container

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use shared::zc::{
    AccessMode, BackingKind, ByteRegion, CellValue, FieldSpec, FieldType, FormatReader, Layout,
    OpenOptions, OwnedTableView, Schema, ZcErrorKind, ZcResult, encode_table, validate_table,
};

fn temp_dir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("lina-zc-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn quote_schema() -> Schema {
    Schema::new(
        "Quote",
        1,
        vec![
            FieldSpec::new("seq", FieldType::Int, false),
            FieldSpec::new("price", FieldType::Float, false),
            FieldSpec::new("sym", FieldType::Str, false),
        ],
    )
    .unwrap()
}

fn quote_rows(gen_id: i64) -> Vec<Vec<CellValue>> {
    vec![
        vec![
            CellValue::Int(gen_id),
            CellValue::Float(gen_id as f64 * 10.25),
            CellValue::Str(format!("GEN{gen_id}")),
        ],
        vec![
            CellValue::Int(gen_id + 100),
            CellValue::Float(gen_id as f64 * 20.5),
            CellValue::Str("SHARED".into()),
        ],
    ]
}

#[test]
fn lina_two_layouts_and_zero_copy_stats() {
    let src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/zero-copy/two_layouts.lina"),
    )
    .unwrap();
    vm::Vm::execute(&src, library::std).expect("two_layouts.lina should pass all checks");
}

#[test]
fn lina_derived_bytes_subview_survives_view_close() {
    let src = r#"
use std::zc;

struct Item { id: int, name: str }
let s = zc::schema("Item", 1, [("id", "int", false), ("name", "str", false)])!
let buf = zc::encode_rows(s, "arrow_col", [Item { id = 1, name = "persistent" }], true)!
let v = zc::open_bytes(buf, s, "arrow_col")!
let slice = v.get_str_bytes(0, "name")!!
let backing = zc::bytes_backing_kind(slice)
v.close()
check backing == "mapped"
check slice.to_utf8()! == "persistent"
check zc::bytes_shares_backing(slice, buf) == false
"#;
    vm::Vm::execute(src, library::std).expect("derived Bytes subview survives view.close()");
}

#[cfg(unix)]
#[test]
fn readonly_file_map_and_immutable_refusal() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("mmap");
    let path = dir.join("quotes.lzc");
    let schema = quote_schema();
    let bytes = encode_table(&schema, Layout::ArrowCol, &quote_rows(7), true).unwrap();
    fs::write(&path, &bytes).unwrap();

    // Writable file: MAP_PRIVATE succeeds (copy-on-write snapshot isolation).
    let src_priv = format!(
        r#"
use std::zc;
let s = zc::schema("Quote", 1, [("seq", "int", false), ("price", "float", false), ("sym", "str", false)])!
let v = zc::open_file("{p}", s, "arrow_col")!
check v.backing_kind() == "mapped"
check v.sum_int("seq")! == 114
let slice = v.get_str_bytes(0, "sym")!!
check slice.to_utf8()! == "GEN7"
check v.stats()!.copied_bytes == 0
check v.stats()!.materialized_rows == 0
v.close()
"#,
        p = path.display()
    );
    vm::Vm::execute(&src_priv, library::std).expect("MAP_PRIVATE readonly mmap should pass");

    // Writable file: MAP_SHARED MUST be refused (never trust concurrently mutable bytes!).
    let src_shared_bad = format!(
        r#"
use std::zc;
let s = zc::schema("Quote", 1, [("seq", "int", false), ("price", "float", false), ("sym", "str", false)])!
fn try_shared(p: str, s: zc::ZcSchema) -> str! {{
    let _v = zc::open_file_shared(p, s, "arrow_col")?
    "ok"
}}
let raised_msg = try_shared("{p}", s) absolve |err| f"{{err}}"
check raised_msg.contains("NotImmutable")
"#,
        p = path.display()
    );
    vm::Vm::execute(&src_shared_bad, library::std)
        .expect("MAP_SHARED on writable file must raise NotImmutable");

    // Seal file read-only (0444): MAP_SHARED now succeeds!
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o444);
    fs::set_permissions(&path, perms).unwrap();
    let src_shared_ok = format!(
        r#"
use std::zc;
let s = zc::schema("Quote", 1, [("seq", "int", false), ("price", "float", false), ("sym", "str", false)])!
let v = zc::open_file_shared("{p}", s, "arrow_col")!
check v.backing_kind() == "mapped"
check v.get_str_bytes(1, "sym")!!.to_utf8()! == "SHARED"
check v.stats()!.copied_bytes == 0
v.close()
"#,
        p = path.display()
    );
    vm::Vm::execute(&src_shared_ok, library::std).expect("MAP_SHARED on sealed 0444 file passes");

    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o644);
    let _ = fs::set_permissions(&path, perms);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn two_process_single_writer_and_immutable_snapshots() {
    // Runs this same test binary in helper child modes via env var to prove real
    // cross-process OS flock exclusion, MAP_SHARED publication, PROT_READ reader
    // snapshots, pinning backpressure, and slot reclamation.
    if let Ok(mode) = std::env::var("LINA_ZC_CHILD_MODE") {
        let dir = PathBuf::from(std::env::var("LINA_ZC_STORE_DIR").unwrap());
        let schema = quote_schema();
        match mode.as_str() {
            "writer_lock_probe" => {
                // Must fail with WriterLocked while parent holds writer lock!
                let err = library::ZcSharedWriter::create_or_open(&dir, 2, 4096)
                    .err()
                    .expect("second writer must fail");
                assert_eq!(err.kind, ZcErrorKind::WriterLocked);
                return;
            }
            "reader_snap" => {
                let want_gen: u64 = std::env::var("LINA_ZC_WANT_GEN").unwrap().parse().unwrap();
                let r = library::ZcSharedReader::open(&dir).unwrap();
                let (got_gen, _slot, view) = r
                    .acquire_snapshot(&schema, Some(Layout::CapnpRel), OpenOptions::default())
                    .unwrap();
                assert_eq!(got_gen, want_gen);
                let tv = view.view();
                let before = view.stats().snapshot();
                assert_eq!(tv.get_int(0, 0).unwrap(), Some(want_gen as i64));
                assert_eq!(
                    tv.get_str(0, 2).unwrap(),
                    Some(format!("GEN{want_gen}").as_str())
                );
                assert_eq!(tv.sum_int(0).unwrap(), (want_gen * 2 + 100) as i64);
                let delta = view.stats().delta_since(before);
                assert_eq!(delta.copied_bytes, 0);
                assert_eq!(delta.materialized_rows, 0);
                assert_eq!(view.backing_kind(), BackingKind::Mapped);
                return;
            }
            other => panic!("unknown child mode {other}"),
        }
    }

    let dir = temp_dir("shm-2proc");
    let exe = std::env::current_exe().unwrap();
    let schema = quote_schema();

    // 1. Writer creates 2-slot store and publishes gen 1.
    let mut writer = library::ZcSharedWriter::create_or_open(&dir, 2, 4096).unwrap();
    let p1 = encode_table(&schema, Layout::CapnpRel, &quote_rows(1), true).unwrap();
    let (slot1, g1) = writer.publish(&p1).unwrap();
    assert_eq!(g1, 1);

    // 2. Spawn a second OS process attempting to open a writer -> must fail WriterLocked!
    let status = Command::new(&exe)
        .args(["--exact", "two_process_single_writer_and_immutable_snapshots", "--nocapture"])
        .env("LINA_ZC_CHILD_MODE", "writer_lock_probe")
        .env("LINA_ZC_STORE_DIR", &dir)
        .status()
        .unwrap();
    assert!(status.success(), "second writer process should observe WriterLocked");

    // 3. Spawn a separate OS reader process to read immutable snapshot gen 1!
    let status = Command::new(&exe)
        .args(["--exact", "two_process_single_writer_and_immutable_snapshots", "--nocapture"])
        .env("LINA_ZC_CHILD_MODE", "reader_snap")
        .env("LINA_ZC_STORE_DIR", &dir)
        .env("LINA_ZC_WANT_GEN", "1")
        .status()
        .unwrap();
    assert!(status.success(), "reader child process should read gen 1 zero-copy");

    // 4. Pin gen 1 in-process, publish gen 2 (retiring gen 1), verify backpressure!
    let reader = library::ZcSharedReader::open(&dir).unwrap();
    let (rg1, rslot1, snap1) = reader
        .acquire_snapshot(&schema, Some(Layout::CapnpRel), OpenOptions::default())
        .unwrap();
    assert_eq!((rg1, rslot1), (1, slot1));

    // Borrow a raw slice via Arc<dyn ByteRegion>, then drop `snap1` — region stays pinned!
    let pinned_region = Arc::clone(snap1.region());
    drop(snap1);

    let p2 = encode_table(&schema, Layout::CapnpRel, &quote_rows(2), true).unwrap();
    let (_slot2, g2) = writer.publish(&p2).unwrap();
    assert_eq!(g2, 2);

    // Slot 1 is Retired with `readers == 1` (held by `pinned_region`) -> publishing gen 3 MUST fail NoFreeSlot!
    let (_sg, _ss, readers1) = writer.slot_state(slot1).unwrap();
    assert_eq!(readers1, 1);
    let p3 = encode_table(&schema, Layout::CapnpRel, &quote_rows(3), true).unwrap();
    let err = writer.publish(&p3).unwrap_err();
    assert_eq!(err.kind, ZcErrorKind::NoFreeSlot);

    // Drop the last reference to the pinned region -> readers drops to 0 -> writer reclaims slot 1!
    drop(pinned_region);
    let (_sg, _ss, readers1_after) = writer.slot_state(slot1).unwrap();
    assert_eq!(readers1_after, 0);
    let (reclaimed_slot, g3) = writer.publish(&p3).unwrap();
    assert_eq!((reclaimed_slot, g3), (slot1, 3));

    // Reader process sees gen 3 immediately!
    let status = Command::new(&exe)
        .args(["--exact", "two_process_single_writer_and_immutable_snapshots", "--nocapture"])
        .env("LINA_ZC_CHILD_MODE", "reader_snap")
        .env("LINA_ZC_STORE_DIR", &dir)
        .env("LINA_ZC_WANT_GEN", "3")
        .status()
        .unwrap();
    assert!(status.success(), "reader child process should read gen 3 zero-copy");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_arrow_and_capnp_edge_cases() {
    let schema = Schema::new(
        "Edge",
        1,
        vec![
            FieldSpec::new("flag", FieldType::Bool, true),
            FieldSpec::new("text", FieldType::Str, false),
        ],
    )
    .unwrap();
    let rows = vec![vec![CellValue::Bool(true), CellValue::Str("é".into())]];

    // ArrowCol: offset splits UTF-8 codepoint ("é" is 2 bytes: split at 1).
    let mut bad_split = encode_table(&schema, Layout::ArrowCol, &rows, false).unwrap();
    let text_col_dir = 64 + 40; // col 1
    let offsets_off =
        u64::from_le_bytes(bad_split[text_col_dir + 16..text_col_dir + 24].try_into().unwrap())
            as usize;
    bad_split[offsets_off + 8..offsets_off + 16].copy_from_slice(&1u64.to_le_bytes());
    let err = validate_table(&bad_split, &schema, Some(Layout::ArrowCol), OpenOptions::default(), None)
        .unwrap_err();
    assert_eq!(err.kind, ZcErrorKind::InvalidOffsets);

    // CapnpRel: backward pointer (CycleOrOverlap).
    let mut bad_cycle = encode_table(&schema, Layout::CapnpRel, &rows, false).unwrap();
    // Point row 0 dir ptr backward into header (-10 words from word 88 -> 8).
    let back_ptr = (((-10i32 as u32) << 2) | 1u32) as u64 | (2u64 << 32);
    bad_cycle[80..88].copy_from_slice(&back_ptr.to_le_bytes());
    let err = validate_table(&bad_cycle, &schema, Some(Layout::CapnpRel), OpenOptions::default(), None)
        .unwrap_err();
    assert_eq!(err.kind, ZcErrorKind::CycleOrOverlap);

    // ArrowCol: non-zero padding bit in bool tail byte.
    let mut bad_bmp = encode_table(&schema, Layout::ArrowCol, &rows, false).unwrap();
    let flag_dir = 64;
    let bool_data_off =
        u64::from_le_bytes(bad_bmp[flag_dir + 24..flag_dir + 32].try_into().unwrap()) as usize;
    bad_bmp[bool_data_off] |= 0b10; // row_count == 1 -> bit 1 must be 0
    let err = validate_table(&bad_bmp, &schema, Some(Layout::ArrowCol), OpenOptions::default(), None)
        .unwrap_err();
    assert_eq!(err.kind, ZcErrorKind::InvalidBitmap);
}

#[test]
fn external_format_reader_without_container_conversion() {
    // Mock external fixed-block SBE-style reader wrapping raw unframed bytes directly.
    struct MockSbeReader {
        region: Arc<dyn ByteRegion>,
        block_len: usize,
        rows: usize,
    }
    impl FormatReader for MockSbeReader {
        fn format_name(&self) -> &'static str {
            "sbe"
        }
        fn access_mode(&self) -> AccessMode {
            AccessMode::Borrowed
        }
        fn row_count(&self) -> usize {
            self.rows
        }
        fn borrow_field_range(&self, row: usize, col: &str) -> ZcResult<Option<(usize, usize)>> {
            if row >= self.rows {
                return Err(shared::zc::ZcError::new(
                    ZcErrorKind::RowOutOfBounds,
                    "row oob",
                ));
            }
            let base = row * self.block_len;
            match col {
                "id" => Ok(Some((base, 8))),
                "price" => Ok(Some((base + 8, 8))),
                _ => Ok(None),
            }
        }
        fn region(&self) -> &Arc<dyn ByteRegion> {
            &self.region
        }
    }

    let mut raw = Vec::new();
    raw.extend_from_slice(&42i64.to_le_bytes());
    raw.extend_from_slice(&99.5f64.to_le_bytes());
    let region: Arc<dyn ByteRegion> = Arc::new(raw.into_boxed_slice());
    let reader = MockSbeReader {
        region: Arc::clone(&region),
        block_len: 16,
        rows: 1,
    };
    assert_eq!(reader.format_name(), "sbe");
    assert_eq!(reader.access_mode(), AccessMode::Borrowed);
    let (off, len) = reader.borrow_field_range(0, "id").unwrap().unwrap();
    let id = i64::from_le_bytes(reader.region().as_bytes()[off..off + len].try_into().unwrap());
    assert_eq!(id, 42);
    assert!(Arc::ptr_eq(reader.region(), &region));
}

#[test]
fn arrow_and_capnp_size_comparison_for_one_schema() {
    let schema = quote_schema();
    let rows: Vec<Vec<CellValue>> = (0..1000)
        .map(|i| {
            vec![
                CellValue::Int(i),
                CellValue::Float(i as f64 * 1.5),
                CellValue::Str("AAPL".into()),
            ]
        })
        .collect();
    let capnp = encode_table(&schema, Layout::CapnpRel, &rows, true).unwrap();
    let arrow = encode_table(&schema, Layout::ArrowCol, &rows, true).unwrap();
    let cv = OwnedTableView::open(
        Arc::new(capnp.clone().into_boxed_slice()),
        &schema,
        Some(Layout::CapnpRel),
        OpenOptions::default(),
    )
    .unwrap();
    let av = OwnedTableView::open(
        Arc::new(arrow.clone().into_boxed_slice()),
        &schema,
        Some(Layout::ArrowCol),
        OpenOptions::default(),
    )
    .unwrap();
    assert_eq!(cv.view().sum_int(0).unwrap(), av.view().sum_int(0).unwrap());
    assert_eq!(cv.view().sum_float(1).unwrap(), av.view().sum_float(1).unwrap());
    assert!(arrow.len() < capnp.len(), "arrow {} should be smaller than capnp {}", arrow.len(), capnp.len());
    assert_eq!(cv.stats().snapshot().copied_bytes, 0);
    assert_eq!(av.stats().snapshot().copied_bytes, 0);
}

#[test]
fn zc_view_methods_name_column_not_col() {
    let mut vm = vm::Vm::new();
    let lib = vm.install_library(library::std);
    for adt in lib.adts() {
        shared::name_adt(adt.adt_id.index(), &adt.name);
    }
    let mut checked = 0usize;
    for (_id, entry) in lib.natives() {
        if let api::ApiEntry::Method(m) = entry {
            let recv = format!("{}", m.recv_ty);
            if recv == "ZcView" {
                for (name, ty) in m.param_names.iter().zip(&m.parameters) {
                    let ty_str = ty.as_ref().map(|t| format!("{t}")).unwrap_or_default();
                    assert!(
                        !(matches!(name.as_str(), "fill" | "stroke" | "color" | "col")
                            && ty_str == "str"),
                        "ZcView.{} exposes str param named `{name}` (reserved for color args)",
                        m.name
                    );
                    if name == "column" && ty_str == "str" {
                        checked += 1;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 10, "expected all 10 ZcView column methods to take `column: str`");
}
