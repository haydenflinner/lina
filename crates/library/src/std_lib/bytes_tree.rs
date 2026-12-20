// r[impl lina.iolist.bytes-tree]
// r[impl lina.iolist.string-tree]
//! `std::BytesTree` and `std::StringTree` — `O(1)` scatter-gather iolist builders.
//!
//! Append, prepend, and concat allocate a single immutable rope node sharing
//! child buffers via `Arc` without copying payload bytes. Flattening happens
//! once at the I/O boundary (`to_bytes`, `to_str`, `flatten_to_iovecs`) using
//! an iterative stack walk so deep trees never overflow the call stack.
//!
//! Backing nodes live in the per-VM [`IoTreeArena`] fixture, matching
//! `std::fs::FileLockTable` and `std::sqlite::SqliteTable`, so no new `Val`
//! variants or backend opcodes are required and all memory frees when the VM drops.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::Arc,
};

use macros::{LinaStruct, native};
use vm::{Bytes, Ctx, api::Api};

/// Handle to an immutable `O(1)` scatter-gather byte tree (`std::BytesTree`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaStruct)]
pub struct BytesTree {
    pub id: i64,
    pub byte_len: i64,
    pub chunks: i64,
}

/// Handle to an immutable `O(1)` scatter-gather UTF-8 string tree (`std::StringTree`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaStruct)]
pub struct StringTree {
    pub id: i64,
    pub byte_len: i64,
    pub chunks: i64,
}

/// Internal persistent rope node for `BytesTree`.
#[derive(Debug, Clone)]
pub enum BytesNode {
    Empty,
    Leaf(Arc<[u8]>),
    Pair {
        left: Arc<BytesNode>,
        right: Arc<BytesNode>,
        byte_len: usize,
        chunks: usize,
    },
}

impl BytesNode {
    /// Cached total byte length in `O(1)`.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Leaf(b) => b.len(),
            Self::Pair { byte_len, .. } => *byte_len,
        }
    }

    /// Cached non-empty leaf chunk count in `O(1)`.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Leaf(b) => usize::from(!b.is_empty()),
            Self::Pair { chunks, .. } => *chunks,
        }
    }

    /// Combine two nodes in `O(1)` without copying leaf bytes.
    pub fn concat(left: Arc<Self>, right: Arc<Self>) -> Arc<Self> {
        if left.byte_len() == 0 {
            return right;
        }
        if right.byte_len() == 0 {
            return left;
        }
        let byte_len = left.byte_len().saturating_add(right.byte_len());
        let chunks = left.chunk_count().saturating_add(right.chunk_count());
        Arc::new(Self::Pair {
            left,
            right,
            byte_len,
            chunks,
        })
    }

    /// Flatten all leaves in left-to-right order into one pre-sized `Vec<u8>`.
    pub fn flatten(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Empty => {}
                Self::Leaf(bytes) => out.extend_from_slice(bytes),
                Self::Pair { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        out
    }

    /// Collect non-empty leaf slices in order for scatter-gather I/O writes.
    pub fn collect_iovecs(&self) -> Vec<Arc<[u8]>> {
        let mut out = Vec::with_capacity(self.chunk_count());
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Empty => {}
                Self::Leaf(bytes) if !bytes.is_empty() => out.push(Arc::clone(bytes)),
                Self::Leaf(_) => {}
                Self::Pair { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        out
    }
}

/// Internal persistent rope node for `StringTree`.
#[derive(Debug, Clone)]
pub enum StringNode {
    Empty,
    Leaf(Arc<str>),
    Pair {
        left: Arc<StringNode>,
        right: Arc<StringNode>,
        byte_len: usize,
        chunks: usize,
    },
}

impl StringNode {
    /// Cached total UTF-8 byte length in `O(1)`.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Leaf(s) => s.len(),
            Self::Pair { byte_len, .. } => *byte_len,
        }
    }

    /// Cached non-empty leaf chunk count in `O(1)`.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Leaf(s) => usize::from(!s.is_empty()),
            Self::Pair { chunks, .. } => *chunks,
        }
    }

    /// Combine two nodes in `O(1)` without copying leaf strings.
    pub fn concat(left: Arc<Self>, right: Arc<Self>) -> Arc<Self> {
        if left.byte_len() == 0 {
            return right;
        }
        if right.byte_len() == 0 {
            return left;
        }
        let byte_len = left.byte_len().saturating_add(right.byte_len());
        let chunks = left.chunk_count().saturating_add(right.chunk_count());
        Arc::new(Self::Pair {
            left,
            right,
            byte_len,
            chunks,
        })
    }

    /// Flatten all leaves in left-to-right order into one pre-sized `String`.
    pub fn flatten(&self) -> String {
        let mut out = String::with_capacity(self.byte_len());
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Empty => {}
                Self::Leaf(text) => out.push_str(text),
                Self::Pair { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        out
    }

    /// Convert a `StringNode` tree into an equivalent `BytesNode` tree.
    pub fn to_bytes_node(&self) -> Arc<BytesNode> {
        let mut acc = Arc::new(BytesNode::Empty);
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Empty => {}
                Self::Leaf(text) if !text.is_empty() => {
                    let leaf = Arc::new(BytesNode::Leaf(Arc::from(text.as_bytes())));
                    acc = BytesNode::concat(acc, leaf);
                }
                Self::Leaf(_) => {}
                Self::Pair { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        acc
    }
}

/// Per-VM storage arena backing `BytesTree` and `StringTree` handles.
#[derive(Default)]
pub(crate) struct IoTreeArena {
    next_id: Cell<i64>,
    bytes_nodes: RefCell<HashMap<i64, Arc<BytesNode>>>,
    string_nodes: RefCell<HashMap<i64, Arc<StringNode>>>,
}

impl IoTreeArena {
    fn alloc_id(&self) -> i64 {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        id
    }

    fn insert_bytes(&self, node: Arc<BytesNode>) -> BytesTree {
        let byte_len = node.byte_len() as i64;
        let chunks = node.chunk_count() as i64;
        if byte_len == 0 {
            return BytesTree {
                id: 0,
                byte_len: 0,
                chunks: 0,
            };
        }
        let id = self.alloc_id();
        self.bytes_nodes.borrow_mut().insert(id, node);
        BytesTree {
            id,
            byte_len,
            chunks,
        }
    }

    fn get_bytes(&self, id: i64) -> Arc<BytesNode> {
        if id == 0 {
            return Arc::new(BytesNode::Empty);
        }
        self.bytes_nodes
            .borrow()
            .get(&id)
            .cloned()
            .unwrap_or_else(|| Arc::new(BytesNode::Empty))
    }

    fn insert_string(&self, node: Arc<StringNode>) -> StringTree {
        let byte_len = node.byte_len() as i64;
        let chunks = node.chunk_count() as i64;
        if byte_len == 0 {
            return StringTree {
                id: 0,
                byte_len: 0,
                chunks: 0,
            };
        }
        let id = self.alloc_id();
        self.string_nodes.borrow_mut().insert(id, node);
        StringTree {
            id,
            byte_len,
            chunks,
        }
    }

    fn get_string(&self, id: i64) -> Arc<StringNode> {
        if id == 0 {
            return Arc::new(StringNode::Empty);
        }
        self.string_nodes
            .borrow()
            .get(&id)
            .cloned()
            .unwrap_or_else(|| Arc::new(StringNode::Empty))
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut std_mod = api.module("std");
        std_mod.add_adt::<BytesTree>();
        std_mod.add_adt::<StringTree>();
    }
    {
        let mut m = api.module("std::bytes_tree");
        m.add(empty_bytes_tree);
        m.add(from_bytes_fn);
        m.add(from_str_bytes_fn);
        m.add(concat_bytes_trees);
    }
    {
        let mut m = api.module("std::string_tree");
        m.add(empty_string_tree);
        m.add(from_str_fn);
        m.add(concat_string_trees);
    }

    api.add_assoc_of::<BytesTree, _, _>("new", empty_bytes_tree);
    api.add_assoc_of::<BytesTree, _, _>("empty", empty_bytes_tree);
    api.add_assoc_of::<BytesTree, _, _>("from_bytes", from_bytes_fn);
    api.add_assoc_of::<BytesTree, _, _>("from_str", from_str_bytes_fn);
    api.add_assoc_of::<BytesTree, _, _>("from_list", bytes_tree_from_list);

    api.add_method_named("append", bytes_tree_append);
    api.add_method_named("prepend", bytes_tree_prepend);
    api.add_method_named("append_bytes", bytes_tree_append_bytes);
    api.add_method_named("prepend_bytes", bytes_tree_prepend_bytes);
    api.add_method_named("append_str", bytes_tree_append_str);
    api.add_method_named("prepend_str", bytes_tree_prepend_str);
    api.add_method_named("concat", bytes_tree_append);
    api.add_method_named("byte_size", bytes_tree_byte_size);
    api.add_method_named("chunk_count", bytes_tree_chunk_count);
    api.add_method_named("is_empty", bytes_tree_is_empty);
    api.add_method_named("to_bytes", bytes_tree_to_bytes);
    api.add_method_named("flatten_to_iovecs", bytes_tree_flatten_to_iovecs);

    api.add_assoc_of::<StringTree, _, _>("new", empty_string_tree);
    api.add_assoc_of::<StringTree, _, _>("empty", empty_string_tree);
    api.add_assoc_of::<StringTree, _, _>("from_str", from_str_fn);
    api.add_assoc_of::<StringTree, _, _>("from_list", string_tree_from_list);

    api.add_method_named("append", string_tree_append);
    api.add_method_named("prepend", string_tree_prepend);
    api.add_method_named("append_str", string_tree_append_str);
    api.add_method_named("prepend_str", string_tree_prepend_str);
    api.add_method_named("concat", string_tree_append);
    api.add_method_named("byte_size", string_tree_byte_size);
    api.add_method_named("chunk_count", string_tree_chunk_count);
    api.add_method_named("is_empty", string_tree_is_empty);
    api.add_method_named("to_str", string_tree_to_str);
    api.add_method_named("to_bytes_tree", string_tree_to_bytes_tree);
}

#[native]
fn empty_bytes_tree() -> BytesTree {
    BytesTree {
        id: 0,
        byte_len: 0,
        chunks: 0,
    }
}

#[native]
fn from_bytes_fn<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>) -> BytesTree {
    if b.is_empty() {
        return BytesTree {
            id: 0,
            byte_len: 0,
            chunks: 0,
        };
    }
    let node = Arc::new(BytesNode::Leaf(Arc::from(b.as_slice())));
    ctx.fixture::<IoTreeArena>().insert_bytes(node)
}

#[native]
fn from_str_bytes_fn<'gc>(ctx: Ctx<'gc>, text: &str) -> BytesTree {
    if text.is_empty() {
        return BytesTree {
            id: 0,
            byte_len: 0,
            chunks: 0,
        };
    }
    let node = Arc::new(BytesNode::Leaf(Arc::from(text.as_bytes())));
    ctx.fixture::<IoTreeArena>().insert_bytes(node)
}

#[native]
fn bytes_tree_from_list<'gc>(ctx: Ctx<'gc>, parts: Vec<Bytes<'gc>>) -> BytesTree {
    let mut acc = Arc::new(BytesNode::Empty);
    for p in parts {
        if !p.is_empty() {
            let leaf = Arc::new(BytesNode::Leaf(Arc::from(p.as_slice())));
            acc = BytesNode::concat(acc, leaf);
        }
    }
    ctx.fixture::<IoTreeArena>().insert_bytes(acc)
}

#[native]
fn concat_bytes_trees<'gc>(ctx: Ctx<'gc>, a: BytesTree, b: BytesTree) -> BytesTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = BytesNode::concat(arena.get_bytes(a.id), arena.get_bytes(b.id));
    arena.insert_bytes(combined)
}

#[native]
fn bytes_tree_append<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree, other: BytesTree) -> BytesTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = BytesNode::concat(arena.get_bytes(self_tree.id), arena.get_bytes(other.id));
    arena.insert_bytes(combined)
}

#[native]
fn bytes_tree_prepend<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree, other: BytesTree) -> BytesTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = BytesNode::concat(arena.get_bytes(other.id), arena.get_bytes(self_tree.id));
    arena.insert_bytes(combined)
}

#[native]
fn bytes_tree_append_bytes<'gc>(
    ctx: Ctx<'gc>,
    self_tree: BytesTree,
    chunk: Bytes<'gc>,
) -> BytesTree {
    if chunk.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(BytesNode::Leaf(Arc::from(chunk.as_slice())));
    arena.insert_bytes(BytesNode::concat(arena.get_bytes(self_tree.id), leaf))
}

#[native]
fn bytes_tree_prepend_bytes<'gc>(
    ctx: Ctx<'gc>,
    self_tree: BytesTree,
    chunk: Bytes<'gc>,
) -> BytesTree {
    if chunk.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(BytesNode::Leaf(Arc::from(chunk.as_slice())));
    arena.insert_bytes(BytesNode::concat(leaf, arena.get_bytes(self_tree.id)))
}

#[native]
fn bytes_tree_append_str<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree, text: &str) -> BytesTree {
    if text.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(BytesNode::Leaf(Arc::from(text.as_bytes())));
    arena.insert_bytes(BytesNode::concat(arena.get_bytes(self_tree.id), leaf))
}

#[native]
fn bytes_tree_prepend_str<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree, text: &str) -> BytesTree {
    if text.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(BytesNode::Leaf(Arc::from(text.as_bytes())));
    arena.insert_bytes(BytesNode::concat(leaf, arena.get_bytes(self_tree.id)))
}

#[native]
fn bytes_tree_byte_size(self_tree: BytesTree) -> i64 {
    self_tree.byte_len
}

#[native]
fn bytes_tree_chunk_count(self_tree: BytesTree) -> i64 {
    self_tree.chunks
}

#[native]
fn bytes_tree_is_empty(self_tree: BytesTree) -> bool {
    self_tree.byte_len == 0
}

#[native]
fn bytes_tree_to_bytes<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree) -> Bytes<'gc> {
    let node = ctx.fixture::<IoTreeArena>().get_bytes(self_tree.id);
    ctx.new_bytes(node.flatten())
}

#[native]
fn bytes_tree_flatten_to_iovecs<'gc>(ctx: Ctx<'gc>, self_tree: BytesTree) -> Vec<Bytes<'gc>> {
    let node = ctx.fixture::<IoTreeArena>().get_bytes(self_tree.id);
    node.collect_iovecs()
        .into_iter()
        .map(|chunk| ctx.new_bytes(chunk.as_ref().to_vec()))
        .collect()
}

#[native]
fn empty_string_tree() -> StringTree {
    StringTree {
        id: 0,
        byte_len: 0,
        chunks: 0,
    }
}

#[native]
fn from_str_fn<'gc>(ctx: Ctx<'gc>, text: &str) -> StringTree {
    if text.is_empty() {
        return StringTree {
            id: 0,
            byte_len: 0,
            chunks: 0,
        };
    }
    let node = Arc::new(StringNode::Leaf(Arc::from(text)));
    ctx.fixture::<IoTreeArena>().insert_string(node)
}

#[native]
fn string_tree_from_list<'gc>(ctx: Ctx<'gc>, parts: Vec<String>) -> StringTree {
    let mut acc = Arc::new(StringNode::Empty);
    for p in parts {
        if !p.is_empty() {
            let leaf = Arc::new(StringNode::Leaf(Arc::from(p.as_str())));
            acc = StringNode::concat(acc, leaf);
        }
    }
    ctx.fixture::<IoTreeArena>().insert_string(acc)
}

#[native]
fn concat_string_trees<'gc>(ctx: Ctx<'gc>, a: StringTree, b: StringTree) -> StringTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = StringNode::concat(arena.get_string(a.id), arena.get_string(b.id));
    arena.insert_string(combined)
}

#[native]
fn string_tree_append<'gc>(ctx: Ctx<'gc>, self_tree: StringTree, other: StringTree) -> StringTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = StringNode::concat(arena.get_string(self_tree.id), arena.get_string(other.id));
    arena.insert_string(combined)
}

#[native]
fn string_tree_prepend<'gc>(ctx: Ctx<'gc>, self_tree: StringTree, other: StringTree) -> StringTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let combined = StringNode::concat(arena.get_string(other.id), arena.get_string(self_tree.id));
    arena.insert_string(combined)
}

#[native]
fn string_tree_append_str<'gc>(ctx: Ctx<'gc>, self_tree: StringTree, text: &str) -> StringTree {
    if text.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(StringNode::Leaf(Arc::from(text)));
    arena.insert_string(StringNode::concat(arena.get_string(self_tree.id), leaf))
}

#[native]
fn string_tree_prepend_str<'gc>(ctx: Ctx<'gc>, self_tree: StringTree, text: &str) -> StringTree {
    if text.is_empty() {
        return self_tree;
    }
    let arena = ctx.fixture::<IoTreeArena>();
    let leaf = Arc::new(StringNode::Leaf(Arc::from(text)));
    arena.insert_string(StringNode::concat(leaf, arena.get_string(self_tree.id)))
}

#[native]
fn string_tree_byte_size(self_tree: StringTree) -> i64 {
    self_tree.byte_len
}

#[native]
fn string_tree_chunk_count(self_tree: StringTree) -> i64 {
    self_tree.chunks
}

#[native]
fn string_tree_is_empty(self_tree: StringTree) -> bool {
    self_tree.byte_len == 0
}

#[native]
fn string_tree_to_str<'gc>(ctx: Ctx<'gc>, self_tree: StringTree) -> String {
    ctx.fixture::<IoTreeArena>()
        .get_string(self_tree.id)
        .flatten()
}

#[native]
fn string_tree_to_bytes_tree<'gc>(ctx: Ctx<'gc>, self_tree: StringTree) -> BytesTree {
    let arena = ctx.fixture::<IoTreeArena>();
    let node = arena.get_string(self_tree.id).to_bytes_node();
    arena.insert_bytes(node)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_node_concat_is_o1_and_flattens_in_order() {
        let a = Arc::new(BytesNode::Leaf(Arc::from(b"PNG".as_slice())));
        let b = Arc::new(BytesNode::Leaf(Arc::from(b"\r\n".as_slice())));
        let c = Arc::new(BytesNode::Leaf(Arc::from([0x1Au8, 0x0Au8].as_slice())));
        let ab = BytesNode::concat(a, b);
        let abc = BytesNode::concat(ab, c);
        assert_eq!(abc.byte_len(), 7);
        assert_eq!(abc.chunk_count(), 3);
        assert_eq!(abc.flatten(), b"PNG\r\n\x1A\n");
        assert_eq!(abc.collect_iovecs().len(), 3);
    }

    #[test]
    fn string_node_concat_and_bytes_conversion_match() {
        let left = Arc::new(StringNode::Leaf(Arc::from("hello ")));
        let mid = Arc::new(StringNode::Empty);
        let right = Arc::new(StringNode::Leaf(Arc::from("world")));
        let tree = StringNode::concat(StringNode::concat(left, mid), right);
        assert_eq!(tree.byte_len(), 11);
        assert_eq!(tree.chunk_count(), 2);
        assert_eq!(tree.flatten(), "hello world");
        assert_eq!(tree.to_bytes_node().flatten(), b"hello world");
    }

    #[test]
    fn deep_bytes_node_flatten_does_not_overflow_stack() {
        let mut tree = Arc::new(BytesNode::Empty);
        for i in 0..10_000u32 {
            let leaf = Arc::new(BytesNode::Leaf(Arc::from([(i & 0xFF) as u8].as_slice())));
            tree = BytesNode::concat(tree, leaf);
        }
        assert_eq!(tree.byte_len(), 10_000);
        assert_eq!(tree.chunk_count(), 10_000);
        let flat = tree.flatten();
        assert_eq!(flat.len(), 10_000);
        assert_eq!(flat[0], 0);
        assert_eq!(flat[255], 255);
        assert_eq!(flat[9_999], (9_999u32 & 0xFF) as u8);
    }
}
