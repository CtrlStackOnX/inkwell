//! GGUF v3 reader: metadata + tensor map over mmap. No deserialization copies.
//!
//! Metadata strings are kept as `GgufStr` spans `(start, len)` into the backing
//! bytes. Homogeneous string arrays (`tokenizer.ggml.tokens` = 200k entries,
//! `tokenizer.ggml.merges` = 424k entries) become a [`StrArr`]: start offset
//! plus count, resolved by [`GgufStrIter`] on demand. Homogeneous fixed-width
//! scalar arrays (`tokenizer.ggml.token_type` = 200k entries, the per-layer
//! head counts) become a [`NumArr`]: start offset, count and element tag, read
//! through [`GgufFile::num_arr_scalar`] and friends. Opening a file allocates
//! nothing per metadata string or array element, and a low-cost validation pass
//! still rejects a truncated or forged array before [`GgufFile::open`] returns.
//!
//! Header counts and dimensions are attacker-controlled, so they are bounded
//! ([`MAX_TENSORS`], [`MAX_KV`], [`MAX_DIMS`]) and every preallocation is capped
//! by the bytes the file actually holds: a forged header returns [`GgufError`]
//! instead of aborting the process on a multi-gigabyte `Vec::with_capacity`.

use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;
use thiserror::Error;

/// Most dimensions one tensor may declare. ggml uses at most 4; 8 is generous
/// and keeps a forged `n_dims` from sizing a multi-gigabyte `Vec<u64>`.
const MAX_DIMS: usize = 8;

/// Most tensors one file may declare (`1 << 20`).
const MAX_TENSORS: usize = 1 << 20;

/// Most metadata entries one file may declare (`1 << 20`).
const MAX_KV: usize = 1 << 20;

/// Errors from opening or parsing a GGUF file.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum GgufError {
    /// underlying I/O failure
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// file does not start with `GGUF`
    #[error("bad magic")]
    BadMagic,
    /// GGUF format version we do not read
    #[error("unsupported version {0}")]
    Version(u32),
    /// file ended before a field was complete
    #[error("truncated at offset {0}")]
    Truncated(usize),
    /// `GGML_TYPE_*` id with no known block layout
    #[error("unknown ggml type {0}")]
    UnknownType(u32),
    /// element count not a multiple of the block size
    #[error("unaligned tensor {0}")]
    Unaligned(String),
    /// size arithmetic overflowed while indexing the file
    #[error("size overflow in {0}")]
    SizeOverflow(String),
    /// tensor data range extends outside the file
    #[error("tensor {0} data range extends outside the file")]
    TensorOutOfBounds(String),
    /// `general.alignment` is not an integer, or not a usable power of two
    #[error("invalid general.alignment: {0}")]
    InvalidAlignment(String),
    /// a header count or shape is outside the range the reader accepts
    #[error("invalid value: {0}")]
    InvalidValue(String),
    /// metadata value type tag with no known layout
    #[error("unknown metadata value type {0}")]
    UnknownMetaType(u32),
    /// array element type tag with no known layout
    #[error("unknown metadata array element type {0}")]
    UnknownArrayElemType(u32),
    /// the same tensor name appears twice in the tensor table
    #[error("duplicate tensor name {0}")]
    DuplicateTensor(String),
    /// the same metadata key appears twice
    #[error("duplicate metadata key {0}")]
    DuplicateKey(String),
}

/// A UTF-8 string stored in the file: `start` byte offset, `len` bytes.
///
/// Resolve it through [`GgufFile::str_val`]; the span borrows the backing bytes
/// and is not copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufStr {
    /// byte offset from the start of the file
    pub start: u64,
    /// byte length
    pub len: u64,
}

/// A homogeneous string array stored in the file, unresolved.
///
/// Entries are counted strings laid out back to back starting at `start`, so
/// the array costs 16 bytes in the metadata map instead of one `GgufStr` per
/// element. Iterate it with [`GgufFile::str_arr_iter`] and resolve each span
/// with [`GgufFile::str_val`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StrArr {
    /// byte offset from the start of the file of the first element's 8-byte
    /// length prefix
    pub start: u64,
    /// number of strings
    pub count: u64,
}

impl StrArr {
    /// Number of strings in the array.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.count).unwrap_or(usize::MAX)
    }

    /// Whether the array holds no strings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// A homogeneous fixed-width array stored in the file, unresolved.
///
/// Elements are packed back to back starting at `start`, with no padding:
/// the array occupies `count * elem_size` bytes. Opening a file validates the
/// span once and stores these 24 bytes in the metadata map, so a 200,058-entry
/// `tokenizer.ggml.token_type` costs nothing at open time instead of 800 KB of
/// element storage plus a `MetaValue` per element.
///
/// Read elements with [`GgufFile::num_arr_len`], [`GgufFile::num_arr_scalar`],
/// [`GgufFile::num_arr_get_u64`] and [`GgufFile::num_arr_get_bool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct NumArr {
    /// byte offset from the start of the file of the first element
    pub start: u64,
    /// number of elements
    pub count: u64,
    /// GGUF scalar tag of the element type (`0..=7`, `10..=12`)
    pub elem_type: u32,
}

impl NumArr {
    /// Number of elements in the array.
    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.count).unwrap_or(usize::MAX)
    }

    /// Whether the array holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Byte width of one element, `None` for a tag with no fixed width.
    #[must_use]
    pub fn elem_size(&self) -> Option<usize> {
        elem_size(self.elem_type)
    }
}

/// Zero-allocation iterator over the spans of a [`StrArr`].
///
/// Each step re-reads the next length prefix in place, so the array is walked
/// without a `Vec<GgufStr>`. Resolve a yielded span with [`GgufFile::str_val`].
#[derive(Debug, Clone)]
pub struct GgufStrIter<'a> {
    /// backing bytes the array lives in
    bytes: &'a [u8],
    /// byte offset of the next element's 8-byte length prefix
    cursor: usize,
    /// elements left to yield
    remaining: u64,
}

impl<'a> GgufStrIter<'a> {
    fn new(bytes: &'a [u8], arr: StrArr) -> Self {
        Self {
            bytes,
            cursor: usize::try_from(arr.start).unwrap_or(usize::MAX),
            remaining: arr.count,
        }
    }

    /// Read the span at the cursor and advance past it.
    fn advance(&mut self) -> Option<GgufStr> {
        let at = self.cursor;
        let payload = at.checked_add(8)?;
        let len = u64::from_le_bytes(
            self.bytes
                .get(at..payload)?
                .try_into()
                .expect("fixed-width slice"),
        );
        let end = usize::try_from(len)
            .ok()
            .and_then(|l| payload.checked_add(l))?;
        self.bytes.get(payload..end)?;
        self.cursor = end;
        Some(GgufStr {
            start: u64::try_from(payload).ok()?,
            len,
        })
    }
}

impl Iterator for GgufStrIter<'_> {
    type Item = GgufStr;

    fn next(&mut self) -> Option<GgufStr> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let span = self.advance();
        if span.is_none() {
            // A span outside the backing bytes ends the array. The parser
            // rejects such files, so this only guards hand-built `StrArr`s.
            self.remaining = 0;
        }
        span
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = usize::try_from(self.remaining).unwrap_or(usize::MAX);
        (n, Some(n))
    }
}

/// A GGUF metadata value (single scalar or homogeneous array).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetaValue {
    /// `uint8`
    U8(u8),
    /// `int8`
    I8(i8),
    /// `uint16`
    U16(u16),
    /// `int16`
    I16(i16),
    /// `uint32`
    U32(u32),
    /// `int32`
    I32(i32),
    /// `float32`
    F32(f32),
    /// `uint64`
    U64(u64),
    /// `int64`
    I64(i64),
    /// `float64`
    F64(f64),
    /// `bool`
    Bool(bool),
    /// UTF-8 string, stored as a span into the backing bytes
    Str(GgufStr),
    /// homogeneous fixed-width array, stored as a byte span
    NumArr(NumArr),
    /// homogeneous array of strings, stored as a start offset plus a count
    StrArr(StrArr),
}

/// One tensor's location and shape in the file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// tensor name, e.g. `blk.0.attn_gate.weight`
    pub name: String,
    /// dimensions, fastest-varying first (ggml order)
    pub dims: Vec<u64>,
    /// `GGML_TYPE_*` numeric id
    pub ggml_type: u32,
    /// byte offset relative to `data_start`
    pub offset: u64,
    /// total size in bytes
    pub nbytes: u64,
}

/// Backing bytes of a [`GgufFile`]: a mapped file or an owned buffer.
///
/// Derefs to `[u8]`, so `&g.mmap[..]`, `g.mmap.as_ptr()` and `g.mmap.len()`
/// work for both variants.
#[derive(Debug)]
pub enum GgufBytes {
    /// memory map of a file opened with [`GgufFile::open`]
    Mmap(Mmap),
    /// in-memory buffer from [`GgufFile::from_bytes`]
    Owned(Vec<u8>),
}

impl Deref for GgufBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

impl AsRef<[u8]> for GgufBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

/// An opened GGUF file: metadata and tensor index parsed.
#[derive(Debug)]
pub struct GgufFile {
    /// backing bytes: the mmap for [`GgufFile::open`], the buffer for
    /// [`GgufFile::from_bytes`]
    pub mmap: GgufBytes,
    /// key-value metadata; string values are spans into `mmap`
    pub meta: HashMap<String, MetaValue>,
    /// tensor index by name
    pub tensors: HashMap<String, TensorInfo>,
    /// absolute offset of the tensor data region
    pub data_start: u64,
}

/// `(elems_per_block, bytes_per_block)` per `GGML_TYPE_*` id.
#[must_use]
pub fn type_block(ggml_type: u32) -> Option<(u64, u64)> {
    Some(match ggml_type {
        0 | 26 => (1, 4),      // F32 | I32
        1 | 25 | 30 => (1, 2), // F16 | I16 | BF16
        2 | 20 => (32, 18),    // Q4_0 | IQ4_NL
        3 => (32, 20),         // Q4_1
        6 => (32, 22),         // Q5_0
        7 => (32, 24),         // Q5_1
        8 => (32, 34),         // Q8_0
        9 => (32, 40),         // Q8_1
        10 => (256, 84),       // Q2_K
        11 => (256, 140),      // Q3_K
        12 => (256, 144),      // Q4_K
        13 => (256, 176),      // Q5_K
        14 => (256, 210),      // Q6_K
        15 => (256, 292),      // Q8_K
        16 | 35 => (256, 66),  // IQ2_XXS | TQ2_0
        17 => (256, 74),       // IQ2_XS
        18 => (256, 98),       // IQ3_XXS
        19 => (256, 50),       // IQ1_S
        21 => (256, 110),      // IQ3_S
        22 => (256, 82),       // IQ2_S
        23 => (256, 136),      // IQ4_XS
        29 => (256, 56),       // IQ1_M
        24 | 43 => (1, 1),     // I8 | F8_E4M3
        27 | 28 => (1, 8),     // I64 | F64
        34 => (256, 54),       // TQ1_0
        39 => (32, 17),        // MXFP4
        40 => (64, 36),        // NVFP4
        41 => (128, 18),       // Q1_0
        42 => (64, 18),        // Q2_0
        _ => return None,
    })
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::Truncated(self.pos))?;
        if end > self.b.len() {
            return Err(GgufError::Truncated(self.pos));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("fixed-width slice"),
        ))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("fixed-width slice"),
        ))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(
            self.take(4)?.try_into().expect("fixed-width slice"),
        ))
    }
    /// Read a counted string and record where its bytes live.
    fn str_span(&mut self) -> Result<GgufStr, GgufError> {
        let len = usize::try_from(self.u64()?).map_err(|_| GgufError::Truncated(self.pos))?;
        let start = self.pos;
        self.take(len)?;
        Ok(GgufStr {
            start: start as u64,
            len: len as u64,
        })
    }
    /// Read a counted string and copy it (keys and tensor names only).
    fn str(&mut self) -> Result<String, GgufError> {
        let span = self.str_span()?;
        Ok(String::from_utf8_lossy(span_bytes(self.b, span)).into_owned())
    }
    /// Validate a string array and record where it starts instead of storing
    /// one span per element.
    ///
    /// Every length prefix and payload is bounds-checked here, so a truncated
    /// or forged array is still rejected at parse time. Nothing is allocated.
    fn str_arr(&mut self, count: u64) -> Result<StrArr, GgufError> {
        let start = self.pos;
        for _ in 0..count {
            let len = usize::try_from(self.u64()?).map_err(|_| GgufError::Truncated(self.pos))?;
            self.take(len)?;
        }
        Ok(StrArr {
            start: start as u64,
            count,
        })
    }

    /// Validate a fixed-width scalar array and record where it starts.
    ///
    /// The whole payload is one bounds check, so this is O(1) and allocates
    /// nothing: a forged count either overflows the byte size or runs past the
    /// end of the file.
    fn num_arr(&mut self, elem_type: u32, count: u64) -> Result<NumArr, GgufError> {
        let size = elem_size(elem_type).ok_or(GgufError::UnknownArrayElemType(elem_type))?;
        let bytes = usize::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(size))
            .ok_or(GgufError::Truncated(self.pos))?;
        let start = self.pos;
        self.take(bytes)?;
        Ok(NumArr {
            start: start as u64,
            count,
            elem_type,
        })
    }
}

impl GgufFile {
    /// Open and index a GGUF file: mmaps it, parses metadata and the tensor table.
    ///
    /// Metadata strings are not copied: they are kept as spans into the map and
    /// resolved through [`Self::str_val`] / [`Self::meta_str`].
    ///
    /// # Errors
    ///
    /// `BadMagic`/`Version` on wrong files, `Truncated`/`UnknownType`/`Unaligned`/
    /// `UnknownMetaType`/`UnknownArrayElemType`/`InvalidAlignment` on malformed
    /// contents, `DuplicateTensor`/`DuplicateKey` on repeated names or keys, `Io`
    /// on filesystem failures.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let mmap = unsafe { Mmap::map(&File::open(path)?)? };
        Self::parse(GgufBytes::Mmap(mmap))
    }

    /// Index a GGUF already in memory (unit tests, embedded checkpoints).
    ///
    /// # Errors
    ///
    /// Same as [`Self::open`], minus `Io`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        Self::parse(GgufBytes::Owned(bytes))
    }

    fn parse(backing: GgufBytes) -> Result<Self, GgufError> {
        let file_len = backing.len();
        let mut r = Reader {
            b: &backing,
            pos: 0,
        };
        if r.take(4)? != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let ver = r.u32()?;
        if ver != 3 {
            return Err(GgufError::Version(ver));
        }
        let n_tensors = usize::try_from(r.u64()?).map_err(|_| GgufError::Truncated(r.pos))?;
        let n_kv = usize::try_from(r.u64()?).map_err(|_| GgufError::Truncated(r.pos))?;
        // Both counts are attacker-controlled and size the maps built next.
        // Reject absurd ones outright so a forged header returns an error
        // instead of asking the allocator for gigabytes.
        if n_tensors > MAX_TENSORS {
            return Err(GgufError::InvalidValue(format!(
                "header claims {n_tensors} tensors, max {MAX_TENSORS}"
            )));
        }
        if n_kv > MAX_KV {
            return Err(GgufError::InvalidValue(format!(
                "header claims {n_kv} metadata entries, max {MAX_KV}"
            )));
        }
        let meta = Self::read_meta(&mut r, n_kv)?;
        let tensor_list = Self::read_tensors(&mut r, n_tensors)?;

        let align = alignment(&meta)?;
        let data_start = (r.pos as u64)
            .checked_add(align - 1)
            .ok_or_else(|| GgufError::SizeOverflow("tensor data alignment".to_owned()))?
            / align
            * align;
        if data_start > file_len as u64 {
            return Err(GgufError::Truncated(r.pos));
        }
        let tensors = Self::index_tensors(tensor_list, data_start, file_len)?;
        Ok(GgufFile {
            mmap: backing,
            meta,
            tensors,
            data_start,
        })
    }

    /// Read `n_kv` metadata entries into a map.
    fn read_meta(r: &mut Reader, n_kv: usize) -> Result<HashMap<String, MetaValue>, GgufError> {
        // Do not preallocate the claimed count: every KV entry needs at least a
        // string length, type tag, and scalar payload, and one map slot is
        // `size_of::<(String, MetaValue)>()` bytes, so a truncated small file
        // cannot legitimately contain many entries.
        let mut meta = HashMap::with_capacity(sane_cap(
            n_kv,
            r.b.len().saturating_sub(r.pos),
            std::mem::size_of::<(String, MetaValue)>(),
        ));
        for _ in 0..n_kv {
            let key = r.str()?;
            let value = Self::value(r)?;
            // Single lookup: `entry` reaches the slot once instead of hashing the
            // key twice with `contains_key` + `insert`.
            match meta.entry(key) {
                Entry::Occupied(e) => return Err(GgufError::DuplicateKey(e.key().clone())),
                Entry::Vacant(slot) => {
                    slot.insert(value);
                }
            }
        }
        Ok(meta)
    }

    /// Read `n_tensors` tensor table entries.
    fn read_tensors(r: &mut Reader, n_tensors: usize) -> Result<Vec<TensorInfo>, GgufError> {
        let mut tensor_list = Vec::with_capacity(sane_cap(
            n_tensors,
            r.b.len().saturating_sub(r.pos),
            std::mem::size_of::<TensorInfo>(),
        ));
        for _ in 0..n_tensors {
            let name = r.str()?;
            let n_dims = r.u32()? as usize;
            // ggml tensors are 1..=4-D; a forged 2^31-dim tensor would size a
            // 17 GB `dims` vector before its first element was even read.
            if n_dims > MAX_DIMS {
                return Err(GgufError::InvalidValue(format!(
                    "tensor {name} claims {n_dims} dims, max {MAX_DIMS}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let Some((blk, bpb)) = type_block(ggml_type) else {
                return Err(GgufError::UnknownType(ggml_type));
            };
            let elems = dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| GgufError::SizeOverflow(format!("tensor {name} element count")))?;
            if !elems.is_multiple_of(blk) {
                return Err(GgufError::Unaligned(name));
            }
            let nbytes = (elems / blk)
                .checked_mul(bpb)
                .ok_or_else(|| GgufError::SizeOverflow(format!("tensor {name} byte size")))?;
            tensor_list.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                nbytes,
            });
        }
        Ok(tensor_list)
    }

    /// Build the name index, rejecting duplicate names and data ranges that
    /// run past the end of the file.
    fn index_tensors(
        tensor_list: Vec<TensorInfo>,
        data_start: u64,
        file_len: usize,
    ) -> Result<HashMap<String, TensorInfo>, GgufError> {
        let mut tensors = HashMap::with_capacity(tensor_list.len());
        for t in tensor_list {
            let rel_end = t
                .offset
                .checked_add(t.nbytes)
                .ok_or_else(|| GgufError::SizeOverflow(format!("tensor {} data range", t.name)))?;
            let abs_end = data_start
                .checked_add(rel_end)
                .ok_or_else(|| GgufError::SizeOverflow(format!("tensor {} data range", t.name)))?;
            if abs_end > file_len as u64 {
                return Err(GgufError::TensorOutOfBounds(t.name));
            }
            // One clone: the map key and the struct field are separate owners.
            match tensors.entry(t.name.clone()) {
                Entry::Occupied(e) => return Err(GgufError::DuplicateTensor(e.key().clone())),
                Entry::Vacant(slot) => {
                    slot.insert(t);
                }
            }
        }
        Ok(tensors)
    }

    /// The whole file's bytes (`&g.mmap[..]` without going through `mmap`).
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Resolve a metadata string span, borrowing when the bytes are valid UTF-8.
    ///
    /// Spans outside the backing bytes resolve to `""`; the parser never
    /// produces one.
    #[must_use]
    pub fn str_val(&self, s: GgufStr) -> Cow<'_, str> {
        let bytes = self.bytes_of(s);
        match std::str::from_utf8(bytes) {
            Ok(v) => Cow::Borrowed(v),
            Err(_) => String::from_utf8_lossy(bytes),
        }
    }

    /// A scalar string metadata value.
    #[must_use]
    pub fn meta_str(&self, key: &str) -> Option<Cow<'_, str>> {
        match self.meta.get(key)? {
            MetaValue::Str(s) => Some(self.str_val(*s)),
            _ => None,
        }
    }

    /// A homogeneous string array metadata value, unresolved.
    ///
    /// The array is not materialised: walk it with [`Self::str_arr_iter`] (or
    /// [`Self::meta_str_arr_iter`]) and resolve entries with [`Self::str_val`].
    #[must_use]
    pub fn meta_str_arr(&self, key: &str) -> Option<StrArr> {
        match self.meta.get(key)? {
            MetaValue::StrArr(a) => Some(*a),
            _ => None,
        }
    }

    /// Iterate the spans of a [`StrArr`] without materialising them.
    #[must_use]
    pub fn str_arr_iter(&self, arr: StrArr) -> GgufStrIter<'_> {
        GgufStrIter::new(&self.mmap, arr)
    }

    /// Iterate a homogeneous string array metadata value in place.
    #[must_use]
    pub fn meta_str_arr_iter(&self, key: &str) -> Option<GgufStrIter<'_>> {
        Some(self.str_arr_iter(self.meta_str_arr(key)?))
    }

    /// A homogeneous fixed-width array metadata value, unresolved.
    ///
    /// Nothing is decoded here: the span was validated by the parser, so the
    /// call is free. Read elements with [`Self::num_arr_scalar`],
    /// [`Self::num_arr_get_u64`] or [`Self::num_arr_get_bool`].
    #[must_use]
    pub fn meta_num_arr(&self, key: &str) -> Option<NumArr> {
        match self.meta.get(key)? {
            MetaValue::NumArr(a) => Some(*a),
            _ => None,
        }
    }

    /// Number of elements in a [`NumArr`], zero for a span outside the map.
    #[must_use]
    pub fn num_arr_len(&self, arr: NumArr) -> usize {
        match arr.elem_size() {
            Some(size) if size != 0 => {
                let bytes = usize::try_from(arr.start)
                    .ok()
                    .and_then(|s| self.mmap.len().checked_sub(s))
                    .unwrap_or(0);
                arr.len().min(bytes / size)
            }
            _ => 0,
        }
    }

    /// Element `i` of a [`NumArr`] as the scalar [`MetaValue`] it encodes.
    ///
    /// Returns `None` when `i` is past the end, when the element type has no
    /// fixed width, or when the span falls outside the backing bytes (the
    /// parser rejects such files, so this only guards hand-built `NumArr`s).
    #[must_use]
    pub fn num_arr_scalar(&self, arr: NumArr, i: usize) -> Option<MetaValue> {
        let elem = arr_elem(&self.mmap, arr, i)?;
        Some(match arr.elem_type {
            0 => MetaValue::U8(elem[0]),
            1 => MetaValue::I8(i8::from_ne_bytes([elem[0]])),
            2 => MetaValue::U16(u16::from_le_bytes(fixed(elem))),
            3 => MetaValue::I16(i16::from_le_bytes(fixed(elem))),
            4 => MetaValue::U32(u32::from_le_bytes(fixed(elem))),
            5 => MetaValue::I32(i32::from_le_bytes(fixed(elem))),
            6 => MetaValue::F32(f32::from_le_bytes(fixed(elem))),
            7 => MetaValue::Bool(elem[0] != 0),
            10 => MetaValue::U64(u64::from_le_bytes(fixed(elem))),
            11 => MetaValue::I64(i64::from_le_bytes(fixed(elem))),
            12 => MetaValue::F64(f64::from_le_bytes(fixed(elem))),
            _ => return None,
        })
    }

    /// Element `i` of a [`NumArr`] as a `u64`.
    ///
    /// Integer element types only; a negative signed element yields `None`.
    #[must_use]
    pub fn num_arr_get_u64(&self, arr: NumArr, i: usize) -> Option<u64> {
        match self.num_arr_scalar(arr, i)? {
            MetaValue::U8(x) => Some(u64::from(x)),
            MetaValue::U16(x) => Some(u64::from(x)),
            MetaValue::U32(x) => Some(u64::from(x)),
            MetaValue::U64(x) => Some(x),
            MetaValue::I8(x) => u64::try_from(x).ok(),
            MetaValue::I16(x) => u64::try_from(x).ok(),
            MetaValue::I32(x) => u64::try_from(x).ok(),
            MetaValue::I64(x) => u64::try_from(x).ok(),
            _ => None,
        }
    }

    /// Element `i` of a [`NumArr`] as a `bool` (a `bool` array only).
    #[must_use]
    pub fn num_arr_get_bool(&self, arr: NumArr, i: usize) -> Option<bool> {
        match self.num_arr_scalar(arr, i)? {
            MetaValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    fn bytes_of(&self, s: GgufStr) -> &[u8] {
        span_bytes(&self.mmap, s)
    }

    fn value(r: &mut Reader) -> Result<MetaValue, GgufError> {
        let tag = r.u32()?;
        if tag != 9 {
            return Self::scalar(r, tag);
        }
        let elem_ty = r.u32()?;
        let count = r.u64()?;
        if elem_ty == 8 {
            // Validated in place: no per-element span is stored.
            return Ok(MetaValue::StrArr(r.str_arr(count)?));
        }
        // Fixed-width elements are validated as one span: O(1), no allocation,
        // however many entries the array claims.
        Ok(MetaValue::NumArr(r.num_arr(elem_ty, count)?))
    }

    fn scalar(r: &mut Reader, ty: u32) -> Result<MetaValue, GgufError> {
        Ok(match ty {
            0 => MetaValue::U8(r.u8()?),
            1 => MetaValue::I8(i8::from_ne_bytes(
                r.take(1)?.try_into().expect("1-byte slice"),
            )),
            2 => MetaValue::U16(u16::from_le_bytes(
                r.take(2)?.try_into().expect("fixed-width slice"),
            )),
            3 => MetaValue::I16(i16::from_le_bytes(
                r.take(2)?.try_into().expect("fixed-width slice"),
            )),
            4 => MetaValue::U32(r.u32()?),
            5 => MetaValue::I32(r.i32()?),
            6 => MetaValue::F32(f32::from_le_bytes(
                r.take(4)?.try_into().expect("fixed-width slice"),
            )),
            7 => MetaValue::Bool(r.u8()? != 0),
            8 => MetaValue::Str(r.str_span()?),
            10 => MetaValue::U64(r.u64()?),
            11 => MetaValue::I64(i64::from_le_bytes(
                r.take(8)?.try_into().expect("fixed-width slice"),
            )),
            12 => MetaValue::F64(f64::from_le_bytes(
                r.take(8)?.try_into().expect("fixed-width slice"),
            )),
            t => return Err(GgufError::UnknownMetaType(t)),
        })
    }
}

/// Bytes addressed by a span, or `&[]` when it is outside `b` (the parser
/// never produces such a span, but a hand-built `GgufStr` can).
fn span_bytes(b: &[u8], s: GgufStr) -> &[u8] {
    let Some(end) = s.start.checked_add(s.len) else {
        return &[];
    };
    let (Ok(start), Ok(end)) = (usize::try_from(s.start), usize::try_from(end)) else {
        return &[];
    };
    b.get(start..end).unwrap_or_default()
}

/// Byte width of a fixed-width GGUF scalar tag, `None` for strings and arrays.
fn elem_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1,    // u8, i8, bool
        2 | 3 => 2,        // u16, i16
        4..=6 => 4,        // u32, i32, f32
        10..=12 => 8,      // u64, i64, f64
        _ => return None,
    })
}

/// The `elem_size`-byte element `i` of `arr` inside `b`, if it is in range.
fn arr_elem(b: &[u8], arr: NumArr, i: usize) -> Option<&[u8]> {
    let size = arr.elem_size()?;
    if i >= arr.len() {
        return None;
    }
    let off = i.checked_mul(size)?;
    let start = usize::try_from(arr.start).ok()?.checked_add(off)?;
    b.get(start..start.checked_add(size)?)
}

/// A fixed-width slice as an array for `from_le_bytes`.
fn fixed<const N: usize>(b: &[u8]) -> [u8; N] {
    b.try_into().expect("element span is elem_size wide")
}

/// Clamp an attacker-supplied element count to what the remaining bytes could
/// possibly hold, so a forged length cannot force a huge allocation.
fn sane_cap(claimed: usize, remaining: usize, min_entry: usize) -> usize {
    claimed.min(remaining / min_entry.max(1) + 1)
}

/// Human-readable type name for an alignment error message.
fn meta_type_name(v: &MetaValue) -> &'static str {
    match v {
        MetaValue::U8(_) => "u8",
        MetaValue::I8(_) => "i8",
        MetaValue::U16(_) => "u16",
        MetaValue::I16(_) => "i16",
        MetaValue::U32(_) => "u32",
        MetaValue::I32(_) => "i32",
        MetaValue::F32(_) => "f32",
        MetaValue::U64(_) => "u64",
        MetaValue::I64(_) => "i64",
        MetaValue::F64(_) => "f64",
        MetaValue::Bool(_) => "bool",
        MetaValue::Str(_) => "string",
        MetaValue::NumArr(_) => "numeric array",
        MetaValue::StrArr(_) => "string array",
    }
}

/// `general.alignment` from metadata (default 32). GGUF requires an integer
/// power of two up to 1 MiB; anything else is rejected rather than silently
/// padded, because a guessed alignment silently corrupts every tensor offset.
fn alignment(meta: &HashMap<String, MetaValue>) -> Result<u64, GgufError> {
    let Some(v) = meta.get("general.alignment") else {
        return Ok(32);
    };
    let align = match v {
        MetaValue::U8(x) => u64::from(*x),
        MetaValue::I8(x) => u64::try_from(*x).map_err(|_| {
            GgufError::InvalidAlignment(format!("i8 {x} is negative"))
        })?,
        MetaValue::U16(x) => u64::from(*x),
        MetaValue::I16(x) => u64::try_from(*x).map_err(|_| {
            GgufError::InvalidAlignment(format!("i16 {x} is negative"))
        })?,
        MetaValue::U32(x) => u64::from(*x),
        MetaValue::I32(x) => u64::try_from(*x).map_err(|_| {
            GgufError::InvalidAlignment(format!("i32 {x} is negative"))
        })?,
        MetaValue::U64(x) => *x,
        MetaValue::I64(x) => u64::try_from(*x).map_err(|_| {
            GgufError::InvalidAlignment(format!("i64 {x} is negative"))
        })?,
        // A float/bool/string alignment is unusable: the data start would be a
        // guess, so fail loudly instead of falling back to 32.
        other => {
            return Err(GgufError::InvalidAlignment(format!(
                "{} is not an integer",
                meta_type_name(other)
            )))
        }
    };
    if align == 0 || !align.is_power_of_two() || align > (1 << 20) {
        return Err(GgufError::InvalidAlignment(format!(
            "{align}: must be a power of two below 1 MiB"
        )));
    }
    Ok(align)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn gguf_with_tensor(dims: &[u64], ggml_type: u32, offset: u64, data: &[u8]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut out, "x");
        out.extend_from_slice(
            &u32::try_from(dims.len())
                .expect("dims fit u32")
                .to_le_bytes(),
        );
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ggml_type.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(data);
        out
    }

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("inkwell-gguf-test-{name}-{}", std::process::id()));
        std::fs::write(&path, bytes).expect("write test gguf");
        path
    }

    /// GGUF with an optional `general.alignment` KV and one 1-element F32
    /// tensor per name, its data placed at the declared alignment.
    fn gguf_aligned(alignment: Option<u32>, names: &[&str]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(u64::from(alignment.is_some())).to_le_bytes());
        if let Some(a) = alignment {
            push_str(&mut out, "general.alignment");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        for name in names {
            push_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        let pad_to = match alignment {
            Some(a) if a.is_power_of_two() => u64::from(a),
            _ => 32,
        };
        let pad = (pad_to - out.len() as u64 % pad_to) % pad_to;
        out.resize(out.len() + usize::try_from(pad).expect("pad fits usize"), 0);
        out.extend_from_slice(&0f32.to_le_bytes());
        out
    }

    /// GGUF with a single metadata entry carrying an arbitrary type tag.
    fn gguf_with_meta_tag(tag: u32, elem_tag: Option<u32>) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut out, "k");
        out.extend_from_slice(&tag.to_le_bytes());
        if let Some(e) = elem_tag {
            out.extend_from_slice(&e.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        out
    }

    /// Padded GGUF with no tensors and the given metadata entries.
    fn gguf_with_meta(entries: &[(&str, TestMeta)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, value) in entries {
            push_str(&mut out, key);
            match value {
                TestMeta::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut out, s);
                }
                TestMeta::StrArr(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in *items {
                        push_str(&mut out, s);
                    }
                }
                TestMeta::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestMeta::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                TestMeta::I32Arr(xs) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                TestMeta::BoolArr(xs) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for b in xs {
                        out.push(u8::from(*b));
                    }
                }
            }
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out
    }

    enum TestMeta {
        Str(&'static str),
        StrArr(&'static [&'static str]),
        F32(f32),
        Bool(bool),
        I32Arr(Vec<i32>),
        BoolArr(Vec<bool>),
    }

    fn from_bytes(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        GgufFile::from_bytes(bytes.to_vec())
    }

    /// GGUF header claiming `n_tensors` tensors and `n_kv` metadata entries,
    /// with no payload at all.
    fn gguf_forged_counts(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&n_tensors.to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out
    }

    /// GGUF with one tensor named `x` declaring `n_dims` dimensions.
    fn gguf_with_ndims(n_dims: u32, dims: &[u64]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut out, "x");
        out.extend_from_slice(&n_dims.to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&0f32.to_le_bytes());
        out
    }

    #[test]
    fn honours_custom_alignment() {
        for align in [32u32, 64, 4096] {
            let bytes = gguf_aligned(Some(align), &["x"]);
            let data_expected = u64::try_from(bytes.len() - 4).expect("fits u64");
            let g = from_bytes(&bytes).expect("valid gguf");
            assert_eq!(g.data_start, data_expected, "alignment {align}");
            assert!(g.data_start.is_multiple_of(u64::from(align)));
            assert_eq!(g.tensors["x"].nbytes, 4);
        }
    }

    #[test]
    fn rejects_invalid_alignment() {
        for align in [0u32, 3, 100, 1 << 21] {
            let bytes = gguf_aligned(Some(align), &["x"]);
            let err = from_bytes(&bytes).expect_err("invalid alignment must be rejected");
            assert!(
                matches!(err, GgufError::InvalidAlignment(_)),
                "alignment {align}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_non_integer_alignment() {
        // A float/bool/string alignment carries no usable byte count: falling
        // back to 32 would silently misplace every tensor.
        for meta in [
            TestMeta::F32(32.0),
            TestMeta::Bool(true),
            TestMeta::Str("32"),
            TestMeta::I32Arr(vec![32]),
        ] {
            let bytes = gguf_with_meta(&[("general.alignment", meta)]);
            let err = from_bytes(&bytes).expect_err("non-integer alignment must be rejected");
            assert!(matches!(err, GgufError::InvalidAlignment(_)), "{err:?}");
            assert!(err.to_string().contains("general.alignment"), "{err}");
        }
        // An integer alignment in any integer tag is still accepted.
        for align in [16u32, 32, 4096] {
            let g = from_bytes(&gguf_aligned(Some(align), &["x"])).expect("integer alignment");
            assert!(g.data_start.is_multiple_of(u64::from(align)));
        }
    }

    #[test]
    fn rejects_forged_header_counts() {
        // Counts past the hard cap fail on the header check, not on the
        // allocator: 2^40 tensors would otherwise reserve terabytes.
        for (n_tensors, n_kv) in [
            (1u64 << 40, 0),
            (1u64 << 21, 0),
            (u64::MAX, 0),
            (0, 1u64 << 40),
            (0, 1u64 << 21),
            (0, u64::MAX),
        ] {
            let err = from_bytes(&gguf_forged_counts(n_tensors, n_kv))
                .expect_err("forged header counts must be rejected");
            assert!(
                matches!(err, GgufError::InvalidValue(_)),
                "{n_tensors}/{n_kv}: {err:?}"
            );
        }
        // Counts under the cap but larger than the file: the preallocation is
        // capped by the remaining bytes, so the parse fails on truncation.
        for (n_tensors, n_kv) in [(1_000_000u64, 0), (0, 1_000_000u64)] {
            let err = from_bytes(&gguf_forged_counts(n_tensors, n_kv))
                .expect_err("counts with no payload must be rejected");
            assert!(
                matches!(err, GgufError::Truncated(_)),
                "{n_tensors}/{n_kv}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_forged_dimension_count() {
        // `n_dims` is a u32 the tensor table can claim freely; unbounded it
        // sizes a 34 GB `Vec<u64>` before the first dimension is read.
        for n_dims in [9u32, 64, 1_000_000, u32::MAX] {
            let err = from_bytes(&gguf_with_ndims(n_dims, &[1, 1]))
                .expect_err("forged n_dims must be rejected");
            assert!(
                matches!(err, GgufError::InvalidValue(_)),
                "n_dims {n_dims}: {err:?}"
            );
        }
        // The cap itself is still accepted.
        let g = from_bytes(&gguf_with_ndims(8, &[1; 8])).expect("8 dims is legal");
        assert_eq!(g.tensors["x"].dims.len(), 8);
    }

    #[test]
    fn num_arr_is_zero_copy_and_reads_in_place() {
        let types: Vec<i32> = vec![1, -2, 3, 0];
        let pattern = [true, false, true, true];
        let bytes = gguf_with_meta(&[
            ("tokenizer.ggml.token_type", TestMeta::I32Arr(types.clone())),
            (
                "inkling2_loop.attention.sliding_window_pattern",
                TestMeta::BoolArr(pattern.to_vec()),
            ),
        ]);
        let g = from_bytes(&bytes).expect("valid gguf");

        let arr = g.meta_num_arr("tokenizer.ggml.token_type").expect("i32 arr");
        assert_eq!(arr.len(), types.len());
        assert!(!arr.is_empty());
        assert_eq!(arr.elem_type, 5, "i32 tag");
        assert_eq!(arr.elem_size(), Some(4));
        assert_eq!(g.num_arr_len(arr), types.len());
        for (i, want) in types.iter().enumerate() {
            assert_eq!(g.num_arr_scalar(arr, i), Some(MetaValue::I32(*want)));
        }
        assert_eq!(g.num_arr_get_u64(arr, 0), Some(1));
        assert_eq!(g.num_arr_get_u64(arr, 1), None, "negative i32 is not a u64");
        assert_eq!(g.num_arr_get_u64(arr, 2), Some(3));
        assert_eq!(g.num_arr_scalar(arr, types.len()), None, "past the end");
        assert_eq!(g.num_arr_get_bool(arr, 0), None, "i32 is not bool");
        // the elements are read straight out of the backing buffer: no copy
        let off = usize::try_from(arr.start).expect("offset fits usize");
        assert_eq!(&g.bytes()[off..off + 4], &1i32.to_le_bytes());

        let bools = g
            .meta_num_arr("inkling2_loop.attention.sliding_window_pattern")
            .expect("bool arr");
        assert_eq!(bools.elem_type, 7);
        assert_eq!(bools.elem_size(), Some(1));
        for (i, want) in pattern.iter().enumerate() {
            assert_eq!(g.num_arr_get_bool(bools, i), Some(*want));
        }
        assert_eq!(g.num_arr_get_bool(bools, pattern.len()), None);
        assert_eq!(g.num_arr_get_u64(bools, 0), None, "bool is not an integer");
        // arrays are not scalars and not string arrays
        assert!(g.meta_str("tokenizer.ggml.token_type").is_none());
        assert!(g.meta_str_arr("tokenizer.ggml.token_type").is_none());
        assert!(g.meta_num_arr("general.absent").is_none());
    }

    #[test]
    fn num_arr_len_clamps_to_the_backing_bytes() {
        let g = from_bytes(&gguf_with_meta(&[("k", TestMeta::I32Arr(vec![1, 2]))]))
            .expect("valid gguf");
        let arr = g.meta_num_arr("k").expect("i32 arr");
        assert_eq!(g.num_arr_len(arr), 2);
        // a hand-built array whose span runs past the file reports only the
        // elements it can actually address
        let past = NumArr {
            start: u64::try_from(g.bytes().len() - 4).expect("fits u64"),
            count: 4,
            elem_type: 5,
        };
        assert_eq!(g.num_arr_len(past), 1);
        assert_eq!(g.num_arr_scalar(past, 1), None);
        let outside = NumArr {
            start: u64::MAX,
            count: 4,
            elem_type: 5,
        };
        assert_eq!(g.num_arr_len(outside), 0);
        assert_eq!(g.num_arr_scalar(outside, 0), None);
        // an element type with no fixed width never yields an element
        let strish = NumArr {
            start: 0,
            count: 4,
            elem_type: 8,
        };
        assert_eq!(g.num_arr_len(strish), 0);
        assert_eq!(g.num_arr_scalar(strish, 0), None);
    }

    #[test]
    fn rejects_truncated_scalar_array() {
        // count 3 of u32 but only two elements follow the header
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut bytes, "k");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&4u32.to_le_bytes()); // of u32
        bytes.extend_from_slice(&3u64.to_le_bytes()); // count
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        let err = from_bytes(&bytes).expect_err("truncated scalar array must be rejected");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");

        // a forged count whose byte size overflows `usize`
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut bytes, "k");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&12u32.to_le_bytes()); // f64: 8 bytes each
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        let err = from_bytes(&bytes).expect_err("overflowing array size must be rejected");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");
    }

    #[test]
    fn rejects_unknown_metadata_type() {
        let err = from_bytes(&gguf_with_meta_tag(99, None))
            .expect_err("unknown scalar tag must be rejected");
        assert!(matches!(err, GgufError::UnknownMetaType(99)), "{err:?}");
    }

    #[test]
    fn rejects_unknown_array_element_type() {
        let err = from_bytes(&gguf_with_meta_tag(9, Some(99)))
            .expect_err("unknown array element tag must be rejected");
        assert!(
            matches!(err, GgufError::UnknownArrayElemType(99)),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_duplicate_tensor_names() {
        let err = from_bytes(&gguf_aligned(None, &["x", "x"]))
            .expect_err("duplicate tensor name must be rejected");
        assert!(
            matches!(err, GgufError::DuplicateTensor(ref n) if n == "x"),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_duplicate_metadata_keys() {
        let bytes = gguf_with_meta(&[
            ("general.name", TestMeta::Str("a")),
            ("general.name", TestMeta::Str("b")),
        ]);
        let err = from_bytes(&bytes).expect_err("duplicate key must be rejected");
        assert!(
            matches!(err, GgufError::DuplicateKey(ref k) if k == "general.name"),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let bytes = b"NOPE\x03\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0".to_vec();
        let err = from_bytes(&bytes).expect_err("bad magic must be rejected");
        assert!(matches!(err, GgufError::BadMagic), "{err:?}");
    }

    #[test]
    fn rejects_unsupported_version() {
        for ver in [0u32, 1, 2, 4] {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend_from_slice(&ver.to_le_bytes());
            bytes.extend_from_slice(&[0u8; 16]);
            let err = from_bytes(&bytes).expect_err("version must be rejected");
            assert!(matches!(err, GgufError::Version(v) if v == ver), "{err:?}");
        }
    }

    #[test]
    fn rejects_truncated_header_and_kv() {
        // header cut inside the tensor/kv counts
        let err = from_bytes(b"GGUF\x03\0\0\0").expect_err("short header");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");

        // a KV whose string length runs past the end of the file
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&64u64.to_le_bytes());
        bytes.extend_from_slice(b"short");
        let err = from_bytes(&bytes).expect_err("short kv");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");

        // a KV array claiming more elements than the file can hold
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut bytes, "k");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        let err = from_bytes(&bytes).expect_err("short array");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");
    }

    #[test]
    fn rejects_truncated_string_array_payload() {
        // one good element, then a length prefix that runs past the end: the
        // zero-alloc validation scan must catch it at parse time
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut bytes, "k");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&8u32.to_le_bytes()); // of strings
        bytes.extend_from_slice(&2u64.to_le_bytes()); // count
        push_str(&mut bytes, "ok");
        bytes.extend_from_slice(&64u64.to_le_bytes()); // length past EOF
        let err = from_bytes(&bytes).expect_err("truncated string array must be rejected");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");
    }

    #[test]
    fn rejects_tensor_element_count_overflow() {
        let bytes = gguf_with_tensor(&[u64::MAX, u64::MAX], 0, 0, &[]);
        let err = from_bytes(&bytes)
            .expect_err("overflowing tensor dimensions must be rejected");
        assert!(matches!(err, GgufError::SizeOverflow(_)));
    }

    #[test]
    fn rejects_tensor_offset_plus_nbytes_overflow() {
        let bytes = gguf_with_tensor(&[1], 0, u64::MAX - 1, &[0u8; 64]);
        let err = from_bytes(&bytes)
            .expect_err("offset + nbytes overflow must be rejected");
        assert!(matches!(err, GgufError::SizeOverflow(_)), "{err:?}");
    }

    #[test]
    fn rejects_tensor_data_past_end_of_file() {
        let bytes = gguf_with_tensor(&[1024], 0, 0, &[]);
        let err = from_bytes(&bytes)
            .expect_err("tensor outside file must be rejected");
        assert!(matches!(err, GgufError::TensorOutOfBounds(_)));
    }

    #[test]
    fn rejects_data_start_past_end_of_file() {
        // 24-byte header with no padding: the aligned data start (32) is past
        // the end of the file.
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let err = from_bytes(&bytes).expect_err("data_start past end");
        assert!(matches!(err, GgufError::Truncated(_)), "{err:?}");
    }

    #[test]
    fn str_arr_is_zero_copy_and_resolves_in_place() {
        let tokens: &[&str] = &["<unk>", "hello", " wörld", "!"];
        let bytes = gguf_with_meta(&[
            ("general.name", TestMeta::Str("inkling")),
            ("tokenizer.ggml.tokens", TestMeta::StrArr(tokens)),
        ]);
        let g = from_bytes(&bytes).expect("valid gguf");

        assert_eq!(g.meta_str("general.name").as_deref(), Some("inkling"));
        let arr = g.meta_str_arr("tokenizer.ggml.tokens").expect("str arr");
        assert_eq!(arr.len(), tokens.len());
        assert!(!arr.is_empty());
        for (span, want) in g.str_arr_iter(arr).zip(tokens) {
            match g.str_val(span) {
                Cow::Borrowed(s) => assert_eq!(s, *want),
                Cow::Owned(s) => panic!("expected a borrowed slice, got {s:?}"),
            }
            // the span indexes straight into the backing buffer: no copy
            let off = usize::try_from(span.start).expect("offset fits usize");
            let end = off + usize::try_from(span.len).expect("len fits usize");
            assert_eq!(&g.bytes()[off..end], want.as_bytes());
        }
        // the lazy iterator yields the same spans as the array records
        let n = g
            .meta_str_arr_iter("tokenizer.ggml.tokens")
            .expect("str arr iter")
            .count();
        assert_eq!(n, tokens.len());
        assert_eq!(g.meta_str_arr("tokenizer.ggml.tokens").unwrap_or_default().len(), n);
        assert_eq!(g.meta_str("tokenizer.ggml.tokens"), None, "arrays are not scalars");
        assert_eq!(g.bytes().len(), bytes.len());
    }

    #[test]
    fn accepts_minimal_valid_tensor() {
        // exercise the mmap backing as well as the owned one
        let bytes = gguf_with_tensor(&[1], 0, 0, &0f32.to_le_bytes());
        let path = write_tmp("valid", &bytes);
        let g = GgufFile::open(&path).expect("valid gguf");
        assert_eq!(g.tensors["x"].nbytes, 4);
        assert!(matches!(g.mmap, GgufBytes::Mmap(_)));
        assert_eq!(g.bytes().len(), bytes.len());
        let _ = std::fs::remove_file(path);

        let g = from_bytes(&bytes).expect("valid gguf");
        assert!(matches!(g.mmap, GgufBytes::Owned(_)));
        assert_eq!(g.tensors["x"].nbytes, 4);
        let data = usize::try_from(g.data_start).expect("data start fits usize");
        assert_eq!(&g.mmap[data..], &0f32.to_le_bytes());
    }
}

/// Allocation accounting for the startup benchmark: opening a big tokenizer
/// GGUF must not allocate per metadata string.
#[cfg(test)]
mod alloc_bench {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static BYTES: AtomicUsize = AtomicUsize::new(0);

    struct Counting;

    // SAFETY: every method forwards to `System`, which is a correct allocator;
    // the counters are bookkeeping only.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size, Ordering::Relaxed);
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    #[test]
    #[ignore = "benchmark; run alone so no other test allocates while counting"]
    fn bench_open_allocations() {
        const MODEL: &str = "/home/ash/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf";
        if !std::path::Path::new(MODEL).is_file() {
            println!("BENCH alloc: {MODEL} absent, skipped");
            return;
        }
        ALLOCS.store(0, Ordering::Relaxed);
        BYTES.store(0, Ordering::Relaxed);
        let g = GgufFile::open(MODEL).expect("open model");
        let allocs = ALLOCS.load(Ordering::Relaxed);
        let bytes = BYTES.load(Ordering::Relaxed);
        let n_tokens = g.meta_str_arr("tokenizer.ggml.tokens").unwrap_or_default().len();
        let n_merges = g.meta_str_arr("tokenizer.ggml.merges").unwrap_or_default().len();
        let token_type = g.meta_num_arr("tokenizer.ggml.token_type");
        println!(
            "BENCH alloc: open = {allocs} allocations / {} KiB requested \
             ({n_tokens} tokens + {n_merges} merges + {} token types in metadata, {} tensors)",
            bytes >> 10,
            token_type.map_or(0, |a| g.num_arr_len(a)),
            g.tensors.len()
        );
        assert!(g.data_start > 0);
    }
}
