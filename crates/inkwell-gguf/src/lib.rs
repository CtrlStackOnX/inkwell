//! GGUF v3 reader: metadata + tensor map over mmap. No deserialization copies.
//!
//! Metadata strings are kept as `GgufStr` spans `(start, len)` into the backing
//! bytes. Homogeneous string arrays (`tokenizer.ggml.tokens` = 200k entries,
//! `tokenizer.ggml.merges` = 424k entries) become a [`StrArr`]: start offset
//! plus count, resolved by [`GgufStrIter`] on demand. Opening a file allocates
//! nothing per metadata string, and a low-cost scan still rejects a truncated
//! or forged array before [`GgufFile::open`] returns.

use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;
use thiserror::Error;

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
    /// `general.alignment` is not a usable power of two
    #[error("invalid general.alignment {0}: must be a power of two below 1 MiB")]
    InvalidAlignment(u64),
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
#[derive(Debug, Clone)]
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
    /// homogeneous array of scalars
    Arr(Vec<MetaValue>),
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

        // Count fields are attacker-controlled when opening an untrusted
        // checkpoint. Do not preallocate their full claimed count: every KV
        // entry needs at least a string length, type tag, and scalar payload,
        // so a truncated small file cannot legitimately contain many entries.
        let mut meta = HashMap::with_capacity(sane_cap(n_kv, r.b.len().saturating_sub(r.pos), 12));
        for _ in 0..n_kv {
            let key = r.str()?;
            let value = Self::value(&mut r)?;
            if meta.contains_key(&key) {
                return Err(GgufError::DuplicateKey(key));
            }
            meta.insert(key, value);
        }

        let mut tensor_list =
            Vec::with_capacity(sane_cap(n_tensors, r.b.len().saturating_sub(r.pos), 32));
        for _ in 0..n_tensors {
            let name = r.str()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(sane_cap(n_dims, r.b.len().saturating_sub(r.pos), 8));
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
        let align = alignment(&meta)?;
        let pos = r.pos as u64;
        let data_start = pos
            .checked_add(align - 1)
            .ok_or_else(|| GgufError::SizeOverflow("tensor data alignment".to_owned()))?
            / align
            * align;
        if data_start > file_len as u64 {
            return Err(GgufError::Truncated(r.pos));
        }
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
            if tensors.contains_key(&t.name) {
                return Err(GgufError::DuplicateTensor(t.name));
            }
            tensors.insert(t.name.clone(), t);
        }
        Ok(GgufFile {
            mmap: backing,
            meta,
            tensors,
            data_start,
        })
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

    fn bytes_of(&self, s: GgufStr) -> &[u8] {
        span_bytes(&self.mmap, s)
    }

    fn value(r: &mut Reader) -> Result<MetaValue, GgufError> {
        let tag = r.u32()?;
        if tag != 9 {
            return Self::scalar(r, tag);
        }
        let elem_ty = r.u32()?;
        if !is_scalar_tag(elem_ty) {
            return Err(GgufError::UnknownArrayElemType(elem_ty));
        }
        let n = usize::try_from(r.u64()?).map_err(|_| GgufError::Truncated(r.pos))?;
        // Every scalar is at least one byte, every string at least its 8-byte
        // length prefix. Capping the reserve at the remaining file size keeps a
        // forged length from causing a huge allocation before the first bounds
        // check.
        let remaining = r.b.len().saturating_sub(r.pos);
        if elem_ty == 8 {
            // Validated in place: no per-element span is stored.
            let count = u64::try_from(n).map_err(|_| GgufError::Truncated(r.pos))?;
            return Ok(MetaValue::StrArr(r.str_arr(count)?));
        }
        let mut items = Vec::with_capacity(sane_cap(n, remaining, 1));
        for _ in 0..n {
            items.push(Self::scalar(r, elem_ty)?);
        }
        Ok(MetaValue::Arr(items))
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

/// Whether `ty` is a GGUF scalar metadata tag (arrays tag `9` excluded).
fn is_scalar_tag(ty: u32) -> bool {
    matches!(ty, 0..=8 | 10..=12)
}

/// Clamp an attacker-supplied element count to what the remaining bytes could
/// possibly hold, so a forged length cannot force a huge allocation.
fn sane_cap(claimed: usize, remaining: usize, min_entry: usize) -> usize {
    claimed.min(remaining / min_entry.max(1) + 1)
}

/// `general.alignment` from metadata (default 32). GGUF requires a power of
/// two up to 1 MiB; anything else is rejected rather than silently padded.
fn alignment(meta: &HashMap<String, MetaValue>) -> Result<u64, GgufError> {
    let Some(v) = meta.get("general.alignment") else {
        return Ok(32);
    };
    let align = match v {
        MetaValue::U8(x) => u64::from(*x),
        MetaValue::I8(x) => u64::try_from(*x).map_err(|_| GgufError::InvalidAlignment(0))?,
        MetaValue::U16(x) => u64::from(*x),
        MetaValue::I16(x) => u64::try_from(*x).map_err(|_| GgufError::InvalidAlignment(0))?,
        MetaValue::U32(x) => u64::from(*x),
        MetaValue::I32(x) => u64::try_from(*x).map_err(|_| GgufError::InvalidAlignment(0))?,
        MetaValue::U64(x) => *x,
        MetaValue::I64(x) => u64::try_from(*x).map_err(|_| GgufError::InvalidAlignment(0))?,
        // Non-integer alignment: keep the spec default.
        _ => return Ok(32),
    };
    if align == 0 || !align.is_power_of_two() || align > (1 << 20) {
        return Err(GgufError::InvalidAlignment(align));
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
    }

    fn from_bytes(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        GgufFile::from_bytes(bytes.to_vec())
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
        println!(
            "BENCH alloc: open = {allocs} allocations / {} KiB requested \
             ({n_tokens} tokens + {n_merges} merges in metadata, {} tensors)",
            bytes >> 10,
            g.tensors.len()
        );
        assert!(g.data_start > 0);
    }
}
