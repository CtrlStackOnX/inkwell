//! GGUF v3 reader: metadata + tensor map over mmap. No deserialization copies.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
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
    /// UTF-8 string
    Str(String),
    /// homogeneous array
    Arr(Vec<MetaValue>),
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

/// An opened GGUF file: mmap'd, metadata and tensor index parsed.
#[derive(Debug)]
pub struct GgufFile {
    /// shared memory map of the file
    pub mmap: Mmap,
    /// key-value metadata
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
    fn str(&mut self) -> Result<String, GgufError> {
        let n = usize::try_from(self.u64()?).map_err(|_| GgufError::Truncated(self.pos))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

impl GgufFile {
    /// Open and index a GGUF file: mmaps it, parses metadata and the tensor table.
    ///
    /// # Errors
    ///
    /// `BadMagic`/`Version` on wrong files, `Truncated`/`UnknownType`/`Unaligned`/
    /// `UnknownMetaType`/`UnknownArrayElemType`/`InvalidAlignment` on malformed
    /// contents, `DuplicateTensor` on repeated tensor names, `Io` on filesystem
    /// failures.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let mmap = unsafe { Mmap::map(&File::open(path)?)? };
        let mut r = Reader { b: &mmap, pos: 0 };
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
            meta.insert(key, Self::value(&mut r)?);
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
        if data_start > mmap.len() as u64 {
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
            if abs_end > mmap.len() as u64 {
                return Err(GgufError::TensorOutOfBounds(t.name));
            }
            let name = t.name.clone();
            if tensors.insert(name.clone(), t).is_some() {
                return Err(GgufError::DuplicateTensor(name));
            }
        }
        Ok(GgufFile {
            mmap,
            meta,
            tensors,
            data_start,
        })
    }

    fn value(r: &mut Reader) -> Result<MetaValue, GgufError> {
        let tag = r.u32()?;
        if tag == 9 {
            let elem_ty = r.u32()?;
            if !is_scalar_tag(elem_ty) {
                return Err(GgufError::UnknownArrayElemType(elem_ty));
            }
            let n = usize::try_from(r.u64()?).map_err(|_| GgufError::Truncated(r.pos))?;
            // Every scalar is at least one byte. Capping the reserve at the
            // remaining file size keeps a forged length from causing a huge
            // allocation before the first bounds check.
            let mut items = Vec::with_capacity(sane_cap(n, r.b.len().saturating_sub(r.pos), 1));
            for _ in 0..n {
                items.push(Self::scalar(r, elem_ty)?);
            }
            return Ok(MetaValue::Arr(items));
        }
        Self::scalar(r, tag)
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
            8 => MetaValue::Str(r.str()?),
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

    fn open_bytes(name: &str, bytes: &[u8]) -> Result<GgufFile, GgufError> {
        let path = write_tmp(name, bytes);
        let res = GgufFile::open(&path);
        let _ = std::fs::remove_file(path);
        res
    }

    #[test]
    fn honours_custom_alignment() {
        for align in [32u32, 64, 4096] {
            let bytes = gguf_aligned(Some(align), &["x"]);
            let data_expected = u64::try_from(bytes.len() - 4).expect("fits u64");
            let g = open_bytes(&format!("align-{align}"), &bytes).expect("valid gguf");
            assert_eq!(g.data_start, data_expected, "alignment {align}");
            assert!(g.data_start.is_multiple_of(u64::from(align)));
            assert_eq!(g.tensors["x"].nbytes, 4);
        }
    }

    #[test]
    fn rejects_invalid_alignment() {
        for align in [0u32, 3, 100, 1 << 21] {
            let bytes = gguf_aligned(Some(align), &["x"]);
            let err = open_bytes(&format!("bad-align-{align}"), &bytes)
                .expect_err("invalid alignment must be rejected");
            assert!(
                matches!(err, GgufError::InvalidAlignment(_)),
                "alignment {align}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_unknown_metadata_type() {
        let err = open_bytes("unknown-meta", &gguf_with_meta_tag(99, None))
            .expect_err("unknown scalar tag must be rejected");
        assert!(matches!(err, GgufError::UnknownMetaType(99)), "{err:?}");
    }

    #[test]
    fn rejects_unknown_array_element_type() {
        let err = open_bytes("unknown-elem", &gguf_with_meta_tag(9, Some(99)))
            .expect_err("unknown array element tag must be rejected");
        assert!(
            matches!(err, GgufError::UnknownArrayElemType(99)),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_duplicate_tensor_names() {
        let err = open_bytes("dup", &gguf_aligned(None, &["x", "x"]))
            .expect_err("duplicate tensor name must be rejected");
        assert!(
            matches!(err, GgufError::DuplicateTensor(ref n) if n == "x"),
            "{err:?}"
        );
    }

    #[test]
    fn rejects_tensor_element_count_overflow() {
        let bytes = gguf_with_tensor(&[u64::MAX, u64::MAX], 0, 0, &[]);
        let path = write_tmp("overflow", &bytes);
        let err =
            GgufFile::open(&path).expect_err("overflowing tensor dimensions must be rejected");
        assert!(matches!(err, GgufError::SizeOverflow(_)));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_tensor_data_past_end_of_file() {
        let bytes = gguf_with_tensor(&[1024], 0, 0, &[]);
        let path = write_tmp("out-of-bounds", &bytes);
        let err = GgufFile::open(&path).expect_err("tensor outside file must be rejected");
        assert!(matches!(err, GgufError::TensorOutOfBounds(_)));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn accepts_minimal_valid_tensor() {
        let bytes = gguf_with_tensor(&[1], 0, 0, &0f32.to_le_bytes());
        let path = write_tmp("valid", &bytes);
        let g = GgufFile::open(&path).expect("valid gguf");
        assert_eq!(g.tensors["x"].nbytes, 4);
        let _ = std::fs::remove_file(path);
    }
}
