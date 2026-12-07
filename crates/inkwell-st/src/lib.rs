//! Minimal safetensors reader: mmap + header JSON + tensor index.
//! Shards stay on disk; tensor bytes are `mmap[data_start + begin .. end]`.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Component, Path};

use memmap2::Mmap;
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use thiserror::Error;

/// Errors opening or indexing a safetensors file.
#[derive(Debug, Error)]
pub enum StError {
    /// filesystem failure
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// file too short or corrupt
    #[error("truncated at offset {0}")]
    Truncated(usize),
    /// header is not valid JSON
    #[error("bad header json: {0}")]
    Json(#[from] serde_json::Error),
    /// tensor entry missing a required field
    #[error("malformed tensor entry: {0}")]
    Malformed(String),
    /// the same tensor name appears in more than one shard, or twice in one
    /// header
    #[error("duplicate tensor name {0}")]
    DuplicateTensor(String),
    /// the repo directory holds no `.safetensors` shards to open
    #[error("no .safetensors shards in {0}")]
    NoShards(String),
}

/// One tensor's location and shape in the file.
#[derive(Debug, Clone)]
pub struct StTensor {
    /// tensor name, e.g. `model.llm.layers.0.mlp.experts.3.gate_proj.trellis`
    pub name: String,
    /// safetensors dtype string (`BF16`, `I16`, ...)
    pub dtype: String,
    /// row-major shape as written in the header
    pub shape: Vec<u64>,
    /// byte range relative to `data_start` `[begin, end)`
    pub begin: u64,
    /// byte range relative to `data_start` `[begin, end)`
    pub end: u64,
}

impl StTensor {
    /// Byte length of the tensor: `end - begin`, zero when `end < begin`.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.end.saturating_sub(self.begin)
    }
    /// Element count of `shape`, `u64::MAX` when the product overflows.
    #[must_use]
    pub fn elems(&self) -> u64 {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .unwrap_or(u64::MAX)
    }
}

#[derive(Debug, Deserialize)]
struct HeaderTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug)]
struct TensorHeader {
    /// tensor entries by name, in header order of last occurrence
    entries: HashMap<String, HeaderTensor>,
    /// first tensor name that the header declared twice
    duplicate: Option<String>,
}

impl<'de> Deserialize<'de> for TensorHeader {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = TensorHeader;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a safetensors header object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = HashMap::new();
                let mut duplicate = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "__metadata__" {
                        map.next_value::<de::IgnoredAny>()?;
                    } else {
                        let ent = map.next_value::<HeaderTensor>()?;
                        // A repeated key would silently keep the last entry, so
                        // remember the first one and fail once parsing is done.
                        // `entry` reaches the slot once: `contains_key` followed
                        // by `insert` hashed every name twice.
                        match entries.entry(key) {
                            Entry::Occupied(mut slot) => {
                                if duplicate.is_none() {
                                    duplicate = Some(slot.key().clone());
                                }
                                slot.insert(ent);
                            }
                            Entry::Vacant(slot) => {
                                slot.insert(ent);
                            }
                        }
                    }
                }
                Ok(TensorHeader { entries, duplicate })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// Distinct shard file names named by `model.safetensors.index.json`.
///
/// The shipped index maps 38,787 tensor names to two shard files. Parsing it
/// into a `serde_json::Value` DOM (or a `HashMap<String, String>`) would build
/// 38,787 owned strings just to collapse them to two, so the document is walked
/// as a stream instead: tensor names are skipped as [`de::IgnoredAny`] and a
/// shard name is copied only the first time it is seen.
#[derive(Debug, Default)]
struct ShardIndex {
    /// distinct shard paths, in first-seen order (the caller sorts them)
    shards: Vec<String>,
    /// number of `weight_map` entries seen; an upper bound on the tensor count
    entries: usize,
    /// `Some(true)` when the file held a `weight_map` object, `Some(false)`
    /// when it held a `weight_map` of some other shape, `None` when absent
    weight_map: Option<bool>,
}

impl<'de> Deserialize<'de> for ShardIndex {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct IndexVisitor;
        impl<'de> Visitor<'de> for IndexVisitor {
            type Value = ShardIndex;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a safetensors index object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut index = ShardIndex::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "weight_map" {
                        let mut weight_map = WeightMapSeed {
                            index: &mut index,
                        };
                        map.next_value_seed(&mut weight_map)?;
                    } else {
                        map.next_value::<de::IgnoredAny>()?;
                    }
                }
                Ok(index)
            }
        }
        deserializer.deserialize_map(IndexVisitor)
    }
}

/// Deserializer seed for the `weight_map` value: walks it entry by entry.
struct WeightMapSeed<'a> {
    /// index the shard names and the entry count are recorded into
    index: &'a mut ShardIndex,
}

impl<'de> DeserializeSeed<'de> for &mut WeightMapSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for &mut WeightMapSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an object mapping tensor names to shard file names")
    }

    fn visit_map<A>(self, mut map: A) -> Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        self.index.weight_map = Some(true);
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            let mut shard = ShardNameSeed {
                shards: &mut self.index.shards,
            };
            map.next_value_seed(&mut shard)?;
            self.index.entries += 1;
        }
        Ok(())
    }

    // `weight_map` present but not an object: the caller reports it as
    // malformed rather than as an empty index.
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _v: &str) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_string<E: de::Error>(self, _v: String) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.index.weight_map = Some(false);
        while seq.next_element::<de::IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<(), E> {
        self.index.weight_map = Some(false);
        Ok(())
    }
}

/// Deserializer seed for one `weight_map` value: records a shard name on its
/// first sighting and ignores every other JSON type.
struct ShardNameSeed<'a> {
    /// distinct shard names seen so far
    shards: &'a mut Vec<String>,
}

impl<'de> DeserializeSeed<'de> for &mut ShardNameSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for &mut ShardNameSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a shard file name")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        if !self.shards.iter().any(|s| s == v) {
            self.shards.push(v.to_owned());
        }
        Ok(())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<(), E> {
        if !self.shards.iter().any(|s| s == &v) {
            self.shards.push(v);
        }
        Ok(())
    }

    // A non-string shard name names nothing; the index still has to name at
    // least one shard, which the caller checks.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<de::IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            map.next_value::<de::IgnoredAny>()?;
        }
        Ok(())
    }
}

/// An opened safetensors file: mmap'd, header parsed, tensor index built.
#[derive(Debug)]
pub struct StFile {
    /// shared memory map
    pub mmap: Mmap,
    /// tensor index by name
    pub tensors: HashMap<String, StTensor>,
    /// absolute offset of the data region (`8 + header_len`)
    pub data_start: u64,
}

fn dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}

impl StFile {
    /// Open and index a safetensors file.
    ///
    /// # Errors
    /// `Io` on filesystem failures, `Truncated`/`Json`/`Malformed` on bad files,
    /// and `DuplicateTensor` when one header declares the same tensor twice.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StError> {
        let mmap = unsafe { Mmap::map(&File::open(path)?)? };
        if mmap.len() < 8 {
            return Err(StError::Truncated(mmap.len()));
        }
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&mmap[..8]);
        let hlen =
            usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|_| StError::Truncated(8))?;
        let hstart = 8usize;
        let hend = hstart.checked_add(hlen).ok_or(StError::Truncated(hstart))?;
        if hend > mmap.len() {
            return Err(StError::Truncated(hend));
        }
        // Parse directly into tensor entries rather than a serde_json::Value
        // DOM. The first shard's 4.5 MB header has ~37k entries; avoiding the
        // DOM removes millions of temporary allocations at startup.
        let hdr: TensorHeader = serde_json::from_slice(&mmap[hstart..hend])?;
        if let Some(name) = hdr.duplicate {
            return Err(StError::DuplicateTensor(name));
        }
        let data_len = (mmap.len() - hend) as u64;
        let mut tensors = HashMap::with_capacity(hdr.entries.len());
        for (name, ent) in hdr.entries {
            let begin = ent.data_offsets[0];
            let end = ent.data_offsets[1];
            if end < begin {
                return Err(StError::Malformed(format!(
                    "{name}: end offset before begin"
                )));
            }
            let nbytes = end - begin;
            if end > data_len {
                return Err(StError::Malformed(format!(
                    "{name}: data range outside file"
                )));
            }
            // Unknown dtypes (e.g. new packed formats) skip the size check
            // instead of failing the whole load; the range is already bounded.
            if let Some(elem_size) = dtype_size(&ent.dtype) {
                let elems = ent
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        StError::Malformed(format!("{name}: shape element count overflow"))
                    })?;
                let expected = elems
                    .checked_mul(elem_size)
                    .ok_or_else(|| StError::Malformed(format!("{name}: byte size overflow")))?;
                if expected != nbytes {
                    return Err(StError::Malformed(format!(
                        "{name}: shape/dtype implies {expected} bytes, range has {nbytes}"
                    )));
                }
            }
            tensors.insert(
                name.clone(),
                StTensor {
                    name,
                    dtype: ent.dtype,
                    shape: ent.shape,
                    begin,
                    end,
                },
            );
        }
        Ok(StFile {
            mmap,
            tensors,
            data_start: hend as u64,
        })
    }

    /// Tensor bytes (absolute mmap slice).
    ///
    /// Returns an empty slice when the range is out of bounds or does not fit
    /// `usize`. `StFile::open` rejects such ranges, so this only guards
    /// against hand-built `StTensor`s.
    #[must_use]
    pub fn data(&self, t: &StTensor) -> &[u8] {
        let Some(lo) = self
            .data_start
            .checked_add(t.begin)
            .and_then(|v| usize::try_from(v).ok())
        else {
            return &[];
        };
        let Some(hi) = self
            .data_start
            .checked_add(t.end)
            .and_then(|v| usize::try_from(v).ok())
        else {
            return &[];
        };
        self.mmap.get(lo..hi).unwrap_or_default()
    }
}

/// A sharded safetensors repo: `model.safetensors.index.json` name → shard file.
/// Single-file checkpoints pass the file itself.
#[derive(Debug)]
pub struct StRepo {
    /// one opened file per shard
    pub files: Vec<StFile>,
    /// tensor name → (shard idx, tensor)
    pub tensors: HashMap<String, (usize, StTensor)>,
}

impl StRepo {
    /// Open a repo from a single `.safetensors` file or a directory holding
    /// `*.safetensors` shards + `model.safetensors.index.json`.
    ///
    /// # Errors
    /// `Io`/`Json`/`Malformed`/`Truncated` per `StFile::open`, plus
    /// `DuplicateTensor` when two shards (or one header twice) declare the same
    /// tensor name, and `NoShards` when the directory yields no shard at all.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StError> {
        let path = path.as_ref();
        if path.is_file() {
            let f = StFile::open(path)?;
            let tensors = f
                .tensors
                .iter()
                .map(|(n, t)| (n.clone(), (0usize, t.clone())))
                .collect();
            return Ok(Self {
                files: vec![f],
                tensors,
            });
        }
        let idx_p = path.join("model.safetensors.index.json");
        // Stream the 3.5 MB index: only the distinct shard names are kept.
        let idx: ShardIndex = serde_json::from_slice(&std::fs::read(&idx_p)?)?;
        if idx.weight_map != Some(true) {
            return Err(StError::Malformed("weight_map".into()));
        }
        let mut shards = idx.shards;
        shards.sort();
        if shards.is_empty() {
            // An index with no shards names no tensors: returning an empty repo
            // here would surface much later as a missing-weight failure.
            return Err(StError::NoShards(path.display().to_string()));
        }
        let mut files = Vec::with_capacity(shards.len());
        let mut tensors = HashMap::with_capacity(idx.entries);
        for (i, s) in shards.iter().enumerate() {
            let rel = Path::new(s);
            if rel.is_absolute()
                || rel.components().any(|c| {
                    matches!(
                        c,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                })
            {
                return Err(StError::Malformed(format!(
                    "unsafe shard path in index: {s}"
                )));
            }
            let f = StFile::open(path.join(rel))?;
            for (n, t) in &f.tensors {
                // A name that lives in two shards would silently resolve to the
                // last file opened, so a broken index must fail loudly. One
                // lookup: `insert` + `is_some` would hash the name twice.
                match tensors.entry(n.clone()) {
                    Entry::Occupied(_) => return Err(StError::DuplicateTensor(n.clone())),
                    Entry::Vacant(slot) => {
                        slot.insert((i, t.clone()));
                    }
                }
            }
            files.push(f);
        }
        Ok(Self { files, tensors })
    }

    /// Tensor bytes.
    #[must_use]
    pub fn data(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|(i, t)| self.files[*i].data(t))
    }
    /// Tensor metadata.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name).map(|(_, t)| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st_bytes(shape: &[u64], offsets: [u64; 2], data: &[u8]) -> Vec<u8> {
        let shape_s = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let hdr = format!(
            "{{\"x\":{{\"dtype\":\"U8\",\"shape\":[{shape_s}],\"data_offsets\":[{},{}]}}}}",
            offsets[0], offsets[1]
        );
        let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("inkwell-st-test-{name}-{}", std::process::id()));
        std::fs::write(&path, bytes).expect("write test safetensors");
        path
    }

    fn tensor(shape: Vec<u64>, begin: u64, end: u64) -> StTensor {
        StTensor {
            name: "x".to_owned(),
            dtype: "U8".to_owned(),
            shape,
            begin,
            end,
        }
    }

    #[test]
    fn nbytes_of_inverted_range_is_zero() {
        assert_eq!(tensor(vec![1], 10, 4).nbytes(), 0);
        assert_eq!(tensor(vec![1], 4, 10).nbytes(), 6);
        assert_eq!(tensor(vec![1], u64::MAX, 0).nbytes(), 0);
    }

    #[test]
    fn elems_saturates_on_overflow() {
        assert_eq!(tensor(vec![2, 3], 0, 6).elems(), 6);
        assert_eq!(tensor(vec![], 0, 0).elems(), 1);
        assert_eq!(tensor(vec![u64::MAX, 4], 0, 0).elems(), u64::MAX);
        // a zero in the shape makes the product zero, not an overflow
        assert_eq!(tensor(vec![u64::MAX, 0], 0, 0).elems(), 0);
    }

    #[test]
    fn data_outside_the_file_is_empty() {
        let path = write_tmp("oob-access", &st_bytes(&[2], [0, 2], b"ab"));
        let f = StFile::open(&path).expect("valid safetensors");
        assert_eq!(f.data(&tensor(vec![2], 0, 2)), b"ab");
        assert_eq!(f.data(&tensor(vec![2], 0, 99)), b"");
        assert_eq!(f.data(&tensor(vec![2], u64::MAX, u64::MAX)), b"");
        // inverted range: no panic, empty slice
        assert_eq!(f.data(&tensor(vec![2], 2, 0)), b"");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn accepts_valid_tensor() {
        let path = write_tmp("valid", &st_bytes(&[2], [0, 2], b"ab"));
        let f = StFile::open(&path).expect("valid safetensors");
        assert_eq!(f.data(&f.tensors["x"]), b"ab");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_range_straddling_end_of_file() {
        // begin is inside the 2-byte data section, end is past it
        let path = write_tmp("straddle", &st_bytes(&[2], [1, 3], b"ab"));
        let err = StFile::open(&path).expect_err("range past end of file must be rejected");
        assert!(matches!(err, StError::Malformed(_)));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_shape_size_mismatch() {
        let path = write_tmp("mismatch", &st_bytes(&[3], [0, 2], b"ab"));
        let err = StFile::open(&path).expect_err("mismatched byte length must be rejected");
        assert!(matches!(err, StError::Malformed(_)));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_data_range_outside_file() {
        let path = write_tmp("bounds", &st_bytes(&[2], [0, 3], b"ab"));
        let err = StFile::open(&path).expect_err("out-of-bounds range must be rejected");
        assert!(matches!(err, StError::Malformed(_)));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_parent_directory_shard_paths() {
        let dir = std::env::temp_dir().join(format!("inkwell-st-repo-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create repo test dir");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"../outside.safetensors"}}"#,
        )
        .expect("write index");
        let err = StRepo::open(&dir).expect_err("parent shard path must be rejected");
        assert!(matches!(err, StError::Malformed(_)));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Two-shard repo in a temp dir; `weight_map` maps `x` to shard a and `y`
    /// to shard b. Both shards hold the tensor named `x`, so every shard the
    /// index names is opened and the duplicate can be detected.
    fn duplicate_shard_repo(name: &str, second_shard_tensor: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "inkwell-st-dup-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create repo test dir");
        std::fs::write(dir.join("a.safetensors"), st_bytes(&[2], [0, 2], b"ab"))
            .expect("write shard a");
        let hdr = format!(
            r#"{{"{second_shard_tensor}":{{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}}}"#
        );
        let mut shard_b = (hdr.len() as u64).to_le_bytes().to_vec();
        shard_b.extend_from_slice(hdr.as_bytes());
        shard_b.extend_from_slice(b"cd");
        std::fs::write(dir.join("b.safetensors"), shard_b).expect("write shard b");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}"#,
        )
        .expect("write index");
        dir
    }

    #[test]
    fn rejects_duplicate_tensor_names_within_one_shard() {
        // same name twice in one header: the last entry would win silently
        let hdr = concat!(
            r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"#,
            r#""x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#
        );
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr.as_bytes());
        bytes.extend_from_slice(b"ab");
        let path = write_tmp("dup-in-shard", &bytes);
        let err = StFile::open(&path).expect_err("one header declaring x twice must be rejected");
        assert!(
            matches!(err, StError::DuplicateTensor(ref n) if n == "x"),
            "{err:?}"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_repo_directory_without_shards() {
        let dir = std::env::temp_dir().join(format!(
            "inkwell-st-empty-repo-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create empty repo dir");
        // an index that names no shard at all
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#)
            .expect("write index");
        let err = StRepo::open(&dir).expect_err("a repo with no shards must be rejected");
        assert!(matches!(err, StError::NoShards(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_repo_directory_without_an_index() {
        let dir = std::env::temp_dir().join(format!(
            "inkwell-st-no-index-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create repo dir");
        // a directory that holds no `.safetensors` file and no index
        std::fs::write(dir.join("README.md"), b"not a shard").expect("write stray file");
        let err = StRepo::open(&dir).expect_err("a directory without shards must be rejected");
        assert!(matches!(err, StError::Io(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn accepts_unique_tensors_across_shards() {
        let dir = duplicate_shard_repo("unique", "y");
        let repo = StRepo::open(&dir).expect("unique shards open");
        assert_eq!(repo.files.len(), 2);
        assert_eq!(repo.data("x"), Some(&b"ab"[..]));
        assert_eq!(repo.data("y"), Some(&b"cd"[..]));
        assert_eq!(repo.tensor("y").expect("y").name, "y");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_duplicate_tensor_names_across_shards() {
        let dir = duplicate_shard_repo("dup", "x");
        let err = StRepo::open(&dir).expect_err("duplicate tensor must be rejected");
        assert!(
            matches!(err, StError::DuplicateTensor(ref n) if n == "x"),
            "{err:?}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Fresh temp dir for an index test, wiped first so reruns are clean.
    fn index_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "inkwell-st-index-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create index test dir");
        dir
    }

    #[test]
    fn index_shards_are_deduplicated_while_streaming() {
        let dir = index_dir("dedup");
        std::fs::write(dir.join("a.safetensors"), st_bytes(&[2], [0, 2], b"ab"))
            .expect("write shard");
        // Two tensor entries naming one shard; `\u002e` makes the second value a
        // JSON-escaped string, so both visitor paths are exercised.
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            concat!(
                r#"{"__metadata__":{"format":"pt"},"#,
                r#""weight_map":{"x":"a.safetensors","y":"a\u002esafetensors"}}"#
            ),
        )
        .expect("write index");
        let repo = StRepo::open(&dir).expect("an index naming one shard opens");
        assert_eq!(repo.files.len(), 1, "both entries name the same shard");
        assert_eq!(repo.data("x"), Some(&b"ab"[..]));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_index_without_a_usable_weight_map() {
        for (name, index) in [
            ("absent", r#"{"metadata":{"format":"pt"}}"#),
            ("null", r#"{"weight_map":null}"#),
            ("string", r#"{"weight_map":"a.safetensors"}"#),
            ("array", r#"{"weight_map":["a.safetensors"]}"#),
            ("number", r#"{"weight_map":3}"#),
        ] {
            let dir = index_dir(name);
            std::fs::write(dir.join("a.safetensors"), st_bytes(&[2], [0, 2], b"ab"))
                .expect("write shard");
            std::fs::write(dir.join("model.safetensors.index.json"), index)
                .expect("write index");
            let err = StRepo::open(&dir).expect_err("index without weight_map must fail");
            assert!(
                matches!(err, StError::Malformed(ref m) if m == "weight_map"),
                "{name}: {err:?}"
            );
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn rejects_malformed_index_json() {
        let dir = index_dir("bad-json");
        std::fs::write(dir.join("a.safetensors"), st_bytes(&[2], [0, 2], b"ab"))
            .expect("write shard");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"#,
        )
        .expect("write index");
        let err = StRepo::open(&dir).expect_err("truncated index json must be rejected");
        assert!(matches!(err, StError::Json(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn index_with_only_non_string_shards_names_no_shard() {
        let dir = index_dir("non-string");
        std::fs::write(dir.join("a.safetensors"), st_bytes(&[2], [0, 2], b"ab"))
            .expect("write shard");
        // every value type that is not a string names no shard
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            concat!(
                r#"{"weight_map":{"a":1,"b":[1,2],"c":{"k":"v"},"#,
                r#""d":null,"e":true,"f":1.5}}"#
            ),
        )
        .expect("write index");
        let err = StRepo::open(&dir).expect_err("an index with no shard name must be rejected");
        assert!(matches!(err, StError::NoShards(_)), "{err:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Set `INKWELL_ST_REPO` to a sharded checkpoint directory: the streamed
    /// index must resolve every shard and every tensor of the real file.
    #[test]
    #[ignore = "needs a sharded checkpoint; set INKWELL_ST_REPO"]
    fn real_repo_index_opens() {
        let Some(dir) = std::env::var_os("INKWELL_ST_REPO") else {
            return;
        };
        let repo = StRepo::open(&dir).expect("open INKWELL_ST_REPO");
        println!(
            "repo: {} shards, {} tensors",
            repo.files.len(),
            repo.tensors.len()
        );
        assert_eq!(repo.files.len(), 2);
        assert!(repo.tensors.len() > 30_000);
    }
}
