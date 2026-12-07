use std::cmp::Ordering;
use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

pub const DIM: usize = 2304;
pub const SOFTCAP: f32 = 30.0;

/// Entries in the top-k table of one record.
const TOP: usize = 16;
/// `step u32 | token u32 | DIM f32 | TOP (id u32, value f32)`.
const RECORD_LEN: usize = 8 + DIM * 4 + TOP * 8;

#[derive(Debug)]
struct HeadDump {
    file: File,
    /// The header carries the unpadded vocab length, which is only known from
    /// the first record's logits row — so it is written lazily, right before
    /// that record.
    header_written: bool,
}

static DUMP: OnceLock<Option<Mutex<HeadDump>>> = OnceLock::new();

fn init() -> Option<Mutex<HeadDump>> {
    let path = std::env::var_os("INKWELL_DUMP_HEAD")?;
    let file = File::create(&path).expect("create INKWELL_DUMP_HEAD");
    Some(Mutex::new(HeadDump { file, header_written: false }))
}

fn dump() -> &'static Option<Mutex<HeadDump>> {
    DUMP.get_or_init(init)
}

pub fn enabled() -> bool {
    dump().is_some()
}

/// File header for an unpadded `vocab` (any size the checkpoint declares).
fn header_bytes(vocab: usize) -> Vec<u8> {
    let mut header = Vec::with_capacity(24);
    header.extend_from_slice(b"INKWHEAD");
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&u32::try_from(DIM).expect("dim fits u32").to_le_bytes());
    header.extend_from_slice(&u32::try_from(vocab).expect("vocab fits u32").to_le_bytes());
    header.extend_from_slice(&SOFTCAP.to_bits().to_le_bytes());
    header
}

fn better(a: (u32, f32), b: (u32, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.0 > b.0,
    }
}

fn top16(logits: &[f32], chosen: u32) -> [(u32, f32); TOP] {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(TOP);
    for (i, &v) in logits.iter().enumerate() {
        let e = (u32::try_from(i).expect("vocab index fits u32"), v);
        if top.len() < TOP || better(e, top[top.len() - 1]) {
            let p = top.iter().position(|&q| better(e, q)).unwrap_or(top.len());
            top.insert(p, e);
            top.truncate(TOP);
        }
    }
    if let Some(p) = top.iter().position(|e| e.0 == chosen) {
        if p != 0 {
            let e = top.remove(p);
            top.insert(0, e);
        }
    } else {
        // A chosen id past the logits row must not index out of bounds: record
        // it with a zero score instead of panicking on a corrupt id.
        let v = logits.get(usize::try_from(chosen).unwrap_or(usize::MAX)).copied().unwrap_or(0.0);
        top.insert(0, (chosen, v));
        top.truncate(TOP);
    }
    let mut out = [(0u32, 0f32); TOP];
    for (dst, src) in out.iter_mut().zip(top) {
        *dst = src;
    }
    out
}

/// One fixed-size record: step, token, hidden state, then the top-16 table.
fn record_bytes(step: u32, token: u32, x: &[f32], logits: &[f32]) -> Vec<u8> {
    assert_eq!(x.len(), DIM, "head dump x length");
    let top = top16(logits, token);
    let mut rec = Vec::with_capacity(RECORD_LEN);
    rec.extend_from_slice(&step.to_le_bytes());
    rec.extend_from_slice(&token.to_le_bytes());
    for v in x {
        rec.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for (i, v) in top {
        rec.extend_from_slice(&i.to_le_bytes());
        rec.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    debug_assert_eq!(rec.len(), RECORD_LEN);
    rec
}

pub fn write_record(step: u32, token: u32, x: &[f32], logits: &[f32]) {
    assert_eq!(x.len(), DIM, "head dump x length");
    let Some(dump) = dump() else { return };
    let rec = record_bytes(step, token, x, logits);
    let mut d = dump.lock().expect("head dump mutex");
    if !d.header_written {
        d.file
            .write_all(&header_bytes(logits.len()))
            .expect("write INKWELL_DUMP_HEAD header");
        d.header_written = true;
    }
    d.file.write_all(&rec).expect("write INKWELL_DUMP_HEAD record");
}

#[cfg(test)]
mod tests {
    use super::{header_bytes, record_bytes, top16, DIM, RECORD_LEN};

    #[test]
    fn top16_orders_by_score_and_pins_chosen_first() {
        let logits = [0.5f32, 3.0, -1.0, 2.0];
        let top = top16(&logits, 2);
        assert_eq!(top[0], (2, -1.0), "chosen id must lead the record");
        assert_eq!(top[1], (1, 3.0), "remaining entries stay score-ordered");
        assert_eq!(top[2], (3, 2.0));
        assert_eq!(top[3], (0, 0.5));
    }

    #[test]
    fn top16_does_not_panic_on_out_of_range_chosen() {
        let logits = [0.5f32, 3.0];
        let top = top16(&logits, u32::MAX);
        assert_eq!(top[0], (u32::MAX, 0.0), "out-of-range id records a zero score");
        assert_eq!(top[1], (1, 3.0));
    }

    #[test]
    fn record_and_header_accept_any_vocab() {
        let x = vec![0.5f32; DIM];
        for vocab in [1usize, 32_000, 200_058] {
            let logits = vec![0.0f32; vocab];
            let rec = record_bytes(7, 0, &x, &logits);
            assert_eq!(rec.len(), RECORD_LEN, "vocab {vocab} must not change the record size");
            let header = header_bytes(vocab);
            let got = u32::from_le_bytes(header[16..20].try_into().expect("vocab field"));
            assert_eq!(got as usize, vocab, "header records the unpadded vocab");
        }
    }
}
