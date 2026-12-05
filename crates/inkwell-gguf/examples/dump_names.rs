//! Dump all architecture metadata keys, resolving zero-copy spans.
fn main() {
    use inkwell_gguf::{GgufFile, MetaValue};

    let g = GgufFile::open(std::env::args().nth(1).expect("path")).expect("gguf");
    let mut keys: Vec<_> = g.meta.keys().collect();
    keys.sort();
    for k in keys {
        if !(k.starts_with("inkling") || k.starts_with("general")) {
            continue;
        }
        match &g.meta[k] {
            MetaValue::Str(s) => println!("{k} = {:?}", g.str_val(*s)),
            MetaValue::StrArr(a) => println!("{k} = [{} strings]", a.len()),
            other => println!("{k} = {other:?}"),
        }
    }
}
