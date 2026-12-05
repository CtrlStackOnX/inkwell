//! Print sliding-window related metadata, resolving zero-copy spans.
fn main() {
    use inkwell_gguf::{GgufFile, MetaValue};

    let g = GgufFile::open(std::env::args().nth(1).expect("path")).expect("gguf");
    for (k, v) in &g.meta {
        if !(k.contains("sliding") || k.contains("swa") || k.contains("window")) {
            continue;
        }
        match v {
            MetaValue::Str(s) => println!("{k} = {:?}", g.str_val(*s)),
            MetaValue::StrArr(a) => println!("{k} = [{} strings]", a.len()),
            other => println!("{k} = {other:?}"),
        }
    }
}
