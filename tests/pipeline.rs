use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::tempdir;
use zip::{CompressionMethod, ZipArchive};

fn run(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .args(args)
        .env("PATH", "/missing")
        .output()
        .unwrap()
}

fn sample() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/scan.pdf"))
}

#[test]
fn no_clobber_and_utf8_paths() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("Ноты для скрипки.pdf");
    fs::copy(sample(), &input).unwrap();
    let out = input.with_extension("mxml");
    fs::write(&out, "первая версия").unwrap();
    assert!(!run(&[&input]).status.success());
    assert_eq!(fs::read_to_string(out).unwrap(), "первая версия");
}

#[test]
fn corrupt_pdf_leaves_no_output() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("bad.pdf");
    let out = input.with_extension("musicxml");
    fs::write(&input, b"%PDF-1.6 garbage").unwrap();
    assert!(!run(&[&input, &out]).status.success());
    assert!(!out.exists());
}

#[test]
fn compressed_file_is_an_editable_musicxml_document() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("result.mxl");
    let r = run(&[sample(), &out]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let mut zip = ZipArchive::new(fs::File::open(out).unwrap()).unwrap();
    {
        let mut entry = zip.by_index(0).unwrap();
        assert_eq!(entry.name(), "mimetype");
        assert_eq!(entry.compression(), CompressionMethod::Stored);
        let mut mime = String::new();
        entry.read_to_string(&mut mime).unwrap();
        assert_eq!(mime, "application/vnd.recordare.musicxml");
    }
    let mut manifest = String::new();
    zip.by_name("META-INF/container.xml")
        .unwrap()
        .read_to_string(&mut manifest)
        .unwrap();
    let manifest = roxmltree::Document::parse(&manifest).unwrap();
    let path = manifest
        .descendants()
        .find_map(|e| e.attribute("full-path"))
        .unwrap();
    let mut xml = String::new();
    zip.by_name(path).unwrap().read_to_string(&mut xml).unwrap();
    let doc = roxmltree::Document::parse_with_options(
        &xml,
        roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(doc.root_element().tag_name().name(), "score-partwise");
    assert!(doc.descendants().any(|e| e.has_tag_name("pitch")));
}
