#![cfg(target_os = "macos")]

use roxmltree::{Document, Node};
use std::path::Path;
use std::process::Command;

fn value<'a>(parent: Node<'a, 'a>, tag: &str) -> Option<&'a str> {
    parent
        .children()
        .find(|child| child.has_tag_name(tag))?
        .text()
}

// Original two-bar piano exercise in B-flat major. The fixture contains one
// raster image with Leland lettering, independent of the Bravura masks in the
// recognizer. The first treble beat is a triad sharing a single stem.
#[test]
fn reads_two_flat_grand_staff_in_three_four() {
    let dir = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/piano-flat-3-4.pdf");
    let output = dir.path().join("exercise.musicxml");
    let result = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", dir.path())
        .arg(source)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let xml = std::fs::read_to_string(output).unwrap();
    let doc = Document::parse(&xml).unwrap();
    let attr = doc
        .descendants()
        .find(|n| n.has_tag_name("attributes"))
        .unwrap();
    let field = |tag| {
        attr.descendants()
            .find(|n| n.has_tag_name(tag))
            .and_then(|n| n.text())
    };
    assert_eq!(field("staves"), Some("2"));
    assert_eq!(field("fifths"), Some("-2"));
    assert_eq!((field("beats"), field("beat-type")), (Some("3"), Some("4")));
    let clefs: Vec<_> = attr
        .children()
        .filter(|n| n.has_tag_name("clef"))
        .map(|n| (value(n, "sign"), value(n, "line")))
        .collect();
    assert_eq!(clefs, [(Some("G"), Some("2")), (Some("F"), Some("4"))]);
    let measures: Vec<_> = doc
        .descendants()
        .filter(|n| n.has_tag_name("measure"))
        .collect();
    assert_eq!(measures.len(), 2);
    let mut treble = Vec::new();
    let mut bass = Vec::new();
    for measure in measures {
        for note in measure.children().filter(|n| n.has_tag_name("note")) {
            assert_eq!(value(note, "type"), Some("quarter"));
            let pitch = note.children().find(|n| n.has_tag_name("pitch")).unwrap();
            let event = (
                value(pitch, "step").unwrap(),
                value(pitch, "alter").unwrap_or("0"),
                value(pitch, "octave").unwrap(),
                note.children().any(|n| n.has_tag_name("chord")),
            );
            match value(note, "staff") {
                Some("1") => treble.push(event),
                Some("2") => bass.push(event),
                other => panic!("Missing or invalid staff: {other:?}"),
            }
        }
    }
    assert_eq!(
        treble,
        [
            ("B", "-1", "4", false),
            ("D", "0", "5", true),
            ("F", "0", "5", true),
            ("D", "0", "5", false),
            ("C", "0", "5", false),
            ("B", "-1", "4", false),
            ("A", "0", "4", false),
            ("G", "0", "4", false)
        ]
    );
    assert_eq!(
        bass,
        [
            ("B", "-1", "2", false),
            ("F", "0", "3", false),
            ("B", "-1", "2", false),
            ("E", "-1", "3", false),
            ("B", "-1", "2", false),
            ("E", "-1", "3", false)
        ]
    );
}
