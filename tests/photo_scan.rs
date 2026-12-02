#![cfg(target_os = "macos")]

use std::{fs, path::Path, process::Command};

// This JPEG-only PDF is page 1 of the example score, rotated by 2.4° with
// a diagonal illumination gradient, a broad cast shadow and sensor noise.
#[test]
fn photo_mode_reads_the_pitch_and_duration_of_each_note_in_its_measure() {
    check_reading("tilted-shadow.pdf");
}

// The same original page projected to a trapezoid. Its top edge slopes in
// the opposite direction from the bottom and its lower corners converge.
#[test]
fn photo_mode_reads_all_staves_on_a_perspective_distorted_page() {
    check_reading("perspective.pdf");
}

fn check_reading(fixture: &str) {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("photo.musicxml");
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(fixture);
    let run = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", temp.path())
        .arg("--photo")
        .arg(input)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = fs::read_to_string(output).unwrap();
    let xml = roxmltree::Document::parse_with_options(
        &result,
        roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let divisions = xml
        .descendants()
        .find(|e| e.has_tag_name("divisions"))
        .and_then(|e| e.text())
        .unwrap();
    let measures: Vec<_> = xml
        .descendants()
        .filter(|e| e.has_tag_name("measure"))
        .collect();
    assert_eq!(measures.len(), 4);
    for (i, measure) in measures.iter().enumerate() {
        let expected = if i % 2 == 0 {
            ["B2", "C3", "D3", "E3"]
        } else {
            ["F3", "G3", "A3", "B3"]
        };
        let notes: Vec<_> = measure
            .children()
            .filter(|e| e.has_tag_name("note"))
            .collect();
        assert_eq!(notes.len(), expected.len());
        for (note, pitch) in notes.iter().zip(expected) {
            let field = |name| {
                note.descendants()
                    .find(|e| e.has_tag_name(name))
                    .and_then(|e| e.text())
            };
            assert_eq!(
                format!("{}{}", field("step").unwrap(), field("octave").unwrap()),
                pitch
            );
            assert_eq!(field("alter").unwrap_or("0"), "0");
            assert_eq!(field("type"), Some("quarter"));
            assert_eq!(field("duration"), Some(divisions));
            assert!(!note
                .children()
                .any(|e| e.has_tag_name("chord") || e.has_tag_name("dot")));
        }
    }
}
