#![cfg(target_os = "macos")]

use std::{fs, path::Path, process::Command};

#[test]
fn metronome_requires_a_complete_optical_mark_and_sets_playback_tempo() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tmp = tempfile::tempdir().unwrap();
    // Same engraving with and without a quarter-note metronome in its margin.
    for (input, tempo) in [
        ("tests/fixtures/metronome-76.pdf", Some("76")),
        ("examples/scan.pdf", None),
    ] {
        let out = tmp.path().join(if tempo.is_some() {
            "tempo.musicxml"
        } else {
            "plain.musicxml"
        });
        let result = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
            .args([root.join(input), out.clone()])
            .env("PATH", tmp.path())
            .output()
            .unwrap();
        assert!(result.status.success());
        let xml = fs::read_to_string(out).unwrap();
        let score = roxmltree::Document::parse(&xml).unwrap();
        let speeds: Vec<_> = score
            .descendants()
            .filter(|n| n.has_tag_name("per-minute"))
            .filter_map(|n| n.text())
            .collect();
        let sounds: Vec<_> = score
            .descendants()
            .filter(|n| n.has_tag_name("sound"))
            .filter_map(|n| n.attribute("tempo"))
            .collect();
        assert_eq!(speeds, tempo.into_iter().collect::<Vec<_>>());
        assert_eq!(speeds, sounds);
    }
}
