#![cfg(target_os = "macos")]

use roxmltree::{Document, Node};
use std::path::Path;
use std::process::Command;

fn value<'a>(node: Node<'a, 'a>, name: &str) -> Option<&'a str> {
    node.children()
        .find(|child| child.has_tag_name(name))?
        .text()
}

// Golden engraving on two staves. A changing-pitch pair is slurred, the next
// pair repeats B4 under a tie. Directions are separated spatially from both.
#[test]
fn distinguishes_ties_slurs_hairpins_and_pedals_at_their_score_positions() {
    let dir = tempfile::tempdir().unwrap();
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/expression.pdf");
    let output = dir.path().join("expression.musicxml");
    let run = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", dir.path())
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let xml = std::fs::read_to_string(output).unwrap();
    let doc = Document::parse(&xml).unwrap();
    let mut curves = Vec::new();
    let mut directions = Vec::new();
    let mut divisions = 0;
    for bar in doc.descendants().filter(|n| n.has_tag_name("measure")) {
        let measure = bar.attribute("number").unwrap();
        let mut tick = 0i32;
        for item in bar.children().filter(|n| n.is_element()) {
            match item.tag_name().name() {
                "attributes" => {
                    if let Some(v) = value(item, "divisions") {
                        divisions = v.parse::<i32>().unwrap();
                    }
                }
                "backup" => tick -= value(item, "duration").unwrap().parse::<i32>().unwrap(),
                "forward" => tick += value(item, "duration").unwrap().parse::<i32>().unwrap(),
                "note" => {
                    let staff = value(item, "staff").unwrap_or("1");
                    let pitch = item.children().find(|n| n.has_tag_name("pitch"));
                    for arc in item.descendants().filter(|n| {
                        n.has_tag_name("slur") || n.has_tag_name("tied") || n.has_tag_name("tie")
                    }) {
                        let p = pitch.unwrap();
                        curves.push((
                            arc.tag_name().name(),
                            arc.attribute("type").unwrap(),
                            measure,
                            staff,
                            tick,
                            value(p, "step").unwrap(),
                            value(p, "octave").unwrap(),
                        ));
                    }
                    if !item.children().any(|n| n.has_tag_name("chord")) {
                        tick += value(item, "duration").unwrap().parse::<i32>().unwrap();
                    }
                }
                "direction" => {
                    let staff = value(item, "staff").unwrap_or("1");
                    let offset = value(item, "offset").unwrap_or("0").parse::<i32>().unwrap();
                    for kind in item
                        .descendants()
                        .filter(|n| n.parent().is_some_and(|p| p.has_tag_name("direction-type")))
                    {
                        let tag = kind.tag_name().name();
                        let label = if tag == "dynamics" {
                            kind.first_element_child().unwrap().tag_name().name()
                        } else {
                            kind.attribute("type").unwrap_or("")
                        };
                        directions.push((tag, label, measure, staff, tick + offset));
                    }
                }
                _ => {}
            }
        }
    }
    assert!(divisions > 0);
    curves.sort_unstable();
    let mut required = vec![
        ("slur", "start", "1", "1", 0, "D", "5"),
        ("slur", "stop", "1", "1", divisions, "C", "5"),
        ("tie", "start", "1", "1", 2 * divisions, "B", "4"),
        ("tie", "stop", "1", "1", 3 * divisions, "B", "4"),
        ("tied", "start", "1", "1", 2 * divisions, "B", "4"),
        ("tied", "stop", "1", "1", 3 * divisions, "B", "4"),
    ];
    required.sort_unstable();
    directions.sort_unstable();
    let mut expected = vec![
        ("dynamics", "p", "1", "1", 0),
        ("dynamics", "f", "2", "1", 3 * divisions),
        ("wedge", "crescendo", "2", "1", 0),
        ("wedge", "stop", "2", "1", 2 * divisions),
        ("pedal", "start", "1", "2", 0),
        ("pedal", "stop", "2", "2", 3 * divisions),
    ];
    expected.sort_unstable();
    assert_eq!(directions, expected);
    assert_eq!(curves, required);
}
