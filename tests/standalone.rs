#![cfg(target_os = "macos")]

use std::fs;
use std::path::Path;
use std::process::Command;

fn run_offline(input: &Path) -> String {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("decoded.musicxml");
    let result = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", dir.path())
        .env_remove("AUDIVERIS_BIN")
        .env_remove("HOMR_BIN")
        .arg(input)
        .arg(&output)
        .output()
        .unwrap();
    let score = fs::read_to_string(&output);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    score.unwrap()
}

fn pitches(xml: &str) -> Vec<(String, String, String)> {
    let options = roxmltree::ParsingOptions {
        allow_dtd: true,
        ..Default::default()
    };
    let doc = roxmltree::Document::parse_with_options(xml, options).expect("well-formed MusicXML");
    doc.descendants()
        .filter(|node| node.has_tag_name("pitch"))
        .map(|pitch| {
            let field = |name| {
                pitch
                    .children()
                    .find(|node| node.has_tag_name(name))
                    .and_then(|node| node.text())
            };
            (
                field("step").unwrap().into(),
                field("alter").unwrap_or("0").into(),
                field("octave").unwrap().into(),
            )
        })
        .collect()
}

#[test]
fn raster_score_is_recognized_from_both_pages_without_an_external_engine() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let actual = run_offline(&examples.join("scan.pdf"));
    let expected = fs::read_to_string(examples.join("reference.musicxml")).unwrap();
    assert_eq!(pitches(&actual), pitches(&expected));
    assert_eq!(actual.matches("</measure>").count(), 8);
    assert_eq!(actual.matches("<type>quarter</type>").count(), 32);
}

// Coordinates for an 8-point staff, with G2 on its bottom line at y=100.
fn draw_bass_staff(ink: &mut String) {
    for y in [100, 108, 116, 124, 132] {
        ink.push_str(&format!("0.65 w 25 {y} m 380 {y} l S\n"));
    }
    ink.push_str("32 123 m 29 136 48 142 47 128 c 47 114 35 108 30 106 c 43 114 46 126 43 131 c 38 138 33 131 32 123 c f\n");
    ink.push_str("31 123 m 31 130 38 131 38 125 c 38 118 31 117 31 123 c f\n");
    for y in [120, 128] {
        ink.push_str(&format!(
            "50 {y} m 50 {} 54 {} 54 {y} c 54 {} 50 {} 50 {y} c f\n",
            y + 2,
            y + 2,
            y - 2,
            y - 2
        ));
    }
}
fn draw_note(ink: &mut String, x: i32, y: i32) {
    ink.push_str(&format!(
        "q 1 0 0 1 {x} {y} cm -5 -1 m -6 3 2 6 5 2 c 7 -2 -1 -6 -5 -1 c f "
    ));
    if y >= 116 {
        ink.push_str("0.9 w -4.8 0 m -4.8 -27 l S Q\n");
    } else {
        ink.push_str("0.9 w 4.8 0 m 4.8 27 l S Q\n");
    }
}

fn octave_exercise() -> Vec<u8> {
    let mut ink = String::new();
    draw_bass_staff(&mut ink);
    for (x, y) in [(96, 96), (170, 124), (242, 100), (312, 128)] {
        draw_note(&mut ink, x, y);
    }
    ink.push_str("0.8 w 380 100 m 380 132 l S\n");
    vector_page(ink, 230)
}

fn vector_page(ink: String, height: i32) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>".into(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 410 {height}] /Resources << >> /Contents 4 0 R >>"),
        format!("<< /Length {} >>\nstream\n{ink}endstream", ink.len()),
    ];
    let mut doc = String::from("%PDF-1.4\n");
    let mut xref = String::from("0000000000 65535 f \n");
    for (i, object) in objects.iter().enumerate() {
        xref.push_str(&format!("{:010} 00000 n \n", doc.len()));
        doc.push_str(&format!("{} 0 obj\n{}\nendobj\n", i + 1, object));
    }
    let table = doc.len();
    doc.push_str(&format!(
        "xref\n0 5\n{xref}trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{table}\n%%EOF\n"
    ));
    doc.into_bytes()
}

#[test]
fn distinguishes_octaves_on_an_unseen_engraving() {
    let work = tempfile::tempdir().unwrap();
    let input = work.path().join("octaves.pdf");
    fs::write(&input, octave_exercise()).unwrap();
    let xml = run_offline(&input);
    let expected = [("F", "2"), ("F", "3"), ("G", "2"), ("G", "3")]
        .map(|(step, octave)| (step.to_string(), "0".into(), octave.into()));
    assert_eq!(pitches(&xml), expected);
}

// Three independent bass instruments. Continuous bar lines connect them in two
// systems; the first bar after the break is a whole rest for all three players.
fn ensemble_exercise() -> Vec<u8> {
    let mut ink = String::new();
    for (system, offset) in [405, 115].into_iter().enumerate() {
        for lane in 0..3 {
            let shift = offset - lane * 64;
            ink.push_str(&format!("q 1 0 0 1 0 {shift} cm\n"));
            draw_bass_staff(&mut ink);
            let base = 100 + 4 * lane;
            if system == 0 {
                for (j, x) in [78, 111, 145, 178].into_iter().enumerate() {
                    draw_note(&mut ink, x, base + 4 * j as i32);
                }
            } else {
                ink.push_str("123 120 9 4 re f\n");
            }
            for (j, x) in [237, 273, 310, 347].into_iter().enumerate() {
                let step = if system == 0 {
                    3 - j as i32
                } else {
                    j as i32 + 1
                };
                draw_note(&mut ink, x, base + 4 * step);
            }
            ink.push_str("Q\n");
        }
        let bottom = offset - 128 + 100;
        let top = offset + 132;
        for x in [25, 209, 380] {
            ink.push_str(&format!("0.8 w {x} {bottom} m {x} {top} l S\n"));
        }
    }
    vector_page(ink, 575)
}

#[test]
fn three_instruments_keep_measure_numbers_and_rests_across_a_system_break() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("trio.pdf");
    fs::write(&input, ensemble_exercise()).unwrap();
    let xml = run_offline(&input);
    let doc = roxmltree::Document::parse(&xml).unwrap();
    let parts: Vec<_> = doc
        .root_element()
        .children()
        .filter(|n| n.has_tag_name("part"))
        .collect();
    assert_eq!(parts.len(), 3);
    let expected = [
        ["G2 A2 B2 C3", "C3 B2 A2 G2", "", "A2 B2 C3 D3"],
        ["A2 B2 C3 D3", "D3 C3 B2 A2", "", "B2 C3 D3 E3"],
        ["B2 C3 D3 E3", "E3 D3 C3 B2", "", "C3 D3 E3 F3"],
    ];
    for (part, by_measure) in parts.iter().zip(expected) {
        let measures: Vec<_> = part
            .children()
            .filter(|n| n.has_tag_name("measure"))
            .collect();
        assert_eq!(measures.len(), 4);
        for (index, (measure, expected_notes)) in measures.iter().zip(by_measure).enumerate() {
            assert_eq!(
                measure
                    .attribute("number")
                    .unwrap()
                    .parse::<usize>()
                    .unwrap(),
                index + 1
            );
            let notes: Vec<_> = measure
                .children()
                .filter(|n| n.has_tag_name("note"))
                .collect();
            if index == 2 {
                assert!(measure.children().any(|item| item.has_tag_name("print")
                    && item.attribute("new-system") == Some("yes")));
                assert!(!measure
                    .children()
                    .any(|item| item.has_tag_name("forward") || item.has_tag_name("backup")));
                assert_eq!(notes.len(), 1);
                assert!(notes[0].children().any(|n| n.has_tag_name("rest")));
                let duration = notes[0]
                    .children()
                    .find(|n| n.has_tag_name("duration"))
                    .unwrap()
                    .text()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap();
                let divisions = part
                    .descendants()
                    .find(|n| n.has_tag_name("divisions"))
                    .unwrap()
                    .text()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap();
                assert_eq!(duration, 4 * divisions);
            } else {
                let actual = notes
                    .iter()
                    .map(|n| {
                        let step = n
                            .descendants()
                            .find(|n| n.has_tag_name("step"))
                            .unwrap()
                            .text()
                            .unwrap();
                        let octave = n
                            .descendants()
                            .find(|n| n.has_tag_name("octave"))
                            .unwrap()
                            .text()
                            .unwrap();
                        format!("{step}{octave}")
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                assert_eq!(actual, expected_notes);
            }
        }
    }
}

#[test]
fn missing_opening_meter_is_reported_once_for_all_parts_in_both_languages() {
    let work = tempfile::tempdir().unwrap();
    let input = work.path().join("ensemble-without-meter.pdf");
    fs::write(&input, ensemble_exercise()).unwrap();
    for (locale, prefix) in [
        (
            "en_US.UTF-8",
            "The opening time signature could not be identified.",
        ),
        ("ru_RU.UTF-8", "Начальный размер такта не распознан."),
    ] {
        let output = work.path().join(format!("{locale}.musicxml"));
        let result = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
            .args([&input, &output])
            .env("LC_ALL", locale)
            .output()
            .unwrap();
        assert!(result.status.success());
        let stderr = String::from_utf8(result.stderr).unwrap();
        let warnings: Vec<_> = stderr.lines().filter(|w| w.starts_with(prefix)).collect();
        assert_eq!(warnings.len(), 1, "{stderr}");
        let xml = fs::read_to_string(output).unwrap();
        let doc = roxmltree::Document::parse(&xml).unwrap();
        assert!(!doc.descendants().any(|e| e.has_tag_name("time")));
        assert_eq!(
            doc.descendants()
                .filter(|e| e.has_tag_name("miscellaneous-field")
                    && e.attribute("name") == Some("recognition-warning")
                    && e.text() == Some(warnings[0]))
                .count(),
            1
        );
    }
}
