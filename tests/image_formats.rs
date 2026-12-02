#![cfg(target_os = "macos")]

use std::fs;
use std::path::Path;
use std::process::Command;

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

fn run_offline(input: &Path, output: &Path) {
    let dir = tempfile::tempdir().unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", dir.path())
        .env_remove("AUDIVERIS_BIN")
        .env_remove("HOMR_BIN")
        .arg(input)
        .arg(output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}: {}",
        input.display(),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn recognizes_all_raster_image_formats_transparency_dark_mode_exif_and_multipage_tiff() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let py = root.join("omr-runtime/bin/python");
    let scan_pdf = root.join("examples/scan.pdf");
    let expected_xml = fs::read_to_string(root.join("examples/reference.musicxml")).unwrap();
    let expected_all = pitches(&expected_xml);
    let expected_page1 = expected_all[..16].to_vec();

    let work = tempfile::tempdir().unwrap();

    // Generate test images in PNG (transparent RGBA), JPEG (with EXIF orientation 6),
    // WebP, BMP, GIF, AVIF, dark-mode PNG, PGM, and 2-page TIFF from page 1 & 2 of scan.pdf.
    let gen_script = r#"
import sys
from pathlib import Path
import pypdfium2 as pdfium
from PIL import Image

pdf_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
doc = pdfium.PdfDocument(str(pdf_path))
p1 = doc[0].render(scale=300/72).to_pil().convert("L")
p2 = doc[1].render(scale=300/72).to_pil().convert("L")

# 1. Transparent RGBA PNG (white paper -> alpha 0, ink -> black opaque)
rgba = Image.new("RGBA", p1.size, (0, 0, 0, 0))
px_g = p1.load()
px_a = rgba.load()
for y in range(p1.height):
    for x in range(p1.width):
        v = px_g[x, y]
        if v < 220:
            px_a[x, y] = (0, 0, 0, 255 - v)
rgba.save(out_dir / "transparent.png")

# 2. JPEG rotated 90 CW in pixel buffer with EXIF Orientation = 6 (90 CW)
rot = p1.convert("RGB").transpose(Image.Transpose.ROTATE_90)
exif = rot.getexif()
# Orientation = 6 means stored pixels are rotated 90 CCW (so viewer rotates 90 CW)
exif[0x0112] = 6
rot.save(out_dir / "exif_rotated.jpg", quality=92, exif=exif.tobytes())

# 3. WebP, BMP, GIF, AVIF, PGM
p1.convert("RGB").save(out_dir / "score.webp", quality=90)
p1.convert("RGB").save(out_dir / "score.bmp")
p1.convert("P").save(out_dir / "score.gif")
p1.convert("RGB").save(out_dir / "score.avif", quality=85)
with open(out_dir / "score.pgm", "wb") as f:
    f.write(f"P5\n{p1.width} {p1.height}\n255\n".encode("ascii"))
    f.write(p1.tobytes())

# 4. Dark-mode screenshot PNG (light notation on #181818 dark background)
dark = p1.point(lambda v: max(20, 255 - v))
dark.convert("RGB").save(out_dir / "dark_mode.png")

# 5. Multi-page TIFF (both pages)
p1.save(out_dir / "two_pages.tiff", save_all=True, append_images=[p2], compression="tiff_deflate")
"#;

    let gen = Command::new(&py)
        .arg("-c")
        .arg(gen_script)
        .arg(&scan_pdf)
        .arg(work.path())
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(
        gen.status.success(),
        "{}",
        String::from_utf8_lossy(&gen.stderr)
    );

    for name in [
        "transparent.png",
        "exif_rotated.jpg",
        "score.webp",
        "score.bmp",
        "score.gif",
        "score.avif",
        "score.pgm",
        "dark_mode.png",
    ] {
        let in_path = work.path().join(name);
        let out_path = work.path().join(format!("{name}.musicxml"));
        run_offline(&in_path, &out_path);
        let xml = fs::read_to_string(&out_path).unwrap();
        assert_eq!(pitches(&xml), expected_page1, "Mismatch on format {name}");
    }

    // Multi-page TIFF must decode both pages (all 32 quarter notes across 8 measures)
    let tiff_out = work.path().join("two_pages.musicxml");
    run_offline(&work.path().join("two_pages.tiff"), &tiff_out);
    let tiff_xml = fs::read_to_string(&tiff_out).unwrap();
    assert_eq!(pitches(&tiff_xml), expected_all);
    assert_eq!(tiff_xml.matches("</measure>").count(), 8);

    // Corrupt image leaves no output file
    let bad_img = work.path().join("corrupt.png");
    let bad_out = work.path().join("corrupt.musicxml");
    fs::write(&bad_img, b"\x89PNG\r\n\x1a\nbroken").unwrap();
    let bad_run = Command::new(env!("CARGO_BIN_EXE_pdf-to-mxml"))
        .env("PATH", work.path())
        .arg(&bad_img)
        .arg(&bad_out)
        .output()
        .unwrap();
    assert!(!bad_run.status.success());
    assert!(!bad_out.exists());
}

#[test]
fn recognizes_guitar_tab_and_exports_musicxml_and_gp5() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let py = root.join("omr-runtime/bin/python");
    let work = tempfile::tempdir().unwrap();

    // Synthesize both a 6-line graphical guitar TAB PNG and an ASCII dashed TAB PNG
    let gen_tabs = r#"
import sys
from pathlib import Path
import cv2
import numpy as np

out_dir = Path(sys.argv[1])

# 1. Graphical 6-line TAB with rhythm stems & ♩ = 120
img = np.full((420, 1200, 3), 255, dtype=np.uint8)
cv2.putText(img, "Guitar Study", (460, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(img, "q = 120", (90, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
y0, sp = 140, 24
for i in range(6):
    y = y0 + i * sp
    cv2.line(img, (80, y), (1120, y), (40, 40, 40), 2)
for bx in (80, 610, 1120):
    cv2.line(img, (bx, y0), (bx, y0 + 5 * sp), (0, 0, 0), 2)
for idx, ch in enumerate(["T", "A", "B"]):
    cv2.putText(img, ch, (96, y0 + 36 + idx * 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2, cv2.LINE_AA)

notes = [(210, 5, "0"), (310, 4, "2"), (410, 3, "4"), (510, 2, "5"),
         (700, 1, "7"), (800, 0, "12"), (900, 1, "10"), (1000, 2, "9")]
stem_bot = y0 + 5 * sp + 44
for nx, s_idx, txt in notes:
    ny = y0 + s_idx * sp
    w_box = 16 * len(txt)
    cv2.rectangle(img, (nx - w_box // 2 - 2, ny - 10), (nx + w_box // 2 + 2, ny + 10), (255, 255, 255), -1)
    cv2.putText(img, txt, (nx - w_box // 2, ny + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(img, (nx, y0 + 5 * sp + 12), (nx, stem_bot), (0, 0, 0), 2)
cv2.imwrite(str(out_dir / "graphical_tab.png"), img)

# 2. ASCII dashed 6-line TAB (with genuine separated monospace dashes)
ascii_img = np.full((380, 1180, 3), 255, dtype=np.uint8)
cv2.putText(ascii_img, "Tuning: E A D G B E", (40, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
lines = [
    "e|---12----10----|----8-----7----|",
    "B|--------12-----|---------8-----|",
    "G|---------------|---------------|",
    "D|---------------|---------------|",
    "A|---------------|---------------|",
    "E|---------------|---------------|",
]
for r_i, ln in enumerate(lines):
    yy = 92 + r_i * 38
    for c_i, ch in enumerate(ln):
        xx = 40 + c_i * 28
        if ch == "-":
            cv2.line(ascii_img, (xx + 4, yy - 7), (xx + 20, yy - 7), (20, 20, 20), 2)
        elif ch == "|":
            cv2.line(ascii_img, (xx + 12, yy - 22), (xx + 12, yy + 6), (20, 20, 20), 2)
        else:
            cv2.putText(ascii_img, ch, (xx + 4, yy + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
cv2.imwrite(str(out_dir / "ascii_tab.png"), ascii_img)
"#;

    let gen = Command::new(&py)
        .arg("-c")
        .arg(gen_tabs)
        .arg(work.path())
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(gen.status.success(), "{}", String::from_utf8_lossy(&gen.stderr));

    // Convert graphical_tab.png -> MusicXML and .gp5
    let g_in = work.path().join("graphical_tab.png");
    let g_xml = work.path().join("graphical_tab.musicxml");
    let g_gp5 = work.path().join("graphical_tab.gp5");
    run_offline(&g_in, &g_xml);
    run_offline(&g_in, &g_gp5);

    let xml_text = fs::read_to_string(&g_xml).unwrap();
    assert!(xml_text.contains("<sign>TAB</sign>"), "Expected TAB clef in MusicXML");
    assert!(xml_text.contains("<fret>12</fret>"), "Expected fret 12 in MusicXML");
    assert!(xml_text.contains("<per-minute>120</per-minute>"), "Expected BPM 120 in MusicXML");

    let gp5_bytes = fs::read(&g_gp5).unwrap();
    assert!(
        gp5_bytes.windows(24).any(|w| w == b"FICHIER GUITAR PRO v5.10"),
        "Expected valid Guitar Pro 5.10 binary header"
    );

    // Convert ascii_tab.png -> .gp5 and verify pyguitarpro parses notes cleanly
    let a_in = work.path().join("ascii_tab.png");
    let a_gp5 = work.path().join("ascii_tab.gp5");
    run_offline(&a_in, &a_gp5);

    let verify_gp5 = Command::new(&py)
        .arg("-c")
        .arg("import sys, guitarpro as gp; s = gp.parse(sys.argv[1]); s2 = gp.parse(sys.argv[2]); assert s.tempo == 120; n1 = sum(len(b.notes) for t in s.tracks for m in t.measures for v in m.voices for b in v.beats); n2 = sum(len(b.notes) for t in s2.tracks for m in t.measures for v in m.voices for b in v.beats); assert n1 >= 6 and n2 >= 4, (n1, n2)")
        .arg(&g_gp5)
        .arg(&a_gp5)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(
        verify_gp5.status.success(),
        "{}",
        String::from_utf8_lossy(&verify_gp5.stderr)
    );
}
