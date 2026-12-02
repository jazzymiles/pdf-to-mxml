//! Staff-relative matching of header glyphs. The normalized masks come from
//! Bravura Text. See licenses/Bravura-OFL.txt for attribution and license.
use crate::vision::{GrayPage, Staff};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clef {
    Treble,
    Bass,
    Alto,
    Tenor,
}

#[derive(Debug)]
pub struct Header {
    pub clef: Option<Clef>,
    pub fifths: Option<i8>,
    pub time: Option<(u8, u8)>,
    pub music_start: usize,
}

const MASKS: &[u8] = include_bytes!("data/signatures.bin");
const UNIT: f32 = 8.0;
const W: usize = 240;
const H: usize = 88;
const TOP: f32 = -3.0;

struct Patch {
    ink: Vec<f32>,
    invisible: [bool; H],
}

impl Patch {
    fn new(page: &GrayPage, staff: &Staff) -> Self {
        let mut ink = vec![0.0; W * H];
        let mut invisible = [false; H];
        for y in 0..H {
            let py = (staff.top + (TOP + y as f32 / UNIT) * staff.spacing).round() as isize;
            if py < 0 || py as usize >= page.height {
                continue;
            }
            let mut background = [255u8; W];
            for (x, pixel) in background.iter_mut().enumerate() {
                let px = staff.left + (x as f32 / UNIT * staff.spacing).round() as usize;
                if px >= page.width || px > staff.right {
                    break;
                }
                *pixel = page.pixels[py as usize * page.width + px];
            }
            let mut sorted = background;
            let floor = if staff_row(y) {
                *sorted.select_nth_unstable(W / 2).1 as f32
            } else {
                255.0
            };
            invisible[y] = floor < 75.0;
            for x in 0..W {
                ink[y * W + x] = ((floor - 12.0 - background[x] as f32) / (floor - 45.0).max(15.0))
                    .clamp(0.0, 1.0);
            }
        }
        Self { ink, invisible }
    }

    fn columns(&self, x0: f32, x1: f32, y0: f32, y1: f32) -> Vec<(f32, f32)> {
        let mut runs: Vec<(f32, f32)> = Vec::new();
        for x in (x0 * UNIT).floor().max(0.0) as usize..(x1 * UNIT).ceil().min(W as f32) as usize {
            let mut ink = 0.0;
            for y in ((y0 - TOP) * UNIT).round().max(0.0) as usize
                ..=((y1 - TOP) * UNIT).round().min(H as f32 - 1.0) as usize
            {
                if !self.invisible[y] {
                    ink += self.ink[y * W + x];
                }
            }
            if ink < 1.15 {
                continue;
            }
            let pos = x as f32 / UNIT;
            if let Some(run) = runs.last_mut() {
                if pos - run.1 <= 0.24 {
                    run.1 = pos + 1.0 / UNIT;
                    continue;
                }
            }
            runs.push((pos, pos + 1.0 / UNIT));
        }
        runs
    }

    fn similarity(&self, kind: usize, left: f32, top: f32, width: f32, height: f32) -> f32 {
        const GW: usize = 16;
        const GH: usize = 24;
        let glyph = &MASKS[kind * GW * GH..(kind + 1) * GW * GH];
        let mut dot = 0.0;
        let mut a = 0.0;
        let mut b = 0.0;
        let xs: [usize; GW] = std::array::from_fn(|i| {
            ((left + (i as f32 + 0.5) * width / GW as f32) * UNIT)
                .round()
                .clamp(0.0, (W - 1) as f32) as usize
        });
        for j in 0..GH {
            let y = ((top - TOP + (j as f32 + 0.5) * height / GH as f32) * UNIT).round() as isize;
            if y < 0 || y as usize >= H || self.invisible[y as usize] {
                continue;
            }
            for (i, &x) in xs.iter().enumerate() {
                let actual = self.ink[y as usize * W + x];
                let expected = glyph[j * GW + i] as f32 / 255.0;
                dot += actual * expected;
                a += actual * actual;
                b += expected * expected;
            }
        }
        // Dice on grayscale ink penalizes empty boxes and spurious strokes.
        2.0 * dot / (a + b).max(0.001)
    }
}

fn staff_row(row: usize) -> bool {
    let v = TOP + row as f32 / UNIT;
    (-0.25..=4.25).contains(&v) && (v - v.round()).abs() <= 0.20
}

#[derive(Clone, Copy, Debug, Default)]
struct Hit {
    score: f32,
    left: f32,
    right: f32,
}

impl Hit {
    fn record(&mut self, score: f32, left: f32, width: f32) {
        if score > self.score {
            *self = Self {
                score,
                left,
                right: left + width,
            };
        }
    }
}

// Use ink at plausible positions as horizontal anchors. Several runs can belong
// to one glyph, e.g. the dots on an F clef are separate from its body.
fn match_shape(p: &Patch, kind: usize, x0: f32, x1: f32, center: f32, h: f32, w: f32) -> Hit {
    let runs = p.columns(
        x0,
        (x1 + 1.3 * w).min(W as f32 / UNIT),
        center - h * 0.52,
        center + h * 0.52,
    );
    let mut best = Hit::default();
    for (i, &(l, _)) in runs.iter().enumerate() {
        if l > x1 + 0.25 {
            break;
        }
        let mut widths = Vec::new();
        for &(_, r) in runs.iter().skip(i).take(7) {
            let size = r - l;
            if size > 1.42 * w {
                break;
            }
            if size >= 0.68 * w {
                widths.push(size);
            }
        }
        if widths.is_empty() {
            widths.extend([w * 0.87, w, w * 1.12]);
        }
        for width in widths {
            for dx in [-0.125, 0.0, 0.125] {
                let left = (l + dx).max(0.0);
                for size in [0.83, 1.0, 1.12] {
                    let height = h * size;
                    for dy in [-0.24, 0.0, 0.24] {
                        best.record(
                            p.similarity(kind, left, center - height / 2.0 + dy, width, height),
                            left,
                            width,
                        );
                    }
                }
            }
        }
    }
    best
}

// A heavy brace can merge with the clef in the horizontal ink projection.
// Search the small left margin directly, including offsets inside a merged blob.
fn match_margin(p: &Patch, kind: usize, x0: f32, x1: f32, center: f32, h: f32, w: f32) -> Hit {
    let mut best = Hit::default();
    for x in (x0 * UNIT).floor().max(0.0) as usize..=(x1 * UNIT).ceil() as usize {
        let left = x as f32 / UNIT;
        for sx in [0.78, 0.9, 1.0, 1.13] {
            let width = w * sx;
            for sy in [0.86, 0.96, 1.06, 1.15] {
                let height = h * sy;
                for dy in [-0.38, -0.13, 0.12, 0.37] {
                    best.record(
                        p.similarity(kind, left, center - height / 2. + dy, width, height),
                        left,
                        width,
                    );
                }
            }
        }
    }
    best
}

fn clef(p: &Patch) -> Option<(Clef, Hit)> {
    let forms = [
        (Clef::Treble, 0, 2.0, 7.0, 2.55),
        (Clef::Bass, 1, 1.72, 3.8, 2.8),
        (Clef::Alto, 2, 2.0, 4.0, 2.7),
        (Clef::Tenor, 2, 1.0, 4.0, 2.7),
    ];
    let mut hits = forms.map(|(c, id, y, h, w)| (c, match_margin(p, id, 0.0, 4.0, y, h, w)));
    // A treble clef extends on both sides of the staff. This extra evidence
    // separates it from the blocky strokes of a C clef next to a heavy brace.
    let treble = hits[0].1;
    let tail_ink = |top: f32, bottom: f32| {
        let mut sum = 0.;
        let mut cells = 0;
        for y in ((top - TOP) * UNIT) as usize..=((bottom - TOP) * UNIT) as usize {
            for x in (treble.left * UNIT) as usize..(treble.right * UNIT) as usize {
                sum += p.ink[y * W + x];
                cells += 1;
            }
        }
        sum / (cells as f32).max(1.0)
    };
    if treble.score > 0.70 && tail_ink(-1.25, -0.5) > 0.12 && tail_ink(4.5, 5.25) > 0.10 {
        hits[0].1.score += 0.06;
    }
    hits.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let (c, best) = hits[0];
    (best.score >= 0.62 && best.score >= hits[1].1.score + 0.045).then_some((c, best))
}

// Key-signature accidentals use the same typeface throughout a staff. Once
// the first glyph is identified, correlate its actual ink with the expected
// successive pitch positions. This remains useful when the scan has thin stems.
fn repeated_accidental(
    p: &Patch,
    first: Hit,
    center: f32,
    target: f32,
    after: f32,
    height: f32,
) -> Hit {
    let width = first.right - first.left;
    let mut best = Hit::default();
    for shift in -2..=7 {
        let left = after + shift as f32 / UNIT;
        for dy in [-0.125, 0.0, 0.125] {
            let mut a = 0.;
            let mut b = 0.;
            let mut dot = 0.;
            for j in 0..22 {
                let v = ((j as f32 + 0.5) / 22. - 0.5) * height;
                let y = ((center + v - TOP) * UNIT).round() as usize;
                let ty = ((target + v + dy - TOP) * UNIT).round() as usize;
                if y >= H || ty >= H || p.invisible[y] || p.invisible[ty] {
                    continue;
                }
                for i in 0..12 {
                    let u = width * (i as f32 + 0.5) / 12.;
                    let x = ((first.left + u) * UNIT).round() as usize;
                    let tx = ((left + u) * UNIT).round() as usize;
                    if tx >= W || x >= W {
                        continue;
                    }
                    let initial = p.ink[y * W + x];
                    let next = p.ink[ty * W + tx];
                    dot += initial * next;
                    a += initial * initial;
                    b += next * next;
                }
            }
            best.record(2. * dot / (a + b).max(0.001), left, width);
        }
    }
    best
}

fn key(p: &Patch, clef: Clef, x0: f32) -> (Option<i8>, f32) {
    let (delta, flats) = match clef {
        Clef::Treble => (0.0, [2., 0.5, 2.5, 1., 3., 1.5, 3.5]),
        Clef::Bass => (1.0, [3., 1.5, 3.5, 2., 4., 2.5, 1.]),
        Clef::Alto => (0.5, [2.5, 1., 3., 1.5, 3.5, 2., 4.]),
        Clef::Tenor => (-0.5, [1.5, 0., 2., 0.5, 2.5, 1., 3.]),
    };
    let sharps = [0., 1.5, -0.5, 1., 2.5, 0.5, 2.].map(|v| v + delta);
    let mut best: (i8, f32, f32) = (0, x0, 0.0);
    for (kind, ys) in [(3, sharps), (4, flats)] {
        let mut x = x0;
        let mut count = 0;
        let mut first = 0.0;
        let mut reference: Option<(Hit, f32)> = None;
        for pitch_y in ys {
            let (y, h, w) = if kind == 3 {
                (pitch_y, 2.8, 1.0)
            } else {
                (pitch_y - 0.68, 2.5, 0.95)
            };
            let mut hit = match_shape(
                p,
                kind,
                x - 0.10,
                x + if count == 0 { 1.5 } else { 0.6 },
                y,
                h,
                w,
            );
            if let Some((initial, center)) = reference {
                let repeat = repeated_accidental(p, initial, center, y, x, h);
                if repeat.score >= 0.76 && repeat.score > hit.score {
                    hit = repeat;
                }
            }
            if hit.score < (if kind == 3 { 0.59 } else { 0.72 }) || hit.right <= x + 0.45 {
                break;
            }
            if count == 0 {
                first = hit.score;
                reference = Some((hit, y));
            }
            count += 1;
            x = hit.right;
        }
        if count > 0 && first > best.2 {
            best = (if kind == 3 { count } else { -count }, x, first);
        }
    }
    (if best.0 == 0 { None } else { Some(best.0) }, best.1)
}

fn digit(p: &Patch, x: f32, y: f32, denominator: bool) -> (u8, Hit) {
    let widths = [1.73, 1.2, 1.65, 1.55, 1.73, 1.48, 1.6, 1.62, 1.6, 1.6];
    let mut best = (0, Hit::default());
    for (d, &width) in widths.iter().enumerate().skip(1) {
        if denominator && !matches!(d, 2 | 4 | 8) {
            continue;
        }
        let hit = match_shape(p, 7 + d, x - 0.15, x + 1.45, y, 2.0, width);
        if hit.score > best.1.score {
            best = (d as u8, hit);
        }
    }
    best
}

fn meter(p: &Patch, x: f32) -> (Option<(u8, u8)>, f32) {
    let (num, a) = digit(p, x, 1.0, false);
    let (den, b) = digit(p, x, 3.0, true);
    if a.score > 0.72 && b.score > 0.73 && (a.left - b.left).abs() < 0.45 {
        return (Some((num, den)), a.right.max(b.right));
    }
    let c = match_shape(p, 5, x - 0.10, x + 1.5, 2.0, 1.94, 1.50);
    // Some editions use a plain open arc for common time.
    let dense = match_margin(p, 5, x - 0.12, x + 2.55, 2.0, 1.94, 1.60);
    let c = if dense.score > 0.71 && dense.score > c.score {
        dense
    } else {
        c
    };
    let arc = match_shape(p, 17, x - 0.10, x + 1.5, 2.0, 1.56, 1.1);
    let dense_arc = match_margin(p, 17, x - 0.12, x + 2.55, 2., 1.62, 1.10);
    let arc = if dense_arc.score > 0.74 && dense_arc.score > arc.score {
        dense_arc
    } else {
        arc
    };
    let c = if arc.score > c.score { arc } else { c };
    let cut = match_shape(p, 6, x - 0.10, x + 1.5, 2.0, 2.90, 1.65);
    if cut.score > 0.68 && cut.score > c.score + 0.035 {
        return (Some((2, 2)), cut.right);
    }
    if c.score > 0.64 || arc.score > 0.60 {
        (Some((4, 4)), c.right)
    } else {
        (None, x)
    }
}

pub fn read_header(page: &GrayPage, staff: &Staff) -> Header {
    let mut header = Header {
        clef: None,
        fifths: None,
        time: None,
        music_start: staff.left,
    };
    if staff.spacing < 3.0 || staff.left >= staff.right || page.width == 0 || page.height == 0 {
        return header;
    }
    let p = Patch::new(page, staff);
    if let Some((c, hit)) = clef(&p) {
        let (key, x) = key(&p, c, hit.right);
        let (time, end) = meter(&p, x);
        header.clef = Some(c);
        header.fifths = key.or_else(|| time.map(|_| 0));
        header.time = time;
        header.music_start = (staff.left + (end * staff.spacing).round() as usize).min(staff.right);
    }
    header
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn reads_clef_and_visible_meter_on_raster_only_score() {
        let pdf = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scan.pdf");
        let mut headers = Vec::new();
        crate::vision::for_pages(&pdf, false, |_, _, page| {
            for staff in crate::vision::staffs(&page) {
                headers.push(read_header(&page, &staff));
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(headers.len(), 4);
        assert!(headers.iter().all(|h| h.clef == Some(Clef::Bass)));
        assert_eq!(headers[0].time, Some((4, 4)));
        assert!(headers[1..].iter().all(|h| h.time.is_none()));
    }
}
