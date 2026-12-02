use crate::marks::{Direction, DirectionKind};
use crate::notation::RecognizedStaff;
use crate::vision::{GrayPage, Staff};

// Tight-normalized luminance masks rendered from SMuFL pedal symbols and
// common serif text. Each record is (kind, original aspect ratio, 32×16 ink).
const MASKS: &[u8] = include_bytes!("data/pedal.bin");
const N: usize = 32 * 16;
#[derive(Clone, Copy, Debug)]
struct Box2 {
    l: usize,
    r: usize,
    t: usize,
    b: usize,
}
impl Box2 {
    fn w(self) -> usize {
        self.r - self.l + 1
    }
    fn h(self) -> usize {
        self.b - self.t + 1
    }
    fn union(self, other: Self) -> Self {
        Self {
            l: self.l.min(other.l),
            r: self.r.max(other.r),
            t: self.t.min(other.t),
            b: self.b.max(other.b),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mark {
    Mixed,
    Continue,
    Press,
    Release,
    Sost,
    LineStart,
    LineStop,
    Change,
}

fn components(page: &GrayPage, area: Box2) -> Vec<Box2> {
    let (w, h) = (area.w(), area.h());
    let mut ink: Vec<bool> = (area.t..=area.b)
        .flat_map(|y| {
            page.pixels[y * page.width + area.l..=y * page.width + area.r]
                .iter()
                .map(|&v| v < 203)
        })
        .collect();
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for index in 0..ink.len() {
        if !ink[index] {
            continue;
        }
        ink[index] = false;
        stack.push(index);
        let x = index % w;
        let y = index / w;
        let mut b = Box2 {
            l: x,
            r: x,
            t: y,
            b: y,
        };
        let mut count = 0;
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            count += 1;
            b.l = b.l.min(x);
            b.r = b.r.max(x);
            b.t = b.t.min(y);
            b.b = b.b.max(y);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let k = ny * w + nx;
                    if ink[k] {
                        ink[k] = false;
                        stack.push(k);
                    }
                }
            }
        }
        if count >= 2 && b.t > 0 && b.b + 1 < h {
            out.push(Box2 {
                l: b.l + area.l,
                r: b.r + area.l,
                t: b.t + area.t,
                b: b.b + area.t,
            });
        }
    }
    out.sort_by_key(|r| (r.l, r.t));
    out
}

fn similarity(page: &GrayPage, region: Box2) -> (u8, f32) {
    let ratio = region.w() as f32 / region.h() as f32;
    let mut norm = [0f32; N];
    for (i, p) in norm.iter_mut().enumerate() {
        let (x, y) = (i % 32, i / 32);
        let x0 = region.l + x * region.w() / 32;
        let x1 = (region.l + (x + 1) * region.w() / 32).max(x0 + 1);
        let y0 = region.t + y * region.h() / 16;
        let y1 = (region.t + (y + 1) * region.h() / 16).max(y0 + 1);
        let mut sum = 0.0;
        for yy in y0..y1 {
            for v in &page.pixels[yy * page.width + x0..yy * page.width + x1] {
                sum += (255u32 - u32::from(*v)) as f32;
            }
        }
        *p = sum / ((x1 - x0) * (y1 - y0)) as f32;
    }
    let mean = norm.iter().sum::<f32>() / N as f32;
    for p in &mut norm {
        *p -= mean;
    }
    let length = norm.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.);
    let mut best = (0, 0.);
    for mask in MASKS.as_chunks::<{ N + 5 }>().0 {
        let aspect = f32::from_le_bytes(mask[1..5].try_into().unwrap());
        let delta = (ratio / aspect).ln().abs();
        if delta > 0.27 {
            continue;
        }
        let glyph = &mask[5..];
        let avg = glyph.iter().map(|v| *v as f32).sum::<f32>() / N as f32;
        let mut dot = 0.;
        let mut energy = 0.;
        for (&p, &g) in norm.iter().zip(glyph) {
            let q = g as f32 - avg;
            dot += p * q;
            energy += q * q;
        }
        let score = dot / (length * energy.sqrt().max(1.)) - 0.12 * delta;
        if score > best.1 {
            best = (mask[0], score);
        }
    }
    best
}

fn symbols(page: &GrayPage, area: Box2, s: f32) -> Vec<(Box2, f32, Mark, f32)> {
    let pieces: Vec<_> = components(page, area)
        .into_iter()
        .filter(|b| b.w() as f32 <= 5.2 * s && b.h() as f32 <= 2.4 * s)
        .collect();
    let mut hits = Vec::new();
    for (i, &first) in pieces.iter().enumerate() {
        let mut b = first;
        for (offset, &item) in pieces[i..].iter().take(8).enumerate() {
            if offset > 0 {
                if item.l as f32 > b.r as f32 + 0.38 * s {
                    break;
                }
                if item.b as f32 + 0.23 * s < b.t as f32 || item.t as f32 > b.b as f32 + 0.23 * s {
                    continue;
                }
                b = b.union(item);
            }
            if (b.h() as f32) < 0.48 * s || (b.w() as f32) < 0.38 * s {
                continue;
            }
            if b.h() as f32 > 2.55 * s || b.w() as f32 > 5.6 * s {
                break;
            }
            let (kind, score) = similarity(page, b);
            let threshold = if kind == 1 {
                0.72
            } else if kind == 0 {
                0.50
            } else {
                0.62
            };
            if score >= threshold {
                let mark = match kind {
                    0 => Mark::Press,
                    1 => Mark::Release,
                    _ => Mark::Sost,
                };
                let x = if mark == Mark::Release {
                    (b.l + b.r) as f32 * 0.5
                } else {
                    b.l as f32
                };
                hits.push((score, b, x, mark));
            }
        }
    }
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<(Box2, f32, Mark, f32)> = Vec::new();
    for (score, b, x, k) in hits {
        if !kept
            .iter()
            .any(|(a, _, _, _)| b.l <= a.r && b.r >= a.l && b.t <= a.b && b.b >= a.t)
        {
            kept.push((b, x, k, score));
        }
    }
    kept
}

#[derive(Clone, Copy)]
struct Rail {
    x: usize,
    end: usize,
    y: usize,
}
fn brackets(
    page: &GrayPage,
    area: Box2,
    s: f32,
    signs: &mut Vec<(Box2, f32, Mark, f32)>,
) -> Vec<(f32, Mark)> {
    let dark = |x: usize, y: usize| page.pixels[y * page.width + x] < 172;
    let mut rails: Vec<Rail> = Vec::new();
    for y in area.t..=area.b {
        let mut x = area.l;
        while x <= area.r {
            if !dark(x, y) {
                x += 1;
                continue;
            }
            let start = x;
            while x <= area.r && dark(x, y) {
                x += 1;
            }
            let end = x - 1;
            if ((end - start) as f32) < 2.5 * s {
                continue;
            }
            // Reject thick beams and the horizontal strokes of characters.
            let before = y.saturating_sub((s * 0.22).ceil() as usize);
            let after = (y + (s * 0.22).ceil() as usize).min(page.height - 1);
            let neighbours = (start..=end)
                .step_by(2)
                .filter(|&xx| dark(xx, before) || dark(xx, after))
                .count();
            if neighbours * 5 > (end - start + 1) {
                continue;
            }
            if let Some(previous) = rails
                .iter_mut()
                .rev()
                .take_while(|r| y.abs_diff(r.y) as f32 <= s * 0.2)
                .find(|r| {
                    r.x.abs_diff(start) as f32 <= s * 0.22 && r.end.abs_diff(end) as f32 <= s * 0.22
                })
            {
                if end - start > previous.end - previous.x {
                    *previous = Rail { x: start, end, y };
                }
            } else {
                rails.push(Rail { x: start, end, y });
            }
        }
    }
    let hook = |x: usize, y: usize| {
        let depth = (s * 0.50).ceil() as usize;
        if y < depth {
            return false;
        }
        let wiggle = (s * 0.12).ceil() as usize;
        (1..=depth)
            .filter(|d| {
                (x.saturating_sub(wiggle)..=(x + wiggle).min(page.width - 1))
                    .any(|xx| dark(xx, y - d))
            })
            .count()
            * 10
            >= depth * 9
    };
    let notch = |a: Rail, b: Rail| {
        let gap = b.x.saturating_sub(a.end);
        if a.end >= b.x
            || (gap as f32) < s * 0.35
            || gap as f32 > s * 2.7
            || (b.y.abs_diff(a.y) as f32) > s * 0.18
        {
            return false;
        }
        let mut heights = Vec::new();
        for x in a.end..=b.x {
            let max_h = (s * 1.6).ceil() as usize;
            let peak = (0..=max_h.min(a.y)).filter(|&d| dark(x, a.y - d)).max();
            heights.push(peak.unwrap_or(0) as f32);
        }
        let peak = heights.iter().copied().fold(0., f32::max);
        if peak < s * 0.32 || peak > s * 1.5 {
            return false;
        }
        let mid = gap as f32 * 0.5;
        let agree = heights
            .iter()
            .enumerate()
            .filter(|(i, h)| {
                let expected = peak * (1. - (*i as f32 - mid).abs() / mid);
                (**h - expected).abs() < s * 0.26
            })
            .count();
        agree * 10 >= heights.len() * 8
    };
    rails.sort_by_key(|r| r.x);
    let mut used = vec![false; rails.len()];
    let mut result = Vec::new();
    for i in 0..rails.len() {
        if used[i] {
            continue;
        }
        let first = rails[i];
        let mut last = first;
        let mut changes = Vec::new();
        for j in i + 1..rails.len() {
            if rails[j].x as f32 > last.end as f32 + 2.7 * s {
                break;
            }
            if !used[j] && notch(last, rails[j]) {
                changes.push((last.end + rails[j].x) as f32 * 0.5);
                used[j] = true;
                last = rails[j];
            }
        }
        if hook(last.end, last.y) {
            let sign = signs.iter().position(|(b, _, kind, _)| {
                *kind == Mark::Press
                    && first.x + s as usize / 5 >= b.r
                    && first.x as f32 <= b.r as f32 + 2.2 * s
                    && b.b.abs_diff(first.y) as f32 <= s * 0.4
            });
            if let Some(idx) = sign {
                let (b, x, _, _) = signs.remove(idx);
                let is_parenthesis = |lo: usize, hi: usize| {
                    let top = b.t;
                    if lo >= hi || hi >= page.width {
                        return false;
                    }
                    let ys = (top..=b.b)
                        .filter(|&y| (lo..hi).any(|x| dark(x, y)))
                        .count();
                    ys as f32 > b.h() as f32 * 0.78
                };
                let paired = is_parenthesis(b.l.saturating_sub((s * 0.95) as usize), b.l)
                    && is_parenthesis(b.r + 1, first.x.saturating_sub(1));
                result.push((x, if paired { Mark::Continue } else { Mark::Mixed }));
                result.extend(changes.into_iter().map(|x| (x, Mark::Change)));
                result.push((last.end as f32, Mark::LineStop));
                continue;
            }
        }
        // Open-ended horizontal rules alone do not identify a pedal.
        if !(hook(first.x, first.y) && hook(last.end, last.y)) && changes.is_empty() {
            continue;
        }
        if hook(first.x, first.y) {
            result.push((first.x as f32, Mark::LineStart));
        }
        result.extend(changes.into_iter().map(|x| (x, Mark::Change)));
        if hook(last.end, last.y) {
            result.push((last.end as f32, Mark::LineStop));
        }
    }
    result
}

fn below(page: &GrayPage, staff: &Staff, next: Option<&Staff>) -> Vec<(f32, Mark)> {
    let s = staff.spacing;
    let t = (staff.top + 4.22 * s).ceil().max(0.) as usize;
    let b = ((staff.top + 10.2 * s) as usize).min(page.height - 1).min(
        next.map_or(usize::MAX, |other| {
            (other.top - other.spacing * 0.9).max(0.) as usize
        }),
    );
    if t >= b {
        return Vec::new();
    }
    let area = Box2 {
        l: staff.left.saturating_sub(s as usize),
        r: (staff.right + s as usize).min(page.width - 1),
        t,
        b,
    };
    let mut signs = symbols(page, area, s);
    let mut out = brackets(page, area, s, &mut signs);
    out.extend(
        signs
            .into_iter()
            .filter(|(_, _, _, score)| *score >= 0.62)
            .map(|(_, x, k, _)| (x, k)),
    );
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

pub fn read(page: &GrayPage, rows: &[RecognizedStaff]) -> Vec<Direction> {
    let mut result = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let symbols = below(page, &row.staff, rows.get(index + 1).map(|r| &r.staff));
        let nearest = |x: f32| {
            row.events
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (a.x - x).abs().total_cmp(&(b.x - x).abs()))
                .map(|(i, _)| i)
        };
        let mut positions = symbols.into_iter().peekable();
        while let Some((x, mark)) = positions.next() {
            // An adjacent release-star and "Ped." on the same rhythmic anchor
            // denote a pedal retake, while separated symbols retain both times.
            if let Some(&(press, Mark::Press)) = positions.peek() {
                if mark == Mark::Release
                    && press - x <= row.staff.spacing
                    && nearest(x).is_some()
                    && nearest(x) == nearest(press)
                {
                    result.push(Direction {
                        staff: index,
                        x: press,
                        above: false,
                        kind: DirectionKind::PedalChange,
                    });
                    positions.next();
                    continue;
                }
            }
            let kind = match mark {
                Mark::Mixed => DirectionKind::PedalSignLineStart,
                Mark::Continue => DirectionKind::PedalContinue,
                Mark::Press => DirectionKind::PedalStart,
                Mark::Release => DirectionKind::PedalStop,
                Mark::Sost => DirectionKind::PedalSostenuto,
                Mark::LineStart => DirectionKind::PedalLineStart,
                Mark::LineStop => DirectionKind::PedalLineStop,
                Mark::Change => DirectionKind::PedalLineChange,
            };
            result.push(Direction {
                staff: index,
                x,
                above: false,
                kind,
            });
        }
    }
    result
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn distinguishes_text_stars_and_hooked_pedal_changes_from_hairpins_and_rules() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pedal-marks.pdf");
        crate::vision::for_pages(&path, false, |_, _, page| {
            let staves = crate::vision::staffs(&page);
            assert_eq!(staves.len(), 2);
            let signs = below(&page, &staves[0], Some(&staves[1]));
            let line = below(&page, &staves[1], None);
            for (marks, expected) in [
                (
                    signs,
                    vec![
                        (380., Mark::Sost),
                        (840., Mark::Release),
                        (1130., Mark::Press),
                        (1634., Mark::Release),
                        (1655., Mark::Press),
                    ],
                ),
                (
                    line,
                    vec![
                        (310., Mark::LineStart),
                        (669., Mark::Change),
                        (1020., Mark::LineStop),
                    ],
                ),
            ] {
                assert_eq!(marks.len(), expected.len());
                for ((x, actual), (target, kind)) in marks.into_iter().zip(expected) {
                    assert_eq!(actual, kind);
                    assert!((x - target).abs() < 4.);
                }
            }
            Ok(())
        })
        .unwrap();
    }
}
