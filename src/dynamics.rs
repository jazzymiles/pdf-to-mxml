//! Recognize dynamics in the whitespace outside the five-line staves.
use crate::marks::{Direction, DirectionKind};
use crate::notation::RecognizedStaff;
use crate::vision::GrayPage;

const SCALE: f32 = 12.0;
const MASKS: &[u8] = include_bytes!("data/dynamics.bin");
// Normalized silhouettes from SMuFL, with original notices in licenses/.
const LELAND: &[u8] = include_bytes!("data/dynamics-leland.bin");
const GLYPHS: &[(&str, f32)] = &[
    ("p", 0.96),
    ("f", 0.68),
    ("ppp", 2.66),
    ("pp", 1.83),
    ("mp", 2.03),
    ("mf", 1.41),
    ("ff", 1.08),
    ("fff", 1.44),
    ("fp", 1.11),
    ("sf", 1.02),
    ("sfp", 1.42),
    ("sfz", 1.23),
    ("sfzp", 1.80),
    ("rfz", 1.28),
];

#[derive(Clone, Copy, Debug)]
struct Rect {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
}
impl Rect {
    fn width(self) -> usize {
        self.right - self.left + 1
    }
    fn height(self) -> usize {
        self.bottom - self.top + 1
    }
    fn union(self, b: Self) -> Self {
        Self {
            left: self.left.min(b.left),
            right: self.right.max(b.right),
            top: self.top.min(b.top),
            bottom: self.bottom.max(b.bottom),
        }
    }
}

struct Strip {
    width: usize,
    height: usize,
    gray: Vec<u8>,
    left: f32,
    top: f32,
    scale: f32,
}
impl Strip {
    fn new(
        page: &GrayPage,
        left: usize,
        right: usize,
        top: f32,
        bottom: f32,
        spacing: f32,
    ) -> Self {
        let scale = spacing / SCALE;
        let width = 1 + ((right.saturating_sub(left)) as f32 / scale) as usize;
        let height = ((bottom - top).max(0.0) / scale).ceil() as usize;
        let mut gray = vec![255; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut value = 0u32;
                for fy in [0.2, 0.8] {
                    let py = ((top + (y as f32 + fy) * scale) as usize).min(page.height - 1);
                    for fx in [0.2, 0.8] {
                        let px =
                            ((left as f32 + (x as f32 + fx) * scale) as usize).min(page.width - 1);
                        value += page.pixels[py * page.width + px] as u32;
                    }
                }
                gray[y * width + x] = (value / 4) as u8;
            }
        }
        Self {
            width,
            height,
            gray,
            left: left as f32,
            top,
            scale,
        }
    }

    fn components(&self) -> Vec<Rect> {
        let mut dark: Vec<_> = self.gray.iter().map(|&v| v < 199).collect();
        let mut boxes = Vec::new();
        let mut stack = Vec::new();
        for first in 0..dark.len() {
            if !dark[first] {
                continue;
            }
            let x = first % self.width;
            let y = first / self.width;
            let mut r = Rect {
                left: x,
                right: x,
                top: y,
                bottom: y,
            };
            let mut size = 0;
            dark[first] = false;
            stack.push(first);
            while let Some(i) = stack.pop() {
                size += 1;
                let x = i % self.width;
                let y = i / self.width;
                r.left = r.left.min(x);
                r.right = r.right.max(x);
                r.top = r.top.min(y);
                r.bottom = r.bottom.max(y);
                for yy in y.saturating_sub(1)..=(y + 1).min(self.height - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(self.width - 1) {
                        let j = yy * self.width + xx;
                        if dark[j] {
                            dark[j] = false;
                            stack.push(j);
                        }
                    }
                }
            }
            if size >= 4 && r.top > 0 && r.bottom + 1 < self.height {
                boxes.push(r);
            }
        }
        boxes.sort_by_key(|r| r.left);
        boxes
    }

    fn ink(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.width - 1) as f32);
        let y = y.clamp(0.0, (self.height - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let frac_x = x - x0 as f32;
        let frac_y = y - y0 as f32;
        let gray = |row, col| self.gray[row * self.width + col] as f32;
        let top = gray(y0, x0) * (1.0 - frac_x) + gray(y0, x1) * frac_x;
        let bottom = gray(y1, x0) * (1.0 - frac_x) + gray(y1, x1) * frac_x;
        ((243.0 - (top * (1.0 - frac_y) + bottom * frac_y)) / 195.0).clamp(0.0, 1.0)
    }

    fn letter(&self, r: Rect) -> Option<&'static str> {
        if !(7..=37).contains(&r.height()) || !(6..=110).contains(&r.width()) {
            return None;
        }
        let aspect = r.width() as f32 / r.height() as f32;
        let mut sampled = [0.; 32 * 24];
        let mut energy = 0.;
        for j in 0..24 {
            for i in 0..32 {
                let x = r.left as f32 + (i as f32 + 0.5) * r.width() as f32 / 32.0 - 0.5;
                let y = r.top as f32 + (j as f32 + 0.5) * r.height() as f32 / 24.0 - 0.5;
                let value = self.ink(x, y);
                sampled[j * 32 + i] = value;
                energy += value * value;
            }
        }
        let mut best = ("", 0.0);
        let mut second = 0.0;
        for (index, &(name, ratio)) in GLYPHS.iter().enumerate() {
            let deviation = (aspect / ratio).ln().abs();
            if deviation > 0.42 {
                continue;
            }
            let mut score = 0.0f32;
            for masks in [MASKS, LELAND] {
                let template = &masks[index * 768..(index + 1) * 768];
                let mut dot = 0.;
                let mut target_energy = 0.;
                for (&mask, &actual) in template.iter().zip(&sampled) {
                    let expected = mask as f32 / 255.0;
                    dot += expected * actual;
                    target_energy += expected * expected;
                }
                score = score.max(2. * dot / (target_energy + energy).max(1.0) - 0.07 * deviation);
            }
            if score > best.1 {
                second = best.1;
                best = (name, score);
            } else {
                second = second.max(score);
            }
        }
        (best.1 >= 0.76 && best.1 - second > if best.1 > 0.90 { 0.02 } else { 0.034 })
            .then_some(best.0)
    }

    // Keep horizontally sustained ink. A note stem intersecting a hairpin
    // should not join it to the staff, and open-tip wedges can form two blobs.
    fn strokes(&self) -> Self {
        let mut gray = vec![255; self.gray.len()];
        for y in 1..self.height.saturating_sub(1) {
            for x in 0..self.width {
                let idx = y * self.width + x;
                if self.gray[idx] >= 213 {
                    continue;
                }
                let start = x.saturating_sub(6);
                let end = (x + 6).min(self.width - 1);
                let mut count = 0;
                for u in start..=end {
                    let step = self.width;
                    let j = y * step + u;
                    if [self.gray[j - step], self.gray[j], self.gray[j + step]]
                        .into_iter()
                        .min()
                        .unwrap()
                        < 213
                    {
                        count += 1;
                    }
                }
                if count * 4 >= (end - start + 1) * 3 {
                    gray[idx] = self.gray[idx].min(190);
                }
            }
        }
        Self {
            gray,
            width: self.width,
            height: self.height,
            left: self.left,
            top: self.top,
            scale: self.scale,
        }
    }

    // A beam or stem can touch one arm. Horizontal bands recover the two
    // diverging strokes even when their full connected component includes notes.
    fn band_candidates(&self) -> Vec<Rect> {
        let mut out = Vec::new();
        for top in (0..self.height.saturating_sub(15)).step_by(4) {
            let bottom = (top + 20).min(self.height - 1);
            let mut first = 0;
            let mut last = None;
            let mut min_y = bottom;
            let mut max_y = top;
            for x in 0..=self.width + 3 {
                let occupied = if x < self.width {
                    (top..=bottom)
                        .filter(|&y| self.gray[y * self.width + x] < 210)
                        .fold(None, |r: Option<(usize, usize)>, y| {
                            Some((r.map_or(y, |v| v.0), y))
                        })
                } else {
                    None
                };
                if let Some((lo, hi)) = occupied {
                    if last.is_none() {
                        first = x;
                    }
                    last = Some(x);
                    min_y = min_y.min(lo);
                    max_y = max_y.max(hi);
                } else if let Some(end) = last {
                    if x > end + 2 {
                        if end >= first + 80 && max_y - min_y >= 4 {
                            out.push(Rect {
                                left: first,
                                right: end,
                                top: min_y,
                                bottom: max_y,
                            });
                        }
                        last = None;
                        min_y = bottom;
                        max_y = top;
                    }
                }
            }
        }
        out
    }

    fn hairpin(&self, r: Rect) -> Option<bool> {
        let w = r.width();
        let h = r.height();
        if w < 38 || !(4..=36).contains(&h) || w as f32 / (h as f32) < 3.1 {
            return None;
        }
        let mut profiles = Vec::new();
        let mut thick_pairs = 0;
        for x in r.left..=r.right {
            let mut top = None;
            let mut bottom = 0;
            let mut strokes = 0;
            let mut active = false;
            let mut ink_rows = 0;
            for y in r.top..=r.bottom {
                let ink = self.gray[y * self.width + x] < 210;
                if ink {
                    ink_rows += 1;
                    top.get_or_insert(y);
                    bottom = y;
                }
                if ink && !active {
                    strokes += 1;
                }
                active = ink;
            }
            if let Some(top) = top {
                if strokes == 2 && ink_rows as f32 > 0.8 * SCALE {
                    thick_pairs += 1;
                }
                profiles.push((
                    (x - r.left) as f32 / (w - 1) as f32,
                    top as f32,
                    bottom as f32,
                    strokes,
                ));
            }
        }
        if profiles.len() < w * 9 / 10 {
            return None;
        }
        let fit = |upper: bool| {
            let mut sx = 0.;
            let mut sy = 0.;
            let mut sx2 = 0.;
            let mut sxy = 0.;
            let n = profiles.len() as f32;
            for &(x, a, b, _) in &profiles {
                let y = if upper { a } else { b };
                sx += x;
                sy += y;
                sx2 += x * x;
                sxy += x * y;
            }
            let slope = (n * sxy - sx * sy) / (n * sx2 - sx * sx);
            let intercept = (sy - slope * sx) / n;
            let error = profiles
                .iter()
                .map(|&(x, a, b, _)| {
                    let residual = (if upper { a } else { b }) - (intercept + x * slope);
                    residual * residual
                })
                .sum::<f32>()
                / n;
            (intercept, slope, error.sqrt())
        };
        let (a, up, err1) = fit(true);
        let (b, down, err2) = fit(false);
        let left = b - a;
        let right = left + down - up;
        let (thin, wide) = (left.min(right), left.max(right));
        let two = profiles.iter().filter(|v| v.3 == 2).count();
        let many = profiles.iter().filter(|v| v.3 > 2).count();
        // A cropped pair of beams can appear to widen where the second beam
        // ends. Its broad strokes are parallel, or one edge is almost stationary.
        let beam_pair = thick_pairs * 2 > two
            && (up * down >= 0.0 || up.abs().min(down.abs()) < (wide - thin) * 0.20);
        if beam_pair
            || wide - thin < 3.2
            || wide < 4.2
            || thin > wide * 0.64
            || thin < -2.0
            || err1.max(err2) > 2.0
            || two < w / 4
            || many > w / 9
            || (up + down).abs() > (wide - thin) * 1.3
        {
            return None;
        }
        Some(right > left)
    }
}

fn joined(boxes: &[Rect]) -> Vec<Rect> {
    // Dynamic letters share a baseline, typically touching or narrowly spaced.
    let mut groups = Vec::<Rect>::new();
    for &r in boxes {
        if r.width() > 112 || r.height() > 39 {
            continue;
        }
        let group = groups
            .iter_mut()
            .rev()
            .take_while(|g| g.right + 8 >= r.left)
            .find(|g| {
                r.left <= g.right + 4
                    && g.left <= r.right + 4
                    && g.top.max(r.top) <= g.bottom.min(r.bottom) + 1
                    && g.union(r).height() <= 39
            });
        if let Some(group) = group {
            *group = group.union(r);
        } else {
            groups.push(r);
        }
    }
    groups
}

pub fn read(page: &GrayPage, rows: &[RecognizedStaff]) -> Vec<Direction> {
    let mut out = Vec::new();
    for i in 0..=rows.len() {
        let above = i.checked_sub(1).and_then(|j| rows.get(j));
        let below = rows.get(i);
        let Some(reference) = above.or(below) else {
            continue;
        };
        let s = reference.staff.spacing;
        let upper_edge = above.map(|r| r.staff.top + 4.0 * r.staff.spacing);
        let lower_edge = below.map(|r| r.staff.top);
        let top = upper_edge
            .map_or_else(|| lower_edge.unwrap() - s * 6.0, |v| v + s * 0.16)
            .max(0.0);
        let bottom = lower_edge
            .map_or_else(|| upper_edge.unwrap() + s * 6.0, |v| v - s * 0.16)
            .min(page.height as f32);
        if bottom <= top || page.width == 0 || s < 3.0 {
            continue;
        }
        let left = above
            .into_iter()
            .chain(below)
            .map(|r| r.staff.left)
            .min()
            .unwrap();
        let right = above
            .into_iter()
            .chain(below)
            .map(|r| r.staff.right)
            .max()
            .unwrap();
        let strip = Strip::new(page, left, right, top, bottom, s);
        let boxes = strip.components();
        let mut mark = |r: Rect, x: usize, kind: DirectionKind| {
            let y = strip.top + (r.top + r.bottom) as f32 * 0.5 * strip.scale;
            let use_above = match (upper_edge, lower_edge) {
                (Some(upper), Some(lower)) => {
                    above.unwrap().staff.joins_next || y - upper <= lower - y
                }
                (Some(_), None) => true,
                _ => false,
            };
            let staff = if use_above { i - 1 } else { i };
            let edge = if use_above {
                upper_edge.unwrap()
            } else {
                lower_edge.unwrap()
            };
            if (edge - y).abs() <= s * 6.0 {
                out.push(Direction {
                    staff,
                    x: strip.left + x as f32 * strip.scale,
                    above: !use_above,
                    kind,
                });
            }
        };
        let strokes = strip.strokes();
        let segments: Vec<_> = strokes
            .components()
            .into_iter()
            .filter(|r| r.width() >= 35 && r.height() <= 36)
            .collect();
        let mut candidates = segments.clone();
        for (i, &r) in segments.iter().enumerate() {
            for &other in &segments[i + 1..] {
                if other.left > r.right {
                    break;
                }
                let overlap = r.right.min(other.right) - r.left.max(other.left) + 1;
                if overlap * 4 >= r.width().max(other.width()) * 3 && r.union(other).height() <= 36
                {
                    candidates.push(r.union(other));
                }
            }
        }
        candidates.extend(strokes.band_candidates());
        let mut accepted: Vec<Rect> = Vec::new();
        for r in candidates {
            if accepted.iter().any(|a| {
                a.right.min(r.right).saturating_sub(a.left.max(r.left)) * 4
                    >= a.width().max(r.width()) * 3
                    && a.top.abs_diff(r.top) < 20
            }) {
                continue;
            }
            if let Some(opens) = strokes.hairpin(r) {
                mark(
                    r,
                    r.left,
                    if opens {
                        DirectionKind::Crescendo
                    } else {
                        DirectionKind::Diminuendo
                    },
                );
                mark(r, r.right, DirectionKind::WedgeStop);
                accepted.push(r);
            }
        }
        for r in joined(&boxes) {
            if let Some(text) = strip.letter(r) {
                mark(r, (r.left + r.right) / 2, DirectionKind::Dynamic(text));
            }
        }
    }
    out.sort_by(|a, b| a.staff.cmp(&b.staff).then(a.x.total_cmp(&b.x)));
    out
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::path::Path;
    #[test]
    fn rejects_a_cropped_double_beam_while_accepting_a_wedge() {
        let width = 100;
        let height = 30;
        let rect = Rect {
            left: 0,
            right: width - 1,
            top: 2,
            bottom: 25,
        };
        let make_strip = |beam: bool| {
            let mut gray = vec![255; width * height];
            for x in 0..width {
                let progress = x as f32 / (width - 1) as f32;
                let top = if beam {
                    5
                } else {
                    (12. - 4. * progress).round() as usize
                };
                let bottom = if beam {
                    (9. + 7. * progress).round() as usize
                } else {
                    (12. + 4. * progress).round() as usize
                };
                let thickness = if beam { 6 } else { 2 };
                for y in (top..top + thickness).chain(bottom..bottom + thickness) {
                    gray[y * width + x] = 0;
                }
            }
            Strip {
                width,
                height,
                gray,
                left: 0.,
                top: 0.,
                scale: 1.,
            }
        };
        assert_eq!(make_strip(true).hairpin(rect), None);
        assert_eq!(make_strip(false).hairpin(rect), Some(true));
    }

    #[test]
    fn distinguishes_printed_dynamic_levels() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dynamic-levels.pdf");
        let mut names = Vec::new();
        crate::vision::for_pages(&path, false, |_, _, page| {
            let rows = crate::vision::staffs(&page)
                .into_iter()
                .map(|staff| RecognizedStaff {
                    header: crate::signatures::read_header(&page, &staff),
                    staff,
                    events: vec![],
                })
                .collect::<Vec<_>>();
            for mark in read(&page, &rows) {
                if let DirectionKind::Dynamic(name) = mark.kind {
                    names.push((mark.staff, name));
                } else {
                    panic!("Unexpected wedge in held-level exercise");
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            names,
            [
                (0, "ppp"),
                (0, "pp"),
                (0, "p"),
                (0, "mp"),
                (0, "mf"),
                (1, "f"),
                (1, "ff"),
                (1, "fff"),
                (1, "sfz"),
                (1, "fp")
            ]
        );
    }
}
