//! Staff-relative notehead matching. Stems and beams are measured on the original raster.
use crate::vision::{GrayPage, Staff};

#[derive(Clone, Debug)]
pub struct Event {
    pub x: f32,
    pub steps: Vec<i32>,
    pub alters: Vec<Option<i8>>,
    pub duration: u32,
    pub auxiliary: bool,
}

#[derive(Clone, Copy, Debug)]
struct Stem {
    x: f32,
    end: f32,
    dir: f32,
    length: f32,
}

#[derive(Clone, Copy, Debug)]
struct Head {
    x: f32,
    y: f32,
    step: i32,
    quality: f32,
    hollow: bool,
    wide: bool,
    stem: Option<Stem>,
}

// Estimate background along each staff line in short strips. On coarse scans
// the line's blurred shoulders can be as dark as the printed note.
struct StaffInk {
    left: usize,
    first_row: usize,
    bins: usize,
    stride: usize,
    background: Vec<u8>,
    axes: Vec<(f32, f32)>,
}

impl StaffInk {
    fn new(page: &GrayPage, staff: &Staff) -> Self {
        let s = staff.spacing;
        let left = staff.left.min(page.width);
        let right = staff.right.min(page.width);
        let first_row = (staff.top - 0.6 * s).max(0.) as usize;
        let last = ((staff.top + 4.6 * s) as usize).min(page.height);
        let stride = (2. * s).round().max(4.) as usize;
        let bins = (right - left).div_ceil(stride) + 1;
        let mut background = vec![255; last.saturating_sub(first_row) * bins];
        for (row, bins_row) in background.chunks_mut(bins).enumerate() {
            let y = first_row + row;
            let position = (y as f32 - staff.top) / s;
            if (position - position.round()).abs() > 0.48 {
                continue;
            }
            for (i, p) in bins_row.iter_mut().enumerate() {
                let x = left + i * stride;
                let start = x.saturating_sub(2 * stride).max(left);
                let end = (x + 2 * stride).min(right);
                if end <= start {
                    continue;
                }
                let ink = &page.pixels[y * page.width + start..y * page.width + end];
                let mut samples = [255u8; 32];
                for (j, a) in samples.iter_mut().enumerate() {
                    *a = ink[(ink.len() - 1) * j / 31];
                }
                *p = *samples.select_nth_unstable(19).1;
            }
        }
        let mut axes = vec![(staff.top, staff.spacing); bins];
        for (i, pair) in axes.iter_mut().enumerate() {
            let mut centers = [0f32; 5];
            for (k, c) in centers.iter_mut().enumerate() {
                let nominal = staff.top + k as f32 * s;
                let range = (nominal - 0.43 * s).max(first_row as f32) as usize
                    ..=((nominal + 0.43 * s) as usize).min(last - 1);
                let mut min = 255u8;
                let mut max = 0u8;
                for y in range.clone() {
                    let bg = background[(y - first_row) * bins + i];
                    min = min.min(bg);
                    max = max.max(bg);
                }
                let threshold = max as f32 - 0.35 * (max - min) as f32;
                let mut mass = 0.;
                let mut moment = 0.;
                for y in range {
                    let weight =
                        (threshold - background[(y - first_row) * bins + i] as f32).max(0.);
                    mass += weight;
                    moment += weight * y as f32;
                }
                *c = if mass > 10. { moment / mass } else { nominal };
            }
            let mut gap = [
                (centers[4] - centers[0]) / 4.,
                (centers[3] - centers[0]) / 3.,
                (centers[4] - centers[1]) / 3.,
            ];
            gap.sort_by(f32::total_cmp);
            let gap = gap[1].clamp(s * 0.94, s * 1.06);
            let mut top = [0.; 5];
            for (k, y) in centers.iter().enumerate() {
                top[k] = y - k as f32 * gap;
            }
            top.sort_by(f32::total_cmp);
            *pair = (top[2], gap);
        }
        Self {
            left,
            first_row,
            bins,
            stride,
            background,
            axes,
        }
    }
    fn has_broad_lines(&self, spacing: f32) -> bool {
        // Count moderately dark rows spanning most of the staff. A blurred
        // line has shoulders covering a substantial fraction of a space.
        let broad_rows = self
            .background
            .chunks(self.bins)
            .filter(|row| row.iter().filter(|v| (50..190).contains(*v)).count() * 2 >= row.len())
            .count();
        broad_rows as f32 > 1.30 * spacing
    }

    fn value(&self, x: usize, y: usize, pixel: u8) -> u8 {
        if y < self.first_row || x < self.left {
            return pixel;
        }
        let tile = ((x - self.left + self.stride / 2) / self.stride).min(self.bins - 1);
        let Some(&bg) = self.background.get((y - self.first_row) * self.bins + tile) else {
            return pixel;
        };
        if bg > 238 {
            return pixel;
        }
        if bg < 28 {
            return 245;
        }
        (255 * u16::from(pixel.min(bg)) / u16::from(bg)) as u8
    }
}
struct Raster<'a> {
    page: &'a GrayPage,
    staff: &'a Staff,
    clean: Option<StaffInk>,
}

impl Raster<'_> {
    fn value(&self, x: f32, y: f32) -> u8 {
        if !(x >= 0.0 && y >= 0.0) {
            return 255;
        }
        let x = x.round() as usize;
        let y = y.round() as usize;
        if x >= self.page.width || y >= self.page.height {
            return 255;
        }
        let value = self.page.pixels[y * self.page.width + x];
        self.clean
            .as_ref()
            .map_or(value, |clean| clean.value(x, y, value))
    }

    fn ink(&self, x: f32, y: f32) -> f32 {
        // Soft thresholds preserve the thin contours of blurred scans.
        ((215.0 - self.value(x, y) as f32) / 120.0).clamp(0.0, 1.0)
    }

    fn axis(&self, x: f32) -> (f32, f32) {
        let Some(ink) = &self.clean else {
            return (self.staff.top, self.staff.spacing);
        };
        let bin = ((x - ink.left as f32) / ink.stride as f32).clamp(0., (ink.bins - 1) as f32);
        let b = bin.floor() as usize;
        let t = bin - b as f32;
        let (y, g) = ink.axes[b];
        let (v, w) = ink.axes[(b + 1).min(ink.bins - 1)];
        (y + t * (v - y), g + t * (w - g))
    }
    fn staff_y(&self, x: f32, step: i32) -> f32 {
        let (top, space) = self.axis(x);
        top + (4. - 0.5 * step as f32) * space
    }
    fn on_line(&self, x: f32, y: f32) -> bool {
        let (top, s) = self.axis(x);
        let k = (y - top) / s;
        (k - k.round()).abs() < (0.082f32).max(0.65 / s) && (-0.2..4.2).contains(&k)
    }

    fn stem(&self, x: f32, y: f32, dir: f32) -> Option<Stem> {
        let s = self.staff.spacing;
        let mut best: Option<Stem> = None;
        let side = -dir;
        for offset in ((s * 0.28) as i32)..=((s * 0.82).ceil() as i32) {
            let sx = (x + side * offset as f32).round();
            let mut last_ink = 0;
            let mut gap = 0;
            let near = (0.035 * s).round().max(1.0);
            let mut samples = 0;
            for k in (s * 0.24) as i32..=(s * 9.0) as i32 {
                let sy = y + dir * k as f32;
                let dark = self
                    .value(sx, sy)
                    .min(self.value(sx - near, sy))
                    .min(self.value(sx + near, sy));
                if dark < 207 {
                    last_ink = k;
                    samples += 1;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap > (s * 0.20).max(1.0) as i32 {
                        break;
                    }
                }
            }
            let length = last_ink as f32 / s;
            if length >= 1.95
                && samples as f32 >= (last_ink as f32 - s * 0.24) * 0.79
                && best.is_none_or(|b| length > b.length)
            {
                best = Some(Stem {
                    x: sx,
                    end: y + dir * last_ink as f32,
                    dir,
                    length,
                });
            }
        }
        best
    }

    // A beam crosses the stem and continues through a candidate oval. Ordinary
    // ledger and staff lines are much thinner than the dark band sought here.
    fn on_beam(&self, x: f32, y: f32) -> bool {
        let s = self.staff.spacing;
        for side in [-1.0, 1.0] {
            for slope in [-0.16, 0.0, 0.16] {
                let mut run = 0;
                for k in (-0.53 * s) as i32..=(0.53 * s) as i32 {
                    let through = [0.35, 0.63, 0.92, 1.19, 1.47]
                        .iter()
                        .all(|d| self.value(x + side * d * s, y + k as f32 + slope * d * s) < 143);
                    if through {
                        run += 1;
                        if run as f32 > (0.18 * s).max(1.7) {
                            return true;
                        }
                    } else {
                        run = 0;
                    }
                }
            }
        }
        false
    }

    fn ledgers(&self, h: Head) -> bool {
        // For a head extending past the first ledger line, its intermediate
        // ledgers remain visible on both sides of the stem's narrow column.
        let (direction, n) = if h.step < 0 {
            (1., (-h.step / 2) as usize)
        } else {
            (-1., ((h.step - 8).max(0) / 2) as usize)
        };
        if n < 2 {
            return true;
        }
        let s = self.staff.spacing;
        let (top, gap) = self.axis(h.x);
        let outer = if direction > 0. { top + 4. * gap } else { top };
        for li in 1..n {
            let y = outer + direction * li as f32 * gap;
            let supported = [-0.18, -0.09, 0., 0.09, 0.18].iter().any(|offset| {
                [-0.74, -0.34, 0., 0.34, 0.74]
                    .iter()
                    .filter(|dx| self.value(h.x + **dx * s, y + offset * s) < 205)
                    .count()
                    >= 4
            });
            if !supported {
                return false;
            }
        }
        true
    }

    fn bands(&self, stem: Stem, side: f32) -> usize {
        // On low-resolution scans the narrow white gap in a double beam can be
        // mid-gray. Its darker core still separates into two substantial bands.
        self.bands_at(stem, side, 154)
            .max(self.bands_at(stem, side, 88))
    }

    fn bands_at(&self, stem: Stem, side: f32, threshold: u8) -> usize {
        let s = self.staff.spacing;
        let mut bands = 0;
        let mut run = 0;
        let mut gap = 0;
        for kk in (-0.48 * s) as i32..=(1.68 * s) as i32 {
            let y = stem.end - stem.dir * kk as f32;
            let mut dark = 0;
            for dx in [0.42, 0.56, 0.70, 0.83] {
                if self.value(stem.x + side * dx * s, y) < threshold {
                    dark += 1;
                }
            }
            if dark >= 3 {
                run += 1;
                gap = 0;
            } else {
                gap += 1;
                if gap >= (s * 0.075).round().max(1.0) as i32 {
                    if run as f32 >= (s * 0.19).max(1.8) {
                        bands += 1;
                    }
                    run = 0;
                }
            }
        }
        if run as f32 >= (s * 0.19).max(1.8) {
            bands += 1;
        }
        bands.min(2)
    }

    fn dotted(&self, x: f32, step: i32) -> bool {
        let s = self.staff.spacing;
        let y = self.staff_y(x, step);
        let heights: &[f32] = if step % 2 == 0 {
            &[-0.65, -0.5, -0.35, 0.35, 0.5, 0.65]
        } else {
            &[-0.18, -0.09, 0.0, 0.09, 0.18]
        };
        for dy in heights {
            let extent = if self.clean.is_some() { 22 } else { 17 };
            for tenth in 8..=extent {
                let dx = tenth as f32 * 0.1 + 0.02;
                let (cx, cy) = (x + dx * s, y + dy * s);
                let px = |u: f32, v: f32| self.value(cx + u * s, cy + v * s) as f32;
                let core =
                    (px(0., 0.) * 2. + px(-0.06, 0.) + px(0.06, 0.) + px(0., -0.06) + px(0., 0.06))
                        / 6.;
                if core > 190. {
                    continue;
                }
                let ring = [
                    (-0.29, 0.),
                    (0.29, 0.),
                    (0., -0.29),
                    (0., 0.29),
                    (-0.21, -0.21),
                    (0.21, -0.21),
                    (-0.21, 0.21),
                    (0.21, 0.21),
                ];
                let light = ring.iter().filter(|(u, v)| px(*u, *v) > core + 29.).count();
                if light >= 7 && px(-0.33, 0.) > core + 30. && px(0.33, 0.) > core + 30. {
                    return true;
                }
            }
        }
        false
    }
}

// SMuFL outlines sampled from Bravura Text, covered by the bundled OFL license.
// Pearson correlation tolerates pale ink from grayscale scans and differences in contrast.
const GLYPHS: &[u8] = include_bytes!("data/note-glyphs.bin");
fn glyph_fit(r: &Raster, kind: usize, cx: f32, cy: f32, w: f32, h: f32) -> f32 {
    fit_mask(r, &GLYPHS[kind * 480..][..480], cx, cy, w, h)
}

fn fit_mask(r: &Raster, mask: &[u8], cx: f32, cy: f32, w: f32, h: f32) -> f32 {
    let (mut n, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0., 0., 0., 0., 0., 0.);
    for j in (-3..27).step_by(2) {
        let py = cy + ((j as f32 + 0.5) / 24. - 0.5) * h * r.staff.spacing;
        if r.on_line(cx, py) {
            continue;
        }
        for i in (-3..23).step_by(2) {
            let px = cx + ((i as f32 + 0.5) / 20. - 0.5) * w * r.staff.spacing;
            let a = if (0..20).contains(&i) && (0..24).contains(&j) {
                mask[j as usize * 20 + i as usize] as f32 / 255.
            } else {
                0.
            };
            let b = (255 - r.value(px, py)) as f32 / 255.;
            n += 1.;
            sx += a;
            sy += b;
            sxx += a * a;
            syy += b * b;
            sxy += a * b;
        }
    }
    let var = syy - sy * sy / n;
    if var < 0.003 * n {
        return 0.;
    }
    ((sxy - sx * sy / n) / ((sxx - sx * sx / n) * var).max(0.00001).sqrt()).max(0.)
}

// A written eighth flag curves away from the stem. Locate its outline even
// when the thin opposite stem of a shared head nearly vanishes in a scan.
fn curved_flag(r: &Raster, h: Head, dir: f32) -> f32 {
    let s = r.staff.spacing;
    let kind = if dir > 0. { 5 } else { 6 };
    let mut best = 0f32;
    for dx in [0.46, 0.61] {
        let sx = h.x - dir * dx * s;
        for length in [2.4, 2.7, 3.0, 3.3, 3.6] {
            let end = h.y + dir * length * s;
            for height in [1.9, 2.25, 2.60, 2.95] {
                for width in [0.85, 1.08] {
                    let fit = glyph_fit(
                        r,
                        kind,
                        sx + width * s * 0.5,
                        end - dir * height * s * 0.5,
                        width,
                        height,
                    );
                    best = best.max(fit);
                }
            }
        }
    }
    best
}

// Printed accidentals sit immediately before the affected notehead. Match
// their vertical extent as well as their outline to reject barlines and stems.
fn accidental(r: &Raster, note_x: f32, step: i32) -> Option<i8> {
    let s = r.staff.spacing;
    let note_y = r.staff.top + (4. - 0.5 * step as f32) * s;
    let mut scores = [0f32; 3];
    for (id, width, height, rise) in [
        (0usize, 0.92, 2.46, 0.65),
        (1, 0.68, 2.71, 0.),
        (2, 1.0, 2.79, 0.),
    ] {
        for ix in 0..11 {
            let x = note_x - (0.96 + ix as f32 * 0.135) * s;
            // A barline contributes an unrelated long stroke, especially with
            // several ties crossing just before the chord in the new measure.
            if r.staff
                .bars
                .iter()
                .any(|&b| (b as f32 - x).abs() < 0.67 * s)
            {
                continue;
            }
            for dy in [-0.16, 0., 0.16] {
                let y = note_y + (dy - rise) * s;
                // Both the upper and lower portions must contain the symbol's ink.
                let side_ink = |off: f32| {
                    [-0.28, 0., 0.28]
                        .iter()
                        .any(|d| r.value(x + d * s, y + off * s) < 192)
                };
                if !side_ink(-0.57) || !side_ink(0.57) {
                    continue;
                }
                for scale in [0.78, 0.91, 1.05, 1.17] {
                    scores[id] =
                        scores[id].max(glyph_fit(r, id + 2, x, y, width * scale, height * scale));
                }
            }
        }
    }
    let mut ids = [0, 1, 2];
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    (scores[ids[0]] > 0.63 && scores[ids[0]] - scores[ids[1]] > 0.050).then_some(ids[0] as i8 - 1)
}

// A low-resolution scan blurs a sharp's two parallel strokes together. Match
// anti-aliased outlines at independent widths and heights after staff removal.
const SOFT_ALTER: &[u8] = include_bytes!("data/accidental-soft.bin");
fn soft_accidental(r: &Raster, x: f32, step: i32) -> Option<(i8, f32)> {
    let s = r.staff.spacing;
    let note_y = r.staff_y(x, step);
    let mut scores = [0f32; 3];
    let mut peak = [(0., 0.); 3];
    for (id, width, height, rise) in [
        (0, 0.92, 2.46, 0.65),
        (1, 0.68, 2.71, 0.),
        (2, 1.0, 2.79, 0.),
    ] {
        for ix in 0..12 {
            let cx = x - (0.88 + ix as f32 * 0.12) * s;
            if r.staff
                .bars
                .iter()
                .any(|&b| (b as f32 - cx).abs() < 0.65 * s)
            {
                continue;
            }
            for dy in [-0.30, -0.15, 0., 0.15, 0.30] {
                let cy = note_y + (dy - rise) * s;
                let dark = |v: f32| {
                    [-0.28, 0., 0.28]
                        .into_iter()
                        .any(|u| r.value(cx + u * s, cy + v * s) < 202)
                };
                if !dark(-0.57) || !dark(0.57) {
                    continue;
                }
                for scale in [0.73, 0.85, 0.98, 1.12] {
                    if id == 2 && scale < 0.82 {
                        continue;
                    }
                    for stretch in [0.8, 1., 1.24] {
                        let fit = fit_mask(
                            r,
                            &SOFT_ALTER[id * 480..][..480],
                            cx,
                            cy,
                            width * scale * stretch,
                            height * scale,
                        );
                        if fit > scores[id] {
                            scores[id] = fit;
                            peak[id] = (cx, cy);
                        }
                    }
                }
            }
        }
    }
    // A flat has a single tall left ascender with empty paper at its upper
    // right. Naturals and sharps have a second upright on that side.
    let (cx, _) = peak[0];
    if scores[0] > 0.60 {
        let contour = |dx: f32| {
            (0..5)
                .map(|k| r.ink(cx + dx * s, note_y - (1.0 + k as f32 * 0.14) * s))
                .sum::<f32>()
                / 5.
        };
        let left = contour(-0.30).max(contour(-0.40));
        let right = contour(0.26).max(contour(0.39));
        if left > 0.38 && left - right > 0.27 {
            scores[0] += 0.072;
        }
    }
    let mut ids = [0, 1, 2];
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let k = ids[0];
    (scores[k] > 0.667 && scores[k] - scores[ids[1]] > 0.055).then_some((k as i8 - 1, scores[k]))
}

fn refine_printed_accidentals(page: &GrayPage, staff: &Staff, events: &mut [Event]) {
    let r = Raster {
        page,
        staff,
        clean: Some(StaffInk::new(page, staff)),
    };
    for e in events.iter_mut() {
        for (&step, alter) in e.steps.iter().zip(&mut e.alters) {
            if alter.is_none() {
                *alter = soft_accidental(&r, e.x, step).map(|p| p.0);
            }
        }
    }
}
// Points are expressed in staff spaces. A small negative slope models an engraved oval.
fn head_match(r: &Raster, x: f32, y: f32, width: f32) -> (f32, f32) {
    let s = r.staff.spacing;
    let sample = |u: f32, v: f32| {
        let py = y + (v - 0.25 * u) * s;
        (!r.on_line(x, py)).then(|| r.ink(x + u * width * s, py))
    };
    let mean = |points: &[(f32, f32)]| {
        let (mut n, mut sum) = (0, 0.0);
        for &(u, v) in points {
            if let Some(ink) = sample(u, v) {
                n += 1;
                sum += ink;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum / n as f32
        }
    };
    let center = mean(&[
        (-0.19, 0.06),
        (0.19, -0.06),
        (0.0, 0.12),
        (0.0, -0.12),
        (-0.08, -0.12),
        (0.08, 0.12),
    ]);
    let body = mean(&[
        (-0.44, 0.0),
        (-0.35, -0.14),
        (-0.32, 0.14),
        (-0.12, -0.26),
        (0.12, 0.26),
        (0.32, 0.14),
        (0.35, -0.14),
        (0.44, 0.0),
        (0.1, -0.24),
        (-0.1, 0.24),
    ]);
    let border = mean(&[
        (-0.85, -0.18),
        (-0.88, 0.18),
        (-0.37, -0.56),
        (0.0, -0.58),
        (0.36, -0.53),
        (0.85, 0.15),
        (0.87, -0.16),
        (0.34, 0.52),
        (0.0, 0.58),
        (-0.34, 0.52),
    ]);
    let filled = if center > 0.52 && body > 0.53 {
        0.48 * center + 0.52 * body - 0.62 * border
    } else {
        0.0
    };
    // Hollow heads have a white central aperture and ink along both sloping rims.
    let rim = mean(&[
        (-0.51, 0.0),
        (-0.42, 0.13),
        (-0.31, 0.23),
        (0.0, 0.34),
        (0.24, 0.27),
        (0.51, 0.0),
        (0.42, -0.13),
        (0.31, -0.23),
        (0.0, -0.34),
        (-0.24, -0.27),
    ]);
    let hollow = if center < 0.44 && rim > 0.51 {
        0.66 * rim + 0.34 * (1.0 - center) - 0.58 * border
    } else {
        0.0
    };
    (filled, hollow)
}

// Hollow heads a third apart touch on both rims. Their shared dark edge can
// look like a filled note between the two real apertures. Find runs of slanted
// white apertures at supported onsets, preserving separate bass pitches.
fn recover_hollow_chords(r: &Raster, events: &mut [Event]) {
    let s = r.staff.spacing;
    for event in events {
        if event.auxiliary || (event.duration < 8 && event.steps.len() < 2) {
            continue;
        }
        let mut candidates = Vec::new();
        for step in -6..=17 {
            let y = r.staff.top + (4. - 0.5 * step as f32) * s;
            let mut best = 0f32;
            for dx in [-0.12, 0., 0.12] {
                for dy in [-0.12, 0., 0.12] {
                    let x = event.x + dx * s;
                    let y = y + dy * s;
                    for w in [1.12, 1.35] {
                        let hollow = glyph_fit(r, 0, x, y, w, 1.);
                        let filled = glyph_fit(r, 7, x, y, w, 1.);
                        if hollow > filled + 0.02 {
                            best = best.max(hollow);
                        }
                    }
                }
            }
            candidates.push(best);
        }
        let mut best = (0., 0usize, 0usize);
        for start in 0..candidates.len() - 4 {
            let mut sum = 0.;
            for (j, &fit) in candidates.iter().enumerate().skip(start).step_by(2) {
                if fit < 0.44 {
                    break;
                }
                sum += fit;
                let count = (j - start) / 2 + 1;
                if count >= 3 && sum > best.0 {
                    best = (sum, start, count);
                }
            }
        }
        let (sum, start, count) = best;
        if count >= 3 && sum / count as f32 >= 0.505 {
            let lower = start as i32 - 6;
            let upper = lower + 2 * (count as i32 - 1);
            if !event
                .steps
                .iter()
                .any(|k| (lower - 10..=upper + 10).contains(k))
            {
                continue;
            }
            let mut steps = event
                .steps
                .iter()
                .copied()
                .filter(|k| *k < lower - 1 || *k > upper + 1)
                .collect::<Vec<_>>();
            steps.extend((lower..=upper).step_by(2));
            steps.sort();
            steps.dedup();
            event.alters = steps.iter().map(|&st| accidental(r, event.x, st)).collect();
            event.steps = steps;
            let dotted = event.steps.iter().any(|&st| r.dotted(event.x, st));
            event.duration = if dotted { 12 } else { 8 };
        }
    }
}

pub fn read_staff_from(page: &GrayPage, staff: &Staff, start: usize) -> Vec<Event> {
    let ink = StaffInk::new(page, staff);
    let broad_lines = ink.has_broad_lines(staff.spacing);
    let original = read_staff(page, staff, start, None);
    let restored = read_staff(page, staff, start, Some(ink));
    // Restoring broad, blurred staff lines is worthwhile when it recovers a
    // substantial number of stem-supported attacks. On clear engraving the
    // unmodified raster preserves subtle hollow heads and secondary stems.
    let attacks = |events: &[Event]| {
        let mut last = -1000.0;
        events
            .iter()
            .filter(|e| {
                let new = e.x - last > 0.60 * staff.spacing;
                last = e.x;
                new
            })
            .count()
    };
    let before = attacks(&original);
    let after = attacks(&restored);
    let recovering = after >= before + 3 && after as f32 >= before as f32 * 1.45;
    let mut selected = if after >= 4 && (recovering || (broad_lines && after * 10 >= before * 9)) {
        restored
    } else {
        original
    };
    let raster = Raster {
        page,
        staff,
        clean: None,
    };
    recover_hollow_chords(&raster, &mut selected);
    if broad_lines {
        refine_printed_accidentals(page, staff, &mut selected);
    }
    selected
}

fn aperture(r: &Raster, cx: f32, cy: f32) -> bool {
    // At low resolution an aperture may look almost black. Its horizontal
    // profile still has two darker flanks on several neighbouring rows.
    let s = r.staff.spacing;
    let sample = |u: f32, v: f32| {
        let x = cx + u * s;
        let y = cy + v * s;
        let mut sum = 0.;
        for (dx, dy) in [(0., 0.), (-1., 0.), (1., 0.), (0., -1.), (0., 1.)] {
            let xx = (x + dx).round().clamp(0., r.page.width as f32 - 1.) as usize;
            let yy = (y + dy).round().clamp(0., r.page.height as f32 - 1.) as usize;
            sum += r.page.pixels[yy * r.page.width + xx] as f32;
        }
        sum / 5.
    };
    let mut supported = 0;
    for dy in [-0.24, -0.16, -0.08, 0., 0.08, 0.16, 0.24] {
        let ridge = [-0.27, -0.18, -0.09, 0., 0.09, 0.18, 0.27]
            .into_iter()
            .any(|dx| {
                let core = sample(dx, dy);
                let flank = |dir: f32| {
                    [0.21, 0.29, 0.37, 0.45]
                        .into_iter()
                        .map(|d| sample(dx + dir * d, dy))
                        .fold(255., f32::min)
                };
                core < 219. && core - flank(-1.).max(flank(1.)) >= 15.
            });
        if ridge {
            supported += 1;
        }
    }
    supported >= 3
}
fn read_staff(page: &GrayPage, staff: &Staff, start: usize, clean: Option<StaffInk>) -> Vec<Event> {
    let restore = clean.is_some();
    let r = Raster { page, staff, clean };
    let s = staff.spacing;
    if s < 4.0 || staff.right <= staff.left {
        return Vec::new();
    }
    let mut peaks = Vec::new();
    let left = start.max(staff.left).min(staff.right);
    for step in -6..=17 {
        let mut last: Option<Head> = None;
        let stride = (s * 0.12).round().max(1.0) as usize;
        for px in (left..=staff.right.min(page.width.saturating_sub(1))).step_by(stride) {
            let x = px as f32;
            let base = r.staff_y(x, step);
            let mut h = Head {
                x,
                y: base,
                step,
                quality: 0.0,
                hollow: false,
                wide: false,
                stem: None,
            };
            for dy in [-0.12, 0.0, 0.12] {
                let y = base + dy * s;
                let (mut filled, mut hollow) = head_match(&r, x, y, 1.0);
                if restore && (0.48..0.805).contains(&filled) {
                    let mut best = 0f32;
                    for w in [1.12, 1.42, 1.66] {
                        for height in [0.85, 1.03] {
                            best = best.max(glyph_fit(&r, 7, x, y, w, height));
                        }
                    }
                    if best > 0.63 {
                        filled = filled.max(0.66 + 0.20 * best);
                    }
                }
                if (0.32..0.81).contains(&hollow) {
                    let mut similarity: f32 = 0.;
                    for width in [1.12, 1.36] {
                        for height in [0.86, 1.05] {
                            similarity = similarity.max(glyph_fit(&r, 0, x, y, width, height));
                        }
                    }
                    if similarity > 0.50 {
                        hollow = hollow.max(0.60 + 0.35 * similarity);
                    }
                }
                let candidate = filled.max(hollow);
                if candidate > h.quality {
                    h.y = y;
                    h.quality = candidate;
                    h.hollow = hollow > filled;
                    h.wide = false;
                }
                if filled < 0.55 && hollow > 0.47 {
                    let (_, wide) = head_match(&r, x, y, 1.38);
                    if wide > h.quality {
                        h.y = y;
                        h.quality = wide;
                        h.hollow = true;
                        h.wide = true;
                    }
                }
            }
            // A low-contrast hollow head can miss both binary intensity tests.
            // Look for its internal aperture independently when a stem actually
            // attaches to its left rim. Curves alone rarely meet all three tests.
            if restore
                && h.quality < 0.795
                && [-0.35, 0., 0.35]
                    .iter()
                    .any(|d| r.value(x + d * s, base) < 209)
                && r.stem(x, h.y, 1.).is_some()
                && aperture(&r, h.x, h.y)
            {
                let mut best = (0., base);
                for dy in [-0.20, -0.10, 0., 0.10, 0.20] {
                    let y = base + dy * s;
                    for w in [1.12, 1.35, 1.55] {
                        for height in [0.85, 1.05] {
                            let fit = glyph_fit(&r, 0, x, y, w, height);
                            if fit > best.0 {
                                best = (fit, y);
                            }
                        }
                    }
                }
                if best.0 > 0.49 || (h.quality > 0.775 && best.0 > 0.26) {
                    h.y = best.1;
                    h.hollow = true;
                    h.quality = 0.797 + (best.0 - 0.42).max(0.) * 0.075;
                }
            }
            if h.quality < 0.795 {
                continue;
            }
            if let Some(p) = last.as_mut() {
                if x - p.x < s * 0.77 {
                    if h.quality > p.quality {
                        *p = h;
                    }
                    continue;
                }
            }
            if let Some(p) = last.replace(h) {
                peaks.push(p);
            }
        }
        if let Some(p) = last {
            peaks.push(p);
        }
    }
    for p in &mut peaks {
        let up = r.stem(p.x, p.y, -1.0);
        let down = r.stem(p.x, p.y, 1.0);
        p.stem = match (up, down) {
            (Some(a), Some(b)) if restore && p.hollow => {
                Some(if a.length > b.length + 0.9 { a } else { b })
            }
            (Some(a), Some(b)) => Some(if a.length > b.length { a } else { b }),
            (a, b) => a.or(b),
        };
    }
    peaks.sort_by(|a, b| {
        let rank = |h: &Head| h.quality + if h.stem.is_some() { 0.16 } else { 0.0 };
        rank(b).total_cmp(&rank(a))
    });
    let mut heads: Vec<Head> = Vec::new();
    for h in &peaks {
        let beam = r.on_beam(h.x, h.y)
            && (!restore
                || (r.on_beam(h.x - 0.15 * s, h.y) && r.on_beam(h.x + 0.15 * s, h.y))
                || glyph_fit(&r, 7, h.x, h.y, 1.30, 1.) < 0.7);
        let on_bar = staff
            .bars
            .iter()
            .any(|&bar| (h.x - bar as f32).abs() <= 0.32 * s);
        if on_bar || beam || (restore && !r.ledgers(*h)) {
            continue;
        }
        if h.stem.is_none() && !(h.hollow && h.wide && h.quality > 0.77) {
            // Chords may have several noteheads but only one visible stem attachment.
            if h.quality < 0.865
                || !peaks.iter().any(|o| {
                    o.stem.is_some()
                        && (o.x - h.x).abs() < s * 0.42
                        && (2..=9).contains(&(o.step - h.step).abs())
                })
            {
                continue;
            }
        }
        if heads
            .iter()
            .any(|p| (p.x - h.x).abs() < 0.83 * s && (p.step - h.step).abs() <= 1)
        {
            continue;
        }
        heads.push(*h);
    }
    heads.sort_by(|a, b| a.x.total_cmp(&b.x));
    let mut events = Vec::new();
    let mut i = 0;
    while i < heads.len() {
        let h = heads[i];
        let mut group = vec![h];
        i += 1;
        while i < heads.len()
            && ((heads[i].x - h.x).abs() < s * 0.48 || {
                // Engravers offset seconds to opposite sides of the same stem.
                let n = heads[i];
                (n.step - h.step).abs() == 1
                    && (n.x - h.x).abs() < 1.30 * s
                    && h.stem
                        .zip(n.stem)
                        .is_some_and(|(a, b)| (a.x - b.x).abs() < s * 0.2 && a.dir == b.dir)
            })
        {
            group.push(heads[i]);
            i += 1;
        }
        let stem = group
            .iter()
            .filter_map(|p| p.stem)
            .max_by(|a, b| a.length.total_cmp(&b.length));
        let printed_hollow = group.iter().all(|p| p.hollow);
        let hollow = printed_hollow
            || (restore
                && group.len() == 1
                && stem.is_some_and(|st| st.dir > 0.)
                && aperture(&r, h.x, h.y));
        let mut duration = match (hollow, stem) {
            (true, None) => 16,
            (true, Some(_)) => 8,
            (false, Some(st)) => 4 >> r.bands(st, 1.0).max(r.bands(st, -1.0)),
            (false, None) => 4,
        };
        if restore
            && !hollow
            && duration >= 4
            && stem.is_some_and(|st| st.dir < 0.)
            && curved_flag(&r, h, -1.) > 0.46
        {
            duration = 2;
        }
        if duration >= 2 && group.iter().any(|p| r.dotted(p.x, p.step)) {
            duration += duration / 2;
        }
        let secondary = if let (Some(st), false, 1) = (stem, hollow, group.len()) {
            let reverse = r.stem(h.x, h.y, -st.dir);
            let flag_fit = curved_flag(&r, h, -st.dir);
            if let Some(other) = reverse.filter(|b| {
                b.length >= 2.1
                    && !staff
                        .bars
                        .iter()
                        .any(|&bar| (bar as f32 - b.x).abs() < 0.17 * s)
            }) {
                let beams = r.bands(other, 1.).max(r.bands(other, -1.));
                Some(if beams > 0 {
                    4 >> beams
                } else if flag_fit > 0.48 {
                    2
                } else {
                    4
                })
            } else if flag_fit > 0.67 {
                // Very pale stems can disappear in rasterization while their
                // flag and the opposing stem remain legible on a shared head.
                Some(2)
            } else {
                None
            }
        } else {
            None
        };
        let mut steps = group.iter().map(|p| p.step).collect::<Vec<_>>();
        steps.sort_unstable();
        steps.dedup();
        events.push(Event {
            x: h.x,
            auxiliary: (hollow || (restore && duration >= 4))
                && stem.is_some_and(|st| st.dir > 0.)
                && {
                    // In polyphonic engraving, a low long note with a down-stem
                    // can sustain underneath a higher up-stem phrase in this bar.
                    let bar_end = staff
                        .bars
                        .iter()
                        .copied()
                        .find(|&x| x as f32 > h.x)
                        .unwrap_or(staff.right) as f32;
                    heads.iter().any(|o| {
                        o.x > h.x + s
                            && o.x < bar_end
                            && (!restore || o.x < h.x + 6.0 * s)
                            && o.step > h.step
                            && !o.hollow
                            && o.stem.is_some_and(|st| st.dir < 0.)
                    })
                },
            alters: steps.iter().map(|&st| accidental(&r, h.x, st)).collect(),
            steps,
            duration,
        });
        if let Some(duration) = secondary {
            let mut voice = events.last().unwrap().clone();
            voice.duration = duration;
            voice.auxiliary = true;
            events.push(voice);
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_printed_head_can_carry_two_stems_with_different_durations() {
        let s = 18.0;
        let staff = Staff {
            left: 10,
            right: 200,
            top: 72.0,
            spacing: s,
            bars: vec![10, 200],
            joins_next: false,
        };
        let mut page = GrayPage {
            width: 220,
            height: 230,
            pixels: vec![255; 220 * 230],
        };
        let (cx, cy) = (98.0, 144.0);
        let (up_x, down_x) = (cx + 0.58 * s, cx - 0.58 * s);
        let (up_tip, down_tip) = (cy - 3.7 * s, cy + 3.3 * s);
        for y in 0..page.height {
            for x in staff.left..staff.right {
                let (px, py) = (x as f32, y as f32);
                let mut gray = 255u8;
                if (0..5).any(|l| (py - staff.top - s * l as f32).abs() < 0.8) {
                    gray = 70;
                }
                let (u, v) = ((px - cx) / s, (py - cy) / s);
                if (u / 0.64).powi(2) + ((v + 0.25 * u) / 0.42).powi(2) < 1.
                    || ((px - up_x).abs() < 1.15 && (up_tip..=cy).contains(&py))
                    || ((px - down_x).abs() < 1.15 && (cy..=down_tip).contains(&py))
                    || ((up_x..up_x + 2.7 * s).contains(&px)
                        && ((up_tip..up_tip + 0.34 * s).contains(&py)
                            || (up_tip + 0.67 * s..up_tip + 1.01 * s).contains(&py)))
                {
                    gray = 0;
                }
                let (u, v) = ((px - down_x) / (s * 1.08), (py - down_tip) / (s * 2.6) + 1.);
                if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                    let alpha = GLYPHS[5 * 480 + (24. * v) as usize * 20 + (20. * u) as usize];
                    gray = gray.min(255 - alpha);
                }
                page.pixels[y * page.width + x] = gray;
            }
        }
        let notes = read_staff_from(&page, &staff, 30);
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert_eq!(notes[0].steps, vec![0]);
        assert_eq!(notes[0].steps, notes[1].steps);
        assert_eq!(notes[0].x, notes[1].x);
        assert_eq!((notes[0].duration, notes[0].auxiliary), (1, false));
        assert_eq!((notes[1].duration, notes[1].auxiliary), (2, true));
    }
}
