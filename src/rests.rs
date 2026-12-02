//! Rest detection in the staff band. Masks are resampled Bravura Text rest glyphs,
//! U+E4E5–U+E4E7, under the SIL OFL in licenses/Bravura-OFL.txt.
use crate::heads::Event;
use crate::vision::{GrayPage, Staff};
use std::sync::OnceLock;

const MASK_W: usize = 12;
const MASK_H: usize = 24;
const CELLS: usize = MASK_W * MASK_H;

fn masks() -> &'static [[f32; CELLS]; 3] {
    static MASKS: OnceLock<[[f32; CELLS]; 3]> = OnceLock::new();
    MASKS.get_or_init(|| {
        let mut masks = [[0.0; CELLS]; 3];
        for (i, glyph) in include_str!("rest_masks.txt")
            .bytes()
            .filter(u8::is_ascii_hexdigit)
            .enumerate()
        {
            masks[i / CELLS][i % CELLS] = (glyph as char).to_digit(16).unwrap() as f32 / 15.0;
        }
        masks
    })
}

struct Band {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    ink: Vec<u8>,
    usable_row: Vec<bool>,
}

impl Band {
    fn new(page: &GrayPage, staff: &Staff, start: usize, upper: f32, lower: f32) -> Option<Self> {
        let left = start.max(staff.left);
        let width = staff.right.min(page.width).checked_sub(left)?;
        let top = (staff.top + upper * staff.spacing).max(0.0) as usize;
        let bottom = ((staff.top + lower * staff.spacing).ceil() as usize).min(page.height);
        let height = bottom.checked_sub(top)?;
        if width < 4 || height < 4 || staff.spacing < 3.0 {
            return None;
        }
        let mut ink = Vec::with_capacity(width * height);
        let mut usable_row = Vec::with_capacity(height);
        let stride = ((staff.spacing * 0.55) as usize).max(1);
        for y in top..bottom {
            let at = y * page.width + left;
            let row = &page.pixels[at..at + width];
            let mut background: Vec<u8> = row.iter().step_by(stride).copied().collect();
            let mid = background.len() / 2;
            let background = *background.select_nth_unstable(mid).1;
            // Where a black staff line covers a glyph, that row carries no shape information.
            usable_row.push(background > 90);
            for &sample in row {
                ink.push(if background <= 90 {
                    0
                } else {
                    ((background.saturating_sub(sample) as u16 * 255) / background as u16) as u8
                });
            }
        }
        Some(Self {
            left,
            top,
            width,
            height,
            ink,
            usable_row,
        })
    }

    fn pixel(&self, x: usize, y: usize) -> u8 {
        self.ink[y * self.width + x]
    }

    fn bounds(&self, left: usize, right: usize, spacing: f32) -> Option<(usize, usize)> {
        let minimum = (0.08 * spacing).round().max(1.0) as usize;
        // A dynamic below the staff can share the same columns as a rest.
        // Keep the heaviest vertically connected cluster, bridging one staff stroke.
        let mut best = (0, 0, 0);
        let mut cluster = (0, 0, 0);
        let max_gap = (0.50 * spacing).ceil() as usize;
        for y in 0..self.height {
            let count = (left..right).filter(|&x| self.pixel(x, y) >= 92).count();
            if count < minimum {
                continue;
            }
            if cluster.2 == 0 || y - cluster.1 > max_gap {
                cluster = (y, y + 1, count);
            } else {
                cluster.1 = y + 1;
                cluster.2 += count;
            }
            if cluster.2 > best.2 {
                best = cluster;
            }
        }
        (best.2 > 0).then_some((best.0, best.1))
    }

    fn match_mask(&self, mask: &[f32; CELLS], left: f32, top: f32, w: f32, h: f32) -> f32 {
        let mut cross = 0.0;
        let mut total = 0.0;
        for y in 0..MASK_H {
            let py = (top + (y as f32 + 0.5) * h / MASK_H as f32).floor() as isize;
            if py < 0 || py >= self.height as isize || !self.usable_row[py as usize] {
                continue;
            }
            for x in 0..MASK_W {
                let px = (left + (x as f32 + 0.5) * w / MASK_W as f32).floor() as isize;
                let signal = if (0..self.width as isize).contains(&px) {
                    self.pixel(px as usize, py as usize) as f32 / 255.0
                } else {
                    0.0
                };
                let expected = mask[y * MASK_W + x];
                total += signal * signal + expected * expected;
                cross += signal * expected;
            }
        }
        2.0 * cross / total.max(1.0)
    }

    fn rectangle(
        &self,
        left: usize,
        right: usize,
        top: usize,
        bottom: usize,
        staff: &Staff,
    ) -> Option<u32> {
        let spacing = staff.spacing;
        let step = (self.top as f32 - staff.top) / spacing;
        let center = step + (top + bottom) as f32 / (2.0 * spacing);
        // The conventional single-voice positions are below line two (whole)
        // and above line three (half). A sloping notehead has rounded corners.
        let duration = if (center - 1.27).abs() <= 0.18 {
            16
        } else if (center - 1.73).abs() <= 0.18 {
            8
        } else {
            return None;
        };
        let mut area = 0;
        let mut marked = 0;
        for y in top..bottom {
            if !self.usable_row[y] {
                continue;
            }
            for x in left..right {
                area += 1;
                if self.pixel(x, y) >= 92 {
                    marked += 1;
                }
            }
        }
        (area > 0 && marked as f32 / area as f32 >= 0.82).then_some(duration)
    }

    fn classify(&self, left: usize, right: usize, staff: &Staff) -> Option<u32> {
        let sp = staff.spacing;
        let (top, bottom) = self.bounds(left, right, sp)?;
        let w = (right - left) as f32;
        let h = (bottom - top) as f32;
        let wn = w / sp;
        let hn = h / sp;
        if (0.78..=1.70).contains(&wn) && (0.27..=0.73).contains(&hn) {
            return self.rectangle(left, right, top, bottom, staff);
        }
        if !(0.42..=1.85).contains(&wn) || !(1.05..=3.65).contains(&hn) {
            return None;
        }
        let center = (self.top as f32 + (top + bottom) as f32 / 2.0 - staff.top) / sp;
        let mut best = (0.0, 0);
        for (i, &(duration, nominal_w, nominal_h, nominal_y)) in [
            (4, 1.08_f32, 2.95_f32, 2.0_f32),
            (2, 1.0, 1.72, 2.15),
            (1, 1.3, 2.72, 2.65),
        ]
        .iter()
        .enumerate()
        {
            if (center - nominal_y).abs() > 1.15
                || hn < 0.56 * nominal_h
                || hn > 1.35 * nominal_h
                || wn < 0.50 * nominal_w
                || wn > 1.48 * nominal_w
            {
                continue;
            }
            for scale_y in [0.96, 1.1, 1.24, nominal_h / hn] {
                for shift_y in [-0.10, 0.0, 0.10] {
                    let scaled_h = h * scale_y;
                    let y = top as f32 + (h - scaled_h) * 0.5 + shift_y * sp;
                    for shift_x in [-0.08, 0.0, 0.08] {
                        let score = self.match_mask(
                            &masks()[i],
                            left as f32 + shift_x * sp,
                            y,
                            w,
                            scaled_h,
                        );
                        if score > best.0 {
                            best = (score, duration);
                        }
                    }
                }
            }
        }
        let minimum = if best.1 == 4 { 0.75 } else { 0.76 };
        (best.0 >= minimum).then_some(best.1)
    }
}

#[derive(Clone, Copy)]
struct FlagRest {
    x: f32,
    y: f32,
    height: f32,
    duration: u32,
    score: f32,
}

/// Compare the glyph and its surrounding white space. Centering and normalizing both
/// signals lets a pale grey flag survive even when its ink is lighter than a staff line.
fn flag_score(band: &Band, mask: &[f32; CELLS], x: f32, y: f32, w: f32, h: f32, fine: bool) -> f32 {
    let x = x - w * 0.5;
    let y = y - h * 0.5;
    let dx = w / MASK_W as f32;
    let dy = h / MASK_H as f32;
    let pixel = |u: f32, v: f32| {
        let px = (x + u * w) as i32;
        let py = (y + v * h) as i32;
        if px < 0 || px >= band.width as i32 || py < 0 || py >= band.height as i32 {
            0.0
        } else {
            band.pixel(px as usize, py as usize) as f32 / 255.0
        }
    };
    if pixel(0.35, 0.13).max(pixel(0.46, 0.10)) < 0.13 {
        return 0.;
    }
    let stride_x = if fine { 1 } else { 2 };
    let stride_y = if fine { 2 } else { 3 };
    let (mut samples, mut signal_sum, mut template_sum) = (0f32, 0f32, 0f32);
    let (mut signal_power, mut template_power, mut product) = (0f32, 0f32, 0f32);
    for v in (-2..MASK_H as i32 + 2).step_by(stride_y) {
        let py = (y + (v as f32 + 0.5) * dy).floor() as i32;
        if py < 0 || py >= band.height as i32 || !band.usable_row[py as usize] {
            continue;
        }
        for u in (-2..MASK_W as i32 + 2).step_by(stride_x) {
            let px = (x + (u as f32 + 0.5) * dx).floor() as i32;
            if px < 0 || px >= band.width as i32 {
                continue;
            }
            let signal = band.pixel(px as usize, py as usize) as f32 / 255.0;
            let expected = if (0..MASK_W as i32).contains(&u) && (0..MASK_H as i32).contains(&v) {
                mask[v as usize * MASK_W + u as usize]
            } else {
                0.0
            };
            samples += 1.;
            signal_sum += signal;
            template_sum += expected;
            signal_power += signal * signal;
            template_power += expected * expected;
            product += signal * expected;
        }
    }
    let covariance = samples * product - signal_sum * template_sum;
    let reference = samples * template_power - template_sum * template_sum;
    if covariance < 0.16 * reference {
        return 0.;
    }
    covariance
        / ((samples * signal_power - signal_sum * signal_sum) * reference)
            .max(0.001)
            .sqrt()
}

fn find_flags(
    page: &GrayPage,
    staff: &Staff,
    start: usize,
    notes: &[Event],
    existing: &[Event],
    previous_bottom: Option<f32>,
) -> Vec<FlagRest> {
    let upper = previous_bottom.map_or(-7.0, |bottom| {
        ((bottom - staff.top) / staff.spacing).max(-7.0)
    });
    let Some(band) = Band::new(page, staff, start, upper, 5.25) else {
        return Vec::new();
    };
    let sp = staff.spacing;
    let mut candidates = Vec::new();
    let stride = (0.17 * sp).round().max(1.0) as usize;
    for px in (0..band.width).step_by(stride) {
        let x = band.left as f32 + px as f32;
        if staff.bars.iter().any(|&v| (v as f32 - x).abs() < 0.70 * sp) {
            continue;
        }
        // Standard eighth rests sit near the middle of the staff. A sixteenth in
        // the upper voice can be displaced above a sustained lower-voice note.
        // Vertical offsets below are in quarters of one staff space.
        for &(duration, glyph, first, last, width, height, threshold) in &[
            (2, 1, 7, 10, 1.10, 1.90, 0.64),
            (1, 2, -23, 10, 1.52, 2.62, 0.70),
        ] {
            if duration == 2 && existing.iter().any(|e| (e.x - x).abs() < 0.75 * sp) {
                continue;
            }
            let overlapping_pitch = notes
                .iter()
                .any(|e| !e.auxiliary && (e.x - x).abs() < 0.75 * sp);
            let threshold = if duration == 2 && overlapping_pitch {
                0.70
            } else {
                threshold
            };
            for level in first..=last {
                let cy = staff.top - band.top as f32 + level as f32 * sp / 4.;
                if cy - height * sp * 0.46 < 0. {
                    continue;
                }
                let coarse = flag_score(
                    &band,
                    &masks()[glyph],
                    px as f32,
                    cy,
                    width * sp,
                    height * sp,
                    false,
                );
                if coarse < threshold - 0.15 {
                    continue;
                }
                let mut best = FlagRest {
                    x,
                    y: cy + band.top as f32,
                    height: height * sp,
                    duration,
                    score: 0.,
                };
                for dx in [-0.08, 0.0, 0.08] {
                    for dy in [-0.10, 0., 0.10] {
                        for (sw, sh) in [(0.92, 1.05), (1.00, 1.0), (1.12, 0.95)] {
                            let score = flag_score(
                                &band,
                                &masks()[glyph],
                                px as f32 + dx * sp,
                                cy + dy * sp,
                                width * sw * sp,
                                height * sh * sp,
                                true,
                            );
                            if score > best.score {
                                best = FlagRest {
                                    x: x + dx * sp,
                                    y: cy + dy * sp + band.top as f32,
                                    height: height * sh * sp,
                                    duration,
                                    score,
                                };
                            }
                        }
                    }
                }
                if best.score >= threshold {
                    candidates.push(best);
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut found: Vec<FlagRest> = Vec::new();
    for c in candidates {
        if found.iter().all(|other| (other.x - c.x).abs() > 0.8 * sp) {
            found.push(c);
        }
    }
    found
}

fn read_isolated(
    page: &GrayPage,
    staff: &Staff,
    music_start: usize,
    notes: &[Event],
) -> Vec<Event> {
    let Some(band) = Band::new(page, staff, music_start, -0.25, 3.90) else {
        return Vec::new();
    };
    let min_ink = (0.12 * staff.spacing).ceil() as usize;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for x in 0..band.width {
        let occupied = (0..band.height)
            .filter(|&y| band.pixel(x, y) >= 92)
            .take(min_ink)
            .count();
        if occupied < min_ink {
            continue;
        }
        if let Some((_, end)) = spans.last_mut() {
            if x - *end <= (0.08 * staff.spacing) as usize {
                *end = x + 1;
                continue;
            }
        }
        spans.push((x, x + 1));
    }
    let mut events = Vec::new();
    for (left, right) in spans {
        if (right - left) as f32 > 1.85 * staff.spacing {
            continue;
        }
        let x = band.left as f32 + (left + right) as f32 * 0.5;
        if notes
            .iter()
            .any(|e| !e.auxiliary && (e.x - x).abs() < 0.70 * staff.spacing)
            || staff
                .bars
                .iter()
                .any(|&b| (b as f32 - x).abs() < 0.68 * staff.spacing)
        {
            continue;
        }
        if let Some(duration) = band.classify(left, right, staff) {
            events.push(Event {
                x,
                steps: Vec::new(),
                alters: Vec::new(),
                auxiliary: false,
                duration,
            });
        }
    }
    events
}

/// Merge under the raster glyph. A flag can resemble a small pitched head, while a
/// real sustained note below the same rest belongs to another voice.
pub fn merge(
    page: &GrayPage,
    staff: &Staff,
    start: usize,
    events: &mut Vec<Event>,
    previous_bottom: Option<f32>,
) {
    let mut isolated = read_isolated(page, staff, start, events);
    let flags = find_flags(page, staff, start, events, &isolated, previous_bottom);
    for rest in &flags {
        isolated.retain(|other| (other.x - rest.x).abs() > 0.93 * staff.spacing);
        for event in events
            .iter_mut()
            .filter(|e| (e.x - rest.x).abs() < 0.65 * staff.spacing)
        {
            for i in (0..event.steps.len()).rev() {
                let y = staff.top + (4.0 - 0.5 * event.steps[i] as f32) * staff.spacing;
                if (y - rest.y).abs() < rest.height * 0.45 {
                    event.steps.remove(i);
                    if i < event.alters.len() {
                        event.alters.remove(i);
                    }
                }
            }
        }
    }
    events.retain(|e| !e.steps.is_empty());
    events.extend(isolated);
    events.extend(flags.iter().map(|r| Event {
        x: r.x,
        steps: Vec::new(),
        alters: Vec::new(),
        auxiliary: false,
        duration: r.duration,
    }));
    events.sort_by(|a, b| a.x.total_cmp(&b.x));
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read_rests(page: &GrayPage, staff: &Staff, start: usize, notes: &[Event]) -> Vec<Event> {
        let mut events = notes.to_vec();
        merge(page, staff, start, &mut events, None);
        events.into_iter().filter(|e| e.steps.is_empty()).collect()
    }

    #[test]
    fn distinguishes_hanging_and_sitting_rests_and_ignores_note_overlap() {
        let w = 220;
        let mut pixels = vec![255; w * 120];
        for line in 0..5 {
            pixels[(24 + 16 * line) * w..(24 + 16 * line + 1) * w].fill(0);
        }
        for (x, y) in [(45, 40), (105, 47), (165, 47)] {
            for dy in 0..9 {
                let left = (y + dy) * w + x;
                pixels[left..left + 17].fill(0);
            }
        }
        let staff = Staff {
            left: 0,
            right: w,
            top: 24.0,
            spacing: 16.0,
            bars: vec![],
            joins_next: false,
        };
        let page = GrayPage {
            pixels,
            width: w,
            height: 120,
        };
        let note = Event {
            x: 174.0,
            steps: vec![5],
            alters: vec![None],
            duration: 4,
            auxiliary: false,
        };
        let events = read_rests(&page, &staff, 0, &[note]);
        let durations: Vec<u32> = events.iter().map(|event| event.duration).collect();
        assert_eq!(durations, [16, 8]);
    }

    #[test]
    fn reads_pale_flags_and_a_displaced_sixteenth_above_a_sustained_note() {
        // Independent, low-resolution Leland engravings, SIL OFL in licenses/Leland-OFL.txt.
        const EIGHTH: [u16; 19] = [
            0x040c, 0x061e, 0x033f, 0x033f, 0x03df, 0x037e, 0x013c, 0x0180, 0x0180, 0x0080, 0x00c0,
            0x00c0, 0x0040, 0x0040, 0x0060, 0x0060, 0x0020, 0x0030, 0x0030,
        ];
        const SIXTEENTH: [u16; 27] = [
            0x60e0, 0x61f8, 0x31f8, 0x39f8, 0x3ff8, 0x13e0, 0x1800, 0x1800, 0x0800, 0x0c00, 0x0c1e,
            0x063f, 0x073f, 0x07bf, 0x02fe, 0x0300, 0x0300, 0x0300, 0x0100, 0x0180, 0x0180, 0x0080,
            0x00c0, 0x00c0, 0x0040, 0x0060, 0x0060,
        ];
        let width = 300;
        let height = 220;
        let mut pixels = vec![255; width * height];
        for line in 0..5 {
            pixels[(105 + 20 * line) * width..(106 + 20 * line) * width].fill(0);
        }
        for (left, top, rows, columns) in
            [(50, 128, &EIGHTH[..], 11), (148, 14, &SIXTEENTH[..], 15)]
        {
            for (row, bits) in rows.iter().enumerate() {
                for col in 0..columns {
                    if bits & (1 << col) == 0 {
                        continue;
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let at = (top + row * 2 + dy) * width + left + col * 2 + dx;
                            pixels[at] = pixels[at].min(180);
                        }
                    }
                }
            }
        }
        let staff = Staff {
            left: 0,
            right: width,
            top: 105.0,
            spacing: 20.0,
            bars: vec![210, 299],
            joins_next: false,
        };
        // Include a nearby head and its down-stem in the photographed band.
        for y in 72..90 {
            for x in 152..174 {
                if ((x as f32 - 163.) / 11.).powi(2) + ((y as f32 - 81.) / 8.).powi(2) < 1. {
                    pixels[y * width + x] = 50;
                }
            }
        }
        for y in 82..148 {
            pixels[y * width + 153] = 50;
        }
        let page = GrayPage {
            pixels,
            width,
            height,
        };
        let note = Event {
            x: 163.,
            steps: vec![10],
            alters: vec![None],
            auxiliary: true,
            duration: 8,
        };
        let rests = read_rests(&page, &staff, 0, &[note]);
        let durations: Vec<_> = rests.iter().map(|e| e.duration).collect();
        assert_eq!(durations, [2, 1]);
        assert!((rests[0].x - 61.).abs() < 5.);
        assert!((rests[1].x - 163.).abs() < 5.);
        // The same photographed mark must not be copied to another staff when
        // its glyph lies above the preceding staff's lowest line.
        let mut bounded = Vec::new();
        merge(&page, &staff, 0, &mut bounded, Some(76.));
        assert_eq!(bounded.len(), 1);
        assert_eq!(bounded[0].duration, 2);
    }
}
