//! Measure a double beam across the space between two stems. The middle of a
//! beam survives low-resolution scans in which the beamlets at the stems merge.
use crate::heads::Event;
use crate::vision::{GrayPage, Staff};

struct Image<'a> {
    page: &'a GrayPage,
    staff: &'a Staff,
    line_background: Vec<u8>,
    top: usize,
}

impl Image<'_> {
    fn ink(&self, x: f32, y: f32) -> f32 {
        if x < 0.0
            || y < 0.0
            || x.round() as usize >= self.page.width
            || y.round() as usize >= self.page.height
        {
            return 0.;
        }
        let offset = y.round() as usize * self.page.width + x.round() as usize;
        (255 - self.page.pixels[offset]) as f32 / 255.
    }

    // A horizontal eighth-note beam can lie next to the bottom staff line.
    // Discount the staff's own ink before looking for a second beam shoulder.
    fn stroke(&self, x: f32, y: f32) -> f32 {
        let baseline = (y.round() as usize)
            .checked_sub(self.top)
            .and_then(|row| self.line_background.get(row))
            .copied()
            .unwrap_or(0) as f32
            / 255.;
        ((self.ink(x, y) - baseline) / (1. - baseline).max(0.18)).clamp(0., 1.)
    }

    fn has_stem(&self, x: f32, head: f32, beam: f32) -> bool {
        let s = self.staff.spacing;
        [-0.13, 0.0, 0.13].iter().any(|offset| {
            let at = x + offset * s;
            let good = (1..=12)
                .filter(|i| {
                    let t = *i as f32 / 13.;
                    let y = head + (beam - head) * t;
                    [-0.05, 0., 0.05]
                        .iter()
                        .any(|dx| self.ink(at + dx * s, y) > 0.29)
                })
                .count();
            good >= 10
        })
    }

    fn pair(&self, a: &Event, b: &Event) -> bool {
        let s = self.staff.spacing;
        let note_y = |p: i32| self.staff.top + (4. - p as f32 / 2.) * s;
        for dir in [-1., 1.] {
            let outer = |event: &Event| {
                if dir < 0. {
                    *event.steps.iter().max().unwrap()
                } else {
                    *event.steps.iter().min().unwrap()
                }
            };
            let (y0, y1) = (note_y(outer(a)), note_y(outer(b)));
            let (x0, x1) = (a.x - dir * 0.52 * s, b.x - dir * 0.52 * s);
            let mut candidates = Vec::new();
            for slope in [-0.46, -0.34, -0.23, -0.12, 0., 0.12, 0.23, 0.34, 0.46] {
                let dy = slope * (x1 - x0);
                for k in 13..=57 {
                    let center = y0 + dir * k as f32 * 0.12 * s;
                    let len = (center + dy - y1) * dir / s;
                    if !(1.55..=6.9).contains(&len) {
                        continue;
                    }
                    // The two dark shoulders and lighter paper on either side
                    // distinguish paired beams from a single stroke or staff line.
                    let mut supported = 0;
                    let mut confidence = 0.;
                    for ix in 0..7 {
                        let t = 0.25 + ix as f32 / 12.0;
                        let (x, y) = (x0 + (x1 - x0) * t, center + dy * t);
                        let left = self
                            .stroke(x, y - s * 0.34)
                            .max(self.stroke(x, y - s * 0.43));
                        let right = self
                            .stroke(x, y + s * 0.34)
                            .max(self.stroke(x, y + s * 0.43));
                        let border = self.ink(x, y - 0.91 * s).max(self.ink(x, y + 0.91 * s));
                        let c = left.min(right) - border * 0.7;
                        if c > 0.37 {
                            supported += 1;
                        }
                        confidence += c;
                    }
                    if supported >= 6 && confidence / 7. > 0.46 {
                        candidates.push((confidence, center, center + dy));
                    }
                }
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, a_beam, b_beam) in candidates.into_iter().take(6) {
                if self.has_stem(x0, y0, a_beam) && self.has_stem(x1, y1, b_beam) {
                    return true;
                }
            }
        }
        false
    }
}

pub fn refine(page: &GrayPage, staff: &Staff, events: &mut [Event]) {
    let top = (staff.top - 0.45 * staff.spacing).max(0.) as usize;
    let end = ((staff.top + 4.45 * staff.spacing).ceil() as usize).min(page.height);
    let line_background = (top..end)
        .map(|row| {
            let mut ink = [0u8; 32];
            for (i, p) in ink.iter_mut().enumerate() {
                let x = (staff.left + (staff.right - staff.left) * (i * 2 + 1) / 64)
                    .min(page.width - 1);
                *p = 255 - page.pixels[row * page.width + x];
            }
            *ink.select_nth_unstable(14).1
        })
        .collect();
    let image = Image {
        page,
        staff,
        line_background,
        top,
    };
    let indices: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.auxiliary && !e.steps.is_empty())
        .map(|(i, _)| i)
        .collect();
    for pair in indices.windows(2) {
        let (i, j) = (pair[0], pair[1]);
        let (left, right) = (&events[i], &events[j]);
        if !matches!(left.duration, 1 | 2 | 4)
            || !matches!(right.duration, 1 | 2 | 4)
            || (left.duration == 1 && right.duration == 1)
        {
            continue;
        }
        let gap = (right.x - left.x) / staff.spacing;
        if !(1.25..=6.).contains(&gap)
            || staff
                .bars
                .iter()
                .any(|x| left.x < *x as f32 && (*x as f32) < right.x)
        {
            continue;
        }
        if image.pair(left, right) {
            events[i].duration = 1;
            events[j].duration = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_a_blurred_double_beam_from_a_single_beam() {
        let staff = Staff {
            left: 0,
            right: 149,
            top: 78.,
            spacing: 16.,
            bars: vec![],
            joins_next: false,
        };
        let xs = [41., 91.];
        // Notehead centers at y=126, stems reach a slightly sloping beam.
        for paired in [false, true] {
            let mut page = GrayPage {
                width: 150,
                height: 160,
                pixels: vec![255; 150 * 160],
            };
            for y in 0..page.height {
                for x in 0..page.width {
                    let px = x as f32;
                    let py = y as f32;
                    let beam_y = 63. - (px - 49.) * 0.12;
                    let mut intensity = 255.;
                    for center in xs {
                        if (px - (center + 8.)).abs() < 2. && py >= beam_y && py <= 126. {
                            intensity = 60.;
                        }
                    }
                    if (49.0..=99.0).contains(&px) {
                        let centers = if paired {
                            vec![beam_y, beam_y + 11.]
                        } else {
                            vec![beam_y]
                        };
                        for band in centers {
                            // Antialiased edges with a 3-pixel transition.
                            let ink = (1. - ((py - band).abs() - 2.5).max(0.) / 3.).clamp(0., 1.);
                            intensity = f32::min(intensity, 255. - 205. * ink);
                        }
                    }
                    page.pixels[y * page.width + x] = intensity as u8;
                }
            }
            let mut events = xs.map(|x| Event {
                x,
                steps: vec![2],
                duration: 2,
                alters: vec![None],
                auxiliary: false,
            });
            refine(&page, &staff, &mut events);
            assert!(events
                .iter()
                .all(|e| e.duration == if paired { 1 } else { 2 }));
        }
    }
}
