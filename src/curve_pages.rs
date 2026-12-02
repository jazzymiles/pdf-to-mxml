//! Join matching ink at the right and left edges of consecutive printed pages.
use crate::marks::{Anchor, Curve, Kind, Side};
use crate::notation::{Page, RecognizedStaff};

/// Sample a short tie half printed between a system edge and its outermost
/// head. Models are in staff-space units to keep print and scan scales aligned.
fn edge_bow(
    page: &crate::vision::GrayPage,
    staff: &crate::vision::Staff,
    head: (f32, f32),
    edge: f32,
    side: Side,
) -> Option<f32> {
    let (x, y) = head;
    let s = staff.spacing;
    let distance = ((edge - x) / s).abs();
    if !(1.25..=10.).contains(&distance) {
        return None;
    }
    let dir = (edge - x).signum();
    let up = if side == Side::Above { -1. } else { 1. };
    let ink = |px: f32, py: f32| -> f32 {
        if px < 0. || py < 0. || px > (page.width - 1) as f32 || py > (page.height - 1) as f32 {
            return 0.;
        }
        f32::from(255 - page.pixels[py.round() as usize * page.width + px.round() as usize])
    };
    let mut best = (0., 0.);
    for lead in [-0.08, 0.14, 0.36, 0.6, 0.84] {
        for end_gap in [0.12, 0.38, 0.65, 0.95, 1.22, 1.5, 1.8] {
            let span = distance - end_gap - lead;
            if !(1.25..=8.5).contains(&span) {
                continue;
            }
            for gap in [0.34, 0.51, 0.68, 0.85, 1.02] {
                for rise in [0.27, 0.40, 0.55, 0.72, 0.9] {
                    let mut support = [0.; 3];
                    let mut samples = [0; 3];
                    for i in 0..21 {
                        let t = (i as f32 + 0.5) / 21.;
                        let px = x + dir * (lead + t * span) * s;
                        let py = y + up * (gap + rise * 4. * t * (1. - t)) * s;
                        let line = (py - staff.top) / s;
                        // Staff ink has no information about the tie where the two coincide.
                        if (-0.12..4.12).contains(&line) && (line - line.round()).abs() < 0.10 {
                            continue;
                        }
                        let v = ink(px, py)
                            .max(0.9 * ink(px, py - 0.045 * s))
                            .max(0.9 * ink(px, py + 0.045 * s));
                        let border = 0.5 * (ink(px, py - 0.23 * s) + ink(px, py + 0.23 * s));
                        let quality = ((v - border - 14.) / 155.).clamp(0., 1.);
                        support[i / 7] += quality;
                        samples[i / 7] += 1;
                    }
                    if samples.iter().any(|&count| count < 2) {
                        continue;
                    }
                    for k in 0..3 {
                        support[k] /= samples[k] as f32;
                    }
                    let weakest = support.into_iter().fold(1., f32::min);
                    let score = 0.55 * (support.iter().sum::<f32>() / 3.) + 0.45 * weakest;
                    if score > best.0 {
                        best = (score, (y + up * gap * s - staff.top) / s);
                    }
                }
            }
        }
    }
    (best.0 >= 0.60).then_some(best.1)
}

pub(crate) fn tie_fragments(
    page: &crate::vision::GrayPage,
    rows: &[RecognizedStaff],
    first: usize,
) -> Vec<crate::curves::Continuation> {
    use crate::curves::Continuation;
    let mut result = Vec::new();
    for (lane, row) in rows.iter().enumerate() {
        let Some(clef) = row.header.clef else {
            continue;
        };
        for outward in [false, true] {
            let mut voice = row.events.iter().enumerate().filter(|(_, e)| !e.auxiliary);
            let event = if outward {
                voice.next_back()
            } else {
                voice.next()
            };
            let Some((ix, e)) = event else { continue };
            let edge = if outward {
                row.staff.right
            } else {
                row.header.music_start
            } as f32;
            for (p, &step) in e.steps.iter().enumerate() {
                let y = row.staff.top + (4. - 0.5 * step as f32) * row.staff.spacing;
                for side in [Side::Above, Side::Below] {
                    if let Some(pitch_offset) = edge_bow(page, &row.staff, (e.x, y), edge, side) {
                        result.push(Continuation {
                            anchor: Anchor {
                                staff: first + lane,
                                event: ix,
                                step,
                            },
                            alter: e.alters.get(p).copied().flatten(),
                            outward,
                            side,
                            pitch_offset,
                            system: first,
                            lane,
                            lanes: rows.len(),
                            clef,
                            tie_only: true,
                        });
                    }
                }
            }
        }
    }
    result
}

/// One anchored end of a printed curve at a physical page break.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fragment {
    pub anchor: Anchor,
    pub outward: bool,
    pub tie_only: bool,
    pub side: Side,
    /// Vertical position of the free end in staff spaces from the top line.
    pub height: f32,
}

fn compatible(last_system_start: usize, a: &Fragment, b: &Fragment) -> bool {
    a.outward
        && !b.outward
        && a.anchor.staff.checked_sub(last_system_start) == Some(b.anchor.staff)
        && a.side == b.side
        && (!(a.tie_only || b.tie_only) || a.anchor.step == b.anchor.step)
        && (a.height - b.height).abs() < 1.45
}

fn kind(a: Anchor, b: Anchor, left: &RecognizedStaff, right: &RecognizedStaff) -> Kind {
    let from = &left.events[a.event];
    let to = &right.events[b.event];
    let interrupted = left.events[a.event + 1..]
        .iter()
        .chain(&right.events[..b.event])
        .any(|e| e.auxiliary == from.auxiliary);
    if a.step == b.step && from.auxiliary == to.auxiliary && !interrupted {
        // The writer resolves key signatures, written accidentals and the
        // sounding pitch carried by preceding ties, then confirms this tie.
        Kind::Tie
    } else {
        Kind::Slur
    }
}

/// Each resulting start anchor is local to the returned page; its end is
/// local to the immediately following physical page.
pub(crate) fn join(pages: &[Page], fragments: &[Vec<Fragment>]) -> Vec<(usize, Curve)> {
    let mut result = Vec::new();
    for (p, (pair, edges)) in pages.windows(2).zip(fragments.windows(2)).enumerate() {
        let (left, right) = (&pair[0], &pair[1]);
        if left.is_empty() || right.is_empty() || edges[0].is_empty() || edges[1].is_empty() {
            continue;
        }
        let last = left[..left.len() - 1]
            .iter()
            .rposition(|r| !r.staff.joins_next)
            .map_or(0, |i| i + 1);
        let first = right
            .iter()
            .position(|r| !r.staff.joins_next)
            .map_or(right.len(), |i| i + 1);
        let terminal = &left[last..];
        let initial = &right[..first];
        if terminal.len() != initial.len()
            || terminal.iter().zip(initial).any(|(l, r)| {
                l.header
                    .clef
                    .zip(r.header.clef)
                    .is_some_and(|(a, b)| a != b)
            })
        {
            continue;
        }
        for a in edges[0].iter().filter(|a| a.outward) {
            let matches = |a: &Fragment, b: &Fragment| compatible(last, a, b);
            let mut candidates = edges[1].iter().filter(|b| matches(a, b));
            let Some(b) = candidates.next() else { continue };
            // Ambiguity on either edge is enough to leave the marks unpaired.
            if candidates.next().is_some()
                || edges[0].iter().filter(|f| matches(f, b)).nth(1).is_some()
            {
                continue;
            }
            result.push((
                p,
                Curve {
                    start: a.anchor,
                    end: b.anchor,
                    side: a.side,
                    kind: kind(
                        a.anchor,
                        b.anchor,
                        &left[a.anchor.staff],
                        &right[b.anchor.staff],
                    ),
                },
            ));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::read_with_continuations;
    use crate::heads::Event;
    use crate::signatures::{Clef, Header};
    use crate::vision::{GrayPage, Staff};

    fn row(top: f32, step: i32) -> RecognizedStaff {
        RecognizedStaff {
            staff: Staff {
                left: 10,
                right: 230,
                top,
                spacing: 10.,
                bars: vec![10, 230],
                joins_next: false,
            },
            header: Header {
                clef: Some(Clef::Treble),
                fifths: None,
                time: None,
                music_start: 25,
            },
            events: [78., 168.]
                .into_iter()
                .map(|x| Event {
                    x,
                    steps: vec![step],
                    alters: vec![None],
                    auxiliary: false,
                    duration: 4,
                })
                .collect(),
        }
    }

    fn half_arc(left: bool) -> GrayPage {
        let mut page = GrayPage {
            pixels: vec![255; 260 * 180],
            width: 260,
            height: 180,
        };
        let (x0, x1) = if left { (169, 229) } else { (25, 78) };
        for x in x0..=x1 {
            let f = (x - x0) as f32 / (x1 - x0) as f32;
            let y = (78. - 24. * f * (1. - f)).round() as usize;
            for dy in 0..2 {
                page.pixels[(y + dy) * page.width + x] = 36;
            }
        }
        page
    }

    #[test]
    fn short_tie_halves_on_both_pitches_of_an_edge_chord() {
        let mut row = row(55., 4);
        row.staff.spacing = 20.;
        row.events[1].steps = vec![0, 4];
        row.events[1].alters = vec![None; 2];
        let mut page = GrayPage {
            pixels: vec![255; 260 * 180],
            width: 260,
            height: 180,
        };
        for y in [55, 75, 95, 115, 135] {
            for x in 10..230 {
                page.pixels[y * 260 + x] = 45;
            }
        }
        let rows = [row];
        assert!(tie_fragments(&page, &rows, 0).is_empty());
        // A straight staff or beam near a head does not establish a tie.
        for x in 170..225 {
            page.pixels[82 * 260 + x] = 0;
        }
        assert!(tie_fragments(&page, &rows, 0).is_empty());
        for x in 170..225 {
            page.pixels[82 * 260 + x] = 255;
        }
        for x in 170..=225 {
            let t = (x - 170) as f32 / 55.;
            for (head, sign) in [(95., -1.), (135., 1.)] {
                let y = (head + sign * (15. + 48. * t * (1. - t))).round() as usize;
                for dy in 0..3 {
                    page.pixels[(y + dy) * 260 + x] = 0;
                }
            }
        }
        let ends = tie_fragments(&page, &rows, 0);
        let mut ids = ends
            .iter()
            .map(|e| (e.anchor.step, e.side == Side::Above))
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, [(0, false), (4, true)]);
        assert!(ends.iter().all(|e| e.outward && e.tie_only));
    }

    #[test]
    fn matches_two_optical_page_fragments_only_across_an_adjacent_compatible_system() {
        let mut pages = vec![vec![row(65., 4)], vec![row(65., 4)]];
        let left = read_with_continuations(&half_arc(true), &pages[0]);
        let right = read_with_continuations(&half_arc(false), &pages[1]);
        assert!(left.0.is_empty() && right.0.is_empty());
        let mut edges = vec![left.1, right.1];
        let result = join(&pages, &edges);
        assert_eq!(result.len(), 1);
        assert_eq!(
            (
                result[0].0,
                result[0].1.kind,
                result[0].1.start.event,
                result[0].1.end.event
            ),
            (0, Kind::Tie, 1, 0)
        );
        let endpoint = edges[1].pop().unwrap();
        assert!(join(&pages, &edges).is_empty());
        edges[1].push(endpoint);
        edges[1].push(endpoint);
        assert!(join(&pages, &edges).is_empty());
        edges[1].pop();
        pages[1][0].header.clef = Some(Clef::Bass);
        assert!(join(&pages, &edges).is_empty());
        pages[1][0].header.clef = Some(Clef::Treble);
        pages.insert(1, vec![]);
        edges.insert(1, vec![]);
        assert!(join(&pages, &edges).is_empty());
    }

    #[test]
    fn uses_same_part_in_last_and_first_system_when_staff_indices_change() {
        let mut pages = vec![
            vec![row(35., 7), row(135., 4), row(230., 6)],
            vec![row(35., 4), row(135., 5)],
        ];
        pages[0][1].staff.joins_next = true;
        pages[1][0].staff.joins_next = true;
        let out = Fragment {
            anchor: Anchor {
                staff: 2,
                event: 1,
                step: 6,
            },
            height: -0.5,
            side: Side::Above,
            outward: true,
            tie_only: false,
        };
        let incoming = Fragment {
            anchor: Anchor {
                staff: 1,
                event: 0,
                step: 5,
            },
            outward: false,
            ..out
        };
        let edges = vec![vec![out], vec![incoming]];
        let result = join(&pages, &edges);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].1.kind, Kind::Slur);
        pages[1][0].header.clef = Some(Clef::Alto);
        assert!(join(&pages, &edges).is_empty());
        pages[1][0].header.clef = Some(Clef::Treble);
        pages[1][0].staff.joins_next = false;
        assert!(join(&pages, &edges).is_empty());
    }
}
