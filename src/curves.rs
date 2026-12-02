//! Recognize thin curved ink strokes, then attach their ends to the printed notes.
//! Coordinates in the normalized system image use ten pixels per staff space.
use crate::marks::{Anchor, Curve, Kind, Side};
use crate::notation::RecognizedStaff;
use crate::vision::GrayPage;

const UNIT: f32 = 10.0;

#[derive(Clone, Copy, Debug)]
struct Note {
    anchor: Anchor,
    x: f32,
    y: f32,
    auxiliary: bool,
    alter: Option<i8>,
}

struct SystemImage {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    x0: f32,
    y0: f32,
    scale: f32,
}

impl SystemImage {
    fn new(page: &GrayPage, rows: &[RecognizedStaff]) -> Self {
        let spacing = rows.iter().map(|r| r.staff.spacing).sum::<f32>() / rows.len() as f32;
        let scale = (spacing / UNIT).max(0.55);
        let x0 = rows
            .iter()
            .map(|r| r.header.music_start as f32)
            .fold(f32::INFINITY, f32::min)
            .max(0.);
        let y0 = (rows[0].staff.top - 9. * spacing).max(0.);
        let right = rows
            .iter()
            .map(|r| r.staff.right)
            .max()
            .unwrap_or(0)
            .min(page.width);
        let final_staff = &rows[rows.len() - 1].staff;
        let bottom = (final_staff.top + 12. * spacing).min(page.height as f32);
        let width = ((right as f32 - x0).max(0.) / scale).ceil() as usize;
        let height = ((bottom - y0).max(0.) / scale).ceil() as usize;
        let mut pixels = vec![255; width * height];
        for y in 0..height {
            let from = (y0 + y as f32 * scale) as usize;
            let to = ((y0 + (y + 1) as f32 * scale) as usize)
                .max(from + 1)
                .min(page.height);
            for x in 0..width {
                let left = (x0 + x as f32 * scale) as usize;
                let right = ((x0 + (x + 1) as f32 * scale) as usize)
                    .max(left + 1)
                    .min(page.width);
                let mut count = 0u32;
                let mut total = 0u32;
                for py in from..to {
                    for px in left..right {
                        total += page.pixels[py * page.width + px] as u32;
                        count += 1;
                    }
                }
                if let Some(value) = total.checked_div(count) {
                    pixels[y * width + x] = value as u8;
                }
            }
        }
        Self {
            pixels,
            width,
            height,
            x0,
            y0,
            scale,
        }
    }

    fn notes(&self, rows: &[RecognizedStaff], first: usize) -> Vec<Note> {
        let mut notes = Vec::new();
        for (s, r) in rows.iter().enumerate() {
            for (event, e) in r.events.iter().enumerate() {
                for (i, &step) in e.steps.iter().enumerate() {
                    let y = r.staff.top + (4. - 0.5 * step as f32) * r.staff.spacing;
                    notes.push(Note {
                        anchor: Anchor {
                            staff: first + s,
                            event,
                            step,
                        },
                        x: (e.x - self.x0) / self.scale,
                        y: (y - self.y0) / self.scale,
                        auxiliary: e.auxiliary,
                        alter: e.alters.get(i).copied().flatten(),
                    });
                }
            }
        }
        notes
    }
}

#[derive(Clone, Copy, Debug)]
struct Stroke {
    left: f32,
    right: f32,
    coeff: [f32; 3],
    residual: f32,
}
impl Stroke {
    fn y(self, x: f32) -> f32 {
        let u = 2. * (x - self.left) / (self.right - self.left) - 1.;
        self.coeff[0] + u * (self.coeff[1] + u * self.coeff[2])
    }
    fn side(self) -> Side {
        if self.coeff[2] > 0. {
            Side::Above
        } else {
            Side::Below
        }
    }
    fn overlaps(self, other: Self) -> bool {
        let lo = self.left.max(other.left);
        let hi = self.right.min(other.right);
        if hi - lo < 0.58 * (self.right - self.left).min(other.right - other.left) {
            return false;
        }
        [0.2, 0.5, 0.8].iter().all(|t| {
            let x = lo + t * (hi - lo);
            (self.y(x) - other.y(x)).abs() < 0.45 * UNIT
        })
    }
}

// Fit a centerline to the image of one component, retaining its actual bow
// and thickness. Linear beams, ledger lines and straight wedges fail this fit.
fn fit(component: &[usize], width: usize) -> Option<Stroke> {
    if component.len() < 15 {
        return None;
    }
    let mut left = usize::MAX;
    let mut right = 0;
    for &p in component {
        left = left.min(p % width);
        right = right.max(p % width);
    }
    let span = right - left;
    if !(13..=800).contains(&span) || component.len() > span * 7 {
        return None;
    }
    let mut low = vec![usize::MAX; span + 1];
    let mut high = vec![0; span + 1];
    for &p in component {
        let c = p % width - left;
        let y = p / width;
        low[c] = low[c].min(y);
        high[c] = high[c].max(y);
    }
    let broad = high.iter().zip(&low).filter(|(h, l)| **h > **l + 5).count();
    if broad > span / 8 + 1 {
        return None;
    }
    let n = span + 1;
    let mut sy = 0.;
    let mut su2 = 0.;
    let mut su4 = 0.;
    let mut suy = 0.;
    let mut su2y = 0.;
    let ys: Vec<_> = (0..n).map(|i| (low[i] + high[i]) as f32 * 0.5).collect();
    for (i, &y) in ys.iter().enumerate() {
        let u = 2. * i as f32 / span as f32 - 1.;
        let u2 = u * u;
        sy += y;
        su2 += u2;
        su4 += u2 * u2;
        suy += u * y;
        su2y += u2 * y;
    }
    let c = (su2y - su2 * sy / n as f32) / (su4 - su2 * su2 / n as f32);
    if c.abs() < 1.4 || c.abs() > 95. {
        return None;
    }
    let a = (sy - c * su2) / n as f32;
    let b = suy / su2;
    let mut stroke = Stroke {
        left: left as f32,
        right: right as f32,
        coeff: [a, b, c],
        residual: 0.,
    };
    let mut squared = 0.;
    for (i, &y) in ys.iter().enumerate() {
        squared += (y - stroke.y((left + i) as f32)).powi(2);
    }
    stroke.residual = (squared / n as f32).sqrt();
    if stroke.residual > 1.3 + 0.07 * c.abs() || c.abs() < 1.7 * stroke.residual {
        return None;
    }
    // An unresolved line with a small wobble still needs real curvature over several columns.
    (c.abs() / (span as f32) > 0.021 && b.abs() / (span as f32) < 0.80).then_some(stroke)
}

fn strokes(img: &SystemImage, level: u8) -> Vec<Stroke> {
    if img.width < 4 || img.height < 4 {
        return vec![];
    }
    // White perimeter permits cheap neighbour traversal without overflowing at an image edge.
    let stride = img.width + 2;
    let mut mask = vec![false; stride * (img.height + 2)];
    for (y, row) in img.pixels.chunks_exact(img.width).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            mask[(y + 1) * stride + x + 1] = v < level;
        }
    }
    let mut found = Vec::new();
    let mut stack = Vec::new();
    let mut component = Vec::new();
    for p in stride..mask.len() - stride {
        if !mask[p] {
            continue;
        }
        stack.push(p);
        mask[p] = false;
        component.clear();
        while let Some(q) = stack.pop() {
            component.push(q);
            for next in [
                q - stride - 1,
                q - stride,
                q - stride + 1,
                q - 1,
                q + 1,
                q + stride - 1,
                q + stride,
                q + stride + 1,
            ] {
                if mask[next] {
                    mask[next] = false;
                    stack.push(next);
                }
            }
        }
        if let Some(mut f) = fit(&component, stride) {
            f.left -= 1.;
            f.right -= 1.;
            f.coeff[0] -= 1.;
            found.push(f);
        }
    }
    found
}

// A single threshold keeps the strong center of an arc but clips its hairline
// ends. Follow each tangent through lighter pixels. Contrast measured normal
// to the tangent stops the trace at a staff line or an empty region.
fn trace_end(img: &SystemImage, curve: Stroke, left: bool) -> (f32, f32) {
    let direction = if left { -1. } else { 1. };
    let mut x = if left { curve.left } else { curve.right };
    let mut y = curve.y(x);
    let tangent =
        (2. * curve.coeff[1] + direction * 4. * curve.coeff[2]) / (curve.right - curve.left);
    let mut slope = tangent;
    let mut history = vec![(x, y)];
    let mut gaps = 0;
    let mut last = (x, y);
    let limit = ((curve.right - curve.left) * 0.46).clamp(7., 32.) as usize;
    let ink = |x: f32, y: f32| -> f32 {
        if x < 0. || y < 0. || x >= img.width as f32 || y >= img.height as f32 {
            return 0.;
        }
        (255 - img.pixels[(y as usize) * img.width + (x as usize)]) as f32
    };
    for _ in 0..limit {
        x += direction;
        let pred = y + slope * direction;
        let normal = (1. + slope * slope).sqrt();
        let (nx, ny) = (-slope / normal, 1. / normal);
        let mut best = (0., pred);
        for off in -3..=3 {
            let py = pred + off as f32 * 0.42;
            let central = ink(x, py);
            let back = (ink(x + nx * 2.7, py + ny * 2.7) + ink(x - nx * 2.7, py - ny * 2.7)) * 0.5;
            let quality = central - back - 4.0 * (py - pred).abs();
            if quality > best.0 {
                best = (quality, py);
            }
        }
        if best.0 > 49. && ink(x, best.1) > 55. {
            y = best.1;
            history.push((x, y));
            if history.len() > 7 {
                let (px, py) = history[history.len() - 7];
                let observed = (y - py) / (x - px);
                if (observed - tangent).abs() > 1.1 {
                    break;
                }
                slope = 0.55 * slope + 0.45 * observed;
            }
            gaps = 0;
            last = (x, y);
        } else {
            gaps += 1;
            y = pred;
            if gaps > 2 {
                break;
            }
        }
    }
    last
}

fn attachment_y(page: &GrayPage, row: &RecognizedStaff, note: Note, side: Side) -> Option<f32> {
    let staff = &row.staff;
    let s = staff.spacing;
    let event = &row.events[note.anchor.event];
    let x = event.x;
    let y = staff.top + (4. - 0.5 * note.anchor.step as f32) * s;
    let d = if side == Side::Above { -1. } else { 1. };
    let read = |x: i32, y: i32| {
        if x < 0 || y < 0 || x >= page.width as i32 || y >= page.height as i32 {
            255
        } else {
            page.pixels[y as usize * page.width + x as usize]
        }
    };
    let mut longest = 0;
    for offset in (0.32 * s) as i32..=(0.79 * s) as i32 {
        let px = (x - d * offset as f32).round() as i32;
        let mut last = 0;
        let mut gap = 0;
        for k in (0.2 * s) as i32..=(11. * s) as i32 {
            let py = (y + d * k as f32).round() as i32;
            let dark = read(px, py).min(read(px - 1, py)).min(read(px + 1, py));
            if dark < 207 {
                gap = 0;
                last = k;
            } else {
                gap += 1;
                if gap > (s * 0.17) as i32 {
                    break;
                }
            }
        }
        longest = longest.max(last);
    }
    (longest as f32 > 1.8 * s).then_some(y + d * longest as f32)
}

fn cross_anchors(
    page: &GrayPage,
    img: &SystemImage,
    stroke: Stroke,
    notes: &[Note],
    rows: &[RecognizedStaff],
    first: usize,
) -> Option<(Note, Note, f32)> {
    if stroke.coeff[1].abs() < 1.45 * UNIT || rows.len() < 2 {
        return None;
    }
    // The end further inside the staff group can attach to a long stem;
    // the opposite end must clear a written head on the neighbouring staff.
    // Use the bow and the two printed ends to choose their roles.
    let side = stroke.side();
    let outside = if side == Side::Above { 1. } else { -1. };
    let stem_first = outside * stroke.coeff[1] < 0.;
    let forward = if stem_first { 1. } else { -1. };
    let stem_end = trace_end(img, stroke, stem_first);
    let head_end = trace_end(img, stroke, !stem_first);
    let stem_gap = |n: Note| (stem_end.0 - n.x) * forward / UNIT;
    let clearance = |y: f32| ((y - img.y0) / img.scale - stem_end.1) * outside / UNIT;
    let mut best = None;
    for &stem_note in notes {
        let lane = stem_note.anchor.staff - first;
        let head_lane = if side == Side::Above {
            lane.checked_sub(1)
        } else {
            lane.checked_add(1).filter(|&i| i < rows.len())
        };
        let Some(head_lane) = head_lane else { continue };
        let dx = stem_gap(stem_note);
        if stem_note.auxiliary || !(-0.9..=2.8).contains(&dx) {
            continue;
        }
        let Some(tip) = attachment_y(page, &rows[lane], stem_note, side) else {
            continue;
        };
        let h = clearance(tip);
        if !(-0.6..=2.9).contains(&h) {
            continue;
        }
        for &head in notes {
            if head.anchor.staff != first + head_lane || head.auxiliary {
                continue;
            }
            let q = (head.x - head_end.0) * forward / UNIT;
            let v = (head.y - head_end.1) * outside / UNIT;
            if !(-0.95..=2.9).contains(&q) || !(-0.15..=2.3).contains(&v) {
                continue;
            }
            let (start, end) = if stem_first {
                (stem_note, head)
            } else {
                (head, stem_note)
            };
            if start.x + 1.4 * UNIT > end.x
                || rows[head_lane].staff.bars.iter().any(|&bar| {
                    let x = (bar as f32 - img.x0) / img.scale;
                    start.x < x && x < end.x
                })
            {
                continue;
            }
            let mut cost = (dx - 0.70).abs() * 0.25
                + (q - 0.28).abs() * 0.32
                + (h - 0.45).abs() * 0.30
                + (v - 0.8).abs() * 0.24;
            // Where consecutive stems both reach the taper, prefer the outer
            // supported attack. This works from either end of the phrase.
            if notes.iter().any(|&other| {
                other.anchor.staff == stem_note.anchor.staff
                    && !other.auxiliary
                    && (0.45..2.8).contains(&((stem_note.x - other.x) * forward / UNIT))
                    && (-0.65..=2.8).contains(&stem_gap(other))
                    && attachment_y(page, &rows[lane], other, side)
                        .is_some_and(|y| (-0.5..2.9).contains(&clearance(y)))
            }) {
                cost += 0.7;
            }
            if best.is_none_or(|(_, _, old)| cost < old) {
                best = Some((start, end, cost));
            }
        }
    }
    best
}
fn end_note(stroke: Stroke, notes: &[Note], left: bool, pos: (f32, f32)) -> Option<(Note, f32)> {
    let side = if stroke.side() == Side::Above {
        1.
    } else {
        -1.
    };
    let (x, y) = pos;
    let mut best = None;
    for &n in notes {
        let inward = (x - n.x) * if left { 1. } else { -1. };
        let height = (n.y - y) * side / UNIT;
        if !(-0.3..=12.0).contains(&height) || !(-0.85 * UNIT..=1.65 * UNIT).contains(&inward) {
            continue;
        }
        let cost = (inward / UNIT - 0.18).abs()
            + 0.075 * (height - 0.75).abs()
            + if n.auxiliary { 0.20 } else { 0. };
        if best.is_none_or(|(_, c)| cost < c) {
            best = Some((n, cost));
        }
    }
    best
}

struct Candidate {
    stroke: Stroke,
    curve: Curve,
    score: f32,
}

fn attach(
    page: &GrayPage,
    img: &SystemImage,
    stroke: Stroke,
    notes: &[Note],
    rows: &[RecognizedStaff],
    first: usize,
) -> Option<Candidate> {
    let extended = |left| {
        let x = if left { stroke.left } else { stroke.right };
        if stroke.coeff[1].abs() > 1.45 * UNIT {
            trace_end(img, stroke, left)
        } else {
            (x, stroke.y(x))
        }
    };
    let cross = cross_anchors(page, img, stroke, notes, rows, first);
    let (a, b, ca, cb) = if let Some((a, b, cost)) = cross {
        (a, b, cost, 0.)
    } else {
        let left = extended(true);
        let right = extended(false);
        let (a, ca) = end_note(stroke, notes, true, left)?;
        let (b, cb) = end_note(stroke, notes, false, right)?;
        if a.anchor.staff != b.anchor.staff {
            // A remote head on another staff is not an anchor solely because
            // it lines up horizontally: the curve must reach its head or stem.
            for (note, y) in [(a, left.1), (b, right.1)] {
                if (note.y - y).abs() <= 2.9 * UNIT {
                    continue;
                }
                let row = &rows[note.anchor.staff - first];
                let tip = attachment_y(page, row, note, stroke.side())?;
                if ((tip - img.y0) / img.scale - y).abs() > 2.9 * UNIT {
                    return None;
                }
            }
        }
        (a, b, ca, cb)
    };
    if b.x - a.x < 1.4 * UNIT || ca + cb > 3.0 {
        return None;
    }
    let same_voice = a.anchor.staff == b.anchor.staff && a.auxiliary == b.auxiliary;
    let tie = if same_voice
        && a.anchor.step == b.anchor.step
        && (b.alter.is_none() || a.alter == b.alter)
    {
        let events = &rows[a.anchor.staff - first].events;
        !events.iter().any(|e| {
            e.auxiliary == a.auxiliary
                && e.x
                    > events[a.anchor.event].x + 0.35 * rows[a.anchor.staff - first].staff.spacing
                && e.x
                    < events[b.anchor.event].x - 0.35 * rows[a.anchor.staff - first].staff.spacing
        })
    } else {
        false
    };
    if !tie && stroke.right - stroke.left < 4.2 * UNIT {
        // A short beam or the curve of a flag lives near the stems rather than
        // near the noteheads. Short phrase marks must visibly clear the heads.
        let dir = if stroke.side() == Side::Above {
            1.
        } else {
            -1.
        };
        let h0 = dir * (a.y - stroke.y(stroke.left)) / UNIT;
        let h1 = dir * (b.y - stroke.y(stroke.right)) / UNIT;
        if h0.max(h1) > 2.25 || stroke.coeff[2].abs() < 0.18 * UNIT {
            return None;
        }
    }
    if a.anchor.staff != b.anchor.staff
        && cross.is_none()
        && (stroke.right - stroke.left) < 4. * UNIT
    {
        return None;
    }
    let curve = Curve {
        start: a.anchor,
        end: b.anchor,
        side: stroke.side(),
        kind: if tie { Kind::Tie } else { Kind::Slur },
    };
    let score =
        2.5 - ca - cb - 0.25 * stroke.residual + (stroke.right - stroke.left).min(180.) * 0.017;
    Some(Candidate {
        curve,
        stroke,
        score,
    })
}

// A tie can begin beyond the width of a flagged head. When both ends belong
// to the same repeated pitch, use that musical constraint to test a wider
// horizontal range than for a general phrase slur. The arc still needs strong
// optical curvature and must terminate near both printed heads.
fn adjacent_tie(
    stroke: Stroke,
    notes: &[Note],
    rows: &[RecognizedStaff],
    first: usize,
) -> Option<Candidate> {
    if stroke.coeff[1].abs() > 1.0 * UNIT || (stroke.right - stroke.left) < 2.1 * UNIT {
        return None;
    }
    let side = if stroke.side() == Side::Above {
        1.
    } else {
        -1.
    };
    let mut best = None;
    for &a in notes {
        let dx = (stroke.left - a.x) / UNIT;
        let dy = side * (a.y - stroke.y(stroke.left)) / UNIT;
        if !(0.15..=2.65).contains(&dx) || !(-0.2..=2.0).contains(&dy) {
            continue;
        }
        let row = &rows[a.anchor.staff - first];
        let previous = &row.events[a.anchor.event];
        let next = row
            .events
            .iter()
            .enumerate()
            .skip(a.anchor.event + 1)
            .find(|(_, e)| {
                e.auxiliary == a.auxiliary && e.x > previous.x + 0.35 * row.staff.spacing
            });
        let Some((index, event)) = next else { continue };
        if !event.steps.contains(&a.anchor.step) {
            continue;
        }
        let b = notes.iter().find(|p| {
            p.anchor.staff == a.anchor.staff
                && p.anchor.event == index
                && p.anchor.step == a.anchor.step
        })?;
        let q = (b.x - stroke.right) / UNIT;
        let v = side * (b.y - stroke.y(stroke.right)) / UNIT;
        if !(-0.05..=2.65).contains(&q)
            || !(-0.2..=2.0).contains(&v)
            || b.alter.is_some() && a.alter != b.alter
        {
            continue;
        }
        let span = b.x - a.x;
        if (stroke.right - stroke.left) / span < 0.44 || stroke.coeff[2].abs() > 0.44 * span {
            continue;
        }
        let score = 2.0 + (stroke.right - stroke.left).min(180.) * 0.017
            - 0.27 * (dx - 0.7).abs()
            - 0.27 * (q - 0.7).abs()
            - 0.25 * stroke.residual;
        let c = Candidate {
            stroke,
            score,
            curve: Curve {
                start: a.anchor,
                end: b.anchor,
                side: stroke.side(),
                kind: Kind::Tie,
            },
        };
        if best
            .as_ref()
            .is_none_or(|old: &Candidate| score > old.score)
        {
            best = Some(c);
        }
    }
    best
}

#[derive(Clone, Copy)]
pub(crate) struct Continuation {
    pub(crate) anchor: Anchor,
    pub(crate) alter: Option<i8>,
    pub(crate) tie_only: bool,
    pub(crate) outward: bool,
    pub(crate) side: Side,
    pub(crate) pitch_offset: f32,
    pub(crate) system: usize,
    pub(crate) lane: usize,
    pub(crate) lanes: usize,
    pub(crate) clef: crate::signatures::Clef,
}

fn partial(
    stroke: Stroke,
    img: &SystemImage,
    rows: &[RecognizedStaff],
    notes: &[Note],
    first: usize,
) -> Option<Continuation> {
    // Require a taper close to an edge with no possible attack there; merely
    // ending near the final note of a system is not proof of continuation.
    for outward in [false, true] {
        let missing = if outward { stroke.right } else { stroke.left };
        let edge = if outward { img.width as f32 } else { 0. };
        if (missing - edge).abs() > 1.05 * UNIT {
            continue;
        }
        let local = if outward { stroke.left } else { stroke.right };
        let (note, cost) = end_note(stroke, notes, outward, (local, stroke.y(local)))?;
        if cost > 1.45 || (missing - note.x).abs() < 2.3 * UNIT || note.auxiliary {
            continue;
        }
        let lane = note.anchor.staff - first;
        let row = &rows[lane];
        if row.events.iter().any(|e| {
            !e.auxiliary
                && if outward {
                    e.x > row.events[note.anchor.event].x + 0.35 * row.staff.spacing
                } else {
                    e.x < row.events[note.anchor.event].x - 0.35 * row.staff.spacing
                }
        }) {
            continue;
        }
        let y = stroke.y(missing);
        let pitch_offset = (img.y0 + y * img.scale - row.staff.top) / row.staff.spacing;
        return Some(Continuation {
            anchor: note.anchor,
            alter: note.alter,
            tie_only: false,
            outward,
            side: stroke.side(),
            pitch_offset,
            system: first,
            lane,
            lanes: rows.len(),
            clef: row.header.clef?,
        });
    }
    None
}

fn join_continuations(rows: &[RecognizedStaff], fragments: &[Continuation], out: &mut Vec<Curve>) {
    let mut used = std::collections::BTreeSet::new();
    for a in fragments.iter().filter(|f| f.outward) {
        let mut next = fragments.iter().enumerate().filter(|(ix, b)| {
            !b.outward
                && !used.contains(ix)
                && b.system == a.system + a.lanes
                && b.lane == a.lane
                && a.lanes == b.lanes
                && a.side == b.side
                && (!(a.tie_only || b.tie_only) || a.anchor.step == b.anchor.step)
                && a.clef == b.clef
                && (a.pitch_offset - b.pitch_offset).abs() < 1.45
        });
        let Some((ix, b)) = next.next() else { continue };
        if next.next().is_some() {
            continue;
        }
        let start = a.anchor;
        let end = b.anchor;
        if out.iter().any(|c| c.start == start && c.end == end) {
            continue;
        }
        used.insert(ix);
        let no_rest = !rows[start.staff]
            .events
            .iter()
            .skip(start.event + 1)
            .any(|e| e.steps.is_empty())
            && !rows[end.staff]
                .events
                .iter()
                .take(end.event)
                .any(|e| e.steps.is_empty());
        let kind = if no_rest && start.step == end.step && (b.alter.is_none() || a.alter == b.alter)
        {
            Kind::Tie
        } else {
            Kind::Slur
        };
        out.push(Curve {
            start,
            end,
            side: a.side,
            kind,
        });
    }
}

// A barline can physically split every arc in a tied chord. Evaluate the
// printed ink between consecutive equal pitches directly, independently for
// each chord tone. Dots, stems and barlines contribute only isolated samples.
fn chord_ties(
    img: &SystemImage,
    rows: &[RecognizedStaff],
    first: usize,
    notes: &[Note],
    out: &mut Vec<Curve>,
) {
    let mut tentative = Vec::new();
    let ink = |x: f32, y: f32| {
        if x < 0. || y < 0. || x >= img.width as f32 || y >= img.height as f32 {
            0.
        } else {
            (255 - img.pixels[y.round().clamp(0., (img.height - 1) as f32) as usize * img.width
                + x.round().clamp(0., (img.width - 1) as f32) as usize]) as f32
        }
    };
    for &a in notes {
        let row = &rows[a.anchor.staff - first];
        let attack = &row.events[a.anchor.event];
        if a.auxiliary
            && row.events.iter().any(|e| {
                !e.auxiliary
                    && (e.x - attack.x).abs() < 0.25 * row.staff.spacing
                    && e.steps.contains(&a.anchor.step)
            })
        {
            continue;
        }
        let Some((j, next)) = row
            .events
            .iter()
            .enumerate()
            .skip(a.anchor.event + 1)
            .find(|(_, e)| e.auxiliary == a.auxiliary && e.x > attack.x + 0.35 * row.staff.spacing)
        else {
            continue;
        };
        if !next.steps.contains(&a.anchor.step) {
            continue;
        }
        let Some(b) = notes.iter().find(|p| {
            p.anchor.staff == a.anchor.staff
                && p.anchor.event == j
                && p.anchor.step == a.anchor.step
        }) else {
            continue;
        };
        if b.alter.is_some() && a.alter != b.alter {
            continue;
        }
        let span = b.x - a.x;
        if !(3.2 * UNIT..=35. * UNIT).contains(&span) {
            continue;
        }
        if out.iter().any(|c| c.start == a.anchor && c.end == b.anchor) {
            continue;
        }
        let mut best = (0., Side::Above);
        let mut continuous = false;
        for (dir, side) in [(-1., Side::Above), (1., Side::Below)] {
            for (left_trim, right_trim) in [
                (0.65, 0.65),
                (0.95, 0.95),
                (1.3, 1.3),
                (1.65, 1.65),
                (2.0, 0.8),
                (2.5, 0.8),
                (1.55, 0.7),
                (0.8, 1.6),
            ] {
                let left = a.x + left_trim * UNIT;
                let right = b.x - right_trim * UNIT;
                if right - left < 2. * UNIT {
                    continue;
                }
                for rise in [0.32, 0.47, 0.62, 0.85, 1.12, 1.4] {
                    for gap in [0.27, 0.42, 0.62, 0.82, 1.02, 1.25, 1.48, 1.70, 1.95] {
                        // Between closely spaced heads a full stem and beam can
                        // trace an apparent arch far away from both pitches.
                        if (gap + rise) * UNIT > (0.50 * span).max(1.75 * UNIT) {
                            continue;
                        }
                        for skew in [-0.32, 0., 0.32] {
                            let mut count = 0;
                            let mut total = 0.;
                            let mut thirds = [0; 3];

                            for i in 0..21 {
                                let t = (i as f32 + 0.5) / 21.;
                                let x = left + (right - left) * t;
                                let y = (1. - t) * a.y
                                    + t * b.y
                                    + dir
                                        * UNIT
                                        * (gap + skew * (t - 0.5) + rise * 4. * t * (1. - t));
                                let line =
                                    (img.y0 + y * img.scale - row.staff.top) / row.staff.spacing;
                                if (-0.1..=4.1).contains(&line)
                                    && (line - line.round()).abs() < 0.16
                                {
                                    continue;
                                }
                                let center = ink(x, y)
                                    .max(0.90 * ink(x, y - 0.65))
                                    .max(0.90 * ink(x, y + 0.65));
                                let border = (ink(x, y - 2.6) + ink(x, y + 2.6)) * 0.5;
                                let contrast = center - border;
                                count += 1;

                                if contrast > 24. && center > 60. {
                                    total += (contrast / 100.).min(1.0);
                                    thirds[i / 7] += 1;
                                }
                            }
                            if count < 12 || thirds.contains(&0) {
                                continue;
                            }
                            let score = total / count as f32;
                            if score > best.0 {
                                best = (score, side);
                                continuous = thirds.iter().all(|&v| v >= 5);
                            }
                        }
                    }
                }
            }
        }
        let curve = Curve {
            start: a.anchor,
            end: b.anchor,
            kind: Kind::Tie,
            side: best.1,
        };
        let crosses_other_voice = row.events.iter().any(|e| {
            !e.auxiliary
                && !e.steps.is_empty()
                && e.x > attack.x + row.staff.spacing * 0.35
                && e.x < next.x - row.staff.spacing * 0.35
        });
        if a.auxiliary && crosses_other_voice && !continuous {
            continue;
        }
        let staff_contains_arc = (0..=8).contains(&a.anchor.step)
            || best.1 == Side::Below && a.anchor.step > 8
            || best.1 == Side::Above && a.anchor.step < 0;
        if best.0 > 0.60 && (!staff_contains_arc || span < 9. * UNIT || continuous && best.0 > 0.74)
            || continuous
                && best.0 > 0.425
                && (!staff_contains_arc || best.0 > 0.52 && span < 9. * UNIT)
        {
            out.push(curve);
        } else if best.0 > 0.54 && attack.steps.len() > 1 && next.steps.len() > 1 {
            tentative.push(curve);
        }
    }
    // A family of parallel, separately measured arcs is further evidence for
    // a faint member. Require an independently confirmed sibling between these same chords.
    for c in tentative {
        if out.iter().any(|o| {
            o.kind == Kind::Tie
                && o.side == c.side
                && o.start.staff == c.start.staff
                && o.start.event == c.start.event
                && o.end.event == c.end.event
                && o.start.step != c.start.step
        }) {
            out.push(c);
        }
    }
}

fn system(
    page: &GrayPage,
    rows: &[RecognizedStaff],
    first: usize,
    out: &mut Vec<Curve>,
    fragments: &mut Vec<Continuation>,
) {
    let img = SystemImage::new(page, rows);
    let notes = img.notes(rows, first);
    let mut candidates = Vec::new();
    // At one level a slur may touch a staff or note. A darker level often
    // separates those shapes and recovers the same stroke independently.
    for level in [95, 120, 145, 168, 190, 211] {
        for s in strokes(&img, level) {
            if let Some(c) = attach(page, &img, s, &notes, rows, first)
                .or_else(|| adjacent_tie(s, &notes, rows, first))
            {
                candidates.push(c);
            } else if let Some(f) = partial(s, &img, rows, &notes, first) {
                if !fragments
                    .iter()
                    .any(|g| g.anchor == f.anchor && g.outward == f.outward && g.side == f.side)
                {
                    fragments.push(f);
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for c in candidates {
        if kept
            .iter()
            .any(|k| k.curve == c.curve || k.stroke.overlaps(c.stroke))
        {
            continue;
        }
        kept.push(c);
    }
    out.extend(kept.into_iter().map(|c| c.curve));
    chord_ties(&img, rows, first, &notes, out);
    for f in crate::curve_pages::tie_fragments(page, rows, first) {
        if !fragments
            .iter()
            .any(|g| g.anchor == f.anchor && g.outward == f.outward && g.side == f.side)
        {
            fragments.push(f);
        }
    }
}

/// Trace complete printed arcs and keep evidence at each outer page boundary.
pub(crate) fn read_with_continuations(
    page: &GrayPage,
    rows: &[RecognizedStaff],
) -> (Vec<Curve>, Vec<crate::curve_pages::Fragment>) {
    let mut start = 0;
    let mut curves = Vec::new();
    let mut fragments = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if !row.staff.joins_next || i + 1 == rows.len() {
            system(page, &rows[start..=i], start, &mut curves, &mut fragments);
            start = i + 1;
        }
    }
    join_continuations(rows, &fragments, &mut curves);
    let edges = fragments
        .into_iter()
        .filter(|f| {
            if f.outward {
                f.system + f.lanes == rows.len()
            } else {
                f.system == 0
            }
        })
        .map(|f| crate::curve_pages::Fragment {
            anchor: f.anchor,
            outward: f.outward,
            side: f.side,
            height: f.pitch_offset,
            tie_only: f.tie_only,
        })
        .collect();
    (curves, edges)
}

#[cfg(test)]
pub fn read(page: &GrayPage, rows: &[RecognizedStaff]) -> Vec<Curve> {
    read_with_continuations(page, rows).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        heads::Event,
        signatures::{Clef, Header},
        vision::Staff,
    };
    fn row(top: f32, positions: &[(f32, i32)]) -> RecognizedStaff {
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
                fifths: Some(0),
                time: Some((4, 4)),
                music_start: 25,
            },
            events: positions
                .iter()
                .map(|&(x, step)| Event {
                    x,
                    steps: vec![step],
                    alters: vec![None],
                    auxiliary: false,
                    duration: 4,
                })
                .collect(),
        }
    }
    fn arc(page: &mut GrayPage, x0: usize, x1: usize, y0: f32, y1: f32, bow: f32) {
        for x in x0..=x1 {
            let f = (x - x0) as f32 / (x1 - x0) as f32;
            let y = ((1. - f) * y0 + f * y1 + bow * 4. * f * (1. - f)).round() as usize;
            for dy in 0..2 {
                page.pixels[(y + dy) * page.width + x] = 36;
            }
        }
    }
    #[test]
    fn keeps_a_straight_beam_between_repeated_heads_separate_from_a_tie() {
        let mut page = GrayPage {
            pixels: vec![255; 260 * 180],
            width: 260,
            height: 180,
        };
        let row = row(80., &[(88., 7), (123., 7)]);
        for y in (80..=120).step_by(10) {
            for x in 10..230 {
                page.pixels[y * 260 + x] = 100;
            }
        }
        for y in 57..=61 {
            for x in 45..164 {
                page.pixels[y * 260 + x] = 20;
            }
        }
        for x in [94, 129] {
            for y in 60..86 {
                page.pixels[y * 260 + x] = 40;
            }
        }
        let rows = [row];
        assert!(read(&page, &rows).is_empty());
        arc(&mut page, 93, 118, 91., 91., 3.5);
        let result = read(&page, &rows);
        assert_eq!(result.len(), 1, "{result:?}");
        assert_eq!(result[0].kind, Kind::Tie);
        assert_eq!(result[0].side, Side::Below);
    }

    #[test]
    fn ties_the_printed_members_of_a_chord_across_a_barline() {
        let mut page = GrayPage {
            pixels: vec![255; 260 * 190],
            width: 260,
            height: 190,
        };
        let mut line = row(80., &[(80., 4), (152., 4)]);
        line.staff.bars = vec![10, 115, 230];
        for e in &mut line.events {
            e.steps = vec![-3, 4, 6, 8];
            e.alters = vec![None; 4];
        }
        for sy in (80..=120).step_by(10) {
            for x in 10..230 {
                page.pixels[sy * 260 + x] = 140;
            }
        }
        for sy in 60..145 {
            page.pixels[sy * 260 + 115] = 40;
        }
        let rows = [line];
        assert!(read(&page, &rows).is_empty());
        for &(step, dir) in &[(-3, 1.), (4, -1.), (6, -1.), (8, -1.)] {
            let head = 80. + (4. - 0.5 * step as f32) * 10.;
            arc(
                &mut page,
                89,
                143,
                head + dir * 6.,
                head + dir * 6.,
                dir * 4.,
            );
        }
        let tied = read(&page, &rows)
            .into_iter()
            .filter(|c| c.kind == Kind::Tie && c.start.step == c.end.step)
            .map(|c| c.start.step)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(tied, [-3, 4, 6, 8].into_iter().collect());
    }

    #[test]
    fn joins_two_optical_fragments_across_systems_but_ignores_an_unpaired_fragment() {
        let mut page = GrayPage {
            pixels: vec![255; 260 * 380],
            width: 260,
            height: 380,
        };
        let rows = vec![
            row(65., &[(80., 4), (168., 4)]),
            row(263., &[(78., 4), (164., 4)]),
        ];
        // Last note, then the stave's right edge. Next system, left edge to first note.
        arc(&mut page, 169, 229, 78., 77., -6.);
        assert!(read(&page, &rows).is_empty());
        arc(&mut page, 25, 78, 276., 276., -6.);
        let result = read(&page, &rows);
        assert!(
            result.iter().any(|c| c.kind == Kind::Tie
                && c.start
                    == Anchor {
                        staff: 0,
                        event: 1,
                        step: 4
                    }
                && c.end
                    == Anchor {
                        staff: 1,
                        event: 0,
                        step: 4
                    }),
            "{result:?}"
        );
    }
}

#[cfg(test)]
#[path = "curves/cross_staff_tests.rs"]
mod cross_staff_tests;
