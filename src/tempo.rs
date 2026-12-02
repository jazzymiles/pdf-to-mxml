//! Printed quarter-note metronome markings. Require a quarter, both bars of
//! the equals sign and a complete number before emitting a tempo.
use crate::{
    marks::{Direction, DirectionKind},
    notation::RecognizedStaff,
    vision::GrayPage,
};

const WIDTH: usize = 12;
const HEIGHT: usize = 18;
const TEMPLATES: &[u8] = include_bytes!("data/tempo-digits.bin");

#[derive(Clone, Copy)]
struct Glyph {
    x: usize,
    y: usize,
    right: usize,
    bottom: usize,
    area: usize,
}
impl Glyph {
    fn w(self) -> usize {
        self.right - self.x + 1
    }
    fn h(self) -> usize {
        self.bottom - self.y + 1
    }
    fn cy(self) -> f32 {
        (self.y + self.bottom) as f32 * 0.5
    }
}

fn symbols(page: &GrayPage, left: usize, right: usize, top: usize, bottom: usize) -> Vec<Glyph> {
    let w = right.saturating_sub(left);
    let h = bottom.saturating_sub(top);
    if w < 2 || h < 2 {
        return Vec::new();
    }
    let mut ink = Vec::with_capacity(w * h);
    for y in top..bottom {
        ink.extend(
            page.pixels[y * page.width + left..y * page.width + right]
                .iter()
                .map(|&v| v < 158),
        );
    }
    let mut result = Vec::new();
    let mut stack = Vec::new();
    for index in 0..ink.len() {
        if !ink[index] {
            continue;
        }
        ink[index] = false;
        stack.push(index);
        let mut g = Glyph {
            x: right,
            y: bottom,
            right: left,
            bottom: top,
            area: 0,
        };
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            g.x = g.x.min(left + x);
            g.y = g.y.min(top + y);
            g.right = g.right.max(left + x);
            g.bottom = g.bottom.max(top + y);
            g.area += 1;
            for dy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for dx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let n = dy * w + dx;
                    if ink[n] {
                        ink[n] = false;
                        stack.push(n);
                    }
                }
            }
        }
        if g.area >= 3 {
            result.push(g);
        }
    }
    result.sort_by_key(|g| g.x);
    result
}

fn quarter(page: &GrayPage, g: Glyph, s: f32) -> bool {
    let aspect = g.w() as f32 / g.h() as f32;
    if !(0.23..0.67).contains(&aspect) || !(1.5..4.5).contains(&(g.h() as f32 / s)) {
        return false;
    }
    let part = |yfrac: f32, xrange: std::ops::Range<f32>| {
        let y = g.y + (yfrac * (g.h() - 1) as f32) as usize;
        let mut ink = 0;
        for x in g.x..=g.right {
            if xrange.contains(&((x - g.x) as f32 / g.w() as f32))
                && page.pixels[y * page.width + x] < 165
            {
                ink += 1;
            }
        }
        ink as f32 / g.w() as f32
    };
    (0.03..0.43).contains(&part(0.35, 0.65..1.01))
        && part(0.35, 0.0..0.60) < 0.06
        && part(0.82, 0.0..1.01) > 0.48
}

fn digit(page: &GrayPage, g: Glyph) -> Option<u16> {
    let mut patch = [0f32; WIDTH * HEIGHT];
    for (i, p) in patch.iter_mut().enumerate() {
        let x = g.x + (i % WIDTH * 2 + 1) * g.w() / (2 * WIDTH);
        let y = g.y + (i / WIDTH * 2 + 1) * g.h() / (2 * HEIGHT);
        *p = 1. - page.pixels[y.min(g.bottom) * page.width + x.min(g.right)] as f32 / 255.;
    }
    let mut scores = [0f32; 10];
    for (n, mask) in TEMPLATES
        .as_chunks::<{ WIDTH * HEIGHT }>()
        .0
        .iter()
        .enumerate()
    {
        let mut dot = 0.;
        let mut energy = 0.;
        for (&a, &b) in patch.iter().zip(mask) {
            let b = b as f32 / 255.;
            dot += a * b;
            energy += a * a + b * b;
        }
        scores[n % 10] = scores[n % 10].max(2. * dot / energy.max(1.));
    }
    let mut ranking = (0..10).collect::<Vec<_>>();
    ranking.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    (scores[ranking[0]] > 0.70 && scores[ranking[0]] - scores[ranking[1]] > 0.016)
        .then_some(ranking[0] as u16)
}

fn marking(page: &GrayPage, glyphs: &[Glyph], s: f32) -> Option<(usize, u16)> {
    for (index, note) in glyphs.iter().copied().enumerate() {
        if !quarter(page, note, s) {
            continue;
        }
        let dash = |g: &Glyph| {
            g.x > note.right
                && ((g.x - note.right) as f32) < 1.6 * s
                && g.h() as f32 <= 0.4 * s
                && g.w() as f32 > 0.52 * s
                && (g.w() as f32) < 2.1 * s
                && g.w() > 2 * g.h()
                && g.cy() >= note.y as f32
                && g.cy() <= note.bottom as f32
        };
        let bars: Vec<_> = glyphs[index + 1..].iter().filter(|g| dash(g)).collect();
        if bars.len() != 2 {
            continue;
        }
        let (a, b) = (bars[0], bars[1]);
        if a.x.abs_diff(b.x) as f32 > 0.23 * s
            || a.w().abs_diff(b.w()) as f32 > 0.28 * s
            || !(0.18..0.88).contains(&((a.cy() - b.cy()).abs() / s))
        {
            continue;
        }
        let cy = (a.cy() + b.cy()) * 0.5;
        let mut last = a.right.max(b.right);
        let mut number = 0;
        let mut len = 0;
        for g in glyphs
            .iter()
            .copied()
            .filter(|g| g.x > a.right.max(b.right))
        {
            let ht = g.h() as f32;
            if (g.cy() - cy).abs() > 0.70 * s || ht < 0.7 * s {
                continue;
            }
            if g.x.saturating_sub(last) as f32 > if len == 0 { 1.6 * s } else { 0.62 * s } {
                break;
            }
            if ht > 3.1 * s || g.w() as f32 / ht > 1.17 || len >= 3 {
                len = 0;
                break;
            }
            let Some(d) = digit(page, g) else {
                len = 0;
                break;
            };
            number = number * 10 + d;
            last = g.right;
            len += 1;
        }
        if len >= 2 && (10..=400).contains(&number) {
            return Some((note.x, number));
        }
    }
    None
}

pub fn read(page: &GrayPage, rows: &[RecognizedStaff]) -> Vec<Direction> {
    let mut marks = Vec::new();
    let mut floor = 0;
    for (i, row) in rows.iter().enumerate() {
        let st = &row.staff;
        let s = st.spacing;
        if i == 0 || !rows[i - 1].staff.joins_next {
            let top = ((st.top - 9. * s).max(0.) as usize).max(floor);
            let bottom = ((st.top - 0.18 * s).max(0.) as usize).min(page.height);
            let left = st.left.saturating_sub((1.6 * s) as usize);
            let right = (st.left + ((st.right - st.left) as f32 * 0.60) as usize).min(page.width);
            let glyphs = symbols(page, left, right, top, bottom);
            if let Some((x, n)) = marking(page, &glyphs, s) {
                marks.push(Direction {
                    staff: i,
                    x: x as f32,
                    above: true,
                    kind: DirectionKind::Tempo(n),
                });
            }
        }
        floor = (st.top + 4.4 * s) as usize;
    }
    marks
}
