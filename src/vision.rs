use std::path::Path;

#[derive(Debug)]
pub struct GrayPage {
    pub pixels: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Debug)]
pub struct Staff {
    pub left: usize,
    pub right: usize,
    pub top: f32,
    pub spacing: f32,
    pub bars: Vec<usize>,
    pub joins_next: bool,
}

#[cfg(target_os = "macos")]
fn doc_is_raster_image(input: &Path) -> bool {
    !input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
}

#[cfg(target_os = "macos")]
fn try_pillow_image_fallback(input: &Path) -> Option<GrayPage> {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if ext.is_empty() || ext == "pdf" {
        return None;
    }
    let (py, _) = crate::locate_omr_runtime().ok()?;
    let tmp = tempfile::tempdir().ok()?;
    let out_pgm = tmp.path().join("decoded.pgm");
    let script = r#"
import sys
from PIL import Image, ImageOps
im = ImageOps.exif_transpose(Image.open(sys.argv[1]))
if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, rgba)
g = im.convert("L")
w, h = g.size
scale = min(2.25, max(1.0, 1850.0 / max(w, 1)))
scale = min(scale, 8000.0 / max(w, 1), 8000.0 / max(h, 1), (24000000.0 / max(w * h, 1)) ** 0.5)
nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
if (nw, nh) != (w, h):
    g = g.resize((nw, nh), Image.Resampling.LANCZOS)
raw = bytearray(g.tobytes())
step = max(1, len(raw) // 4096)
samp = raw[::step]
if samp and sum(1 for v in samp if v < 70) > len(samp) * 0.68 and sum(1 for v in samp if v > 165) * 200 >= len(samp):
    for i in range(len(raw)):
        raw[i] = 255 - raw[i]
with open(sys.argv[2], "wb") as f:
    f.write(f"P5\n{nw} {nh}\n255\n".encode("ascii"))
    f.write(raw)
"#;
    let status = std::process::Command::new(py)
        .arg("-c")
        .arg(script)
        .arg(input)
        .arg(&out_pgm)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .ok()?;
    if !status.status.success() {
        return None;
    }
    let bytes = std::fs::read(&out_pgm).ok()?;
    if !bytes.starts_with(b"P5\n") {
        return None;
    }
    let header_end = bytes[3..]
        .iter()
        .enumerate()
        .filter(|(_, &b)| b == b'\n')
        .nth(1)
        .map(|(i, _)| 3 + i + 1)?;
    let header = std::str::from_utf8(&bytes[3..header_end]).ok()?;
    let mut parts = header.split_whitespace();
    let width: usize = parts.next()?.parse().ok()?;
    let height: usize = parts.next()?.parse().ok()?;
    let pixels = bytes[header_end..].to_vec();
    if pixels.len() != width * height {
        return None;
    }
    Some(GrayPage {
        pixels,
        width,
        height,
    })
}

#[cfg(target_os = "macos")]
fn mask_dark_outer_table_surround(pixels: &mut [u8], width: usize, height: usize) {
    let total = width * height;
    if width < 128 || height < 128 || pixels.len() != total {
        return;
    }
    // Flood-fill dark pixels (< 105) connected to the outer 2px image border so a dark
    // desk/piano background around a photographed sheet never skews deskew or illumination!
    let mut visited = vec![false; total];
    let mut stack = Vec::new();
    let push_if_dark = |idx: usize, vis: &mut [bool], stk: &mut Vec<usize>| {
        if !vis[idx] && pixels[idx] < 105 {
            vis[idx] = true;
            stk.push(idx);
        }
    };
    for x in 0..width {
        push_if_dark(x, &mut visited, &mut stack);
        push_if_dark((height - 1) * width + x, &mut visited, &mut stack);
    }
    for y in 0..height {
        push_if_dark(y * width, &mut visited, &mut stack);
        push_if_dark(y * width + (width - 1), &mut visited, &mut stack);
    }
    let mut component = Vec::new();
    while let Some(idx) = stack.pop() {
        component.push(idx);
        let x = idx % width;
        let y = idx / width;
        if x > 0 {
            push_if_dark(idx - 1, &mut visited, &mut stack);
        }
        if x + 1 < width {
            push_if_dark(idx + 1, &mut visited, &mut stack);
        }
        if y > 0 {
            push_if_dark(idx - width, &mut visited, &mut stack);
        }
        if y + 1 < height {
            push_if_dark(idx + width, &mut visited, &mut stack);
        }
    }
    if component.len() * 200 >= total {
        for idx in component {
            pixels[idx] = 255;
        }
    }
}

#[cfg(target_os = "macos")]
pub fn for_pages(
    input: &Path,
    enhance: bool,
    mut action: impl FnMut(usize, usize, GrayPage) -> Result<(), String>,
) -> Result<(), String> {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::{ptr, slice};
    extern "C" {
        fn mxml_open_document(
            path: *const c_char,
            doc: *mut *mut c_void,
            pages: *mut usize,
        ) -> c_int;
        fn mxml_close_document(doc: *mut c_void);
        fn mxml_gray_page(
            doc: *mut c_void,
            page: usize,
            ctx: *mut *mut c_void,
            width: *mut usize,
            height: *mut usize,
        ) -> *const u8;
        fn CGContextRelease(bitmap: *mut c_void);
    }
    struct Doc(*mut c_void);
    impl Drop for Doc {
        fn drop(&mut self) {
            unsafe { mxml_close_document(self.0) }
        }
    }
    let path =
        CString::new(input.as_os_str().as_bytes()).map_err(|_| crate::messages::invalid_path())?;
    let (mut raw, mut count) = (ptr::null_mut(), 0);
    match unsafe { mxml_open_document(path.as_ptr(), &mut raw, &mut count) } {
        0 => (),
        2 => return Err(crate::messages::encrypted().into()),
        3 => return Err(crate::messages::pdf_empty().into()),
        _ => {
            if let Some(mut page) = try_pillow_image_fallback(input) {
                let is_high_mp_camera_image = page.width > 2800 || page.height > 3700;
                mask_dark_outer_table_surround(&mut page.pixels, page.width, page.height);
                if !is_high_mp_camera_image {
                    if enhance {
                        crate::photo::flatten_illumination(
                            &mut page.pixels,
                            page.width,
                            page.height,
                        );
                    }
                    deskew(&mut page);
                    if enhance {
                        rectify_perspective(&mut page);
                    }
                }
                return action(1, 1, page);
            }
            return Err(crate::messages::no_pdf().into());
        }
    }
    let doc = Doc(raw);
    for n in 1..=count {
        let (mut ctx, mut width, mut height) = (ptr::null_mut(), 0, 0);
        let buffer = unsafe { mxml_gray_page(doc.0, n, &mut ctx, &mut width, &mut height) };
        if buffer.is_null() {
            if !ctx.is_null() {
                unsafe { CGContextRelease(ctx) };
            }
            return Err(crate::messages::unreadable_page(n));
        }
        // Quartz allocates one tightly packed DeviceGray bitmap, bounded by 24 MP.
        let mut pixels = unsafe { slice::from_raw_parts(buffer, width * height) }.to_vec();
        unsafe { CGContextRelease(ctx) };
        let is_high_mp_camera_image =
            doc_is_raster_image(input) && (width > 2800 || height > 3700);
        if doc_is_raster_image(input) {
            mask_dark_outer_table_surround(&mut pixels, width, height);
        }
        if enhance && !is_high_mp_camera_image {
            crate::photo::flatten_illumination(&mut pixels, width, height);
        }
        let mut page = GrayPage {
            pixels,
            width,
            height,
        };
        if !is_high_mp_camera_image {
            deskew(&mut page);
            if enhance {
                rectify_perspective(&mut page);
            }
        }
        action(n, count, page)?;
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn for_pages(
    _: &Path,
    _: bool,
    _: impl FnMut(usize, usize, GrayPage) -> Result<(), String>,
) -> Result<(), String> {
    Err(crate::messages::mac_only().into())
}

// Long horizontal strokes concentrate dark pixels into fewer rows. Score a
// range of shears on sampled columns, then refine only the strongest angle.
fn deskew(page: &mut GrayPage) {
    let (w, h) = (page.width, page.height);
    if w < 32 || h < 32 {
        return;
    }
    let stride = (w / 180).max(1);
    let columns: Vec<_> = (0..w)
        .step_by(stride)
        .map(|x| {
            let ys: Vec<_> = (0..h).filter(|y| page.pixels[y * w + x] < 145).collect();
            (x as f32 - w as f32 / 2.0, ys)
        })
        .collect();
    let pad = (w as f32 * 0.04_f32).ceil() as usize + 2;
    let mut profile = vec![0u32; h + 2 * pad];
    let mut score = |angle: f32| -> f64 {
        profile.fill(0);
        let slope = angle.to_radians().tan();
        for (x, ys) in &columns {
            let shift = (pad as isize - (x * slope).round() as isize) as usize;
            for y in ys {
                profile[y + shift] += 1;
            }
        }
        profile.iter().map(|&v| (v as f64).powi(2)).sum()
    };
    let baseline = score(0.0);
    let mut best = (0.0, baseline);
    for i in -16..=16 {
        let a = i as f32 * 0.25;
        let s = score(a);
        if s > best.1 {
            best = (a, s);
        }
    }
    let coarse = best.0;
    for i in -9..=9 {
        let a = coarse + i as f32 * 0.025;
        let s = score(a);
        if s > best.1 {
            best = (a, s);
        }
    }
    if best.0.abs() < 0.04 || best.1 < baseline * 1.035 {
        return;
    }
    let (sin, cos) = best.0.to_radians().sin_cos();
    let out_w = (w as f32 * cos + h as f32 * sin.abs()).ceil() as usize;
    let out_h = (h as f32 * cos + w as f32 * sin.abs()).ceil() as usize;
    remap(page, out_w, out_h, |x, y| {
        let dx = x - (out_w - 1) as f32 * 0.5;
        let dy = y - (out_h - 1) as f32 * 0.5;
        (
            (w - 1) as f32 * 0.5 + cos * dx - sin * dy,
            (h - 1) as f32 * 0.5 + sin * dx + cos * dy,
        )
    });
}

// Inverse map into the source. Bilinear interpolation preserves staff strokes
// without gaps, and an expanded deskew canvas retains the page margins.
fn remap(page: &mut GrayPage, out_w: usize, out_h: usize, source: impl Fn(f32, f32) -> (f32, f32)) {
    let (w, h) = (page.width, page.height);
    let mut adjusted = vec![255; out_w * out_h];
    for (row, line) in adjusted.chunks_exact_mut(out_w).enumerate() {
        for (col, value) in line.iter_mut().enumerate() {
            let (x, y) = source(col as f32, row as f32);
            if x < 0.0 || y < 0.0 || x >= (w - 1) as f32 || y >= (h - 1) as f32 {
                continue;
            }
            let i = y as usize * w + x as usize;
            let (fx, fy) = (x.fract(), y.fract());
            let a = (1.0 - fx) * page.pixels[i] as f32 + fx * page.pixels[i + 1] as f32;
            let b = (1.0 - fx) * page.pixels[i + w] as f32 + fx * page.pixels[i + w + 1] as f32;
            *value = ((1.0 - fy) * a + fy * b).round() as u8;
        }
    }
    page.width = out_w;
    page.height = out_h;
    page.pixels = adjusted;
}

// Straight staff lines projected onto a flat photograph converge. Compare
// matching staves at three x positions; the line slope varies linearly with
// its y intercept. Restrict fits to matching five-line patterns in all strips.
fn rectify_perspective(page: &mut GrayPage) {
    let (w, h) = (page.width, page.height);
    if w < 400 || h < 150 {
        return;
    }
    let strip_width = (w / 14).max(64);
    let strip = |cx: usize| {
        let left = cx - strip_width / 2;
        let pixels = page
            .pixels
            .chunks_exact(w)
            .flat_map(|r| r[left..left + strip_width].iter().copied())
            .collect();
        find_staves(
            &GrayPage {
                pixels,
                width: strip_width,
                height: h,
            },
            1.6,
        )
    };
    let (lx, rx) = (w / 5, w - w / 5);
    let left = strip(lx);
    let centre = strip(w / 2);
    let right = strip(rx);
    let mut pairs = Vec::new();
    for middle in &centre {
        let matches = |list: &[Staff]| {
            list.iter()
                .min_by(|a, b| {
                    (a.top - middle.top)
                        .abs()
                        .total_cmp(&(b.top - middle.top).abs())
                })
                .cloned()
        };
        let (Some(a), Some(b)) = (matches(&left), matches(&right)) else {
            continue;
        };
        let off = (w as f32 * 0.035).min(middle.spacing * 2.0);
        if (a.top - middle.top).abs() > off
            || (b.top - middle.top).abs() > off
            || ((a.spacing + b.spacing) * 0.5 - middle.spacing).abs() > 1.4
        {
            continue;
        }
        for k in [0.0, 4.0] {
            let (l, c, r) = (
                a.top + a.spacing * k,
                middle.top + middle.spacing * k,
                b.top + b.spacing * k,
            );
            if ((l + r) * 0.5 - c).abs() < 2.4 {
                pairs.push((c, (r - l) / (rx - lx) as f32));
            }
        }
    }
    if pairs.len() >= 4 {
        let mean_y = pairs.iter().map(|p| p.0).sum::<f32>() / pairs.len() as f32;
        let mean_m = pairs.iter().map(|p| p.1).sum::<f32>() / pairs.len() as f32;
        let variance = pairs.iter().map(|p| (p.0 - mean_y).powi(2)).sum::<f32>();
        let extent = pairs.last().unwrap().0 - pairs[0].0;
        if extent > h as f32 * 0.19 && variance > 0.0 {
            let gradient = pairs
                .iter()
                .map(|p| (p.0 - mean_y) * (p.1 - mean_m))
                .sum::<f32>()
                / variance;
            let mismatch = pairs
                .iter()
                .map(|p| (p.1 - mean_m - gradient * (p.0 - mean_y)).abs() * (rx - lx) as f32)
                .fold(0.0, f32::max);
            if mismatch < 2.8
                && gradient.abs() * extent * (rx - lx) as f32 > 3.0
                && gradient.abs() * (w as f32) < 0.32
            {
                remap(page, w, h, |x, y| {
                    (
                        x,
                        y + (x - w as f32 * 0.5) * (mean_m + gradient * (y - mean_y)),
                    )
                });
            }
        }
    }

    // Convergence of side margins can also make whole bars lean. Staff lines
    // must narrow from both ends, and the change in vertical spacing must fit
    // the square of the width ratio (the local projective scale derivative).
    let axes = staffs(page);
    let (Some(first), Some(last)) = (axes.first(), axes.last()) else {
        return;
    };
    let (ya, yb) = (
        first.top + 2.0 * first.spacing,
        last.top + 2.0 * last.spacing,
    );
    let dy = yb - ya;
    if dy < (h as f32) * 0.2 {
        return;
    }
    let width_a = (first.right - first.left) as f32;
    let width_b = (last.right - last.left) as f32;
    let ratio = width_b / width_a;
    let dl = (last.left as f32 - first.left as f32) / dy;
    let dr = (last.right as f32 - first.right as f32) / dy;
    if dl * dr >= 0.0
        || dl.abs().min(dr.abs()) < 0.012
        || dl.abs().max(dr.abs()) > 0.29
        || (ratio - 1.0).abs() < 0.018
        || (ratio - 1.0).abs() > 0.24
        || (last.spacing / first.spacing - ratio * ratio).abs() > 0.036
    {
        return;
    }
    for s in &axes {
        let t = s.top + 2.0 * s.spacing - ya;
        if (s.left as f32 - first.left as f32 - dl * t).abs() > s.spacing * 0.65
            || (s.right as f32 - first.right as f32 - dr * t).abs() > s.spacing * 0.65
        {
            return;
        }
    }
    let ymid = (ya + yb) * 0.5;
    let left_ref = (first.left + last.left) as f32 * 0.5;
    let width_ref = (width_a + width_b) * 0.5;
    remap(page, w, h, |x, y| {
        let t = y - ymid;
        (x + t * (dl + (x - left_ref) * (dr - dl) / width_ref), y)
    });
}

#[derive(Clone, Copy)]
struct Segment {
    y: f32,
    left: usize,
    right: usize,
    count: usize,
}

fn long_line(row: &[u8], y: usize, threshold: u8) -> Option<Segment> {
    let mut best = Segment {
        y: y as f32,
        left: 0,
        right: 0,
        count: 0,
    };
    let (mut start, mut last, mut count) = (0, 0, 0);
    let gap = (row.len() / 240).clamp(3, 18);
    for (x, &value) in row.iter().enumerate() {
        if value > threshold {
            continue;
        }
        if count == 0 || x - last > gap {
            start = x;
            count = 0;
        }
        last = x;
        count += 1;
        if count > best.count {
            best = Segment {
                y: y as f32,
                left: start,
                right: last,
                count,
            };
        }
    }
    (best.count >= (row.len() / 10).max(35) && best.count * 2 > best.right - best.left)
        .then_some(best)
}

fn line_centres(page: &GrayPage, threshold: u8) -> Vec<Segment> {
    let mut peaks = Vec::new();
    let mut band: Option<(Segment, f32, usize, usize)> = None;
    for (y, row) in page.pixels.chunks_exact(page.width).enumerate() {
        if let Some(line) = long_line(row, y, threshold) {
            match &mut band {
                Some((peak, moment, weight, last)) if y - *last <= 2 => {
                    if line.count > peak.count {
                        *peak = line;
                    }
                    *moment += y as f32 * line.count as f32;
                    *weight += line.count;
                    *last = y;
                }
                _ => {
                    if let Some((mut peak, moment, weight, _)) = band.take() {
                        peak.y = moment / weight as f32;
                        peaks.push(peak);
                    }
                    band = Some((line, y as f32 * line.count as f32, line.count, y));
                }
            }
        }
    }
    if let Some((mut peak, moment, weight, _)) = band {
        peak.y = moment / weight as f32;
        peaks.push(peak);
    }
    peaks
}

pub fn staffs(page: &GrayPage) -> Vec<Staff> {
    find_staves(page, 7.0)
}

fn find_staves(page: &GrayPage, minimum_spaces: f32) -> Vec<Staff> {
    let mut candidates = Vec::new();
    for threshold in [205, 238] {
        let peaks = line_centres(page, threshold);
        for (i, &first) in peaks.iter().enumerate() {
            for (j, &last) in peaks.iter().enumerate().skip(i + 4) {
                let step = (last.y - first.y) / 4.0;
                if step < 4.0 {
                    continue;
                }
                if step > 100.0 {
                    break;
                }
                let tolerance = (step * 0.38).max(1.7);
                let mut five = vec![first];
                for n in 1..4 {
                    let target = first.y + step * n as f32;
                    let nearby = peaks[i + 1..j]
                        .iter()
                        .filter(|p| (p.y - target).abs() <= tolerance)
                        .min_by(|a, b| (a.y - target).abs().total_cmp(&(b.y - target).abs()));
                    if let Some(&next) = nearby {
                        five.push(next);
                    } else {
                        break;
                    }
                }
                if five.len() != 4 {
                    continue;
                }
                five.push(last);
                let left = five.iter().map(|p| p.left).max().unwrap();
                let right = five.iter().map(|p| p.right).min().unwrap();
                if right.saturating_sub(left)
                    < (page.width / 10).max((step * minimum_spaces) as usize)
                {
                    continue;
                }
                // Do not mistake every second long ruling for the next line.
                // Genuine beams rarely span most of the whole staff width.
                let extra = peaks[i + 1..j]
                    .iter()
                    .filter(|p| {
                        p.right.min(right).saturating_sub(p.left.max(left)) * 4 > (right - left) * 3
                            && five.iter().all(|l| (l.y - p.y).abs() > 1.0)
                    })
                    .count();
                if extra > 1 {
                    continue;
                }
                let mut lefts: Vec<_> = five.iter().map(|p| p.left).collect();
                let mut rights: Vec<_> = five.iter().map(|p| p.right).collect();
                lefts.sort_unstable();
                rights.sort_unstable();
                let spacing = (five[4].y - first.y) / 4.0;
                let error: f32 = five
                    .iter()
                    .enumerate()
                    .map(|(n, l)| (first.y + n as f32 * spacing - l.y).abs())
                    .sum();
                candidates.push((
                    (if threshold == 205 { 1.12 } else { 1.0 }) * (right - left) as f32
                        / (1.0 + error / spacing + extra as f32),
                    Staff {
                        left: lefts[2],
                        right: rights[2],
                        top: first.y,
                        spacing,
                        bars: Vec::new(),
                        joins_next: false,
                    },
                ));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut found: Vec<Staff> = Vec::new();
    for (_, mut staff) in candidates {
        if found.iter().any(|s| {
            staff.top <= s.top + 4.0 * s.spacing && s.top <= staff.top + 4.0 * staff.spacing
        }) {
            continue;
        }
        staff.bars = barlines(page, &staff);
        found.push(staff);
    }
    found.sort_by(|a, b| a.top.total_cmp(&b.top));
    for i in 0..found.len().saturating_sub(1) {
        let upper = &found[i];
        let lower = &found[i + 1];
        let upper_end = (upper.top + upper.spacing * 4.0).round() as usize;
        let lower_start = lower.top.round() as usize;
        if lower_start <= upper_end || (lower_start - upper_end) as f32 > upper.spacing * 18.0 {
            continue;
        }
        let shared = system_barlines(page, upper, lower);
        if shared.len() >= 2 && shared.last().unwrap() - shared[0] > (upper.right - upper.left) / 4
        {
            found[i].joins_next = true;
            found[i].bars = shared.clone();
            found[i + 1].bars = shared;
        }
    }
    for i in 0..found.len() {
        if found[i].joins_next || (i > 0 && found[i - 1].joins_next) {
            continue;
        }
        let staff = &found[i];
        found[i].bars = staff
            .bars
            .iter()
            .copied()
            .filter(|&x| !stem_with_head(page, staff, x))
            .collect();
    }
    found
}

// Grand-staff barlines traverse the inter-staff space as well as both
// five-line staves. A projection over the full height distinguishes them
// from stems and also recovers pale/broken bars in low-resolution scans.
fn system_barlines(page: &GrayPage, upper: &Staff, lower: &Staff) -> Vec<usize> {
    let y0 = upper.top.round() as usize;
    let y1 = (lower.top + 4.0 * lower.spacing).round() as usize;
    let margin = (upper.spacing * 0.45) as usize;
    let left = upper.left.max(lower.left).saturating_sub(margin);
    let right = (upper.right.min(lower.right) + margin).min(page.width - 1);
    if y1 >= page.height || y0 >= y1 || left > right {
        return Vec::new();
    }
    let radius = (upper.spacing * 0.09).round().max(1.0) as usize;
    let mut scores = vec![[0u16; 4]; right - left + 1];
    let mut ns = [0u16; 4];
    for y in y0..=y1 {
        let q = ((y - y0) * 4 / (y1 - y0 + 1)).min(3);
        ns[q] += 1;
        let row = &page.pixels[y * page.width..(y + 1) * page.width];
        for (i, c) in scores.iter_mut().enumerate() {
            let x = i + left;
            if row[x.saturating_sub(radius)..=(x + radius).min(page.width - 1)]
                .iter()
                .any(|&v| v < 219)
            {
                c[q] += 1;
            }
        }
    }
    let mut groups = Vec::new();
    let mut start = None;
    for i in 0..=scores.len() {
        let active = i < scores.len()
            && scores[i]
                .iter()
                .zip(ns)
                .all(|(&n, total)| u32::from(n) * 100 >= u32::from(total) * 91);
        if active {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(first) = start.take() {
            if (i - first) as f32 <= upper.spacing * 2.2 {
                let x = (first + i - 1) / 2 + left;
                // Thin parallel strokes of double bars and the leading piano
                // brace occupy the same musical boundary.
                if groups
                    .last()
                    .is_some_and(|&last| ((x - last) as f32) < upper.spacing * 1.05)
                {
                    groups.pop();
                }
                groups.push(x);
            }
        }
    }
    groups
}

// A barline has no attached notehead. Ignore staff-line rows and count rows
// with a contiguous ink shoulder touching this candidate stem.
fn stem_with_head(page: &GrayPage, staff: &Staff, x: usize) -> bool {
    let span = (staff.spacing * 0.42).ceil() as usize;
    let from = (staff.top - staff.spacing).max(0.0) as usize;
    let to = ((staff.top + staff.spacing * 5.0).ceil() as usize).min(page.height - 1);
    let count = (from..=to)
        .filter(|&y| {
            if (0..5).any(|n| {
                (y as f32 - staff.top - n as f32 * staff.spacing).abs() < staff.spacing * 0.12
            }) {
                return false;
            }
            let row = &page.pixels[y * page.width..(y + 1) * page.width];
            if row[x] >= 182 {
                return false;
            }
            (x >= span && row[x - span..=x].iter().all(|&p| p < 182))
                || (x + span < page.width && row[x..=x + span].iter().all(|&p| p < 182))
        })
        .count();
    count >= (staff.spacing * 0.19).ceil() as usize
}

fn barlines(page: &GrayPage, staff: &Staff) -> Vec<usize> {
    let y0 = staff.top.round() as usize;
    let y1 = (staff.top + 4.0 * staff.spacing).round() as usize;
    if y1 >= page.height {
        return Vec::new();
    }
    let mut bars: Vec<usize> = Vec::new();
    let mut cluster: Option<(usize, usize, usize)> = None;
    let extra = (staff.spacing * 0.45).round() as usize;
    let left = staff.left.saturating_sub(extra);
    let right = (staff.right + extra).min(page.width - 1);
    for x in left..=right + 1 {
        let mut count = 0;
        if x <= right {
            let is_dark = |y| page.pixels[y * page.width + x] < 182;
            count = (y0..=y1).filter(|&y| is_dark(y)).count();
            if count * 100 >= (y1 - y0 + 1) * 87 {
                // A stem that happens to cross all five lines normally extends
                // beyond the staff or has a notehead at one end. Accept joined
                // grand-staff bars by their long extension across the system.
                let cap = (staff.spacing * 2.7) as usize;
                let up = (1..=cap.min(y0)).take_while(|&d| is_dark(y0 - d)).count();
                let down = (1..=cap.min(page.height - 1 - y1))
                    .take_while(|&d| is_dark(y1 + d))
                    .count();
                if (up > extra && up < cap) || (down > extra && down < cap) {
                    count = 0;
                }
            } else {
                count = 0;
            }
        }
        if count > 0 {
            match &mut cluster {
                Some((best, s, last)) if x - *last <= (staff.spacing * 0.45).max(2.0) as usize => {
                    if count > *s {
                        *best = x;
                        *s = count;
                    }
                    *last = x;
                }
                _ => {
                    if let Some((best, _, _)) = cluster {
                        bars.push(best);
                    }
                    cluster = Some((x, count, x));
                }
            }
        }
    }
    if let Some((best, _, _)) = cluster {
        bars.push(best);
    }
    bars
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn raster_pdf_keeps_all_four_staves_and_real_bars() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scan.pdf");
        let mut pages = Vec::new();
        for_pages(&path, true, |n, count, page| {
            assert_eq!(count, 2);
            let staves = staffs(&page);
            assert_eq!(staves.len(), 2);
            for s in &staves {
                assert!(!s.joins_next);
                assert_eq!(s.bars.len(), 2, "{s:?}");
                assert!(s.bars[1].abs_diff(s.right) < s.spacing as usize);
            }
            pages.push(n);
            Ok(())
        })
        .unwrap();
        assert_eq!(pages, [1, 2]);
    }

    #[test]
    fn pairs_faint_resampled_staves_and_counts_a_double_bar_once() {
        let (width, height) = (620, 330);
        let mut page = GrayPage {
            pixels: vec![255; width * height],
            width,
            height,
        };
        // Uneven quantisation offsets like a print that has been resized twice.
        for top in [50, 178] {
            for dy in [0, 18, 38, 64, 80] {
                for y in top + dy..top + dy + 3 {
                    page.pixels[y * width + 20..y * width + 601].fill(227);
                }
            }
        }
        for x in [20, 218, 360, 374, 598] {
            for y in 50..=260 {
                page.pixels[y * width + x..y * width + x + 3].fill(201);
            }
        }
        let rows = staffs(&page);
        assert_eq!(rows.len(), 2);
        assert!(rows[0].joins_next);
        assert_eq!(rows[0].bars.len(), 4);
        assert_eq!(rows[0].bars, rows[1].bars);
    }

    #[test]
    fn levels_a_tilted_staff_and_its_barline() {
        let (width, height) = (700, 300);
        let mut pixels = vec![255; width * height];
        let (sin, cos) = 2.4_f32.to_radians().sin_cos();
        for y in 0..height {
            for x in 0..width {
                let (dx, dy) = (x as f32 - 350.0, y as f32 - 150.0);
                let u = 350.0 + cos * dx + sin * dy;
                let v = 150.0 - sin * dx + cos * dy;
                let staff = (0..5).any(|line| (v - 110.0 - 16.0 * line as f32).abs() < 1.25);
                let bar = (u - 412.0).abs() < 1.5 && (109.0..176.0).contains(&v);
                if (staff && (40.0..660.0).contains(&u)) || bar {
                    pixels[y * width + x] = 0;
                }
            }
        }
        let mut page = GrayPage {
            pixels,
            width,
            height,
        };
        deskew(&mut page);
        let staves = staffs(&page);
        assert_eq!(staves.len(), 1);
        assert!((staves[0].spacing - 16.0).abs() < 0.5);
        assert_eq!(staves[0].bars.len(), 1);
    }
}
