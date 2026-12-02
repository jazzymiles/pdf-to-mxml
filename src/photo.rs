// Estimate paper luminance at cell centres using a high percentile, so that
// ink (including thin staff lines and dots) does not darken the estimate.
const CELL: usize = 64;

fn axis_weights(length: usize, cells: usize) -> Vec<(usize, usize, f32)> {
    let centre = |cell: usize| (cell * CELL + ((cell + 1) * CELL).min(length) - 1) as f32 * 0.5;
    let mut left = 0;
    (0..length)
        .map(|pos| {
            let pos = pos as f32;
            while left + 2 < cells && centre(left + 1) < pos {
                left += 1;
            }
            let right = (left + 1).min(cells - 1);
            let weight = if right == left {
                0.0
            } else {
                // Continue the local lighting gradient to the outer half cells.
                ((pos - centre(left)) / (centre(right) - centre(left))).clamp(-0.5, 1.5)
            };
            (left, right, weight)
        })
        .collect()
}

pub(crate) fn flatten_illumination(pixels: &mut [u8], width: usize, height: usize) {
    let cols = width.div_ceil(CELL);
    let rows = height.div_ceil(CELL);
    let mut white = vec![0.0; rows * cols];
    for row in 0..rows {
        let y0 = row * CELL;
        let y1 = (y0 + CELL).min(height);
        for col in 0..cols {
            let x0 = col * CELL;
            let x1 = (x0 + CELL).min(width);
            let mut histogram = [0usize; 256];
            for y in y0..y1 {
                for &value in &pixels[y * width + x0..y * width + x1] {
                    histogram[value as usize] += 1;
                }
            }
            let rank = (((y1 - y0) * (x1 - x0)) * 85).div_ceil(100);
            let mut count = 0;
            let level = histogram
                .iter()
                .position(|&n| {
                    count += n;
                    count >= rank
                })
                .unwrap_or(255);
            white[row * cols + col] = level.max(32) as f32;
        }
    }
    // On evenly lit white scores the measured image already contains the
    // original antialiasing of small accidentals and hollow noteheads.
    let mut paper = white.clone();
    paper.sort_unstable_by(f32::total_cmp);
    let low = paper[paper.len() / 20];
    let high = paper[(paper.len() - 1) * 19 / 20];
    if low >= 238.0 && high - low < 14.0 {
        return;
    }
    let xs = axis_weights(width, cols);
    let ys = axis_weights(height, rows);
    let mut band = vec![0.0; cols];
    for (row, &(top, bottom, mix_y)) in pixels.chunks_exact_mut(width).zip(&ys) {
        for (c, sample) in band.iter_mut().enumerate() {
            let a = white[top * cols + c];
            *sample = a + mix_y * (white[bottom * cols + c] - a);
        }
        for (ink, &(left, right, mix_x)) in row.iter_mut().zip(&xs) {
            let background = (band[left] + mix_x * (band[right] - band[left])).clamp(32.0, 255.0);
            // Mild contrast stretch after normalisation. Keep grey antialiased edges.
            *ink = ((f32::from(*ink) / background - 0.08) * (255.0 / 0.89))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_antialiasing_on_even_white_paper() {
        let mut pixels = vec![253; 150 * 150];
        for x in 7..143 {
            pixels[44 * 150 + x] = 126;
            pixels[45 * 150 + x] = 29;
        }
        let original = pixels.clone();
        flatten_illumination(&mut pixels, 150, 150);
        assert_eq!(pixels, original);
    }

    #[test]
    fn removes_a_shadow_without_erasing_fine_notation() {
        let (w, h) = (357, 151);
        let mut pixels = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                let paper = 135 + 105 * x / w;
                let is_ink =
                    [46, 54, 62, 70, 78].contains(&y) || (x == 99 && (20..63).contains(&y));
                pixels[y * w + x] = if is_ink {
                    (paper / 4) as u8
                } else {
                    paper as u8
                };
            }
        }
        flatten_illumination(&mut pixels, w, h);
        for x in 0..w {
            assert!(pixels[32 * w + x] >= 238 || x == 99);
            assert!(pixels[46 * w + x] < 66);
        }
        assert!(pixels[32 * w + 99] < 66);
    }

    #[test]
    fn supports_partial_cells_including_a_single_pixel() {
        let mut pixels = vec![128];
        flatten_illumination(&mut pixels, 1, 1);
        assert_eq!(pixels, [255]);
    }
}
