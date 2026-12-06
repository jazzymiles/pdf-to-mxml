#!/usr/bin/env python3
"""
Automatic 2D Curved/Folded Sheet-Music Photo Rectifier & Illumination Normalizer.

Runs on camera photographs and unevenly-lit scans BEFORE optical mark detection
and OMR inference:
  1. Masks out dark desk/table borders touching the image frame and crops cleanly
     to the physical paper sheet.
  2. Resizes high-megapixel camera photos (12MP-48MP) to optimal OMR width (~2200px).
  3. Flattens uneven lighting and sharp paper-fold shadow ridges via morphological
     closing background division while preserving anti-aliased notation edges.
  4. Traces all 5-line staves via SegNet + sub-pixel 5-line comb refinement across
     64 horizontal slices and flattens 3D curved / tent-folded staves to sub-pixel
     horizontal geometry via monotonic 2D cv2.remap.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ORT_DISABLE_ALL_TELEMETRY", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import homr.simple_logging as sl  # noqa: E402
from homr.main import ProcessingConfig, detect_staffs_in_image, repair_systems  # noqa: E402

sl.eprint = lambda *a, **k: None


def _write_pgm(path: Path, gray: np.ndarray) -> None:
    h, w = gray.shape[:2]
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(gray, dtype=np.uint8).tobytes())


def rectify_pgm_inplace(pgm_path: Path) -> bool:
    gray_in = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if gray_in is None or gray_in.size == 0:
        return False

    h0, w0 = gray_in.shape
    if w0 < 400 or h0 < 400:
        return False

    # 1. Downscale oversized 12MP-48MP camera photos to ~2200px width (optimal for SegNet & TrOMR)
    g = gray_in
    max_dim_w = 2200 if w0 <= h0 else 2900
    if w0 > max_dim_w * 1.12:
        scale = max_dim_w / float(w0)
        g = cv2.resize(
            g,
            (int(round(w0 * scale)), int(round(h0 * scale))),
            interpolation=cv2.INTER_AREA,
        )

    th, tw = g.shape

    # 2. Mask dark surrounding table/piano/scanner borders touching the image frame
    dark_bg = (g < 105).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dark_bg, connectivity=8)
    border_mask = np.zeros_like(dark_bg, dtype=bool)
    for cid in range(1, n_cc):
        x, y, cw, ch, area = stats[cid]
        if area > (tw * th * 0.004) and (
            x <= 2 or y <= 2 or x + cw >= tw - 3 or y + ch >= th - 3
        ):
            border_mask |= labels == cid

    g_clean = g.copy()
    if np.any(border_mask):
        border_mask = (
            cv2.dilate(border_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        )
        g_clean[border_mask] = 255
        paper_mask = (~border_mask) & (g > 115)
        ys_p, xs_p = np.where(paper_mask)
        if ys_p.size > (tw * th * 0.15):
            px0 = max(0, int(np.percentile(xs_p, 0.2)) - 16)
            px1 = min(tw, int(np.percentile(xs_p, 99.8)) + 16)
            py0 = max(0, int(np.percentile(ys_p, 0.2)) - 16)
            py1 = min(th, int(np.percentile(ys_p, 99.8)) + 16)
            if (px1 - px0) >= int(tw * 0.45) and (py1 - py0) >= int(th * 0.45):
                g_clean = g_clean[py0:py1, px0:px1]
                border_mask = border_mask[py0:py1, px0:px1]

    # 3. Flatten uneven lighting and paper-fold crease shadows onto clean white paper
    p20, p95 = np.percentile(g_clean, [20, 95])
    if p20 < 242 or (p95 - p20) > 14:
        k_sz = max(35, (min(g_clean.shape) // 38) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        bg_env = cv2.morphologyEx(g_clean, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        blur_sz = max(25, (k_sz // 3 * 2) | 1)
        bg_env = cv2.GaussianBlur(bg_env, (blur_sz, blur_sz), 0)
        norm = np.clip((g_clean.astype(np.float32) / np.maximum(bg_env, 45.0)) * 255.0, 0, 255)
        norm = np.clip((norm - 16.0) * (255.0 / (238.0 - 16.0)), 0, 255).astype(np.uint8)
        if np.any(border_mask):
            norm[border_mask] = 255
    else:
        norm = g_clean

    # Save intermediate cleaned image so SegNet can trace curved 5-line staves
    tmp_png = pgm_path.with_suffix(".pre.png")
    cv2.imwrite(str(tmp_png), norm)
    try:
        cfg = ProcessingConfig(
            enable_debug=False,
            enable_cache=False,
            write_staff_positions=False,
            read_staff_positions=False,
            selected_staff=-1,
            transformer_use_gpu=False,
            segnet_use_gpu=True,
            coreml_encoder=False,
            title_detection=False,
        )
        ms, _, dbg, _, _, to_in = detect_staffs_in_image(str(tmp_png), cfg)
        ms = repair_systems(dbg, ms)
    except Exception:
        tmp_png.unlink(missing_ok=True)
        # Non-sheet-music image (e.g. guitar chord/ASCII tab photo): do not overwrite if no staves!
        return False
    finally:
        tmp_png.unlink(missing_ok=True)

    staves_5 = []
    for row in ms:
        for st in row.staffs:
            st_in = st.transform_coordinates(to_in)
            if st_in.is_grandstaff:
                sp_pair = st_in.split()
                if sp_pair is not None:
                    staves_5.extend([sp_pair[0], sp_pair[1]])
                    continue
            staves_5.append(st_in)

    if not staves_5:
        _write_pgm(pgm_path, norm)
        return True

    staves_5.sort(key=lambda s: float(np.median([p.y[2] for p in s.grid])))
    hp, wp = norm.shape
    n_cols = 64
    grid_xs = np.linspace(0, wp - 1, n_cols, dtype=np.float32)

    raw_traces: list[tuple[np.ndarray, np.ndarray]] = []
    all_med_sp: list[float] = []
    max_bend_px = 0.0

    for st in staves_5:
        gx = np.array([p.x for p in st.grid], dtype=np.float32)
        gy0 = np.array([p.y[0] for p in st.grid], dtype=np.float32)
        gy4 = np.array([p.y[4] for p in st.grid], dtype=np.float32)
        if len(gx) < 3:
            continue
        order = np.argsort(gx)
        gx, gy0, gy4 = gx[order], gy0[order], gy4[order]
        y0_trace = np.interp(grid_xs, gx, gy0)
        y4_trace = np.interp(grid_xs, gx, gy4)

        for ci, cx in enumerate(grid_xs):
            if gx[0] + 2 <= cx <= gx[-1] - 2:
                x0i = max(0, int(round(cx)) - 16)
                x1i = min(wp, int(round(cx)) + 16)
                sp_e = max(4.0, float(y4_trace[ci] - y0_trace[ci]) / 4.0)
                ylo = max(2, int(round(y0_trace[ci] - 1.15 * sp_e)))
                yhi = min(hp - 2, int(round(y4_trace[ci] + 1.15 * sp_e)))
                if yhi > ylo + 10 and x1i > x0i + 4:
                    patch = norm[ylo:yhi, x0i:x1i].astype(np.float32)
                    vbg = cv2.blur(patch, (1, max(5, int(round(sp_e)) | 1)))
                    sig = np.mean(np.clip(vbg - patch, 0, 255), axis=1)
                    best_v, best_y0, best_y4 = -1.0, float(y0_trace[ci]), float(y4_trace[ci])
                    for dy in np.linspace(-0.75 * sp_e, 0.75 * sp_e, 21):
                        for sc in np.linspace(0.91, 1.09, 9):
                            spc = sp_e * sc
                            yc = float(y0_trace[ci]) + float(dy)
                            acc = 0.0
                            ok = True
                            for k in range(5):
                                yk = yc + k * spc - ylo
                                yi = int(yk)
                                if yi < 0 or yi >= len(sig) - 1:
                                    ok = False
                                    break
                                f = yk - yi
                                acc += (1.0 - f) * float(sig[yi]) + f * float(sig[yi + 1])
                            if ok and acc > best_v:
                                best_v, best_y0, best_y4 = acc, yc, yc + 4.0 * spc
                    y0_trace[ci], y4_trace[ci] = best_y0, best_y4

        # 3-point interior median keeps sharp fold kinks while rejecting single-column chord noise
        for arr in (y0_trace, y4_trace):
            orig = arr.copy()
            for ci in range(1, n_cols - 1):
                arr[ci] = np.median(orig[ci - 1 : ci + 2])

        active = (grid_xs >= gx[0]) & (grid_xs <= gx[-1])
        if np.any(active):
            max_bend_px = max(max_bend_px, float(np.ptp(y0_trace[active])))
        raw_traces.append((y0_trace, y4_trace))
        all_med_sp.append(float(np.median((y4_trace - y0_trace) / 4.0)))

    # 4. Apply full-page 2D vertical & spacing rectification if staves have >= 2.5px bend/tilt
    if raw_traces and max_bend_px >= 2.5:
        canon_sp = float(np.median(all_med_sp))
        ctrl_anchors: list[tuple[float, np.ndarray]] = []
        for y0_tr, y4_tr in raw_traces:
            yc_med = float(np.median(0.5 * (y0_tr + y4_tr)))
            Yt = yc_med - 2.0 * canon_sp
            Yb = yc_med + 2.0 * canon_sp
            ctrl_anchors.append((Yt, y0_tr))
            ctrl_anchors.append((Yb, y4_tr))

        top_dy = ctrl_anchors[0][1] - ctrl_anchors[0][0]
        bot_dy = ctrl_anchors[-1][1] - ctrl_anchors[-1][0]
        ctrl_anchors.insert(0, (0.0, np.clip(0.0 + top_dy, 0, hp - 1)))
        ctrl_anchors.append((float(hp - 1), np.clip(float(hp - 1) + bot_dy, 0, hp - 1)))

        Y_targets = np.array([a[0] for a in ctrl_anchors], dtype=np.float32)
        Y_srcs_grid = np.stack([a[1] for a in ctrl_anchors], axis=0).astype(np.float32)

        y_all = np.arange(hp, dtype=np.float32)
        map_y_grid = np.empty((hp, n_cols), dtype=np.float32)
        for ci in range(n_cols):
            col_s = np.maximum.accumulate(Y_srcs_grid[:, ci])
            map_y_grid[:, ci] = np.interp(y_all, Y_targets, col_s)

        map_y_full = cv2.resize(map_y_grid, (wp, hp), interpolation=cv2.INTER_LINEAR)
        map_x_full = np.broadcast_to(
            np.arange(wp, dtype=np.float32)[None, :], (hp, wp)
        ).astype(np.float32)
        out_gray = cv2.remap(
            norm,
            map_x_full,
            map_y_full,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    else:
        out_gray = norm

    _write_pgm(pgm_path, out_gray)
    return True


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    rectify_pgm_inplace(Path(sys.argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
