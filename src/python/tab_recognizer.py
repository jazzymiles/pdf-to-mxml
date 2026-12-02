"""
Universal Optical Guitar/Bass Tablature & Chord-Sheet Recognizer -> MusicXML 4.0.

Automatically detects and transcribes all 4 real-world guitar screenshot / scan types
while returning None on standard 5-line sheet music (leaving standard scores to homr):
  1. Graphical 6-line (or 4-line) TAB with rhythm stems below (Guitar Pro, Songsterr,
     Ultimate Guitar Pro, TuxGuitar, light & dark mode, colored playhead cursors).
  2. Hybrid 5-line Standard Staff + 6-line TAB systems (published guitar books & ensembles).
  3. Monospace / ASCII dashed 6-line TAB screenshots (including wrapped mobile blocks,
     PowerTab W/H/Q/E/S rhythm headers, and multi-riff pages).
  4. Guitar Chord-Sheet / Strumming / Chord-Over-Lyrics screenshots (explicit 6-string
     voicing definitions, BPM, strumming patterns, and chord progressions over lyrics).
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

import cv2
import numpy as np

for _ln in ("RapidOCR", "rapidocr"):
    logging.getLogger(_ln).setLevel(logging.ERROR)

STANDARD_TUNING_MIDIS = [64, 59, 55, 50, 45, 40]  # String 1..6: E4, B3, G3, D3, A2, E2
DADGAD_TUNING_MIDIS = [62, 57, 55, 50, 45, 38]    # String 1..6: D4, A3, G3, D3, A2, D2
DROP_D_TUNING_MIDIS = [64, 59, 55, 50, 45, 38]    # String 1..6: E4, B3, G3, D3, A2, D2
HALF_DOWN_MIDIS = [63, 58, 54, 49, 44, 39]        # String 1..6: Eb4, Bb3, Gb3, Db3, Ab2, Eb2

MIDI_TO_STEP_ALTER = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
NOTE_NAME_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

DIVISIONS = 12  # Quarter note = 12 ticks (exact for quarters, 8ths, 16ths, 32nds, and triplets!)

DUR_SPEC = [
    (Fraction(1, 1), "whole", 0, None),
    (Fraction(3, 4), "half", 1, None),
    (Fraction(1, 2), "half", 0, None),
    (Fraction(3, 8), "quarter", 1, None),
    (Fraction(1, 4), "quarter", 0, None),
    (Fraction(3, 16), "eighth", 1, None),
    (Fraction(1, 8), "eighth", 0, None),
    (Fraction(1, 6), "quarter", 0, (3, 2)),
    (Fraction(1, 12), "eighth", 0, (3, 2)),
    (Fraction(3, 32), "16th", 1, None),
    (Fraction(1, 16), "16th", 0, None),
    (Fraction(1, 32), "32nd", 0, None),
]

# Standard playable 6-string guitar chord shapes: list of (string 1..6, fret)
BASE_CHORD_SHAPES: dict[str, list[tuple[int, int]]] = {
    "C": [(1, 0), (2, 1), (3, 0), (4, 2), (5, 3)],
    "Cm": [(1, 3), (2, 4), (3, 5), (4, 5), (5, 3)],
    "C7": [(1, 0), (2, 1), (3, 3), (4, 2), (5, 3)],
    "Cmaj7": [(1, 0), (2, 0), (3, 0), (4, 2), (5, 3)],
    "Cm7": [(1, 3), (2, 4), (3, 3), (4, 5), (5, 3)],
    "C5": [(3, 5), (4, 5), (5, 3)],
    "C#": [(1, 4), (2, 6), (3, 6), (4, 6), (5, 4)],
    "C#m": [(1, 4), (2, 5), (3, 6), (4, 6), (5, 4)],
    "C#m7": [(1, 4), (2, 5), (3, 4), (4, 6), (5, 4)],
    "C#5": [(3, 6), (4, 6), (5, 4)],
    "Db": [(1, 4), (2, 6), (3, 6), (4, 6), (5, 4)],
    "D": [(1, 2), (2, 3), (3, 2), (4, 0)],
    "Dm": [(1, 1), (2, 3), (3, 2), (4, 0)],
    "D7": [(1, 2), (2, 1), (3, 2), (4, 0)],
    "Dmaj7": [(1, 2), (2, 2), (3, 2), (4, 0)],
    "Dm7": [(1, 1), (2, 1), (3, 2), (4, 0)],
    "D5": [(3, 7), (4, 7), (5, 5)],
    "D#m": [(1, 6), (2, 7), (3, 8), (4, 8), (5, 6)],
    "D#m7": [(1, 6), (2, 7), (3, 6), (4, 8), (5, 6)],
    "Eb": [(1, 3), (2, 4), (3, 3), (4, 5), (5, 6)],
    "E": [(1, 0), (2, 0), (3, 1), (4, 2), (5, 2), (6, 0)],
    "Em": [(1, 0), (2, 0), (3, 0), (4, 2), (5, 2), (6, 0)],
    "E7": [(1, 0), (2, 0), (3, 1), (4, 0), (5, 2), (6, 0)],
    "Emaj7": [(1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (6, 0)],
    "Em7": [(1, 0), (2, 0), (3, 0), (4, 0), (5, 2), (6, 0)],
    "E5": [(4, 2), (5, 2), (6, 0)],
    "F": [(1, 1), (2, 1), (3, 2), (4, 3), (5, 3), (6, 1)],
    "Fm": [(1, 1), (2, 1), (3, 1), (4, 3), (5, 3), (6, 1)],
    "Fmaj7": [(1, 0), (2, 1), (3, 2), (4, 3)],
    "Fm7": [(1, 1), (2, 1), (3, 1), (4, 1), (5, 3), (6, 1)],
    "F5": [(4, 3), (5, 3), (6, 1)],
    "F#": [(1, 2), (2, 2), (3, 3), (4, 4), (5, 4), (6, 2)],
    "F#m": [(1, 2), (2, 2), (3, 2), (4, 4), (5, 4), (6, 2)],
    "F#m7": [(1, 2), (2, 2), (3, 2), (4, 2), (5, 4), (6, 2)],
    "F#5": [(4, 4), (5, 4), (6, 2)],
    "G": [(1, 3), (2, 0), (3, 0), (4, 0), (5, 2), (6, 3)],
    "Gm": [(1, 3), (2, 3), (3, 3), (4, 5), (5, 5), (6, 3)],
    "G7": [(1, 1), (2, 0), (3, 0), (4, 0), (5, 2), (6, 3)],
    "Gmaj7": [(1, 2), (2, 0), (3, 0), (4, 0), (5, 2), (6, 3)],
    "Gm7": [(1, 3), (2, 3), (3, 3), (4, 3), (5, 5), (6, 3)],
    "G5": [(4, 5), (5, 5), (6, 3)],
    "G#m": [(1, 4), (2, 4), (3, 4), (4, 6), (5, 6), (6, 4)],
    "G#m7": [(1, 4), (2, 4), (3, 4), (4, 4), (5, 6), (6, 4)],
    "Ab": [(1, 4), (2, 4), (3, 5), (4, 6), (5, 6), (6, 4)],
    "A": [(1, 0), (2, 2), (3, 2), (4, 2), (5, 0)],
    "Am": [(1, 0), (2, 1), (3, 2), (4, 2), (5, 0)],
    "A7": [(1, 0), (2, 2), (3, 0), (4, 2), (5, 0)],
    "Amaj7": [(1, 0), (2, 2), (3, 1), (4, 2), (5, 0)],
    "Am7": [(1, 0), (2, 1), (3, 0), (4, 2), (5, 0)],
    "A5": [(3, 2), (4, 2), (5, 0)],
    "Bb": [(1, 1), (2, 3), (3, 3), (4, 3), (5, 1)],
    "Bbm": [(1, 1), (2, 2), (3, 3), (4, 3), (5, 1)],
    "Bb5": [(3, 3), (4, 3), (5, 1)],
    "B": [(1, 2), (2, 4), (3, 4), (4, 4), (5, 2)],
    "Bm": [(1, 2), (2, 3), (3, 4), (4, 4), (5, 2)],
    "B7": [(1, 2), (2, 0), (3, 2), (4, 1), (5, 2)],
    "Bmaj7": [(1, 2), (2, 4), (3, 3), (4, 4), (5, 2)],
    "Bm7": [(1, 2), (2, 3), (3, 2), (4, 4), (5, 2)],
    "B5": [(3, 4), (4, 4), (5, 2)],
}


@dataclass
class TabNote:
    string: int  # 1..6 (1 = highest string)
    fret: int    # 0..24
    is_tie_stop: bool = False
    is_tie_start: bool = False
    is_dead: bool = False
    is_ghost: bool = False


@dataclass
class TabEvent:
    duration: Fraction  # in whole notes (e.g. 1/8 = eighth note)
    notes: list[TabNote] = field(default_factory=list)
    chord_name: str = ""
    lyric: str = ""


@dataclass
class TabMeasure:
    events: list[TabEvent]
    beats: int = 4
    beat_type: int = 4
    new_system: bool = False


_OCR_READER = None


def _get_ocr():
    global _OCR_READER  # noqa: PLW0603
    if _OCR_READER is None:
        from rapidocr import RapidOCR

        _OCR_READER = RapidOCR()
        for h in list(logging.root.handlers):
            h.setLevel(logging.ERROR)
        for name in list(logging.root.manager.loggerDict):
            if "rapidocr" in name.lower():
                logging.getLogger(name).setLevel(logging.ERROR)
    return _OCR_READER


# ---------------------------------------------------------------------------
# Image preprocessing (color cursor removal + dark-mode normalization)
# ---------------------------------------------------------------------------

def preprocess_for_tab(bgr: np.ndarray) -> np.ndarray:
    """Return clean black-on-white grayscale image upscaled to ~1850px min width."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    gray_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    h0, w0 = gray_raw.shape

    # Check dark mode on the central 80% height (ignoring mobile dark status/nav bars)
    y_mid0, y_mid1 = int(h0 * 0.10), int(h0 * 0.90)
    is_dark = float(np.mean(gray_raw[y_mid0:y_mid1, :] < 75)) > 0.52
    if is_dark:
        # Suppress green/blue/red UI overlays (e.g. Songsterr loop oval) to dark bg before inverting
        colored_ui = (sat > 65) & (hue >= 22) & (hue <= 165)
        gray = gray_raw.copy()
        gray[colored_ui] = int(np.median(gray_raw[y_mid0:y_mid1, :]))
        gray = 255 - gray
    else:
        gray = gray_raw.copy()
        # Blank out solid dark mobile status/navigation bars at very top/bottom
        top_lim = int(h0 * 0.09)
        for yy in range(top_lim):
            if float(np.mean(gray[yy, :] < 65)) > 0.78:
                gray[yy, :] = 255
        bot_lim = int(h0 * 0.91)
        for yy in range(bot_lim, h0):
            if float(np.mean(gray[yy, :] < 55)) > 0.85:
                gray[yy, :] = 255

        bg_med = int(np.percentile(gray_raw[y_mid0:y_mid1, :], 85))
        # Distinguish tall vertical playhead cursor bars (erase to bg) from short colored
        # chord names / fret digits (e.g. blue chords in t8/t12, red digits in t5 -> darken!)
        color_mask = ((sat > 55) & (val > 55)).astype(np.uint8)
        if np.any(color_mask):
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
            min_cursor_h = max(44, int(h0 * 0.045))
            erase_mask = np.zeros((h0, w0), dtype=np.uint8)
            for cid in range(1, n_cc):
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                comp = labels == cid
                if ch >= min_cursor_h and (ch >= 2.1 * max(1, cw) or cw >= int(w0 * 0.35)):
                    # Tall vertical playhead cursor bar or wide UI/annotation box -> erase cleanly
                    erase_mask[comp] = 1
                elif ch <= max(42, int(h0 * 0.042)) and cw <= int(w0 * 0.25):
                    # Colored chord label or colored fret digit -> crisp dark ink for OCR
                    gray[comp] = np.minimum(gray[comp], 32)
            if np.any(erase_mask):
                # Dilate by 2px so anti-aliased colored fringes around boxes/cursors disappear too
                erase_dil = cv2.dilate(erase_mask, np.ones((5, 5), np.uint8)) > 0
                gray[erase_dil] = bg_med

    h, w = gray.shape
    max_scale = 5.6 if w < 270 else 3.2
    scale = min(max_scale, max(1.0, 1500.0 / max(w, 1)))
    if scale > 1.05:
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    return gray


# ---------------------------------------------------------------------------
# Line-system detection & 4-way document classification
# ---------------------------------------------------------------------------

def _find_1d_peaks(sig: np.ndarray, min_val: float, min_dist: int = 5) -> list[tuple[float, float]]:
    peaks: list[tuple[float, float]] = []
    n = len(sig)
    for y in range(2, n - 2):
        v = float(sig[y])
        if v >= min_val and v >= sig[y - 1] and v >= sig[y + 1] and (v > sig[y - 2] or v > sig[y + 2]):
            if peaks and y - peaks[-1][0] < min_dist:
                if v > peaks[-1][1]:
                    peaks[-1] = (float(y), v)
            else:
                peaks.append((float(y), v))
    return peaks


def _group_equidistant_non_overlapping(
    peaks: list[tuple[float, float]],
    h_img: int,
    target_counts: tuple[int, ...] = (6, 5),
    existing: list[tuple[int, list[float], float]] | None = None,
    max_sp_px: float = 88.0,
    reject_skipped: bool = True,
) -> list[tuple[int, list[float], float]]:
    groups: list[tuple[int, list[float], float]] = list(existing or [])
    ys = [p[0] for p in peaks]
    vals = [p[1] for p in peaks]
    max_sp = min(max_sp_px, h_img * 0.175)

    def overlaps_any(top_y: float, bot_y: float) -> bool:
        for _, g_ys, g_sp in groups:
            if not (bot_y < g_ys[0] - 0.55 * g_sp or top_y > g_ys[-1] + 0.55 * g_sp):
                return True
        return False

    for target_n in target_counts:
        candidates: list[tuple[float, list[int], list[float], float]] = []
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                sp = ys[j] - ys[i]
                if sp < 6.5 or sp > max_sp:
                    continue
                chain = [i, j]
                cur = ys[j]
                for k in range(j + 1, len(ys)):
                    tol = max(2.8, 0.14 * sp)
                    d = ys[k] - cur
                    if abs(d - sp) <= tol:
                        chain.append(k)
                        cur = ys[k]
                        sp = (ys[chain[-1]] - ys[chain[0]]) / (len(chain) - 1)
                    elif d > sp + tol:
                        break
                if len(chain) >= target_n:
                    # Pick the contiguous window of length target_n with highest mean peak strength
                    best_sub = chain[:target_n]
                    best_score = -1.0
                    for st in range(0, len(chain) - target_n + 1):
                        sub = chain[st : st + target_n]
                        lys_sub = [ys[c] for c in sub]
                        sp_sub = (lys_sub[-1] - lys_sub[0]) / (target_n - 1)
                        if reject_skipped:
                            skipped_mid = 0
                            for m in range(target_n - 1):
                                lo_y = lys_sub[m] + 0.24 * sp_sub
                                hi_y = lys_sub[m + 1] - 0.24 * sp_sub
                                if any(lo_y <= py <= hi_y for py in ys):
                                    skipped_mid += 1
                            if skipped_mid >= 2:
                                continue
                        diffs = [abs((lys_sub[m + 1] - lys_sub[m]) - sp_sub) for m in range(target_n - 1)]
                        reg_bonus = 1.0 / (1.0 + float(np.mean(diffs)))
                        sc = float(np.mean([vals[c] for c in sub])) + 0.15 * reg_bonus
                        if sc > best_score:
                            best_score = sc
                            best_sub = sub
                    if best_score < 0:
                        continue
                    lys = [ys[c] for c in best_sub]
                    candidates.append((best_score, best_sub, lys, (lys[-1] - lys[0]) / (target_n - 1)))

        candidates.sort(key=lambda x: x[0], reverse=True)
        used: set[int] = set()
        for _, sub_idx, lys, sp_val in candidates:
            if any(c in used for c in sub_idx):
                continue
            if overlaps_any(lys[0], lys[-1]):
                continue
            used.update(sub_idx)
            groups.append((target_n, lys, sp_val))

    groups.sort(key=lambda g: g[1][0])
    return groups


def _detect_solid_and_dashed_systems(
    gray: np.ndarray,
) -> tuple[list[tuple[int, list[float], float]], list[tuple[int, list[float], float]]]:
    """Return (solid_groups, dashed_ascii_groups)."""
    h, w = gray.shape
    v_bg = cv2.blur(gray, (1, 13))
    h_bg = cv2.blur(gray, (15, 1))
    diff_v = np.clip(v_bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    diff_h = np.clip(h_bg.astype(np.float32) - gray.astype(np.float32), 0, 255)

    # Local-contrast vertical stroke mask (invariant to gray #E2E2E2 cards & dark overlays!)
    vert_open = cv2.morphologyEx(
        (diff_h >= 10.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 1), np.uint8)
    )
    pure_horiz = (diff_v >= 2.6) & (vert_open == 0)

    # 1. Continuous solid staves: kernel w//32 (~55px) keeps dense 16th-note TAB staves while
    #    still rejecting separated chord-diagram grids (whose vertical strings break every ~12px).
    solid_seg = cv2.morphologyEx(
        ((diff_v >= 2.5) & (vert_open == 0)).astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((1, max(18, w // 32)), np.uint8),
    )
    x0, x1 = int(w * 0.08), int(w * 0.92)
    solid_cov = np.mean(solid_seg[:, x0:x1] > 0, axis=1)
    row_proj = np.mean(pure_horiz[:, x0:x1], axis=1)
    combined_solid = np.where(solid_cov >= 0.16, np.maximum(solid_cov, row_proj), 0.0)

    solid_peaks = _find_1d_peaks(combined_solid, 0.22)
    solid_groups = _group_equidistant_non_overlapping(solid_peaks, h, (6, 5), max_sp_px=72.0)

    # 2. Dashed 6-line ASCII blocks: require genuine short horizontal dash runs (width >= 4px)
    dash_runs = cv2.morphologyEx(
        pure_horiz.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((1, 4), np.uint8),
    ) > 0
    win_w = max(48, w // 11)
    local_density = np.max(
        cv2.blur(dash_runs.astype(np.float32), (win_w, 1))[:, int(w * 0.03) : int(w * 0.97)],
        axis=1,
    )
    dash_peaks = _find_1d_peaks(local_density, 0.18, min_dist=4)
    dashed_all = _group_equidistant_non_overlapping(
        dash_peaks, h, (6,), existing=solid_groups, max_sp_px=88.0, reject_skipped=False
    )

    # Filter out false "dashed" groups caused by 6 evenly-spaced lines of ordinary lyric/chord text:
    # on a genuine ASCII tab row, horizontal dash pixels strongly outnumber vertical stroke pixels
    # along the 6 line y-coordinates!
    only_new_dashed: list[tuple[int, list[float], float]] = []
    for g in dashed_all:
        if g in solid_groups:
            continue
        _, lys, sp = g
        h_sum = sum(float(np.mean(dash_runs[int(round(yl)), int(w * 0.04) : int(w * 0.96)])) for yl in lys)
        v_sum = sum(float(np.mean(vert_open[int(round(yl)), int(w * 0.04) : int(w * 0.96)] > 0)) for yl in lys)
        if h_sum >= 0.36 and h_sum >= 1.65 * v_sum:
            only_new_dashed.append(g)

    return solid_groups, only_new_dashed


# ---------------------------------------------------------------------------
# Metadata & Tuning / Capo / BPM / Chord-Symbol Parsers
# ---------------------------------------------------------------------------

_CHORD_TOKEN_RE = re.compile(
    r"^([A-G](?:#|b)?)(m|min|maj7|maj|m7|7|5|sus2|sus4|add9|dim|aug|6|9)?(?:/([A-G](?:#|b)?))?$"
)
_BPM_RE = re.compile(r"(?:[√Jd♩Qq0oOIl1|\s]*=\s*(\d{2,3})\b|\b(\d{2,3})\s*bpm\b)", re.IGNORECASE)
_CAPO_RE = re.compile(r"\bcapo[:\s]*(\d{1,2})\b", re.IGNORECASE)
_VOICING_RE = re.compile(r"^([A-G][#b]?m?(?:maj7|m7|7|5)?)\s+([0-9xX]+(?:-[0-9xX]+){5})$")


def _is_chord_token(tok: str) -> bool:
    tok = tok.strip("()[].,:; ")
    if not tok or tok in ("I", "A") and False:
        return False
    return _CHORD_TOKEN_RE.match(tok) is not None


def _parse_header_metadata(ocr_items: list[tuple[np.ndarray, str]], h_img: int, w_img: int = 1850) -> dict:
    """Extract title, bpm, capo, tuning_midis, time_sig, and explicit chord voicings from OCR."""
    bpm: int | None = None
    capo = 0
    tuning = list(STANDARD_TUNING_MIDIS)
    beats, beat_type = 4, 4
    voicings: dict[str, list[tuple[int, int]]] = {}
    title = ""

    sorted_items = sorted(ocr_items, key=lambda it: (float(np.min(it[0][:, 1])), float(np.min(it[0][:, 0]))))
    full_lines_text = " | ".join(t for _, t in sorted_items)

    # Check left-margin vertical tuning labels (e.g. Eb Bb Gb Db Ab Eb on Songsterr/GP)
    left_flat_labels = sum(
        1
        for box, txt in sorted_items
        if float(np.min(box[:, 0])) < 0.14 * w_img
        and txt.strip() in ("Eb", "Bb", "Gb", "Db", "Ab")
    )

    if "DADGAD" in full_lines_text.upper():
        tuning = list(DADGAD_TUNING_MIDIS)
    elif re.search(r"drop\s*d\b", full_lines_text, re.IGNORECASE):
        tuning = list(DROP_D_TUNING_MIDIS)
    elif re.search(r"Eb\s+Bb\s+Gb\s+Db\s+Ab\s+Eb", full_lines_text) or left_flat_labels >= 2:
        tuning = list(HALF_DOWN_MIDIS)

    mc = _CAPO_RE.search(full_lines_text)
    if mc:
        capo = min(12, int(mc[1]))

    for box, txt in sorted_items:
        t = txt.strip()
        if not t:
            continue
        if bpm is None:
            mb = _BPM_RE.search(t)
            if mb:
                val = int(mb[1] or mb[2])
                if 35 <= val <= 280:
                    bpm = val
        if re.match(r"^(2/2|3/4|4/4|6/8|12/8)$", t):
            p = t.split("/")
            beats, beat_type = int(p[0]), int(p[1])

        mv = _VOICING_RE.match(t)
        if mv:
            cname = mv[1]
            frets_s = mv[2].split("-")
            shape: list[tuple[int, int]] = []
            for idx_str, fs in enumerate(frets_s):
                if fs.isdigit():
                    shape.append((6 - idx_str, int(fs)))
            if shape:
                voicings[cname] = sorted(shape)

    # Pair adjacent OCR boxes on the same line for split "=" + "120" BPM or "G" + "3-5-5-4-3-3" voicings
    for i in range(len(sorted_items) - 1):
        b1, t1 = sorted_items[i]
        b2, t2 = sorted_items[i + 1]
        if abs(float(np.mean(b1[:, 1])) - float(np.mean(b2[:, 1]))) < 30:
            comb = f"{t1.strip()} {t2.strip()}"
            if bpm is None:
                mb = _BPM_RE.search(comb)
                if mb:
                    val = int(mb[1] or mb[2])
                    if 35 <= val <= 280:
                        bpm = val
            mv = _VOICING_RE.match(comb)
            if mv:
                cname = mv[1]
                frets_s = mv[2].split("-")
                shape = [
                    (6 - idx_s, int(fs))
                    for idx_s, fs in enumerate(frets_s)
                    if fs.isdigit()
                ]
                if shape:
                    voicings[cname] = sorted(shape)

    # Pick a clean title from top 22% of image if available
    skip_words = ("tuning", "rating", "tabbed", "author", "highlighted", "instruments", "chords", "ear trainer", "download")
    for box, txt in sorted_items:
        t = txt.strip()
        top_y = float(np.min(box[:, 1]))
        if top_y > 0.24 * h_img:
            break
        if len(t) >= 4 and sum(c.isalpha() for c in t) >= 3 and not any(sw in t.lower() for sw in skip_words):
            if not re.match(r"^\d+:\d+$", t) and "=" not in t:
                title = t
                break

    return {
        "title": title,
        "bpm": bpm,
        "capo": capo,
        "tuning": tuning,
        "beats": beats,
        "beat_type": beat_type,
        "voicings": voicings,
    }


# ---------------------------------------------------------------------------
# Fret Token Extraction + Barline & Rhythm Stem Analysis
# ---------------------------------------------------------------------------

def _split_fret_digits(digits: str) -> list[int]:
    """Split a digit string (e.g. '15' -> [15], '101010' -> [10, 10, 10]) into valid guitar frets 0..24."""
    res: list[int] = []
    i = 0
    while i < len(digits):
        if i + 1 < len(digits):
            two = int(digits[i : i + 2])
            if 10 <= two <= 24:
                res.append(two)
                i += 2
                continue
        res.append(int(digits[i]))
        i += 1
    return res


def _parse_ocr_string_box(
    txt: str, x_left: float, x_right: float
) -> list[tuple[float, int, bool, bool]]:
    """
    Parse an OCR text box on a single string row into [(x_center, fret, is_paren, is_dead), ...].
    """
    # Normalize common lookalikes on tab lines
    norm = (
        txt.replace("θ", "0")
        .replace("O", "0")
        .replace("o", "0")
        .replace("×", "X")
    )
    # Ignore pure string-tuning prefixes like Eb, Bb, Gb, Db, Ab or S1:
    if re.match(r"^(S\d:?|[EADFGB][b#]?\|?)$", norm.strip()):
        return []

    out: list[tuple[float, int, bool, bool]] = []
    total_len = max(1, len(norm))
    width = max(4.0, x_right - x_left)

    # Match parenthesized fret (0)..(24), dead note X, or digit run
    for m in re.finditer(r"\((\d{1,2})\)|(\d+)|([xX])", norm):
        c_start, c_end = m.span()
        sub_x0 = x_left + (c_start / total_len) * width
        sub_x1 = x_left + (c_end / total_len) * width
        cx = 0.5 * (sub_x0 + sub_x1)

        if m.group(1) is not None:
            val = int(m.group(1))
            if 0 <= val <= 24:
                out.append((cx, val, True, False))
        elif m.group(2) is not None:
            d_str = m.group(2)
            vals = _split_fret_digits(d_str)
            for k, val in enumerate(vals):
                fx = sub_x0 + ((k + 0.5) / max(1, len(vals))) * (sub_x1 - sub_x0)
                out.append((fx, val, False, False))
        elif m.group(3) is not None:
            # Dead note X (only if short token, not inside words like '1.0x' or 'Mixolydian')
            if len(norm.strip("-| ")) <= 3:
                out.append((cx, 0, False, True))

    return out


def _detect_system_x_bounds_and_barlines(
    gray: np.ndarray,
    lys: list[float],
    sp: float,
    paired_5line_ys: list[float] | None,
    is_ascii: bool,
) -> tuple[float, float, list[float]]:
    """Return (music_x_left, sys_x_right, interior_barline_xs)."""
    h, w = gray.shape
    y_top = int(max(0, round(lys[0])))
    y_bot = int(min(h - 1, round(lys[-1])))
    if y_bot <= y_top + 6:
        return 0.0, float(w), []

    # Horizontal extent of the 6-line system
    v_bg = cv2.blur(gray, (1, 13))
    line_ink = np.zeros(w, dtype=np.int32)
    for yl in lys:
        yi = int(round(yl))
        row_d = (v_bg[yi, :].astype(np.int16) - gray[yi, :].astype(np.int16)) >= 3
        line_ink += row_d.astype(np.int32)
    active_xs = np.where(line_ink >= 3)[0]
    if active_xs.size < 20:
        sys_x0, sys_x1 = int(w * 0.04), int(w * 0.96)
    else:
        sys_x0, sys_x1 = int(active_xs[0]), int(active_xs[-1])

    # Vertical barlines spanning strictly from top string to bottom string of the 6-line TAB
    h_bg = cv2.blur(gray, (15, 1))
    v_diff = (h_bg[y_top : y_bot + 1, :].astype(np.int16) - gray[y_top : y_bot + 1, :].astype(np.int16))

    if is_ascii:
        # In ASCII tabs, '|' appears at each string y-position (supports 4/5-line cropped blocks too)
        pipe_hits = np.zeros(w, dtype=np.int32)
        half_p = max(2, int(round(0.22 * sp)))
        for yl in lys:
            yi = int(round(yl))
            band = (h_bg[max(0, yi - half_p) : min(h, yi + half_p + 1), :].astype(np.int16) - gray[max(0, yi - half_p) : min(h, yi + half_p + 1), :].astype(np.int16)) >= 14
            pipe_hits += np.all(band, axis=0).astype(np.int32)
        min_pipes = max(3, len(lys) - 1)
        cand_cols = np.where(pipe_hits >= min_pipes)[0]
    else:
        col_cov = np.mean(v_diff >= 7, axis=0)
        if paired_5line_ys is not None:
            y5_top = int(max(0, round(paired_5line_ys[0])))
            y5_bot = int(min(h - 1, round(paired_5line_ys[-1])))
            # Check strictly inside the inter-staff gap [y5_bot + 4 .. y_top - 4]:
            # true joined barlines cross the entire gap (gap_cov >= 0.85), strumming arrows have 0% in gap!
            g0 = min(h - 2, y5_bot + max(3, int(round(0.20 * sp))))
            g1 = max(g0 + 2, y_top - max(3, int(round(0.20 * sp))))
            gap_diff = (h_bg[g0:g1, :].astype(np.int16) - gray[g0:g1, :].astype(np.int16))
            gap_cov = np.mean(gap_diff >= 7, axis=0) if g1 > g0 + 4 else np.zeros(w)
            both_cov = np.minimum(col_cov, gap_cov)
            inner_full = np.where(
                (both_cov >= 0.82)
                & (np.arange(w) > sys_x0 + 3.2 * sp)
                & (np.arange(w) < sys_x1 - 2.8 * sp)
            )[0]
            if inner_full.size > 0:
                # Score uses continuous joined barlines (e.g. t9/t11) -> strumming arrows 100% excluded!
                cand_cols = np.where(both_cov >= 0.82)[0]
            else:
                # Score draws separate barlines per staff (e.g. t13) -> match aligned x on both staves
                v_diff5 = (h_bg[y5_top : y5_bot + 1, :].astype(np.int16) - gray[y5_top : y5_bot + 1, :].astype(np.int16))
                col_cov5 = np.mean(v_diff5 >= 7, axis=0) if y5_bot > y5_top + 4 else col_cov
                cov5_dil = cv2.dilate(col_cov5.astype(np.float32).reshape(1, -1), np.ones((1, 5), np.uint8)).reshape(-1)
                cand_cols = np.where((col_cov >= 0.84) & (cov5_dil >= 0.78))[0]
        else:
            cand_cols = np.where(col_cov >= 0.84)[0]

    # Cluster adjacent barline columns
    bar_xs: list[float] = []
    if cand_cols.size > 0:
        run_start = int(cand_cols[0])
        prev = int(cand_cols[0])
        for c in cand_cols[1:]:
            ci = int(c)
            if ci <= prev + max(6, int(round(0.35 * sp))):
                prev = ci
            else:
                if prev - run_start <= max(14, int(round(0.65 * sp))):
                    bar_xs.append(0.5 * (run_start + prev))
                run_start = prev = ci
        if prev - run_start <= max(14, int(round(0.65 * sp))):
            bar_xs.append(0.5 * (run_start + prev))

    bar_xs = [bx for bx in bar_xs if sys_x0 - 10 <= bx <= sys_x1 + 10]

    # Determine music_x0: skip left 'T A B' / '4/4' / 'e|B|G|D|A|E|' clef header
    music_x0 = float(sys_x0)
    if is_ascii and bar_xs and bar_xs[0] < sys_x0 + 3.5 * sp:
        music_x0 = bar_xs[0] + 0.25 * sp
        bar_xs = bar_xs[1:]
    else:
        # Remove left outer border barline
        if bar_xs and bar_xs[0] <= sys_x0 + 0.8 * sp:
            bar_xs = bar_xs[1:]
        # Check if 'T A B' or time signature occupies [sys_x0 .. sys_x0 + 2.8 * sp]:
        # Only skip left header when there are tall inter-line strokes (like T/A/B or 4/4 numerals)
        hdr_r = min(w, int(round(sys_x0 + 2.7 * sp)))
        inter_ink = 0
        for s_i in range(len(lys) - 1):
            ym = int(round(0.5 * (lys[s_i] + lys[s_i + 1])))
            row_slice = gray[ym, int(sys_x0 + 0.25 * sp) : hdr_r]
            if row_slice.size > 0 and float(np.mean(row_slice < 165)) > 0.12:
                inter_ink += 1
        if inter_ink >= 3:
            music_x0 = float(sys_x0 + 2.65 * sp)
            # If repeat barline '|:' sits right after TAB clef (like t9/t11/t13), advance past it
            while bar_xs and bar_xs[0] <= music_x0 + 0.9 * sp:
                music_x0 = bar_xs[0] + 0.35 * sp
                bar_xs = bar_xs[1:]

    # Remove right outer border barline
    while bar_xs and bar_xs[-1] >= sys_x1 - 1.0 * sp:
        sys_x1 = int(round(bar_xs[-1]))
        bar_xs = bar_xs[:-1]

    # Enforce minimum measure width (>= 3.2 * sp)
    filtered_bars: list[float] = []
    last_x = music_x0
    for bx in bar_xs:
        if bx - last_x >= 3.2 * sp and sys_x1 - bx >= 2.8 * sp:
            filtered_bars.append(bx)
            last_x = bx

    return music_x0, float(sys_x1), filtered_bars


def _read_stem_durations_below_tab(
    gray: np.ndarray,
    col_xs: list[float],
    y_bot_line: float,
    sp: float,
    has_stems_zone: np.ndarray | None,
) -> list[Fraction] | None:
    """
    Read rhythm stems + horizontal beams below the 6th line (Guitar Pro / Songsterr / UG Pro).
    Returns None if this TAB system has no rhythm stems below (e.g. Hybrid Staff+TAB or ASCII).
    """
    if not col_xs or has_stems_zone is None:
        return None
    zh, zw = has_stems_zone.shape
    if zh < int(1.2 * sp):
        return None

    # Check if vertical stems actually exist under at least 40% of note columns
    stem_infos: list[tuple[bool, float, int, bool]] = []
    stem_hits = 0
    for cx in col_xs:
        xi = int(round(cx))
        x_lo = max(0, xi - max(3, int(round(0.22 * sp))))
        x_hi = min(zw, xi + max(4, int(round(0.22 * sp))) + 1)
        if x_hi <= x_lo:
            stem_infos.append((False, 0.0, 0, False))
            continue
        slice_bw = has_stems_zone[:, x_lo:x_hi]
        # Vertical projection in slice
        col_v = np.max(np.mean(slice_bw > 0, axis=0)) if slice_bw.size else 0.0
        row_any = np.any(slice_bw > 0, axis=1)
        ys_on = np.where(row_any)[0]
        if col_v < 0.22 or ys_on.size < max(4, int(round(0.38 * sp))):
            stem_infos.append((False, 0.0, 0, False))
            continue

        stem_hits += 1
        stem_len = float(ys_on[-1] - ys_on[0] + 1)
        stem_bot = int(ys_on[-1])

        # Count horizontal beams crossing slightly left or right of the stem near its bottom
        b_top = max(0, stem_bot - max(6, int(round(0.85 * sp))))
        b_bot = min(zh, stem_bot + 3)

        def count_beams_at(probe_x: int) -> int:
            if probe_x < 0 or probe_x >= zw:
                return 0
            col_b = has_stems_zone[b_top:b_bot, probe_x] > 0
            runs = 0
            in_r = False
            r_len = 0
            for v in col_b:
                if v:
                    if not in_r:
                        in_r = True
                        r_len = 1
                    else:
                        r_len += 1
                elif in_r:
                    if r_len <= max(6, int(round(0.36 * sp))):
                        runs += 1
                    in_r = False
            if in_r and r_len <= max(6, int(round(0.36 * sp))):
                runs += 1
            return runs

        offset_px = max(5, int(round(0.45 * sp)))
        beams = max(count_beams_at(xi - offset_px), count_beams_at(xi + offset_px))
        beams = min(3, beams)

        # Check augmentation dot just right of stem bottom
        dot_x0 = min(zw, xi + max(3, int(round(0.18 * sp))))
        dot_x1 = min(zw, xi + max(7, int(round(0.55 * sp))))
        dot_y0 = max(0, stem_bot - max(5, int(round(0.55 * sp))))
        dot_y1 = max(0, stem_bot - 2)
        dot_patch = has_stems_zone[dot_y0:dot_y1, dot_x0:dot_x1]
        has_dot = (
            beams == 0
            and dot_patch.size > 0
            and 0.05 <= float(np.mean(dot_patch > 0)) <= 0.45
        )
        stem_infos.append((True, stem_len, beams, has_dot))

    if stem_hits == 0:
        return None

    # Median full stem length
    lengths = [si[1] for si in stem_infos if si[0]]
    full_len = float(np.percentile(lengths, 75)) if lengths else sp * 1.8

    durs: list[Fraction] = []
    for has_st, s_len, beams, has_dot in stem_infos:
        if not has_st:
            d = Fraction(1, 1)
        elif beams >= 3:
            d = Fraction(1, 32)
        elif beams == 2:
            d = Fraction(1, 16)
        elif beams == 1:
            d = Fraction(1, 8)
        elif s_len < 0.62 * full_len:
            d = Fraction(1, 2)
        else:
            d = Fraction(1, 4)
        if has_dot:
            d *= Fraction(3, 2)
        durs.append(d)
    return durs


def _quantize_measure_durations_from_x(
    col_xs: list[float], x_left: float, x_right: float, target_meter: Fraction
) -> tuple[Fraction, list[Fraction]]:
    """
    Infer clean rhythmic durations (and optional leading rest) from horizontal x-positions
    inside [x_left, x_right] when stems are absent (ASCII tabs & Hybrid tabs).
    """
    if not col_xs:
        return target_meter, []
    n = len(col_xs)
    # Common exact uniform grids first (e.g. 8 eighth notes in 4/4, 6 eighths, 4 quarters, 1 whole)
    if n == 8 and target_meter == Fraction(1, 1):
        return Fraction(0), [Fraction(1, 8)] * 8
    if n == 16 and target_meter == Fraction(1, 1):
        return Fraction(0), [Fraction(1, 16)] * 16
    if n == 4 and target_meter == Fraction(1, 1):
        return Fraction(0), [Fraction(1, 4)] * 4
    if n == 2 and target_meter == Fraction(1, 1):
        return Fraction(0), [Fraction(1, 2)] * 2
    if n == 1:
        return Fraction(0), [target_meter]

    # Quantize onto 16-slot (16th-note) grid across the measure span
    grid_slots = max(n, int(round(float(target_meter) * 16)))
    span = max(1.0, x_right - x_left)
    # Normalize first column close to left edge to slot 0
    first_rel = (col_xs[0] - x_left) / span
    eff_left = col_xs[0] - 0.02 * span if first_rel < 0.18 else x_left
    eff_span = max(1.0, x_right - eff_left)

    slots: list[int] = []
    for cx in col_xs:
        sl = int(round(((cx - eff_left) / eff_span) * grid_slots))
        sl = min(grid_slots - 1, max(0, sl))
        if slots and sl <= slots[-1]:
            sl = min(grid_slots - 1, slots[-1] + 1)
        slots.append(sl)

    # Ensure strictly increasing slots within [0 .. grid_slots - 1]
    if len(set(slots)) < n:
        slots = [int(i * grid_slots // n) for i in range(n)]

    unit = target_meter / grid_slots
    lead_rest = slots[0] * unit
    durs: list[Fraction] = []
    for i in range(n):
        nxt = slots[i + 1] if i + 1 < n else grid_slots
        durs.append(max(unit, (nxt - slots[i]) * unit))
    return lead_rest, durs


def _normalize_measure_events_to_meter(
    col_xs: list[float],
    col_notes: list[list[TabNote]],
    stem_durs: list[Fraction] | None,
    x_left: float,
    x_right: float,
    target_meter: Fraction,
) -> list[TabEvent]:
    if not col_notes:
        return [TabEvent(duration=target_meter, notes=[])]

    if stem_durs is not None:
        total = sum(stem_durs, Fraction(0))
        events: list[TabEvent] = []
        if total == target_meter:
            return [TabEvent(duration=d, notes=ns) for d, ns in zip(stem_durs, col_notes)]
        if total < target_meter:
            gap = target_meter - total
            span = max(1.0, x_right - x_left)
            lead_ratio = max(0.0, (col_xs[0] - x_left) / span)
            tail_ratio = max(0.0, (x_right - col_xs[-1]) / span)
            if lead_ratio > 0.25 and lead_ratio >= tail_ratio:
                events.append(TabEvent(duration=gap, notes=[]))
                events.extend(TabEvent(duration=d, notes=ns) for d, ns in zip(stem_durs, col_notes))
            else:
                events.extend(TabEvent(duration=d, notes=ns) for d, ns in zip(stem_durs, col_notes))
                events.append(TabEvent(duration=gap, notes=[]))
            return events
        # If stem_durs slightly exceeded target_meter, fall back to clean spacing quantization

    lead_rest, q_durs = _quantize_measure_durations_from_x(col_xs, x_left, x_right, target_meter)
    events = []
    if lead_rest > 0:
        events.append(TabEvent(duration=lead_rest, notes=[]))
    for d, ns in zip(q_durs, col_notes):
        events.append(TabEvent(duration=d, notes=ns))
    return events


# ---------------------------------------------------------------------------
# Full-page String-Strip Composite OCR -> Measures
# ---------------------------------------------------------------------------

def _transcribe_tab_systems(
    gray: np.ndarray,
    tab_systems: list[dict],
    is_ascii: bool,
    beats: int,
    beat_type: int,
    allow_blob_fallback: bool = False,
) -> list[list[TabMeasure]]:
    """
    Transcribe one or more tracks of 6-line TAB systems using a single batched
    de-lined string-strip RapidOCR pass across the page.
    """
    h, w = gray.shape
    target_meter = Fraction(beats, beat_type)
    delined = gray.copy()

    # Step 1: Find x-bounds & barlines per system and erase horizontal lines + vertical barlines/arrows
    sys_layout: list[dict] = []
    for sys_info in tab_systems:
        lys = sys_info["lys"]
        sp = sys_info["sp"]
        paired_5 = sys_info.get("paired_5line")
        mx0, mx1, bar_xs = _detect_system_x_bounds_and_barlines(
            gray, lys, sp, paired_5, is_ascii
        )
        sys_layout.append(
            {
                "track": sys_info.get("track", 0),
                "lys": lys,
                "string_nums": sys_info.get("string_nums") or list(range(1, len(lys) + 1)),
                "sp": sp,
                "mx0": mx0,
                "mx1": mx1,
                "bar_xs": bar_xs,
            }
        )

        # Erase left header (< mx0), right margin (> mx1), and detected interior barlines
        y_band0 = max(0, int(round(lys[0] - 0.6 * sp)))
        y_band1 = min(h, int(round(lys[-1] + 0.6 * sp)))
        delined[y_band0:y_band1, : int(round(mx0))] = 255
        delined[y_band0:y_band1, min(w, int(round(mx1 - 2))) :] = 255
        pad_bx = max(4, int(round(0.18 * sp)))
        for bx in bar_xs:
            bxi = int(round(bx))
            delined[y_band0:y_band1, max(0, bxi - pad_bx) : min(w, bxi + pad_bx + 1)] = 255

        # Erase thin full-tab-height strumming arrows (e.g. t9/t11)
        if not is_ascii:
            sub_tab = delined[int(round(lys[0])) : int(round(lys[-1])) + 1, :]
            arrow_cols = np.where(np.mean(sub_tab < 175, axis=0) >= 0.80)[0]
            for ac in arrow_cols:
                delined[y_band0:y_band1, max(0, int(ac) - 2) : min(w, int(ac) + 3)] = 255

        # Erase pure horizontal string lines & dashes while keeping vertical strokes of digits
        for yl in lys:
            yi = int(round(yl))
            r_band = max(2, int(round(0.13 * sp)))
            chk = max(4, int(round(0.30 * sp)))
            above_d = delined[max(0, yi - chk) : max(1, yi - r_band), :] < 188
            below_d = delined[min(h - 1, yi + r_band + 1) : min(h, yi + chk + 1), :] < 188
            has_vert = np.any(above_d, axis=0) | np.any(below_d, axis=0)
            has_vert = (
                cv2.dilate(
                    has_vert.astype(np.uint8).reshape(1, -1), np.ones((1, 5), np.uint8)
                ).reshape(-1)
                > 0
            )
            for yy in range(max(0, yi - r_band), min(h, yi + r_band + 1)):
                delined[yy, ~has_vert] = 255

        # Erase wide shallow tie/slur arcs (w > 2.1*h and h < 0.42*sp) so '2⌒' isn't misread as '20'
        if not is_ascii:
            roi = delined[y_band0:y_band1, :]
            bw_arc = (roi < 190).astype(np.uint8)
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bw_arc, connectivity=8)
            for cid in range(1, n_cc):
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                if cw > max(12, int(round(0.75 * sp))) and ch < max(5, int(round(0.42 * sp))) and cw > 2.0 * ch:
                    roi[labels == cid] = 255

    # Step 2: Build one composite image stacking all string strips with 42px white separation
    strip_h = 40
    row_pitch = strip_h + 42
    total_rows = sum(len(sl["lys"]) for sl in sys_layout)
    strip_meta: list[tuple[int, int, float]] = []  # (sys_idx, string_1based, scale_x)
    max_target_w = w
    prepared_strips: list[np.ndarray] = []

    for sys_i, sl in enumerate(sys_layout):
        sp = sl["sp"]
        half_h = max(7, int(round(0.45 * sp)))
        sx = strip_h / float(2 * half_h)
        tw = max(80, min(4200, int(round(w * sx))))
        sx = tw / float(w)
        max_target_w = max(max_target_w, tw)
        for s_num, yl in zip(sl["string_nums"], sl["lys"]):
            yi = int(round(yl))
            raw_s = delined[max(0, yi - half_h) : min(h, yi + half_h), :]
            if raw_s.size == 0:
                rs = np.full((strip_h, tw), 255, dtype=np.uint8)
            else:
                p90 = float(np.percentile(raw_s, 90))
                if p90 > 80:
                    raw_s = np.clip((raw_s.astype(np.float32) / p90) * 255.0, 0, 255).astype(np.uint8)
                rs = cv2.resize(raw_s, (tw, strip_h), interpolation=cv2.INTER_CUBIC)
            prepared_strips.append(rs)
            strip_meta.append((sys_i, s_num, sx))

    canvas = np.full((total_rows * row_pitch + 42, max_target_w + 130, 3), 255, dtype=np.uint8)
    x_pad = 96
    for row_i, rs in enumerate(prepared_strips):
        y_off = 28 + row_i * row_pitch
        cv2.putText(
            canvas,
            f"R{row_i+1}:",
            (10, y_off + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 0, 0),
            2,
        )
        canvas[y_off : y_off + strip_h, x_pad : x_pad + rs.shape[1]] = cv2.cvtColor(
            rs, cv2.COLOR_GRAY2BGR
        )

    reader = _get_ocr()
    ocr_res = reader(canvas)
    boxes = ocr_res.boxes if (ocr_res and ocr_res.boxes is not None) else []
    txts = ocr_res.txts if (ocr_res and ocr_res.txts is not None) else []

    # Map recognized fret tokens back to (sys_idx, string_num, x_page)
    sys_tokens: dict[int, list[tuple[float, int, int, bool, bool]]] = {
        i: [] for i in range(len(sys_layout))
    }
    for box, txt in zip(boxes, txts):
        cy = float(np.mean(box[:, 1]))
        row_i = int(round((cy - 28 - strip_h * 0.5) / row_pitch))
        if not (0 <= row_i < len(strip_meta)):
            continue
        sys_i, s_num, sx = strip_meta[row_i]
        xl = (float(np.min(box[:, 0])) - x_pad) / sx
        xr = (float(np.max(box[:, 0])) - x_pad) / sx
        if xr <= sys_layout[sys_i]["mx0"]:
            continue
        for fx, fret, is_paren, is_dead in _parse_ocr_string_box(txt, xl, xr):
            if sys_layout[sys_i]["mx0"] - 4 <= fx <= sys_layout[sys_i]["mx1"] + 4:
                sys_tokens[sys_i].append((fx, s_num, fret, is_paren, is_dead))

    # Ultra-low-res ASCII thumbnail fallback (ONLY for tiny thumbnails orig_w < 260):
    if is_ascii and allow_blob_fallback and sum(len(v) for v in sys_tokens.values()) < 8:
        h_bg_del = cv2.blur(delined, (15, 1))
        for sys_i, sl in enumerate(sys_layout):
            sp = sl["sp"]
            mx0_i = max(0, int(round(sl["mx0"] + 0.5 * sp)))
            mx1_i = min(w, int(round(sl["mx1"] - 0.3 * sp)))
            if mx1_i <= mx0_i + 10:
                continue
            for s_num, yl in zip(sl["string_nums"], sl["lys"]):
                yi = int(round(yl))
                hh = max(3, int(round(0.36 * sp)))
                band_d = h_bg_del[max(0, yi - hh) : min(h, yi + hh + 1), mx0_i:mx1_i].astype(np.int16) - delined[max(0, yi - hh) : min(h, yi + hh + 1), mx0_i:mx1_i].astype(np.int16)
                bw_b = (band_d >= 8).astype(np.uint8)
                n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(bw_b, connectivity=8)
                for cid in range(1, n_cc):
                    cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                    ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                    if max(2, int(0.20 * sp)) <= cw <= int(2.1 * sp) and ch >= max(3, int(0.38 * sp)):
                        fx = float(mx0_i + centroids[cid][0])
                        est_fret = 7 if cw < 0.95 * sp else 11
                        sys_tokens[sys_i].append((fx, s_num, est_fret, False, False))

    # Step 3: Build measures per track, linking tied (fret) notes across consecutive columns
    # Group consecutive sys_layout items that share a multi-track ensemble system so missing
    # tracks (e.g. Guitar 2 tacet in System 1 of t13.png) receive bar-aligned rest measures!
    n_tracks = max((sl["track"] for sl in sys_layout), default=0) + 1
    tracks_measures: list[list[TabMeasure]] = [[] for _ in range(n_tracks)]
    last_sounding_fret: dict[tuple[int, int], TabNote] = {}

    for sys_i, sl in enumerate(sys_layout):
        tr_idx = sl["track"]
        sp = sl["sp"]
        lys = sl["lys"]
        toks = sorted(sys_tokens[sys_i], key=lambda t: (t[0], t[1]))
        if not toks and is_ascii:
            continue

        # Prepare rhythm-stem binary zone below 6th line (for graphical tabs)
        stems_zone = None
        if not is_ascii:
            zy0 = min(h, int(round(lys[-1] + 0.52 * sp)))
            zy1 = min(h, int(round(lys[-1] + 4.30 * sp)))
            if zy1 > zy0 + 8:
                z_gray = gray[zy0:zy1, :]
                z_bg = int(np.percentile(z_gray, 85))
                stems_zone = ((z_bg - z_gray.astype(np.int16)) >= 22).astype(np.uint8) * 255

        bounds = [sl["mx0"]] + sl["bar_xs"] + [sl["mx1"]]
        sys_added_measures: list[TabMeasure] = []
        for m_bi in range(len(bounds) - 1):
            bx0, bx1 = bounds[m_bi], bounds[m_bi + 1]
            m_toks = [t for t in toks if bx0 - 3 <= t[0] <= bx1 + 3]
            if not m_toks and is_ascii and len(bounds) == 2:
                continue

            # Cluster tokens into simultaneous vertical chord columns (dx <= 0.44 * sp)
            cols: list[list[tuple[float, int, int, bool, bool]]] = []
            for tok in m_toks:
                if cols and abs(tok[0] - float(np.mean([x[0] for x in cols[-1]]))) <= max(8.0, 0.44 * sp):
                    existing_strs = {x[1] for x in cols[-1]}
                    if tok[1] not in existing_strs:
                        cols[-1].append(tok)
                    else:
                        cols.append([tok])
                else:
                    cols.append([tok])

            # Subdivide long unbarred ASCII riff into 8-note bars
            sub_chunks = (
                [cols[k : k + 8] for k in range(0, len(cols), 8)]
                if (is_ascii and len(bounds) == 2 and len(cols) > 10)
                else [cols]
            )

            for chunk_i, ch_cols in enumerate(sub_chunks):
                col_xs = [float(np.mean([x[0] for x in c])) for c in ch_cols]
                col_notes: list[list[TabNote]] = []
                for c in ch_cols:
                    notes_here: list[TabNote] = []
                    for _, s_num, fret, is_paren, is_dead in sorted(c, key=lambda x: x[1], reverse=True):
                        prev_n = last_sounding_fret.get((tr_idx, s_num))
                        is_tie_stop = False
                        is_ghost = False
                        if is_paren:
                            if prev_n is not None and prev_n.fret == fret and not prev_n.is_dead:
                                prev_n.is_tie_start = True
                                is_tie_stop = True
                            else:
                                is_ghost = True
                        tn = TabNote(
                            string=s_num,
                            fret=fret,
                            is_tie_stop=is_tie_stop,
                            is_dead=is_dead,
                            is_ghost=is_ghost,
                        )
                        notes_here.append(tn)
                        last_sounding_fret[(tr_idx, s_num)] = tn
                    col_notes.append(notes_here)

                c_x0 = col_xs[0] - 0.5 * sp if (len(sub_chunks) > 1 and col_xs) else bx0
                c_x1 = col_xs[-1] + 0.8 * sp if (len(sub_chunks) > 1 and col_xs) else bx1
                stem_durs = _read_stem_durations_below_tab(
                    gray, col_xs, lys[-1], sp, stems_zone
                )
                evs = _normalize_measure_events_to_meter(
                    col_xs, col_notes, stem_durs, c_x0, c_x1, target_meter
                )
                sys_added_measures.append(
                    TabMeasure(
                        events=evs,
                        beats=beats,
                        beat_type=beat_type,
                        new_system=(m_bi == 0 and chunk_i == 0 and len(tracks_measures[tr_idx]) > 0),
                    )
                )

        # If Track 0 just finished a solo system (next system is ALSO Track 0) in a multi-track score,
        # pad other tracks with matching tacet rest measures so bar numbers stay synchronized!
        tracks_measures[tr_idx].extend(sys_added_measures)
        if n_tracks > 1 and tr_idx == 0:
            next_is_also_tr0 = (sys_i + 1 == len(sys_layout)) or (sys_layout[sys_i + 1]["track"] == 0)
            if next_is_also_tr0 and sys_added_measures:
                for other_tr in range(1, n_tracks):
                    while len(tracks_measures[other_tr]) < len(tracks_measures[0]):
                        ref_m = tracks_measures[0][len(tracks_measures[other_tr])]
                        tracks_measures[other_tr].append(
                            TabMeasure(
                                events=[TabEvent(duration=target_meter, notes=[])],
                                beats=beats,
                                beat_type=beat_type,
                                new_system=ref_m.new_system,
                            )
                        )

    return [tm for tm in tracks_measures if tm]


# ---------------------------------------------------------------------------
# Chord-Sheet / Strumming / Chord-Over-Lyrics Transcriber
# ---------------------------------------------------------------------------

def _voicing_for_chord(
    chord_sym: str, custom_voicings: dict[str, list[tuple[int, int]]]
) -> list[tuple[int, int]]:
    clean = chord_sym.strip("()[].,:; ")
    if clean in custom_voicings:
        return custom_voicings[clean]
    m = _CHORD_TOKEN_RE.match(clean)
    if not m:
        return BASE_CHORD_SHAPES["C"]
    root, qual, _bass = m.group(1), m.group(2) or "", m.group(3)
    q_norm = {"min": "m", "maj": ""}.get(qual, qual)
    key = f"{root}{q_norm}"
    if key in custom_voicings:
        return custom_voicings[key]
    if key in BASE_CHORD_SHAPES:
        return BASE_CHORD_SHAPES[key]
    # Fallback to minor or major triad on same root
    if "m" in q_norm and f"{root}m" in BASE_CHORD_SHAPES:
        return BASE_CHORD_SHAPES[f"{root}m"]
    if root in BASE_CHORD_SHAPES:
        return BASE_CHORD_SHAPES[root]
    return BASE_CHORD_SHAPES["E"]


def _transcribe_chord_sheet(
    ocr_items: list[tuple[np.ndarray, str]], meta: dict
) -> list[TabMeasure]:
    """Convert a chord-progression / chord-over-lyrics screenshot into playable TAB measures."""
    # Group OCR boxes into horizontal text lines
    sorted_boxes = sorted(ocr_items, key=lambda it: float(np.mean(it[0][:, 1])))
    lines: list[list[tuple[float, float, str]]] = []
    for box, txt in sorted_boxes:
        t = txt.strip()
        if not t:
            continue
        cy = float(np.mean(box[:, 1]))
        bh = max(8.0, float(np.max(box[:, 1]) - np.min(box[:, 1])))
        lx = float(np.min(box[:, 0]))
        if lines and abs(cy - lines[-1][0][1]) <= 0.65 * bh:
            lines[-1].append((lx, cy, t))
        else:
            lines.append([(lx, cy, t)])

    for ln in lines:
        ln.sort(key=lambda x: x[0])

    # Extract chord lines (ignoring top CHORDS palette row if followed by STRUMMING)
    chord_lines: list[tuple[list[tuple[float, str]], str]] = []
    seen_strumming = any(
        "strumming" in " ".join(x[2].lower() for x in ln) for ln in lines
    )
    passed_strumming = not seen_strumming

    i = 0
    while i < len(lines):
        ln = lines[i]
        joined = " ".join(x[2] for x in ln)
        if "strumming" in joined.lower():
            passed_strumming = True
            i += 1
            continue
        if not passed_strumming:
            i += 1
            continue
        if _VOICING_RE.match(joined.strip()):
            i += 1
            continue

        tokens_with_x: list[tuple[float, str]] = []
        non_chord = 0
        for lx, _, raw_t in ln:
            parts = raw_t.split()
            for k, pt in enumerate(parts):
                pt_c = pt.strip("()[].,:; ")
                if not pt_c:
                    continue
                if _is_chord_token(pt_c):
                    tokens_with_x.append((lx + k * 28.0, pt_c))
                else:
                    non_chord += 1

        if tokens_with_x and non_chord == 0:
            # Reject PowerTab rhythm duration headers (e.g. 'E E E E E E') or tuning rows ('E A D G B E')
            just_syms = [s for _, s in tokens_with_x]
            if all(s == "E" for s in just_syms) and len(just_syms) >= 3:
                i += 1
                continue
            if just_syms in (["E", "A", "D", "G", "B", "E"], ["D", "A", "D", "G", "A", "D"]):
                i += 1
                continue
            # Check if the immediately following line is a lyric line!
            lyric_line = ""
            if i + 1 < len(lines):
                nxt_ln = lines[i + 1]
                nxt_joined = " ".join(x[2] for x in nxt_ln).strip()
                nxt_toks = [w.strip("()[].,:; ") for w in nxt_joined.split() if w.strip()]
                nxt_chords = sum(1 for w in nxt_toks if _is_chord_token(w))
                if (
                    nxt_toks
                    and nxt_chords == 0
                    and not nxt_joined.startswith("[")
                    and "tuning" not in nxt_joined.lower()
                ):
                    lyric_line = nxt_joined
                    i += 1
            chord_lines.append((tokens_with_x, lyric_line))
        i += 1

    measures: list[TabMeasure] = []
    beats = meta["beats"]
    beat_type = meta["beat_type"]
    meter_frac = Fraction(beats, beat_type)
    custom_v = meta["voicings"]

    for c_toks, lyric in chord_lines:
        # Pack up to 2 or 4 chords per measure cleanly
        chunk_sz = 2 if len(c_toks) <= 3 or lyric else 4
        words = lyric.split() if lyric else []
        for ci in range(0, len(c_toks), chunk_sz):
            sub = c_toks[ci : ci + chunk_sz]
            dur_each = meter_frac / len(sub)
            evs: list[TabEvent] = []
            for idx_s, (_, csym) in enumerate(sub):
                shape = _voicing_for_chord(csym, custom_v)
                t_notes = [TabNote(string=s, fret=f) for s, f in sorted(shape, reverse=True)]
                lyr_chunk = ""
                if words and ci == 0:
                    w_start = idx_s * len(words) // len(sub)
                    w_end = (idx_s + 1) * len(words) // len(sub)
                    lyr_chunk = " ".join(words[w_start:w_end])
                evs.append(
                    TabEvent(
                        duration=dur_each,
                        notes=t_notes,
                        chord_name=csym,
                        lyric=lyr_chunk,
                    )
                )
            measures.append(TabMeasure(events=evs, beats=beats, beat_type=beat_type))

    return measures


# ---------------------------------------------------------------------------
# MusicXML 4.0 TAB Builder
# ---------------------------------------------------------------------------

def _frac_to_xml_spec(frac: Fraction) -> list[tuple[Fraction, str, int, tuple[int, int] | None]]:
    for f, t_name, dots, tup in DUR_SPEC:
        if f == frac:
            return [(f, t_name, dots, tup)]
    # Decompose compound duration into standard tied values
    rem = frac
    out: list[tuple[Fraction, str, int, tuple[int, int] | None]] = []
    for f, t_name, dots, tup in DUR_SPEC:
        if tup is not None:
            continue
        while rem >= f - Fraction(1, 256) and len(out) < 4:
            out.append((f, t_name, dots, None))
            rem -= f
    return out or [(Fraction(1, 4), "quarter", 0, None)]


def _parse_harmony_element(chord_sym: str) -> ET.Element | None:
    m = _CHORD_TOKEN_RE.match(chord_sym.strip())
    if not m:
        return None
    root_s, qual, bass_s = m.group(1), m.group(2) or "", m.group(3)
    h_el = ET.Element("harmony")
    r_el = ET.SubElement(h_el, "root")
    ET.SubElement(r_el, "root-step").text = root_s[0]
    if len(root_s) > 1:
        ET.SubElement(r_el, "root-alter").text = "1" if root_s[1] == "#" else "-1"
    kind_map = {
        "": ("major", ""),
        "m": ("minor", "m"),
        "min": ("minor", "m"),
        "7": ("dominant", "7"),
        "maj7": ("major-seventh", "maj7"),
        "m7": ("minor-seventh", "m7"),
        "5": ("power", "5"),
        "sus2": ("suspended-second", "sus2"),
        "sus4": ("suspended-fourth", "sus4"),
        "dim": ("diminished", "dim"),
        "aug": ("augmented", "aug"),
        "add9": ("major", "add9"),
        "6": ("major-sixth", "6"),
        "9": ("dominant-ninth", "9"),
    }
    k_val, k_txt = kind_map.get(qual, ("major", qual))
    k_el = ET.SubElement(h_el, "kind", text=k_txt) if k_txt else ET.SubElement(h_el, "kind")
    k_el.text = k_val
    if bass_s:
        b_el = ET.SubElement(h_el, "bass")
        ET.SubElement(b_el, "bass-step").text = bass_s[0]
        if len(bass_s) > 1:
            ET.SubElement(b_el, "bass-alter").text = "1" if bass_s[1] == "#" else "-1"
    return h_el


def _build_tab_musicxml(
    tracks_measures: list[list[TabMeasure]],
    title: str,
    bpm: int | None,
    tuning_midis: list[int],
    capo: int,
) -> ET.Element:
    root = ET.Element("score-partwise", version="4.0")
    if title.strip():
        w_el = ET.SubElement(root, "work")
        ET.SubElement(w_el, "work-title").text = title.strip()
    ident = ET.SubElement(root, "identification")
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "PDF to MusicXML"

    part_list = ET.SubElement(root, "part-list")
    n_tracks = len(tracks_measures)
    for t_i in range(n_tracks):
        sp_el = ET.SubElement(part_list, "score-part", id=f"P{t_i + 1}")
        ET.SubElement(sp_el, "part-name").text = (
            "Guitar" if n_tracks == 1 else f"Guitar {t_i + 1}"
        )

    max_bars = max(len(tm) for tm in tracks_measures)
    n_strings = len(tuning_midis)

    for t_i, t_measures in enumerate(tracks_measures):
        part = ET.SubElement(root, "part", id=f"P{t_i + 1}")
        for m_i in range(max_bars):
            m_el = ET.SubElement(part, "measure", number=str(m_i + 1))
            tm = (
                t_measures[m_i]
                if m_i < len(t_measures)
                else TabMeasure(events=[TabEvent(duration=Fraction(1, 1), notes=[])])
            )

            if tm.new_system:
                ET.SubElement(m_el, "print", attrib={"new-system": "yes"})

            if m_i == 0:
                attr = ET.SubElement(m_el, "attributes")
                ET.SubElement(attr, "divisions").text = str(DIVISIONS)
                key_el = ET.SubElement(attr, "key")
                ET.SubElement(key_el, "fifths").text = "0"
                time_el = ET.SubElement(attr, "time")
                ET.SubElement(time_el, "beats").text = str(tm.beats)
                ET.SubElement(time_el, "beat-type").text = str(tm.beat_type)
                clef_el = ET.SubElement(attr, "clef")
                ET.SubElement(clef_el, "sign").text = "TAB"
                ET.SubElement(clef_el, "line").text = "5"
                sd = ET.SubElement(attr, "staff-details")
                ET.SubElement(sd, "staff-lines").text = str(n_strings)
                # MusicXML line 1 is bottom (lowest string N), line N is top (highest string 1)
                for line_no in range(1, n_strings + 1):
                    s_idx = n_strings - line_no
                    midi = tuning_midis[s_idx]
                    step, alter = MIDI_TO_STEP_ALTER[midi % 12]
                    octv = (midi // 12) - 1
                    st_el = ET.SubElement(sd, "staff-tuning", line=str(line_no))
                    ET.SubElement(st_el, "tuning-step").text = step
                    if alter != 0:
                        ET.SubElement(st_el, "tuning-alter").text = str(alter)
                    ET.SubElement(st_el, "tuning-octave").text = str(octv)
                if capo > 0:
                    ET.SubElement(sd, "capo").text = str(capo)

                if t_i == 0 and bpm is not None:
                    d_el = ET.SubElement(m_el, "direction", placement="above")
                    dt_el = ET.SubElement(d_el, "direction-type")
                    met = ET.SubElement(dt_el, "metronome")
                    ET.SubElement(met, "beat-unit").text = "quarter"
                    ET.SubElement(met, "per-minute").text = str(bpm)
                    ET.SubElement(d_el, "sound", tempo=str(bpm))

            for ev in tm.events:
                if ev.chord_name:
                    h_el = _parse_harmony_element(ev.chord_name)
                    if h_el is not None:
                        m_el.append(h_el)

                pieces = _frac_to_xml_spec(ev.duration)
                for p_idx, (p_frac, t_name, dots, tup) in enumerate(pieces):
                    dur_ticks = max(1, int(round(float(p_frac) * 4 * DIVISIONS)))
                    if not ev.notes:
                        n_el = ET.SubElement(m_el, "note")
                        ET.SubElement(n_el, "rest")
                        ET.SubElement(n_el, "duration").text = str(dur_ticks)
                        ET.SubElement(n_el, "voice").text = "1"
                        ET.SubElement(n_el, "type").text = t_name
                        for _ in range(dots):
                            ET.SubElement(n_el, "dot")
                        continue

                    for n_idx, tn in enumerate(ev.notes):
                        n_el = ET.SubElement(m_el, "note")
                        if n_idx > 0:
                            ET.SubElement(n_el, "chord")
                        s_clamped = min(max(1, tn.string), n_strings)
                        midi = tuning_midis[s_clamped - 1] + capo + tn.fret
                        step, alter = MIDI_TO_STEP_ALTER[midi % 12]
                        octv = (midi // 12) - 1
                        pitch_el = ET.SubElement(n_el, "pitch")
                        ET.SubElement(pitch_el, "step").text = step
                        if alter != 0:
                            ET.SubElement(pitch_el, "alter").text = str(alter)
                        ET.SubElement(pitch_el, "octave").text = str(octv)
                        ET.SubElement(n_el, "duration").text = str(dur_ticks)

                        tie_stop = tn.is_tie_stop or p_idx > 0
                        tie_start = tn.is_tie_start or (p_idx + 1 < len(pieces))
                        if tie_stop:
                            ET.SubElement(n_el, "tie", type="stop")
                        if tie_start:
                            ET.SubElement(n_el, "tie", type="start")

                        ET.SubElement(n_el, "voice").text = "1"
                        ET.SubElement(n_el, "type").text = t_name
                        for _ in range(dots):
                            ET.SubElement(n_el, "dot")
                        if tn.is_dead:
                            ET.SubElement(n_el, "notehead").text = "x"
                        elif tn.is_ghost:
                            ET.SubElement(n_el, "notehead", parentheses="yes").text = "normal"

                        if tup is not None:
                            tm_el = ET.SubElement(n_el, "time-modification")
                            ET.SubElement(tm_el, "actual-notes").text = str(tup[0])
                            ET.SubElement(tm_el, "normal-notes").text = str(tup[1])

                        notations = ET.SubElement(n_el, "notations")
                        if tie_stop:
                            ET.SubElement(notations, "tied", type="stop")
                        if tie_start:
                            ET.SubElement(notations, "tied", type="start")
                        tech = ET.SubElement(notations, "technical")
                        ET.SubElement(tech, "string").text = str(s_clamped)
                        ET.SubElement(tech, "fret").text = str(tn.fret)

                        if n_idx == 0 and p_idx == 0 and ev.lyric:
                            lyr = ET.SubElement(n_el, "lyric", number="1")
                            ET.SubElement(lyr, "syllabic").text = "single"
                            ET.SubElement(lyr, "text").text = ev.lyric

    return root


# ---------------------------------------------------------------------------
# Public Entry Point for omr_worker.py
# ---------------------------------------------------------------------------

def _are_staves_joined_on_left(gray: np.ndarray, y_bot_a: float, y_top_b: float, sp: float) -> bool:
    """
    Check if a continuous left system bracket or system barline connects staff A down to staff B.
    """
    h, w = gray.shape
    ya = int(max(0, round(y_bot_a)))
    yb = int(min(h - 1, round(y_top_b)))
    if yb <= ya + 4:
        return True
    # Search left margin [0 .. 0.16 * w] for a continuous vertical dark stroke bridging [ya .. yb]
    x_lim = max(20, int(w * 0.16))
    h_bg = cv2.blur(gray[:, :x_lim], (15, 1))
    v_ink = (h_bg[ya : yb + 1, :].astype(np.int16) - gray[ya : yb + 1, :x_lim].astype(np.int16)) >= 12
    col_cov = np.max(np.mean(v_ink, axis=0)) if v_ink.size else 0.0
    return float(col_cov) >= 0.78


_ASCII_PREFIX_RE = re.compile(r"^[eEBGDAb#]{1,2}[|1Il][-|1Il=(0-9]")


def _is_confirmed_ascii_tab_ocr(ocr_items: list[tuple[np.ndarray, str]]) -> bool:
    """Return True when OCR unambiguously shows ASCII guitar tablature lines."""
    dash_boxes = 0
    prefix_boxes = 0
    pipe_dash_boxes = 0
    for _, raw_t in ocr_items:
        t = raw_t.strip()
        if "---" in t or "===" in t:
            dash_boxes += 1
        if "|-" in t or "-|" in t:
            pipe_dash_boxes += 1
        if _ASCII_PREFIX_RE.match(t):
            prefix_boxes += 1
    return (dash_boxes >= 3 and (prefix_boxes >= 1 or pipe_dash_boxes >= 1)) or (
        prefix_boxes >= 3 and dash_boxes >= 1
    )


def _extract_flexible_ascii_tab_specs(
    gray: np.ndarray,
    ocr_items: list[tuple[np.ndarray, str]],
    equidistant_dashed: list[tuple[int, list[float], float]],
) -> list[dict]:
    """
    Build ASCII tab system specs supporting:
    - standard equidistant 6-line monospace blocks,
    - mixed-font blocks (where some strings use proportional Roboto/Arial hyphens or have a blank line),
    - top/bottom scroll-cropped 4-line or 5-line blocks on mobile screenshots.
    """
    h, w = gray.shape
    v_bg = cv2.blur(gray, (1, 13))
    h_bg = cv2.blur(gray, (15, 1))
    diff_v = np.clip(v_bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    diff_h = np.clip(h_bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    vert_open = cv2.morphologyEx(
        (diff_h >= 10.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 1), np.uint8)
    )
    pure_horiz = (diff_v >= 2.6) & (vert_open == 0)
    horiz_runs = (
        cv2.morphologyEx(pure_horiz.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
        > 0
    )
    win_w = max(48, w // 11)
    loc = np.max(
        cv2.blur(horiz_runs.astype(np.float32), (win_w, 1))[:, int(w * 0.03) : int(w * 0.97)],
        axis=1,
    )

    peaks = _find_1d_peaks(loc, 0.20, min_dist=10)
    # Keep rows where horizontal dash/line pixels genuinely dominate vertical text stems
    cand_ys: list[float] = []
    for y_pk, _ in peaks:
        yi = int(round(y_pk))
        if yi < 8 or yi >= h - 8:
            continue
        hm = float(np.mean(horiz_runs[yi, int(w * 0.04) : int(w * 0.96)]))
        vm = float(np.mean(vert_open[yi, int(w * 0.04) : int(w * 0.96)] > 0))
        if hm >= 0.07 and hm >= 1.85 * vm:
            cand_ys.append(y_pk)

    # Identify pure-prose lyric lines (multi-word alphabetic text without '--') that separate blocks
    lyric_ys: list[float] = []
    for box, raw_t in ocr_items:
        t = raw_t.strip()
        if "--" in t or _ASCII_PREFIX_RE.match(t):
            continue
        alpha = sum(c.isalpha() for c in t)
        if alpha >= 5 and " " in t:
            lyric_ys.append(float(np.mean(box[:, 1])))

    # Estimate typical adjacent string spacing
    adj_diffs = [
        cand_ys[i + 1] - cand_ys[i]
        for i in range(len(cand_ys) - 1)
        if 8.0 <= (cand_ys[i + 1] - cand_ys[i]) <= 86.0
    ]
    med_sp = float(np.median(adj_diffs)) if adj_diffs else 36.0
    max_join_gap = max(56.0, min(92.0, 1.90 * med_sp))

    clusters: list[list[float]] = []
    for y in cand_ys:
        if clusters:
            prev_y = clusters[-1][-1]
            has_lyric_between = any(prev_y + 4.0 < ly < y - 4.0 for ly in lyric_ys)
            if (y - prev_y) <= max_join_gap and not has_lyric_between:
                clusters[-1].append(y)
                continue
        clusters.append([y])

    specs: list[dict] = []
    # Start with equidistant 6-line groups as high-confidence anchors, then add any non-overlapping
    # flexible clusters (mixed-font 6-line or top/bottom cropped 4..5-line blocks!)
    used_intervals: list[tuple[float, float]] = []
    for _, lys6, sp6 in equidistant_dashed:
        specs.append(
            {
                "lys": lys6,
                "string_nums": [1, 2, 3, 4, 5, 6],
                "sp": sp6,
                "paired_5line": None,
                "track": 0,
            }
        )
        used_intervals.append((lys6[0] - 0.5 * sp6, lys6[-1] + 0.5 * sp6))

    for cl in clusters:
        if len(cl) < 4:
            continue
        # If >6 rows landed in one cluster, keep the 6 consecutive rows with most regular spacing
        if len(cl) > 6:
            best_sub = cl[:6]
            best_var = 1e9
            for st in range(len(cl) - 5):
                sub = cl[st : st + 6]
                var = float(np.std(np.diff(sub)))
                if var < best_var:
                    best_var = var
                    best_sub = sub
            cl = best_sub

        sp_cl = (cl[-1] - cl[0]) / max(1, len(cl) - 1)
        if any(not (cl[-1] < u0 or cl[0] > u1) for u0, u1 in used_intervals):
            continue

        k = len(cl)
        if k == 6:
            s_nums = [1, 2, 3, 4, 5, 6]
        elif cl[0] < 0.16 * h:
            # Top-cropped mobile screenshot block (e.g. G, D, A, E -> strings 3..6)
            s_nums = list(range(7 - k, 7))
        elif cl[-1] > 0.82 * h:
            # Bottom-cropped mobile screenshot block (e.g. e, B, G, D, A -> strings 1..5)
            s_nums = list(range(1, k + 1))
        else:
            continue

        specs.append(
            {
                "lys": cl,
                "string_nums": s_nums,
                "sp": sp_cl,
                "paired_5line": None,
                "track": 0,
            }
        )
        used_intervals.append((cl[0] - 0.5 * sp_cl, cl[-1] + 0.5 * sp_cl))

    specs.sort(key=lambda s: s["lys"][0])
    return specs


def try_recognize_tab_or_chords(
    page_bgr_images: list[np.ndarray],
    default_title: str = "",
    force_ocr_fallback: bool = False,
) -> ET.Element | None:
    """
    Inspect page images; if they contain Guitar/Bass Tablature (graphical, hybrid
    Staff+TAB, or ASCII dashed TAB) or a Guitar Chord-Sheet screenshot, return a
    complete MusicXML 4.0 ElementTree. If standard 5-line sheet music, return None.
    """
    if not page_bgr_images:
        return None

    all_tracks_measures: list[list[TabMeasure]] = []
    global_meta: dict | None = None

    for p_idx, bgr in enumerate(page_bgr_images):
        orig_h, orig_w = bgr.shape[:2]
        gray = preprocess_for_tab(bgr)
        solid_groups, dashed_groups = _detect_solid_and_dashed_systems(gray)

        five_line = [g for g in solid_groups if g[0] == 5]
        six_line_raw = [g for g in solid_groups if g[0] == 6]

        # On ultra-low-res thumbnails (orig_w < 260) that have clear 6-line dashed ASCII blocks,
        # route through the ASCII dashed recognizer rather than JPEG-blurred solid artifacts.
        if orig_w < 260 and dashed_groups:
            dashed_groups = sorted(dashed_groups + [g for g in six_line_raw if g not in dashed_groups], key=lambda g: g[1][0])
            five_line = []
            six_line_raw = []

        # Filter genuine 6-line TAB staves vs 5-line staves that picked up an extra ledger line,
        # while preserving standalone 6-line TAB pages where one edge system had 1 string occluded!
        if five_line and six_line_raw:
            med_sp5 = float(np.median([g[2] for g in five_line]))
            med_sp6 = float(np.median([g[2] for g in six_line_raw]))
            if len(six_line_raw) > len(five_line) and abs(med_sp6 - med_sp5) <= 0.12 * med_sp6:
                # Majority of staves are 6-line TAB at this exact spacing -> standalone TAB page!
                six_line = list(six_line_raw)
                five_line = []
            else:
                six_line = [g for g in six_line_raw if 1.18 * med_sp5 <= g[2] <= 1.85 * med_sp5]
                five_from_six = [(5, g[1][:5], g[2]) for g in six_line_raw if g[2] < 1.18 * med_sp5]
                five_line = sorted(five_line + five_from_six, key=lambda g: g[1][0])
        else:
            six_line = list(six_line_raw)

        # Promote any dense-solo 6-line systems in dashed_groups whose line spacing matches six_line!
        if six_line and dashed_groups:
            med_sp6 = float(np.median([g[2] for g in six_line]))
            promoted = [g for g in dashed_groups if abs(g[2] - med_sp6) <= 0.15 * med_sp6]
            if promoted:
                six_line = sorted(six_line + promoted, key=lambda g: g[1][0])

        # Case 1: Pure standard 5-line sheet music (zero 6-line TAB staves and zero ASCII dashed blocks)
        # -> return None immediately so homr handles standard sheet music with zero extra OCR latency!
        if five_line and not six_line and not dashed_groups and not force_ocr_fallback:
            return None

        # If five_line was detected alongside dashed_groups (or during force_ocr_fallback after homr
        # found zero notes), check OCR to see whether proportional-font ASCII hyphens caused a fake
        # 5-line match (like t4.png!).
        pre_ocr_items: list[tuple[np.ndarray, str]] | None = None
        if (five_line and not six_line) or force_ocr_fallback:
            reader = _get_ocr()
            ocr_res = reader(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            pre_ocr_items = (
                list(zip(ocr_res.boxes, ocr_res.txts))
                if (ocr_res and ocr_res.boxes is not None and ocr_res.txts is not None)
                else []
            )
            if _is_confirmed_ascii_tab_ocr(pre_ocr_items):
                five_line = []
                six_line = []
            elif five_line and not six_line:
                return None

        # Case 2: Solid 6-line TAB (either standalone Graphical TAB or Hybrid 5+6 TAB)
        if six_line:
            if pre_ocr_items is not None:
                ocr_items = pre_ocr_items
            else:
                reader = _get_ocr()
                ocr_res = reader(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
                ocr_items = (
                    list(zip(ocr_res.boxes, ocr_res.txts))
                    if (ocr_res and ocr_res.boxes is not None and ocr_res.txts is not None)
                    else []
                )
            if not five_line:
                tab_y0, tab_y1 = six_line[0][1][0] - six_line[0][2], six_line[-1][1][-1] + six_line[-1][2]
                digit_boxes = sum(
                    1
                    for b, t in ocr_items
                    if tab_y0 <= float(np.mean(b[:, 1])) <= tab_y1
                    and any(ch.isdigit() for ch in t)
                )
                if digit_boxes < 2:
                    return None

            meta = _parse_header_metadata(ocr_items, gray.shape[0], gray.shape[1])
            if global_meta is None:
                global_meta = meta

            # Pair each 6-line TAB staff with an immediately preceding 5-line staff (Hybrid mode)
            tab_specs: list[dict] = []
            for _, lys6, sp6 in six_line:
                paired_5 = None
                for _, lys5, _ in reversed(five_line):
                    if lys5[-1] < lys6[0] and (lys6[0] - lys5[-1]) <= 9.5 * sp6:
                        paired_5 = lys5
                        break
                tab_specs.append({"lys": lys6, "sp": sp6, "paired_5line": paired_5, "track": 0})

            # Detect multi-guitar ensemble systems via continuous left system bracket/barline
            for idx_ts in range(1, len(tab_specs)):
                prev_ts = tab_specs[idx_ts - 1]
                cur_ts = tab_specs[idx_ts]
                cur_top = cur_ts["paired_5line"][0] if cur_ts["paired_5line"] else cur_ts["lys"][0]
                if _are_staves_joined_on_left(gray, prev_ts["lys"][-1], cur_top, cur_ts["sp"]):
                    cur_ts["track"] = prev_ts["track"] + 1

            page_tracks = _transcribe_tab_systems(
                gray, tab_specs, is_ascii=False, beats=meta["beats"], beat_type=meta["beat_type"]
            )
            if page_tracks:
                while len(all_tracks_measures) < len(page_tracks):
                    all_tracks_measures.append([])
                for ti, tms in enumerate(page_tracks):
                    all_tracks_measures[ti].extend(tms)
            continue

        # Case 3 & 4: No solid 5-line or 6-line staves -> run RapidOCR for ASCII TAB or Chord-Sheet
        if pre_ocr_items is not None:
            ocr_items = pre_ocr_items
        else:
            reader = _get_ocr()
            ocr_res = reader(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            ocr_items = (
                list(zip(ocr_res.boxes, ocr_res.txts))
                if (ocr_res and ocr_res.boxes is not None and ocr_res.txts is not None)
                else []
            )
        if not ocr_items:
            continue

        dash_box_cnt = sum(1 for _, t in ocr_items if "--" in t)
        confirmed_ascii = _is_confirmed_ascii_tab_ocr(ocr_items)
        meta = _parse_header_metadata(ocr_items, gray.shape[0], gray.shape[1])
        if global_meta is None:
            global_meta = meta

        # Case 3: ASCII Dashed / Mixed-Font 6-Line TAB
        has_tab_kw = any(
            kw in " ".join(t.lower() for _, t in ocr_items)
            for kw in ("tuning", "tab", "intro", "e|", "b|", "g|")
        )
        if confirmed_ascii or (dashed_groups and (dash_box_cnt >= 1 or (orig_w < 260 and has_tab_kw))):
            tab_specs = (
                _extract_flexible_ascii_tab_specs(gray, ocr_items, dashed_groups)
                if confirmed_ascii
                else [
                    {
                        "lys": g[1],
                        "string_nums": [1, 2, 3, 4, 5, 6],
                        "sp": g[2],
                        "paired_5line": None,
                        "track": 0,
                    }
                    for g in dashed_groups
                ]
            )
            page_tracks = _transcribe_tab_systems(
                gray,
                tab_specs,
                is_ascii=True,
                beats=meta["beats"],
                beat_type=meta["beat_type"],
                allow_blob_fallback=(orig_w < 260),
            )
            ascii_measures = page_tracks[0] if page_tracks else []

            # Also check if chord-over-lyrics sections (chords paired with lyrics, e.g. t12.png)
            # appear outside the ASCII TAB y-bands!
            non_tab_ocr = [
                (b, t)
                for b, t in ocr_items
                if not any(
                    ts["lys"][0] - ts["sp"] <= float(np.mean(b[:, 1])) <= ts["lys"][-1] + ts["sp"]
                    for ts in tab_specs
                )
            ]
            extra_c_measures = _transcribe_chord_sheet(non_tab_ocr, meta)
            lyric_backed = sum(
                1 for cm in extra_c_measures if any(ev.lyric for ev in cm.events)
            )
            if lyric_backed >= 2:
                ascii_measures.extend(extra_c_measures)

            if ascii_measures and any(ev.notes for tm in ascii_measures for ev in tm.events):
                if not all_tracks_measures:
                    all_tracks_measures.append([])
                all_tracks_measures[0].extend(ascii_measures)
                continue

        # Case 4: Guitar Chord-Sheet / Strumming / Chord-Over-Lyrics
        chord_tok_cnt = sum(
            1
            for _, t in ocr_items
            for w_tok in t.split()
            if _is_chord_token(w_tok)
        )
        has_guitar_kw = any(
            kw in " ".join(t.lower() for _, t in ocr_items)
            for kw in ("tuning", "capo", "chords", "strumming", "intro", "verse", "chorus")
        )
        if chord_tok_cnt >= 4 and has_guitar_kw:
            c_measures = _transcribe_chord_sheet(ocr_items, meta)
            if c_measures:
                if not all_tracks_measures:
                    all_tracks_measures.append([])
                all_tracks_measures[0].extend(c_measures)

    if not all_tracks_measures or not any(all_tracks_measures):
        return None

    assert global_meta is not None
    final_title = global_meta["title"] or default_title
    return _build_tab_musicxml(
        all_tracks_measures,
        title=final_title,
        bpm=global_meta["bpm"],
        tuning_midis=global_meta["tuning"],
        capo=global_meta["capo"],
    )
