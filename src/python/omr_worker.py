#!/usr/bin/env python3
"""
Self-contained offline OMR worker for pdf-to-mxml.
Reads rendered grayscale page rasters (.pgm/.png) and optical marks from a temp
directory, runs SegNet + Dewarping + TrOMR + polyphonic/symbolic post-processing,
fuses 8va, pedal, hairpin, and metronome markings, and emits MusicXML 4.0.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ORT_DISABLE_ALL_TELEMETRY", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import homr.simple_logging as sl  # noqa: E402
import homr.staff_parsing as sp  # noqa: E402
from homr.main import ProcessingConfig, detect_staffs_in_image, repair_systems  # noqa: E402
from homr.music_xml_generator import XmlGeneratorArguments  # noqa: E402
from homr.transformer.configs import Config  # noqa: E402
from homr.transformer.vocabulary import EncodedSymbol  # noqa: E402

from postprocess_omr import (  # noqa: E402
    apply_8va_spans_to_xml,
    clean_voice_tokens,
    detect_8va_spans_on_page,
    fuse_optical_directions,
    generate_clean_xml,
    strip_position_and_comment_metadata,
)
from gp5_writer import write_musicxml_to_gp5  # noqa: E402
from tab_recognizer import try_recognize_tab_or_chords  # noqa: E402

# Silence upstream homr progress chatter
sl.eprint = lambda *a, **k: None
for _log_name in ("RapidOCR", "rapidocr"):
    logging.getLogger(_log_name).setLevel(logging.ERROR)


def strip_dark_screenshot_borders_inplace(img: np.ndarray) -> bool:
    """Paint dark outer screenshot/scanner frame bars white in-place (preserving coordinates)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    changed = False
    max_x = max(2, int(round(w * 0.03)))
    max_y = max(2, int(round(h * 0.025)))

    # Left border
    lx = 0
    while lx < max_x and float(np.mean(gray[:, lx] < 110)) > 0.70:
        lx += 1
    if lx > 0:
        img[:, : lx + 1] = 255
        changed = True

    # Right border
    rx = 0
    while rx < max_x and float(np.mean(gray[:, w - 1 - rx] < 110)) > 0.70:
        rx += 1
    if rx > 0:
        img[:, w - rx - 1 :] = 255
        changed = True

    # Top border
    ty = 0
    while ty < max_y and float(np.mean(gray[ty, :] < 110)) > 0.70:
        ty += 1
    if ty > 0:
        img[: ty + 1, :] = 255
        changed = True

    # Bottom border
    by = 0
    while by < max_y and float(np.mean(gray[h - 1 - by, :] < 110)) > 0.70:
        by += 1
    if by > 0:
        img[h - by - 1 :, :] = 255
        changed = True

    return changed


def parse_rust_marks(tsv_path: Path) -> list[dict]:
    if not tsv_path.exists():
        return []
    marks: list[dict] = []
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        marks.append(
            {
                "page": int(parts[0]),
                "staff_top": float(parts[1]),
                "staff_bot": float(parts[2]),
                "space": float(parts[3]),
                "x": float(parts[4]),
                "above": parts[5] == "1",
                "kind": parts[6],
                "extra": parts[7],
            }
        )
    return marks


_METRONOME_OCR_RE = re.compile(r"^[√Jd♩0oOIl1|\s]*=\s*(\d{2,3})\b")
_LEADING_DYN_RE = re.compile(r"^(?:ppp|pp|p|mp|mf|f|ff|fff|sfz|fp)\s+", re.IGNORECASE)

_TEMPO_HEADINGS: dict[str, str] = {
    "grave": "Grave",
    "largo": "Largo",
    "largo e mesto": "Largo e mesto",
    "larghetto": "Larghetto",
    "lento": "Lento",
    "adagio": "Adagio",
    "adagio sostenuto": "Adagio sostenuto",
    "andante": "Andante",
    "andante cantabile": "Andante cantabile",
    "andante con moto": "Andante con moto",
    "andantino": "Andantino",
    "moderato": "Moderato",
    "allegretto": "Allegretto",
    "allegro": "Allegro",
    "allegro moderato": "Allegro moderato",
    "allegro vivace": "Allegro vivace",
    "allegro assai": "Allegro assai",
    "allegro ma non troppo": "Allegro ma non troppo",
    "vivace": "Vivace",
    "presto": "Presto",
    "prestissimo": "Prestissimo",
}

_EXPRESSION_WORDS: dict[str, str] = {
    "sempre legato": "sempre legato",
    "semprelegato": "sempre legato",
    "legato": "legato",
    "espressivo": "espressivo",
    "espfessivo": "espressivo",
    "espresslvo": "espressivo",
    "espress.": "espress.",
    "espr.": "espr.",
    "dolce": "dolce",
    "cantabile": "cantabile",
    "stretto": "stretto",
    "stfetto": "stretto",
    "cresc.": "cresc.",
    "crescendo": "crescendo",
    "dim.": "dim.",
    "dlm.": "dim.",
    "dimin.": "dimin.",
    "diminuendo": "diminuendo",
    "decresc.": "decresc.",
    "smorz.": "smorz.",
    "smmotz.": "smorz.",
    "smotz.": "smorz.",
    "smorzando": "smorzando",
    "morendo": "morendo",
    "perdendosi": "perdendosi",
    "calando": "calando",
    "rit.": "rit.",
    "ritard.": "ritard.",
    "ritardando": "ritardando",
    "rall.": "rall.",
    "rallentando": "rallentando",
    "accel.": "accel.",
    "accelerando": "accelerando",
    "a tempo": "a tempo",
    "rubato": "rubato",
    "sostenuto": "sostenuto",
    "sotto voce": "sotto voce",
    "mezza voce": "mezza voce",
    "leggiero": "leggiero",
    "marcato": "marcato",
    "pesante": "pesante",
    "tranquillo": "tranquillo",
    "agitato": "agitato",
    "appassionato": "appassionato",
    "grazioso": "grazioso",
    "scherzando": "scherzando",
    "con moto": "con moto",
    "con brio": "con brio",
    "con fuoco": "con fuoco",
    "con espressione": "con espressione",
    "piu mosso": "più mosso",
    "più mosso": "più mosso",
    "meno mosso": "meno mosso",
    "poco a poco": "poco a poco",
}

_PED_OCR_RE = re.compile(r"^[prlt][ec][do0]\.?$", re.IGNORECASE)
_RAPIDOCR_READER = None


def _get_rapidocr_reader():
    global _RAPIDOCR_READER
    if _RAPIDOCR_READER is None:
        from rapidocr import RapidOCR

        _RAPIDOCR_READER = RapidOCR()
        for handler in list(logging.root.handlers):
            handler.setLevel(logging.ERROR)
        for name in list(logging.root.manager.loggerDict):
            if "rapidocr" in name.lower():
                logging.getLogger(name).setLevel(logging.ERROR)
    return _RAPIDOCR_READER


def _normalize_title_spacing(txt: str) -> str:
    txt = re.sub(r"\s+", " ", txt).strip()
    # Restore space swallowed across paper-fold creases (e.g. "Prélude inE Minor" -> "Prélude in E Minor")
    txt = re.sub(
        r"\b(?!(?:Mc|Mac)\b)([a-zà-ÿ]{2,})([A-ZÀ-Ý])",
        r"\1 \2",
        txt,
    )
    return txt


def detect_header_title_and_ocr_tempo(
    bgr: np.ndarray,
    top_staff_y: float,
    space: float,
    need_tempo: bool,
) -> tuple[str, int | None, str]:
    """Run RapidOCR strictly above the top staff to extract centered title, blurry BPM, & bold tempo heading."""
    crop_h = int(round(top_staff_y - 0.15 * space))
    if crop_h < max(20, int(round(1.4 * space))):
        return "", None, ""

    reader = _get_rapidocr_reader()

    above = bgr[:crop_h, :]
    pad_t, pad_b, pad_x = 32, 48, 32
    padded = cv2.copyMakeBorder(
        above, pad_t, pad_b, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    res = reader(padded)
    if not res or res.boxes is None or res.txts is None:
        return "", None, ""

    h_img, w_img = bgr.shape[:2]
    gray = cv2.cvtColor(above, cv2.COLOR_BGR2GRAY) if above.ndim == 3 else above

    detected_bpm: int | None = None
    detected_tempo_word = ""
    title_candidates: list[tuple[float, str]] = []

    for box, text in zip(res.boxes, res.txts):
        txt = text.strip()
        if not txt:
            continue
        left = max(0.0, float(min(box[:, 0])) - pad_x)
        right = min(float(w_img), float(max(box[:, 0])) - pad_x)
        top = max(0.0, float(min(box[:, 1])) - pad_t)
        bot = min(float(crop_h), float(max(box[:, 1])) - pad_t)
        bh = bot - top
        cx = 0.5 * (left + right)

        if need_tempo and detected_bpm is None and left < 0.58 * w_img:
            m = _METRONOME_OCR_RE.match(txt)
            if m:
                bpm = int(m[1])
                if 24 <= bpm <= 320:
                    # Confirm optical notehead+stem ink immediately left of or at start of box
                    x_probe0 = max(0, int(round(left - 2.6 * space)))
                    x_probe1 = min(w_img, int(round(left + 0.42 * (right - left))))
                    y_probe0 = max(0, int(round(top - 0.6 * space)))
                    y_probe1 = min(crop_h, int(round(bot + 0.4 * space)))
                    patch = gray[y_probe0:y_probe1, x_probe0:x_probe1]
                    if patch.size > 0 and int(np.sum(patch < 165)) >= max(8, int(0.35 * space * space)):
                        detected_bpm = bpm
                continue

        # Left-aligned bold Italian tempo heading just above System 1 (e.g. "Largo", "Allegro")
        t_clean = re.sub(r"\s+", " ", txt.strip(" .,;:-")).lower()
        if (
            not detected_tempo_word
            and t_clean in _TEMPO_HEADINGS
            and left < 0.45 * w_img
            and bot >= crop_h - 5.5 * space
        ):
            detected_tempo_word = _TEMPO_HEADINGS[t_clean]
            continue

        # Candidate score title: horizontally centered, alphabetic, non-metronome
        alpha_count = sum(ch.isalpha() for ch in txt)
        if (
            "=" not in txt
            and alpha_count >= 3
            and bh >= 1.15 * space
            and abs(cx - 0.5 * w_img) <= 0.18 * w_img
        ):
            centered_score = 1.0 - abs(cx - 0.5 * w_img) / (0.5 * w_img)
            title_candidates.append(
                (centered_score * 0.7 + min(1.0, bh / (3.0 * space)) * 0.3, _normalize_title_spacing(txt))
            )

    best_title = ""
    if title_candidates:
        title_candidates.sort(key=lambda it: it[0], reverse=True)
        best_title = title_candidates[0][1]

    return best_title, detected_bpm, detected_tempo_word


def detect_page_expression_and_ornate_pedals(
    gray_page: np.ndarray,
    bgr_page: np.ndarray,
    p_idx: int,
    page_seg_staves: list[dict],
    existing_marks: list[dict],
) -> list[dict]:
    """Detect italic performance words and ornate/Fraktur Ped. ... * pairs on full score pages."""
    h_img, w_img = gray_page.shape[:2]
    if h_img < 600 or w_img < 500 or not page_seg_staves:
        return []

    reader = _get_rapidocr_reader()
    res = reader(bgr_page)
    if not res or res.boxes is None or res.txts is None:
        return []

    # Group staves by (part_idx, sys_idx) sorted top-to-bottom
    sys_groups: dict[tuple[int, int], list[dict]] = {}
    for st in page_seg_staves:
        sys_groups.setdefault((st["part_idx"], st["sys_idx"]), []).append(st)
    for grp in sys_groups.values():
        grp.sort(key=lambda s: s["top"])
    ordered_systems = sorted(sys_groups.values(), key=lambda g: g[0]["top"])

    extra_marks: list[dict] = []
    ocr_items: list[tuple[float, float, float, float, str, float]] = []
    scores = res.scores if getattr(res, "scores", None) is not None else [1.0] * len(res.txts)
    for box, text, sc in zip(res.boxes, res.txts, scores):
        t = text.strip()
        if not t:
            continue
        x0 = float(min(box[:, 0]))
        x1 = float(max(box[:, 0]))
        y0 = float(min(box[:, 1]))
        y1 = float(max(box[:, 1]))
        ocr_items.append((x0, x1, y0, y1, t, float(sc)))

    first_sys_top = ordered_systems[0][0]["top"]

    # 1. Italic expression / performance markings within or immediately below systems
    for x0, x1, y0, y1, raw_txt, sc in ocr_items:
        cy = 0.5 * (y0 + y1)
        if cy < first_sys_top - 1.2 * ordered_systems[0][0]["space"] or sc < 0.50:
            continue
        txt_body = raw_txt.strip()
        x_mark = x0
        m_dyn = _LEADING_DYN_RE.match(txt_body)
        if m_dyn:
            frac = len(m_dyn.group(0)) / max(1, len(txt_body))
            x_mark = x0 + frac * (x1 - x0)
            txt_body = txt_body[m_dyn.end() :].strip()

        key_norm = re.sub(r"\s+", " ", txt_body.strip(" ,;:-")).lower()
        canon = _EXPRESSION_WORDS.get(key_norm)
        if canon is None and not key_norm.endswith("."):
            canon = _EXPRESSION_WORDS.get(key_norm + ".")
        if canon is None:
            continue

        # Find closest system containing or bordering cy
        best_grp = min(
            ordered_systems,
            key=lambda g: 0.0
            if g[0]["top"] <= cy <= g[-1]["bot"]
            else min(abs(cy - g[0]["top"]), abs(cy - g[-1]["bot"])),
        )
        sp_sys = best_grp[0]["space"]
        if cy < best_grp[0]["top"] - 3.2 * sp_sys or cy > best_grp[-1]["bot"] + 4.5 * sp_sys:
            continue

        if len(best_grp) >= 2:
            u_st, l_st = best_grp[0], best_grp[-1]
            if cy < u_st["top"]:
                target_st, above = u_st, True
            elif cy <= l_st["top"]:
                target_st, above = u_st, False
            else:
                target_st, above = l_st, False
        else:
            target_st = best_grp[0]
            above = cy < target_st["mid_y"]

        extra_marks.append(
            {
                "page": p_idx,
                "staff_top": target_st["top"],
                "staff_bot": target_st["bot"],
                "space": target_st["space"],
                "x": x_mark,
                "above": above,
                "kind": "words",
                "extra": canon,
            }
        )

    # 2. Ornate / Fraktur calligraphic Ped. ... * pairs below Grand-Staff Bass Staves
    for idx_sys, grp in enumerate(ordered_systems):
        bass_st = grp[-1]
        if bass_st["staff_num"] != 2:
            continue
        sp_px = bass_st["space"]
        has_rust_pedal = any(
            mk["page"] == p_idx
            and mk["kind"] == "pedal"
            and mk["extra"].startswith(("start:", "sostenuto:"))
            and abs(0.5 * (mk["staff_top"] + mk["staff_bot"]) - bass_st["mid_y"]) <= 3.5 * sp_px
            for mk in existing_marks
        )
        if has_rust_pedal:
            continue

        y_min = bass_st["bot"] + 0.75 * sp_px
        y_max = min(float(h_img - 4), bass_st["bot"] + 8.8 * sp_px)
        if idx_sys + 1 < len(ordered_systems):
            next_top = ordered_systems[idx_sys + 1][0]["top"]
            y_max = min(y_max, next_top - 0.15 * sp_px)
        if y_max <= y_min + 1.2 * sp_px:
            continue

        ped_cands: list[tuple[float, float, float]] = []
        for x0, x1, y0, y1, raw_txt, sc in ocr_items:
            pcy = 0.5 * (y0 + y1)
            bw, bh = x1 - x0, y1 - y0
            if (
                y_min <= pcy <= y_max
                and bass_st["x0"] - sp_px <= x0 <= bass_st["x1"]
                and 1.8 * sp_px <= bw <= 5.6 * sp_px
                and 1.1 * sp_px <= bh <= 3.9 * sp_px
                and sc >= 0.45
                and _PED_OCR_RE.match(raw_txt.strip())
            ):
                ped_cands.append((x0, x1, pcy))
        if not ped_cands:
            continue
        ped_cands.sort(key=lambda it: it[0])

        zy0 = max(0, int(round(y_min)))
        zy1 = min(h_img, int(round(y_max + 0.6 * sp_px)))
        zx0 = max(0, int(round(bass_st["x0"])))
        zx1 = min(w_img, int(round(bass_st["x1"])))
        if zy1 <= zy0 + 6 or zx1 <= zx0 + 16:
            continue

        strip = gray_page[zy0:zy1, zx0:zx1]
        bw_mask = (strip < 175).astype(np.uint8)
        kx = max(2, int(round(0.42 * sp_px)))
        ky = max(1, int(round(0.20 * sp_px)))
        grouped = cv2.morphologyEx(
            bw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        )
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
        star_cands: list[tuple[float, float]] = []
        for ci in range(1, n_cc):
            cx0, cy0, cw, ch, _ = stats[ci]
            abs_y0 = zy0 + cy0
            if abs_y0 <= bass_st["bot"] + 0.9 * sp_px:
                continue
            if not (1.0 * sp_px <= cw <= 2.45 * sp_px and 1.0 * sp_px <= ch <= 2.45 * sp_px):
                continue
            aspect = cw / float(max(1, ch))
            if not (0.62 <= aspect <= 1.50):
                continue
            raw_ink = int(np.sum(bw_mask[cy0 : cy0 + ch, cx0 : cx0 + cw]))
            if raw_ink / float(max(1, cw * ch)) < 0.34:
                continue
            star_cands.append((zx0 + cx0 + 0.5 * cw, abs_y0 + 0.5 * ch))
        star_cands.sort(key=lambda it: it[0])

        matched_any_pair = False
        used_stars: set[int] = set()
        for pi, (px0, px1, pcy) in enumerate(ped_cands):
            next_px0 = ped_cands[pi + 1][0] if pi + 1 < len(ped_cands) else bass_st["x1"] + 2.0 * sp_px
            min_sx = px0 + 0.65 * (px1 - px0)
            max_sx = min(next_px0 - 0.2 * sp_px, px1 + 28.0 * sp_px)
            best_si: int | None = None
            for si, (sx, sy) in enumerate(star_cands):
                if si in used_stars:
                    continue
                if min_sx <= sx <= max_sx and abs(sy - pcy) <= 1.45 * sp_px:
                    best_si = si
                    break
            if best_si is not None:
                matched_any_pair = True
                used_stars.add(best_si)
                sx_match = star_cands[best_si][0]
                extra_marks.append(
                    {
                        "page": p_idx,
                        "staff_top": bass_st["top"],
                        "staff_bot": bass_st["bot"],
                        "space": sp_px,
                        "x": px0 + 0.58 * (px1 - px0),
                        "above": False,
                        "kind": "pedal",
                        "extra": "start:no:yes",
                    }
                )
                extra_marks.append(
                    {
                        "page": p_idx,
                        "staff_top": bass_st["top"],
                        "staff_bot": bass_st["bot"],
                        "space": sp_px,
                        "x": sx_match,
                        "above": False,
                        "kind": "pedal",
                        "extra": "stop:no:yes",
                    }
                )
        if matched_any_pair:
            existing_marks[:] = [
                mk
                for mk in existing_marks
                if not (
                    mk["page"] == p_idx
                    and mk["kind"] == "pedal"
                    and abs(0.5 * (mk["staff_top"] + mk["staff_bot"]) - bass_st["mid_y"]) <= 3.5 * sp_px
                )
            ]

    return extra_marks


def _load_tab_candidate_pages(
    input_file: str, page_files: list[Path], photo: bool
) -> list[np.ndarray]:
    """Load RGB/BGR pages for tab/chord detection (preferring original color image when single-page)."""
    if input_file and not photo:
        in_path = Path(input_file)
        if in_path.is_file():
            try:
                with in_path.open("rb") as fh:
                    magic = fh.read(5)
                if magic != b"%PDF-":
                    from PIL import Image, ImageOps

                    with Image.open(in_path) as im:
                        if getattr(im, "n_frames", 1) == 1:
                            im_t = ImageOps.exif_transpose(im)
                            if im_t.mode in ("RGBA", "LA") or (
                                im_t.mode == "P" and "transparency" in im_t.info
                            ):
                                rgba = im_t.convert("RGBA")
                                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
                            else:
                                rgb = im_t.convert("RGB")
                            return [cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)]
            except Exception:
                pass

    pages: list[np.ndarray] = []
    for p in page_files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is not None:
            pages.append(bgr)
    return pages


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--meta-out", required=True)
    parser.add_argument("--input-file", default="")
    parser.add_argument("--gp5-output", default="")
    parser.add_argument("--default-title", default="")
    parser.add_argument("--opening-warning", default="")
    parser.add_argument("--photo", action="store_true")
    ns = parser.parse_args()

    work_dir = Path(ns.work_dir)
    page_files = sorted(work_dir.glob("page-*.pgm"))
    if not page_files:
        page_files = sorted(work_dir.glob("page-*.png"))
    if not page_files:
        Path(ns.meta_out).write_text(
            json.dumps({"empty_score": True, "empty_pages": [], "has_explicit_time": True}),
            encoding="utf-8",
        )
        return 2

    # Fast-path auto-detection for Guitar/Bass Tablature (graphical, hybrid, ASCII) & Chord Sheets.
    # Returns None on standard 5-line sheet music so homr runs completely unchanged!
    tab_candidates = _load_tab_candidate_pages(ns.input_file, page_files, ns.photo)
    tab_root = try_recognize_tab_or_chords(tab_candidates, default_title=ns.default_title)
    if tab_root is not None:
        xml_bytes = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(tab_root, encoding="utf-8", xml_declaration=False)
            + b"\n"
        )
        Path(ns.output).write_bytes(xml_bytes)
        if ns.gp5_output:
            write_musicxml_to_gp5(tab_root, ns.gp5_output)
        Path(ns.meta_out).write_text(
            json.dumps(
                {
                    "empty_score": False,
                    "empty_pages": [],
                    "has_explicit_time": True,
                }
            ),
            encoding="utf-8",
        )
        return 0

    # Defer voice cleanup until multi-page voices are stitched
    sp._clean_up_voice = lambda s: s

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
    tcfg = Config()
    tcfg.use_gpu_inference = False
    tcfg.use_coreml_encoder = False

    rust_marks = parse_rust_marks(work_dir / "rust_marks.tsv")
    rust_tempo: int | None = None
    for mk in rust_marks:
        if mk["kind"] == "tempo" and mk["page"] == 0:
            rust_tempo = int(mk["extra"])
            break

    empty_pages: list[int] = []
    pages_voices: list[tuple[int, list[list[EncodedSymbol]]]] = []
    seg_staves_by_page: dict[int, list[dict]] = {}
    spans_8va_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    detected_title = ""
    ocr_tempo: int | None = None
    detected_tempo_word = ""

    for p_idx, page_path in enumerate(page_files):
        bgr = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
        if bgr is None:
            empty_pages.append(p_idx + 1)
            continue

        # Strip dark outer screenshot borders if present; rewrite cleaned PNG/PGM for homr
        clean_path = page_path
        if strip_dark_screenshot_borders_inplace(bgr):
            clean_path = work_dir / f"clean-{p_idx:04d}.png"
            cv2.imwrite(str(clean_path), bgr)

        try:
            multi_staffs, proc_img, dbg, _, _, to_in = detect_staffs_in_image(str(clean_path), cfg)
            multi_staffs = repair_systems(dbg, multi_staffs)
            v_list = sp.parse_staffs(dbg, multi_staffs, proc_img, tcfg, page_to_input_image=to_in)
        except Exception as exc:
            msg = str(exc)
            if "No staffs found" in msg or "No noteheads or clefs found" in msg:
                empty_pages.append(p_idx + 1)
                continue
            raise

        has_notes_or_rests = any(
            s.rhythm.startswith(("note", "rest")) or s.rhythm == "measureRest"
            for v in v_list
            for s in v
        )
        if not v_list or not has_notes_or_rests:
            empty_pages.append(p_idx + 1)
            continue

        for v in v_list:
            for sym in v:
                sym.page_index = p_idx  # type: ignore[attr-defined]
        pages_voices.append((p_idx, v_list))

        # Extract 5-line SegNet staff geometry in original page coordinates
        page_seg_staves: list[dict] = []
        top_staves_for_8va: list[tuple[float, float, float, float, float]] = []
        for sys_i, row in enumerate(multi_staffs):
            for part_i, st_obj in enumerate(row.staffs):
                st_mapped = st_obj.transform_coordinates(to_in)
                bar_xs = [
                    float(b.center[0])
                    for b in getattr(st_mapped, "symbols", [])
                    if type(b).__name__ == "BarLine"
                ]
                if st_obj.is_grandstaff:
                    split_pair = st_obj.split()
                    if split_pair is not None:
                        u_st = split_pair[0].transform_coordinates(to_in)
                        l_st = split_pair[1].transform_coordinates(to_in)
                        for s_num, sub_st in ((1, u_st), (2, l_st)):
                            sp_px = max(4.0, float(sub_st.max_y - sub_st.min_y) / 4.0)
                            entry = {
                                "sys_idx": sys_i,
                                "part_idx": part_i,
                                "staff_num": s_num,
                                "x0": float(sub_st.min_x),
                                "x1": float(sub_st.max_x),
                                "top": float(sub_st.min_y),
                                "bot": float(sub_st.max_y),
                                "mid_y": 0.5 * float(sub_st.min_y + sub_st.max_y),
                                "space": sp_px,
                                "bar_xs": bar_xs,
                            }
                            page_seg_staves.append(entry)
                            if part_i == 0 and s_num == 1:
                                top_staves_for_8va.append(
                                    (entry["x0"], entry["x1"], entry["top"], entry["bot"], sp_px)
                                )
                        continue
                sp_px = max(4.0, float(st_mapped.max_y - st_mapped.min_y) / 4.0)
                entry = {
                    "sys_idx": sys_i,
                    "part_idx": part_i,
                    "staff_num": 1,
                    "x0": float(st_mapped.min_x),
                    "x1": float(st_mapped.max_x),
                    "top": float(st_mapped.min_y),
                    "bot": float(st_mapped.max_y),
                    "mid_y": 0.5 * float(st_mapped.min_y + st_mapped.max_y),
                    "space": sp_px,
                    "bar_xs": bar_xs,
                }
                page_seg_staves.append(entry)
                if part_i == 0:
                    top_staves_for_8va.append(
                        (entry["x0"], entry["x1"], entry["top"], entry["bot"], sp_px)
                    )

        seg_staves_by_page[p_idx] = page_seg_staves
        gray_page = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        spans_8va_by_page[p_idx] = detect_8va_spans_on_page(gray_page, top_staves_for_8va)

        if len(pages_voices) == 1 and top_staves_for_8va:
            first_top = top_staves_for_8va[0]
            detected_title, ocr_tempo, detected_tempo_word = detect_header_title_and_ocr_tempo(
                bgr,
                top_staff_y=first_top[2],
                space=first_top[4],
                need_tempo=(rust_tempo is None),
            )
        rust_marks.extend(
            detect_page_expression_and_ornate_pedals(
                gray_page, bgr, p_idx, page_seg_staves, rust_marks
            )
        )

    if not pages_voices:
        # Rescue pass: if homr found zero 5-line clefs/notes, try OCR-forced tab/chord recognition
        # (covers unusual cropped 4/5-line or proportional-font ASCII tabs & chord sheets).
        rescue_root = try_recognize_tab_or_chords(
            tab_candidates, default_title=ns.default_title, force_ocr_fallback=True
        )
        if rescue_root is not None:
            xml_bytes = (
                b'<?xml version="1.0" encoding="UTF-8"?>\n'
                + ET.tostring(rescue_root, encoding="utf-8", xml_declaration=False)
                + b"\n"
            )
            Path(ns.output).write_bytes(xml_bytes)
            if ns.gp5_output:
                write_musicxml_to_gp5(rescue_root, ns.gp5_output)
            Path(ns.meta_out).write_text(
                json.dumps(
                    {
                        "empty_score": False,
                        "empty_pages": [],
                        "has_explicit_time": True,
                    }
                ),
                encoding="utf-8",
            )
            return 0

        Path(ns.meta_out).write_text(
            json.dumps(
                {"empty_score": True, "empty_pages": empty_pages, "has_explicit_time": True}
            ),
            encoding="utf-8",
        )
        return 2

    # Stitch voices across pages
    part_counts = {len(v_list) for _, v_list in pages_voices}
    n_parts = max(part_counts)
    combined_voices: list[list[EncodedSymbol]] = [[] for _ in range(n_parts)]
    for seq_i, (_, v_list) in enumerate(pages_voices):
        for vi in range(min(n_parts, len(v_list))):
            if seq_i > 0 and combined_voices[vi]:
                # Replace trailing newline of previous page with explicit page-break newline
                if combined_voices[vi][-1].rhythm == "newline":
                    combined_voices[vi][-1].is_page_break = True  # type: ignore[attr-defined]
                else:
                    pb = EncodedSymbol("newline")
                    pb.is_page_break = True  # type: ignore[attr-defined]
                    combined_voices[vi].append(pb)
            combined_voices[vi].extend(v_list[vi])

    cleaned_voices = [clean_voice_tokens(v) for v in combined_voices]

    has_explicit_time = any(
        s.rhythm.startswith("timeSignature") for voice in cleaned_voices for s in voice
    )
    rec_warnings: list[str] = []
    if not has_explicit_time and ns.opening_warning:
        rec_warnings.append(ns.opening_warning)

    final_bpm = rust_tempo if rust_tempo is not None else ocr_tempo
    xml_args = XmlGeneratorArguments(metronome=final_bpm, tempo=final_bpm)
    final_title = detected_title if detected_title else ns.default_title

    root, _ = generate_clean_xml(
        xml_args,
        cleaned_voices,
        title=final_title,
        keep_imgpos=True,
        allow_missing_meter=True,
        recognition_warnings=rec_warnings,
    )

    if detected_tempo_word:
        first_part = root.find("part")
        first_m = first_part.find("measure") if first_part is not None else None
        if first_m is not None:
            has_two = (
                first_m.find("attributes/staves") is not None
                and (first_m.findtext("attributes/staves") or "1") == "2"
            )
            td_el = ET.Element("direction", placement="above")
            tdt_el = ET.SubElement(td_el, "direction-type")
            tw_el = ET.SubElement(
                tdt_el, "words", attrib={"font-weight": "bold", "default-y": "25"}
            )
            tw_el.text = detected_tempo_word
            if has_two:
                ET.SubElement(td_el, "staff").text = "1"
            ins_idx = 0
            for idx_c, ch in enumerate(list(first_m)):
                if ch.tag in ("print", "attributes") or (
                    ch.tag == "barline" and ch.get("location") == "left"
                ):
                    ins_idx = idx_c + 1
                else:
                    break
            first_m.insert(ins_idx, td_el)

    apply_8va_spans_to_xml(root, spans_8va_by_page)
    fuse_optical_directions(root, seg_staves_by_page, rust_marks)
    strip_position_and_comment_metadata(root, strip_comments=True)

    xml_bytes = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        + ET.tostring(root, encoding="utf-8", xml_declaration=False)
        + b"\n"
    )
    Path(ns.output).write_bytes(xml_bytes)
    if ns.gp5_output:
        write_musicxml_to_gp5(root, ns.gp5_output)

    Path(ns.meta_out).write_text(
        json.dumps(
            {
                "empty_score": False,
                "empty_pages": empty_pages,
                "has_explicit_time": has_explicit_time,
            }
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
