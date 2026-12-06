"""
High-accuracy symbolic & polyphonic post-processing for homr TrOMR token streams,
multi-page stitching, 8va octave-shift recognition, optical direction fusion,
and MusicXML 4.0 generation.

All rules are general music-notation constraints (token grammar validity, meter
conservation, polyphonic tie continuity, inter-slice voice synchronization,
unmarked mixed triplets, left-repeat barline placement, double-stemmed cross-staff
runs, hollow-interior duration reconciliation, ascending chord pitch order, and
optical 8va / pedal / hairpin / metronome fusion).
"""
from __future__ import annotations

import bisect
import copy
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction

import cv2
import numpy as np
from homr.music_xml_generator import (
    LIFT_TO_ALTER,
    _POSITION_ATTRIBUTE,
    ConversionState,
    GroupClock,
    SymbolChord,
    XmlGeneratorArguments,
    add_stems,
    add_tuplet_start_stop,
    build_articulations,
    build_backup,
    build_barline_ending,
    build_barline_style,
    build_clef,
    build_defaults,
    build_dynamic,
    build_forward,
    build_key,
    build_measure_rest,
    build_multi_measure_rest,
    build_or_get_attributes,
    build_or_get_barline,
    build_part_list,
    build_repeat,
    build_slurs,
    build_time_signature,
    build_work,
    convert_ties,
    find_common_division,
    get_part_id,
    get_staff,
    get_xml_voice,
    group_into_chords,
    rebalance_measure_voices,
    split_mixed_chords,
)
from homr.transformer.vocabulary import (
    EncodedSymbol,
    _flatten_chords,
    _group_into_chords,
    _only_keep_lower_staff_if_there_is_a_clef,
    _remove_duplicated_piches,
    _remove_redudant_clefs_keys_and_time_signatures,
    empty,
    is_lower_position,
    nonote,
)
from homr.triplet_restoration import restore_unmarked_triplets

DUR_TO_KERN = {
    Fraction(1, 1): "1",
    Fraction(3, 4): "2.",
    Fraction(1, 2): "2",
    Fraction(3, 8): "4.",
    Fraction(1, 4): "4",
    Fraction(3, 16): "8.",
    Fraction(1, 8): "8",
    Fraction(3, 32): "16.",
    Fraction(1, 16): "16",
    Fraction(1, 32): "32",
}

DURATION_NAMES = {
    0: "breve",
    1: "whole",
    2: "half",
    4: "quarter",
    8: "eighth",
    16: "16th",
    32: "32nd",
    64: "64th",
    128: "128th",
}

STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _midi_key(sym: EncodedSymbol) -> tuple[int, int]:
    """Sort key for canonical ascending pitch order inside simultaneous chords."""
    p = sym.pitch
    if len(p) >= 2 and p[0] in STEP_SEMITONES and p[1:].lstrip("-").isdigit():
        step_semi = STEP_SEMITONES[p[0]]
        octave = int(p[1:])
        alter = LIFT_TO_ALTER.get(sym.lift, 0) if sym.lift not in (empty, nonote) else 0
        return (octave * 12 + step_semi + alter, step_semi)
    return (999, 0)


def _copy_sym(s: EncodedSymbol) -> EncodedSymbol:
    cp = copy.copy(s)
    if hasattr(s, "page_index"):
        cp.page_index = s.page_index  # type: ignore[attr-defined]
    if hasattr(s, "is_page_break"):
        cp.is_page_break = s.is_page_break  # type: ignore[attr-defined]
    return cp


def _set_sym_dur(s: EncodedSymbol, frac: Fraction) -> EncodedSymbol | None:
    kern = DUR_TO_KERN.get(frac)
    if kern is None:
        return None
    kind = "rest" if s.rhythm.startswith("rest") else "note"
    cp = _copy_sym(s)
    cp.rhythm = f"{kind}_{kern}"
    cp._duration = None
    if kind == "rest":
        cp.pitch = empty
        cp.lift = empty
        cp.articulation = empty
        cp.slur = empty
    return cp


def _is_barline_tok(rhythm: str) -> bool:
    return "barline" in rhythm or "repeat" in rhythm


def _has_valid_pitch(s: EncodedSymbol) -> bool:
    return len(s.pitch) >= 2 and s.pitch[0] in STEP_SEMITONES and s.pitch[1:].lstrip("-").isdigit()


def sanitize_chords(chords: list[list[EncodedSymbol]]) -> list[list[EncodedSymbol]]:
    """Clean malformed raw transformer tokens (pitchless notes and unpositioned rests)."""
    has_lower = any(is_lower_position(s.position) for ch in chords for s in ch)
    cleaned: list[list[EncodedSymbol]] = []
    for ch in chords:
        valid_timed = [
            s
            for s in ch
            if (
                s.rhythm.startswith("rest")
                or (s.rhythm.startswith("note") and _has_valid_pitch(s))
            )
        ]
        present_positions = {
            s.position for s in valid_timed if s.position not in (nonote, empty, "")
        }
        new_ch: list[EncodedSymbol] = []
        for s in ch:
            cp = _copy_sym(s)
            if cp.rhythm.startswith("note") and not _has_valid_pitch(cp):
                if not valid_timed and "_" in cp.rhythm:
                    cp.rhythm = "rest_" + cp.rhythm.split("_", 1)[1]
                    cp._duration = None
                    cp.pitch = empty
                    cp.lift = empty
                    cp.articulation = empty
                    cp.slur = empty
                    if cp.position in (nonote, empty, ""):
                        cp.position = "upper"
                    new_ch.append(cp)
                continue
            if cp.rhythm.startswith("rest"):
                cp.pitch = empty
                cp.lift = empty
                cp.articulation = "fermata" if "fermata" in cp.articulation else empty
                cp.slur = empty
                if cp.position in (nonote, empty, ""):
                    if "upper" not in present_positions:
                        cp.position = "upper"
                        present_positions.add("upper")
                    elif has_lower and "lower" not in present_positions:
                        cp.position = "lower"
                        present_positions.add("lower")
                    else:
                        continue
            elif cp.rhythm.startswith("note"):
                if cp.lift == nonote:
                    cp.lift = empty
                if cp.articulation == nonote:
                    cp.articulation = empty
                if cp.slur == nonote:
                    cp.slur = empty
                if cp.position in (nonote, empty, ""):
                    cp.position = "upper"
            new_ch.append(cp)
        if new_ch:
            cleaned.append(new_ch)
    return cleaned


def _measure_clock_length_and_breaks(
    measure_chords: list[list[EncodedSymbol]],
) -> tuple[Fraction, int]:
    """Compute true polyphonic measure length and voice-break count via GroupClock."""
    clock = Fraction(0)
    sounding: list[Fraction] = []
    voice_free: dict[str, Fraction] = {}
    breaks = 0
    for chord in measure_chords:
        timed = [
            s
            for s in chord
            if s.rhythm.startswith(("note", "rest")) and s.get_duration().fraction > 0
        ]
        if not timed:
            continue
        free = max((voice_free.get(s.position, Fraction(0)) for s in timed), default=Fraction(0))
        if free > clock:
            clock = free
            sounding = [e for e in sounding if e > clock]
        for s in timed:
            prev_end = voice_free.get(s.position)
            if prev_end is not None and prev_end != clock:
                breaks += 1
        shortest: dict[str, Fraction] = {}
        for s in timed:
            d = s.get_duration().fraction
            shortest[s.position] = min(d, shortest.get(s.position, d))
        for pos, d in shortest.items():
            voice_free[pos] = clock + d
        durs = [s.get_duration().fraction for s in timed]
        sounding.extend(clock + d for d in durs)
        nxt = min((e for e in sounding if e > clock), default=clock)
        clock = nxt
        sounding = [e for e in sounding if e > clock]
    max_end = max(voice_free.values(), default=Fraction(0))
    for end in voice_free.values():
        if end != max_end:
            breaks += 1
    return max_end, breaks


def _split_chords_into_measures(
    chords: list[list[EncodedSymbol]],
) -> list[list[list[EncodedSymbol]]]:
    measures: list[list[list[EncodedSymbol]]] = []
    cur: list[list[EncodedSymbol]] = []
    for ch in chords:
        cur.append(ch)
        if ch and _is_barline_tok(ch[0].rhythm):
            measures.append(cur)
            cur = []
    if cur:
        measures.append(cur)
    return measures


def _modal_fraction(values: list[Fraction]) -> Fraction:
    if not values:
        return Fraction(1, 1)
    counts = Counter(values)
    top_count = counts.most_common(1)[0][1]
    tied = sorted(v for v, c in counts.items() if c == top_count)
    return tied[len(tied) // 2]


def _infer_measure_meters(measures: list[list[list[EncodedSymbol]]]) -> list[Fraction]:
    """Infer active meter (in whole-note fractions) per measure from timeSignature tokens & mode."""
    explicit_denom: dict[int, int] = {}
    for idx, m in enumerate(measures):
        for ch in m:
            for s in ch:
                if s.rhythm.startswith("timeSignature/"):
                    explicit_denom[idx] = int(s.rhythm.split("/")[1])

    seg_starts = sorted(set([0] + list(explicit_denom.keys())))
    seg_starts.append(len(measures))
    meters = [Fraction(1, 1)] * len(measures)

    for k in range(len(seg_starts) - 1):
        a, b = seg_starts[k], seg_starts[k + 1]
        denom = explicit_denom.get(a)
        lengths = []
        for m in measures[a:b]:
            ln, _ = _measure_clock_length_and_breaks(m)
            if ln > 0:
                lengths.append(ln)
        if lengths:
            modal_len = _modal_fraction(lengths)
            if denom is not None:
                num = round(float(modal_len * denom))
                if num >= 1 and abs(Fraction(num, denom) - modal_len) <= Fraction(1, 8):
                    modal_len = Fraction(num, denom)
        else:
            modal_len = Fraction(4, denom) if denom else Fraction(1, 1)
        for idx in range(a, b):
            meters[idx] = modal_len
    return meters


def fix_tuplets_smart(chords: list[list[EncodedSymbol]]) -> list[list[EncodedSymbol]]:
    """Only strip over-eager tuplets when removing them brings polyphonic measure length closer to meter."""
    measures = _split_chords_into_measures(chords)
    meters = _infer_measure_meters(measures)
    out: list[list[EncodedSymbol]] = []
    for m, target in zip(measures, meters):
        has_tup = any(s.is_tuplet() for ch in m for s in ch)
        if not has_tup:
            out.extend(m)
            continue
        len_with, brk_with = _measure_clock_length_and_breaks(m)
        m_no = []
        for ch in m:
            ch_no = []
            for s in ch:
                ns = s.remove_tuplet()
                if hasattr(s, "page_index"):
                    ns.page_index = s.page_index  # type: ignore[attr-defined]
                ch_no.append(ns)
            m_no.append(ch_no)
        len_no, brk_no = _measure_clock_length_and_breaks(m_no)
        err_with = abs(len_with - target)
        err_no = abs(len_no - target)
        if err_no < err_with or (err_no == err_with and brk_no < brk_with):
            out.extend(m_no)
        else:
            out.extend(m)
    return out


def restore_mixed_triplets(chords: list[list[EncodedSymbol]]) -> list[list[EncodedSymbol]]:
    """Restore unmarked mixed triplets (e.g. quarter+eighth = 3 eighths -> 1 beat) when exact meter results."""
    measures = _split_chords_into_measures(chords)
    meters = _infer_measure_meters(measures)
    plain_re = re.compile(r"^(note|rest)_(2|4|8|16|32)$")

    def to_triplet_sym(s: EncodedSymbol) -> EncodedSymbol:
        m = plain_re.match(s.rhythm)
        if not m:
            return s
        cp = _copy_sym(s)
        cp.rhythm = f"{m[1]}_{int(m[2]) * 3 // 2}"
        cp._duration = None
        return cp

    out: list[list[EncodedSymbol]] = []
    for m, target in zip(measures, meters):
        cur_len, cur_brk = _measure_clock_length_and_breaks(m)
        if cur_len <= target:
            out.extend(m)
            continue

        voices = sorted(
            {s.position for ch in m for s in ch if s.rhythm.startswith(("note", "rest"))}
        )
        best_m = m
        best_key = (abs(cur_len - target), cur_brk)

        for v in voices:
            v_locs: list[tuple[int, Fraction]] = []
            for ci, ch in enumerate(m):
                v_syms = [
                    s for s in ch if s.position == v and s.rhythm.startswith(("note", "rest"))
                ]
                if not v_syms:
                    continue
                if all(plain_re.match(s.rhythm) for s in v_syms):
                    d = v_syms[0].get_duration().fraction
                    if all(s.get_duration().fraction == d for s in v_syms):
                        v_locs.append((ci, d))
                        continue
                v_locs.append((-1, Fraction(-1)))

            spans: list[tuple[int, int, list[int]]] = []
            for i in range(len(v_locs)):
                if v_locs[i][0] < 0:
                    continue
                for span_len in (2, 3):
                    if i + span_len > len(v_locs):
                        continue
                    sub = v_locs[i : i + span_len]
                    if any(x[0] < 0 for x in sub):
                        continue
                    d_sum = sum((x[1] for x in sub), Fraction(0))
                    for denom in (4, 8, 16, 32):
                        if d_sum == Fraction(3, denom):
                            spans.append((i, i + span_len, [x[0] for x in sub]))
                            break

            candidates: list[list[int]] = [sp[2] for sp in spans]
            for idx1 in range(len(spans)):
                for idx2 in range(idx1 + 1, len(spans)):
                    if spans[idx2][0] >= spans[idx1][1]:
                        candidates.append(spans[idx1][2] + spans[idx2][2])

            for c_indices in candidates:
                c_set = set(c_indices)
                trial = [
                    [to_triplet_sym(s) if s.position == v else s for s in ch]
                    if ci in c_set
                    else ch
                    for ci, ch in enumerate(m)
                ]
                t_len, t_brk = _measure_clock_length_and_breaks(trial)
                key = (abs(t_len - target), t_brk)
                if t_len == target and key < best_key:
                    best_key = key
                    best_m = trial

        out.extend(best_m)
    return out


def repair_polyphonic_ties_and_runs(chords: list[list[EncodedSymbol]]) -> list[list[EncodedSymbol]]:
    """Repair polyphonic tied-slice alignment, 2-bar merges, double-stemmed runs, and hollow-note overlengths."""
    measures = _split_chords_into_measures(chords)
    meters = _infer_measure_meters(measures)

    halve_map = {
        "note_1": Fraction(1, 2),
        "note_2.": Fraction(3, 8),
        "note_2": Fraction(1, 4),
    }

    out: list[list[EncodedSymbol]] = []
    for m, target in zip(measures, meters):
        m_work = [[_copy_sym(s) for s in ch] for ch in m]

        voice_sums: Counter[str] = Counter()
        for ch in m_work:
            for s in ch:
                if s.rhythm.startswith("note"):
                    voice_sums[s.position] += s.get_duration().fraction
        is_two_bar_merge = (
            target > 0 and max(voice_sums.values(), default=Fraction(0)) >= target * Fraction(7, 4)
        )
        goal_len = 2 * target if is_two_bar_merge else target

        # --- Pass A: Polyphonic tie-continuity across intermediate slices in another voice ---
        changed = True
        while changed:
            changed = False
            for i in range(len(m_work)):
                for si, sa in enumerate(m_work[i]):
                    if not sa.rhythm.startswith("note") or "slurStart" not in sa.slur:
                        continue
                    v_tie = sa.position
                    j = None
                    for k in range(i + 1, len(m_work)):
                        if any(
                            s.position == v_tie and s.rhythm.startswith(("note", "rest"))
                            for s in m_work[k]
                        ):
                            j = k
                            break
                    if j is None or j <= i + 1:
                        continue
                    sb_list = [
                        s for s in m_work[j] if s.position == v_tie and s.rhythm.startswith("note")
                    ]
                    if not sb_list or sb_list[0].pitch != sa.pitch or sb_list[0].lift != sa.lift:
                        continue
                    mid_voices = {
                        s.position
                        for k in range(i + 1, j)
                        for s in m_work[k]
                        if s.rhythm.startswith(("note", "rest"))
                    }
                    if len(mid_voices) != 1 or v_tie in mid_voices:
                        continue
                    v_other = next(iter(mid_voices))
                    mid_durs = [
                        min(
                            s.get_duration().fraction
                            for s in m_work[k]
                            if s.position == v_other and s.rhythm.startswith(("note", "rest"))
                        )
                        for k in range(i + 1, j)
                    ]
                    d_mid = sum(mid_durs, Fraction(0))
                    g_min = min(mid_durs)

                    prev_loc = None
                    for k in range(i, -1, -1):
                        found_in_k = None
                        for rsi, rs in enumerate(m_work[k]):
                            if rs.position == v_other and rs.rhythm.startswith(("note", "rest")):
                                found_in_k = (k, rsi, rs)
                                break
                        if found_in_k is not None:
                            prev_loc = found_in_k
                            break
                    if prev_loc is None:
                        continue
                    rk, rsi, rs = prev_loc
                    vtie_before = sum(
                        (
                            s.get_duration().fraction
                            for k in range(rk, i)
                            for s in m_work[k]
                            if s.position == v_tie and s.rhythm.startswith(("note", "rest"))
                        ),
                        Fraction(0),
                    )
                    gap_lead = (
                        g_min
                        if (
                            rs.get_duration().fraction > vtie_before + g_min
                            or sa.get_duration().fraction <= d_mid
                        )
                        else max(g_min, sa.get_duration().fraction - d_mid)
                    )
                    needed_prev = vtie_before + gap_lead
                    needed_sa = gap_lead + d_mid

                    if (
                        rs.get_duration().fraction != needed_prev
                        or sa.get_duration().fraction != needed_sa
                    ):
                        new_rs = _set_sym_dur(rs, needed_prev)
                        new_sa = _set_sym_dur(sa, needed_sa)
                        if new_rs is not None and new_sa is not None:
                            trial = [[_copy_sym(x) for x in ch] for ch in m_work]
                            trial[rk][rsi] = new_rs
                            trial[i][si] = new_sa
                            t_len, t_brk = _measure_clock_length_and_breaks(trial)
                            old_len, old_brk = _measure_clock_length_and_breaks(m_work)
                            if (abs(t_len - goal_len), t_brk) < (abs(old_len - goal_len), old_brk):
                                m_work = trial
                                changed = True
                                break
                if changed:
                    break

        # --- Pass B: Split merged 2-bar measure if length == 2 * target ---
        cur_len, _ = _measure_clock_length_and_breaks(m_work)
        if target > 0 and cur_len == 2 * target:
            clock = Fraction(0)
            sounding: list[Fraction] = []
            voice_free: dict[str, Fraction] = {}
            split_at = None
            for ci, ch in enumerate(m_work):
                timed = [
                    s
                    for s in ch
                    if s.rhythm.startswith(("note", "rest")) and s.get_duration().fraction > 0
                ]
                if not timed:
                    continue
                free = max(
                    (voice_free.get(s.position, Fraction(0)) for s in timed), default=Fraction(0)
                )
                if free > clock:
                    clock = free
                    sounding = [e for e in sounding if e > clock]
                if clock == target and all(v <= target for v in voice_free.values()):
                    split_at = ci
                    break
                for s in timed:
                    voice_free[s.position] = clock + s.get_duration().fraction
                    sounding.append(clock + s.get_duration().fraction)
                clock = min((e for e in sounding if e > clock), default=clock)
                sounding = [e for e in sounding if e > clock]
            if split_at is not None:
                out.extend(m_work[:split_at] + [[EncodedSymbol("barline")]])
                out.extend(m_work[split_at:])
                continue

        # --- Pass C: Double-stemmed cross-staff run (1 note of 2*d + (N-1) notes of d == target + d) ---
        cur_len, _ = _measure_clock_length_and_breaks(m_work)
        if cur_len > target:
            excess = cur_len - target
            timed_chords = [
                (
                    ci,
                    [
                        s
                        for s in ch
                        if s.rhythm.startswith(("note", "rest")) and s.get_duration().fraction > 0
                    ],
                )
                for ci, ch in enumerate(m_work)
            ]
            timed_chords = [(ci, syms) for ci, syms in timed_chords if syms]
            if len(timed_chords) >= 4 and all(len(syms) == 1 for _, syms in timed_chords):
                durs = [syms[0].get_duration().fraction for _, syms in timed_chords]
                if durs[0] == 2 * excess and all(d == excess for d in durs[1:]):
                    new_s0 = _set_sym_dur(timed_chords[0][1][0], excess)
                    if new_s0 is not None:
                        ci0 = timed_chords[0][0]
                        for idx_s, s in enumerate(m_work[ci0]):
                            if s is timed_chords[0][1][0]:
                                m_work[ci0][idx_s] = new_s0
                                break

        # --- Pass D: Symmetric hollow-interior overlong note reconciliation across voices ---
        cur_len, cur_brk = _measure_clock_length_and_breaks(m_work)
        if cur_len > target and cur_brk > 0:
            voices = sorted(
                {s.position for ch in m_work for s in ch if s.rhythm.startswith(("note", "rest"))}
            )
            voice_durs = {
                v: sum(
                    (
                        s.get_duration().fraction
                        for ch in m_work
                        for s in ch
                        if s.position == v and s.rhythm.startswith(("note", "rest"))
                    ),
                    Fraction(0),
                )
                for v in voices
            }
            if any(d == target for d in voice_durs.values()):
                trial = [[_copy_sym(s) for s in ch] for ch in m_work]
                for v in voices:
                    if voice_durs[v] <= target:
                        continue
                    for ci, ch in enumerate(trial):
                        for si, s in enumerate(ch):
                            if s.position == v and s.rhythm in halve_map:
                                t_len, _ = _measure_clock_length_and_breaks(trial)
                                if t_len <= target:
                                    break
                                new_frac = halve_map[s.rhythm]
                                save = s.get_duration().fraction - new_frac
                                if save <= t_len - target:
                                    ns = _set_sym_dur(s, new_frac)
                                    if ns is not None:
                                        trial[ci][si] = ns
                t_len, t_brk = _measure_clock_length_and_breaks(trial)
                if t_len == target and t_brk == 0:
                    m_work = trial

        out.extend(m_work)
    return out


def _preserve_page_attrs(
    before: list[EncodedSymbol], after: list[EncodedSymbol]
) -> list[EncodedSymbol]:
    if len(before) == len(after):
        for b, a in zip(before, after):
            if hasattr(b, "page_index") and not hasattr(a, "page_index"):
                a.page_index = b.page_index  # type: ignore[attr-defined]
            if hasattr(b, "is_page_break") and not hasattr(a, "is_page_break"):
                a.is_page_break = b.is_page_break  # type: ignore[attr-defined]
    return after


def clean_voice_tokens(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Enhanced replacement for homr's _clean_up_voice."""
    chords = _group_into_chords(symbols)
    chords = sanitize_chords(chords)
    chords = fix_tuplets_smart(chords)
    chords = _only_keep_lower_staff_if_there_is_a_clef(chords)
    chords = [_remove_duplicated_piches(c) for c in chords]
    chords = _remove_redudant_clefs_keys_and_time_signatures(chords)
    chords = repair_polyphonic_ties_and_runs(chords)
    flat = _flatten_chords(chords)
    flat_restored = _preserve_page_attrs(flat, restore_unmarked_triplets(flat))
    chords2 = _group_into_chords(flat_restored)
    chords2 = restore_mixed_triplets(chords2)
    chords2 = repair_polyphonic_ties_and_runs(chords2)
    return _flatten_chords(chords2)


def find_division_and_nominators_smart(
    voice: list[SymbolChord],
) -> tuple[int, list[Fraction]]:
    """Polyphony-aware division and measure-length estimator using GroupClock + modal Fraction."""
    durations: list[Fraction] = [Fraction(1, 4)]
    segments: list[list[Fraction]] = [[]]
    has_time_signature = False
    cur_measure_chords: list[list[EncodedSymbol]] = []

    def flush_measure() -> None:
        nonlocal cur_measure_chords
        if not cur_measure_chords:
            return
        m_len, _ = _measure_clock_length_and_breaks(cur_measure_chords)
        if m_len > Fraction(0):
            segments[-1].append(m_len)
        cur_measure_chords = []

    for chord in voice:
        if chord.symbols and chord.symbols[0].rhythm.startswith("timeSignature"):
            flush_measure()
            if has_time_signature:
                segments.append([])
            has_time_signature = True
        elif chord.is_barline():
            flush_measure()
        else:
            for symbol in chord.symbols:
                if symbol.rhythm.startswith(("note", "rest")):
                    frac = symbol.get_duration().fraction
                    if frac > Fraction(0):
                        durations.append(frac)
            if any(s.rhythm.startswith(("note", "rest")) for s in chord.symbols):
                cur_measure_chords.append(chord.symbols)

    flush_measure()

    all_measures = [d for segment in segments for d in segment]
    if not all_measures:
        return find_common_division(durations), [Fraction(1, 1)] * len(segments)

    nominators: list[Fraction] = []
    following: Fraction = _modal_fraction(all_measures)
    for segment in reversed(segments):
        if segment:
            following = _modal_fraction(segment)
        nominators.append(following)
    nominators.reverse()

    return find_common_division(durations), nominators


def _build_image_position_with_page(xml: ET.Element, symbol: EncodedSymbol) -> None:
    if symbol.image_coordinates is None:
        return
    x, y = symbol.image_coordinates
    page_idx = getattr(symbol, "page_index", 0)
    xml.append(ET.Comment(f" imgpos: {page_idx}, {round(x)}, {round(y)} "))


def _build_note_or_rest_sorted(
    model_note: EncodedSymbol,
    rhythmic_layer: int,
    is_chord: bool,
    state: ConversionState,
    tuplet_mark: str,
) -> ET.Element:
    note = ET.Element("note")
    if is_chord:
        ET.SubElement(note, "chord")
    model_pitch = model_note.pitch
    model_duration = model_note.get_duration()

    if "G" in model_note.rhythm:
        if model_duration.kern == 8:
            ET.SubElement(note, "grace", slash="yes")
        else:
            ET.SubElement(note, "grace")

    if model_pitch in (empty, nonote) or not _has_valid_pitch(model_note):
        if model_duration.fraction.numerator == 0:
            ET.SubElement(note, "rest", measure="yes")
        else:
            ET.SubElement(note, "rest")
    else:
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = model_pitch[0]
        ET.SubElement(pitch, "octave").text = model_pitch[1:]
        if model_note.lift not in (empty, nonote):
            ET.SubElement(pitch, "alter").text = str(LIFT_TO_ALTER[model_note.lift])

    if "G" in model_note.rhythm:
        base_duration = model_duration.kern
        ET.SubElement(note, "type").text = DURATION_NAMES[base_duration]
    elif model_duration.fraction.numerator > 0:
        base_duration = 1 if model_duration.kern == 0 else model_duration.kern
        ET.SubElement(note, "duration").text = str(
            max(1, int(model_duration.fraction * state.division))
        )
        ET.SubElement(note, "type").text = DURATION_NAMES[base_duration]
    else:
        ET.SubElement(note, "duration").text = str(state.beats)
        ET.SubElement(note, "type").text = DURATION_NAMES[0]

    for _ in range(model_duration.dots):
        ET.SubElement(note, "dot")

    if model_duration.actual_notes != model_duration.normal_notes:
        time_mod = ET.SubElement(note, "time-modification")
        ET.SubElement(time_mod, "actual-notes").text = str(model_duration.actual_notes)
        ET.SubElement(time_mod, "normal-notes").text = str(model_duration.normal_notes)

    staff_num = get_staff(model_note)
    slur_number = staff_num
    ET.SubElement(note, "voice").text = str(get_xml_voice(staff_num, rhythmic_layer))
    ET.SubElement(note, "staff").text = str(staff_num)
    note.set(_POSITION_ATTRIBUTE, model_note.position)

    is_tuplet = model_duration.actual_notes != model_duration.normal_notes
    build_articulations(note, model_note.articulation, tuplet_mark if is_tuplet else "", state)
    build_slurs(note, model_note.slur, slur_number)
    _build_image_position_with_page(note, model_note)
    return note


def _build_note_chord_sorted(
    chord: SymbolChord, state: ConversionState, chord_duration: Fraction
) -> list[ET.Element]:
    """Build MusicXML chord with simultaneous pitched notes sorted ascending and rests separated."""
    groups_by_duration: dict[Fraction, list[EncodedSymbol]] = defaultdict(list)
    max_duration = max(n.get_duration().fraction for n in chord.symbols)
    for n in chord.symbols:
        dur = n.get_duration()
        if "G" in n.rhythm:
            frac = Fraction(0)
        elif dur.fraction.numerator == 0:
            frac = max_duration
        else:
            frac = dur.fraction
        groups_by_duration[frac].append(n)

    by_duration = dict(sorted(groups_by_duration.items()))
    result: list[ET.Element] = []
    for i, (group_duration, group_notes) in enumerate(by_duration.items()):
        pitched = sorted(
            [n for n in group_notes if n.pitch not in (empty, nonote) and _has_valid_pitch(n)],
            key=_midi_key,
        )
        rests = [
            n for n in group_notes if n.pitch in (empty, nonote) or not _has_valid_pitch(n)
        ]

        for index, note in enumerate(pitched):
            tuplet_mark = chord.mark_for(note) if index == 0 else ""
            result.append(
                _build_note_or_rest_sorted(note, i, index > 0, state, tuplet_mark=tuplet_mark)
            )

        if rests and group_duration > Fraction(0):
            if pitched:
                result.append(build_backup(group_duration, state))
            result.append(
                _build_note_or_rest_sorted(
                    rests[0], i, False, state, tuplet_mark=chord.mark_for(rests[0])
                )
            )

        if i != len(by_duration) - 1 and group_duration > Fraction(0):
            result.append(build_backup(group_duration, state))

    if chord_duration < max(by_duration):
        result.append(build_backup(max(by_duration) - chord_duration, state))
    return result


def strip_position_and_comment_metadata(root: ET.Element, strip_comments: bool = True) -> None:
    for el in root.iter():
        if _POSITION_ATTRIBUTE in el.attrib:
            del el.attrib[_POSITION_ATTRIBUTE]
        if strip_comments:
            to_remove = [child for child in list(el) if child.tag is ET.Comment]
            for c in to_remove:
                el.remove(c)


def _measure_has_musical_content(measure: ET.Element) -> bool:
    return measure.find("note") is not None


def _build_software_identification(warnings: list[str] | None = None) -> ET.Element:
    ident = ET.Element("identification")
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "PDF to MusicXML"
    if warnings:
        misc = ET.SubElement(ident, "miscellaneous")
        for w in warnings:
            mf = ET.SubElement(misc, "miscellaneous-field", name="recognition-warning")
            mf.text = w
    return ident


def _build_tempo_direction(bpm: int, has_two_staves: bool) -> ET.Element:
    direction = ET.Element("direction", placement="above")
    direction_type = ET.SubElement(direction, "direction-type")
    metronome = ET.SubElement(direction_type, "metronome")
    ET.SubElement(metronome, "beat-unit").text = "quarter"
    ET.SubElement(metronome, "per-minute").text = str(bpm)
    if has_two_staves:
        ET.SubElement(direction, "staff").text = "1"
    ET.SubElement(direction, "sound", tempo=str(bpm))
    return direction


def _measure_max_tick(m_el: ET.Element) -> int:
    cur = 0
    mx = 0
    for ch in m_el:
        if ch.tag == "note":
            if ch.find("grace") is None and ch.find("chord") is None:
                cur += int(ch.findtext("duration") or "0")
                mx = max(mx, cur)
        elif ch.tag == "backup":
            cur -= int(ch.findtext("duration") or "0")
        elif ch.tag == "forward":
            cur += int(ch.findtext("duration") or "0")
            mx = max(mx, cur)
    return mx


def canonicalize_measure_voices(measure: ET.Element) -> None:
    """
    Order notes inside a <measure> into contiguous per-(staff, voice) streams instead of
    ping-ponging across staves every eighth note, and bind every <grace> note immediately
    before the next non-grace <note> on the SAME (staff, voice).
    """
    header_els: list[ET.Element] = []
    mid_Attributes_found = False
    right_barlines: list[ET.Element] = []
    directions: list[tuple[int, int, ET.Element]] = []  # (tick, staff_int, dir_el)
    # voice_events[(staff_int, voice_int)] = list of [onset, dur, grace_els, note_els]
    voice_events: dict[tuple[int, int], list[list]] = defaultdict(list)
    pending_graces: dict[tuple[int, int], list[ET.Element]] = defaultdict(list)

    cursor = 0
    seen_musical = False
    for ch in list(measure):
        if ch.tag == "print" or (ch.tag == "barline" and ch.get("location") == "left"):
            header_els.append(ch)
        elif ch.tag == "attributes":
            if not seen_musical:
                header_els.append(ch)
            else:
                mid_Attributes_found = True
                break
        elif ch.tag == "barline":
            right_barlines.append(ch)
        elif ch.tag == "backup":
            cursor -= int(ch.findtext("duration") or "0")
        elif ch.tag == "forward":
            seen_musical = True
            cursor += int(ch.findtext("duration") or "0")
        elif ch.tag == "direction":
            off_el = ch.find("offset")
            off_val = int(off_el.text or "0") if (off_el is not None and off_el.text) else 0
            st_val = int(ch.findtext("staff") or "1")
            cp_dir = copy.deepcopy(ch)
            old_off = cp_dir.find("offset")
            if old_off is not None:
                cp_dir.remove(old_off)
            directions.append((max(0, cursor + off_val), st_val, cp_dir))
        elif ch.tag == "note":
            seen_musical = True
            st_val = int(ch.findtext("staff") or "1")
            v_val = int(ch.findtext("voice") or "1")
            key = (st_val, v_val)
            if ch.find("grace") is not None:
                pending_graces[key].append(ch)
                continue
            dur = int(ch.findtext("duration") or "0")
            is_ch = ch.find("chord") is not None
            if is_ch and voice_events[key]:
                voice_events[key][-1][3].append(ch)
            else:
                onset = max(0, cursor)
                cursor += dur
                grs = pending_graces.pop(key, [])
                voice_events[key].append([onset, dur, grs, [ch]])
        else:
            # Unknown child tag -> leave measure untouched
            return

    if mid_Attributes_found or not voice_events:
        return

    # Verify every (staff, voice) timeline is strictly non-overlapping before rewriting
    sorted_keys = sorted(voice_events.keys())
    for k in sorted_keys:
        evs = sorted(voice_events[k], key=lambda e: e[0])
        prev_end = 0
        for onset, dur, _, _ in evs:
            if onset < prev_end:
                return
            prev_end = onset + dur
        voice_events[k] = evs

    # Assign each direction to the primary voice of its staff (or the first voice overall)
    primary_for_staff: dict[int, tuple[int, int]] = {}
    for st_v, v_v in sorted_keys:
        primary_for_staff.setdefault(st_v, (st_v, v_v))
    default_key = sorted_keys[0]
    dirs_by_voice: dict[tuple[int, int], list[tuple[int, ET.Element]]] = defaultdict(list)
    for d_tick, d_st, d_el in directions:
        target_k = primary_for_staff.get(d_st, default_key)
        dirs_by_voice[target_k].append((d_tick, d_el))

    def make_offset_dir(d_el: ET.Element, delta: int) -> ET.Element:
        if delta == 0:
            return d_el
        # Insert <offset> right before <staff> or <sound> (MusicXML schema order)
        off_node = ET.Element("offset")
        off_node.text = str(delta)
        ins_idx = len(d_el)
        for idx_sub, sub in enumerate(list(d_el)):
            if sub.tag in ("voice", "staff", "sound"):
                ins_idx = idx_sub
                break
        d_el.insert(ins_idx, off_node)
        return d_el

    new_children: list[ET.Element] = list(header_els)
    cur_tick = 0
    for idx_k, k in enumerate(sorted_keys):
        if idx_k > 0 and cur_tick > 0:
            bk = ET.Element("backup")
            ET.SubElement(bk, "duration").text = str(cur_tick)
            new_children.append(bk)
            cur_tick = 0

        v_dirs = dirs_by_voice.get(k, [])
        d_ptr = 0
        for onset, dur, grs, n_els in voice_events[k]:
            while d_ptr < len(v_dirs) and v_dirs[d_ptr][0] <= onset:
                dtick, del_node = v_dirs[d_ptr]
                d_ptr += 1
                if dtick == onset and onset > cur_tick:
                    fw = ET.Element("forward")
                    ET.SubElement(fw, "duration").text = str(onset - cur_tick)
                    new_children.append(fw)
                    cur_tick = onset
                new_children.append(make_offset_dir(del_node, dtick - cur_tick))
            if onset > cur_tick:
                fw = ET.Element("forward")
                ET.SubElement(fw, "duration").text = str(onset - cur_tick)
                new_children.append(fw)
                cur_tick = onset
            new_children.extend(grs)
            new_children.extend(n_els)
            cur_tick = onset + dur

        # Trailing directions at or after last note of this voice, plus any trailing grace notes
        if k in pending_graces:
            new_children.extend(pending_graces[k])
        while d_ptr < len(v_dirs):
            dtick, del_node = v_dirs[d_ptr]
            d_ptr += 1
            new_children.append(make_offset_dir(del_node, dtick - cur_tick))

    new_children.extend(right_barlines)
    measure[:] = new_children


def generate_clean_xml(
    args: XmlGeneratorArguments,
    staffs: list[list[EncodedSymbol]],
    title: str,
    keep_imgpos: bool = False,
    allow_missing_meter: bool = False,
    recognition_warnings: list[str] | None = None,
) -> tuple[ET.Element, bool]:
    """Generate clean MusicXML 4.0 document and return (root, has_explicit_time)."""
    has_explicit_time = any(
        s.rhythm.startswith("timeSignature") for voice in staffs for s in voice
    )
    root = ET.Element("score-partwise", version="4.0")
    if title.strip():
        root.append(build_work(title.strip()))
    root.append(_build_software_identification(recognition_warnings))
    root.append(build_defaults(args))
    has_two_staves_by_part = [
        any(is_lower_position(s.position) for s in staff) for staff in staffs
    ]
    root.append(build_part_list(has_two_staves_by_part))

    for index, voice in enumerate(staffs):
        part = ET.Element("part", id=get_part_id(index))
        is_first_part = index == 0
        has_two_staves = has_two_staves_by_part[index]

        clock = GroupClock()
        measure_number = 1
        rest_measures = 0
        measures: list[ET.Element] = []

        groups = split_mixed_chords(add_tuplet_start_stop(group_into_chords(voice)))
        division, nominators = find_division_and_nominators_smart(groups)
        state = ConversionState(division, nominators[0])
        time_signature_no = 0

        def measure_rests(m_el: ET.Element) -> None:
            positions = ["upper", "lower"] if has_two_staves else ["upper"]
            for staff_no, position in enumerate(positions):
                if staff_no > 0:
                    m_el.append(build_backup(state.nominator, state))
                m_el.append(
                    build_measure_rest(EncodedSymbol("measureRest", position=position), state)
                )

        def close_current_measure() -> None:
            nonlocal clock, measure_number, rest_measures
            rebalance_measure_voices(current_measure)
            canonicalize_measure_voices(current_measure)
            measures.append(current_measure)
            clock = GroupClock()
            for _ in range(rest_measures):
                measure_number += 1
                m_el = ET.Element("measure", number=str(measure_number))
                measure_rests(m_el)
                measures.append(m_el)
            rest_measures = 0

        current_measure = ET.Element("measure", number=str(measure_number))
        first_attributes = build_or_get_attributes(current_measure, None)
        ET.SubElement(first_attributes, "divisions").text = str(division // 4)
        if has_two_staves:
            ET.SubElement(first_attributes, "staves").text = "2"
            ET.SubElement(first_attributes, "part-symbol").text = "brace"
        if is_first_part and args.metronome:
            current_measure.append(_build_tempo_direction(args.metronome, has_two_staves))
        attributes: ET.Element | None = first_attributes

        for group_no, group in enumerate(groups):
            symbol = group.symbols[0]
            rhythm = symbol.rhythm
            last_attributes = attributes
            attributes = None

            if rhythm.startswith(("note", "rest")):
                if len(group.symbols) == 1 and rhythm.endswith("m"):
                    attributes = build_or_get_attributes(current_measure, last_attributes)
                    duration = build_multi_measure_rest(symbol, attributes)
                    if duration > 0:
                        measure_rests(current_measure)
                        rest_measures = duration - 1
                else:
                    staff_positions = group.into_positions()
                    gap = clock.wait_for_voices(group)
                    if gap > 0:
                        current_measure.append(build_forward(gap, state))
                    advance = clock.advance(group)
                    for pos_no, staff_pos in enumerate(staff_positions):
                        chord_duration = (
                            advance if pos_no == len(staff_positions) - 1 else Fraction(0)
                        )
                        for note_xml in _build_note_chord_sorted(staff_pos, state, chord_duration):
                            current_measure.append(note_xml)
                continue

            if rhythm == "measureRest":
                for staff_no, rest in enumerate(sorted(group.symbols, key=get_staff)):
                    if staff_no > 0:
                        current_measure.append(build_backup(state.nominator, state))
                    current_measure.append(build_measure_rest(rest, state))
            elif rhythm == "newline":
                is_last_measure = group_no == len(groups) - 1
                if not is_last_measure:
                    is_new_page = getattr(symbol, "is_page_break", False)
                    attr_key = "new-page" if is_new_page else "new-system"
                    if current_measure.find(f"print[@{attr_key}='yes']") is None:
                        ET.SubElement(current_measure, "print", attrib={attr_key: "yes"})
            elif rhythm.startswith("clef"):
                attributes = build_or_get_attributes(
                    current_measure,
                    last_attributes,
                    force_new=_measure_has_musical_content(current_measure),
                )
                for should_be_clef in group.symbols:
                    if should_be_clef.rhythm.startswith("clef"):
                        build_clef(should_be_clef, attributes)
            elif rhythm.startswith("keySignature"):
                attributes = build_or_get_attributes(current_measure, last_attributes)
                build_key(symbol, attributes)
            elif rhythm.startswith("timeSignature"):
                attributes = build_or_get_attributes(current_measure, last_attributes)
                state.nominator = nominators[min(time_signature_no, len(nominators) - 1)]
                time_signature_no += 1
                build_time_signature(symbol, attributes, state)
            elif "barline" in rhythm:
                if not _measure_has_musical_content(current_measure):
                    continue
                if rhythm != "barline":
                    barline = build_or_get_barline(current_measure, "right")
                    build_barline_style(symbol, barline)
                close_current_measure()
                measure_number += 1
                current_measure = ET.Element("measure", number=str(measure_number))
            elif rhythm == "repeatStart":
                if _measure_has_musical_content(current_measure):
                    close_current_measure()
                    measure_number += 1
                    current_measure = ET.Element("measure", number=str(measure_number))
                barline = build_or_get_barline(current_measure, "left")
                if barline.find("bar-style") is None:
                    ET.SubElement(barline, "bar-style").text = "heavy-light"
                build_repeat(symbol, barline)
            elif rhythm == "repeatEnd":
                if not _measure_has_musical_content(current_measure) and measures:
                    prev_m = measures[-1]
                    barline = build_or_get_barline(prev_m, "right")
                    build_repeat(symbol, barline)
                else:
                    barline = build_or_get_barline(current_measure, "right")
                    build_repeat(symbol, barline)
                    close_current_measure()
                    measure_number += 1
                    current_measure = ET.Element("measure", number=str(measure_number))
            elif rhythm == "repeatEndStart":
                if _measure_has_musical_content(current_measure):
                    barline = build_or_get_barline(current_measure, "right")
                    build_repeat(EncodedSymbol("repeatEnd"), barline)
                    close_current_measure()
                    measure_number += 1
                    current_measure = ET.Element("measure", number=str(measure_number))
                elif measures:
                    barline = build_or_get_barline(measures[-1], "right")
                    build_repeat(EncodedSymbol("repeatEnd"), barline)
                left_bl = build_or_get_barline(current_measure, "left")
                if left_bl.find("bar-style") is None:
                    ET.SubElement(left_bl, "bar-style").text = "heavy-light"
                build_repeat(EncodedSymbol("repeatStart"), left_bl)
            elif rhythm.startswith("voltaStart"):
                volta_number = state.start_volta(measure_number)
                barline = build_or_get_barline(current_measure, "left")
                build_barline_ending(symbol, barline, volta_number)
            elif rhythm.startswith(("voltaStop", "voltaDiscontinue")):
                volta_number = state.stop_volta(measure_number)
                if not _measure_has_musical_content(current_measure) and measures:
                    barline = build_or_get_barline(measures[-1], "right")
                else:
                    barline = build_or_get_barline(current_measure, "right")
                build_barline_ending(symbol, barline, volta_number)
            elif rhythm.startswith("dynamic") or symbol.articulation.startswith("dynamic"):
                for dynamic in group.symbols:
                    build_dynamic(dynamic, current_measure)

        if _measure_has_musical_content(current_measure):
            close_current_measure()

        for idx_m, m_el in enumerate(measures, 1):
            m_el.set("number", str(idx_m))

        if len(measures) >= 2 and has_explicit_time:
            expected_ticks = int(round(float(nominators[0]) * state.division))
            m0_t = _measure_max_tick(measures[0])
            m1_t = _measure_max_tick(measures[1])
            if 0 < m0_t < expected_ticks and m1_t == expected_ticks:
                measures[0].set("implicit", "yes")

        if measures and measures[0].find("attributes/time") is None:
            if has_explicit_time or not allow_missing_meter:
                time_el = ET.SubElement(first_attributes, "time")
                beats = max(int(state.nominator * 4), 1)
                ET.SubElement(time_el, "beats").text = str(beats)
                ET.SubElement(time_el, "beat-type").text = "4"

        for m_el in measures:
            part.append(m_el)
        convert_ties(part)
        add_stems(part)
        strip_position_and_comment_metadata(part, strip_comments=not keep_imgpos)
        root.append(part)

    return root, has_explicit_time


# ---------------------------------------------------------------------------
# Optical 8va (ottava alta) dashed-line detector + MusicXML applier
# ---------------------------------------------------------------------------

def detect_8va_spans_on_page(
    gray: np.ndarray,
    system_top_staves: list[tuple[float, float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """
    Detect '8va - - - -┐' spans above the top staff of each system.
    system_top_staves: list of (left_x, right_x, top_y, bottom_y, staff_space) in input-image pixels.
    Returns list of (x_start, x_end, y_cov_top, y_cov_bot) in input-image pixels.
    """
    h_img, w_img = gray.shape[:2]
    spans: list[tuple[float, float, float, float]] = []

    for sx0, sx1, sy_top, sy_bot, space in system_top_staves:
        if space < 4.0:
            continue
        band_top = max(0, int(round(sy_top - 4.8 * space)))
        band_bot = max(band_top + 2, int(round(sy_top - 0.35 * space)))
        band_left = max(0, int(round(sx0)))
        band_right = min(w_img, int(round(sx1 + 0.5 * space)))
        if band_bot <= band_top or band_right - band_left < int(6 * space):
            continue

        roi = gray[band_top:band_bot, band_left:band_right]
        _, bw = cv2.threshold(roi, 185, 255, cv2.THRESH_BINARY_INV)
        num_cc, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

        dashes: list[tuple[int, int, int, int, float, bool]] = []
        glyph8_candidates: list[tuple[int, int, int, int, float]] = []
        pad_v = max(2, int(round(0.28 * space)))
        for cid in range(1, num_cc):
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            w = int(stats[cid, cv2.CC_STAT_WIDTH])
            h = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cy = float(centroids[cid][1])
            if (
                0.35 * space <= w <= 2.6 * space
                and 1 <= h <= max(4, int(round(0.42 * space)))
                and w >= 1.8 * h
            ):
                above_strip = bw[max(0, y - pad_v) : y, x : x + w]
                below_strip = bw[
                    min(bw.shape[0], y + h) : min(bw.shape[0], y + h + pad_v), x : x + w
                ]
                above_ink = float(np.mean(above_strip > 0)) if above_strip.size > 0 else 0.0
                below_ink = float(np.mean(below_strip > 0)) if below_strip.size > 0 else 0.0
                if above_ink <= 0.08 and below_ink <= 0.08:
                    dashes.append((x, y, w, h, cy, False))
            elif (
                0.35 * space <= w <= 2.6 * space
                and 0.42 * space < h <= 1.35 * space
                and w >= 0.7 * h
            ):
                top_h = max(2, int(round(0.35 * space)))
                top_strip = bw[y : min(bw.shape[0], y + top_h), x : x + w]
                above_strip = bw[max(0, y - pad_v) : y, x : x + w]
                left_w = max(1, w // 2)
                below_left = bw[
                    min(bw.shape[0], y + top_h) : min(bw.shape[0], y + h), x : x + left_w
                ]
                if (
                    top_strip.size > 0
                    and float(np.mean(top_strip > 0)) >= 0.45
                    and (above_strip.size == 0 or float(np.mean(above_strip > 0)) <= 0.08)
                    and (below_left.size == 0 or float(np.mean(below_left > 0)) <= 0.12)
                ):
                    dashes.append((x, y, w, h, float(y + 0.15 * space), True))
            if 0.85 * space <= h <= 2.6 * space and 0.40 <= (w / max(h, 1)) <= 1.25:
                sub = bw[
                    max(0, y - 1) : min(bw.shape[0], y + h + 1),
                    max(0, x - 1) : min(bw.shape[1], x + w + 1),
                ]
                padded = np.pad(sub, 1, mode="constant", constant_values=0)
                inv_bg = (padded == 0).astype(np.uint8)
                n_bg, _ = cv2.connectedComponents(inv_bg, connectivity=4)
                holes = n_bg - 2
                if holes >= 2:
                    glyph8_candidates.append((x, y, w, h, cy))

        if len(dashes) < 5:
            continue

        dashes.sort(key=lambda d: d[0])
        used = [False] * len(dashes)
        for i, d0 in enumerate(dashes):
            if used[i] or d0[5]:
                continue
            y_ref = d0[4]
            chain_d = [d0]
            used[i] = True
            for j in range(i + 1, len(dashes)):
                dj = dashes[j]
                if abs(dj[4] - y_ref) <= 0.32 * space:
                    gap = dj[0] - (chain_d[-1][0] + chain_d[-1][2])
                    if -2 <= gap <= 3.0 * space:
                        chain_d.append(dj)
                        used[j] = True
                        if dj[5]:
                            break
                    elif gap > 3.0 * space and len(chain_d) < 5:
                        break
            if len(chain_d) < 5:
                continue
            first_x = chain_d[0][0]
            last_x = chain_d[-1][0] + chain_d[-1][2]
            matching_8 = [
                g
                for g in glyph8_candidates
                if -0.5 * space <= (first_x - (g[0] + g[2])) <= 2.8 * space
                and abs(g[4] - y_ref) <= 1.2 * space
            ]
            if not matching_8:
                continue
            g8 = min(matching_8, key=lambda g: abs(first_x - (g[0] + g[2])))
            x_start = float(band_left + g8[0])
            x_end = float(band_left + last_x)
            y_cov_top = float(sy_top - 5.0 * space)
            y_cov_bot = float(sy_bot + 4.5 * space)
            spans.append((x_start, x_end, y_cov_top, y_cov_bot))

    return spans


_IMGPOS_RE = re.compile(r"^\s*imgpos:\s*(\d+),\s*(-?\d+),\s*(-?\d+)\s*$")


def note_imgpos(note: ET.Element) -> tuple[int, int, int] | None:
    for child in note:
        if child.tag is ET.Comment and child.text:
            m = _IMGPOS_RE.match(child.text)
            if m:
                return int(m[1]), int(m[2]), int(m[3])
    return None


def apply_8va_spans_to_xml(
    root: ET.Element,
    spans_by_page: dict[int, list[tuple[float, float, float, float]]],
) -> int:
    """Shift sounding <octave> by +1 on covered Staff 1 notes and emit <octave-shift>."""
    if not any(spans_by_page.values()):
        return 0
    part = root.find("part")
    if part is None:
        return 0

    staff1_events: list[tuple[ET.Element, ET.Element, bool]] = []
    for measure in part.findall("measure"):
        for note in measure.findall("note"):
            if note.findtext("staff", "1") != "1":
                continue
            if note.find("pitch") is None:
                continue
            pos = note_imgpos(note)
            in_8va = False
            if pos is not None:
                p_idx, nx, ny = pos
                for x0, x1, y0, y1 in spans_by_page.get(p_idx, []):
                    if (x0 - 18) <= nx <= (x1 + 18) and y0 <= ny <= y1:
                        in_8va = True
                        break
            staff1_events.append((measure, note, in_8va))

    shifted = 0
    in_active = False
    last_active_pair: tuple[ET.Element, ET.Element] | None = None

    def make_oct_dir(kind: str) -> ET.Element:
        d = ET.Element("direction", placement="above")
        dt = ET.SubElement(d, "direction-type")
        ET.SubElement(dt, "octave-shift", type=kind, size="8")
        ET.SubElement(d, "staff").text = "1"
        return d

    i = 0
    while i < len(staff1_events):
        m_el, n0, flag0 = staff1_events[i]
        chord_group = [(m_el, n0, flag0)]
        j = i + 1
        while (
            j < len(staff1_events)
            and staff1_events[j][0] is m_el
            and staff1_events[j][1].find("chord") is not None
        ):
            chord_group.append(staff1_events[j])
            j += 1
        group_in = any(item[2] for item in chord_group)
        if group_in and not in_active:
            children = list(m_el)
            idx_ins = children.index(n0)
            m_el.insert(idx_ins, make_oct_dir("down"))
            in_active = True
        elif not group_in and in_active and last_active_pair is not None:
            prev_m, prev_last_n = last_active_pair
            children = list(prev_m)
            idx_ins = children.index(prev_last_n) + 1
            prev_m.insert(idx_ins, make_oct_dir("stop"))
            in_active = False

        if group_in:
            for _, n_el, _ in chord_group:
                oct_el = n_el.find("pitch/octave")
                if oct_el is not None and oct_el.text is not None:
                    oct_el.text = str(int(oct_el.text) + 1)
                    shifted += 1
            last_active_pair = (m_el, chord_group[-1][1])
        i = j

    if in_active and last_active_pair is not None:
        prev_m, prev_last_n = last_active_pair
        children = list(prev_m)
        idx_ins = children.index(prev_last_n) + 1
        prev_m.insert(idx_ins, make_oct_dir("stop"))

    return shifted


# ---------------------------------------------------------------------------
# Optical Pedal & Hairpin Wedge fusion onto MusicXML measures & beat offsets
# ---------------------------------------------------------------------------

def _measure_timed_notes_and_end(measure: ET.Element) -> tuple[list[tuple[float, int]], int]:
    """Return ([(nx, onset_tick), ...] for non-measure-rest notes, measure_end_ticks)."""
    timed: list[tuple[float, int]] = []
    tick = 0
    last_onset = 0
    max_end = 0
    for child in measure:
        if child.tag == "backup":
            tick -= int(child.findtext("duration") or "0")
        elif child.tag == "forward":
            tick += int(child.findtext("duration") or "0")
            max_end = max(max_end, tick)
        elif child.tag == "note":
            if child.find("grace") is not None:
                continue
            dur = int(child.findtext("duration") or "0")
            is_chord = child.find("chord") is not None
            onset = last_onset if is_chord else tick
            if not is_chord:
                last_onset = onset
                tick += dur
            max_end = max(max_end, onset + dur)
            rest_el = child.find("rest")
            if rest_el is not None and rest_el.get("measure") == "yes":
                continue
            pos = note_imgpos(child)
            if pos is not None:
                timed.append((float(pos[1]), onset))
    return timed, max_end


def _beat_offset_for_x(
    x: float,
    timed: list[tuple[float, int]],
    bounds: tuple[float, float],
    end_ticks: int,
    slop: float,
) -> int:
    """Exact port of pdf-to-mxml engraving::beat()."""
    left, right = bounds
    before: tuple[float, int] | None = None
    after: tuple[float, int] | None = None
    for nx, onset in timed:
        if nx <= x and (before is None or nx > before[0]):
            before = (nx, onset)
        if nx >= x and (after is None or nx < after[0]):
            after = (nx, onset)
    candidates = [c for c in (before, after) if c is not None]
    if candidates:
        close = min(candidates, key=lambda c: abs(c[0] - x))
        if abs(close[0] - x) <= slop:
            return close[1]
    if before is None:
        if after is None and right > left:
            frac = min(1.0, max(0.0, (x - left) / (right - left)))
            return int(round(frac * end_ticks))
        return 0
    to_x, to_t = after if after is not None else (right, end_ticks)
    if to_x <= before[0]:
        return before[1]
    frac = min(1.0, max(0.0, (x - before[0]) / (to_x - before[0])))
    return before[1] + int(round(frac * max(0, to_t - before[1])))


def fuse_optical_directions(
    root: ET.Element,
    seg_staves_by_page: dict[int, list[dict]],
    rust_marks: list[dict],
) -> None:
    """
    Attach optical pedal and wedge directions detected on page rasters onto the
    exact MusicXML (part, measure, staff, tick_offset).
    """
    if not rust_marks:
        return
    parts = root.findall("part")
    if not parts:
        return

    # Index measures per (part_idx, page_idx, sys_idx_on_page)
    sys_measures: dict[tuple[int, int, int], list[ET.Element]] = defaultdict(list)
    part_has_two_staves: dict[int, bool] = {}

    for p_idx_part, part in enumerate(parts):
        staves_txt = part.findtext("measure/attributes/staves", "1")
        part_has_two_staves[p_idx_part] = staves_txt == "2"
        cur_page = 0
        cur_sys = 0
        for m_i, m_el in enumerate(part.findall("measure")):
            if m_i > 0:
                if m_el.find("print[@new-page='yes']") is not None:
                    cur_page += 1
                    cur_sys = 0
                elif m_el.find("print[@new-system='yes']") is not None:
                    cur_sys += 1
            # Verify via note imgpos page if available
            for n_el in m_el.findall("note"):
                pos = note_imgpos(n_el)
                if pos is not None:
                    if pos[0] != cur_page:
                        cur_page = pos[0]
                        cur_sys = 0
                    break
            sys_measures[(p_idx_part, cur_page, cur_sys)].append(m_el)

    # Precompute measure barline x-boundaries per (part_idx, page_idx, sys_idx)
    sys_bounds: dict[tuple[int, int, int], list[float]] = {}
    for key, m_list in sys_measures.items():
        p_idx_part, page_i, sys_i = key
        st_entries = [
            st
            for st in seg_staves_by_page.get(page_i, [])
            if st["sys_idx"] == sys_i and st["part_idx"] == p_idx_part
        ]
        if not st_entries:
            continue
        sys_x0 = min(st["x0"] for st in st_entries)
        sys_x1 = max(st["x1"] for st in st_entries)
        bar_xs = sorted({bx for st in st_entries for bx in st["bar_xs"]})
        space = st_entries[0]["space"]

        # Note x-extents per measure
        extents: list[tuple[float | None, float | None]] = []
        for m_el in m_list:
            xs = [
                float(pos[1])
                for n_el in m_el.findall("note")
                if (pos := note_imgpos(n_el)) is not None
            ]
            extents.append((min(xs), max(xs)) if xs else (None, None))

        bounds = [sys_x0]
        for k in range(1, len(m_list)):
            prev_max = extents[k - 1][1]
            next_min = extents[k][0]
            chosen = None
            if prev_max is not None and next_min is not None:
                cands = [
                    bx
                    for bx in bar_xs
                    if (prev_max - 0.8 * space) <= bx <= (next_min + 0.8 * space)
                ]
                if cands:
                    mid = 0.5 * (prev_max + next_min)
                    chosen = min(cands, key=lambda bx: abs(bx - mid))
                else:
                    chosen = 0.5 * (prev_max + next_min)
            else:
                chosen = sys_x0 + (sys_x1 - sys_x0) * (k / len(m_list))
            bounds.append(max(bounds[-1] + 1.0, float(chosen)))
        bounds.append(max(bounds[-1] + 1.0, sys_x1))
        sys_bounds[key] = bounds

    # Group marks to insert per measure so they remain sorted by x
    to_insert: dict[int, list[tuple[float, ET.Element]]] = defaultdict(list)
    measure_by_id: dict[int, ET.Element] = {}
    pedal_active_by_part: dict[int, bool] = defaultdict(bool)

    # Sort marks chronologically by page, vertical system band, and horizontal x
    sorted_marks = sorted(
        rust_marks,
        key=lambda m: (
            m["page"],
            round(0.5 * (m["staff_top"] + m["staff_bot"]) / max(8.0, m["space"] * 4.0)),
            m["x"],
        ),
    )

    for mk in sorted_marks:
        if mk["kind"] not in ("pedal", "wedge", "words"):
            continue
        page_i = mk["page"]
        st_candidates = seg_staves_by_page.get(page_i, [])
        if not st_candidates:
            continue
        mark_mid_y = 0.5 * (mk["staff_top"] + mk["staff_bot"])
        best_st = min(st_candidates, key=lambda st: abs(st["mid_y"] - mark_mid_y))
        if abs(best_st["mid_y"] - mark_mid_y) > 3.5 * best_st["space"]:
            continue

        p_idx_part = best_st["part_idx"]
        sys_i = best_st["sys_idx"]
        staff_num = best_st["staff_num"]
        if mk["kind"] == "pedal":
            if part_has_two_staves.get(p_idx_part, False) and staff_num != 2:
                continue
            p_type_peek = mk["extra"].split(":")[0]
            if p_type_peek in ("start", "sostenuto"):
                pedal_active_by_part[p_idx_part] = True
            elif not pedal_active_by_part[p_idx_part]:
                # Suppress orphan pedal stop/change when no pedal was ever started
                continue
            elif p_type_peek == "stop":
                pedal_active_by_part[p_idx_part] = False
        space = best_st["space"]
        key = (p_idx_part, page_i, sys_i)
        m_list = sys_measures.get(key)
        bounds = sys_bounds.get(key)
        if not m_list or not bounds:
            continue

        interior = bounds[1:-1]
        ending = (mk["kind"] == "wedge" and mk["extra"] == "stop") or (
            mk["kind"] == "pedal" and mk["extra"].startswith("stop:")
        )
        m_idx = (
            bisect.bisect_left(interior, mk["x"])
            if ending
            else bisect.bisect_right(interior, mk["x"])
        )
        m_idx = min(max(0, m_idx), len(m_list) - 1)
        target_m = m_list[m_idx]

        timed, end_ticks = _measure_timed_notes_and_end(target_m)
        offset = _beat_offset_for_x(
            mk["x"], timed, (bounds[m_idx], bounds[m_idx + 1]), end_ticks, space * 0.9
        )

        placement = "above" if mk["above"] else "below"
        d_el = ET.Element("direction", placement=placement)
        dt_el = ET.SubElement(d_el, "direction-type")
        if mk["kind"] == "wedge":
            ET.SubElement(dt_el, "wedge", type=mk["extra"], number=str(staff_num))
        elif mk["kind"] == "words":
            w_el = ET.SubElement(dt_el, "words", attrib={"font-style": "italic"})
            w_el.text = mk["extra"]
        else:
            p_type, p_line, p_sign = mk["extra"].split(":")
            ET.SubElement(
                dt_el,
                "pedal",
                type=p_type,
                number=str(staff_num),
                line=p_line,
                sign=p_sign,
            )
        if offset > 0:
            off_el = ET.SubElement(d_el, "offset", sound="yes")
            off_el.text = str(offset)
        if part_has_two_staves.get(p_idx_part, False):
            ET.SubElement(d_el, "staff").text = str(staff_num)

        mid_id = id(target_m)
        measure_by_id[mid_id] = target_m
        to_insert[mid_id].append((mk["x"], d_el))

    for mid_id, items in to_insert.items():
        target_m = measure_by_id[mid_id]
        items.sort(key=lambda it: it[0])
        # Insert after initial <print>, <barline location="left">, and first <attributes>
        ins_pos = 0
        for idx_c, ch in enumerate(list(target_m)):
            if ch.tag in ("print", "attributes") or (
                ch.tag == "barline" and ch.get("location") == "left"
            ):
                ins_pos = idx_c + 1
            else:
                break
        for _, d_el in items:
            target_m.insert(ins_pos, d_el)
            ins_pos += 1
