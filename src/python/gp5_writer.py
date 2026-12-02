"""
MusicXML 4.0 -> Guitar Pro 5 (.gp5) binary writer powered by pyguitarpro.

Supports both:
1. Guitar/Bass Tablature MusicXML (<clef><sign>TAB</sign> with <staff-tuning>,
   <capo>, <technical><string/><fret/></technical>, dead notes, ghost notes, ties,
   harmonies, repeats, and tempo).
2. Standard pitched sheet music MusicXML (automatically splits multi-staff piano
   into separate GP5 tracks and allocates playable (string, fret) positions).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import guitarpro as gp

STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STANDARD_6_TUNING = [64, 59, 55, 50, 45, 40]  # E4, B3, G3, D3, A2, E2 (strings 1..6)

TYPE_TO_GP_VALUE = {
    "breve": 1,
    "whole": 1,
    "half": 2,
    "quarter": 4,
    "eighth": 8,
    "16th": 16,
    "32nd": 32,
    "64th": 64,
}


def _pitch_el_to_midi(pitch_el: ET.Element | None) -> int | None:
    if pitch_el is None:
        return None
    step = (pitch_el.findtext("step") or "C").strip().upper()
    octave = int(pitch_el.findtext("octave") or "4")
    alter = int(round(float(pitch_el.findtext("alter") or "0")))
    return (octave + 1) * 12 + STEP_SEMITONES.get(step, 0) + alter


def _frac_to_gp_duration(frac_whole: Fraction) -> list[gp.models.Duration]:
    """Decompose a whole-note fraction into one or more valid Guitar Pro Duration objects."""
    if frac_whole <= 0:
        return [gp.models.Duration(value=4)]

    # Exact single standard or dotted or triplet values
    candidates: list[tuple[Fraction, int, bool, tuple[int, int]]] = []
    for val in (1, 2, 4, 8, 16, 32, 64):
        base = Fraction(1, val)
        candidates.append((base, val, False, (1, 1)))
        candidates.append((base * Fraction(3, 2), val, True, (1, 1)))
        candidates.append((base * Fraction(2, 3), val, False, (3, 2)))

    for cand_f, val, dotted, tup in candidates:
        if cand_f == frac_whole:
            d = gp.models.Duration(value=val, isDotted=dotted)
            if tup != (1, 1):
                d.tuplet = gp.models.Tuplet(enters=tup[0], times=tup[1])
            return [d]

    # Greedy decomposition for unusual tied/compound durations
    rem = frac_whole
    out: list[gp.models.Duration] = []
    std = sorted(
        [(f, v, dot) for f, v, dot, tup in candidates if tup == (1, 1)],
        key=lambda x: x[0],
        reverse=True,
    )
    for _ in range(6):
        if rem <= Fraction(1, 128):
            break
        picked = None
        for f, v, dot in std:
            if f <= rem + Fraction(1, 256):
                picked = (f, v, dot)
                break
        if picked is None:
            out.append(gp.models.Duration(value=32))
            break
        f, v, dot = picked
        out.append(gp.models.Duration(value=v, isDotted=dot))
        rem -= f
    return out or [gp.models.Duration(value=4)]


def _allocate_pitches_to_strings(
    midis: list[int], tuning: list[int], capo: int = 0
) -> list[tuple[int, int]]:
    """Assign MIDI pitches to (1-based string, fret) without string collisions."""
    used_strings: set[int] = set()
    assigned: list[tuple[int, int]] = []
    # Sort from lowest pitch to highest so bass notes claim lower strings naturally
    for midi in sorted(midis):
        best: tuple[int, int, int] | None = None
        for s_idx, open_midi in enumerate(tuning, start=1):
            if s_idx in used_strings:
                continue
            fret = midi - (open_midi + capo)
            if 0 <= fret <= 24:
                # Prefer lower fret positions (0..7)
                cost = fret
                if best is None or cost < best[0]:
                    best = (cost, s_idx, fret)
        if best is not None:
            used_strings.add(best[1])
            assigned.append((best[1], best[2]))
        else:
            # Clamp onto closest outer string if outside standard guitar range
            if midi < tuning[-1] + capo:
                s_idx = len(tuning)
                fret = max(0, midi - (tuning[-1] + capo))
            else:
                s_idx = 1
                fret = min(24, max(0, midi - (tuning[0] + capo)))
            if s_idx not in used_strings:
                used_strings.add(s_idx)
                assigned.append((s_idx, fret))
    return assigned


def _extract_part_tuning_and_capo(part: ET.Element) -> tuple[bool, list[int], int]:
    """Return (is_tab_part, tuning_midis_string1_to_N, capo)."""
    is_tab = any((c.findtext("sign") or "").upper() == "TAB" for c in part.findall(".//clef"))
    if any(part.findall(".//technical/fret")):
        is_tab = True

    capo = 0
    capo_txt = part.findtext(".//staff-details/capo")
    if capo_txt and capo_txt.strip().isdigit():
        capo = int(capo_txt.strip())

    tunings_el = part.findall(".//staff-details/staff-tuning")
    if tunings_el:
        by_line: dict[int, int] = {}
        max_line = 6
        lines_txt = part.findtext(".//staff-details/staff-lines")
        if lines_txt and lines_txt.strip().isdigit():
            max_line = int(lines_txt.strip())
        for st_el in tunings_el:
            line_no = int(st_el.get("line") or "1")
            step = (st_el.findtext("tuning-step") or "E").strip().upper()
            octv = int(st_el.findtext("tuning-octave") or "4")
            alt = int(round(float(st_el.findtext("tuning-alter") or "0")))
            by_line[line_no] = (octv + 1) * 12 + STEP_SEMITONES.get(step, 0) + alt
        # In MusicXML, line 1 is the bottom line (lowest string 6) and line N is top string 1!
        # In Guitar Pro, strings[0] is top string 1 (highest) and strings[-1] is lowest string N.
        if by_line:
            ordered = [
                by_line.get(max_line + 1 - s_num, STANDARD_6_TUNING[min(s_num - 1, 5)])
                for s_num in range(1, max_line + 1)
            ]
            return is_tab, ordered, capo

    return is_tab, list(STANDARD_6_TUNING), capo


def write_musicxml_to_gp5(root: ET.Element, output_path: str | Path) -> None:
    """Write a MusicXML 4.0 ElementTree as a Guitar Pro 5 (.gp5) file."""
    song = gp.models.Song()
    song.title = (root.findtext("work/work-title") or "").strip()

    bpm_txt = root.findtext(".//per-minute")
    if not bpm_txt:
        snd = root.find(".//sound[@tempo]")
        if snd is not None:
            bpm_txt = snd.get("tempo")
    if bpm_txt:
        try:
            song.tempo = max(20, min(320, int(round(float(bpm_txt)))))
        except ValueError:
            song.tempo = 120
    else:
        song.tempo = 120

    # Expand MusicXML parts into GP5 track specs:
    # - A TAB part (or hybrid 2-staff part where staff 2 is TAB) -> 1 Guitar track using the TAB staff!
    # - A 2-staff non-TAB piano part -> 2 tracks (Right Hand, Left Hand) so polyphony stays clean!
    track_specs: list[dict] = []
    part_names: dict[str, str] = {}
    for sp_el in root.findall("part-list/score-part"):
        pid = sp_el.get("id") or ""
        part_names[pid] = (sp_el.findtext("part-name") or pid or "Track").strip()

    for part in root.findall("part"):
        pid = part.get("id") or "P1"
        pname = part_names.get(pid, pid)
        staves_cnt = int(part.findtext("measure/attributes/staves") or "1")
        is_tab, tuning, capo = _extract_part_tuning_and_capo(part)

        if is_tab:
            # Find which staff number carries <technical><fret>; default to all/tab staff
            tab_staff_nums = {
                n.findtext("staff") or "1"
                for n in part.findall(".//note")
                if n.find("notations/technical/fret") is not None
            }
            target_staff = sorted(tab_staff_nums)[-1] if tab_staff_nums else str(staves_cnt)
            track_specs.append(
                {
                    "part": part,
                    "staff_filter": target_staff if staves_cnt > 1 else None,
                    "name": pname if pname not in ("Music", "Grand staff") else "Guitar",
                    "is_tab": True,
                    "tuning": tuning,
                    "capo": capo,
                    "program": 25,  # Acoustic Guitar (steel) / Clean Electric
                }
            )
        elif staves_cnt >= 2:
            for s_num, label in (("1", f"{pname} RH"), ("2", f"{pname} LH")):
                track_specs.append(
                    {
                        "part": part,
                        "staff_filter": s_num,
                        "name": label[:24],
                        "is_tab": False,
                        "tuning": list(STANDARD_6_TUNING),
                        "capo": 0,
                        "program": 24,
                    }
                )
        else:
            track_specs.append(
                {
                    "part": part,
                    "staff_filter": None,
                    "name": pname[:24],
                    "is_tab": False,
                    "tuning": list(STANDARD_6_TUNING),
                    "capo": 0,
                    "program": 24,
                }
            )

    if not track_specs:
        gp.write(song, str(output_path), version=(5, 1, 0))
        return

    max_measures = max(len(ts["part"].findall("measure")) for ts in track_specs)
    max_measures = max(1, max_measures)

    # Build Song.measureHeaders from first part's measures
    song.measureHeaders.clear()
    ref_measures = track_specs[0]["part"].findall("measure")
    cur_num = 4
    cur_den = 4
    cur_fifths = 0
    tick_cursor = 960
    for m_idx in range(max_measures):
        mh = gp.models.MeasureHeader()
        mh.number = m_idx + 1
        mh.start = tick_cursor
        if m_idx < len(ref_measures):
            rm = ref_measures[m_idx]
            t_el = rm.find("attributes/time")
            if t_el is not None:
                cur_num = int(t_el.findtext("beats") or "4")
                cur_den = int(t_el.findtext("beat-type") or "4")
            k_el = rm.find("attributes/key/fifths")
            if k_el is not None and k_el.text:
                cur_fifths = int(k_el.text)
            for bl in rm.findall("barline"):
                rep = bl.find("repeat")
                if rep is not None:
                    if rep.get("direction") == "forward":
                        mh.isRepeatOpen = True
                    elif rep.get("direction") == "backward":
                        mh.repeatClose = int(rep.get("times") or "2")
                end_el = bl.find("ending")
                if end_el is not None and end_el.get("type") == "start":
                    num_s = (end_el.get("number") or "1").split(",")[0].strip()
                    if num_s.isdigit():
                        mh.repeatAlternative = 1 << (int(num_s) - 1)
        mh.timeSignature = gp.models.TimeSignature(
            numerator=cur_num,
            denominator=gp.models.Duration(value=cur_den),
        )
        try:
            mh.keySignature = gp.models.KeySignature((max(-7, min(7, cur_fifths)), 0))
        except Exception:
            pass
        song.measureHeaders.append(mh)
        tick_cursor += int(round(960 * 4 * (cur_num / max(1, cur_den))))

    # Populate tracks (allocate unique MIDI channels skipping channel 10 = drums)
    song.tracks.clear()
    midi_channels = [ch for ch in range(1, 17) if ch != 10]
    for t_idx, spec in enumerate(track_specs):
        ch_num = midi_channels[t_idx % len(midi_channels)]
        track = gp.models.Track(
            song,
            number=t_idx + 1,
            name=spec["name"],
            measures=[],
            strings=[
                gp.models.GuitarString(number=i + 1, value=val)
                for i, val in enumerate(spec["tuning"])
            ],
            offset=spec["capo"],
        )
        track.channel.channel = ch_num
        track.channel.effectChannel = ch_num
        track.channel.instrument = spec["program"]

        p_measures = spec["part"].findall("measure")
        cur_divs = 1
        for m_idx, mh in enumerate(song.measureHeaders):
            gp_m = gp.models.Measure(track, mh)
            voice0 = gp_m.voices[0]
            voice0.beats.clear()
            voice1 = gp_m.voices[1]
            voice1.beats.clear()
            voice1_empty = gp.models.Beat(voice1, status=gp.models.BeatStatus.empty)
            voice1.beats.append(voice1_empty)

            if m_idx >= len(p_measures):
                rest_b = gp.models.Beat(
                    voice0,
                    duration=gp.models.Duration(value=1),
                    status=gp.models.BeatStatus.rest,
                )
                voice0.beats.append(rest_b)
                track.measures.append(gp_m)
                continue

            m_el = p_measures[m_idx]
            div_txt = m_el.findtext("attributes/divisions")
            if div_txt and div_txt.strip().isdigit() and int(div_txt) > 0:
                cur_divs = int(div_txt)

            # Collect onset-ordered events in this measure for target staff (primary voice per staff)
            events_by_onset: dict[int, dict] = {}
            harmonies_by_onset: dict[int, str] = {}
            cursor = 0
            last_onset = 0
            primary_voice: str | None = None

            for child in m_el:
                if child.tag == "backup":
                    cursor -= int(child.findtext("duration") or "0")
                elif child.tag == "forward":
                    cursor += int(child.findtext("duration") or "0")
                elif child.tag == "harmony":
                    r_step = child.findtext("root/root-step") or ""
                    r_alt = int(round(float(child.findtext("root/root-alter") or "0")))
                    acc = "#" if r_alt > 0 else ("b" if r_alt < 0 else "")
                    kind_el = child.find("kind")
                    k_txt = (kind_el.get("text") if kind_el is not None else None) or ""
                    if not k_txt and kind_el is not None and kind_el.text:
                        k_map = {"minor": "m", "major": "", "dominant": "7", "major-seventh": "maj7", "minor-seventh": "m7", "power": "5"}
                        k_txt = k_map.get(kind_el.text.strip(), "")
                    if r_step:
                        harmonies_by_onset[max(0, cursor)] = f"{r_step}{acc}{k_txt}"
                elif child.tag == "note":
                    if child.find("grace") is not None:
                        continue
                    dur_ticks = int(child.findtext("duration") or "0")
                    is_chord = child.find("chord") is not None
                    onset = last_onset if is_chord else cursor
                    if not is_chord:
                        last_onset = onset
                        cursor += dur_ticks

                    st_txt = child.findtext("staff") or "1"
                    if spec["staff_filter"] is not None and st_txt != spec["staff_filter"]:
                        continue

                    v_txt = child.findtext("voice") or "1"
                    if primary_voice is None:
                        primary_voice = v_txt
                    elif v_txt != primary_voice:
                        continue

                    slot = events_by_onset.setdefault(
                        onset,
                        {"dur_ticks": dur_ticks, "notes": [], "is_rest": True},
                    )
                    slot["dur_ticks"] = max(slot["dur_ticks"], dur_ticks)
                    if child.find("rest") is None:
                        slot["is_rest"] = False
                        slot["notes"].append(child)

            if not events_by_onset:
                rest_b = gp.models.Beat(
                    voice0,
                    duration=gp.models.Duration(value=1),
                    status=gp.models.BeatStatus.rest,
                )
                voice0.beats.append(rest_b)
                track.measures.append(gp_m)
                continue

            sorted_onsets = sorted(events_by_onset.keys())
            prev_end = 0
            for idx_o, onset in enumerate(sorted_onsets):
                # Fill any leading/inter-event gap with rests
                if onset > prev_end:
                    gap_whole = Fraction(onset - prev_end, 4 * cur_divs)
                    for gd in _frac_to_gp_duration(gap_whole):
                        rb = gp.models.Beat(
                            voice0, duration=gd, status=gp.models.BeatStatus.rest
                        )
                        voice0.beats.append(rb)

                ev = events_by_onset[onset]
                dur_ticks = ev["dur_ticks"]
                if idx_o + 1 < len(sorted_onsets):
                    dur_ticks = min(dur_ticks, max(1, sorted_onsets[idx_o + 1] - onset))
                dur_whole = Fraction(max(1, dur_ticks), 4 * cur_divs)
                gp_durs = _frac_to_gp_duration(dur_whole)

                for sub_i, gd in enumerate(gp_durs):
                    beat = gp.models.Beat(voice0, duration=gd)
                    if sub_i == 0 and onset in harmonies_by_onset:
                        beat.text = harmonies_by_onset[onset]
                    if ev["is_rest"] or not ev["notes"]:
                        beat.status = gp.models.BeatStatus.rest
                        voice0.beats.append(beat)
                        continue

                    beat.status = gp.models.BeatStatus.normal
                    # Check if explicit <technical><string>/<fret> exist
                    explicit_sf: list[tuple[int, int, ET.Element]] = []
                    pitched_midis: list[tuple[int, ET.Element]] = []
                    for n_el in ev["notes"]:
                        s_el = n_el.find("notations/technical/string")
                        f_el = n_el.find("notations/technical/fret")
                        if s_el is not None and f_el is not None and s_el.text and f_el.text:
                            try:
                                s_val = int(s_el.text.strip())
                                f_val = int(f_el.text.strip())
                                explicit_sf.append((s_val, f_val, n_el))
                                continue
                            except ValueError:
                                pass
                        midi = _pitch_el_to_midi(n_el.find("pitch"))
                        if midi is not None:
                            pitched_midis.append((midi, n_el))

                    used_str: set[int] = set()
                    for s_val, f_val, n_el in explicit_sf:
                        if s_val in used_str or not (1 <= s_val <= len(spec["tuning"])):
                            continue
                        used_str.add(s_val)
                        is_tie_stop = (
                            sub_i > 0
                            or n_el.find("tie[@type='stop']") is not None
                            or n_el.find("notations/tied[@type='stop']") is not None
                        )
                        is_dead = n_el.find("notehead") is not None and (
                            n_el.findtext("notehead") in ("x", "cross")
                        )
                        ntype = (
                            gp.models.NoteType.dead
                            if is_dead
                            else (
                                gp.models.NoteType.tie
                                if is_tie_stop
                                else gp.models.NoteType.normal
                            )
                        )
                        gp_note = gp.models.Note(
                            beat, value=max(0, min(29, f_val)), string=s_val, type=ntype
                        )
                        if n_el.get("parentheses") == "yes" or n_el.find("notehead[@parentheses='yes']") is not None:
                            gp_note.effect.isGhostNote = True
                        beat.notes.append(gp_note)

                    if pitched_midis:
                        alloc = _allocate_pitches_to_strings(
                            [m for m, _ in pitched_midis], spec["tuning"], spec["capo"]
                        )
                        is_any_tie = sub_i > 0 or any(
                            n_el.find("tie[@type='stop']") is not None for _, n_el in pitched_midis
                        )
                        for s_val, f_val in alloc:
                            if s_val in used_str:
                                continue
                            used_str.add(s_val)
                            ntype = (
                                gp.models.NoteType.tie
                                if is_any_tie
                                else gp.models.NoteType.normal
                            )
                            beat.notes.append(
                                gp.models.Note(beat, value=f_val, string=s_val, type=ntype)
                            )

                    if not beat.notes:
                        beat.status = gp.models.BeatStatus.rest
                    voice0.beats.append(beat)

                prev_end = onset + dur_ticks

            track.measures.append(gp_m)

        song.tracks.append(track)

    gp.write(song, str(output_path), version=(5, 1, 0))
