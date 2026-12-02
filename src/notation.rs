mod engraving;
use crate::heads::Event;
use crate::marks::PageMarks;
use crate::signatures::{Clef, Header};
use crate::vision::Staff;
use engraving::Engraving;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

pub struct RecognizedStaff {
    pub staff: Staff,
    pub header: Header,
    pub events: Vec<Event>,
}
pub type Page = Vec<RecognizedStaff>;

type Row<'a> = &'a RecognizedStaff;
type PartStaves<'a> = [Option<Row<'a>>; 2];

struct System<'a> {
    rows: Vec<Row<'a>>,
    bars: Vec<f32>,
}
type MusicPage<'a> = (usize, Vec<System<'a>>);

fn systems(rows: Vec<Row<'_>>) -> Result<Vec<System<'_>>, String> {
    let mut systems = Vec::new();
    let mut group = Vec::new();
    for row in rows {
        group.push(row);
        if !row.staff.joins_next {
            let bars = bar_positions(&group);
            systems.push(System {
                rows: std::mem::take(&mut group),
                bars,
            });
        }
    }
    if !group.is_empty() {
        return Err(crate::messages::missing_staff().into());
    }
    Ok(systems)
}

// All parts use the same physical barlines, even if a rule is faint on one staff.
fn bar_positions(rows: &[Row<'_>]) -> Vec<f32> {
    let mut found = Vec::new();
    let spacing = rows.iter().map(|r| r.staff.spacing).fold(1.0, f32::max);
    for row in rows {
        let left = row.staff.left.max(row.header.music_start) as f32;
        let right = row.staff.right as f32;
        found.extend(
            row.staff
                .bars
                .iter()
                .map(|&x| x as f32)
                .filter(|&x| x > left + 0.55 * spacing && x < right - 1.2 * spacing),
        );
    }
    found.sort_by(f32::total_cmp);
    let mut bars: Vec<f32> = Vec::new();
    for x in found {
        if let Some(last) = bars.last_mut().filter(|last| x - **last < 1.35 * spacing) {
            *last = (*last + x) / 2.0;
        } else {
            bars.push(x);
        }
    }
    bars
}

struct Timed<'a> {
    event: &'a Event,
    onset: u32,
    measure_rest: Option<u32>,
}
impl Timed<'_> {
    fn duration(&self) -> u32 {
        self.measure_rest.unwrap_or(self.event.duration)
    }
}

fn time_events<'a>(events: &[Vec<&'a Event>; 2], slop: f32) -> [Vec<Timed<'a>>; 2] {
    let mut result: [Vec<Timed<'a>>; 2] = [Vec::new(), Vec::new()];
    let mut index = [0; 2];
    let mut end = [0; 2];
    let mut last_onset = 0;
    loop {
        let next = [
            events[0].get(index[0]).copied(),
            events[1].get(index[1]).copied(),
        ];
        let (play, mut onset) = match next {
            [None, None] => break,
            [Some(a), Some(b)] if (a.x - b.x).abs() <= slop => ([true, true], end[0].max(end[1])),
            [a, b] => {
                let lane = if a.is_some() && b.is_none_or(|b| a.unwrap().x < b.x) {
                    0
                } else {
                    1
                };
                let other = 1 - lane;
                let x = next[lane].unwrap().x;
                let mut onset = end[lane].max(last_onset);
                if let Some(prev) = result[other].last() {
                    if prev.event.x < x
                        && end[lane] <= prev.onset
                        && result[lane]
                            .last()
                            .is_none_or(|own| own.event.x + slop < prev.event.x)
                    {
                        // A voice can enter in the middle of a measure, including a
                        // beamed passage crossing from one staff into the other.
                        let offset = match next[other] {
                            None => prev.event.duration,
                            Some(following) => {
                                let fraction = ((x - prev.event.x) / (following.x - prev.event.x))
                                    .clamp(0.0, 1.0);
                                (fraction * prev.event.duration as f32).round() as u32
                            }
                        };
                        onset = onset.max(prev.onset + offset);
                    }
                }
                ([lane == 0, lane == 1], onset)
            }
        };
        onset = onset.max(last_onset);
        for lane in 0..2 {
            if play[lane] {
                let event = next[lane].unwrap();
                result[lane].push(Timed {
                    event,
                    onset,
                    measure_rest: None,
                });
                end[lane] = onset + event.duration;
                index[lane] += 1;
            }
        }
        last_onset = onset;
    }
    result
}

fn projected_onset(anchors: &[&Timed<'_>], x: f32, slop: f32) -> u32 {
    let at = anchors.partition_point(|a| a.event.x < x);
    let prev = at.checked_sub(1).map(|p| anchors[p]);
    let next = anchors.get(at).copied();
    let nearest = [prev, next]
        .into_iter()
        .flatten()
        .min_by(|a, b| (a.event.x - x).abs().total_cmp(&(b.event.x - x).abs()));
    match (nearest, prev, next) {
        (Some(n), _, _) if (n.event.x - x).abs() <= slop => n.onset,
        (_, Some(a), Some(b)) => {
            let fraction = (x - a.event.x) / (b.event.x - a.event.x);
            a.onset + (fraction * b.onset.saturating_sub(a.onset) as f32).round() as u32
        }
        (_, Some(a), None) => a.onset + a.duration(),
        _ => 0,
    }
}

// Complete durations fit the meter exactly; uneven typesetting cannot add a beat
// to such a voice. A shorter parallel line may contain leading or internal gaps.
fn apply_meter(voices: &mut [Vec<Timed<'_>>; 2], meter: u32, slop: f32) {
    let sums = voices
        .each_ref()
        .map(|v| v.iter().map(Timed::duration).sum::<u32>());
    for (i, notes) in voices.iter_mut().enumerate() {
        if sums[i] == meter {
            let mut onset = 0;
            for n in notes {
                n.onset = onset;
                onset += n.duration();
            }
        }
    }
    let [a, b] = voices;
    let (reference, shorter, mut remaining) = if sums[0] == meter && sums[1] < meter {
        (a, b, sums[1])
    } else if sums[1] == meter && sums[0] < meter {
        (b, a, sums[0])
    } else {
        return;
    };
    let anchors: Vec<_> = reference.iter().collect();
    let mut end = 0;
    for n in shorter {
        n.onset = projected_onset(&anchors, n.event.x, slop).clamp(end, meter - remaining);
        end = n.onset + n.duration();
        remaining -= n.duration();
    }
}

// Place a sustained auxiliary line against actual rhythmic anchors from either staff.
fn voice_timeline<'a>(
    events: &[Vec<&'a Event>; 2],
    slop: f32,
    meter: Option<u32>,
) -> [Vec<Timed<'a>>; 4] {
    // The engraver centres a full-bar rest for readability. Its x does not
    // represent a halfway attack and must never displace another staff's notes.
    let mut strands: [Vec<&Event>; 4] = std::array::from_fn(|_| Vec::new());
    for (staff, items) in events.iter().enumerate() {
        for &e in items {
            strands[staff + 2 * usize::from(e.auxiliary)].push(e);
        }
    }
    let full_rests: [Option<Timed<'a>>; 4] = std::array::from_fn(|i| {
        let duration = meter.filter(|&n| n > 0)?;
        if matches!(strands[i].as_slice(), [e] if e.steps.is_empty() && e.duration==16) {
            let event = strands[i].pop().unwrap();
            Some(Timed {
                event,
                onset: 0,
                measure_rest: Some(duration),
            })
        } else {
            None
        }
    });
    let [primary_u, primary_l, aux_u, aux_l] = strands;
    let primary = [primary_u, primary_l];
    let mut main = time_events(&primary, slop);
    if let Some(meter) = meter.filter(|m| *m > 0) {
        apply_meter(&mut main, meter, slop);
    }
    let mut auxiliary: [Vec<Timed<'a>>; 2] = [Vec::new(), Vec::new()];
    let mut anchors: Vec<_> = main.iter().flatten().collect();
    anchors.sort_by(|a, b| a.event.x.total_cmp(&b.event.x));
    for (lane, notes) in [aux_u, aux_l].iter().enumerate() {
        let mut end = 0;
        for &event in notes {
            let onset = projected_onset(&anchors, event.x, slop).max(end);
            auxiliary[lane].push(Timed {
                event,
                onset,
                measure_rest: None,
            });
            end = onset + event.duration;
        }
    }
    let [upper, lower] = main;
    let [upper_aux, lower_aux] = auxiliary;
    let mut voices = [upper, lower, upper_aux, lower_aux];
    for (notes, rest) in voices.iter_mut().zip(full_rests) {
        notes.extend(rest);
    }
    voices
}

type Accidentals = BTreeMap<(i32, u32), i8>;

fn escaped(s: &str) -> String {
    // Match the XML 1.0 Char production, including the two forbidden BMP noncharacters.
    s.chars()
        .filter(|&c| matches!(c,'\t'|'\n'|'\r'|' '..='\u{d7ff}'|'\u{e000}'..='\u{fffd}'|'\u{10000}'..='\u{10ffff}'))
        .collect::<String>()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn clef_def(clef: Clef) -> (&'static str, i32, i32) {
    // Third value is the diatonic index of the bottom line, C0 = 0.
    match clef {
        Clef::Treble => ("G", 2, 30),
        Clef::Bass => ("F", 4, 18),
        Clef::Alto => ("C", 3, 24),
        Clef::Tenor => ("C", 4, 22),
    }
}

fn key_alter(diatonic: i64, fifths: i8) -> i8 {
    let order = if fifths >= 0 {
        [3, 0, 4, 1, 5, 2, 6]
    } else {
        [6, 2, 5, 1, 4, 0, 3]
    };
    if order[..fifths.unsigned_abs() as usize].contains(&(diatonic.rem_euclid(7) as usize)) {
        fifths.signum()
    } else {
        0
    }
}

fn pitch(xml: &mut String, diatonic: i64, alter: i8) -> Result<(), String> {
    let octave = diatonic.div_euclid(7);
    if !(0..=9).contains(&octave) {
        return Err(crate::messages::bad_octave(octave));
    }
    let name = ["C", "D", "E", "F", "G", "A", "B"][diatonic.rem_euclid(7) as usize];
    write!(xml, "<pitch><step>{name}</step>").unwrap();
    if alter != 0 {
        write!(xml, "<alter>{alter}</alter>").unwrap();
    }
    write!(xml, "<octave>{octave}</octave></pitch>").unwrap();
    Ok(())
}

fn note_type(ticks: u32) -> Option<(&'static str, bool)> {
    Some(match ticks {
        1 => ("16th", false),
        2 => ("eighth", false),
        3 => ("eighth", true),
        4 => ("quarter", false),
        6 => ("quarter", true),
        8 => ("half", false),
        12 => ("half", true),
        16 => ("whole", false),
        24 => ("whole", true),
        32 => ("breve", false),
        _ => return None,
    })
}

struct NoteContext<'a, 'b> {
    grand: bool,
    clef: Clef,
    key: i8,
    accidentals: &'a Accidentals,
    engraving: &'a Engraving<'b>,
}

fn lane_notes(
    xml: &mut String,
    notes: &[Timed<'_>],
    lane: usize,
    cx: &NoteContext<'_, '_>,
) -> Result<u32, String> {
    let grand = cx.grand;
    let voice = lane + 1;
    let staff_number = lane % 2 + 1;
    let mut pos = 0;
    for timed in notes {
        if timed.onset > pos {
            write!(
                xml,
                "<forward><duration>{}</duration><voice>{voice}</voice>",
                timed.onset - pos
            )
            .unwrap();
            if grand {
                write!(xml, "<staff>{staff_number}</staff>").unwrap();
            }
            xml.push_str("</forward>\n");
        }
        let event = timed.event;
        for i in 0..event.steps.len().max(1) {
            xml.push_str("<note>");
            if i > 0 {
                xml.push_str("<chord/>");
            }
            let explicit = event.alters.get(i).copied().flatten();
            let ends = event
                .steps
                .get(i)
                .map(|&s| cx.engraving.endpoints(event, s))
                .unwrap_or_default();
            if let Some(&step) = event.steps.get(i) {
                let carried = cx
                    .accidentals
                    .range((step, 0)..=(step, timed.onset))
                    .next_back()
                    .map(|(_, a)| *a);
                let diatonic = i64::from(clef_def(cx.clef).2) + i64::from(step);
                let nominal = carried.unwrap_or_else(|| key_alter(diatonic, cx.key));
                let tied = cx
                    .engraving
                    .tied_alters
                    .get(&(std::ptr::from_ref(event), step))
                    .copied();
                let alter = explicit.or(tied).unwrap_or(nominal);
                pitch(xml, diatonic, alter)?;
            } else if timed.measure_rest.is_some() {
                xml.push_str("<rest measure=\"yes\"/>");
            } else {
                xml.push_str("<rest/>");
            }
            write!(xml, "<duration>{}</duration>", timed.duration()).unwrap();
            engraving::sound_ties(xml, ends);
            write!(xml, "<voice>{voice}</voice>").unwrap();
            if let Some((kind, dot)) =
                note_type(event.duration).filter(|_| timed.measure_rest.is_none())
            {
                write!(xml, "<type>{kind}</type>").unwrap();
                if dot {
                    xml.push_str("<dot/>");
                }
            }
            if let Some(alter) = explicit {
                let name = match alter {
                    -2 => "flat-flat",
                    -1 => "flat",
                    0 => "natural",
                    1 => "sharp",
                    2 => "double-sharp",
                    _ => return Err(crate::messages::bad_accidental().into()),
                };
                write!(xml, "<accidental>{name}</accidental>").unwrap();
            }
            if grand {
                write!(xml, "<staff>{staff_number}</staff>").unwrap();
            }
            engraving::notations(xml, ends);
            xml.push_str("</note>\n");
        }
        pos = timed.onset + timed.duration();
    }
    Ok(pos)
}

struct State {
    clefs: [Option<Clef>; 2],
    fifths: Option<i8>,
    time: Option<(u8, u8)>,
}

fn attributes(
    xml: &mut String,
    rows: &PartStaves<'_>,
    shared_time: Option<(u8, u8)>,
    state: &mut State,
    grand: bool,
    first: bool,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let mut attr = String::new();
    if first {
        attr.push_str("<divisions>4</divisions>");
    }
    if let Some(key) = rows.iter().flatten().find_map(|r| r.header.fifths) {
        if !(-7..=7).contains(&key) {
            return Err(crate::messages::bad_key().into());
        }
        if state.fifths != Some(key) {
            write!(attr, "<key><fifths>{key}</fifths></key>").unwrap();
            state.fifths = Some(key);
        }
    }
    if let Some((beats, unit)) = rows
        .iter()
        .flatten()
        .find_map(|r| r.header.time)
        .or(shared_time)
    {
        if beats == 0 || unit == 0 {
            return Err(crate::messages::bad_time().into());
        }
        if state.time != Some((beats, unit)) {
            write!(
                attr,
                "<time><beats>{beats}</beats><beat-type>{unit}</beat-type></time>"
            )
            .unwrap();
            state.time = Some((beats, unit));
        }
    }
    if first && grand {
        attr.push_str("<staves>2</staves>");
    }
    for (i, row) in rows.iter().enumerate().take(if grand { 2 } else { 1 }) {
        let actual = row.and_then(|r| r.header.clef);
        let selected = actual.or(state.clefs[i]).unwrap_or_else(|| {
            warnings.push(crate::messages::clef_guess(i + 1));
            if i == 1 {
                Clef::Bass
            } else {
                Clef::Treble
            }
        });
        if state.clefs[i] != Some(selected) {
            let (sign, line, _) = clef_def(selected);
            if grand {
                write!(attr, "<clef number=\"{}\">", i + 1).unwrap();
            } else {
                attr.push_str("<clef>");
            }
            write!(attr, "<sign>{sign}</sign><line>{line}</line></clef>").unwrap();
            state.clefs[i] = Some(selected);
        }
    }
    if !attr.is_empty() {
        writeln!(xml, "<attributes>{attr}</attributes>").unwrap();
    }
    Ok(())
}

fn render_part(
    pages: &[MusicPage<'_>],
    part: Option<usize>,
    grand: bool,
    marks: &Engraving<'_>,
    warnings: &mut Vec<String>,
) -> Result<String, String> {
    let mut state = State {
        clefs: [None, None],
        fifths: None,
        time: None,
    };
    let mut measures = String::new();
    let mut number = 0;
    for (p, (pdf_page, systems)) in pages.iter().enumerate() {
        for (s, system) in systems.iter().enumerate() {
            let rows = match part {
                Some(index) => [Some(system.rows[index]), None],
                None => [system.rows.first().copied(), system.rows.get(1).copied()],
            };
            let bars = &system.bars;
            let directions = marks.directions(&rows, bars);
            let final_measure = bars.len();
            let mut buckets: Vec<[Vec<&Event>; 2]> =
                (0..=bars.len()).map(|_| [Vec::new(), Vec::new()]).collect();
            for (lane, row) in rows.iter().enumerate() {
                let Some(row) = row else {
                    continue;
                };
                if row.events.is_empty() {
                    warnings.push(crate::messages::no_events(pdf_page + 1, s + 1, lane + 1));
                }
                for event in &row.events {
                    if event.duration == 0 || !event.x.is_finite() {
                        return Err(crate::messages::bad_duration().into());
                    }
                    let m = bars.partition_point(|&x| x < event.x);
                    buckets[m][lane].push(event);
                }
            }
            let spacing = rows
                .iter()
                .flatten()
                .map(|r| r.staff.spacing)
                .fold(1.0, f32::max);
            for (m, mut events) in buckets.into_iter().enumerate() {
                for lane in &mut events {
                    lane.sort_by(|a, b| a.x.total_cmp(&b.x));
                }
                let mut body = String::new();
                if m == 0 {
                    if p > 0 && s == 0 {
                        writeln!(
                            body,
                            "<print new-page=\"yes\" page-number=\"{}\"/>",
                            pdf_page + 1
                        )
                        .unwrap();
                    } else if p == 0 && s == 0 && *pdf_page > 0 {
                        writeln!(body, "<print page-number=\"{}\"/>", pdf_page + 1).unwrap();
                    } else if s > 0 {
                        body.push_str("<print new-system=\"yes\"/>\n");
                    }
                    attributes(
                        &mut body,
                        &rows,
                        system.rows.iter().find_map(|r| r.header.time),
                        &mut state,
                        grand,
                        number == 0,
                        warnings,
                    )?;
                }
                let meter = state.time.map(|(b, u)| u32::from(b) * 16 / u32::from(u));
                let timed = voice_timeline(&events, spacing * 0.68, meter);
                let left = m.checked_sub(1).map(|p| bars[p]).unwrap_or_else(|| {
                    rows.iter()
                        .flatten()
                        .map(|r| r.header.music_start)
                        .max()
                        .unwrap_or_default() as f32
                });
                let right = bars.get(m).copied().unwrap_or_else(|| {
                    rows.iter()
                        .flatten()
                        .map(|r| r.staff.right)
                        .max()
                        .unwrap_or_default() as f32
                });
                let measured_length = timed
                    .iter()
                    .flatten()
                    .map(|n| n.onset + n.duration())
                    .max()
                    .unwrap_or(0);
                let beat_count = meter.unwrap_or(0);
                let end = if measured_length == 0 {
                    beat_count
                } else {
                    measured_length
                };
                engraving::write_directions(
                    &mut body,
                    &directions[m],
                    &timed,
                    (left, right),
                    end,
                    spacing,
                    grand,
                );
                // Accidentals govern the same diatonic pitch and octave in every
                // voice on this staff, in chronological rather than XML order.
                let mut accidentals: [Accidentals; 2] = Default::default();
                for (lane, notes) in timed.iter().enumerate() {
                    for n in notes {
                        for (&pitch, &alter) in n.event.steps.iter().zip(&n.event.alters) {
                            if let Some(alter) = alter {
                                accidentals[lane % 2].insert((pitch, n.onset), alter);
                            }
                        }
                    }
                }
                let mut elapsed = 0;
                let mut cursor = 0;
                for (lane, notes) in timed.iter().enumerate() {
                    if notes.is_empty() {
                        continue;
                    }
                    if cursor > 0 {
                        writeln!(body, "<backup><duration>{cursor}</duration></backup>").unwrap();
                    }
                    let cx = NoteContext {
                        grand,
                        clef: state.clefs[lane % 2].unwrap(),
                        key: state.fifths.unwrap_or(0),
                        accidentals: &accidentals[lane % 2],
                        engraving: marks,
                    };
                    cursor = lane_notes(&mut body, notes, lane, &cx)?;
                    elapsed = elapsed.max(cursor);
                }
                let beats = meter;
                if elapsed == 0 {
                    if let Some(n) = beats.filter(|n| *n > 0) {
                        writeln!(body, "<forward><duration>{n}</duration></forward>").unwrap();
                    }
                    warnings.push(crate::messages::empty_bar(number + 1));
                }
                number += 1;
                let is_last = p + 1 == pages.len() && s + 1 == systems.len() && m == final_measure;
                let mut implicit = "";
                if let Some(expected) = beats {
                    if elapsed > expected
                        || (elapsed > 0 && elapsed < expected && number != 1 && !is_last)
                    {
                        warnings.push(crate::messages::rhythm(number, elapsed, expected));
                    }
                    if elapsed > 0 && elapsed < expected {
                        implicit = " implicit=\"yes\"";
                    }
                }
                writeln!(
                    measures,
                    "<measure number=\"{number}\"{implicit}>\n{body}</measure>"
                )
                .unwrap();
            }
        }
    }
    Ok(measures)
}

#[cfg(test)]
pub fn write_score(pages: &[Page], title: &str, output: &Path) -> Result<Vec<String>, String> {
    write_score_with_marks(pages, &[], title, output)
}

pub fn write_score_with_marks(
    pages: &[Page],
    marks: &[PageMarks],
    title: &str,
    output: &Path,
) -> Result<Vec<String>, String> {
    let mut warnings = Vec::new();
    let mut pages_with_music = Vec::new();
    for (i, page) in pages.iter().enumerate() {
        if page.iter().all(|r| r.events.is_empty()) {
            warnings.push(crate::messages::skipped_page(i + 1));
            continue;
        }
        let mut rows: Vec<_> = page.iter().collect();
        rows.sort_by(|a, b| a.staff.top.total_cmp(&b.staff.top));
        pages_with_music.push((i, systems(rows)?));
    }
    if pages_with_music.is_empty() {
        return Err(crate::messages::empty_score().into());
    }
    // A printed meter in any part applies to the whole opening system.
    let opening_system = &pages_with_music[0].1[0];
    if opening_system
        .rows
        .iter()
        .all(|row| row.header.time.is_none())
    {
        warnings.push(crate::messages::opening_meter_unknown().into());
    }
    let mut sizes = pages_with_music
        .iter()
        .flat_map(|(_, systems)| systems.iter().map(|sys| sys.rows.len()));
    let first_size = sizes.next().unwrap();
    let (min_size, max_size) = sizes.fold((first_size, first_size), |(lo, hi), n| {
        (lo.min(n), hi.max(n))
    });
    let ensemble = max_size > 2;
    if ensemble && min_size != max_size {
        return Err(crate::messages::changing_parts(min_size, max_size));
    }
    let grand = max_size == 2;
    let count = if ensemble { max_size } else { 1 };
    if ensemble {
        warnings.push(crate::messages::ensemble(count));
    }
    let marks = Engraving::collect(pages, &pages_with_music, marks, ensemble, &mut warnings);
    let mut definitions = String::new();
    let mut parts = String::new();
    for i in 0..count {
        let n = i + 1;
        let name = if ensemble {
            format!("Part {n}")
        } else if grand {
            "Grand staff".into()
        } else {
            "Music".into()
        };
        let mut part_warnings = Vec::new();
        let music = render_part(
            &pages_with_music,
            ensemble.then_some(i),
            grand,
            &marks,
            &mut part_warnings,
        )?;
        if ensemble {
            warnings.extend(
                part_warnings
                    .into_iter()
                    .map(|w| crate::messages::part_warning(n, w)),
            );
        } else {
            warnings.extend(part_warnings);
        }
        writeln!(
            definitions,
            "<score-part id=\"P{n}\"><part-name>{name}</part-name></score-part>"
        )
        .unwrap();
        writeln!(parts, "<part id=\"P{n}\">\n{music}</part>").unwrap();
    }
    let mut xml=format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"4.0\">\n<work><work-title>{}</work-title></work>\n<identification><encoding><software>PDF to MusicXML</software></encoding>",escaped(title));
    if !warnings.is_empty() {
        xml.push_str("<miscellaneous>");
        for message in &warnings {
            write!(
                xml,
                "<miscellaneous-field name=\"recognition-warning\">{}</miscellaneous-field>",
                escaped(message)
            )
            .unwrap();
        }
        xml.push_str("</miscellaneous>");
    }
    write!(
        xml,
        "</identification>\n<part-list>\n{definitions}</part-list>\n{parts}</score-partwise>\n"
    )
    .unwrap();
    std::fs::write(output, xml).map_err(crate::messages::save_score)?;
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxmltree::Document;

    fn note(x: f32, steps: &[i32], duration: u32) -> Event {
        Event {
            x,
            steps: steps.to_vec(),
            alters: vec![None; steps.len()],
            auxiliary: false,
            duration,
        }
    }
    fn row(y: f32, joined: bool, events: Vec<Event>) -> RecognizedStaff {
        RecognizedStaff {
            staff: Staff {
                left: 10,
                right: 330,
                top: y,
                spacing: 10.0,
                bars: vec![10, 170, 330],
                joins_next: joined,
            },
            header: Header {
                clef: Some(Clef::Treble),
                fifths: Some(3),
                time: Some((2, 4)),
                music_start: 30,
            },
            events,
        }
    }

    #[test]
    fn cross_staff_run_and_chord_preserve_onsets() {
        let upper = row(
            20.0,
            true,
            vec![
                note(90.0, &[1, 3], 2),
                note(125.0, &[1], 2),
                note(210.0, &[0], 8),
            ],
        );
        let lower = row(
            125.0,
            false,
            vec![
                note(40.0, &[0], 2),
                note(65.0, &[0], 2),
                note(210.0, &[], 8),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.xml");
        assert!(write_score(&[vec![lower, upper]], "Left & right", &path)
            .unwrap()
            .is_empty());
        let data = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&data).unwrap();
        let measures: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("measure"))
            .collect();
        assert_eq!(measures.len(), 2);
        let a = measures[0];
        let first_duration = |name| {
            a.children()
                .find(|n| n.has_tag_name(name))
                .unwrap()
                .children()
                .find(|n| n.has_tag_name("duration"))
                .unwrap()
                .text()
                .unwrap()
        };
        assert_eq!(first_duration("forward"), "4");
        assert_eq!(first_duration("backup"), "8");
        assert_eq!(
            a.descendants().filter(|n| n.has_tag_name("chord")).count(),
            1
        );
        assert!(data.contains("<work-title>Left &amp; right</work-title>"));
        assert!(data.contains("<clef number=\"2\"><sign>G</sign>"));
    }

    #[test]
    fn accidental_is_octave_specific_and_resets_at_barline() {
        let mut f = note(45.0, &[1], 2);
        f.alters[0] = Some(0);
        let staff = row(
            20.0,
            false,
            vec![
                f,
                note(75.0, &[1], 2),
                note(100.0, &[8], 4),
                note(240.0, &[1], 8),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.xml");
        write_score(&[vec![staff]], "Accidentals", &path).unwrap();
        let data = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&data).unwrap();
        let alters: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("pitch"))
            .map(|p| {
                p.children()
                    .find(|n| n.has_tag_name("alter"))
                    .and_then(|n| n.text())
                    .unwrap_or("0")
            })
            .collect();
        assert_eq!(alters, ["0", "0", "1", "1"]);
        assert_eq!(data.matches("<accidental>natural</accidental>").count(), 1);
    }

    #[test]
    fn rhythmic_overflow_remains_visible_and_is_reported() {
        let staff = row(
            20.0,
            false,
            vec![
                note(45.0, &[0], 8),
                note(80.0, &[0], 4),
                note(200.0, &[0], 8),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.xml");
        let warnings = write_score(&[vec![staff]], "Overflow", &path).unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].starts_with(crate::messages::text("Measure 1:", "Такт 1:")));
        assert!(std::fs::read_to_string(path)
            .unwrap()
            .contains(&warnings[0]));
    }

    #[test]
    fn held_bass_uses_a_separate_voice_with_a_measure_aligned_backup() {
        let upper = row(
            20.0,
            true,
            vec![
                note(45.0, &[2], 4),
                note(95.0, &[1], 4),
                note(210.0, &[0], 8),
            ],
        );
        let mut pedal = note(45.0, &[-3], 8);
        pedal.auxiliary = true;
        let lower = row(
            125.0,
            false,
            vec![
                pedal,
                note(45.0, &[], 4),
                note(95.0, &[1], 4),
                note(210.0, &[], 8),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.xml");
        assert!(write_score(&[vec![upper, lower]], "Voices", &path)
            .unwrap()
            .is_empty());
        let data = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&data).unwrap();
        let pedal = doc
            .descendants()
            .find(|n| {
                n.has_tag_name("note")
                    && n.children()
                        .any(|c| c.has_tag_name("voice") && c.text() == Some("4"))
            })
            .unwrap();
        assert!(pedal
            .children()
            .any(|c| c.has_tag_name("staff") && c.text() == Some("2")));
        let backup = pedal.prev_sibling_element().unwrap();
        assert!(
            backup.has_tag_name("backup")
                && backup
                    .children()
                    .any(|c| c.has_tag_name("duration") && c.text() == Some("8"))
        );
    }

    #[test]
    fn double_stemmed_head_keeps_two_durations_at_the_same_onset() {
        let mut eighth = note(216.0, &[2], 2);
        eighth.auxiliary = true;
        let staff = row(
            20.0,
            false,
            vec![
                note(45.0, &[0], 8),
                note(210.0, &[0], 1),
                note(216.0, &[2], 1),
                eighth,
                note(233.0, &[1], 6),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-stems.xml");
        assert!(write_score(&[vec![staff]], "Shared head", &path)
            .unwrap()
            .is_empty());
        let data = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&data).unwrap();
        let measure = doc
            .descendants()
            .find(|n| n.has_tag_name("measure") && n.attribute("number") == Some("2"))
            .unwrap();
        let mut cursor = 0;
        let mut shared = Vec::new();
        for element in measure.children().filter(|n| n.is_element()) {
            let duration: i32 = element
                .children()
                .find(|n| n.has_tag_name("duration"))
                .unwrap()
                .text()
                .unwrap()
                .parse()
                .unwrap();
            match element.tag_name().name() {
                "backup" => cursor -= duration,
                "forward" => cursor += duration,
                "note" => {
                    if element
                        .descendants()
                        .any(|n| n.has_tag_name("step") && n.text() == Some("G"))
                    {
                        let voice = element
                            .children()
                            .find(|n| n.has_tag_name("voice"))
                            .unwrap()
                            .text()
                            .unwrap();
                        shared.push((voice, cursor, duration));
                    }
                    cursor += duration;
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(shared, [("1", 1, 1), ("3", 1, 2)]);
    }

    #[test]
    fn three_staff_ensemble_preserves_parts_and_shared_bars_over_system_break() {
        let line = |top, joined, clef, key| {
            let mut r = row(top, joined, vec![note(45.0, &[0], 8), note(210.0, &[0], 8)]);
            r.header.clef = Some(clef);
            r.header.fifths = Some(key);
            // Lower staves have neither a readable center bar nor a printed meter.
            if clef != Clef::Treble {
                r.staff.bars = vec![10, 330];
                r.header.time = None;
            }
            r
        };
        let mut page = Vec::new();
        for top in [20.0, 480.0] {
            page.push(line(top, true, Clef::Treble, 1));
            page.push(line(top + 110.0, true, Clef::Alto, -1));
            page.push(line(top + 220.0, false, Clef::Bass, 0));
        }
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("ensemble.musicxml");
        let warnings = write_score(&[page], "Trio", &path).unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains(crate::messages::text("Detected 3 parts", "партий: 3")));
        let xml = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&xml).unwrap();
        let declared: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("score-part"))
            .map(|n| n.attribute("id").unwrap())
            .collect();
        assert_eq!(declared, ["P1", "P2", "P3"]);
        let parts: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("part"))
            .collect();
        assert_eq!(parts.len(), 3);
        for (i, p) in parts.iter().enumerate() {
            assert_eq!(p.attribute("id"), Some(declared[i]));
            assert!(p
                .descendants()
                .any(|n| n.has_tag_name("sign") && n.text() == Some(["G", "C", "F"][i])));
            assert!(p
                .descendants()
                .any(|n| n.has_tag_name("fifths") && n.text() == Some(["1", "-1", "0"][i])));
            assert!(p
                .descendants()
                .any(|n| n.has_tag_name("beats") && n.text() == Some("2")));
            let measures: Vec<_> = p.children().filter(|n| n.has_tag_name("measure")).collect();
            let numbers: Vec<_> = measures
                .iter()
                .map(|m| m.attribute("number").unwrap())
                .collect();
            assert_eq!(numbers, ["1", "2", "3", "4"]);
            assert!(measures[2]
                .children()
                .any(|n| n.has_tag_name("print") && n.attribute("new-system") == Some("yes")));
            for m in measures {
                assert_eq!(m.children().filter(|n| n.has_tag_name("note")).count(), 1);
            }
        }
        let ambiguous = vec![
            line(10., true, Clef::Treble, 1),
            line(80., true, Clef::Alto, 0),
            line(150., false, Clef::Bass, -1),
            line(260., true, Clef::Treble, 1),
            line(340., false, Clef::Bass, 0),
        ];
        let out = temp.path().join("unknown.musicxml");
        assert!(write_score(&[ambiguous], "Changing ensemble", &out)
            .unwrap_err()
            .contains(crate::messages::text("matched reliably", "сопоставить")));
        assert!(!out.exists());
    }

    #[test]
    fn expression_marks_keep_exact_pitches_voices_and_measure_offsets() {
        use crate::marks::{Anchor, Curve, Direction, DirectionKind::*, Kind, PageMarks, Side};
        let mut start = note(45.0, &[1, 3], 8);
        start.alters[0] = Some(0);
        let upper = row(
            20.0,
            true,
            vec![start, note(210.0, &[1, 3], 4), note(270.0, &[1], 4)],
        );
        let rest_row = |top| row(top, false, vec![note(45.0, &[], 8), note(210.0, &[], 8)]);
        let second = row(320.0, true, vec![note(45.0, &[2], 8), note(210.0, &[4], 8)]);
        let lower = row(
            425.0,
            false,
            vec![note(45.0, &[0], 8), note(210.0, &[2], 8)],
        );
        let pages = vec![vec![upper, rest_row(125.0), second, lower]];
        let anchor = |staff, event, step| Anchor { staff, event, step };
        let dir = |staff, x, kind| Direction {
            staff,
            x,
            kind,
            above: false,
        };
        let annotations = PageMarks {
            cross_page: Vec::new(),
            curves: vec![
                Curve {
                    start: anchor(0, 0, 1),
                    end: anchor(0, 1, 1),
                    side: Side::Below,
                    kind: Kind::Tie,
                },
                Curve {
                    start: anchor(0, 0, 3),
                    end: anchor(3, 0, 0),
                    side: Side::Above,
                    kind: Kind::Slur,
                },
                Curve {
                    start: anchor(0, 1, 3),
                    end: anchor(3, 1, 2),
                    side: Side::Below,
                    kind: Kind::Slur,
                },
            ],
            directions: vec![
                dir(0, 45., Dynamic("mf")),
                dir(1, 45., Crescendo),
                dir(1, 45., PedalStart),
                dir(1, 270., PedalChange),
                dir(3, 45., WedgeStop),
                dir(3, 210., PedalStop),
                dir(2, 45., PedalLineStart),
                dir(2, 210., PedalLineChange),
                dir(2, 315., PedalLineStop),
            ],
        };
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("annotated.musicxml");
        assert!(
            write_score_with_marks(&pages, &[annotations], "Marked score", &path)
                .unwrap()
                .is_empty()
        );
        let xml = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&xml).unwrap();
        let nodes = |tag| {
            doc.descendants()
                .filter(move |n| n.has_tag_name(tag))
                .collect::<Vec<_>>()
        };
        let mut ties = nodes("tie").into_iter();
        for kind in ["start", "stop"] {
            let sound = ties.next().unwrap();
            assert_eq!(sound.attribute("type"), Some(kind));
            let head = sound.parent().unwrap();
            assert!(head
                .descendants()
                .any(|n| n.has_tag_name("tied") && n.attribute("type") == Some(kind)));
            assert!(head
                .descendants()
                .any(|n| n.has_tag_name("step") && n.text() == Some("F")));
            assert!(!head.descendants().any(|n| n.has_tag_name("alter")));
        }
        assert!(ties.next().is_none());
        let ms = nodes("measure");
        let later_f = ms[1]
            .children()
            .filter(|n| n.has_tag_name("note"))
            .nth(2)
            .unwrap();
        assert!(later_f
            .descendants()
            .any(|n| n.has_tag_name("alter") && n.text() == Some("1")));
        let spans = nodes("slur");
        assert_eq!(spans.len(), 4);
        for id in ["1", "2"] {
            for kind in ["start", "stop"] {
                assert!(spans.iter().any(
                    |n| n.attribute("number") == Some(id) && n.attribute("type") == Some(kind)
                ));
            }
        }
        assert_eq!(nodes("mf").len(), 1);
        let wedge = nodes("wedge");
        assert_eq!(wedge.len(), 2);
        assert!(wedge.iter().all(|n| n.attribute("number") == Some("2")));
        let pedals = nodes("pedal");
        assert_eq!(pedals.len(), 6);
        let change = pedals
            .iter()
            .find(|n| n.attribute("type") == Some("change") && n.attribute("line") == Some("no"))
            .unwrap();
        let d = change
            .ancestors()
            .find(|n| n.has_tag_name("direction"))
            .unwrap();
        assert!(d
            .children()
            .any(|n| n.has_tag_name("staff") && n.text() == Some("2")));
        assert!(d.children().any(|n| n.has_tag_name("offset")
            && n.text() == Some("4")
            && n.attribute("sound") == Some("yes")));
        let baseline = temp.path().join("plain.musicxml");
        write_score(&pages, "Marked score", &baseline).unwrap();
        let plain = std::fs::read_to_string(baseline).unwrap();
        let baseline = Document::parse(&plain).unwrap();
        let timing = |d: &Document| {
            d.descendants()
                .filter(|n| n.has_tag_name("duration"))
                .map(|n| n.text().unwrap().parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(timing(&doc), timing(&baseline));
    }

    #[test]
    fn matched_fragments_can_tie_one_chord_pitch_across_pdf_pages() {
        use crate::marks::{Anchor, Curve, Kind, PageMarks, Side};
        let mut tied = note(210., &[1, 3], 8);
        tied.alters[0] = Some(0);
        let pages = vec![
            vec![row(20., false, vec![note(45., &[4], 8), tied])],
            vec![row(
                20.,
                false,
                vec![note(45., &[1, 4], 8), note(210., &[2], 8)],
            )],
        ];
        let arc = |from, to| Curve {
            start: Anchor {
                staff: 0,
                event: 1,
                step: from,
            },
            end: Anchor {
                staff: 0,
                event: 0,
                step: to,
            },
            kind: Kind::Tie,
            side: Side::Above,
        };
        let marks = [
            PageMarks {
                cross_page: vec![arc(1, 1), arc(3, 4)],
                ..PageMarks::default()
            },
            PageMarks::default(),
        ];
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("page-turn.musicxml");
        assert!(write_score_with_marks(&pages, &marks, "Page turn", &path)
            .unwrap()
            .is_empty());
        let xml = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&xml).unwrap();
        let measures: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("measure"))
            .collect();
        assert_eq!(measures.len(), 4);
        for (m, role) in [(measures[1], "start"), (measures[2], "stop")] {
            let tie = m.descendants().find(|n| n.has_tag_name("tie")).unwrap();
            assert_eq!(tie.attribute("type"), Some(role));
            let head = tie.parent().unwrap();
            assert!(head
                .descendants()
                .any(|n| n.has_tag_name("step") && n.text() == Some("F")));
            assert!(!head.descendants().any(|n| n.has_tag_name("alter")));
            assert_eq!(
                m.descendants().filter(|n| n.has_tag_name("tied")).count(),
                1
            );
            // The other printed curve connects different pitches; it cannot be a sound tie.
            assert_eq!(
                m.descendants()
                    .filter(|n| n.has_tag_name("slur") && n.attribute("type") == Some(role))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn complete_staff_rhythm_takes_precedence_over_horizontal_spacing() {
        let upper = [note(20., &[1], 4), note(85., &[2], 4), note(120., &[3], 4)];
        let lower = [note(42., &[0], 8), note(122., &[1], 4)];
        let timed = voice_timeline(
            &[upper.iter().collect(), lower.iter().collect()],
            5.,
            Some(12),
        );
        assert_eq!(
            timed[0].iter().map(|n| n.onset).collect::<Vec<_>>(),
            [0, 4, 8]
        );
        assert_eq!(timed[1].iter().map(|n| n.onset).collect::<Vec<_>>(), [0, 8]);
        let late = note(155., &[1], 4);
        let timed = voice_timeline(&[upper.iter().collect(), vec![&late]], 5., Some(12));
        assert_eq!(timed[1][0].onset, 8);
    }

    #[test]
    fn centered_full_bar_rest_occupies_three_beats_while_other_staff_plays() {
        let mut upper = row(
            20.0,
            true,
            vec![
                note(45.0, &[0], 4),
                note(95.0, &[1], 4),
                note(145.0, &[2], 4),
                note(210.0, &[0], 12),
            ],
        );
        upper.header.time = Some((3, 4));
        let mut lower = row(
            125.0,
            false,
            vec![note(100.0, &[], 16), note(210.0, &[], 16)],
        );
        lower.header.time = None;
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("three-beats-rest.musicxml");
        assert!(write_score(&[vec![upper, lower]], "3/4", &path)
            .unwrap()
            .is_empty());
        let xml = std::fs::read_to_string(&path).unwrap();
        let doc = Document::parse(&xml).unwrap();
        let rs: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("rest"))
            .collect();
        assert_eq!(rs.len(), 2);
        for r in rs {
            assert_eq!(r.attribute("measure"), Some("yes"));
            assert!(r
                .parent()
                .unwrap()
                .children()
                .any(|n| n.has_tag_name("duration") && n.text() == Some("12")));
        }
        assert!(!doc.descendants().any(|n| n.has_tag_name("forward")));
        let mut long = row(
            20.0,
            false,
            vec![
                note(45.0, &[], 16),
                note(120.0, &[1], 4),
                note(210.0, &[], 16),
            ],
        );
        long.header.time = Some((5, 4));
        write_score(&[vec![long]], "5/4", &path).unwrap();
        let xml = std::fs::read_to_string(path).unwrap();
        let doc = Document::parse(&xml).unwrap();
        let rs: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("rest"))
            .collect();
        assert_eq!(rs[0].attribute("measure"), None);
        assert!(rs[0]
            .parent()
            .unwrap()
            .children()
            .any(|n| n.has_tag_name("duration") && n.text() == Some("16")));
        assert_eq!(rs[1].attribute("measure"), Some("yes"));
        assert!(rs[1]
            .parent()
            .unwrap()
            .children()
            .any(|n| n.has_tag_name("duration") && n.text() == Some("20")));
    }

    #[test]
    fn blank_pages_are_reported_with_pdf_page_numbers() {
        let music = || {
            vec![row(
                20.0,
                false,
                vec![note(45.0, &[0], 8), note(215.0, &[1], 8)],
            )]
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.xml");
        let warnings =
            write_score(&[vec![], music(), vec![], music()], "With covers", &path).unwrap();
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].starts_with(crate::messages::text("Skipped page 1", "Страница 1 ")));
        assert!(warnings[1].starts_with(crate::messages::text("Skipped page 3", "Страница 3 ")));
        let data = std::fs::read_to_string(path).unwrap();
        assert!(data.contains("<print page-number=\"2\"/>"));
        assert!(data.contains("<print new-page=\"yes\" page-number=\"4\"/>"));
        assert!(write_score(&[vec![], vec![]], "No score", &dir.path().join("empty.xml")).is_err());
    }
}
