use super::{escaped, MusicPage, Page, PartStaves, Timed};
use crate::heads::Event;
use crate::marks::{Anchor, Direction, DirectionKind, Kind, PageMarks, Side};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

#[derive(Clone, Copy)]
pub(super) struct Endpoint {
    kind: Kind,
    side: Side,
    start: bool,
    number: u8,
}

#[derive(Default)]
pub(super) struct Engraving<'a> {
    notes: HashMap<(*const Event, i32), Vec<Endpoint>>,
    pub(super) tied_alters: HashMap<(*const Event, i32), i8>,
    directions: HashMap<*const super::RecognizedStaff, Vec<&'a Direction>>,
}

type Position = (usize, usize, u32);
struct Span<'a> {
    first: (&'a Event, i32),
    last: (&'a Event, i32),
    pitch: Option<(i64, i8, i64, Option<i8>)>,
    from: Position,
    to: Position,
    part: usize,
    side: Side,
    kind: Kind,
}

impl<'a> Engraving<'a> {
    pub(super) fn collect(
        pages: &'a [Page],
        layout: &[MusicPage<'a>],
        marks: &'a [PageMarks],
        ensemble: bool,
        warnings: &mut Vec<String>,
    ) -> Self {
        let mut result = Self::default();
        let mut locations = HashMap::new();
        let mut clefs = HashMap::new();
        let mut keys = HashMap::new();
        for (page, systems) in layout {
            for (s, system) in systems.iter().enumerate() {
                let shared_key = system.rows.iter().find_map(|r| r.header.fifths);
                for (i, &row) in system.rows.iter().enumerate() {
                    let part = if ensemble { i } else { 0 };
                    let clef = *clefs
                        .entry(i)
                        .and_modify(|v| *v = row.header.clef.unwrap_or(*v))
                        .or_insert(row.header.clef.unwrap_or(if !ensemble && i == 1 {
                            crate::signatures::Clef::Bass
                        } else {
                            crate::signatures::Clef::Treble
                        }));
                    let key = if ensemble {
                        row.header.fifths
                    } else {
                        shared_key
                    };
                    let fifths = *keys
                        .entry(part)
                        .and_modify(|v| *v = key.unwrap_or(*v))
                        .or_insert(key.unwrap_or(0));
                    locations.insert(
                        std::ptr::from_ref(row),
                        (*page, s, part, clef, fifths, &system.bars),
                    );
                }
            }
        }
        let mut spans = Vec::new();
        for (p, page_marks) in marks.iter().enumerate() {
            let Some(page) = pages.get(p) else { continue };
            for d in &page_marks.directions {
                if let Some(row) = page.get(d.staff).filter(|_| d.x.is_finite()) {
                    result
                        .directions
                        .entry(std::ptr::from_ref(row))
                        .or_default()
                        .push(d);
                }
            }
            let anchor = |page_index: usize, a: &Anchor, tie: bool| {
                let row = pages.get(page_index)?.get(a.staff)?;
                let e = row.events.get(a.event)?;
                let &(p, s, part, clef, key, bars) = locations.get(&std::ptr::from_ref(row))?;
                let index = e.steps.iter().position(|&s| s == a.step)?;
                let written = e.alters.get(index).copied().flatten();
                let pitch = tie.then(|| {
                    let diatonic = i64::from(super::clef_def(clef).2) + i64::from(a.step);
                    let bar = bars.partition_point(|&x| x < e.x);
                    let prev_x = bar
                        .checked_sub(1)
                        .map(|i| bars[i])
                        .unwrap_or(f32::NEG_INFINITY);
                    let last = row
                        .events
                        .iter()
                        .filter(|n| n.x > prev_x && n.x <= e.x)
                        .filter_map(|n| {
                            n.steps
                                .iter()
                                .position(|&s| s == a.step)
                                .and_then(|i| n.alters.get(i).copied().flatten())
                                .map(|alter| (n.x, alter))
                        })
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                        .map(|(_, a)| a);
                    (
                        diatonic,
                        written
                            .or(last)
                            .unwrap_or_else(|| super::key_alter(diatonic, key.clamp(-7, 7))),
                        written,
                    )
                });
                Some(((p, s, e.x.max(0.0).to_bits()), (e, a.step), part, pitch))
            };
            let arcs = page_marks
                .curves
                .iter()
                .map(|c| (c, p))
                .chain(page_marks.cross_page.iter().map(|c| (c, p + 1)));
            for (c, end_page) in arcs {
                let tie = c.kind == Kind::Tie;
                let (
                    Some((from, first, part, start_pitch)),
                    Some((to, last, last_part, end_pitch)),
                ) = (anchor(p, &c.start, tie), anchor(end_page, &c.end, tie))
                else {
                    continue;
                };
                if from < to && part == last_part {
                    let pitch = start_pitch
                        .zip(end_pitch)
                        .map(|((f, a, _), (t, _, tw))| (f, a, t, tw));
                    spans.push(Span {
                        pitch,
                        first,
                        last,
                        from,
                        to,
                        part,
                        side: c.side,
                        kind: c.kind,
                    });
                }
            }
        }
        // MusicXML numbers distinguish overlapping spans. A stopped number may
        // immediately start a new span, including on the very same chord pitch.
        spans.sort_by_key(|s| (s.part, s.from, s.to));
        let mut active = BTreeMap::<(usize, bool), [Option<Position>; 16]>::new();
        for mut s in spans {
            if let Some((from, nominal, to, written_end)) = s.pitch {
                let source = (std::ptr::from_ref(s.first.0), s.first.1);
                let sounding = result.tied_alters.get(&source).copied().unwrap_or(nominal);
                if from == to && written_end.is_none_or(|a| a == sounding) {
                    result
                        .tied_alters
                        .insert((std::ptr::from_ref(s.last.0), s.last.1), sounding);
                } else {
                    // A printed curve joining different written pitches is a slur.
                    s.kind = Kind::Slur;
                }
            }
            let pool = active.entry((s.part, s.kind == Kind::Tie)).or_default();
            let Some(i) = pool
                .iter()
                .position(|used| used.is_none_or(|end| end <= s.from))
            else {
                warnings.push(crate::messages::curve_overlap().into());
                continue;
            };
            pool[i] = Some(s.to);
            for (key, start) in [(s.first, true), (s.last, false)] {
                result
                    .notes
                    .entry((std::ptr::from_ref(key.0), key.1))
                    .or_default()
                    .push(Endpoint {
                        kind: s.kind,
                        side: s.side,
                        start,
                        number: (i + 1) as u8,
                    });
            }
        }
        for ends in result.notes.values_mut() {
            ends.sort_by_key(|e| e.start);
        }
        result
    }

    pub(super) fn endpoints(&self, event: &Event, step: i32) -> &[Endpoint] {
        self.notes
            .get(&(std::ptr::from_ref(event), step))
            .map_or(&[], Vec::as_slice)
    }

    pub(super) fn directions(
        &self,
        rows: &PartStaves<'_>,
        bars: &[f32],
    ) -> Vec<Vec<(usize, &Direction)>> {
        let mut buckets: Vec<Vec<_>> = (0..=bars.len()).map(|_| Vec::new()).collect();
        for (lane, row) in rows.iter().enumerate() {
            let Some(row) = row else { continue };
            if let Some(items) = self.directions.get(&std::ptr::from_ref(*row)) {
                for &d in items {
                    let ending = matches!(
                        d.kind,
                        DirectionKind::WedgeStop
                            | DirectionKind::PedalLineStop
                            | DirectionKind::PedalStop
                    );
                    let measure =
                        bars.partition_point(|&bar| if ending { bar < d.x } else { bar <= d.x });
                    buckets[measure].push((lane, d));
                }
            }
        }
        for items in &mut buckets {
            items.sort_by(|a, b| a.1.x.total_cmp(&b.1.x));
        }
        buckets
    }
}

// Sound ties belong directly under <note>. Graphical ties and slurs are
// attached to the chosen chord pitch, after all note attributes.
pub(super) fn sound_ties(xml: &mut String, ends: &[Endpoint]) {
    for e in ends.iter().filter(|e| e.kind == Kind::Tie) {
        write!(
            xml,
            "<tie type=\"{}\"/>",
            if e.start { "start" } else { "stop" }
        )
        .unwrap();
    }
}

pub(super) fn notations(xml: &mut String, ends: &[Endpoint]) {
    if ends.is_empty() {
        return;
    }
    xml.push_str("<notations>");
    for e in ends {
        let tag = if e.kind == Kind::Tie { "tied" } else { "slur" };
        let place = if e.side == Side::Above {
            "above"
        } else {
            "below"
        };
        let kind = if e.start { "start" } else { "stop" };
        write!(
            xml,
            "<{tag} type=\"{kind}\" number=\"{}\" placement=\"{place}\"/>",
            e.number
        )
        .unwrap();
    }
    xml.push_str("</notations>");
}

fn beat(x: f32, timed: &[Vec<Timed<'_>>; 4], bounds: (f32, f32), end: u32, slop: f32) -> u32 {
    let (left, right) = bounds;
    let mut before: Option<&Timed<'_>> = None;
    let mut after: Option<&Timed<'_>> = None;
    for n in timed
        .iter()
        .take(2)
        .flatten()
        .filter(|n| n.measure_rest.is_none())
    {
        let nx = n.event.x;
        if nx <= x && before.is_none_or(|v| nx > v.event.x) {
            before = Some(n);
        }
        if nx >= x && after.is_none_or(|v| nx < v.event.x) {
            after = Some(n);
        }
    }
    let close = [before, after]
        .into_iter()
        .flatten()
        .min_by(|a, b| (a.event.x - x).abs().total_cmp(&(b.event.x - x).abs()));
    if let Some(n) = close.filter(|n| (n.event.x - x).abs() <= slop) {
        return n.onset;
    }
    let Some(a) = before else {
        return if after.is_none() && right > left {
            (((x - left) / (right - left)).clamp(0.0, 1.0) * end as f32).round() as u32
        } else {
            0
        };
    };
    let (to_x, to_t) = after.map(|b| (b.event.x, b.onset)).unwrap_or((right, end));
    if to_x <= a.event.x {
        return a.onset;
    }
    let f = ((x - a.event.x) / (to_x - a.event.x)).clamp(0.0, 1.0);
    a.onset + (f * to_t.saturating_sub(a.onset) as f32).round() as u32
}

pub(super) fn write_directions(
    xml: &mut String,
    items: &[(usize, &Direction)],
    timed: &[Vec<Timed<'_>>; 4],
    bounds: (f32, f32),
    end: u32,
    spacing: f32,
    grand: bool,
) {
    use DirectionKind::*;
    for &(lane, d) in items {
        let placement = if d.above { "above" } else { "below" };
        let staff = lane + 1;
        write!(xml, "<direction placement=\"{placement}\"><direction-type>").unwrap();
        match d.kind {
            Dynamic(text) => {
                xml.push_str("<dynamics>");
                match text {
                    "p" | "pp" | "ppp" | "pppp" | "ppppp" | "pppppp" | "f" | "ff" | "fff"
                    | "ffff" | "fffff" | "ffffff" | "mp" | "mf" | "sf" | "sfp" | "sfpp" | "fp"
                    | "rf" | "rfz" | "sfz" | "sffz" | "fz" | "n" | "pf" | "sfzp" => {
                        write!(xml, "<{text}/>").unwrap()
                    }
                    _ => write!(xml, "<other-dynamics>{}</other-dynamics>", escaped(text)).unwrap(),
                }
                xml.push_str("</dynamics>");
            }
            Tempo(bpm) => write!(xml,"<metronome><beat-unit>quarter</beat-unit><per-minute>{bpm}</per-minute></metronome>").unwrap(),
            Crescendo | Diminuendo | WedgeStop => {
                let kind = match d.kind {
                    Crescendo => "crescendo",
                    Diminuendo => "diminuendo",
                    _ => "stop",
                };
                write!(xml, "<wedge type=\"{kind}\" number=\"{staff}\"/>").unwrap();
            }
            pedal => {
                let (kind, line, sign) = match pedal {
                    PedalStart => ("start", "no", "yes"),
                    PedalStop => ("stop", "no", "yes"),
                    PedalChange => ("change", "no", "yes"),
                    PedalLineStart => ("start", "yes", "no"),
                    PedalLineStop => ("stop", "yes", "no"),
                    PedalLineChange => ("change", "yes", "no"),
                    PedalSignLineStart => ("start", "yes", "yes"),
                    PedalContinue => ("continue", "yes", "yes"),
                    PedalSostenuto => ("sostenuto", "no", "yes"),
                    _ => unreachable!(),
                };
                write!(
                    xml,
                    "<pedal type=\"{kind}\" number=\"{staff}\" line=\"{line}\" sign=\"{sign}\"/>"
                )
                .unwrap();
            }
        }
        xml.push_str("</direction-type>");
        let offset = beat(d.x, timed, bounds, end, spacing * 0.9);
        if offset > 0 {
            write!(xml, "<offset sound=\"yes\">{offset}</offset>").unwrap();
        }
        if grand {
            write!(xml, "<staff>{staff}</staff>").unwrap();
        }
        if let Tempo(bpm) = d.kind {
            write!(xml, "<sound tempo=\"{bpm}\"/>").unwrap();
        }
        xml.push_str("</direction>\n");
    }
}
