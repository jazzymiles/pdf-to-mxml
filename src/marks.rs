//! Detected expression marks in page coordinates. Anchor indices address the
//! original staff/event vectors, before the writer divides them into measures.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Anchor {
    pub staff: usize,
    pub event: usize,
    pub step: i32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Above,
    Below,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Slur,
    Tie,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Curve {
    pub start: Anchor,
    pub end: Anchor,
    pub side: Side,
    pub kind: Kind,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectionKind {
    Tempo(u16),
    Dynamic(&'static str),
    Crescendo,
    Diminuendo,
    WedgeStop,
    PedalStart,
    PedalStop,
    PedalChange,
    PedalLineStart,
    PedalLineStop,
    PedalLineChange,
    PedalSignLineStart,
    PedalContinue,
    PedalSostenuto,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direction {
    pub staff: usize,
    pub x: f32,
    pub above: bool,
    pub kind: DirectionKind,
}
#[derive(Clone, Debug, Default)]
pub struct PageMarks {
    pub curves: Vec<Curve>,
    /// Matched fragments that end on the immediately following PDF page.
    pub cross_page: Vec<Curve>,
    pub directions: Vec<Direction>,
}
