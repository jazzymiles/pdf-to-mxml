use super::{GrayPage, RecognizedStaff, Side, Stroke};
use crate::heads::Event;
use crate::signatures::{Clef, Header};
use crate::vision::Staff;

fn row(top: f32, x: f32, joins_next: bool) -> RecognizedStaff {
    RecognizedStaff {
        staff: Staff {
            top,
            spacing: 10.,
            left: 0,
            right: 245,
            bars: vec![0, 245],
            joins_next,
        },
        header: Header {
            clef: Some(Clef::Treble),
            fifths: None,
            time: None,
            music_start: 0,
        },
        events: vec![Event {
            x,
            steps: vec![4],
            alters: vec![None],
            duration: 1,
            auxiliary: false,
        }],
    }
}

// One endpoint lies near a head; the other is six staff spaces from its head
// and can attach only if a real stem reaches the curve in the correct direction.
fn detected(side: Side, stem_at_start: bool, print_stem: bool) -> Option<(usize, usize)> {
    let above = side == Side::Above;
    let outward = if above { -1.0 } else { 1.0 };
    let stem_staff = usize::from(above);
    let stem_x = if stem_at_start { 65. } else { 195. };
    let head_x = if stem_at_start { 195. } else { 65. };
    let rows = [
        row(40., if stem_staff == 0 { stem_x } else { head_x }, true),
        row(160., if stem_staff == 1 { stem_x } else { head_x }, false),
    ];
    let stem_head_y: f32 = if above { 180. } else { 60. };
    let near_head_y = if above { 60. } else { 180. };
    let stem_tip = stem_head_y + outward * 62.;
    let far = stem_tip + outward * 5.;
    let near = near_head_y + outward * 8.;
    let (left_y, right_y) = if stem_at_start {
        (far, near)
    } else {
        (near, far)
    };
    let curvature = -outward * 12.;
    let stroke = Stroke {
        left: if stem_at_start { 72. } else { 68. },
        right: if stem_at_start { 192. } else { 188. },
        coeff: [
            (left_y + right_y) * 0.5 - curvature,
            (right_y - left_y) * 0.5,
            curvature,
        ],
        residual: 0.,
    };
    let mut page = GrayPage {
        width: 250,
        height: 245,
        pixels: vec![255; 250 * 245],
    };
    for x in stroke.left as usize..=stroke.right as usize {
        let y = stroke.y(x as f32).round() as usize;
        page.pixels[y * page.width + x] = 0;
    }
    if print_stem {
        // Up stems emerge from the right edge of a head; down stems from the left.
        let x = (stem_x - outward * 5.) as usize;
        for y in stem_head_y.min(stem_tip) as usize..=stem_head_y.max(stem_tip) as usize {
            page.pixels[y * page.width + x] = 0;
        }
    }
    let mut result = super::read(&page, &rows);
    assert!(result.len() <= 1, "unexpected duplicate marks: {result:?}");
    result
        .pop()
        .map(|curve| (curve.start.staff, curve.end.staff))
}

#[test]
fn attaches_ascending_and_descending_beamed_slurs_above_and_below() {
    for (side, stem_at_start, staves) in [
        (Side::Above, true, (1, 0)),
        (Side::Above, false, (0, 1)),
        (Side::Below, true, (0, 1)),
        (Side::Below, false, (1, 0)),
    ] {
        assert_eq!(
            detected(side, stem_at_start, true),
            Some(staves),
            "{side:?}, stem at start {stem_at_start}"
        );
        assert_eq!(
            detected(side, stem_at_start, false),
            None,
            "missing stem on {side:?}, stem at start {stem_at_start}"
        );
    }
}
