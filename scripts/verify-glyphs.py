#!/usr/bin/env python3
"""Recreate optical glyph masks from font outlines and check the bundled bytes.

The original rasterizer used Pillow 13.0.0 with FreeType 2.14.3. Font revisions
and rasterizer versions can affect antialiasing and the resulting hashes.
"""

import argparse
import hashlib
import math
import struct
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def glyph(font, text):
    canvas = Image.new("L", (900, 600))
    ImageDraw.Draw(canvas).text((140, 320), text, font=font, anchor="ls", fill=255)
    bounds = canvas.getbbox()
    if bounds is None:
        raise ValueError(f"No ink for {text!r} in {font.getname()}")
    return canvas.crop(bounds)


def coverage(image, width, height):
    return image.resize((width, height), Image.Resampling.BOX).tobytes()


def thin_common_time():
    # A second common-time variant drawn as an elliptical arc with tapered tips.
    outer, inner = [], []
    for i in range(121):
        angle = math.radians(52 + i * (360 - 104) / 120)
        pressure = math.sin(math.pi * i / 120) ** 0.6
        x, y = math.cos(angle), math.sin(angle)
        outer.append((100 + 80 * x, 100 + 90 * y))
        inner.append((100 + (80 - 14 * pressure) * x, 100 + (90 - 7 * pressure) * y))
    canvas = Image.new("L", (200, 200))
    ImageDraw.Draw(canvas).polygon(outer + inner[::-1], fill=255)
    return canvas.crop(canvas.getbbox())


def signatures(font):
    # G, F, C clefs; sharp, flat; common and cut time; time-signature digits.
    symbols = [0xE050, 0xE062, 0xE05C, 0xE262, 0xE260, 0xE08A, 0xE08B]
    symbols.extend(range(0xE080, 0xE08A))
    masks = [coverage(glyph(font, chr(cp)), 16, 24) for cp in symbols]
    masks.append(coverage(thin_common_time(), 16, 24))
    return b"".join(masks)


def dynamics(font):
    # p, f, ppp, pp, mp, mf, ff, fff, fp, sf, sfp, sfz, sfzp, rfz.
    symbols = [0xE520, 0xE522, 0xE52A, 0xE52B, 0xE52C, 0xE52D, 0xE52F,
               0xE530, 0xE534, 0xE536, 0xE537, 0xE539, 0xE53A, 0xE53D]
    return b"".join(coverage(glyph(font, chr(cp)), 32, 24) for cp in symbols)


def pedal(music_font, liberation_dir):
    start, stop, sostenuto = 0, 1, 2
    marks = [(start, music_font, chr(0xE650)), (stop, music_font, chr(0xE655)),
             (sostenuto, music_font, chr(0xE659))]
    text = [(start, "Ped."), (start, "Ped"), (sostenuto, "Sost."), (sostenuto, "Sost")]
    for style in ["Italic", "Regular", "BoldItalic"]:
        font = ImageFont.truetype(str(liberation_dir / f"LiberationSerif-{style}.ttf"), 100)
        marks.extend((kind, font, word) for kind, word in text)
    regular = ImageFont.truetype(str(liberation_dir / "LiberationSerif-Regular.ttf"), 100)
    marks.append((stop, regular, "*"))
    masks = bytearray()
    for kind, font, word in marks:
        image = glyph(font, word)
        masks.extend(struct.pack("<Bf", kind, image.width / image.height))
        masks.extend(coverage(image, 32, 16))
    return masks


def notation_masks(font):
    # Half/whole heads, flat/natural/sharp, flags down/up, filled head.
    symbols = [0xE0A3, 0xE0A2, 0xE260, 0xE261, 0xE262, 0xE241, 0xE240, 0xE0A4]
    notes = [glyph(font, chr(cp)).resize((20, 24), Image.Resampling.LANCZOS) for cp in symbols]
    soft = [image.filter(ImageFilter.GaussianBlur(1.35)) for image in notes[2:5]]
    rows = []
    for cp in (0xE4E5, 0xE4E6, 0xE4E7):  # quarter, eighth and sixteenth rests
        image = glyph(font, chr(cp)).resize((12, 24), Image.Resampling.LANCZOS)
        values = image.tobytes()
        for i in range(0, len(values), image.width):
            rows.append("".join(f"{round(v / 17):x}" for v in values[i:i + image.width]))
    return {
        "data/note-glyphs.bin": b"".join(mask.tobytes() for mask in notes),
        "data/accidental-soft.bin": b"".join(mask.tobytes() for mask in soft),
        "rest_masks.txt": ("\n".join(rows) + "\n").encode("ascii"),
    }


def tempo_digits(liberation_dir):
    masks = []
    for family in ("Serif", "Sans"):
        for style in ("Regular", "Bold"):
            font = ImageFont.truetype(str(liberation_dir / f"Liberation{family}-{style}.ttf"), 80)
            for digit in "0123456789":
                masks.append(coverage(glyph(font, digit), 12, 18))
    return b"".join(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bravura-text", type=Path, required=True, help="BravuraText.otf")
    parser.add_argument("--leland", type=Path, required=True, help="Leland.otf")
    parser.add_argument("--liberation-dir", type=Path, required=True,
                        help="Directory with Liberation Serif (Regular, Italic, Bold, BoldItalic) "
                             "and Liberation Sans (Regular, Bold) TTFs")
    parser.add_argument("--src-dir", type=Path, default=Path(__file__).resolve().parents[1] / "src",
                        help="Source directory containing the reference masks (default: src)")
    args = parser.parse_args()
    try:
        bravura = ImageFont.truetype(str(args.bravura_text), 200)
        leland = ImageFont.truetype(str(args.leland), 200)
        masks = {
            "data/signatures.bin": signatures(bravura),
            "data/dynamics.bin": dynamics(bravura),
            "data/dynamics-leland.bin": dynamics(leland),
            "data/pedal.bin": pedal(ImageFont.truetype(str(args.bravura_text), 100), args.liberation_dir),
            "data/tempo-digits.bin": tempo_digits(args.liberation_dir),
            **notation_masks(ImageFont.truetype(str(args.bravura_text), 256)),
        }
        good = True
        for name, result in masks.items():
            matches = result == (args.src_dir / name).read_bytes()
            print(f"{'OK' if matches else 'MISMATCH'}  {name}  {hashlib.sha256(result).hexdigest()}")
            good = good and matches
        return 0 if good else 1
    except (OSError, ValueError) as error:
        print(f"Could not verify masks: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
