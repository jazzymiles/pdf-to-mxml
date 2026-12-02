"""Score a built-in PDF recognizer against the fixed, image-only engravings."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
CASES = ("lantern", "cedar", "weave")
CATEGORIES = ("pitched", "rests", "slur", "tied", "dynamic", "pedal")


def read_events(path):
    events = {name: Counter() for name in CATEGORIES}
    structures = []
    for part_idx, part in enumerate(ET.parse(path).findall("part"), 1):
        measures = part.findall("measure")
        first = measures[0]
        structures.append({
            "bars": len(measures),
            "key": first.findtext("attributes/key/fifths"),
            "meter": [first.findtext("attributes/time/beats"), first.findtext("attributes/time/beat-type")],
            "clefs": [(n.findtext("sign"), n.findtext("line")) for n in first.findall("attributes/clef")],
        })
        divisions = 1
        for measure_idx, measure in enumerate(measures, 1):
            cursor = previous = Fraction(0)
            for item in measure:
                if item.tag == "attributes":
                    divisions = int(item.findtext("divisions", divisions))
                    continue
                duration = Fraction(int(item.findtext("duration", 0)), divisions)
                if item.tag == "backup":
                    cursor -= duration
                elif item.tag == "forward":
                    cursor += duration
                elif item.tag == "note":
                    chord = item.find("chord") is not None
                    onset = previous if chord else cursor
                    staff = int(item.findtext("staff", "1"))
                    anchor = (part_idx, staff, measure_idx, str(onset))
                    pitch = item.find("pitch")
                    if pitch is None:
                        events["rests"][anchor + (str(duration),)] += 1
                    else:
                        value = (pitch.findtext("step"), str(Fraction(pitch.findtext("alter", "0"))), pitch.findtext("octave"))
                        events["pitched"][anchor + value + (str(duration),)] += 1
                        for kind in ("slur", "tied"):
                            for mark in item.findall("notations/" + kind):
                                events[kind][anchor + value + (mark.get("type"),)] += 1
                    if not chord:
                        previous = cursor
                        cursor += duration
                elif item.tag == "direction":
                    offset = Fraction(int(item.findtext("offset", 0)), divisions)
                    anchor = (part_idx, int(item.findtext("staff", "1")), measure_idx, str(cursor + offset))
                    for dynamic in item.findall("direction-type/dynamics/*"):
                        events["dynamic"][anchor + (dynamic.tag,)] += 1
                    for pedal in item.findall("direction-type/pedal"):
                        events["pedal"][anchor + (pedal.get("type"),)] += 1
    return events, structures


def score_case(binary, case, details):
    reference, reference_structure = read_events(ROOT / (case + ".musicxml"))
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / "output.musicxml"
        env = dict(os.environ, PATH="", HOME=work, TMPDIR=work)
        result = subprocess.run([binary, ROOT / (case + ".pdf"), dest], cwd=work, env=env,
                                capture_output=True, text=True, timeout=180)
        if result.returncode or not dest.is_file():
            raise RuntimeError(f"{case} failed with code {result.returncode}\n{result.stderr}")
        actual, actual_structure = read_events(dest)
    scores = {}
    for kind in CATEGORIES:
        truth, found = reference[kind], actual[kind]
        hit = sum((truth & found).values())
        scores[kind] = {"tp": hit, "fn": sum(truth.values()) - hit, "fp": sum(found.values()) - hit}
        if details:
            scores[kind]["missing"] = sorted((truth - found).elements())
            scores[kind]["extra"] = sorted((found - truth).elements())
    return {"scores": scores, "reference_structure": reference_structure, "actual_structure": actual_structure}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--json", action="store_true", help="emit structured results")
    parser.add_argument("--details", action="store_true", help="include all missing and extra event keys in JSON")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    results = {case: score_case(binary, case, args.details) for case in CASES}
    totals = {kind: {k: sum(case["scores"][kind][k] for case in results.values()) for k in ("tp", "fn", "fp")}
              for kind in CATEGORIES}
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    if args.json or args.details:
        print(json.dumps({"binary_sha256": digest, "cases": results, "totals": totals}, indent=2))
    else:
        print("binary sha256", digest)
        print("case              " + " ".join(f"{kind:>13s}" for kind in CATEGORIES))
        print("counts per cell are true positives / false negatives / false positives")
        for name, scores in [(name, case["scores"]) for name, case in results.items()] + [("all", totals)]:
            formatted = ["/".join(str(scores[kind][key]) for key in ("tp", "fn", "fp")) for kind in CATEGORIES]
            print(f"{name:17s} " + " ".join(f"{v:>13s}" for v in formatted))
        for name, case in results.items():
            print(name, "structure", "exact" if case["actual_structure"] == case["reference_structure"] else case["actual_structure"])


if __name__ == "__main__":
    main()
