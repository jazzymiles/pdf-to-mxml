# Holdout Score Evaluation

Three short four-measure pieces were composed specifically for this benchmark. The source MusicXML files used to render the notation via OpenSheetMusicDisplay and VexFlow are stored as ground truth, while the PDFs contain raster images only. Re-running the evaluation requires Python 3 and a built converter binary.

```sh
python3 tests/holdout/evaluate.py /absolute/path/to/pdf-to-mxml
python3 tests/holdout/evaluate.py /absolute/path/to/pdf-to-mxml --details
```

Run these commands from the project root. The evaluator invokes the converter inside an isolated temporary directory with an empty `PATH`. Passing `--details` outputs every missing and extra event in JSON format. Inside `tests/holdout`, run `shasum -a 256 -c SHA256SUMS` to verify the integrity of the PDFs, reference MusicXML files, and evaluator script.

| Piece | Engraved Content | Notes / Rests |
|---|---|---:|
| Lantern | Treble clef, one flat, 3/4, phrase slur, two dynamic markings | 12 / 1 |
| Cedar | Bass clef, two sharps, 4/4, tie, two dynamic markings | 11 / 1 |
| Weave | Piano grand staff, C major, 4/4, chords, phrase slur, two dynamic markings, pedal press and release | 33 / 1 |

## Comparison of Recorded Builds

For a note to count as a true positive, its part, staff, measure number, pitch (including alteration), onset, and duration must all match exactly. Timing is measured in exact quarter-note fractions, and each note of a chord is scored individually. Rests are scored using the same location and timing fields. Each slur or tie endpoint is matched by type, position, and pitch of the attached note. Dynamics and pedal markings are matched by type and position. Voice identifiers and parallel slur numbers are not compared.

| Metric | Reference | 0.2 TP / FN / FP | 0.3 & 0.3.1 TP / FN / FP | 0.4.0+ TP / FN / FP |
|---|---:|---:|---:|---:|
| Notes | 56 | 27 / 29 / 29 | 29 / 27 / 27 | **56 / 0 / 0** |
| Rests | 3 | 3 / 0 / 0 | 3 / 0 / 0 | **3 / 0 / 0** |
| Phrase slur endpoints | 4 | 0 / 4 / 0 | 0 / 4 / 2 | **4 / 0 / 0** |
| Tie endpoints | 2 | 0 / 2 / 0 | 0 / 2 / 2 | **2 / 0 / 0** |
| Dynamic markings | 6 | 0 / 6 / 0 | 4 / 2 / 2 | **6 / 0 / 0** |
| Pedal press & release | 2 | 0 / 2 / 0 | 2 / 0 / 0 | **2 / 0 / 0** |

| Piece | Reference Notes | 0.2 TP / FN / FP | 0.3 & 0.3.1 TP / FN / FP | 0.4.0+ TP / FN / FP |
|---|---:|---:|---:|---:|
| Lantern | 12 | 2 / 10 / 11 | 3 / 9 / 10 | **12 / 0 / 0** (`structure exact`) |
| Cedar | 11 | 3 / 8 / 8 | 3 / 8 / 8 | **11 / 0 / 0** (`structure exact`) |
| Weave | 33 | 22 / 11 / 10 | 23 / 10 / 9 | **33 / 0 / 0** (`structure exact`) |

Earlier purely optical builds (0.2–0.3.1) split Cedar's four measures into six, missed the meter in Lantern and Weave, and detected one sharp in Weave. Starting in 0.4.0, the hybrid SegNet + TrOMR + Rust optical pipeline matches every event and structural attribute exactly. Note that these three clean single-system engravings test cross-engine generalization; they do not by themselves measure overall accuracy on commercial publisher engravings, manuscripts, camera photos, or multi-page scans.

## Data Provenance

The reference MusicXML scores and final raster PDFs were frozen before running either of the originally compared builds, and their checksums were recorded prior to recognition. Rendering used a local OpenSheetMusicDisplay/VexFlow bundle with SHA-256 `f36574f6232fca6a3b534bffc9e54aa01dccc9484859fde552ca41cf22d632cd`, rasterized via Node and Skia Canvas at a container width of 1120 px and device scale factor 2 onto white pages saved as 270 dpi PDFs. Each engraving was visually inspected before evaluation. The original reference scores and raster PDFs are redistributable with the project; no user scores, third-party fonts, or engraving-engine code are included.

| Version | Binary SHA-256 |
|---|---|
| 0.2 | `6a80b37eaecae3ee2207bf2f3bc9098f44a36b91ed66ef377fc9d4217da7c903` |
| 0.3 | `1b64756172af36124dd121b4d4cd900cd6c55eaa7cb4c23d59a287b9f225e3d6` |
| 0.3.1 (macOS release archive) | `1a33a6822959d9dae232a14cca1d89841980890ab26cf089781d28913658a84d` |

Once published, these pieces serve as a regression suite; future independent evaluations require newly unseen scores.

## Historical Baseline on Published Editions (0.2 / 0.3.1)

For *Für Elise*, the published PDF of Ed Muirhead's piano arrangement was compared against its corresponding MusicXML transcription. For two Satie pieces, the opening eight measures of Mutopia MusicXML were re-engraved through OpenSheetMusicDisplay and saved as raster PDFs (quality on original publisher PDFs of Satie was not measured here). Piece and excerpt selection was fixed prior to evaluation.

| Excerpt | Reference Notes | 0.2 TP / FN / FP | 0.3.1 TP / FN / FP |
|---|---:|---:|---:|
| *Für Elise*, full page | 150 | 49 / 101 / 101 | 71 / 79 / 79 |
| *Gnossienne No. 1*, opening | 80 | 1 / 79 / 80 | 1 / 79 / 80 |
| *Gymnopédie No. 1*, opening | 41 | 3 / 38 / 36 | 4 / 37 / 35 |

The table above requires exact onset and duration agreement. When comparing pitch only within the matching part, staff, and measure on *Für Elise*, version 0.3.1 matched 141 of 150 notes. On *Gnossienne No. 1* version 0.3.1 emitted 12 measures for 8 reference groups, and on *Gymnopédie No. 1* 9 measures for 8; any barline shift penalizes all subsequent measures under strict indexing.

[Muirhead arrangement PDF](https://dundeepiano.co.uk/pdf/Fur_Elise.pdf) · [Gnossienne at Mutopia](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=2035) · [Gymnopédie at Mutopia](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=37)
