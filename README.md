# PDF / Image → MusicXML & Guitar Pro 5

A standalone macOS application that recognizes **standard printed sheet music, guitar/bass tablature, and chord sheets** from **PDFs and any image format** (`PNG`, `JPEG`, `WebP`, `HEIC`/`HEIF`, `AVIF`, multi-page `TIFF`, `BMP`, `GIF`, `JP2`, `PSD`, `PNM`/`PGM`/`PPM`), including browser/mobile screenshots (with transparent backgrounds, dark-mode themes, or colored playhead cursors), smartphone photos (with automatic EXIF orientation), and low-quality scans. Everything runs completely offline with no network access: the interface is built with AppKit, PDF and image decoding uses native CoreGraphics / ImageIO, and the hybrid OMR engine combines neural staff segmentation and a visual transformer (`homr` SegNet + TrOMR on ONNX Runtime / CoreML), a dedicated optical tablature & chord-sheet transcriber (`RapidOCR` + stem/rhythm analysis), a polyphonic symbolic post-processor, and optical performance-mark detectors written in Rust.

The interface, dialogs, and verification messages follow the app language configured in macOS. English and Russian are included; if preferred languages are unsupported, English is used.

## Converting a Score

1. Extract the archive and open **PDF to MusicXML.app**. You can move the app to **Applications**.
2. Drag a PDF or image into the window or click **Choose File…**. Camera photos with uneven lighting, paper-fold creases, dark desk borders, or curved staves are automatically normalized and 2D-rectified; for severe perspective tilt, you can also enable **Enhance photographed pages**.
3. Choose an output format and click **Recognize…**. Select a destination folder and filename.
4. Click **Show in Finder** to reveal the saved file. If the opening time signature is missing on the page or a page contains no notes, a **Review notes** button appears. Those messages are also recorded in the MusicXML metadata.

| Format | Output |
| --- | --- |
| `.musicxml` | Uncompressed MusicXML 4.0 for notation editors (MuseScore, Finale, Sibelius, Dorico, Guitar Pro) |
| `.mxml` | The same MusicXML 4.0 document with a short extension |
| `.mxl` | Compressed MusicXML archive with container manifest |
| `.gp5` | Binary Guitar Pro 5.10 project (`FICHIER GUITAR PRO v5.10`) with tunings, capo, fret/string positions, ties, dead/ghost notes, chord names, and tempo |

The window shows the page currently being processed. Click **Cancel** to stop conversion. When a filename already exists, the save dialog suggests an available name. Output is published atomically only after writing succeeds.

## What Is Recognized

- **Notes, chords, polyphony, and cross-staff passages**: polyphonic piano textures (up to 4 voices per part), chords in canonical ascending pitch order, grace notes, tuplets and mixed beaming, augmentation dots, accents, staccato, and fermatas.
- **Clefs, key signatures, and time signatures (including mid-piece changes)**: treble, bass, alto, and tenor clefs, key signatures and accidentals, simple and compound meters, as well as repeat barlines (`|: ... :|`) and first/second endings (`1.`, `2.`).
- **Expression, articulation, and tempo markings**: phrase slurs and ties (`<slur>`, `<tie>`/`<tied>`), dynamics (`ppp`–`fff`, `sfz`, `fp`), crescendo and diminuendo hairpins (`<wedge>`), Italian tempo headings and expression words (`Largo`, `Allegro`, `dolce`, `espressivo`, `sempre legato`, `cresc.`, `dim.`, `smorz.`, `rit.`, `a tempo`), damper and sostenuto pedal marks and brackets (`Ped.`, `*`, `Sost.`), octave shifts (`8va` → `<octave-shift>`), and quarter-note metronome markings (`<metronome>` + `<sound tempo="..."/>`).
- **Multi-page documents and ensembles**: multi-page PDFs and multi-frame TIFFs are stitched into a single MusicXML 4.0 score while preserving cross-page ties and measure numbering; ensemble systems of three or more joined staves are split into separate parts.
- **Guitar & bass tablatures and chord sheets (automatic mode)**: graphical 6-line tabs with rhythm stems (Guitar Pro, Songsterr, Ultimate Guitar Pro in light or dark mode), hybrid 5-line staff + 6-line TAB guitar scores (including multi-guitar ensembles), monospace/ASCII dashed tabs (`e|---...---|`, including wrapped mobile layouts), and chord-over-lyrics / strumming sheets with custom voicings (`DADGAD`, Drop D, `Eb` half-step down, `Capo`, `BPM`).

## Building and Verification

```sh
sh scripts/setup-omr-runtime.sh
cargo test --locked
python3 tests/holdout/evaluate.py target/release/pdf-to-mxml
sh scripts/package-macos.sh
```

Command-line usage:

```sh
target/release/pdf-to-mxml "Score.pdf" "Score.musicxml"
target/release/pdf-to-mxml "Tab_Screenshot.png" "Tab.gp5"
target/release/pdf-to-mxml "Tab_Screenshot.webp" "Tab.musicxml"
target/release/pdf-to-mxml --photo "Phone_Photo.heic" "Score.mxl"
```

## Accuracy Benchmark

On the held-out benchmark in [tests/holdout](tests/holdout/README.md) (`lantern`, `cedar`, `weave` — 56 notes, rests, slurs, ties, dynamics, and pedal marks), version **0.4.0+** achieves **100% exact match with zero false positives** across all categories (`56/0/0` notes, `3/0/0` rests, `4/0/0` slurs, `2/0/0` ties, `6/0/0` dynamics, `2/0/0` pedals, and exact structure on all three pieces — compared to `29/56` notes and `0/6` slurs in version 0.3.1). On an external benchmark of degraded photo scans (`omr-benchmark`, *Für Elise*, *Chopin Op. 28 No. 4*), mean strict note `F1` (pitch + onset + duration) exceeds **98.5%** (median **100%**).
