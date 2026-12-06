#![allow(dead_code)]

mod beams;
mod curve_pages;
mod curves;
mod dynamics;
mod gui;
mod heads;
mod marks;
mod messages;
mod notation;
mod pedal;
mod photo;
mod rests;
mod signatures;
mod tempo;
mod vision;

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use tempfile::NamedTempFile;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

enum Action {
    Help,
    Version,
    Gui,
    Convert {
        input: PathBuf,
        output: PathBuf,
        enhance: bool,
    },
}

fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Action, String> {
    let mut paths = Vec::new();
    let mut enhance = false;
    let mut options = true;
    for arg in args {
        if options && (arg == "--help" || arg == "-h") {
            return Ok(Action::Help);
        } else if options && (arg == "--version" || arg == "-V") {
            return Ok(Action::Version);
        } else if options && arg == "--" {
            options = false;
        } else if options && arg == "--photo" {
            enhance = true;
        } else if options && arg.to_string_lossy().starts_with('-') {
            return Err(crate::messages::unknown_option(arg.to_string_lossy()));
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    match paths.as_slice() {
        [] if !enhance => Ok(Action::Gui),
        [input] => Ok(Action::Convert {
            input: input.clone(),
            output: input.with_extension("mxml"),
            enhance,
        }),
        [input, output] => Ok(Action::Convert {
            input: input.clone(),
            output: output.clone(),
            enhance,
        }),
        _ => Err(crate::messages::usage().into()),
    }
}

fn write_mxl(xml: &mut NamedTempFile, destination: &mut NamedTempFile) -> io::Result<()> {
    use std::io::Seek;
    let mut archive = ZipWriter::new(destination.as_file_mut());
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let compressed = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    archive.start_file("mimetype", stored)?;
    archive.write_all(b"application/vnd.recordare.musicxml")?;
    archive.start_file("META-INF/container.xml", compressed)?;
    archive.write_all(br#"<?xml version="1.0" encoding="UTF-8"?><container><rootfiles><rootfile full-path="score.musicxml" media-type="application/vnd.recordare.musicxml+xml"/></rootfiles></container>"#)?;
    archive.start_file("score.musicxml", compressed)?;
    xml.as_file_mut().rewind()?;
    io::copy(xml.as_file_mut(), &mut archive)?;
    archive.finish()?;
    Ok(())
}

struct Conversion {
    output: PathBuf,
    warnings: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Progress {
    Page { number: usize, total: usize },
    Writing,
    Publishing,
}

fn locate_omr_runtime() -> Result<(PathBuf, PathBuf), String> {
    if let Ok(exe) = std::env::current_exe() {
        let exe = fs::canonicalize(&exe).unwrap_or(exe);
        // 1. Inside macOS .app bundle: Contents/MacOS/pdf-to-mxml -> Contents/Resources/{omr-runtime,python}
        if let Some(contents) = exe.parent().and_then(|p| p.parent()) {
            let res = contents.join("Resources");
            let py = res.join("omr-runtime/bin/python");
            let worker = res.join("python/omr_worker.py");
            if py.exists() && worker.exists() {
                return Ok((py, worker));
            }
        }
        // 2. Cargo target/{debug,release}[/deps] -> workspace root
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            let py = dir.join("omr-runtime/bin/python");
            let worker = dir.join("src/python/omr_worker.py");
            if py.exists() && worker.exists() {
                return Ok((py, worker));
            }
            cur = dir.parent();
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let py = manifest.join("omr-runtime/bin/python");
    let worker = manifest.join("src/python/omr_worker.py");
    if py.exists() && worker.exists() {
        return Ok((py, worker));
    }
    Err("Bundled OMR runtime not found (omr-runtime/bin/python & omr_worker.py)".into())
}

fn parse_worker_meta(meta_json: &str) -> (bool, Vec<usize>) {
    let has_explicit_time = !meta_json.contains("\"has_explicit_time\": false")
        && !meta_json.contains("\"has_explicit_time\":false");
    let mut empty_pages = Vec::new();
    if let Some(start) = meta_json.find("\"empty_pages\"") {
        if let Some(lb) = meta_json[start..].find('[') {
            let rest = &meta_json[start + lb + 1..];
            if let Some(rb) = rest.find(']') {
                for tok in rest[..rb].split(',') {
                    if let Ok(n) = tok.trim().parse::<usize>() {
                        empty_pages.push(n);
                    }
                }
            }
        }
    }
    (has_explicit_time, empty_pages)
}

fn page_needs_photo_rectification(page: &vision::GrayPage) -> bool {
    if page.width > 2800 || page.height > 3700 {
        return true;
    }
    if page.width < 500 || page.height < 500 {
        return false;
    }
    // Sample interior 64x64 cells (85th percentile = local paper luminance)
    let x_pad = page.width / 16;
    let y_pad = page.height / 16;
    let cell = 64usize;
    let mut levels = Vec::new();
    let mut y = y_pad;
    while y + cell <= page.height - y_pad {
        let mut x = x_pad;
        while x + cell <= page.width - x_pad {
            let mut hist = [0u16; 256];
            for row in y..y + cell {
                let slice = &page.pixels[row * page.width + x..row * page.width + x + cell];
                for &v in slice {
                    hist[v as usize] += 1;
                }
            }
            let target = (cell * cell * 85) / 100;
            let mut acc = 0usize;
            let mut lvl = 255u8;
            for (i, &c) in hist.iter().enumerate() {
                acc += c as usize;
                if acc >= target {
                    lvl = i as u8;
                    break;
                }
            }
            levels.push(lvl);
            x += cell * 2;
        }
        y += cell * 2;
    }
    if levels.len() < 8 {
        return false;
    }
    levels.sort_unstable();
    let p15 = levels[levels.len() * 15 / 100];
    let med = levels[levels.len() / 2];
    let p90 = levels[levels.len() * 90 / 100];
    med < 240 || p90.saturating_sub(p15) >= 18
}

fn reload_pgm_page(path: &Path) -> Option<vision::GrayPage> {
    let bytes = fs::read(path).ok()?;
    if !bytes.starts_with(b"P5\n") {
        return None;
    }
    let header_end = bytes[3..]
        .iter()
        .enumerate()
        .filter(|(_, &b)| b == b'\n')
        .nth(1)
        .map(|(i, _)| 3 + i + 1)?;
    let header = std::str::from_utf8(&bytes[3..header_end]).ok()?;
    let mut parts = header.split_whitespace();
    let width: usize = parts.next()?.parse().ok()?;
    let height: usize = parts.next()?.parse().ok()?;
    let pixels = bytes[header_end..].to_vec();
    if pixels.len() != width * height {
        return None;
    }
    Some(vision::GrayPage {
        pixels,
        width,
        height,
    })
}

fn convert_score(
    input: &Path,
    output: &Path,
    enhance: bool,
    mut progress: impl FnMut(Progress) -> bool,
) -> Result<Conversion, String> {
    let mut checkpoint = |step: Progress| {
        if progress(step) {
            Ok(())
        } else {
            Err(crate::messages::cancelled().to_string())
        }
    };
    let ext = output
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !matches!(ext.as_str(), "mxml" | "musicxml" | "mxl" | "gp5") {
        return Err(crate::messages::extension().into());
    }
    let input = fs::canonicalize(input).map_err(crate::messages::open_input)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = fs::canonicalize(parent).map_err(crate::messages::open_folder)?;
    let output = parent.join(output.file_name().ok_or(crate::messages::missing_name())?);
    match fs::symlink_metadata(&output) {
        Ok(_) => return Err(crate::messages::exists(output.display())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }

    let (python_bin, worker_script) = locate_omr_runtime()?;
    let rectifier_script = worker_script.with_file_name("photo_rectifier.py");
    let coreml_cache = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|h| !h.as_os_str().is_empty())
        .map(|h| h.join("Library/Caches/local.mxml.pdf-to-musicxml/coreml-segnet"))
        .filter(|dir| fs::create_dir_all(dir).is_ok());
    let work_dir = tempfile::tempdir().map_err(crate::messages::create_output)?;
    let mut marks_tsv = String::new();
    let mut page_count = 0usize;

    vision::for_pages(&input, enhance, |number, total, mut page| {
        let step = Progress::Page { number, total };
        checkpoint(step)?;
        let page_idx = page_count;
        page_count += 1;

        let pgm_path = work_dir.path().join(format!("page-{page_idx:04}.pgm"));
        let mut pgm = fs::File::create(&pgm_path).map_err(crate::messages::write_output)?;
        write!(pgm, "P5\n{} {}\n255\n", page.width, page.height)
            .map_err(crate::messages::write_output)?;
        pgm.write_all(&page.pixels)
            .map_err(crate::messages::write_output)?;
        drop(pgm);

        if rectifier_script.exists() && page_needs_photo_rectification(&page) {
            let cache_dir = coreml_cache
                .clone()
                .unwrap_or_else(|| work_dir.path().join("coreml_cache"));
            let _ = Command::new(&python_bin)
                .arg(&rectifier_script)
                .arg(&pgm_path)
                .env("HOME", work_dir.path())
                .env("TMPDIR", work_dir.path())
                .env("HOMR_COREML_MODEL_CACHE_DIR", &cache_dir)
                .env("PYTHONNOUSERSITE", "1")
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .output();
            if let Some(rectified_page) = reload_pgm_page(&pgm_path) {
                page = rectified_page;
            }
        }

        let staves = vision::staffs(&page);
        let mut recognized = Vec::with_capacity(staves.len());
        for staff in staves {
            checkpoint(step)?;
            let header = signatures::read_header(&page, &staff);
            let events = heads::read_staff_from(&page, &staff, header.music_start);
            recognized.push(notation::RecognizedStaff {
                staff,
                header,
                events,
            });
        }
        checkpoint(step)?;
        for d in tempo::read(&page, &recognized)
            .into_iter()
            .chain(dynamics::read(&page, &recognized))
            .chain(pedal::read(&page, &recognized))
        {
            if let Some(row) = recognized.get(d.staff) {
                let st = &row.staff;
                let top = st.top;
                let bot = st.top + 4.0 * st.spacing;
                let above = if d.above { 1 } else { 0 };
                use marks::DirectionKind::*;
                let (kind_tag, extra) = match d.kind {
                    Tempo(bpm) => ("tempo", bpm.to_string()),
                    Crescendo => ("wedge", "crescendo".to_string()),
                    Diminuendo => ("wedge", "diminuendo".to_string()),
                    WedgeStop => ("wedge", "stop".to_string()),
                    PedalStart => ("pedal", "start:no:yes".to_string()),
                    PedalStop => ("pedal", "stop:no:yes".to_string()),
                    PedalChange => ("pedal", "change:no:yes".to_string()),
                    PedalLineStart => ("pedal", "start:yes:no".to_string()),
                    PedalLineStop => ("pedal", "stop:yes:no".to_string()),
                    PedalLineChange => ("pedal", "change:yes:no".to_string()),
                    PedalSignLineStart => ("pedal", "start:yes:yes".to_string()),
                    PedalContinue => ("pedal", "continue:yes:yes".to_string()),
                    PedalSostenuto => ("pedal", "sostenuto:no:yes".to_string()),
                    Dynamic(_) => continue,
                };
                let _ = writeln!(
                    marks_tsv,
                    "{page_idx}\t{top:.2}\t{bot:.2}\t{:.2}\t{:.2}\t{above}\t{kind_tag}\t{extra}",
                    st.spacing, d.x
                );
            }
        }
        Ok(())
    })?;

    if page_count == 0 {
        return Err(crate::messages::no_pages().into());
    }

    checkpoint(Progress::Writing)?;
    fs::write(work_dir.path().join("rust_marks.tsv"), &marks_tsv)
        .map_err(crate::messages::write_output)?;

    let temp = || NamedTempFile::new_in(&parent).map_err(crate::messages::create_output);
    let mut xml = temp()?;
    let gp5_tmp = if ext == "gp5" { Some(temp()?) } else { None };
    let meta_path = work_dir.path().join("meta.json");
    let title = input.file_stem().unwrap_or_default().to_string_lossy();
    let opening_warning = crate::messages::opening_meter_unknown();

    let coreml_cache = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|h| !h.as_os_str().is_empty())
        .map(|h| h.join("Library/Caches/local.mxml.pdf-to-musicxml/coreml-segnet"))
        .filter(|dir| fs::create_dir_all(dir).is_ok())
        .unwrap_or_else(|| work_dir.path().join("coreml_cache"));

    let mut cmd = Command::new(&python_bin);
    cmd.arg(&worker_script)
        .arg("--work-dir")
        .arg(work_dir.path())
        .arg("--input-file")
        .arg(&input)
        .arg("--output")
        .arg(xml.path())
        .arg("--meta-out")
        .arg(&meta_path)
        .arg("--default-title")
        .arg(title.as_ref())
        .arg("--opening-warning")
        .arg(opening_warning)
        .env("HOME", work_dir.path())
        .env("TMPDIR", work_dir.path())
        .env("HOMR_COREML_MODEL_CACHE_DIR", &coreml_cache)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1");
    if let Some(ref gp5_file) = gp5_tmp {
        cmd.arg("--gp5-output").arg(gp5_file.path());
    }
    if enhance {
        cmd.arg("--photo");
    }

    let worker_out = cmd
        .output()
        .map_err(|e| format!("Failed to start OMR worker: {e}"))?;

    if worker_out.status.code() == Some(2) {
        return Err(crate::messages::empty_score().into());
    }
    if !worker_out.status.success() {
        let err_txt = String::from_utf8_lossy(&worker_out.stderr);
        let filtered: Vec<&str> = err_txt
            .lines()
            .filter(|l| !l.contains("E5RT encountered") && !l.contains("VerifyEachNodeIsAssignedToAnEp"))
            .collect();
        return Err(format!("OMR worker failed: {}", filtered.join("\n")));
    }

    let meta_str = fs::read_to_string(&meta_path).unwrap_or_default();
    let (has_explicit_time, empty_pages) = parse_worker_meta(&meta_str);
    let mut warnings = Vec::new();
    for p in empty_pages {
        warnings.push(crate::messages::skipped_page(p));
    }
    if !has_explicit_time {
        warnings.push(opening_warning.into());
    }

    let result = if ext == "mxl" {
        let mut archive = temp()?;
        write_mxl(&mut xml, &mut archive).map_err(crate::messages::compress)?;
        archive
    } else if let Some(gp5_file) = gp5_tmp {
        gp5_file
    } else {
        xml
    };
    result
        .as_file()
        .sync_all()
        .map_err(crate::messages::write_output)?;
    // The UI closes its cancellation window before the atomic publish.
    checkpoint(Progress::Publishing)?;
    result
        .persist_noclobber(&output)
        .map_err(|e| crate::messages::save_output(output.display(), e.error))?;
    Ok(Conversion { output, warnings })
}

// Foundation has already received the unchanged process argv. Exclude its
// language overrides from the converter arguments when launched with open -a.
fn launch_arguments(args: impl Iterator<Item = OsString>) -> (Vec<OsString>, bool) {
    let mut args = args.peekable();
    let mut keep = Vec::new();
    let mut system_language = false;
    while let Some(arg) = args.next() {
        if arg == "--" {
            keep.push(arg);
            keep.extend(args);
            break;
        }
        if (arg == "-AppleLanguages" || arg == "-AppleLocale") && args.peek().is_some() {
            args.next();
            system_language = true;
        } else if !arg.to_string_lossy().starts_with("-psn_") {
            keep.push(arg);
        }
    }
    (keep, system_language)
}

fn run() -> Result<(), String> {
    let (args, system_language) = launch_arguments(std::env::args_os().skip(1));
    if !args.is_empty() && !system_language {
        messages::set_cli_locale();
    }
    match parse(args)? {
        Action::Help => println!("{}", messages::help()),
        Action::Version => println!("pdf-to-mxml {}", env!("CARGO_PKG_VERSION")),
        Action::Gui => return gui::run(),
        Action::Convert {
            input,
            output,
            enhance,
        } => {
            let result = convert_score(&input, &output, enhance, |_| true)?;
            println!("{}", result.output.display());
            for warning in result.warnings {
                eprintln!("{warning}");
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod cancellation_tests {
    use super::*;

    #[test]
    fn cancellation_between_pages_or_just_before_publish_cleans_partial_output() {
        let pdf = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scan.pdf");
        for stop in [
            Progress::Page {
                number: 2,
                total: 2,
            },
            Progress::Publishing,
        ] {
            let folder = tempfile::tempdir().unwrap();
            let output = folder.path().join("score.mxl");
            let mut cancelled = false;
            let result = convert_score(&pdf, &output, false, |step| {
                if step != stop {
                    return true;
                }
                cancelled = true;
                // Simulate another app saving a file at the chosen path while this
                // conversion is still in progress.
                fs::write(&output, b"existing score").unwrap();
                false
            });
            assert!(cancelled);
            assert!(matches!(result, Err(message) if message == crate::messages::cancelled()));
            assert_eq!(fs::read(output).unwrap(), b"existing score");
            assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 1);
        }
    }
}
