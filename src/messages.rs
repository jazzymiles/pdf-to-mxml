//! Shared language selection for diagnostics shown in the GUI and CLI.
use std::fmt::Display;
use std::sync::OnceLock;

static RUSSIAN: OnceLock<bool> = OnceLock::new();

pub fn set_cli_locale() {
    for name in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(value) = std::env::var(name) {
            if !value.is_empty() {
                let code = value.split(['.', '_', '-', '@']).next().unwrap_or("");
                let _ = RUSSIAN.set(code.eq_ignore_ascii_case("ru"));
                break;
            }
        }
    }
}

fn russian() -> bool {
    *RUSSIAN.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn mxml_uses_russian() -> bool;
            }
            // The same bundle localization as the AppKit window, including per-app overrides.
            unsafe { mxml_uses_russian() }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    })
}

pub(crate) fn text(en: &'static str, ru: &'static str) -> &'static str {
    if russian() {
        ru
    } else {
        en
    }
}

macro_rules! labels {
    ($($name:ident: $en:literal, $ru:literal;)+) => {
        $(pub(crate) fn $name() -> &'static str { text($en, $ru) })+
    };
}
macro_rules! formatted {
    ($($name:ident($($arg:ident),+): $en:literal, $ru:literal;)+) => {
        $(pub(crate) fn $name($($arg: impl Display),+) -> String {
            if russian() { format!($ru, $($arg=$arg),+) }
            else { format!($en, $($arg=$arg),+) }
        })+
    };
}

labels! {
    usage: "Specify one PDF or image file and optionally an output path. See --help.", "Укажите один PDF или файл изображения и, при необходимости, путь результата. См. --help.";
    cancelled: "Recognition cancelled.", "Распознавание отменено.";
    extension: "Choose .mxml, .musicxml, .mxl, or .gp5 as the output format.", "Выберите формат .mxml, .musicxml, .mxl или .gp5.";
    missing_name: "Enter an output filename.", "Укажите имя результата.";
    no_pages: "The document contains no pages.", "В документе нет страниц.";
    panic: "Recognition stopped unexpectedly.", "Распознавание неожиданно завершилось.";
    invalid_path: "The input path is invalid.", "Недопустимый путь входного файла.";
    encrypted: "Open an unlocked copy of this PDF.", "Для чтения партитуры нужна копия PDF без пароля.";
    pdf_empty: "The PDF contains no pages.", "В PDF нет страниц.";
    no_pdf: "Could not open the PDF or image file.", "Не удалось открыть PDF или файл изображения.";
    missing_staff: "Could not find the lower staff of a joined system.", "Не найдена нижняя строка объединённой системы.";
    bad_accidental: "An accidental could not be identified.", "Распознан неизвестный знак альтерации.";
    bad_key: "The detected key signature is unsupported.", "Распознана неподдерживаемая тональность.";
    opening_meter_unknown: "The opening time signature could not be identified. Check the original and set the opening meter in your score editor if needed.", "Начальный размер такта не распознан. Сверьтесь с оригиналом и при необходимости укажите размер в нотном редакторе.";
    bad_time: "The detected time signature is invalid.", "Распознан некорректный размер такта.";
    bad_duration: "Could not determine the duration or position of a note.", "Распознана нота без определимой длительности или позиции.";
    empty_score: "No notes or rests were recognized on any page.", "Ни на одной странице не распознаны ноты или паузы.";
    curve_overlap: "More than 16 simultaneous ties or slurs of one type. Check overlapping curves.", "Более 16 одновременных лиг одного типа: проверьте перекрывающиеся линии.";
    help:
        "PDF / Image → MusicXML & GP5\n  pdf-to-mxml                             Open the app\n  pdf-to-mxml [--photo] [--] INPUT.(pdf|png|jpg|webp|heic|tiff|...) [OUTPUT.(mxml|musicxml|mxl|gp5)]\n\n--photo           Correct uneven lighting and perspective\nInput formats     PDF, PNG, JPEG, WebP, HEIC/HEIF, AVIF, TIFF, BMP, GIF, JP2, PNM (notes, guitar tabs & chords)\nOutput formats    .mxml, .musicxml, .mxl, .gp5\nBy default the score is saved next to the input file. Choose a new filename if the destination already exists.",
        "PDF / Изображение → MusicXML и GP5
  pdf-to-mxml                            Открыть окно приложения
  pdf-to-mxml [--photo] [--] ФАЙЛ.(pdf|png|jpg|webp|heic|tiff|...) [РЕЗУЛЬТАТ.(mxml|musicxml|mxl|gp5)]

--photo           Исправлять освещение и перспективу на фотографиях страниц
Входные форматы   PDF, PNG, JPEG, WebP, HEIC/HEIF, AVIF, TIFF, BMP, GIF, JP2, PNM (ноты, табулатуры и аккорды)
Форматы вывода    .mxml, .musicxml, .mxl, .gp5
По умолчанию результат сохраняется рядом с исходным файлом. Для существующего файла выберите новое имя.";
}

formatted! {
    unknown_option(option):
        "Unknown option {option}. See --help.",
        "Неизвестный параметр {option}. См. --help.";
    open_input(e):
        "Could not open the input file: {e}",
        "Не удалось открыть входной файл: {e}";
    open_folder(e):
        "Could not open the output folder: {e}",
        "Не удалось открыть папку результата: {e}";
    exists(path):
        "A file already exists at {path}. Choose another name.",
        "Файл уже существует: {path}. Выберите другое имя.";
    create_output(e):
        "Could not create the output file: {e}",
        "Не удалось создать файл результата: {e}";
    compress(e):
        "Could not create the compressed MusicXML file: {e}",
        "Не удалось собрать MXL: {e}";
    write_output(e):
        "Could not write the file: {e}",
        "Не удалось записать файл: {e}";
    save_output(path, error):
        "Could not save {path}: {error}",
        "Не удалось сохранить {path}: {error}";
    unreadable_page(n):
        "Page {n}: could not read the page image.",
        "Страница {n}: не удалось прочитать изображение.";
    bad_octave(octave):
        "A detected note is outside the MusicXML range (octave {octave}).",
        "Распознанная нота выходит за диапазон MusicXML (октава {octave}).";
    clef_guess(staff):
        "Could not identify the clef on staff {staff}. Its starting pitches use an estimated clef.",
        "Ключ строки {staff} не распознан. Начальные высоты рассчитаны по предполагаемому ключу.";
    no_events(page, system, staff):
        "Page {page}, system {system}, staff {staff}: no notes or rests recognized.",
        "Страница {page}, система {system}, строка {staff}: события не распознаны.";
    empty_bar(measure):
        "Measure {measure}: no notes or rests recognized.",
        "Такт {measure}: ноты или паузы не распознаны.";
    rhythm(number, elapsed, expected):
        "Measure {number}: detected {elapsed} sixteenths; the time signature calls for {expected}. Check the durations and voices.",
        "Такт {number}: распознано {elapsed} шестнадцатых при размере, рассчитанном на {expected}. Проверьте длительности и голоса.";
    skipped_page(page):
        "Skipped page {page}: no notes or rests recognized.",
        "Страница {page} пропущена: не распознаны ноты или паузы.";
    changing_parts(min_size, max_size):
        "The number of joined staves changes between systems (from {min_size} to {max_size}). Instrument parts could not be matched reliably.",
        "Число соединённых нотных строк меняется между системами (от {min_size} до {max_size}). Невозможно однозначно сопоставить инструментальные партии.";
    ensemble(count):
        "Detected {count} parts. Each joined staff has been exported as a separate part in top-to-bottom order. Check the instrumentation and part names.",
        "Обнаружено партий: {count}. Каждая соединённая строка записана как отдельная партия в порядке сверху вниз. Сверьте состав и названия инструментов.";
    part_warning(n, w):
        "Part {n}. {w}",
        "Партия {n}. {w}";
    save_score(e):
        "Could not save the MusicXML score: {e}",
        "Не удалось сохранить MusicXML: {e}";
}

#[cfg(not(target_os = "macos"))]
labels! {
    mac_only: "Built-in PDF rendering requires macOS.", "Встроенная растеризация PDF доступна в версии для macOS.";
}
