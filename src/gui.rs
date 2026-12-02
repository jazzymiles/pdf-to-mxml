use std::ffi::{c_void, CStr, CString, OsStr};
use std::os::raw::c_char;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

type ProgressCallback = extern "C" fn(*mut c_void, usize, usize, u8) -> u8;
type Convert = extern "C" fn(
    *const c_char,
    *const c_char,
    u8,
    ProgressCallback,
    *mut c_void,
    *mut u8,
    *mut *mut c_char,
) -> *mut c_char;
type FreeMessage = extern "C" fn(*mut c_char);

extern "C" {
    fn mxml_run_window(convert: Convert, free_message: FreeMessage);
}

extern "C" fn convert(
    input: *const c_char,
    output: *const c_char,
    photo_mode: u8,
    progress: ProgressCallback,
    context: *mut c_void,
    cancelled: *mut u8,
    review: *mut *mut c_char,
) -> *mut c_char {
    // AppKit keeps both NUL-terminated filesystem paths alive for the call.
    let result = std::panic::catch_unwind(|| unsafe {
        let input = Path::new(OsStr::from_bytes(CStr::from_ptr(input).to_bytes()));
        let output = Path::new(OsStr::from_bytes(CStr::from_ptr(output).to_bytes()));
        crate::convert_score(input, output, photo_mode != 0, |step| {
            let (page, total, stage) = match step {
                crate::Progress::Page { number, total } => (number, total, 0),
                crate::Progress::Writing => (0, 0, 1),
                crate::Progress::Publishing => (0, 0, 2),
            };
            if progress(context, page, total, stage) == 0 {
                *cancelled = 1;
                return false;
            }
            true
        })
    });
    let message = match result {
        Ok(Ok(result)) => {
            if !result.warnings.is_empty() {
                let warnings = result.warnings.join("\n").replace('\0', " ");
                unsafe { *review = CString::new(warnings).unwrap().into_raw() };
            }
            return std::ptr::null_mut();
        }
        Ok(Err(_)) if unsafe { *cancelled != 0 } => return std::ptr::null_mut(),
        Ok(Err(message)) => message,
        Err(_) => crate::messages::panic().to_owned(),
    };
    CString::new(message.replace('\0', " ")).unwrap().into_raw()
}

extern "C" fn free_message(message: *mut c_char) {
    // AppKit frees a pointer produced by convert exactly once.
    unsafe { drop(CString::from_raw(message)) };
}

pub fn run() -> Result<(), String> {
    unsafe { mxml_run_window(convert, free_message) };
    Ok(())
}
