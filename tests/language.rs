#![cfg(target_os = "macos")]

use std::process::Command;

#[test]
fn respects_apple_language_preferences_and_cli_locale() {
    let binary = env!("CARGO_BIN_EXE_pdf-to-mxml");
    for (locale, preference, expected) in [
        ("ru_RU.UTF-8", "(en-US)", "Choose .mxml"),
        ("en_US.UTF-8", "(ru-CY)", "Выберите формат"),
        ("ru_RU.UTF-8", "(ja-JP)", "Choose .mxml"),
    ] {
        let run = Command::new(binary)
            .args(["-AppleLanguages", preference, "input.pdf", "bad.txt"])
            .env("LC_ALL", locale)
            .output()
            .unwrap();
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains(expected));
    }
    let help = Command::new(binary)
        .arg("--help")
        .env("LC_ALL", "ru_RU.UTF-8")
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Открыть окно"));
}
