use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(command: &mut Command) {
    let status = command
        .status()
        .expect("Unable to run the macOS build tools");
    assert!(status.success(), "Command failed: {:?}", command);
}

fn main() {
    println!("cargo:rerun-if-changed=native/window.m");
    println!("cargo:rerun-if-changed=native/raster.m");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => panic!("Unsupported macOS architecture: {}", other),
    };
    let minimum = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".to_owned());
    for name in ["window", "raster"] {
        run(Command::new("xcrun")
            .args([
                "--sdk",
                "macosx",
                "clang",
                "-fobjc-arc",
                "-fblocks",
                "-arch",
                arch,
            ])
            .arg(format!("-mmacosx-version-min={minimum}"))
            .arg("-c")
            .arg(format!("native/{name}.m"))
            .arg("-o")
            .arg(out.join(format!("{name}.o"))));
    }
    run(Command::new("xcrun")
        .args(["libtool", "-static", "-o"])
        .arg(out.join("libmxml_window.a"))
        .arg(out.join("window.o"))
        .arg(out.join("raster.o")));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mxml_window");
    for framework in [
        "AppKit",
        "CoreGraphics",
        "CoreFoundation",
        "ImageIO",
        "UniformTypeIdentifiers",
        "Foundation",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=dylib=objc");
}
