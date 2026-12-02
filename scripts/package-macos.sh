#!/bin/sh
set -eu

export PATH="$HOME/.cargo/bin:$PATH"

cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Darwin ]; then
    echo "Building the macOS app bundle requires macOS." >&2
    exit 1
fi

if [ ! -x "omr-runtime/bin/python" ]; then
    echo "Local OMR runtime missing in omr-runtime/. Run sh scripts/setup-omr-runtime.sh first." >&2
    exit 1
fi

cargo build --locked --release --target-dir target
mkdir -p dist
stage=$(mktemp -d "dist/.package.XXXXXXXX")
app_name="PDF to MusicXML.app"
bundle="$stage/$app_name"
destination="dist/$app_name"
old="$stage/previous"
cleanup() {
    if [ -e "$old" ] && [ ! -e "$destination" ]; then
        mv "$old" "$destination"
    fi
    rm -rf "$stage"
}
trap cleanup EXIT
mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources/Licenses" "$bundle/Contents/Resources/python"
install -m 755 target/release/pdf-to-mxml "$bundle/Contents/MacOS/pdf-to-mxml"
install -m 644 macos/Info.plist "$bundle/Contents/Info.plist"
install -m 644 macos/AppIcon.icns "$bundle/Contents/Resources/AppIcon.icns"
install -m 644 src/python/*.py "$bundle/Contents/Resources/python/"
cp -R omr-runtime "$bundle/Contents/Resources/omr-runtime"
find "$bundle/Contents/Resources/omr-runtime" \( -name "__pycache__" -o -name ".DS_Store" -o -name "*.pyc" -o -name "*.coreml_cache" \) -exec rm -rf {} +
find "$bundle/Contents/Resources/omr-runtime" \( -name "*.dylib" -o -name "*.so" \) -exec codesign --force --sign - {} +
codesign --force --sign - "$bundle/Contents/Resources/omr-runtime/bin/python3.12"
for localization in macos/*.lproj; do
    plutil -lint "$localization/Localizable.strings"
    cp -R "$localization" "$bundle/Contents/Resources/"
done
for file in licenses/*.txt; do
    install -m 644 "$file" "$bundle/Contents/Resources/Licenses/"
done
plutil -lint "$bundle/Contents/Info.plist"
codesign --force --sign - "$bundle"
codesign --verify --strict "$bundle"

version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' macos/Info.plist)
archive="PDF-to-MusicXML-${version}-macOS-$(uname -m).zip"
(cd "$stage" && /usr/bin/zip -qry "$archive" "$app_name")
source_archive="PDF-to-MusicXML-${version}-source.zip"
/usr/bin/zip -qr "$stage/$source_archive" .gitignore LICENSE Cargo.toml Cargo.lock build.rs README.md src native macos scripts tests examples licenses -x '*/.DS_Store' '*/__pycache__/*' '*.pyc' '*.coreml_cache/*'
combined="PDF-to-MusicXML-macOS-$(uname -m).zip"
/usr/bin/ditto -x -k "$stage/$source_archive" "$stage/source"
(cd "$stage" && /usr/bin/zip -qry "$combined" "$app_name" source)
if [ -e "$destination" ]; then
    installed_id=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$destination/Contents/Info.plist")
    test "$installed_id" = "local.mxml.pdf-to-musicxml"
    mv "$destination" "$old"
fi
mv "$bundle" "$destination"
mv "$stage/$archive" "dist/$archive"
mv "$stage/$source_archive" "dist/$source_archive"
mv "$stage/$combined" "dist/$combined"
echo "dist/$archive"
