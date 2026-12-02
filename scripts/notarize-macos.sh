#!/usr/bin/env bash
# Sign, notarize, staple, and package PDF to MusicXML.app for macOS distribution.
#
# All signing and Apple Notary credentials must be supplied via environment variables
# at invocation time and are never stored in repository files:
#   APPLE_DEVELOPER_ID    "Developer ID Application: ..." signing identity (required)
#   APPLE_NOTARY_PROFILE  xcrun notarytool keychain profile name (optional if APPLE_TEAM_ID is set)
#   APPLE_TEAM_ID         10-character Apple Developer Team ID for Xcode Notary upload (optional if APPLE_NOTARY_PROFILE is set)
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$(uname -s)" != "Darwin" ]; then
    echo "Error: macOS is required to sign and notarize the app bundle." >&2
    exit 1
fi

if [ -z "${APPLE_DEVELOPER_ID:-}" ] || [ "${APPLE_DEVELOPER_ID}" = "-" ]; then
    echo "Error: set APPLE_DEVELOPER_ID to a valid 'Developer ID Application' identity." >&2
    exit 1
fi

if [ -z "${APPLE_NOTARY_PROFILE:-}" ] && [ -z "${APPLE_TEAM_ID:-}" ]; then
    echo "Error: set either APPLE_NOTARY_PROFILE (for notarytool) or APPLE_TEAM_ID (for xcodebuild Notary upload)." >&2
    exit 1
fi

echo "==> 1/5 Building release bundle..."
sh scripts/package-macos.sh

app_name="PDF to MusicXML.app"
dist_app="dist/$app_name"
version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' macos/Info.plist)"
build_num="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' macos/Info.plist)"
bundle_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' macos/Info.plist)"
arch="$(uname -m)"

mkdir -p target
work_dir="$(mktemp -d "target/.notarize.XXXXXXXX")"
cleanup() {
    rm -rf "$work_dir"
}
trap cleanup EXIT HUP INT TERM

staged_app="$work_dir/$app_name"
ditto "$dist_app" "$staged_app"
find "$staged_app" \( -name "__pycache__" -o -name ".DS_Store" -o -name "*.pyc" -o -name "*.coreml_cache" \) -exec rm -rf {} +

echo "==> 2/5 Signing nested Mach-O libraries and OMR runtime with Hardened Runtime..."
find "$staged_app/Contents/Resources/omr-runtime" -type f \( -name "*.dylib" -o -name "*.so" \) -print0 \
    | xargs -0 -n 1 /usr/bin/codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID"

/usr/bin/codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID" \
    "$staged_app/Contents/Resources/omr-runtime/bin/python3.12"
/usr/bin/codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID" \
    "$staged_app/Contents/MacOS/pdf-to-mxml"
/usr/bin/codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID" \
    "$staged_app"

/usr/bin/codesign --verify --deep --strict "$staged_app"

echo "==> 3/5 Submitting to Apple Notary Service..."
if [ -n "${APPLE_NOTARY_PROFILE:-}" ]; then
    submit_zip="$work_dir/notary-submit.zip"
    ditto -c -k --sequesterRsrc --keepParent "$staged_app" "$submit_zip"
    xcrun notarytool submit "$submit_zip" \
        --keychain-profile "$APPLE_NOTARY_PROFILE" \
        --wait
    notarized_app="$staged_app"
    xcrun stapler staple "$notarized_app"
else
    archive_path="$work_dir/PDFToMusicXML.xcarchive"
    export_plist="$work_dir/ExportOptions.plist"
    mkdir -p "$archive_path/Products/Applications"
    ditto "$staged_app" "$archive_path/Products/Applications/$app_name"

    cat > "$archive_path/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>ApplicationProperties</key>
    <dict>
        <key>ApplicationPath</key>
        <string>Applications/$app_name</string>
        <key>CFBundleIdentifier</key>
        <string>${bundle_id}</string>
        <key>CFBundleShortVersionString</key>
        <string>${version}</string>
        <key>CFBundleVersion</key>
        <string>${build_num}</string>
        <key>SigningIdentity</key>
        <string>${APPLE_DEVELOPER_ID}</string>
        <key>Team</key>
        <string>${APPLE_TEAM_ID}</string>
    </dict>
    <key>ArchiveVersion</key>
    <integer>2</integer>
    <key>CreationDate</key>
    <date>2026-01-01T00:00:00Z</date>
    <key>Name</key>
    <string>PDF to MusicXML</string>
    <key>SchemeName</key>
    <string>PDF to MusicXML</string>
</dict>
</plist>
EOF

    cat > "$export_plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>destination</key>
    <string>upload</string>
    <key>method</key>
    <string>developer-id</string>
    <key>signingStyle</key>
    <string>automatic</string>
    <key>teamID</key>
    <string>${APPLE_TEAM_ID}</string>
</dict>
</plist>
EOF

    xcodebuild -exportArchive \
        -archivePath "$archive_path" \
        -exportOptionsPlist "$export_plist" \
        -exportPath "$work_dir/export" \
        -allowProvisioningUpdates

    submission_app="$(find "$archive_path/Submissions" -maxdepth 2 -name "$app_name" -print -quit)"
    if [ -z "$submission_app" ]; then
        echo "Error: could not locate uploaded app in $archive_path/Submissions" >&2
        exit 1
    fi

    notarized_app="$work_dir/notarized/$app_name"
    mkdir -p "$work_dir/notarized"
    ditto "$submission_app" "$notarized_app"

    echo "==> 4/5 Waiting for Apple Notary Service ticket and stapling..."
    attempts=0
    until xcrun stapler staple "$notarized_app" >/dev/null 2>&1; do
        attempts=$((attempts + 1))
        if [ "$attempts" -ge 40 ]; then
            echo "Error: timed out waiting for Apple notarization ticket." >&2
            xcrun stapler staple -v "$notarized_app" >&2 || true
            exit 1
        fi
        sleep 15
    done
fi

echo "==> 5/5 Verifying notarized app and building release archive..."
xcrun stapler validate "$notarized_app"
/usr/bin/codesign --verify --deep --strict --verbose=2 "$notarized_app"
/usr/sbin/spctl -a -vvv -t exec "$notarized_app"

rm -rf "$dist_app"
ditto "$notarized_app" "$dist_app"

release_zip="dist/PDF-to-MusicXML-${version}-macOS-${arch}.zip"
rm -f "$release_zip"
ditto -c -k --sequesterRsrc --keepParent "$dist_app" "$release_zip"

sums_file="dist/PDF-to-MusicXML-${version}-SHA256SUMS.txt"
(
    cd dist
    shasum -a 256 \
        "$(basename "$release_zip")" \
        "PDF-to-MusicXML-${version}-source.zip" \
        > "$(basename "$sums_file")"
)

echo "Done: $release_zip"
