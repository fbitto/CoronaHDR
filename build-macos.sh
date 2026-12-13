#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(uname -m)" = arm64
version=$(uv run --locked python -c "from importlib.metadata import version; print(version('coronahdr'))")
python=$(uv python find --managed-python --system "$(cat .python-version)")
app=dist/image/CoronaHDR.app
contents="$app/Contents"
runtime="$contents/Resources/runtime"
mkdir -p dist
mkdir dist/image
mkdir -p "$contents/MacOS" "$contents/Resources"
ditto "$(dirname "$(dirname "$python")")" "$runtime"
uv export --locked --no-dev --no-emit-project -o dist/requirements.txt >/dev/null
uv pip install --python "$python" --target "$runtime/lib/python3.14/site-packages" \
  --link-mode copy --no-deps -r dist/requirements.txt .
cp LICENSE NOTICE.md README.md "$contents/Resources/"
cat > "$contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>CoronaHDR</string>
<key>CFBundleName</key><string>CoronaHDR</string>
<key>CFBundleIdentifier</key><string>com.github.fbitto.CoronaHDR</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>$version</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
plutil -lint "$contents/Info.plist"
clang -arch arm64 -mmacosx-version-min=14.0 -o "$contents/MacOS/CoronaHDR" -x c - <<'C'
#include <mach-o/dyld.h>
#include <libgen.h>
#include <limits.h>
#include <stdio.h>
#include <unistd.h>
int main(void) {
    char path[PATH_MAX], python[PATH_MAX];
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size) != 0) return 1;
    if (snprintf(python, sizeof python, "%s/../Resources/runtime/bin/python3.14",
                 dirname(path)) >= sizeof python) return 1;
    execl(python, python, "-I", "-B", "-X", "utf8", "-c",
          "from coronahdr import main; main()", (char *)NULL);
    perror("CoronaHDR");
    return 1;
}
C
codesign --force --sign - "$app"
codesign --verify --strict "$app"
ln -s /Applications dist/image/Applications
dmg="dist/CoronaHDR-$version-macOS-AppleSilicon.dmg"
hdiutil create -volname CoronaHDR -srcfolder dist/image -format UDZO "$dmg"
hdiutil verify "$dmg"
mount=$(mktemp -d)
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "$dmg"
trap 'hdiutil detach "$mount"' EXIT
cd "$mount"
codesign --verify --strict CoronaHDR.app
CORONAHDR_SMOKE_VERSION="$version" ./CoronaHDR.app/Contents/MacOS/CoronaHDR
cd /
