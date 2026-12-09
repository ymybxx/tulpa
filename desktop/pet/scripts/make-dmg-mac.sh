#!/usr/bin/env bash
set -euo pipefail

# Wrap the signed app in a fast-mounting UDZO disk image with a custom volume
# icon, drag-to-Applications arrow background, and Finder window layout so
# double-clicking opens the install window within seconds instead of stalling
# on single-threaded ULMO (LZMA) verification. Run after adhoc-sign-mac.sh.
pet_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd "$pet_root/../.." && pwd)"
export UV_CACHE_DIR="$project_root/.cache/uv"

application="$pet_root/release/mac-arm64/tulpa.app"
version="$(node -p "require('$pet_root/package.json').version")"
image="${1:-$pet_root/release/tulpa-${version}-arm64.dmg}"
volname="tulpa"

app_builder="$pet_root/node_modules/app-builder-bin/mac/app-builder_arm64"
dmg_vendor="$pet_root/node_modules/dmg-builder/vendor"
background="$pet_root/node_modules/dmg-builder/templates/background.tiff"
volume_icon="$pet_root/packaging/brand/tulpa.icns"

if [[ ! -d "$application" ]]; then
  echo "没有找到 tulpa.app，请先运行 npm run dist:mac:local。" >&2
  exit 1
fi
codesign --verify --deep --strict "$application"

build_python="$(uv python find 3.11)"
work_dir="$(mktemp -d)"
device=""
cleanup() {
  if [[ -n "$device" ]]; then
    hdiutil detach -quiet "$device" 2>/dev/null || hdiutil detach -force -quiet "$device" 2>/dev/null || true
  fi
  rm -rf "$work_dir"
}
trap cleanup EXIT

staging="$work_dir/staging"
mkdir -p "$staging"
ditto "$application" "$staging/tulpa.app"
ln -s /Applications "$staging/Applications"
# Reserve a few MiB in the APFS container for the volume icon, background, and .DS_Store.
dd if=/dev/zero of="$staging/.pad" bs=1048576 count=4 status=none

if [[ -d "/Volumes/$volname" ]]; then
  hdiutil detach -quiet "/Volumes/$volname" 2>/dev/null || true
fi

rw_image="$work_dir/rw.dmg"
hdiutil create -quiet -volname "$volname" -srcfolder "$staging" \
  -anyowners -nospotlight -fs APFS -format UDRW "$rw_image"
rm -rf "$staging"

attach_out="$(hdiutil attach -noverify -noautoopen -readwrite "$rw_image")"
device="$(awk '/^\/dev\//{print $1; exit}' <<<"$attach_out")"
mount_point="$(awk -F'\t' '/\/Volumes\//{print $NF; exit}' <<<"$attach_out")"
if [[ -z "$device" || -z "$mount_point" || ! -d "$mount_point" ]]; then
  echo "无法挂载临时可写镜像：$attach_out" >&2
  exit 1
fi
rm -f "$mount_point/.pad"

if [[ -x "$app_builder" && -f "$dmg_vendor/dmgbuild/core.py" && -f "$background" ]]; then
  layout_json="$("$app_builder" dmg \
    --volume "$mount_point" \
    --icon "$volume_icon" \
    --background "$background")"

  eval "$("$build_python" -c '
import json, shlex, sys
info = json.loads(sys.argv[1])
w = int(info.get("backgroundWidth") or 540)
h = int(info.get("backgroundHeight") or 380)
print("export backgroundFile=" + shlex.quote(info["backgroundFile"]))
print(f"export windowX=400 windowY={(1440 - h) // 2} windowWidth={w} windowHeight={h}")
' "$layout_json")"

  PYTHONIOENCODING=utf8 \
  volumePath="$mount_point" \
  iconSize=80 \
  iconTextSize=12 \
  iconLocations="'tulpa.app': (130, 220), 'Applications': (410, 220)" \
  "$build_python" "$dmg_vendor/dmgbuild/core.py"
fi

sync
for attempt in 1 2 3 4 5; do
  if hdiutil detach -quiet "$device" 2>/dev/null; then
    device=""
    break
  fi
  sleep 1
done
if [[ -n "$device" ]]; then
  hdiutil detach -force -quiet "$device"
  device=""
fi

mkdir -p "$(dirname "$image")"
rm -f "$image"
hdiutil convert -quiet "$rw_image" -format UDZO -imagekey zlib-level=9 -o "$image"
hdiutil verify -quiet "$image"
echo "安装镜像已生成：${image}（$(du -h "$image" | cut -f1)，安装后 $(du -sh "$application" | cut -f1)）"
