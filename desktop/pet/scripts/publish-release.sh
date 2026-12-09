#!/usr/bin/env bash
set -euo pipefail

# Publish the GitHub release for the version in package.json, macOS and Windows
# together. Run on the Mac after the release commit and its vX.Y.Z tag are
# pushed (the push builds the Windows installer in CI):
#   bash scripts/publish-release.sh <release-notes.md>
# Builds the notarized macOS files when they are missing, waits for the Windows
# candidate run of the tagged commit, checks both update manifests against the
# files, publishes, then checks what installed copies will download.
pet_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$pet_root"
notes="${1:-}"
if [[ -z "$notes" || ! -f "$notes" ]]; then
  echo "用法：publish-release.sh <发布说明.md>" >&2
  exit 1
fi
version="$(node -p "require('./package.json').version")"
tag="v$version"
repository="ymybxx/tulpa"

commit="$(git rev-parse HEAD)"
if [[ "$(git rev-parse "$tag^{commit}" 2>/dev/null)" != "$commit" ]]; then
  echo "当前提交不是 $tag：先提交版本号并打 $tag 标签。" >&2
  exit 1
fi
if ! git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null; then
  echo "$tag 还没推送到 GitHub。" >&2
  exit 1
fi
if gh release view "$tag" --repo "$repository" >/dev/null 2>&1; then
  echo "$tag 的 Release 已经存在。" >&2
  exit 1
fi

# macOS: signed, notarized DMG plus the update archive and manifest.
mac_files=(
  "release/tulpa-${version}-arm64-mac.zip"
  "release/tulpa-${version}-arm64.dmg"
  "release/latest-mac.yml"
)
for file in "${mac_files[@]}"; do
  if [[ ! -f "$file" ]]; then
    npm run dist:mac:release
    break
  fi
done

# Windows: the candidate installer CI built from this exact commit.
run=""
for _ in $(seq 60); do
  run="$(gh run list --repo "$repository" --workflow windows-desktop.yml --commit "$commit" \
    --json databaseId -q '.[0].databaseId')"
  [[ -n "$run" ]] && break
  sleep 10
done
if [[ -z "$run" ]]; then
  echo "没有找到 $tag 的 Windows 打包任务。" >&2
  exit 1
fi
gh run watch "$run" --repo "$repository" --exit-status >/dev/null
windows_dir="release/windows-$version"
rm -rf "$windows_dir"
gh run download "$run" --repo "$repository" -n tulpa-windows-x64-candidate -D "$windows_dir"
windows_installer="$windows_dir/tulpa-${version}-windows-x64-setup.exe"
if [[ ! -f "$windows_installer" ]]; then
  echo "Windows 安装包的名字或版本不对：$(ls "$windows_dir")" >&2
  exit 1
fi

# Every manifest must describe the files exactly as uploaded.
npx vite-node scripts/check-update-manifest.ts release/latest-mac.yml release
npx vite-node scripts/check-update-manifest.ts "$windows_dir/latest.yml" "$windows_dir"

gh release create "$tag" --repo "$repository" --verify-tag --title "tulpa $version" --notes-file "$notes" \
  "${mac_files[@]}" "$windows_installer" "$windows_dir/latest.yml"

# What installed copies will fetch now.
check="$(mktemp -d)"
for manifest in latest-mac.yml latest.yml; do
  curl -fsSL "https://github.com/$repository/releases/latest/download/$manifest" -o "$check/$manifest"
done
cmp "$check/latest-mac.yml" release/latest-mac.yml
cmp "$check/latest.yml" "$windows_dir/latest.yml"
rm -rf "$check"
echo "已发布：https://github.com/$repository/releases/tag/$tag"
