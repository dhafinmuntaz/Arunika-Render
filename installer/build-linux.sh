#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

SKIP_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--skip-build]" >&2
      exit 1
      ;;
  esac
done

VERSION="$(grep -m1 -E '^version[[:space:]]*=' "$REPO_ROOT/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/' || true)"
if [[ -z "$VERSION" ]]; then
  VERSION="0.4.0-alpha"
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "[Arunika Linux] Building release binary (arunika-viewer v${VERSION})..."
  cargo build --release -p arunika-viewer
fi

BIN_SRC="$REPO_ROOT/target/release/arunika-viewer"
if [[ ! -x "$BIN_SRC" ]]; then
  echo "[Arunika Linux] ERROR: Release binary not found at $BIN_SRC" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PKG_DIR="$WORK_DIR/arunika-render"
mkdir -p "$PKG_DIR"

cp -p "$BIN_SRC" "$PKG_DIR/arunika-viewer"
chmod 0755 "$PKG_DIR/arunika-viewer"

if [[ -d "$REPO_ROOT/crates/arunika-viewer/assets" ]]; then
  cp -a "$REPO_ROOT/crates/arunika-viewer/assets" "$PKG_DIR/assets"
fi

if [[ -f "$REPO_ROOT/installer/arunika-logo.svg" ]]; then
  cp -p "$REPO_ROOT/installer/arunika-logo.svg" "$PKG_DIR/arunika-render.svg"
fi

if [[ -f "$REPO_ROOT/LICENSE" ]]; then
  cp -p "$REPO_ROOT/LICENSE" "$PKG_DIR/LICENSE"
fi

# Bundle Intel OpenImageDenoise + TBB shared libs built alongside target/release/arunika-viewer
OIDN_COUNT=0
shopt -s nullglob
for lib in "$REPO_ROOT"/target/release/libOpenImageDenoise*.so* "$REPO_ROOT"/target/release/libtbb*.so*; do
  cp -a "$lib" "$PKG_DIR/"
  OIDN_COUNT=$((OIDN_COUNT + 1))
done

# Deduplicate copied SONAME/dev symlinks (where cargo/oidn copied identical regular files) back into relative symlinks
declare -A CANONICAL_BY_HASH=()
for f in "$PKG_DIR"/lib*.so*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  base="$(basename "$f")"
  h="$(sha256sum "$f" | awk '{print $1}')"
  prev="${CANONICAL_BY_HASH[$h]:-}"
  if [[ -z "$prev" || ${#base} -gt ${#prev} ]]; then
    CANONICAL_BY_HASH[$h]="$base"
  fi
done
DEDUP_COUNT=0
for f in "$PKG_DIR"/lib*.so*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  base="$(basename "$f")"
  h="$(sha256sum "$f" | awk '{print $1}')"
  target="${CANONICAL_BY_HASH[$h]}"
  if [[ "$base" != "$target" ]]; then
    ln -sfn "$target" "$f"
    DEDUP_COUNT=$((DEDUP_COUNT + 1))
  fi
done
shopt -u nullglob

echo "[Arunika Linux] Bundled $OIDN_COUNT OIDN/TBB shared library entries ($DEDUP_COUNT deduplicated to symlinks)."
if [[ "$OIDN_COUNT" -eq 0 ]]; then
  echo "[Arunika Linux] WARNING: No OIDN .so libraries found in target/release; denoising may require system OIDN." >&2
fi

cat > "$PKG_DIR/README-LINUX.txt" <<EOF
Arunika Render v${VERSION} (Linux x86_64)
=========================================

Launch:
  arunika-render        (recommended launcher wrapper)
  arunika-viewer        (direct ELF binary)

Troubleshooting display/GPU backends on Linux:
  WINIT_UNIX_BACKEND=x11 arunika-render     # Force X11/XWayland if Wayland fails
  ARUNIKA_DECORATIONS=1 arunika-render      # Enable native window titlebar

Using Live Sync with SketchUp running under Wine:
  1. Download ArunikaLiveSync.rbz from the same GitHub Release.
  2. Open SketchUp (Wine), go to Extensions -> Extension Manager -> Install Extension,
     and choose ArunikaLiveSync.rbz.
  3. Launch native Linux 'arunika-render' first (recommended), or click
     'Start Live Sync' inside SketchUp (the extension will look for arunika-render
     and connect over 127.0.0.1:47821).
  4. Textures exported by Wine SketchUp are written to Z:/tmp/arunika_live_sync_tex
     (/tmp/arunika_live_sync_tex on Linux) so native Arunika loads them directly.

Uninstall:
  Run uninstall.sh inside this installation directory, or pass --uninstall to
  ArunikaRender-Linux-x86_64-${VERSION}.run.
EOF

PAYLOAD_TAR="$WORK_DIR/payload.tar.gz"
GZIP=-9 tar -C "$WORK_DIR" -czf "$PAYLOAD_TAR" "arunika-render"

OUT_RUN="$REPO_ROOT/installer/ArunikaRender-Linux-x86_64-${VERSION}.run"

cat > "$OUT_RUN" <<'INSTALLER_EOF'
#!/usr/bin/env bash
set -euo pipefail

VERSION="__ARUNIKA_VERSION__"

if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
  PREFIX="/opt/arunika-render"
  BIN_DIR="/usr/local/bin"
  SHARE_DIR="/usr/local/share"
else
  PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/arunika-render"
  BIN_DIR="$HOME/.local/bin"
  SHARE_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
fi

UNINSTALL=0
EXTRACT_ONLY=""

usage() {
  cat <<EOF
Arunika Render v${VERSION} Linux x86_64 Installer

Usage:
  ./$(basename "$0") [options]

Options:
  --prefix DIR         Install directory (default: ~/.local/share/arunika-render, or /opt/arunika-render as root)
  --extract-only DIR   Extract files into DIR without installing shortcuts or symlinks
  --uninstall          Remove an existing installation (respects --prefix)
  --help               Show this help message

Note for SketchUp under Wine:
  This installer installs only the native Linux Arunika Render app.
  To connect SketchUp (Wine), install ArunikaLiveSync.rbz separately inside
  SketchUp via Extensions -> Extension Manager.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      [[ $# -ge 2 ]] || { echo "Missing directory for --prefix" >&2; exit 1; }
      PREFIX="$2"
      shift 2
      ;;
    --extract-only)
      [[ $# -ge 2 ]] || { echo "Missing directory for --extract-only" >&2; exit 1; }
      EXTRACT_ONLY="$2"
      shift 2
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

remove_install() {
  local target_prefix="$1"
  echo "[Arunika] Removing $target_prefix ..."
  rm -rf "$target_prefix"
  rm -f "$BIN_DIR/arunika-viewer" "$BIN_DIR/arunika-render"
  rm -f "$SHARE_DIR/applications/arunika-render.desktop"
  rm -f "$SHARE_DIR/icons/hicolor/scalable/apps/arunika-render.svg"
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$SHARE_DIR/applications" >/dev/null 2>&1 || true
  fi
  echo "[Arunika] Uninstalled."
}

if [[ "$UNINSTALL" -eq 1 ]]; then
  remove_install "$PREFIX"
  exit 0
fi

ARCHIVE_LINE="$(awk '/^__ARCHIVE_BELOW__$/ {print NR + 1; exit 0;}' "$0")"
if [[ -z "$ARCHIVE_LINE" ]]; then
  echo "[Arunika] ERROR: Corrupt installer archive marker." >&2
  exit 1
fi

if [[ -n "$EXTRACT_ONLY" ]]; then
  mkdir -p "$EXTRACT_ONLY"
  tail -n +"$ARCHIVE_LINE" "$0" | tar -xz -C "$EXTRACT_ONLY"
  echo "[Arunika] Extracted to $EXTRACT_ONLY/arunika-render"
  exit 0
fi

TMP_EXTRACT="$(mktemp -d)"
trap 'rm -rf "$TMP_EXTRACT"' EXIT
tail -n +"$ARCHIVE_LINE" "$0" | tar -xz -C "$TMP_EXTRACT"

echo "[Arunika] Installing Arunika Render v${VERSION} to $PREFIX ..."
mkdir -p "$PREFIX"
rm -rf "$PREFIX.old"
cp -a "$TMP_EXTRACT/arunika-render/"* "$PREFIX/"
chmod 0755 "$PREFIX/arunika-viewer"

cat > "$PREFIX/arunika-render" <<'WRAPPER_EOF'
#!/usr/bin/env bash
set -uo pipefail

SELF_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  RESOLVED="$(readlink -f "$SELF_PATH" 2>/dev/null || printf '%s' "$SELF_PATH")"
else
  RESOLVED="$SELF_PATH"
fi
APP_DIR="$(cd "$(dirname "$RESOLVED")" && pwd)"

# Sanitize Wine / Lutris / Bottles / Steam runtime hooks when launched via Wine start.exe /unix
# while preserving WINEPREFIX so live_sync.rs can translate C:\ paths.
if [[ -n "${WINEPREFIX:-}" || -n "${WINELOADER:-}" || -n "${WINE:-}" ]]; then
  unset LD_PRELOAD || true
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    clean_ld=""
    IFS=':' read -ra ld_parts <<< "$LD_LIBRARY_PATH"
    for p in "${ld_parts[@]}"; do
      [[ -z "$p" ]] && continue
      case "$p" in
        *wine*|*proton*|*lutris*|*bottles*|*steam-runtime*|*pressure-vessel*) continue ;;
      esac
      clean_ld="${clean_ld:+${clean_ld}:}${p}"
    done
    if [[ -n "$clean_ld" ]]; then
      export LD_LIBRARY_PATH="$clean_ld"
    else
      unset LD_LIBRARY_PATH || true
    fi
  fi
fi

export LD_LIBRARY_PATH="${APP_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

"$APP_DIR/arunika-viewer" "$@"
rc=$?

is_info=0
for arg in "$@"; do
  case "$arg" in
    -h|--help|-V|--version) is_info=1 ;;
  esac
done

if [[ $rc -ne 0 && $is_info -eq 0 ]]; then
  echo "" >&2
  echo "[Arunika] Viewer exited with status $rc." >&2
  echo "[Arunika] Linux troubleshooting:" >&2
  echo "  - Ensure Vulkan drivers (mesa-vulkan-drivers / nvidia-utils) & libgtk-3 are installed" >&2
  echo "  - On Wayland compositors, try: WINIT_UNIX_BACKEND=x11 arunika-render" >&2
  echo "  - For native titlebar on tiling WMs, try: ARUNIKA_DECORATIONS=1 arunika-render" >&2
fi

exit $rc
WRAPPER_EOF
chmod 0755 "$PREFIX/arunika-render"

mkdir -p "$BIN_DIR"
ln -sf "$PREFIX/arunika-viewer" "$BIN_DIR/arunika-viewer"
ln -sf "$PREFIX/arunika-render" "$BIN_DIR/arunika-render"

if [[ -f "$PREFIX/arunika-render.svg" ]]; then
  mkdir -p "$SHARE_DIR/icons/hicolor/scalable/apps"
  cp -p "$PREFIX/arunika-render.svg" "$SHARE_DIR/icons/hicolor/scalable/apps/arunika-render.svg"
fi

mkdir -p "$SHARE_DIR/applications"
cat > "$SHARE_DIR/applications/arunika-render.desktop" <<DESKTOP_EOF
[Desktop Entry]
Type=Application
Name=Arunika Render
Comment=Real-time architectural renderer for SketchUp
Exec=${PREFIX}/arunika-render %F
Path=${PREFIX}
Icon=arunika-render
Terminal=false
Categories=Graphics;3DGraphics;Architecture;
StartupWMClass=arunika-viewer
DESKTOP_EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$SHARE_DIR/applications" >/dev/null 2>&1 || true
fi

cat > "$PREFIX/uninstall.sh" <<UNINSTALL_EOF
#!/usr/bin/env bash
set -euo pipefail
rm -rf "${PREFIX}"
rm -f "${BIN_DIR}/arunika-viewer" "${BIN_DIR}/arunika-render"
rm -f "${SHARE_DIR}/applications/arunika-render.desktop"
rm -f "${SHARE_DIR}/icons/hicolor/scalable/apps/arunika-render.svg"
echo "Arunika Render uninstalled."
UNINSTALL_EOF
chmod 0755 "$PREFIX/uninstall.sh"

if command -v ldd >/dev/null 2>&1; then
  MISSING_LIBS="$(ldd "$PREFIX/arunika-viewer" 2>/dev/null | grep 'not found' || true)"
  if [[ -n "$MISSING_LIBS" ]]; then
    echo ""
    echo "[Arunika] WARNING: Missing system shared libraries detected:"
    echo "$MISSING_LIBS"
    echo "[Arunika] Make sure Vulkan / X11 / Wayland / GTK3 runtime libraries are installed on your distro."
  fi
fi

echo ""
echo "[Arunika] Installation complete!"
echo "  Launcher:    $PREFIX/arunika-render"
echo "  Binary:      $PREFIX/arunika-viewer"
echo "  Commands:    $BIN_DIR/arunika-render (and arunika-viewer)"
echo "  Desktop app: $SHARE_DIR/applications/arunika-render.desktop"
echo "  Uninstall:   $PREFIX/uninstall.sh"
echo ""
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "  Note: Add '$BIN_DIR' to your PATH to launch 'arunika-render' from any terminal." ;;
esac
echo "  SketchUp under Wine: install ArunikaLiveSync.rbz separately in SketchUp"
echo "  (Extensions -> Extension Manager -> Install Extension)."
exit 0

__ARCHIVE_BELOW__
INSTALLER_EOF

sed -i "s/__ARUNIKA_VERSION__/${VERSION}/g" "$OUT_RUN"
cat "$PAYLOAD_TAR" >> "$OUT_RUN"
chmod 0755 "$OUT_RUN"

SIZE_BYTES="$(wc -c < "$OUT_RUN" | tr -d '[:space:]')"
echo "[Arunika Linux] Installer created: $OUT_RUN (${SIZE_BYTES} bytes)"
exit 0
