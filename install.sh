#!/bin/sh
# FortInfer installer for Linux and macOS.
#
#   curl -fsSL https://raw.githubusercontent.com/thirawat27/FortInfer/main/install.sh | sh
#   ./install.sh                      # from a checkout or an unpacked release tarball
#   ./install.sh --prefix /usr/local  # system-wide (uses sudo when needed)
#   ./install.sh --source             # build from source with make (needs gfortran >= 15)
#   ./install.sh --version v0.2.0     # a specific release instead of the latest
#   ./install.sh --uninstall
#
# Order of preference: a fortinfer binary next to this script (release tarball),
# then --source, then the matching binary from the latest GitHub release.
# Default prefix: $HOME/.local (binary in $HOME/.local/bin).
set -eu

REPO="thirawat27/FortInfer"
PREFIX="${PREFIX:-$HOME/.local}"
VERSION="latest"
MODE="auto"

usage() { sed -n '2,13p' "$0" 2>/dev/null | sed 's/^# \{0,1\}//'; }
die() { echo "install.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)    [ $# -ge 2 ] || die "--prefix needs a value"; PREFIX="$2"; shift 2 ;;
    --prefix=*)  PREFIX="${1#*=}"; shift ;;
    --version)   [ $# -ge 2 ] || die "--version needs a value"; VERSION="$2"; shift 2 ;;
    --version=*) VERSION="${1#*=}"; shift ;;
    --source)    MODE="source"; shift ;;
    --download)  MODE="download"; shift ;;
    --uninstall) MODE="uninstall"; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           die "unknown option: $1 (see --help)" ;;
  esac
done

BINDIR="$PREFIX/bin"
SUDO=""
need_sudo() {
  d="$BINDIR"
  while [ ! -d "$d" ]; do d=$(dirname "$d"); done
  if [ ! -w "$d" ] && [ "$(id -u)" -ne 0 ]; then
    command -v sudo >/dev/null 2>&1 || die "$BINDIR is not writable and sudo is missing"
    SUDO="sudo"
  fi
}

install_bin() {
  need_sudo
  $SUDO mkdir -p "$BINDIR"
  $SUDO cp "$1" "$BINDIR/fortinfer.tmp"
  $SUDO chmod 755 "$BINDIR/fortinfer.tmp"
  $SUDO mv -f "$BINDIR/fortinfer.tmp" "$BINDIR/fortinfer"
  echo "installed $BINDIR/fortinfer"
  case ":$PATH:" in
    *":$BINDIR:"*) ;;
    *) echo "note: $BINDIR is not on PATH; add to your shell profile:"
       echo "  export PATH=\"$BINDIR:\$PATH\"" ;;
  esac
  "$BINDIR/fortinfer" --help >/dev/null 2>&1 || \
    echo "warning: $BINDIR/fortinfer did not start; check missing libraries (ldd / otool -L)" >&2
}

if [ "$MODE" = "uninstall" ]; then
  need_sudo
  $SUDO rm -f "$BINDIR/fortinfer"
  echo "removed $BINDIR/fortinfer"
  exit 0
fi

HERE=""
case "$0" in
  */*) HERE=$(cd "$(dirname "$0")" && pwd) ;;
esac

# 1. unpacked release tarball: fortinfer sits next to this script
if [ "$MODE" = "auto" ] && [ -n "$HERE" ] && [ -f "$HERE/fortinfer" ] && [ -x "$HERE/fortinfer" ]; then
  install_bin "$HERE/fortinfer"
  exit 0
fi

# 2. build from a source checkout
if [ "$MODE" = "source" ] || { [ "$MODE" = "auto" ] && [ -n "$HERE" ] && [ -f "$HERE/Makefile" ] && [ -d "$HERE/src" ]; }; then
  [ -n "$HERE" ] && [ -f "$HERE/Makefile" ] || die "--source must be run from a FortInfer checkout"
  MAKE="make"; command -v gmake >/dev/null 2>&1 && MAKE="gmake"
  ( cd "$HERE" && $MAKE ) || die "build failed (gfortran >= 15 needed; try: $MAKE FC=gfortran-15)"
  install_bin "$HERE/build/$(uname -s | tr A-Z a-z)/release/fortinfer"
  exit 0
fi

# 3. download a release binary
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64|Linux-amd64)  ASSET="fortinfer-linux-x86_64.tar.gz" ;;
  Darwin-arm64)              ASSET="fortinfer-macos-arm64.tar.gz" ;;
  *) die "no prebuilt binary for $(uname -s) $(uname -m); clone the repo and run ./install.sh --source" ;;
esac
if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/$REPO/releases/latest/download/$ASSET"
else
  URL="https://github.com/$REPO/releases/download/$VERSION/$ASSET"
fi

TMP=$(mktemp -d 2>/dev/null || mktemp -d -t fortinfer)
trap 'rm -rf "$TMP"' EXIT INT TERM
echo "downloading $URL"
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$URL" -o "$TMP/$ASSET" || die "download failed"
elif command -v wget >/dev/null 2>&1; then
  wget -q "$URL" -O "$TMP/$ASSET" || die "download failed"
else
  die "curl or wget is required"
fi
tar -xzf "$TMP/$ASSET" -C "$TMP"
install_bin "$TMP/fortinfer/fortinfer"
