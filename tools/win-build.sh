#!/usr/bin/env bash
# ---------------------------------------------------------------- win-build
# The Windows build loop in one command: push the working tree to the
# Windows box, build it there and run the tests.
#
#   tools/win-build.sh              build + test
#   tools/win-build.sh --no-test    build only
#   tools/win-build.sh --clean      wipe the build directory first
#
# The Windows machine is reached with the remoterm CLI (probe transport);
# REMOTERM_WIN_IP / REMOTERM_WIN_ROOT override the default target.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IP="${REMOTERM_WIN_IP:-192.168.10.22}"
ROOT="${REMOTERM_WIN_ROOT:-C:\\Users\\ccjjf\\voxelrt\\src}"
BUILD="${REMOTERM_WIN_BUILD:-build-win}"
ARCH="${REMOTERM_WIN_ARCH:-89}"

TEST=1
CLEAN=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-test) TEST=0; shift ;;
        --clean)   CLEAN="-Clean"; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

echo "[win-build] syncing to $IP"
bash "$REPO/tools/win-sync.sh" >/dev/null

echo "[win-build] building (arch $ARCH)"
REMOTE_CMD="powershell -NoProfile -ExecutionPolicy Bypass -File '$ROOT\\tools\\build-win.ps1'"
REMOTE_CMD="$REMOTE_CMD -BuildDir $BUILD -Arch $ARCH"
[ -n "$CLEAN" ] && REMOTE_CMD="$REMOTE_CMD $CLEAN"
[ "$TEST" = "1" ] && REMOTE_CMD="$REMOTE_CMD -Test"

REMOTERM_BIN="${REMOTERM_BIN:-$HOME/remoterm/bin/remoterm}" \
"$REMOTERM_BIN" run "$IP" "$REMOTE_CMD"
