#!/usr/bin/env bash
# ---------------------------------------------------------------- win-sync
# Push the working tree to the Windows build box and run something there.
#
#   tools/win-sync.sh                 # full sync (source tree)
#   tools/win-sync.sh -- cmd ...      # full sync, then run a command
#
# The Windows box is reached with the remoterm CLI (probe transport). The
# environment variables REMOTERM_WIN_IP / REMOTERM_WIN_ROOT override the
# default target.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IP="${REMOTERM_WIN_IP:-192.168.10.22}"
ROOT="${REMOTERM_WIN_ROOT:-C:\\Users\\ccjjf\\voxelrt\\src}"
STAGE="${REMOTERM_WIN_STAGE:-C:\\Users\\ccjjf\\voxelrt}"
ARCHIVE="${STAGE}\\src.zip"

# --- locate the remoterm CLI -------------------------------------------
find_cli() {
    if [ -n "${REMOTERM_BIN:-}" ] && [ -x "${REMOTERM_BIN}" ]; then printf '%s\n' "${REMOTERM_BIN}"; return 0; fi
    for c in "$HOME/remoterm/bin/remoterm" "$HOME/.local/bin/remoterm" "$(command -v remoterm 2>/dev/null || true)"; do
        [ -n "$c" ] && [ -x "$c" ] && { printf '%s\n' "$c"; return 0; }
    done
    return 1
}
CLI="$(find_cli)" || { echo "[win-sync] 找不到 remoterm CLI" >&2; exit 127; }

RUN_CMD=""
if [ "${1:-}" = "--" ]; then shift; RUN_CMD="$*"; fi

# --- pack --------------------------------------------------------------
ZIP="$(mktemp -t win-sync-XXXXXX.zip)"; rm -f "$ZIP"   # zip refuses to update an existing file
trap 'rm -f "$ZIP"' EXIT
echo "[win-sync] 打包源码 -> $ZIP"
( cd "$REPO" && zip -qr "$ZIP" . \
    -x '.git/*' 'build/*' 'saves/*' 'tempate_shader/*' '*.pyc' \
       '*/__pycache__/*' '*.o' '*.so' '*.a' 'tools/v2sl.egg-info/*' )

echo "[win-sync] 上传 -> ${IP}:${ARCHIVE}"
"$CLI" put "$IP" "$ZIP" "$ARCHIVE" >/dev/null

echo "[win-sync] 解压 -> $ROOT"
"$CLI" run "$IP" "if (Test-Path '$ROOT') { Remove-Item -Recurse -Force '$ROOT' }; New-Item -ItemType Directory -Force -Path '$ROOT' | Out-Null; Expand-Archive -Path '$ARCHIVE' -DestinationPath '$ROOT' -Force; 'extracted'" >/dev/null

# The archive keeps the timestamps of the source tree, but the two machines
# usually sit in different time zones: the extracted files would then look
# like they are in the future, and ninja would re-run CMake forever. Shift
# every timestamp by the clock difference between the two machines.
REMOTE_NOW="$("$CLI" run "$IP" "(Get-Date).ToString('o')" 2>/dev/null | grep -o '[0-9-]\{10\}T[0-9:]\{8\}' | head -1)"
if [ -n "$REMOTE_NOW" ]; then
    # both wall clocks are read in the local time zone, so the difference is
    # the clock skew between the two machines
    REMOTE_EPOCH="$(date -d "${REMOTE_NOW%.*}" +%s 2>/dev/null || echo '')"
    LOCAL_EPOCH="$(date +%s)"
    if [ -n "$REMOTE_EPOCH" ]; then
        SKEW=$((REMOTE_EPOCH - LOCAL_EPOCH))
        echo "[win-sync] 修正时间戳偏移 ${SKEW}s"
        "$CLI" run "$IP" "\$root='$ROOT'; Get-ChildItem \$root -Recurse -File -Force | ForEach-Object { \$_.LastWriteTime = \$_.LastWriteTime.AddSeconds($SKEW) }; 'skewed'" >/dev/null
    fi
fi

if [ -n "$RUN_CMD" ]; then
    echo "[win-sync] 远端执行: $RUN_CMD"
    "$CLI" run "$IP" "$RUN_CMD"
else
    echo "[win-sync] 完成"
fi
