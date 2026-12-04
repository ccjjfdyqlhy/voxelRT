#!/usr/bin/env bash
# VoxelRT2 门面图渲染流水线
#
# 通过 V2RT 的存档接口（tools/v2sl，MCP 同源）读取 showcase 场景，
# 用无头路径追踪渲染器 build/voxelshot 出图。
#
# 场景由 tools/showcase_build.py 一键生成（拱桥 + 沙洲 + 灯塔），
# 建议先跑一次：
#   python3 tools/showcase_build.py --saves "$SAVES" --scene "$SCENE"
#
# 依赖:
#   1) 已编译的无头渲染器: build/voxelshot
#        cmake --build build --target voxelshot -j$(nproc)
#   2) 一台 NVIDIA GPU（路径追踪很吃算力）
#
# 用法:
#   bash tools/shoot.sh                     # 用默认机位组
#   bash tools/shoot.sh shots/my_list.txt   # 用自定义机位表
#
# 机位表格式（每行一条，| 分隔）:
#   name|pos x y z|target x y z|daytime|backend
#   hero|132 24 -100|98 5 -180|215|dda
#
# 环境变量:
#   W=1280 H=720 SPP=16 FRAMES=64 DIST=40 FOV=70
#
# 注意: daytime 建议取 150..320（白天到黄昏）。小于 60 或大于 320 会是夜间，
#       画面几乎全黑。backend 可选 dda / optix / rt3。
#       spp 上限 64（voxelshot 硬限制），dist 取值 4..128。

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1

SAVES="${VOXELRT_SAVES:-/home/darkstar/V2RT/saves}"
SCENE="${VOXELRT_SCENE:-showcase}"
OUT="${VOXELRT_OUT:-$ROOT/docs/images}"
LIST="${1:-}"
W="${W:-1280}"
H="${H:-720}"
SPP="${SPP:-16}"
FRAMES="${FRAMES:-64}"
DIST="${DIST:-40}"
FOV="${FOV:-70}"

if [ ! -x "$ROOT/build/voxelshot" ]; then
  echo "缺少 build/voxelshot，先编译："
  echo "  cmake --build build --target voxelshot -j\$(nproc)"
  exit 1
fi

mkdir -p "$OUT"

# PPM -> PNG（纯标准库，无第三方依赖）
ppm2png() {
  python3 - "$1" <<'EOF'
import struct, zlib, sys
p = sys.argv[1]
d = open(p, 'rb').read()
if not d.startswith(b'P6'):
    sys.exit(0)
f = []; pos = 2
while len(f) < 3:
    while d[pos:pos+1].isspace(): pos += 1
    if d[pos:pos+1] == b'#':
        while d[pos:pos+1] not in (b'\n', b'\r'): pos += 1
        continue
    s = pos
    while not d[pos:pos+1].isspace(): pos += 1
    f.append(int(d[s:pos]))
pos += 1
w, h = f[0], f[1]
rgb = d[pos:]
raw = bytearray(); stride = w * 3
for y in range(h):
    raw.append(0); raw += rgb[y*stride:(y+1)*stride]
def ch(t, dd):
    return struct.pack('>I', len(dd)) + t + dd + struct.pack('>I', zlib.crc32(t+dd) & 0xffffffff)
open(p, 'wb').write(b'\x89PNG\r\n\x1a\n'
    + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    + ch(b'IDAT', zlib.compress(bytes(raw), 6)) + ch(b'IEND', b''))
EOF
}

DEFAULT_SHOTS=(
  # 主图：白天的湖岸全景，桥、沙滩、草地与远山都在画面里。
  "hero|132 24 -100|98 5 -180|215|dda"
  # 黄昏贴水面机位：路径追踪的水面反射、折射与浅滩透光都在这一张里。
  "sunset|120 16 -145|98 6 -200|295|dda"
  # 沿桥轴的对称机位：拱形与水中倒影。
  "causeway|100 26 -92|100 4 -200|250|dda"
  # 高空俯视：展示程序化地形、湖的形状与无限世界的尺度。
  "aerial|112 82 -104|96 0 -188|220|dda"
  # 同一机位的 OptiX 硬件光追出图，用于与 dda 后端对比。
  "optix|132 24 -100|98 5 -180|215|optix"
)

if [ -n "$LIST" ] && [ -f "$LIST" ]; then
  mapfile -t SHOTS < "$LIST"
else
  SHOTS=("${DEFAULT_SHOTS[@]}")
fi

echo "场景: $SAVES/$SCENE    输出: $OUT    ${W}x${H} spp=$SPP frames=$FRAMES"
echo

for spec in "${SHOTS[@]}"; do
  IFS='|' read -r name pos tgt dt be <<< "$spec"
  out="$OUT/$name.png"
  echo "=== $name : ($pos) -> ($tgt)  day=$dt  backend=$be ==="
  start=$(date +%s)
  if timeout 2400 "$ROOT/build/voxelshot" \
        --scene "$SCENE" --saves "$SAVES" \
        --pos $pos --target $tgt --out "$out" \
        --width "$W" --height "$H" --spp "$SPP" --frames "$FRAMES" \
        --dist "$DIST" --fov "$FOV" \
        --daytime "$dt" --backend "$be" >/dev/null 2>&1; then
    ppm2png "$out"
    echo "  ok  $(stat -c%s "$out") bytes  ($(( $(date +%s) - start ))s)"
  else
    echo "  FAILED $name"
  fi
done

echo
echo "=== 产出 ==="
ls -la "$OUT"/*.png 2>/dev/null
