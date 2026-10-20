#!/usr/bin/env bash
# Install an already-tested build without touching config.cfg or saves/.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "usage: VOXELRT_BUILD_DIR=/path/to/build $0 /path/to/runtime-directory" >&2
  exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=${VOXELRT_BUILD_DIR:-"$root/build"}
dest=$1
[[ -d "$dest" ]] || { echo "runtime directory does not exist: $dest" >&2; exit 1; }
[[ -x "$build/voxelrt" && -f "$build/rt_optix_kernels.ptx" ]] || {
  echo "build voxelrt and its matching OptiX PTX first" >&2; exit 1;
}
mkdir -p -- "$dest/backups" "$dest/textures"
stamp=$(date -u +%Y%m%dT%H%M%SZ)-$$
if [[ ${VOXELRT_BACKUP_SAVES:-0} == 1 ]]; then
  tar -czf "$dest/backups/data-before-$stamp.tar.gz" -C "$dest" \
    config.cfg saves
fi
if [[ -e "$dest/voxelrt" ]]; then
  cp -p -- "$dest/voxelrt" "$dest/backups/voxelrt-$stamp"
fi
if [[ -e "$dest/rt_optix_kernels.ptx" ]]; then
  cp -p -- "$dest/rt_optix_kernels.ptx" "$dest/backups/rt_optix_kernels-$stamp.ptx"
fi
# Ship textures only when the user has no version of that file already.
for texture in "$root"/textures/*.ppm; do
  [[ -e "$texture" ]] || continue
  [[ -e "$dest/textures/${texture##*/}" ]] || cp -p -- "$texture" "$dest/textures/"
done
# Write the matching PTX first; atomically expose the new executable last.
cp -p -- "$build/rt_optix_kernels.ptx" "$dest/.rt_optix_kernels.ptx.$stamp"
mv -f -- "$dest/.rt_optix_kernels.ptx.$stamp" "$dest/rt_optix_kernels.ptx"
cp -p -- "$build/voxelrt" "$dest/.voxelrt.$stamp"
chmod 755 "$dest/.voxelrt.$stamp"
mv -f -- "$dest/.voxelrt.$stamp" "$dest/voxelrt"
printf 'Installed %s; previous program backed up in %s/backups/\n' "$dest/voxelrt" "$dest"
