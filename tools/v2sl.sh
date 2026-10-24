#!/bin/sh
# Launcher for the v2sl CLI - no PYTHONPATH fiddling needed.
#
#   tools/v2sl.sh scenes
#   tools/v2sl.sh info --scene 2
#   tools/v2sl.sh get 100 2 64 --scene 2

here=$(cd "$(dirname "$0")" && pwd)
PYTHONPATH="$here:$PYTHONPATH"
export PYTHONPATH
exec python3 -m v2sl "$@"
