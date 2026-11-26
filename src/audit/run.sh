#!/bin/sh
# Optional network-isolated CPU container launcher. Required env: IMG (an image built with the versions in
# requirements.txt), DATA (dir with C-MAPSS txt files), OUT (writable output dir).
set -e
CODE=$(cd "$(dirname "$0")" && pwd)
for v in IMG DATA OUT; do eval "val=\$$v"; [ -n "$val" ] || { echo "set $v" >&2; exit 2; }; done
DIGEST=$(docker image inspect --format '{{.Id}}' "$IMG")
MODE="--rm"; [ -n "$NAME" ] && MODE="-d --name $NAME"
exec docker run $MODE --network none --memory ${MEM:-8g} --cpus 4 --pids-limit 512 \
  --read-only --tmpfs /tmp:rw,size=2g --security-opt no-new-privileges --cap-drop ALL --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e MPLBACKEND=Agg -e PYTHONHASHSEED=0 -e MPLCONFIGDIR=/tmp -e OMP_NUM_THREADS=4 -e HERMES_IMAGE_DIGEST="$DIGEST" \
  -v "$DATA:/data:ro" -v "$CODE:/code:ro" -v "$OUT:/out" -w /code "$IMG" python -u "/code/${1:-cmapss_audit.py}" "${@:2}"
