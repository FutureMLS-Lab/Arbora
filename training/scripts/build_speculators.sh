#!/usr/bin/env bash
# Check out vllm-project/speculators at the pinned commit and apply one of the training patches.
set -euo pipefail

COMMIT=0a1b3e0a15d67d551041933529c2c41032f5b28d
URL=https://github.com/vllm-project/speculators.git

usage() {
  cat <<EOF
usage: build_speculators.sh <drafter-and-path-scorer|arbora-experts|upstream> [out dir]
       build_speculators.sh all [root]

Fetches $URL at $COMMIT into <out dir> and applies training/speculators/patches/<name>.patch
(\`upstream\` applies nothing). Default <out dir>: \${ARBORA_BUILD:-build}/training/speculators/<name>.
\`all\` builds drafter-and-path-scorer and arbora-experts under [root] (default
\${ARBORA_BUILD:-build}/training/speculators), skipping checkouts that already exist.
  drafter-and-path-scorer  DFlash2 drafter training (Qwen3.8-27B drafter) and path-scorer training
  arbora-experts           Arbora experts of Qwen3.8-27B, GLM-5.3-Flash and MiniMax-M3.1-Flash
  upstream                 the unpatched checkout (for reference; the launchers do not need it)
training/scripts/train_speculators.sh and training/path_scorer/train_qwen3.8-27b.sh take the checkout from
SPECULATORS (default: the location above), put <out dir>/src first on the trainer's PYTHONPATH and run
<out dir>/scripts/{launch_vllm,prepare_data,train}.py.
EOF
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
[ $# -ge 1 ] || { usage >&2; exit 2; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
NAME=$1
if [ "$NAME" = all ]; then
  BASE=$(realpath -m "${2:-${ARBORA_BUILD:-$ROOT/build}/training/speculators}")
  for n in drafter-and-path-scorer arbora-experts; do
    if [ -e "$BASE/$n" ]; then echo "exists: $BASE/$n"; else bash "$HERE/build_speculators.sh" "$n" "$BASE/$n"; fi
  done
  exit 0
fi
case $NAME in
  drafter-and-path-scorer|arbora-experts) PATCH=$ROOT/training/speculators/patches/$NAME.patch ;;
  upstream) PATCH= ;;
  *) usage >&2; exit 2 ;;
esac
OUT=$(realpath -m "${2:-${ARBORA_BUILD:-$ROOT/build}/training/speculators/$NAME}")
[ -e "$OUT" ] && { echo "$OUT exists; remove it to rebuild" >&2; exit 3; }

mkdir -p "$OUT"
git -C "$OUT" init -q
git -C "$OUT" remote add origin "$URL"
# the commit is fetched by SHA (it may not be on a branch)
git -C "$OUT" fetch -q --depth 1 origin "$COMMIT"
git -C "$OUT" checkout -q FETCH_HEAD
[ -z "$PATCH" ] || patch -s -p1 -d "$OUT" < "$PATCH"
echo "speculators $COMMIT${PATCH:+ + $(basename "$PATCH")} in $OUT"
