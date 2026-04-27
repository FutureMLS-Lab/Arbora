#!/bin/bash
# Phase 0.5 follow-up: pick the final epoch from each retrained domain and symlink it
# into init_drafts/<domain>/. Verifies architecture matches Aurora's 20/4 heads.
#
# Run on login node after train_init_drafts.sh has finished for chat / mixed / math.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/Aurora-demo1"
TRAIN_ROOT="$EXP_DIR/init_drafts_train"
LINK_ROOT="$EXP_DIR/init_drafts"

mkdir -p "$LINK_ROOT"

for d in chat mixed math; do
    SRC_DIR="$TRAIN_ROOT/$d"
    if [[ ! -d "$SRC_DIR" ]]; then
        echo "FATAL: $SRC_DIR missing — run train_init_drafts.sh $d first" >&2
        exit 1
    fi
    LAST=$(ls -d "$SRC_DIR"/epoch_*_step_* 2>/dev/null | sort -V | tail -1)
    if [[ -z "$LAST" ]]; then
        echo "FATAL: no epoch_*_step_* dir in $SRC_DIR" >&2
        exit 1
    fi
    if [[ ! -f "$LAST/config.json" ]]; then
        echo "FATAL: $LAST/config.json missing — training not finished?" >&2
        exit 1
    fi
    ln -sfn "$LAST" "$LINK_ROOT/$d"
    echo "Linked $LINK_ROOT/$d -> $LAST"
done

echo
echo "Architecture sanity check (must match Aurora 20/4 heads):"
LINK_ROOT="$LINK_ROOT" python - <<'PY'
import json, os, pathlib, sys
root = pathlib.Path(os.environ["LINK_ROOT"])
fail = False
for d in ("chat", "mixed", "math"):
    cfg = json.load(open(root / d / "config.json"))
    h, kv = cfg.get("num_attention_heads"), cfg.get("num_key_value_heads")
    print(f"  {d}: num_attention_heads={h}, num_key_value_heads={kv}")
    if (h, kv) != (20, 4):
        print(f"    FATAL: arch mismatch (want 20/4, got {h}/{kv})", file=sys.stderr)
        fail = True
    for f in ("t2d.pt", "d2t.pt"):
        p = root / d / f
        if not p.exists():
            print(f"    NOTE: {p.name} not found in {p.parent} (may be embedded; Phase 2 smoke will verify)")
sys.exit(1 if fail else 0)
PY
echo "OK arch matches Aurora draft_config.json."

echo
echo "init_drafts/ ready:"
ls -l "$LINK_ROOT"
echo
echo "Next: sbatch experiments/Aurora-demo1/static_refs_bench.sh"
