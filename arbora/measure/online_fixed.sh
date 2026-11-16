#!/usr/bin/env bash
# The stream served by weights that do not learn (rows "fixed" of the stream table): one server, the LIMIT SWE-smith
# requests one at a time; then the two held-out sets (SWE-bench Verified 500 turns, 512 tokens; fixed-500, 128 tokens).
# Groups: dflash2-fixed (the DFlash2 drafter), arbora-fixed (Arbora with its 8 Arbora experts).
# Reporting rule (collect_online.py, merge_online.py): AL = output tokens / verify steps on each held-out set; on the
# stream, per window of 4,000 requests.
#   GROUP=dflash2-fixed|arbora-fixed GPU=<n> [LIMIT=20000] bash online_fixed.sh
# Environment: online_env.sh. Output: $OUT/online/live-<GROUP> (served.jsonl, logs/, eval/start.json).
source "$(dirname "${BASH_SOURCE[0]}")/online_env.sh"
: "${GROUP:?set GROUP}" "${GPU:?set GPU to the GPU of the server}"; LIMIT=${LIMIT:-20000}; D=$OUT/online/live-$GROUP
[ -e "$D" ] && { echo "$D exists" >&2; exit 2; }
gpu_free $GPU || { echo "GPU $GPU is in use" >&2; exit 3; }
case $GROUP in
  dflash2-fixed) ROW=dflash2; DR=${DRAFTER:?set DRAFTER to the Qwen3-8B DFlash2 drafter directory} ;;
  arbora-fixed) ROW=arbora; DR=${EXPERTS:?set EXPERTS to the experts-path-scorer directory} ;;
  *) echo "unknown group $GROUP" >&2; exit 2 ;;
esac
mkdir -p "$D/logs" "$D/eval"; PORT=$((31000 + GPU)); URL=http://localhost:$PORT
GPUS=$GPU PORT=$PORT TARGET_MODEL=$TARGET DRAFT=$DR setsid bash "$ARBORA_ROOT/serving/serve.sh" qwen3-8b $ROW > "$D/logs/server.log" 2>&1 &
sp=$!
for _ in $(seq 1 600); do curl -fsS $URL/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || { echo "the server did not start" >&2; exit 6; }; sleep 2; done
"$PYA" "$ARBORA_ROOT/online/stream_driver.py" --stream "$STREAM" --served "$D/served.jsonl" --port $PORT --limit $LIMIT > "$D/logs/driver.log" 2>&1
rc=$?
"$PYA" "$ARBORA_ROOT/online/online_eval.py" --port $PORT --out "$D/eval/start" "$ONLINE_EVAL/swe500.jsonl:512" "$ONLINE_EVAL/fixed500.jsonl:128" > "$D/eval/start.log" 2>&1
kill -TERM -- -$sp 2>/dev/null
exit $rc
