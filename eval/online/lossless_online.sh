#!/usr/bin/env bash
# Lossless check of the online-learning servers: greedy outputs of a served configuration (e.g. a saved version of an
# online run, loaded in place) against the target alone, on the first 50 SWE turns (token-id prompts, up to 512 tokens)
# and on the first 50 prompts of the evaluation file (128 tokens) with the first 20 of a public set (512 tokens), one
# request at a time. The target alone runs once, with its top-2 log-probs. lossless_compare.py reports, per prompt,
# identical or the target's top-2 gap at the first differing token.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../serving/common.sh"

usage() {
  cat <<'USAGE'
usage: GPU=g ROW=row DRAFT=dir SELECTOR=file NAME=label OUT=dir SWE=file EVAL=file PUBLIC=file [RELOAD=dir] lossless_online.sh
  ROW      dflash2 | arbora8 | arbora9 | arbora2 (serve_online.sh)
  DRAFT    start checkpoint of the server, SELECTOR its selector.safetensors
  NAME     label of this configuration in OUT/{swe,eval}/<NAME>.jsonl
  SWE      held-out SWE set with token-id prompts (data/online/)
  EVAL     evaluation prompt file; PUBLIC: a public set (data/public/built/gsm8k.jsonl in the paper)
  RELOAD   a saved version of an online run to load into the server first (optional)
  EXTRA_ENV  "VAR=value ..." for the row's server, e.g. ARBORA_DFLASH_EXD_FUSED_MLP=1 to check the fused kernel of arbora9
USAGE
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
: "${GPU:?}" "${ROW:?}" "${DRAFT:?}" "${SELECTOR:?}" "${NAME:?}" "${OUT:?}" "${SWE:?}" "${EVAL:?}" "${PUBLIC:?}"
PY=$(python_of aurora)
C=$SERVING_DIR/clients
T=${TARGET:-Qwen/Qwen3-8B}
PORT=${PORT:-$((31000 + GPU))}; URL=http://127.0.0.1:$PORT
mkdir -p "$OUT/swe" "$OUT/eval"
head -n 50 "$EVAL" > "$OUT/eval_50.jsonl"
head -n 20 "$PUBLIC" > "$OUT/public_20.jsonl"

if [[ ! -s $OUT/swe/target.jsonl || ! -s $OUT/eval/target.jsonl ]]; then   # the target alone, once
  PF=$OUT/target.server.pid
  CUDA_VISIBLE_DEVICES=$GPU bash "$SERVING_DIR/launch_server.sh" qwen3-8b target --port "$PORT" \
    --log "$OUT/target.server.log" --pid-file "$PF" > /dev/null
  trap 'stop_server "$PF"' EXIT
  "$PY" "$HERE/lossless_client_ids.py" "$URL" "$OUT/swe/target.jsonl" --logprobs "$SWE:512:50"
  "$PY" "$C/lossless_client.py" "$URL" "$T" "$OUT/eval/target.jsonl" --logprobs "$OUT/eval_50.jsonl:128" "$OUT/public_20.jsonl:512"
  stop_server "$PF"; trap - EXIT
fi

PF=$OUT/$NAME.server.pid
GPU=$GPU ROW=$ROW DRAFT=$DRAFT SELECTOR=$SELECTOR PORT=$PORT setsid bash "$HERE/serve_online.sh" > "$OUT/$NAME.server.log" 2>&1 &
echo $! > "$PF"
trap 'stop_server "$PF"' EXIT
wait_healthy "$URL" "$(cat "$PF")" 900
if [[ -n ${RELOAD:-} ]]; then
  curl -fsS -X POST "$URL/update_weights_from_disk" -H 'Content-Type: application/json' \
    -d "{\"model_path\": \"$RELOAD\", \"update_draft_model\": true, \"load_format\": \"arbora_online\", \"flush_cache\": false, \"weight_version\": \"$NAME\"}"
  echo
fi
"$PY" "$HERE/lossless_client_ids.py" "$URL" "$OUT/swe/$NAME.jsonl" "$SWE:512:50"
"$PY" "$C/lossless_client.py" "$URL" "$T" "$OUT/eval/$NAME.jsonl" "$OUT/eval_50.jsonl:128" "$OUT/public_20.jsonl:512"
stop_server "$PF"; trap - EXIT
for s in swe eval; do
  echo "== $s"
  "$PY" "$C/lossless_compare.py" "$OUT/$s" "$NAME" | tee "$OUT/$s/$NAME.summary.txt"
done
