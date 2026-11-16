#!/usr/bin/env bash
# One group of the online-learning table on Qwen3-8B (live): the stream of LIMIT SWE-smith requests, one request at a
# time, with the trainer on 2 GPUs and the server on 1; then the start weights and the last version are served on the
# two held-out sets (SWE-bench Verified 500 turns, 512 tokens; fixed-500, 128 tokens), one request at a time.
# Groups:
#   dflash2-lr<lr>           the whole DFlash2 drafter (learning rate <lr>: 1e-5 or 1e-4) and its path selector (1e-4)
#                            learn
#   dflash2                  the same with drafter learning rate 3e-5
#   arbora-expert            one new Arbora expert learns (1e-3); the drafter and the 8 Arbora experts stay frozen
#   arbora-expert-scorer     the new Arbora expert (1e-3) and the path scorer (1e-4) learn
#   arbora-scorer            only the path scorer learns (1e-4), no new Arbora expert
#   arbora-two-drafts        as arbora-expert-scorer, served with two drafts: the drafter alone and the drafter with
#                            the new Arbora expert
#   arbora-drafter-lr<lr>    as arbora-expert-scorer, and the drafter learns too at learning rate <lr>
# The paper's groups: dflash2-lr1e-5, dflash2, dflash2-lr1e-4, arbora-scorer, arbora-expert, arbora-expert-scorer.
# Every group: 4 sequences per GPU and step, each request used at most 3 times, a new version every SYNC_SEC seconds
# that the server loads in place.
# Reporting rule (collect_online.py, merge_online.py): AL = output tokens / verify steps on each held-out set, for the
# start weights and for the last version; on the stream, per window of 4,000 requests.
#   GROUP=<group> GPU=<serve> TRAIN_GPUS=a,b [LIMIT=20000] [SYNC_SEC=120] [TAG=live] bash online_run.sh
# Environment: online_env.sh, and SYNC_ROOT (directory for the versions the server loads; default
# /dev/shm/arbora-online). Output: $OUT/online/<TAG>-<GROUP> (run_live.sh's files, snap/<last version>, eval/).
source "$(dirname "${BASH_SOURCE[0]}")/online_env.sh"
: "${GROUP:?set GROUP}" "${GPU:?set GPU to the GPU of the server}" "${TRAIN_GPUS:?set TRAIN_GPUS to the two GPUs of the trainer}"
: "${SELECTOR:?set SELECTOR to the path selector file of the drafter (safetensors)}"
LIMIT=${LIMIT:-20000}; TAG=${TAG:-live}; D=$OUT/online/$TAG-$GROUP; SYNC=${SYNC_ROOT:-/dev/shm/arbora-online}/$TAG-$GROUP
[ -e "$D" ] && { echo "$D exists" >&2; exit 2; }
gpu_free $GPU,$TRAIN_GPUS || { echo "GPUs $GPU,$TRAIN_GPUS are in use" >&2; exit 3; }
mkdir -p "$OUT/online"
case $GROUP in
  dflash2*) : "${DRAFTER:?set DRAFTER to the Qwen3-8B DFlash2 drafter directory}"; export DRAFTER ;;
  arbora*)  : "${EXPERTS:?set EXPERTS to the experts-path-scorer directory}" "${PATH_SCORER:?set PATH_SCORER to the path scorer file}"
            export EXPERTS PATH_SCORER ;;
esac
COMMON="--seqs 4 --max-uses 3 --save-every 5 --score 0"
case $GROUP in
  dflash2) MODE=dflash2; ROW=dflash2; TA="$COMMON --lr-draft 3e-5 --lr-sel 1e-4" ;;
  dflash2-lr1e-5|dflash2-lr1e-4) MODE=dflash2; ROW=dflash2; TA="$COMMON --lr-draft ${GROUP#dflash2-lr} --lr-sel 1e-4" ;;
  arbora-expert) MODE=arbora; ROW=arbora; TA="$COMMON --train-scorer 0 --lr-draft 1e-3" ;;
  arbora-expert-scorer) MODE=arbora; ROW=arbora; TA="$COMMON --lr-draft 1e-3 --lr-sel 1e-4" ;;
  arbora-scorer) MODE=arbora; ROW=arbora; TA="$COMMON --new-experts 0 --lr-sel 1e-4" ;;
  arbora-two-drafts) MODE=arbora; ROW=arbora; export EXPERT_IDS=0,8 FIRST_DRAFT_SHARED=1; TA="$COMMON --lr-draft 1e-3 --lr-sel 1e-4" ;;
  arbora-drafter-lr*) MODE=arbora; ROW=arbora; TA="$COMMON --lr-draft 1e-3 --lr-sel 1e-4 --train-drafter 1 --lr-drafter ${GROUP#arbora-drafter-lr}" ;;
  *) echo "unknown group $GROUP" >&2; exit 2 ;;
esac
GPU=$GPU TRAIN_GPUS=$TRAIN_GPUS MODE=$MODE OUT=$D STREAM=$STREAM TARGET=$TARGET SELECTOR=$SELECTOR LIMIT=$LIMIT \
  SYNC_SEC=${SYNC_SEC:-120} SYNC_DIR=$SYNC TRAIN_ARGS="$TA" bash "$RL" > "$D.log" 2>&1
rc=$?
[ $rc = 0 ] || { echo "the stream did not finish (rc=$rc)" >&2; exit $rc; }
until [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1024 ]; do sleep 10; done
# held-out sets: the start weights, then the last version loaded in place
LASTV=$(ls "$SYNC" | grep -E '^v[0-9]+$' | sort -V | tail -1); mkdir -p "$D/snap" "$D/eval"
[ -e "$D/snap/$LASTV" ] || cp -r "$SYNC/$LASTV" "$D/snap/$LASTV"
PORT=$((31000 + GPU)); URL=http://localhost:$PORT
ONLINE=1 GPUS=$GPU PORT=$PORT TARGET_MODEL=$TARGET DRAFT=$SYNC/v0 setsid bash "$ARBORA_ROOT/serving/serve.sh" qwen3-8b $ROW > "$D/eval/server.log" 2>&1 &
sp=$!
for _ in $(seq 1 600); do curl -fsS $URL/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || { echo "the evaluation server did not start" >&2; exit 6; }; sleep 2; done
"$PYA" "$ARBORA_ROOT/online/online_eval.py" --port $PORT --out "$D/eval/start" "$ONLINE_EVAL/swe500.jsonl:512" "$ONLINE_EVAL/fixed500.jsonl:128" > "$D/eval/start.log" 2>&1
curl -fsS -X POST $URL/update_weights_from_disk -H 'Content-Type: application/json' \
  -d "{\"model_path\": \"$D/snap/$LASTV\", \"load_format\": \"arbora_online\", \"flush_cache\": false, \"weight_version\": \"$LASTV\"}" > "$D/eval/reload.json" 2>&1
"$PYA" "$ARBORA_ROOT/online/online_eval.py" --port $PORT --out "$D/eval/$LASTV" "$ONLINE_EVAL/swe500.jsonl:512" "$ONLINE_EVAL/fixed500.jsonl:128" > "$D/eval/$LASTV.log" 2>&1
kill -TERM -- -$sp 2>/dev/null
echo "online $TAG-$GROUP done (last version $LASTV)"
