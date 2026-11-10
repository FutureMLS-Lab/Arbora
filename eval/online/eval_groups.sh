#!/usr/bin/env bash
# Held-out serving of the online groups for Table 24 (Appendix E.2, Learning a New Domain Online): each group's start weights
# (where its row needs its own start) and its last version, one request at a time (eval_serving.sh). The rows arbora8 and arbora9 run the fused
# expert kernel here; arbora2 stays on the unfused path. Results: <ONLINE_DIR>/<TAG>-<group>/eval/<version>.json.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

usage() {
  cat <<'USAGE'
usage: GPU=g ONLINE_DIR=dir TAG=run SETS="swe500.jsonl:512 other.jsonl:128" eval_groups.sh GROUP [GROUP ...]
  ONLINE_DIR  output root of training/online/run_online.sh (<ONLINE_DIR>/<TAG>-<group>/snap/v<k>)
  TAG         the TAG of training/online/launch_online.sh
  SYNC_ROOT   the trainers' sync root, as in run_online.sh (default /dev/shm/online-sync); <SYNC_ROOT>/<TAG>-<group>/v0 is the
              group's start checkpoint, written by its trainer
  SETS        held-out sets, FILE.jsonl:MAX_NEW_TOKENS
  GROUP       dflash2-online | dflash2-lr1e-5-online | dflash2-lr1e-4-online | arbora-scorer-online
              | arbora-expert-online | arbora-online | arbora2-online | arbora-drafter-lr3e-5-online
              | arbora-drafter-online | arbora-drafter-lr2e-4-online | arbora-drafter-lr3e-4-online
dflash2-online, arbora-scorer-online, arbora-online and arbora2-online also serve their start weights; the other DFlash2
groups start from the weights of dflash2-online, the other Arbora groups from those of arbora-online.
The last version of a group is copied from its sync directory to its snap/ once and recorded in snap/LAST.
USAGE
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
: "${GPU:?}" "${ONLINE_DIR:?}" "${TAG:?}" "${SETS:?}"
SYNC=${SYNC_ROOT:-/dev/shm/online-sync}

last_version() {   # <run name>
  local r=$1 k
  if [[ ! -s $ONLINE_DIR/$r/snap/LAST ]]; then
    k=$(ls -d "$SYNC/$r"/v* | sed 's#.*/v##' | sort -n | tail -1)
    [[ -d $ONLINE_DIR/$r/snap/v$k ]] || cp -r "$SYNC/$r/v$k" "$ONLINE_DIR/$r/snap/v$k"
    echo "$k" > "$ONLINE_DIR/$r/snap/LAST"
  fi
  cat "$ONLINE_DIR/$r/snap/LAST"
}

for g in "$@"; do
  r=$TAG-$g
  L=v$(last_version "$r")
  case $g in
    dflash2-online) R=dflash2; V="start $L" ;;
    dflash2-lr1e-5-online|dflash2-lr1e-4-online) R=dflash2; V=$L ;;
    arbora-scorer-online) R=arbora8; V="start $L" ;;
    arbora-online) R=arbora9; V="start $L" ;;
    arbora2-online) R=arbora2; V="start $L" ;;
    arbora-expert-online|arbora-drafter-online|arbora-drafter-lr3e-5-online|arbora-drafter-lr2e-4-online\
      |arbora-drafter-lr3e-4-online) R=arbora9; V=$L ;;
    *) echo "unknown group $g" >&2; exit 2 ;;
  esac
  X=""; [[ $R == arbora8 || $R == arbora9 ]] && X=ARBORA_DFLASH_EXD_FUSED_MLP=1
  D=$SYNC/$r/v0
  GPU=$GPU ROW=$R RUN=$ONLINE_DIR/$r DRAFT=$D SELECTOR=$D/selector.safetensors VERSIONS="$V" SETS="$SETS" EXTRA_ENV=$X \
    bash "$HERE/eval_serving.sh"
done
