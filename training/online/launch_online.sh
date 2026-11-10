#!/usr/bin/env bash
# The groups of the online-learning run on one 8-GPU node, each with the same stream (the first LIMIT requests, one at a
# time). Each online group serves on one GPU and trains on two, each fixed group serves on one GPU. Learning rates: the new
# Arbora expert 1e-3 and the path scorer 1e-4 (the simulation, README.md); DFlash2's drafter 3e-5, the best of the live runs
# at 1e-5, 3e-5 and 1e-4, and its path selector 1e-4.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: TAG=<run> LIMIT=20000 ONLINE_DIR=<dir> STREAM=<stream.jsonl> TARGET=<dir> DRAFTER=<dir> EXPERTS=<dir> PATH_SCORER=<safetensors>
       SELECTOR=<safetensors> [GROUPS_TO_RUN="..."] launch_online.sh

Groups (table rows of the paper; a group needs its GPUs free, so run them in several rounds):
  dflash2-frozen                 DFlash2, fixed                                 serves on 7
  dflash2-online                 DFlash2 online: whole drafter (LR 3e-5) and    serves on 4, trains on 5,6
                                 path selector
  dflash2-lr1e-5-online          the same at drafter LR 1e-5                    serves on 4, trains on 5,6
  dflash2-lr1e-4-online          the same at drafter LR 1e-4                    serves on 4, trains on 5,6
  arbora-frozen                  Arbora, fixed (8 Arbora experts)               serves on 3
  arbora-scorer-online           Arbora online: path scorer                     serves on 4, trains on 5,6
  arbora-expert-online           Arbora online: new Arbora expert               serves on 7, trains on 2,3
  arbora-online                  Arbora online: both                            serves on 0, trains on 1,2
  arbora2-online                 both, served by drafter + new Arbora expert    serves on A2_SERVE (4), trains on A2_TRAIN (5,6)
  arbora-drafter-lr3e-5-online   both + drafter at LR 3e-5                      serves on 7, trains on 2,3
  arbora-drafter-online          both + drafter at LR 1e-4                      serves on 0, trains on 1,2
  arbora-drafter-lr2e-4-online   both + drafter at LR 2e-4                      serves on 4, trains on 5,6
  arbora-drafter-lr3e-4-online   both + drafter at LR 3e-4                      serves on 7, trains on 2,3
GROUPS_TO_RUN defaults to "arbora-online arbora-frozen dflash2-online dflash2-frozen". The environment of run_online.sh is
passed through. Each group logs to <ONLINE_DIR>/<TAG>-<group>/logs/.
USAGE
}
[ "${1:-}" = -h ] || [ "${1:-}" = --help ] && { usage; exit 0; }
: "${TAG:?set TAG}" "${LIMIT:?set LIMIT}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GROUPS_TO_RUN=${GROUPS_TO_RUN:-"arbora-online arbora-frozen dflash2-online dflash2-frozen"}
ARB_ARGS=${ARB_ARGS:-"--lr-draft 1e-3 --lr-sel 1e-4 --seqs 4 --max-uses 3 --save-every 5"}
D2_ARGS=${D2_ARGS:-"--lr-draft 3e-5 --lr-sel 1e-4 --seqs 4 --max-uses 3 --save-every 5"}
go() { setsid nohup env "$@" LIMIT="$LIMIT" bash "$HERE/run_online.sh" > /dev/null 2>&1 < /dev/null & }
for g in $GROUPS_TO_RUN; do
  case $g in
    arbora-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=0 TRAIN_GPUS=1,2 TRAIN_ARGS="$ARB_ARGS" ;;
    arbora-frozen) go GROUP="$TAG-$g" MODE=arbora ONLINE=0 SERVE_GPU=3 ;;
    arbora2-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 ONLINE_ROW=arbora2 SERVE_GPU="${A2_SERVE:-4}" \
                       TRAIN_GPUS="${A2_TRAIN:-5,6}" TRAIN_ARGS="$ARB_ARGS" ;;
    arbora-drafter-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=0 TRAIN_GPUS=1,2 \
                              TRAIN_ARGS="$ARB_ARGS --train-drafter 1 --lr-drafter 1e-4" ;;
    arbora-scorer-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 ONLINE_ROW=arbora8 SERVE_GPU=4 TRAIN_GPUS=5,6 \
                             TRAIN_ARGS="$ARB_ARGS --new-experts 0" ;;
    arbora-expert-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=7 TRAIN_GPUS=2,3 \
                             TRAIN_ARGS="$ARB_ARGS --train-scorer 0" ;;
    arbora-drafter-lr2e-4-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=4 TRAIN_GPUS=5,6 \
                                     TRAIN_ARGS="$ARB_ARGS --train-drafter 1 --lr-drafter 2e-4" ;;
    arbora-drafter-lr3e-4-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=7 TRAIN_GPUS=2,3 \
                                     TRAIN_ARGS="$ARB_ARGS --train-drafter 1 --lr-drafter 3e-4" ;;
    arbora-drafter-lr3e-5-online) go GROUP="$TAG-$g" MODE=arbora ONLINE=1 SERVE_GPU=7 TRAIN_GPUS=2,3 \
                                     TRAIN_ARGS="$ARB_ARGS --train-drafter 1 --lr-drafter 3e-5" ;;
    dflash2-online) go GROUP="$TAG-$g" MODE=dflash2 ONLINE=1 SERVE_GPU=4 TRAIN_GPUS=5,6 TRAIN_ARGS="$D2_ARGS" ;;
    # the last --lr-draft wins
    dflash2-lr1e-5-online) go GROUP="$TAG-$g" MODE=dflash2 ONLINE=1 SERVE_GPU=4 TRAIN_GPUS=5,6 \
                              TRAIN_ARGS="$D2_ARGS --lr-draft 1e-5" ;;
    dflash2-lr1e-4-online) go GROUP="$TAG-$g" MODE=dflash2 ONLINE=1 SERVE_GPU=4 TRAIN_GPUS=5,6 \
                              TRAIN_ARGS="$D2_ARGS --lr-draft 1e-4" ;;
    dflash2-frozen) go GROUP="$TAG-$g" MODE=dflash2 ONLINE=0 SERVE_GPU=7 ;;
    *) echo "unknown group $g" >&2; exit 2 ;;
  esac
done
echo "started $TAG: $GROUPS_TO_RUN"
