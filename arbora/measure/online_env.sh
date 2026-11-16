# Live online learning on Qwen3-8B: variables shared by online_run.sh and online_fixed.sh (sourced, not executed).
# Environment:
#   ARBORA_ROOT   the arbora/ directory of the release checkout (required)
#   OUT           output root (required); one group goes to $OUT/online/<tag>-<group>
#   TARGET        the Qwen3-8B model directory (required)
#   STREAM        the request stream, stream.jsonl of arbora/data/online/build_stream.py (required)
#   ONLINE_EVAL   directory with the two held-out sets as token ids, swe500.jsonl (SWE-bench Verified, 500 turns) and
#                 fixed500.jsonl (required); the collectors read the results by these two file names
#   DRAFTER       DFlash2 groups: the Qwen3-8B DFlash2 drafter directory
#   EXPERTS, PATH_SCORER   Arbora groups: the experts-path-scorer directory and the path scorer file
#                 (arbora/run.sh qwen3-8b serving-files)
#   SELECTOR      online_run.sh: the drafter's own path selector as a safetensors file
#                 (arbora/path_scorer/extract_selector.py)
#   PYTHON_AURORA, ARBORA_ENVS, ARBORA_BUILD, AURORA_SRC, CUDA_DRIVER_LIB_DIR   as in arbora/online/run_live.sh and
#                 arbora/serving/serve.sh
: "${ARBORA_ROOT:?set ARBORA_ROOT to the arbora/ directory of the release checkout}"
: "${OUT:?set OUT to the output root}"
: "${TARGET:?set TARGET to the Qwen3-8B model directory}"
: "${STREAM:?set STREAM to the request stream (stream.jsonl)}"
: "${ONLINE_EVAL:?set ONLINE_EVAL to the directory with swe500.jsonl and fixed500.jsonl}"
unset PYTHONPATH
PYA=${PYTHON_AURORA:-${ARBORA_ENVS:-$ARBORA_ROOT/../envs}/aurora/bin/python}
RL=$ARBORA_ROOT/online/run_live.sh
gpu_free() { local g; for g in ${1//,/ }; do [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1024 ] || return 1; done; }
