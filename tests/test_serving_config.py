"""CPU tests of the serving configuration (eval/serving/methods.sh through launch_server.sh --print): every documented
(model, method) pair resolves, and each pair gets the stack, flags and switches of the paper's rows. Needs bash only.

Run: python3 -m pytest -q tests/test_serving_config.py
"""
import os
import shlex
import subprocess

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LAUNCH = os.path.join(REPO, "eval", "serving", "launch_server.sh")
ALL = ["dflash2", "ddtree", "arbora-no-experts", "arbora-no-scorer", "arbora"]
RELEASED = ["target", "dflash2", "ddtree", "arbora-no-experts"]


def launch(model, method, *args, env=None):
    e = dict(os.environ, ARBORA_MODELS="M", ARBORA_BUILD="B", ARBORA_ENVS="E")
    e.update(env or {})
    return subprocess.run(["bash", LAUNCH, model, method, *args, "--print"], capture_output=True, text=True, env=e)


def config(model, method, *args, env=None):
    p = launch(model, method, *args, env=env)
    assert p.returncode == 0, p.stderr
    tok = shlex.split(p.stdout)
    i = tok.index("-m")
    envs = dict(x.split("=", 1) for x in tok[1:i - 1])
    flags = tok[i + 2:]
    stack = envs["PYTHONPATH"].split("/")[-1]
    return stack, envs, flags, tok[i - 1]


def flag(flags, name):
    return flags[flags.index(name) + 1]


@pytest.mark.parametrize("model", ["qwen3-8b", "qwen3.8-27b", "glm-5.3-flash", "minimax-m3.1-flash"])
@pytest.mark.parametrize("method", ["target"] + ALL)
def test_main_targets_resolve(model, method):
    stack, _, flags, _ = config(model, method)
    assert ("--speculative-algorithm" in flags) == (method != "target")
    if method != "target":
        assert flag(flags, "--speculative-num-draft-tokens") == "16"
    if model != "qwen3-8b":
        assert "qwen3-8b" not in stack


@pytest.mark.parametrize("model", ["qwen3.6-35b-a3b", "muse-glimmer-30b", "gemma-4-31b-it", "qwen3.8-27b-released",
                                   "qwen3-8b-released"])
@pytest.mark.parametrize("method", RELEASED)
def test_released_targets_resolve(model, method):
    config(model, method)


def test_unknown_names_are_refused():
    assert launch("qwen3-8b", "no-such-method").returncode != 0
    assert launch("no-such-model", "dflash2").returncode != 0
    assert launch("qwen3-8b", "ngram").returncode != 0
    assert launch("qwen3-8b-upstream", "arbora").returncode != 0


def test_stacks():
    want = {("qwen3-8b", "arbora"): "qwen3-8b", ("qwen3.8-27b", "target"): "d2-chain", ("qwen3.8-27b", "dflash2"): "d2-chain",
            ("qwen3.8-27b", "ddtree"): "d2-tree", ("qwen3.8-27b", "arbora-no-experts"): "d2-tree",
            ("qwen3.8-27b", "arbora-no-scorer"): "d2-arbora-experts", ("qwen3.8-27b", "arbora"): "d2-arbora-experts",
            ("glm-5.3-flash", "arbora"): "glm", ("minimax-m3.1-flash", "arbora"): "minimax",
            ("muse-glimmer-30b", "ddtree"): "d2-tree-swa", ("gemma-4-31b-it", "dflash2"): "d2-gemma",
            ("gemma-4-31b-it", "arbora-no-experts"): "d2-gemma-tree", ("qwen3-8b-upstream", "ngram"): "ngram",
            ("qwen3.8-27b-upstream", "dflash2"): "ngram"}
    for (model, method), stack in want.items():
        assert config(model, method)[0] == stack, (model, method)
    assert config("qwen3.8-27b", "arbora", "--tokens-per-step", "64")[0] == "d2-arbora-experts-nsweep"


@pytest.mark.parametrize("model,stacks", [
    ("qwen3-8b", {"dflash2": "qwen3-8b-samp", "arbora": "qwen3-8b-samp"}),
    ("qwen3.8-27b", {"dflash2": "d2-chain-samp", "ddtree": "d2-tree-samp", "arbora": "d2-arbora-experts-samp"}),
    ("glm-5.3-flash", {"dflash2": "glm-samp", "arbora": "glm-samp"}),
    ("minimax-m3.1-flash", {"dflash2": "minimax-samp", "arbora": "minimax-samp"}),
])
def test_sampling(model, stacks):
    for method, stack in stacks.items():
        s, envs, _, _ = config(model, method, "--temperature", "1.0", "--seed", "7")
        assert s == stack and envs["ARBORA_SAMPLE_TEMP"] == "1.0" and envs["ARBORA_SAMPLE_SEED"] == "7"
        assert "ARBORA_SAMPLE_TEMP" not in config(model, method)[1]


def test_sampling_refused_where_no_stack_exists():
    assert launch("qwen3.6-35b-a3b", "dflash2", "--temperature", "1.0").returncode != 0
    assert launch("qwen3-8b", "target", "--temperature", "1.0").returncode != 0
    assert launch("qwen3.8-27b", "arbora", "--temperature", "1.0", "--tokens-per-step", "64").returncode != 0


def test_glm_rows():
    common = {"ARBORA_D2_DSA_TREE_FUSED": "1", "ARBORA_D2_KDA_TREE_FUSED": "0", "ARBORA_D2_MLA_MOVE_FUSED": "1",
              "ARBORA_D2_KDA_TREE_DFS": "1", "ARBORA_D2_KDA_TREE_CONV": "1"}
    host = {"ARBORA_D2_GLM_HOST": "1", "ARBORA_D2_GLM_GRAPH": "1", "ARBORA_D2_GLM_POST": "1"}
    experts = {"ARBORA_D2_DRAFTERS": "8", "ARBORA_D2_NO_DRAFTER0": "1", "ARBORA_D2_DRAFTER_EXPERTS": "0,1,2,3,4,5,6,7",
               "ARBORA_D2M_EXPERTS": "marlin", "ARBORA_D2M_STREAM": "1"}
    rows = {"dflash2": {"ARBORA_D2_KDA_CHAIN_AS_TREE": "1"},
            "ddtree": {**host, "ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "ddtree", "ARBORA_D2M_BUILD": "sort"},
            "arbora-no-experts": {**host, "ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "selector",
                                  "ARBORA_D2M_BUILD": "sort", "ARBORA_D2M_TAIL": "fused"},
            "arbora-no-scorer": {**host, **experts, "ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "ddtree",
                                 "ARBORA_D2M_BUILD": "sort"},
            "arbora": {**host, **experts, "ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "selector",
                       "ARBORA_D2M_BUILD": "sort", "ARBORA_D2M_TAIL": "fused"}}
    drafts = {"dflash2": "incoai/GLM-5.3-Flash-DFlash2", "ddtree": "incoai/GLM-5.3-Flash-DFlash2",
              "arbora-no-experts": "M/glm-5.3-flash-drafter-path-scorer",
              "arbora-no-scorer": "M/glm-5.3-flash-experts-path-scorer", "arbora": "M/glm-5.3-flash-experts-path-scorer"}
    for method, switches in rows.items():
        _, envs, flags, _ = config("glm-5.3-flash", method)
        got = {k: v for k, v in envs.items() if k.startswith("ARBORA_")}
        assert got == {**common, **switches}, method
        assert flag(flags, "--tp-size") == "8" and flag(flags, "--context-length") == "16384"
        assert flag(flags, "--speculative-draft-attention-backend") == "fa3"
        assert flag(flags, "--speculative-draft-model-path") == drafts[method]
        assert flag(flags, "--mem-fraction-static") == "0.85" and flag(flags, "--cuda-graph-max-bs-decode") == "16"
        assert flag(flags, "--max-running-requests") == "16"
        assert "--dtype" not in flags and "--disable-radix-cache" not in flags


def test_minimax_rows():
    dd = {"ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "ddtree", "ARBORA_D2M_BUILD": "sort", "ARBORA_D2_GLM_HOST": "1"}
    sel = {"ARBORA_D2_TREE": "1", "ARBORA_D2_TREE_SCORE": "selector", "ARBORA_D2M_BUILD": "sort", "ARBORA_D2M_TAIL": "fused",
           "ARBORA_D2_GLM_HOST": "1"}
    experts = {"ARBORA_D2_DRAFTERS": "8", "ARBORA_D2_NO_DRAFTER0": "1", "ARBORA_D2_DRAFTER_EXPERTS": "0,1,2,3,4,5,6,7",
               "ARBORA_D2M_EXPERTS": "marlin", "ARBORA_D2M_STREAM": "1"}
    # the released drafter for the first two rows; the trained path scorer in the released drafter and in the experts
    released, scorer = "incoai/MiniMax-M3.1-Flash-DFlash2", "M/minimax-m3.1-flash-drafter-path-scorer"
    experts_scorer = "M/minimax-m3.1-flash-experts-path-scorer"
    rows = {"dflash2": ({}, released), "ddtree": (dd, released), "arbora-no-experts": (sel, scorer),
            "arbora-no-scorer": ({**dd, **experts}, experts_scorer), "arbora": ({**sel, **experts}, experts_scorer)}
    for method, (switches, draft) in rows.items():
        _, envs, flags, _ = config("minimax-m3.1-flash", method)
        assert {k: v for k, v in envs.items() if k.startswith("ARBORA_")} == switches, method
        assert flag(flags, "--model-path") == "MiniMaxAI/MiniMax-M3.1-Flash" and flag(flags, "--tp-size") == "8"
        assert "--trust-remote-code" in flags and "--disable-radix-cache" in flags
        assert flag(flags, "--cuda-graph-backend-prefill") == "breakable" and flag(flags, "--context-length") == "16384"
        assert flag(flags, "--speculative-draft-model-quantization") == "unquant"
        assert flag(flags, "--speculative-draft-model-path") == draft
        assert flag(flags, "--mem-fraction-static") == "0.85" and flag(flags, "--max-running-requests") == "16"


@pytest.mark.parametrize("model,released,scorer,mem,tp", [
    ("qwen3.6-35b-a3b", "incoai/Qwen3.6-35B-A3B-DFlash2", "M/qwen3.6-35b-a3b-drafter-path-scorer", "0.85", "2"),
    ("muse-glimmer-30b", "z-lab/Muse-Glimmer-30B-DFlash2", "M/muse-glimmer-30b-drafter-path-scorer", "0.70", "2"),
    ("gemma-4-31b-it", "M/gemma-4-31b-it-drafter", "M/gemma-4-31b-it-drafter-path-scorer", "0.80", "2"),
    ("qwen3.8-27b-released", "z-lab/Qwen3.8-27B-DFlash2", None, "0.85", "2"),
    ("qwen3-8b-released", "M/qwen3-8b-released-drafter", None, "0.85", "1"),
])
def test_more_targets_and_released_drafters(model, released, scorer, mem, tp):
    """Table 19: Arbora w/o experts serves the trained path scorer on the three more targets; Table 20: the released
    Qwen3.8-27B and Qwen3-8B drafters keep their released path selector on every row. No warm-up prompts, no flush, no
    --skip-server-warmup or --random-seed; Muse-Glimmer-30B at --mem-fraction-static 0.70 with the prefix cache on."""
    for method in RELEASED:
        _, envs, flags, _ = config(model, method)
        assert flag(flags, "--tp-size") == tp and flag(flags, "--mem-fraction-static") == mem
        assert flag(flags, "--max-running-requests") == "16" and flag(flags, "--cuda-graph-max-bs") == "16"
        assert ("--disable-radix-cache" in flags) == (model != "muse-glimmer-30b")
        assert "--skip-server-warmup" not in flags and "--random-seed" not in flags
        if method == "target":
            assert "--speculative-draft-model-path" not in flags
            continue
        want = scorer if (method == "arbora-no-experts" and scorer) else released
        assert flag(flags, "--speculative-draft-model-path") == want, method
        assert flag(flags, "--speculative-num-draft-tokens") == "16"
    # RELEASED_DRAFTER pins the released drafter without touching the path-scorer export; DRAFT replaces every draft
    _, _, flags, _ = config(model, "dflash2", env={"RELEASED_DRAFTER": "local/drafter"})
    assert flag(flags, "--speculative-draft-model-path") == "local/drafter"
    _, _, flags, _ = config(model, "arbora-no-experts", env={"RELEASED_DRAFTER": "local/drafter"})
    assert flag(flags, "--speculative-draft-model-path") == (scorer or "local/drafter")
    _, _, flags, _ = config(model, "arbora-no-experts", env={"DRAFT": "other/drafter"})
    assert flag(flags, "--speculative-draft-model-path") == "other/drafter"


def test_ngram():
    for model, tp, mem, running, path in (("qwen3-8b-upstream", "1", "0.80", "8", "E/sglang-glm/bin/python"),
                                          ("qwen3.8-27b-upstream", "2", "0.85", "16", "E/sglang-glm/bin/python")):
        stack, envs, flags, py = config(model, "ngram")
        assert stack == "ngram" and py == path and not [k for k in envs if k.startswith("ARBORA_")]
        assert flag(flags, "--speculative-algorithm") == "NGRAM" and flag(flags, "--speculative-num-draft-tokens") == "16"
        assert flag(flags, "--speculative-ngram-max-bfs-breadth") == "10" and "--speculative-draft-model-path" not in flags
        assert flag(flags, "--tp-size") == tp and flag(flags, "--mem-fraction-static") == mem
        assert flag(flags, "--cuda-graph-max-bs-decode") == running and flag(flags, "--random-seed") == "42"


def test_plain_chain():
    _, envs, flags, _ = config("qwen3-8b", "dflash2", "--plain-chain")
    assert "ARBORA_DFLASH_TREE_N" not in envs and "ARBORA_DFLASH_SELECTOR" not in envs
    assert "--speculative-draft-model-path" in flags
    assert launch("qwen3.8-27b", "dflash2", "--plain-chain").returncode != 0
    assert launch("qwen3-8b", "arbora", "--plain-chain").returncode != 0


def test_expert_subsets():
    _, envs, _, _ = config("qwen3-8b", "arbora", "--experts", "3,7")
    assert envs["ARBORA_DFLASH_TREE_PATHS"] == "2" and envs["ARBORA_DFLASH_TREE_EXPERTS"] == "3,7"
    assert "ARBORA_DFLASH_PATHS_L0" not in envs
    _, envs, _, _ = config("qwen3.8-27b", "arbora", "--experts", "3,6,7,0")
    assert envs["ARBORA_D2_DRAFTERS"] == "4" and envs["ARBORA_D2_DRAFTER_EXPERTS"] == "3,6,7,0"
