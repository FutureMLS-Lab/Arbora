"""CPU tests of the serving summaries on synthetic runs: the reporting rules of summarize_rounds.py, the lossless check,
confidence_split.py and swe_table.py. Needs the standard library.

Run: python3 -m pytest -q tests/test_summarize_rounds.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SERVING = os.path.join(REPO, "eval", "serving")
sys.path.insert(0, SERVING)
import summarize_rounds as sr  # noqa: E402


def write_run(root, method, k, tok_s, al, outputs=None, **extra):
    d = os.path.join(root, method, f"r{k}")
    os.makedirs(d)
    json.dump(dict(tok_s=tok_s, al=al, complete=True, per_domain={}, **extra), open(os.path.join(d, "result.json"), "w"))
    with open(os.path.join(d, "outputs.jsonl"), "w") as f:
        for o in outputs or []:
            f.write(json.dumps(o) + "\n")
    return d


def summarize(root, *args):
    p = subprocess.run([sys.executable, os.path.join(SERVING, "summarize_rounds.py"), root, *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


VALUES = [(100.0, 4.0), (110.0, 5.0), (90.0, 3.0), (105.0, 7.0), (95.0, 6.0)]


def test_pick_rules():
    assert sr.pick(VALUES, "fastest") == (110.0, 5.0)
    assert sr.pick(VALUES, "top3") == ((110 + 105 + 100) / 3, (5 + 7 + 4) / 3)
    assert sr.pick(VALUES, "sampling") == ((110 + 105 + 100) / 3, (4 + 5 + 3 + 7 + 6) / 5)


def test_table_names_and_rule():
    with tempfile.TemporaryDirectory() as t:
        for k, (tok, al) in enumerate(VALUES, 1):
            write_run(t, "dflash2", k, tok, al)
            write_run(t, "arbora", k, 2 * tok, 2 * al)
            write_run(t, "arbora-no-experts", k, 3 * tok, al)
            write_run(t, "arbora-no-scorer", k, tok, al)
            write_run(t, "ddtree", k, tok, al)
        out = summarize(t, "--rule", "sampling")
        for name in ("| DFlash2 |", "| DFlash2 + DDTree |", "| Arbora w/o experts |", "| Arbora w/o path scorer |", "| Arbora |"):
            assert name in out
        row = next(x for x in out.splitlines() if x.startswith("| Arbora |"))
        assert "+100.0%" in row and "10.000" in row     # AL: mean of all five rounds, doubled
        assert out.index("| DFlash2 |") < out.index("| DFlash2 + DDTree |") < out.index("| Arbora w/o experts |")


def test_speedup_over_target():
    with tempfile.TemporaryDirectory() as t:
        write_run(t, "target", 1, 155.3, None)
        write_run(t, "dflash2", 1, 419.6, 4.5)
        write_run(t, "arbora-no-experts", 1, 513.6, 5.56)
        out = summarize(t, "--rule", "fastest", "--baseline", "target")
        assert "2.70x" in out and "3.31x" in out


def test_lossless_check():
    ref = {"id": "a", "output_ids": [1, 2, 3], "top2": [[[0.0, 1], [-5.0, 9]], [[-0.1, 2], [-0.3, 8]], [[0.0, 3], [-5.0, 9]]]}
    with tempfile.TemporaryDirectory() as t:
        rp = os.path.join(t, "ref.jsonl")
        open(rp, "w").write(json.dumps(ref) + "\n")
        runs = os.path.join(t, "runs")
        write_run(runs, "dflash2", 1, 1.0, 1.0, outputs=[{"id": "a", "output_ids": [1, 2, 3]}])
        write_run(runs, "arbora", 1, 1.0, 1.0, outputs=[{"id": "a", "output_ids": [1, 8, 3]}])
        out = summarize(runs, "--rule", "fastest", "--reference", rp)
        assert next(x for x in out.splitlines() if x.startswith("| DFlash2 |") and "of 1" in x).split("|")[2].strip() == "1 of 1"
        row = next(x for x in out.splitlines() if x.startswith("| Arbora |") and "of 1" in x)
        assert row.split("|")[2].strip() == "0 of 1" and row.split("|")[3].strip() == "0.200"


def test_confidence_split():
    with tempfile.TemporaryDirectory() as t:
        with open(os.path.join(t, "ref.jsonl"), "w") as f:
            for i, p in enumerate([0.5, 0.6, 0.7, 0.8]):
                f.write(json.dumps({"id": f"p{i}", "top2": [[[math.log(p), 1], [math.log(0.05), 2]]]}) + "\n")
        for method, steps in (("dflash2", 10), ("arbora", 5)):
            d = os.path.join(t, "runs", method, "r1", "pass1")
            os.makedirs(d)
            with open(os.path.join(d, "acceptance_trace.jsonl"), "w") as f:
                for i in range(4):
                    # the arbora row halves the steps of the two least confident prompts only
                    s = steps if i < 2 else 10
                    f.write(json.dumps({"prompt_id": f"p{i}", "domain": "math" if i == 3 else "code", "error": None,
                                        "completion_tokens": 20, "spec_verify_ct": s}) + "\n")
        cmd = [sys.executable, os.path.join(SERVING, "confidence_split.py"), os.path.join(t, "runs"), "--reference",
               os.path.join(t, "ref.jsonl"), "--groups", "2"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        assert "| 1 | 2 | 0.550 | +100.0% |" in out and "| 2 | 2 | 0.750 | +0.0% |" in out
        assert "100.0 points" in out
        out = subprocess.run(cmd + ["--drop-domain", "math"], capture_output=True, text=True, check=True).stdout
        assert "| 2 | 2 | 0.650 |" in out
        # per domain (Table 17): pooled over the domain's prompts, no reference needed
        out = subprocess.run(cmd[:3] + ["--by-domain"], capture_output=True, text=True, check=True).stdout
        assert "| code | 3 | +50.0% |" in out and "| math | 1 | +0.0% |" in out and out.index("| code |") < out.index("| math |")
        assert subprocess.run(cmd[:3], capture_output=True, text=True).returncode == 2


def test_swe_table():
    with tempfile.TemporaryDirectory() as t:
        def run(name, al, per=None):
            os.makedirs(os.path.join(t, name))
            json.dump({"al": al, "per_domain": {k: {"al": v} for k, v in (per or {}).items()}},
                      open(os.path.join(t, name, "result.json"), "w"))
            return os.path.join(t, name)
        dom = {"code": 4.5, "math": 6.0, "general": 3.0, "factual_qa": 3.0, "creative_writing": 3.0}
        args = ["--general", run("g", 4.18), run("ge", 0, dom), "--retrained", run("r", 6.11),
                run("re", 0, dict(dom, code=4.1)), "--expert", run("x", 5.66)]
        out = subprocess.run([sys.executable, os.path.join(SERVING, "swe_table.py"), *args], capture_output=True, text=True,
                             check=True).stdout
        assert "| General drafter | 4.18 | 4.50 | 3.75 |" in out
        assert "| Whole drafter retrained on SWE data | 6.11 | 4.10 | 3.75 |" in out
        assert "| + one Arbora expert for SWE requests | 5.66 | 4.50 | 3.75 |" in out
