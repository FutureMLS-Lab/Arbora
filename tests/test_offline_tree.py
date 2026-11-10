"""CPU unit tests of the offline tree evaluation (eval/offline): best-first selection and AL accounting.

Run: python3 tests/test_offline_tree.py   (or pytest tests/test_offline_tree.py); needs numpy only.
"""
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

OFFLINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "offline")
sys.path.insert(0, OFFLINE)
import bestfirst_tree as bt  # noqa: E402
import merge_rules as mr  # noqa: E402
import selector_headroom as sh  # noqa: E402
import tree_offline as to  # noqa: E402


def sorted_topk(rng, K, V=50):
    """one source's [16, K] top-K ids (distinct per row) and log-probs sorted descending"""
    tk = np.stack([rng.choice(V, size=K, replace=False) for _ in range(16)]).astype(np.int32)
    tkl = -np.sort(rng.exponential(1.0, size=(16, K)), axis=1)      # descending per row, all < 0
    return tk, tkl.astype(np.float32)


def brute_force_prefixes(tk, tkl):
    """every prefix (depth 1..15) of one source with its score sum_j log q_j(y_j)"""
    out = []
    K = tk.shape[1]
    for d in range(1, 16):
        for ranks in itertools.product(range(K), repeat=d):
            s = sum(float(tkl[j + 1, r]) for j, r in enumerate(ranks))
            out.append((s, tuple(int(tk[j + 1, r]) for j, r in enumerate(ranks))))
    return out


def test_source_list_returns_highest_scoring_prefixes():
    rng = np.random.default_rng(0)
    tk, tkl = sorted_topk(rng, K=2)
    allp = brute_force_prefixes(tk, tkl)
    for n in (1, 5, 15, 31, 63):
        got = bt.source_list(tk, tkl, n)
        assert len(got) == n
        scores = [s for s, _ in got]
        assert all(a >= b - 1e-6 for a, b in zip(scores, scores[1:])), "not in decreasing score"
        best = sorted((s for s, _ in allp), reverse=True)[:n]
        assert np.allclose(sorted(scores, reverse=True), best, atol=1e-5)
        kept = {p for _, p in got}
        assert all(len(p) == 1 or p[:-1] in kept for p in kept), "not prefix-closed"


def test_build_single_source_rules_keep_top_n_minus_1():
    rng = np.random.default_rng(1)
    tk, tkl = sorted_topk(rng, K=2)
    allp = sorted(brute_force_prefixes(tk, tkl), key=lambda x: (-x[0], len(x[1])))
    for N in (2, 8, 16, 32):
        want = {p for _, p in allp[: N - 1]}
        for rule in ("max", "mixl", "mix"):
            kept = bt.build({"a": (tk, tkl)}, ("t", rule, [("a", 0.0)]), N - 1)
            assert kept == want, (rule, N)


def test_mixl_merges_by_logsumexp():
    rng = np.random.default_rng(2)
    srcs = {f"s{i}": sorted_topk(rng, K=2, V=4) for i in range(3)}
    n = 15
    lists = {k: bt.source_list(tk, tkl, n) for k, (tk, tkl) in srcs.items()}
    terms = {}
    for lst in lists.values():
        for s, p in lst:
            terms.setdefault(p, []).append(s)
    score = {p: math.log(sum(math.exp(x) for x in v)) for p, v in terms.items()}
    want = {p for p, _ in sorted(score.items(), key=lambda x: (-x[1], len(x[0])))[:n]}
    kept = bt.build(srcs, ("t", "mixl", [(k, 0.0) for k in srcs]), n)
    assert kept == want
    assert bt.ranked(srcs, list(srcs), n)[:n] == sorted(want, key=lambda p: (-score[p], len(p)))
    assert all(len(p) == 1 or p[:-1] in kept for p in kept)


def test_merge_rules_sum_equals_mixl():
    rng = np.random.default_rng(3)
    tk = {f"q@e{e}": None for e in range(8)}
    tkl = {}
    for lab in tk:
        tk[lab], tkl[lab] = sorted_topk(rng, K=8, V=12)
    mr.EXP = list(tk)
    for N in (16, 64):
        kept, _ = mr.trees(tk, tkl, N - 1)
        mixl = bt.build({lab: (tk[lab], tkl[lab]) for lab in tk}, ("t", "mixl", [(lab, 0.0) for lab in tk]), N - 1)
        assert kept["sum"] == mixl
        assert len(kept["union"]) == N - 1


def test_accepted_counts_deepest_kept_prefix():
    ref = np.array([7, 1, 2, 3, 4] + [-1] * 11)
    assert bt.accepted({(1,), (1, 2), (1, 2, 3)}, ref) == 3
    assert bt.accepted({(1,), (1, 2, 3)}, ref) == 1          # (1, 2) missing: the path stops there
    assert bt.accepted({(9,)}, ref) == 0
    assert bt.accepted({(1,), (1, 2), (1, 2, 3), (1, 2, 3, 4)}, ref) == 4   # stops at the output end (-1)


def test_replay_accounting():
    NA = 127                                                     # 128 output tokens -> anchors 0..126
    s, nb = bt.replay(np.zeros((NA, 16)), lambda b: 15)
    assert (s, nb) == (7 * 15 + 14, 8)                          # last step capped at the output end
    rng = np.random.default_rng(4)
    for _ in range(20):
        runs = rng.integers(0, 16, size=NA)
        s, nb = bt.replay(np.zeros((NA, 16)), lambda b: int(runs[b]))
        assert s + nb == NA                                      # every step commits accepted + 1 tokens


def write_dump(tmp, perfect):
    """two prompts (code, math), 128 output tokens each; one drafter 'a' with top-2 per position"""
    rng = np.random.default_rng(5)
    P, NA = 2, 127
    out = rng.integers(0, 1000, size=(P, 128))
    ref = np.full((P, NA, 16), -1, np.int32)
    for i in range(P):
        for b in range(NA):
            seg = out[i, b: b + 16]
            ref[i, b, : len(seg)] = seg
    tk = np.zeros((P, NA, 16, 2), np.int32)
    tk[..., 0] = np.where(ref >= 0, ref, 0) if perfect else 1001
    tk[..., 1] = 1002
    tkl = np.zeros((P, NA, 16, 2), np.float16)
    tkl[..., 0], tkl[..., 1] = -0.1, -3.0
    np.savez(os.path.join(tmp, "phase_a.npz"), ref=ref, a_tk=tk, a_tkl=tkl)
    json.dump({"prompts": [{"domain": "code"}, {"domain": "math"}]}, open(os.path.join(tmp, "meta.json"), "w"))


def run_main(tmp):
    out = os.path.join(tmp, "out.json")
    subprocess.run([sys.executable, os.path.join(OFFLINE, "bestfirst_tree.py"), os.path.join(tmp, "phase_a.npz"),
                    os.path.join(tmp, "meta.json"), out, "t:max:a", "--caps", "16,64", "--jobs", "1"],
                   check=True, capture_output=True)
    return json.load(open(out))["rows"]


def test_end_to_end_al():
    with tempfile.TemporaryDirectory() as tmp:
        write_dump(tmp, perfect=True)
        rows = run_main(tmp)
        for n in (16, 64):
            assert math.isclose(rows[f"t@{n}"]["al"], 1 + (7 * 15 + 14) / 8)
            assert set(rows[f"t@{n}"]["per_domain"]) == {"code", "math"}
    with tempfile.TemporaryDirectory() as tmp:
        write_dump(tmp, perfect=False)
        rows = run_main(tmp)
        assert all(math.isclose(r["al"], 1.0) for r in rows.values())


def test_lattice_best_first_returns_highest_scoring_paths():
    rng = np.random.default_rng(6)
    G, K = 3, 3
    old = to.GAMMA
    to.GAMMA = G
    try:
        cand = np.stack([rng.choice(100, size=K, replace=False) for _ in range(G)])
        sc = rng.normal(size=(G, K, K)).astype(np.float32)
        lp0 = sh.logsoftmax(sc[0, 0])
        lpt = [None] + [sh.logsoftmax(sc[i]) for i in range(1, G)]
        allp = []
        for d in range(1, G + 1):
            for idx in itertools.product(range(K), repeat=d):
                s = lp0[idx[0]] + sum(lpt[j][idx[j - 1], idx[j]] for j in range(1, d))
                allp.append((float(s), tuple(int(cand[j, c]) for j, c in enumerate(idx))))
        allp.sort(key=lambda x: -x[0])
        for limit in (1, 4, 7, 15, len(allp)):
            want = {p for _, p in allp[:limit]}
            assert set(sh.best_first(cand, lp0, lpt, limit)) == want
            assert set(to.best_first(cand, sc, limit)) == want
            order = to.best_first(cand, sc, limit)
            assert all(len(p) == 1 or p[:-1] in set(order[:i]) for i, p in enumerate(order)), "parent after child"
    finally:
        to.GAMMA = old


def test_lattice_accepted_and_pooled_al():
    assert to.accepted([(5,), (5, 6), (7,)], [5, 6, 8]) == 2
    assert to.lead([5, 6, 9], [5, 6, 8]) == 2
    runs = {"r1": np.full(20, 15), "r2": np.zeros(10, int)}
    pooled, per = to.pooled_al(runs, {"r1": 20, "r2": 10}, {"r1": "code", "r2": "math"}, 15)
    # r1: b = 0 accepts min(15, 18) = 15, b = 16 accepts min(15, 2) = 2 -> 2 steps; r2: 9 steps of one token
    assert math.isclose(per["code"], 20 / 2) and math.isclose(per["math"], 10 / 9)
    assert math.isclose(pooled, 30 / 11)


def test_lattice_dump_names_and_domains():
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("eval_b.npz", "eval_a.npz", "train_c.npz", "eval_d.json"):
            open(os.path.join(tmp, f), "w").close()
        files = to.dump_files(tmp)
        assert files == ["eval_a.npz", "eval_b.npz"]
        assert [to.request_id(f) for f in files] == ["a", "b"]
        with open(os.path.join(tmp, "p.jsonl"), "w") as fh:
            fh.write(json.dumps({"id": "x/1", "domain": "math"}) + "\n")
            fh.write(json.dumps({"prompt_id": "y", "domain": "code"}) + "\n")
        assert to.load_domains(os.path.join(tmp, "p.jsonl")) == {"x_1": "math", "y": "code"}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
