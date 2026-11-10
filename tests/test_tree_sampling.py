"""Unit test: tree verification with target sampling (arbora_sample.target_tokens + the unchanged accept kernels) leaves
the target's distribution unchanged.

On random trees over a small vocabulary (distinct sibling tokens, as the trie builders give, plus the Qwen3-8B builder's
unused nodes as depth-1 leaf copies) with a random target distribution at every node, each trial draws the target's
token at every node and records the emitted tokens of the step (accepted path tokens + the token drawn at the deepest
accepted node). Two parts: (1) the real accept kernels (Qwen3-8B dflash_tree.accept_tree; Qwen3.8-27B, GLM-5.3-Flash and
MiniMax-M3.1-Flash dflash2_tree_kernels.tree_accept; Triton interpreter on the CPU) give exactly the emitted tokens of a
torch reference of the accept rule on the first `kernel_trials` draws of every tree; (2) on `trials` draws the
reference's emitted sequences follow the exact distribution. The exact distribution of the emitted sequence under
sequential target sampling is P(x_1..x_k) = prod_j p_{v_j}(x_j), where the walk enters the child with token x_j when
there is one and stops otherwise. A chain (one path) is the DFlash2 row.

Needs torch, triton, numpy and scipy, and two built serving stacks (qwen3-8b-samp, d2-tree-samp): the cpu environment of
requirements.txt has no torch or triton, so under pytest the test is skipped there. Run it in an environment that has them
(a CPU build of torch is enough), for example:

  TRITON_INTERPRET=1 envs/aurora/bin/python tests/test_tree_sampling.py
  TRITON_INTERPRET=1 python tests/test_tree_sampling.py <Qwen3-8B speculative dir> <Qwen3.8-27B speculative dir> [trials] [kernel_trials]

The speculative directories default to ${ARBORA_BUILD:-build}/serving/{qwen3-8b-samp,d2-tree-samp}/sglang/srt/speculative.
"""
import importlib.util
import math
import os
import sys
import types
from collections import Counter
from pathlib import Path

os.environ.setdefault("TRITON_INTERPRET", "1")
REPO = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stub_cute():
    """dflash_tree.py imports cutlass / flash_attn for its FA4 mask_mod and installs the tree builder at the end; the
    accept kernel uses neither."""
    class Any(types.ModuleType):
        def __getattr__(self, k):
            return Any(k)

        def __call__(self, *a, **k):
            return a[0] if a and callable(a[0]) else Any("call")

    for m in ("cutlass", "cutlass.cute", "flash_attn", "flash_attn.cute", "flash_attn.cute.utils"):
        sys.modules[m] = Any(m)
    sys.modules["cutlass"].cute = sys.modules["cutlass.cute"]
    sys.modules["cutlass.cute"].jit = lambda f: f
    for m in ("sglang", "sglang.srt", "sglang.srt.speculative"):
        sys.modules[m] = types.ModuleType(m)
    atf = types.ModuleType("sglang.srt.speculative.arbora_tree_fused")
    atf.install_bestfirst = lambda g: None
    sys.modules[atf.__name__] = atf
    sys.modules["sglang.srt.speculative"].arbora_tree_fused = atf


def random_tree(rng, n, vocab, chain=False, pad=0):
    """Parents before children, node 0 the root; distinct tokens among siblings; `pad` extra depth-1 leaf copies of a
    depth-1 node (the Qwen3-8B builder's unused nodes). Returns tok, par, dep (lists)."""
    tok, par, dep = [int(rng.integers(vocab))], [-1], [0]
    while len(tok) < n - pad:
        if chain:
            p = len(tok) - 1
        else:
            cand = [i for i in range(len(tok)) if dep[i] < 15 and sum(1 for q in par if q == i) < vocab]
            p = int(rng.choice(cand))
        used = {tok[i] for i in range(len(tok)) if par[i] == p}
        free = [t for t in range(vocab) if t not in used]
        tok.append(int(rng.choice(free)))
        par.append(p)
        dep.append(dep[p] + 1)
    d1 = [i for i in range(len(tok)) if dep[i] == 1]
    for _ in range(pad):
        src = int(rng.choice(d1))
        tok.append(tok[src])
        par.append(0)
        dep.append(1)
    return tok, par, dep


def exact_dist(tok, par, probs, vocab, pad_src):
    """Exact distribution of the emitted sequence; probs[i] the target distribution at node i (leaf copies use their
    source's prefix, so they have the source's distribution and change nothing)."""
    n = len(tok)
    children = {}
    for i in range(1, n):
        if i in pad_src:
            continue
        children.setdefault(par[i], {})[tok[i]] = i
    out = {}

    def walk(v, prefix, pr):
        for t in range(vocab):
            q = pr * probs[v][t]
            c = children.get(v, {}).get(t)
            if c is None:
                out[prefix + (t,)] = out.get(prefix + (t,), 0.0) + q
            else:
                walk(c, prefix + (t,), q)

    walk(0, (), 1.0)
    return out


def anc_rows(torch, par, n, words):
    """Qwen3-8B layout: anc[node, word] int32 bit rows over ancestors (itself included)."""
    rows = []
    for i in range(n):
        bits, j = 0, i
        while j >= 0:
            bits |= 1 << j
            j = par[j]
        rows.append([((bits >> (32 * w)) & 0xFFFFFFFF) - ((1 << 32) if (bits >> (32 * w + 31)) & 1 else 0)
                     for w in range(words)])
    return torch.tensor(rows, dtype=torch.int32)


def anc_bool(torch, par, n):
    a = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        while j >= 0:
            a[i, j] = True
            j = par[j]
    return a


def run_kernel(torch, kind, mod, tok, par, dep, pred):
    """Emitted sequences of the accept kernel `kind` (8b / 27b) for draws pred [bs, n]."""
    bs, n = pred.shape
    T = torch.tensor(tok, dtype=torch.int64).repeat(bs, 1)
    if kind == "8b":
        P = torch.tensor([max(p, 0) for p in par], dtype=torch.int32).repeat(bs, 1)
        D = torch.tensor(dep, dtype=torch.int32).repeat(bs, 1)
        anc = anc_rows(torch, par, n, mod.ANC_WORDS).unsqueeze(0).repeat(bs, 1, 1).contiguous()
        out = torch.zeros(bs, mod.OUT_COLS, dtype=torch.int64)
        mod.accept_tree(T, P, D, pred.reshape(-1).contiguous(), anc, out)
        return [tuple(r[:int(r[mod.DEPTH])]) + (int(r[mod.DEPTH + 1]),) for r in out.tolist()]
    P = torch.tensor([max(p, 0) for p in par], dtype=torch.int64).repeat(bs, 1)
    D = torch.tensor(dep, dtype=torch.int64).repeat(bs, 1)
    anc = anc_bool(torch, par, n).unsqueeze(0).repeat(bs, 1, 1).contiguous()
    loc = torch.arange(bs * n, dtype=torch.int64).view(bs, n)
    o = {k: torch.zeros(bs, dtype=torch.int64) for k in ("best", "acc", "bonus")}
    o.update({k: torch.zeros(bs, n, dtype=torch.int64) for k in ("path", "out_tokens", "src_loc")})
    o["commit_lens"] = torch.zeros(bs, dtype=torch.int32)
    o = mod.tree_accept(T, P, D, pred.contiguous(), anc, loc, o)
    return [tuple(o["out_tokens"][b, :int(o["commit_lens"][b])].tolist()) for b in range(bs)]


def run_reference(torch, tok, par, dep, pred):
    """The accept rule in torch: node i is accepted when its parent is and its token equals the draw at its parent; the
    deepest accepted node (lowest index on ties) ends the path; the draw there is the extra token."""
    bs, n = pred.shape
    T = torch.tensor(tok)
    acc = torch.zeros(bs, n, dtype=torch.bool)
    acc[:, 0] = True
    for i in range(1, n):  # parents before children
        acc[:, i] = acc[:, par[i]] & (pred[:, par[i]] == T[i])
    d = torch.tensor(dep)
    key = torch.where(acc, d * n + (n - 1 - torch.arange(n)), -1)
    best = key.argmax(1)
    out = []
    for b, v in enumerate(best.tolist()):
        path = []
        j = v
        while j > 0:
            path.append(tok[j])
            j = par[j]
        out.append(tuple(reversed(path)) + (int(pred[b, v]),))
    return out


def compare(cnt, exact, trials):
    from scipy.stats import chi2

    tv = 0.5 * sum(abs(cnt.get(s, 0) / trials - p) for s, p in exact.items()) + 0.5 * sum(
        c / trials for s, c in cnt.items() if s not in exact)
    zmax, chi, dof = 0.0, 0.0, 0
    for s, p in exact.items():
        e = trials * p
        if e >= 5:
            chi += (cnt.get(s, 0) - e) ** 2 / e
            dof += 1
            zmax = max(zmax, abs(cnt.get(s, 0) - e) / math.sqrt(e * (1 - p)))
    return tv, zmax, float(chi2.sf(chi, max(dof - 1, 1))), dof, sum(c for s, c in cnt.items() if s not in exact)


def run(d8, d27, trials=400000, ktrials=256):
    """Prints the report and returns its counts."""
    import numpy as np
    import torch

    torch.manual_seed(0)
    stub_cute()
    S = load("arbora_sample", d8 / "arbora_sample.py")
    S.SYNC = lambda t: t
    k8 = load("dflash_tree_8b", d8 / "dflash_tree.py")
    k27 = load("dflash2_tree_kernels_27b", d27 / "dflash2_tree_kernels.py")
    rng = np.random.default_rng(0)
    vocab, n = 5, 16
    cases = [("tree", False, 0, 1.0), ("tree", False, 0, 1.0), ("tree+pad", False, 3, 1.0), ("chain", True, 0, 1.0),
             ("tree T=0.6", False, 0, 0.6)]
    print(f"vocab {vocab}, {n} nodes, {trials} draws per tree, the first {ktrials} also through both kernels")
    worst, bad_kernel, impossible, tv_ratio = 0.0, 0, 0, 0.0
    for ci, (name, chain, pad, temp) in enumerate(cases):
        S.TEMP, S.SEED, S._GEN = temp, 1000 + ci, {}
        tok, par, dep = random_tree(rng, n, vocab, chain=chain, pad=pad)
        pad_src = set(range(n - pad, n))
        raw = rng.normal(0, 1.5, size=(n, vocab))
        for i in pad_src:  # a leaf copy has its source's prefix, so its source's distribution
            src = next(j for j in range(n - pad) if dep[j] == 1 and tok[j] == tok[i])
            raw[i] = raw[src]
        logits = torch.tensor(raw, dtype=torch.float32)
        probs = torch.softmax(logits.double() / temp, -1).tolist()
        exact = exact_dist(tok, par, probs, vocab, pad_src)
        pred = S.target_tokens(logits.repeat(trials, 1)).view(trials, n)  # one draw per (step, node), as on the server
        ref = run_reference(torch, tok, par, dep, pred)
        for kind, mod in (("8b", k8), ("27b", k27)):
            got = run_kernel(torch, kind, mod, tok, par, dep, pred[:ktrials])
            diff = sum(g != r for g, r in zip(got, ref[:ktrials]))
            bad_kernel += diff
            print(f"{name:11s} kernel {kind:3s}: {ktrials - diff}/{ktrials} draws give the reference's emitted tokens")
        tv, zmax, pv, dof, outside = compare(Counter(ref), exact, trials)
        # TV of an exact sampler at this sample size: draws straight from the exact distribution
        ex_seq = list(exact)
        idx = torch.multinomial(torch.tensor([exact[q] for q in ex_seq], dtype=torch.float64), trials, replacement=True)
        tv0 = compare(Counter(ex_seq[i] for i in idx.tolist()), exact, trials)[0]
        worst, impossible = max(worst, zmax), impossible + outside
        tv_ratio = max(tv_ratio, tv / tv0)
        print(f"{name:11s} depth {max(dep):2d}: {len(exact):4d} possible sequences, TV {tv:.4f} (direct draws from the exact "
              f"distribution: {tv0:.4f}), max |z| {zmax:.2f}, chi-square p {pv:.3f} ({dof} cells with >= 5 expected), "
              f"impossible sequences {outside}")
    print(f"kernel mismatches {bad_kernel}, largest |z| over all sequences {worst:.2f}")
    # temperature -> 0: the draws are the argmax, up to logits that are tied within a few T
    S.TEMP, S._GEN = 1e-4, {}
    lg = torch.randn(4096, 1000)
    same = S.target_tokens(lg) == lg.argmax(-1)
    top = lg.topk(2).values
    clear = top[:, 0] - top[:, 1] > 0.01
    print(f"T=1e-4: {int(same.sum())}/4096 rows draw the argmax, {int(same[clear].sum())}/{int(clear.sum())} of those with a top-2 gap above 0.01")
    S.TEMP = 0.0
    unset_same = torch.equal(S.target_tokens(lg), lg.argmax(-1))
    print(f"T unset: argmax path {'identical' if unset_same else 'DIFFERENT'}")
    return {"bad_kernel": bad_kernel, "impossible": impossible, "tv_ratio": tv_ratio, "zmax": worst,
            "argmax_clear": bool(same[clear].all()), "unset_same": unset_same}


def default_dirs():
    build = Path(os.environ.get("ARBORA_BUILD", REPO / "build")) / "serving"
    return tuple(build / s / "sglang/srt/speculative" for s in ("qwen3-8b-samp", "d2-tree-samp"))


def test_tree_sampling():
    import pytest

    for m in ("torch", "triton", "scipy", "numpy"):
        pytest.importorskip(m)
    d8, d27 = default_dirs()
    if not (d8 / "arbora_sample.py").exists() or not (d27 / "dflash2_tree_kernels.py").exists():
        pytest.skip("serving stacks qwen3-8b-samp and d2-tree-samp are not built")
    r = run(d8, d27, trials=40000, ktrials=64)
    assert r["bad_kernel"] == 0 and r["impossible"] == 0
    assert r["zmax"] < 5 and r["tv_ratio"] < 2.5
    assert r["argmax_clear"] and r["unset_same"]


if __name__ == "__main__":
    args = sys.argv[1:]
    dirs = (Path(args[0]), Path(args[1])) if len(args) >= 2 else default_dirs()
    run(dirs[0], dirs[1], int(args[2]) if len(args) > 2 else 400000, int(args[3]) if len(args) > 3 else 256)
