"""CPU check of the root README, docs/ and the eval READMEs (DOCS): every command in their shell blocks names scripts that exist,
options that those scripts accept, and (model, method) pairs that eval/serving/methods.sh resolves; every repository path
in backticks exists. Needs bash and the standard library.

Run: python3 -m pytest -q tests/test_docs.py   (or python3 tests/test_docs.py)
"""
import itertools
import os
import re
import shlex
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOCS = ["README.md", "docs/setup.md", "docs/models-and-data.md", "docs/reproducing.md", "eval/serving/README.md", "eval/offline/README.md", "eval/online/README.md"]
SCRIPT = re.compile(r"^[\w./-]+\.(sh|py)$")
PATH = re.compile(r"`((?:serving|training|eval|data|tests|requirements)/[\w./-]+)`")
# wrappers whose extra options are forwarded to another script
FORWARD = {"eval/serving/run_rounds.sh": ["eval/serving/run_bench.sh", "eval/serving/launch_server.sh"],
           "eval/serving/run_bench.sh": ["eval/serving/launch_server.sh"],
           "eval/offline/run_compare.sh": ["eval/offline/compare_drafts.py"]}
METHODS = {"target", "dflash2", "ddtree", "arbora-no-experts", "arbora-no-scorer", "arbora", "ngram"}
SERVING = {"run_rounds.sh", "run_reference.sh", "run_bench.sh", "run_server_rounds.sh", "launch_server.sh", "profile_step.sh"}


def blocks(path):
    """the commands of the bash blocks of one file: continuation lines joined, comments dropped"""
    out, cur, inside = [], "", False
    for line in open(path, encoding="utf-8"):
        if line.startswith("```"):
            inside = line.strip() == "```bash" if not inside else False
            continue
        if not inside:
            continue
        line = line.rstrip("\n")
        cur += line[:-1] + " " if line.endswith("\\") else line
        if not line.endswith("\\"):
            if cur.strip() and not cur.lstrip().startswith("#"):
                out.append(cur.split(" # ")[0])
            cur = ""
    return out


def variables(text, cmds):
    """NAME=value assignments of the blocks and of the prose in backticks, overridden by for-loop values"""
    vals, loops = {}, {}
    for name, value in re.findall(r"`([A-Z]\w*)=([^`<>]+)`", text):
        vals.setdefault(name, []).append(value)
    for c in cmds:
        for name, value in re.findall(r"(?:^|[\s;])([A-Z]\w*)=(\"[^\"]*\"|[^\s;]+)", c):
            vals.setdefault(name, []).append(value.strip('"'))
        m = re.match(r"\s*for (\w+) in ([^;]+); do", c)
        if m:
            loops.setdefault(m.group(1), []).extend(m.group(2).split())
    vals.update(loops)
    return vals


def expand(word, vals, depth=4):
    """the expansions of a word's $NAME and ${NAME:-default} references; names with no known value stay"""
    word = re.sub(r"\$\{(\w+):-([^}]*)\}", r"\2", word)
    names = sorted(set(re.findall(r"\$(\w+)", word)))
    if not names or depth == 0:
        return [word]
    out = set()
    for combo in itertools.product(*[vals.get(n, ["\0" + n]) for n in names]):
        w = word
        for n, v in zip(names, combo):
            w = re.sub(r"\$" + n + r"\b", lambda _: v, w)
        out.update(expand(w, vals, depth - 1))
    return sorted(x.replace("\0", "$") for x in out)


def words(cmd):
    cmd = re.sub(r"\$\([^)]*\)", "VALUE", cmd)
    cmd = re.sub(r"<[^<>|]*>", "PLACEHOLDER", cmd)
    return shlex.split(cmd, posix=True, comments=False)


def script_options(script):
    text = ""
    for f in [script] + FORWARD.get(script, []):
        text += open(os.path.join(REPO, f), encoding="utf-8").read()
    return set(re.findall(r"--[a-zA-Z][\w-]*", text))


def collect():
    """(doc, command, script, the words after the script, variables)"""
    found = []
    for doc in DOCS:
        text = open(os.path.join(REPO, doc), encoding="utf-8").read()
        cmds = blocks(os.path.join(REPO, doc))
        vals = variables(text, cmds)
        for c in cmds:
            for segment in re.split(r";|&&|\bdo\b|\bdone\b", c):
                if not segment.strip():
                    continue
                w = words(segment)
                for i, tok in enumerate(w):
                    if "=" in tok:
                        continue
                    paths = [p for p in expand(tok, vals) if SCRIPT.match(p)]
                    if paths:
                        found += [(doc, c, p.removeprefix("./"), w[i + 1:], vals) for p in paths]
                        break
    return found


def flat(tokens, vals):
    """the tokens with variables expanded and split on spaces"""
    out = []
    for t in tokens:
        for x in expand(t, vals):
            out += x.split() if t.startswith("$") else [x]
    return out


def serving_pairs(name, rest, vals):
    if name == "run_rounds.sh" or name == "run_reference.sh":
        methods = ["target"]
        if "--methods" in rest:
            methods = flat([rest[rest.index("--methods") + 1]], vals)
            methods = [m for x in methods for m in x.split()]
        return [(model, m) for model in expand(rest[0], vals) for m in methods]
    methods = [m for x in expand(rest[1], vals) for m in x.split()]
    return [(model, m) for model in expand(rest[0], vals) for m in methods]


def problems():
    bad = []
    seen = set()
    env = dict(os.environ, ARBORA_MODELS="M", ARBORA_BUILD="B", ARBORA_ENVS="E")
    for doc, cmd, script, rest, vals in collect():
        if not os.path.exists(os.path.join(REPO, script)):
            bad.append(f"{doc}: missing script {script} in: {cmd}")
            continue
        opts = script_options(script)
        for tok in flat(rest, vals):
            if tok.startswith("--") and tok not in opts:
                bad.append(f"{doc}: {script} has no option {tok}")
        name = os.path.basename(script)
        if script.startswith("eval/serving/") and name in SERVING:
            for model, method in serving_pairs(name, rest, vals):
                if (model, method) in seen:
                    continue
                seen.add((model, method))
                if method not in METHODS:
                    bad.append(f"{doc}: unknown method {method} in: {cmd}")
                    continue
                p = subprocess.run(["bash", os.path.join(REPO, "eval/serving/launch_server.sh"), model, method, "--print"],
                                   capture_output=True, text=True, env=env)
                if p.returncode:
                    bad.append(f"{doc}: {model} {method} does not resolve: {p.stderr.strip()}")
    for doc in DOCS:
        for ref in PATH.findall(open(os.path.join(REPO, doc), encoding="utf-8").read()):
            if not os.path.exists(os.path.join(REPO, ref)):
                bad.append(f"{doc}: missing path {ref}")
    return sorted(set(bad))


def test_commands_and_paths_in_readmes():
    found = problems()
    assert not found, "\n".join(found)


def test_readmes_found_commands():
    scripts = {x[2] for x in collect()}
    for s in ("eval/serving/run_rounds.sh", "eval/serving/run_server_rounds.sh", "eval/offline/bestfirst_tree.py",
              "eval/online/eval_groups.sh", "eval/figures/fig_online.py"):
        assert s in scripts


if __name__ == "__main__":
    for line in problems():
        print(line)
