"""CPU integration test of the serving scripts against a stand-in SGLang server: a small HTTP server placed in fake stacks
replaces `python -m sglang.launch_server`, and a stand-in tokenizer replaces transformers. It checks what the scripts send
and which servers they start (stack, seeds, warm-up, flush, thinking), not any measured number. Needs bash, curl and ps.

Run: python3 -m pytest -q tests/test_serving_flow.py
"""
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SERVING = os.path.join(REPO, "eval", "serving")
ONLINE = os.path.join(REPO, "eval", "online")

FAKE_SERVER = r'''
import json, os, signal, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
LOG = os.environ["FAKE_LOG"]
TRACE = os.environ.get("SGLANG_DFLASH_BENCH_TRACE_DIR")
SPEC = "--speculative-algorithm" in argv
lock = threading.Lock()

def log(**k):
    with lock, open(LOG, "a") as f:
        f.write(json.dumps(k) + "\n")

log(kind="start", argv=argv, stack=os.environ.get("PYTHONPATH", "").split("/")[-1],
    env={k: v for k, v in os.environ.items() if k.startswith("ARBORA_")}, pid=os.getpid())

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass
    def reply(self, obj, plain=False):
        body = obj.encode() if plain else json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply("sglang:spec_accept_length 2.0\n" if self.path == "/metrics" else {"ok": True}, plain=self.path == "/metrics")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        log(kind="request", path=self.path, body=body)
        if self.path == "/generate":
            meta = {"completion_tokens": 3, "finish_reason": {"type": "stop"}, "weight_version": "v0"}
            if SPEC:
                meta["spec_verify_ct"] = 2
            if body.get("return_logprob"):
                meta["output_top_logprobs"] = [[[-0.1, t], [-2.0, 99]] for t in (5, 6, 7)]
            self.reply({"text": "abc", "output_ids": [5, 6, 7], "meta_info": meta})
        elif self.path == "/v1/chat/completions":
            rid = body.get("rid", "")
            if TRACE and rid.startswith("bench-eval:"):
                with lock, open(os.path.join(TRACE, "acceptance.jsonl"), "a") as f:
                    for i in range(2):
                        f.write(json.dumps({"prompt_id": rid.split(":", 1)[1], "block_index": i, "accepted_draft_tokens": 1}) + "\n")
            self.reply({"choices": [{"message": {"content": "abc"}, "finish_reason": "stop", "matched_stop": 2}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 3}})
        else:
            self.reply({"success": True})

signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''

FAKE_TRANSFORMERS = r'''
class _Tok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return " ".join(m["content"] for m in msgs)
    def encode(self, text, add_special_tokens=False):
        return [5, 6, 7]
    def decode(self, ids):
        return "abc"[:len(ids)]
class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k):
        return _Tok()
'''

FAKE_REQUESTS = r'''
import json, urllib.request
class _R:
    def __init__(self, data):
        self.data = data
    def json(self):
        return self.data
class Session:
    def post(self, url, json=None, timeout=None):
        import json as j
        req = urllib.request.Request(url, data=j.dumps(json).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return _R(j.loads(r.read()))
'''


@pytest.fixture()
def world(tmp_path):
    build = tmp_path / "build"
    for stack in ("qwen3-8b", "qwen3-8b-samp", "qwen3-8b-online", "d2-chain", "d2-tree", "glm", "glm-samp", "minimax", "ngram"):
        pkg = build / "serving" / stack / "sglang"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "launch_server.py").write_text(FAKE_SERVER)
    site = tmp_path / "site"
    site.mkdir()
    (site / "transformers.py").write_text(FAKE_TRANSFORMERS)
    (site / "requests.py").write_text(FAKE_REQUESTS)
    ev = tmp_path / "eval.jsonl"
    rows = [{"id": f"p{i}", "domain": "code" if i % 2 else "math",
             "conversations": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": ""}]} for i in range(4)]
    ev.write_text("".join(json.dumps(r) + "\n" for r in rows))
    env = dict(os.environ, ARBORA_BUILD=str(build), ARBORA_MODELS="models", PYTHONPATH=str(site), FAKE_LOG=str(tmp_path / "server.jsonl"),
               PYTHON_AURORA=sys.executable, PYTHON_SGLANG_MAIN=sys.executable, PYTHON_SGLANG_GLM=sys.executable,
               PYTHONDONTWRITEBYTECODE="1")
    return tmp_path, ev, env


def run(env, script, *args):
    p = subprocess.run(["bash", script, *map(str, args)], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def events(tmp):
    return [json.loads(x) for x in open(tmp / "server.jsonl")]


def starts(tmp):
    return [e for e in events(tmp) if e["kind"] == "start"]


def requests_of(tmp, path):
    return [e["body"] for e in events(tmp) if e["kind"] == "request" and e["path"] == path]


def test_rotated_rounds_with_sampling(world):
    tmp, ev, env = world
    out = tmp / "t1"
    run(env, f"{SERVING}/run_rounds.sh", "qwen3-8b", "--methods", "dflash2 arbora", "--rounds", 2, "--temperature", "1.0",
        "--eval", ev, "--out", out)
    s = starts(tmp)
    assert [x["stack"] for x in s] == ["qwen3-8b-samp"] * 4
    assert [(x["env"]["ARBORA_SAMPLE_TEMP"], x["env"]["ARBORA_SAMPLE_SEED"]) for x in s] == [("1.0", "1"), ("1.0", "1"), ("1.0", "2"), ("1.0", "2")]
    # round 1 starts with the first method, round 2 with the second
    selector_chain = ["ARBORA_DFLASH_SELECTOR_CHAIN" in x["env"] for x in s]
    assert selector_chain == [True, False, False, True]
    # the client still sends temperature 0
    assert {b["temperature"] for b in requests_of(tmp, "/v1/chat/completions")} == {0, 0.0}
    for m in ("dflash2", "arbora"):
        for k in (1, 2):
            res = json.load(open(out / m / f"r{k}" / "result.json"))
            assert res["al"] == 2.0 and res["temperature"] == "1.0" and res["seed"] == str(k) and res["thinking"] is True
    table = subprocess.run([sys.executable, f"{SERVING}/summarize_rounds.py", out, "--rule", "sampling"], capture_output=True, text=True, env=env, check=True).stdout
    assert "| DFlash2 |" in table and "| Arbora |" in table


def test_check_round_uses_its_number_as_seed(world):
    tmp, ev, env = world
    run(env, f"{SERVING}/run_rounds.sh", "qwen3-8b", "--methods", "dflash2", "--first-round", 11, "--rounds", 11, "--temperature", "1e-4",
        "--eval", ev, "--out", tmp / "t")
    s = starts(tmp)
    assert len(s) == 1 and s[0]["env"]["ARBORA_SAMPLE_TEMP"] == "1e-4" and s[0]["env"]["ARBORA_SAMPLE_SEED"] == "11"
    assert (tmp / "t" / "dflash2" / "r11" / "result.json").exists()


def test_server_rounds_one_server_and_first_round_seed(world):
    tmp, ev, env = world
    out = tmp / "glm"
    run(env, f"{SERVING}/run_server_rounds.sh", "glm-5.3-flash", "dflash2", "--first-round", 6, "--rounds", 2, "--temperature", "1.0", "--eval", ev, "--out", out)
    s = starts(tmp)
    assert len(s) == 1 and s[0]["stack"] == "glm-samp" and s[0]["env"]["ARBORA_SAMPLE_SEED"] == "6"
    assert "--context-length" in s[0]["argv"] and "--speculative-draft-attention-backend" in s[0]["argv"]
    assert sorted(os.listdir(out / "dflash2")) == ["r6", "r7", "server-r6.log"]
    res = json.load(open(out / "dflash2" / "r7" / "result.json"))
    assert res["al"] == 1.5 and res["complete"] is True


def test_ngram_warm_prompts_and_flush(world):
    tmp, ev, env = world
    out = tmp / "ng"
    run(env, f"{SERVING}/run_rounds.sh", "qwen3-8b-upstream", "--methods", "ngram", "--rounds", 1, "--eval", ev, "--out", out)
    s = starts(tmp)
    assert s[0]["stack"] == "ngram" and s[0]["argv"][s[0]["argv"].index("--speculative-algorithm") + 1] == "NGRAM"
    seq = [e["path"] if e["path"] != "/generate" else e["body"]["rid"].split(":")[0].split("-")[0] for e in events(tmp) if e["kind"] == "request"]
    flush = seq.index("/flush_cache")
    assert seq.count("/flush_cache") == 1
    assert seq[:10] == ["warmup"] * 10 and seq[10:flush] == ["eval"] * 4
    assert seq[flush + 1:] == ["eval"] * 4     # no warm-up requests between the flush and the measured prompts
    assert json.load(open(out / "ngram" / "r1" / "result.json"))["requests"] == 4


def test_plain_chain_without_thinking(world):
    tmp, ev, env = world
    out = tmp / "swe"
    run(env, f"{SERVING}/run_bench.sh", "qwen3-8b", "dflash2", "--plain-chain", "--max-tokens", 512, "--disable-thinking", "--eval", ev, "--out", out)
    s = starts(tmp)[0]
    assert "ARBORA_DFLASH_TREE_N" not in s["env"]
    bodies = [b for b in requests_of(tmp, "/v1/chat/completions") if b.get("rid", "").startswith("bench-eval:")]
    assert len(bodies) == 4 and {b["max_tokens"] for b in bodies} == {512}
    assert {b["chat_template_kwargs"]["enable_thinking"] for b in bodies} == {False}
    res = json.load(open(out / "result.json"))
    assert res["thinking"] is False and res["al"] == 2.0 and res["per_domain"]["code"]["al"] == 2.0


def test_warmup_pass_on_27b_only_with_a_drafter(world):
    tmp, ev, env = world
    run(env, f"{SERVING}/run_bench.sh", "qwen3.8-27b", "dflash2", "--eval", ev, "--out", tmp / "d")
    run(env, f"{SERVING}/run_bench.sh", "qwen3.8-27b", "target", "--eval", ev, "--out", tmp / "t")
    assert (tmp / "d" / "warmup1").is_dir() and not (tmp / "t" / "warmup1").exists()
    assert json.load(open(tmp / "t" / "result.json"))["al"] is None


def test_reference_and_lossless_check(world):
    tmp, ev, env = world
    ref = tmp / "ref.jsonl"
    run(env, f"{SERVING}/run_reference.sh", "qwen3.8-27b", "--eval", ev, "--out", ref)
    rows = [json.loads(x) for x in open(ref)]
    assert len(rows) == 4 and rows[0]["output_ids"] == [5, 6, 7] and len(rows[0]["top2"]) == 3
    run(env, f"{SERVING}/run_rounds.sh", "qwen3.8-27b", "--methods", "dflash2", "--rounds", 1, "--eval", ev, "--out", tmp / "m")
    table = subprocess.run([sys.executable, f"{SERVING}/summarize_rounds.py", tmp / "m", "--rule", "top3", "--reference", ref], capture_output=True, text=True, env=env, check=True).stdout
    assert "4 of 4" in table


def test_online_held_out_and_driver(world):
    tmp, ev, env = world
    rows = [{"id": f"s{i}", "i": i, "domain": "swe", "prompt_ids": [1, 2, 3], "output_ids": [5, 6, 7], "ref_text": "abc"} for i in range(4)]
    held = tmp / "swe500.jsonl"
    held.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run_dir = tmp / "group"
    (run_dir / "snap" / "v3").mkdir(parents=True)
    e = dict(env, GPU="1", ROW="arbora9", RUN=str(run_dir), DRAFT="d", SELECTOR="s", VERSIONS="start v3", SETS=f"{held}:512", PORT="31011")
    run(e, f"{ONLINE}/eval_serving.sh")
    s = starts(tmp)
    assert len(s) == 1 and s[0]["stack"] == "qwen3-8b-online" and s[0]["env"]["ARBORA_DFLASH_TREE_PATHS"] == "9"
    # the nine-expert row runs the unfused path by default, as on the request stream
    assert s[0]["env"]["ARBORA_DFLASH_SELECTOR"] == "s" and s[0]["env"]["ARBORA_DFLASH_EXD_FUSED_MLP"] == "0"
    reload = requests_of(tmp, "/update_weights_from_disk")
    assert reload == [{"model_path": f"{run_dir}/snap/v3", "update_draft_model": True, "load_format": "arbora_online", "flush_cache": False, "weight_version": "v3"}]
    res = json.load(open(run_dir / "eval" / "v3.json"))
    assert res["swe500"]["requests"] == 4 and res["swe500"]["AL"] == 1.0 and res["swe500"]["versions"] == ["v0"]
    assert (run_dir / "eval" / "start.json").exists()

    server = subprocess.Popen(["setsid", "bash", f"{ONLINE}/serve_online.sh"], env=dict(e, ROW="arbora2", PORT="31012"))
    try:
        subprocess.run(["curl", "-sS", "--retry", "30", "--retry-connrefused", "--retry-delay", "1", "http://127.0.0.1:31012/health"], check=True, capture_output=True)
        served = tmp / "served.jsonl"
        subprocess.run([sys.executable, f"{ONLINE}/stream_driver.py", "--stream", held, "--served", served, "--port", "31012", "--limit", "2", "--warmup", "1"], check=True, capture_output=True, env=env)
        got = [json.loads(x) for x in open(served)]
        assert [r["i"] for r in got] == [0, 1] and got[0]["same_as_target"] is True and got[0]["spec"]["spec_verify_ct"] == 2
        assert (tmp / "served.jsonl.done").exists()
    finally:
        os.killpg(server.pid, 15)
        server.wait()
    a2 = starts(tmp)[-1]
    assert a2["env"]["ARBORA_DFLASH_PATH0"] == "dense" and a2["env"]["ARBORA_DFLASH_TREE_EXPERTS"] == "8" and a2["env"]["ARBORA_DFLASH_EXD_FUSED_MLP"] == "0"


def test_held_out_groups_select_the_fused_kernel(world):
    tmp, ev, env = world
    rows = [{"id": f"o{i}", "domain": d, "prompt_ids": [1, 2], "output_ids": [5, 6, 7]}
            for i, d in enumerate(["code", "creative_writing", "factual_qa", "general", "math"])]
    other, swe = tmp / "other.jsonl", tmp / "swe500.jsonl"
    other.write_text("".join(json.dumps(r) + "\n" for r in rows))
    swe.write_text("".join(json.dumps(dict(r, domain="swe")) + "\n" for r in rows))
    want = {"arbora-online": "1", "arbora-scorer-online": "1", "arbora2-online": "0", "arbora-expert-online": "1",
            "arbora-drafter-lr3e-5-online": "1"}
    d2 = ["dflash2-online", "dflash2-lr1e-5-online", "dflash2-lr1e-4-online"]
    for g in list(want) + d2:
        (tmp / "on" / f"t-{g}" / "snap").mkdir(parents=True)
        for v in ("v0", "v7"):
            (tmp / "sync" / f"t-{g}" / v).mkdir(parents=True)
    e = dict(env, GPU="2", ONLINE_DIR=str(tmp / "on"), TAG="t", SYNC_ROOT=str(tmp / "sync"), SETS=f"{swe}:512 {other}:128")
    run(e, f"{ONLINE}/eval_groups.sh", *want, *d2)
    s = starts(tmp)
    assert len(s) == len(want) + len(d2)
    for start, (g, fused) in zip(s, want.items()):
        assert start["env"]["ARBORA_DFLASH_EXD_FUSED_MLP"] == fused, g
    assert not [x for x in s[len(want):] if "ARBORA_DFLASH_EXD_FUSED_MLP" in x["env"]]
    assert [b["model_path"].split("/")[-1] for b in requests_of(tmp, "/update_weights_from_disk")] == ["v7"] * len(s)
    assert (tmp / "on" / "t-arbora-online" / "snap" / "v7").is_dir()
    assert (tmp / "on" / "t-arbora-online" / "snap" / "LAST").read_text().strip() == "7"
    # a start is served once per shared start: dflash2-online for the DFlash2 rows, arbora-online for the Arbora rows
    for g in ("arbora-online", "dflash2-online"):
        assert (tmp / "on" / f"t-{g}" / "eval" / "start.json").exists()
    for g in ("arbora-expert-online", "arbora-drafter-lr3e-5-online", "dflash2-lr1e-5-online", "dflash2-lr1e-4-online"):
        assert not (tmp / "on" / f"t-{g}" / "eval" / "start.json").exists()
    table = subprocess.run([sys.executable, f"{ONLINE}/ablation_table.py", "--runs", tmp / "on", "--tag", "t"], capture_output=True,
                           text=True, env=env, check=True).stdout
    names = ("| DFlash2: drafter, 3e-5 |", "|   drafter, 1e-5 |", "|   drafter, 1e-4 |", "| Arbora: path scorer |",
             "| Arbora: new Arbora expert |", "| Arbora: both |", "|   drafter + new expert |", "|   + drafter, 3e-5 |")
    assert [table.index(n) for n in names] == sorted(table.index(n) for n in names)


def test_lossless_online(world):
    tmp, ev, env = world
    swe = tmp / "swe500.jsonl"
    swe.write_text("".join(json.dumps({"id": f"s{i}", "prompt_ids": [1, 2]}) + "\n" for i in range(3)))
    (tmp / "snapv").mkdir()
    out = tmp / "ll"
    e = dict(env, GPU="3", ROW="arbora9", DRAFT="d", SELECTOR="s", NAME="last", OUT=str(out), SWE=str(swe), EVAL=str(ev), PUBLIC=str(ev),
             RELOAD=str(tmp / "snapv"), EXTRA_ENV="ARBORA_DFLASH_EXD_FUSED_MLP=1")
    log = run(e, f"{ONLINE}/lossless_online.sh")
    s = starts(tmp)
    assert [x["stack"] for x in s] == ["qwen3-8b", "qwen3-8b-online"]
    assert s[1]["env"]["ARBORA_DFLASH_EXD_FUSED_MLP"] == "1"
    assert requests_of(tmp, "/update_weights_from_disk")[0]["model_path"] == str(tmp / "snapv")
    assert "identical 3/3" in log and "identical 8/8" in log
