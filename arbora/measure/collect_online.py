"""Results of the live online-learning groups (online_run.sh, online_fixed.sh): per group the held-out evaluation of the start
weights and of the last version (online_eval.py), the versions and reloads, and the served stream per 2,000 and per 4,000 requests (AL of a window = its output tokens / its verify steps;
tok/s = its output tokens / the sum of its request times), the size of one update and the reload times.
usage: [TAG=live] collect_online.py <online dir> <group> [...]   -> JSON on stdout   (<online dir> = <OUT>/online, which holds <TAG>-<group>;
TAG as given to online_run.sh, default live)"""
import glob, json, os, sys
R = sys.argv[1]
TAG = os.environ.get("TAG", "live")
out = {}
for g in sys.argv[2:]:
    d = f"{R}/{TAG}-{g}"; o = out[g] = {}
    for f in sorted(glob.glob(d + "/eval/*.json")):
        n = os.path.basename(f)[:-5]
        if n != "reload":
            o["start" if n == "start" else "end"] = json.load(open(f)); o.setdefault("end_version", None)
            if n != "start": o["end_version"] = n
    fixed = not os.path.exists(d + "/versions.jsonl")          # online_fixed.sh: served without a trainer
    vs = [] if fixed else [json.loads(l) for l in open(d + "/versions.jsonl")]
    o["versions"] = len(vs); o["reloads_ok"] = sum(bool(v.get("reload", {}).get("success")) for v in vs)
    o["trainer"] = {k: vs[-1][k] for k in ("version", "step", "seen", "sec")} if vs else None
    rs = [json.loads(l) for l in open(d + "/served.jsonl")]
    o["served"] = len(rs); o["served_equal_to_target"] = sum(bool(r.get("same_as_target")) for r in rs)
    o["stream_sec"] = rs[-1]["t1"] - rs[0]["t0"]
    o["stream_per_2000"] = [{"from": a, "al": sum(r["completion_tokens"] for r in rs[a:a + 2000]) / max(1, sum(r["spec"]["spec_verify_ct"] for r in rs[a:a + 2000])),
                             "tok_s": sum(r["completion_tokens"] for r in rs[a:a + 2000]) / sum(r["t1"] - r["t0"] for r in rs[a:a + 2000])} for a in range(0, len(rs), 2000)]
    def win(c):
        tok, ver = sum(r["completion_tokens"] for r in c), sum(r["spec"]["spec_verify_ct"] for r in c)
        return {"requests": len(c), "tokens": tok, "verify_steps": ver, "al": tok / max(1, ver), "tok_s": tok / sum(r["t1"] - r["t0"] for r in c)}
    o["stream_per_4000"] = [dict(win(rs[a:a + 4000]), **{"from": a}) for a in range(0, len(rs), 4000)]
    o["stream_all"] = win(rs)
    o["stream_prompt_tokens_max"] = max(len(r["prompt_ids"]) for r in rs); o["stream_new_tokens_max"] = max(r["completion_tokens"] for r in rs)
    if fixed:
        continue
    snap = sorted(glob.glob(d + "/snap/v*"), key=lambda x: int(x.rsplit("v", 1)[1]))[-1]
    o["update_files_bytes"] = {os.path.basename(f): os.path.getsize(f) for f in sorted(glob.glob(snap + "/*.safetensors"))}
    import re
    inside = [float(m.group(1)) for v in vs for m in [re.search(r" in ([0-9.]+) s", v.get("reload", {}).get("message", ""))] if m]
    o["reload_sec_in_server_mean"] = sum(inside) / len(inside); o["reload_sec_request_mean"] = sum(v["reload_sec"] for v in vs) / len(vs)
    o["write_sec_mean"] = sum(v["write_sec"] for v in vs) / len(vs)
    a = json.load(open(d + "/args.json"))
    o["args"] = {k: a[k] for k in ("mode", "new_experts", "train_scorer", "train_drafter", "lr_draft", "lr_sel", "lr_drafter", "seqs", "max_uses", "sync_sec", "warmup", "ctx_pad")}
print(json.dumps(out))
