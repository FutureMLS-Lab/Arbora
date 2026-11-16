"""The online-learning values file from collect_online.py's output (one or more files), and the rows of the paper's
online-learning table: SWE-bench Verified AL start -> end, the change of AL on fixed-500 overall and on its worst
domain. AL = output tokens / verify steps.
usage: merge_online.py <values.json> <collected.json> [...]   (<values.json> is created, or its groups replaced)"""
import json, os, sys
p = sys.argv[1]
allv = json.load(open(p)) if os.path.exists(p) else {"measurement": "live online learning on Qwen3-8B (DFlash2 stacks, in-place reload every 120 s): 20,000 SWE-smith requests served one at a time, trainer on 2 GPUs (4 sequences per GPU and step, each request used at most 3 times); start = the weights the stream starts from (Arbora: 8 experts + the new expert at its initialisation), end = the last version; held-out sets served one request at a time: 500 SWE-bench Verified turns (512 new tokens) and fixed-500 (128); AL = output tokens / verify steps", "groups": {}}
for f in sys.argv[2:]:
    for g, v in json.load(open(f)).items():
        allv["groups"][g] = v
json.dump(allv, open(p, "w"), indent=1)
for g, v in allv["groups"].items():
    if "end" not in v:                                      # served without a trainer
        s = v["start"]
        print(f"{g} (fixed): SWE {s['swe500']['AL']:.4f}, fixed-500 {s['fixed500']['AL']:.4f}; per 4,000: {' '.join(format(w['al'], '.3f') for w in v['stream_per_4000'])}; last 4,000 tok/s {v['stream_per_4000'][-1]['tok_s']:.1f}; stream {v['stream_sec'] / 60:.0f} min")
        continue
    s, e = v["start"], v["end"]
    dom = {d: e["fixed500"]["by_domain"][d] / s["fixed500"]["by_domain"][d] - 1 for d in s["fixed500"]["by_domain"]}
    w = min(dom, key=dom.get)
    print(f"{g}: SWE {s['swe500']['AL']:.4f} -> {e['swe500']['AL']:.4f} ({100 * (e['swe500']['AL'] / s['swe500']['AL'] - 1):+.1f}%), tok/s {s['swe500']['tok_s']:.1f} -> {e['swe500']['tok_s']:.1f}; "
          f"fixed-500 {s['fixed500']['AL']:.4f} -> {e['fixed500']['AL']:.4f} ({100 * (e['fixed500']['AL'] / s['fixed500']['AL'] - 1):+.2f}%), worst {w} {100 * dom[w]:+.2f}% "
          f"[{', '.join(f'{d} {100 * x:+.1f}' for d, x in dom.items())}]; stream AL first/last 2,000 {v['stream_per_2000'][0]['al']:.3f} / {v['stream_per_2000'][-1]['al']:.3f}; "
          f"per 4,000: {' '.join(format(w['al'], '.3f') for w in v['stream_per_4000'])}; last 4,000 tok/s {v['stream_per_4000'][-1]['tok_s']:.1f}; update {sum(v['update_files_bytes'].values()) / 1e6:.0f} MB {v['update_files_bytes']}, reload {v['reload_sec_in_server_mean']:.3f} s in the server ({v['reload_sec_request_mean']:.2f} s request); prompt max {v['stream_prompt_tokens_max']}, new tokens max {v['stream_new_tokens_max']}; "
          f"{v['versions']} versions, {v['reloads_ok']} reloads ok, {v['trainer']['step']} steps; served equal to target {v['served_equal_to_target']}/{v['served']}; stream {v['stream_sec'] / 60:.0f} min")
