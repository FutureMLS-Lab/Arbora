"""The high-load values file from collect_load.py's output: per target, method and number of concurrent requests the
round with the highest tok/s (its tok/s and AL), all rounds' tok/s, and per level the best number of experts.
  merge_load.py <target> <cells.json> <values.json>   (<values.json> is created, or the target's entry replaced)"""
import json, os, sys
target, cells = sys.argv[1], json.load(open(sys.argv[2]))
p = sys.argv[3]
allv = json.load(open(p)) if os.path.exists(p) else {}
t = {}
for name, levels in cells.items():
    for c, rounds in levels.items():
        ok = {r: v for r, v in rounds.items() if v["complete"]}
        best = max(ok, key=lambda r: ok[r]["tok_s"])
        t.setdefault(name, {})[c] = {"tok_s": ok[best]["tok_s"], "al": ok[best]["al"], "round": best, "rounds": len(ok),
                                     "tok_s_rounds": {r: v["tok_s"] for r, v in sorted(ok.items())},
                                     "al_mean": sum(v["al"] for v in ok.values()) / len(ok)}
levels = sorted({c for n in t for c in t[n]}, key=int)
t["best_experts"] = {c: max((n for n in t if n.startswith("arbora-e")), key=lambda n: t[n][c]["tok_s"]) for c in levels}
allv[target] = t
json.dump(allv, open(p, "w"), indent=1)
for c in levels:
    d2 = t["dflash2"][c]["tok_s"]
    print(c, " ".join(f"{n} {t[n][c]['tok_s']:.1f} ({(t[n][c]['tok_s'] / d2 - 1) * 100:+.1f}%, AL {t[n][c]['al']:.3f}, n={t[n][c]['rounds']})"
                      for n in ("dflash2", "arbora-no-experts", "arbora-e8", "arbora-e4", "arbora-e2") if n in t), "best", t["best_experts"][c])
