"""Public-benchmark cells of one target and temperature from the runs of pub_qwen.sh / pub_big.sh, as
"target|T|set|method" -> [tok/s, AL, rounds]. Rules: T=0 the fastest of the rounds per cell (its tok/s and AL);
T=1 tok/s of the fastest round, AL the mean over the rounds.
Qwen runs are one directory per set (<set>/<method>/r<k>/result.json, top-level tok_s and al); GLM / MiniMax runs
hold all six sets in one file (<method>/r<k>/result.json, per_domain tokens / latency_s and al).
usage: collect_pub.py <run dir> <target name> <0|1> [methods, comma-separated]     prints JSON
  <run dir> is the target's directory that holds public-t0 and public-t1 (<OUT>/pub/<target>)"""
import glob, json, os, sys
run, target, temp = sys.argv[1], sys.argv[2], int(sys.argv[3])
METHODS = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('dflash2', 'arbora')
SETS = ['humaneval', 'mbpp_full', 'gsm8k', 'math500', 'mt_bench_turn1', 'mt_bench_turn2']
base = os.path.join(run, f'public-t{temp}')
cells = {}
for f in sorted(glob.glob(base + '/**/result.json', recursive=True)):
    parts = f[len(base) + 1:].split('/')
    method = parts[-3]
    if method not in METHODS:
        continue
    d = json.load(open(f))
    if len(parts) == 4:
        s = next(x for x in SETS if parts[0].startswith(x))
        cells.setdefault((s, method), []).append((d['tok_s'], d.get('al'), d.get('complete'), d.get('requests')))
    else:
        for dom, v in d['per_domain'].items():
            s = next(x for x in SETS if dom.startswith(x))
            cells.setdefault((s, method), []).append((v['tokens'] / v['latency_s'], v.get('al'), d.get('complete'), None))
out = {}
for (s, m), rs in cells.items():
    if temp == 0:
        tok, al = max(rs)[:2]
    else:
        tok, al = max(r[0] for r in rs), sum(r[1] for r in rs) / len(rs)
    out[f'{target}|{temp}|{s}|{m}'] = [tok, al, len(rs)]
    if not all(r[2] for r in rs):
        out[f'_incomplete|{target}|{temp}|{s}|{m}'] = [r[2] for r in rs]
print(json.dumps(out))
