"""Merge cells collected with collect_pub.py into one values file ("target|T|set|method" -> [tok/s, AL, rounds]) and
print the gains of the public-benchmark main table. Every (target, T) of the given cells replaces its DFlash2 and
Arbora cells in the values file. Target-alone cells: the greedy value "target|0|set|target" of <target cells.json>
(same key format; one round at T=0), used for both temperatures.
Printed per (target, T): Arbora / DFlash2 - 1 per set, mean over the six sets, for AL and tok/s; the range over the
sets of the speedup of Arbora over the target alone.
usage: merge_pub.py <values.json> <target cells.json> <cells.json> [...]   (<values.json> is created or updated)"""
import json, os, sys
OUT = sys.argv[1]
vals = json.load(open(OUT)) if os.path.exists(OUT) else {}
tgt = json.load(open(sys.argv[2]))
SETS = ['humaneval', 'mbpp_full', 'gsm8k', 'math500', 'mt_bench_turn1', 'mt_bench_turn2']
for f in sys.argv[3:]:
    cells = json.load(open(f))
    bad = [k for k in cells if k.startswith('_')]
    assert not bad, bad
    tt = sorted({tuple(k.split('|')[:2]) for k in cells})
    for t, T in tt:
        got = [k for k in cells if k.startswith(f'{t}|{T}|')]
        assert len(got) == 12 and all(cells[k][2] == 3 for k in got), (t, T, len(got))
        for k in got:
            vals[k] = cells[k]
        for s in SETS:
            vals[f'{t}|{T}|{s}|target'] = tgt[f'{t}|0|{s}|target']
json.dump(vals, open(OUT, 'w'), indent=0)
mean = lambda x: sum(x) / len(x)
for t, T in sorted({tuple(k.split('|')[:2]) for k in vals if k.endswith('|arbora')}):
    al = mean([vals[f'{t}|{T}|{s}|arbora'][1] / vals[f'{t}|{T}|{s}|dflash2'][1] - 1 for s in SETS])
    tk = mean([vals[f'{t}|{T}|{s}|arbora'][0] / vals[f'{t}|{T}|{s}|dflash2'][0] - 1 for s in SETS])
    sp = [vals[f'{t}|{T}|{s}|arbora'][0] / vals[f'{t}|{T}|{s}|target'][0] for s in SETS]
    print(f'{t} T={T}: Arbora vs DFlash2 AL {al*100:+.1f}%, tok/s {tk*100:+.1f}%; speedup over target {min(sp):.2f}-{max(sp):.2f}x')
