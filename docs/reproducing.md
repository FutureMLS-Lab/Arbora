# Reproducing the paper: every table and figure

The full mapping from the paper to the commands. The [repository README](../README.md) has a short version.

Tables, figures and appendices are given with their numbers and titles in the paper. The main text has Table 1 and
Figures 1 to 3; Tables 2 to 24 and Figures 4 to 6 are in Appendices A to F. "In the table" means the expected numbers are
the paper's table itself. Tables on fixed-500 reproduce their AL and throughput only with those prompts; with other
prompts, compare the gains.

| Paper item | Commands | Expected numbers |
|---|---|---|
| Table 1 (main results) and Table 6 (Appendix C.1, Per Target), T=0 and T=1 | [`eval/serving/README.md`](../eval/serving/README.md), "Table 1 (main results) and Table 6 (Appendix C.1, Per Target)" (`run_rounds.sh`, `run_server_rounds.sh`, `summarize_rounds.py --rule top3` and `--rule sampling`) | in the tables |
| Figure 1 (overview), panel (c) | the T=0 gains of Table 1 (main results); panels (a) and (b) are schematics | Table 1 (main results) |
| Speedups over the target alone: 3.3x and 3.7x for Arbora, 2.7x and 3.1x for DFlash2 (Section 4.2; Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "Speedups over the target alone" (`--methods "target dflash2 arbora-no-experts"`) | the throughputs of Table 1 (main results) divided by the target alone's 155.3 and 87.5 tok/s |
| High-entropy tasks: AL gain by the target's mean top-token probability (Section 4.2; Appendix D.1, Domains and Public Benchmarks) | `eval/serving/README.md`, "High-entropy tasks" (`confidence_split.py`) | 6.9 to 18.8 points, 6.1 to 16.6 without math |
| Algorithm 1 (tree loss), Appendix A.2 (Training the Path Scorer) | `training/path_scorer/tree_loss.py`, `training/path_scorer/README.md` | step counts and rates in that README |
| Recalibration, 0.03-2.7% (Appendix A.2, Training the Path Scorer) | `eval/offline/README.md`, "Recalibration" (`calibrate_selector.py`) | that section |
| Appendix A.3 (Training Details) | `training/README.md` | settings in that README |
| Table 4 (Appendix A.3, Training Details: share of blocks each Arbora expert wins) | `training/README.md`, "Share of blocks each Arbora expert wins" (`training/scripts/expert_wins.py` on the training logs) | in the table |
| Table 5 (Appendix A.4, Merging the Arbora Experts' Paths) | `eval/offline/README.md`, "Table 5 (Appendix A.4, Merging the Arbora Experts' Paths)" (`merge_rules.py`) | in the table |
| n-gram lookup, 43.7% and 68.1% slower (Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "N-gram lookup" (`--methods "dflash2 ngram"`) | that section |
| Temperature 1e-4 reproduces greedy decoding (Appendix B.1, Parameter Settings) | `eval/serving/README.md`, "Table 1 (main results) and Table 6 (Appendix C.1, Per Target)" (`--temperature 1e-4`, `--reference`) and `tests/test_tree_sampling.py` | the differences of T=0, plus exact ties of the logits |
| Trace-driven against serving AL, the renormalized marginal (5.55), where runs stop, the upper bound 9.14 (Appendix B.2, Trace-Driven Evaluation) | `eval/offline/README.md`, "Appendix B.2 (Trace-Driven Evaluation)" and "Where runs stop on Qwen3-8B" | those sections |
| Table 7 (Appendix C.2, Path Scorer) | `eval/serving/README.md`, "Table 7 (Appendix C.2, Path Scorer)" and "Table 19 (Appendix D.2, More Targets)" | in the table |
| Table 8 (Appendix C.2, Path Scorer) | `eval/offline/README.md`, "Table 8 (Appendix C.2, Path Scorer)" (`train_qwen3.8-27b.sh ... ce`, `train_cached.py --eval-weights`) | in the table |
| Table 10 (Appendix C.2, Path Scorer) | `training/path_scorer/README.md` and `eval/offline/README.md`, "Table 10 (Appendix C.2, Path Scorer)" (`training/path_scorer/select_lr.py`) | in the table |
| Table 11 (Appendix C.3, Arbora Experts), 10.2% and 1.7% (Section 4.3); each Arbora expert alone and a second random seed (Appendix C.3) | training: `training/README.md`, "Other rows of Table 11"; AL: `eval/offline/README.md`, "Table 11 (Appendix C.3, Arbora Experts)" (`compare_drafts.py`, `bestfirst_tree.py`) | in the table and that section |
| Figure 4 (Appendix C.4, Tokens Verified per Step) | `eval/offline/README.md`, "Figure 4 (Appendix C.4, Tokens Verified per Step)" (`dump_lattice.sh`, `selector_headroom.py`, `tree_compare.py`, `eval/figures/fig_al_budget.py`) | table in that section |
| Tables 13 and 14 (Appendix C.4, Tokens Verified per Step) | `eval/serving/README.md`, "Tables 13 and 14 (Appendix C.4, Tokens Verified per Step)" | in the tables |
| Table 15 (Appendix C.5, High Load) | `eval/serving/README.md`, "Table 15 and Figure 5 (Appendix C.5, High Load)" | in the table |
| Figure 5 (Appendix C.5, High Load) | `eval/figures/fig_concurrency.py` on the same runs and the one-request runs of Table 6 (Appendix C.1, Per Target) | Table 15 (Appendix C.5, High Load) |
| Table 16 (Appendix C.6, Per-Step Latency) | `eval/serving/README.md`, "Table 16 (Appendix C.6, Per-Step Latency)" (`profile/profile_step.sh`) | in the table |
| Table 17 (Appendix D.1, Domains and Public Benchmarks) | `eval/serving/README.md`, "Table 17 (Appendix D.1, Domains and Public Benchmarks)" (`confidence_split.py --by-domain`) | in the table |
| Table 18 (Appendix D.1, Domains and Public Benchmarks) | `data/public/` and `eval/serving/README.md`, "Table 18 (Appendix D.1, Domains and Public Benchmarks)" | in the table |
| Table 19 (Appendix D.2, More Targets) | `eval/serving/README.md`, "Table 19 (Appendix D.2, More Targets)" | in the table |
| Table 20 (Appendix D.3, Released Drafters) | `eval/serving/README.md`, "Table 20 (Appendix D.3, Released Drafters)" | in the table |
| Table 22 (Appendix E.1, An Arbora Expert for a New Domain) | `training/README.md` (SWE expert), `data/swe/`, `eval/serving/README.md`, "Table 22 (Appendix E.1, An Arbora Expert for a New Domain)" (`--plain-chain --max-tokens 512 --disable-thinking`) | in the table |
| Tables 23 and 24 and Figure 6 (Appendix E.2, Learning a New Domain Online), Section 4.5 | `training/online/`, `data/online/`, [`eval/online/README.md`](../eval/online/README.md), `eval/figures/fig_online.py` | in the tables; Section 4.5 in `eval/online/README.md` |

Figure 2 (method) is a diagram; its panel (f) repeats -0.5%, -2.3% and -8.3% of Table 24 (Appendix E.2, Learning a New
Domain Online). Figure 3 (Arbora experts) is a diagram and Table 2 (Appendix A.1, Draft-Tree Designs Compared) is
qualitative. The figure scripts need matplotlib, which no environment pins (`envs/cpu/bin/python -m pip install
matplotlib`).

Not included in this repository:

- Section 2 and Appendix B.2 (Trace-Driven Evaluation): how often the DFlash2 chain and DFlash2 + DDTree stop on a token
  inside or outside the candidates on Qwen3.8-27B (Section 2's 86%, 85% and the 14% from which (B) rises; the shares of
  Appendix B.2, also with only the first 4 or 8 candidates kept), and the ranks of the tokens on which the frozen
  drafter's tree stops on Qwen3-8B (Appendix B.2).
- Section 3.4 and Table 3 (Appendix A.3, Training Details): how often the experts' first tokens differ from the frozen
  drafter's (Section 3.4's 60% and 3%).
- Section 4.2 and Table 21 (Appendix D.4, GRAFT and TAPS): Arbora's AL against TAPS (3.6-8.2% higher) and GRAFT
  (5.1-14.9% higher).
- Section 4.3 and Appendix C.3 (Arbora Experts): Table 12 (the experts restricted to the frozen drafter's top K tokens,
  with the shares Section 4.3 quotes from it); the distinct candidates in the trees (Section 4.3's 17% and 33%, and
  Section 2's about two per position); the other analyses in the text of Appendix C.3 (the experts listing only their top
  4 tokens, the experts restricted to the frozen drafter's top 8 or top 64 tokens, the gain by how the frozen drafter's
  tree stops, the experts' probabilities averaged per position); the trace-driven comparison on Qwen3.8-27B with the path
  selector's scores of the drafter trained 47,800 more steps (trained in `training/README.md`; 0.2%) against eight
  experts (2.6%); and training the Arbora experts with the tree loss.
- Appendix A.3 (Training Details): the analysis of how the experts differ (the 4,471 blocks with one longest expert, the
  rank of the target's token there, the mutual information with the domain, the 98.9% and 97.2%); the experts' stopping
  point checked on 500 held-out prompts, on 1,000 resamplings of the evaluation prompts, and over the last 3,000 steps on
  Qwen3.8-27B (0.4%).
- Appendix A.4 (Merging the Arbora Experts' Paths): the eight Qwen3.8-27B experts merged by their own probabilities
  against the best single expert (5.81 and 5.40).
- Appendix B.1 (Parameter Settings): the other summaries of the ten rounds (the median, and the mean without each
  method's fastest and slowest round) and the AL standard deviation; the released Qwen3.8-27B drafter at blocks of 8;
  DFlash2 + DDTree with 8 or 16 candidates on Qwen3-8B.
- Appendix B.2 (Trace-Driven Evaluation) and Appendix C.2 (Path Scorer): the trace-driven AL of the path scorer on
  Qwen3-8B (5.67 and 5.84, and its 1.0% over the cross-entropy path selector); Table 9 (changes to the scores and the
  selection); training the path scorer at several N together.
- Appendix E.2 (Learning a New Domain Online): the time per step of nine experts against eight (0.063 ms).

Throughput depends on the GPU, driver and host. On the same prompts the AL varies little: over the paper's ten rounds its
standard deviation is at most 0.02 at T=0 and 0.05 at T=1 (Appendix B.1). Expect throughput to match up to measurement
noise on the same hardware.
