# Models, weights and data

The models the paper used, where our trained weights are, and what data is released. Back to the [repository README](../README.md).

## Models and weights

Targets and released drafters are loaded by their Hugging Face ids; `eval/serving/methods.sh` has the full list. These are
the revisions the paper used. To pin one, download it and pass the directory (`TARGET`, `RELEASED_DRAFTER` or `DRAFT`, see
`eval/serving/README.md`), for example
`hf download MiniMaxAI/MiniMax-M3.1-Flash --revision 2f33a8b9ae49ce7b51c994df97166a7fd059bc2e --local-dir models/src/MiniMax-M3.1-Flash`.

| Model | Revision | License |
|---|---|---|
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 |
| `z-lab/Qwen3-8B-DFlash-b16` (start of the Qwen3-8B drafter) | `9b41424b7109f9c5413454f481b09a82b85333f4` | MIT |
| `RedHatAI/Qwen3-8B-speculator.dflash2` | `e1c737a13c34ba1e1f0f739e02af0bf082fe8080` | Apache-2.0 |
| `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | Apache-2.0 |
| `z-lab/Qwen3.8-27B-DFlash2` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Apache-2.0 |
| `zai-org/GLM-5.3-Flash` | `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | MIT |
| `incoai/GLM-5.3-Flash-DFlash2` | `bf582e4eacc1810f76656d1811693ff6c6737d2a` | CC BY-NC-ND 4.0 |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `2f33a8b9ae49ce7b51c994df97166a7fd059bc2e` (the weights equal upstream main, which adds only an evaluation file) | MiniMax Community License |
| `incoai/MiniMax-M3.1-Flash-DFlash2` | `ac07a7c1ecaae26a7ace595756124dca974b432d` | Apache-2.0 |
| `Qwen/Qwen3.6-35B-A3B` | `995ad96eacd98c81ed38be0c5b274b04031597b0` | Apache-2.0 |
| `incoai/Qwen3.6-35B-A3B-DFlash2` | `51ef7b6923ad6c14cb1bb41c37a9041446496ab6` | Apache-2.0 |
| `meta-models/Muse-Glimmer-30B` | `cec94fcfd6512f2cfe708138c32533b346ea4f69` | Apache-2.0 |
| `z-lab/Muse-Glimmer-30B-DFlash2` | `b54ffdd11fa9cfe2af370012e5763d492c904128` | Apache-2.0 |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | Apache-2.0 |
| `RedHatAI/gemma-4-31B-it-speculator.dflash2` | `b0cd01b4918aae6b6388272950c4f9851734674b` | Apache-2.0 |

Our trained weights are on Hugging Face under `arbora-anon/<name>`; every script also takes local directories.

| Hugging Face repository | Content |
|---|---|
| `arbora-anon/arbora-qwen3-8b-drafter` | Qwen3-8B drafter |
| `arbora-anon/arbora-qwen3-8b-selector-ce` | cross-entropy path selector of the Qwen3-8B DFlash2 row |
| `arbora-anon/arbora-qwen3-8b-path-scorer` | Qwen3-8B path scorer |
| `arbora-anon/arbora-qwen3-8b-experts` | Qwen3-8B Arbora experts |
| `arbora-anon/arbora-qwen3-8b-drafter-lr6e-4` | Qwen3-8B drafter trained at learning rate 6e-4: the general drafter of Table 22 (Appendix E.1) and the base of the SWE expert |
| `arbora-anon/arbora-qwen3-8b-swe-expert` | the Arbora expert for SWE requests, merged into `arbora-qwen3-8b-drafter-lr6e-4` |
| `arbora-anon/arbora-qwen3.8-27b-drafter` | Qwen3.8-27B drafter |
| `arbora-anon/arbora-qwen3.8-27b-path-scorer` | Qwen3.8-27B path scorer |
| `arbora-anon/arbora-qwen3.8-27b-experts` | Qwen3.8-27B Arbora experts |
| `arbora-anon/arbora-minimax-m3.1-flash-path-scorer` | MiniMax-M3.1-Flash path scorer (tree loss, learning rate 3e-5, step 1,000) |
| `arbora-anon/arbora-minimax-m3.1-flash-experts` | MiniMax-M3.1-Flash Arbora experts (step 5,000) |
| `arbora-anon/arbora-qwen3.6-35b-a3b-path-scorer` | Qwen3.6-35B-A3B path scorer (learning rate 3e-5, step 1,000) |
| `arbora-anon/arbora-muse-glimmer-30b-path-scorer` | Muse-Glimmer-30B path scorer (learning rate 1e-5, step 1,100) |
| `arbora-anon/arbora-gemma-4-31b-it-path-scorer` | Gemma-4-31B-it path scorer (learning rate 3e-5, step 900) |
| `arbora-anon/arbora-qwen3-8b-online-expert` | the last version of online learning on Qwen3-8B: the added Arbora expert trained together with the path scorer (`new-expert-and-path-scorer/`) and trained alone (`new-expert/`) |

The two MiniMax-M3.1-Flash repositories are under the MiniMax Community License, for non-commercial use only.

GLM-5.3-Flash: the drafter's license (CC BY-NC-ND 4.0) does not allow distributing weights derived from it, so neither its path
scorer nor its Arbora experts are released. The repository has the scripts: download the released drafter and train both
yourself with `training/README.md` and `training/path_scorer/README.md`; `eval/serving/README.md` lists the local names
`eval/serving/methods.sh` reads. On MiniMax-M3.1-Flash and the three more targets of Appendix D.2 (More Targets:
Qwen3.6-35B-A3B, Muse-Glimmer-30B and Gemma-4-31B-it), the path scorer is trained from the released path selector;
`training/path_scorer/build_scorer_export.py` puts it into the released drafter and, on MiniMax-M3.1-Flash, into the Arbora
experts (`eval/serving/README.md`, Requirements).

## Data

The training prompts and the paper's evaluation prompts (fixed-500) are not released. `data/README.md` gives the format of a
prompt file (JSONL rows with an id, a domain label and the user turn; use the five labels code, math, factual_qa,
creative_writing, general, where general is the paper's chat domain: Qwen3-8B training (`domain_map`) and the tools depend
on them) and the scripts that generate the target's responses and prepare the training files, so any prompt file in that
format can be used; the numbers then change with the prompts. `$EVAL` in the commands is the evaluation prompt file. The public benchmarks and the SWE data are built by `data/public/` and
`data/swe/` from public sources; the public benchmark files the paper used are also at
https://huggingface.co/datasets/arbora-anon/arbora-public-benchmarks.
