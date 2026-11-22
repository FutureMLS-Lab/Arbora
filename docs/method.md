# How Arbora works

A longer description of the method than the [repository README](../README.md); the paper has the full account.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-dark.svg">
  <img width="100%" alt="Overview of Arbora: one decoding step in five numbered steps (drafting, candidates, scored paths, one tree, verified output), the path scorer with its pair scores, path score and tree loss, the merge of the drafts, verification with tree attention, the Arbora experts in each drafter layer with their training, and online training on a new domain." src="assets/method-light.svg">
</picture>
</p>

## Drafting and verification

In speculative decoding, a small drafter proposes the next tokens and the target model verifies them in one forward
pass. The target accepts draft tokens as long as each is the token it would generate itself, and then generates one
token itself. The number of tokens a step produces is the accept length (AL).

A block diffusion drafter such as DFlash2 reads the target's hidden states and drafts all positions of a block in one
forward pass. A block has 16 positions: the first holds the anchor, the last token the target generated, and the drafter
predicts the other 15. Its top K tokens at each position are the candidates. DFlash2 picks one candidate at each
position, and the target verifies the resulting path. With tree attention, the target can instead verify several paths
in one forward pass. These paths form a tree, and N is the number of tokens that the target verifies per step, the
anchor and N - 1 draft tokens. The paper uses N = 16 and also varies it.

## Where acceptance stops

When the target rejects a draft token, the correct token is either among the candidates but not on the verified path,
or not selected as a candidate. On Qwen3.8-27B, in trace-driven replay of recorded candidates and target outputs with
N = 16, the first case accounts for 86% of the rejections and the second for 14%. If each step verified the target's own
tokens for as long as they are among the candidates, the AL in this replay would be 9.14, against 5.07 for DFlash2.

Arbora addresses both cases by post-training. It starts from a trained DFlash2 drafter, keeps the drafter frozen, and
trains only the path scorer and the Arbora experts. The post-training is candidate-aware, because it trains both parts
to make better use of the candidates that the frozen drafter already proposes.

## Path scorer

DFlash2's path selector scores every pair of candidates at adjacent positions, but uses these scores only to pick the
best next token at each position. The path scorer normalizes the same pair scores over the candidates of a position,
so that each is the probability of a candidate given the candidate before it. The score of a path is the product of
the pair scores along it, and estimates the probability that the target accepts every token on the path.

The target verifies the N - 1 highest-scoring paths. Extending a path cannot raise its score, so every prefix of a
selected path is selected too, and the paths form a tree. Where the drafter is confident, the tree grows deep; where
several candidates have similar probabilities, it branches. The selection runs on the GPU with a fixed number of
batched sorts.

The path scorer starts from the weights of DFlash2's path selector and is trained on the trees it builds. For each
training block, the tree is built as at inference. The tree loss trains every prefix of the target's path, up to
N - 1 tokens, to score above its threshold, the score of the path it competes with for a place in the tree. For a
prefix that is outside the tree or close to its threshold, it raises the prefix's score and lowers the score of the
path at the threshold. The path scorer is trained with the tree loss plus 0.1 times DFlash2's
cross-entropy. It reads the hidden states that the draft pass already computes and adds no forward pass of the drafter.

## Arbora experts

In every layer of the frozen drafter, E Arbora experts are added beside its MLP (E = 8 in the paper's experiments).
Each is an MLP with 1/8 of the hidden size of the frozen MLP, and its output is added to the output of the frozen MLP.
Draft e uses expert e in every layer and at every position; no router chooses among the experts. The drafts share all other weights of the drafter,
which the paper calls the shared drafter, and run in one batched forward pass. The Arbora experts on the shared drafter
form the mixture of speculators.

The path scorer selects the best paths of each draft from that draft's own hidden states. When several drafts select
the same path, the merge keeps it once and adds its scores, and the N - 1 merged paths with the highest scores form the
tree the target verifies.

The experts are trained with multiple choice learning. Every expert drafts each training block without gradients, and
only the expert whose draft has the most accepted tokens is trained on the block, with a cross-entropy on the target's
tokens that weights earlier positions more. The experts therefore differ from the shared drafter mostly where it is
unsure. On Qwen3-8B, at positions where the probability of the shared drafter's second token is at least 0.75 times
that of its first, the top token of an expert differs from the shared drafter's at 60% of positions. Where it is below
0.01 times, the top tokens differ at 3% of positions.

## New domains

For a new domain, one Arbora expert is added and trained online, while the shared drafter and the other experts stay
frozen. The server keeps completed requests in a data buffer. A trainer trains the new expert on them with the same
loss, and can also train the path scorer with the tree loss. The server loads the updated weights asynchronously while
it keeps serving.

## Lossless decoding

Verification is exact, so Arbora is lossless: a draft token is accepted only if it is the token the target itself
generates after the tokens before it, and at T = 1 every output token is drawn from the target's distribution.

The framework's own reference, [`arbora/docs/details.md`](../arbora/docs/details.md), describes the training settings
and the serving options.
