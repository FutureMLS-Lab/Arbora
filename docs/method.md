# How Arbora works

A longer description of the method than the [repository README](../README.md); the paper has the full account.

Code for the paper. Speculative decoding has a small drafter propose draft tokens, which the target model verifies in
one forward pass. A block diffusion drafter such as DFlash2 proposes a whole block at once: one draft pass gives several
candidate tokens at every position of the block. Arranged as a lattice, where each column corresponds to one position and
the candidates at that position are the nodes of that column, this is parallel along both axes: across the columns
(inter-position parallelism) and down a column (intra-position parallelism). A path starts at the last accepted token and
takes one node from each successive column, stopping at any column.

The target accepts tokens in order along a path. Before the end of the block, a run of accepted tokens ends in one of two ways.
Either the target's next token is a candidate of the next position but no verified path reaches it from the accepted tokens,
so inter-position parallelism goes unused; or it is not among the candidates at all, so intra-position parallelism falls short.
Arbora acts on both, with the drafter frozen:

- **The path scorer** gives edge-factored scores: from the drafter's single forward pass it scores every pair of adjacent
  candidates, as the probability of the second given the first, and a path scores the product along it. The target verifies
  the N - 1 highest-scoring paths of the whole lattice as one tree, N being the tokens verified per step. The path scorer
  is trained through the trees it builds, with the tree loss on them plus 0.1 x the path-selector cross-entropy.
- **Arbora experts** are narrow MLPs added to the frozen drafter, which they all share, without a router. Each expert adds
  its residual to the frozen MLP's output and so makes its own draft pass, all draft passes run in one batched forward pass, and their
  best paths merge into one tree. Trained with multiple choice learning, where each block updates only the expert whose
  draft matches the target longest, they come to differ and propose candidates that one draft pass misses or ranks too low.
  An added expert learns a new domain online with almost no forgetting of the other domains.

Verification is exact, so every method is lossless: a draft token is accepted only if it is what the target itself outputs
after the tokens before it, and with sampling every output token is drawn from the target's distribution.
