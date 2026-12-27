# FastLoop exactness in Lean 4

For any fixed model, prefill result, sampling field and draft schedule, the
parallel decoder emits the same continuation as the sequential decoder under
the paper's windowed cache rule. It emits the first generated token from prefill,
then emits at most one token per pass and at least one in every $K$ consecutive
passes. The token at generated offset $n>0$ is emitted within $nK$ passes.
Drafts may be appended on every eligible pass, delayed, or suppressed entirely.
The theorem also proves the smaller ring capacity conjectured in the paper.
With independent standard Gumbel noise at each position and vocabulary entry,
the emitted sequence has the ordinary autoregressive temperature/top-p law
conditional on the fixed model and prefill data.

## Build and inspect

Install [elan](https://github.com/leanprover/elan) and run these commands from
the project directory. The project uses Lean 4.19.0, its bundled Lake
5.0.0-6caaee8, and Mathlib `v4.19.0` at commit `c44e0c8ee63ca166450922a373c7409c5d26b00b`.
The manifest also pins the transitive dependencies.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake exe cache get Mathlib.Probability.Independence.Basic \
  Mathlib.Probability.Distributions.Exponential Mathlib.Data.Prod.Lex \
  Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
lake build
rg -n '\b(sorry|admit)\b' FastLoop.lean FastLoop
```

Fetch the scoped binary cache before building. The final command should produce
no matches and exit with status 1. The build prints the axiom dependencies for
`FastLoop.pathwise_exactness`, `FastLoop.gumbelMax`, and
`FastLoop.distributional_exactness`. Each lists `propext`,
`Classical.choice`, and `Quot.sound`.

The verified scoped build occupied 2.6 GiB in `.lake`, including dependency
checkouts, with about 3.5 MiB in the cache helper directory after removing
download archives. An initial full cache extraction reached 5.6 GiB in
`.lake` before the scoped rebuild. Mathlib was used from binary cache
throughout.

## Definitions and assumptions

| Paper notation | Lean definition |
| --- | --- |
| Depths $d_u\in\{k_{\mathrm{ctx}},K\}$, width $W$, window $R$ | `Config`, `depth`, and `matching`. Configuration requires $K\ge1$, $R\ge W\ge1$, $1\le k_{\mathrm{ctx}}\le K$. A predecessor uses loop $j$ exactly when $d_u=K$ and $t-u<R$. |
| Prefill $B$, with prompt at absolute positions $0,\ldots,P-1$ | `Prefill` supplies prompt tokens, prompt depths, final recurrent and output-block KV, readable loop-specific prompt KV, last logits, and position-indexed initial-state noise. The reference treats prefill as boundary data. |
| $E,F,D,\operatorname{Sample}$ | `Model`. `E` sees the token prefix, `start` applies fixed initial-state noise, `F` produces the recurrent state and its loop KV, and `D` produces logits and output-block KV. A KV value can bundle all attention layers. Both decoders use the same total functions in exact arithmetic. |
| Causal attention and masks | Context inputs are indexed by `Fin t`, so their keys refer only to earlier positions. The maps may apply fixed per-query, per-layer masks to this context. Any fixed prefill boundary data needed internally by $E$ can be bound into its map. |
| $\operatorname{Sample}(z,p)$ | `Model.sample` is a fixed function of logits and absolute position. Fixed sampling noise, temperature, top-p settings, and deterministic tie-breaking can be bound into this function. Token equality is decidable. |
| Sequential evaluation | `forced` evaluates a supplied token tape in causal position order using the exact cache rule. `reference` generates its own tape autoregressively, beginning with the last prompt logits. |
| Ring planes and final caches | `Ring`, `slot`, `paint` and `readKV`. Each plane uses $u\bmod\texttt{capacity}$. Final caches are indexed by absolute position. Sufficient capacity is $R+W-2$ when $W\ge2$ and $R$ when $W=1$, which includes the paper's capacity of at least $R+W$. |
| Algorithm 1 | `step` advances every live row from the old snapshot, samples predictions, cuts at the first mismatch, commits the head at $K$, then optionally appends a draft. A reset row has count zero and no stored state. Discarded rows may leave physical writes in the ring. |
| Emitted continuation | `first` emits at $P$ before decoding passes. `emitted` emits the old head's final prediction for $L+1$ precisely on a commit. Pass indices start at zero. |

The recurrent block reads the old pass's matching plane for an in-flight
predecessor. The output block may use in-flight predecessors' post-pass,
mixed-depth output KV computed in causal order. A finishing head has only
committed predecessors, so it sees their finalized KV. Both blocks use the same
maps as the reference. Retrying a token uses the same positional initial-state
noise. The formalization uses exact arithmetic. [Model](FastLoop/Model.lean) · [Parallel machine](FastLoop/Machine.lean)

## Proof

- `Invariant` relates live states and readable ring cells to sequential
  evaluation conditioned on the current window tokens. It relates committed
  tokens and the head to the autoregressive reference.
- `read_correct` and `advance_correct` prove the correctness of one recurrent
  batch. `write_unique` handles the smaller ring bound. At the far edge of the
  window, only the head can still query the old position. A tail write that
  shares its slot uses a plane the head has already finished.
- `invariant_core` and `invariant_append` preserve the relation through
  replacement, discarding, committing and appending. `progress_from` uses the
  increasing rank $LK+c_0$.
- `pathwise_exactness` combines the initial emission, exact commit emissions,
  bounded gaps and the emission-time bound for each generated position.

[Invariant and cache proof](FastLoop/Invariant.lean) ·
[Transition proof](FastLoop/Preservation.lean) ·
[Exactness and progress](FastLoop/Exact.lean)

## Distributional exactness

Fix a finite nonempty vocabulary with a total tie-breaking order, real-valued
logits, temperature $T>0$, and threshold $0<\alpha\le1$. Fix the prefill
result, model parameters, and position-indexed auxiliary initial-state noise.
On a probability space, assume a measurable field of mutually independent
standard Gumbel variables, one per absolute position and vocabulary entry.
This models the law conditional on the fixed data.

- `nucleus` includes a token when the total unperturbed softmax mass of tokens
  ranked before it is below $\alpha$. It ranks by $z_v/T$, breaking equal
  scores by the vocabulary order. This gives the smallest prefix reaching
  $\alpha$, including the token that reaches it.
- `topPSample` chooses the maximum of $z_v/T+g_{p,v}$ on that nucleus,
  using the vocabulary order for ties. `gumbelMax` proves the normalized
  exponential choice probabilities and that pairwise score ties have
  probability zero. `standardGumbel_Iic` proves the usual CDF
  $\exp(-\exp(-x))$ for the law defined by minus the log of a rate-one
  exponential random variable.
- `reference_prefix_probability` proves that each finite prefix has the product
  of its autoregressive transition probabilities. For each
  positive-probability prefix, `reference_next_conditional` identifies the
  next-token probability as $\exp(z_v/T)/\sum_{u\in\mathcal V(z)}\exp(z_u/T)$ on
  the nucleus and zero elsewhere. The initial draw uses the last prefill logits.
- `distributional_exactness` proves that both emitted streams are measurable,
  have the same law on the sequence space, and have the stated prefix
  probabilities. It applies pathwise exactness to each realized table and
  draft schedule, including schedules that depend on the table.

The probability model uses an ideal independent noise field. Hash-based
generators and floating-point computations are outside its scope.

[Sampling and Gumbel-max](FastLoop/Sampling.lean) ·
[Autoregressive law and transfer](FastLoop/Distribution.lean)
