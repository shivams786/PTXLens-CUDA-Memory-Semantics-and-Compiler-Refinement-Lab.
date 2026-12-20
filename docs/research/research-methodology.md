# Evaluation protocol

This protocol specifies comparisons and their limitations. The actual run ledger determines which comparisons were executed. Treat a missing ablation as unevaluated.

## Comparison unit

Define the program, ordered observed registers, applicable memory spaces, mutually inclusive participants, data widths and initial values before generating trials. Bind a compilation instance to its source, compiler version, options and emitted PTX. Identify each role and the projected result of its operations. Only compare complete sets when a supported mapping exists and enumeration finished.

For candidate target tuple t, ask whether any source witness yields its projection. An absent source match can result from an overly restrictive source abstraction or an overly permissive target abstraction. Recheck the concrete instruction path, dependencies, initial state, modeled alternatives and query with an independent method. Preserve timeout, malformed translation, unsupported semantics and unresolved cases in the denominator.

## Budget and repetition

For a comparative replication, predeclare a list of at least three deterministic campaign seeds and freeze the generator limits. Pair seeds across strategies. Give each strategy identical proposal counts and a second equal wall-time cutoff. Report duplicates, invalid proposals, unsupported mappings, cache hits and solver work. Include a no-canonicalization arm and a grammar-only arm. Score the retained corpus against separately held-out motifs or mutants. Separate semantic and syntactic features from observed tuples.

For a deterministic mutation corpus, use the same finite case set for every method. Repeat timing separately from deterministic decisions. Include unmodified translations, weakened cases and equivalence controls. Compute sensitivity over justified non-equivalent mutations and publish unresolved counts. For reductions, replay the same predicate before and after each accepted change. Record both failed and successful simplifications.

For each hardware arm, fix device, build, warmup budget, total valid rows, memory ceiling and experiment timeout. Randomize arm order across sessions when possible. Adaptive algorithms may only use preceding observations. Record discovery after each trial. Include time spent exploring unsuccessful options. Censor a missing discovery at the final completed trial. A whole-histogram trial does not identify the exact row or time of its first hit.

## Statistical interpretation

Report per-seed curves, medians and ranges, and per-trial outcome fractions. Do not pool correlated lanes into an independent sample. With k independent equal-probability opportunities and no successes the one-sided 95 percent binomial upper limit is 1 − 0.05^(1/k). A row count alone cannot justify this model. Use session-level resampling only with defensibly independent sessions. Treat small or concurrently loaded studies as exploratory.

For the nine [research questions](research-questions.md), distinguish evidence from the primary method, the matched baseline and any missing control. Avoid significance claims after selecting a promising configuration from many correlated alternatives. Retain negative and inconclusive cases. A positive result on one architecture has that architecture's scope.
