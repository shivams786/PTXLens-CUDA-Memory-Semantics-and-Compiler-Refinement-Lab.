# Research questions

The following are proposed comparisons. An experiment counts as complete only when corresponding raw data and configuration exist. Use the [common protocol](research-methodology.md) for repetitions and uncertainty.

|Question and hypothesis|Matched comparison and metric|Evidence criterion and principal threat|
|---|---|---|
|RQ1. Does guidance explore more semantic structures?|Fixed suite, random, grammar and guided runs at equal proposal and solver budgets. Plot distinct feasible motifs per prefix.|More held-out structures across seeds and comparable time. Circular feature selection can inflate scores.|
|RQ2. Does inclusion detect weakened synchronization?|Compare formal decisions with opcode checks on identical labeled mutations, including equivalent controls.|Measure detected, missed, unsupported and inconclusive separately. A broken parser can masquerade as detection.|
|RQ3. Do metamorphic pairs uncover extra inconsistencies?|Replace half the independent inputs by transformed partners, keeping compiler calls fixed.|Report additional minimized, reviewed discrepancies after projection. An invalid transform can cause a false candidate.|
|RQ4. Does reduction help?|Compare each original with its reduced case under a fixed replay cap.|Count preserved failures, operation reduction and recheck cost. Rare events can be censored.|
|RQ5. Does adaptive placement improve discovery?|Fixed versus adaptive allocation with the same total rows, launch options and warmups.|Compare trial-level discoveries and time to first hit. Hardware load and tuning bias matter.|
|RQ6. What limits enumeration?|Vary role, read and event counts with fixed model version, solver timeout and memory cap.|Report solved fractions, outcomes and runtime quantiles by size. Excluding timeouts biases results.|
|RQ7. Can evidence be replayed?|Replay clean and deliberately altered bundles outside the generating directory.|Require reproduction of supported decisions and rejection of invalid bindings. A shared implementation can share defects.|
|RQ8. Are there credible new compiler issues?|Investigate unmodified outputs separately from synthetic experiments under matched compiler options.|Require independent semantic review, valid mapping and reproducible unexplained witness. Negative searches leave completeness open.|
|RQ9. Can synchronization cost be reduced safely?|For each property, compare eligible alternatives with the original configuration under matched trials.|Require property preservation within bounds and repeated improvement. End-to-end launch cost can dominate individual instruction costs.|
