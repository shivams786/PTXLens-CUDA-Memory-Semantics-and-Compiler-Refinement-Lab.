# Formal model audit

The [semantics contract](../docs/research/semantics.md) enumerates implemented constraints, public sources and simplifications. This review re-derived the key register exclusions, checked every supported catalog projection against the prior PTX history enumerator and inspected failure paths. Cross-implementation agreement cannot rule out correlated model design errors.

|Check|Evidence|
|---|---|
|Single-writer read selection|Each load has either an initial edge or the sole writer. A location with no writer is forced to initial. Equal initial and stored values use the versioned path. Separate positions also handle multiple writers and RMWs.|
|Publication|For MP_ar, reading the released flag induces synchronization and closes the payload-before-read path. A stale payload contradicts coherence. Removing the releases permits 10 in the target copy.|
|SC|The source uses distinct SC ranks. The extracted PTX includes actual SC fences. Removing both SB fences admits 00. Mixed SC access sequences are excluded.|
|Projection|A role load must reach its own offset. Swapped outputs, erased writes, predication and extra control flow are negative fixtures. Parameter correspondence does not prove actual launch-time non-aliasing.|
|Dependent load buffering|For the pinned LB_dependency input, independent CUDA read selection and PTX local orders both admit 11. The independent store grounds the value. RC11 rejects a sequenced-before plus reads-from cycle. [Six Herd diagnostics](../research/lb/disagreement.json) isolated that rule. The [derivation](../docs/research/load-buffering.md) explains why its exclusion does not transfer to CUDA or PTX.|
|Restricted mappings|Five digests enable an isolated thread, one direct copy, one CTA shared layout and two CUDA counterparts. The discarded fetch-add still consumes a version. The counterpart comparison cannot justify general reduction substitution.|
|Exhaustion|The fast path blocks observed read-source vectors. The versioned path blocks returned tuples and rechecks one stored history for each. Replay reconstructs SMT, validates graph edges and ranks, checks feasibility and requires UNSAT after blocking every vector.|
|Limits|The CAT file is a local restricted projection. Its C syntax supplies events. Z3 replay uses the same semantic constructor and solver. Neither provides independent proof of the complete NVIDIA specification.|

Run python scripts/check_study.py for the original checks. Run python -m pytest tests/test_remaining.py tests/test_versions.py -m 'not gpu' for the extensions. The original study includes 61 replayable completed bundles and explicit unsupported or mapping outcomes. Solver timeouts are tested by fault injection. No timeout was observed in the study. Hardware tuples cannot identify a unique execution graph.

Important open question from [Beyond the Fence](https://dennis.life/pubs/asplos27-armptx.pdf) concerns soundness of mappings across stronger and mixed orders. These small homogeneous role checks do not reproduce or disprove that work. The source and target approximations are pinned to the documented fragment. Compiler correctness and general formal equivalence remain unverified.
