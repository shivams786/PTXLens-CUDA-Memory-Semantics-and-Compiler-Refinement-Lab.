# Shared-memory publication and Racecheck

The [independent one-word test](racecheck-minimal.md) identifies these reports as false positives for CUDA C++ and PTX data races. Compute Sanitizer 2026.2.1.0 reports concurrent accesses in MP_shared on the RTX 2050. An explicit read-modify-write control runs cleanly without forcing the two roles to rendezvous. The original unsuppressed load/store diagnostic still exits 9.

## What changed

The two aligned int32 words originally occupied consecutive addresses. With inline PTX, ptxas combined the accesses into LDS.64 and STS.64 on sm_86. This removed the opportunity to observe the intermediate payload-only state in those instructions. CUDA emitted separate generic loads and stores. The compiler now requests 16-byte alignment per shared variable. Disassembly shows distinct 32-bit accesses at offsets 0 and 16 on this target. The alignment change affects physical layout and can affect timing. Older results remain separate.

The byte trace shows all four warps executing the initialization barrier. Subsequent hazards cover bytes 0–3 and 16–19. Thread 0 writes both words and thread 2 or 32 reads them. The warning count for inline PTX rose from five to ten when the two access pairs appeared separately. The CUDA count remained ten. Each main check used 513 instances over five launches. A separate one-instance run recorded synchronization and individual byte hazards.

| Program and placement | CUDA Racecheck | Inline PTX Racecheck |
| --- | --- | --- |
| MP_shared, same warp | 10 warnings | 10 warnings |
| MP_shared, separate warps | 10 errors | 10 errors |
| Explicit RMW, same warp | Clean | Clean |
| Explicit RMW, separate warps | Clean | Clean |
| Ordered warp control | Clean | Clean |

Memcheck, initcheck with both address spaces, and synccheck passed for each concurrent combination. The ordered control uses a warp rendezvous and returned 11 in all 513 instances per backend under Racecheck and synccheck.

## Interpreting the reports

[NVIDIA PTX ISA 9.3, sections 8.7 and 8.7.1](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) defines data races using both causality and the strength of conflicting operations. Each conflicting pair here consists of full-width acquire and release accesses to the same aligned word in the same CTA through the same proxy. They meet the PTX criteria for morally strong operations. A reader that sees the initial flag has no publication handoff, but both accesses remain strong. CUDA uses block-scoped atomic references for both words.

[Racecheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) reports shared-memory hazards at the instruction level. The same-warp report and the more severe separate-warp report remain reproducible. The independent probe produced byte-identical kernel instructions for a race-free relaxed PTX pair and an unordered weak PTX pair. Racecheck flagged both. This demonstrates a limit on inferring language-level races from these reports. No warnings or errors were filtered out. Adding a barrier would force a particular order and invalidate the original publication experiment.

## Concurrent control

The separate experiments/MP_shared_rmw.yaml uses release exchanges to publish 1 and acquire additions of zero to read the old values. The exchange returns must both be zero. Recording those values keeps the return paths observable. The zero-adds write new versions even though they preserve values. These events change contention and execution timing. The control is kept outside the 51-input campaign.

Herd7, the finite PTX enumerator and source interleavings agreed on the three tuples 0000, 0001 and 0011. Projecting away the exchange returns yields exactly the MP_shared reader outcomes. The excluded reader result is 10. This comparison applies to these two programs only.

Native runs used two trials of 100,000 instances per combination, seed 3031 and batches of 32,768. The four same-warp combinations each produced only 00. Separate-warp counts follow, in flag then payload order.

| Program | Backend | 00 | 01 | 11 |
| --- | --- | ---: | ---: | ---: |
| MP_shared | CUDA | 955 | 165,053 | 33,992 |
| MP_shared | PTX | 360 | 165,815 | 33,825 |
| Explicit RMW | CUDA | 0 | 15,211 | 184,789 |
| Explicit RMW | PTX | 0 | 7,132 | 192,868 |

All three reader outcomes occurred under separate-warp Racecheck for the RMW control on both backends. Frequencies from instrumented runs should be kept separate from native samples.

## Reproduction

Run from the repository root in WSL. The first command runs the unsuppressed control matrix and fails on any sanitizer finding. The native comparison appends records.

```bash
python scripts/shared_audit.py rmw
python scripts/racecheck_control.py
python scripts/shared_compare.py
gmml formal experiments/MP_shared_rmw.yaml --catalog
```

Run `python scripts/shared_audit.py original` separately to reproduce the outstanding reports. Its nonzero exit must remain visible. Inspect build/shared-aligned/{original,rmw}/summary.json and the adjacent logs. Each row records the exact invocation, spec digest and build directory containing lab.ptx and lab.sass. Pre-alignment logs are under build/shared-audit. Native records are under build/shared-native and the model comparison is under reports/shared-formal.
