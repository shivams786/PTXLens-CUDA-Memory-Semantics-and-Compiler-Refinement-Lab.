# RTX 2050 observations

## Which placements exercised communication?

We ran the catalog with CUDA 13.3.73, driver 610.78 and an RTX 2050 (SM 8.6, 4096 MiB) under WSL2 Ubuntu 24.04.5. Each supported case ran twice with 100,000 instances per trial, 128 threads per block, batches up to 65,536, trial seeds 42 and 43, and up to 100 ns requested delay. Four cases per backend also ran three million instances each with no injected delays. Each measurement series followed a separate device warmup. Build and test work overlapped the campaign. Timing comparisons are sensitive to that load.

The main campaign produced 101 records with 42,600,000 valid executions. No designated target occurred, including targets that the oracle allows. This matters because a test can miss an allowed execution for scheduling reasons alone.

### Message passing

In the same-warp MP_ar runs, both backends always read the initial flag and payload. Those trials provide no direct exercise of the publication guarantee after a successful flag read. The cross-block variant MP_cross_release produced the following counts across its two trials.

|Backend|Both initial|Initial flag, new payload|New flag, initial payload|Both new|
|---|---:|---:|---:|---:|
|CUDA|19,033|173,510|0|7,457|
|Inline PTX|20,425|174,308|0|5,267|

The third column of outcomes is the stale-payload predicate. Both implementations exercised successful publication, and neither returned a stale payload after observing the flag. The [synchronization rules](models.md) supply the reason for excluding that outcome. The counts alone cannot.

### Store buffering

For the large relaxed runs, the default placement returned (1,0) on all three million instances per backend. With different blocks, the distribution changed.

|Backend|(0,0)|(0,1)|(1,0)|(1,1)|
|---|---:|---:|---:|---:|
|CUDA|0|598,743|1,963,603|437,654|
|Inline PTX|0|973,450|750,755|1,275,795|

The different-block layout exposed three register pairs. These samples cannot isolate a compiler effect from scheduling and machine load. The lack of (0,0) does not imply sequential consistency.

### Compiler inspection

For SB_relaxed at both optimization levels the CUDA path emitted two st.relaxed.gpu.b32 and two ld.relaxed.gpu.b32 instructions. The inline path spelled out the global address space. At level 3 ptxas reported 18 registers in both kernels. At level 0 the inline kernel used 16 and CUDA used 18. Register counts refer to the complete kernels including collection. No throughput advantage follows from these counts alone.

Reproduce the design with `python scripts/campaign.py`, `gmml inspect SB_relaxed --matrix`, `gmml regression results` and `gmml report results`. The additional `python scripts/controls.py` separately checks known outcomes. Repeated runs append timestamped records, so use fresh output directories to compare totals.
