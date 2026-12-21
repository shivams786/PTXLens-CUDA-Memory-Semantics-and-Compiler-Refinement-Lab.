# Preliminary research evaluation

This study uses [the measured snapshot](../research/results.json) and [execution and trial evidence](../research/executions.json). The earlier audit campaigns are separate. See the [protocol](../docs/research/research-methodology.md) and [research questions](../docs/research/research-questions.md). These are exploratory measurements. Budget equality refers to proposal counts or GPU instances. No wall-time matching or independent replication was established.

## RQ1. Semantic exploration

The final seeded generator emitted and persisted 10,000 canonical unique programs in 18.518 s, about 540/s including validation, hashing and SQLite. Counts by instruction count 4 through 12 were 882, 1,689, 1,264, 1,234, 1,472, 1,257, 1,217, 807 and 178. The pre-correction pilot was discarded when the generator changed its reservation for mandatory loads. Only the final population and corresponding sample are reported.

|Strategy, 50 proposals|Seed 42|43|44|Mean sampled features|
|---|---:|---:|---:|---:|
|Fixed prefix|68|68|68|68.0|
|Independent sampling|589|561|533|561.0|
|Ring grammar|547|537|564|549.3|
|Feedback-guided|359|332|322|337.7|
|Feedback without duplicate filtering|359|332|322|337.7|

The feedback hypothesis was not supported. The guided arm retained fewer unique proposals (47, 45, 48) than the independent arm (50 each). That alone cannot explain the full gap. Features come from one sequential execution per candidate. They favor diverse labels and do not measure all reachable weak behavior. The fixed prefix repeats deterministically, so its three values are not replications. Removing duplicate filtering preserved scores. Address coupling changes the proposal distribution. The independent arm is uniform over selected local decisions, not the space of all programs. No held-out mutation score was measured by strategy.

![Coverage and solver cost](../paper/figures/coverage.pdf)

## RQ2. Synthetic detection

Across 16 isolated edits, all ten predicted violations generated extra tuples. Three edits preserved sets, one produced incomplete correspondence, and two were unsupported. No changed clean translation was counted as a real defect. The median check latency over all edits was 11.30 ms with base translations already compiled. A text-difference test alone distinguishes none of the 16 from each other and would flag all three equivalent controls. Restricting analysis to mapping and parsing failures would miss the ten semantic differences. The mutations are small and designed against known rules. No population-wide sensitivity or false-positive rate follows.

## RQ3. Metamorphic testing

Fifteen projected comparisons across MP_ar, SB_fences and WRC_ar passed. Renaming, role reversal, strengthening and scope widening exposed no additional discrepancy. The fixed catalog and augmented trials both yielded zero native candidate violations. No advantage on this endpoint was measured.

## RQ4. Reduction

A synthetic release loss on a padded MP input reduced from three roles and six operations to two roles and four operations. The archived study tried 12 proposals in 1.329 seconds and removed one location and one register. A stricter run preserving the projected original discrepancy repeated the reduction, replaying (1,0). No global minimality claim. The [hardware positive control](../research/hardware-reduction.json) reduced a separate-warp PTX reduction launch from 128 to 33 threads, batch 4096 to 512 and 50,000 to 4096 instances. Its last three trial hits were 1, 1 and 2. This was an allowed outcome used to exercise reduction.

## RQ5. Hardware discovery

Each seed used six trials of 100,000 per policy. Four arms initialize both policies before two additional choices.

|Seed|Fixed M rows/s|Adaptive M rows/s|Distinct tuples per policy|00 hits per policy|
|---|---:|---:|---:|---:|
|42|4.26|3.44|3|0|
|43|3.07|3.83|3|0|
|44|6.13|3.81|3|0|

Both arms observed 01, 10 and 11. Target hit rates and trial standard deviations were zero. Time to first target was censored for every seed. All treated rows within a launch share conditions. No IID confidence bound is warranted. The paired scheduler did not outperform fixed allocation. The historical long SB campaign observed rare target pairs in other runs.

## RQ6. Solver cost

Median wall time over three source enumerations on the test host was 3.66 ms for CO_rr (3 states), 5.16 ms for MP_ar (3), 13.06 ms for SB_fences (3), 7.77 ms for WRC_ar (7), and 26.62 ms for IRIW_seq_cst (15). Bounds cap reads at six, limiting distinguishable assignments to 64. Closure has cubic construction cost before solving. No timeout occurred in completed study rows. These data characterize small examples and do not locate the asymptotic limit.

## RQ7 through RQ9

- **Replay.** Offline reconstruction checked 40 catalog, 13 supported synthetic and eight generated results. Negative tests changed graph reachability, SC order, sidecars and exclusion evidence. Replay improves inspectability. No independent human replication or investigation-time reduction was measured.
- **External findings.** No previously undocumented compiler defect was established. Eight eligible generated programs supplied 800,000 valid CUDA outcomes within their respective source projections. The earlier Racecheck anomaly remains a separate diagnostic question.
- **Optimization.** The property was exclusion of MP (1,0) in one block. MP_relaxed failed at source. MP_ar, MP_paired, MP_mixed and MP_block passed and measured 7.44, 11.69, 10.99 and 12.41 million rows/s respectively. Each used three 100,000-row trials, all returning (0,0). MP_paired and MP_block were nondominated on this run's ordered-operation count and throughput. An earlier pilot had different rankings. There is no measured latency of successful publication, so no deployment recommendation follows.

The accompanying manuscript uses these measurements. All GPU throughput numbers include reset, transfer and collection work. No claims of statistical significance are made.
