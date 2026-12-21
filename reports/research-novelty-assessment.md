# Research novelty assessment

The [comparison matrix](../docs/research/related-work-matrix.md) and [bibliography](../paper/references.bib) give the surveyed authors, venues, methods and scope. The closest work includes [Lustig et al.](https://research.nvidia.com/publication/2019-04_formal-analysis-nvidia-ptx-memory-consistency-model), [Sprokholt et al.](https://dennis.life/pubs/asplos27-armptx.pdf), [TriCheck](https://web.eecs.umich.edu/~manerkar/papers/ctrippel_ASPLOS17.pdf) and GPUHarbor. Each addresses part of the proposed workflow. The search cannot establish uniqueness of their combination.

|Claim|Assessment|
|---|---|
|Valid concurrent generation, metamorphic testing and shrinking|Established techniques|
|Extracting CUDA role observations and comparing finite PTX projections|Engineering integration|
|Operation-labeled sequential history feedback|Potential extension, benefit unverified and lower coverage in the study|
|Adaptive GPU scheduling and checkpointing|Engineering integration, discovery tied in this study|
|Replayable graph and SMT evidence|Engineering integration with tested integrity checks|
|Better bug discovery than existing tools|Unverified research hypothesis|
|Safe synchronization weakening for performance|Existing synthesis direction, no robust performance recommendation|
|New external compiler bug or mapping theorem|No evidence in this study|

The experimentally supported result is narrower. On this finite test set the implementation discriminated deliberately weakened mappings from equivalent controls, and the two feedback policies gave no primary-endpoint improvement. This is preliminary evidence for reproducing the method. No first-of-kind claim is justified.
