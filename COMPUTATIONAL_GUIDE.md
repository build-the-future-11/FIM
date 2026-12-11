# FIM — historical implementation and evidence archive

## Scope
Python/PyTorch research archive for a structured latent memory system, covering dynamics, operators, retrieval, stochastic simulation and controlled comparisons.

## Source tour (pre-maintenance snapshot)

- [Core model](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/fim/models/fim_model.py)
- [Trace bank](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/fim/memory/trace_bank.py)
- [Numerical integration](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/fim/core/integrator.py)
- [Spectral diagnostics](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/fim/analysis/spectral.py)
- [Experiment orchestration](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/fim_experiments/experiment.py)
- [Testing](https://github.com/build-the-future-11/FIM/blob/007c65c09eca4b440f8e7102dd04f376648b3a3a/tests/test_memory.py)

## How to inspect
Follow REPRODUCE.md for historical inspection, not a new experiment. Use the maintained [canonical repository](https://github.com/THE-BU1LD/Fabric-Induced-Memory) for prospective fixes.

## Recorded Git provenance
- GitHub repository creation: 2026-09-28 (not a completion or invention date).
- Source snapshot inspected: [007c65c09eca](https://github.com/build-the-future-11/FIM/commit/007c65c09eca4b440f8e7102dd04f376648b3a3a), 2026-11-19, GitHub author account `build-the-future-11`.
- File history for `fim/models/fim_model.py`: the earliest entry returned by the file-history query is [772c866194d7](https://github.com/build-the-future-11/FIM/commit/772c866194d726471acbeb17cdfe2f860d28df8b) (2026-09-14, author `sofeel`, message: Freeze verified FIM negative-study archive).
- [Full repository history](https://github.com/build-the-future-11/FIM/commits/main/) remains the authoritative record; public Git author accounts, existing contributor records and disclosed AI/tool assistance are not proof of sole human authorship. No historical identity or credit has been changed.

## Research and engineering boundaries
The 24-cell shared-minibatch matrix is retired as current mechanism evidence; the archive and maintained repository are one lineage, not independent replications. Do not rerun or relabel the historical campaign.

## Maintenance verification (2026-12-11)
Prior pinned CI run 44511373562 completed successfully. Local fetched-file compilation passed; PyTorch and pytest were not available, so no tensor tests were rerun.

This navigation document and any new maintenance changes dated 2026-12-11 were prepared with AI assistance. They are not evidence of pre-existing human programming contributions; the pinned source history above can be inspected independently.
