# FIM — archived experiments

The original Fabric-Induced Memory implementation and experiments are preserved here. The [maintained repository](https://github.com/THE-BU1LD/Fabric-Induced-Memory) is the place to start for new work.

| Question | Start here |
| --- | --- |
| How was the archived model implemented? | [Model](fim/models/fim_model.py) and [memory code](fim/memory/) |
| Which results belong to this snapshot? | [Reproduction notes](REPRODUCE.md#L1-L14) |
| Where is the current implementation? | [Maintained model](https://github.com/THE-BU1LD/Fabric-Induced-Memory/blob/main/fim/models/fim_model.py) |

## How to interpret the archive

The original 24 experimental conditions shared memory across examples in a minibatch. That setup leaves open whether memory helps when each trajectory has its own history. The corrected 40-condition study has a separate protocol. This archive supplies no verified outcome for that study.

[Research notes](RESEARCH_TRUTH.md) · [Development history](COMPUTATIONAL_GUIDE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
