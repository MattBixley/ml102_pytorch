# Migration from TensorFlow to PyTorch

Source: [nesi/ml102_workshop](https://github.com/nesi/ml102_workshop), commit `8614d3f`.

## Status

| Item | State |
|---|---|
| `01_introduction` | converted, runs |
| `02_classification` | converted, runs |
| `03_transfer_learning` | converted, runs |
| `04_slurm_jobs` | converted; the Python script runs on CPU, the Slurm job is **not tested on Mahuika** |
| `cnn`, `segmentation` | converted, run |
| `examples/` | converted; `train_model.py` tested for 1 epoch on CPU, `train_model.sl` not tested |
| `KERNEL.md` | rewritten, **not tested on Mahuika** |
| Training environment container | [built and tested locally](https://github.com/MattBixley/training-environment-jupyter-ml102-pytorch-app), not released or deployed |

Tested with PyTorch 2.15.0, torchvision 0.29.2 and Python 3.12, on a laptop limited to 4 CPU threads:

| Notebook | Run time | Validation accuracy |
|---|---|---|
| `02_classification` | 11 min | 72% (57% for the first model after 10 epochs) |
| `03_transfer_learning` | 4 min | 89% frozen, 92% fine-tuned |
| `cnn` | 4 min | 63% |
| `segmentation` | 19 min | 89% of pixels |

## What changed

- **Training loop.** PyTorch has no `model.fit`. Notebook 2 writes the loop step by step. The other notebooks import it from `notebooks/ml102_utils.py`, except the script of notebook 4, which is self-contained.
- **Cats and dogs dataset.** `tfds` `cats_vs_dogs` is replaced with the Oxford-IIIT Pet dataset, available from torchvision. It has a cat/dog label, its own test set, and is also used by the segmentation notebook. It has about 7,400 images instead of 23,000, with twice as many dogs as cats.
- **Cat/dog output.** Two outputs with a cross-entropy loss, instead of one output with a binary cross-entropy, so that the same training loop works everywhere.
- **BatchNorm.** Freezing weights does not freeze the BatchNorm statistics in PyTorch. The models override `train()` to keep the base model in evaluation mode.
- **In-memory cache.** Data loaders use the main process only (`num_workers=0`) and cache the images. This also avoids the shared memory that `DataLoader` workers need, which is small by default in containers.
- **Saved models.** Weights are saved with `state_dict`. The old `examples/trained_model_cifar10` TensorFlow model is removed.

Errors of the original notebooks fixed on the way:

- Notebook 4 plotted the test accuracy as the "Test Loss" line.
- Notebook 4 mentioned two different training accounts. It now uses `nesi99999` only.
- The segmentation notebook swapped the meaning of mask classes 2 (background) and 3 (border).
- Links to the old support site now point to https://docs.nesi.org.nz.

## To do

- [ ] Create the virtual environment on Mahuika (see [KERNEL.md](KERNEL.md)), check its path in `04_slurm_jobs` and `examples/train_model.sl`, and run both jobs on a GPU.
- [ ] Release the [container](https://github.com/MattBixley/training-environment-jupyter-ml102-pytorch-app) and add it to the training environment.
- [ ] Check the timings in the training environment. In the container limited to 3 CPUs on a laptop, notebook 2 takes 15 min and notebook 3 takes 5 min. Reduce the 15 epochs of notebook 2 if it is too slow.
- [ ] Check that the OnDemand screenshots in the README are still up to date.
