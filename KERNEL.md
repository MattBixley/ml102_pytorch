# Create a Jupyter kernel for the workshop

Notebooks of the workshop use a shared Jupyter kernel, based on a Python virtual environment. The Slurm job of [notebook 4](notebooks/04_slurm_jobs.ipynb) uses the same environment.

⚠️ These instructions have not been tested on Mahuika yet.

Mahuika has a `PyTorch` environment module, but no module for torchvision. The virtual environment installs both from PyPI, so that their versions match.

## Setup

Clone this repository:

```
git clone https://github.com/MattBixley/ml102_pytorch.git
cd ml102_pytorch
```

Create the virtual environment and install dependencies:

```
module purge && module load Python/3.14.4-foss-2026
export PYTHONNOUSERSITE=1

VENV=/nesi/project/nesi99999/ml102_pytorch/venv
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -r requirements.lock.txt
deactivate
```

Then add it as a shared kernel for nesi99999:

```
module purge && module load JupyterLab
nesi-add-kernel --shared --account nesi99999 pytorch_ml102 --venv "$VENV"
```

## References

Relevant NeSI support pages:

- [Using GPUs](https://docs.nesi.org.nz/Batch_Computing/Using_GPUs/)
- [Python](https://docs.nesi.org.nz/Software/Available_Applications/Python/)
- [Python and R kernels in JupyterLab](https://docs.nesi.org.nz/Interactive_Computing/OnDemand/Apps/JupyterLab/python_and_r_kernels_in_JupyterLab/)
