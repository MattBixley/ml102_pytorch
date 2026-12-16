# ML102 - Image analysis (PyTorch)
![reannz](images/REANNZ_logo.png)

This is an online workshop that will use Jupyter on the REANNZ Open OnDemand platform.

This repository is the PyTorch version of [nesi/ml102_workshop](https://github.com/nesi/ml102_workshop), which uses TensorFlow. See [MIGRATION.md](MIGRATION.md) for what changed and what is left to do.

## Setup

At the beginning of the workshop, follow these instructions to start a session in the OnDemand portal:

1. Connect to OnDemand: https://ondemand.nesi.org.nz
 ![login](images/login.png)

2. Authenticate with your Organisations Tuakiri credentials (you may need to set up 2FA if you haven't already).

   If you have any issues logging in, please let us know in the chat.

3. Choose the Jupyter App with options as below:

   - project code: *your project code*
   - walltime: 8 hours
   - number of CPUs: 4
   - memory size: 8 GB

   then press the **Launch** button.

   ![](images/jupyter_options.png)

4. Let us know in zoom that you are ready to go (use 👍 reaction)

⚠️ If you don't manage to connect, let us know as soon as possible in the chat. ⚠️

## Workshop

This workshop consists of a series of notebooks:

1. [Introduction](notebooks/01_introduction.ipynb)
1. [Image classification](notebooks/02_classification.ipynb)
1. [Transfer learning and fine-tuning](notebooks/03_transfer_learning.ipynb)
1. [Slurm jobs on REANNZ GPUs](notebooks/04_slurm_jobs.ipynb)

The functions shared by the notebooks are in [notebooks/ml102_utils.py](notebooks/ml102_utils.py).

## Supplemental material

We won't use these notebooks during the workshop.

- [Convolutional Neural Network (CNN)](notebooks/cnn.ipynb) example
- [Image Segmentation](notebooks/segmentation.ipynb)

## Run the notebooks on your own computer

You need a recent version of Python (tested with 3.12), and about 2 GB of free disk space for the datasets.

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt jupyterlab
jupyter lab
```

The notebooks download the datasets in the `data` folder the first time you run them.

## Appendix

- [Generate a Jupyter kernel for the workshop](KERNEL.md) (for maintainers)

## Licence and attribution

This repository is released under the [MIT License](LICENSE), except for the material below, which keeps its original licence.

The notebooks are adapted from the [TensorFlow tutorials](https://www.tensorflow.org/tutorials), Copyright The TensorFlow Authors, licensed under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt). The transfer learning notebook has portions Copyright (c) 2017 François Chollet, [MIT License](LICENSES/MIT-Chollet.txt). The code was rewritten for PyTorch and the text modified by NeSI/REANNZ.
