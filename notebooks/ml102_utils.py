"""Helper functions shared by the ML102 notebooks.

The training functions are the ones written step by step in
`02_classification.ipynb`. They live here so that the later notebooks can
import them instead of repeating them.
"""

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset


class CachedDataset(Dataset):
    """Keep the samples of another dataset in memory.

    Each sample is read from disk the first time it is requested, then reused.
    The optional `transform` is applied every time, after the cache, so random
    augmentations still give a different result at each epoch.
    """

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
        self.cache = {}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if index not in self.cache:
            self.cache[index] = self.dataset[index]
        sample = self.cache[index]
        if self.transform is not None:
            sample = self.transform(*sample)
        return sample


def get_device():
    """Use a GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model):
    """Return the number of (trainable, total) parameters of a model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """Update the model once per batch, return the average loss and accuracy."""
    model.train()
    total_loss, correct, count = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.numel()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        count += labels.numel()

    return total_loss / count, correct / count


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Return the average loss and accuracy, without updating the model."""
    model.eval()
    total_loss, correct, count = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        total_loss += loss_fn(outputs, labels).item() * labels.numel()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        count += labels.numel()

    return total_loss / count, correct / count


def fit(model, train_loader, val_loader, loss_fn, optimizer, epochs, device):
    """Train a model and return the metrics of each epoch."""
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(epochs):
        loss, acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)

        history["loss"].append(loss)
        history["accuracy"].append(acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"loss: {loss:.3f} - accuracy: {acc:.3f} - "
            f"val_loss: {val_loss:.3f} - val_accuracy: {val_acc:.3f}"
        )

    return history


def plot_history(history, fine_tune_start=None):
    """Plot the learning curves returned by `fit`."""
    epochs_range = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs_range, history["accuracy"], label="Training Accuracy")
    ax1.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy")
    ax1.set_title("Training and Validation Accuracy")

    ax2.plot(epochs_range, history["loss"], label="Training Loss")
    ax2.plot(epochs_range, history["val_loss"], label="Validation Loss")
    ax2.set_title("Training and Validation Loss")

    for ax in (ax1, ax2):
        if fine_tune_start is not None:
            ax.axvline(fine_tune_start, color="green", label="Start Fine Tuning")
        ax.set_xlabel("Epoch")
        ax.legend()

    return fig
