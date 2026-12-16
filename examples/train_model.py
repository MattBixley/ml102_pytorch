import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

batch_size = 32
epochs = 20

torch.manual_seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

transform = v2.Compose([v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)])
train_dataset = datasets.CIFAR10("data", train=True, transform=transform, download=True)
test_dataset = datasets.CIFAR10("data", train=False, transform=transform, download=True)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

model = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 64, kernel_size=3),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(64 * 4 * 4, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
).to(device)
print(model)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())


@torch.no_grad()
def accuracy(loader):
    model.eval()
    correct = 0
    for inputs, labels in loader:
        outputs = model(inputs.to(device))
        correct += (outputs.argmax(dim=1).cpu() == labels).sum().item()
    return correct / len(loader.dataset)


for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        loss = loss_fn(model(inputs), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    print(
        f"Epoch {epoch + 1}/{epochs} - "
        f"loss: {total_loss / len(train_dataset):.3f} - "
        f"val_accuracy: {accuracy(test_loader):.3f}",
        flush=True,
    )

print(f"test accuracy: {accuracy(test_loader)}")

torch.save(model.state_dict(), "trained_model_cifar10.pt")
