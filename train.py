import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from models.mlp import MLP
from models.cnn import CNN
from models.transformer import TransformerModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001

transform = transforms.ToTensor()

train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

models = {
    "mlp": MLP(),
    "cnn": CNN(),
    "transformer": TransformerModel()
}

os.makedirs("saved_models", exist_ok=True)

for name, model in models.items():
    print(f"\nTraining {name}")
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        loop = tqdm(train_loader)
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            loop.set_description(f"{name} Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

    torch.save(model.state_dict(), f"saved_models/{name}.pth")

print("\nTraining finished.")