import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.mlp import MLP
from models.cnn import CNN
from models.transformer import TransformerModel
from attacks import fgsm_attack, pgd_attack, mifgsm_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPSILON = 0.3

transform = transforms.ToTensor()

test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

models = {
    "mlp": MLP(),
    "cnn": CNN(),
    "transformer": TransformerModel()
}


def evaluate_clean(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return correct / total


def evaluate_attack(model, attack_fn):
    model.eval()
    correct_before = 0
    fooled = 0

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        # Clean prediction
        outputs = model(images)
        _, pred_before = torch.max(outputs, 1)

        correct_mask = pred_before == labels
        correct_before += correct_mask.sum().item()

        # Attack
        adv_images = attack_fn(model, images, labels)

        outputs_adv = model(adv_images)
        _, pred_after = torch.max(outputs_adv, 1)

        fooled += ((pred_after != labels) & correct_mask).sum().item()

    return fooled / correct_before


for name, model in models.items():
    print(f"\nTesting {name}")
    model.load_state_dict(torch.load(f"saved_models/{name}.pth"))
    model = model.to(device)

    clean_acc = evaluate_clean(model)
    fgsm_asr = evaluate_attack(model, lambda m, x, y: fgsm_attack(m, x, y, EPSILON))
    pgd_asr = evaluate_attack(model, lambda m, x, y: pgd_attack(m, x, y))
    mifgsm_asr = evaluate_attack(model, lambda m, x, y: mifgsm_attack(m, x, y))

    print(f"Clean Accuracy: {clean_acc:.4f}")
    print(f"FGSM ASR: {fgsm_asr:.4f}")
    print(f"PGD ASR: {pgd_asr:.4f}")
    print(f"MI-FGSM ASR: {mifgsm_asr:.4f}")