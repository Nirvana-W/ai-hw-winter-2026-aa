import torch
import torch.nn as nn

criterion = nn.CrossEntropyLoss()


# FGSM
def fgsm_attack(model, images, labels, epsilon):
    images = images.clone().detach().requires_grad_(True)

    outputs = model(images)
    loss = criterion(outputs, labels)

    model.zero_grad()
    loss.backward()

    adv_images = images + epsilon * images.grad.sign()
    adv_images = torch.clamp(adv_images, 0, 1)

    return adv_images.detach()


# PGD (I-FGSM)
def pgd_attack(model, images, labels, epsilon=0.3, alpha=0.01, steps=40):
    ori_images = images.clone().detach()
    adv_images = ori_images.clone().detach()

    for _ in range(steps):
        adv_images.requires_grad = True

        outputs = model(adv_images)
        loss = criterion(outputs, labels)

        model.zero_grad()
        loss.backward()

        adv_images = adv_images + alpha * adv_images.grad.sign()

        eta = torch.clamp(adv_images - ori_images, -epsilon, epsilon)
        adv_images = torch.clamp(ori_images + eta, 0, 1).detach()

    return adv_images


# Momentum I-FGSM
def mifgsm_attack(model, images, labels,
                  epsilon=0.3, alpha=0.01, steps=40, mu=1.0):

    ori_images = images.clone().detach()
    adv_images = ori_images.clone().detach()
    g = torch.zeros_like(images)

    for _ in range(steps):
        adv_images.requires_grad = True

        outputs = model(adv_images)
        loss = criterion(outputs, labels)

        model.zero_grad()
        loss.backward()

        grad = adv_images.grad
        grad = grad / torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True)

        g = mu * g + grad
        adv_images = adv_images + alpha * g.sign()

        eta = torch.clamp(adv_images - ori_images, -epsilon, epsilon)
        adv_images = torch.clamp(ori_images + eta, 0, 1).detach()

    return adv_images