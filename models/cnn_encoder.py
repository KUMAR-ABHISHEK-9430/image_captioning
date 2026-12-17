import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetEncoder(nn.Module):
    """ResNet-50 layer4 grid -> (B, 49, 2048) at 224 input (7x7 regions, Show-Attend-Tell style)."""

    def __init__(self, freeze: bool = True):
        super().__init__()
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.body = nn.Sequential(*list(net.children())[:-2])  # drop avgpool + fc
        self.dim = 2048
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        if freeze:
            self.body.requires_grad_(False)
            self.body.eval()

    def forward(self, pixels):
        if pixels.dtype == torch.uint8:
            pixels = (pixels.float() / 255 - self.mean) / self.std
        return self.body(pixels).flatten(2).transpose(1, 2)
