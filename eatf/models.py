import numpy as np
import torch
import torch.nn as nn
import torchvision

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Backbone(nn.Module):
    """Frozen ResNet50 (fc = identity). ImageNet normalisation is INSIDE the model,
    so every attack operates on [0,1] pixels and epsilon is a true L_inf pixel budget."""
    def __init__(self, pretrained=True, weights_path=None):
        super().__init__()
        if weights_path:      # local copy of the ImageNet weights (e.g. resnet50-11ad3fa6.pth)
            net = torchvision.models.resnet50(weights=None)
            net.load_state_dict(torch.load(weights_path, map_location="cpu"))
        else:
            w = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.resnet50(weights=w)
        net.fc = nn.Identity()
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class AttackedClassifier(nn.Module):
    """Backbone + linear head: the model the adversary attacks (Sec. 3.4)."""
    def __init__(self, backbone, n_classes=10):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2048, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


class LSTMDetector(nn.Module):
    def __init__(self, feat_dim=2048, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 2)          # class 0 = clean, class 1 = attack

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(self.drop(o[:, -1]))


class MeanPoolMLP(nn.Module):
    """Baseline without temporal order: MLP on the mean feature of the window."""
    def __init__(self, feat_dim=2048, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x.mean(1))


@torch.no_grad()
def extract_features(backbone, images, device, bs=16):
    out = []
    for i in range(0, len(images), bs):
        x = torch.from_numpy(images[i:i + bs]).to(device)
        out.append(backbone(x).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
