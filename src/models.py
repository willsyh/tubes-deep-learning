"""Arsitektur model: baseline CNN dari nol dan model usulan berbasis transfer learning."""
import torch.nn as nn
from torchvision import models as tvm

from .config import CLASSES


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """CNN 4 blok (32-64-128-256) + Global Average Pooling, dilatih dari nol."""

    def __init__(self, num_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def efficientnet_b0(num_classes=len(CLASSES), pretrained=True, dropout=0.3):
    """EfficientNet-B0 (pretrained ImageNet-1K), kepala klasifikasi diganti 10 kelas."""
    w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.efficientnet_b0(weights=w)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_classes))
    return m


def mobilenet_v3_large(num_classes=len(CLASSES), pretrained=True, dropout=0.3):
    w = tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    m = tvm.mobilenet_v3_large(weights=w)
    m.classifier[2] = nn.Dropout(dropout)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def build_model(name: str):
    return {"baseline_cnn": BaselineCNN, "efficientnet_b0": efficientnet_b0,
            "mobilenet_v3_large": mobilenet_v3_large}[name]()


def backbone_and_head(model):
    """Kembalikan (parameter backbone, parameter head) untuk fine-tuning bertahap."""
    head = list(model.classifier.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return backbone, head


def gradcam_layer(model):
    """Lapisan konvolusi terakhir yang dipakai Grad-CAM."""
    return model.features[-1]


def count_params(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
