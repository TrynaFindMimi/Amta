from typing import Literal

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
    resnet50,
)

Backbone = Literal["mobilenet_v3_small", "mobilenet_v3_large", "resnet50"]


class LandmarkModel(nn.Module):
    def __init__(
        self,
        backbone: Backbone = "mobilenet_v3_small",
        points: int = 98,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "mobilenet_v3_small":
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = mobilenet_v3_small(weights=weights)
            features = net.features
            pool = net.avgpool
            hidden = net.classifier[0].in_features
            self.features = nn.Sequential(features, pool, nn.Flatten(1))
        elif backbone == "mobilenet_v3_large":
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            net = mobilenet_v3_large(weights=weights)
            features = net.features
            pool = net.avgpool
            hidden = net.classifier[0].in_features
            self.features = nn.Sequential(features, pool, nn.Flatten(1))
        elif backbone == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            net = resnet50(weights=weights)
            self.features = nn.Sequential(
                net.conv1,
                net.bn1,
                net.relu,
                net.maxpool,
                net.layer1,
                net.layer2,
                net.layer3,
                net.layer4,
                net.avgpool,
                nn.Flatten(1),
            )
            hidden = net.fc.in_features
        else:
            raise ValueError(f"Backbone desconocido: {backbone}")

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(hidden, points * 2)
        self.embedding_dim = hidden

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.features(image)
        embedding = self.dropout(embedding)
        return self.head(embedding), embedding
