import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

FROZEN_LAYERS = ("conv1", "bn1", "layer1", "layer2", "layer3")
TRAIN_FROM = ("G", "layer4")

FEAT_DIM = 2048
G_DIM = 512
F_DIM = 256


def _mlp(in_dim: int, out_dim: int, dropout: float = 0.5) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))


class GlaucomaNet(nn.Module):
    def __init__(self, num_classes: int = 2, gf: bool = False, pretrained: bool = True):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Identity()
        self.gf = gf

        if gf:
            self.G = _mlp(FEAT_DIM, G_DIM)
            self.F = _mlp(G_DIM, F_DIM)
            head_in = F_DIM
        else:
            self.G = nn.Identity()
            self.F = nn.Identity()
            head_in = FEAT_DIM
        self.head = nn.Linear(head_in, num_classes)

        for name in FROZEN_LAYERS:
            getattr(self.backbone, name).requires_grad_(False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def embed(self, f: torch.Tensor) -> torch.Tensor:
        return self.F(self.G(f))

    def classify(self, f: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(f))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))


def build_model(num_classes: int = 2, gf: bool = False, pretrained: bool = True) -> nn.Module:
    model = GlaucomaNet(num_classes=num_classes, gf=gf, pretrained=pretrained)
    freeze_bn(model)
    return model


def freeze_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
            module.eval()


def set_phase2(model: nn.Module, train_from: str = "G") -> None:
    if train_from not in TRAIN_FROM:
        raise ValueError(f"train_from debe ser uno de {TRAIN_FROM}, no {train_from!r}")
    if not getattr(model, "gf", False):
        raise ValueError("set_phase2 necesita un modelo con G y F: build_model(gf=True)")

    model.requires_grad_(False)
    model.G.requires_grad_(True)
    model.F.requires_grad_(True)
    if train_from == "layer4":
        model.backbone.layer4.requires_grad_(True)
    freeze_bn(model)


def trainable_parameters(model: nn.Module) -> list:
    return [p for p in model.parameters() if p.requires_grad]
