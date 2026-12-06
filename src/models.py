"""Modelos (rol B).

ResNet-50 preentrenada en ImageNet (IMAGENET1K_V2), congelada hasta layer3,
con las capas congeladas en modo eval (BatchNorm sin actualizar).
Se entrenan layer4, las subredes G y F (GDA) y la cabeza de clasificación.

Estructura del modelo:

    imagen [B, 3, 224, 224]
      -> backbone (conv1 ... layer3 congeladas, layer4 entrenable)
      -> avgpool -> features [B, 2048]                 = model.features(x)
      -> (solo si gf=True) G: 2048 -> 512 -> F: 512 -> 256
      -> cabeza lineal -> logits [B, num_classes]      = model.classify(f)

model(x) equivale a model.classify(model.features(x)).
"""
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

# Capas de la ResNet-50 que se congelan (no se entrenan y sus BatchNorm van en eval).
FROZEN_LAYERS = ("conv1", "bn1", "layer1", "layer2", "layer3")

FEAT_DIM = 2048   # salida del avgpool de la ResNet-50
G_DIM = 512       # salida de G (características generales, GDA)
F_DIM = 256       # salida de F (características específicas, GDA)


def _mlp(in_dim: int, out_dim: int, dropout: float = 0.5) -> nn.Sequential:
    """Bloque lineal + ReLU + dropout. Sin BatchNorm para no mezclar estadísticas de los dos dominios."""
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))


class GlaucomaNet(nn.Module):
    """ResNet-50 + (opcionalmente) G y F + cabeza lineal."""

    def __init__(self, num_classes: int = 2, gf: bool = False, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = resnet50(weights=weights)
        resnet.fc = nn.Identity()          # quitamos la cabeza de 1000 clases de ImageNet
        self.backbone = resnet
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

        # Congelar conv1 ... layer3: sus pesos no reciben gradiente.
        for name in FROZEN_LAYERS:
            for param in getattr(self.backbone, name).parameters():
                param.requires_grad = False

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Características de la ResNet-50 tras el avgpool: [B, 2048]."""
        return self.backbone(x)

    def general(self, f: torch.Tensor) -> torch.Tensor:
        """Salida de G (características generales). Con gf=False devuelve f tal cual."""
        return self.G(f)

    def classify(self, f: torch.Tensor) -> torch.Tensor:
        """De características [B, 2048] a logits [B, num_classes], pasando por G y F si existen."""
        return self.head(self.F(self.G(f)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.features(x))


def build_model(num_classes: int = 2, gf: bool = False, pretrained: bool = True) -> nn.Module:
    """ResNet-50 ImageNet (IMAGENET1K_V2) congelada hasta layer3.
    gf=True añade las subredes G y F de GDA.
    model.features(x) -> [B, 2048]; model.classify(f) -> logits [B, num_classes]; model(x) -> logits.
    pretrained=False solo sirve para pruebas sin conexión (pesos aleatorios)."""
    model = GlaucomaNet(num_classes=num_classes, gf=gf, pretrained=pretrained)
    freeze_bn(model)
    return model


def freeze_bn(model: nn.Module) -> None:
    """Pone en eval() las BatchNorm de las capas congeladas. Se llama después de cada model.train().

    model.train() vuelve a poner todas las capas en modo entrenamiento, y una BatchNorm en ese modo
    actualiza su media y varianza con cada lote aunque sus pesos estén congelados. Si los lotes
    mezclan GLEAM y GAMMA, esas estadísticas acabarían siendo una mezcla de los dos dominios.
    """
    backbone = model.backbone if hasattr(model, "backbone") else model
    for name in FROZEN_LAYERS:
        for module in getattr(backbone, name).modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


def trainable_parameters(model: nn.Module) -> list:
    """Parámetros que sí se entrenan (layer4, G, F y cabeza), para pasárselos al optimizador."""
    return [p for p in model.parameters() if p.requires_grad]
