"""Modelos (rol B).

ResNet-50 preentrenada en ImageNet (IMAGENET1K_V2), congelada hasta layer3,
con las capas congeladas en modo eval (BatchNorm sin actualizar).
Se entrenan layer4, las subredes G y F (GDA) y la cabeza de clasificación.
"""
