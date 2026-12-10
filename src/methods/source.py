import torch.nn.functional as F


def step(model, batch_src, batch_tgt, p, cfg):
    x_s, y_s = batch_src
    loss = F.cross_entropy(model(x_s), y_s)
    return loss, {"Lc": loss.item()}
