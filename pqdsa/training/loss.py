import torch as t


def routing_loss(y, native, valid, labels, rank):
    with t.no_grad():
        count = valid.sum(1, keepdim=True).clamp_min(1)
        positive = labels.sum(1, keepdim=True).clamp_min(1)
        mu = (y * valid).sum(1, True) / count
        std = (((y - mu).square() * valid).sum(1, True) / count).sqrt().clamp_min(1.0)
        tau = mu + std * 1.25
        temp = std * 0.13
        for _ in range(8):
            pr = ((y - tau) / temp).sigmoid() * valid
            tau = tau + temp * (
                (pr.sum(1, True) - positive) / (pr * (1 - pr)).sum(1, True).clamp_min(0.1)
            ).clamp(-4, 4)
    logits = (y - tau) / temp
    loss = (
        ((t.nn.functional.softplus(logits) - labels * logits) * valid).sum(1) / positive.flatten()
    ).mean()

    def standard(z):
        centered = (z - (z * valid).sum(1, True) / count) * valid
        return centered / ((centered.square().sum(1, True) / count).clamp_min(1e-8)).sqrt()

    mse = ((standard(y) - standard(native)).square().sum(1, True) / count).mean()
    loss = mse + rank * loss
    return loss
