"""Grad-CAM: where in the image does the classifier see a defect? (Stage 4)

The classifier of Stage 3b gives one number per image and no map. Grad-CAM (Selvaraju et al.,
"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017)
turns that number back into a heatmap:

1. Run the image forward and keep the feature maps A_k of one layer (k = 1..K channels).
2. Compute the gradient of the defect logit with respect to every value of those maps.
3. Each channel's weight is its mean gradient: how much the logit rises when that channel gets
   stronger anywhere in the image.
4. Map = ReLU(sum over k of weight_k * A_k), enlarged to the image size. The ReLU keeps only
   the places that push the logit *up* (towards "defect").

For ResNet's last stage the result has a plain meaning. layer4 goes straight into global average
pooling and the last linear layer, so logit = bias + sum_k w_k * mean(A_k). The gradient of the
logit with respect to A_k at any position is w_k / (number of positions), the same everywhere.
So the Grad-CAM value of a position is exactly that position's share of (logit - bias), with
negative shares cut to zero. The map is in logit units and can be compared between images.
That is why the maps are not rescaled to 0..1 per image: rescaling would make the weakest
signal of a good image look as hot as a real defect.
"""

import torch
import torch.nn.functional as F
from torch import nn

from inspection.features import to_imagenet_input


def cam_from_gradients(activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    """Grad-CAM maps (N, h, w) from a layer's feature maps and the gradients of the logit with
    respect to them (both (N, K, h, w)): ReLU(sum_k mean(gradient_k) * A_k)."""
    if activations.shape != gradients.shape or activations.dim() != 4:
        raise ValueError(f"expected two (N, K, h, w) tensors of the same shape, got "
                         f"{tuple(activations.shape)} and {tuple(gradients.shape)}")
    weights = gradients.mean(dim=(2, 3), keepdim=True)  # (N, K, 1, 1): one weight per channel
    return F.relu((weights * activations).sum(dim=1))


def grad_cam(model: nn.Module, images: torch.Tensor, device: torch.device, layer: str = "layer4",
             batch_size: int = 16, upsample: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Grad-CAM maps and defect logits for uint8 images (N, 3, H, W), both on the CPU.

    Returns maps (N, H, W), enlarged bilinearly like PatchCore's maps (or (N, h, w) at the
    layer's own size with upsample=False), and the logits (N,).

    The model stays in evaluation mode, so batch norm uses its stored averages and every image
    is computed independently of the others in its batch. Its weights are not changed and get
    no .grad: torch.autograd.grad only returns the gradients asked for.
    """
    modules = dict(model.named_modules())
    if layer not in modules or layer == "":
        raise ValueError(f"unknown layer {layer!r}")
    model.eval()
    captured: list[torch.Tensor] = []
    hook = modules[layer].register_forward_hook(lambda _module, _input, output: captured.append(output))
    maps, logits = [], []
    try:
        for start in range(0, len(images), batch_size):
            captured.clear()
            # The input needs a gradient path even when every weight is frozen, otherwise the
            # feature maps would not be part of the graph and had no gradient.
            x = to_imagenet_input(images[start:start + batch_size], device).requires_grad_(True)
            with torch.enable_grad():
                logit = model(x).squeeze(1)
                activations = captured[0]
                # Summing the logits is safe: each image's logit depends only on its own maps.
                (gradients,) = torch.autograd.grad(logit.sum(), activations)
            cam = cam_from_gradients(activations.detach(), gradients)
            if upsample:
                cam = F.interpolate(cam[:, None], size=images.shape[-2:], mode="bilinear",
                                    align_corners=False)[:, 0]
            maps.append(cam.cpu())
            logits.append(logit.detach().cpu())
    finally:
        hook.remove()
    return torch.cat(maps), torch.cat(logits)
