"""Grad-CAM (Selvaraju et al., 2017) untuk menjelaskan prediksi model CNN."""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self.h1 = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:  # aman bila model dipanggil di bawah torch.no_grad()
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W). Kembalikan (heatmap HxW dalam [0,1], kelas, probabilitas)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        out = self.model(x)
        prob = out.softmax(1)[0]
        c = int(prob.argmax()) if class_idx is None else class_idx
        self.model.zero_grad(set_to_none=True)
        out[0, c].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), c, float(prob[c].detach())

    def remove(self):
        self.h1.remove()


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Tumpuk heatmap (colormap jet) ke gambar RGB uint8 berukuran sama."""
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    return (img_rgb.astype(np.float32) * (1 - alpha) + heat * alpha).clip(0, 255).astype(np.uint8)
