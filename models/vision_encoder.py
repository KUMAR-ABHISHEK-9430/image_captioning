import torch
from torch import nn
from transformers import ViTModel

VIT_MEAN = (0.5, 0.5, 0.5)  # google/vit-* checkpoints normalize to [-1, 1]
VIT_STD = (0.5, 0.5, 0.5)


class ViTEncoder(nn.Module):
    """ViT-B/16 -> token features (B, 1 + 196, 768); index 0 is CLS."""

    def __init__(self, name: str, layer: int = -1, freeze: bool = True, add_pooling_layer=False):
        super().__init__()
        self.vit = ViTModel.from_pretrained(name, add_pooling_layer=add_pooling_layer)
        self.layer = layer
        self.dim = self.vit.config.hidden_size
        self.register_buffer("mean", torch.tensor(VIT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(VIT_STD).view(1, 3, 1, 1), persistent=False)
        if freeze:
            self.freeze()

    def freeze(self):
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()

    def unfreeze_last(self, n_blocks: int):
        """Unfreeze the last n transformer blocks and the final LayerNorm."""
        blocks = self.vit.layers if hasattr(self.vit, "layers") else self.vit.encoder.layer  # transformers 5 vs 4
        for blk in blocks[-n_blocks:]:
            blk.requires_grad_(True)
        self.vit.layernorm.requires_grad_(True)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: uint8 (B, 3, H, W) or already-normalized float."""
        if pixels.dtype == torch.uint8:
            pixels = (pixels.float() / 255 - self.mean) / self.std
        if self.layer == -1:
            return self.vit(pixel_values=pixels).last_hidden_state
        # intermediate blocks skip the final LayerNorm; normalize without affine params for comparable scale
        h = self.vit(pixel_values=pixels, output_hidden_states=True).hidden_states[self.layer]
        return torch.nn.functional.layer_norm(h, h.shape[-1:])
