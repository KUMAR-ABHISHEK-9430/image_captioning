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
        if freeze:
            self.freeze()

    def freeze(self):
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()

    def unfreeze_last(self, n_blocks: int):
        """Unfreeze the last n transformer blocks and the final LayerNorm."""
        for blk in self.vit.encoder.layer[-n_blocks:]:
            blk.requires_grad_(True)
        self.vit.layernorm.requires_grad_(True)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if self.layer == -1:
            return self.vit(pixel_values=pixels).last_hidden_state
        # intermediate blocks are pre-LayerNorm; caller decides how to normalize
        return self.vit(pixel_values=pixels, output_hidden_states=True).hidden_states[self.layer]
