import torch
import torch.nn as nn
import timm


class SwinEncoder(nn.Module):
    """
    Swin-T encoder, trả về 4 feature maps để dùng skip connections.
    Output shapes (batch=1, image=224x224):
        F1: [B, 96,  56, 56]
        F2: [B, 192, 28, 28]
        F3: [B, 384, 14, 14]
        F4: [B, 768,  7,  7]
    """
    def __init__(self, pretrained=True):
        super().__init__()
        self.model = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            features_only=True,
        )

    def forward(self, x):
        features = self.model(x)  # list of 4 tensors
        # timm trả về [B, H, W, C] → chuyển sang [B, C, H, W]
        return [f.permute(0, 3, 1, 2).contiguous() for f in features]
