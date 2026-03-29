import torch
import torch.nn as nn
from .swin_encoder import SwinEncoder
from .seg_decoder import SegDecoder


class MTFaithXAI(nn.Module):
    """
    Multi-task model: classification + segmentation.
    forward() → (logits [B, num_classes], seg_map [B, 1, 224, 224])
    When use_decoder=False (Config A), seg_map is all-zeros (no decoder built).
    """
    def __init__(self, num_classes=3, pretrained=True, use_attention_gate=True,
                 use_decoder=True):
        super().__init__()
        self.use_decoder = use_decoder
        self.encoder = SwinEncoder(pretrained=pretrained)
        self.decoder = SegDecoder(use_attention=use_attention_gate) if use_decoder else None
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.encoder(x)                      # [F1, F2, F3, F4]
        if self.use_decoder:
            seg_map = self.decoder(features)            # [B, 1, 224, 224]
        else:
            seg_map = torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3],
                                  device=x.device)
        logits = self.cls_head(features[-1])            # [B, num_classes]
        return logits, seg_map
