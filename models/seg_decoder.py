import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """Soft attention gate — lọc skip connection."""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(F.relu(g1 + x1, inplace=True))
        return x * psi


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_attention=True):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attn = AttentionGate(in_ch, skip_ch, out_ch // 2) if use_attention else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        if isinstance(self.attn, AttentionGate):
            skip = self.attn(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SegDecoder(nn.Module):
    """
    4-block decoder với skip connections từ Swin-T encoder.
    Input:  F4 [B,768,7,7]  + F3 [B,384,14,14] + F2 [B,192,28,28] + F1 [B,96,56,56]
    Output: seg_map [B,1,224,224] (sigmoid applied)
    """
    def __init__(self, use_attention=True):
        super().__init__()
        self.block1 = DecoderBlock(768, 384, 384, use_attention)
        self.block2 = DecoderBlock(384, 192, 192, use_attention)
        self.block3 = DecoderBlock(192,  96,  96, use_attention)
        # block4: upsample 56→112, no skip
        self.block4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(96, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(48, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        F1, F2, F3, F4 = features
        x = self.block1(F4, F3)
        x = self.block2(x,  F2)
        x = self.block3(x,  F1)
        x = self.block4(x)
        return self.head(x)   # [B, 1, 224, 224]
