import torch
from models.mt_faithxai import MTFaithXAI
from losses.conditional_loss import ConditionalLoss

model   = MTFaithXAI(num_classes=3, pretrained=False)
loss_fn = ConditionalLoss(lambda1=0.5, lambda2=0.5)

B      = 2
images = torch.randn(B, 3, 224, 224)
labels = torch.tensor([0, 2])           # 1 benign, 1 normal
masks  = torch.zeros(B, 224, 224)
masks[0, 60:100, 60:100] = 1.0         # benign có mask

logits, seg_map = model(images)
print(f"logits:  {logits.shape}")       # [2, 3]
print(f"seg_map: {seg_map.shape}")      # [2, 1, 224, 224]

loss = loss_fn(logits, seg_map, labels, masks)
print(f"loss: {loss.item():.4f} (không NaN = OK)")
assert not torch.isnan(loss), "Loss is NaN!"
print("PASS: Model + Loss OK")
