import os

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\BUSBRA"
# Local data không nằm trong repo.
# RunPod override qua config yaml: data.busbra_root: /workspace/data/BUSBRA

LABEL_MAP = {"benign": 0, "malignant": 1}

TRAIN_TRANSFORM = A.Compose(
    [
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ],
    additional_targets={"mask": "mask"},
)

EVAL_TRANSFORM = A.Compose(
    [
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ],
    additional_targets={"mask": "mask"},
)


class BUSBRADataset(Dataset):
    """
    BUS-BRA dataset — 1875 ảnh, 2 classes: benign(0) / malignant(1).
    Dùng làm cross-dataset eval set (không train).

    Cấu trúc thư mục:
        BUSBRA/
          Images/       <- bus_0001-l.png, bus_0001-r.png, ...
          Masks/        <- cùng tên file với Images/
          bus_data.csv  <- cột ID và Pathology (malignant/benign)
    """

    def __init__(self, root=DEFAULT_ROOT, transform=None):
        if not os.path.isdir(root) and os.path.isdir(DEFAULT_ROOT):
            root = DEFAULT_ROOT
        self.root = root
        self.transform = transform or EVAL_TRANSFORM
        self.samples = self._load_samples()
        print(f"[BUSBRADataset] Loaded {len(self.samples)} images from {root}")

    def _load_samples(self):
        csv_path = os.path.join(self.root, "bus_data.csv")
        img_dir = os.path.join(self.root, "Images")
        mask_dir = os.path.join(self.root, "Masks")

        df = pd.read_csv(csv_path)
        samples = []
        for _, row in df.iterrows():
            fname = row["ID"] + ".png"
            img_path = os.path.join(img_dir, fname)
            mask_path = os.path.join(mask_dir, fname)
            label = LABEL_MAP.get(row["Pathology"].strip().lower(), 0)
            if os.path.exists(img_path):
                samples.append(
                    {"image": img_path, "mask": mask_path, "label": label, "fname": fname}
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        image = np.array(Image.open(s["image"]).convert("RGB"))
        if os.path.exists(s["mask"]):
            mask = np.array(Image.open(s["mask"]).convert("L")) / 255.0
            mask = (mask > 0.5).astype(np.float32)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)

        aug = self.transform(image=image, mask=mask)
        out_mask = aug["mask"]
        if not isinstance(out_mask, torch.Tensor):
            out_mask = torch.tensor(out_mask, dtype=torch.float32)
        else:
            out_mask = out_mask.float()
        return (
            aug["image"],
            out_mask,
            torch.tensor(s["label"], dtype=torch.long),
        )
