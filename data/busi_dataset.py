import os
from typing import Dict, List, Optional

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\Dataset_BUSI_with_GT"

LABEL_MAP = {"benign": 0, "malignant": 1, "normal": 2}


def get_transforms(mode: str, image_size: int = 224) -> A.Compose:
    if mode == "train":
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
                A.GaussNoise(p=0.2),
                A.ElasticTransform(alpha=1, sigma=10, p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ],
            additional_targets={"mask": "mask"},
        )

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        additional_targets={"mask": "mask"},
    )


class BUSIDataset(Dataset):
    """
    BUSI dataset with stratified 70/10/20 split for train/val/test.
    """

    def __init__(
        self,
        root: str = DEFAULT_ROOT,
        mode: str = "train",
        image_size: int = 224,
        seed: int = 42,
    ):
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported mode={mode}. Use train|val|test.")

        root = self._resolve_root(root)
        self.root = root
        self.mode = mode
        self.transform = get_transforms(mode, image_size=image_size)

        all_samples = self._collect_all()
        self.samples = self._split(all_samples, mode=mode, seed=seed)

    @staticmethod
    def _resolve_root(root: str) -> str:
        if os.path.isdir(root):
            return root
        if os.path.isdir(DEFAULT_ROOT):
            return DEFAULT_ROOT
        raise FileNotFoundError(
            f"BUSI root not found: {root}. Also missing DEFAULT_ROOT={DEFAULT_ROOT}."
        )

    def _collect_all(self) -> List[Dict[str, Optional[str]]]:
        samples: List[Dict[str, Optional[str]]] = []
        for cls_name, label in LABEL_MAP.items():
            cls_dir = os.path.join(self.root, cls_name)
            if not os.path.isdir(cls_dir):
                continue

            # Images do not contain "_mask" in file name.
            for fname in sorted(os.listdir(cls_dir)):
                if not fname.lower().endswith(".png"):
                    continue
                if "_mask" in fname.lower():
                    continue

                image_path = os.path.join(cls_dir, fname)
                stem = os.path.splitext(fname)[0]
                mask_path = self._resolve_mask_path(cls_dir, stem)
                samples.append({"image": image_path, "mask": mask_path, "label": label})

        if not samples:
            raise RuntimeError(f"No BUSI samples were found under: {self.root}")
        return samples

    @staticmethod
    def _resolve_mask_path(cls_dir: str, stem: str) -> Optional[str]:
        # Prefer canonical *_mask.png, fallback to *_mask_1.png ... sorted.
        canonical = os.path.join(cls_dir, f"{stem}_mask.png")
        if os.path.exists(canonical):
            return canonical

        candidates = [
            os.path.join(cls_dir, f)
            for f in os.listdir(cls_dir)
            if f.startswith(f"{stem}_mask") and f.lower().endswith(".png")
        ]
        if not candidates:
            return None
        return sorted(candidates)[0]

    @staticmethod
    def _split(
        samples: List[Dict[str, Optional[str]]], mode: str, seed: int
    ) -> List[Dict[str, Optional[str]]]:
        idx = np.arange(len(samples))
        labels = np.array([s["label"] for s in samples])

        # 70/30 split, then 1/3 of the 30% for val => 70/10/20 total.
        train_idx, tmp_idx = train_test_split(
            idx, test_size=0.30, random_state=seed, stratify=labels
        )
        tmp_labels = labels[tmp_idx]
        val_idx, test_idx = train_test_split(
            tmp_idx, test_size=2.0 / 3.0, random_state=seed, stratify=tmp_labels
        )

        if mode == "train":
            selected = train_idx
        elif mode == "val":
            selected = val_idx
        else:
            selected = test_idx
        return [samples[int(i)] for i in selected]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = np.array(Image.open(sample["image"]).convert("RGB"))

        if sample["mask"] and os.path.exists(sample["mask"]):
            mask = np.array(Image.open(sample["mask"]).convert("L"), dtype=np.float32)
            mask = (mask / 255.0 > 0.5).astype(np.float32)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)

        aug = self.transform(image=image, mask=mask)
        out_mask = aug["mask"]
        if not isinstance(out_mask, torch.Tensor):
            out_mask = torch.tensor(out_mask, dtype=torch.float32)
        else:
            out_mask = out_mask.float()

        return aug["image"], out_mask, torch.tensor(sample["label"], dtype=torch.long)
