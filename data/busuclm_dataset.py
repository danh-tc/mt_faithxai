import os
from typing import Dict, List, Optional

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\BUSUCLM"
RAW_SUBDIR = os.path.join(
    "BUS-UCLM Breast ultrasound lesion segmentation dataset",
    "BUS-UCLM Breast ultrasound lesion segmentation dataset",
    "BUS-UCLM",
)
SEPARATED_SUBDIR = "bus_uclm_separated"

LABEL_MAP = {"benign": 0, "malign": 1, "normal": 2}

def _make_eval_transform(image_size: int = 224) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        additional_targets={"mask": "mask"},
    )


class BUSUCLMDataset(Dataset):
    """
    BUS-UCLM loader with two modes:
    - eval_xai: lesion-only subset (benign + malign) => expected 264 samples.
    - eval_all: full dataset => expected 683 samples.
    """

    def __init__(
        self,
        root: str = DEFAULT_ROOT,
        mode: str = "eval_xai",
        image_size: int = 224,
        transform: Optional[A.Compose] = None,
    ):
        if mode not in {"eval_xai", "eval_all"}:
            raise ValueError(f"Unsupported mode={mode}. Use eval_xai|eval_all.")
        self.root = self._resolve_root(root)
        self.mode = mode
        self.transform = transform or _make_eval_transform(image_size)
        self.samples = self._load_samples()

    @staticmethod
    def _resolve_root(root: str) -> str:
        if os.path.isdir(root):
            return root
        if os.path.isdir(DEFAULT_ROOT):
            return DEFAULT_ROOT
        raise FileNotFoundError(
            f"BUS-UCLM root not found: {root}. Also missing DEFAULT_ROOT={DEFAULT_ROOT}."
        )

    def _load_samples(self) -> List[Dict[str, Optional[str]]]:
        raw_image_dir = os.path.join(self.root, RAW_SUBDIR, "images")
        raw_mask_dir = os.path.join(self.root, RAW_SUBDIR, "masks")
        sep_root = os.path.join(self.root, SEPARATED_SUBDIR)

        fname_to_label: Dict[str, int] = {}
        for cls_name, label in LABEL_MAP.items():
            cls_dir = os.path.join(sep_root, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(".png"):
                    fname_to_label[fname] = label

        if not fname_to_label:
            raise RuntimeError(f"No BUS-UCLM labels found under: {sep_root}")

        samples: List[Dict[str, Optional[str]]] = []
        for fname in sorted(fname_to_label.keys()):
            label = fname_to_label[fname]
            if self.mode == "eval_xai" and label == LABEL_MAP["normal"]:
                continue

            image_path = os.path.join(raw_image_dir, fname)
            if not os.path.exists(image_path):
                continue

            # Normal images không có lesion mask — tránh filename collision
            # với mask directory (mask file cùng tên có thể thuộc ảnh khác).
            # Với lesion images, kiểm tra thêm size match để phát hiện collision.
            if label == LABEL_MAP["normal"]:
                mask_path = None
            else:
                candidate = os.path.join(raw_mask_dir, fname)
                if os.path.exists(candidate):
                    from PIL import Image as _Image
                    img_size = _Image.open(image_path).size
                    msk_size = _Image.open(candidate).size
                    mask_path = candidate if img_size == msk_size else None
                else:
                    mask_path = None

            samples.append(
                {
                    "image": image_path,
                    "mask": mask_path,
                    "label": label,
                    "fname": fname,
                }
            )

        if not samples:
            raise RuntimeError(
                f"No BUS-UCLM samples loaded from {self.root} with mode={self.mode}."
            )
        return samples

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
