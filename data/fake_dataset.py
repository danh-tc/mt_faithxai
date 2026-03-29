import torch
from torch.utils.data import Dataset


class FakeDataset(Dataset):
    """10 ảnh giả để test pipeline — không cần data thật, chạy trên CPU."""

    def __init__(self, n=10, num_classes=3, image_size=224):
        self.n = n
        self.num_classes = num_classes
        self.image_size = image_size

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        image = torch.randn(3, self.image_size, self.image_size)
        mask = torch.zeros(self.image_size, self.image_size)
        label = i % self.num_classes  # 0=benign, 1=malignant, 2=normal
        return image, mask, torch.tensor(label, dtype=torch.long)
