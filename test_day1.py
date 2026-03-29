"""
test_day1.py — Smoke test cho Ngày 1.
Chạy từ mt_faithxai/:
    python test_day1.py
"""
from torch.utils.data import DataLoader

from data.fake_dataset import FakeDataset
from data.busbra_dataset import BUSBRADataset


def test_fake_dataset():
    fake = FakeDataset(n=10)
    assert len(fake) == 10

    img, mask, label = fake[0]
    assert img.shape == (3, 224, 224), f"Expected (3,224,224), got {img.shape}"
    assert mask.shape == (224, 224),   f"Expected (224,224), got {mask.shape}"
    assert label.item() in [0, 1, 2]

    loader = DataLoader(fake, batch_size=4)
    imgs, masks, labels = next(iter(loader))
    assert imgs.shape  == (4, 3, 224, 224)
    assert masks.shape == (4, 224, 224)
    assert labels.shape == (4,)

    print("FakeDataset OK:")
    print(f"  image={img.shape}, mask={mask.shape}, label={label.item()}")


def test_busbra_dataset():
    ds = BUSBRADataset()
    assert len(ds) == 1875, f"Expected 1875, got {len(ds)}"

    img, mask, label = ds[0]
    assert img.shape  == (3, 224, 224), f"Expected (3,224,224), got {img.shape}"
    assert mask.shape == (224, 224),    f"Expected (224,224), got {mask.shape}"
    assert label.item() in [0, 1],      f"Expected 0 or 1, got {label.item()}"
    assert mask.min() >= 0.0 and mask.max() <= 1.0

    # Kiểm tra cả 2 classes đều có trong dataset
    labels = [ds.samples[i]["label"] for i in range(len(ds))]
    assert 0 in labels, "Missing benign class"
    assert 1 in labels, "Missing malignant class"

    print(f"BUSBRADataset OK: {len(ds)} samples")
    print(f"  image={img.shape}, mask={mask.shape}, label={label.item()}")
    print(f"  benign={labels.count(0)}, malignant={labels.count(1)}")


if __name__ == "__main__":
    print("=" * 50)
    print("DAY 1 SMOKE TEST")
    print("=" * 50)

    print("\n[1/2] FakeDataset...")
    test_fake_dataset()

    print("\n[2/2] BUSBRADataset...")
    test_busbra_dataset()

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED — Ngay 1 done!")
    print("=" * 50)
