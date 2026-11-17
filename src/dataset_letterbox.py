
import csv
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps

CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}


class LetterboxTransform:
    def __init__(self, image_size=224, fill=0):
        self.image_size = image_size
        self.fill = fill

    def __call__(self, image):
        image = image.convert("RGB")

        resized = ImageOps.contain(
            image,
            (self.image_size, self.image_size),
            method=Image.Resampling.BILINEAR
        )

        canvas = Image.new(
            "RGB",
            (self.image_size, self.image_size),
            (self.fill,) * 3
        )

        x = (self.image_size - resized.width) // 2
        y = (self.image_size - resized.height) // 2
        canvas.paste(resized, (x, y))

        return canvas


class LetterboxChestXrayDataset(Dataset):
    def __init__(self, records, image_size=224, training=False):
        self.records = records

        steps = [LetterboxTransform(image_size)]

        if training:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))

        steps.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = self.transform(image.convert("RGB"))

        label = CLASS_TO_IDX[record["class"]]
        return image, torch.tensor(label, dtype=torch.long)


def load_manifest(manifest_path):
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_dataloaders(
    manifest_path,
    batch_size=8,
    image_size=224,
    num_workers=0
):
    records = load_manifest(manifest_path)

    train_records = [r for r in records if r["corrected_split"] == "train"]
    val_records = [r for r in records if r["corrected_split"] == "val"]
    test_records = [r for r in records if r["corrected_split"] == "test"]

    train_dataset = LetterboxChestXrayDataset(
        train_records, image_size, training=True
    )
    val_dataset = LetterboxChestXrayDataset(
        val_records, image_size, training=False
    )
    test_dataset = LetterboxChestXrayDataset(
        test_records, image_size, training=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader
