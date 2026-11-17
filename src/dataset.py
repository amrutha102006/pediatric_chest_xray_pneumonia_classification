
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.config import (
    FINAL_MANIFEST_PATH,
    CLASS_TO_IDX,
)

# ImageNet normalization for pretrained ResNet50
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ChestXrayDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image = Image.open(row["path"]).convert("RGB")
        label = CLASS_TO_IDX[row["class"]]

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(image_size=224):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, eval_transform


def get_dataloaders(batch_size=16, image_size=224, num_workers=2):

    df = pd.read_csv(FINAL_MANIFEST_PATH)

    train_df = df[df["corrected_split"] == "train"]
    val_df = df[df["corrected_split"] == "val"]
    test_df = df[df["corrected_split"] == "test"]

    train_transform, eval_transform = get_transforms(image_size)

    train_dataset = ChestXrayDataset(train_df, train_transform)
    val_dataset = ChestXrayDataset(val_df, eval_transform)
    test_dataset = ChestXrayDataset(test_df, eval_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
