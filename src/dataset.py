import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, image_size=128):
        self.root_dir = root_dir
        self.image_paths = []

        valid_ext = (".jpg", ".jpeg", ".png", ".webp")

        for filename in os.listdir(root_dir):
            if filename.lower().endswith(valid_ext):
                self.image_paths.append(
                    os.path.join(root_dir, filename)
                )

        if len(self.image_paths) == 0:
            raise ValueError(f"Nema slika u folderu: {root_dir}")

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]

        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        return image