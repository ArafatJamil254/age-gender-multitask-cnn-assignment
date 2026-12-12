import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def parse_filename(filename):
    """Read age and gender from a UTKFace filename.

    UTKFace filenames look like: 25_0_2_20170116174525125.jpg.chip.jpg
    The parts are age_gender_ethnicity_timestamp, so 25 is the age
    and 0 is the gender (0 = male, 1 = female). I do not use the
    ethnicity part in this project.

    Returns (age, gender), or None if the name does not follow the
    format. A few files in some copies of the dataset are named
    differently, so it is safer to skip those than to crash.
    """
    parts = filename.split('_')
    if len(parts) < 3:
        return None
    try:
        age = int(parts[0])
        gender = int(parts[1])
    except ValueError:
        return None
    if age < 0 or age > 116:
        return None
    if gender not in (0, 1):
        return None
    return age, gender


# Same transforms as my assignment: training images get small random
# changes so the model does not memorise them, validation images are
# only resized.
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


class UTKFaceDataset(Dataset):
    """Face images with two labels each: age and gender.

    The age is divided by 100 before training. Ages go up to 116, and
    MSE loss on raw ages gives very large numbers at the start, which
    makes training unstable. Dividing by 100 keeps the age target in
    roughly the same range as the gender loss. To get years back,
    multiply the prediction by 100.
    """

    def __init__(self, folder, file_list, transform=None):
        self.folder = folder
        self.transform = transform
        self.samples = []
        skipped = 0
        for filename in file_list:
            label = parse_filename(filename)
            if label is None:
                skipped += 1
                continue
            self.samples.append((filename, label[0], label[1]))
        if skipped > 0:
            print(f'Skipped {skipped} files with unexpected names')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        filename, age, gender = self.samples[index]
        image = Image.open(os.path.join(self.folder, filename)).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        age = torch.tensor([age / 100.0], dtype=torch.float32)
        gender = torch.tensor(gender, dtype=torch.long)
        return image, age, gender
