import os
import random
from os import listdir
from os.path import join

import numpy as np
import torch
import torch.utils.data as data
from torchvision import transforms as t

from data.util import is_image_file, load_img


class _PairedFolderDataset(data.Dataset):
    """
    Base paired low/normal dataset that caches sorted file lists at init time
    and uses the true dataset length dynamically (fixing hardcoded 685 vs. 689
    in LOLv2-Real and preventing unsorted os.listdir mismatches on Linux/ext4).
    """

    def __init__(self, data_dir: str, low_subdir: str, high_subdir: str, transform=None):
        super(_PairedFolderDataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.norm = t.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        low_dir = join(data_dir, low_subdir)
        high_dir = join(data_dir, high_subdir)

        self.low_filenames = sorted(
            [join(low_dir, x) for x in listdir(low_dir) if is_image_file(x)]
        )
        self.high_filenames = sorted(
            [join(high_dir, x) for x in listdir(high_dir) if is_image_file(x)]
        )

        if len(self.low_filenames) != len(self.high_filenames):
            raise ValueError(
                f"Mismatched paired counts in '{data_dir}': "
                f"{len(self.low_filenames)} low vs. {len(self.high_filenames)} high."
            )

    def __getitem__(self, index: int):
        low_path = self.low_filenames[index]
        high_path = self.high_filenames[index]

        im1 = load_img(low_path)
        im2 = load_img(high_path)
        _, file1 = os.path.split(low_path)
        _, file2 = os.path.split(high_path)

        seed = random.randint(1, 1000000)
        seed = int(np.random.randint(seed))
        if self.transform:
            random.seed(seed)
            torch.manual_seed(seed)
            im1 = self.transform(im1)
            random.seed(seed)
            torch.manual_seed(seed)
            im2 = self.transform(im2)

        return im1, im2, file1, file2

    def __len__(self) -> int:
        return len(self.low_filenames)


class LOLDatasetFromFolder(_PairedFolderDataset):
    """LOLv1 paired dataset (485 training pairs)."""

    def __init__(self, data_dir: str, transform=None):
        super().__init__(data_dir, low_subdir='low', high_subdir='high', transform=transform)


class LOLv2DatasetFromFolder(_PairedFolderDataset):
    """LOLv2-Real paired dataset (all 689 training pairs)."""

    def __init__(self, data_dir: str, transform=None):
        super().__init__(data_dir, low_subdir='Input', high_subdir='GT', transform=transform)


class LOLv2SynDatasetFromFolder(_PairedFolderDataset):
    """LOLv2-Synthetic paired dataset (900 training pairs)."""

    def __init__(self, data_dir: str, transform=None):
        super().__init__(data_dir, low_subdir='Input', high_subdir='GT', transform=transform)
