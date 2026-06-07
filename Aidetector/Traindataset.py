#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from utils import data_augment

GENIMAGE = {
    "imagenet_ai_0419_biggan": ("BigGAN", "gan"),
    "imagenet_ai_0508_adm": ("ADM", "pixel"),
    "imagenet_glide": ("GLIDE", "pixel"),
    "imagenet_ai_0419_vqdm": ("VQDM", "vq"),
    "imagenet_ai_0424_sdv5": ("SDv1.5", "kl"),
    "imagenet_ai_0424_wukong": ("Wukong", "kl"),
    "imagenet_midjourney": ("MJ", "unknown"),
}

class GenImageTrainDataset(Dataset):
    def __init__(
        self,
        root="GenImage",
        split="train",
        gen_keys=None,
        n_per_class_per_gen=None,
        transform=None,
        seed=0,
        aug_config=None,
    ):
        assert split in ["train", "val"]

        self.root = root
        self.split = split
        self.transform = transform
        self.aug_config = aug_config

        if gen_keys is None:
            gen_keys = list(GENIMAGE.keys())

        rng = random.Random(seed)
        self.items = []

        for gfolder in gen_keys:
            base = os.path.join(root, gfolder, split)

            real_dir = os.path.join(base, "nature")
            fake_dir = os.path.join(base, "ai")

            if not os.path.isdir(real_dir):
                raise FileNotFoundError(f"Missing folder: {real_dir}")
            if not os.path.isdir(fake_dir):
                raise FileNotFoundError(f"Missing folder: {fake_dir}")

            real_files = [
                os.path.join(real_dir, f)
                for f in os.listdir(real_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            ]

            fake_files = [
                os.path.join(fake_dir, f)
                for f in os.listdir(fake_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            ]

            rng.shuffle(real_files)
            rng.shuffle(fake_files)

            if n_per_class_per_gen is not None:
                real_files = real_files[:n_per_class_per_gen]
                fake_files = fake_files[:n_per_class_per_gen]

            self.items.extend([(p, 0, gfolder) for p in real_files])
            self.items.extend([(p, 1, gfolder) for p in fake_files])

        rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y, gfolder = self.items[i]

        img = Image.open(p).convert("RGB")

        if self.aug_config is not None:
            img = data_augment(img, self.aug_config)

        if self.transform is not None:
            img = self.transform(img)

        return img, y
    
class GenImageFusionTrainDataset(Dataset):
    def __init__(self, base_dataset, sem_transform, art_transform):
        self.base = base_dataset
        self.sem_transform = sem_transform
        self.art_transform = art_transform

    def __len__(self):
        return len(self.base.items)

    def __getitem__(self, i):
        p, y, gfolder = self.base.items[i]

        img = Image.open(p).convert("RGB")

        if self.base.aug_config is not None:
            img = data_augment(img, self.base.aug_config)

        sem_img = self.sem_transform(img)
        art_img = self.art_transform(img)

        return sem_img, art_img, y

