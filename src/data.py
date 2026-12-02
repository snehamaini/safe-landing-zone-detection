# loading the semantic drone dataset and turning its 24 classes into safe vs hazard
# (same steps as sections 1 to 4 of the notebook)
import os, glob, random
import numpy as np, pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

SEED = 42           # fixed seed so the split and results are repeatable
H, W = 384, 576     # 6000 x 4000 is way too big for a gpu, same 3:2 shape
IGN = 255           # label value the loss skips
SAFE = {'paved-area', 'dirt', 'grass', 'gravel'}
IGNORE = {'unlabeled', 'conflicting'}

# imagenet stats, since the encoder was pretrained on imagenet
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_data_dir(data_dir=None):
    # downloads the kaggle mirror unless you already have the data somewhere
    if data_dir:
        return data_dir
    import kagglehub
    return kagglehub.dataset_download('bulentsiyah/semantic-drone-dataset')


def find_dir(root, name):
    # finds the folder no matter how the zip is nested
    hits = [p for p in glob.glob(os.path.join(root, '**', name), recursive=True) if os.path.isdir(p)]
    assert hits, f'could not find {name} in {root}'
    return hits[0]


def build_lut(csv_path):
    # lookup table: old class id becomes 0 hazard, 1 safe, 255 ignore
    names = [n.strip().lower() for n in pd.read_csv(csv_path).iloc[:, 0]]  # row number = class id
    lut = np.zeros(256, dtype=np.uint8)
    for i, n in enumerate(names):
        lut[i] = IGN if n in IGNORE else (1 if n in SAFE else 0)
    return lut


def load_dataset(data_dir=None):
    # returns a list of (image, mask) pairs, already resized and relabeled
    root = get_data_dir(data_dir)
    img_dir = find_dir(root, 'original_images')
    mask_dir = find_dir(root, 'label_images_semantic')  # grayscale, pixel value = class id
    lut = build_lut(glob.glob(os.path.join(root, '**', 'class_dict*.csv'), recursive=True)[0])

    pairs = []
    for p in sorted(glob.glob(os.path.join(img_dir, '*.jpg'))):
        stem = os.path.splitext(os.path.basename(p))[0]
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(mask_dir, stem + '.png'), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)  # nearest so labels stay whole numbers
        pairs.append((img, lut[mask]))
    return pairs


def split_ids(n):
    # 80 / 10 / 10 train / val / test (320 / 40 / 40 for the full dataset)
    idx = np.random.permutation(n)
    k = max(1, round(0.1 * n))
    return idx[2 * k:], idx[k:2 * k], idx[:k]   # train, val, test


def to_tensor(img):
    # normalize and go from HWC to CHW for pytorch
    x = ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    return torch.from_numpy(x.copy())


class DroneData(Dataset):
    def __init__(self, pairs, ids, train=False):
        self.pairs, self.ids, self.train = pairs, ids, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img, mask = self.pairs[self.ids[k]]
        if self.train:  # flips = free extra data, top down photos still make sense flipped
            if random.random() < 0.5: img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5: img, mask = img[::-1], mask[::-1]
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64).copy())
