"""Dataset, pra-pemrosesan, augmentasi, dan loader.

Agar pelatihan cepat di laptop (GTX 1650, Windows), seluruh gambar di-cache sekali ke
RAM sebagai uint8 256x256 (resize sisi pendek 256 + center crop), lalu augmentasi
dikerjakan per-sampel langsung di GPU:

* Training (augmentasi) : random resized crop (skala area 0,6-1,0; rasio 0,8-1,25) +
  rotasi +-20 derajat + flip horizontal & vertikal (digabung dalam satu transformasi
  affine), lalu color jitter (brightness, contrast, saturation masing-masing +-20%),
  output 224x224.
* Training tanpa augmentasi & evaluasi : center crop 224x224.
* Normalisasi mean/std ImageNet untuk semua model.

Untuk inferensi gambar tunggal (prototipe) dipakai `preprocess_pil`, yang setara
dengan pipeline evaluasi.
"""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import CLASS_ID, DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, SPLITS_CSV

CACHE_SIZE = 256
CACHE_FILE = DATA_DIR / f"cache_{CACHE_SIZE}.npy"

_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def square_resize(img: Image.Image, size: int = CACHE_SIZE) -> Image.Image:
    """Resize sisi pendek ke `size`, lalu center crop persegi `size` x `size`."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def load_splits() -> pd.DataFrame:
    return pd.read_csv(SPLITS_CSV)


_CACHE = None


def build_cache(df: pd.DataFrame | None = None) -> np.ndarray:
    """Baca semua gambar sekali dan simpan sebagai array uint8 (N, 256, 256, 3)."""
    global _CACHE
    df = load_splits() if df is None else df
    if _CACHE is not None and len(_CACHE) == len(df):
        return _CACHE
    if CACHE_FILE.exists():
        if np.load(CACHE_FILE, mmap_mode="r").shape[0] == len(df):
            _CACHE = np.load(CACHE_FILE)  # muat penuh ke RAM (±1,6 GB), bukan memory-map dari disk
            return _CACHE
    arr = np.empty((len(df), CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    for i, p in enumerate(df["path"]):
        arr[i] = np.asarray(square_resize(Image.open(DATA_DIR / p)))
    np.save(CACHE_FILE, arr)
    _CACHE = arr
    return arr


def normalize(x: torch.Tensor) -> torch.Tensor:
    """x float [0,1] (B,3,H,W) -> dinormalisasi ImageNet."""
    # .contiguous(): hasil center crop berupa view non-contiguous yang membuat cuDNN sangat lambat
    return ((x - _MEAN.to(x.device)) / _STD.to(x.device)).contiguous()


def center_crop(x: torch.Tensor, size: int = IMG_SIZE) -> torch.Tensor:
    h, w = x.shape[-2:]
    t, l = (h - size) // 2, (w - size) // 2
    return x[..., t:t + size, l:l + size]


def gpu_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Augmentasi per-sampel di GPU. x: float [0,1] (B,3,256,256) -> (B,3,224,224)."""
    b, dev = x.shape[0], x.device
    rnd = lambda *s: torch.rand(*s, generator=gen, device=dev)
    # random resized crop: skala area & rasio aspek
    area = 0.6 + 0.4 * rnd(b)
    logr = math.log(0.8) + (math.log(1.25) - math.log(0.8)) * rnd(b)
    ratio = torch.exp(logr)
    cw = torch.sqrt(area * ratio).clamp(max=1.0)
    ch = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = (1 - cw) * (2 * rnd(b) - 1)
    cy = (1 - ch) * (2 * rnd(b) - 1)
    # rotasi +-20 derajat dan flip
    ang = (2 * rnd(b) - 1) * math.radians(20)
    fx = torch.where(rnd(b) < 0.5, -1.0, 1.0)
    fy = torch.where(rnd(b) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos * cw * fx, -sin * ch * fy, cx], 1),
        torch.stack([sin * cw * fx, cos * ch * fy, cy], 1),
    ], 1)
    grid = F.affine_grid(theta, (b, 3, IMG_SIZE, IMG_SIZE), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # color jitter
    f = lambda: (0.8 + 0.4 * rnd(b)).view(b, 1, 1, 1)
    x = x * f()  # brightness
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    m = gray.mean((2, 3), keepdim=True)
    x = (x - m) * f() + m  # contrast
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = gray + (x - gray) * f()  # saturation
    return x.clamp(0, 1)


class GPULoader:
    """Iterator batch dari cache RAM; augmentasi & normalisasi dilakukan di GPU."""

    def __init__(self, images: np.ndarray, index: np.ndarray, labels: np.ndarray, batch_size: int,
                 train: bool, augment: bool, device, seed: int = 42):
        # Semua loader berbagi SATU array cache (tanpa salinan) agar hemat RAM;
        # loader hanya menyimpan indeks baris miliknya.
        self.images = torch.from_numpy(images)  # (N_total,256,256,3) uint8, CPU, berbagi memori
        self.index = torch.as_tensor(index, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.bs, self.train, self.augment, self.device = batch_size, train, augment, device
        self.n = len(self.labels)
        self.cpu_gen = torch.Generator().manual_seed(seed)
        self.gpu_gen = torch.Generator(device=device).manual_seed(seed)

    def __len__(self):
        return self.n // self.bs if self.train else math.ceil(self.n / self.bs)

    def __iter__(self):
        idx = torch.randperm(self.n, generator=self.cpu_gen) if self.train else torch.arange(self.n)
        for k in range(len(self)):
            j = idx[k * self.bs:(k + 1) * self.bs]
            x = self.images[self.index[j]].to(self.device).permute(0, 3, 1, 2).float() / 255
            x = gpu_augment(x, self.gpu_gen) if (self.train and self.augment) else center_crop(x)
            yield normalize(x), self.labels[j].to(self.device)


def make_loaders(batch_size: int = 32, augment: bool = True, seed: int = 42, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_splits()
    images = build_cache(df)
    labels = df["label"].map(CLASS_ID).to_numpy()
    out = []
    for split in ["train", "val", "test"]:
        idx = np.flatnonzero((df["split"] == split).to_numpy())
        out.append(GPULoader(images, idx, labels[idx], batch_size, split == "train", augment, device, seed))
    return tuple(out)


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """Pra-pemrosesan satu gambar untuk inferensi (setara pipeline evaluasi). -> (1,3,224,224)"""
    x = torch.from_numpy(np.array(square_resize(img))).permute(2, 0, 1).float().unsqueeze(0) / 255
    return normalize(center_crop(x))
