"""Siapkan dataset: ekstrak 10 kelas, buang duplikat, resize, dan buat split train/val/test.

Pemakaian:
    python scripts/prepare_data.py --zip path/ke/garbage_classification.zip

Hasil:
    data/images/<kelas>/<file>.jpg   (sisi terpendek 256 px, JPEG q=90)
    data/splits.csv                  (path, label, split, group)
    data/dedup_report.csv            (berkas yang dibuang karena duplikat persis)
"""
import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "green-glass",
    "metal", "paper", "plastic", "trash", "white-glass",
]  # clothes & shoes sengaja tidak dipakai (bukan komoditas utama bank sampah)
SHORT_SIDE = 256
SEED = 42


def dhash(img: Image.Image, size: int = 8) -> int:
    """Difference hash 64-bit untuk mendeteksi gambar yang nyaris identik."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


HAMMING_MAX = 4


def near_duplicate_groups(df: pd.DataFrame) -> np.ndarray:
    """Union-find di dalam tiap kelas berdasarkan jarak Hamming dHash."""
    parent = np.arange(len(df))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = df["dhash"].to_numpy(dtype=np.uint64)
    for _, idx in df.groupby("label").indices.items():
        h = hashes[idx]
        bits = np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1)  # (n, 64)
        dist = (bits[:, None, :] != bits[None, :, :]).sum(-1)
        ii, jj = np.where(np.triu(dist <= HAMMING_MAX, k=1))
        for a, b in zip(idx[ii], idx[jj]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(i) for i in range(len(df))])
    return pd.factorize(roots)[0]


def resize_short(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    s = short / min(w, h)
    if s >= 1:  # jangan perbesar gambar kecil
        return img
    return img.resize((round(w * s), round(h * s)), Image.BICUBIC)


def main(zip_path: Path):
    out_dir = ROOT / "data" / "images"
    rows, dropped, seen_md5 = [], [], {}
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if not n.endswith("/"))
        for n in names:
            parts = n.split("/")
            if len(parts) < 3 or parts[-2] not in CLASSES:
                continue
            label, fname = parts[-2], parts[-1]
            raw = z.read(n)
            md5 = hashlib.md5(raw).hexdigest()
            if md5 in seen_md5:
                dropped.append({"file": n, "duplicate_of": seen_md5[md5]})
                continue
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as e:  # berkas rusak
                dropped.append({"file": n, "duplicate_of": f"CORRUPT: {e}"})
                continue
            seen_md5[md5] = n
            img = resize_short(img, SHORT_SIDE)
            dst = out_dir / label / (Path(fname).stem + ".jpg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, "JPEG", quality=90)
            rows.append({"path": dst.relative_to(ROOT / "data").as_posix(), "label": label,
                         "dhash": dhash(img), "width": img.size[0], "height": img.size[1]})

    df = pd.DataFrame(rows)
    # Kelompokkan gambar near-duplicate (jarak Hamming dHash <= HAMMING_MAX) agar
    # selalu berada di split yang sama -> mencegah kebocoran data train ke test.
    df["group"] = near_duplicate_groups(df)
    n_multi = (df.groupby("group").size() > 1).sum()
    print(f"Kelompok near-duplicate (>1 anggota): {n_multi}")
    df["split"] = "train"
    sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    _, test_idx = next(sgk.split(df, df["label"], df["group"]))
    df.loc[df.index[test_idx], "split"] = "test"
    rest = df[df["split"] == "train"]
    sgk2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    _, val_idx = next(sgk2.split(rest, rest["label"], rest["group"]))
    df.loc[rest.index[val_idx], "split"] = "val"

    df[["path", "label", "split", "group", "width", "height"]].to_csv(ROOT / "data" / "splits.csv", index=False)
    pd.DataFrame(dropped).to_csv(ROOT / "data" / "dedup_report.csv", index=False)
    print(f"Tersimpan {len(df)} gambar, dibuang {len(dropped)} duplikat/rusak")
    print(pd.crosstab(df["label"], df["split"], margins=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    main(ap.parse_args().zip)
