import csv
from collections import Counter
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
from torchvision import transforms

import config


def part_dir(data_root: Path, name: str) -> Path:
    nested = data_root / name / name
    return nested if nested.is_dir() else data_root / name


def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def name_sum(rows: list[dict]) -> int:
    return sum(int(Path(row["file"]).stem) for row in rows)


def check_split(rows: list[dict]) -> dict:
    result = {}
    for part, expected in config.SPLIT_CONTROL.items():
        part_rows = [row for row in rows if row["part"] == part]
        got = (len(part_rows), name_sum(part_rows))
        result[part] = {"count": got[0], "name_sum": got[1], "matches": got == expected}
        print(f"{part:<6} {got[0]:>5} зображень, сума імен {fmt(got[1]):>12}, "
              f"контроль {expected[0]} / {fmt(expected[1])} -> {'так' if got == expected else 'НІ'}")
    if not all(r["matches"] for r in result.values()):
        raise SystemExit("Поділ не збігається з контролем: виправте split.csv у ЛР3")
    return result


def calibration_rows(rows: list[dict]) -> list[dict]:
    train = sorted((row for row in rows if row["part"] == "train"), key=lambda row: row["file"])
    idx = np.random.default_rng(config.CALIB_SEED).permutation(len(train))[:config.CALIB_SIZE]
    return [train[i] for i in idx]


def check_calibration(rows: list[dict]) -> dict:
    counts = Counter(row["label"] for row in rows)
    result = {
        "count": len(rows),
        "name_sum": name_sum(rows),
        "per_class": {label: counts[label] for label in config.CLASSES},
    }
    matches = result == config.CALIB_CONTROL
    print(f"Калібрувальна вибірка: {result['count']} зображень, сума імен {fmt(result['name_sum'])}")
    print("За класами: " + ", ".join(f"{k} {v}" for k, v in result["per_class"].items()))
    print(f"Збігається з контролем: {'так' if matches else 'НІ'}")
    if not matches:
        raise SystemExit("Калібрувальна вибірка не збігається з контролем")
    return {**result, "matches": matches}


def make_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def load_images(rows: list[dict], data_root: Path, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    transform = make_transform(img_size)
    images = np.empty((len(rows), 3, img_size, img_size), dtype=np.float32)
    for i, row in enumerate(rows):
        source = config.TRAIN_DIR if row["part"] == "train" else config.TEST_DIR
        path = part_dir(data_root, source) / row["label"] / row["file"]
        images[i] = transform(Image.open(path).convert("RGB")).numpy()
    labels = np.array([config.CLASSES.index(row["label"]) for row in rows])
    return images, labels


class ImageReader(CalibrationDataReader):
    def __init__(self, images: np.ndarray):
        self.images = images
        self.i = 0

    def get_next(self):
        if self.i == len(self.images):
            return None
        batch = {config.INPUT_NAME: self.images[self.i:self.i + 1]}
        self.i += 1
        return batch

    def rewind(self):
        self.i = 0
