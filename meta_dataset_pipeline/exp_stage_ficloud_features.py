"""
Script for the FiCloud 2025 dataset features of FlexFL datasets

Describes each named FlexFL dataset (train, validation and test splits of its preprocessed
`_data` arrays, concatenated) with `describe_dataset_using_pymfe`, one row per dataset keyed by
the FlexFL corpus `dataset` value, for `python -m ml_meta_perf.ficloud_equations --meta-features`.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def load_dataset(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for split in SPLITS:
        path = folder / f"x_{split}.npy"
        xs.append(np.asarray(np.load(path, allow_pickle=_object_array(path)), dtype=np.float64))
        ys.append(np.load(folder / f"y_{split}.npy", allow_pickle=False))
    return np.concatenate(xs), np.concatenate(ys)


def _object_array(path: Path) -> bool:
    with path.open("rb") as handle:
        major, _ = np.lib.format.read_magic(handle)
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        _, _, dtype = read(handle)
    return dtype.hasobject


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="FlexFL's data folder")
    parser.add_argument("--output", type=Path, required=True, help="CSV to write")
    parser.add_argument("datasets", nargs="+", help="FlexFL dataset names, as in the corpus `dataset` column")
    arguments = parser.parse_args()

    from utils.dataset_utils import dataset_description_header, describe_dataset_using_pymfe

    rows = []
    for name in arguments.datasets:
        x, y = load_dataset(arguments.data_root / name / "_data")
        print(f"Describing {name} ({x.shape[0]} rows, {x.shape[1]} columns)")
        rows.append(
            {"dataset": name, **{key: float(value) for key, value in describe_dataset_using_pymfe(x, y).items()}}
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", *dataset_description_header])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {arguments.output}")


if __name__ == "__main__":
    main()
