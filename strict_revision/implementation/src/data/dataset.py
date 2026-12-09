import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union


Row = Dict[str, str]


@dataclass
class DatasetBundle:
    microbes: List[Row]
    drugs: List[Row]
    associations: List[Row]


def load_table(path: Union[str, Path]) -> List[Row]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_dataset(root: Union[str, Path]) -> DatasetBundle:
    root = Path(root)
    return DatasetBundle(
        microbes=load_table(root / "microbes.csv"),
        drugs=load_table(root / "drugs.csv"),
        associations=load_table(root / "associations.csv"),
    )


def build_index_maps(dataset: DatasetBundle) -> Dict[str, Dict[str, int]]:
    microbe_to_idx = {
        row["microbe_id"]: idx for idx, row in enumerate(dataset.microbes)
    }
    drug_to_idx = {
        row["drug_id"]: idx for idx, row in enumerate(dataset.drugs)
    }
    return {
        "microbe_to_idx": microbe_to_idx,
        "drug_to_idx": drug_to_idx,
    }
