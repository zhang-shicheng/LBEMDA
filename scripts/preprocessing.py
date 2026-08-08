from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

DEFAULT_ENTITY1_FILE_CANDIDATES = ("microbes.xlsx", "viruses.xlsx")
DEFAULT_ENTITY2_FILE_CANDIDATES = ("drugs.xlsx",)
DEFAULT_ID_CANDIDATES = ("Drug_ID", "Microbe_ID", "Virus_ID", "No.", "ID")
DEFAULT_ENTITY1_NAME_CANDIDATES = ("Microbe_name", "Microbes", "Virus", "Viruses")
DEFAULT_ENTITY2_NAME_CANDIDATES = ("Drug_name", "Drugs")


def read_sheet1_rows(path: Path):
    with ZipFile(path) as z:
        shared = []
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("a:si", NS):
            shared.append("".join(t.text or "" for t in si.findall(".//a:t", NS)))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall(".//a:row", NS):
            values = []
            for c in row.findall("a:c", NS):
                t = c.attrib.get("t")
                v = c.find("a:v", NS)
                if v is None:
                    values.append("")
                elif t == "s":
                    values.append(shared[int(v.text)])
                else:
                    values.append(v.text)
            rows.append(values)
    return rows


def pick_existing_file(root: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No candidate file found under {root}: {candidates}")


def infer_column(header: list[str], candidates: tuple[str, ...], label: str) -> str:
    for candidate in candidates:
        if candidate in header:
            return candidate
    raise ValueError(f"Could not infer {label} from header: {header}")


def read_entities(
    path: Path,
    id_col: str | None,
    name_col: str | None,
    id_candidates: tuple[str, ...],
    name_candidates: tuple[str, ...],
    new_prefix: str,
):
    rows = read_sheet1_rows(path)
    header = rows[0]
    id_col = id_col or infer_column(header, id_candidates, f"id column for {path.name}")
    name_col = name_col or infer_column(header, name_candidates, f"name column for {path.name}")
    id_idx = header.index(id_col)
    name_idx = header.index(name_col)
    entities = []
    seen = set()
    for row in rows[1:]:
        if len(row) <= max(id_idx, name_idx):
            continue
        source_id = int(float(row[id_idx]))
        name = str(row[name_idx]).strip()
        if not name or source_id in seen:
            continue
        seen.add(source_id)
        entities.append({
            "source_id": source_id,
            "name": name,
        })
    entities.sort(key=lambda x: x["source_id"])
    for idx, item in enumerate(entities, start=1):
        item["id"] = f"{new_prefix}{idx:04d}"
    return entities


def read_adjacency(path: Path):
    pairs = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            drug_source_id = int(float(parts[0]))
            entity1_source_id = int(float(parts[1]))
            label = int(float(parts[2]))
            if label != 1:
                continue
            key = (entity1_source_id, drug_source_id)
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
    return pairs


def write_csv(path: Path, header: list[str], rows: list[list[object]]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(description="Prepare a benchmark dataset as unified tables.")
    parser.add_argument("--input_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--entity1_file", type=str, default=None)
    parser.add_argument("--entity2_file", type=str, default="drugs.xlsx")
    parser.add_argument("--entity1_id_col", type=str, default=None)
    parser.add_argument("--entity1_name_col", type=str, default=None)
    parser.add_argument("--entity2_id_col", type=str, default=None)
    parser.add_argument("--entity2_name_col", type=str, default=None)
    parser.add_argument("--entity1_prefix", type=str, default="M")
    parser.add_argument("--entity2_prefix", type=str, default="D")
    parser.add_argument("--entity1_label", type=str, default="microbe")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    input_root = args.input_root
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    entity1_file = input_root / args.entity1_file if args.entity1_file else pick_existing_file(
        input_root, DEFAULT_ENTITY1_FILE_CANDIDATES
    )
    entity2_file = input_root / args.entity2_file
    adjacency_file = input_root / "adj.txt"

    entity1_rows = read_entities(
        path=entity1_file,
        id_col=args.entity1_id_col,
        name_col=args.entity1_name_col,
        id_candidates=DEFAULT_ID_CANDIDATES,
        name_candidates=DEFAULT_ENTITY1_NAME_CANDIDATES,
        new_prefix=args.entity1_prefix,
    )
    entity2_rows = read_entities(
        path=entity2_file,
        id_col=args.entity2_id_col,
        name_col=args.entity2_name_col,
        id_candidates=DEFAULT_ID_CANDIDATES,
        name_candidates=DEFAULT_ENTITY2_NAME_CANDIDATES,
        new_prefix=args.entity2_prefix,
    )
    pairs = read_adjacency(adjacency_file)

    entity1_map = {item["source_id"]: item["id"] for item in entity1_rows}
    entity2_map = {item["source_id"]: item["id"] for item in entity2_rows}

    association_rows = []
    for entity1_source_id, drug_source_id in pairs:
        if entity1_source_id not in entity1_map or drug_source_id not in entity2_map:
            raise ValueError("Found association ids missing from entity tables.")
        association_rows.append([entity1_map[entity1_source_id], entity2_map[drug_source_id], 1])
    association_rows.sort(key=lambda x: (x[0], x[1]))

    write_csv(
        output_root / "microbes.csv",
        ["microbe_id", "microbe_name"],
        [[item["id"], item["name"]] for item in entity1_rows],
    )
    write_csv(
        output_root / "drugs.csv",
        ["drug_id", "drug_name"],
        [[item["id"], item["name"]] for item in entity2_rows],
    )
    write_csv(
        output_root / "associations.csv",
        ["microbe_id", "drug_id", "label"],
        association_rows,
    )

    stats = {
        "source": f"{args.name} benchmark dataset",
        "dataset_name": args.name,
        "entity1_label": args.entity1_label,
        "entity1_file": entity1_file.name,
        "entity2_file": entity2_file.name,
        "num_drugs": len(entity2_rows),
        "num_microbes": len(entity1_rows),
        "num_associations": len(association_rows),
    }
    with open(output_root / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
