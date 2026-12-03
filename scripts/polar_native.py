"""Inventory local approved POLAR files and export one native Parquet take."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image

from reverse_cinematography.io import file_hash, ident, product, write_json


def inventory(root, output):
    if not root.exists():
        raise FileNotFoundError(root)
    rows = []
    calibration = []
    for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        relative = path.relative_to(root).as_posix() if root.is_dir() else path.name
        if suffix in {".zip", ".parquet", ".7z", ".rar", ".tar", ".gz"}:
            row = {"path": relative, "bytes": path.stat().st_size}
            if suffix == ".zip":
                try:
                    with ZipFile(path) as archive:
                        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
                    row["member_types"] = dict(Counter(Path(name).suffix.lower() for name in names))
                    row["parquet_paths"] = [name for name in names if name.lower().endswith(".parquet")]
                    row["metadata_paths"] = [name for name in names if Path(name).suffix.lower() in
                                             {".json", ".yaml", ".yml", ".txt", ".csv", ".xml", ".mat", ".npz"}]
                except BadZipFile:
                    row["error"] = "Unreadable or incomplete ZIP directory"
            rows.append(row)
        elif suffix in {".json", ".yaml", ".yml", ".txt", ".csv", ".xml", ".mat", ".npz"}:
            calibration.append(relative)
    result = {"root": str(root.resolve()), "bytes": sum(row["bytes"] for row in rows),
              "archive_count": len(rows), "archives": rows, "loose_metadata_paths": calibration}
    write_json(output, result)
    return {"archives": len(rows), "bytes": result["bytes"], "metadata": len(calibration)}


def export(parquet, light_index, output):
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(parquet)
    if reader.metadata.num_rows != 1 or "info" not in reader.schema.names:
        raise ValueError("Expected a one-row POLAR Parquet table with an info field")
    info = reader.read(columns=["info"])["info"][0].as_py()
    if not isinstance(info, str):
        raise ValueError("Expected a textual POLAR take identifier")
    indexed = [row.split()[0] for row in light_index.read_text().splitlines() if row.strip()]
    schema = set(reader.schema.names)
    selected = [name for name in indexed if name in schema]
    if not selected:
        raise ValueError("No images match the published light table")
    # Include all-light reference candidates for orientation and crop review.
    unindexed = sorted(name for name in schema if name.lower().endswith(".jpg") and name not in indexed)
    spec = {"parquet": str(parquet.resolve()), "parquet_sha256": file_hash(parquet),
            "light_index_sha256": file_hash(light_index), "parquet_info": info}
    with product(output, spec) as temp:
        if temp is not None:
            sizes = {}
            for name in selected + unindexed:
                ident(name)
                blob = reader.read(columns=[name])[name][0].as_py()
                with Image.open(BytesIO(blob)) as image:
                    if image.format != "JPEG":
                        raise ValueError(f"Expected native JPEG bytes for {name}")
                    sizes[name] = list(image.size)
                (temp / name).write_bytes(blob)
            write_json(temp / "inventory.json", {"info": info, "indexed": selected,
                       "missing_indexed": [name for name in indexed if name not in schema],
                       "unindexed_jpegs": unindexed, "native_sizes": sizes})
    return {"info": info, "indexed": len(selected), "unindexed": len(unindexed)}


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("inventory")
    listing.add_argument("root", type=Path)
    listing.add_argument("output", type=Path)
    one = commands.add_parser("export")
    one.add_argument("parquet", type=Path)
    one.add_argument("light_index", type=Path)
    one.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (inventory(args.root, args.output) if args.command == "inventory"
              else export(args.parquet, args.light_index, args.output))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
