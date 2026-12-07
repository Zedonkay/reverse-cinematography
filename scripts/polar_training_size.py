"""Keep all validation and test frames while limiting POLAR training expressions."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, write_json


def stage(source, output, expression):
    labels = read_json(source / "labels.json")
    splits = read_json(source / "identity-splits.json")
    training = set(splits["train"])
    indices = [i for i, row in enumerate(labels) if row["person"] not in training or row["expression"] == expression]
    if {labels[i]["person"] for i in indices} != {row["person"] for row in labels}:
        raise ValueError("The restricted expression must be available for every training person")
    provenance = {"expression": expression, "source": {p.name: file_hash(p) for p in sorted(source.glob("*"))},
                  "entrypoint": file_hash(__file__)}
    with product(output, provenance) as temporary:
        if temporary is None:
            return
        for path in sorted(source.glob("*.npy")):
            array = np.load(path, mmap_mode="r")
            np.save(temporary / path.name, array[indices])
        write_json(temporary / "labels.json", [labels[i] for i in indices])
        write_json(temporary / "identity-splits.json", splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expression", default="01")
    args = parser.parse_args()
    stage(args.source, args.output, args.expression)


if __name__ == "__main__":
    main()
