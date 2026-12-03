"""Export one row per revised Crystoria record, optionally with geometry."""
import argparse
from pathlib import Path
import polars as pl
from crystoria import labels


def assemble(data, output, geometry="none"):
    frame = labels(data)
    names = frame.collect_schema().names()
    structures = {name for name in names if name.endswith("structure_json")}
    selected = [name for name in names if name not in structures]
    if geometry in {"source", "both"}:
        selected += ["canonical_structure_json"]
    if geometry in {"relaxed", "both"}:
        selected += ["endpoint_structure_json"]
    count = frame.select(pl.len()).collect().item()
    unique = frame.select(pl.col("record_id").n_unique()).collect().item()
    if count != unique:
        raise ValueError("Duplicate record identifiers")
    if Path(output).exists():
        raise FileExistsError(output)
    frame.select(selected).sink_parquet(output, compression="zstd")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geometry", choices=("none", "source", "relaxed", "both"), default="none")
    args = parser.parse_args()
    print(f"Exported {assemble(args.data, args.output, args.geometry)} records")
