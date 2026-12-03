"""Recompute population counts, threshold scans and group transitions."""
import argparse
import json
from pathlib import Path
import polars as pl
from crystoria import labels, statistics


def reproduce(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = labels(data)
    counts = statistics(data)
    (output / "population.json").write_text(json.dumps(counts, indent=2) + "\n")
    frequency = frame.select("minimum_frequency_thz").collect()["minimum_frequency_thz"]
    rows = []
    for value in range(-10, 1):
        threshold = value / 10
        n = int((frequency >= threshold).sum())
        rows.append(dict(threshold_thz=threshold, records_at_or_above=n, fraction=n/len(frequency)))
    pl.DataFrame(rows).write_csv(output / "threshold_scan.csv")
    frame.group_by("spacegroup_number", "endpoint_spacegroup_number").len().sort(
        "spacegroup_number", "endpoint_spacegroup_number").collect().write_csv(output / "spacegroup_transitions.csv")
    frame.group_by("primitive_num_sites", "phonon_class_name").len().sort(
        "primitive_num_sites", "phonon_class_name").collect().write_csv(output / "cell_size_classes.csv")
    frame.group_by("split", "phonon_class_name").len().sort(
        "split", "phonon_class_name").collect().write_csv(output / "optional_partition_classes.csv")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reproduce(args.data, args.output), indent=2))
