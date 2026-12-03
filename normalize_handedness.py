"""Select the documented handed representation without adding another record."""
import argparse
import json
from pathlib import Path
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from symmetry_hand import SOHNCKE_SPACE_GROUPS, select_inversion, structure_payload, transform_payload


def normalize(structure):
    number = SpacegroupAnalyzer(structure, symprec=0.01, angle_tolerance=5).get_space_group_number()
    invert, rule = False, "not_source_chiral"
    if number in SOHNCKE_SPACE_GROUPS:
        invert, rule, _ = select_inversion(structure, number)
        if rule == "geometrically_unresolved":
            raise ValueError("Handed representation could not be resolved")
    original = structure_payload(structure)
    return dict(original_structure=original, structure=json.loads(transform_payload(original, invert)),
                coordinate_transform="spatial_inversion" if invert else "identity", hand_rule=rule,
                original_spacegroup=number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = normalize(AseAtomsAdaptor.get_structure(read(args.input)))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
