"""One documented geometric representative of each inversion-equivalence class.

The canonical key selects a convention, not an experimental absolute chirality.
Structural identity must still be checked by a proper-isometry matcher.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import spglib
from pymatgen.core import Lattice

ENANTIOMORPHIC_PAIRS: tuple[tuple[int, int], ...] = (
    (76, 78),
    (91, 95),
    (92, 96),
    (144, 145),
    (151, 153),
    (152, 154),
    (169, 170),
    (171, 172),
    (178, 179),
    (180, 181),
    (212, 213),
)

ENANTIOMORPHIC_MATE_BY_SPACE_GROUP = {
    group: mate
    for left, right in ENANTIOMORPHIC_PAIRS
    for group, mate in ((left, right), (right, left))
}

SOHNCKE_SPACE_GROUPS: tuple[int, ...] = (
    1,
    3,
    4,
    5,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    75,
    76,
    77,
    78,
    79,
    80,
    89,
    90,
    91,
    92,
    93,
    94,
    95,
    96,
    97,
    98,
    143,
    144,
    145,
    146,
    149,
    150,
    151,
    152,
    153,
    154,
    155,
    168,
    169,
    170,
    171,
    172,
    173,
    177,
    178,
    179,
    180,
    181,
    182,
    195,
    196,
    197,
    198,
    199,
    207,
    208,
    209,
    210,
    211,
    212,
    213,
    214,
)

RIGHT_SCREW_GROUPS = frozenset((76, 91, 92, 144, 151, 152, 169, 171, 178, 180, 213))


def _proper_signed_permutations():
    matrices = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            matrix = np.eye(3, dtype=int)[list(permutation)] * np.asarray(signs)[:, None]
            if round(np.linalg.det(matrix)) == 1:
                matrices.append(matrix)
    return np.stack(matrices)


PROPER_SIGNED_PERMUTATIONS = _proper_signed_permutations()


def _lattice_settings(structure):
    lattice = np.asarray(structure.lattice.matrix)
    reduced = spglib.niggli_reduce(lattice, eps=1e-7)
    if reduced is None:
        raise ValueError('Niggli reduction failed')
    if np.linalg.det(reduced) < 0:
        reduced[0] *= -1
    fractional = structure.cart_coords @ np.linalg.inv(reduced)
    candidates = PROPER_SIGNED_PERMUTATIONS @ reduced
    grams = candidates @ candidates.transpose(0, 2, 1)
    indices = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)
    keys = np.rint(grams[:, indices[0], indices[1]] * 1e6).astype(np.int64)
    best = min(range(len(keys)), key=lambda i: tuple(keys[i]))
    target = Lattice(candidates[best])
    matrices = []
    for _, _, integer_map in Lattice(reduced).find_all_mappings(
        target, ltol=1e-7, atol=1e-4, skip_rotation_matrix=False
    ):
        if round(np.linalg.det(integer_map)) == 1:
            matrices.append(np.asarray(integer_map, dtype=int))
    if not matrices:
        raise ValueError('No proper reduced-lattice alignment')
    return fractional, matrices, tuple(int(x) for x in keys[best])


def _site_key(numbers, fractional, decimals):
    scale = 10**decimals
    anchors = np.flatnonzero(numbers == numbers.min())
    best = None
    for anchor in anchors:
        values = np.rint(np.mod(fractional - fractional[anchor], 1) * scale).astype(np.int64) % scale
        order = np.lexsort((values[:, 2], values[:, 1], values[:, 0], numbers))
        key = tuple(np.column_stack((numbers[order], values[order])).reshape(-1).tolist())
        if best is None or key < best:
            best = key
    return best


def geometric_hand_keys(structure, decimals=6):
    fractional, mappings, gram_key = _lattice_settings(structure)
    numbers = np.asarray(structure.atomic_numbers, dtype=int)
    direct = inverse = None
    for mapping in mappings:
        aligned = fractional @ np.linalg.inv(mapping)
        a = _site_key(numbers, aligned, decimals)
        b = _site_key(numbers, -aligned, decimals)
        direct = a if direct is None or a < direct else direct
        inverse = b if inverse is None or b < inverse else inverse
    return gram_key + direct, gram_key + inverse


def select_inversion(structure, source_space_group):
    """Return whether to invert, without resymmetrizing source coordinates."""
    sg = int(source_space_group)
    mate = ENANTIOMORPHIC_MATE_BY_SPACE_GROUP.get(sg)
    if mate is not None:
        return sg not in RIGHT_SCREW_GROUPS, 'right_screw_space_group', None
    direct, inverse = geometric_hand_keys(structure)
    if direct == inverse:
        return False, 'geometrically_unresolved', None
    return inverse < direct, 'canonical_proper_geometry', min(direct, inverse)


def transform_payload(raw, invert):
    document = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if not invert:
        return raw if isinstance(raw, str) else json.dumps(document, sort_keys=True, separators=(',', ':'))
    # Retain the original lattice and site order so scalar/atom provenance stays explicit.
    coordinates = np.mod(-np.asarray(document['fractional_coordinates'], dtype=float), 1)
    coordinates[np.isclose(coordinates, 1, atol=1e-12, rtol=0)] = 0
    document['fractional_coordinates'] = coordinates.tolist()
    return json.dumps(document, sort_keys=True, separators=(',', ':'))


def structure_payload(structure):
    return dict(atomic_numbers=list(structure.atomic_numbers),
                lattice_matrix_angstrom=structure.lattice.matrix.tolist(),
                fractional_coordinates=structure.frac_coords.tolist())
