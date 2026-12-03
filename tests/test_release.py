"""Tests for the revised data layout and physical conventions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
from ase import Atoms
from ase.calculators.emt import EMT

import assemble_dataset
import crystoria
from production_core import PhononThresholds, classify_phonon_stability
import recovery_core
import reproduce_symmetry
import symmetry_hand


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'records').mkdir()
        self.original = dict(atomic_numbers=[29], lattice_matrix_angstrom=np.eye(3).tolist(),
                             fractional_coordinates=[[0.2, 0.3, 0.4]])
        selected = json.loads(symmetry_hand.transform_payload(self.original, True))
        rows = []
        for index, minimum in enumerate([-0.1, -0.5, -0.6]):
            rows.append(dict(record_id=str(index), minimum_frequency_thz=minimum, phonon_class=index,
                endpoint_signed_hull_mev_atom=-2., primitive_num_sites=1, spacegroup_number=1,
                coordinate_transform='spatial_inversion', split='train',
                canonical_structure_json=json.dumps(selected), endpoint_structure_json=json.dumps(selected),
                calculated_source_structure_json=json.dumps(self.original),
                calculated_endpoint_structure_json=json.dumps(self.original)))
        pl.DataFrame(rows).write_parquet(self.root / 'records/test.parquet')

    def tearDown(self):
        self.temp.cleanup()

    def test_thresholds_include_boundaries(self):
        expected = {0.: 'stable', -0.1: 'stable', -0.1001: 'borderline',
                    -0.5: 'borderline', -0.5001: 'unstable'}
        for value, label in expected.items():
            self.assertEqual(classify_phonon_stability(value, PhononThresholds()), label)
        self.assertEqual(classify_phonon_stability(np.nan, PhononThresholds()), 'failed')
        self.assertEqual(classify_phonon_stability(-np.inf, PhononThresholds()), 'failed')

    def test_revised_loader_and_hull(self):
        frame = crystoria.labels(self.root).collect()
        self.assertEqual(frame['phonon_class_name'].to_list(), ['stable', 'borderline', 'unstable'])
        self.assertEqual(frame['endpoint_hull_mev_atom'].to_list(), [0., 0., 0.])
        self.assertEqual(crystoria.statistics(self.root)['structures'], 3)

    def test_calculated_geometry_is_preserved(self):
        self.assertEqual(crystoria.read_structure(self.root, '0', calculated=True), self.original)
        selected = crystoria.read_structure(self.root, '0')
        np.testing.assert_allclose(selected['fractional_coordinates'], [[0.8, 0.7, 0.6]])
        with self.assertRaises(ValueError):
            crystoria.read_structure(self.root, 'missing')

    def test_assembly_preserves_rows_and_selected_geometry(self):
        output = self.root / 'export.parquet'
        self.assertEqual(assemble_dataset.assemble(self.root, output, 'both'), 3)
        frame = pl.read_parquet(output)
        self.assertIn('endpoint_structure_json', frame.columns)
        self.assertNotIn('calculated_endpoint_structure_json', frame.columns)
        with self.assertRaises(FileExistsError):
            assemble_dataset.assemble(self.root, output)

    def test_inversion_preserves_lattice_species_and_roundtrip(self):
        result = json.loads(symmetry_hand.transform_payload(self.original, True))
        self.assertEqual(result['atomic_numbers'], self.original['atomic_numbers'])
        self.assertEqual(result['lattice_matrix_angstrom'], self.original['lattice_matrix_angstrom'])
        roundtrip = json.loads(symmetry_hand.transform_payload(result, True))
        np.testing.assert_allclose(roundtrip['fractional_coordinates'], self.original['fractional_coordinates'])
        self.assertFalse(symmetry_hand.select_inversion(None, 76)[0])
        self.assertTrue(symmetry_hand.select_inversion(None, 78)[0])
        self.assertFalse(symmetry_hand.select_inversion(None, 213)[0])

    def test_both_forces_required(self):
        self.assertTrue(recovery_core.accepted_force({'atomic_fmax': .029, 'filter_fmax': .029}, .03))
        self.assertFalse(recovery_core.accepted_force({'atomic_fmax': .031, 'filter_fmax': .01}, .03))
        self.assertFalse(recovery_core.accepted_force({'atomic_fmax': .01, 'filter_fmax': .031}, .03))

    def test_no_continuation_after_convergence(self):
        atoms = Atoms('Cu', cell=np.eye(3)*3.6, pbc=True)
        with patch('production_core._relax', return_value=(atoms, .01)), \
             patch('recovery_core.force_state', return_value={'atomic_fmax': .01, 'filter_fmax': .01}), \
             patch('recovery_core.relax_endpoint') as continuation:
            _, result = recovery_core.relax_with_continuations(atoms, EMT())
        self.assertTrue(result['converged'])
        continuation.assert_not_called()

    def test_unconverged_stops_after_two_segments(self):
        atoms = Atoms('Cu', cell=np.eye(3)*3.6, pbc=True)
        state = {'atomic_fmax': .1, 'filter_fmax': .1}
        with patch('production_core._relax', return_value=(atoms, .1)), \
             patch('recovery_core.force_state', return_value=state), \
             patch('recovery_core.relax_endpoint', return_value=(atoms, {'final': state})) as continuation:
            _, result = recovery_core.relax_with_continuations(atoms, EMT())
        self.assertFalse(result['converged'])
        self.assertEqual(continuation.call_count, 2)

    def test_recovered_phonon_on_cpu_calculator(self):
        atoms = Atoms('Cu', cell=[[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]], pbc=True)
        calc = EMT()
        def predictions(structures, calculator, max_atoms_per_batch):
            results = {}
            for structure in structures:
                structure.calc = calculator
                results[structure.info['sample_id']] = (structure.get_potential_energy(), structure.get_forces())
            return results, {}
        with patch('production_core._equflash_batch_predictions', side_effect=predictions):
            result = recovery_core.evaluate(atoms, np.diag([2, 2, 2]).tolist(), .01, calc,
                                            self.root/'phonon.npz', mesh=4)
        self.assertTrue(np.isfinite(result['minimum_commensurate_thz']))
        self.assertEqual(result['supercell_atoms'], 8)

    def test_symmetry_counts(self):
        frame = pl.DataFrame({'record_id': ['a', 'b'], 'source_spacegroup': [1, 230],
                              'relaxed_spacegroup': [1, 229]})
        matrix, _, result = reproduce_symmetry.summarize(frame)
        self.assertEqual(matrix.sum(), 2)
        self.assertEqual(result['same_spacegroup'], 1)
        self.assertEqual(reproduce_symmetry.crystal_system(230), 'Cubic')


if __name__ == '__main__':
    unittest.main()
