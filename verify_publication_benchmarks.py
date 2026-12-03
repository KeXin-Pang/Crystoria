"""Verify released benchmark counts, errors, paired scores and mesh spectra."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def classify(frequencies):
    values = np.asarray(frequencies, dtype=float)
    return np.where(~np.isfinite(values), -1,
                    np.where(values >= -0.1, 0, np.where(values >= -0.5, 1, 2)))


def scores(frame, column='frequency_thz'):
    values = frame[column].to_numpy(dtype=float)
    complete = np.isfinite(values)
    if 'status' in frame:
        complete &= frame.status.eq('complete').to_numpy()
    truth = frame.dft_stable.to_numpy(dtype=bool)
    predicted = classify(values)
    counts = np.zeros((2, 3), dtype=int)
    np.add.at(counts, ((~truth[complete]).astype(int), predicted[complete]), 1)
    binary = counts[:, [0, 2]]
    if np.any(binary.sum(axis=1) == 0):
        raise ValueError('Both DFT classes must contain definite predictions')
    return dict(requested=len(frame), completed=int(complete.sum()),
                decision_counts=counts.tolist(), binary_matrix=binary.tolist(),
                accuracy=float(np.trace(binary) / binary.sum()),
                balanced_accuracy=float(np.mean(binary.diagonal() / binary.sum(axis=1))))


def check_metrics(frame, expected):
    keys = set()
    for (model, supercell), group in frame.groupby(['model', 'supercell']):
        key = model + '|' + supercell
        keys.add(key)
        result = scores(group)
        for field, value in result.items():
            np.testing.assert_allclose(value, expected[key][field], rtol=0, atol=1e-12)
        if 'minimum_error_source_thz' in group:
            errors = group.minimum_error_source_thz.to_numpy(dtype=float)
            if not np.isfinite(errors).all():
                raise ValueError('Missing nonmetal frequency errors')
            np.testing.assert_allclose(np.mean(np.abs(errors)), expected[key]['minimum_frequency_mae_thz'])
            np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), expected[key]['minimum_frequency_rmse_thz'])
    if keys != set(expected):
        raise ValueError('Metric groups and prediction groups differ')


def check_paired(frame, comparisons):
    for entry in comparisons:
        left = frame[frame.model.eq(entry['left'][0]) & frame.supercell.eq(entry['left'][1])]
        right = frame[frame.model.eq(entry['right'][0]) & frame.supercell.eq(entry['right'][1])]
        paired = left.merge(right, on='benchmark_id', suffixes=('_left', '_right'), validate='1:1')
        np.testing.assert_array_equal(paired.dft_stable_left, paired.dft_stable_right)
        keep = (classify(paired.frequency_thz_left) != 1) & (classify(paired.frequency_thz_right) != 1)
        paired = paired[keep]
        if len(paired) != entry['common_definite_records']:
            raise ValueError('Paired denominator differs')
        results = []
        for side in ['left', 'right']:
            part = pd.DataFrame(dict(frequency_thz=paired['frequency_thz_'+side],
                                     dft_stable=paired['dft_stable_'+side]))
            results.append(scores(part))
        for field in ['accuracy', 'balanced_accuracy']:
            values = [result[field] for result in results]
            np.testing.assert_allclose(values, entry[field+'_left_right'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(values[0]-values[1], entry[field+'_difference_left_minus_right'], atol=1e-12)


def verify(root):
    root = root.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    for entry in manifest['files']:
        path = (root/entry['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Manifest path escapes the supplement')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != entry['bytes'] or digest != entry['sha256']:
            raise ValueError(f'File integrity failed: {entry["path"]}')

    nonmetals = pd.read_parquet(root/'nonmetal_predictions.parquet')
    csv_copy = pd.read_csv(root/'nonmetal_predictions.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(nonmetals, csv_copy, check_dtype=False)
    if len(nonmetals) != 1024 or nonmetals.benchmark_id.nunique() != 256:
        raise ValueError('Incorrect nonmetal population')
    if nonmetals.duplicated(['benchmark_id', 'model', 'supercell']).any():
        raise ValueError('Duplicate nonmetal calculation')
    np.testing.assert_array_equal(classify(nonmetals.frequency_thz), nonmetals.prediction_decision)
    check_metrics(nonmetals, json.loads((root/'nonmetal_metrics.json').read_text()))
    check_paired(nonmetals, json.loads((root/'nonmetal_paired_comparisons.json').read_text()))

    metals = pd.read_parquet(root/'metal_predictions.parquet')
    if len(metals) != 2048 or metals.benchmark_id.nunique() != 512:
        raise ValueError('Incorrect metal population')
    if metals.duplicated(['benchmark_id', 'model', 'supercell']).any():
        raise ValueError('Duplicate metal calculation')
    check_metrics(metals, json.loads((root/'metal_metrics.json').read_text()))

    meshes = pd.read_csv(root/'mesh_predictions.csv', float_precision='round_trip')
    expected = json.loads((root/'mesh_metrics.json').read_text())
    if len(meshes) != meshes.benchmark_id.nunique() or len(meshes) != 768:
        raise ValueError('Incorrect mesh comparison population')
    refs = pd.read_parquet(root/'reference_structures.parquet').set_index('benchmark_id')
    if len(refs) != 768 or set(refs.index) != set(meshes.benchmark_id):
        raise ValueError('Reference identities differ')
    for material, group in meshes.groupby('material'):
        baseline = classify(group.shifted12_thz)
        for column in ['shifted12_thz','centered12_thz','shifted24_thz','shifted12_plus_gamma_thz']:
            result = scores(group, column)
            target = expected[material][column]
            np.testing.assert_array_equal(result['decision_counts'], target['matrix'])
            for field in ['accuracy', 'balanced_accuracy']:
                np.testing.assert_allclose(100*result[field], target[field], atol=1e-10)
            predicted = classify(group[column])
            if int((predicted == baseline).sum()) != target['same_three_class']:
                raise ValueError('Mesh class agreement differs')
            if int(((predicted == 0) == (baseline == 0)).sum()) != target['same_stable_membership']:
                raise ValueError('Mesh stable membership differs')
    qpoints = np.indices((12, 12, 12)).reshape(3, -1).T / 12.
    for row in meshes.itertuples():
        with np.load(root/row.centered_spectrum_file, allow_pickle=False) as spectrum:
            np.testing.assert_array_equal(spectrum['qpoints'], qpoints)
            frequencies = spectrum['frequencies_thz']
            if frequencies.shape[0] != 1728 or not np.isfinite(frequencies).all():
                raise ValueError('Invalid full centred spectrum')
            np.testing.assert_allclose(frequencies.min(), row.centered12_thz, rtol=0, atol=1e-12)
        if bool(refs.loc[row.benchmark_id, 'dft_stable']) != row.dft_stable:
            raise ValueError('Reference label differs')
    print('PASS: 1,024 nonmetal calculations, 2,048 metal requests and 768 complete mesh comparisons')
    print('PASS: file checksums, prediction counts, accuracies, frequency errors and paired scores')
    print('PASS: 768 full Gamma-centred spectra, 1,728 wavevectors per structure')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement', type=Path)
    verify(parser.parse_args().supplement)
