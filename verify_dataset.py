"""Verify the recovery-inclusive Crystoria archive without network access."""
import hashlib
import json
from pathlib import Path
import sys

import polars as pl

root = Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve()
manifest = json.loads((root / 'manifest.json').read_text())
for item in manifest['files']:
    path = (root / item['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Manifest path escapes the dataset directory')
    assert path.stat().st_size == item['bytes'], path
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256'], path

records = pl.scan_parquet(str(root / 'records/*.parquet'))
summary = records.select(
    pl.len().alias('records'), pl.col('record_id').n_unique().alias('unique'),
    (pl.col('minimum_frequency_thz') >= -.1).sum().alias('stable'),
    ((pl.col('minimum_frequency_thz') >= -.5) & (pl.col('minimum_frequency_thz') < -.1)).sum().alias('borderline'),
    (pl.col('minimum_frequency_thz') < -.5).sum().alias('unstable'),
    (pl.col('coordinate_transform') == 'spatial_inversion').sum().alias('inverted'),
    pl.col('minimum_frequency_thz').is_finite().all().alias('finite'),
    pl.col('relaxation_converged').all().alias('converged'),
    (pl.col('phonon_class') == pl.when(pl.col('minimum_frequency_thz') >= -.1).then(0)
     .when(pl.col('minimum_frequency_thz') >= -.5).then(1).otherwise(2)).all().alias('classes_match'),
).collect().row(0, named=True)
assert summary == dict(records=2518716, unique=2518716, stable=1733459,
                       borderline=253238, unstable=532019, inverted=71293,
                       finite=True, converged=True, classes_match=True), summary
assert records.select(pl.col('original_calculation_record_id').n_unique()).collect().item() == 2518716
assert records.select(pl.col('primitive_num_sites').sum()).collect().item() == 29505452
assert records.select(pl.col('source_ehull_max_ev_per_atom').max()).collect().item() <= .1
metadata = pl.read_parquet(root / 'methods/calculation_metadata.parquet')
assert metadata.height == metadata['record_id'].n_unique() == 2518716
assert not metadata['phonon_protocol_id'].null_count()
assert records.select('record_id').join(metadata.lazy(), on='record_id', how='anti').select(pl.len()).collect().item() == 0
assert records.filter(pl.col('invert_coordinates') != (pl.col('coordinate_transform') == 'spatial_inversion')).select(pl.len()).collect().item() == 0
assert pl.read_parquet(root / 'correspondence/verified_removed_members.parquet').height == 218
recovered = json.loads((root / 'recovery/verified_records.json').read_text())
assert len(recovered) == len({r['record_id'] for r in recovered}) == 2489
ids = [r['record_id'] for r in recovered]
assert records.filter(pl.col('record_id').is_in(ids)).select(pl.len()).collect().item() == 2489
assert all(max(r['force_ev_angstrom'], r['filter_force_ev_angstrom']) < .03 for r in recovered)
excluded = json.loads((root / 'recovery/unconverged_inputs.json').read_text())
assert len(excluded) == 112
assert records.filter(pl.col('original_calculation_record_id').is_in([r['record_id'] for r in excluded])).select(pl.len()).collect().item() == 0
history = pl.read_parquet(root / 'correspondence/classification_history.parquet')
assert history.height == 2518716 and history['original_release_class'].null_count() == 2489
assert records.group_by('evaluation_group_id').agg(pl.col('split').n_unique().alias('splits')).filter(pl.col('splits') > 1).select(pl.len()).collect().item() == 0
source_ids = pl.concat([
    pl.scan_parquet(root / 'original_release_provenance/source_observations.parquet').select('record_id'),
    pl.scan_parquet(root / 'recovery/source_observations.parquet').select('record_id'),
]).unique()
unattributed = records.select(pl.col('original_calculation_record_id').alias('record_id')).join(
    source_ids, on='record_id', how='anti').select(pl.len()).collect().item()
assert unattributed == 0, unattributed
recovered_source_ids = records.filter(pl.col('record_id').is_in(ids)).select('original_calculation_record_id').collect().to_series().to_list()
for name in ['source_observations.parquet', 'source_thermodynamics.parquet']:
    frame = pl.read_parquet(root / 'recovery' / name)
    assert set(frame['record_id']) == set(recovered_source_ids), name
sources = pl.read_parquet(root / 'recovery/source_observations.parquet')
assert not sources.select(pl.any_horizontal(pl.col('source_landing_page', 'declared_source_license', 'redistribution_status').is_null()).any()).item()
print(json.dumps(summary, indent=2))
print(f"PASS: {len(manifest['files'])} files; 2,489 recoveries included; 112 unconverged inputs excluded")
print('PASS: source attribution covers every retained record, including all 2,489 recoveries')
