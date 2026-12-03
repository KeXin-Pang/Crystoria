"""Reconstruct binary-decision metrics from the accompanying numerical export."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

import sys
root=Path(sys.argv[1])
if (root/'validation').is_dir(): root=root/'validation'
f=pd.read_parquet(root/'selective_predictions.parquet')
results=json.loads((root/'selective_results.json').read_text())
expected=np.where(f.frequency_thz>=-.1,0,np.where(f.frequency_thz>=-.5,1,2))
expected[~np.isfinite(f.frequency_thz)|~f.status.eq('complete')]=-1
np.testing.assert_array_equal(expected,f.prediction_decision)
np.testing.assert_array_equal(np.where(f.dft_stable,0,1),f.reference_binary_class)
for r in results.values():
    g=f[f.cohort.eq(r['cohort'])&f.model.eq(r['model'])&f.profile.eq(r['profile'])]
    if r['subgroup']!='all':g=g[g.domain.eq(r['subgroup'])]
    good=g[g.prediction_decision.ge(0)]
    counts=pd.crosstab(good.reference_binary_class,good.prediction_decision).reindex(index=range(2),columns=range(3),fill_value=0).to_numpy()
    binary=counts[:,[0,2]]
    np.testing.assert_array_equal(counts,r['decision_counts'])
    np.testing.assert_array_equal(binary,r['binary_matrix'])
    assert len(g)==r['requested'] and len(good)==r['completed']
    assert binary.sum()==r['decided'] and counts[:,1].sum()==r['borderline']
    np.testing.assert_allclose(np.trace(binary)/binary.sum(),r['accuracy'])
    np.testing.assert_allclose(np.mean(binary.diagonal()/binary.sum(axis=1)),r['balanced_accuracy'])
    np.testing.assert_allclose(binary.sum()/counts.sum(),r['coverage'])
    np.testing.assert_allclose(binary.diagonal()/counts.sum(axis=1),[r['stable_recall_full'],r['unstable_recall_full']])
    assert r['completed']+r['missing']==r['requested']
expected_requests = {'legacy_nonmetals': 19916, 'development_metals': 1024, 'confirmation_metals': 1024}
assert f.groupby('cohort').size().to_dict() == expected_requests
assert len(results) == 26 and f.benchmark_id.nunique() == 10470 and len(f) == 21964
print(f'PASS: {len(results)} evaluations, {len(f)} requests, {f.benchmark_id.nunique()} distinct references')
