# Fixed-Reference Hull Evaluation

Crystoria uses one frozen Materials Project reference phase collection for relaxed-structure hull energies. The `phase_diagram_fallback` field records the numerical evaluation route; it does not indicate a different reference database, substituted phase energies, or a missing hull value.

`PatchedPhaseDiagram` first uses a precomputed chemical-subspace diagram that covers the target composition. If no such diagram is available, it selects compatible stable phases from the same fixed collection and minimizes the decomposition energy by sequential least-squares programming (SLSQP). Compatible phases contain only elements present in the target composition, and their nonnegative amounts satisfy the target elemental composition. The archived implementation uses pymatgen 2025.10.7, with an SLSQP tolerance of 1e-8 and a maximum of 1,000 iterations.

| `phase_diagram_fallback` | Numerical route | Structures | Fraction |
|---|---|---:|---:|
| `false` | Precomputed chemical-subspace diagram | 994,884 | 39.50% |
| `true` | SLSQP using compatible stable phases from the same fixed reference collection | 1,523,832 | 60.50% |
| Total | Both routes | 2,518,716 | 100.00% |

Supplementary Fig. S2 uses the 994,884 precomputed-subdiagram evaluations to keep the source-to-relaxed comparison on one numerical route. Fig. 3 uses all 2,518,716 relaxed-structure hull estimates from the same fixed reference collection. The S2 selection does not remove the other records from the database or from the joint thermodynamic-dynamical statistics.

The reference files, including those used for the recovered structures, are unchanged:

| Reference file | SHA256 |
|---|---|
| `2023-02-07-ppd-mp.pkl.gz` | `f7fc992230e88dcf26bab2e85fa1ed4fdf6b047c06479bfd8b7a1e003f242d1e` |
| `2023-02-07-mp-elemental-reference-entries.json.gz` | `9fd6ef848a91c88840a0d1709b5856d0edb4af22095237e59db52f2acd6bbf79` |

`endpoint_signed_hull_mev_atom` retains the signed energy distance. Its nonnegative counterpart is `max(0, endpoint_signed_hull_mev_atom)`. This documentation clarification changes no structure, energy, frequency, classification, reference file, or population statistic.

Implementation reference: [pymatgen PatchedPhaseDiagram documentation](https://pymatgen.org/pymatgen.analysis.html#pymatgen.analysis.phase_diagram.PatchedPhaseDiagram). The archived version specified above identifies the implementation used to generate these data.
