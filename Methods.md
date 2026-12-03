# Physical Methods and Data Conventions

## Collection and Selection

The revised collection contains 2,518,716 ordered three-dimensional crystal structures, 29,505,452 primitive-cell atoms, 89 elements and 208 space-group types. Primitive cells contain 1-48 atoms. The contributing databases are Alexandria, Materials Project, JARVIS, NIMS HeuslerDB and OQMD. Some Alexandria and Materials Project records were obtained through the MatterGen compilations. Original sources and intermediate processing remain separately attributed.

The initial selection requires every retained admissible source hull estimate to be <= 0.100 eV/atom. Minimum and maximum source estimates are retained separately. The maximum controls admission; the source-to-relaxed comparison uses the hull estimate associated with the original structure calculation. Source-specific values and model endpoint hull estimates must not be treated as interchangeable.

## Structural Identity and Handedness

Primitive-cell standardization uses a positional tolerance of 0.01 angstrom, an angular tolerance of 5 degrees and six-decimal fractional coordinates. Geometric deduplication checks periodic, species-preserving correspondences using proper rotations; source representatives are not chosen by their stability labels. `deduplicate.py` implements this original identity comparison.

The revision removes all 133,195 generated inversion partners and merges 218 directly verified inversion-related source counterparts. One handed representation is retained for each accepted source crystal. The right-screw space-group type is selected for the 11 enantiomorphic pairs; other source-chiral structures use the deterministic geometric comparison in `symmetry_hand.py`.

For 71,293 records, fractional coordinates of both source and relaxed structures are inverted modulo one while lattice and species order remain unchanged. The original calculated coordinates, calculation identifiers, retained representatives and removed-member links are preserved. Energy and phonon frequency are parity-even quantities and retain their calculation identity. No additional calculation is implied by the coordinate transformation.

## Relaxation and Recovery

EquFlashV2-45M-OAM relaxes the lattice and atomic positions with FIRE and a 0.03 eV/angstrom maximum-force target, initially for at most 200 steps. Continued relaxation starts at the last accepted endpoint and adds at most two 200-step segments. Both atomic and cell-filter forces are checked in the continuation procedure. `recovery_core.py` contains the original continuation and recovered-phonon functions.

Of 2,601 initially unconverged structures, 2,489 subsequently converged and yielded finite phonon results. They are included in the final population. The remaining 112 are listed separately and have no assigned phonon class. The calculation exclusion rate is 112/2,519,046 = 0.0044%, before removal of the 218 verified source counterparts.

## Energies

Relaxed-structure total energies are aligned with Materials Project 2020 corrections and compared with the fixed phase diagram identified in `configs/reference_assets.json`. The data contain signed hull distances. A nonnegative hull distance is obtained as max(0, signed distance). When no precomputed chemical-subspace diagram covers a composition, `PatchedPhaseDiagram` minimizes its decomposition energy by SLSQP over compatible stable phases from the same fixed reference collection; `phase_diagram_fallback` records this numerical route. Supplementary Fig. S2 uses the 994,884 precomputed-subdiagram evaluations to keep one numerical route, whereas Fig. 3 retains all 2,518,716 estimates from the same fixed reference. The two reference assets are provided in the data archive, not in the Git repository, and retain their source terms. See `HULL_METHOD.md` for the implementation and reference-file checksums.

## Phonons and Classification

The principal calculation uses 2 x 2 x 2 supercells, 0.01 angstrom atomic displacements and a shifted 12 x 12 x 12 wave-vector mesh. The mean force is removed for each displaced supercell, and reconstructed force constants are symmetrized. The minimum sampled frequency is retained without clipping; imaginary frequencies have negative values.

| Class | Minimum frequency (THz) | Code | Records |
|---|---|---:|---:|
| Stable | >= -0.1 | 0 | 1,733,459 |
| Borderline | >= -0.5 and < -0.1 | 1 | 253,238 |
| Unstable | < -0.5 | 2 | 532,019 |

`methods/calculation_metadata.parquet` records the actual protocol for every retained record. The original production implementation accounts for 2,513,878 records. A frozen-endpoint phonon replay accounts for 2,349 records. The recovered records comprise 2,312 direct calculations and 177 calculations using the recorded cell-conditioning or mass preparation. These implementation details reproduce existing results; they do not change the common supercell, displacement or mesh settings. Recovered phonon input geometries and any preparation details are in `recovery/verified_records.json`.

The 177 prepared cases use the existing bounded lattice-rounding route and recorded Phonopy masses, with the explicitly recorded Pu isotope-mass fallback where necessary. Calculations on an inverted display geometry need not reproduce a finite-mesh minimum exactly; the calculation command therefore uses the original calculated geometry.

## Validation

The published DFT binary labels remain unchanged. The original fixed-DFT-geometry comparison and the revised Stable/Unstable decision evaluation are stored separately. In the latter, Borderline predictions remain undecided and are excluded from accuracy and balanced accuracy; the individual predictions retain enough information to reconstruct every denominator. Balanced accuracy is the mean of the two class recalls among the decided structures. A failed calculation is not a stable prediction.

The full-workflow benchmark includes 512 metals, half magnetic and half nonmagnetic, and 256 nonmetals selected from the 9,958-reference set. Both populations contain equal DFT-stable and DFT-unstable counts. The nonmetals were selected by crystal system, working-cell atom count and number of elements before model evaluation (seed 20261202). Both models relax the cell and atomic positions to 0.03 eV/angstrom with an initial 200-step limit. The 2 x 2 x 2 and 3 x 3 x 3 comparisons then use the same model-relaxed geometries, 0.01 angstrom displacements and shifted 12 x 12 x 12 sampling.

Frequency errors compare model and DFT minima at matching reference wavevectors. Both nonmetal comparisons, on fixed DFT geometries and model-relaxed geometries, use all reported minima. Metallic frequency errors use negative DFT minima; stable minima reported only as zero remain in the classification benchmark but not in the frequency-error calculation. Classification of model-relaxed structures uses the shifted mesh and the unchanged published DFT labels.

For EquFlashV2, the 512 metals and 256 nonmetals are also checked on complete Gamma-centred 12 x 12 x 12 meshes using the same relaxed geometries and force constants. Shifted 24 x 24 x 24 sampling and adding Gamma to the shifted 12 x 12 x 12 mesh are separate checks. The dated benchmark supplement provides the individual results, complete Gamma-centred spectra and reproduction instructions.
