# Crystoria

Crystoria links the thermodynamic and dynamical stability of **2,518,716 representative inorganic crystal structures**. It covers 89 elements and 208 space-group types, with 1–48 atoms per primitive cell. Each record pairs the initial and relaxed geometries with formation energies, energies relative to the convex hull, and minimum phonon frequencies. These quantities support joint screening for thermodynamic and dynamical stability.

This repository provides tools to read the structures, reproduce stability statistics, run the relaxation and phonon workflows, and check benchmark predictions against density-functional calculations.

## Data Access

[Data, methods and benchmarks on Zenodo](https://doi.org/10.5281/zenodo.24772503) · [Dataset on Hugging Face](https://huggingface.co/datasets/kexinpang/Crystoria)

## Installation

Use Python 3.12 in a separate environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests -v
```

The examples below assume that the data archive is extracted next to this repository as `../Crystoria_dataset_1.0.1`. The full dataset is not committed to GitHub.

```sh
python verify_dataset.py ../Crystoria_dataset_1.0.1
python crystoria.py stats --data ../Crystoria_dataset_1.0.1
python assemble_dataset.py --data ../Crystoria_dataset_1.0.1 --output labels.parquet
python reproduce_statistics.py --data ../Crystoria_dataset_1.0.1 --output statistics
python verify_benchmarks.py ../Crystoria_dataset_1.0.1
```

## Structures and Properties

Each record includes source and relaxed atomic coordinates, source hull energies, relaxed-structure energies, minimum phonon frequency, stability class, source correspondence, and the coordinate transformation, where used. Original calculated coordinates are retained alongside the chosen handed representation.

The classes are Stable for minimum frequency >= -0.1 THz, Borderline for -0.5 <= minimum frequency < -0.1 THz, and Unstable for minimum frequency < -0.5 THz. Class codes are 0, 1 and 2, respectively. Energies and frequencies refer to the original calculations, including when coordinates are inverted.

```sh
python crystoria.py export --data ../Crystoria_dataset_1.0.1 --record-id RECORD_ID --geometry relaxed --output structure.cif
python crystoria.py select --data ../Crystoria_dataset_1.0.1 --output stable-selection.parquet
python crystoria.py energetics --data ../Crystoria_dataset_1.0.1 --record-id RECORD_ID --output energetics.json
python normalize_handedness.py structure.cif normalized.json
```

Replace `RECORD_ID` with an identifier returned by `assemble_dataset.py`. `select` combines the nonnegative relaxed-structure hull limit of 100 meV/atom with the Stable frequency criterion. It does not apply a second source-energy filter. `energetics` recomputes MP2020 corrections and the fixed-reference hull from archived energy and calculated geometry. It verifies reference-file hashes before opening the upstream phase-diagram pickle.

## Model Calculations

The calculation engine is EquFlashV2-45M-OAM. `configs/model.json` identifies the upstream revision, official checkpoint URL and SHA256. Install the pinned GGNN inference dependencies in a separate environment, apply the compatibility patch described in `upstream-patches/README.md`, and obtain the checkpoint from its official source. Neither upstream source nor weights are included here. `requirements-model-observed.txt` records the original calculation environment.

```sh
python crystoria.py calculate --data ../Crystoria_dataset_1.0.1 --record-id RECORD_ID --checkpoint /path/to/equflashv2_oam.pt --device cuda --output calculation.json
python crystoria.py calculate --data ../Crystoria_dataset_1.0.1 --record-id RECORD_ID --checkpoint /path/to/equflashv2_oam.pt --device cuda --relax --output relaxation.json
```

Without `--relax`, the code evaluates the archived calculated endpoint, or the archived phonon input for a recovered record. With `--relax`, it starts from the original source geometry and uses 200 relaxation steps followed, when needed, by up to two 200-step continuations. Unconverged calculations do not receive stability labels. The default phonon protocol is selected per record from `methods/calculation_metadata.parquet`.

`Methods.md` describes the physical settings and data conventions. `HULL_METHOD.md` explains the two numerical routes used with the same fixed reference phase collection. The `phase_diagram_fallback` flag identifies the SLSQP route, not a change of reference phases or their energies.

## Publication Benchmarks

The separate `Crystoria_benchmark_results_1.0.1.zip` supplement contains the complete 256-nonmetal model-relaxation benchmark, the 512-metal comparisons, and complete-mesh checks for all 768 structures. It includes individual predictions, reference identifiers, calculation settings, numerical scores and 768 Gamma-centred spectra. These benchmark structures do not add records to the main database. After extracting the supplement, run:

```sh
python verify_publication_benchmarks.py ../Crystoria_benchmark_results_1.0.1
```

This verifies file integrity, classification counts, accuracy and balanced accuracy, nonmetal frequency errors, paired scores and complete Gamma-centred spectra. The fixed-DFT-geometry comparison on 9,958 references remains available in the dataset's `validation/` directory and is reproduced by `benchmark_metrics.py`. `verify_benchmarks.py` verifies the 21,964 retained fixed-geometry and metal model/protocol requests in the dataset.

## Licenses

Original Crystoria code is licensed under MIT. The GGNN compatibility patch and its upstream notice retain **CC BY-NC-SA 4.0** and are excluded from the MIT grant. The official EquFlashV2 checkpoint has a separate CC BY 4.0 declaration. Data retain the author-data and source-specific terms in the dataset archive; the code license does not replace them. See `THIRD_PARTY_NOTICES.md` and `CITATION.cff`.
