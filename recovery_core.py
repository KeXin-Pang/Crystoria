"""Relaxation and phonon functions used for the recovered records."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time
import numpy as np
from ase import Atoms
from phonopy import Phonopy
from phonopy.harmonic.dynmat_to_fc import get_commensurate_points
from phonopy.structure.atoms import PhonopyAtoms

def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')

def payload(atoms):
    return dict(atomic_numbers=atoms.numbers.tolist(), lattice_matrix_angstrom=atoms.cell.array.tolist(),
                fractional_coordinates=atoms.get_scaled_positions().tolist())

def force_state(atoms, filtered):
    atomic = np.asarray(atoms.get_forces(), dtype=float)
    generalized = np.asarray(filtered.get_forces(), dtype=float)
    energy = float(atoms.get_potential_energy())
    volume = float(atoms.get_volume())
    if not (np.isfinite(atomic).all() and np.isfinite(generalized).all()
            and np.isfinite(energy) and np.isfinite(volume) and volume > 0):
        raise ValueError('Nonfinite force/energy or nonpositive volume')
    return dict(atomic_fmax=float(np.linalg.norm(atomic, axis=1).max()),
                filter_fmax=float(np.linalg.norm(generalized, axis=1).max()),
                energy_ev=energy, volume_angstrom3=volume)


def accepted_force(state, target):
    return state['atomic_fmax'] <= target and state['filter_fmax'] < target


def relax_endpoint(atoms, calculator, target, steps, destination=None):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    relaxed = atoms.copy()
    relaxed.calc = calculator
    filtered = FrechetCellFilter(relaxed)
    optimizer = FIRE(filtered, logfile=None)
    history = []
    handle = None
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        handle = (destination / 'relaxation_history.jsonl').open('x')
    started = time.monotonic()
    try:
        # Native FIRE steps are unchanged; both the physical and filter forces
        # must pass before terminating. Zero disables the filter-only early exit.
        for _ in optimizer.irun(fmax=0.0, steps=steps):
            state = dict(step=int(optimizer.nsteps), elapsed_seconds=time.monotonic()-started,
                         **force_state(relaxed, filtered))
            history.append(state)
            if handle:
                handle.write(json.dumps(state, allow_nan=False) + '\n')
                handle.flush()
            if accepted_force(state, target):
                break
        state = history[-1]
        passed = accepted_force(state, target)
        result = dict(converged=passed, steps=int(optimizer.nsteps), initial=history[0], final=state,
                      reason='atomic_and_filter_force_converged' if passed else 'additional_step_limit',
                      structure=payload(relaxed), elapsed_seconds=time.monotonic()-started)
        if destination is not None:
            save(destination / 'relaxation.json', result)
        return relaxed, result
    finally:
        if handle:
            handle.close()

def mass_policy(atoms):
    from phonopy.structure.atoms import atom_data
    prepared = atoms.copy()
    masses = []
    overrides = {}
    for number, symbol, ase_mass in zip(atoms.numbers, atoms.get_chemical_symbols(), atoms.get_masses()):
        value = atom_data[int(number)][3]
        if value is None:
            if symbol != 'Pu' or not np.isclose(ase_mass, 244.06421, atol=1e-8, rtol=0):
                raise ValueError(f'Unreviewed missing atomic mass: {symbol}, {ase_mass}')
            value = float(ase_mass)
            overrides[symbol] = dict(mass_amu=value, source='ASE default Pu-244 isotope mass')
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid atomic mass for {symbol}')
        masses.append(float(value))
    prepared.set_masses(masses)
    return prepared, dict(masses_amu=masses, missing_mass_overrides=overrides,
                         ordinary_masses='unchanged Phonopy defaults')


def build_phonon(atoms, settings):
    from production_core import _build_repaired_phonopy
    prepared, metadata = mass_policy(atoms)
    protocol = dict(supercell_matrix=settings['supercell_matrix'], primitive_matrix='P',
                    phonopy_symprec=settings['phonopy_symprec'],
                    niggli_retry_lattice_round_decimals_sequence=[7, 6])
    phonon, conditioned, repair = _build_repaired_phonopy(prepared, protocol)
    metadata.update(repair)
    if len(phonon.primitive) != len(atoms):
        raise ValueError('Repair changed the working-cell atom count')
    metadata['phonopy_version'] = importlib.metadata.version('phonopy')
    metadata['ase_version'] = importlib.metadata.version('ase')
    return phonon, conditioned, metadata

def evaluate(atoms, matrix, distance, calculator, destination, *, mesh=None, prebuilt_phonon=None):
    from production_core import _equflash_batch_predictions
    p=prebuilt_phonon if prebuilt_phonon is not None else Phonopy(PhonopyAtoms(symbols=atoms.get_chemical_symbols(),cell=atoms.cell.array,
                          scaled_positions=atoms.get_scaled_positions()),
              supercell_matrix=np.asarray(matrix,dtype=int),primitive_matrix='P',symprec=1e-5)
    p.generate_displacements(distance=distance,is_diagonal=False)
    structures=[]
    for i,cell in enumerate(p.supercells_with_displacements):
        a=Atoms(symbols=cell.symbols,cell=cell.cell,scaled_positions=cell.scaled_positions,pbc=True)
        a.info['sample_id']=str(i);structures.append(a)
    predictions,failures=_equflash_batch_predictions(structures,calculator,256)
    if failures: raise ValueError(str(failures))
    forces=np.stack([predictions[str(i)][1] for i in range(len(structures))])
    p.forces=forces-forces.mean(axis=1,keepdims=True)
    p.produce_force_constants();p.symmetrize_force_constants()
    if mesh is None:
        q=get_commensurate_points(np.asarray(matrix,dtype=int))
        p.run_qpoints(q);f=np.asarray(p.qpoints.frequencies)
    else:
        p.run_mesh([mesh]*3,is_mesh_symmetry=True,is_gamma_center=False)
        q=np.asarray(p.mesh.qpoints);f=np.asarray(p.mesh.frequencies)
    p.run_qpoints([[0,0,0]]);gamma=np.asarray(p.qpoints.frequencies)
    if not np.isfinite(f).all(): raise ValueError('Nonfinite model frequencies')
    np.savez_compressed(destination,forces=forces,force_constants=p.force_constants,qpoints=q,frequencies_thz=f,gamma_frequencies_thz=gamma)
    minimum=float(f.min())
    return dict(minimum_commensurate_thz=minimum,stable_at_minus_point1=minimum>=-.1,
                below_unstable_boundary=minimum<-.5,stable_at_zero=minimum>=0,
                num_displacements=len(structures),supercell_atoms=len(p.supercell),
                matrix=matrix,displacement_angstrom=distance,gamma_minimum_thz=float(gamma.min()),sha256=checksum(destination))


def relax_with_continuations(atoms, calculator, continuation_segments=2):
    """Run the original 200-step relaxation, then up to two continuation segments."""
    from ase.filters import FrechetCellFilter
    from production_core import _relax
    if continuation_segments not in (0, 1, 2):
        raise ValueError("At most two continuation segments are supported")
    relaxed, _ = _relax(atoms, calculator, fmax=0.03, steps=200)
    state = force_state(relaxed, FrechetCellFilter(relaxed))
    segments = []
    for _ in range(continuation_segments):
        if accepted_force(state, 0.03):
            break
        relaxed, record = relax_endpoint(relaxed, calculator, 0.03, 200)
        segments.append(record)
        state = record["final"]
    return relaxed, dict(converged=accepted_force(state, 0.03), final=state,
                         initial_step_limit=200, continuation_segments=segments)
