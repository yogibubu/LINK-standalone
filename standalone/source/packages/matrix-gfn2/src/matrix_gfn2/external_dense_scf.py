"""Prepare the existing native dense GFN2 functional without solving SCF.

Experimental adapter for fragment-orbital solvers. The 21--63-atom route
uses dense D4 preparation; larger dense electronic systems use the same
packed dispersion preparation as the production SCF.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from . import calculator as model_api


@dataclass(frozen=True)
class NativeDenseSCFFunction:
    energy_fock: Callable
    gradient: Callable

    def __call__(self, density):
        return self.energy_fock(density)


def prepare_native_dense_scf_function(
    calculator, coordinates_angstrom: np.ndarray, *, model_result=None,
    complete_energy: bool = False,
):
    """Return model and Fock/energy callback; perform no global eigensolve."""
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    minimum_atoms = 1 if complete_energy else 21
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not minimum_atoms <= len(xyz) <= 512:
        raise ValueError(f"external dense SCF preparation supports {minimum_atoms}--512 atoms")
    coordinates = xyz * model_api.ANGSTROM_TO_BOHR
    if model_result is None:
        model_result = calculator._model(coordinates, relocate_basis=False)
    basis, overlap, dipole, second, core, partition, *_ = model_result
    native = calculator._active_native_context
    if native is None:
        raise RuntimeError("native integral context unavailable")
    if not getattr(calculator, "_active_native_model_prepared", False):
        operators = (
            model_api.prepare_cumulative_multipole_operators(
                overlap, dipole, second, coordinates, basis.spherical_atom,
            )
            if dipole is not None and second is not None
            else model_api.prepare_pair_cumulative_multipole_operators(
                calculator._post_scf_pair_integrals,
                coordinates, basis.spherical_atom,
            )
        )
        native.update_dense_model(
            core, overlap, operators, partition.orbital_shell,
            partition.reference_population, calculator._valence,
        )
    coordination = calculator._active_coordination
    if coordination is None:
        raise RuntimeError("coordination state unavailable")
    interaction = model_api.shell_interaction_operator(coordinates, partition)
    if not isinstance(interaction, np.ndarray):
        raise RuntimeError("external SCF requires the dense interaction matrix")
    solvent_static = 0.0
    if complete_energy and calculator.alpb_parameters is not None:
        solvent_matrix, solvent_static = model_api.alpb_scc_interaction_matrix_hartree(
            coordinates, calculator._atomic_number_array, calculator.alpb_parameters,
        )
        owners = np.asarray(partition.shell_atom)
        interaction = interaction + solvent_matrix[np.ix_(owners, owners)]
    effective_radii = calculator._base_multipole_radii + (
        5.0 - calculator._base_multipole_radii
    ) / (1.0 + np.exp(-4.0 * (
        coordination - calculator._valence_coordination - 1.2
    )))
    anisotropic_parameters = model_api.AnisotropicParameters(
        effective_radii,
        np.asarray([item.dipole_xc for item in calculator._element_values]),
        np.asarray([item.quadrupole_xc for item in calculator._element_values]),
    )
    sparse_dispersion = len(xyz) >= 64
    anisotropic_geometry = (
        model_api.prepare_anisotropic_geometry_sparse(
            coordinates, anisotropic_parameters, cutoff_bohr=64.0,
        )
        if sparse_dispersion else model_api.AnisotropicGeometry(
            *native.anisotropic_geometry(
                coordinates, anisotropic_parameters.damping_radius_bohr,
                anisotropic_parameters.a3, anisotropic_parameters.a5,
            )
        )
    )
    d4_parameters = calculator._d4_parameters
    if sparse_dispersion:
        d4_cn, _ = model_api.d4_coordination_sparse(
            coordinates,
            model_api._covalent_radii()[calculator._atomic_number_array - 1],
            calculator._electronegativities, cutoff_bohr=40.0,
        )
        d4_prepared = model_api.prepare_d4_geometry_sparse(
            coordinates, d4_cn, calculator._d4_models, d4_parameters,
            cutoff_bohr=50.0,
        )
        d4_rows = np.asarray(d4_prepared.rows, dtype=np.int64)
        d4_columns = np.asarray(d4_prepared.columns, dtype=np.int64)
        d4_ratio = np.asarray(d4_prepared.ratio, dtype=float)
        d4_pair_factor = np.asarray(d4_prepared.pair_factor, dtype=float)
    else:
        d4_cn = model_api._d4_coordination(
            calculator.atomic_numbers, coordinates, model_api._covalent_radii(),
            calculator._electronegativities,
        )
        d4_prepared = model_api.prepare_d4_geometry(
            coordinates, d4_cn, calculator._d4_models, d4_parameters,
        )
        d4_rows, d4_columns = model_api.triangular_indices(
            len(coordinates), diagonal=False,
        )
        d4_rows = np.asarray(d4_rows, dtype=np.int64)
        d4_columns = np.asarray(d4_columns, dtype=np.int64)
        d4_ratio = np.asarray(d4_prepared.ratio[d4_rows, d4_columns], dtype=float)
        d4_pair_factor = np.asarray(
            d4_prepared.pair_factor[d4_rows, d4_columns], dtype=float,
        )
    native.configure_scf({
        "interaction": np.asarray(interaction, dtype=float),
        "third_order": np.asarray(partition.third_order_hartree, dtype=float),
        "anis_dipole_xc": np.asarray(anisotropic_parameters.dipole_xc, dtype=float),
        "anis_quadrupole_xc": np.asarray(anisotropic_parameters.quadrupole_xc, dtype=float),
        "anis_left": np.asarray(anisotropic_geometry.left, dtype=np.int64),
        "anis_right": np.asarray(anisotropic_geometry.right, dtype=np.int64),
        "anis_displacement": np.asarray(anisotropic_geometry.displacement, dtype=float),
        "anis_f3": np.asarray(anisotropic_geometry.f3, dtype=float),
        "anis_f5": np.asarray(anisotropic_geometry.f5, dtype=float),
        "anis_distance2": np.asarray(anisotropic_geometry.distance2, dtype=float),
        "d4_frequency_weights": np.asarray(d4_prepared.frequency_weights, dtype=float),
        "d4_weights": np.asarray(d4_prepared.weights, dtype=float),
        "d4_weight_derivatives": np.asarray(d4_prepared.weight_derivatives, dtype=float),
        "d4_reference_charges": np.asarray(d4_prepared.reference_charges, dtype=float),
        "d4_references": np.asarray(d4_prepared.references, dtype=float),
        "d4_mask": np.asarray(d4_prepared.mask, dtype=float),
        "d4_effective": np.asarray(d4_prepared.effective, dtype=float),
        "d4_hardness": np.asarray(d4_prepared.hardness, dtype=float),
        "d4_rows": d4_rows,
        "d4_columns": d4_columns,
        "d4_ratio": d4_ratio,
        "d4_pair_factor": d4_pair_factor,
    })
    if not complete_energy:
        return basis, overlap, core, partition, native.scf_state_fock

    # The spin-independent geometry terms use the same owners and cutoffs as
    # GFN2Calculator. No reference SCF or fitted energy offset is required.
    geometry_energy = model_api.repulsion_energy(
        calculator.atomic_numbers, coordinates, model_result[6],
    ) + solvent_static
    neutral = None
    neutral_for_gradient = None
    atm_gradient = None
    if len(xyz) >= 3:
        if sparse_dispersion:
            neutral = model_api.d4_two_body_sparse(
                np.zeros(len(xyz)), d4_prepared, d4_parameters,
            )
            atm = model_api.atm_three_body_energy_gradient_sparse(
                coordinates, neutral, cutoff_bohr=25.0,
                s9=d4_parameters.s9, a1=d4_parameters.a1, a2=d4_parameters.a2,
            )
            geometry_energy += atm.energy_hartree
            neutral_for_gradient = (neutral, atm)
        else:
            neutral = model_api.d4_two_body(
                coordinates, np.zeros(len(xyz)), d4_cn, calculator._d4_models,
                d4_parameters, prepared=d4_prepared,
            )
            atm_energy, atm_gradient = native.atm_energy_gradient(
                coordinates, neutral.c6, neutral.c8,
                neutral.c6_coordination_derivative,
                model_api._covalent_radii()[calculator._atomic_number_array - 1],
                calculator._electronegativities,
                s9=d4_parameters.s9, a1=d4_parameters.a1, a2=d4_parameters.a2,
            )
            geometry_energy += atm_energy
            neutral_for_gradient = neutral

    def full_energy_fock(density):
        fock, energy = native.scf_state_fock(density)
        return fock, float(energy + geometry_energy)

    def gradient(density, weighted_density):
        from .multipole import AtomicMultipoles

        shell_q, charges, dipoles, quadrupoles = native.dense_observables(density)
        multipoles = AtomicMultipoles(charges, dipoles, quadrupoles)
        d4 = (model_api.d4_two_body_sparse(charges, d4_prepared, d4_parameters)
              if sparse_dispersion else model_api.d4_two_body(
                  coordinates, charges, d4_cn, calculator._d4_models,
                  d4_parameters, prepared=d4_prepared))
        result = model_api._analytic_gradient_pair_packed(
            density=density, weighted_density=weighted_density, basis=basis,
            coordinates=coordinates, atomic_numbers=calculator.atomic_numbers,
            atom_parameters=model_result[6], orbital_parameters=model_result[7],
            partition=partition, shell_interaction=interaction, shell_q=shell_q,
            multipoles=multipoles, anisotropic_parameters=anisotropic_parameters,
            anisotropic_geometry=anisotropic_geometry, d4=d4,
            d4_parameters=d4_parameters, neutral_d4=neutral_for_gradient,
            valence=calculator._valence, integrals=calculator._post_scf_pair_integrals,
            spherical_domains=calculator._post_scf_pair_domains,
            element_values=calculator._element_values,
            base_multipole_radii=calculator._base_multipole_radii,
            valence_coordination=calculator._valence_coordination,
            electronegativities=calculator._electronegativities,
            native_context=native, atm_gradient_override=atm_gradient,
        )
        if calculator.alpb_parameters is not None:
            result += model_api.alpb_fixed_charge_energy_gradient_hartree(
                coordinates, calculator._atomic_number_array, charges, calculator.alpb_parameters,
            )[1]
        return result

    return basis, overlap, core, partition, NativeDenseSCFFunction(full_energy_fock, gradient)


def prepare_matched_dense_response_kernel(calculator, orbital_state):
    """Use the density-response kernel with this dense SCF route's cutoffs."""
    kernel = calculator.density_response_kernel(orbital_state)
    coordinates = np.asarray(orbital_state.coordinates_bohr, dtype=float)
    if len(coordinates) < 64:
        return kernel
    coordination, _ = model_api.d4_coordination_sparse(
        coordinates,
        model_api._covalent_radii()[calculator._atomic_number_array - 1],
        calculator._electronegativities, cutoff_bohr=40.0,
    )
    prepared = model_api.prepare_d4_geometry_sparse(
        coordinates, coordination, calculator._d4_models,
        calculator._d4_parameters, cutoff_bohr=50.0,
    )
    anisotropic_geometry = model_api.prepare_anisotropic_geometry_sparse(
        coordinates, kernel.anisotropic_parameters, cutoff_bohr=64.0,
    )
    return replace(
        kernel, d4_prepared=prepared, d4_coordination=coordination,
        anisotropic_geometry=anisotropic_geometry,
    )
