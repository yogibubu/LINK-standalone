"""Certified finite-temperature Ritz occupations for a sparse spin channel."""

import numpy as np

from .calculator import _dense_route_memory_budget_bytes
from .localized_solver import SparseSymmetricMatrix
from .scc import spin_fermi_occupations


def sparse_fermi_projector(matrix, domains, count, temperature_kelvin, *, tail_tolerance=1.0e-12):
    """Adapt the lowest Ritz window until omitted occupation is bounded.

    No Fock/overlap AO matrix is densified. At very high temperature the
    eigenvectors may become quadratic storage; that storage is budgeted before
    expansion and is never described as a linear-scaling SP2 calculation.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh

    size = matrix.size
    rows, cols, values = matrix.rows, matrix.columns, matrix.values
    off = rows != cols
    operator = coo_matrix(
        (
            np.concatenate((values, values[off])),
            (np.concatenate((rows, cols[off])), np.concatenate((cols, rows[off]))),
        ),
        shape=(size, size),
    ).tocsr()
    window = min(size, max(count + (4 if temperature_kelvin > 0 else 1), 2))
    while True:
        if 96 * size * max(window, 1) > _dense_route_memory_budget_bytes():
            raise MemoryError("finite-temperature sparse Ritz workspace exceeds the memory budget")
        if size == 1:
            energies, coefficients = np.array([operator[0, 0]]), np.ones((1, 1))
        else:
            retained = min(window, size - 1)
            energies, coefficients = eigsh(
                operator,
                k=retained,
                which="SA",
                tol=1.0e-12,
                maxiter=max(1000, 10 * size),
                v0=np.sin(np.arange(size) + 1.0),
            )
            order = np.argsort(energies)
            energies, coefficients = energies[order], coefficients[:, order]
            if window == size:
                # Complete the one missing direction; this is vector algebra,
                # never a dense AO Fock diagonalization or a replacement SCF.
                last = np.linalg.qr(coefficients, mode="complete")[0][:, -1]
                energies = np.append(energies, last @ (operator @ last))
                coefficients = np.column_stack((coefficients, last))
                order = np.argsort(energies)
                energies, coefficients = energies[order], coefficients[:, order]
        residual = float(
            np.max(abs(operator @ coefficients - coefficients * energies), initial=0.0)
        )
        if residual > 1.0e-9:
            raise RuntimeError("sparse spin eigensolver failed its eigenpair residual certificate")
        occupations = spin_fermi_occupations(
            energies, count, multiplicity=count + 1, temperature_kelvin=temperature_kelvin
        )[0]
        tail_bound = float((size - window) * occupations[-1])
        if tail_bound <= tail_tolerance:
            break
        window = min(size, max(window + 4, 2 * window))
    left, right = domains.allowed_pair_arrays()
    projected = np.empty(len(left))
    for begin in range(0, len(left), 1024):
        end = min(begin + 1024, len(left))
        projected[begin:end] = np.einsum(
            "ij,j,ij->i", coefficients[left[begin:end]], occupations, coefficients[right[begin:end]]
        )
    return SparseSymmetricMatrix(size, left, right, projected), dict(
        energies=energies,
        occupations=occupations,
        omitted_occupation_bound=tail_bound,
        eigenpair_residual=residual,
        ritz_vectors=len(energies),
    )
