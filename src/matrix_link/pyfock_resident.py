"""Persistent PyFock configuration and basis cache for LINK."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class PyFockResidentSession:
    """Keep PyFock imports and basis definitions resident across evaluations."""

    def __init__(
        self,
        atoms: Sequence[str],
        coordinates_angstrom: np.ndarray,
        *,
        basis_name: str,
        method: str,
        charge: int,
        processors: int,
    ) -> None:
        try:
            from pyfock import Basis, DFT, DFT_Grad, DFT_NumGrad, Mol
        except ImportError as exc:
            raise RuntimeError(
                "PyFock backend requested but pyfock is not installed"
            ) from exc
        self.Basis = Basis
        self.DFT = DFT
        self.DFT_Grad = DFT_Grad
        self.DFT_NumGrad = DFT_NumGrad
        self.Mol = Mol
        self.atoms = tuple(atoms)
        self.basis_name = str(basis_name)
        self.method = str(method)
        self.charge = int(charge)
        self.processors = max(1, int(processors))
        molecule = self.molecule(coordinates_angstrom)
        self._basis_payloads = {
            self.basis_name.casefold(): {
                "all": Basis.load(mol=molecule, basis_name=self.basis_name)
            }
        }

    def molecule(self, coordinates_angstrom: np.ndarray):
        coordinates = np.asarray(coordinates_angstrom, dtype=float)
        if coordinates.shape != (len(self.atoms), 3):
            raise ValueError("PyFock resident coordinates must have shape natoms x 3")
        payload = [
            [symbol, *map(float, xyz)]
            for symbol, xyz in zip(self.atoms, coordinates, strict=True)
        ]
        return self.Mol(atoms=payload, charge=self.charge)

    def basis(self, molecule, basis_name: str | None = None):
        name = str(basis_name or self.basis_name)
        key = name.casefold()
        payload = self._basis_payloads.get(key)
        if payload is None:
            payload = {"all": self.Basis.load(mol=molecule, basis_name=name)}
            self._basis_payloads[key] = payload
        return self.Basis(molecule, payload)

    def calculation(self, molecule, basis, *, method: str | None = None):
        return self.DFT(
            molecule,
            basis,
            xc=str(method or self.method),
            ncores=self.processors,
        )


__all__ = ["PyFockResidentSession"]
