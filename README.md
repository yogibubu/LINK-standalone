# LINK standalone

## BDPCS3 release

The [BDPCS3 source bundle](standalone/) includes the HBF1 correction and
weighted IS1 reconstruction from LINK. It exports
\`refine_bdpcs3_hbf1(atoms, coordinates_angstrom)\` for a converged DPCS3
geometry and \`run_optimization_input(input_deck, run_dir=..., apply_bdpcs3=True)\`
for a combined calculation. The combined workflow writes the electronic
DPCS3 endpoint and the corrected BDPCS3 XYZ as separate files.

The [source manifest](standalone/source-manifest.json) records the source
commit and file checksums. Follow the [installation instructions](standalone/README.md)
for this bundle.


This repository is the standalone distribution of LINK (v0.1.0rc8).  It contains the
runtime components required for multi-backend geometry optimization:

- ORACLE for molecular perception and topology;
- SMITH for symmetry-oriented nonredundant internal coordinates;
- LINK for geometry optimization, derivative handling, transition-state
  workflows, and composite surfaces.

The distribution is independent of the nano-MATRIX monorepo.  The internal
Python package names retain their stable `matrix_*` namespace so that the
released implementation and its provenance remain unambiguous; no MATRIX
runtime installation is required.

The installation includes resident tblite, PySCF, and PyFock calculators.
They supply energies and gradients in the LINK process and therefore avoid an
external-program launch at every geometry iteration. Other electronic-structure
programs remain optional backend providers with separately configured
executables.

## Architecture

LINK is an external orchestrator for heterogeneous electronic-structure
workflows. A selected backend supplies energies, analytic or numerical
derivatives, and optional properties; the orchestration layer retains the
geometry, coordinate, and validation state. ORACLE performs continuous
molecular perception and records topology, fragments, mappings, and symmetry.
SMITH converts that information into a frozen, auditable SONIC coordinate
contract. LINK then performs the geometry optimization, including Hessian
transport and updates, trust-radius control, nonlinear coordinate realization,
convergence tests, and stationary-point validation.

The backend boundary is Cartesian. LINK can obtain gradients directly or by
parallel one-sided energy differences. When the backend exposes an electronic
state, the adapter can project and linearly extrapolate the density and
Hamiltonian (Fock) matrices together across geometry changes. Electron count,
spin, occupations, positive semidefiniteness, and state identity are checked
before reinjection; unsupported transfers fall back to a fresh backend guess.
This same contract supports file-based programs and in-process Python backends.

For transition states, the initial point group and reaction kernel are frozen.
Conserved coordinates remain in their normal SONIC families; only the reactive
region may use a dedicated mixed family when the endpoint connectivity changes.
Two-minimum searches separate exploration (path construction) from exploitation
(the standard LINK transition-state optimizer), with independent Hessian and
reaction-path certification.

The package is released under the BSD 3-Clause license.  This bundle was
assembled from nano-MATRIX commit `54123b2702d84177c73a7c1a813695c678945a51`;
the standalone source tree is intended to be versioned and tagged separately.

## Dependencies

The base installation includes the internal runtime layers for ORACLE, SMITH,
SONIC, and LINK, the resident tblite, PySCF, and PyFock calculators, and their
Python dependencies. ASE and `qc-iodata` are optional dependencies for other
backend adapters. Executable quantum-chemical programs remain external.

The final optimization at level Li obtains its default initial Hessian at
Li-1: HF/STO-3G for hybrid DFT, PBE0/def2-SVP for double-hybrid DFT or MP2, and
MP2 with the final basis for coupled-cluster calculations. An explicit Hessian
or an explicit request to disable the seed takes precedence.

## Installation

```bash
python -m pip install .
```

The release contains no campaign scratch data or manuscript build products.
The source tree is intended to be versioned independently and tested with the
same coordinate-rank and backend-contract checks used for the manuscript.

```bash
python -m pytest
```
