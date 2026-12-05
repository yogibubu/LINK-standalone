# MATRIX–eT

This package makes the specialist [eT](https://etprogram.org/) electronic-
structure program a standard MATRIX backend. The scientific engine remains eT;
MATRIX supplies input generation, launch/status monitoring, result parsing and
the contract consumed by LINK and APOC.

The LINK contract covers both ground and excited states:

- HF, CC2, CCSD, CC3, CCSD(T) and CCSDT ground-state energies;
- CCS, CC2, CCSD, CC3 and CCSDT excitation energies, with an explicit
  singlet/triplet root manifold and selected root;
- analytical Cartesian gradients for ground-state HF/CCSD and excited-state
  all-electron EOM-CCSD;
- EOM-CCSD excited-state analytical gradients with frozen core are explicitly
  unsupported; LINK must use the energy-only numerical-gradient mode for that
  contract;
- adaptive numerical gradients built by LINK directly in SONIC space;
- an explicit Cartesian `3N` finite-difference mode retained only for
  diagnostics and compatibility;
- explicit charge, multiplicity, basis, memory and convergence settings.

`MATRIX_ET_EXE` selects the eT launch script. eT 2.5.1 or newer is recommended.
The transitional `write molden` option is used only when APOC must import a
wavefunction from an unmodified eT executable. It is not the persistent MATRIX
state format: APOC converts it immediately to TREXIO.

LINK owns geometry updates; eT is only the electronic-structure evaluator.  An
HF optimization with the released analytical gradient is launched with:

```bash
matrix link optimize molecule.xyzin \
  --run-dir run/et-hf-analytic --optimized-xyzin optimized.xyzin \
  --backend et --method HF --basis cc-pVDZ \
  --gradient-mode analytic --coordinate-kind sonic
```

The same calculation can deliberately ignore the eT gradient. eT then returns
energies only and LINK differentiates them along the active, totally symmetric
SONIC coordinates:

```bash
matrix link optimize molecule.xyzin \
  --run-dir run/et-hf-numerical --optimized-xyzin optimized-numerical.xyzin \
  --backend et --method HF --basis cc-pVDZ \
  --gradient-mode numerical --backend-workers 12 \
  --coordinate-kind sonic
```

Far from the minimum LINK uses one-sided differences; near convergence and in
the mandatory final refresh it uses two-sided differences. Independent SONIC
displacements run in parallel. For coordinate curvature `lambda` and energy
noise `delta E`, LINK uses
`h_fwd=(delta E/|lambda|)^1/2` and
`h_cent=(3 delta E s0/|lambda|)^1/3`. The characteristic length `s0` is
selected from the same chemical hard/soft classification used by LINK's
finite-predictor/constrained-corrector back-transformation. Step bounds, noise
sampling, hard/soft scales and the switch to the central stencil are explicit
optimizer controls. The Cartesian diagnostic is requested with
`--gradient-mode cartesian-numerical`; it is not the production numerical
optimization path.

For an excited state, add for example
`--electronic-state 2 --excited-states 4 --state-spin singlet`. All-electron
EOM-CCSD may use `--gradient-mode analytic`; CC2, CC3 and CCSDT currently use
LINK's energy-difference mode. EOM-CCSD with `--freeze-core` is an
energy-only contract: `--gradient-mode analytic` is rejected by the writer and
must be replaced by `--gradient-mode numerical`. `--freeze-core` is explicit
and is never inferred.
