# LINK standalone — full dependencies

This is an explicit snapshot of working sources, including uncommitted changes.
The parent Git HEAD is context only. `source-manifest.json` records exact source
and distribution file SHA-256 hashes, requested extras, selected tests, and
qualification status. The manifest is an integrity inventory, not a signature.

Full dependency bundle, including GF and SWITCH; not minimal. XYZ setup/doctor commands have not been implemented. Canonical optimize_geometry consumes a qualified XY ZIN/SONIC contract; this package adds no geometry preprocessing semantics. eT needs a separately installed executable. No installed or scientific qualification is claimed.

Use Python >=3.11 in a fresh environment on macOS or Linux, with the compilers
required by the bundled native source projects.
`python install.py --verify-only` is a lightweight integrity check. Installation
with `python install.py` may compile native kernels.
It installs every bundled project together, selected extras, the thin profile,
and pytest; public dependencies require network access. There is no wheelhouse,
offline promise, dependency lock, archive, or publication in this source export.
Component source directories retain native sources, package/runtime data and
license notices. Public dependencies and external QM programs retain their own
license requirements; the root LICENSE does not relicense them.

The installed `link_standalone` package lazily aliases canonical typed APIs. For example:

```python
from link_standalone import QMScanBackend, OptimizerSettings, optimize_geometry
backend = QMScanBackend(name="pyscf", method="HF", basis="sto-3g")
settings = OptimizerSettings()
# optimize_geometry("qualified.xyzin", run_dir="new-run", backend=backend,
#                   settings=settings)
```

The commented call is a scientific launch requiring normal MATRIX authorization
and a qualified coordinate contract. No new XYZ/geometry semantics are supplied.
Full TS discovery uses the named canonical preparation/run APIs in the manifest;
their request, checkpoint and authorization contracts remain authoritative.

After installation, clear PYTHONPATH and run
`python -I test_api.py`. For installed-source parent regression tests, copy ONLY
the exported `source/tests`, `source/config` and (when present) `source/data` and `source/docs`
into a new temporary directory
outside this export and the parent checkout; do not copy parent conftest.py.
Copy each additional `test_fixtures` file to the same relative path in that
temporary tree, including data-only package fixtures; do not copy package code.
From that directory run `python -I -m pytest --import-mode=importlib --noconftest`
followed by the exact node IDs in `source-manifest.json` under `parent_tests`.
This avoids the parent's all-package source-path bootstrap and uses installed
scientific packages. The selected tests are small contracts, not a full campaign.
No test result or source freeze is certified by exporting or installing.

Keep existing manuscripts, data, checkpoints and project materials in the parent
destination repository. This `standalone/` directory is additive and the exporter
refuses to overwrite an existing output. Preserve successful calculation state;
installation does not authorize or launch new electronic work.
