# Atomic shell spin constants

`spin_constants.json` transcribes the six shell-coupling constants per element
from `tblite/src/tblite/data/spin.f90`, revision
`66175172f1e80b899fd67f79128ee27b2be8dafa`.

The original source is available at:
https://github.com/tblite/tblite/blob/66175172f1e80b899fd67f79128ee27b2be8dafa/src/tblite/data/spin.f90

The JSON records the source file SHA-256, units, angular ordering and scientific
reference, DOI [10.1002/jcc.27185](https://doi.org/10.1002/jcc.27185).
It retains the upstream LGPL-3.0-or-later license; the corresponding GPL and
LGPL texts are bundled as `TBLITE_COPYING.md` and `TBLITE_COPYING_LESSER.md`.
No fitted MATRIX-specific scale or replacement constants are introduced.

The MATRIX SCF implementation uses these data with its existing independent
GFN2 functional. It does not invoke tblite at runtime. The tblite Python API
is used only as an independent reference in the qualification tests.
