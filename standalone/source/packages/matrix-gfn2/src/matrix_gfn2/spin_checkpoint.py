"""Portable, atomic, bounded spin checkpoints; never deserialize executable objects."""

from dataclasses import fields, is_dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def gfn2_source_sha256():
    """Fingerprint Python solver sources and packaged model data."""
    root = Path(__file__).parent
    digest = sha256()
    for source in sorted((*root.glob("*.py"), *root.glob("data/*"))):
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    return digest.hexdigest()


class SpinCheckpoint:
    """One compressed numeric snapshot, strictly bound to the scientific request.

    No hostname, Python ABI or hardware identifier enters the identity. Source,
    parameters, geometry, state, temperature, solvent and locality do enter it.
    An incompatible or corrupted snapshot fails explicitly, never silently restarts.
    """

    def __init__(
        self, calculator, xyz, path, *, purpose="scf", reference=None, seed=None, controls=None
    ):
        self.path = None if path is None else Path(path)
        if self.path is None:
            self.identity = None
            return
        self.identity = dict(
            schema="matrix.spin.checkpoint.v1",
            purpose=purpose,
            source_sha256=gfn2_source_sha256(),
            atomic_numbers=list(calculator.atomic_numbers),
            coordinates_angstrom=np.asarray(xyz).tolist(),
            charge=calculator.base.charge,
            multiplicity=calculator.base.multiplicity,
            options=calculator._checkpoint_options,
            environment={
                k: v for k, v in sorted(os.environ.items()) if k.startswith("MATRIX_GFN2_")
            },
        )
        self.identity["execution_controls"] = controls or {}
        self.identity["initial_density_sha256"] = (
            None if seed is None else sha256(np.asarray(seed, dtype=float).tobytes()).hexdigest()
        )
        if reference is not None:
            state_hash = sha256()
            for matrix in (reference.density_alpha, reference.density_beta):
                if isinstance(matrix, np.ndarray):
                    state_hash.update(matrix.tobytes())
                else:
                    for value in (matrix.rows, matrix.columns, matrix.values):
                        state_hash.update(value.tobytes())
            self.identity["reference_density_sha256"] = state_hash.hexdigest()
        # Fail early on options that cannot form a portable identity.
        json.dumps(self.identity, allow_nan=False)

    def save(self, value):
        if self.path is None:
            return
        arrays = {}

        def encode(obj):
            from .localized_solver import SparseSymmetricMatrix
            from .calculator import LazyAtomicPairMatrix

            if isinstance(obj, np.ndarray):
                if obj.dtype.kind not in "biuf" or not np.isfinite(obj).all():
                    raise ValueError("checkpoint arrays must be finite numeric arrays")
                key = f"a{len(arrays)}"
                arrays[key] = obj
                return {"array": key}
            if isinstance(obj, (SparseSymmetricMatrix, LazyAtomicPairMatrix)):
                return {
                    "type": type(obj).__name__,
                    "fields": encode(
                        dict(size=obj.size, rows=obj.rows, columns=obj.columns, values=obj.values)
                    ),
                }
            if is_dataclass(obj):
                return {
                    "type": type(obj).__name__,
                    "fields": encode(
                        {field.name: getattr(obj, field.name) for field in fields(obj)}
                    ),
                }
            if isinstance(obj, dict):
                return {str(k): encode(v) for k, v in obj.items()}
            if isinstance(obj, (tuple, list)):
                return [encode(v) for v in obj]
            if isinstance(obj, np.generic):
                return obj.item()
            return obj

        payload = encode(value)
        checksums = {k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
        metadata = json.dumps(
            dict(identity=self.identity, payload=payload, checksums=checksums),
            sort_keys=True,
            allow_nan=False,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                np.savez_compressed(stream, metadata=np.array(metadata), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def load(self):
        if self.path is None or not self.path.exists():
            return None
        from .localized_solver import SparseSymmetricMatrix
        from .calculator import LazyAtomicPairMatrix
        from .spin_polarized import SpinPolarizedGFN2Result
        from .spin_sparse import SparseSpinPolarizedGFN2Result

        registry = {
            cls.__name__: cls
            for cls in (
                SparseSymmetricMatrix,
                LazyAtomicPairMatrix,
                SpinPolarizedGFN2Result,
                SparseSpinPolarizedGFN2Result,
            )
        }
        with np.load(self.path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata["identity"] != self.identity:
                raise ValueError("incompatible spin checkpoint scientific identity")
            arrays = {}
            for key, checksum in metadata["checksums"].items():
                array = archive[key]
                if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                    raise ValueError("invalid spin checkpoint array")
                if sha256(array.tobytes()).hexdigest() != checksum:
                    raise ValueError("corrupted spin checkpoint checksum")
                arrays[key] = array.copy()

        def decode(obj):
            if isinstance(obj, list):
                return [decode(v) for v in obj]
            if isinstance(obj, dict):
                if set(obj) == {"array"}:
                    return arrays[obj["array"]]
                if set(obj) == {"type", "fields"}:
                    return registry[obj["type"]](**decode(obj["fields"]))
                return {k: decode(v) for k, v in obj.items()}
            return obj

        return decode(metadata["payload"])
