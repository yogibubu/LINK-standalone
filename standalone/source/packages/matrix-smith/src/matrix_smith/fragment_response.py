"""Compact Cartesian tangent frames for declared rigid fragments."""
import numpy as np
from .eckart_chart import eckart_rigid_constraint_rows


def fixed_contact_radius_geometries(geometries_angstrom, moving_atoms_zero_based,
                                    contact_atoms_zero_based, radius_angstrom):
    """Rigidly translate one declared fragment to a fixed attachment distance.

    Endpoints and membership are supplied by ORACLE. The contact direction,
    fragment orientations and all internal distances are preserved. This smooth
    geometry map supplies a boundary reference without a new QM evaluation.
    """
    x=np.asarray(geometries_angstrom,float)
    moving=np.asarray(moving_atoms_zero_based)
    pair=np.asarray(contact_atoms_zero_based)
    if (x.ndim!=3 or x.shape[-1]!=3 or not np.all(np.isfinite(x))
            or moving.ndim!=1 or moving.dtype.kind not in 'iu' or not len(moving)
            or len(set(moving))!=len(moving) or np.any(moving<0) or np.any(moving>=x.shape[1])
            or pair.shape!=(2,) or pair.dtype.kind not in 'iu' or pair[0]==pair[1]
            or np.any(pair<0) or np.any(pair>=x.shape[1])
            or not np.isfinite(radius_angstrom) or radius_angstrom<=0):
        raise ValueError('finite batched geometry, declared atoms and positive contact radius required')
    a,b=map(int,pair)
    if (a in moving)==(b in moving):
        raise ValueError('one contact endpoint must belong to the moving fragment')
    if a in moving:a,b=b,a
    delta=x[:,b]-x[:,a];r=np.linalg.norm(delta,axis=1)
    if np.any(r<=1.e-12):raise ValueError('a coincident attachment has no direction')
    result=x.copy()
    result[:,moving]+=(delta*(radius_angstrom/r-1)[:,None])[:,None]
    return result


def rigid_fragment_tangent_frames(geometries_angstrom,fragment_atoms_zero_based):
    xyz=np.asarray(geometries_angstrom,float)
    groups=tuple(np.asarray(g,int)for g in fragment_atoms_zero_based)
    if (xyz.ndim!=3 or xyz.shape[-1]!=3 or not len(xyz) or not groups
            or not np.all(np.isfinite(xyz))
            or any(not len(g)for g in groups)
            or sorted(np.concatenate(groups).tolist())!=list(range(xyz.shape[1]))):
        raise ValueError('finite geometries and complete disjoint fragment atom sets required')
    result=[]
    for geometry in xyz:
        rows=[]
        for group in groups:
            rigid=eckart_rigid_constraint_rows(geometry[group],np.ones(len(group)))
            norms=np.linalg.norm(rigid,axis=1);rigid=rigid[norms>1e-12]/norms[norms>1e-12,None]
            _,singular,basis=np.linalg.svd(rigid,full_matrices=False)
            basis=basis[singular>singular[0]*1e-10]
            indices=(group[:,None]*3+np.arange(3)).ravel()
            for vector in basis:
                row=np.zeros(geometry.size);row[indices]=vector;rows.append(row)
        result.append(np.array(rows))
    if len({m.shape for m in result})!=1:
        raise ValueError('fragment rigid rank changes across the acquired data')
    return np.stack(result)


def relative_rigid_fragment_tangent_frames(geometries_angstrom, fragment_atoms_zero_based):
    """Orthonormal rigid-fragment directions modulo common translation/rotation.

    The returned Cartesian rows measure relative molecular forces in the same
    Euclidean norm as the complete rigid-fragment projection. Atom and linear
    fragments retain their physical ranks. Individual basis vectors have no
    invariant meaning; their projector and force norm do.
    """
    from scipy.linalg import null_space
    xyz = np.asarray(geometries_angstrom, float)
    complete = rigid_fragment_tangent_frames(xyz, fragment_atoms_zero_based)
    rows = []
    for geometry, frame in zip(xyz, complete):
        common = eckart_rigid_constraint_rows(geometry, np.ones(len(geometry)))
        norms = np.linalg.norm(common, axis=1)
        common = common[norms > 1.e-12]/norms[norms > 1.e-12, None]
        coefficients = null_space(common @ frame.T, rcond=1.e-10)
        rows.append(coefficients.T @ frame)
    if len({v.shape for v in rows}) != 1:
        raise ValueError('relative fragment rigid rank changes across the data')
    return np.stack(rows)
