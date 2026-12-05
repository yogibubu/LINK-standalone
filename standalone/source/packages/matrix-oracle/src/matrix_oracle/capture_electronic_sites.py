"""Directional trial sites for capture on a frozen ORACLE topology."""
from dataclasses import dataclass

import numpy as np

from matrix_chem.topology.bonding_roles import periodic_group


@dataclass(frozen=True)
class CaptureElectronicSite:
    atom: int
    kind: str
    directions: tuple[tuple[float, float, float], ...]
    evidence: str


def perceive_capture_electronic_sites(topology, xyz, *, spin=None, orders=None, open_fragments=()):
    """Infer site directions from bonds, using saved spin to locate radical centers."""
    xyz = np.asarray(xyz, float)
    if xyz.shape != (topology.natoms, 3) or not np.isfinite(xyz).all():
        raise ValueError('capture electronic sites require the frozen atom order')
    if spin is not None and (np.shape(spin) != (topology.natoms,) or not np.isfinite(spin).all()):
        raise ValueError('capture electronic sites require atomwise spin populations')
    sparse_orders = orders if isinstance(orders, dict) else None
    if sparse_orders is not None:
        if any(not (0 <= i < j < topology.natoms) or not np.isfinite(value)
               for (i, j), value in sparse_orders.items()):
            raise ValueError('capture electronic sites require valid Mayer pairs')
    elif orders is not None:
        orders = np.asarray(orders, float)
        if orders.shape != (topology.natoms, topology.natoms) or not np.isfinite(orders).all():
            raise ValueError('capture electronic sites require a finite Mayer matrix')
    def order(left, right):
        if sparse_orders is not None:
            return sparse_orders.get(tuple(sorted((left-1, right-1))), 0.)
        return orders[left-1, right-1]

    neighbors = {atom: [] for atom in range(1, topology.natoms+1)}
    for a, b in topology.bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    groups = {a: periodic_group(z) for a, z in enumerate(topology.atomic_numbers, 1)}
    valence = {14: 4, 15: 3, 16: 2, 17: 1}
    records = []
    radicals = {}
    for fragment in topology.fragments:
        atoms = np.asarray(fragment.atoms)
        if spin is not None:
            populations = abs(np.asarray(spin)[atoms-1])
            maximum = max(populations)
            if populations.sum() >= .15 and maximum > 1.e-8:
                localized = maximum >= .15
                evidence = ('saved atomic spin population' if localized
                            else 'saved delocalized fragment spin population')
                cutoff = max(.15, .45*maximum) if localized else .45*maximum
                radicals.update((int(a), evidence) for a, p in zip(atoms, populations)
                                if p >= cutoff)
        elif fragment.fragment_id in open_fragments:
            deficits = {}
            for atom in fragment.atoms:
                if groups[atom] not in valence:
                    continue
                bond_order = sum(max(1., order(atom, n)) if orders is not None else 1.
                                 for n in neighbors[atom])
                deficits[atom] = valence[groups[atom]]-bond_order
            maximum = max(deficits.values(), default=0.)
            if maximum >= .5:
                radicals.update((a, 'saved open-shell fragment and valence deficit') for a, d in deficits.items()
                                if d >= maximum-.05)

    def add(atom, kind, vectors, evidence):
        units = []
        for vector in vectors:
            length = np.linalg.norm(vector)
            if length > 1.e-7:
                units.append(tuple(vector/length))
        if units:
            records.append(CaptureElectronicSite(atom, kind, tuple(units), evidence))

    for atom, adjacent in neighbors.items():
        # A monatomic fragment has no body axis for a directional seed.
        if not adjacent:
            if atom in radicals:
                records.append(CaptureElectronicSite(atom, 'unpaired-electron', (), radicals[atom]))
            continue
        bonds = xyz[np.asarray(adjacent)-1]-xyz[atom-1]
        lengths = np.linalg.norm(bonds, axis=1)
        if np.any(lengths <= 1.e-8):
            raise ValueError('coincident bonded atoms do not define an electronic pivot direction')
        bonds /= lengths[:, None]
        outward = -bonds.sum(axis=0)
        _, singular, axes = np.linalg.svd(bonds, full_matrices=True)
        planar = len(singular) >= 2 and singular[1] > 1.e-6 and (len(singular) == 2 or singular[2] < .02)
        normal = axes[-1]
        group = groups[atom]
        bond_order = sum(max(1., order(atom, n)) if orders is not None else 1. for n in adjacent)
        if group in (15, 16, 17) and len(adjacent) <= valence[group] and bond_order < valence[group]+.5:
            if group == 16 and len(adjacent) == 2 and planar and np.linalg.norm(outward) > 1.e-7:
                bisector = outward/np.linalg.norm(outward)
                directions = (bisector/np.sqrt(3)+np.sqrt(2/3)*normal,
                              bisector/np.sqrt(3)-np.sqrt(2/3)*normal)
            elif planar and np.linalg.norm(outward) < .1:
                directions = (normal, -normal)
            else:
                directions = (outward,)
            add(atom, 'lone-pair', directions, 'frozen bond directions and main-group valence')
        if atom in radicals:
            directions = (normal, -normal) if planar else (outward,)
            add(atom, 'unpaired-electron', directions, radicals[atom])
    return tuple(records)


def capture_electronic_sites_from_xyzin(path, topology, xyz):
    from matrix_core import read_sectioned_lines, section_content
    from matrix_fragments import read_fragment_records
    from matrix_qm import read_qm_population_section

    spin = orders = None
    fragments = ()
    if path is not None:
        sections = read_sectioned_lines(path)
        if section_content(sections, 'XTB_POPULATION'):
            from matrix_qm.xtb_population import read_xtb_population_section

            if section_content(sections, 'QM_POPULATION'):
                raise ValueError('capture sites require an unambiguous electronic population source')
            population, _ = read_xtb_population_section(path)
            spin, orders = population.spin_populations, population.bond_orders
        elif section_content(sections, 'QM_POPULATION'):
            population, _ = read_qm_population_section(path)
            spin, orders = population.spin_populations, population.mayer_bond_orders
        fragments = tuple(f.identifier for f in read_fragment_records(path)
                          if (f.multiplicity or 1) > 1)
    return perceive_capture_electronic_sites(topology, xyz, spin=spin, orders=orders,
                                             open_fragments=fragments)
