from __future__ import annotations

import numpy as np


def test_openmm_resident_session_reuses_context(tmp_path):
    import openmm
    from openmm import unit

    from matrix_link.openmm_resident import OpenMMResidentSession

    system = openmm.System()
    system.addParticle(1.0 * unit.dalton)
    system.addParticle(1.0 * unit.dalton)
    force = openmm.HarmonicBondForce()
    force.addBond(
        0,
        1,
        0.74 * unit.angstrom,
        500.0 * unit.kilojoule_per_mole / unit.nanometer**2,
    )
    system.addForce(force)
    system_path = tmp_path / "harmonic.xml"
    system_path.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
    coordinates = np.asarray([[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]])
    session = OpenMMResidentSession(
        ("H", "H"), coordinates, bonds=((0, 1),), system_xml=system_path
    )
    context = session.context

    first = session.evaluate(coordinates)
    second = session.evaluate(np.asarray([[0.0, 0.0, 0.0], [0.78, 0.0, 0.0]]))

    assert session.context is context
    assert first.gradient_hartree_per_bohr.shape == (2, 3)
    assert second.energy_hartree < first.energy_hartree
