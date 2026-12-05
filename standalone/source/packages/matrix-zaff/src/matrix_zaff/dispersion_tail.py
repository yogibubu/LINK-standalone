"""ZAFF0 pair interaction with its transferable inverse-sixth-power tail."""

from dataclasses import dataclass, field
from math import isfinite

from .radial import ExpPEPotential, uff_to_exppe


@dataclass(frozen=True)
class ExpPEDispersionPair:
    """Retain the Exp-PE well and continue it to the parent 12–6 tail.

    Distances and derivatives use bohr. The C6 coefficient is the transferable
    prior from the mixed 12–6 parameters, in hartree bohr**6.
    """

    epsilon_hartree: float
    r_min_bohr: float
    _short_range: ExpPEPotential = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_short_range", uff_to_exppe(self.epsilon_hartree, self.r_min_bohr))

    @property
    def c6_hartree_bohr6(self):
        return 2 * self.epsilon_hartree * self.r_min_bohr**6

    def energy_gradient(self, distance_bohr):
        """Return pair energy and its radial derivative with a C2 splice."""
        if not isfinite(distance_bohr) or distance_bohr <= 0:
            raise ValueError("positive finite pair distance required")
        x = distance_bohr / self.r_min_bohr
        if x <= 1.5:
            short = self._short_range.derivatives(distance_bohr)
            return short.energy, short.first
        long = -2 * self.epsilon_hartree / x**6
        long_first = -6 * long / distance_bohr
        if x >= 3:
            return long, long_first
        short = self._short_range.derivatives(distance_bohr)
        t = (x - 1.5) / 1.5
        switch = t**3 * (10 - 15 * t + 6 * t**2)
        first = 30 * t**2 * (1 - t)**2 / (1.5 * self.r_min_bohr)
        return (
            (1 - switch) * short.energy + switch * long,
            (1 - switch) * short.first + switch * long_first + first * (long - short.energy),
        )
