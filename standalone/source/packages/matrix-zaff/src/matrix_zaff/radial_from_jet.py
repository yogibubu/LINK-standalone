"""Analytic inverse-distance XH profiles with a Morse-fixed dissociation energy.

No radial fitting points or experimental data enter this construction. The
positive derivative factor makes the stored polynomial a single well for all
positive distances, while retaining the supplied second-to-fourth derivatives.
"""
from dataclasses import dataclass
from math import factorial
import numpy as np
from numpy.polynomial import polynomial as poly

PROTOCOL_ID = "zaff-inverse-distance-morse-depth.v1"
SCHEMA = "matrix.zaff.inverse_distance_morse_depth.v1"


@dataclass(frozen=True)
class InverseDistanceProfile:
    equilibrium_distance: float
    derivatives_234: tuple[float, float, float]
    dissociation_energy_hartree: float
    coefficients_hartree: tuple[float, ...]
    positive_factor: tuple[float, ...]
    positive_tail: float
    coordinate_unit: str

    def energy(self, distances):
        r=np.asarray(distances,dtype=float)
        if not np.all(np.isfinite(r)) or np.any(r<=0):
            raise ValueError("An analytic radial profile requires positive finite distances")
        return poly.polyval(1-self.equilibrium_distance/r,self.coefficients_hartree)

    def derivative(self, distance, order):
        if type(order) is not int or not 0<=order<=4:
            raise ValueError("Radial derivative order must be zero through four")
        r=float(distance)
        if not np.isfinite(r) or r<=0: raise ValueError("Positive distance required")
        # Ordinary Taylor jet in a physical distance increment.
        jet=np.array([1-self.equilibrium_distance/r]+[
            (-1.)**(k+1)*self.equilibrium_distance/r**(k+1) for k in range(1,order+1)])
        result=np.zeros(order+1);power=np.zeros(order+1);power[0]=1.
        for coefficient in self.coefficients_hartree:
            result[:len(power)]+=coefficient*power
            power=poly.polymul(power,jet)[:order+1]
        return float(result[order]*factorial(order))

    def to_dict(self):
        return dict(schema=SCHEMA,protocol_id=PROTOCOL_ID,
            equilibrium_distance=self.equilibrium_distance,
            derivatives_234=list(self.derivatives_234),
            dissociation_energy_hartree=self.dissociation_energy_hartree,
            coefficients_hartree=list(self.coefficients_hartree),
            positive_factor=list(self.positive_factor),positive_tail=self.positive_tail,
            coordinate_unit=self.coordinate_unit,energy_unit="hartree",
            construction="derivatives_2_3_4_and_Morse_depth_from_2_3",
            radial_fit_points=0,experimental_data_used=False)

    @classmethod
    def from_dict(cls,value):
        if (value.get('schema')!=SCHEMA or value.get('protocol_id')!=PROTOCOL_ID
                or value.get('energy_unit')!='hartree'):
            raise ValueError('A versioned Morse-depth radial profile is required')
        # Reconstruct deterministically. Never trust a supplied polynomial or De.
        result=profile_from_derivatives(value['equilibrium_distance'],*value['derivatives_234'],
            coordinate_unit=value['coordinate_unit'])
        if not np.allclose(result.coefficients_hartree,value['coefficients_hartree'],rtol=2e-11,atol=1e-13):
            raise ValueError('Radial coefficients violate the frozen derivative/depth construction')
        if not np.isclose(result.dissociation_energy_hartree,value['dissociation_energy_hartree'],rtol=1e-12,atol=1e-14):
            raise ValueError('The dissociation energy differs from the Morse depth')
        return result


def profile_from_derivatives(equilibrium_distance, second, third, fourth, *, coordinate_unit='angstrom'):
    """Preserve K2/K3/K4 and impose De=9 K2^3/(2 K3^2).

    In x=1-Re/R, the first coefficients are fixed by the chain rule.
    Complete dV/dx=2*c2*x*(P(x)^2+epsilon*x^(2m)), with P[0:3]
    fixed by c2/c3/c4. The lowest m in 3..8 permitting the prescribed
    integral over 0..1 is used. Free coefficients are the Gram-minimum
    point plus the unique nonnegative segment toward their zero values
    that gives De. All choices and epsilon are frozen by this protocol.
    """
    re,k2,k3,k4=map(float,(equilibrium_distance,second,third,fourth))
    if (not np.all(np.isfinite([re,k2,k3,k4])) or re<=0 or k2<=0 or k3>=0
            or coordinate_unit not in {'angstrom','bohr'}):
        raise ValueError('Require a positive equilibrium distance, K2>0, K3<0, finite K4 and explicit distance units')
    de=9*k2**3/(2*k3**2)
    c2=k2*re**2/2
    c3=k3*re**3/6+2*c2
    c4=k4*re**4/24-3*c2+3*c3
    a=3*c3/(4*c2); b=(2*c4/c2-a*a)/2
    fixed=np.array([1.,a,b]);target=de/c2
    epsilon=1e-3
    for degree in range(3,9):
        indices=np.arange(degree+1)
        gram=2/(indices[:,None]+indices[None,:]+2)
        free=-np.linalg.solve(gram[3:,3:],gram[3:,:3]@fixed)
        base=np.r_[fixed,np.zeros(degree-2)]
        optimum=np.r_[fixed,free]
        minimum=float(optimum@gram@optimum+epsilon/(degree+1))
        initial=float(base@gram@base+epsilon/(degree+1))
        if target>minimum+1e-12:
            theta=np.sqrt((target-minimum)/(initial-minimum))
            p=np.r_[fixed,(1-theta)*free]
            square=poly.polymul(p,p);square[-1]+=epsilon
            coefficients=np.r_[0.,0.,2*c2*square/np.arange(2,len(square)+2)]
            result=InverseDistanceProfile(re,(k2,k3,k4),de,tuple(coefficients),tuple(p),epsilon,coordinate_unit)
            np.testing.assert_allclose([result.derivative(re,k) for k in (2,3,4)],(k2,k3,k4),rtol=2e-10,atol=1e-12)
            np.testing.assert_allclose(sum(coefficients),de,rtol=2e-9,atol=1e-12)
            return result
    raise ValueError('The prescribed jet and Morse depth exceed the certified completion budget')


def require_variational_xh_profile(payload):
    """Production gate: quartic or arbitrary-depth profiles cannot pass."""
    return InverseDistanceProfile.from_dict(payload)
