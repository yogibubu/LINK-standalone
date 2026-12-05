"""Restartable, mass-weighted IRC integration from a stationary saddle.

EulerPC/HPC use fourth-power DWI with the directional cubic enhancement
of Hratchian and Kraka, JCTC 9 (2013) 1481. DVV uses only energies and
gradients, including during propagation; it never constructs a Hessian.
The initial transition vector may be supplied independently of this driver.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .scan import ANGSTROM_TO_BOHR


@dataclass(frozen=True)
class IRCSettings:
    method: str = "eulerpc"
    step_size: float = 0.08  # sqrt(amu) bohr
    initial_step: float = 0.02
    min_step: float = 1e-5
    max_steps: int = 300
    gradient_tolerance: float = 1e-5  # Eh / (sqrt(amu) bohr)
    integration_tolerance: float = 2e-5  # sqrt(amu) bohr
    max_corrector_change: float = 0.02
    dvv_speed: float = 0.01  # constant velocity norm in the auxiliary propagation units
    dvv_initial_time_step: float = 0.1
    dvv_max_time_step: float = 1.0
    stationary_tolerance: float = 1e-5  # Eh / bohr at the supplied saddle

    def __post_init__(self):
        if self.method not in {"hpc", "eulerpc", "dvv"}:
            raise ValueError("IRC method must be hpc, eulerpc or dvv")
        for name in ("step_size", "initial_step", "min_step", "gradient_tolerance",
                     "integration_tolerance", "max_corrector_change", "stationary_tolerance",
                     "dvv_speed", "dvv_initial_time_step", "dvv_max_time_step"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"IRC {name} must be finite and positive")
        if self.min_step > self.step_size or self.max_steps < 1:
            raise ValueError("Invalid IRC step bounds")


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _dwi_gradient(y, y0, e0, g0, h0, y1, e1, g1, h1):
    """Fourth-power interpolation with a shared directional cubic term."""
    d0, d1 = y-y0, y-y1
    r0, r1 = np.linalg.norm(d0), np.linalg.norm(d1)
    if r0 < 1e-14:
        return g0.copy()
    if r1 < 1e-14:
        return g1.copy()
    distance = np.linalg.norm(y1-y0)
    if distance < 1e-14:
        raise ValueError("DWI anchors must be distinct")
    tangent = (y1-y0)/distance
    third = (h1-h0)/distance

    def expansion(e, g, h, delta):
        action = third @ delta
        scalar = float(delta @ action)
        along = float(delta @ tangent)
        value = e + g @ delta + .5*delta @ h @ delta + along*scalar/6
        gradient = g + h @ delta + (tangent*scalar+2*along*action)/6
        return value, gradient

    t0, v0 = expansion(e0, g0, h0, d0)
    t1, v1 = expansion(e1, g1, h1, d1)
    a, b = r0**4, r1**4
    w0 = b/(a+b)
    dw0 = (4*r1*r1*d1*a - 4*r0*r0*d0*b)/(a+b)**2
    return w0*v0 + (1-w0)*v1 + dw0*(t0-t1)


def _integrate_model(y, length, gradient, tolerance):
    def derivative(_, at):
        g = np.asarray(gradient(at), dtype=float)
        return -g/max(np.linalg.norm(g), 1e-30)

    solution = solve_ivp(derivative, (0., length), y, method="DOP853",
                         rtol=1e-8, atol=tolerance/20, max_step=length/8)
    if not solution.success or not np.all(np.isfinite(solution.y[:, -1])):
        raise RuntimeError("Local IRC integration failed")
    return solution.y[:, -1]


def _dvv_trial(y, velocity, dt, energy_gradient, speed):
    e, g = energy_gradient(y)
    force = -g
    position = y + dt*velocity + .5*dt*dt*force
    en, gn = energy_gradient(position)
    updated = velocity - .5*dt*(g+gn)
    # Hratchian--Schlegel DVV damping: rescale the complete Verlet
    # velocity to a prescribed norm. Projection onto the force would be
    # a different minimization algorithm and can stall in stiff valleys.
    norm = float(np.linalg.norm(updated))
    updated = (updated/norm if norm > 1e-30 else -gn/max(np.linalg.norm(gn), 1e-30))*speed
    return position, updated, en, gn


def trace_irc(energy_gradient, coordinates_angstrom, masses_amu, *,
              mode_cartesian=None, cartesian_hessian=None, settings=None,
              run_dir, surface_id, atoms=None):
    """Follow both IRC branches; callback returns Eh and dE/dx in Eh/bohr.

    ``surface_id`` binds restart/cache records to the electronic model and
    its implementation. ``max_steps`` may grow on restart; all other input
    bytes and integration settings must match. Completed branches and all
    previously evaluated electronic points are reused.
    """
    cfg = settings or IRCSettings()
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    masses = np.asarray(masses_amu, dtype=float)
    if xyz.shape != (len(masses), 3) or not np.all(np.isfinite(xyz)):
        raise ValueError("IRC needs finite n_atoms by 3 Cartesian coordinates")
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0) or not str(surface_id).strip():
        raise ValueError("IRC needs positive masses and a nonempty surface identifier")
    if cfg.method == "dvv" and cartesian_hessian is not None:
        raise ValueError("DVV does not accept a Hessian; supply a transition vector")
    weights = np.sqrt(np.repeat(masses, 3))
    origin = xyz.ravel()*ANGSTROM_TO_BOHR*weights
    h0 = None
    if cartesian_hessian is not None:
        hx = np.asarray(cartesian_hessian, dtype=float)
        if hx.shape != (origin.size, origin.size) or not np.all(np.isfinite(hx)):
            raise ValueError("Invalid Cartesian saddle Hessian")
        h0 = .5*(hx+hx.T)/weights[:, None]/weights[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(h0)
        if np.count_nonzero(eigenvalues < -1e-7) != 1:
            raise ValueError("Supplied saddle Hessian must have exactly one negative mode")
        if mode_cartesian is None:
            mode_cartesian = (eigenvectors[:, 0]/weights).reshape(xyz.shape)
    if cfg.method == "hpc" and h0 is None:
        raise ValueError("HPC requires an independently supplied saddle Hessian")
    if mode_cartesian is None:
        raise ValueError("Supply the initial transition vector when no Hessian is read")
    mode = np.asarray(mode_cartesian, dtype=float)
    if mode.shape != xyz.shape or not np.all(np.isfinite(mode)):
        raise ValueError("Invalid initial transition vector")
    mode = mode.ravel()*weights
    norm = np.linalg.norm(mode)
    if norm < 1e-14:
        raise ValueError("Initial transition vector is zero")
    mode /= norm
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    policy = asdict(cfg); policy.pop("max_steps")
    if cfg.method != "dvv":
        for name in ("dvv_speed", "dvv_initial_time_step", "dvv_max_time_step"):
            policy.pop(name)
    contract = {"schema":"matrix.link.mass_weighted_irc.v1", "surface_id":surface_id,
                "origin":origin.tolist(), "masses":masses.tolist(), "mode":mode.tolist(),
                "settings":policy, "hessian":None if h0 is None else h0.tolist()}
    contract_path = root/"contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Existing IRC belongs to a different surface, mode, or integration policy")
    _write(contract_path, contract)
    cache_file = root/"electronic_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    evaluated = 0

    def evaluate(y):
        nonlocal evaluated
        key = hashlib.sha256(np.asarray(y, dtype='<f8').tobytes()).hexdigest()
        if key not in cache:
            at = (y/weights/ANGSTROM_TO_BOHR).reshape(xyz.shape)
            energy, gradient = energy_gradient(at)
            gradient = np.asarray(gradient, dtype=float)
            if gradient.shape != xyz.shape or not np.all(np.isfinite(gradient)) or not np.isfinite(energy):
                raise ValueError("Electronic IRC evaluation returned invalid derivatives")
            cache[key] = [float(energy), (gradient.ravel()/weights).tolist()]
            _write(cache_file, cache)
            evaluated += 1
        energy, gradient = cache[key]
        return energy, np.asarray(gradient)

    saddle_energy, saddle_gradient = evaluate(origin)
    if np.max(np.abs(saddle_gradient*weights)) > cfg.stationary_tolerance:
        raise ValueError("Starting geometry is not stationary to the requested tolerance")
    branches = []
    for sign, label in [(-1., "reverse"), (1., "forward")]:
        checkpoint = root/(label+".json")
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            y = np.asarray(state['coordinates']); e, g = evaluate(y)
            velocity = np.asarray(state['velocity'])
            hessian = None if state['hessian'] is None else np.asarray(state['hessian'])
        else:
            initial = min(cfg.initial_step, cfg.step_size)
            y = origin + sign*initial*mode
            e, g = evaluate(y)
            if e >= saddle_energy:
                raise ValueError("Supplied transition vector does not leave the saddle downhill")
            hessian = None if cfg.method == 'dvv' else (h0.copy() if h0 is not None else .1*np.eye(y.size))
            velocity = sign*mode*cfg.dvv_speed if cfg.method == 'dvv' else np.zeros_like(y)
            state = dict(direction=label, status='RUNNING', coordinates=y.tolist(),
                         velocity=velocity.tolist(), hessian=None if hessian is None else hessian.tolist(),
                         peak_gradient=float(np.linalg.norm(g)), initial_gradient=float(np.linalg.norm(g)),
                         step_size=cfg.step_size, dvv_time_step=cfg.dvv_initial_time_step, points=[dict(s=sign*initial, energy=saddle_energy,
                         coordinates=origin.tolist(), gradient_norm=float(np.linalg.norm(saddle_gradient)))])
            state['points'][0]['s'] = 0.
            state['points'].append(dict(s=sign*initial, energy=e, coordinates=y.tolist(), gradient_norm=float(np.linalg.norm(g))))
            _write(checkpoint, state)
        while state['status'] != 'GRADIENT_CONVERGED' and len(state['points'])-1 < cfg.max_steps:
            normg = float(np.linalg.norm(g))
            state['peak_gradient'] = max(state['peak_gradient'], normg)
            arc = abs(state['points'][-1]['s'])
            if (normg <= cfg.gradient_tolerance and arc >= 3*cfg.initial_step
                    and (normg < .5*state['initial_gradient']
                         or normg < .1*state['peak_gradient'])):
                state['status'] = 'GRADIENT_CONVERGED'
                break
            accepted = False
            step = min(state['step_size'], cfg.step_size)
            while step >= cfg.min_step:
                try:
                    if cfg.method == 'dvv':
                        dt = min(state.get('dvv_time_step',cfg.dvv_initial_time_step),
                                 step/cfg.dvv_speed, cfg.dvv_max_time_step)
                        coarse, _, _, _ = _dvv_trial(y, velocity, dt, evaluate, cfg.dvv_speed)
                        mid, vm, _, _ = _dvv_trial(y, velocity, dt/2, evaluate, cfg.dvv_speed)
                        candidate, vn, en, gn = _dvv_trial(mid, vm, dt/2, evaluate, cfg.dvv_speed)
                        error = float(np.linalg.norm(candidate-coarse))
                        hn = None
                        advance = float(np.linalg.norm(mid-y)+np.linalg.norm(candidate-mid))
                    else:
                        from .optimizer import _bofill_update
                        if cfg.method == 'hpc':
                            predictor = _integrate_model(y, step, lambda at:g+hessian@(at-y), cfg.integration_tolerance)
                        else:
                            predictor = y-step*g/max(normg, 1e-30)
                        ep, gp = evaluate(predictor)
                        hp, _ = _bofill_update(hessian, predictor-y, gp-g)
                        interpolant = lambda at:_dwi_gradient(at,y,e,g,hessian,predictor,ep,gp,hp)
                        candidate = _integrate_model(y, step, interpolant, cfg.integration_tolerance)
                        error = float(np.linalg.norm(candidate-predictor))
                        en, gn = evaluate(candidate)
                        hn, _ = _bofill_update(hessian, candidate-y, gn-g)
                        vn = np.zeros_like(y)
                        advance = step
                except RuntimeError:
                    # A failed electronic trial does not discard the accepted branch.
                    step *= .5
                    if cfg.method == 'dvv':
                        state['dvv_time_step'] = dt*.5
                    continue
                bound = cfg.integration_tolerance if cfg.method == 'dvv' else cfg.max_corrector_change
                if en < e and error <= bound and np.linalg.norm(candidate-y) <= 2*step:
                    accepted = True
                    break
                step *= .5
                if cfg.method == 'dvv':
                    state['dvv_time_step'] = dt*.5
                    if en >= e:
                        velocity = -g/max(normg,1e-30)*cfg.dvv_speed
            if not accepted:
                state['status'] = 'STEP_FAILURE'
                break
            if cfg.method == 'dvv':
                # Third-order time-step controller, with bounded growth.
                ratio=(cfg.integration_tolerance/max(error,1e-30))**(1/3)
                state['dvv_time_step']=min(cfg.dvv_max_time_step,dt*min(1.5,max(.5,.9*ratio)))
            y, e, g, hessian, velocity = candidate, en, gn, hn, vn
            state['points'].append(dict(s=state['points'][-1]['s']+sign*advance,
                         energy=e, coordinates=y.tolist(), gradient_norm=float(np.linalg.norm(g)),
                         integration_error=error, accepted_step=step))
            state.update(status='RUNNING', coordinates=y.tolist(), velocity=velocity.tolist(),
                         hessian=None if hessian is None else hessian.tolist(),
                         step_size=min(cfg.step_size, step*(1.3 if error < bound/4 else 1.)))
            _write(checkpoint, state)
        if state['status'] == 'RUNNING':
            state['status'] = 'MAX_STEPS'
        _write(checkpoint, state)
        branches.append(state)
    summary = dict(schema='matrix.link.mass_weighted_irc.v1', method=cfg.method,
                   converged=all(b['status']=='GRADIENT_CONVERGED' for b in branches),
                   new_electronic_evaluations=evaluated, cached_electronic_points=len(cache),
                   electronic_hessians_calculated=0, hessian_supplied=cartesian_hessian is not None,
                   hessian_matrices_used=cfg.method!='dvv', surface_id=surface_id,
                   branches=[dict(direction=b['direction'],status=b['status'],
                                  points=len(b['points']), final_gradient_norm=b['points'][-1]['gradient_norm']) for b in branches])
    _write(root/'summary.json', summary)
    labels = tuple(atoms) if atoms is not None else tuple('X' for _ in masses)
    for branch in branches:
        lines=[]
        for point in branch['points']:
            geometry=(np.asarray(point['coordinates'])/weights/ANGSTROM_TO_BOHR).reshape(xyz.shape)
            lines += [str(len(masses)), f"s={point['s']:.12f} energy={point['energy']:.14f}"]
            lines += [f'{a} {x:.14f} {y:.14f} {z:.14f}' for a,(x,y,z) in zip(labels,geometry,strict=True)]
        (root/(branch['direction']+'.xyz')).write_text('\n'.join(lines)+'\n')
    return summary


def main(argv=None):
    """Run an IRC using any ordinary LINK electronic-structure adapter."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--method',choices=['eulerpc','hpc','dvv'],default='eulerpc')
    parser.add_argument('--mode',type=Path,help='n_atoms rows of three Cartesian transition-vector components')
    parser.add_argument('--hessian',type=Path,help='JSON Cartesian Hessian, Eh/bohr^2; forbidden for DVV')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--step',type=float,default=.08,help='sqrt(amu) bohr')
    parser.add_argument('--dvv-speed',type=float,default=.01,help='constant auxiliary velocity norm, sqrt(Eh)')
    parser.add_argument('--max-steps',type=int,default=300)
    parser.add_argument('--gradient-tolerance',type=float,default=1e-5)
    args=parser.parse_args(argv)
    from matrix_chem import atomic_mass, preprocess_to_enriched_xyz
    from matrix_chem.topology.elements import atomic_number
    from .input_deck import read_optimization_input, _method_basis
    from .scan import QMScanBackend, ScanPoint, run_qm_scan_points
    deck=read_optimization_input(args.input)
    if deck.coordinates_angstrom is None or deck.constraint_path is not None:
        raise ValueError('IRC needs explicit unconstrained saddle coordinates')
    args.out.mkdir(parents=True,exist_ok=True)
    geometry=args.out/'saddle.xyz'
    geometry.write_text(str(len(deck.atoms))+'\nIRC saddle\n'+'\n'.join(
        f'{a} {x:.14f} {y:.14f} {z:.14f}' for a,(x,y,z) in zip(deck.atoms,deck.coordinates_angstrom,strict=True))+'\n')
    xyzin=args.out/'saddle.xyzin'
    preprocess_to_enriched_xyz(geometry,xyzin)
    method,basis=_method_basis(deck.model)
    backend=QMScanBackend(name=deck.backend,method=method,basis=basis,route=deck.model,
                         charge=deck.charge,multiplicity=deck.multiplicity,executable=deck.executable,
                         processors=deck.processors,memory_gb=deck.memory_gb,properties=('energy','gradient'))
    surface_id=hashlib.sha256(args.input.read_bytes()).hexdigest()+':'+str(backend)
    counter=0
    def evaluate(xyz):
        nonlocal counter
        counter+=1
        folder=args.out/'electronic'/f'eval-{counter:06d}'
        # Cache identity in trace_irc decides reuse; fresh trial directories
        # cannot overwrite electronic checkpoints from an earlier segment.
        while folder.exists():
            counter+=1;folder=args.out/'electronic'/f'eval-{counter:06d}'
        result=run_qm_scan_points(xyzin,[ScanPoint(counter,0.,xyz)],backend,run_dir=folder)[0]
        return result.energy_hartree,result.gradient_hartree_per_bohr
    mode=None if args.mode is None else np.loadtxt(args.mode).reshape((-1,3))
    hessian=None
    if args.hessian:
        payload=json.loads(args.hessian.read_text())
        hessian=np.asarray(payload.get('cartesian_hessian',payload.get('hessian')))
    cfg=IRCSettings(method=args.method,step_size=args.step,max_steps=args.max_steps,
                    gradient_tolerance=args.gradient_tolerance,dvv_speed=args.dvv_speed)
    result=trace_irc(evaluate,deck.coordinates_angstrom,
                     [atomic_mass(int(atomic_number(a))) for a in deck.atoms],
                     mode_cartesian=mode,cartesian_hessian=hessian,settings=cfg,
                     run_dir=args.out,surface_id=surface_id,atoms=deck.atoms)
    print(json.dumps(result,indent=2))
    return 0 if result['converged'] else 2


if __name__=='__main__':
    raise SystemExit(main())
