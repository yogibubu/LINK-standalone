"""Residual-qualified recovery of a native real MC-PDFT response system.

PySCF supplies the right-hand side, Hessian action and nuclear response.
MINRES retries a failed CG solve without changing the wavefunction, energy,
active space or response equations. An incompatible null-space component
remains a failure; no diagonal shift or force fitting changes that system.
"""
import numpy as np


def refine_lagrange_solution(gradient, initial):
    from scipy.sparse.linalg import LinearOperator, minres
    converged, vector, rhs, action, diagonal = initial
    threshold = max(float(gradient.conv_atol),float(gradient.conv_rtol)*float(np.linalg.norm(rhs)))
    residual = float(np.linalg.norm(rhs+action(vector)))
    if converged and np.isfinite(residual) and residual <= threshold:
        gradient.response_recovery = dict(solver='native CG',converged=True,
            residual_norm=residual,threshold=threshold)
        return initial
    if np.iscomplexobj(rhs):
        raise ValueError('real symmetric response required for MINRES recovery')
    operator = LinearOperator((len(rhs),len(rhs)),matvec=action,dtype=float)
    # MINRES stops on a backward-error criterion, which does not imply the
    # requested original residual bound. Refine its tolerance, never the
    # physical Hessian or the acceptance threshold.
    attempts = []
    best = None
    initial_rtol = min(float(gradient.conv_rtol),1e-9)
    for factor in (1.,1.e-2,1.e-4):
        trial, info = minres(operator,-rhs,rtol=initial_rtol*factor,
            maxiter=max(200,4*len(rhs)),check=True)
        residual = float(np.linalg.norm(rhs+action(trial)))
        finite = bool(np.all(np.isfinite(trial)) and np.isfinite(residual))
        attempts.append(dict(rtol=initial_rtol*factor,info=int(info),residual_norm=residual))
        if finite and (best is None or residual < best[0]):
            best = residual, trial, info
        if finite and info == 0 and residual <= threshold:
            break
    if best is None:
        residual, vector, info = float('inf'), trial, info
    else:
        residual, vector, info = best
    converged = bool(info == 0 and np.all(np.isfinite(vector)) and residual <= threshold)
    gradient.response_recovery = dict(solver='MINRES on unchanged native Hessian action',
        converged=converged,info=int(info),residual_norm=residual,threshold=threshold,
        electronic_state_changed=False,attempts=attempts)
    return converged,vector,rhs,action,diagonal


def qualified_pdft_gradient(mc):
    from pyscf.grad.mcpdft import Gradients

    class QualifiedGradient(Gradients):
        def solve_lagrange(self, *args, **kwargs):
            return refine_lagrange_solution(self,super().solve_lagrange(*args,**kwargs))

    return QualifiedGradient(mc)
