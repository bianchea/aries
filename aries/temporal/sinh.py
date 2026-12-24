"""Damping-scaled composite midpoint quadrature on a causal half-line.

Ported from temperature_fixes/aries/integrator.py. Weights contain only the
coordinate Jacobian. Physical damping always remains in its original owner.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq


def sinh_beta(tail, damping_ratio=1.):
    """Solve L*r*beta/sinh(beta)=1 without overflowing at large r."""
    if not 0 < tail < 1 or not np.isfinite(damping_ratio) or damping_ratio < 1:
        raise ValueError('sinh mapping needs 0 < tail < 1 and damping ratio >= 1')
    logscale=np.log(-np.log(tail))+np.log(damping_ratio)
    return _beta_log_scale(logscale)


def _beta_log_scale(logscale):
    if logscale <= 0:return 0.
    def log_sinh(x):
        return np.log(np.sinh(x)) if x < 20 else x-np.log(2.)+np.log1p(-np.exp(-2*x))
    return brentq(lambda b: logscale+np.log(b)-log_sinh(b),1e-7,
                  max(10.,2*logscale+10.),xtol=1e-13)


def sinh_midpoint(order, cutoff, beta, *, lower=0.):
    """Physical midpoint nodes and *undamped* Jacobian weights."""
    if int(order)!=order or order<2 or cutoff<=0 or beta<0 or not np.isfinite((cutoff,beta,lower)).all():
        raise ValueError('invalid sinh midpoint parameters')
    u=(np.arange(int(order))+.5)/order
    if beta < 1e-7:
        nodes=lower+cutoff*u;weights=np.full(int(order),cutoff/order)
        if not np.isfinite(nodes).all() or np.any(weights<=0) or np.any(np.diff(nodes)<=0):
            raise ArithmeticError('uniform midpoint limit exceeds floating-point dynamic range')
        return nodes,weights
    # Ratios of exponentials avoid sinh(beta) overflow, including huge ratios.
    denominator=-np.expm1(-2*beta)
    if beta>600 or cutoff>np.finfo(float).max/max(beta,1.):
        # Form the *physical* ratios in log space: exp(-beta) alone can
        # underflow even when cutoff*exp(-beta) is representable.
        logscale=np.log(cutoff)+beta*(u-1)-np.log(denominator)
        x=np.exp(logscale+np.log(-np.expm1(-2*beta*u)))
        w=np.exp(logscale+np.log(beta)-np.log(order)+np.logaddexp(0.,-2*beta*u))
    else:
        scale=np.exp(beta*(u-1))/denominator
        x=cutoff*scale*(-np.expm1(-2*beta*u))
        w=(cutoff/order)*beta*scale*(1+np.exp(-2*beta*u))
    nodes=lower+x
    if not np.isfinite(nodes).all() or not np.isfinite(w).all() or np.any(w<=0) or np.any(np.diff(nodes)<=0):
        raise ArithmeticError('sinh physical nodes/weights exceed floating-point dynamic range')
    return nodes,w


def resolve_sinh_rule(difficulty, *, lower, damping, tolerance, phase_interval, cutoff=None, phase_bandwidth=None):
    """Refine midpoint rules against a cheap weighted spectral surrogate.

    Defects are empirical surrogate differences, not a complete tensor bound.
    The spectral probes cover the requested Fourier-frequency range (at most
    65 probes); they are not an exhaustive uniform error bound. No molecular
    correlation is evaluated during preparation. Non-nested grids share no
    claimed samples. Work and allocation are bounded explicitly.
    """
    from .model import CoordinateRule
    rates=np.asarray(damping,float).reshape(-1)
    if not len(rates) or not np.isfinite(rates).all() or np.any(rates<=0):
        raise ValueError('sinh quadrature requires strictly positive damping')
    slow,fast=float(min(rates)),float(max(rates))
    tail=min(.01,tolerance*.02)**2
    cutoff=-np.log(tail)/slow if cutoff is None else float(cutoff)
    actual_tail=np.exp(-slow*cutoff)
    beta=_beta_log_scale(np.log(fast)+np.log(cutoff))
    low,high=phase_interval
    frequency=max(abs(low),abs(high)) if phase_bandwidth is None else float(phase_bandwidth)
    # Original C-density heuristic, with the physical *combined* phase scale
    # replacing its spectroscopy-specific energy/frequency inputs. Evaluate
    # beta/sinh(beta) safely; beta=0 has the correct uniform-grid limit.
    L=slow*cutoff
    origin_scaled=np.exp(np.log(slow)-np.log(fast)) if beta else L
    mapping_scale=np.hypot(beta,origin_scaled)
    order=max(32,int(np.ceil(1+10*frequency*mapping_scale/(2*np.pi*slow)))) if frequency else max(32,int(np.ceil(1+10*L)))
    panels=min(65,max(3,int(np.ceil((high-low)*cutoff/np.pi))+1))
    if order>262144:
        raise ArithmeticError('sinh surrogate resolution exceeds preparation budget; convergence not established')
    frequencies=np.linspace(low,high,panels)
    def evaluate(n):
        from .convergence import optional_estimate
        with optional_estimate('sinh_reference',probes=n,columns=difficulty.context_count,
                panels=panels,reference_nodes=n,workspace=n*(32+difficulty.context_count)*16):
            t,w=sinh_midpoint(n,cutoff,beta,lower=lower)
            amplitude=(np.exp(-slow*(t-lower))[:,None] if difficulty.weight is None
                       else np.asarray(difficulty.weight(t)).reshape(n,-1))
            if np.any(np.all(amplitude==0,axis=0)):
                return None
            out=[]
            for start in range(0,len(frequencies),32):
                phase=np.exp(1j*(t-lower)[:,None]*frequencies[start:start+32])
                out.append((w[:,None]*amplitude).T@phase)
            return np.concatenate(out,axis=1)
    def frozen(n,defects,note=''):
        nodes,weights=sinh_midpoint(n,cutoff,beta,lower=lower)
        return CoordinateRule(n,carrier=difficulty.carrier,kappa_max=frequency*cutoff,phase_order=initial_order,
            residual_interval=difficulty.residual_interval,defects=tuple(defects),
            amplitude_representation=difficulty.representation,backend_identity=difficulty.scientific_identity,
            nodes=tuple(nodes),weights=tuple(weights),method='sinh_mapped_midpoint',selection='automatic',
            reason='causal half-line with positive combined decay and molecular dependence',
            mapping_parameters=(('beta',beta),('cutoff',cutoff),('lower',lower),
                ('damping_min',slow),('damping_max',fast),('tail_fraction',float(actual_tail)),('requested_tail_fraction',tail)),
            error_scope='scalar-envelope tail and spectral-surrogate refinement; no complete tensor certificate',
            estimator_status='inconclusive' if note else 'available',estimator_note=note)
    initial_order=order
    from .convergence import OptionalEstimateLimit
    try:previous=evaluate(order)
    except OptionalEstimateLimit as exc:return frozen(order,(),str(exc))
    if previous is None:return frozen(order,(),'sampled-zero sinh importance column is inconclusive')
    defects=[]
    for _ in range(14):
        order*=2
        if order>262144:break
        try:current=evaluate(order)
        except OptionalEstimateLimit as exc:return frozen(order//2,defects,str(exc))
        if current is None:return frozen(order//2,defects,'sampled-zero sinh importance column is inconclusive')
        difference=abs(current-previous)
        relative=np.divide(difference,abs(current),out=np.where(difference==0,0.,np.inf),where=abs(current)>0)
        # Richardson estimate for the second-order composite midpoint rule.
        # This is an empirical asymptotic estimate, not a rigorous certificate.
        defect=float(np.max(relative))/3;defects.append((order,defect))
        if defect <= tolerance*.4:
            return frozen(order,defects)
        previous=current
    raise ArithmeticError('sinh midpoint refinement did not establish requested surrogate tolerance within 262144 nodes')
