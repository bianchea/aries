"""Exact affine delta substitution and Gaussian Schur complements."""
from dataclasses import replace
from .convergence import preparation_phase
import numpy as np
from ..errors import SpectroscopyError
from .model import (AffineTemporalMap,GaussianFactor,ExponentialFactor,DeltaFactor,
                    QuadraticFactor,TemporalHarmonic,TemporalPreparationStep,FourierWindowFactor)


def eliminate_delta_system(matrix, offsets, candidates):
    """Return x=x0+T u and the delta measure, or None for inconsistency.

    Dependent consistent delta equations are products of distributions, not
    harmless repeated linear constraints. They require a contact prescription.
    The Jacobian is absolute: reversing an integration coordinate adds no sign.
    """
    from scipy.linalg import qr
    A=np.asarray(matrix,float);a=np.asarray(offsets,float)
    rank=np.linalg.matrix_rank(A) if A.size else 0
    if np.linalg.matrix_rank(np.c_[A,a])>rank:return None
    if rank<len(A):raise SpectroscopyError('dependent delta distributions require a contact prescription',classification='mathematical_prescription_required',stage='exact_delta_reduction')
    candidates=tuple(candidates)
    if not candidates or np.linalg.matrix_rank(A[:,candidates])<len(A):
        raise ValueError('delta distribution is not localized in the integrated subspace')
    _,_,pivot=qr(A[:,candidates],pivoting=True,mode='economic')
    eliminated=tuple(candidates[j] for j in pivot[:len(A)])
    free=tuple(j for j in range(A.shape[1]) if j not in eliminated)
    square=A[:,eliminated]
    origin=np.zeros(A.shape[1]);origin[list(eliminated)]=np.linalg.solve(square,-a)
    slopes=np.zeros((A.shape[1],len(free)));slopes[list(free),np.arange(len(free))]=1.
    slopes[list(eliminated)]=-np.linalg.solve(square,A[:,free])
    return AffineTemporalMap(tuple(origin),tuple(map(tuple,slopes))),1/abs(np.linalg.det(square)),eliminated


def gaussian_schur(precision,linear,constant,eliminate):
    """Integrate a positive real Gaussian block over its full real space.

    Complex linear phases are supported. Bounds/causal constraints must have
    been checked by the caller; this formula never substitutes a full line for
    a half-line. Cholesky solves preserve conditioning and the log determinant.
    """
    from scipy.linalg import cho_factor,cho_solve
    Q=np.asarray(precision,float);b=np.asarray(linear,complex)
    removed=tuple(eliminate);kept=tuple(j for j in range(len(b)) if j not in removed)
    factor=cho_factor(Q[np.ix_(removed,removed)],lower=True)
    cross=Q[np.ix_(removed,kept)];v=cho_solve(factor,b[list(removed)])
    reduced=Q[np.ix_(kept,kept)]-cross.T@cho_solve(factor,cross)
    rhs=b[list(kept)]-cross.T@v
    logvalue=complex(constant)+.5*b[list(removed)]@v
    logvalue+=.5*len(removed)*np.log(2*np.pi)-np.log(np.diag(factor[0])).sum()
    return reduced,rhs,logvalue


def substitute_map(affine,substitution):
    a=np.asarray(affine.slopes)
    return AffineTemporalMap(tuple(np.asarray(affine.offsets)+a@substitution.offsets),
                             tuple(map(tuple,a@np.asarray(substitution.slopes))))


def gaussian_interval(precision, linear, constant, lower, upper):
    """Scalar Gaussian/exponential integral on its actual finite/half domain."""
    from scipy.special import log_ndtr
    p=float(precision);b=complex(linear);c=complex(constant)
    if p==0:
        if not np.isfinite([lower,upper]).all():
            if np.isfinite(lower) and np.isposinf(upper) and b.real<0:
                return -np.exp(c+b*lower)/b
            if np.isneginf(lower) and np.isfinite(upper) and b.real>0:
                return np.exp(c+b*upper)/b
            raise ValueError('nonconvergent ordinary scalar exponential integral requires an explicit infinite-domain prescription')
        width=upper-lower
        return np.exp(c+b*lower)*width if b==0 else np.exp(c+b*lower)*np.expm1(b*width)/b
    if p<0:raise ValueError('Gaussian precision must be positive')
    scale=np.sqrt(p);lo=scale*lower-b/scale;hi=scale*upper-b/scale
    logpref=c+b*b/(2*p)+.5*np.log(2*np.pi/p)
    if np.isneginf(lower) and np.isposinf(upper):return np.exp(logpref)
    if np.isneginf(lower):return np.exp(logpref+log_ndtr(hi))
    if np.isposinf(upper):return np.exp(logpref+log_ndtr(-lo))
    # Use the smaller CDF tail and expm1 to preserve finite-interval differences.
    if np.real(lo+hi)>0:
        high=log_ndtr(-lo);low=log_ndtr(-hi)
    else:high=log_ndtr(hi);low=log_ndtr(lo)
    return np.exp(logpref+high)*(-np.expm1(low-high))


def localize_gaussian_domain(integral,tolerance):
    result,operations=_localize_gaussian_domain(integral,tolerance)
    if result.problem != integral.problem:
        result=replace(result,preparation_history=result.preparation_history+(
            TemporalPreparationStep('domain_localization',integral.problem,result.problem,
                exact=False,details=operations),))
    return result,operations


def _localize_gaussian_domain(integral,tolerance):
    """Enclose an unbounded, positive-precision Gaussian source domain.

    The radius uses the chi survival probability about the constrained mode.
    Causality is retained separately. This is a scalar-envelope tail estimate,
    not a bound on an arbitrary opaque tensor supplied by a caller.
    Parametric or nonlocalized directions require prebound domain information.
    """
    problem=integral.problem;n=len(problem.coordinates)
    domains=[(min(c.values),max(c.values)) if c.role in {'fixed','retained'} else
             c.bounds or (-np.inf,np.inf) for c in problem.coordinates]
    if all(np.isfinite(b).all() for b in domains):return integral,()
    Q=np.zeros((n,n));b=np.zeros(n)
    for f in integral.factors:
        if isinstance(f,QuadraticFactor):Q+=f.precision;b+=np.real(f.linear)
        elif isinstance(f,GaussianFactor):
            a=np.asarray(f.argument.slopes)[0];offset=f.argument.offsets[0]
            Q+=np.outer(a,a)/f.width**2;b-=offset*a/f.width**2
        elif isinstance(f,ExponentialFactor):b-=np.real(f.rate)*np.asarray(f.argument.slopes)[0]
    for j,(lo,hi) in enumerate(domains):
        if (np.isneginf(lo) and np.isposinf(hi) and not np.any(Q[:,j])
                and not np.any(problem.event_map.duration_slopes[:,j])
                and not any(a.slopes[0][j] for a,_,_ in integral.constraints)):
            raise ValueError('unlocalized absolute-time integration/Fourier measure requires a distributional or finite-time prescription; a stationary harmonic coefficient is a distinct representation')
    if np.linalg.matrix_rank(Q)<n or any(c.role in {'retained','fixed'} for c in problem.coordinates):
        from scipy.optimize import linprog
        G=list(-problem.event_map.duration_slopes);h=list(np.diff(problem.event_map.offsets))
        for affine,lo,hi in integral.constraints:
            row=np.asarray(affine.slopes)[0];offset=affine.offsets[0]
            if np.isfinite(hi):G.append(row);h.append(hi-offset)
            if np.isfinite(lo):G.append(-row);h.append(offset-lo)
        bounded_domains=list(domains);changed=[]
        for j,(lo,hi) in enumerate(domains):
            if np.isfinite((lo,hi)).all():continue
            options=dict(A_ub=np.asarray(G).reshape(-1,n) if len(G) else None,b_ub=np.asarray(h) if len(h) else None,
                bounds=[(None if np.isneginf(a) else a,None if np.isposinf(b) else b) for a,b in bounded_domains],method='highs')
            limits=[]
            for sign,endpoint in ((1.,lo),(-1.,hi)):
                result=linprog(sign*np.eye(n)[j],**options)
                if result.status==2:return replace(integral,coefficient=0.),(('empty_causal_domain',True),)
                limits.append(sign*float(result.fun) if result.success else endpoint)
            if limits[0]!=lo or limits[1]!=hi:bounded_domains[j]=tuple(limits);changed.append(j)
        if changed:
            problem=replace(problem,coordinates=tuple(replace(c,bounds=bounded_domains[j],
                role='integrated' if c.role=='global_origin' and np.isfinite(bounded_domains[j]).all() else c.role)
                if j in changed else c for j,c in enumerate(problem.coordinates)))
            integral=replace(integral,problem=problem);domains=bounded_domains
            if all(np.isfinite(d).all() for d in domains):return integral,(('affine_domain_bounds',tuple(changed)),)
        unbounded=[j for j,(lo,hi) in enumerate(domains) if not np.isfinite((lo,hi)).all()]
        bounded=[j for j in range(n) if j not in unbounded]
        block=Q[np.ix_(unbounded,unbounded)]
        if np.linalg.matrix_rank(block)<len(unbounded):
            return _enclose_gaussian_cone(integral,Q,b,domains,G,h,tolerance)
        from scipy.linalg import cho_factor,cho_solve
        from scipy.special import gammainccinv
        factor=cho_factor(block,lower=True)
        slopes=-cho_solve(factor,Q[np.ix_(unbounded,bounded)])
        center=cho_solve(factor,b[unbounded])
        lower=center.copy();upper=center.copy()
        for k,j in enumerate(bounded):
            endpoints=slopes[:,k,None]*np.asarray(domains[j])
            lower+=endpoints.min(axis=1);upper+=endpoints.max(axis=1)
        covariance=cho_solve(factor,np.eye(len(unbounded)))
        radius=np.sqrt(2*gammainccinv(len(unbounded)/2,tolerance))*np.sqrt(np.diag(covariance))
        # A Gaussian center outside a causal half-line cannot be clipped
        # against a nominal tail window: the constrained tail is nonempty.
        if any((np.isfinite(domains[j][0]) and upper[k]+radius[k]<=domains[j][0]) or
               (np.isfinite(domains[j][1]) and lower[k]-radius[k]>=domains[j][1])
               for k,j in enumerate(unbounded)):
            return _enclose_gaussian_cone(integral,Q,b,domains,G,h,tolerance)
        coordinates=list(problem.coordinates)
        for k,j in enumerate(unbounded):
            lo,hi=domains[j]
            coordinates[j]=replace(coordinates[j],role='integrated' if coordinates[j].role=='global_origin' else coordinates[j].role,
                bounds=(lo if np.isfinite(lo) else lower[k]-radius[k],hi if np.isfinite(hi) else upper[k]+radius[k]))
        return replace(integral,problem=replace(problem,coordinates=tuple(coordinates))),(
            ('conditional_gaussian_tail_probability',float(tolerance)),)

    from scipy.linalg import cho_factor,cho_solve
    from scipy.optimize import minimize,LinearConstraint,linprog
    from scipy.special import gammainccinv
    factor=cho_factor(Q,lower=True);cov=cho_solve(factor,np.eye(n))
    G=list(-problem.event_map.duration_slopes);h=list(np.diff(problem.event_map.offsets))
    for a,lo,hi in integral.constraints:
        row=np.asarray(a.slopes)[0];offset=a.offsets[0]
        if np.isfinite(hi):G.append(row);h.append(hi-offset)
        if np.isfinite(lo):G.append(-row);h.append(offset-lo)
    G,h=np.asarray(G),np.asarray(h)
    mean=cho_solve(factor,b);initial=np.clip(mean,np.array(domains)[:,0],np.array(domains)[:,1])
    result=minimize(lambda x:.5*x@Q@x-b@x,initial,jac=lambda x:Q@x-b,
        method='SLSQP',bounds=domains,constraints=(LinearConstraint(G,-np.inf,h),),
        options={'ftol':1e-12,'maxiter':500})
    if not result.success:
        feasible=linprog(np.zeros(n),A_ub=G,b_ub=h,bounds=domains,method='highs')
        if feasible.status==2:return replace(integral,coefficient=0.),(('empty_causal_domain',True),)
        raise RuntimeError('Gaussian source-mode localization failed: '+result.message)
    radius=np.sqrt(2*gammainccinv(n/2,tolerance))*np.sqrt(np.diag(cov))
    coords=[]
    for j,c in enumerate(problem.coordinates):
        lo,hi=domains[j]
        bounds=(lo if np.isfinite(lo) else result.x[j]-radius[j],
                hi if np.isfinite(hi) else result.x[j]+radius[j])
        coords.append(replace(c,role='integrated' if c.role=='global_origin' else c.role,bounds=bounds))
    problem=replace(problem,coordinates=tuple(coords))
    return replace(integral,problem=problem),(('gaussian_tail_probability',float(tolerance)),)


def _enclose_gaussian_cone(integral,Q,b,domains,G,h,tolerance):
    """Enclose positive Gaussian directions about the exact constrained mode.

    Causal inequalities bound remaining null directions. The scalar enclosure
    remains empirical for an opaque molecular tensor; no fictitious decay is
    supplied when the cone is unbounded.
    """
    n=len(domains);problem=integral.problem
    eigenvectors,eigenbasis=np.linalg.eigh(Q)
    positive=eigenvectors>np.finfo(float).eps*max(1,n)*float(eigenvectors.max(initial=0))
    if not np.any(positive):return integral,()
    basis=eigenbasis[:,positive];values=eigenvectors[positive]
    # Keep the full linear term in constrained minimization. Its component
    # along a null direction can be bounded by exact affine constraints;
    # requiring range(Q) membership would reject that convergent geometry.
    from scipy.optimize import minimize,LinearConstraint,linprog
    from scipy.special import gammainccinv
    feasible=linprog(np.zeros(n),A_ub=np.asarray(G).reshape(-1,n) if len(G) else None,b_ub=np.asarray(h) if len(h) else None,
        bounds=[(None if np.isneginf(a) else a,None if np.isposinf(z) else z) for a,z in domains],method='highs')
    if feasible.status==2:return replace(integral,coefficient=0.),(('exact_empty_causal_domain',True),)
    if not feasible.success:return integral,()
    mode=minimize(lambda x:.5*x@Q@x-b@x,feasible.x,jac=lambda x:Q@x-b,
        method='SLSQP',bounds=domains,constraints=(LinearConstraint(np.asarray(G).reshape(-1,n),-np.inf,np.asarray(h)),) if len(G) else (),
        options={'ftol':1e-12,'maxiter':500})
    if not mode.success:return integral,()
    radius=np.sqrt(2*gammainccinv(n/2,tolerance)/values)
    center=basis.T@mode.x
    enclosure_G=np.vstack((np.asarray(G).reshape(-1,n),basis.T,-basis.T))
    enclosure_h=np.r_[h,center+radius,-center+radius]
    enclosed=[]
    for j,(lo,hi) in enumerate(domains):
        limits=[]
        for sign,endpoint in ((1.,lo),(-1.,hi)):
            result=linprog(sign*np.eye(n)[j],A_ub=enclosure_G,b_ub=enclosure_h,
                bounds=[(None if np.isneginf(a) else a,None if np.isposinf(z) else z) for a,z in domains],method='highs')
            limits.append(sign*float(result.fun) if result.success else endpoint)
        enclosed.append(tuple(limits))
    if any(not np.isfinite(x).all() for x in enclosed):return integral,()
    coordinates=tuple(replace(c,bounds=enclosed[j],role='integrated' if c.role=='global_origin' else c.role)
        if c.role not in {'fixed','retained'} else c for j,c in enumerate(problem.coordinates))
    return replace(integral,problem=replace(problem,coordinates=coordinates)),(
        ('causal_gaussian_enclosure',float(tolerance)),
        ('domain_localization','empirical localization; opaque tensor tail not bounded'))

def factor_dependencies(factor):
    if isinstance(factor,QuadraticFactor):
        return tuple(int(j) for j in np.flatnonzero(np.any(np.asarray(factor.precision)!=0,axis=0)|(np.asarray(factor.linear)!=0)))
    return tuple(int(j) for j in np.flatnonzero(np.any(np.asarray(factor.argument.slopes)!=0,axis=0)))


def substitute_factor(factor,substitution):
    if isinstance(factor,QuadraticFactor):
        n=len(substitution.offsets);Q=np.asarray(factor.precision).reshape(n,n)
        b=np.asarray(factor.linear);a=np.asarray(substitution.offsets);T=np.asarray(substitution.slopes)
        return QuadraticFactor(tuple(map(tuple,T.T@Q@T)),tuple(T.T@(b-Q@a)),
                               factor.constant+b@a-.5*a@Q@a,
                               tuple(T.T@(np.asarray(factor.experimental_linear)-Q@a)) if factor.experimental_linear else ())
    return replace(factor,argument=substitute_map(factor.argument,substitution))


def _translation_solution(matrix,target):
    """Prove consistency of the represented affine equations.

    Fast axis translations need no elimination. Otherwise exact rational
    elimination on the stored binary floats distinguishes a genuinely zero
    dependence from an arbitrarily broad finite envelope. A small numerical
    least-squares residual cannot justify an infinite-volume quotient.
    """
    from fractions import Fraction
    if not np.isfinite(matrix).all():return None
    anchor=int(np.flatnonzero(target)[0])
    for j in range(matrix.shape[1]):
        scale=matrix[anchor,j]
        if scale and np.array_equal(matrix[:,j],scale*target):
            v=np.zeros(matrix.shape[1]);v[j]=1/scale
            return v
    rows=[[Fraction(float(x)) for x in row]+[Fraction(float(y))]
          for row,y in zip(matrix,target)]
    pivots=[];rank=0
    for column in range(matrix.shape[1]):
        pivot=next((j for j in range(rank,len(rows)) if rows[j][column]),None)
        if pivot is None:continue
        rows[rank],rows[pivot]=rows[pivot],rows[rank]
        divisor=rows[rank][column];rows[rank]=[x/divisor for x in rows[rank]]
        for j,row in enumerate(rows):
            if j!=rank and row[column]:
                multiplier=row[column];rows[j]=[x-multiplier*y for x,y in zip(row,rows[rank])]
        pivots.append(column);rank+=1
    if any(not any(row[:-1]) and row[-1] for row in rows):return None
    v=np.zeros(matrix.shape[1])
    try:
        for row,column in zip(rows,pivots):v[column]=float(row[-1])
    except OverflowError:return None
    return v if np.isfinite(v).all() else None


@preparation_phase('exact_reduction')
def reduce_integral(integral, *, optimize=True):
    """Deterministic exact substitutions before any numerical resolution."""
    problem=integral.problem;n=len(problem.coordinates);kept=tuple(range(n));operations=[]
    factors=integral.factors
    def record(kind, before, substitution=None, details=()):
        return replace(integral, preparation_history=integral.preparation_history+(
            TemporalPreparationStep(kind,before,integral.problem,substitution,True,details),))
    if integral.coefficient==0 or any(isinstance(f,(GaussianFactor,DeltaFactor)) and f.coefficient==0 for f in factors):
        return replace(integral,coefficient=0.),(('zero_scalar_factor',True),),kept
    fixed=tuple(j for j,c in enumerate(problem.coordinates) if c.role=='fixed')
    if fixed:
        before=problem
        free=tuple(j for j in range(n) if j not in fixed)
        origin=tuple(problem.coordinates[j].values[0] if j in fixed else 0. for j in range(n))
        substitution=AffineTemporalMap(origin,tuple(tuple(float(k==j) for k in free) for j in range(n)))
        phases=np.asarray(problem.transform_slopes).reshape(len(problem.transform_slopes),n)
        offsets=np.asarray(integral.fourier_offsets or (0.,)*len(phases))+phases@origin
        factors=tuple(substitute_factor(f,substitution) for f in factors)
        problem=replace(problem,coordinates=tuple(problem.coordinates[j] for j in free),
            event_map=substitute_map(problem.event_map,substitution),dependencies=(),
            transform_slopes=tuple(map(tuple,phases@np.asarray(substitution.slopes))))
        integral=replace(integral,problem=problem,factors=factors,fourier_offsets=tuple(offsets),
            constraints=tuple((substitute_map(a,substitution),lo,hi) for a,lo,hi in integral.constraints))
        integral=record('fixed_substitution',before,substitution,(('removed_indices',fixed),))
        operations.append(('fixed_substitution',tuple((kept[j],origin[j]) for j in fixed)))
        kept=tuple(kept[j] for j in free);n=len(free)
    delta=[f for f in factors if isinstance(f,DeltaFactor)]
    if delta:
        before=problem
        candidates=[j for j,c in enumerate(problem.coordinates) if c.role in {'integrated','global_origin'}]
        # Among equally conditioned pivots, eliminate molecular-independent
        # coordinates first. This retains the duration basis instead of
        # creating avoidable differences of two numerical source times.
        candidates.sort(key=lambda j:(np.count_nonzero(problem.event_map.duration_slopes[:,j]),j))
        solution=eliminate_delta_system([f.argument.slopes[0] for f in delta],
                                        [f.argument.offsets[0] for f in delta],candidates)
        if solution is None:
            return replace(integral,coefficient=0.),(('inconsistent_delta',True),),kept
        substitution,jacobian,removed=solution
        free=tuple(j for j in range(n) if j not in removed)
        factors=tuple(substitute_factor(f,substitution) for f in factors if not isinstance(f,DeltaFactor))
        constraints=tuple((substitute_map(a,substitution),lo,hi) for a,lo,hi in integral.constraints)
        for j in removed:
            lo,hi=problem.coordinates[j].bounds or (-np.inf,np.inf)
            if np.isfinite(lo) or np.isfinite(hi):
                constraints+=((AffineTemporalMap((substitution.offsets[j],),(substitution.slopes[j],)),lo,hi),)
        phases=np.asarray(problem.transform_slopes).reshape(len(problem.transform_slopes),n)
        offsets=np.asarray(integral.fourier_offsets or (0.,)*len(phases))+phases@substitution.offsets
        problem=replace(problem,coordinates=tuple(problem.coordinates[j] for j in free),
            event_map=substitute_map(problem.event_map,substitution),dependencies=(),
            transform_slopes=tuple(map(tuple,phases@np.asarray(substitution.slopes))))
        integral=replace(integral,problem=problem,factors=factors,constraints=constraints,
            coefficient=integral.coefficient*jacobian*np.prod([f.coefficient for f in delta]),
            fourier_offsets=tuple(offsets))
        integral=record('delta_elimination',before,substitution,(('jacobian',float(jacobian)),('removed_indices',removed)))
        operations.append(('delta_elimination',tuple(removed)))
        kept=tuple(kept[j] for j in free)
    constant=np.all(problem.event_map.duration_slopes==0,axis=1)
    if np.any(np.diff(problem.event_map.offsets)[constant]<0):
        return replace(integral,coefficient=0.),tuple(operations)+(('exact_empty_causal_domain',True),),kept
    # Covariance is a property of the *combined* exponent and actual affine
    # geometry. A global_origin requests a quotient; an ordinary full-line
    # integral never becomes a coefficient merely because it is stationary.
    n=len(problem.coordinates)
    candidates=[j for j,c in enumerate(problem.coordinates) if
        c.role=='global_origin' and (not c.bounds or c.bounds==(-np.inf,np.inf)) or (integral.stationary_reference is not None
        and c.role=='integrated' and c.bounds==(-np.inf,np.inf))]
    if candidates and not problem.stationary:
        operations.append(('stationary_factorization_inapplicable','molecular translation invariance is not declared'))
    if candidates and problem.stationary:
        Q=np.zeros((n,n));b=np.zeros(n,complex)
        for f in integral.factors:
            if isinstance(f,QuadraticFactor):Q+=f.precision;b+=f.linear
            elif isinstance(f,GaussianFactor):
                row=np.asarray(f.argument.slopes)[0]
                Q+=np.outer(row,row)/f.width**2
                b+=(-f.argument.offsets[0]/f.width**2-1j*f.carrier)*row
            elif isinstance(f,ExponentialFactor):b-=f.rate*np.asarray(f.argument.slopes)[0]
        Q=(Q+Q.T)/2  # Only the symmetric part enters q.T @ Q @ q.
        phases=np.asarray(problem.transform_slopes).reshape(len(problem.transform_slopes),n)
        equations=[np.asarray(problem.event_map.slopes)[:,candidates],Q[:,candidates],
                   b.real[None,candidates],phases[:,candidates]]
        rhs=[np.ones(len(problem.event_map.offsets)),np.zeros(n),np.zeros(1),np.zeros(len(phases))]
        for f in integral.factors:
            if isinstance(f,(DeltaFactor,FourierWindowFactor)):
                equations.append(np.asarray(f.argument.slopes)[:,candidates]);rhs.append(np.zeros(1))
        for affine,lo,hi in integral.constraints:
            if np.isfinite((lo,hi)).any():
                equations.append(np.asarray(affine.slopes)[:,candidates]);rhs.append(np.zeros(1))
        if problem.event_supports:
            # Absolute event supports are physical boundaries, not a gauge.
            equations.append(np.asarray(problem.event_map.slopes)[:len(problem.event_supports),candidates])
            rhs.append(np.zeros(len(problem.event_supports)))
        matrix=np.vstack(equations);target=np.concatenate(rhs)
        # Row scaling is structural (machine roundoff), never an amplitude
        # threshold. In particular a tiny real decay must not become a phase.
        scale=np.max(abs(matrix),axis=1);scale[scale==0]=1.
        A=matrix/scale[:,None];r=target/scale
        v=_translation_solution(matrix,target)
        proven=(v is not None and np.linalg.norm(A@v-r,np.inf)<=
                32*np.finfo(float).eps*max(1,len(candidates)))
        if proven:
            before=problem
            direction=np.zeros(n);direction[candidates]=v
            pivot=int(np.argmax(abs(v)));j=candidates[pivot]
            free=tuple(k for k in range(n) if k!=j)
            reference=integral.stationary_reference
            row=(np.asarray(problem.event_map.slopes)[reference] if reference is not None
                 else np.eye(n)[j]/v[pivot])
            reference_offset=problem.event_map.offsets[reference] if reference is not None else 0.
            # q = v*T + P*u; choose the physical section t_reference=0.
            P=np.eye(n)[:,free]
            T=P-np.outer(direction,row@P)
            origin=-direction*reference_offset
            substitution=AffineTemporalMap(tuple(origin),tuple(map(tuple,T)))
            frequency=-float(b.imag@direction)
            factors=tuple(substitute_factor(f,substitution) for f in integral.factors)
            offsets=np.asarray(integral.fourier_offsets or (0.,)*len(phases))+phases@origin
            problem=replace(problem,coordinates=tuple(problem.coordinates[k] for k in free),
                event_map=substitute_map(problem.event_map,substitution),dependencies=(),
                transform_slopes=tuple(map(tuple,phases@T)))
            harmonic=TemporalHarmonic(frequency,AffineTemporalMap((reference_offset,),(tuple(row),)))
            integral=replace(integral,problem=problem,factors=factors,
                coefficient=integral.coefficient*abs(v[pivot]),fourier_offsets=tuple(offsets),
                harmonics=integral.harmonics+(harmonic,),
                constraints=tuple((substitute_map(a,substitution),lo,hi) for a,lo,hi in integral.constraints))
            integral=record('stationary_harmonic_factorization',before,substitution,
                (('jacobian',float(abs(v[pivot]))),('harmonic',harmonic),('removed_indices',(j,))))
            operations.append(('stationary_translation_gauge' if frequency==0 else 'stationary_translation_covariance',
                (kept[j],harmonic.as_dict())))
            kept=tuple(kept[k] for k in free)
        else:operations.append(('stationary_factorization_inapplicable','exponent, Fourier measure or domain breaks translation covariance'))
    if not optimize:return integral,tuple(operations),kept
    # Independent scalar-only coordinates are integrated before the opaque
    # molecular function. Finite and half-line bounds stay in the CDF formula.
    for j in reversed(range(len(problem.coordinates))):
        c=problem.coordinates[j]
        if c.role!='integrated' or np.any(problem.event_map.duration_slopes[:,j]):continue
        if any(np.asarray(a.slopes)[0,j] for a,_,_ in integral.constraints):continue
        if any(row[j] for row in problem.transform_slopes):continue
        involved=[f for f in integral.factors if j in factor_dependencies(f)]
        if any(isinstance(f,FourierWindowFactor) for f in involved):continue
        if any(factor_dependencies(f)!=(j,) for f in involved):continue
        precision=0.;linear=0j;constant=0j
        for f in involved:
            if isinstance(f,QuadraticFactor):
                precision+=f.precision[j][j];linear+=f.linear[j];constant+=f.constant
                continue
            a=f.argument.slopes[0][j];offset=f.argument.offsets[0]
            if isinstance(f,GaussianFactor):
                precision+=a*a/f.width**2;linear+=(-offset/f.width**2-1j*f.carrier)*a
                if f.coefficient==0:return replace(integral,coefficient=0.),tuple(operations)+(('zero_scalar_factor',True),),kept
                constant+=-.5*(offset/f.width)**2-1j*f.carrier*offset+np.log(complex(f.coefficient))
            elif isinstance(f,ExponentialFactor):linear-=f.rate*a;constant-=f.rate*offset
        if precision==0 and not np.isfinite(c.bounds).all():
            # Only a genuinely decaying half-line is an ordinary Laplace integral.
            if not (np.isfinite(c.bounds[0]) and np.isposinf(c.bounds[1]) and linear.real<0
                    or np.isneginf(c.bounds[0]) and np.isfinite(c.bounds[1]) and linear.real>0):continue
        before=problem
        coefficient=gaussian_interval(precision,linear,constant,*c.bounds)
        free=tuple(k for k in range(len(problem.coordinates)) if k!=j)
        substitution=AffineTemporalMap((0.,)*len(problem.coordinates),
            tuple(tuple(float(k==i) for k in free) for i in range(len(problem.coordinates))))
        remaining=tuple(substitute_factor(f,substitution)
                        for f in integral.factors if f not in involved)
        problem=replace(problem,coordinates=tuple(problem.coordinates[k] for k in free),
            event_map=substitute_map(problem.event_map,substitution),dependencies=(),
            transform_slopes=tuple(tuple(row[k] for k in free) for row in problem.transform_slopes))
        integral=replace(integral,problem=problem,factors=remaining,coefficient=integral.coefficient*coefficient,
            constraints=tuple((substitute_map(a,substitution),lo,hi) for a,lo,hi in integral.constraints))
        integral=record('analytic_gaussian' if precision else 'analytic_laplace' if not np.isfinite(c.bounds).all() else 'analytic_exponential',
            before,details=(('removed_indices',(j,)),('coefficient',complex(coefficient)),('real_precision',float(precision)),('linear',complex(linear))))
        operations.append(('independent_scalar_integral',kept[j]));kept=tuple(kept[k] for k in free)
    factors=integral.factors
    n=len(problem.coordinates)
    phases=np.asarray(problem.transform_slopes).reshape(len(problem.transform_slopes),n)
    eligible=[j for j,c in enumerate(problem.coordinates) if
        (c.role=='global_origin' and not c.bounds or c.role in {'global_origin','integrated'} and c.bounds==(-np.inf,np.inf))
        and not np.any(problem.event_map.duration_slopes[:,j])
        and not any(np.asarray(a.slopes)[0,j] for a,_,_ in integral.constraints)]
    eligible=[j for j in eligible if not any(isinstance(f,FourierWindowFactor)
              and j in factor_dependencies(f) for f in factors)]
    if eligible:
        Q=np.zeros((n,n));b=np.zeros(n,complex);constant=0j;be=np.zeros(n,complex)
        for f in factors:
            if isinstance(f,QuadraticFactor):
                Q+=f.precision;b+=f.linear;constant+=f.constant
                be+=f.experimental_linear or f.linear
                continue
            a=np.asarray(f.argument.slopes)[0];offset=f.argument.offsets[0]
            if isinstance(f,GaussianFactor):
                Q+=np.outer(a,a)/f.width**2;b+=(-offset/f.width**2-1j*f.carrier)*a
                be+=(-offset/f.width**2-1j*f.carrier)*a
                constant+=-.5*(offset/f.width)**2-1j*f.carrier*offset+np.log(complex(f.coefficient))
            elif isinstance(f,ExponentialFactor):
                b-=f.rate*a;constant-=f.rate*offset
                be-=(f.rate if f.experimental_phase else complex(f.rate).real)*a
        gaussian=[j for j in eligible if Q[j,j]>0]
        gauge=[]  # Translation quotients are proven above, never inferred from a null column.
        removed=tuple(sorted(gaussian+gauge));free=tuple(j for j in range(n) if j not in removed)
        if removed:
            before=problem
            offsets=np.asarray(integral.fourier_offsets or (0.,)*len(phases),complex)
            frequency_precision=np.asarray(integral.frequency_precision or
                tuple((0.,)*len(phases) for _ in phases)).reshape(len(phases),len(phases))
            effective=phases[:,free]
            if gaussian:
                from scipy.linalg import cho_factor,cho_solve
                if np.linalg.matrix_rank(Q[np.ix_(gaussian,gaussian)])<len(gaussian):
                    return integral,tuple(operations)+(('gaussian_schur_inapplicable','rank-deficient block; preserve original scalar integral'),),kept
                factor=cho_factor(Q[np.ix_(gaussian,gaussian)],lower=True)
                H=phases[:,gaussian]
                offsets=offsets+H@cho_solve(factor,b[gaussian])
                effective=effective-H@cho_solve(factor,Q[np.ix_(gaussian,free)])
                frequency_precision=frequency_precision+H@cho_solve(factor,H.T)
                be=be[list(free)]-Q[np.ix_(free,gaussian)]@cho_solve(factor,be[gaussian])
                Q,b,constant=gaussian_schur(Q,b,constant,gaussian)
                remaining=[j for j in range(n) if j not in gaussian]
                index=[remaining.index(j) for j in free];Q=Q[np.ix_(index,index)];b=b[index]
                operations.append(('full_line_gaussian',tuple(gaussian)))
            else:Q=Q[np.ix_(free,free)];b=b[list(free)];be=be[list(free)]
            if gauge:operations.append(('stationary_translation_gauge',tuple(gauge)))
            problem=replace(problem,coordinates=tuple(problem.coordinates[j] for j in free),
                event_map=AffineTemporalMap(problem.event_map.offsets,tuple(tuple(row[j] for j in free) for row in problem.event_map.slopes)),
                transform_slopes=tuple(map(tuple,effective)),dependencies=())
            constraints=tuple((AffineTemporalMap(a.offsets,tuple(tuple(row[j] for j in free) for row in a.slopes)),lo,hi)
                              for a,lo,hi in integral.constraints)
            # Nonquadratic windows are independent of the eliminated block
            # (checked in eligible), but must survive the Schur reduction on
            # the remaining coordinates.
            windows=tuple(replace(f,argument=AffineTemporalMap(f.argument.offsets,
                tuple(tuple(row[j] for j in free) for row in f.argument.slopes)))
                for f in integral.factors if isinstance(f,FourierWindowFactor))
            integral=replace(integral,problem=problem,constraints=constraints,
                             factors=(QuadraticFactor(tuple(map(tuple,Q)),tuple(b),constant,tuple(be)),)+windows,
                             fourier_offsets=tuple(offsets),frequency_precision=tuple(map(tuple,frequency_precision)))
            integral=record('gaussian_schur_complement',before,details=(('removed_indices',removed),))
            kept=tuple(kept[j] for j in free)
    from .. import setting
    setting.inspect_print('EXTERNAL TIME REDUCTION\n'
        f'  Physical/source coordinates: {[(c.label,c.role,c.bounds,c.values) for c in integral.problem.coordinates]}\n'
        f'  Internal molecular map: {integral.problem.event_map.duration_slopes}\n'
        f'  Affine event relationships: {integral.problem.event_map}\n'
        f'  Analytical reductions: {operations}\n'
        f'  Remaining scalar factors: {len(integral.factors)}\n'
        f'  Approximate tails: {integral.tail_estimates}')
    return integral,tuple(operations),kept


def localize_affine_factors(integral, interval_decay, tolerance, *, preserve_analytic_origin=True):
    try:
        result,operations=_localize_affine_factors(integral,interval_decay,tolerance,
            preserve_analytic_origin=preserve_analytic_origin)
    except (ValueError,ArithmeticError,RuntimeError) as exc:
        exc.temporal_integral=integral
        if not hasattr(exc,'preparation_stage'):exc.preparation_stage='temporal_domain_localization'
        raise
    if result.problem != integral.problem:
        result=replace(result,preparation_history=result.preparation_history+(
            TemporalPreparationStep('domain_localization',integral.problem,result.problem,
                exact=False,details=operations),))
    return result,operations


def _localize_affine_factors(integral, interval_decay, tolerance, *, preserve_analytic_origin=True):
    """Bound a residual affine source using supplied decay and Gaussian tails.

    This is preparation metadata: scalar/molecular damping is not multiplied
    again. Causal and delta constraints are exact; Gaussian envelope and decay
    cutoffs are separately recorded tail estimates, never exact-zero proofs.
    """
    from scipy.optimize import linprog
    from scipy.special import ndtri
    problem = integral.problem
    n = len(problem.coordinates)
    D = problem.event_map.duration_slopes
    offset = np.diff(problem.event_map.offsets)
    G, h = list(-D), list(offset)
    equal, rhs = [], []
    for affine, lo, hi in integral.constraints:
        row = np.asarray(affine.slopes)[0]; a = affine.offsets[0]
        if np.isfinite(hi):G.append(row);h.append(hi-a)
        if np.isfinite(lo):G.append(-row);h.append(a-lo)
    for f in integral.factors:
        if isinstance(f, DeltaFactor):
            equal.append(f.argument.slopes[0]);rhs.append(-f.argument.offsets[0])
    domains = [c.bounds if c.bounds else (-np.inf,np.inf) if c.role=='global_origin'
               else (min(c.values),max(c.values)) for c in problem.coordinates]
    options = dict(bounds=[(None if np.isneginf(a) else a,None if np.isposinf(b) else b) for a,b in domains],
        A_eq=np.asarray(equal) if equal else None,b_eq=np.asarray(rhs) if equal else None,method='highs')
    feasible = linprog(np.zeros(n),A_ub=np.asarray(G).reshape(-1,n) if G else None,
        b_ub=np.asarray(h) if h else None,**options)
    if feasible.status == 2:
        return replace(integral,coefficient=0.),(('exact_empty_causal_domain',True),)
    if not feasible.success:
        raise RuntimeError('affine causal feasibility failed: '+feasible.message)
    exact_G=np.asarray(G).reshape(-1,n) if G else None
    exact_h=np.asarray(h) if h else None
    options_without_inequalities=dict(options)
    gaussian = [f for f in integral.factors if isinstance(f,GaussianFactor)]
    windows = [f for f in integral.factors if isinstance(f,FourierWindowFactor)]
    for f in windows:
        # Numerical envelope localization only. Preserve the full window in W
        # and record the original physical domain through the existing owner.
        radius_window = (np.log(1/tolerance)/f.hwhm if f.kind=='lorentzian' else
                         2*np.sqrt(np.log(2)*np.log(1/tolerance))/f.hwhm)
        row=np.asarray(f.argument.slopes)[0];a=f.argument.offsets[0]
        G.extend((row,-row));h.extend((radius_window-a,radius_window+a))
    radius = -float(ndtri(tolerance/(32*max(1,len(gaussian)))))
    for f in gaussian:
        row = np.asarray(f.argument.slopes)[0];a=f.argument.offsets[0]
        G.extend((row,-row));h.extend((radius*f.width-a,radius*f.width+a))
    rates = np.asarray(interval_decay,float)
    if rates.shape != offset.shape or np.any(rates < 0):
        raise ValueError('one nonnegative supplied decay per molecular interval is required')
    linear=rates@D
    constant=float(rates@offset)
    for f in integral.factors:
        if isinstance(f,ExponentialFactor):
            linear=linear+np.real(f.rate)*np.asarray(f.argument.slopes)[0]
            constant+=float(np.real(f.rate)*f.argument.offsets[0])
    if np.any(linear):
        G.append(linear);h.append(np.log(1/tolerance)-constant)
    def gaussian_domain_fallback():
        # Nominal independent Gaussian windows can miss a perfectly
        # nonempty causal tail. Recenter the *combined* scalar
        # envelope on its constrained mode instead of zeroing it.
        surrogate=integral
        if np.any(linear):
            row=linear
            minimum=linprog(row,A_ub=exact_G,b_ub=exact_h,**options_without_inequalities)
            if minimum.success:
                envelope=(AffineTemporalMap((constant,),(tuple(row),)),
                    -np.inf,float(minimum.fun+constant+np.log(1/tolerance)))
                surrogate=replace(surrogate,constraints=surrogate.constraints+(envelope,))
        localized,ops=localize_gaussian_domain(surrogate,tolerance)
        if localized.coefficient==0:
            raise ArithmeticError('approximate envelope localization is empty while the exact causal domain is nonempty; domain localization unresolved')
        return replace(localized,factors=integral.factors,constraints=integral.constraints),(
            ('nominal_gaussian_windows_declined',True),)+ops
    options.update(A_ub=np.asarray(G).reshape(-1,n) if G else None,b_ub=np.asarray(h) if h else None)
    coordinates=[]
    for j,c in enumerate(problem.coordinates):
        limits=[]
        for sign in (1.,-1.):
            result=linprog(sign*np.eye(n)[j],**options)
            if result.status==2:
                return gaussian_domain_fallback()
            if not result.success:
                if result.status==3:
                    scalar_translation=(not np.any(D[:,j]) and
                        not any(f.argument.slopes[0][j] for f in gaussian) and
                        not any(a.slopes[0][j] for a,_,_ in integral.constraints) and
                        not any(row[j] for row in equal) and not np.isfinite(domains[j]).any())
                    if scalar_translation:
                        raise SpectroscopyError('unlocalized absolute-time integration/Fourier measure requires a distributional or finite-time prescription; a stationary harmonic coefficient is a distinct representation',classification='mathematical_prescription_required',stage='temporal_domain_localization')
                    raise SpectroscopyError(f'nonlocalized affine coordinate {c.label!r}: supplied Gaussian envelopes and physical decay do not define an ordinary finite source integral',classification='numerical_limitation',stage='temporal_domain_localization')
                raise RuntimeError('affine source localization failed: '+result.message)
            limits.append(sign*float(result.fun))
        # A delta-pinned coordinate retains its integration measure until
        # exact elimination supplies its Jacobian. Turning its LP enclosure
        # into a zero-width numerical interval would discard that measure.
        if limits[0]==limits[1] and c.role in {'integrated','transformed'}:
            pins=list(equal)+[np.eye(n)[k] for k,value in enumerate(problem.coordinates)
                if value.role in {'fixed','retained'} and domains[k][0]==domains[k][1]]
            if pins and np.linalg.matrix_rank(np.vstack((*pins,np.eye(n)[j])))==np.linalg.matrix_rank(np.asarray(pins)):
                coordinates.append(c)
                continue
            if gaussian:
                # Touching nominal Gaussian windows are not an exact pin.
                # Preserve a nonzero causal tail about its constrained mode.
                return gaussian_domain_fallback()
        # Leave a full-line scalar-only origin available for exact Schur reduction.
        analytic=(preserve_analytic_origin and not any(f.argument.slopes[0][j] for f in windows)
                  and c.role in {'global_origin','integrated'} and domains[j]==(-np.inf,np.inf)
                  and not np.any(D[:,j]) and not any(a.slopes[0][j] for a,_,_ in integral.constraints))
        coordinates.append(c if analytic else replace(c,bounds=tuple(limits),
            role='integrated' if c.role=='global_origin' else c.role))
    return replace(integral,problem=replace(problem,coordinates=tuple(coordinates))),(
        ('residual_affine_domain',True),('gaussian_standardized_tail_radius',radius),
        ('supplied_decay_tail',float(tolerance)))


def orient_half_lines(integral):
    """Use distance from a finite endpoint for left-infinite coordinates.

    This is an exact affine reflection with absolute Jacobian one. It changes
    all factors, Fourier arguments, constraints and molecular durations together.
    It is independent of the origin or quantum meaning of the opaque tensor.
    """
    problem=integral.problem;n=len(problem.coordinates)
    flips={j:c.bounds[1] for j,c in enumerate(problem.coordinates)
           if c.role in {'integrated','transformed'} and c.bounds
           and np.isneginf(c.bounds[0]) and np.isfinite(c.bounds[1])}
    if not flips:return integral,{}
    a=np.zeros(n);T=np.eye(n);coordinates=list(problem.coordinates)
    for j,endpoint in flips.items():
        a[j]=endpoint;T[j,j]=-1.
        coordinates[j]=replace(coordinates[j],bounds=(0.,np.inf))
    reflected, _ = _change_axes(integral, coordinates, a, T, 'half_line_reflection', 1.)
    return reflected, flips


def independent_durations(integral):
    """Use physical durations only when causality itself gives a product domain.

    For tau = A q + B p + c, recover q from tau and retained parameters p.
    Check that every nonnegative tau satisfies the original bounds for all p.
    No damping rates enter this substitution.
    """
    problem = integral.problem
    coords = list(problem.coordinates)
    active = [j for j,c in enumerate(coords) if c.role in {'integrated','transformed'}]
    params = [j for j,c in enumerate(coords) if c.role in {'fixed','retained'}]
    D = problem.event_map.duration_slopes
    if (not active or len(active) != len(D) or len(active)+len(params) != len(coords)
            or integral.scalar_kernel is not None or integral.constraints
            or any(h.frequency != 0 for h in integral.harmonics)
            or any(problem.dependencies) or problem.ordered_event_coordinates
            or any(not coords[j].bounds or not np.isposinf(coords[j].bounds[1]) for j in active)):
        return integral, None
    A = D[:,active]
    if np.linalg.matrix_rank(A) != len(active):
        return integral, None
    inverse = np.linalg.inv(A)
    # A full-line source time may be a signed sum of positive durations.
    # A finite lower limit requires monotonicity on the entire positive cone.
    if any(np.isfinite(coords[j].bounds[0]) and np.any(row < 0)
           for j,row in zip(active,inverse)):
        return integral, None
    a = np.zeros(len(coords))
    T = np.eye(len(coords))
    a[active] = -inverse @ np.diff(problem.event_map.offsets)
    T[np.ix_(active,active)] = inverse
    T[np.ix_(active,params)] = -inverse @ D[:,params]
    if not np.any(a) and np.array_equal(T,np.eye(len(coords))):
        return integral, None
    for j in active:
        minimum = a[j] + sum(min(T[j,k]*min(coords[k].values), T[j,k]*max(coords[k].values))
                              for k in params)
        if minimum < coords[j].bounds[0]:
            return integral, None
        coords[j] = replace(coords[j], bounds=(0.,np.inf))
    return _change_axes(integral, coords, a, T, 'independent_durations', abs(np.linalg.det(inverse)))


def _change_axes(integral, coordinates, a, T, kind, jacobian):
    problem = integral.problem
    n = len(coordinates)
    substitution=AffineTemporalMap(tuple(a),tuple(map(tuple,T)))
    phases=np.asarray(problem.transform_slopes).reshape(-1,n)
    offsets=np.asarray(integral.fourier_offsets or (0.,)*len(phases))+phases@a
    transformed=replace(problem,coordinates=tuple(coordinates),
        event_map=substitute_map(problem.event_map,substitution),transform_slopes=tuple(map(tuple,phases@T)))
    integral=replace(integral,problem=transformed,
        factors=tuple(substitute_factor(f,substitution) for f in integral.factors),
        constraints=tuple((substitute_map(m,substitution),lo,hi) for m,lo,hi in integral.constraints),
        fourier_offsets=tuple(offsets),preparation_history=integral.preparation_history+(
            TemporalPreparationStep(kind,problem,transformed,substitution,True,
                (('absolute_jacobian',jacobian),)),))
    return replace(integral, coefficient=integral.coefficient*jacobian), substitution


def positive_recession_decay(integral, interval_decay=()):
    """Prove strict decay on every unresolved causal recession ray.

    A positive coefficient of one coordinate is insufficient: another growing
    coordinate can cancel it on an allowed joint ray (an undamped population).
    Normalize the nonnegative recession cone, not particular event names.
    Gaussian-decaying rays need no linear damping; test its zero-precision
    subspace. Failure to prove this is an optional-strategy inapplicability.
    """
    from scipy.optimize import linprog
    p=integral.problem;n=len(p.coordinates)
    if not n:return False
    D=p.event_map.duration_slopes
    Q,b,_=combined_decay_geometry(integral,interval_decay)
    scale=max(abs(b),default=0.)
    if not scale or np.min(np.linalg.eigvalsh(Q))<0:return False
    bounds=[];unbounded=[]
    for j,c in enumerate(p.coordinates):
        if c.role in {'fixed','retained'} or c.bounds and np.isfinite(c.bounds).all():bounds.append((0.,0.))
        elif c.bounds and np.isfinite(c.bounds[0]):bounds.append((0.,None));unbounded.append(j)
        else:return False  # leave other charts to existing general preparation
    if not unbounded:return False
    G=list(-D)
    for a,lo,hi in integral.constraints:
        row=np.asarray(a.slopes)[0]
        if np.isfinite(lo):G.append(-row)
        if np.isfinite(hi):G.append(row)
    normalization=np.zeros(n);normalization[unbounded]=1.
    rows=[normalization]
    rows.extend(row/np.max(abs(row)) for row in Q if np.any(row))
    result=linprog(b/scale,A_ub=np.asarray(G).reshape(-1,n) if G else None,
        b_ub=np.zeros(len(G)) if G else None,A_eq=np.asarray(rows),
        b_eq=np.r_[1.,np.zeros(len(rows)-1)],bounds=bounds,method='highs')
    # A scale-aware roundoff margin is a conservative proof test, not a
    # damping/amplitude cutoff. Unproven small positive rates remain unchanged
    # in the original integral and continue through generic preparation.
    margin=64*np.finfo(float).eps*max(1,n)*max(1.,np.sum(abs(b/scale)))
    return bool(result.success and result.fun>margin)


def combined_decay_geometry(integral, interval_decay=()):
    """Combined real scalar precision and decay, plus opaque decay metadata."""
    p=integral.problem;n=len(p.coordinates);D=p.event_map.duration_slopes
    b=np.asarray(interval_decay,float)@D if len(interval_decay) else np.zeros(n)
    Q=np.zeros((n,n));constant=float(np.asarray(interval_decay)@np.diff(p.event_map.offsets)) if len(interval_decay) else 0.
    for f in integral.factors:
        if isinstance(f,ExponentialFactor):
            b+=np.real(f.rate)*np.asarray(f.argument.slopes)[0]
            constant+=float(np.real(f.rate))*f.argument.offsets[0]
        elif isinstance(f,GaussianFactor):
            a=np.asarray(f.argument.slopes)[0]
            Q+=np.outer(a,a)/f.width**2
            b+=f.argument.offsets[0]*a/f.width**2
            constant+=.5*(f.argument.offsets[0]/f.width)**2
        elif isinstance(f,QuadraticFactor):
            Q+=f.precision;b-=np.real(f.linear);constant-=float(np.real(f.constant))
    return Q,b,constant
