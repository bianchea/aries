"""Lazy scalar optical weights on an existing affine temporal integral.

Exact reductions belong to reduction.py. Residual scalar integration uses
SciPy's vector quadrature and never evaluates a molecular function or selects
an internal source rule. Frequency tiles share each scalar quadrature call.
"""
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cached_property
import numpy as np
from scipy.integrate import quad_vec
from .model import AffineTemporalMap
from .phase import scalar_factor_values


@dataclass(frozen=True)
class OpticalWeight:
    integral: object
    external: tuple = ()
    tolerance: float = 1e-9
    cache_size: int = 256
    node_budget: int = 2_000_000
    _cache: object = field(default_factory=OrderedDict,compare=False,repr=False)
    _work: object = field(default_factory=lambda:dict(evaluations=0,optical_nodes=0,
        maximum_error_estimate=0.),compare=False,repr=False)

    @property
    def internal(self):
        return tuple(j for j in range(len(self.integral.problem.coordinates)) if j not in self.external)

    @property
    def output_axes(self):
        p=self.integral.problem
        return self.integral.output_axes or tuple((c.output_label or c.label,c.values)
            for c in p.coordinates if c.role in {'transformed','retained'})

    @property
    def molecular_coordinates(self):
        return tuple(j for j in self.internal if self.integral.problem.coordinates[j].role not in {'fixed','retained'})

    @property
    def center_offsets(self):
        # Origin is a context probe only, never an approximate duration pin.
        return (0.,)*(len(self.integral.problem.event_map.offsets)-1)

    @property
    def signed_carriers(self):
        from .model import GaussianFactor
        return tuple(f.carrier for f in self.integral.factors if isinstance(f,GaussianFactor))

    def affine_phases(self, *, experimental_only=False):
        """Extract exact signed affine phases, retaining the residual in W."""
        p=self.integral.problem
        if self.quadratic is None:
            # Optional exact carrier extraction is unavailable after a
            # nonquadratic scalar window. Keep the entire phase in W.
            zero=(0.,)*(len(p.event_map.offsets)-1)
            return (zero,)*(1+len(self.output_axes))
        Q,b,_=self.quadratic
        if experimental_only:
            from .model import ExponentialFactor,QuadraticFactor,GaussianFactor
            # Construct independently: subtracting a molecular phase from a
            # combined exponent leaks Hamiltonian-dependent rounding into W's
            # experimental descriptor, even when the phase cancels exactly.
            b=np.zeros(len(p.coordinates),complex)
            for f in self.integral.factors:
                if isinstance(f,ExponentialFactor):
                    rate=f.rate if f.experimental_phase else complex(f.rate).real
                    b-=rate*np.asarray(f.argument.slopes)[0]
                elif isinstance(f,QuadraticFactor):b+=f.experimental_linear or f.linear
                elif isinstance(f,GaussianFactor):
                    b+=(-f.argument.offsets[0]/f.width**2-1j*f.carrier)*np.asarray(f.argument.slopes)[0]
        internal=self.molecular_coordinates;external=self.external
        phase=np.zeros((len(self.output_axes),len(p.coordinates)))
        layout=tuple(label for label,_ in self.output_axes)
        for c,row in zip((c for c in p.coordinates if c.role=='transformed'),p.transform_slopes):
            phase[layout.index(c.output_label or c.label)]+=c.transform_sign*np.asarray(row)
        carrier=b.imag[list(internal)].copy();fourier=phase[:,internal].copy()
        if external:
            block=Q[np.ix_(external,external)]
            if np.linalg.matrix_rank(block)==len(external):
                coupling=np.linalg.solve(block,Q[np.ix_(external,internal)])
                carrier-=b.imag[list(external)]@coupling
                fourier-=phase[:,external]@coupling
        duration_inverse=np.linalg.pinv(p.event_map.duration_slopes[:,internal])
        return (tuple(carrier@duration_inverse),*(tuple(row@duration_inverse) for row in fourier))

    def residual_weights(self,rows,*frequencies):
        value=self.weights(rows,*frequencies);carrier,*slopes=self.affine_phases()
        phase=np.asarray(rows)@np.asarray(carrier)
        arrays=np.broadcast_arrays(*frequencies) if frequencies else ()
        total=np.broadcast_to(phase,(value.shape[0],len(rows))).copy()
        for f,slope in zip(arrays,slopes):total+=f.ravel()[:,None]*(np.asarray(rows)@np.asarray(slope))[None,:]
        return value*np.exp(-1j*total)

    def localization_scale(self,coordinate):
        """Conditional Gaussian widths, including moving affine CDF faces."""
        if self.quadratic is None:return None
        columns=tuple(j for j in self.internal if self.integral.problem.coordinates[j].role!='retained')
        Q,_,_=self.quadratic;j=columns[coordinate]
        scales=[float(1/np.sqrt(Q[j,j]))] if Q[j,j]>0 else []
        if self.external:
            block=Q[np.ix_(self.external,self.external)]
            if np.linalg.eigvalsh(block).min(initial=np.inf)>0:
                covariance=np.linalg.inv(block)
                mean_slope=-covariance@Q[list(self.external),j]
                for affine,lower,upper in self.integral.constraints:
                    row=np.asarray(affine.slopes)[0];external=row[list(self.external)]
                    slope=row[j]+external@mean_slope
                    variance=float(external@covariance@external)
                    if slope and variance>0 and (np.isfinite(lower) or np.isfinite(upper)):
                        scales.append(float(np.sqrt(variance)/abs(slope)))
        return min(scales) if scales else None

    def integration_breaks(self,bounds,coordinate):
        """Exact affine support edges; numerical panels belong to the planner."""
        from itertools import product
        p=self.integral.problem
        internal=tuple(j for j in self.internal if p.coordinates[j].role!='retained')
        j=internal[coordinate];lo,hi=bounds[coordinate]
        points=set()
        from .model import FourierWindowFactor
        faces=list(self.integral.constraints)
        for factor in self.integral.factors:
            if isinstance(factor,FourierWindowFactor):
                # Panel hints only; the scalar window keeps its full support.
                width=1/factor.hwhm
                faces.extend((factor.argument,x,x) for x in
                             width*np.array([-8.,-4.,-1.,0.,1.,4.,8.]))
        for affine,lower,upper in faces:
            row=np.asarray(affine.slopes)[0]
            if not row[j]:continue
            columns=[k for k in range(len(row)) if k!=j and row[k]]
            contexts=[]
            for k in columns:
                c=p.coordinates[k]
                domain=bounds[internal.index(k)] if k in internal else c.bounds or (-np.inf,np.inf)
                values=c.values if c.role in {'fixed','retained'} else tuple(v for v in domain if np.isfinite(v))
                if not values:break
                contexts.append(values)
            else:
                for context in product(*contexts):
                    offset=affine.offsets[0]+sum(row[k]*v for k,v in zip(columns,context))
                    for edge in (lower,upper):
                        if np.isfinite(edge):
                            point=(edge-offset)/row[j]
                            if lo<point<hi:
                                points.add(float(point))
        return tuple(sorted(points))

    def as_dict(self):
        return dict(kind='analytical_scalar_weight' if self.analytical else 'deferred_scalar_weight',
            integral=self.integral.identity,external=self.external,tolerance=self.tolerance)

    def refined(self):
        """Independent optical refinement, with a new cache and error target."""
        return replace(self,tolerance=self.tolerance/4,_cache=OrderedDict(),
            _work=dict(evaluations=0,optical_nodes=0,maximum_error_estimate=0.))

    def evaluate(self,molecular_times,output_parameters=()):
        """Return [output tile, molecular row], including retained delays."""
        p=self.integral.problem;rows=np.atleast_2d(np.asarray(molecular_times,float))
        offset=np.diff(p.event_map.offsets)
        if rows.shape[1]!=len(offset):raise ValueError('weight needs one molecular duration per event gap')
        frequencies=tuple(np.asarray(x,float) for x in output_parameters)
        arrays=np.broadcast_arrays(*frequencies) if frequencies else ()
        frequency_rows=np.column_stack([a.ravel() for a in arrays]) if arrays else np.empty((1,0))
        if frequency_rows.shape[1]!=len(self.output_axes):raise ValueError('weight output parameters must match output axes')
        layout=tuple(label for label,_ in self.output_axes)
        retained=tuple(j for j in self.internal if p.coordinates[j].role=='retained')
        fixed=tuple(j for j in self.internal if p.coordinates[j].role=='fixed')
        unknown=tuple(j for j in self.internal if j not in retained+fixed)
        slopes=p.event_map.duration_slopes[:,unknown]
        if unknown and np.linalg.matrix_rank(slopes)<len(unknown):
            raise ArithmeticError('internal affine chart is not determined by molecular durations and retained parameters')
        groups={}
        for i,f in enumerate(frequency_rows):
            key=tuple(float(f[layout.index(p.coordinates[j].output_label or p.coordinates[j].label)]) for j in retained)
            groups.setdefault(key,[]).append(i)
        out=np.empty((len(frequency_rows),len(rows)),complex)
        for parameters,indices in groups.items():
            base=np.zeros(len(p.coordinates));base[list(retained)]=parameters
            for j in fixed:base[j]=p.coordinates[j].values[0]
            origin=offset+p.event_map.duration_slopes@base
            coordinates=np.linalg.lstsq(slopes,(rows-origin).T,rcond=None)[0].T if unknown else np.empty((len(rows),0))
            if not np.allclose(coordinates@slopes.T+origin,rows,rtol=1e-10,atol=1e-12):
                raise ValueError('molecular times do not lie in the reduced affine chart at these physical parameters')
            tile=frequency_rows[indices]
            for k,point in enumerate(coordinates):
                q=base.copy();q[list(unknown)]=point
                key=(tuple(q[list(self.internal)]),tile.shape,tile.tobytes())
                if key in self._cache:
                    out[indices,k]=self._cache[key];self._cache.move_to_end(key);continue
                value,error=self._evaluate_point(q,tile)
                self._work['evaluations']+=1
                self._work['maximum_error_estimate']=max(self._work['maximum_error_estimate'],error)
                out[indices,k]=value
                if self.cache_size:
                    self._cache[key]=value.copy()
                    while len(self._cache)>self.cache_size:self._cache.popitem(last=False)
        return out

    def weights(self,rows,*frequencies):
        return self.evaluate(rows,frequencies)

    @cached_property
    def quadratic(self):
        """Combined exact scalar exponent, before choosing numerical nodes."""
        from .model import GaussianFactor,ExponentialFactor,QuadraticFactor
        n=len(self.integral.problem.coordinates)
        Q=np.zeros((n,n));b=np.zeros(n,complex);c=complex(np.log(complex(self.integral.coefficient))) if self.integral.coefficient else complex(-np.inf)
        for f in self.integral.factors:
            if isinstance(f,GaussianFactor):
                a=np.asarray(f.argument.slopes)[0];offset=f.argument.offsets[0]
                Q+=np.outer(a,a)/f.width**2;b+=(-offset/f.width**2-1j*f.carrier)*a
                c+=-.5*(offset/f.width)**2-1j*f.carrier*offset+np.log(complex(f.coefficient)) if f.coefficient else -np.inf
            elif isinstance(f,ExponentialFactor):
                b-=f.rate*np.asarray(f.argument.slopes)[0];c-=f.rate*f.argument.offsets[0]
            elif isinstance(f,QuadraticFactor):Q+=f.precision;b+=f.linear;c+=f.constant
            else:return None
        Q.setflags(write=False);b.setflags(write=False)
        return Q,b,c

    @property
    def analytical(self):
        if not self.external:return True
        if self.quadratic is None:return False
        Q,b,c=self.quadratic
        block=Q[np.ix_(self.external,self.external)]
        if np.any(block-np.diag(np.diag(block))) or np.any(np.diag(block)<0):return False
        if any(sum(bool(a.slopes[0][j]) for j in self.external)>1 for a,_,_ in self.integral.constraints):return False
        return all(Q[j,j]>0 or np.isfinite(self.integral.problem.coordinates[j].bounds).all() for j in self.external)

    def _analytical_box(self,q,frequencies):
        if not self.analytical or not self.external:return None
        from .reduction import gaussian_interval
        Q,b,c=self.quadratic;p=self.integral.problem
        fixed=list(self.internal);external=list(self.external)
        linear=b[external]-Q[np.ix_(external,fixed)]@q[fixed]
        center=q.copy()
        for k,j in enumerate(external):
            center[j]=linear[k].real/Q[j,j] if Q[j,j]>0 else 0.
        prefactor=self.integral.coefficient*scalar_factor_values(self.integral.factors,center[None,:])[0]
        layout=tuple(label for label,_ in self.output_axes)
        domains=[]
        for j in external:
            lo,hi=p.coordinates[j].bounds or (-np.inf,np.inf)
            for affine,a,z in self.integral.constraints:
                row=np.asarray(affine.slopes)[0]
                if not row[j]:continue
                rest=affine.offsets[0]+row[fixed]@q[fixed]
                ends=((a-rest)/row[j],(z-rest)/row[j]);lo=max(lo,min(ends));hi=min(hi,max(ends))
            if hi<=lo:return np.zeros(len(frequencies),complex)
            domains.append((lo,hi))
        transformed=[(j,coord) for j,coord in enumerate(p.coordinates) if coord.role=='transformed']
        answer=[]
        for frequency in frequencies:
            shift=np.zeros(len(q));offset=0.;omega=[]
            for k,(j,coord) in enumerate(transformed):
                f=frequency[layout.index(coord.output_label or coord.label)]*coord.transform_sign
                shift+=f*np.asarray(p.transform_slopes[k]);omega.append(f)
                offset+=f*(self.integral.fourier_offsets[k] if self.integral.fourier_offsets else 0.)
            exponent=1j*(shift@center+offset)
            if self.integral.frequency_precision:
                exponent-=.5*np.asarray(omega)@self.integral.frequency_precision@np.asarray(omega)
            # Distribute the constant among scalar integrals to retain the
            # existing stable Gaussian-CDF completed-square implementation.
            value=prefactor*np.exp(exponent)
            for k,(j,(lo,hi)) in enumerate(zip(external,domains)):
                value*=gaussian_interval(Q[j,j],linear[k]-Q[j,j]*center[j]+1j*shift[j],0.,lo-center[j],hi-center[j])
            answer.append(value)
        self._work['analytical_evaluations']=self._work.get('analytical_evaluations',0)+1
        return np.asarray(answer)

    def validate_domain(self,q):
        if self._work.get('domain_convergence_checked'):return True
        integral=self.integral;p=integral.problem
        # Establish absolute localization before attempting an infinite
        # numerical external measure. Rank deficiency alone proves nothing:
        # the original affine causal cone may close its null directions.
        if any(not np.isfinite(p.coordinates[j].bounds or (-np.inf,np.inf)).all() for j in self.external):
            from .model import GaussianFactor,QuadraticFactor
            precision=np.zeros((len(q),len(q)))
            for f in integral.factors:
                if isinstance(f,GaussianFactor):
                    a=np.asarray(f.argument.slopes)[0];precision+=np.outer(a,a)/f.width**2
                elif isinstance(f,QuadraticFactor):precision+=f.precision
            if np.linalg.matrix_rank(precision[np.ix_(self.external,self.external)])<len(self.external):
                from .reduction import localize_gaussian_domain,positive_recession_decay,orient_half_lines
                coordinates=tuple(replace(c,role='fixed',values=(q[j],),bounds=(),frequency_range=())
                    if j in self.internal else replace(c,role='integrated',bounds=c.bounds or (-np.inf,np.inf),values=(),frequency_range=())
                    for j,c in enumerate(p.coordinates))
                scalar=replace(integral,problem=replace(p,coordinates=coordinates,transform_slopes=(),dependencies=()))
                from .. import setting
                token=setting.INSPECT.set(False)
                try:
                    from .model import FourierWindowFactor
                    if any(isinstance(f,FourierWindowFactor) for f in scalar.factors):
                        from .reduction import localize_affine_factors
                        localized,_=localize_affine_factors(scalar,
                            (0.,)*(len(p.event_map.offsets)-1),self.tolerance,
                            preserve_analytic_origin=False)
                    else:localized,_=localize_gaussian_domain(scalar,self.tolerance)
                    proof,_=orient_half_lines(localized)
                finally:setting.INSPECT.reset(token)
                if localized.coefficient==0:return False
                if any(not np.isfinite(localized.problem.coordinates[j].bounds).all() for j in self.external) and not positive_recession_decay(proof):
                    raise ArithmeticError('external scalar measure has an unlocalized recession direction; absolute convergence or a distributional prescription is not established')
        # The recession cone depends on affine normals and scalar rates, not
        # on the fixed molecular tuple. Reuse a successful convergence proof.
        self._work['domain_convergence_checked']=True
        return True

    def _evaluate_point(self,q,frequencies):
        integral=self.integral;p=integral.problem
        if np.any(q@p.event_map.duration_slopes.T+np.diff(p.event_map.offsets)<-1e-12):
            return np.zeros(len(frequencies),complex),0.
        for affine,lo,hi in integral.constraints:
            if not any(affine.slopes[0][j] for j in self.external):
                x=affine.event_times(q[None,:])[0,0]
                if not lo<=x<=hi:return np.zeros(len(frequencies),complex),0.
        analytical=self._analytical_box(q,frequencies)
        if analytical is not None:return analytical,0.
        layout=tuple(label for label,_ in self.output_axes)
        transformed=[(j,c) for j,c in enumerate(p.coordinates) if c.role=='transformed']
        def integrand():
            for affine,lo,hi in integral.constraints:
                x=affine.event_times(q[None,:])[0,0]
                if not lo<=x<=hi:return np.zeros(len(frequencies),complex)
            if np.any(q@p.event_map.duration_slopes.T+np.diff(p.event_map.offsets)<-1e-12):
                return np.zeros(len(frequencies),complex)
            return scalar_value()
        def scalar_value():
            phase=np.zeros(len(frequencies),complex);omega=[]
            for k,(j,c) in enumerate(transformed):
                f=frequencies[:,layout.index(c.output_label or c.label)]*c.transform_sign
                argument=q@p.transform_slopes[k]+(integral.fourier_offsets[k] if integral.fourier_offsets else 0.)
                phase+=1j*f*argument;omega.append(f)
            if integral.frequency_precision:
                o=np.column_stack(omega);phase-=.5*np.einsum('fi,ij,fj->f',o,integral.frequency_precision,o)
            return integral.coefficient*scalar_factor_values(integral.factors,q[None,:])[0]*np.exp(phase)
        if not self.validate_domain(q):return np.zeros(len(frequencies),complex),0.
        # Marginal Gaussian centers/scales are numerical panel hints, not
        # support cutoffs. They cover narrow jointly coupled optical factors
        # even when no individual factor depends on this coordinate alone.
        from .model import GaussianFactor,QuadraticFactor,ExponentialFactor
        Q=np.zeros((len(q),len(q)));linear=np.zeros(len(q));constant=np.log(abs(integral.coefficient)) if integral.coefficient else -np.inf
        for f in integral.factors:
            if isinstance(f,GaussianFactor):
                a=np.asarray(f.argument.slopes)[0];Q+=np.outer(a,a)/f.width**2
                linear-=f.argument.offsets[0]*a/f.width**2
                constant+=-.5*(f.argument.offsets[0]/f.width)**2+np.log(abs(f.coefficient)) if f.coefficient else -np.inf
            elif isinstance(f,QuadraticFactor):
                Q+=f.precision;linear+=np.real(f.linear);constant+=np.real(f.constant)
            elif isinstance(f,ExponentialFactor):
                linear-=np.real(f.rate)*np.asarray(f.argument.slopes)[0]
                constant-=np.real(f.rate)*f.argument.offsets[0]
        gaussian_panels={};root_bound=None
        if self.external:
            block=Q[np.ix_(self.external,self.external)]
            if np.linalg.eigvalsh(block).min(initial=np.inf)>0:
                covariance=np.linalg.inv(block)
                h=linear[list(self.external)]-Q[np.ix_(self.external,self.internal)]@q[list(self.internal)]
                mean=covariance@h
                fixed=list(self.internal)
                lognorm=(constant-.5*q[fixed]@Q[np.ix_(fixed,fixed)]@q[fixed]+linear[fixed]@q[fixed]
                    +.5*h@mean+.5*len(self.external)*np.log(2*np.pi)+.5*np.linalg.slogdet(covariance)[1])
                root_bound=float(np.exp(lognorm))
                gaussian_panels={j:tuple(mean[k]+np.sqrt(covariance[k,k])*np.array([-8.,-4.,-2.,0.,2.,4.,8.]))
                    for k,j in enumerate(self.external)}
        max_error=0.
        def integrate(level):
            nonlocal max_error
            if level==len(self.external):return integrand()
            j=self.external[level];c=p.coordinates[j];lo,hi=c.bounds or (-np.inf,np.inf)
            # Last-coordinate constraints become exact conditional bounds.
            remaining=self.external[level+1:]
            constraints=list(integral.constraints)
            for row,offset in zip(p.event_map.duration_slopes,np.diff(p.event_map.offsets)):
                constraints.append((AffineTemporalMap((float(offset),),(tuple(row),)),0.,np.inf))
            for affine,a,b in constraints:
                row=np.asarray(affine.slopes)[0]
                if any(row[k] for k in remaining) or not row[j]:continue
                rest=affine.offsets[0]+row@q-row[j]*q[j]
                ends=((a-rest)/row[j],(b-rest)/row[j]);lo=max(lo,min(ends));hi=min(hi,max(ends))
            if hi<=lo:return np.zeros(len(frequencies),complex)
            if not remaining and self.quadratic is not None and self.quadratic[0][j,j]>=0:
                # The last residual scalar coordinate has an exact Gaussian
                # or Laplace/CDF integral, including its conditional bounds.
                from .reduction import gaussian_interval
                precision,complex_linear,_=self.quadratic
                local=complex_linear[j]-precision[j]@q+precision[j,j]*q[j]
                center=local.real/precision[j,j] if precision[j,j]>0 else np.clip(0.,lo,hi)
                q[j]=center
                base=scalar_value()
                shift=np.zeros(len(frequencies))
                for k,(_,coord) in enumerate(transformed):
                    shift+=frequencies[:,layout.index(coord.output_label or coord.label)]*coord.transform_sign*p.transform_slopes[k][j]
                value=np.asarray([v*gaussian_interval(precision[j,j],local-precision[j,j]*center+1j*s,
                    0.,lo-center,hi-center) for v,s in zip(base,shift)])
                self._work['partial_analytical_contractions']=self._work.get('partial_analytical_contractions',0)+1
                return value
            def function(x):
                if self._work['optical_nodes']>=self.node_budget:
                    raise MemoryError('deferred optical integration exhausted its scalar-node budget; tolerance unchanged')
                self._work['optical_nodes']+=1
                q[j]=x
                return integrate(level+1)
            # Split at exact conditional Gaussian centers to avoid missing a
            # narrow envelope on an infinite external integration domain.
            points=list(gaussian_panels.get(j,()))
            from .model import GaussianFactor,FourierWindowFactor
            for f in integral.factors:
                if not isinstance(f,(GaussianFactor,FourierWindowFactor)):continue
                a=np.asarray(f.argument.slopes)[0]
                if not a[j] or any(a[k] for k in remaining):continue
                center=-(f.argument.offsets[0]+a@q-a[j]*q[j])/a[j]
                width=(f.width if isinstance(f,GaussianFactor) else
                       1/f.hwhm if f.kind=='lorentzian' else np.sqrt(2*np.log(2))/f.hwhm)
                scale=width/abs(a[j]);points.extend(center+scale*np.array([-8.,-4.,0.,4.,8.]))
            boundaries=[lo,*sorted(set(float(x) for x in points if lo<x<hi)),hi]
            value=np.zeros(len(frequencies),complex)
            # An absolute target can be scaled by the *mathematical* full-line
            # Gaussian envelope integral, never by an arbitrary signal floor.
            # This avoids demanding relative precision of underflowed tails.
            absolute=0.
            pending=self.external[level:]
            block=Q[np.ix_(pending,pending)]
            if np.linalg.eigvalsh(block).min(initial=np.inf)>0:
                sign,logdet=np.linalg.slogdet(block)
                if sign>0:
                    fixed=tuple(k for k in range(len(q)) if k not in pending)
                    h=linear[list(pending)]-Q[np.ix_(pending,fixed)]@q[list(fixed)]
                    logbound=(constant-.5*q[list(fixed)]@Q[np.ix_(fixed,fixed)]@q[list(fixed)]
                        +linear[list(fixed)]@q[list(fixed)]+.5*h@np.linalg.solve(block,h)
                        +.5*len(pending)*np.log(2*np.pi)-.5*logdet)
                    absolute=self.tolerance*np.exp(logbound)/(max(1,len(self.external))*(len(boundaries)-1))
            # Over finite parent measures allocate the global analytic
            # envelope error by their exact volume. This is an absolute-error
            # budget, not a lower normalization floor or sampled importance.
            prior=[p.coordinates[k].bounds for k in self.external[:level]]
            if root_bound is not None and all(b and np.isfinite(b).all() for b in prior):
                volume=float(np.prod([b-a for a,b in prior]))
                allocated=root_bound*self.tolerance/(volume*max(1,len(self.external))*(len(boundaries)-1))
                absolute=max(absolute,allocated)
            for a,b in zip(boundaries,boundaries[1:]):
                result,error,info=quad_vec(function,a,b,epsrel=self.tolerance/max(1,len(self.external)),epsabs=absolute,limit=1000,full_output=True)
                if not info.success:
                    raise ArithmeticError(f'external scalar integration did not establish convergence: {info.message}; level={level}, bounds={(a,b)}, error={error}, absolute_target={absolute}, norm={np.max(abs(result))}')
                value+=result;max_error=max(max_error,float(error))
            return value
        return integrate(0),max_error


def reduce_external_times(bound_integral,*,tolerance=1e-9,optimize=True):
    """Construct W before any internal quadrature, keeping optical-only measures.

    Exact substitutions/Schur/Laplace operations use the existing mathematical
    reducer. Residual external integrals remain lazy and independently refined.
    """
    from .reduction import reduce_integral
    from .. import setting
    reduced,operations,_=reduce_integral(bound_integral,optimize=optimize)
    p=reduced.problem
    external=tuple(j for j,c in enumerate(p.coordinates) if c.role in {'integrated','transformed','global_origin'}
        and not np.any(p.event_map.duration_slopes[:,j]))
    weight=OpticalWeight(reduced,external,tolerance)
    setting.inspect_print('EXTERNAL TIME REDUCTION\n'
        f'  External coordinates: {[(c.label,c.role,c.bounds,c.values) for c in bound_integral.problem.coordinates]}\n'
        f'  Affine event relationships: {p.event_map}\n'
        f'  Analytical reductions: {operations}\n'
        f'  Weight W: {"analytical" if weight.analytical else "deferred numerical"}\n'
        f'  Internal dependencies: {weight.internal}\n'
        f'  Remaining external integrations: {external}\n'
        f'  Approximate domain reductions: {reduced.tail_estimates}')
    return weight


def defer_external_integral(integral,*,tolerance,interval_decay=()):
    """Lower unresolved optical-only coordinates to the scalar-kernel protocol.

    Noncanonical charts stay in the original general affine traversal. This is
    an optimization eligibility check, never a physical-support decision.
    """
    from .reduction import factor_dependencies,substitute_map
    p=integral.problem
    if integral.scalar_kernel is not None or p.retained_transforms or p.event_supports or p.ordered_event_coordinates:return integral,()
    external=tuple(j for j,c in enumerate(p.coordinates) if c.role in {'integrated','transformed','global_origin'}
        and not np.any(p.event_map.duration_slopes[:,j]))
    parameters=tuple(j for j,c in enumerate(p.coordinates) if c.role=='retained')
    if any(np.any(p.event_map.duration_slopes[:,j]) for j in parameters):return integral,()
    removed=tuple(sorted(external+parameters))
    internal=tuple(j for j in range(len(p.coordinates)) if j not in removed)
    if not removed:return integral,()
    if internal and np.linalg.matrix_rank(p.event_map.duration_slopes[:,internal])<len(internal):return integral,()
    coupled=tuple(f for f in integral.factors if set(factor_dependencies(f)).intersection(removed))
    independent=tuple(f for f in integral.factors if not set(factor_dependencies(f)).intersection(removed))
    constraints=tuple((a,lo,hi) for a,lo,hi in integral.constraints if any(a.slopes[0][j] for j in removed))
    original_bounds=[c.bounds for c in p.coordinates];restored=set()
    for step in integral.preparation_history:
        if (step.kind not in {'domain_localization','damped_half_line_localization'} or step.exact
                or step.input_problem.event_map!=p.event_map or len(step.input_problem.coordinates)!=len(p.coordinates)):
            continue
        for j,c in enumerate(step.input_problem.coordinates):
            if j not in restored and c.bounds:
                original_bounds[j]=c.bounds;restored.add(j)
    scalar_problem=replace(p,coordinates=tuple(replace(c,bounds=original_bounds[j]) if j in external else c
        for j,c in enumerate(p.coordinates)))
    scalar=replace(integral,problem=scalar_problem,factors=coupled,coefficient=1.,constraints=constraints)
    weight=OpticalWeight(scalar,external,tolerance)
    if any(p.coordinates[j].bounds and not np.isfinite(p.coordinates[j].bounds).all() for j in internal):
        # Analyze the full optical/causal geometry before hiding it inside W.
        # Only the outer numerical domain changes: W retains the original
        # external measures, including their infinite Gaussian tails.
        from .reduction import localize_gaussian_domain
        from .model import ExponentialFactor
        surrogate=integral
        rates=np.asarray(interval_decay,float)
        if rates.size and np.any(rates):
            argument=AffineTemporalMap((float(rates@np.diff(p.event_map.offsets)),),
                (tuple(rates@p.event_map.duration_slopes),))
            surrogate=replace(integral,factors=integral.factors+(ExponentialFactor(argument,1.),))
        localized,_=localize_gaussian_domain(surrogate,tolerance*10)
        integral=replace(localized,factors=integral.factors)
        p=integral.problem
    probe=np.zeros(len(p.coordinates))
    for j in internal:
        c=p.coordinates[j]
        if c.values:probe[j]=c.values[0]
        elif c.bounds and np.isfinite(c.bounds).all():probe[j]=.5*sum(c.bounds)
        elif c.bounds and np.isfinite(c.bounds[0]):probe[j]=c.bounds[0]
    for j in parameters:probe[j]=p.coordinates[j].values[0]
    weight.validate_domain(probe)
    substitution=AffineTemporalMap((0.,)*len(p.coordinates),
        tuple(tuple(float(j==k) for k in internal) for j in range(len(p.coordinates))))
    problem=replace(p,coordinates=tuple(replace(p.coordinates[j],role='integrated',values=(),frequency_range=(),output_label=None)
            if p.coordinates[j].role=='transformed' else p.coordinates[j] for j in internal),
        event_map=substitute_map(p.event_map,substitution),dependencies=(),transform_slopes=())
    remaining=tuple((substitute_map(a,substitution),lo,hi) for a,lo,hi in integral.constraints
        if not any(a.slopes[0][j] for j in removed))
    from .reduction import substitute_factor
    result=replace(integral,problem=problem,scalar_kernel=weight,output_axes=weight.output_axes,
        factors=tuple(substitute_factor(f,substitution) for f in independent),constraints=remaining,
        fourier_offsets=(),frequency_precision=())
    original_outer=replace(problem,coordinates=tuple(replace(c,bounds=original_bounds[j])
        for c,j in zip(problem.coordinates,internal)))
    if original_outer!=problem:
        # Preserve the enclosure in the surviving chart, so generic domain
        # expansion can reconsider it after optical-only columns disappear.
        from .model import TemporalPreparationStep
        result=replace(result,preparation_history=result.preparation_history+(
            TemporalPreparationStep('domain_localization',original_outer,problem,exact=False,
                details=(('source','full scalar geometry before external deferral'),)),))
    from .. import setting
    setting.inspect_print('EXTERNAL TIME REDUCTION\n'
        f'  Weight W: {"analytical" if weight.analytical else "deferred numerical"}\n'
        f'  External scalar measures: {external}\n  Retained physical parameters: {parameters}\n  Internal dependencies: {internal}\n'
        f'  Exact external domains: {[weight.integral.problem.coordinates[j].bounds for j in external]}\n'
        f'  Numerical internal domains: {[p.coordinates[j].bounds for j in internal]}\n'
        f'  Approximate domain reductions: {integral.tail_estimates}')
    return result,removed
