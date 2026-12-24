"""Stationary Gaussian optical integrals on affine experimental coordinates.

The origin is analytic. The existing two-variable integral remains the fast
path; larger Gaussian integrals use normalized, conditioned quadrature. This
module consumes numerical coefficients only, never pathways or experiments.
"""
from dataclasses import dataclass
from functools import lru_cache,cached_property
from math import prod
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.special import roots_hermitenorm, log_ndtr, ndtri, ndtr, gammaln
from .model import AffineTemporalMap


@lru_cache(maxsize=64)
def _normal_rule(order):
    nodes, weights = roots_hermitenorm(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


class _InapplicableGaussianReduction(ValueError):
    pass


def gaussian_duration_precision(widths,center_slopes,occurrences=(),*,conditional=False):
    """Gaussian curvature in molecular durations after exact external reductions.

    Delta rows eliminate their external affine directions first. Unbounded
    Gaussian marginalization uses the Schur complement; conditional boxes may
    conservatively retain the narrower pre-marginalization width.
    """
    n=len(widths);occurrence=np.asarray(occurrences or tuple(range(n)),int)
    U=(np.arange(int(occurrence.max())+1)[None,:]<occurrence[:,None]).astype(float)
    A=np.column_stack((np.ones(n),-np.asarray(center_slopes,float).reshape(n,-1)))
    delta=np.array([j for j,w in enumerate(widths) if w is None],int)
    precision=np.array([0. if w is None else 1/w**2 for w in widths])
    if len(delta):
        constraints=A[delta];_,_,V=np.linalg.svd(constraints,full_matrices=True)
        rank=np.linalg.matrix_rank(constraints)
        U=U-A@np.linalg.pinv(constraints)@U[delta]
        A=A@V[rank:].T
    result=U.T@(precision[:,None]*U)
    external=A.T@(precision[:,None]*A)
    if not conditional and external.size and np.linalg.matrix_rank(external)==len(external):
        cross=A.T@(precision[:,None]*U)
        result-=cross.T@np.linalg.solve(external,cross)
    result=(result+result.T)/2;result.setflags(write=False)
    return result


@dataclass(frozen=True)
class AffineGaussianOpticalContraction:
    widths: tuple
    centers: AffineTemporalMap
    signed_carriers: tuple
    coefficients: tuple
    source_signs: tuple = ()
    domains: tuple = ()  # (None, None) denotes a full line; None is infinite.
    reference_offset: float = 0.
    reference_slopes: tuple = ()
    output_axes: tuple = ()  # numerical (label, frequency values) pairs
    tolerance: float = 1e-9
    node_budget: int = 2_000_000
    detection_sign: int = 1
    fourier_map: tuple = ()  # optional output-frequency coefficients on (s,q)
    detection_coefficients: tuple = ()  # coefficients on total duration minus reference
    occurrence_intervals: tuple = ()  # field factors may share a molecular event

    def __post_init__(self):
        if any(w is None for w in self.widths):
            self._initialize_delta()
            return
        n = len(self.widths)
        occurrence = np.asarray(self.occurrence_intervals or tuple(range(n)),int)
        if occurrence.shape != (n,) or np.any(occurrence < 0):
            raise ValueError('every optical factor needs its molecular event index')
        object.__setattr__(self,'_occurrence',occurrence)
        object.__setattr__(self,'_n_intervals',int(occurrence.max())+1)
        C = np.asarray(self.centers.slopes, float)
        k = C.shape[1]
        if len(C) != n or len(self.coefficients) != n or len(self.signed_carriers) != n:
            raise ValueError('one affine center, width, carrier and coefficient per optical occurrence')
        if any(w is None or not np.isfinite(w) or w <= 0 for w in self.widths):
            raise ValueError('affine Gaussian quadrature needs finite positive Gaussian widths; delta constraints must be eliminated exactly')
        if len(self.source_signs) != k or len(self.domains) != k or len(self.reference_slopes) != k:
            raise ValueError('experimental domains, signs and reference slopes must match affine columns')
        if any(s not in (-1, 1) for s in self.source_signs):
            raise ValueError('Fourier signs must be +1 or -1')
        if not 0 < self.tolerance < 1:
            raise ValueError('optical tolerance must lie between zero and one')
        for lo, hi in self.domains:
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError('experimental integration bounds must be increasing')
        B = np.column_stack((np.ones(n), -C))
        precision = 1 / np.asarray(self.widths, float)**2
        A = B.T @ (precision[:, None]*B)
        singular = np.linalg.matrix_rank(B/np.asarray(self.widths)[:,None]) < k+1
        if singular and any(lo is None or hi is None for lo,hi in self.domains):
            raise _InapplicableGaussianReduction('rank-deficient unbounded optical geometry requires the general affine scalar route')
        factor = None if singular else cho_factor(A, lower=True)
        covariance = None if singular else cho_solve(factor, np.eye(k+1))
        L = cholesky(covariance[1:, 1:], lower=True) if k and not singular else np.empty((0, 0))
        object.__setattr__(self, '_bounded_singular', singular)
        if self.detection_sign not in (-1, 1):
            raise ValueError('detection Fourier sign must be +1 or -1')
        phases = np.zeros((k+1, k+1))
        phases[:k, 1:] = np.diag(self.source_signs)
        phases[-1] = self.detection_sign*np.r_[1., -np.asarray(self.reference_slopes)]
        detection = np.r_[np.zeros(k), self.detection_sign]
        if self.fourier_map:
            phases = np.asarray(self.fourier_map, float)
            detection = np.asarray(self.detection_coefficients, float)
            if phases.ndim != 2 or phases.shape[1] != k+1 or detection.shape != (len(phases),):
                raise ValueError('each output frequency needs affine phase coefficients and a duration coefficient')
        object.__setattr__(self, '_detection', detection)
        for name, value in (('_B', B), ('_precision', precision), ('_A', A),
                            ('_L', L), ('_phases', phases)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, '_factor', factor)
        object.__setattr__(self, '_normalization', np.exp(
            .5*np.log(2*np.pi/A[0,0]) if singular else
            .5*(k+1)*np.log(2*np.pi)-np.log(np.diag(factor[0])).sum()))
        object.__setattr__(self, '_diagnostics', {})
        if k == 1 and not singular and not self.occurrence_intervals and not self.fourier_map and self.detection_sign == 1 and self.domains[0] in ((0.,None),(None,None)):
            from .phase import GaussianFieldFourierContraction
            object.__setattr__(self, '_optimized', GaussianFieldFourierContraction(
                self.widths,self.centers.offsets,tuple(row[0] for row in self.centers.slopes),
                self.signed_carriers,self.coefficients,self.source_signs[0],
                self.reference_offset,self.reference_slopes[0],
                domain='causal' if self.domains[0][0] == 0 else 'bilateral'))

    @property
    def center_offsets(self):
        # One representative center per molecular vertex for cheap conditional probes.
        return tuple(self.centers.offsets[int(np.flatnonzero(self._occurrence==j)[0])]
                     for j in range(self._n_intervals))

    @property
    def integration_dimension(self):
        return 1 + len(self.domains)

    @cached_property
    def localization_precision(self):
        conditional=not hasattr(self,'_optimized') and any(
            lo is not None or hi is not None for lo,hi in self.domains)
        return gaussian_duration_precision(self.widths,self.centers.slopes,
            self.occurrence_intervals,conditional=conditional)

    def affine_phases(self):
        if hasattr(self,'_delta_system'):
            return self._delta_system_phases()
        if hasattr(self,'_delta'):
            return self._delta_affine_phases()
        if hasattr(self, '_optimized'):
            return self._optimized.affine_phases()
        n = self._n_intervals
        U = (np.arange(n)[None,:] < self._occurrence[:,None]).astype(float)
        if self._bounded_singular:
            mean = np.zeros((len(self.domains)+1,n))
            mean[0] = -self._precision @ U / self._A[0,0]
        else:
            mean = -cho_solve(self._factor, self._B.T @ (self._precision[:, None]*U))
        carriers = np.asarray(self.signed_carriers)
        carrier = -U.T @ carriers + mean.T @ (-carriers @ self._B)
        phases = self._phases @ mean
        phases += self._detection[:, None]
        return (tuple(carrier), *map(tuple, phases))

    def integration_breaks(self, bounds, coordinate):
        return self._optimized.integration_breaks(bounds,coordinate) if hasattr(self,'_optimized') else ()

    def weights(self, rows, *frequencies):
        if hasattr(self,'_delta_system'):
            return self._delta_system_weights(rows,*frequencies)
        if hasattr(self,'_delta'):
            return self._delta_weights(rows,*frequencies)
        if hasattr(self, '_optimized'):
            self._diagnostics.update(method='validated analytic origin/delay',nodes=0)
            return self._optimized.weights(rows,*frequencies)
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] != self._n_intervals or np.any(rows < 0):
            raise ValueError('optical weights require nonnegative molecular duration rows')
        if len(frequencies) != len(self._phases):
            raise ValueError('each Fourier operation needs its own physical frequency array')
        freq = np.column_stack([f.ravel() for f in np.broadcast_arrays(*frequencies)])
        if self._bounded_singular:
            return self._bounded_weights(rows, freq)
        delta = np.c_[np.zeros(len(rows)), np.cumsum(rows[:, :-1], axis=1)][:,self._occurrence] - self.centers.offsets
        real = -(delta*self._precision) @ self._B
        mean = cho_solve(self._factor, real.T).T
        residual = delta + mean @ self._B.T
        carriers = np.asarray(self.signed_carriers)
        h = -carriers @ self._B + freq @ self._phases
        exponent = (-.5*(residual**2) @ self._precision)[None, :] - h[:, :1]**2/(2*self._A[0, 0])
        phase = h @ mean.T - (delta @ carriers)[None, :] + (freq @ self._detection)[:, None]*(rows.sum(axis=1)-self.reference_offset)
        a = (h[:, 1:] - h[:, :1]*self._A[0, 1:]/self._A[0, 0]) @ self._L
        # The final propagation duration never enters the field centers.
        # Its many quadrature nodes share exactly the same optical Gaussian
        # context; evaluate that context once, preserving its detection phase.
        contexts, inverse = np.unique(mean[:, 1:], axis=0, return_inverse=True)
        characteristic = self._integrate(contexts, a)[:, inverse]
        self._diagnostics.update(input_rows=len(rows), unique_context_rows=len(contexts))
        return complex(np.prod(self.coefficients))*self._normalization*np.exp(exponent+1j*phase)*characteristic

    def _bounded_weights(self, rows, freq):
        """Finite boxes localize even a singular envelope; integrate on q itself."""
        from .geometry import _legendre_rule
        k = len(self.domains)
        offsets = np.c_[np.zeros(len(rows)),np.cumsum(rows[:,:-1],axis=1)][:,self._occurrence]-self.centers.offsets
        h0 = -sum(self.signed_carriers)+freq@self._phases[:,0]
        previous, passed, order = None, 0, 8
        while True:
            if order**k > self.node_budget:
                raise RuntimeError('finite optical quadrature exhausted its node budget before convergence')
            x,w = _legendre_rule(order)
            answer = np.zeros((len(freq),len(rows)),complex)
            for start in range(0,order**k,512):
                ids = np.unravel_index(np.arange(start,min(start+512,order**k)),(order,)*k)
                q = np.column_stack([.5*(lo+hi)+.5*(hi-lo)*x[i] for (lo,hi),i in zip(self.domains,ids)])
                weight = np.prod(np.column_stack([.5*(hi-lo)*w[i] for (lo,hi),i in zip(self.domains,ids)]),axis=1)
                delta = offsets[:,None,:]-q@np.asarray(self.centers.slopes).T
                origin = -delta@self._precision/self._A[0,0]
                envelope = -.5*(delta+origin[:,:,None])**2@self._precision
                carrier = -delta@np.asarray(self.signed_carriers)
                for first in range(0,len(freq),16):
                    f = freq[first:first+16]; h = h0[first:first+16]
                    phase = h[:,None,None]*origin[None,:,:]+carrier[None,:,:]
                    phase += (f@self._phases[:,1:]@q.T)[:,None,:]
                    phase += (f@self._detection)[:,None,None]*(rows.sum(axis=1)-self.reference_offset)[None,:,None]
                    values = np.exp(envelope[None,:,:]-h[:,None,None]**2/(2*self._A[0,0])+1j*phase)
                    answer[first:first+len(f)] += values@weight
            answer *= complex(np.prod(self.coefficients))*self._normalization
            error = np.inf if previous is None else float(np.max(abs(answer-previous)))
            passed = passed+1 if error <= self.tolerance/4 else 0
            if passed >= 2:
                self._diagnostics.update(method='origin analytic / finite singular GL',order=order,
                    nodes=order**k,quadrature_defect=error,tolerance=self.tolerance)
                return answer
            previous,order = answer,int(np.ceil(order*1.5))

    def _integrate(self, mean, phase):
        k = len(self.domains)
        if not k:
            self._diagnostics.update(method='analytic common origin',nodes=0)
            return np.ones((len(phase), len(mean)), complex)
        excluded_mass = np.zeros(len(mean))
        sigma = np.sqrt(np.sum(self._L**2, axis=1))
        for j, (lo,hi) in enumerate(self.domains):
            if lo is not None:
                excluded_mass += ndtr((lo-mean[:,j])/sigma[j])
            if hi is not None:
                excluded_mass += ndtr((mean[:,j]-hi)/sigma[j])
        omitted = float(np.max(excluded_mass,initial=0.))
        if omitted <= self.tolerance/16:
            # Whitened full-line coordinates are independent. Their numerical
            # Gaussian quadratures factor exactly; no tensor product is needed.
            result = np.ones(len(phase), complex)
            orders = []
            for j in range(k):
                order = 4
                z = .5*np.max(abs(phase[:, j]))**2
                while z and np.log(2.)+order*np.log(z)-gammaln(order+1) > np.log(self.tolerance/(4*k)):
                    order += 4
                x, w = _normal_rule(order)
                value = np.exp(1j*phase[:, j, None]*x) @ (w/np.sqrt(2*np.pi))
                x2, w2 = _normal_rule(order+4)
                check = np.exp(1j*phase[:, j, None]*x2) @ (w2/np.sqrt(2*np.pi))
                if np.max(abs(value-check)) > self.tolerance/(2*k):
                    raise ArithmeticError('Gaussian optical quadrature failed its independently refined check')
                result *= check
                orders.append(order+4)
            self._diagnostics.update(method='origin analytic / Gaussian quadrature', orders=orders,
                nodes=sum(orders), normalized_error_bound=self.tolerance, omitted_domain_mass_bound=omitted)
            return np.broadcast_to(result[:, None], (len(phase), len(mean)))
        # Conditional coordinates preserve the actual rectangular q domain:
        # q_i = mean_i + sum_{j<=i} L_ij*y_j. Clip only standardized tails,
        # whose union probability is bounded independently of means/phases.
        radius = float(-ndtri(self.tolerance/(16*max(1,k))))
        order = max(8, int(np.ceil(np.max(abs(phase), initial=0.)*radius)))
        previous = None
        passed = 0
        while True:
            if order**max(0,k-1) > self.node_budget:
                raise RuntimeError('conditioned optical quadrature exhausted its numerical node budget before convergence; tolerance was not relaxed')
            result = self._conditioned(mean, phase, order, radius)
            error = np.inf if previous is None else float(np.max(abs(result-previous), initial=0.))
            passed = passed+1 if error <= self.tolerance/4 else 0
            if passed >= 2:
                self._diagnostics.update(method='origin analytic / conditioned GL', order=order,
                    nodes=order**max(0,k-1), standardized_tail_radius=radius,
                    tail_probability_bound=self.tolerance/8, normalized_quadrature_defect=error,
                    tolerance=self.tolerance)
                return result
            previous = result
            order = int(np.ceil(order*1.5))

    def _conditioned(self, mean, phase, order, radius):
        from .geometry import _legendre_rule
        k = len(self.domains)
        p = k-1  # last conditional Gaussian integral is analytic, including its phase
        x, w = _legendre_rule(order)
        result = np.zeros((len(phase), len(mean)), complex)
        shape = (order,)*p
        for start in range(0, prod(shape), 512):
            indices = np.unravel_index(np.arange(start, min(start+512, prod(shape))), shape) if p else ()
            count = len(indices[0]) if p else 1
            y = np.zeros((len(mean), count, p))
            weights = np.ones((len(mean), count))
            for j in range(p):
                center = mean[:, None, j] + y[:, :, :j] @ self._L[j, :j]
                lo, hi = self.domains[j]
                low = np.maximum(-radius, -np.inf if lo is None else (lo-center)/self._L[j,j])
                high = np.minimum(radius, np.inf if hi is None else (hi-center)/self._L[j,j])
                high = np.maximum(high, low)
                scale = (high-low)/2
                y[:, :, j] = (high+low)/2 + scale*x[indices[j]]
                weights *= scale*w[indices[j]]*np.exp(-y[:, :, j]**2/2)/np.sqrt(2*np.pi)
            center = mean[:, None, -1] + y @ self._L[-1, :p]
            lo, hi = self.domains[-1]
            low = np.full_like(center, -np.inf) if lo is None else (lo-center)/self._L[-1,-1]
            high = np.full_like(center, np.inf) if hi is None else (hi-center)/self._L[-1,-1]
            for first in range(0, len(phase), 16):
                a = phase[first:first+16]
                # Only this leg's frequency enters the expensive complex CDF.
                # Reuse exact duplicates inside the bounded frequency tile.
                last, inverse = (a[:, -1],None) if len(a)==1 else np.unique(a[:, -1], return_inverse=True)
                zlo = low[None, :, :] - 1j*last[:, None, None]
                zhi = high[None, :, :] - 1j*last[:, None, None]
                right = low[None, :, :] > 0
                z1 = np.where(right, -zlo, zhi)
                z2 = np.where(right, -zhi, zlo)
                attenuation = -.5*last[:, None, None]**2
                mass = np.exp(log_ndtr(z1)+attenuation)-np.exp(log_ndtr(z2)+attenuation)
                oscillation = np.exp(1j*np.einsum('fk,rnk->frn', a[:, :p], y))
                if inverse is not None:mass=mass[inverse]
                result[first:first+len(a)] += np.sum(mass*oscillation*weights[None, :, :], axis=2)
        return result

    def residual_weights(self, rows, *frequencies):
        carrier, *slopes = map(np.asarray, self.affine_phases())
        freq = np.column_stack([f.ravel() for f in np.broadcast_arrays(*frequencies)])
        phase = carrier[None, :] + freq @ np.asarray(slopes)
        return self.weights(rows, *frequencies)*np.exp(-1j*phase @ np.asarray(rows).T)

    def as_dict(self):
        return dict(method='affine Gaussian optical integration/v1', widths=self.widths,
            centers=dict(offsets=self.centers.offsets, slopes=self.centers.slopes),
            signed_carriers=self.signed_carriers,
            coefficients=tuple((complex(v).real,complex(v).imag) for v in self.coefficients),
            source_signs=self.source_signs, domains=self.domains,
            reference_offset=self.reference_offset, reference_slopes=self.reference_slopes,
            output_axes=self.output_axes, tolerance=self.tolerance, node_budget=self.node_budget,
            detection_sign=self.detection_sign, fourier_map=self.fourier_map,
            detection_coefficients=self.detection_coefficients,
            occurrence_intervals=self.occurrence_intervals)


    def _initialize_delta(self):
        """Eliminate one unit-origin affine delta before Gaussian weighting.

        This exact substitution preserves every declared delay half-line/box.
        It requires no molecular response calls at optical quadrature nodes.
        """
        delta=[j for j,w in enumerate(self.widths) if w is None]
        if len(delta)!=1:
            self._initialize_delta_system(delta)
            return
        n=len(self.widths);k=len(self.domains);i=delta[0]
        occurrence=np.asarray(self.occurrence_intervals or tuple(range(n)),int)
        C=np.asarray(self.centers.slopes).reshape(n,k)
        H=C[i]-C
        precision=np.array([0. if w is None else 1/w**2 for w in self.widths])
        Q=H.T@(precision[:,None]*H)
        if k and np.linalg.matrix_rank(Q)<k:
            raise _InapplicableGaussianReduction('retain nonlocalized scalar Gaussian directions in the affine integral')
        factor=cho_factor(Q,lower=True) if k else None
        covariance=cho_solve(factor,np.eye(k)) if k else np.empty((0,0))
        phases=np.asarray(self.fourier_map) if self.fourier_map else np.vstack((np.c_[np.zeros(k),np.diag(self.source_signs)],self.detection_sign*np.r_[1.,-np.asarray(self.reference_slopes)]))
        detection=np.asarray(self.detection_coefficients or tuple([0.]*(len(phases)-1)+[self.detection_sign]))
        U=(np.arange(int(occurrence.max())+1)[None,:]<occurrence[:,None]).astype(float)
        for name,value in dict(_delta=i,_occurrence=occurrence,_n_intervals=U.shape[1],_C=C,_H=H,
            _precision=precision,_factor=factor,_L=cholesky(covariance,lower=True) if k else covariance,
            _phases=phases,_detection=detection,_U=U,
            _normalization=np.exp(.5*k*np.log(2*np.pi)-np.log(np.diag(factor[0])).sum()) if k else 1.,
            _diagnostics={'method':'exact affine delta and conditional Gaussian'},_bounded_singular=False).items():
            object.__setattr__(self,name,value)

    def _delta_affine_phases(self):
        i=self._delta;U=self._U-self._U[i]
        mean=-cho_solve(self._factor,self._H.T@(self._precision[:,None]*U)) if self.domains else np.empty((0,U.shape[1]))
        carriers=np.asarray(self.signed_carriers);carrier=-U.T@carriers
        carrier+=mean.T@(-carriers@self._H)
        effective=self._phases[:,1:]+self._phases[:,:1]*self._C[i]
        phases=effective@mean+self._detection[:,None]-self._phases[:,:1]*self._U[i]
        return (tuple(carrier),*map(tuple,phases))

    def _delta_weights(self, rows, *frequencies):
        rows=np.asarray(rows,float);i=self._delta
        freq=np.column_stack([f.ravel() for f in np.broadcast_arrays(*frequencies)])
        delta=rows@self._U.T-np.asarray(self.centers.offsets)
        d=delta-delta[:,i,None]
        mean=(-cho_solve(self._factor,((d*self._precision)@self._H).T).T
              if self.domains else np.empty((len(rows),0)))
        residual=d+mean@self._H.T
        carriers=np.asarray(self.signed_carriers)
        h=-carriers@self._H+freq@(self._phases[:,1:]+self._phases[:,:1]*self._C[i])
        exponent=-.5*(residual**2)@self._precision
        phase=-(d@carriers)[None,:]+h@mean.T-(freq@self._phases[:,0])[:,None]*delta[:,i]
        phase+=(freq@self._detection)[:,None]*(rows.sum(axis=1)-self.reference_offset)
        if self.domains:
            characteristic=self._integrate(mean,h@self._L)
        else:characteristic=np.ones((len(freq),len(rows)),complex)
        return complex(np.prod(self.coefficients))*self._normalization*np.exp(exponent[None,:]+1j*phase)*characteristic


    def _initialize_delta_system(self, delta):
        from scipy.linalg import qr
        n=len(self.widths);k=len(self.domains);C=np.asarray(self.centers.slopes).reshape(n,k)
        B=np.c_[np.ones(n),-C];rank=np.linalg.matrix_rank(B[delta])
        if rank!=len(delta) or k+1-rank>1:
            raise _InapplicableGaussianReduction('retain coupled affine deltas in the temporal integral')
        _,_,permutation=qr(B[delta],pivoting=True,mode='economic')
        pivots=tuple(permutation[:rank]);free=tuple(j for j in range(k+1) if j not in pivots)
        P=B[np.ix_(delta,pivots)];J=1/abs(np.linalg.det(P))
        Z=np.zeros((k+1,len(delta)));Z[list(pivots)]=-np.linalg.solve(P,np.eye(rank))
        T=np.eye(k+1)[:,free];T[list(pivots)]=-np.linalg.solve(P,B[np.ix_(delta,free)])
        occurrence=np.asarray(self.occurrence_intervals or tuple(range(n)),int)
        U=(np.arange(int(occurrence.max())+1)[None,:]<occurrence[:,None]).astype(float)
        V=Z@U[delta];v=-Z@np.asarray(self.centers.offsets)[delta]
        D=U+B@V;offset=-np.asarray(self.centers.offsets)+B@v
        H=B@T;p=np.array([0. if w is None else 1/w**2 for w in self.widths])
        Q=H.T@(p[:,None]*H)
        if len(free) and Q[0,0]<=0:raise _InapplicableGaussianReduction('unlocalized residual affine optical coordinate')
        phases=(np.asarray(self.fourier_map) if self.fourier_map else
            np.vstack((np.c_[np.zeros(k),np.diag(self.source_signs)],self.detection_sign*np.r_[1.,-np.asarray(self.reference_slopes)])))
        detection=np.asarray(self.detection_coefficients or tuple([0.]*(len(phases)-1)+[self.detection_sign]))
        for name,value in dict(_delta_system=(D,offset,H,Q,V,v,T,J),_phases=phases,_detection=detection,
            _precision=p,_n_intervals=U.shape[1],_occurrence=occurrence,
            _diagnostics={'method':'affine delta elimination and finite Gaussian CDF'}).items():
            object.__setattr__(self,name,value)

    def _delta_system_phases(self):
        D,offset,H,Q,V,v,T,J=self._delta_system
        carriers=np.asarray(self.signed_carriers)
        mean=-H.T@(self._precision[:,None]*D)/Q[0,0] if len(Q) else np.empty((0,D.shape[1]))
        carrier=-D.T@carriers+mean.T@(-carriers@H)
        phases=self._phases@(V+T@mean)+self._detection[:,None]
        return (tuple(carrier),*map(tuple,phases))

    def _delta_system_weights(self, rows, *frequencies):
        D,offset,H,Q,V,v,T,J=self._delta_system;rows=np.asarray(rows,float)
        freq=np.column_stack([f.ravel() for f in np.broadcast_arrays(*frequencies)])
        x=rows@V.T+v;d=rows@D.T+offset
        carrier=np.asarray(self.signed_carriers);coefficient=complex(np.prod(self.coefficients))*J
        phase=freq@self._phases@x.T+(freq@self._detection)[:,None]*(rows.sum(axis=1)-self.reference_offset)
        c=-.5*(d*d)@self._precision-1j*(d@carrier)
        valid=np.ones(len(rows),bool);lower=np.full(len(rows),-np.inf);upper=-lower
        for j,(lo,hi) in enumerate(self.domains,1):
            slope=T[j,0] if len(Q) else 0.
            lo=-np.inf if lo is None else lo;hi=np.inf if hi is None else hi
            if slope==0:valid&=(x[:,j]>=lo)&(x[:,j]<=hi)
            elif slope>0:lower=np.maximum(lower,(lo-x[:,j])/slope);upper=np.minimum(upper,(hi-x[:,j])/slope)
            else:lower=np.maximum(lower,(hi-x[:,j])/slope);upper=np.minimum(upper,(lo-x[:,j])/slope)
        if not len(Q):return coefficient*np.exp(c[None,:]+1j*phase)*valid
        precision=Q[0,0]
        linear=-(d*self._precision)@H[:,0]+1j*(-carrier@H[:,0]+(freq@self._phases@T)[:,0,None])
        mean=linear/precision
        logpref=c[None,:]+1j*phase+.5*linear*linear/precision+.5*np.log(2*np.pi/precision)
        answer=np.zeros_like(logpref)
        valid &= upper>lower
        full=valid&np.isneginf(lower)&np.isposinf(upper)
        answer[:,full]=np.exp(logpref[:,full])
        left=valid&np.isneginf(lower)&np.isfinite(upper)
        hi=(upper[left][None,:]-mean[:,left])*np.sqrt(precision)
        answer[:,left]=np.exp(logpref[:,left]+log_ndtr(hi))
        right_tail=valid&np.isfinite(lower)&np.isposinf(upper)
        lo=(lower[right_tail][None,:]-mean[:,right_tail])*np.sqrt(precision)
        answer[:,right_tail]=np.exp(logpref[:,right_tail]+log_ndtr(-lo))
        finite=valid&np.isfinite(lower)&np.isfinite(upper)
        lo=(lower[finite][None,:]-mean[:,finite])*np.sqrt(precision)
        hi=(upper[finite][None,:]-mean[:,finite])*np.sqrt(precision)
        right=np.real(lo+hi)>0
        large=np.where(right,log_ndtr(-lo),log_ndtr(hi))
        small=np.where(right,log_ndtr(-hi),log_ndtr(lo))
        answer[:,finite]=np.exp(logpref[:,finite]+large)*(-np.expm1(small-large))
        return coefficient*answer


def contract_affine_factors(integral, supports, decay, observation_tail, *, tolerance):
    """Reduce scalar Gaussian/delta factors on a chronological interval basis.

    The operands are numerical affine factors. External scalar coordinates
    occur after the duration and common-origin columns. Return duration bounds
    and a scalar kernel; no physical field or pathway object is inspected.
    ``supports`` are numerical envelope estimates used only for initial
    duration windows, never exact zero certificates for Gaussian tails.
    """
    from .. import setting
    setting.inspect_print('EXTERNAL TIME REDUCTION\n'
        f'  Optical affine coordinates: {[(c.label,c.role,c.bounds) for c in integral.problem.coordinates]}\n'
        f'  Molecular intervals: {integral.problem.event_map.duration_slopes}\n'
        '  Constructing lazy Gaussian/delta weight; no molecular grid selected')
    if integral.constraints:
        setting.inspect_print('  Gaussian specialization declined: retain additional affine constraints in the scalar weight')
        return None
    from .model import GaussianFactor, DeltaFactor
    from .phase import GaussianFieldFourierContraction, AffineImpulseContraction
    from .affine import decay_localized_vertices
    from scipy.optimize import linprog
    problem=integral.problem
    n=len(problem.event_map.offsets)-1
    coordinates=problem.coordinates
    origin=n; external=coordinates[n+1:];k=len(external)
    if any(c.role=='retained' for c in external):
        return None  # parameter dependence is retained by the general plan
    widths=[];centers=[];carriers=[];coefficients=[];occurrences=[]
    for factor in integral.factors:
        if not isinstance(factor,(GaussianFactor,DeltaFactor)):return None
        a=np.asarray(factor.argument.slopes)[0]
        if a[origin]!=1:return None
        matches=[j for j in range(n) if np.array_equal(a[:n],np.asarray(problem.event_map.slopes)[j,:n])]
        if len(matches)!=1:return None
        occurrences.append(matches[0])
        widths.append(factor.width if isinstance(factor,GaussianFactor) else None)
        centers.append(np.r_[-factor.argument.offsets[0],-a[n+1:]])
        carriers.append(factor.carrier if isinstance(factor,GaussianFactor) else 0.)
        coefficients.append(factor.coefficient)
    centers=np.asarray(centers);occurrences=np.asarray(occurrences)
    transformed=[c for c in coordinates if c.role=='transformed']
    phases=np.asarray(problem.transform_slopes)*np.array([c.transform_sign for c in transformed])[:,None]
    operations=[]
    # Frequency rows are metadata-linked to their output coordinates, not
    # inferred from a name such as excitation or detection.
    labels=[c.output_label or c.label for c in transformed]
    output=integral.output_axes
    phase_order=[labels.index(label) for label,_ in output]
    phases=phases[phase_order]
    phase_offsets=(np.asarray(integral.fourier_offsets or (0.,)*len(phases))*np.array([c.transform_sign for c in transformed]))[phase_order]
    source_domains=tuple(c.bounds for c in external)
    domains=tuple((None if np.isneginf(lo) else lo,None if np.isposinf(hi) else hi) for lo,hi in source_domains)
    one_per_vertex=(len(widths)==n and np.array_equal(occurrences,np.arange(n)))
    delta=[j for j,w in enumerate(widths) if w is None]
    source_rows=[j for j in range(len(phases)) if phases[j,origin]==0]
    detector_rows=[j for j in range(len(phases)) if phases[j,origin]!=0]
    # Exact deltas pin all interaction events. The existing affine rule
    # compiler handles the induced domain without inventing molecular axes.
    if len(delta)==len(widths) and one_per_vertex and len(detector_rows)==1:
        detection=detector_rows[0];sd=phases[detection,origin]
        if sd not in (-1,1):return None
        reference=-phases[detection,n+1:]/sd;reference_offset=-phase_offsets[detection]/sd
        signs=tuple(phases[j,n+1+i] for i,j in enumerate(source_rows))
        a=np.diff(centers[:,0]);B=np.diff(centers[:,1:],axis=0)
        if np.any(np.all(B==0,axis=1)&(a<0)):
            return (),None,(('exact_empty_causal_domain',True),)
        vertices,source_tail=decay_localized_vertices(a,B,domains,decay[:-1],tolerance)
        if vertices is None:return (),None,(('exact_empty_causal_domain',True),)
        durations=a+vertices@B.T
        bounds=tuple((max(0.,float(durations[:,j].min())),max(0.,float(durations[:,j].max()))) for j in range(n-1))+((0.,observation_tail),)
        contact=float(np.real(integral.coefficient)) if np.imag(integral.coefficient)==0 else 1.
        if np.imag(integral.coefficient)!=0:coefficients[0]*=integral.coefficient
        rectangular=(k==1 and len(source_rows)==1 and domains==((0.,None),)
            and np.array_equal(reference,centers[-1,1:]) and reference_offset==centers[-1,0]
            and len(set(map(tuple,centers)))==n
            and all((bj[0]==0 and aj>0) or (bj[0]==1 and aj==0) for aj,bj in zip(a,B)))
        if rectangular:
            bounds=tuple((aj,aj) if bj[0]==0 else (0.,float(np.log(1/tolerance)/decay[j]))
                         for j,(aj,bj) in enumerate(zip(a,B)))+((0.,observation_tail),)
            return bounds,None,(('delta_elimination',tuple(delta)),('rectangular_domain',True))
        kernel=AffineImpulseContraction(AffineTemporalMap(tuple(centers[:,0]),tuple(map(tuple,centers[:,1:]))),
            reference_offset,tuple(reference),signs,tuple(coefficients),output,domains,source_tail,bounds,
            tuple(map(tuple,vertices)),contact,int(sd))
        return bounds,kernel,(('delta_elimination',tuple(delta)),('conditional_affine_domain',True))
    if integral.coefficient!=1:coefficients[0]*=integral.coefficient
    # The old analytic origin/delay primitive remains an optimization for its
    # actual operands, including independent mixed Gaussian/delta constraints.
    optimized=(k==1 and len(source_rows)==1 and len(detector_rows)==1 and one_per_vertex
        and domains[0] in ((0.,None),(None,None)) and phases[detector_rows[0],origin]==1)
    eliminated=[]
    if optimized:
        for a,b in zip(delta,delta[1:]):
            if centers[a,1]==centers[b,1]:
                if b!=a+1:optimized=False;break
                eliminated.append(b)
        independent=[j for j in delta if j not in eliminated]
        if len(independent)>2 or (len(independent)==2 and abs(np.linalg.det(np.c_[np.ones(2),-centers[independent,1]]))<1e-14):optimized=False
    if not optimized:
        radius=-float(ndtri(tolerance/(32*len(integral.factors))))
        supports=tuple((min(lo,-radius*f.width),max(hi,radius*f.width)) if isinstance(f,GaussianFactor)
                       else (lo,hi) for (lo,hi),f in zip(supports,integral.factors))
    # Bound durations through the same affine factors that the contraction
    # consumes. Finite Gaussian supports are resolution hints, not hard zeros.
    constraints=[];limits=[]
    for j,((lo,hi),factor) in enumerate(zip(supports,integral.factors)):
        a=np.asarray(factor.argument.slopes)[0]
        constraints.extend((a,-a));limits.extend((hi-factor.argument.offsets[0],-lo+factor.argument.offsets[0]))
    lp=dict(A_ub=np.asarray(constraints),b_ub=np.asarray(limits),
        bounds=[(0.,None)]*n+[(None,None)]+[(None if np.isneginf(c.bounds[0]) else c.bounds[0],
        None if np.isposinf(c.bounds[1]) else c.bounds[1]) for c in external],method='highs')
    # Final duration has no optical factor; exclude it from the LP objective.
    feasible=linprog(np.zeros(len(coordinates)),**lp)
    domain_operations=()
    def localized_bounds():
        nonlocal domain_operations
        # A declined nominal window affects the enclosure, not the exact
        # Gaussian convolution. Keep both mathematical owners independent.
        from .reduction import localize_affine_factors
        localized,domain_operations=localize_affine_factors(integral,decay,tolerance)
        candidate=tuple(c.bounds for c in localized.problem.coordinates[:n-1])
        if any(not span or not np.isfinite(span).all() for span in candidate):return None
        return list(candidate)
    bounds=None
    if not feasible.success:
        if feasible.status!=2:
            raise ValueError('could not resolve affine optical envelopes: '+feasible.message)
        bounds=localized_bounds()
        if bounds is None:return None
    if bounds is None:
        bounds=[]
        for j in range(n-1):
            cost=np.eye(len(coordinates))[j]
            lower=linprog(cost,**lp);upper=linprog(-cost,**lp)
            lo=max(0.,float(lower.fun))
            if upper.status==3:
                if decay[j]<=0:return None
                hi=lo+float(np.log(1/tolerance)/decay[j])
            elif upper.success:hi=float(-upper.fun)
            else:raise ValueError('could not bound an affine molecular duration: '+upper.message)
            if hi-lo<1e-9:
                # A delta pins a duration; a finite-envelope coincidence is not
                # an exact zero of the physical Gaussian integral.
                delta_matrix=np.asarray([f.argument.slopes[0] for f in integral.factors if isinstance(f,DeltaFactor)])
                target=np.eye(len(coordinates))[j]
                pinned=(bool(delta) and np.allclose(delta_matrix.T@np.linalg.lstsq(delta_matrix.T,target,rcond=None)[0],
                                                    target,atol=1e-12,rtol=0))
                if not pinned:
                    bounds=localized_bounds()
                    if bounds is None:return None
                    break
                hi=lo=.5*(lo+hi)
            bounds.append((lo,hi))
    bounds.append((0.,observation_tail))
    if optimized:
        detection=detector_rows[0];source=source_rows[0]
        kernel=GaussianFieldFourierContraction(tuple(widths),tuple(centers[:,0]),tuple(centers[:,1]),
            tuple(carriers),tuple(coefficients),int(phases[source,n+1]),
            reference_offset=-phase_offsets[detection],reference_slope=-phases[detection,n+1],
            domain='causal' if domains[0][0]==0 else 'bilateral',eliminated_impulses=tuple(eliminated))
        return tuple(bounds),kernel,(('analytic_gaussian_reduction',('origin','scalar_delay')),('delta_elimination',tuple(delta)))+domain_operations
    detection=phases[:,n-1]
    # Pulse centers are per optical factor, not per interaction vertex.
    try:
        kernel=AffineGaussianOpticalContraction(tuple(widths),
        AffineTemporalMap(tuple(centers[:,0]),tuple(map(tuple,centers[:,1:]))),tuple(carriers),tuple(coefficients),
        tuple(int(c.transform_sign) if c.role=='transformed' else 1 for c in external),domains,
        0.,(0.,)*k,output,tolerance=tolerance,
        fourier_map=tuple(map(tuple,phases[:,n:])),detection_coefficients=tuple(detection),
        occurrence_intervals=tuple(occurrences) if not one_per_vertex else ())
    except _InapplicableGaussianReduction:
        from dataclasses import replace
        bounded=tuple(replace(c,bounds=bounds[j]) if j<n and bounds[j][1]>bounds[j][0] else
            replace(c,role='fixed',bounds=(),values=(bounds[j][0],)) if j<n else c
            for j,c in enumerate(problem.coordinates))
        return tuple(bounds),replace(integral,problem=replace(problem,coordinates=bounded)),(('retain_affine_factors',True),)+domain_operations
    # An arbitrary reference offset is a constant Fourier phase. The affine
    # kernel's reference_offset supplies the detector offset only.
    detector=detector_rows[0]
    from dataclasses import replace
    kernel=replace(kernel,reference_offset=-phase_offsets[detector]/phases[detector,origin])
    operations=((('delta_elimination',tuple(delta)),) if delta else (('analytic_gaussian_reduction',('common_origin',)),))
    return tuple(bounds),kernel,operations+domain_operations+(('rectangular_domain',True),)


class ExperimentalWeightProvider:
    """Affine experimental phases and localization of an opaque scalar weight.

    No scalar integration or molecular provider is called to select an order.
    Coupled geometry stays in the weight and executor, not a factorized model.
    """
    def __init__(self, optical, frequency_ranges, *, interval_decay=(), base=None):
        self.optical=optical
        self.frequency_ranges=tuple(frequency_ranges)
        self.interval_decay=tuple(float(x) for x in interval_decay)
        self.base=base or {}

    def describe_coordinate(self, problem, coordinate, resolved_rules):
        from .model import CoordinateDifficulty
        from .weight import OpticalWeight
        optical=self.optical
        phases=(optical.affine_phases(experimental_only=True) if isinstance(optical,OpticalWeight)
                else optical.affine_phases())
        carrier,*slopes=phases
        direction=problem.event_map.duration_slopes[:,coordinate]
        d=self.base.get(coordinate,CoordinateDifficulty((0.,0.),0.))
        low,high=d.residual_interval
        # Without explicit output_axes TemporalProblem already owns these phases.
        if getattr(optical,'output_axes',()):
            if len(slopes)!=len(self.frequency_ranges):raise ValueError('one range per experimental frequency required')
            from .phase import experimental_phase_range
            terms=[(name,float(np.asarray(row)@direction)) for (name,_),row in zip(optical.output_axes,slopes)]
            ranges={name:span for (name,_),span in zip(optical.output_axes,self.frequency_ranges)}
            a,b=experimental_phase_range(0.,terms,ranges);low+=a;high+=b
        if hasattr(optical,'localization_precision'):
            Q=np.asarray(optical.localization_precision);v=direction[:len(Q)]
            curvature=float(v@Q@v);scale=1/np.sqrt(curvature) if curvature>0 else None
        else:
            scale=optical.localization_scale(coordinate) if hasattr(optical,'localization_scale') else None
        bounds=tuple(c.bounds or (min(c.values),max(c.values)) for c in problem.coordinates[:len(direction)])
        breaks=optical.integration_breaks(bounds,coordinate)
        return CoordinateDifficulty((low,high),d.carrier+float(np.asarray(carrier)@direction),
            representation='experimental affine phases and coupled optical localization',
            integration_breaks=tuple(sorted(set(d.integration_breaks)|set(breaks))),
            localization_scale=scale,estimator_status='inconclusive')
