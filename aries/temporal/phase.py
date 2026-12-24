"""Exact affine stationary carriers; no numerical fitting or spectroscopy labels."""
import numpy as np
from dataclasses import dataclass
from functools import cached_property
from scipy.special import log_ndtr


def scalar_factor_values(factors,coordinates):
    """Evaluate typed scalar factors; molecular tensors remain opaque."""
    from .model import GaussianFactor,ExponentialFactor,QuadraticFactor,FourierWindowFactor
    q=np.asarray(coordinates);exponent=np.zeros(len(q),complex);coefficient=1.
    for factor in factors:
        if isinstance(factor,QuadraticFactor):
            precision=np.asarray(factor.precision).reshape(q.shape[1],q.shape[1])
            exponent+=-.5*np.einsum('ni,ij,nj->n',q,precision,q)+q@np.asarray(factor.linear)+factor.constant
            continue
        x=factor.argument.event_times(q).ravel()
        if isinstance(factor,GaussianFactor):
            coefficient*=factor.coefficient
            exponent+=-.5*(x/factor.width)**2-1j*factor.carrier*x
        elif isinstance(factor,ExponentialFactor):exponent-=factor.rate*x
        elif isinstance(factor,FourierWindowFactor):
            from ..postprocessing.lineshape import _fourier_lineshape_log_window
            exponent+=_fourier_lineshape_log_window(x,kind=factor.kind,hwhm=factor.hwhm)
        else:raise ValueError('delta constraints must be eliminated before numerical traversal')
    # Only the combined exponent determines existence and decay. Exponentiating
    # cancelling growing/decaying factors individually can overflow on a valid
    # damped half-line even when their product is representable.
    return coefficient*np.exp(exponent)



@dataclass(frozen=True)
class GaussianFieldFourierContraction:
    """Analytic origin/delay integral of signed finite optical fields.

    Centers are ``offset + slope * delay``. Molecular events are chronological
    cumulative durations plus a common origin. Gaussian carriers use the
    existing pulse-local phase convention. An impulsive width is ``None`` and
    denotes a delta distribution with an area coefficient, never a tiny width.
    The detected-time phase is referenced to the supplied affine field center.
    ``causal`` integrates the external delay on [0,infinity); ``bilateral`` on R.
    These domains are intentionally distinct mathematical operations.
    """
    widths: tuple
    center_offsets: tuple
    center_slopes: tuple
    signed_carriers: tuple
    coefficients: tuple
    delay_sign: int
    reference_offset: float = 0.
    reference_slope: float = 0.
    domain: str = 'causal'
    eliminated_impulses: tuple = ()

    @cached_property
    def localization_precision(self):
        from .optical import gaussian_duration_precision
        return gaussian_duration_precision(self.widths,np.asarray(self.center_slopes)[:,None])

    def __post_init__(self):
        object.__setattr__(self,'widths',tuple(None if value is None else float(value) for value in self.widths))
        for name in ('center_offsets','center_slopes','signed_carriers'):
            object.__setattr__(self,name,tuple(float(value) for value in getattr(self,name)))
        object.__setattr__(self,'coefficients',tuple(complex(value) for value in self.coefficients))
        object.__setattr__(self,'eliminated_impulses',tuple(self.eliminated_impulses))
        if not np.isfinite((self.reference_offset,self.reference_slope)).all():
            raise ValueError('the acquisition phase reference must be finite')
        n = len(self.widths)
        if any(not isinstance(j,int) or not 0<=j<n or self.widths[j] is not None
               for j in self.eliminated_impulses):
            raise ValueError('eliminated delta constraints must identify impulsive vertices')
        if not n or any(len(getattr(self, name)) != n for name in (
                'center_offsets','center_slopes','signed_carriers','coefficients')):
            raise ValueError('Gaussian field contraction needs one binding per interaction')
        if self.delay_sign not in {-1,1} or self.domain not in {'causal','bilateral'}:
            raise ValueError('invalid external Fourier sign or source domain')
        if any(width is not None and (not np.isfinite(width) or width <= 0) for width in self.widths):
            raise ValueError('Gaussian widths must be positive; impulses use exact delta constraints')
        for name in ('center_offsets','center_slopes','signed_carriers','coefficients'):
            if not np.isfinite(getattr(self,name)).all():
                raise ValueError('field contraction coefficients must be finite')
        a = np.column_stack((np.ones(n),-np.asarray(self.center_slopes,float)))
        precision = np.array([0. if width is None else 1./width**2 for width in self.widths])
        impulses = np.array([i for i,width in enumerate(self.widths)
                             if width is None and i not in self.eliminated_impulses],int)
        q = a.T@(precision[:,None]*a)
        if len(impulses) > 2 or (len(impulses)==2 and abs(np.linalg.det(a[impulses])) < 1e-14):
            raise ValueError('dependent delta constraints must be eliminated from molecular intervals before field contraction')
        if not len(impulses) and np.linalg.det(q) <= 0:
            raise ValueError('Gaussian origin/delay quadratic form is not positive definite')
        if len(impulses)==1:
            constraint = a[impulses[0]]
            null = np.array([constraint[1],-constraint[0]])/np.linalg.norm(constraint)
            if null@q@null <= 0:
                raise ValueError('remaining Gaussian source integral has no finite envelope')
        if not len(impulses):
            inverse = np.linalg.inv(q)
            inverse.setflags(write=False)
            object.__setattr__(self,'_inverse',inverse)
        for name,value in (('_a',a),('_precision',precision),('_q',q),('_impulses',impulses)):
            value.setflags(write=False)
            object.__setattr__(self,name,value)

    def weights(self, intervals, excitation, detection):
        """Return [frequency pair, molecular row] complex optical weights.

        Callers block frequency pairs and molecular rows to bound memory. No
        molecular kernel, quadrature generation or tolerance decision occurs here.
        """
        rows = np.asarray(intervals,float)
        w1,w3 = np.broadcast_arrays(np.asarray(excitation,float),np.asarray(detection,float))
        w1,w3 = w1.ravel(),w3.ravel()
        n = len(self.widths)
        if rows.ndim != 2 or rows.shape[1] != n or np.any(rows<0) or not np.isfinite(rows).all():
            raise ValueError('field contraction requires nonnegative chronological molecular durations')
        offsets = np.column_stack((np.zeros(len(rows)),np.cumsum(rows[:,:-1],axis=1)))
        delta = offsets-np.asarray(self.center_offsets)
        carriers = np.asarray(self.signed_carriers)*np.array([width is not None for width in self.widths])
        real_linear = -(delta*self._precision)@self._a
        imaginary_linear = -carriers@self._a+np.column_stack((
            w3,self.delay_sign*w1-self.reference_slope*w3))
        linear = real_linear[None,:,:]+1j*imaginary_linear[:,None,:]
        coefficient = complex(np.prod(self.coefficients))
        if not len(self._impulses):
            inverse = self._inverse
            mean = linear@inverse
            # Complete the real Gaussian square before adding the Fourier
            # phase. Large separated centers otherwise subtract two O(tau**2)
            # exponents and destroy the cheap estimator's error floor.
            real_mean = real_linear@inverse
            residual = delta+real_mean@self._a.T
            attenuation = -.5*np.einsum('fi,ij,fj->f',imaginary_linear,inverse,imaginary_linear)
            exponent = (-.5*(residual**2)@self._precision)[None,:]+attenuation[:,None]+1j*(
                -delta@carriers)[None,:]+1j*imaginary_linear@real_mean.T+1j*w3[:,None]*(
                rows.sum(axis=1)-self.reference_offset)[None,:]
            factor = 2*np.pi/np.sqrt(np.linalg.det(self._q))
            if self.domain == 'causal':
                exponent += log_ndtr(mean[:,:,1]/np.sqrt(inverse[1,1]))
            return coefficient*factor*np.exp(exponent)
        if len(self._impulses)==1:
            index = self._impulses[0]
            constraint = self._a[index]
            norm = np.linalg.norm(constraint)
            origin = -delta[:,index,None]*constraint/(norm*norm)
            null = np.array([constraint[1],-constraint[0]])/norm
            curvature = float(null@self._q@null)
            if curvature <= 0:
                raise ValueError('remaining Gaussian source integral has no finite envelope')
            reduced = linear@null-origin@self._q@null
            real_mean = origin+((real_linear-origin@self._q)@null)[:,None]*null/curvature
            residual = delta+real_mean@self._a.T
            attenuation = -.5*(imaginary_linear@null)**2/curvature
            exponent = (-.5*(residual**2)@self._precision)[None,:]+attenuation[:,None]+1j*(
                -delta@carriers)[None,:]+1j*imaginary_linear@real_mean.T+1j*w3[:,None]*(
                rows.sum(axis=1)-self.reference_offset)[None,:]
            if self.domain == 'causal':
                if abs(null[1]) < 1e-14:
                    raise ValueError('a delta-pinned source at the Fourier boundary needs a contact convention')
                argument = (origin[:,1][None,:]+null[1]*reduced/curvature)/(
                    abs(null[1])/np.sqrt(curvature))
                exponent += log_ndtr(argument)
            return coefficient*np.sqrt(2*np.pi/curvature)/norm*np.exp(exponent)
        constraints = self._a[self._impulses]
        origin = -delta[:,self._impulses]@np.linalg.inv(constraints).T
        residual = delta+origin@self._a.T
        exponent = (-.5*(residual**2)@self._precision)[None,:]+1j*(
            -delta@carriers)[None,:]+1j*imaginary_linear@origin.T+1j*w3[:,None]*(
            rows.sum(axis=1)-self.reference_offset)[None,:]
        value = coefficient*np.exp(exponent)/abs(np.linalg.det(constraints))
        if self.domain == 'causal':
            value[:,origin[:,1]<0] = 0.
        return value

    def affine_phases(self):
        """Exact field carrier and Fourier slopes along molecular durations.

        The complex half-space CDF remains in the residual weight. Its phase
        is not fitted or mistaken for an affine electronic/optical carrier.
        """
        n = len(self.widths)
        event_slopes = np.tril(np.ones((n,n)),-1)
        r = -(event_slopes.T*self._precision)@self._a
        if not len(self._impulses):
            effective = r@self._inverse
        elif len(self._impulses)==1:
            index = self._impulses[0]
            constraint = self._a[index]
            norm = np.linalg.norm(constraint)
            origin_slopes = -np.outer(event_slopes[index],constraint)/(norm*norm)
            null = np.array([constraint[1],-constraint[0]])/norm
            curvature = float(null@self._q@null)
            effective = origin_slopes+np.outer((r-origin_slopes@self._q)@null,null)/curvature
        else:
            effective = -event_slopes[self._impulses].T@np.linalg.inv(self._a[self._impulses]).T
        carriers = np.asarray(self.signed_carriers)*np.array([w is not None for w in self.widths])
        carrier = -event_slopes.T@carriers+effective@(-carriers@self._a)
        excitation = self.delay_sign*effective[:,1]
        detection = np.ones(n)+effective[:,0]-self.reference_slope*effective[:,1]
        return tuple(carrier),tuple(excitation),tuple(detection)

    def integration_breaks(self, bounds, coordinate):
        """Isolate the causal-delay CDF boundary layer in a long duration.

        The Gaussian mean is affine in molecular durations. Enclose its zero
        crossing over every other declared interval, plus ten standard
        deviations, without inspecting an expensive molecular response.
        """
        if self.domain!='causal' or len(self._impulses)>1:
            return ()
        constant = (np.asarray(self.center_offsets)*self._precision)@self._a
        if not len(self._impulses):
            inverse = self._inverse
            center = constant@inverse[:,1]
            variance = inverse[1,1]
        else:
            index = self._impulses[0]
            constraint = self._a[index]
            norm = np.linalg.norm(constraint)
            null = np.array([constraint[1],-constraint[0]])/norm
            curvature = float(null@self._q@null)
            origin = self.center_offsets[index]*constraint/(norm*norm)
            center = (origin+null*((constant-origin@self._q)@null)/curvature)[1]
            variance = null[1]**2/curvature
        slopes = np.asarray(self.affine_phases()[1])/self.delay_sign
        slope = slopes[coordinate]
        if abs(slope)<1e-14 or variance<=0:
            return ()
        lo = hi = center
        for j,span in enumerate(bounds):
            if j==coordinate:
                continue
            values = slopes[j]*np.asarray(span)
            lo += values.min();hi += values.max()
        margin = 10*np.sqrt(variance)
        edges = sorted(((-hi-margin)/slope,(-lo+margin)/slope))
        start,end = bounds[coordinate]
        return tuple(value for value in edges if start<value<end)

    def residual_weights(self, intervals, excitation, detection):
        carrier,source,detected = map(np.asarray,self.affine_phases())
        w1,w3 = np.broadcast_arrays(excitation,detection)
        phase = carrier[None,:]+w1.ravel()[:,None]*source+w3.ravel()[:,None]*detected
        return self.weights(intervals,w1,w3)*np.exp(-1j*phase@np.asarray(intervals).T)

    def as_dict(self):
        values = {name: getattr(self,name) for name in (
            'widths','center_offsets','center_slopes','signed_carriers',
            'coefficients','delay_sign','reference_offset','reference_slope','domain',
            'eliminated_impulses')}
        values['coefficients'] = tuple((complex(value).real,complex(value).imag) for value in self.coefficients)
        return values


def affine_carrier(coefficients, slopes):
    """Collect prebound scalar phase coefficients along affine coordinates."""
    if len(slopes) == 0 or len(coefficients) != len(slopes):
        raise ValueError('carrier extraction needs matching affine phase terms')
    size = len(slopes[0])
    result = np.zeros(size)
    for coefficient, values in zip(coefficients, slopes):
        slope = np.asarray(values, float)
        if slope.shape != (size,):
            raise ValueError('propagation duration slopes have inconsistent dimensions')
        result += float(coefficient) * slope
    return tuple(float(x) for x in result)


def carrier_reconstruction_error(values, residual, coordinates, carrier):
    """Diagnostic absolute reconstruction error for independently supplied data."""
    reconstructed = np.asarray(residual) * np.exp(1j*np.asarray(coordinates) @ np.asarray(carrier))
    return float(np.max(np.abs(np.asarray(values)-reconstructed), initial=0.))


@dataclass(frozen=True)
class AffineImpulseContraction:
    """Exact pulse areas and external Fourier phases on molecular intervals.

    ``centers`` has chronological occurrences (not unique physical pulses).
    The common origin has been eliminated by the delta constraints. Each output
    frequency retains its own declared sign and the moving detection reference.
    """
    centers: object
    reference_offset: float
    reference_slopes: tuple
    source_signs: tuple
    coefficients: tuple
    output_axes: tuple
    domains: tuple
    source_tail: tuple
    molecular_bounds: tuple
    vertices: tuple
    contact_factor: float = 1.
    detection_sign: int = 1

    @property
    def _diagnostics(self):
        return {'method':'exact_affine_delta_elimination','contact_factor':self.contact_factor}

    def as_dict(self):
        return dict(kind='affine_impulse',centers=vars(self.centers),
            reference_offset=self.reference_offset,reference_slopes=self.reference_slopes,
            source_signs=self.source_signs,coefficients=tuple((complex(x).real,complex(x).imag) for x in self.coefficients),
            domains=self.domains,source_tail=self.source_tail,molecular_bounds=self.molecular_bounds,
            vertices=self.vertices,contact_factor=self.contact_factor,detection_sign=self.detection_sign,
            output_axes=self.output_axes)

    @cached_property
    def source_recovery(self):
        """One small stable factorization shared by every row/frequency block."""
        matrix=np.diff(np.asarray(self.centers.slopes),axis=0)
        if np.linalg.matrix_rank(matrix)!=len(self.source_signs):
            raise ValueError('experimental delays are not independent after impulse elimination')
        return np.linalg.pinv(matrix)

    def weights(self,rows,*frequencies):
        rows=np.asarray(rows,float)
        k=len(self.source_signs)
        if k:
            # A field-center basis is independent after fixing the origin.
            # Solve once per frequency block, not once per output bin.
            a=np.diff(np.asarray(self.centers.offsets))
            q=(rows[:,:-1]-a)@self.source_recovery.T
        else:q=np.empty((len(rows),0))
        last=float(self.centers.offsets[-1])-self.reference_offset
        slope=np.asarray(self.centers.slopes[-1])-self.reference_slopes
        detection=rows[:,-1]+last+q@slope
        freq=np.broadcast_arrays(*map(np.asarray,frequencies))
        phase=self.detection_sign*freq[-1].reshape(-1,1)*detection
        frequency_index=0
        for j,sign in enumerate(self.source_signs):
            if sign:
                phase+=sign*freq[frequency_index].reshape(-1,1)*q[:,j]
                frequency_index+=1
        return (self.contact_factor*np.prod(self.coefficients))*np.exp(1j*phase)
def exponential_frequency_shift(frequencies, rate, sign=1):
    """Diagnostic Fourier dual of exp(-rate*t), without changing its measure.

    Execution keeps this exponential as a scalar factor. This helper only
    reports the combined phase frequency, e.g. for frozen-rule provenance.
    """
    if sign not in (-1,1):raise ValueError('Fourier sign must be +/-1')
    return tuple(float(value)-complex(rate).imag/sign for value in frequencies)


def experimental_phase_range(offset, terms, ranges):
    """Exact affine range for independent named experimental frequencies.

    Repeated names denote the same variable: combine their signed coefficients
    before interval arithmetic. Different names remain independent.
    """
    coefficients={}
    for name,value in terms:coefficients[name]=coefficients.get(name,0.)+float(value)
    low=high=float(offset)
    for name,value in coefficients.items():
        a,b=ranges[name]
        if not np.isfinite((a,b,value)).all() or a>b:raise ValueError('invalid experimental frequency range')
        low+=min(value*a,value*b);high+=max(value*a,value*b)
    return low,high
