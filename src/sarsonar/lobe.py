'''
The directional scattering lobe cos(theta/2)^alpha and its per-triangle exponent alpha.

alpha is the 6th material column, r a i d s alpha: a 6-column .mp sets it per triangle, a 5-column
one gets DEFAULT_ALPHA, and obj_raidsa / ground_raidsa end in it. Each alpha needs its own
f_alpha,poly(u_r . n), the polynomial fit to the hemisphere integral that normalizes the lobe so it
conserves energy. The fit is the lowest order within MAX_REL_ERROR, highest power first as
np.polyval takes it.

alpha_polynomials.json ships the fits the paper uses. Its alpha 5 entry is the published f_5,poly,
fitted to a Riemann sum of the integral; every other alpha is fitted to the exact lobe_integral.
An alpha the file lacks is fitted the first time a render uses it, in about a second, and kept for
the rest of the session.
'''
import json
import logging
import os
import warnings

import numpy as np
import torch

log = logging.getLogger(__name__)

DEFAULT_ALPHA = 5.0
POLYNOMIALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'alpha_polynomials.json')
MAX_REL_ERROR = 0.01  # of the float32 polynomial against lobe_integral, anywhere in 0 <= u_r . n <= 1
MAX_ORDER = 20

_trapezoid = getattr(np, 'trapezoid', None) or np.trapz  # renamed in numpy 2.0


def alpha_key(alpha):
    '''The alpha_polynomials.json key of alpha; float32 alphas from a .mp map back to the decimal written there.'''
    return '%.6g' % float(alpha)


def with_alpha(raids):
    '''(...,5) r a i d s -> (...,6) r a i d s alpha with DEFAULT_ALPHA appended; (...,6) passes through.'''
    if raids.shape[-1] == 5:
        raids = torch.cat((raids, torch.full_like(raids[..., :1], DEFAULT_ALPHA)), dim=-1)
    if raids.shape[-1] != 6:
        raise ValueError('materials are r a i d s [alpha], got %d columns' % raids.shape[-1])
    return raids


def lobe_integral(alpha, x, n_gamma=20001):
    '''
    Hemisphere integral of cos(theta/2)^alpha d Omega at each x = u_r . n.

    Integrates over the angle gamma from the reflected ray u_r rather than over the hemisphere: the
    ring of directions at gamma lies above the surface where cos(phi) >= -cot(gamma) tan(e_r), so
    the hemisphere cut is analytic and the integral is 1-D. Exact at e_r = 0 and 90 deg, where it
    has closed forms, and within 3e-5 of a 4000^2 midpoint sum of the 2-D integral in between.
    '''
    gamma = np.linspace(0, np.pi, n_gamma)[:, None]                # (G,1)
    lobe = 2 * np.pi * np.cos(gamma / 2) ** alpha * np.sin(gamma)  # (G,1)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    total = np.empty(x.shape)
    for start in range(0, x.size, 64):
        sin_e = x[None, start:start + 64]                          # (1,C)
        with np.errstate(divide='ignore', invalid='ignore'):
            edge = -np.cos(gamma) * sin_e / (np.sin(gamma) * np.sqrt(1 - sin_e ** 2))  # (G,C)
        above = np.arccos(np.clip(np.nan_to_num(edge), -1, 1)) / np.pi  # fraction of each ring above the surface
        total[start:start + 64] = _trapezoid(lobe * above, gamma[:, 0], axis=0)
    return total


def polyval_float32(coefficients, x):
    '''Horner's rule in float32, as evaluate_polynomials runs it on the ray tracer's tensors.'''
    coefficients, x = np.float32(coefficients), np.float32(x)
    value = np.full_like(x, coefficients[0])
    for c in coefficients[1:]:
        value = value * x + c
    return value


def fit_polynomial(alpha, n_x=1001):
    '''
    The lowest order f_alpha,poly(x), x = u_r . n, within MAX_REL_ERROR of lobe_integral over 0 <= x <= 1.

    The error is that of the polynomial evaluated in float32, as the ray tracer evaluates it, which
    is what limits alpha to about 1000: past that the high orders cancel catastrophically.

    outputs:
        coefficients (list): highest power first
        max_rel_error (float): of those coefficients over the x grid
    '''
    if not alpha >= 0:
        raise ValueError('alpha must be >= 0, got %r' % alpha)
    x = np.linspace(0, 1, n_x)
    integral = lobe_integral(alpha, x)
    best = None
    for order in range(MAX_ORDER + 1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # high orders warn of poor conditioning; the error check decides
            coefficients = np.polyfit(x, integral, order, w=1 / integral)  # least squares in relative error
        error = np.max(np.abs(polyval_float32(coefficients, x) / integral - 1))
        if best is None or error < best[1]:
            best = (coefficients, error)
        if error <= MAX_REL_ERROR:
            break
    else:
        log.warning('no polynomial up to order %d is within %g%% for alpha %g; using order %d at %.2f%%',
                    MAX_ORDER, 100 * MAX_REL_ERROR, alpha, len(best[0]) - 1, 100 * best[1])
    return [float(c) for c in best[0]], float(best[1])


_polynomials = {}  # alpha key -> coefficients: the shipped table, then any alpha fitted since


def polynomial_coefficients(alphas):
    '''The f_alpha,poly coefficients of each alpha, fitting any alpha_polynomials.json lacks.'''
    if not _polynomials:
        with open(POLYNOMIALS_PATH) as f:
            _polynomials.update(json.load(f))
    keys = [alpha_key(a) for a in alphas]
    for k in sorted(set(keys) - set(_polynomials), key=float):
        _polynomials[k], error = fit_polynomial(float(k))
        log.info('alpha %s -> order %d polynomial, max error %.2f%%', k, len(_polynomials[k]) - 1, 100 * error)
    return [_polynomials[k] for k in keys]


def face_polynomials(material_properties):
    '''(F,K+1) f_alpha,poly coefficients of each face, zero padded to the highest order K among them.'''
    alphas, face_alpha = torch.unique(material_properties[:, 5], return_inverse=True)
    coefficients = polynomial_coefficients(alphas.tolist())
    width = max(len(c) for c in coefficients)
    table = torch.tensor([[0.0] * (width - len(c)) + list(c) for c in coefficients],
                         dtype=material_properties.dtype, device=material_properties.device)  # (U,K+1)
    return table[face_alpha]


def evaluate_polynomials(coefficients, x):
    '''Each row's polynomial at its x, by Horner's rule; coefficients (N,K+1) highest power first, x (N,).'''
    value = coefficients[:, 0]
    for k in range(1, coefficients.shape[1]):
        value = value * x + coefficients[:, k]
    return value
