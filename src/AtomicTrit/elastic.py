# ================================================================================
#  Functions for elastic singlet and triplet phase shifts and cross sections
# ================================================================================

from AtomicTrit.constants import *
from AtomicTrit import potentials

import scipy
from scipy.special import spherical_jn, spherical_yn
from scipy.integrate import odeint


def Wave_Function(rhos,pin,l, mu, potential=potentials.Silvera_Triplet, int_type='Radau',
                  max_step=None, rtol=1e-9, atol=1e-11,
                  initial_condition='regular'):
    def ddx(y, rho, mu, Potential, l, pin):
        u = y[0]
        v = y[1]
        dudr = v
        dvdr = (-pin ** 2 + 2 * mu * Potential(rho) + l * (l + 1) / (rho ** 2)) * u
        return [dudr, dvdr]

    if initial_condition == 'regular':
        init = [rhos[0], 1]
    elif initial_condition == 'hard_wall':
        init = [0., 1.]
    else:
        raise ValueError("initial_condition must be 'regular' or 'hard_wall'")

    def ddxToint(rhos, y):
        return ddx(y, rhos, mu, potential, l, pin)

    options = {'t_eval': rhos, 'method': int_type, 'rtol': rtol, 'atol': atol}
    if max_step is not None:
        options['max_step'] = max_step
    State = scipy.integrate.solve_ivp(ddxToint, (rhos[0], rhos[-1]), init, **options)
    Normalization = np.sqrt(State.y[0] ** 2 + (State.y[1] / pin) ** 2)
    #return (np.sqrt(2 / np.pi) * State.y[0] / Normalization[-1], np.sqrt(2 / np.pi) * State.y[1] / Normalization[-1])
    return (State.y[0] / Normalization[-1], State.y[1] / Normalization[-1])

def GetPhaseShift(rhos, p, l, mu, potential=potentials.Silvera_Triplet, how_to_int='Radau',
                  max_step=None, rtol=1e-9, atol=1e-11,
                  initial_condition='regular'):

    wf=np.array(Wave_Function(rhos,p, l, mu, potential, how_to_int,
                              max_step=max_step, rtol=rtol, atol=atol,
                              initial_condition=initial_condition))
    State = wf[0]
    dState_dx = wf[1]

    with np.errstate(divide='ignore', invalid='ignore'):
        Big_delta_l = (rhos * dState_dx - State) / (rhos * State)
        jl_ka = spherical_jn(l, p * rhos)
        jl_prime_ka = spherical_jn(l, p * rhos, derivative=True)
        nl_ka = spherical_yn(l, p * rhos)
        nl_prime_ka = spherical_yn(l, p * rhos, derivative=True)
        deltas = np.arctan((p*jl_prime_ka - Big_delta_l*jl_ka) /
                           (p*nl_prime_ka - Big_delta_l * nl_ka))
    #deltas = np.arctan(p * State / dState_dx) - p * rhos
    return deltas

def GetScatteringLength(rhos, p, l, mu, potential=potentials.Silvera_Triplet, how_to_int='Radau',
                        max_step=None, rtol=1e-9, atol=1e-11):
    return -np.tan(GetPhaseShift(rhos, p, l, mu, potential, how_to_int,
                                 max_step=max_step, rtol=rtol, atol=atol)) / p


def GetZeroEnergyScatteringLength(rhos, l, mu, potential=potentials.Silvera_Triplet,
                                  how_to_int='DOP853', max_step=None,
                                  rtol=1e-9, atol=1e-11):
    """Return the finite-radius zero-energy s-wave scattering length.

    The reduced radial equation is propagated directly at p=0 with
    u(r0)=0 and u'(r0)=1.  For l=0, a(R)=R-u/u'.  This avoids the
    finite-momentum phase-branch discontinuities of -tan(delta)/p.
    """
    if l != 0:
        raise NotImplementedError("zero-energy scattering length is implemented for l=0")

    def rhs(rho, y):
        u, up = y
        return [up, 2*mu*potential(rho)*u]

    options = {'t_eval': rhos, 'method': how_to_int, 'rtol': rtol, 'atol': atol}
    if max_step is not None:
        options['max_step'] = max_step
    state = scipy.integrate.solve_ivp(rhs, (rhos[0], rhos[-1]),
                                      [0.0, 1.0], **options)
    if not state.success:
        raise RuntimeError(state.message)
    return rhos - state.y[0]/state.y[1]


def GetCrossSection(rhos, p, l, mu, potential=potentials.Silvera_Triplet, how_to_int='Radau'):
    return (8 * np.pi / p**2) * (2*l + 1) * np.sin(GetPhaseShift(rhos, p, l, mu, potential, how_to_int)[-1])**2
