r"""
General Relativity TOV equation solver.

Supports the presence of a singel first order phase transition.

This module implements the standard Tolman-Oppenheimer-Volkoff equations
for hydrostatic equilibrium in General Relativity.

**Units:** All calculations are performed in geometric units where :math:`G = c = 1`.

**Reference:** NMMA code https://github.com/nuclear-multimessenger-astronomy/nmma/
"""

import jax
import jax.numpy as jnp
from diffrax import diffeqsolve, ODETerm, Dopri5, SaveAt, PIDController

from jesterTOV import utils
from jesterTOV.tov.base import TOVSolverBase
from jesterTOV.tov.data_classes import EOSData, TOVSolution


#TODO maybe this needs changeing aswell! 
def _tov_ode(h, y, eos):
    r"""
    TOV ordinary differential equation system.

    This function defines the coupled ODE system for the TOV equations plus
    tidal deformability. The system is solved in terms of the enthalpy h as
    the independent variable (decreasing from center to surface).

    The TOV equations are:

    .. math::
        \frac{dr}{dh} &= -\frac{r(r-2m)}{m + 4\pi r^3 p} \\
        \frac{dm}{dh} &= 4\pi r^2 \varepsilon \frac{dr}{dh} \\
        \frac{dH}{dh} &= \beta \frac{dr}{dh} \\
        \frac{d\beta}{dh} &= -(C_0 H + C_1 \beta) \frac{dr}{dh}

    where H and :math:`\beta` are auxiliary variables for tidal deformability.

    Parameters
    ----------
    h : float
        Enthalpy (independent variable)
    y : tuple
        State vector (r, m, H, β)
    eos : dict
        EOS interpolation data

    Returns
    -------
    tuple
        Derivatives (dr/dh, dm/dh, dH/dh, dβ/dh)
    """
    # Extract EOS interpolation arrays
    ps = eos["p"]
    hs = eos["h"]
    es = eos["e"]
    dloge_dlogps = eos["dloge_dlogp"]
    # Extract current state variables
    r, m, H, b = y

    # Guard h against non-positive values.  Diffrax's adaptive step controller
    # evaluates the ODE at tentative points that can overshoot t1=0 into h <= 0.
    # interp_in_logspace computes jnp.log(h), which is NaN for h < 0, producing
    # a NaN that propagates into the adjoint backward pass and corrupts gradients.
    # Clamping h to the bottom of the EOS table freezes the ODE derivatives at
    # their surface value for out-of-range enthalpies, which is physically correct
    # and leaves all forward-pass outputs (M, R, k2) bit-for-bit unchanged.
    h_safe = jnp.maximum(h, hs[0])

    e = utils.interp_in_logspace(h_safe, hs, es)
    p = utils.interp_in_logspace(h_safe, hs, ps)
    dedp = e / p * jnp.interp(h_safe, hs, dloge_dlogps)

    # Metric coefficient A = 1/(1-2m/r)
    A = 1.0 / (1.0 - 2.0 * m / r)
    # Tidal deformability coefficients
    C1 = 2.0 / r + A * (2.0 * m / (r * r) + 4.0 * jnp.pi * r * (p - e))
    C0 = A * (
        -6 / (r * r)
        + 4.0 * jnp.pi * (e + p) * dedp
        + 4.0 * jnp.pi * (5.0 * e + 9.0 * p)
    ) - jnp.power(2.0 * (m + 4.0 * jnp.pi * r * r * r * p) / (r * (r - 2.0 * m)), 2.0)

    # TOV equation derivatives
    drdh = -r * (r - 2.0 * m) / (m + 4.0 * jnp.pi * r * r * r * p)  # dr/dh
    dmdh = 4.0 * jnp.pi * r * r * e * drdh  # dm/dh
    dHdh = b * drdh  # dH/dh
    dbdh = -(C0 * H + C1 * b) * drdh  # dβ/dh

    return drdh, dmdh, dHdh, dbdh


def _calc_k2(R, M, H, b):
    r"""
    Calculate the second Love number k₂ for tidal deformability.

    The Love number k₂ relates the tidal deformability to the neutron star's
    mass and radius. It is computed from the auxiliary variables H and β
    obtained from the TOV integration.

    The tidal deformability is given by:

    .. math::
        \Lambda = \frac{2}{3} k_2 C^{-5}

    where :math:`C = M/R` is the compactness.

    Parameters
    ----------
    R : float
        Neutron star radius [geometric units]
    M : float
        Neutron star mass [geometric units]
    H : float
        Auxiliary tidal variable at surface
    b : float
        Auxiliary tidal variable β at surface

    Returns
    -------
    float
        Second Love number k₂
    """
    y = R * b / H
    C = M / R

    num = (
        (8.0 / 5.0)
        * jnp.power(1 - 2 * C, 2.0)
        * jnp.power(C, 5.0)
        * (2 * C * (y - 1) - y + 2)
    )
    den = (
        2
        * C
        * (
            4 * (y + 1) * jnp.power(C, 4)
            + (6 * y - 4) * jnp.power(C, 3)
            + (26 - 22 * y) * C * C
            + 3 * (5 * y - 8) * C
            - 3 * y
            + 6
        )
    )
    den -= (
        3
        * jnp.power(1 - 2 * C, 2)
        * (2 * C * (y - 1) - y + 2)
        * jnp.log(1.0 / (1 - 2 * C))
    )

    return num / den

# Including correction due to first order PT according to eq 11 from Takátsy1 et all rXiv:2007.01139v3 
def correction_phase_transition(r, m, dt_e, pt_p):
    r"""
    Calculates a correction to made to k2 associated with a first order phase transition following
    eq. 14 of Sergey Postnikov and Madappa Prakash 2010 DOI 10.1103/PhysRevD.82.024016 
    and eq. 11 of Sophia Han and Andrew W. Steiner DOI 10.1103/PhysRevD.99.083014

    Returns a corrcetion term that should be substracted from the quantity y = Rb/H
    """
    # Requires the energy jump during phase transition, do not know how to get this yet 
    # Requires radius at discontinuity and the corresponding mass, do not know how to get this yet 
    # We need a method to identify the phase transition pressure 

    num = 4 * jnp.pi * dt_e * jnp.power(r,3) # We should only save the correction term 
    den = m + 4 * jnp.pi * jnp.power(r,3) * pt_p
    return num / den 

#NOTE This correction is based on eq 11 from Takátsy1 et all rXiv:2007.01139v3 
def beta_correction_phase_transition(r, m, b, H, dt_e, pt_p):
    """
    Correction term analoguis to the lalsuite correction term in lalsimulation/lib/LALSimNeutronStarTOV.c

    returns a correction to the beta term 
    """
    r3 = jnp.power(r,3)
    num = m + 4 * jnp.pi * r3 * pt_p
    den = ( 4 / 3 ) * jnp.pi * r3 
    rho_bar = num / den 
    corrected_b = b - ( H / r * 3.0 * dt_e / rho_bar )
    return corrected_b

#TODO the function below only allows singel phase transitions 
def find_phase_transition(ps, hs, es ): 
    """
    Function that finds phase transition locations.

    Finds an array whit the starting indices and an array whit the ending indices. 
    Returns the values of pressure and enthalpy at the starting points and the energy upper and lower 
    boundaries around phase transition

    ps: array of pressures from the eos
    hs: array of enthalpies from the eos
    es: array of energy densities from the eos

    Might need updateing depending on how the EOS is generated 

    Parameters
    ----------
    ps : arry of pressures 
    hs : array of enthalpies 
    es : array of energy densities

    Returns Dict
    -------
    "p" : phase transition pressures
    "h" : phase transition enthalpies
    "e_low" : lower energy boundary of PTs
    "e_high" : higher energy boundaries of PTs
    "delta_e" : energy jummps during PTs
    "start_idx" : start index of each PT
    "end_idx" : end index of each PT

    NOTE
    The start/ end idx, trasnition pressure and energy density jump arrays have appended values to deal with boundaries, 
    Ignore the first entry of "p", "delta_e", "start_idx" and "end_idx", and the last entry of "start_idx" to get the actual boundaries

    NOTE 
    The function now can only handle one phase transition not two, this needs updateing
    """
    # TODO Make it return a data type similar to EOS data, this provides easier excess 
    # We define an array that contains Trues for each index where at least one neighbor has the same pressure value 
    PT_mask = ps[1:] == ps[:-1] # TODO might need to give some range of how much we allow the pressure to differ

    difference = jnp.diff(PT_mask.astype(int), 
                          prepend= 0, 
                          append= 0
                          ) #all startting points will be 1 and all end points will be -1

    # NOTE start and end are defined going from low to high pressure 
    # TODO Below only works for single phase transitions  
    start_idx = jnp.where(difference == 1, size = 1)[0] # find and save all indices of the PT starting locations 
    end_idx = jnp.where(difference == -1, size = 1)[0] # find and save all indices of the PT end locations

    # Find the values for the pressure and enthalpy starting points 
    pt_p = ps[start_idx]
    pt_h = hs[start_idx]

    # Find the energy upper and lower boundary 
    pt_es_low = es[start_idx]
    pt_es_high = es[end_idx]

    # Calculate energy jumps at each PT
    dt_e = pt_es_high - pt_es_low

    # Add the index zero to the start and end array to deal with a central pressure below PT pressure 
    start_idx = jnp.concatenate([jnp.array([0]),start_idx, jnp.array([len(ps)])]) # Add index of last pressure to deal with boundary
    end_idx = jnp.concatenate([jnp.array([0]),end_idx])
    pt_p = jnp.concatenate([jnp.array([0]), pt_p]) # add zero pressure to account for the first piece between the crust and the first PT
    dt_e = jnp.concatenate([jnp.array([0]), dt_e])

    # we return a dictionary containing all relevant PT information 
    boundary_dict = {
        "p": pt_p,
        "h": pt_h,
        "e_low": pt_es_low,
        "e_high": pt_es_high,
        "delta_e": dt_e,
        "start_idx": start_idx,
        "end_idx": end_idx
    }
    return boundary_dict

#NOTE the function below is not jit compatible
# def get_central_pieces(eos_data: EOSData, pc: float):
#     # Extract EOS arrays
#     ps = eos_data.ps # pressure
#     hs = eos_data.hs # pseudo enthalpy
#     es = eos_data.es # energy density
#     dloge_dlogps = eos_data.dloge_dlogps

#     # Get the boundaries of the phase transitions 
#     # NOTE start and end are defined going from low to high pressure 
#     eos_piece_boundaries = find_phase_transition(ps, hs, es)
#     pt_p = eos_piece_boundaries["p"]
#     start_idx =eos_piece_boundaries["start_idx"]
#     end_idx =eos_piece_boundaries["end_idx"]

#     # TODO plase the following in the PT finder function
#     # Add the index zero to the start and end array to deal whit a central pressure below PT pressure 
#     start_idx = jnp.concatenate([jnp.array([0]),start_idx, jnp.array([len(ps)])]) # Add index of last pressure to deal whit boundary
#     end_idx = jnp.concatenate([jnp.array([0]),end_idx])
#     pt_p = jnp.concatenate([jnp.array([0]), pt_p]) # add zero pressure to account for the first piece between the crust and the first PT

#     central_piece = jnp.sum(pc > pt_p) - 1
#     central_piece = jnp.maximum(central_piece, 0) #last PT pressure that whas exeeded 

#     # TODO The following is not jit or vmap compatible
#     # Find the ranges of the center piece
#     central_low = end_idx[central_piece] 
#     central_high = start_idx[central_piece + 1]

#     # all_idx = jnp.arange(ps.shape[0])
#     # piece_lenght = central_high - central_low
#     # delete_amt = len(all_idx) -piece_lenght

#     # mask = (all_idx >= central_low + 1) & (all_idx < central_high)
#     # central_idx = jnp.where(mask)[0]

#     # getrid_idx = jnp.where(((all_idx < central_low + 1) | (all_idx >= central_high)), #TODO THis will still give a problem of dynamic indeces
#     #                       size= delete_amt)[0]

#     # central_p_piece = jnp.delete(ps, getrid_idx) 
#     # central_e_piece = jnp.delete(es, getrid_idx)
#     # central_h_piece = jnp.delete(hs, getrid_idx)
#     # central_dloge_dlogps = jnp.delete(dloge_dlogps, getrid_idx)

#     central_p_piece = ps[central_low + 1:central_high] #TODO these give dynamical indeices for our slicing but static indices are required 
#     central_e_piece = es[central_low + 1:central_high]
#     central_h_piece = hs[central_low + 1:central_high]
#     central_dloge_dlogps = dloge_dlogps[central_low + 1:central_high]
#     return {"central_p_piece": central_p_piece,
#             "central_e_piece": central_e_piece,
#             "central_h_piece": central_h_piece,
#             "central_dloge_dlogps": central_dloge_dlogps
#     }

def get_dloge_dlogp(ps, es):
        # Centered finite differences for interior points, one-sided at boundaries.
    loge = jnp.log(es)
    logp = jnp.log(ps)
    interior = (loge[2:] - loge[:-2]) / (logp[2:] - logp[:-2])
    left = (loge[1] - loge[0]) / (logp[1] - logp[0])
    right = (loge[-1] - loge[-2]) / (logp[-1] - logp[-2])
    dloge_dlogps = jnp.concatenate([left[None], interior, right[None]])

    return dloge_dlogps

#NOTE the below IS jit compatible
def create_pieces(eos_data: EOSData, c_low, c_high):
    """
    Returns dict 
    -------
    "p_piece" : ps[c_low + 1:c_high], 
    "h_piece" : hs[c_low + 1:c_high],
    "e_piece" : es[c_low + 1:c_high],
    "dloge_dlogp_piece" : dloge_dlogps[c_low + 1:c_high]
    """

    # Extract EOS arrays
    ps = eos_data.ps # pressure
    hs = eos_data.hs # pseudo enthalpy
    es = eos_data.es # energy density
    dloge_dlogps = eos_data.dloge_dlogps

    all_idx = jnp.arange(ps.shape[0])
    low_mask = all_idx >= c_low + 1
    high_mask = all_idx < c_high # True/False masks

    p_piece = jnp.where(low_mask, ps, ps[c_low + 1]) #replace all under bound values by the lowerbound value
    p_piece = jnp.where(high_mask, p_piece, ps[c_high -1]) #replace all over bound values by the upperbound value 

    h_piece = jnp.where(low_mask, hs, hs[c_low + 1])
    h_piece = jnp.where(high_mask, h_piece, hs[c_high - 1])

    e_piece = jnp.where(low_mask, es, es[c_low + 1])
    e_piece = jnp.where(high_mask, e_piece, es[c_high - 1]) 

    # dloge_dlogps = get_dloge_dlogp(p_piece, e_piece) #TODO This does not work yet because the pieces have long tails of the same numbers that screw up the derivatives 
    dloge_dlogp_piece = jnp.where(low_mask, dloge_dlogps, dloge_dlogps[c_low + 1])
    dloge_dlogp_piece = jnp.where(high_mask, dloge_dlogp_piece, dloge_dlogps[c_high - 1])

    # p_piece = jnp.where(low_mask, ps, ps[c_low]) #replase all under bound values by the lowerbound value
    # p_piece = jnp.where(high_mask, p_piece, ps[c_high -1]) #replace all over bound values by the upperbound value 

    # h_piece = jnp.where(low_mask, hs, hs[c_low])
    # h_piece = jnp.where(high_mask, h_piece, hs[c_high - 1])

    # e_piece = jnp.where(low_mask, es, es[c_low])
    # e_piece = jnp.where(high_mask, e_piece, es[c_high - 1]) 

    # dloge_dlogp_piece = jnp.where(low_mask, dloge_dlogps, dloge_dlogps[c_low])
    # dloge_dlogp_piece = jnp.where(high_mask, dloge_dlogp_piece, dloge_dlogps[c_high - 1])
    
    pieces_dict = {
                "p_piece": p_piece, 
                "h_piece": h_piece,
                "e_piece": e_piece,
                "dloge_dlogp_piece": dloge_dlogp_piece
                }

    return pieces_dict

#Claude try:
def create_pieces2(eos_data: EOSData, c_low, c_high):
    ps, hs, es, dl = eos_data.ps, eos_data.hs, eos_data.es, eos_data.dloge_dlogps
    N = ps.shape[0]

    # lowest row of the piece: for the crust piece skip row 0 (p=0 -> log problems),
    # for upper pieces include the branch's own first row (end_idx)
    lo = jnp.maximum(c_low, 1)
    # highest row: start_idx[k+1] is the branch's own last row; for the top piece
    # c_high == N, so clamp to the final row
    hi = jnp.minimum(c_high, N - 1)

    idx = jnp.arange(N)
    # clamp indices into [lo, hi]; padding repeats the boundary rows
    j = jnp.clip(idx, lo, hi)

    p_piece = ps[j]
    h_piece = hs[j]
    e_piece = es[j]

    # dloge_dlogp_piece = get_dloge_dlogp(p_piece, e_piece)[j]
    dloge_dlogp_piece = dl[j]

    pieces_dict = {
            "p_piece": p_piece, 
            "h_piece": h_piece,
            "e_piece": e_piece,
            "dloge_dlogp_piece": dloge_dlogp_piece
            }

    return pieces_dict

# Functions for a jax conditional
# def true_integrate(state):

#     eos_data, eos_piece_boundaries, central_piece, h0, y0, dh = state

#     pt_p = eos_piece_boundaries["p"]
#     dt_e = eos_piece_boundaries["delta_e"]
#     start_idx =eos_piece_boundaries["start_idx"]
#     end_idx =eos_piece_boundaries["end_idx"]

#     hs = eos_data.hs # pseudo enthalpy
#     c_low = end_idx[central_piece] 
#     c_high = start_idx[central_piece + 1] 
#     piece_dict = create_pieces(eos_data, c_low, c_high)
#     # piece_dict = create_pieces2(eos_data, c_low, c_high)
#     eos_dicti = {
#         "p": piece_dict["p_piece"], 
#         "h": piece_dict["h_piece"],
#         "e": piece_dict["e_piece"],
#         "dloge_dlogp": piece_dict["dloge_dlogp_piece"],
#     }
#     h1 = hs[c_low]
#     sol = diffeqsolve(
#         ODETerm(_tov_ode),
#         Dopri5(scan_kind="bounded"),
#         t0=h0,
#         t1=h1,
#         dt0=dh,
#         y0=y0,
#         args=eos_dicti,
#         saveat=SaveAt(t1=True),
#         stepsize_controller=PIDController(rtol=1e-5, atol=1e-6), # orig rtol=1e-5, atol=1e-6
#         throw=False,
#     )
#     # Calculate 
#     if sol.ys is None:
#         # print("Jester integration did not produce a saveble object")
#         # return TOVSolution(M=jnp.nan, R=jnp.nan, k2=jnp.nan)
#         raise RuntimeError(
#         f"No saved solution for piece {central_piece}; "
#         f"Integration results: {sol.result}"
#         )
#     r = sol.ys[0][-1] 
#     m = sol.ys[1][-1]  
#     H = sol.ys[2][-1]
#     b = sol.ys[3][-1]
#     dt_ei = dt_e[central_piece]
#     pt_pi = pt_p[central_piece]

#     # NOTE we account for the energy density jump by correcting beta and skipping it in integration
#     b_correct = beta_correction_phase_transition(r, m, b, H, dt_ei, pt_pi)

#     # Get new starting positions
#     h0 = h1 # + -1e-3 *h1 Do not off set the new starting enthalpy as we want to start exactly at the PT enthalpy 
#     y0 = (r, m, H, b_correct)

#     # central_piece -= 1
#     return y0, h0

# def false_integrate(state):
#     eos_data, eos_piece_boundaries, central_piece, h0, y0, dh= state
#     return y0, h0

# NOTE the old while loop functionals
# def integrate_piece(state):

#     eos_data, eos_piece_boundaries, central_piece, h0, y0, dh, loop_count = state

#     pt_p = eos_piece_boundaries["p"]
#     dt_e = eos_piece_boundaries["delta_e"]
#     start_idx =eos_piece_boundaries["start_idx"]
#     end_idx =eos_piece_boundaries["end_idx"]

#     hs = eos_data.hs # pseudo enthalpy
#     c_low = end_idx[central_piece] 
#     c_high = start_idx[central_piece + 1] 
#     piece_dict = create_pieces(eos_data, c_low, c_high)
#     # piece_dict = create_pieces2(eos_data, c_low, c_high)
#     eos_dicti = {
#         "p": piece_dict["p_piece"], 
#         "h": piece_dict["h_piece"],
#         "e": piece_dict["e_piece"],
#         "dloge_dlogp": piece_dict["dloge_dlogp_piece"],
#     }
#     h1 = hs[c_low]
#     sol = diffeqsolve(
#         ODETerm(_tov_ode),
#         Dopri5(scan_kind="bounded"),
#         t0=h0,
#         t1=h1,
#         dt0=dh,
#         y0=y0,
#         args=eos_dicti,
#         saveat=SaveAt(t1=True),
#         stepsize_controller=PIDController(rtol=1e-5, atol=1e-6), # orig rtol=1e-5, atol=1e-6
#         throw=False,
#     )
#     # Calculate 
#     if sol.ys is None:
#         # print("Jester integration did not produce a saveble object")
#         # return TOVSolution(M=jnp.nan, R=jnp.nan, k2=jnp.nan)
#         raise RuntimeError(
#         f"No saved solution for piece {central_piece}; "
#         f"Integration results: {sol.result}"
#         )
#     r = sol.ys[0][-1] 
#     m = sol.ys[1][-1]  
#     H = sol.ys[2][-1]
#     b = sol.ys[3][-1]
#     dt_ei = dt_e[central_piece]
#     pt_pi = pt_p[central_piece]

#     # NOTE we account for the energy density jump by correcting beta and skipping it in integration
#     b_correct = beta_correction_phase_transition(r, m, b, H, dt_ei, pt_pi)

#     # Get new starting positions
#     h0 = h1 # + -1e-3 *h1 Do not off set the new starting enthalpy as we want to start exactly at the PT enthalpy 
#     y0 = (r, m, H, b_correct)

#     central_piece -= 1
#     loop_count += 1
#     new_state = (eos_data, eos_piece_boundaries, central_piece, h0, y0, dh, loop_count)
#     return new_state

# def cond_func(state):
#     eos_data, eos_piece_boundaries, central_piece, h0, y0, dh, loop_count = state
#     return central_piece > 0

# NOTE the following two funtions can be used to perform a jittable while loop
def make_integrate_piece(eos_data, eos_piece_boundaries):

    pt_p = eos_piece_boundaries["p"]
    dt_e = eos_piece_boundaries["delta_e"]
    start_idx =eos_piece_boundaries["start_idx"]
    end_idx =eos_piece_boundaries["end_idx"]
    hs = eos_data.hs 

    def integrate_piece(state):
        central_piece, h0, y0, dh= state

        # active_it = (central_piece >= 0) # for vmapped use; have consistend output
        k = jnp.maximum(central_piece, 0) # make sure we will not index with -1 when vmapping
        is_last = (k == 0) 

        c_low = jnp.where(is_last, 0, end_idx[k])
        c_high = start_idx[k + 1] 
        piece_dict = create_pieces(eos_data, c_low, c_high)

        eos_dicti = {
            "p": piece_dict["p_piece"], 
            "h": piece_dict["h_piece"],
            "e": piece_dict["e_piece"],
            "dloge_dlogp": piece_dict["dloge_dlogp_piece"],
        }
        h1 = jnp.where(is_last, 0, hs[c_low])
        # h1 = jnp.where(active_it, h1, h0) #type: ignore will give error if for somereason hs[c_low] gives e tupel
        sol = diffeqsolve(
            ODETerm(_tov_ode),
            Dopri5(scan_kind="bounded"),
            t0=h0,
            t1=h1, #type: ignore
            dt0=dh,
            y0=y0,
            args=eos_dicti,
            saveat=SaveAt(t1=True),
            stepsize_controller=PIDController(rtol=1e-5, atol=1e-6), # orig rtol=1e-5, atol=1e-6
            throw=False,
        )
        # Extract solution values
        r = sol.ys[0][-1] #type: ignore
        m = sol.ys[1][-1] #type: ignore
        H = sol.ys[2][-1] #type: ignore
        b = sol.ys[3][-1] #type: ignore
        dt_ei = dt_e[k]
        pt_pi = pt_p[k]

        # NOTE we account for the energy density jump by correcting beta and skipping it in integration
        b_correct = beta_correction_phase_transition(r, m, b, H, dt_ei, pt_pi)
        b = jnp.where(is_last, b, b_correct)

        # Get new starting positions
        h0 = h1 # + -1e-3 *h1 Do not off set the new starting enthalpy as we want to start exactly at the PT enthalpy 
        y0 = (r, m, H, b)
        # central_piece = jnp.where(active_it,central_piece -1, central_piece)
        central_piece -= 1
        new_state = (central_piece, # for consistancy 
                    h0, 
                    y0, 
                    dh
                    )
        return new_state
    return integrate_piece

def cond_func(state):
    central_piece, h0, y0, dh = state
    return central_piece >= 0

# NOTE the following is a cloude try to make jitting and vmapping faster
def make_stage(eos_data, eos_piece_boundaries, central_piece, K):
    pt_p = eos_piece_boundaries["p"]
    dt_e = eos_piece_boundaries["delta_e"]
    start_idx = eos_piece_boundaries["start_idx"]
    end_idx = eos_piece_boundaries["end_idx"]
    hs = eos_data.hs

    def stage(i, carry): #stage function for the lax.fori_loop
        h0, y0, dh = carry
        k = K - i                                # K is a static Python int
        active = k <= central_piece
        is_last = (k == 0)

        c_low = jnp.where(is_last, 0, end_idx[k])
        c_high = start_idx[k + 1]
        piece = create_pieces(eos_data, c_low, c_high)
        eos_dict = {"p": piece["p_piece"], "h": piece["h_piece"],
                    "e": piece["e_piece"], "dloge_dlogp": piece["dloge_dlogp_piece"]}

        h1 = jnp.where(is_last, 0.0, hs[c_low])
        h1 = jnp.where(active, h1, h0)   #type: ignore       # inactive lane: t1 == t0

        sol = diffeqsolve(
            ODETerm(_tov_ode), Dopri5(scan_kind="bounded"),
            t0=h0, t1=h1, dt0=dh, y0=y0, args=eos_dict,
            saveat=SaveAt(t1=True),
            stepsize_controller=PIDController(rtol=1e-5, atol=1e-6),
            throw=False,
        )
        # Extract solution values
        r = sol.ys[0][-1] #type: ignore
        m = sol.ys[1][-1] #type: ignore
        H = sol.ys[2][-1] #type: ignore
        b = sol.ys[3][-1] #type: ignore


        b_corr = beta_correction_phase_transition(r, m, b, H, dt_e[k], pt_p[k])
        b = jnp.where(active & ~is_last, b_corr, b)
        return (h1, (r, m, H, b), dh)

    return stage
class GRptTOVSolver(TOVSolverBase):
    """
    Standard General Relativity TOV solver incorperateing a corrcetion for first order phase transitions.

    Solves the TOV equations:

    .. math::
        \\frac{dr}{dh} &= -\\frac{r(r-2m)}{m + 4\\pi r^3 p} \\\\
        \\frac{dm}{dh} &= 4\\pi r^2 \\varepsilon \\frac{dr}{dh}

    plus the equations for tidal deformability.

    Performs a phase trasnition correction according to eq 11 from Takátsy1 et all rXiv:2007.01139v3
    """

    def solve(
        self, eos_data: EOSData, pc: float, tov_params: dict[str, float] = {}
    ) -> TOVSolution: #let it rerurn a tuple if you want it to return more info
        r"""
        Solve TOV equations for given central pressure.

        This function integrates the TOV equations from the center of the star
        (where r=0, m=0) outward to the surface (where p=0), using the enthalpy
        as the integration variable. The integration starts slightly off-center
        to avoid singularities.

        The solver uses the Dormand-Prince 5th order adaptive method (Dopri5)
        with proper error control for numerical stability.

        Args:
            eos_data: EOS quantities in geometric units
            pc: Central pressure [geometric units]
            tov_params: Not used for GR TOV (defaults to ``{}`` — no additional parameters)

        Returns:
            TOVSolution: Mass, radius, and Love number in geometric units.
                        Returns NaN values on solver failure (JAX-compatible).

        Notes:
            The integration is performed from center to surface, with the enthalpy
            decreasing from h_center to 0. Initial conditions are set using
            series expansions valid near the center.

        Notes on phase transitions:
            Everytime that we encounter a PT we will have to break the integration and calculate M,R,H,b and k2
            We then skip over the phase transition to the next continuous piece of EOS and repeat 
        """
        # Extract EOS arrays
        ps = eos_data.ps # pressure
        hs = eos_data.hs # pseudo enthalpy
        es = eos_data.es # energy density
        # dloge_dlogps = eos_data.dloge_dlogps

        # Get the boundaries of the phase transitions 
        # NOTE start and end are defined going from low to high pressure 
        eos_piece_boundaries = find_phase_transition(ps, hs, es)
        pt_p = eos_piece_boundaries["p"]
        start_idx =eos_piece_boundaries["start_idx"]
        end_idx =eos_piece_boundaries["end_idx"]

        # Find the EOS piece containing the central pressure 
        central_piece = jnp.sum(pc > pt_p) - 1
        central_piece = jnp.maximum(central_piece, 0) #last PT pressure that whas exceeded 

        # Find the ranges of the center piece
        central_low = end_idx[central_piece] 
        central_high = start_idx[central_piece + 1]

        central_pieces = create_pieces(eos_data, central_low, central_high)
        # central_pieces = create_pieces2(eos_data, central_low, central_high)

        central_p_piece = central_pieces["p_piece"] 
        central_e_piece = central_pieces["e_piece"]
        central_h_piece = central_pieces["h_piece"]
        central_dloge_dlogps = central_pieces["dloge_dlogp_piece"]

        # Calculate central values and initial conditions
        hc = utils.interp_in_logspace(pc, central_p_piece, central_h_piece)
        ec = utils.interp_in_logspace(hc, central_h_piece, central_e_piece)
        dedp_c = ec / pc * jnp.interp(hc, central_h_piece, central_dloge_dlogps)
        dhdp_c = 1.0 / (ec + pc)
        dedh_c = dedp_c / dhdp_c

        # Initial values using series expansion near center
        dh = -1e-12 * hc # Super small simmilar to the lalsuite offsett
        h0 = hc + dh
        # h1 = hs[central_piece] #This is h1 after the first run
        r0 = jnp.sqrt(3.0 * (-dh) / 2.0 / jnp.pi / (ec + 3.0 * pc))
        r0 *= 1.0 - 0.25 * (ec - 3.0 * pc - 0.6 * dedh_c) * (-dh) / (ec + 3.0 * pc)
        m0 = 4.0 * jnp.pi * ec * jnp.power(r0, 3.0) / 3.0
        m0 *= 1.0 - 0.6 * dedh_c * (-dh) / ec
        H0 = r0 * r0
        b0 = 2.0 * r0

        y0 = (r0, m0, H0, b0) 

        # init the correction term, remains zero if there is no phase transition
        # correctrion_term = 0
        # b_correct = 0

        # NOTE this assumes the eos starts at zero pressure, energy density and enthalpy

        K = start_idx.shape[0] - 2 
        stage = make_stage(eos_data, eos_piece_boundaries, central_piece,K)
        h0, y0, dh = jax.lax.fori_loop(0, K + 1, stage, (h0, y0, dh))

        # # Integrate from innerpiece up to crust 
        # integrate_piece = make_integrate_piece(eos_data, eos_piece_boundaries)
        # initial_state = (central_piece, h0, y0, dh)
        # central_piece, h0, y0, dh = jax.lax.while_loop(cond_fun= cond_func, body_fun= integrate_piece, init_val= initial_state)

        # initial_state = (eos_data, eos_piece_boundaries, central_piece, h0, y0, dh)
        # y0, h0 = jax.lax.cond(central_piece == 1, true_integrate, false_integrate, initial_state)

        # # Run one more integration to get to the crust 
        # c_low = 0
        # c_high = start_idx[1] 

        # piece_dict = create_pieces(eos_data, c_low, c_high)
        # # piece_dict = create_pieces2(eos_data, c_low, c_high)
        # eos_dict = {
        #     "p": piece_dict["p_piece"], 
        #     "h": piece_dict["h_piece"],
        #     "e": piece_dict["e_piece"],
        #     "dloge_dlogp": piece_dict["dloge_dlogp_piece"],
        # }

        # sol = diffeqsolve(
        #     ODETerm(_tov_ode),
        #     Dopri5(scan_kind="bounded"),
        #     t0=h0, #type: ignore
        #     t1=0,
        #     dt0=dh,
        #     y0=y0,
        #     args=eos_dict,
        #     saveat=SaveAt(t1=True),
        #     stepsize_controller=PIDController(rtol=1e-5, atol=1e-6),
        #     throw=False,
        # )

        # # Extract solution values
        # # Note: diffrax always returns arrays with throw=False
        # R = sol.ys[0][-1]  # type: ignore[index]
        # M = sol.ys[1][-1]  # type: ignore[index]
        # H = sol.ys[2][-1]  # type: ignore[index]
        # b = sol.ys[3][-1]  # type: ignore[index] 
        R, M, H, b = y0

        k2 = _calc_k2(R, M, H, b)

        return TOVSolution(M=M, R=R, k2= k2)

    def get_required_parameters(self) -> list[str]:
        """
        GR pt TOV requires no additional parameters beyond EOS.

        Returns:
            list[str]: Empty list (no extra parameters)
        """
        return []
