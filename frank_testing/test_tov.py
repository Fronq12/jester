import os
import tempfile

import jax
import jax.numpy as jnp
import lal
import lalsimulation

import numpy as np
import pandas as pd
import tqdm

from jesterTOV import utils as jester_utils
# from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model 
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_EOS_model # Including PT 

from jesterTOV.inference.base.prior import CombinePrior, UniformPrior
from jesterTOV.eos.base import Interpolate_EOS_model
from jesterTOV.tov.data_classes import EOSData
from jesterTOV.tov.gr import GRTOVSolver
# from jesterTOV.tov.gr_pt_correction import GRTOVSolver # Including PT correction 

jax.config.update("jax_enable_x64", True)
os.environ["LAL_DEBUG_LEVEL"] = "0"

# ── Configuration ─────────────────────────────────────────────────────────────

OUTDIR = os.path.join("output", "from_jester_to_lal")
working_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing"

# EOS model settings
NB_CSE         = 8
NDAT_METAMODEL = 200
NMAX_NSAT      = 25.0
CRUST_NAME     = "DH"

# Sampling settings
N_EOS_TARGET = 10 # Set ammount of EOSs
MAX_ATTEMPTS = 500
SEED         = 42

E_SAT_FIXED = -16.0
nbreak_fixed = 0.32

# PT settings 
PT_START = 0.38 #n_sat, Start of the phase transition
PT_END= 0.38 #n_sat, Initialize end of the phase transition
DSTAP = 1.5 / N_EOS_TARGET # Phase transition shift step size 

# Build combined prior using jester UniformPrior / CombinePrior
def _build_prior(nb_cse: int) -> CombinePrior:
    priors: list = [
        UniformPrior(150.0,   300.0,  ["K_sat"]),
        UniformPrior(-500.0, 1100.0,  ["Q_sat"]),
        UniformPrior(-2500.0, 1500.0, ["Z_sat"]),
        UniformPrior(28.0,    45.0,   ["E_sym"]),
        UniformPrior(10.0,   200.0,   ["L_sym"]),
        UniformPrior(-300.0,  100.0,  ["K_sym"]),
        UniformPrior(-800.0,  800.0,  ["Q_sym"]),
        UniformPrior(-2500.0, 1500.0, ["Z_sym"]),
        UniformPrior(0.16,     0.32,    ["nbreak"]), # comment out if we will pass this manually 
    ]
    for _i in range(nb_cse):
        priors.append(UniformPrior(0.0, 1.0, [f"n_CSE_{_i}_u"]))
        priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{_i}"]))
    priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{nb_cse}"]))
    return CombinePrior(priors)

PRIOR = _build_prior(NB_CSE)

# TOV settings
PC_SI        = np.logspace(np.log10(2e33), np.log10(1e35), 100) # 1.5e35 Get central pressures in SI units 
N_PC         = len(PC_SI)
M_THRESHOLD  =  0.75   # [M_sun], only keep TOV solutions above this mass
N_MIN_OK     = 5      # minimum valid TOV points per EOS to include in summary
N_INTERP     = 500    # mass-grid points for interpolated difference arrays

MIN_TABLE_ROWS = 50   # skip table if fewer rows survive sanitization

# ── Initialise models ─────────────────────────────────────────────────────────

os.makedirs(OUTDIR, exist_ok=True)

print("Building MetaModel_with_CSE_EOS_model ...")
eos_model = MetaModel_with_CSE_EOS_model(
    ndat_metamodel=NDAT_METAMODEL,
    nmax_nsat=NMAX_NSAT,
    nb_CSE=NB_CSE,
    crust_name=CRUST_NAME,
    max_nbreak_nsat=2.0,
)
solver = GRTOVSolver()
print("  model ready")

# ── Extract crust arrays (parameter-independent) ──────────────────────────────

crust_ps_geom = jnp.array(eos_model.metamodel.ps_crust) * jester_utils.MeV_fm_inv3_to_geometric
crust_es_geom = jnp.array(eos_model.metamodel.es_crust) * jester_utils.MeV_fm_inv3_to_geometric
CRUST_P_MAX   = float(crust_ps_geom.max())

print(
    f"DH crust: {len(crust_ps_geom)} pts, "
    f"logP_SI=[{jnp.log10(crust_ps_geom.min() * jester_utils.geometric_to_SI):.1f}, "
    f"{jnp.log10(CRUST_P_MAX * jester_utils.geometric_to_SI):.2f}], \n"
    # f"The DH crust reaches a max pressure of {(CRUST_P_MAX * jester_utils.geometric_to_MeV_fm_inv3):.2f} MeV fm^-3 \n"
    # f"The DH crust reaches a max pressure of {CRUST_P_MAX} in geom units, \n"
    # f"The max energy density is {float(crust_es_geom.max())} in geom units"
)


# ── Helper functions ──────────────────────────────────────────────────────────

PARAM_NAMES = PRIOR.parameter_names


def sample_params(jax_key: jax.Array) -> dict[str, float]:
    samples = PRIOR.sample(jax_key, 1)
    return {k: float(v[0]) for k, v in samples.items()}


def is_eos_valid(eos_data) -> bool:
    ps = np.array(eos_data.ps)
    es = np.array(eos_data.es)
    hs = np.array(eos_data.hs)
    if np.any(np.isnan(ps)) or np.any(np.isnan(es)) or np.any(np.isnan(hs)):
        print("    EOS validation failed: NaN values found in ps, es, or hs")
        return False
    if np.any(ps <= 0) or np.any(es <= 0):
        print("    EOS validation failed: Non-positive values found in ps or es")
        return False
    if np.any(np.diff(ps) < 0):
        print("    EOS validation failed: Pressure is decreasing somewhere")
        return False
    return True


def sanitize_and_write_table(
    path: str, ps_geom: np.ndarray, es_geom: np.ndarray
) -> tuple[int, int]:
    """
    Drop non-positive and non-monotone rows, write the .dat file.
    Returns (n_rows_written, n_dropped).
    """
    # i = jnp.where(ps_geom[1:] == ps_geom[:-1])[0][0]
    # print(i, ps_geom[i -2: i+3], es_geom[i - 2: i + 3])

    mask = (ps_geom > 0) & (es_geom > 0)
    ps, es = ps_geom[mask], es_geom[mask]
    keep  = np.ones(len(ps), dtype=bool)
    # p_max = -np.inf
    p_max = 0
    e_max = 0
    # p_max = 0

    # for i in range(len(ps)): # duuuuuudeeeee, this shit excludes  PTs!! its a strict increase but should be either increase or the same 
    #     if ps[i] > p_max: # >= to allow for pressure plateau
    #         p_max = ps[i]
    #     else:
    #         keep[i] = False

    for i in range(len(ps)):  
        strictup = (ps[i] >= p_max ) & (es[i] >= e_max)
        # is_pt = (ps[i] == p_max) & (es[i] > e_max)
        if strictup:# or is_pt:
            p_max = ps[i]
            e_max = es[i]
        else:
            keep[i] = False
    ps, es    = ps[keep], es[keep]
    n_dropped = int((~mask).sum() + (~keep).sum())

    with open(path, "w") as fp:
        fp.write("# JESTER MetaModel+CSE EOS — full DH crust fix\n")
        fp.write("# P [m^-2]  epsilon [m^-2]  (geometric units: c=G=1)\n")
        for p, e in zip(ps, es):
            fp.write(f"{p:.15e}  {e:.15e}\n")

    return len(ps), n_dropped

def solve_lalsuite(
    pc_si: float, lal_eos
) -> "tuple[float, float, float, float] | None":
    """LALSuite TOV: returns (M [M_sun], R [km], k2, Lambda) or None."""
    try:
        r_m, m_kg, k2 = lalsimulation.SimNeutronStarTOVODEIntegrate(pc_si, lal_eos)  # type: ignore
        m_geom = m_kg * lal.MRSUN_SI / lal.MSUN_SI  # type: ignore
        C      = m_geom / r_m
        mass   = m_kg / lal.MSUN_SI  # type: ignore
        radius = r_m / 1e3
        Lambda = (2.0 / 3.0) * k2 / C**5
        return (mass, radius, k2, Lambda) if mass >= M_THRESHOLD else None
    except Exception:
        print("failed to solve lal")
        return None

def solve_jester(
    pc_si: float, eos_data: EOSData
) -> "tuple[float, float, float, float] | None":
    """JESTER TOV: returns (M [M_sun], R [km], k2, Lambda) or None."""
    try:
        pc_geom = pc_si * jester_utils.pressure_SI_to_geometric
        sol     = solver.solve(eos_data, pc_geom, {})
        C       = float(sol.M / sol.R)
        k2      = float(sol.k2)
        mass    = float(sol.M / jester_utils.solar_mass_in_meter)
        radius  = float(sol.R / 1e3)
        Lambda  = (2.0 / 3.0) * k2 / C**5
        return (mass, radius, k2, Lambda) if mass >= M_THRESHOLD else None
    except Exception:
        print("failed to solv jester")
        return None


def mass_interp_diff(
    m_ref: np.ndarray, v_ref: np.ndarray,
    m_tst: np.ndarray, v_tst: np.ndarray,
    nb_points: int = N_INTERP,
) -> "tuple[np.ndarray, np.ndarray]":
    nan_arr = np.full(nb_points, float("nan"))
    if len(m_ref) < 3 or len(m_tst) < 3:
        return nan_arr.copy(), nan_arr.copy()
    m_low  = max(m_ref.min(), m_tst.min()) * 1.01
    m_high = min(m_ref.max(), m_tst.max()) * 0.99
    if m_low >= m_high:
        return nan_arr.copy(), nan_arr.copy()
    m_grid = np.linspace(m_low, m_high, nb_points)
    vl_i   = np.interp(m_grid, m_ref, v_ref)
    vj_i   = np.interp(m_grid, m_tst, v_tst)
    return m_grid, (vj_i - vl_i) / vl_i * 100.0


def mass_interpolated_rms(
    m_ref: np.ndarray, v_ref: np.ndarray,
    m_tst: np.ndarray, v_tst: np.ndarray,
) -> float:
    _, diff = mass_interp_diff(m_ref, v_ref, m_tst, v_tst)
    if np.all(np.isnan(diff)):
        return float("nan")
    return float(np.sqrt(np.nanmean(diff**2)))


def row_rms_pc_indexed(lal_row: np.ndarray, jes_row: np.ndarray) -> float:
    valid = ~(np.isnan(lal_row) | np.isnan(jes_row)) & (lal_row != 0)
    if valid.sum() < 3:
        return float("nan")
    dv = (jes_row[valid] - lal_row[valid]) / lal_row[valid] * 100.0
    return float(np.sqrt(np.mean(dv**2)))


def row_rms_mass_interp(
    lal_row: np.ndarray, jes_row: np.ndarray,
    m_lal:  np.ndarray, m_jes:  np.ndarray,
) -> float:
    ok_l = ~(np.isnan(m_lal) | np.isnan(lal_row))
    ok_j = ~(np.isnan(m_jes) | np.isnan(jes_row))
    if ok_l.sum() < 3 or ok_j.sum() < 3:
        return float("nan")
    return mass_interpolated_rms(m_lal[ok_l], lal_row[ok_l], m_jes[ok_j], jes_row[ok_j])


def read_input_eos(data):
    with open(data, 'r') as f:
        lines = f.readlines()

    eos_data = jnp.array(
        [list(map(float, x.split())) for x in lines],
        dtype = float
    )

    n = eos_data[:,1]
    p = eos_data[:,3]
    e = eos_data[:,2]

    ns, ps, hs, es, dloge_dlogps = eos_model.interpolate_eos(n= n, p= p, e= e)
    # Calculate auxiliary quantities
    dedps = es / ps * dloge_dlogps
    cs2 = 1.0 / dedps

    eos = EOSData(ns=ns, 
        ps=ps, 
        hs=hs, 
        es=es, 
        dloge_dlogps=dloge_dlogps, 
        cs2=cs2,
        mu= jnp.zeros_like(ps),
        extra_constraints= None
        )
    return eos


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

    Returns
    -------
    Dict
    "p" : phase transition pressures
    "h" : phase transition enthalpies
    "e_low" : lower energy boundary of PTs
    "e_high" : higher energy boundaries of PTs
    "delta_e" : energy jummps during PTs
    "start_idx" : start index of each PT
    "end_idx" : end index of each PT
    """
    # TODO Make it return a data type similar to EOS data, this provides easier excess 
    # We define an array that contains Trues for each index where at least one neighbor has the same pressure value 
    PT_mask = ps[1:] == ps[:-1] # TODO might need to give some range of how much we allow the pressure to differ

    difference = jnp.diff(PT_mask.astype(int), prepend= 0, 
                        #   append= 0
                          ) #all startting points will be 1 and all end points will be -1

    # Note start and end are defined going from low to high pressure 
    start_idx = jnp.where(difference == 1)[0] # find and save all indices of the PT starting locations 
    end_idx = jnp.where(difference == -1)[0] # find and save all indices of the PT end locations

    # Find the values for the pressure and enthalpy starting points 
    pt_p = ps[start_idx]
    pt_h = hs[start_idx]

    # Find the energy upper and lower boundary 
    pt_es_low = es[start_idx]
    pt_es_high = es[end_idx]

    # Calculate energy jumps at each PT
    dt_e = pt_es_high - pt_es_low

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

#problem solveing 
import subprocess, sys
def check_table_loads(table_path):
    """Try to build the LAL EOS in a child process. Returns (ok, stdout, stderr, returncode)."""
    code = (
        "import lal, lalsimulation, sys; "
        "lal.ClobberDebugLevel(lal.LALERROR | lal.LALWARNING | lal.LALINFO);"
        "eos = lalsimulation.SimNeutronStarEOSFromFile(sys.argv[1]); "
        "print('NUMBER_OF_PIECES', lalsimulation.SimNeutronStarEOSNumberPieces(eos))"
    )
    res = subprocess.run(
        ["stdbuf", "-o0", "-e0", sys.executable, "-c", code, table_path],
        capture_output=True, text=True,
    )
    return res.returncode, res.stdout, res.stderr, res.returncode

def write(path, ps, es, comment=False):
    with open(path, "w") as fp:
        if comment:
            fp.write("# test table\n")
        for p, e in zip(ps, es):
            fp.write(f"{p:.17e}  {e:.17e}\n")

def sanitize_and_write_new_format(path: str, ns_geom: np.ndarray, es_geom: np.ndarray, ps_geom: np.ndarray, hs_geom: np.ndarray, cs2:np.ndarray
)-> tuple[int, int]:  
    #convert tot right dimensions: (in order that that should be passed to file)
    ns = ns_geom * jester_utils.geometric_to_fm_inv3 #baryon density in /fm^3
    es = es_geom * jester_utils.geometric_to_MeV_fm_inv3 
    es = es / jester_utils.g_cm_inv3_to_MeV_fm_inv3 #energy density in g/cm^3
    ps = ps_geom * jester_utils.geometric_to_MeV_fm_inv3
    ps = ps / jester_utils.dyn_cm2_to_MeV_fm_inv3 # pressure in dyn/cm^2
    n_chem_pot = 1.0 #Set the chemical potentials to just 1.0 as this will probably not be needed in the solver
    e_chem_pot = 1.0
    hs = hs_geom
    lept_fract = 1.0 # Set to one same reason as above

    #mask out negative values values 
    mask = (ps > 0) & (es > 0)
    ns, ps, es, hs, cs2_new = ns[mask], ps[mask], es[mask], hs[mask], cs2[mask]

    #mask out decreases in pressure and energy density  
    keep  = np.ones(len(ps), dtype=bool)
    # p_max = -np.inf
    p_max = 0
    e_max = 0

    for i in range(len(ps)):  
        strictup = (ps[i] > p_max ) & (es[i] > e_max)
        is_pt = (ps[i] == p_max) & (es[i] > e_max)
        # cond = (ps[i] >= p_max ) & (es[i] >= e_max)
        if strictup or is_pt:
            p_max = ps[i]
            e_max = es[i]
        else:
            keep[i] = False
    ns, ps, es, hs, cs2_new = ns[keep], ps[keep], es[keep], hs[keep], cs2_new[keep]
    n_dropped = int((~mask).sum() + (~keep).sum())

    with open(path, "w") as fp:
        # fp.write("# JESTER MetaModel+CSE EOS — full DH crust fix\n")
        # fp.write("# P [m^-2]  epsilon [m^-2]  (geometric units: c=G=1)\n")
        # for n, e, p, h, c in zip(ns, es, ps, hs, cs2):
        #     fp.write(f"{n:.15e}  {e:.15e}  {p:.15e}\n")
        for j in range(len(ps)):
            fp.write(f"{j}  {ns[j]:.17e}  {es[j]:.17e}  {ps[j]:.17e}  {n_chem_pot}  {e_chem_pot}  {hs[j]:.17e}  {lept_fract}  {cs2_new[j]:.17e}\n")

    return len(ps), n_dropped

# Plotting
import matplotlib.pyplot as plt
def plot_eos(eos_data, n_valid):
    # Get means 
    ns_mean = np.mean([eos.ns for eos in eos_data], 
                       axis = 0)
    cs2_mean = np.mean([eos.cs2 for eos in eos_data], 
                       axis = 0)
    ps_mean = np.mean([eos.ps for eos in eos_data], 
                       axis = 0)
    es_mean = np.mean([eos.es for eos in eos_data], 
                       axis = 0)
    
    plt.figure()
    for i in range(n_valid):
        plt.plot(eos_data[i].ns / jester_utils.fm_inv3_to_geometric, eos_data[i].cs2, color= "y") 
    plt.plot(ns_mean / jester_utils.fm_inv3_to_geometric, cs2_mean, label= 'mean',color= 'k')
    plt.grid()
    plt.legend()
    plt.xlabel(r'number density ($n_{sat}$)')
    plt.ylabel("sound speed (c)")
    plt.savefig(f"{working_path}/figures/n_vs_soundspeed.pdf")
    plt.close()

    plt.figure()
    for i in range(n_valid):
        plt.plot(eos_data[i].es / jester_utils.MeV_fm_inv3_to_geometric, eos_data[i].ps / jester_utils.MeV_fm_inv3_to_geometric, color= "y")
    plt.plot(es_mean / jester_utils.MeV_fm_inv3_to_geometric, ps_mean / jester_utils.MeV_fm_inv3_to_geometric, label= "mean", color= "k")
    plt.legend()
    plt.grid()
    plt.xlabel(r"energy density($Mev/fm^3$)")
    plt.ylabel(r"pressure ($Mev/fm^3$)")
    # plt.xlim(0,1500)
    # plt.ylim(0,50)

    plt.savefig(f"{working_path}/figures/e_vs_p_try.pdf")
    plt.close()
    # now plot only the last 

    #now plot only the last eos 
    plt.figure()
    plt.plot(eos_data[0].ns / jester_utils.fm_inv3_to_geometric, eos_data[0].cs2, label= "first accepted EOS")
    plt.plot(eos_data[-1].ns / jester_utils.fm_inv3_to_geometric, eos_data[-1].cs2, label= "last accepted EOS", ls = "--")
    plt.grid()
    plt.legend()
    plt.xlabel(r'number density ($n_{sat}$)')
    plt.ylabel("sound speed (c)")
    plt.savefig(f"{working_path}/figures/n_vs_soundspeed_first_last_valid.pdf")
    plt.close()

def plot_p_e_DH_vs_Orig(ps, es, figname : str, pmaxplot, emaxplot):

    above   = ps > CRUST_P_MAX
    ps_full = np.concatenate([crust_ps_geom, ps[above]])
    es_full = np.concatenate([crust_es_geom, es[above]])

    keep    = np.concatenate([[True], jnp.diff(ps_full) > 0])
    ps_full = ps_full[keep]
    es_full = es_full[keep]

    # Convert geometric → nuclear units for interpolate_eos, then let it
    # handle h and dloge_dlogp (centered FD) internally.
    ps_nuclear = ps_full / jester_utils.MeV_fm_inv3_to_geometric
    es_nuclear = es_full / jester_utils.MeV_fm_inv3_to_geometric
    ns_nuclear = jnp.zeros(len(ps_full))

    DH_ns, DH_ps, DH_hs, DH_es, dloge_dlogps = eos_model.interpolate_eos(
        ns_nuclear, ps_nuclear, es_nuclear # type: ignore
    )
    plt.figure()
    plt.plot(es * jester_utils.geometric_to_MeV_fm_inv3, ps * jester_utils.geometric_to_MeV_fm_inv3, label = f"EOS with original crust")
    plt.plot(DH_es * jester_utils.geometric_to_MeV_fm_inv3, DH_ps * jester_utils.geometric_to_MeV_fm_inv3, label = f"EOS with forced DH crust", ls = "--")
    plt.legend()
    plt.xlabel(r"$MeV / fm^{-3}$")
    plt.ylabel(r"$MeV / fm^{-3}$")
    plt.xlim((0, emaxplot * jester_utils.geometric_to_MeV_fm_inv3))
    plt.ylim((0, pmaxplot * jester_utils.geometric_to_MeV_fm_inv3))
    plt.savefig(f"{working_path}/figures/DH_VS_ORIG_{figname}.pdf")
    plt.close()
# ── Step 1 — obtain EOS based on working eos by thibeau────────────────────────────────────────────────

print(f"Creating {N_EOS_TARGET} EOSs, with varying pt length")
valid_eos_data: list       = []
valid_params:   list[dict] = []
delta_ns: list             = []
PT_ps: list                = [] 

# Get EOS data from seperate eos file 
jester_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_eos.npz"
eos = np.load(jester_eos_path, 'r')

# Fill dictionary with desired eos paramers 
params = {}
eos_keys = []
for k in eos.keys():
    eos_keys.append(k)

for k in eos_keys[8:]:
    params[k] = eos[k]

data = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_1pt_no_unstable_branch.dat"
# data = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_2pt_unstable_branch.dat"
eos_data = read_input_eos(data)
valid_eos_data.append(eos_data)
valid_params.append(params)

#Save phase transition pressure 
bound_dict = find_phase_transition(eos_data.ps, eos_data.hs, eos_data.es)
NaN = float("nan")
pt_p = bound_dict["p"]
if pt_p.size == 0:
    pt_p = [NaN] # If there is no phase transition in the EOS the pressure will be set to NaN
PT_ps.append(pt_p) 

# Crust checks:
for i in range(len(pt_p)):
    if not pt_p[i] == NaN:
        print(f"the EOS has a phase transition with transition pressure {pt_p[i]}\n" 
            f"the max DH crust pressure = {CRUST_P_MAX} "
            )
above = eos_data.ps > CRUST_P_MAX
es_above = eos_data.es[above]
es_above_min = float(es_above.min())
print(f"    The max crust e is {float(crust_es_geom.max())}, \n"
      f"The min e attatched is {es_above_min}." 
      )

#Save the number density jump of the phase transition 
dn = 0
delta_ns.append(dn)

n_valid = len(valid_eos_data)

print(f"The number density jumps are of sizes: \n {delta_ns}")
print(f"Made {n_valid} valid EOSs")

# # Plot the DH comparison 
# max_pt_p = max(pt_p)
# max_pt_e = max(bound_dict["e_high"])
# plot_p_e_DH_vs_Orig(eos_data.ps, eos_data.es, f"2PT_LALeos", max_pt_p * 2, max_pt_e * 2 )

# print("checking for increaseing energy density after interpolation")
# arrays = {
#     "ns": eos_data.ns,
#     "ps": eos_data.ps,
#     "hs": eos_data.hs,
#     "es": eos_data.es,
# }

# for name, values in arrays.items():
#     x = np.asarray(values)
#     print(
#         f"{name}: shape={x.shape}, "
#         f"finite={np.all(np.isfinite(x))}, "
#         f"decreases={np.sum(np.diff(x) < 0)}, "
#         f"min={x.min()}, max={x.max()}"
#     )

# # ── Step 2 + 3 — Build tables and run cross-check ─────────────────────────────

print("\n[Step 2/3] Building fixed LALSuite tables and running TOV cross-check ...")

NaN = float("nan")
tested_idx:  list[int]        = []
lal_M_list:  list[np.ndarray] = []
lal_R_list:  list[np.ndarray] = []
lal_k2_list: list[np.ndarray] = []
lal_L_list:  list[np.ndarray] = []
jes_M_list:  list[np.ndarray] = []
jes_R_list:  list[np.ndarray] = []
jes_k2_list: list[np.ndarray] = []
jes_L_list:  list[np.ndarray] = []
central_press_list: list[np.ndarray] = []
delta_n_list: list = []
pt_p_list:    list = []
failed_table: list[int] = []
failed_tov:   list[int] = []

idx = 0


# #make actual dir 
# raw_eos = valid_eos_data[idx]
# ps_core = np.array(raw_eos.ps)
# es_core = np.array(raw_eos.es)


# # Build full table: raw DH crust + JESTER core above crust ceiling
# above   = ps_core > CRUST_P_MAX
# ps_full = ps_core #np.concatenate([crust_ps_geom, ps_core[above]])
# es_full = es_core #np.concatenate([crust_es_geom, es_core[above]])
# table_path = os.path.join(working_path, f"eos_{idx:03d}.dat")
# n_rows, n_dropped = sanitize_and_write_table(table_path, ps_full, es_full)




with tempfile.TemporaryDirectory(prefix="jester_lal_tables_") as tmpdir:
    raw_eos = valid_eos_data[idx]
    ps = np.array(raw_eos.ps)
    es = np.array(raw_eos.es)
    hs = np.array(raw_eos.hs)
    cs2 = np.array(raw_eos.cs2)
    ns = np.array(raw_eos.ns)

    # # Build full table: raw DH crust + JESTER core above crust ceiling
    # above   = ps_core > CRUST_P_MAX
    # ps_full = ps_core #np.concatenate([crust_ps_geom, ps_core[above]])
    # es_full = es_core #np.concatenate([crust_es_geom, es_core[above]])

    table_path = os.path.join(tmpdir, f"eos_{idx:03d}.dat")
    n_rows, n_dropped = sanitize_and_write_table(table_path, ps, es)
    # n_rows, n_dropped = sanitize_and_write_new_format(table_path, ns, es, ps, hs, cs2)

    print(f"number of rows droped: {n_dropped}")
    print(f"Number of rows left {n_rows}, minumium rows needed: {MIN_TABLE_ROWS}")
    if n_rows < MIN_TABLE_ROWS:
        failed_table.append(idx)

    # #check the file: 
    # d = np.loadtxt(table_path)
    # e_g = d[:, 2]; p_g = d[:, 3]; h = d[:, 6]; cs2 = d[:, 8]
    # print("rows:", len(d))
    # print("flat-p steps:", np.sum(p_g[1:] == p_g[:-1]))        
    # i = np.where(p_g[1:] == p_g[:-1])[0]
    # print("rows around PT:\n", d[i[0]-1:i[0]+3])                 
    # print("h equal across PT:", h[i[0]] == h[i[0]+1])
    # print("non-finite:", np.sum(~np.isfinite(d)))
    # print("cs2 min/max:", cs2.min(), cs2.max())
    # print("n_b strictly increasing:", np.all(np.diff(d[:, 1]) > 0))

    
    try:
        lal_eos = lalsimulation.SimNeutronStarEOSFromFile(table_path)  # type: ignore
    except Exception as e:
        failed_table.append(idx)
        print(f"failed to create LALsuite EOS")
        print(f"table path is: {table_path}")
        print(f"exception type: {type(e).__name__}")
        print(f"Exception message: {e}")

    # ok, out, err, rc = check_table_loads(table_path)
    # if not ok:
    #     failed_table.append(idx)
    #     print("failed to create LALsuite EOS")
    #     print("table path is:", table_path)
    #     print("return code:", rc)          # -11 means segfault
    #     print("stdout:", out[-2000:])
    #     print("stderr:", err[-2000:])
    #     continue                           # skip this table
    # lal_eos = lalsimulation.SimNeutronStarEOSFromFile(table_path)

    # Build JESTER EOSData from the same crust+core table, using centered FD
    # full_eos_data = build_full_eos_data(ps_core, es_core)
    full_eos_data = raw_eos

    lal_M  = np.full(N_PC, NaN)
    lal_R  = np.full(N_PC, NaN)
    lal_k2 = np.full(N_PC, NaN)
    lal_L  = np.full(N_PC, NaN)
    jes_M  = np.full(N_PC, NaN)
    jes_R  = np.full(N_PC, NaN)
    jes_k2 = np.full(N_PC, NaN)
    jes_L  = np.full(N_PC, NaN)
    central_press = np.full(N_PC, NaN)
    n_lal_ok = n_jes_ok = 0

    for j, pc_si in enumerate(PC_SI): # Call the tov solvers for a range of central pressures 
        res_l = solve_lalsuite(pc_si, lal_eos)
        if res_l is not None:
            lal_M[j], lal_R[j], lal_k2[j], lal_L[j] = res_l
            n_lal_ok += 1

        res_j = solve_jester(pc_si, full_eos_data)
        if res_j is not None:
            jes_M[j], jes_R[j], jes_k2[j], jes_L[j] = res_j
            n_jes_ok += 1
        
        central_press[j] = pc_si #save central pressures of each mass radius configuration 

    if n_lal_ok < N_MIN_OK or n_jes_ok < N_MIN_OK:
        failed_tov.append(idx)

print(f"ok jes: {n_jes_ok}, oke lal: {n_lal_ok}") 