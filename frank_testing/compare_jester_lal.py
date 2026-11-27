"""
from_jester_to_lal.py — Cross-check TOV solutions on JESTER MetaModel+CSE EOSs against the LALSuite TOV solver.

Pipeline:
  Step 1 — Sample N valid MetaModel+CSE EOS parameter sets
  Step 2 — Build LALSuite-compatible tables (full DH crust prepended to core)
  Step 3 — Run both JESTER and LALSuite TOV solvers over a dense pressure grid
  Step 4 — Compute relative differences, print summary, save results

"""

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
from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model 
# from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_EOS_model # Including PT 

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
N_EOS_TARGET = 50 # Set ammount of EOSs
MAX_ATTEMPTS = 500
SEED         = 42

E_SAT_FIXED = -16.0
nbreak_fixed = 0.32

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
PC_SI        = np.logspace(np.log10(2e32), np.log10(1.5e35), 100) #Get central pressures in SI units 
N_PC         = len(PC_SI)
M_THRESHOLD  = 0.75   # [M_sun], only keep TOV solutions above this mass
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
    f"{jnp.log10(CRUST_P_MAX * jester_utils.geometric_to_SI):.2f}]"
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
    if np.any(np.diff(ps) <= 0):
        print("    EOS validation failed: Pressure is decreasing somewhere")
        return False
    return True


def has_valid_star(eos_data) -> bool:
    for pc_si in [1e34, 3e34, 8e34]:
        try:
            pc_geom = pc_si * jester_utils.pressure_SI_to_geometric
            sol = solver.solve(eos_data, pc_geom, {})
            m = float(sol.M / jester_utils.solar_mass_in_meter)
            if m >= 1.0 and not np.isnan(m):
                return True
        except Exception:
            continue
    return False


def build_full_eos_data(ps_core: np.ndarray, es_core: np.ndarray) -> EOSData:
    """
    Build an EOSData from JESTER core arrays by prepending the raw DH crust.

    Uses the fine-sampled DH crust table for accurate low-pressure coverage.
    Delegates h and dloge_dlogp computation to JESTER's own interpolate_eos,
    which applies centered finite differences.
    """
    above   = ps_core > CRUST_P_MAX
    ps_full = np.concatenate([crust_ps_geom, ps_core[above]])
    es_full = np.concatenate([crust_es_geom, es_core[above]])

    keep    = np.concatenate([[True], jnp.diff(ps_full) > 0])
    ps_full = ps_full[keep]
    es_full = es_full[keep]

    # Convert geometric → nuclear units for interpolate_eos, then let it
    # handle h and dloge_dlogp (centered FD) internally.
    ps_nuclear = ps_full / jester_utils.MeV_fm_inv3_to_geometric
    es_nuclear = es_full / jester_utils.MeV_fm_inv3_to_geometric
    ns_nuclear = jnp.zeros(len(ps_full))

    ns, ps, hs, es, dloge_dlogps = eos_model.interpolate_eos(
        ns_nuclear, ps_nuclear, es_nuclear # type: ignore
    )
    return EOSData(ns=ns, ps=ps, hs=hs, es=es, dloge_dlogps=dloge_dlogps,
                   cs2=jnp.zeros(len(ps)))


def sanitize_and_write_table(
    path: str, ps_geom: np.ndarray, es_geom: np.ndarray
) -> tuple[int, int]:
    """
    Drop non-positive and non-monotone rows, write the .dat file.
    Returns (n_rows_written, n_dropped).
    """
    mask = (ps_geom > 0) & (es_geom > 0)
    ps, es = ps_geom[mask], es_geom[mask]
    keep  = np.ones(len(ps), dtype=bool)
    p_max = -np.inf
    for i in range(len(ps)):
        if ps[i] > p_max:
            p_max = ps[i]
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

    ns, ps, hs, es, dloge_dlogps = Interpolate_EOS_model.interpolate_eos(self=None, 
                                                                     n= n,
                                                                     p= p,
                                                                     e= e)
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

#extra plot funct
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
    plt.plot(eos_data[0].ns / jester_utils.fm_inv3_to_geometric, eos_data[0].cs2, label= "first axcepted EOS")
    plt.plot(eos_data[-1].ns / jester_utils.fm_inv3_to_geometric, eos_data[-1].cs2, label= "last axcepted EOS")
    plt.grid()
    plt.legend()
    plt.xlabel(r'number density ($n_{sat}$)')
    plt.ylabel("sound speed (c)")
    plt.savefig(f"{working_path}/figures/n_vs_soundspeed_first_last_valid.pdf")
    plt.close()


# ── Step 1 — Sample valid EOSs ────────────────────────────────────────────────
# TODO Set some CSE grid points to zero to obtain phase transition 

print(f"\n[Step 1/3] Sampling {N_EOS_TARGET} valid MetaModel+CSE EOSs (this might take a while) ...")

jax_key       = jax.random.PRNGKey(SEED)
valid_params:   list[dict] = []
valid_eos_data: list       = []
n_attempts = n_no_eos = n_no_star = 0

while len(valid_params) < N_EOS_TARGET and n_attempts < MAX_ATTEMPTS: # Makes sure that we get enough eoss whitin the amount of sampling attempts 
    jax_key, subkey = jax.random.split(jax_key)
    params = sample_params(subkey)
    n_attempts += 1

    try:
        eos_data = eos_model.construct_eos({**params, "E_sat": E_SAT_FIXED}) # Give prior ranges and fix E_sat and nbreak
    except Exception as e:
        print(f"  Attempt {n_attempts} failed: Failed to construct jester EOS")
        print(f"    Error: {e}")
        n_no_eos += 1
        continue

    if not is_eos_valid(eos_data):
        print(f"  Attempt {n_attempts} failed: invalid EOS")
        n_no_eos += 1
        continue

    if not has_valid_star(eos_data):
        print(f"  Attempt {n_attempts} failed: no valid star found")
        n_no_star += 1
        continue

    valid_params.append(params)
    valid_eos_data.append(eos_data)

# Get EOS data from seperate eos file 
# data = "frank_testing/eos_data/eos_1pt_no_unstable_branch.dat"
# data = "frank_testing/eos_data/eos_2pt_unstable_branch.dat" # 2 PT and unstable branch 
# data = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/SLY4.dat"
# eos_data = read_input_eos(data)
# valid_eos_data.append(eos_data)
# n_valid = len(valid_eos_data)

n_valid = len(valid_params)

print(
    f"\n  Result: {n_valid} EOSs accepted in {n_attempts} attempts "
    f"(no_eos={n_no_eos}, no_star={n_no_star})"
)

# plot_eos(eos_data= valid_eos_data, n_valid= n_valid)

# ── Step 2 + 3 — Build tables and run cross-check ─────────────────────────────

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
failed_table: list[int] = []
failed_tov:   list[int] = []

with tempfile.TemporaryDirectory(prefix="jester_lal_tables_") as tmpdir:
    for idx in tqdm.tqdm(range(n_valid)):
        raw_eos = valid_eos_data[idx]
        ps_core = np.array(raw_eos.ps)
        es_core = np.array(raw_eos.es)

        # Build full table: raw DH crust + JESTER core above crust ceiling
        above   = ps_core > CRUST_P_MAX
        ps_full = np.concatenate([crust_ps_geom, ps_core[above]])
        es_full = np.concatenate([crust_es_geom, es_core[above]])

        table_path = os.path.join(tmpdir, f"eos_{idx:03d}.dat")
        n_rows, n_dropped = sanitize_and_write_table(table_path, ps_full, es_full)

        if n_rows < MIN_TABLE_ROWS:
            failed_table.append(idx)
            continue

        try:
            lal_eos = lalsimulation.SimNeutronStarEOSFromFile(table_path)  # type: ignore
        except Exception:
            failed_table.append(idx)
            continue

        # Build JESTER EOSData from the same crust+core table, using centered FD
        full_eos_data = build_full_eos_data(ps_core, es_core)

        lal_M  = np.full(N_PC, NaN)
        lal_R  = np.full(N_PC, NaN)
        lal_k2 = np.full(N_PC, NaN)
        lal_L  = np.full(N_PC, NaN)
        jes_M  = np.full(N_PC, NaN)
        jes_R  = np.full(N_PC, NaN)
        jes_k2 = np.full(N_PC, NaN)
        jes_L  = np.full(N_PC, NaN)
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

        if n_lal_ok < N_MIN_OK or n_jes_ok < N_MIN_OK:
            failed_tov.append(idx)
            continue

        tested_idx.append(idx)
        lal_M_list.append(lal_M)
        lal_R_list.append(lal_R)
        lal_k2_list.append(lal_k2)
        lal_L_list.append(lal_L)
        jes_M_list.append(jes_M)
        jes_R_list.append(jes_R)
        jes_k2_list.append(jes_k2)
        jes_L_list.append(jes_L)

# ── Step 4 — Compute differences and save ────────────────────────────────────

N_TESTED   = len(tested_idx)
lal_M_arr  = np.array(lal_M_list)
lal_R_arr  = np.array(lal_R_list)
lal_k2_arr = np.array(lal_k2_list)
lal_L_arr  = np.array(lal_L_list)
jes_M_arr  = np.array(jes_M_list)
jes_R_arr  = np.array(jes_R_list)
jes_k2_arr = np.array(jes_k2_list)
jes_L_arr  = np.array(jes_L_list)

diff_m_R_list    = []
diff_pct_R_list  = []
diff_m_k2_list   = []
diff_pct_k2_list = []
diff_m_L_list    = []
diff_pct_L_list  = []

for i in range(N_TESTED):
    ml  = lal_M_arr[i]
    rl  = lal_R_arr[i]
    k2l = lal_k2_arr[i]
    Ll  = lal_L_arr[i]
    mj  = jes_M_arr[i]
    rj  = jes_R_arr[i]
    k2j = jes_k2_arr[i]
    Lj  = jes_L_arr[i]

    ok_lr  = ~(np.isnan(ml) | np.isnan(rl))
    ok_lk2 = ~(np.isnan(ml) | np.isnan(k2l))
    ok_lL  = ~(np.isnan(ml) | np.isnan(Ll))
    ok_jr  = ~(np.isnan(mj) | np.isnan(rj))
    ok_jk2 = ~(np.isnan(mj) | np.isnan(k2j))
    ok_jL  = ~(np.isnan(mj) | np.isnan(Lj))

    m_r,  dr  = mass_interp_diff(ml[ok_lr],  rl[ok_lr],   mj[ok_jr],  rj[ok_jr])
    m_k2, dk2 = mass_interp_diff(ml[ok_lk2], k2l[ok_lk2], mj[ok_jk2], k2j[ok_jk2])
    m_L,  dL  = mass_interp_diff(ml[ok_lL],  Ll[ok_lL],   mj[ok_jL],  Lj[ok_jL])

    diff_m_R_list.append(m_r)
    diff_pct_R_list.append(dr)
    diff_m_k2_list.append(m_k2)
    diff_pct_k2_list.append(dk2)
    diff_m_L_list.append(m_L)
    diff_pct_L_list.append(dL)

print(f"\n[Step 3/3] Saving results ({N_TESTED} EOSs) → {OUTDIR}")

npz_path = os.path.join(OUTDIR, "from_jester_to_lal_raw.npz")
np.savez(
    npz_path,
    n_eos_sampled   = int(n_valid),
    n_tested        = int(N_TESTED),
    n_interp        = int(N_INTERP),
    pc_si           = PC_SI,
    tested_idx      = np.array(tested_idx),
    failed_table    = np.array(failed_table),
    failed_tov      = np.array(failed_tov),
    param_names     = np.array(PARAM_NAMES),
    params          = np.array([[p[k] for k in PARAM_NAMES] for p in valid_params]),
    lal_M           = lal_M_arr,    lal_R       = lal_R_arr,
    lal_k2          = lal_k2_arr,   lal_Lambda  = lal_L_arr,
    jes_M           = jes_M_arr,    jes_R       = jes_R_arr,
    jes_k2          = jes_k2_arr,   jes_Lambda  = jes_L_arr,
    diff_m_R        = np.array(diff_m_R_list),    diff_pct_R   = np.array(diff_pct_R_list),
    diff_m_k2       = np.array(diff_m_k2_list),   diff_pct_k2  = np.array(diff_pct_k2_list),
    diff_m_L        = np.array(diff_m_L_list),    diff_pct_L   = np.array(diff_pct_L_list),
)
print(f"  NPZ saved to {npz_path}")
print(f" Tested_idx = {tested_idx}")

summary_rows = []
for i, idx in enumerate(tested_idx):
    ml  = lal_M_arr[i]
    rl  = lal_R_arr[i]
    k2l = lal_k2_arr[i]
    Ll  = lal_L_arr[i]
    mj  = jes_M_arr[i]
    rj  = jes_R_arr[i]
    k2j = jes_k2_arr[i]
    Lj  = jes_L_arr[i]
    summary_rows.append({
        "eos_idx":                   idx,
        "rms_M_%":                   row_rms_pc_indexed(ml, mj),
        "rms_R_%":                   row_rms_pc_indexed(rl, rj),
        "rms_k2_%":                  row_rms_pc_indexed(k2l, k2j),
        "rms_Lambda_%":              row_rms_pc_indexed(Ll, Lj),
        "rms_Lambda_mass_interp_%":  row_rms_mass_interp(Ll, Lj, ml, mj),
        "nbreak":                    valid_params[idx]["nbreak"],
    })

df = pd.DataFrame(summary_rows)
csv_path = os.path.join(OUTDIR, "from_jester_to_lal_summary.csv")
df.to_csv(csv_path, index=False, float_format="%.6f")

# ── Print summary ─────────────────────────────────────────────────────────────

lam_rms = df["rms_Lambda_%"].dropna()
k2_rms  = df["rms_k2_%"].dropna()

print("\n" + "=" * 70)
print("RESULTS SUMMARY — JESTER MetaModel+CSE  vs  LALSuite TOV")
print("=" * 70)
print(f"  EOSs sampled        : {n_valid}")
print(f"  Successfully tested : {N_TESTED}")
print(f"  Failed (table)      : {len(failed_table)}")
print(f"  Failed (TOV)        : {len(failed_tov)}")

for vals, lbl in [(lam_rms, "Lambda RMS (%)"), (k2_rms, "k2 RMS (%)")]:
    if len(vals) == 0:
        continue
    best_idx  = df.loc[vals.idxmin(), "eos_idx"]
    worst_idx = df.loc[vals.idxmax(), "eos_idx"]
    print(f"\n  {lbl}:")
    print(f"    Mean   : {vals.mean():.3f}%")
    print(f"    Median : {vals.median():.3f}%")
    print(f"    Best   : {vals.min():.4f}%  (EOS {best_idx})")
    print(f"    Worst  : {vals.max():.3f}%  (EOS {worst_idx})")
