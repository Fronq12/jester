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
from jesterTOV.tov.data_classes import EOSData
from jesterTOV.tov.gr import GRTOVSolver
from jesterTOV.tov import gr_pt_correction, gr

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
N_EOS_TARGET = 1 # we only want to make one EOS
MAX_ATTEMPTS = 500
SEED         = 42

E_SAT_FIXED = -16.0
# nbreak_fixed = 0.32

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
PC_SI        = np.logspace(np.log10(2e33), np.log10(1e35), 100)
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
    if np.any(np.diff(ps) < 0):
        print("    EOS validation failed: Pressure decreases somewhere")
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

# __Construct EOS________________________

print(f"\n[Step 1/3] Sampling {N_EOS_TARGET} valid MetaModel+CSE EOSs (this might take a while) ...")

jax_key       = jax.random.PRNGKey(SEED)
valid_params:   list[dict] = []
valid_eos_data: list       = []
n_attempts = n_no_eos = n_no_star = 0

while len(valid_params) < N_EOS_TARGET and n_attempts < MAX_ATTEMPTS: # Makes sure that we get enough EOSs within the amount of sampling attempts 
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

n_valid = len(valid_params)
print(
    f"\n  Result: {n_valid} EOSs accepted in {n_attempts} attempts "
    f"(no_eos={n_no_eos}, no_star={n_no_star})"
)

# pt_p = gr_pt_correction.find_phase_transition(eos_data.ps, eos_data.hs, eos_data.es)["p"]

import matplotlib.pyplot as plt
plt.figure()
plt.plot(eos_data.ns / jester_utils.fm_inv3_to_geometric, eos_data.cs2)
plt.grid()
plt.xlabel(r'number density ($n_{sat}$)')
plt.ylabel("sound speed (c)")
plt.savefig(f"{working_path}/figures/n_vs_soundspeed_try.pdf")
plt.close()


plt.figure()
plt.plot(eos_data.es / jester_utils.MeV_fm_inv3_to_geometric, eos_data.ps / jester_utils.MeV_fm_inv3_to_geometric)
plt.grid()
plt.xlabel(r"energy density($Mev/fm^3$)")
plt.ylabel(r"pressure ($Mev/fm^3$)")
# plt.xlim(0,1500)
# plt.ylim(0,50)

plt.savefig(f"{working_path}/figures/e_vs_p_try.pdf")

plt.close()