"""
This script contains functions that can be used to sample MM + CSE and MM + PT CSE EOSs, forced to contain a desired mass. 
It contains functions that build mock EOS data sets and inference injection files. 
It contains some funcions to generate plots of the sampled EOSs.
"""

import sys
from pathlib import Path
# make shure that jester is actually found in the python path 
PROJECT_ROOT = Path(__file__).resolve().parents[2] # parents[n] should represent how manny directories jester is up. 
print(PROJECT_ROOT)
JESTER_PATH = PROJECT_ROOT / "jester"
print(JESTER_PATH)

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(JESTER_PATH))

import os

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import json

SEED = 41

import jesterTOV.utils as utils
from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_PT_EOS_model # Including PT 
from jesterTOV.tov.data_classes import EOSData
from jesterTOV.inference.base.prior import CombinePrior, UniformPrior

# from jesterTOV.tov.gr_pt_correction import GRTOVSolver
from jesterTOV.tov import gr, gr_pt
from jesterTOV.tov.data_classes import FamilyData


#_____paths__________
# jester_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_eos.npz"
# figures_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/figures"
# path_to_eos_folder = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data"
# OUTDIR = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr"

OUTDIR = Path(__file__).resolve().parent # Folder path where this script is saved 
path_to_eos_folder = f"{OUTDIR.parent}/eos_data" # Seperate EOS folder 
figures_path = os.path.join(OUTDIR,"figures") # Figures folder


# Constands 
E_SAT_FIXED = -16.0
MAX_ATTEMPTS = 500
nsat = 0.16 # nuclear saturation density in fm^-3
NBREAK = 1.5* nsat

# Mock data varable settings 
MINMASS = 0.75 # the minnimum solar mass for the mock observations 
N_EOS = 3 # the number of true different EOSs
N_MOCKDATA = 100 # the number of mock NS measurements
REQ_MASS = 2 # a mass that we want the EOS to be able to stabally reach

# EOS model settings 
# TODO This should be changed as now you use a solver that takes into account phase transitions while the solver used in inference doesn't 
    # this does not have to influence the inference results as for now we only use M R data, it is still ambiguous
solver = gr.GRTOVSolver()
solver2 = gr_pt.GRptTOVSolver()
# solver.construct_family  can be used to make M R and Lambda plots without doing this ourselves manually!!

print(f"building the EOS model")
NB_CSE         = 8
NDAT_METAMODEL = 200
NMAX_NSAT      = 25.0
eos_model_old = MetaModel_with_CSE_EOS_model(
    nmax_nsat=NMAX_NSAT,
    ndat_metamodel= NDAT_METAMODEL,
    nb_CSE= NB_CSE  
)
eos_model = MetaModel_with_CSE_PT_EOS_model(
    nmax_nsat=NMAX_NSAT,
    ndat_metamodel= NDAT_METAMODEL,
    nb_CSE= NB_CSE
    )
print(f"jitting the construction function")
construct = jax.jit(eos_model.construct_eos)
construct_old = jax.jit(eos_model_old.construct_eos)

"---------------------------------- Helper functions -----------------------------------------------"
#-------------- prior building ----------------------

#prior for jester EOS
def _build_prior(nb_cse: int)-> tuple[CombinePrior, list]: # -> CombinePrior:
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
    # priors: list = priors
    for _i in range(nb_cse):
        priors.append(UniformPrior(0.0, 1.0, [f"n_CSE_{_i}_u"]))
        priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{_i}"]))
    priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{nb_cse}"]))
    return CombinePrior(priors), priors

PRIOR, prior_list = _build_prior(NB_CSE)
#prior for Frank EOS
def _build_pt_prior(nb_cse: int)-> tuple[CombinePrior, list]:
    priors: list = [
        UniformPrior(150.0,   300.0,  ["K_sat"]),
        UniformPrior(-500.0, 1100.0,  ["Q_sat"]),
        UniformPrior(-2500.0, 1500.0, ["Z_sat"]),
        UniformPrior(28.0,    45.0,   ["E_sym"]),
        UniformPrior(10.0,   200.0,   ["L_sym"]),
        UniformPrior(-300.0,  100.0,  ["K_sym"]),
        UniformPrior(-800.0,  800.0,  ["Q_sym"]),
        UniformPrior(-2500.0, 1500.0, ["Z_sym"]),
        UniformPrior(0.16,     0.32,  ["nbreak"]), # comment out if we will pass this manually 
        UniformPrior(0.16,        0.64,   ["n_pt"]), 
        UniformPrior(0,        0.32,  ["delta_n"])
    ]
    # priors: list = pt_priors
    for _i in range(nb_cse):
        priors.append(UniformPrior(0.0, 1.0, [f"n_CSE_{_i}_u"]))
        priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{_i}"]))
    priors.append(UniformPrior(0.0, 1.0, [f"cs2_CSE_{nb_cse}"]))
    return CombinePrior(priors), priors

PRIOR_PT, pt_prior_list = _build_pt_prior(NB_CSE)

# NOTE this function is ueseful when we whan to built an eos with the same MM parameters as some imput eos:
np.random.seed(41) # for reproducibility
def build_specific_EOS(eos_path):
    "Takes any npz with EOS parameters"
    crazy_eos = np.load(eos_path, 'r')
    # Define the nuclear empirical parameters (NEPs) -- all in MeV
    params_dict = {"E_sat": crazy_eos["E_sat"], # saturation parameters
                "K_sat": crazy_eos["K_sat"],
                "Q_sat": crazy_eos["Q_sat"],
                "Z_sat": crazy_eos["Z_sat"],
                "E_sym": crazy_eos["E_sym"], # symmetry parameters
                "L_sym": crazy_eos["L_sym"],
                "K_sym": crazy_eos["K_sym"],
                "Q_sym": crazy_eos["Q_sym"],
                "Z_sym": crazy_eos["Z_sym"],
                }

    # Define the breakdown density -- this is usually between 1-2 nsat
    # nbreak = NBREAK
    params_dict["nbreak"] = crazy_eos["nbreak"]

    # Need to add the CSE gridpoints parameters
    # NOTE: the final density point is fixed to the maximum density, so we only need to add nb_CSE parameters for the n_CSE_i_u, and nb_CSE+1 parameters for the cs2_CSE_i

    # Add n_CSE_i_u parameters (uniform [0, 1])
    n_CSE_dict = {f"n_CSE_{i}_u": np.random.uniform(0.0, 1.0) for i in range(NB_CSE)}
    cs2_CSE_dict = {f"cs2_CSE_{i}": np.random.uniform(0.0, 1.0) for i in range(NB_CSE+1)}

    CSE_dict = {**n_CSE_dict, **cs2_CSE_dict}
    params_dict.update(CSE_dict)

    return params_dict

#-------------------------- Sample functions -------------------------------

def sample_params(jax_key: jax.Array) -> dict[str, float]:
    samples = PRIOR.sample(jax_key, 1)
    return {k: float(v[0]) for k, v in samples.items()}

def sample_phase_transition(jax_key: jax.Array):
    samples = PRIOR_PT.sample(jax_key, 1)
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

def has_valid_star(eos_data) -> bool:
    for pc_si in [1e34, 3e34, 8e34]:
        try:
            pc_geom = pc_si * utils.pressure_SI_to_geometric
            sol = solver.solve(eos_data, pc_geom, {})
            m = float(sol.M / utils.solar_mass_in_meter)
            if m >= 1.0 and not np.isnan(m):
                return True
        except Exception:
            continue
    return False

def has_large_star(eos_data, req_mass) -> bool:
    for pc_si in [1e34, 5e34, 1e35, 5e35]:
        try:
            pc_geom = pc_si * utils.pressure_SI_to_geometric
            sol = solver.solve(eos_data, pc_geom, {})
            m = float(sol.M / utils.solar_mass_in_meter)
            if m >= req_mass and not np.isnan(m):
                return True
        except Exception:
            continue
    return False

def sample_jester_EOS(n_samples, req_mass):
    """
    Returens lists:
    --------------
    valid params,
    n_attempts
    """

    jax_key       = jax.random.PRNGKey(SEED)
    valid_params:   list[dict] = []
    valid_eos_data: list[EOSData]  = []
    n_attempts = n_no_eos = n_no_star = no_large__star = 0
    print(f"sampling {n_samples} EOSs that accomodate stars with mass {req_mass} \n",
          f"This may take some time.....")

    while len(valid_params) < n_samples and n_attempts < MAX_ATTEMPTS: 
        jax_key, subkey = jax.random.split(jax_key)
        params = sample_params(subkey)
        n_attempts += 1

        try:
            eos_data: EOSData = construct_old({**params, "E_sat": E_SAT_FIXED})
            # eos_data = eos_model.construct_eos({**params, "E_sat": E_SAT_FIXED, "n_pt": -1, "delta_n" : -1})# type: ignore # Give prior ranges and fix E_sat and nbreak
        except Exception as e:
            print(f"  Attempt {n_attempts} failed: Failed to construct jester EOS")
            print(f"    Error: {e}")
            n_no_eos += 1
            continue

        if not is_eos_valid(eos_data):
            print(f"  Attempt {n_attempts} failed: invalid EOS")
            n_no_eos += 1
            continue

        # if not has_valid_star(eos_data):
        #     print(f"  Attempt {n_attempts} failed: no valid star found")
        #     n_no_star += 1
        #     continue
        if not has_large_star(eos_data, req_mass):
            print(f" Attempt {n_attempts} failed; no large enough star")
            no_large__star += 1
            continue
        
        valid_params.append({"E_sat": E_SAT_FIXED, **params})
        valid_eos_data.append(eos_data)

    print(f"Sampling done after {n_attempts} attempts \n",
            f"Sampled {len(valid_params)} EOSs"
            )
    return valid_eos_data, valid_params

def sample_Frank_EOS(n_samples, req_mass):
    """
    TODO 
    This funciton should sample anny amount of EOSs accomodating a required mass
    It should return a list containing the EOS data and a list containing the EOS parameters
    It should sample the pt parameters as well

    Returns:
    --------
    List of valid EOSData sets
    List of valid parameter sets
    """

    jax_key       = jax.random.PRNGKey(SEED)
    valid_params:   list[dict] = []
    valid_eos_data: list[EOSData]  = []
    n_attempts = n_no_eos = n_no_star = no_large__star = 0
    print(f"sampling {n_samples} EOSs that accomodate stars with mass {req_mass} \n",
          f"This may take some time.....")

    while len(valid_params) < n_samples and n_attempts < MAX_ATTEMPTS: 
        jax_key, subkey = jax.random.split(jax_key)
        params = sample_phase_transition(subkey)
        n_attempts += 1

        try:
            eos_data: EOSData = construct({**params, "E_sat": E_SAT_FIXED,})
            # eos_data = eos_model.construct_eos({**params, "E_sat": E_SAT_FIXED, "n_pt": -1, "delta_n" : -1})# type: ignore # Give prior ranges and fix E_sat and nbreak
        except Exception as e:
            print(f"  Attempt {n_attempts} failed: Failed to construct jester EOS")
            print(f"    Error: {e}")
            n_no_eos += 1
            continue

        if not is_eos_valid(eos_data):
            print(f"  Attempt {n_attempts} failed: invalid EOS")
            n_no_eos += 1
            continue

        # if not has_valid_star(eos_data):
        #     print(f"  Attempt {n_attempts} failed: no valid star found")
        #     n_no_star += 1
        #     continue
        if not has_large_star(eos_data, req_mass):
            print(f" Attempt {n_attempts} failed; no large enough star")
            no_large__star += 1
            continue
        
        valid_params.append({"E_sat": E_SAT_FIXED, **params})
        valid_eos_data.append(eos_data)

    print(f"Sampling done after {n_attempts} attempts \n",
            f"Sampled {len(valid_params)} EOSs"
            )
    return valid_eos_data, valid_params
#---------------------------------------

#---------------- copmare corrected solver and og solver -------------------------------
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
        # cs2 = jnp.zeros_like(ps),
        mu= jnp.zeros_like(ps),
        extra_constraints= None
        )
    return eos
def compare_solvers(eos_data,
                    add_path: str = ""):
    print(f"Building a fammily of neutron stars from the eos for two differnet solvers....")
    sol1: FamilyData = solver.construct_family(eos_data, 200, 1.0) #OG solver
    sol2: FamilyData = solver2.construct_family(eos_data, 200, 1.0) # corrected solver
    masses_1, radii_1, Lambdas_1 = sol1.masses, sol1.radii, sol1.lambdas # OG solver
    masses_2, radii_2, Lambdas_2 = sol2.masses, sol2.radii, sol2.lambdas #corrected solver

    m_min  = 0.5 
    mask = masses_1 > m_min

    masses_1 = masses_1[mask]
    masses_2 = masses_2[mask]

    radii_1 = radii_1[mask]
    radii_2 = radii_2[mask]

    if not os.path.exists(figures_path):
        os.makedirs(figures_path)

    plt.figure()
    plt.plot(radii_1, masses_1, label = "original solver")
    plt.plot(radii_2, masses_2, label = "corrected solver", ls= "--")
    plt.legend()
    plt.xlabel(r"$R$ [km]")
    plt.ylabel(r"$M$ [$M_\odot$]")
    plt.savefig(f"{figures_path}/compare_M_R{add_path}.pdf")
    plt.close()
    print(f"DONE")
    return 

#------------------------- plot functions -----------------

def get_nTOV(eos_data: EOSData):
    sol: FamilyData = solver.construct_family(eos_data, 200, 1.0)
    M, log10_pc, R, Lambdas = sol.masses, sol.log10pcs, sol.radii, sol.lambdas
    tov_idx = jnp.nanargmax(M)
    max_log10_pc = log10_pc[tov_idx]
    pc_max = 10**max_log10_pc


    ps, ns = eos_data.ps, eos_data.ns

    n_TOV = utils.interp_in_logspace(pc_max, ps, ns)
    return pc_max, n_TOV, M, R, Lambdas

def make_subplots_microscopic(eos_data, 
                              add_path: str = ""):
    ns, es, ps, cs2 = eos_data.ns, eos_data.es, eos_data.ps, eos_data.cs2
    plt.subplots(nrows = 2, ncols = 2, figsize = (12, 10))

    # For the plot, let's make some conversions to more common units
    ns_plots = ns / utils.fm_inv3_to_geometric / nsat
    es_plots = es / utils.MeV_fm_inv3_to_geometric
    ps_plots = ps / utils.MeV_fm_inv3_to_geometric


    p_max, n_TOV,  M, R, Lambdas = get_nTOV(eos_data) 
    n_TOV = n_TOV / utils.fm_inv3_to_geometric / nsat
    n_max = 6 #nsat
    cond = ns_plots <= n_max
    ns_plots = ns_plots[cond]
    es_plots = es_plots[cond]
    ps_plots = ps_plots[cond]
    cs2 = cs2[cond]
    if not os.path.exists(figures_path):
        os.makedirs(figures_path)
    # p(n)
    plt.subplot(221)
    plt.plot(ns_plots, ps_plots)
    # plt.axvline(n_TOV, color= "b", ls= "--")
    plt.xlabel(r"$n$ [$n_{\rm{sat}}$]")
    plt.ylabel(r"$p$ [MeV/fm$^3$]")

    # e(n)
    plt.subplot(222)
    plt.plot(ns_plots, es_plots)
    # plt.axvline(n_TOV, color= "b", ls= "--")
    plt.xlabel(r"$n$ [$n_{\rm{sat}}$]")
    plt.ylabel(r"$e$ [MeV/fm$^3$]")

    # cs2(n)
    plt.subplot(223)
    plt.plot(ns_plots, cs2)
    # plt.axvline(n_TOV, color= "b", ls= "--")
    plt.xlabel(r"$n$ [$n_{\rm{sat}}$]")
    plt.ylabel(r"$c_s^2$")
    plt.axvline(0.5, color = "red", label = "Crust-core transition")
    # plt.axvline(NBREAK / nsat, color = "black", label = r"$n_{\rm{break}}$")
    plt.legend()

    # p(e)
    plt.subplot(224)
    plt.plot(es_plots, ps_plots)
    plt.xlabel(r"$e$ [MeV/fm$^3$]")
    plt.ylabel(r"$p$ [MeV/fm$^3$]")
    plt.tight_layout()
    plt.savefig(f"{figures_path}/P_e_n_cs2{add_path}.pdf")
    plt.close()

def make_MR_ML_Plot(eos_data, 
                    add_path: str = ""):
    sol: FamilyData = solver.construct_family(eos_data, 200, 1.0)
    masses, radii, Lambdas = sol.masses, sol.radii, sol.lambdas
    # Limit masses to be above certain mass to make plot prettier
    m_min = 0.5
    mask = masses > m_min
    masses = masses[mask]
    radii = radii[mask]
    Lambdas = Lambdas[mask]

    if not os.path.exists(figures_path):
        os.makedirs(figures_path)
    # M(R) plot
    plt.subplot(121)
    plt.plot(radii, masses)
    plt.xlabel(r"$R$ [km]")
    plt.ylabel(r"$M$ [$M_\odot$]")

    # Lambda(R) plot
    plt.subplot(122)
    plt.plot(masses, Lambdas)
    plt.xlabel(r"$M$ [$M_\odot$]")
    plt.ylabel(r"$\Lambda$")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(f"{figures_path}/M_R_Λ{add_path}.pdf")
    plt.close()

    print(f"mass radius plot saved to {figures_path}/M_R_Λ{add_path}.pdf")
    print(f"the max mass is {np.max(masses)}")


#----------------- injection file functions --------------------
def make_injection_npz(
        eos_data: EOSData, 
        params: dict, 
        folder_path: str, 
        add_path: str = ""
        ):
    # sol: FamilyData = solver.construct_family(eos_data, 200, 1.0)
    # M, R, Lambdas = sol.masses, sol.radii, sol.lambdas
    pc_TOV, n_TOV, M, R, Lambdas = get_nTOV(eos_data)
    ns, es, ps, cs2 = eos_data.ns, eos_data.es, eos_data.ps, eos_data.cs2

    n_TOV = n_TOV / utils.fm_inv3_to_geometric # TOV density in geometric units 

    # cond = ("n_pt" in params.keys()) & ("delta_n" in params.keys()) 
    # if cond: 
    #     print("saveing npz includeing pt parameters")
    # else: 
    #     print("saveing npz wihtout pt parameters")

    np.savez(
        f"{folder_path}/injection{add_path}.npz",
        masses_EOS = M,
        radii_EOS = R,
        n = ns, 
        p = ps, 
        e = es, 
        cs2 = cs2,
        Lambdas_EOS = Lambdas, 
        n_TOV = n_TOV,
        **params # ** umpacs the dictionary
    )


    return M, R
def make_json_config(mass, radius, folder_path: str, add_path: str, N: int):

    mass_eos = mass
    radii_eos = radius
    maxmass = np.max(mass_eos)

    mock_masses = np.linspace(MINMASS, maxmass, N)
    mock_radii = np.zeros(N)

    for i in range(N):
        mock_radii[i] = np.interp(mock_masses[i], mass_eos, radii_eos) # Interpolate to obtain radii corresponding to the mass 

    ## Build configuration 
    config = []
    for i in range(N):
        dict = {
            "name": f"set {i}",
            "mean_mass": mock_masses[i],
            "mean_radius": mock_radii[i],
            "std_mass": 0.1,
            "std_radius": 0.1,
            "correlation": 0.0
        }
        config.append(dict)
    # print(config)

    ## Save configuration as json file, use indent to make it more easy to read
    file_path = f"{folder_path}/mock_MR{add_path}.json" #os.path.join(folder_path, add_path)
    with open(file_path, "w") as f:
        json.dump(config,f, indent= 4)

# make yaml file NOTE this will need tweeking to optimize inference speed
def make_yaml_file(folder_path: str, add_path: str, json_direction: str, npz_direction: str, nb_cse: int):

    save_path = f"{folder_path}/config{add_path}.yaml"
    with open(save_path, "w") as f:
        f.write(f"""seed: 42
dry_run: false
validate_only: false

eos:
    type: metamodel_cse_pt
    ndat_metamodel: 100
    nmax_nsat: 25.0
    nb_CSE: {nb_cse}
    crust_name: DH

tov:
    type: gr_pt
    min_nsat_TOV: 0.75
    ndat_TOV: 100
    nb_masses: 100

prior:
    specification_file: prior.prior

likelihoods:
    - type: constraints_eos
      enabled: true
    - type: mock_mr
      enabled: true
      json_file: ./{json_direction}/mock_MR{add_path}.json
      N_masses_evaluation: 200
      N_masses_batch_size: 200
      seed: 42
    - type: radio
      enabled: true
      pulsars:
        - name: J1614-2230
          mass_mean: 1.937
          mass_std: 0.014
        - name: J0740+6620
          mass_mean: 2.08
          mass_std: 0.07

sampler:
    type: smc-rw
    n_particles: 2000
    n_mcmc_steps: 10
    target_ess: 0.9
    random_walk_sigma: 0.1
    output_dir: ./outdirs/outdir{add_path}/

postprocessing:
    enabled: true
    make_cornerplot: true
    make_massradius: true
    make_pressuredensity: true
    make_histograms: true
    injection_eos_path: ./{npz_direction}/injection{add_path}.npz
"""
        )
    return 


def make_prior_file(folder_path: str, foreground = False):
    save_path = f"{folder_path}/prior.prior"
    if foreground:
        pt_priors = pt_prior_list
        with open(save_path, "w") as f:
            f.write(f"""E_sat = UniformPrior(-16.1, -15.9, parameter_names=["E_sat"])
K_sat = {pt_priors[0]}
Q_sat = {pt_priors[1]}
Z_sat = {pt_priors[2]}
E_sym = {pt_priors[3]}
L_sym = {pt_priors[4]}
K_sym = {pt_priors[5]}
Q_sym = {pt_priors[6]}
Z_sym = {pt_priors[7]}
nbreak = {pt_priors[8]}
n_pt = {pt_priors[9]}
delta_n = {pt_priors[10]}            
            """
            )
    else:
        priors = prior_list
        with open(save_path, "w") as f:
            f.write(f"""E_sat = UniformPrior(-16.1, -15.9, parameter_names=["E_sat"])
K_sat = {priors[0]}
Q_sat = {priors[1]}
Z_sat = {priors[2]}
E_sym = {priors[3]}
L_sym = {priors[4]}
K_sym = {priors[5]}
Q_sym = {priors[6]}
Z_sym = {priors[7]}
nbreak = {priors[8]}          
            """
            )
    return

"-----Generate injection EOS fodlers and files-----"
def construct_eos_pair(npt: float, delta_n: float, make_plots = True, acc_mass= 2):
    """
    Function to generate an EOS pair with the same MM but different cse and pt paramerters
    """

    print("sampling EOS")
    valid_eos_data, valid_params = sample_jester_EOS(n_samples= 1, req_mass= acc_mass) # Sampling a jester EOS containing atleast a mass of acc_mass
    params_dict = valid_params[0]

    # for key in params_dict.keys():
    #     print(key)
    print("nbreak is",params_dict["nbreak"] / nsat)

    eos_no_pt = valid_eos_data[0]
    eos_1_pt: EOSData = construct({**params_dict, "n_pt": npt, "delta_n": delta_n})

    if not os.path.exists(path_to_eos_folder):
        os.makedirs(path_to_eos_folder)

    make_injection_npz(eos_no_pt, params= params_dict, folder_path= path_to_eos_folder, add_path= "_noPT")
    make_injection_npz(eos_1_pt, params= {**params_dict, "n_pt": npt, "delta_n": delta_n}, folder_path= path_to_eos_folder, add_path= "_1PT")
    if make_plots:
        make_MR_ML_Plot(eos_no_pt, "_no_PT")
        make_MR_ML_Plot(eos_1_pt, "_1PT")
        make_subplots_microscopic(eos_1_pt,"_1PT")
        make_subplots_microscopic(eos_no_pt, "_noPT")

    return

def make_production_files(n_samples: int, injection_folder: str, req_mass: int, foreground= False, n_detections: int = N_MOCKDATA):
    """
    TODO: update this exlpanation
    This funciton should take as input:
        if it is foreground or background
        how manny data sets are needed 
        a folder path 
    Should return
        A folder with injection eoss
        A folder with json files 
        The used file paths 
    """

    #make injection folder path:
    folder_inj = os.path.join(OUTDIR, injection_folder, "injections")
    if not os.path.exists(folder_inj):
        os.makedirs(folder_inj)
    #make json folder path 
    folder_json = os.path.join(OUTDIR, injection_folder, "json_files")
    if not os.path.exists(folder_json):
        os.makedirs(folder_json)

    big_folder = os.path.join(OUTDIR, injection_folder) #folder containing all injection folders 

    # Generate injection files
    if foreground:
        eos_list, param_list = sample_Frank_EOS(n_samples, req_mass)
        nb_cse = NB_CSE - 1 
    else:
        eos_list, param_list = sample_jester_EOS(n_samples, req_mass)
        nb_cse = NB_CSE

    n_data = len(eos_list)
    for i in range(n_data):
        eos_data = eos_list[0]
        params = param_list[0]
        mass, radius = make_injection_npz(eos_data, params, folder_path= folder_inj, add_path=f"_{i}")
        make_json_config(mass, radius, folder_path= folder_json, add_path= f"_{i}", N= n_detections)
        make_yaml_file(folder_path= big_folder, add_path= f"_{i}", json_direction= "json_files", npz_direction= "injections", nb_cse= nb_cse)

    make_prior_file(folder_path= big_folder, foreground= foreground)
    print(f"saved {n_data} mock data sets \n"
          f"saved the npz files to {folder_inj} \n"
          f"saved the jsnon files to {folder_json}")
    return 

make_production_files(n_samples= N_EOS, injection_folder= "foreground", req_mass= REQ_MASS, foreground= True) # make foreground files

make_production_files(n_samples= N_EOS, injection_folder= "background", req_mass= REQ_MASS, foreground= False) # make background files 

#-----------Do some testeing-----------------------

# construct_eos_pair(1.5*nsat, nsat)

# # params_dict = build_specific_EOS(crazy_eos) # Generateing one spesific EOS data set 
# print("sampling EOS")
# valid_eos_data, valid_params, n_attempts = sample_jester_EOS(n_samples= 1, req_mass= 2) # Sampling a jester EOS containing a certain mass 
# params_dict = valid_params[0]

# # for key in params_dict.keys():
# #     print(key)
# print("nbreak is",params_dict["nbreak"] / nsat)

# eos_no_pt: EOSData = construct({**params_dict, "n_pt": 1.5*nsat, "delta_n" : 0.01}) # Pass None to not force a phase transition 
# # eos_1_pt: EOSData = construct({**params_dict, 
# #                                "n_pt": 1.5* nsat, 
# #                                "delta_n": 1*nsat
# #                                }
# #                              )

# make_injection_npz(eos_no_pt, params = params_dict, add_path= "_noPT")
# # make_injection_npz(eos_1_pt, params= params_dict, add_path= "_1PT", dn = 1*nsat, npt= 1.5*nsat)
# # make_MR_ML_Plot(eos_no_pt, "_no_PT")
# # make_MR_ML_Plot(eos_1_pt, "_1PT")
# # make_subplots_microscopic(eos_1_pt,"_1PT")

# sol: FamilyData = solver.construct_family(eos_1_pt, 500, 1.0)
# masses = sol.masses
# print(np.max(masses))

# print("testing if jit compatible")
# f = jax.jit(eos_model.construct_eos)
# eos_1_pt: EOSData = f(params_dict, 
#                       2.5*nsat, 2.5*nsat
#                       )
# print("test complete, if no errors we good")
# lal_data_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_1pt_no_unstable_branch.dat"
# eos_data = read_input_eos(lal_data_1pt)
# make_subplots_microscopic(eos_data, "_lal_1pt")
