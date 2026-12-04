import numpy as np
np.random.seed(41) # for reproducibility
import matplotlib.pyplot as plt
import jesterTOV.utils as utils
import jax
import jax.numpy as jnp
SEED = 41

from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_PT_EOS_model # Including PT 
from jesterTOV.tov.data_classes import EOSData
from jesterTOV.inference.base.prior import CombinePrior, UniformPrior

# from jesterTOV.tov.gr_pt_correction import GRTOVSolver
from jesterTOV.tov import gr, gr_pt
from jesterTOV.tov.data_classes import FamilyData

#_____paths__________
jester_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_eos.npz"
figures_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/figures"
path_to_eos_folder = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data"



# Constands 
E_SAT_FIXED = -16.0
MAX_ATTEMPTS = 500
nsat = 0.16 # nuclear saturation density in fm^-3
NBREAK = 1.5* nsat

# EOS model settings 
crazy_eos = np.load(jester_eos_path, 'r')
solver = gr_pt.GRptTOVSolver()
solver2 = gr.GRTOVSolver()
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

#TODO just incorporate the EOS sampleing as did before.
#----- prior building-----------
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


def build_specific_EOS(crazy_eos):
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
    nbreak = NBREAK
    params_dict["nbreak"] = nbreak

    # Need to add the CSE gridpoints parameters
    # NOTE: the final density point is fixed to the maximum density, so we only need to add nb_CSE parameters for the n_CSE_i_u, and nb_CSE+1 parameters for the cs2_CSE_i

    # Add n_CSE_i_u parameters (uniform [0, 1])
    n_CSE_dict = {f"n_CSE_{i}_u": np.random.uniform(0.0, 1.0) for i in range(NB_CSE)}
    cs2_CSE_dict = {f"cs2_CSE_{i}": np.random.uniform(0.0, 1.0) for i in range(NB_CSE+1)}

    CSE_dict = {**n_CSE_dict, **cs2_CSE_dict}
    params_dict.update(CSE_dict)

    return params_dict

#-----Sample functions--------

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
    for pc_si in [1e35, 3e35, 8e35]:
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

        if not has_valid_star(eos_data):
            print(f"  Attempt {n_attempts} failed: no valid star found")
            n_no_star += 1
            continue
        if not has_large_star(eos_data, req_mass):
            print(f" Attempt {n_attempts} failed; no large enough star")
            no_large__star += 1
            continue
        
        valid_params.append({"E_sat": E_SAT_FIXED, **params})
        valid_eos_data.append(eos_data)

        print(f"Sampling done after {n_attempts} attempts \n",
              f"Sampled {len(valid_params)} EOSs"
              )
    return valid_eos_data, valid_params, n_attempts

def sample_Frank_EOS():
    """
    TODO
    This funciton should sample anny amount of EOSs accomodating a required mass
    It should return a list containing the EOS data and a list containing the EOS parameters
    """
    return 
#---------------------------------------


#----------copmare corrected solver and og solver------------------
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
#------------------------------------------------------------------

#--------plot functions-------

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

#-----------------------------

#--------injection npz functions------
def make_injection_npz(eos_data: EOSData, params: dict, add_path: str = "", dn = None, npt = None):
    # sol: FamilyData = solver.construct_family(eos_data, 200, 1.0)
    # M, R, Lambdas = sol.masses, sol.radii, sol.lambdas
    pc_TOV, n_TOV, M, R, Lambdas = get_nTOV(eos_data)
    ns, es, ps, cs2 = eos_data.ns, eos_data.es, eos_data.ps, eos_data.cs2

    n_TOV = n_TOV / utils.fm_inv3_to_geometric 
    print(f"ntov = {n_TOV} fm^-3")
    cond = (dn is not None) & (npt is not None) 
    if cond:
        np.savez(
            f"{path_to_eos_folder}/jester_injection_eos{add_path}.npz",
            masses_EOS = M,
            radii_EOS = R,
            n = ns, 
            p = ps, 
            e = es, 
            cs2 = cs2,
            Lambdas_EOS = Lambdas, 
            delta_n = dn, #type: ignore
            n_pt = npt, #type: ignore 
            n_TOV = n_TOV,
            **params # ** umpacs the dictionary
        )
        print("saved including phase transition parameters")
    else:
        np.savez(
            f"{path_to_eos_folder}/jester_injection_eos{add_path}.npz",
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
        print("Saved without phase transition parameters")
        return 

#-------------------------------------


# ------------sample and built EOS npz--------------
def construct_eos_pair(npt, delta_n, make_plots = True, acc_mass= 2):
    """
    Function to generate an EOS pair with the same MM but different cse and pt paramerters
    """

    print("sampling EOS")
    valid_eos_data, valid_params, n_attempts = sample_jester_EOS(n_samples= 1, req_mass= acc_mass) # Sampling a jester EOS containing atleast a mass of acc_mass
    params_dict = valid_params[0]

    # for key in params_dict.keys():
    #     print(key)
    print("nbreak is",params_dict["nbreak"] / nsat)

    eos_no_pt = valid_eos_data[0]
    eos_1_pt: EOSData = construct({**params_dict, "n_pt": npt, "delta_n": delta_n})

    make_injection_npz(eos_no_pt, params = params_dict, add_path= "_noPT")
    make_injection_npz(eos_1_pt, params= params_dict, add_path= "_1PT", dn = 1*nsat, npt= 1.5*nsat)
    if make_plots:
        make_MR_ML_Plot(eos_no_pt, "_no_PT")
        make_MR_ML_Plot(eos_1_pt, "_1PT")
        make_subplots_microscopic(eos_1_pt,"_1PT")
        make_subplots_microscopic(eos_no_pt, "_noPT")

    return

def make_production_files():
    """
    TODO
    This funciton should take as input:
        if it is foreground or background
        how manny data sets are needed 
        a folder path 
    Should return
        A folder with injection eoss
        A folder with json files 
        The used file paths 
    """
    return 
#-----------Do some testeing-----------------------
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
