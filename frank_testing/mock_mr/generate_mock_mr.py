import numpy as np 
import json 
import matplotlib.pyplot as plt
# from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_EOS_model
# from jesterTOV.inference.likelihoods import mock_mr

# constrcut_eos = MetaModel_EOS_model.construct_eos
# Paths
working_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr"
jester_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_eos.npz"
lal_1pt_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/lal_eos_1PT.npz"
lal_nopt_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/lal_eos_no_PT.npz"
jester_1pt_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_injection_eos_1PT.npz"
jester_nopt_eos_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_injection_eos_noPT.npz"

# Parameters 
N = 100
minmass = 0.75 #Msun
# maxmass = 2.0 #Msun

# eos = np.load(jester_1pt_eos_path, "r")
# m_inj = eos["masses_EOS"]
# mTOV = float(np.max(m_inj))

# print(m_inj[0])
# print(mTOV)
#---------Helper functions-----
def make_json_config(eos_path, file_path):

    eos = np.load(eos_path, 'r')
    # for k in eos.keys():
    #     print(k)

    mass_eos = eos['masses_EOS']
    radii_eos = eos['radii_EOS']
    maxmass = np.max(mass_eos)
    
    # maxmass = eos
    mock_masses = np.linspace(minmass,maxmass,N)
    mock_radii = np.zeros(N)

    for i in range(N):
        mock_radii[i] = np.interp(mock_masses[i], mass_eos, radii_eos) # Interpolate to obtain radii corresponding to the mass 

    mock_mr_array = np.stack([mock_masses, mock_radii], axis=1) # Get into one array
    # print(mock_mr_array)

    ## Building configuration 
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
    with open(file_path, "w") as f:
        json.dump(config,f, indent= 4)

    plt.figure()
    plt.plot(radii_eos, mass_eos, label = "OG eos")
    plt.plot(mock_radii, mock_masses, label = "Mock EOS")
    plt.legend()
    plt.savefig(f"{working_path}/mock_mr_curve.pdf")
    plt.close()

#------------------------------

jester_file_path = f"{working_path}/mock_observations.json"
file_path_1pt = f"{working_path}/mock_observations_1PT.json"
file_path_no_pt = f"{working_path}/mock_observations_noPT.json"



make_json_config(jester_nopt_eos_path, file_path_no_pt)
make_json_config(jester_1pt_eos_path, file_path_1pt)

# make_json_config(jester_eos_path, jester_file_path)




#-------Different shit right here---------
# # Initialize model 
# print("Building MetaModel_with_CSE_EOS_model ...")
# eos_model = MetaModel_with_CSE_EOS_model()

# eos = np.load(jester_eos_path, 'r')

# # Fil dictionary with desired eos paramers 
# eos_params = {}
# eos_keys = []
# for k in eos.keys():
#     eos_keys.append(k)

# for k in eos_keys[8:]:
#     eos_params[k] = eos[k]

# # Create EOS using jesterTOV 
# EOS = eos_model.construct_eos(eos_params, 0,0) # NOTE I should give boundaries of the PT if I want to use my metamodel construction
# print(max(EOS.ps))
# print(max(eos["p"]))
