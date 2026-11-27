import numpy as np 
import matplotlib.pyplot as plt
import os

# Paths
working_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/output/from_jester_to_lal"
path_to_EOS_folder = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data"
npz_file = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/output/from_jester_to_lal/from_jester_to_lal_raw.npz"

OUTDIR = os.path.join(working_path, "figures")
# os.makedirs(OUTDIR) # TODO make this in to some sort of if statement 

#------Processing functions-----------

def plot_mean(npz):

    lal_M = np.mean(npz["lal_M"], axis = 0)
    lal_M_std = np.std(npz["lal_M"], axis= 0)
    lal_R = np.mean(npz["lal_R"], axis = 0)
    lal_R_std = np.std(npz["lal_R"], axis= 0)
    lal_Lambda = np.mean(npz["lal_Lambda"], axis= 0)
    lal_Lambda_std = np.std(npz["lal_Lambda"], axis= 0)


    jes_M = np.mean(npz["jes_M"], axis= 0)
    jes_M_std = np.std(npz["jes_M"], axis= 0)
    jes_R = np.mean(npz["jes_R"], axis= 0)
    jes_R_std = np.std(npz["jes_R"], axis= 0)
    jes_Lambda = np.mean(npz["jes_Lambda"], axis= 0)
    jes_Lambda_std = np.std(npz["jes_Lambda"], axis= 0)


    # print(jes_R_std)

    "Mass radius plots"
    plt.figure()
    # plt.plot(lal_R, lal_M, label = f"lal result")
    # plt.plot(jes_R, jes_M, label = f"jester results", ls = "--" )

    plt.errorbar(lal_R, lal_M, yerr= lal_M_std, 
                #  xerr= lal_R_std, 
                label = f"lal result")
    plt.errorbar(jes_R, jes_M, yerr= jes_M_std, 
                #  xerr= jes_R_std, 
                label = f"jester result", ls = "--" )
    plt.legend()

    plt.xlabel(f"Radius (km)")
    plt.ylabel(r"Mass ($M_{\odot}$)")

    plt.savefig(f"{OUTDIR}/M_R_mean_results.pdf")
    plt.close()

    "Mass Lambda plots"
    plt.figure()
    # plt.plot(lal_M, lal_Lambda, label = f"lal result")
    # plt.plot(jes_M, jes_Lambda, label = f"jester results", ls = "--" )
    plt.errorbar(lal_M, lal_Lambda, yerr= lal_Lambda_std, label = f"lal result")
    plt.errorbar(jes_M, jes_Lambda, yerr=jes_Lambda_std, label = f"jester results", ls = "--" )
    plt.legend()

    plt.ylabel(r"$\Lambda$ dimensionless")
    plt.xlabel(r"Mass ($M_{\odot}$)")
    plt.yscale('log')
    plt.grid()

    plt.savefig(f"{OUTDIR}/M_LAMB_mean_results.pdf")
    plt.close()

def plot_all_mean_on_top(npz):
    lal_M = npz["lal_M"]
    lal_R = npz["lal_R"]
    lal_Lambda = npz["lal_Lambda"]

    jes_M = npz["jes_M"]
    jes_R = npz["jes_R"]
    jes_Lambda = npz["jes_Lambda"]

    mean_lal_M = np.mean(npz["lal_M"], axis = 0)
    mean_lal_R = np.mean(npz["lal_R"], axis = 0)
    mean_lal_Lambda = np.mean(npz["lal_Lambda"], axis= 0)

    mean_jes_M = np.mean(npz["jes_M"], axis= 0)
    mean_jes_R = np.mean(npz["jes_R"], axis= 0)
    mean_jes_Lambda = np.mean(npz["jes_Lambda"], axis= 0)

    "MR plot"
    plt.figure()
    for i in range(lal_M.shape[0]):
        plt.plot(lal_R[i], lal_M[i], color= "y")
        plt.plot(jes_R[i], jes_M[i], ls = "--", color= "b" )
        # plt.legend()
    plt.plot(mean_lal_R, mean_lal_M, label = f"lal result", color= "g")
    plt.plot(mean_jes_R, mean_jes_M, label = f"jester result", color= "k")
    plt.legend()
    plt.xlabel(f"Radius (km)")
    plt.ylabel(r"Mass ($M_{\odot}$)")

    plt.savefig(f"{OUTDIR}/M_R_all_mean_on_top.pdf")
    plt.close()

    "M Lamb plot"
    plt.figure()
    for i in range(lal_M.shape[0]):
        plt.plot(lal_Lambda[i], lal_M[i], color= "y")
        plt.plot(jes_Lambda[i], jes_M[i], ls = "--", color= "b" )
        # plt.legend()
    plt.plot(mean_lal_Lambda, mean_lal_M, label = f"lal result", color= "g")
    plt.plot(mean_jes_Lambda, mean_jes_M, label = f"jester result", color= "k")

    plt.legend()
    plt.ylabel(r"$\Lambda$ dimensionless")
    plt.xlabel(r"Mass ($M_{\odot}$)")
    plt.yscale('log')

    plt.savefig(f"{OUTDIR}/M_LAMB_all_mean_on_top.pdf")
    plt.close()

def plot_all(npz,
             plotMR = True,
             plotML = True,
             legend = True
             ):
    lal_M = npz["lal_M"]
    lal_R = npz["lal_R"]
    lal_Lambda = npz["lal_Lambda"]


    jes_M = npz["jes_M"]
    jes_R = npz["jes_R"]
    jes_Lambda = npz["jes_Lambda"]

    "MR plot"
    if plotMR:
        plt.figure()
        for i in range(lal_M.shape[0]):
            plt.plot(lal_R[i], lal_M[i], label = f"lal result", color= "r")
            plt.plot(jes_R[i], jes_M[i], label = f"jester results", ls = "--", color= "b" )
        if legend:
            plt.legend()

        plt.xlabel(f"Radius (km)")
        plt.ylabel(r"Mass ($M_{\odot}$)")

        plt.savefig(f"{OUTDIR}/M_R_all_results.pdf")
        plt.close()

    "M Lamb plot"
    if plotML:
        plt.figure()
        for i in range(lal_M.shape[0]):
            plt.plot(lal_M[i], lal_Lambda[i], label = f"lal result", color= "r")
            plt.plot(jes_M[i], jes_Lambda[i], label = f"jester results", ls = "--", color= "b" )
        if legend:
            plt.legend()

        plt.ylabel(r"$\Lambda$ dimensionless")
        plt.xlabel(r"Mass ($M_{\odot}$)")
        plt.yscale('log')

        plt.savefig(f"{OUTDIR}/M_LAMB_all_results.pdf")
        plt.close()

def plot_specific_MR(npz, idx):
    lal_M = npz["lal_M"][idx]
    lal_R = npz["lal_R"][idx]
    jes_M = npz["jes_M"][idx]
    jes_R = npz["jes_R"][idx]
    delta_n = npz["delta_n"][idx]
    # delta_n = 0

    plt.figure()
    plt.plot(lal_R, lal_M, label = f"lal result", color= "r")
    plt.plot(jes_R, jes_M, label = f"jester results", ls = "--", color= "b" )
    plt.legend()
    plt.xlabel(f"Radius (km)")
    plt.ylabel(r"Mass ($M_{\odot}$)")
    plt.savefig(f"{OUTDIR}/MR_eos{idx}_dn{delta_n:.2f}.pdf")
    plt.close()

def make_lal_mr_npz(npz, idx, filename: str):
    lal_M = npz["lal_M"][idx] # we will only use this for arrays of the form (1,100)
    lal_R = npz["lal_R"][idx]

    print(f"Element amt before nancut is {len(lal_M)}")

    ok_idx = ~(np.isnan(lal_R) | np.isnan(lal_M))
    lal_M = lal_M[ok_idx]
    lal_R = lal_R[ok_idx]

    nan_amt = 0
    for i in range(len(ok_idx)):
        if not ok_idx[i]:
            nan_amt += 1
    print(f"The amount of NaNs in the original data = {nan_amt}")
    print(f"Element amt after nancut is {len(lal_M)}")

    np.savez(
        f"{path_to_EOS_folder}/{filename}.npz",
        masses_EOS = lal_M,
        radii_EOS = lal_R
    )
    
    print(f"The maximum mass according to this eos is {np.nanmax(lal_M)}")

def make_jester_mr_npz(npz, idx, filename: str):
    jes_M = npz["jes_M"][idx] # we will only use this for arrays of the form (1,100)
    jes_R = npz["jes_R"][idx]

    print(f"Element amt before nancut is {len(jes_M)}")

    ok_idx = ~(np.isnan(jes_R) | np.isnan(jes_M))
    jes_M = jes_M[ok_idx]
    jes_R = jes_R[ok_idx]

    nan_amt = 0
    for i in range(len(ok_idx)):
        if not ok_idx[i]:
            nan_amt += 1
    print(f"The amount of NaNs in the original data = {nan_amt}")
    print(f"Element amt after nancut is {len(jes_M)}")

    np.savez(
        f"{path_to_EOS_folder}/{filename}.npz",
        masses_EOS = jes_M,
        radii_EOS = jes_R
    )
    
    print(f"The maximum mass according to this eos is {np.nanmax(jes_M)}")

def find_max_M(npz):

    lal_M = npz["lal_M"]
    maxarray = []
    max = 0
    max_idx = 0
    for i in range(lal_M.shape[0]):
        maxi = np.nanmax(lal_M[i])
        maxarray.append(maxi)

        if maxi > max:
            max = maxi
            max_idx = i

    np.array(maxarray)
    return max, max_idx, maxarray

def find_max_R(npz):

    lal_R = npz["lal_R"]
    maxarray = []
    max = 0
    max_idx = 0
    for i in range(lal_R.shape[0]):
        maxi = np.nanmax(lal_R[i])
        maxarray.append(maxi)

        if maxi > max:
            max = maxi
            max_idx = i

    np.array(maxarray)
    return max, max_idx, maxarray

def find_delta_r(npz):
    """
    Finds and returns the the maximum radius spaceing between the results 
    Plots the radius difference against the length of phase transition in terms of delta n
    """
    # jes_M = npz["jes_M"]
    # lal_M = npz["lal_M"]
    jes_R = npz["jes_R"]
    lal_R = npz["lal_R"]
    delta_n = npz["delta_n"]

    dR_max_array = [] #initialize difference array 
    max_dR_max =0 
    max_idx = 0
    for i in range(lal_R.shape[0]):
        ok_idx = ~(np.isnan(jes_R[i]) | np.isnan(lal_R[i]))
        comb = np.array([jes_R[i][ok_idx], lal_R[i][ok_idx]])       
        difference = np.abs(np.diff(comb, axis= 0))
        dR_max_i = np.max(difference)
        dR_max_array.append(dR_max_i)
        if dR_max_i > max_dR_max:
            max_dR_max = dR_max_i
            max_idx = i


    dR_max_array = np.array(dR_max_array)
    print(f"The radius differences are \n {dR_max_array}")
    print(f"the maximum radius difference is {max_dR_max}, and is present in EOS {max_idx}")
    plt.figure()
    plt.plot(delta_n, dR_max_array)
    plt.xlabel(r"$\Delta n$ ($n_{sat}$)")
    plt.ylabel(r"$\Delta R$ (km)")
    plt.grid()
    plt.savefig(f"{OUTDIR}/deltaR_between_0.38_3_nsat.pdf") # TODO change name 
    plt.close()

    return dR_max_array, max_idx


def find_delta_lamb(npz):
    """
    Finds and returns the the maximum radius spaceing between the results 
    Plots the radius difference against the length of phase transition in terms of delta n
    """
    # jes_M = npz["jes_M"]
    # lal_M = npz["lal_M"]
    jes_Lambda = npz["jes_Lambda"]
    lal_Lambda = npz["lal_Lambda"]
    delta_n = npz["delta_n"]

    dLamb_max_array = [] #initialize difference array 
    max_dLamb_max =0 
    max_idx = 0
    for i in range(lal_Lambda.shape[0]):
        ok_idx = ~(np.isnan(jes_Lambda[i]) | np.isnan(lal_Lambda[i]))
        comb = np.array([jes_Lambda[i][ok_idx], lal_Lambda[i][ok_idx]])       
        difference = np.abs(np.diff(comb, axis= 0))
        dLamb_max_i = np.max(difference)
        dLamb_max_array.append(dLamb_max_i)
        if dLamb_max_i > max_dLamb_max:
            max_dLamb_max = dLamb_max_i
            max_idx = i


    dLamb_max_array = np.array(dLamb_max_array)
    print(f"The radius differences are \n {dLamb_max_array}")
    print(f"the maximum radius difference is {max_dLamb_max}, and is present in EOS {max_idx}")
    plt.figure()
    plt.plot(delta_n, dLamb_max_array)
    plt.xlabel(r"$\Delta n$ ($n_{sat}$)")
    plt.ylabel(r"$\Delta \Lambda$")
    plt.grid()
    plt.savefig(f"{OUTDIR}/delta_Lambda_between_0.38_3_nsat.pdf") # TODO change name 
    plt.close()

    return dLamb_max_array, max_idx

def doublePT_branches(npz, idx, plot_LAL = True, plot_jes = True):
    """
    Can only deal with two phase transitions rn
    """
    PT_p = npz["pt_ps"][idx]
    pc_array = npz["central_press"][idx]
    lal_M = npz["lal_M"][idx]
    lal_R = npz["lal_R"][idx]
    jes_M = npz["jes_M"][idx]
    jes_R = npz["jes_R"][idx]

    jes_Lambda = npz["jes_Lambda"][idx]
    lal_Lambda = npz["lal_Lambda"][idx]
    delta_n = npz["delta_n"][idx]

    unstable = (pc_array == PT_p[0]) | (pc_array == PT_p[1])
    max_pt = max(PT_p)
    min_pt = min(PT_p)
    
    lower = (pc_array < min_pt)
    middel = (min_pt < pc_array) & (pc_array < max_pt)
    upper = (pc_array > max_pt)

    # RM plot
    plt.figure()
    if plot_LAL:
        plt.plot(lal_R[lower], lal_M[lower], c = 'r')
        plt.plot(lal_R[middel], lal_M[middel], c = 'r')
        plt.plot(lal_R[upper], lal_M[upper], c = 'r',
                label = "LALsuite")
    if plot_jes:
        plt.plot(jes_R[lower], jes_M[lower], c = 'g', ls = "--")
        plt.plot(jes_R[middel], jes_M[middel], c = 'g', ls = "--")
        plt.plot(jes_R[upper], jes_M[upper], c = 'g'
                , label = "jester")

    plt.legend()
    plt.xlabel(r'Radius (km)')
    plt.ylabel(r"Mass ($M_{\odot}$)")
    plt.savefig(f"{OUTDIR}/MR_lal_jes_dn{delta_n:.2f}.pdf")
    plt.close()

    #M LAMB plot
    plt.figure()
    if plot_LAL:
        plt.plot(lal_M[lower], lal_Lambda[lower], c = 'r')
        plt.plot(lal_M[middel], lal_Lambda[middel], c = 'r')
        plt.plot(lal_M[upper], lal_Lambda[upper], c = 'r',
                label = "LALsuite")
    if plot_jes:
        plt.plot(jes_M[lower], jes_Lambda[lower], c = 'g', 
                 ls = "--"
                 )
        plt.plot(jes_M[middel], jes_Lambda[middel], c = 'g', 
                 ls = "--"
                 )
        plt.plot(jes_M[upper], jes_Lambda[upper], c = 'g', 
                #  ls = "--",
                label = "jester")

    plt.yscale("log")
    plt.xlabel(r"Mass ($M_{\odot}$)")
    plt.ylabel(r"$\Lambda$")
    plt.savefig(f"{OUTDIR}/MLAMBDA_lal_jes_dn{delta_n:.2f}.pdf")
    plt.close()
    return unstable

def singlePT_branches(npz, idx, plot_LAL = True, plot_jes = True):
    """
    Can only deal with one phase transition rn
    """
    PT_p = npz["pt_ps"][idx]
    pc_array = npz["central_press"][idx]
    lal_M = npz["lal_M"][idx]
    lal_R = npz["lal_R"][idx]
    jes_M = npz["jes_M"][idx]
    jes_R = npz["jes_R"][idx]

    jes_Lambda = npz["jes_Lambda"][idx]
    lal_Lambda = npz["lal_Lambda"][idx]
    delta_n = npz["delta_n"][idx]

    unstable = (pc_array == PT_p[0])
    
    lower = (pc_array < PT_p[0])
    upper = (pc_array > PT_p[0])

    #plot mr
    plt.figure()
    if plot_LAL:
        plt.plot(lal_R[lower], lal_M[lower], c = 'r', label = "LAL result")
        plt.plot(lal_R[upper], lal_M[upper], c = 'r')
    if plot_jes:
        plt.plot(jes_R[lower], jes_M[lower], c = 'g',
                 ls = "--",
                 )
        plt.plot(jes_R[upper], jes_M[upper], c = 'g', 
                #  ls = "--",
                label = "jester result"
                 )
    plt.legend()
    plt.xlabel(r'Radius (km)')
    plt.ylabel(r"Mass ($M_{\odot}$)")
    plt.savefig(f"{OUTDIR}/MR_branches_dn{delta_n:.2f}.pdf")
    plt.close()

    #plot ml
    plt.figure()
    if plot_LAL:
        plt.plot(lal_M[lower], lal_Lambda[lower], c = 'r', label = "LAL result")
        plt.plot(lal_M[upper], lal_Lambda[upper], c = 'r')
    if plot_jes:
        plt.plot(jes_M[lower], jes_Lambda[lower], c = 'g',
                 ls = "--",
                label = "jester result"
                 )
        plt.plot(jes_M[upper], jes_Lambda[upper], c = 'g', 
                #  ls = "--"
                 )
    
    plt.legend()
    plt.yscale("log")
    plt.xlabel(r"Mass ($M_{\odot}$)")
    plt.ylabel(r"Tidal deform ($\Lambda$)")
    plt.savefig(f"{OUTDIR}/MLamba_branches_dn{delta_n:.2f}.pdf")
    plt.close()

    return unstable

def Max_mass_vs_dn(npz, low_n):
    delta_n = npz["delta_n"]
    lal_M = npz["lal_M"]
    jes_M = npz["jes_M"]

    high_n = low_n + np.max(delta_n)

    max_lal_M = []
    max_jes_M = []
    for i in range(lal_M.shape[0]):
        lal_ok_idx = ~(np.isnan(lal_M[i]))
        jes_ok_idx = ~(np.isnan(jes_M[i]))

        max_lal_Mi = np.max(lal_M[i][lal_ok_idx])
        max_jes_Mi = np.max(jes_M[i][jes_ok_idx])
        max_lal_M.append(max_lal_Mi)
        max_jes_M.append(max_jes_Mi)

    plt.figure()
    plt.plot(delta_n, max_lal_M, label = f"max M from the LAL solver")
    plt.plot(delta_n, max_jes_M, label = f"max M from the jester solver", ls = "--")
    plt.legend()
    plt.grid()
    plt.xlabel(r"$\Delta n$ ($n_{sat}$)")
    plt.ylabel(r"max Mass ($M_{\odot}$)")
    plt.savefig(f"{OUTDIR}/Max_M_vs_dn_{low_n}to{high_n:.2f}.pdf")
    return

def plot_mass_vs_pc(npz, idx):
    PT_p = npz["pt_ps"][idx]
    pc_array = npz["central_press"][idx]
    lal_M = npz["lal_M"][idx]
    jes_M = npz["jes_M"][idx]
    lal_ok_idx = ~(np.isnan(lal_M))
    jes_ok_idx = ~(np.isnan(jes_M))

    max_lal_M = np.max(lal_M[lal_ok_idx])
    max_jes_M = np.max(jes_M[jes_ok_idx])
    max_m = np.max([max_jes_M, max_lal_M])

    min_m = np.min([np.min(lal_M[lal_ok_idx]), np.min(jes_M[jes_ok_idx])])

    plt.figure()
    plt.plot(pc_array, jes_M, label = "jester solver")
    plt.plot(pc_array, lal_M, label = "LAL solver", ls = "--")
    plt.vlines(PT_p, min_m, max_m, label= "phase trasnition", colors= "r")
    plt.legend()
    plt.ylabel(r"mass $M_{\odot}$")
    plt.xlabel("pressure")

    plt.savefig(f"{OUTDIR}/mass_vs_centralpress.png")
    return
#---------------------------------------

npz = np.load(npz_file)
# for key in npz.keys():
#     print(key)

# maxdR, max_dR_idx = find_delta_r(npz)
# plot_specific_MR(npz, max_dR_idx)
# Max_mass_vs_dn(npz, 0.38)
# singlePT_branches(npz, 0)



# plot_all(npz, True, True, True)
# singlePT_branches(npz,0,plot_LAL= True, plot_jes= True)
# plot_mass_vs_pc(npz, 0)

Max_mass_vs_dn(npz, 0.38)
find_delta_lamb(npz)
plot_all(npz,True, True, False)

# doublePT_branches(npz, 0, True, True)

# make_lal_mr_npz(npz, 0, "lal_eos_no_PT")
# make_jester_mr_npz(npz, 0, "jester_eos_no_PT")


# singlePT_branches(npz, 0, True, False)
# plot_all(npz, False, True)

# print(npz["delta_n"].shape)