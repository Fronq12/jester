from jesterTOV.inference.result import InferenceResult
from jesterTOV import utils
import corner
import numpy as np 
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

tight_prior_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results/results_new_eos_1pt.h5"
broad_prior_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results_1pt/broad_no_eos_rest.h5"
broad_prior_nopt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results_nopt/broad_no_eos_rest.h5"

injection = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_injection_eos_1PT.npz"

outdir = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/figures"

nsat = 0.16 # nuclear saturation density in fm^-3
COLORS_DICT = {"prior": "gray", "posterior": "blue"}

def makecorner(results_path: str, corner_amt: int = 2, filepath: str = "", filetype: str = "pdf", trt_dict: dict= {},
                # tr_dn = None, tr_n_pt = None, tr_nbreak = None
                ):

    if (corner_amt < 2) or (corner_amt > 3):
        print(f"Error, only 2 or 3 values are accpeted but {corner_amt} was given") 
        return

    result = InferenceResult.load(results_path)
    # print("keys are")
    # for key, value in vars(result).items():
    #     print(f"{key}")

    posterior = result.posterior

    n_TOV = posterior["n_TOV"] / utils.fm_inv3_to_SI # n_TOV is in SI units
    nbreak = posterior['nbreak']
    delta_n = posterior["delta_n"]
    n_pt = posterior["n_pt"]

    mask = n_pt < n_TOV
    cut_off_count = len(nbreak) - len(nbreak[mask])
    nbreak = nbreak[mask]
    delta_n = delta_n[mask]
    n_pt = n_pt[mask]
    samples = np.column_stack([nbreak, n_pt, delta_n]) if corner_amt == 3 else np.column_stack([n_pt, delta_n])    
    labels = [r"$n_{break}$", r"$n_{pt}$", r"$\Delta n$"] if corner_amt == 3 else [r"$n_{pt}$", r"$\Delta n$"]
    
    fig = corner.corner(
        samples, 
        labels= labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 12},
        # truths=[tr_n_pt, tr_dn],
        plot_datapoints=True,
        fill_contours=True,
        color= COLORS_DICT["posterior"]
    )

    # if (tr_dn is not None) & (tr_n_pt is not None):
    #     corner.overplot_lines(fig, [tr_n_pt, tr_dn], color= "r")
    #     corner.overplot_points(fig, np.array([tr_n_pt, tr_dn])[None], marker= "s", color= "r")

    trts = []
    if len(trt_dict) > 0:
        if "nbreak" in trt_dict.keys():
            trts.append(trt_dict["nbreak"]) 
        if "n_pt" in trt_dict.keys():
            trts.append(trt_dict["n_pt"]) 
        if "delta_n" in trt_dict.keys():
            trts.append(trt_dict["delta_n"])
    if len(trts) == corner_amt:
        corner.overplot_lines(fig, trts, color= "r")
        corner.overplot_points(fig, np.array(trts)[None], marker= "s", color= "r")
    else:
        print(f"Not plotting truths: {corner_amt} values expected but {trts} were given")
    
    savepath = os.path.join(outdir, f"corner{filepath}.{filetype}")
    fig.savefig(savepath,  
                # bbox_inches="tight"
                )
    plt.close(fig)
    print(f"corner plot saved to {savepath}")
    print(f"{cut_off_count} samples discarded that correspond to too large density, {len(nbreak)} remain")
    return

def plot_posteriors_hist(results_path1: str, results_path2: str, variable_name: str, var: str, extrapath: str="", filetype: str = "pdf"):
    result1 = InferenceResult.load(results_path1) #with pt
    result2 = InferenceResult.load(results_path2) #without pt
    mask1 = result1.posterior["n_pt"] < (result1.posterior["n_TOV"] / utils.fm_inv3_to_SI) #mask out all pt samples we can not see in ns infernece
    mask2 = result2.posterior["n_pt"] < (result2.posterior["n_TOV"] / utils.fm_inv3_to_SI)

    res_pt = result1.posterior[var]
    res_pt = res_pt[mask1]
    res_nopt = result2.posterior[var]
    res_nopt =res_nopt[mask2]

    q1 = np.percentile(res_nopt, 50)
    q2 = np.percentile(res_nopt, 84) # find 84% precent interval

    plt.figure()
    plt.hist(res_pt, bins=20, color= 'b', label= fr"${variable_name}$ with phase transition", histtype= "step")
    plt.hist(res_nopt, bins=20, color= "r", label= fr"${variable_name}$ without phase transition", histtype= "step")
    plt.vlines(q2, 0, 2500, ls= "--", label= r"84% of no pt data", color="g")
    plt.vlines(q1, 0, 2500, ls= "--", label= r"50% of no pt data", color="c")
    plt.legend()
    plt.xlabel(fr"${variable_name}$")
    plt.ylabel(f"posterior samples")
    savepath = os.path.join(outdir, f"posterior_compare{extrapath}.{filetype}")
    plt.savefig(savepath)
    plt.close()
    return

deln_prior_at_0 = 1 / 0.32 # the probability density function evaluated in one point of uniform distribution 
#TODO: Not sure if correct yet 
def savage_dickey_ratio(results_path: str):

    result = InferenceResult.load(results_path)
    posterior = result.posterior
    delta_n = posterior["delta_n"]

    kde = gaussian_kde(delta_n)
    print(type(kde))
    eval = kde.pdf(0)
    sddr = eval / deln_prior_at_0 # Devide pdfs avalutated in the same points

    return  sddr, eval

bayes, pdfat0 = savage_dickey_ratio(broad_prior_nopt)
print(f"evaluated at zero the pdf {pdfat0}, teh bayes factor is {bayes}")


plot_posteriors_hist(broad_prior_1pt, broad_prior_nopt,r"\Delta n", "delta_n","_deltan", "png")
plot_posteriors_hist(broad_prior_1pt, broad_prior_nopt,r"n_{pt}", "n_pt","_npt", "png")


tr_dn = nsat
tr_n_pt = 1.5*nsat
injectiondata = np.load(injection, 'r')
nbreak = injectiondata["nbreak"]
truth_dict = {
    "nbreak": nbreak,
    "n_pt": tr_n_pt,
    "delta_n": tr_dn
}
makecorner(broad_prior_1pt, 3, "3_density_parameters", "png", 
        #    truth_dict
           )


# result = InferenceResult.load(broad_prior_nopt)
# posterior = result.posterior
# print(list(posterior.keys()))

# posterior_npt = result.posterior["n_pt"]
# print(posterior_npt.shape)

# print("keys are")
# for key, value in vars(result).items():
#     print(f"{key}")

# metadata = result.metadata

# print("metadata keys")
# print(list(metadata.keys()))

# print(type(metadata["logZ_err"]))
# print(metadata["logZ"], f"+/- {metadata["logZ_err"]}")
