from jesterTOV.inference.result import InferenceResult
from jesterTOV import utils
import corner
import numpy as np 
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

outdir = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/figures"

tight_prior_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results/results_new_eos_1pt.h5"
broad_prior_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results_1pt/results_small_prior_dim.h5"
# broad_prior_1pt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results_1pt/broad.h5"
broad_prior_nopt = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/h5results_nopt/results_small_prior_dim.h5"
no_pt_eos_no_pt_injection = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/MM_CSE/outdir_noPT/results.h5"
one_pt_eos_no_pt_injection = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/mock_mr/MM_CSE/outdir_1PT/results.h5"


injection = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/jester_injection_eos_noPT.npz"

injectiondata = np.load(injection, 'r')
nbreak = injectiondata["nbreak"]
n_TOV_inj = injectiondata["n_TOV"]
nsat = 0.16 # nuclear saturation density in fm^-3
COLORS_DICT = {"prior": "gray", "posterior": "blue"}
#----- read files ------
def get_meta_and_posterior(results_path: str):
    result = InferenceResult.load(results_path)
    posterior = result.posterior
    metadata =  result.metadata
    
    return posterior, metadata

#------ plotting ---------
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
    # plt.vlines(n_TOV_inj, 0, 2500, ls= "--", label= r" injection $n_{TOV}$", color= "r")
    # plt.vlines(nbreak, 0, 2500, ls= "--", label= r"nbreak", color="b")
    plt.legend()
    plt.xlabel(fr"${variable_name}$")
    plt.ylabel(f"posterior samples")
    savepath = os.path.join(outdir, f"posterior_compare{extrapath}.{filetype}")
    plt.savefig(savepath)
    plt.close()
    return

#------ bayes factors ------
deln_prior_at_0 = 1 / 0.32 # the probability density function evaluated in one point of uniform distribution 
npt_prior_at_0 = 1 / 0.8 
#TODO: Not sure if correct yet

from scipy.stats import norm
from scipy.special import logit
from sklearn.neighbors import KernelDensity

# NOTE the below functions are copies from the website "https://medium.com/data-science/bounded-kernel-density-estimation-2082dff3f47f"
def silverman_bandwidth(x_data: np.ndarray) -> float:
    return (4/(3*x_data.shape[0]))**0.2 * np.std(x_data)

def basic_kde(x_data: np.ndarray, x_prediction: np.ndarray, h= None) -> np.ndarray:
    """Perform Gaussian Kernel Density Estimation.
    Args:
        x_data: Sample points drawn from the distribution to estimate.
          Numpy array of shape (N,)
        x_prediction: Points at which to evaluate the density estimate.
          Numpy array of shape (N,)
    Returns:
        Densities evaluated at `x_prediction` by averaging gaussian kernels
          around `x_data`. Numpy array of shape (N,)
    """
    if h is None:
        h = silverman_bandwidth(x_data)
    
    pdf_values = norm.pdf(x_prediction.reshape(1, -1),
                          loc=x_data.reshape(-1, 1),
                          scale=h)
    densities = np.mean(pdf_values, axis=0)
    return densities 

def reflective_kde(x_data: np.ndarray, x_prediction: np.ndarray) -> np.ndarray: #works okey ish
    h = silverman_bandwidth(x_data)  # Compute before adding reflected data
    # x_max = np.nanmax(x_data)
    x_data_augmented = np.stack((-x_data, x_data))
    reflective_densities = basic_kde(x_data_augmented, x_prediction, h)
    # Discard left and right reflected samples and normalize density by 1/3
    return 3 * reflective_densities 

def transformed_kde(x_data: np.ndarray, x_prediction: np.ndarray) -> np.ndarray: # NOTE does not work as the predictions approach zero; as logit(0)= -inf
    x_data_logit = logit(x_data)
    x_prediction_logit = logit(x_prediction)
    densities_logit = basic_kde(x_data_logit, x_prediction_logit)
    return densities_logit / (x_prediction * (1.0-x_prediction))

def weighted_kde(x_data: np.ndarray, x_prediction: np.ndarray) -> np.ndarray:
    h = silverman_bandwidth(x_data)  # Required to evaluate CDF
    area_values = norm.cdf(0.32, x_prediction, h) - norm.cdf(0.0, x_prediction, h)
    basic_densities = basic_kde(x_data, x_prediction, h)
    return basic_densities / area_values

# Below are my own functions again
def savage_dickey_ratio(posterior: dict):

    # result = InferenceResult.load(results_path)
    # posterior = result.posterior
    delta_n = posterior["delta_n"]
    n_pt = posterior["n_pt"]
    n_TOV = posterior["n_TOV"] / utils.fm_inv3_to_SI # get n_TOV in fm^-3

    mask = n_pt < n_TOV
    n_pt = n_pt[mask]
    delta_n = delta_n[mask]

    deln_kde = gaussian_kde(delta_n)
    # deln_eval = deln_kde.pdf(0.01)
    deln_eval = transformed_kde(delta_n, np.array([1e-2]))
    deln_sddr = deln_eval / deln_prior_at_0 # Devide pdfs avalutated in the same points

    npt_kde = gaussian_kde(n_pt)
    # npt_eval = npt_kde(0.01)
    npt_eval = reflective_kde(n_pt, np.array([0]))
    npt_sddr = npt_eval / npt_prior_at_0


    return  deln_sddr, npt_sddr

def compare_kde(posterior: dict):

    delta_n = posterior["delta_n"]
    n_pt = posterior["n_pt"]
    n_TOV = posterior["n_TOV"] / utils.fm_inv3_to_SI # get n_TOV in fm^-3

    mask = n_pt < n_TOV
    n_pt = n_pt[mask]
    delta_n = delta_n[mask]

    # delta_n_augmented = np.stack([-delta_n, delta_n])
    deln_kde = gaussian_kde(delta_n, bw_method="silverman")
    # ref_kde = gaussian_kde(-delta_n)
    # comb_kde = gaussian_kde(delta_n_augmented)
    
    # h = silverman_bandwidth(delta_n)
    # skl_kde = KernelDensity(bandwidth=h, kernel= "tophat").fit(np.concatenate(delta_n, delta_n))
    x_eval = np.linspace(-0.2, 0.4, num= 200)
    eval_bounded = np.linspace(0.01, np.nanmax(delta_n), num = 200)

    # logdens_skl = skl_kde.score_samples(x_eval)
    # eval_skl = np.exp(logdens_skl)

    comb_kde_eval = reflective_kde(delta_n, x_eval)
    transf_eval = transformed_kde(delta_n, eval_bounded)
    sci_eval = deln_kde(x_eval)

    plt.figure()

    plt.plot(eval_bounded, transf_eval, label= "transformed kde")
    plt.plot(x_eval, comb_kde_eval, label= "combined kde")
    plt.plot(x_eval, sci_eval, label= "kde by scipy")
    # plt.plot(x_eval, eval_skl, label= "sklearn kde")

    # plt.plot(eval_bounded, comb_bound_eval, label = "truncated mirror")
    plt.hist(delta_n, bins= 30, label="posterior samples phase transition", density= True)
    plt.legend()
    plt.xlabel(r"$\Delta n$")
    savedir = os.path.join(outdir, "kde_posterior_compare.png")
    plt.savefig(savedir)
    plt.close
    print(f"made kde vs posterior plot and saved to {savedir}")
    return 


# #---------------get bayes factors -------------------------
posterior_Hpt, metadata_Hpt = get_meta_and_posterior(broad_prior_1pt)
posterior_Hnopt, metadata_Hnopt = get_meta_and_posterior(no_pt_eos_no_pt_injection)

deln_bayes, npt_bayes = savage_dickey_ratio(posterior_Hpt)

log_bayes_factor = metadata_Hnopt["logZ"] - metadata_Hpt["logZ"] #NOTE this will give us the bayes factor of prefering no pt over a pt
bayes_factor = np.exp(log_bayes_factor) #assumeing the log evidence is a natural logarithm 

print(f"SDDR of deln is {deln_bayes}, SDDR of npt is {npt_bayes}")
print(f"Bayes factor calculated with logZ from rezults is: {bayes_factor}")
compare_kde(posterior_Hpt)

# #------------------Make plots------------------------

# plot_posteriors_hist(broad_prior_1pt, broad_prior_nopt,r"\Delta n", "delta_n","_deltan", "png")
# plot_posteriors_hist(broad_prior_1pt, broad_prior_nopt,r"n_{pt}", "n_pt","_npt", "png")

# tr_dn = nsat
# tr_n_pt = 1.5*nsat
# truth_dict = {
#     "nbreak": nbreak,
#     "n_pt": tr_n_pt,
#     "delta_n": tr_dn
# }
# makecorner(broad_prior_nopt, 3, "3_density_parameters_noPT", "png", 
#         #    truth_dict
#            )
# makecorner(broad_prior_1pt, 3, "3_density_parameters_1pt", "png", 
#            truth_dict
#            )
# #---------------------------------------------------


# posterior = result.posterior
# print(list(posterior.keys()))

# posterior_npt = result.posterior["n_pt"]
# print(posterior_npt.shape)

# print("keys are")
# for key, value in vars(result).items():
#     print(f"{key}")


# print("metadata keys")
# print(list(metadata.keys()))
# print(metadata["logZ"])



# print(type(metadata["logZ_err"]))
# print(metadata["logZ"], f"+/- {metadata["logZ_err"]}")
