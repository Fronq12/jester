"Python program to read LALsuite eos data and obtain mass radius and lambda using tov solvers"

import numpy as np 
import matplotlib.pyplot as plt
import jax.numpy as jnp
import tqdm 

from jesterTOV.eos.base import Interpolate_EOS_model
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_PT_EOS_model 
from jesterTOV.tov import gr_pt, gr
from jesterTOV import utils
from jesterTOV.tov.data_classes import EOSData
working_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing"

data1 = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_1pt_no_unstable_branch.dat" # 1 PT
data2 = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_2pt_unstable_branch.dat" # 2 PT and unstable branch 
SLY4 = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/SLY4.dat" # no PT

eos_model = MetaModel_with_CSE_PT_EOS_model() # Note if not given any variables the default variables are used 


nsat = 0.16 # fm_inv3
## Read data 
def read_data(data):
    with open(data, 'r') as f:
        lines = f.readlines()

    eos_data = jnp.array(
        [list(map(float, x.split())) for x in lines],
        dtype = float
    )

    n = eos_data[:,1]
    p = eos_data[:,3]
    e = eos_data[:,2]
    return n, e, p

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

eos1 = read_input_eos(data1)
eos2 = read_input_eos(data2)
eos_sly4 = read_input_eos(SLY4)

boundary_dict = gr_pt.find_phase_transition(eos1.ps, eos1.hs, eos1.es)
max_pt_p = boundary_dict["p"][-1]
print(max_pt_p)
# ylim = 2 * max_pt_p / utils.MeV_fm_inv3_to_geometric


# #-----------plot_functies------------
# plt.figure()

# # plt.plot(eos1.ns / utils.fm_inv3_to_geometric / nsat, 
# #          eos1.ps  / utils.MeV_fm_inv3_to_geometric, 
# #         # eos1.cs2,
# #         label = r'1 PT')

# # plt.plot(eos2.es  / utils.MeV_fm_inv3_to_geometric, eos2.ps / utils.MeV_fm_inv3_to_geometric,  label = r'2 PT')

# plt.plot(eos_sly4.ns / utils.fm_inv3_to_geometric / nsat, 
#          eos_sly4.ps / utils.MeV_fm_inv3_to_geometric, 
#         # eos_sly4.cs2,
#         label = r'SLY4 (no PT)')

# plt.xlabel(r"Number density density [$n_{sat}$]")
# plt.ylabel(r"Pressure $MeV/ fm^{3}$")
# # plt.ylabel(r"$c_s^2$[c]")
# # plt.legend()
# plt.yscale("log")

# plt.xlim(0, 6)
# plt.ylim(1e-2, 1000)

# plt.grid()
# plt.savefig(f'{working_path}/lal_nvsp_plot.pdf')
# plt.close()

#----------------------------------------------

#SLiser testss
from jesterTOV.tov.gr_pt import create_pieces, find_phase_transition, GRptTOVSolver, make_integrate_piece
import jax

print(eos2.ps.shape)
# print(eos2.dloge_dlogps)
c_low = 800
c_high = 1000

pc = eos2.ps[962]
print(pc)
pieces_dict = create_pieces(eos1, c_low, c_high)

# p_piece_1 = pieces_dict["p_piece"]
# p_piece_2 = eos1.ps[c_low + 1: c_high]

# h_piece_1 = pieces_dict["h_piece"]
# h_piece_2 = eos1.hs[c_low + 1: c_high]

# hc_1 = utils.interp_in_logspace(pc, p_piece_1, h_piece_1)
# hc_2 = utils.interp_in_logspace(pc, p_piece_2, h_piece_2)

# print(f"the interpolated value without sliceing: {hc_1} \n",
#       f"the interpolated value with sliceing: {hc_2}\n",
#       f"thats a difference of {hc_1 - hc_2}"
#       )

dict = find_phase_transition(eos2.ps, eos2.hs, eos2.es)
print(f"the phase transition pressures are {dict["p"]}")
print(f"the starting indices are {dict["start_idx"]}")

solver1 = GRptTOVSolver()
solver2 = gr.GRTOVSolver()
mm_cse_pt = MetaModel_with_CSE_PT_EOS_model()
integrate_piece = make_integrate_piece(eos1, boundary_dict)

k = jax.jit(integrate_piece)

y0 = (0, 0, 0, 0)
state = ( 1, 0, y0, 0)
a,b,y,h = k(state)
print("integration works in jit")
# y0, h0 = k(state)
# print("true_integrate works if no errors")
# y0,h0 = l(state)
# print("false_integrate works if no errors")

f = jax.jit(solver1.solve)
# g = jax.jit(solver2.solve)
# h = jax.jit(mm_cse_pt.construct_eos)

result1 = f(eos1, pc)
# result2 = g(eos2, pc)


print(result1.M, result1.R)
# print(result2.M, result2.R)




# "------- test if finding central piece works correctly -------" 

# # For the central pressure we just choose some pressure above phase transition pressure:
# pc = 100 * utils.MeV_fm_inv3_to_geometric #get pressure in geometric units 

# start_idx = boundary_dict["start_idx"]
# end_idx = boundary_dict["end_idx"]

# start_idx = jnp.concatenate([jnp.array([0]),start_idx, jnp.array([len(ps)])]) # Add index of last pressure to deal whit boundary
# end_idx = jnp.concatenate([jnp.array([0]),end_idx])
# pt_p = jnp.concatenate([jnp.array([0]), pt_p]) # add zero pressure to account for the first piece between the crust and the first PT

# # Find where the central pressure lies whitin the EOS pieces
# central_piece = 0
# for i in range(len(pt_p)):
#     pt_pi = pt_p[i]
#     if pc > pt_pi:
#         central_piece = i #last PT pressure that whas exeeded 

# print(central_piece)
# print(dt_e[central_piece])

# "-------------------------------------------------------------"


"------------- Test for range of central pressures -------------"
# Make array of central pressures 

# pc_array = np.arange(1, 1001, 1)
# # pc_array = np.array([16, 50, 1000]) # test array to see if data saveing works properly 
# pc_array = pc_array * utils.MeV_fm_inv3_to_geometric #get pressure in geometric units
# # print(pc_array)

# # Solve TOV equations for each central density 
# sizepc = len(pc_array)

# # m_array = jnp.zeros(sizepc)
# # r_array = jnp.zeros(sizepc)

# # TODO up to central piece findeing everything goes fine,
# # somewhere in integrating things break and we get the same result for any central pressure 

# # NOTE due to how we save the data we need numpy arrays not jax.numpy arrays
# m_array = np.zeros(sizepc)
# r_array = np.zeros(sizepc)
# lamb_array = np.zeros(sizepc)

# solver = gr_pt_correction.GRTOVSolver()
# solver2 = gr.GRTOVSolver()

# print(f"solveing TOV equations for {sizepc} central pressures.....")
# for i in tqdm.tqdm(range(sizepc)):
#     pc = pc_array[i] 

#     solution =  solver.solve(eos_data= eos1,
#                              pc= pc)
#     ## Get mass in solar massas 
#     M = solution.M / utils.solar_mass_in_meter
#     R = solution.R * 0.001
#     k2 = solution.k2 
#     lamb_num = k2 * 2 * R**5  
#     lamb_den = 3 * M**5

#     # m_array = m_array.at[i].set(M)
#     # r_array = r_array.at[i].set(R)
#     m_array[i] = M
#     r_array[i] = R 
#     lamb_array[i] = lamb_num / lamb_den # calc tidal deformability 

# # save to single jnp array

# #get deformability 


# mrl_array = np.stack([m_array, r_array, lamb_array], axis= 1)

# # print(mr_array)
# print(f" created mass and radius array of type {type(mrl_array)}")

# # Write to a file 
# print("saveing data")
# np.savetxt(
#     f"{working_path}/mr_data_plot/m_r_lamb_Correction_2_PT_unstable_branch.dat",
#     mrl_array
# )



# # TODO we now need to do this for multiple pc's 
# # NOTE We give the diff solver all variables in geometric units so we probably have to reset the mass and radius to km and solar masses if we want to print anything 
# # NOTE everything does seem to work; next up let us try to run inference and see if we can get the same figures back?
