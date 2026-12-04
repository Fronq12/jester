import jax.numpy as jnp
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_PT_EOS_model # Including PT 
from jesterTOV.tov.data_classes import EOSData

# EOS model settings
NB_CSE         = 8
NDAT_METAMODEL = 200
NMAX_NSAT      = 25.0
# CRUST_NAME     = "DH"


print("Building MetaModel_with_CSE_EOS_model ...")
eos_model = MetaModel_with_CSE_PT_EOS_model(
    # ndat_metamodel=NDAT_METAMODEL,
    # nmax_nsat=NMAX_NSAT,
    # nb_CSE=NB_CSE,
    # crust_name=CRUST_NAME,
    # max_nbreak_nsat=2.0,
)

#Helper funcitons 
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

    difference = jnp.diff(PT_mask.astype(int), 
                          prepend= 0, 
                          append= 0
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

def inspect_phase_transitions(ps, hs, es, pt_data, window=3):
    starts = pt_data["start_idx"]
    ends = pt_data["end_idx"]

    print(f"Number of transitions: {len(starts)}")

    for k, (start, end) in enumerate(zip(starts, ends)):
        print(f"\n--- Transition {k} ---")
        print(f"start_idx = {int(start)}, end_idx = {int(end)}")
        print(f"start pressure = {float(ps[start]):.12e}")
        print(f"end pressure   = {float(ps[end]):.12e}")
        print(f"delta_e        = {float(es[end] - es[start]):.12e}")

        lo = max(0, int(start) - window)
        hi = min(len(ps), int(end) + window + 1)

        print(" index             p             h             e")
        for j in range(lo, hi):
            print(
                f"{j:6d} "
                f"{float(ps[j]):.12e} "
                f"{float(hs[j]):.12e} "
                f"{float(es[j]):.12e}"
            )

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

data = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/eos_data/eos_1pt_no_unstable_branch.dat"

eos_data = read_input_eos(data)

# Extract EOS arrays
ps = eos_data.ps # pressure
hs = eos_data.hs # pseudo enthalpy
es = eos_data.es # energy density
dloge_dlogps = eos_data.dloge_dlogps
boundary_dict = find_phase_transition(eos_data.ps, eos_data.hs, eos_data.es)
#choose a central pressure that is larger than the largest transition pressure
pc = boundary_dict["p"][-1] * 2

inspect_phase_transitions(eos_data.ps, eos_data.hs, eos_data.es, boundary_dict)

eos_piece_boundaries = boundary_dict

pt_p = eos_piece_boundaries["p"]
start_idx =eos_piece_boundaries["start_idx"]
end_idx =eos_piece_boundaries["end_idx"]

# TODO plase the following in the PT finder function
# Add the index zero to the start and end array to deal whit a central pressure below PT pressure 
start_idx = jnp.concatenate([jnp.array([0]),start_idx, jnp.array([len(ps)])]) # Add index of last pressure to deal whit boundary
end_idx = jnp.concatenate([jnp.array([0]),end_idx])
pt_p = jnp.concatenate([jnp.array([0]), pt_p]) # add zero pressure to account for the first piece between the crust and the first PT

# TODO don't put this in loops!!
# Find where the central pressure lies whitin the EOS pieces
central_piece = 0
for i in range(len(pt_p)):
    pt_pi = pt_p[i]
    if pc > pt_pi:
        central_piece = i #last PT pressure that whas exeeded 

print("central_piece =", central_piece)
c_low = end_idx[central_piece]
c_high = start_idx[central_piece + 1] 
eos_dicti = {
    "p": ps[c_low + 1:c_high],
    "h": hs[c_low + 1:c_high],
    "e": es[c_low + 1:c_high],
    "dloge_dlogp": dloge_dlogps[c_low + 1:c_high],
}
h1 = hs[c_low]

print("c_low:", c_low, "c_high:", c_high)
print("h1:", hs[c_low])
print("p boundary:", ps[c_low])
print("e boundary:", es[c_low])
print("EOS slice first index:", c_low + 1)
print("EOS slice last index:", c_high - 1)


central_piece -= 1

c_low = 0
c_high = start_idx[1] 
eos_dict = {
    "p": ps[c_low + 1:c_high],
    "h": hs[c_low + 1:c_high],
    "e": es[c_low + 1:c_high],
    "dloge_dlogp": dloge_dlogps[c_low + 1:c_high],
}

print("Crust slice:", c_low + 1, "to", c_high - 1)
print("Crust last pressure:", ps[c_high - 1])
print("Crust last energy density:", es[c_high - 1])