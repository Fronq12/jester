import matplotlib.pyplot as plt
import jax.numpy as jnp

wokring_path = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing"

data1 = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/m_r_lamb_origTOV_1PT.dat"
data2 = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/m_r_lamb_origTOV_2PT.dat"
# SLY4data = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/m_r_lamb_origTOV_SLY4_noPT.dat"

pt1correct = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/m_r_lamb_Correction_1_PT.dat"
pt2correct = "/Users/franksnijder/Desktop/uni/Master_Thesis/jester/frank_testing/m_r_lamb_Correction_2_PT_unstable_branch.dat"

def read_data(data):

    with open(data, 'r') as f:
        lines = f.readlines()

    mrl_data = jnp.array([list(map(float, x.split())) for x in lines],
                        dtype= float)

    m = mrl_data[:, 0]
    r = mrl_data[:, 1]
    l = mrl_data[:, 2]
    return r, m, l

r1, m1, l1 = read_data(data1)
r2, m2, l2 = read_data(data2)
r3, m3, l3 = read_data(pt1correct)
r4, m4, l4 = read_data(pt2correct)
# r_sly4, m_sly4, l_sly4 = read_data(SLY4data)

plt.figure()
plt.title('Original TOV solver vs corrected solver')
plt.plot(m3, l3, label = '1 PT with corrected solver')
plt.plot(m4, l4, label = '2 PT with corrected solver')
plt.plot(m1, l1, label = '1 PT with original solver', ls = '--')
plt.plot(m2, l2, label = '2 PT with original solver', ls = '--')

# plt.plot(m_sly4, l_sly4, label = 'SLY4')
plt.yscale('log')
plt.plot
plt.legend()
plt.grid()

# plt.xlabel("Radius (km)")
# plt.ylabel(r"Mass ($M_{\odot} $)")
plt.ylabel(r"$\Lambda_2$ (dimensionless)")
plt.xlabel(r"Mass ($M_{\odot} $)")

# plt.xlim(7.5,20)
plt.savefig(f'{wokring_path}/figures/m_lamb_original_vs_correctedTOV_multiple_PT.pdf')
