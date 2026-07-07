
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
from scipy.integrate import quad

# Create the function that computes the exact value of the transverse magnetization at time t

def exactDispersionRelation(J, g, k):
    return abs(J) * np.sqrt(np.sin(k) ** 2 + (g - np.cos(k)) ** 2)

def exactTransverseMagnetization(t, J, g):

    return (1/np.pi)*quad(lambda k:
        (np.cos(2*exactDispersionRelation(J, g, k)*t)*np.sin(k)**2 + (np.cos(k) - g)**2)/exactDispersionRelation(J, g, k)**2, 0, np.pi)[0]
       
# Define a few parameters

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"]})

mpl.rcParams['lines.markersize'] = 7
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.major.width'] = 2
mpl.rcParams['ytick.major.width'] = 2

color = ['orchid', 'cornflowerblue', 'lightcoral', 'sandybrown']

g = 2

# Load the results of the simple truncation and compute the exact values

simple_truncation = np.load('./res_simple_g2.0.npy')

exact = np.zeros((len(np.arange(0, 50, 0.01)), 2), dtype = complex)
exact[:, 0] = np.arange(0, 50, 0.01)
exact[:, 1] = [exactTransverseMagnetization(2*t, J = 1, g = g) for t in np.arange(0, 50, 0.01)]

# Define the figure

fig, ax = plt.subplots(1, 1, figsize = (8, 6))

# Make the main plot

k = 0    
for tol in [0, 15]:

    res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
    print(res.shape)
    ax.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

    k += 1

ax.plot(simple_truncation[:, 0], simple_truncation[:, 2], color = color[k])
ax.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k', lw = 1)    

ax.axhline( y = exact[-1, 1], color = 'tab:gray', ls = '--')

ax.set_ylim(0.75, 1.02)
ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$\langle \sigma_x \rangle$', fontsize = 24)
ax.tick_params(axis='both', which='major', labelsize=24)

# Bond dimension inset

insax_bond_dimension = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.2, .675, .70, .3),
                   bbox_transform=ax.transAxes)

insax_bond_dimension.set_yscale('log')

k = 0    

for tol in [0, 15]:

    res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
    insax_bond_dimension.plot(res[:, 0], res[:, 2], color[k])
    k += 1

insax_bond_dimension.tick_params(axis='both', which='major', labelsize=18)
insax_bond_dimension.set_ylabel(r'$D$', fontsize = 24, labelpad = -5)

# Early times inset

insax1 = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.2, .1, .3, .27),
                   bbox_transform=ax.transAxes)

k = 0    

for tol in [0, 15]:

    res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
    print(res.shape)
    insax1.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

    k += 1

insax1.axhline( y = exact[-1, 1], color = 'tab:gray', ls = '--')

insax1.plot(simple_truncation[:, 0], simple_truncation[:, 2], color = color[k])
insax1.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k', lw = 1) 

insax1.set_ylim(0.863, 0.881)
insax1.set_xlim(2, 7)

# Vertical lines for the cuts

for x in [2.6, 3.9, 5.0, 5.7, 6.8, 7.9, 8.6, 9.7, 10.7]:
    insax1.axvline(x = x, color = 'cornflowerblue', ls = '--', linewidth = 1)

for x in [2.6, 3.8, 4.3, 5.4]:
    insax1.axvline(x = x, color = 'lightcoral', ls = '--', linewidth = 1)

insax1.tick_params(axis='both', which='major', labelsize=18)

res_inset1 = mark_inset(ax, insax1, loc1 = 1, loc2 = 3, edgecolor = 'gray', alpha = 0.3)

# Late time inset

insax2 = inset_axes(ax, "100%", "100%",
                    bbox_to_anchor=(.65, .1, .3, .27),
                    bbox_transform=ax.transAxes)

k = 0    

for tol in [0, 15]:

    res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')  
    print(res.shape)       
    insax2.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

    k += 1

insax2.plot(simple_truncation[:, 0], simple_truncation[:, 2], color = color[k])
insax2.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k', lw = 1) 

insax2.axhline( y = exact[-1, 1], color = 'tab:gray', ls = '--')

insax2.set_ylim(0.85, 0.9)
insax2.set_xlim(45, 50)

insax2.tick_params(axis='both', which='major', labelsize=18)

res_inset2 = mark_inset(ax, insax2, loc1 = 2, loc2 = 4, edgecolor = 'gray', alpha = 0.3)

# Save the figure

plt.savefig('auxAux.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )     

plt.show()


