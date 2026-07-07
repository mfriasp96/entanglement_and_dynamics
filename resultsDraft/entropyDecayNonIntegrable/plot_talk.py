

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
import subprocess
from scipy.integrate import quad
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"]})

def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])

mpl.rcParams['lines.markersize'] = 7
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.major.width'] = 2
mpl.rcParams['ytick.major.width'] = 2

#####################################

# First, proccess the data

# As a function of the value of the coupling

scan = [0.0, 0.1, 0.2, 0.3]
res_J2 = []

for J2 in scan:
    
    aux = np.load('./res_entropy_J1_1.0_J2_' + str(J2) + '_g_2.0_h_0.0.npy')
    print(J2, aux.shape)

    store = []

    for n in range(len(aux)):

        try:

            aux_t = aux[n]
            aux_t = aux_t[ aux_t[:, 5] > 0.4 ]

            idx = np.argmin(aux_t[:, 4])

            store.append([aux_t[idx, 0], aux_t[idx, 4], aux_t[idx, 5]])

        except ValueError:

            pass
        
    store = np.array(store)
    print(J2, store.shape)
    res_J2.append(store) 

# Then, plot the data as a function of the final value of the coupling and of the block size in the inset

fig, ax = plt.subplots(1, 1, figsize = (8, 6))

colors = ['cornflowerblue', 'orchid', 'lightcoral', 'sandybrown']
markers = ['o', 's', '^', 'd']
k = 0
s = [r'$J_2 = 0.0$', r'$J_2 = 0.1$', r'$J_2 = 0.2$', r'$J_2 = 0.3$']

for n in range(4):

    ax.plot(res_J2[n][:, 0], res_J2[n][:, 1], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k], label = s[n])
    k += 1

ax.set_xticks(ticks = [2, 3, 4, 5])

ax.set_yscale('log')
ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$S \left( \rho^{\mathrm{(fast)}} \right) $', fontsize = 24)
ax.tick_params(axis='both', which='major', labelsize=24)
ax.legend(loc = 'lower left', fontsize = 24, ncol = 1, columnspacing = 0, handletextpad = -0.4, frameon = False, borderaxespad = 0)

# CONSTRUCT AN INSET FOR THE SCALING OF THE DISENTANGLING AS A FUNCTION OF THE SYSTEM SIZE

insax = fig.add_axes([0,0,1,1])
insax.set_axes_locator(InsetPosition(ax, [.62, .62, .35, .35]))

insax.tick_params(axis='both', which='major', labelsize=20)
insax.tick_params(axis='both', which='minor', labelsize=20)
k = 0

for n in range(4):

    insax.plot(res_J2[n][::2, 0], res_J2[n][::2, 2], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k])
    k += 1       

insax.set_ylabel(r'$E_N \left( \rho^{\mathrm{(fast)}} \right) $', fontsize = 24)
insax.set_ylim(0.25, 1)


plt.savefig('entropyDecayNonIntegrableTalk_2.png', bbox_inches='tight', format = 'png', dpi = 600 )  
plt.show()






