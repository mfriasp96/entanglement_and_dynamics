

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

scan = [2.0, 1.5, 1.0, 0.5]
res_g = []

for g in scan:
    
    aux = np.load('./res_entropy_J1_1.0_J2_0.0_g_' + str(g) + '_h_0.0.npy')
    print(g, aux.shape)

    store = []

    for n in range(len(aux)):

        try:

            aux_t = aux[n]
            aux_t = aux_t[ aux_t[:, 5] > 0.2 ]

            idx = np.argmin(aux_t[:, 4])

            store.append([min(1, g)*aux_t[idx, 0], aux_t[idx, 4], aux_t[idx, 5]])

        except ValueError:

            pass
        
    store = np.array(store)
    store = store[::max(1, int(1/g))]
    print(g, store.shape)
    res_g.append(store) 

# As a function of the block size

scan = [2, 4, 6, 8]
res_size = []     

for size in scan:
    
    aux = np.load('./scalingBlockSize/res_entropy_size' + str(size) + '_J1_1.0_J2_0.0_g_2.0_h_0.0.npy')
    print(size, aux.shape)

    store = []

    for n in range(len(aux)):

        try:

            aux_t = aux[n]
            aux_t = aux_t[ aux_t[:, 5] > 0.2 ]

            idx = np.argmin(aux_t[:, 4])

            store.append([aux_t[idx, 0], aux_t[idx, 4], aux_t[idx, 5]])

        except ValueError:

            pass
        
    store = np.array(store)
    print(size, store.shape)
    res_size.append(store)  

# Then, plot the data as a function of the final value of the coupling and of the block size in the inset

fig, ax = plt.subplots(1, 1, figsize = (8, 6))

colors = ['cornflowerblue', 'orchid', 'lightcoral', 'sandybrown']
markers = ['o', 's', '^', 'd']
k = 0
x, y = [1.4, 4.5, 4, 2], [1e-2, 7e-3, 2e-2, 6e-1]
s = [r'$g = 2.0$', r'$g = 1.5$', r'$g = 1.0$', r'$g = 0.5$']

print('revisar esta cosa')
print([item[-1] for item in res_g])
input()

neg = [r'$E_N = 0.58$', r'$E_N = 0.73$', r'$E_N = 0.99$', r'$E_N \approx 1$']

for n in range(4):

    ax.plot(res_g[n][:, 0], res_g[n][:, 1], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k], label = s[n])
    #ax.text(x = x[n], y = y[n], s = neg[n], color = colors[k], fontsize = 26)
    k += 1


ax.set_yscale('log')
ax.set_xlabel(r'$t$', fontsize = 26)
#ax.set_ylabel(r'$S \left( \rho_{L_f R_f}^{\mathrm{(fast)}} \right)$', fontsize = 26)
ax.set_ylabel(r'$S \left( \rho^{\mathrm{(fast)}} \right)$', fontsize = 26)
ax.tick_params(axis='both', which='major', labelsize=26)
ax.set_ylim(bottom = 5e-4, top = 9.9)

order = [3, 2, 1, 0]
handles, labels = plt.gca().get_legend_handles_labels()
ax.legend([handles[idx] for idx in order],[labels[idx] for idx in order], loc = (-0.05, 1e-4), fontsize = 26, ncol = 2, columnspacing = 0, handletextpad = -0.4, frameon = False, borderaxespad = -0.3)

# CONSTRUCT AN INSET FOR THE SCALING OF THE DISENTANGLING AS A FUNCTION OF THE SYSTEM SIZE

insax = fig.add_axes([0,0,1,1])
insax.set_axes_locator(InsetPosition(ax, [.62, .62, .35, .35]))

insax.tick_params(axis='both', which='major', labelsize=20)

amounts = [0.9, 0.6, 0.4, 0.1]

k = 0

for n in range(4):

    #insax.plot(res_size[n][:, 0], res_size[n][:, 1], markers[k], markerfacecolor = lighten_color(colors[0], amount=amounts[k]), markeredgecolor = colors[0])
    insax.plot(res_g[n][:, 0], res_g[n][:, 2], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k], label = s[n])
    k += 1       

insax.set_ylabel(r'$E_N \left( \rho^{\mathrm{(fast)}} \right) $', fontsize = 20)
insax.set_ylim(0.25, 1)

plt.savefig('entropyDecayIntegrable.svg', bbox_inches='tight', format = 'svg', dpi = 600 )  
plt.show()




