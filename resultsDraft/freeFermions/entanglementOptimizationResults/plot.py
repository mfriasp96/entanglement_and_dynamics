
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
import subprocess
from scipy.integrate import quad
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition

np.set_printoptions(edgeitems = 100)

res = {}

for g in [0.5, 1.0, 1.5, 2.0]:

    print('g', g)

    res_g = []

    for n in range(400):

        aux = []

        try:
            for attempt in range(10):
                aux.append(np.load('./res_g_' + str(g) + '_attempt_' + str(attempt) + '.npy')[n])
                
            aux = np.array(aux)
            aux = aux[ aux[:, 3] > 0.5 ]

            idx = np.argmin(aux[:, 1])

            aux[:, 0] *= min(1, g)

            res_g.append(aux[idx])

        except (IndexError, ValueError) as e:
            pass

    res_g = np.array(res_g)
    print(res_g.shape)

    res_g = res_g[ res_g[:, 0] >= 4]
    res_g = res_g[ res_g[:, 0] <= 9.5]

    if g < 0.9:
        res_g = res_g[::2]

    res[g] = res_g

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

# Plot the data

fig, ax = plt.subplots(1, 1, figsize = (8, 6))

colors = ['orchid', 'cornflowerblue', 'lightcoral', 'sandybrown']
markers = ['o', 's', '^', 'd']
k = 0

for n in range(4):

    g = [2.0, 1.5, 1.0, 0.5]#[0.5, 1.0, 1.5, 2.0]

    ax.plot(res[g[n]][:, 0], res[g[n]][:, 1], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k], label = r'$g = ' + str(g[n]) + '$')
    k += 1


ax.set_yscale('log')
ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$S$', fontsize = 24)
ax.tick_params(axis='both', which='major', labelsize=24)
ax.set_ylim(top = 10)

order = [3, 2, 1, 0]
handles, labels = plt.gca().get_legend_handles_labels()
ax.legend([handles[idx] for idx in order],[labels[idx] for idx in order], loc = 'upper left', fontsize = 24, ncol = 2, columnspacing = -0.4, handletextpad = -0.4, frameon = False, borderaxespad = -0.2)

# CONSTRUCT AN INSET FOR THE SCALING OF THE DISENTANGLING AS A FUNCTION OF THE SYSTEM SIZE

insax = fig.add_axes([0,0,1,1])
insax.set_axes_locator(InsetPosition(ax, [.62, .62, .35, .35]))

k = 0

for n in range(4):

    insax.plot(res[g[n]][:, 0], res[g[n]][:, 3], markers[k], markerfacecolor = lighten_color(colors[k], amount=0.7), markeredgecolor = colors[k])
    k += 1   
    
insax.tick_params(axis='both', which='major', labelsize=20)
insax.set_ylabel(r'$E_N$', fontsize = 24)


plt.savefig('entropyDecayFreeFermions.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )  
plt.show()




