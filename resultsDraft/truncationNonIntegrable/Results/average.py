
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
import subprocess

       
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

color = ['orchid', 'cornflowerblue', 'lightcoral', 'sandybrown', 'red']
k = 0

for J2 in [0.1]:

    fig, ax = plt.subplots()

    axins = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(.65, .67, .3, .3),
                        bbox_transform=ax.transAxes)

    axins2 = inset_axes(ax, "100%", "100%",
                       bbox_to_anchor=(.20, .67, .3, .3),
                       bbox_transform=ax.transAxes)

    for tol in [20, 25, 30, 35][::-1]:

        aux = np.load('./res_tol_entropy_' + str(tol) + '_J2_' + str(J2) + '_.npy')

        aux = aux[1000:]

        ax.plot(aux[:, 0], np.cumsum(aux[:, 4])/(np.arange(len(aux[:, 4]))+1), color = color[k])
        axins.plot(aux[:, 0], aux[:, 2], color = color[k]) 

        # Get the data for the other inset

        aux = aux[aux[:, 0] > 40]
        aux = aux[aux[:, 0] < 50]

        axins2.plot([1e-3*tol], [np.mean(aux[:, 4])], marker = 'o', markerfacecolor = lighten_color(color[k], amount=0.7), markeredgecolor = color[k])
        
        k += 1   

    axins.set_yscale('log')
    ax.set_ylim(0.75, 1.02)
    ax.axhline(y = 0.85453, color = 'k', ls = '--')

    ax.tick_params(axis='both', which='major', labelsize=24)

    ax.set_xlabel(r'$t$', fontsize = 24)
    ax.set_ylabel(r'$\langle X \rangle$', fontsize = 24)

    axins.set_ylabel(r'$D$', fontsize = 16)
    axins2.set_xlabel(r'$S$', fontsize = 16)

    axins.tick_params(axis='both', which='major', labelsize=16)
    axins2.tick_params(axis='both', which='major', labelsize=16)

    ax.set_xticks([0, 10, 20, 30, 40, 50])

    ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
    
    axins2.set_ylim(0.845, 0.855)
    axins2.axhline( y = 0.85453, color = 'k', ls = '--')

    # plt.savefig('complexTruncationNonIntegrable_mag.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 ) 

    plt.show()

'''
lst = np.arange(0, 200, 40)[1:]

ax1.set_xticks(lst)
ax2.set_xticks(lst)
ax1.set_yticks(lst)
ax2.set_yticks(lst)

labels = np.arange(0, 200, 40)[1:] - 100
labels = [r'$' + str(item) + '$' for item in labels]

ax1.set_xticklabels(labels)
ax2.set_xticklabels(labels)
ax1.set_yticklabels(labels)
ax2.set_yticklabels(labels)
'''

