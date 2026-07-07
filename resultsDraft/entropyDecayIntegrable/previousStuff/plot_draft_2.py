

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

scan = [0.5, 1.0, 1.5]
fig, ax = plt.subplots(1, 1, figsize = (8, 6))

ax_neg = ax.twinx()

colors = ['C0', 'C1', 'C2', 'C3']
k = 0
darkness = [0.25, 0.5, 0.75]

for g in scan:

    print('g', g)
    res = np.load('./res_not_so_large_dim_entropy_J1_1.0_J2_0.0_g_' + str(g) + '_h_0.0.npy')

    aux = []    

    for n in range(len(res)):

        res_t = res[n]
        res_t = res_t[ res_t[:, 5] > 0.2 ]

        idx = np.argmin(res_t[:, 4])

        aux.append([min(1, g)*res_t[idx, 0], res_t[idx, 4], res_t[idx, 5]])

    aux = np.array(aux)

    period = int(max(1, 1/g))

    ax.plot(aux[::period, 0], aux[::period, 1], 'o', markerfacecolor = lighten_color(colors[0], amount=darkness[k]), markeredgecolor = colors[0])
    ax_neg.plot(aux[::period, 0], aux[::period, 2], 'o', markerfacecolor = lighten_color(colors[1], amount=darkness[k]), markeredgecolor = colors[1])

    k += 1

ax.set_ylim(1e-4, 5)
ax_neg.set_ylim(-0.4, 1.1)

ax.set_yscale('log')
ax.set_xlabel(r'$t$', fontsize = 24)

ax.tick_params(axis='both', which='major', labelsize=24)
ax.tick_params(axis ='y', labelcolor = colors[0])
ax_neg.tick_params(axis='both', which='major', labelsize=24)
ax_neg.tick_params(axis = 'y', labelcolor = colors[1])

# CONSTRUCT AN INSET FOR THE SCALING OF THE DISENTANGLING AS A FUNCTION OF THE SYSTEM SIZE


insax_size = fig.add_axes([0,0,1,1])
insax_size.set_axes_locator(InsetPosition(ax, [.1, .1, .35, .35]))

insax_neg = insax_size.twinx()
insax_neg.set_axes_locator(InsetPosition(ax, [.1, .1, .35, .35]))

insax_size.tick_params(axis='both', which='major', labelsize=16)
insax_size.tick_params(axis = 'y', labelcolor = colors[0])
insax_neg.tick_params(axis='both', which='major', labelsize=16, labelcolor = colors[3])
insax_neg.tick_params(axis = 'y', labelcolor = colors[1])


colors = ['C0', 'C1', 'C2', 'C3']
k = 0
darkness = [0.1, 0.325, 0.675, 0.9]

for size in [2, 4, 6, 8]:

    res = [np.load('./res_g150_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy') for attempt in range(1, 11)]
    aux = []
    leng = max([len(item) for item in res])

    for n in range(leng):

        check = []

        for attempt in range(10):

            try:
                check.append(res[attempt][n])
            except:
                pass

        check = np.array(check)
        check = check[ check[:, 3] > 0.2 ]

        if check.size != 0:

            idx = np.argmin(check[:, 2])
            aux.append([check[idx, 1], check[idx, 2], check[idx, 3]])

    aux = np.array(aux)
    
    insax_size.plot(aux[::2, 0], aux[::2, 1], 'o', markerfacecolor = lighten_color(colors[0], amount=darkness[k]), markeredgecolor = colors[0], markersize = 4)
    insax_neg.plot(aux[::2, 0], aux[::2, 2], 'o', markerfacecolor = lighten_color(colors[1], amount=darkness[k]), markeredgecolor = colors[1], markersize = 4)

    k += 1           

insax_size.set_yscale('log')

'''
ax.set_zorder(1)
ax.set_frame_on(False)
insax_size.set_zorder(1)
insax_size.set_frame_on(False)
'''

plt.savefig('entropyDecayIntegrable2.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )  
plt.show()


