
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
mpl.rcParams['lines.linewidth'] = 3

res1, res2, res3 = np.load('res0.5.npy'), np.load('res1.0.npy'), np.load('res1.5.npy')

res1 = res1[res1[:, 0] > 4]
res2 = res2[res2[:, 0] > 4]
res3 = res3[res3[:, 0] > 4]

res1 = res1[res1[:, 3] > 0.7]

fig, ax1 = plt.subplots()

ax1.plot(res1[:, 0], res1[:, 1], 'oC0', label = r'$g = 0.5$')
ax1.plot(res2[:, 0], res2[:, 1], 'oC1', label = r'$g = 1.0$')
ax1.plot(res3[:, 0], res3[:, 1], 'oC2', label = r'$g = 1.5$')

ax1.set_yscale('log')

ax2 = ax1.twinx()

ax2.plot(res1[:, 0], res1[:, 3], '+C0')
ax2.plot(res2[:, 0], res2[:, 3], '+C1')
ax2.plot(res3[:, 0], res3[:, 3], '+C2')

ax2.set_ylim(-0.05, 1.05)

ax1.tick_params(axis='both', which='major', labelsize=24)
ax2.tick_params(axis='both', which='major', labelsize=24)

ax1.legend(loc = 'lower right', fontsize = 24)

ax1.set_ylabel(r'$S$', fontsize = 24)
ax2.set_ylabel(r'$E$', fontsize = 24)

ax1.set_xlabel(r'$t$', fontsize = 24)

plt.savefig('fermion_negativities.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )

plt.show()
