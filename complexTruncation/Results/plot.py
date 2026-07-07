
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

fig, ax = plt.subplots(figsize=(12, 8))

###############################
ent = [8, 12, 16, 20]#[8, 10, 12, 14, 16, 18, 20]

for it in ent[::-1]:

    res = np.load('./res_entropy' + str(it) + '.npy')
    aux = np.arange(0, len(res)) + 1
    ax.plot(aux/100, res[:, 2], 'o', label = 'Tol = ' + str(it*0.001))

ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$\langle X \rangle$', fontsize = 24)

ax.tick_params(axis='both', which='major', labelsize=24)

####################################### INSET

resExact = np.load('./../../exactSolution.npy')
ax.plot(resExact[:, 0], resExact[:, 1], color = 'k')


insax = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.20, .55, .38, .38),
                   bbox_transform=ax.transAxes)

for it in ent[::-1]:

    res = np.load('./res_entropy' + str(it) + '.npy')
    l = len(res)
    insax.plot(resExact[:l, 0], abs(resExact[:l, 1] - res[:l, 2]), 'o')


insax.tick_params(axis='both', which='major', labelsize=24)
insax.set_yscale('log')
insax.set_yticks([1e-7, 1e-5, 1e-3])

ax.legend(fontsize = 24)

plt.savefig('complexTruncation.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )
plt.show()

