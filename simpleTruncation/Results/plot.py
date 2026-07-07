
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

#####################################

res, resExact = np.load('./res.npy'), np.load('./../../exactSolution.npy')[:1000]

ax.plot(res[:, 0], res[:, 2], 'o')
ax.plot(resExact[:, 0], resExact[:, 1], color = 'k')

ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$\langle X \rangle$', fontsize = 24)

ax.tick_params(axis='both', which='major', labelsize=24)

####################################### INSET FIRST TRUNCATION

insax1 = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.15, .6, .35, .35),
                   bbox_transform=ax.transAxes)

insax1.plot(res[:, 0], res[:, 2], 'o')
insax1.plot(resExact[:, 0], resExact[:, 1], color = 'k')

insax1.set_ylim(0.77, 0.785)
insax1.set_xlim(3.8, 5)

insax1.tick_params(axis='both', which='major', labelsize=24)

res_inset1 = mark_inset(ax, insax1, loc1 = 2, loc2 = 4, edgecolor = 'gray')

####################################### INSET SECOND TRUNCATION

insax2 = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.625, .6, .35, .35),
                   bbox_transform=ax.transAxes)

insax2.plot(res[:, 0], res[:, 2], 'o')
insax2.plot(resExact[:, 0], resExact[:, 1], color = 'k')

insax2.set_ylim(0.77, 0.78)
insax2.set_xlim(5.5, 6.5)

insax2.tick_params(axis='both', which='major', labelsize=24)

res_inset2 = mark_inset(ax, insax2, loc1 = 2, loc2 = 4, edgecolor = 'gray')

plt.savefig('simpleTruncation.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )
plt.show()

