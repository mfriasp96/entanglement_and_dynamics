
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

color = ['cornflowerblue', 'lightcoral', 'sandybrown', 'orchid']
k = 0
J2 = 0.1

# Define the figure and the insets

fig, ax = plt.subplots(1, 1, figsize = (8, 6))

axins_l = inset_axes(ax, width="100%", height="100%",
                    bbox_to_anchor=(.64, .67, .15, .3),
                    bbox_transform=ax.transAxes)

axins_r = inset_axes(ax, width="100%", height="100%",
                    bbox_to_anchor=(.8, .67, .15, .3),
                    bbox_transform=ax.transAxes)

axins2 = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.20, .67, .3, .3),
                   bbox_transform=ax.transAxes)

insax_average = inset_axes(ax, "100%", "100%",
                   bbox_to_anchor=(.2, .1, .70, .25),
                   bbox_transform=ax.transAxes)

# Plot the results for the different tolerances


for tol in [0, 20, 25, 30][::-1]:

    aux = np.load('./res_tol_entropy_' + str(tol) + '_J2_' + str(J2) + '_.npy')

    ax.plot(aux[:, 0], aux[:, 4], color = color[k])
    axins_l.plot(aux[:, 0], aux[:, 2], color = color[k]) 
    axins_r.plot(aux[:, 0], aux[:, 2], color = color[k])

    insax_average.plot(aux[:, 0], np.cumsum(aux[:, 4])/(np.arange(len(aux[:, 4])) + 1), color = color[k])

    # Get the data for the other inset

    axins2.plot([1e-3*tol], [np.mean(aux[:, 4])], marker = 'o', markerfacecolor = lighten_color(color[k], amount=0.7), markeredgecolor = color[k])

    k += 1   

axins_l.spines['right'].set_visible(False)
axins_r.spines['left'].set_visible(False)

axins_l.set_yscale('log')
axins_r.set_yscale('log')

ax.set_ylim(0.75, 1.02)
ax.axhline(y = 0.85453, color = 'tab:gray', ls = '--')

insax_average.tick_params(axis='both', which='major', labelsize=18)
insax_average.axhline(y = 0.85453, color = 'tab:gray', ls = '--')

axins_l.set_xlim(-2, 14)
axins_r.set_xlim(36, 52)
axins2.set_xlim(0.017, 0.033)

ax.tick_params(axis='both', which='major', labelsize=24)

ax.set_xlabel(r'$t$', fontsize = 24)
ax.set_ylabel(r'$\langle \sigma_x \rangle$', fontsize = 24)

axins_l.set_ylabel(r'$D$', fontsize = 18)
axins2.set_xlabel(r'$\eta_S$', fontsize = 18)

axins_l.tick_params(axis='both', which='major', labelsize=18)
axins_r.tick_params(axis='both', which='major', labelsize=18)
axins2.tick_params(axis='both', which='major', labelsize=18)

axins_r.set_yticks([])
axins_r.set_yticks([], minor=True)

ax.set_xticks([0, 10, 20, 30, 40, 50])

ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0])

axins2.set_ylim(0.845, 0.855)
axins2.axhline( y = 0.85453, color = 'tab:gray', ls = '--')

insax_average.set_ylim(0.84, 0.86)  

d, o = .015, .01  # how big to make the diagonal lines in axes coordinates
# arguments to pass plot, just so we don't keep repeating them
kwargs = dict(transform=axins_l.transAxes, color='k', clip_on=False)
axins_l.plot((1-d+o, 1+d+o), (-2*d, +2*d), **kwargs)
axins_l.plot((1-d+o, 1+d+o), (1-2*d, 1+2*d), **kwargs)

kwargs.update(transform=axins_r.transAxes)  # switch to the bottom axes
axins_r.plot((-d-o, +d-o), (1-2*d, 1+2*d), **kwargs)
axins_r.plot((-d-o, +d-o), (-2*d, +2*d), **kwargs)

plt.savefig('truncationNonIntegrable.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 ) 

plt.show()


