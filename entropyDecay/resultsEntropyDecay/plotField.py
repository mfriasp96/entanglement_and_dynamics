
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

size, attempt = 2, 1

fig, (ax1, ax2) =  plt.subplots(nrows = 1, ncols = 2, figsize = (12, 6))

#####################################

g = 0.5

res = np.load('./v1/res_g' + str(round(100*g)) + '_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy')

ax1.plot(res[:, 1], res[:, 2], 'o')
ax2.plot(res[:, 1], res[:, 3], 'o', label = r'$g = ' + str(g) + '$')

g = 0.5

res = np.load('./v2/res_g' + str(round(100*g)) + '_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy')

ax1.plot(res[:, 1], res[:, 2], 'o')
ax2.plot(res[:, 1], res[:, 3], 'o', label = r'$g = ' + str(g) + '$')

g = 0.5

res = np.load('./v3/res_g' + str(round(100*g)) + '_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy')

ax1.plot(res[:, 1], res[:, 2], 'o')
ax2.plot(res[:, 1], res[:, 3], 'o', label = r'$g = ' + str(g) + '$')

####################################
'''
g = 1.0

res = np.load('./v1/res_g' + str(round(100*g)) + '_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy')

ax1.plot(res[:, 1], res[:, 2], 'o')
ax2.plot(res[:, 1], res[:, 3], 'o', label = r'$g = ' + str(g) + '$')

#####################################

g = 1.5

res = np.load('./v1/res_g' + str(round(100*g)) + '_blockSize' + str(size) + '_attempt' + str(attempt) + '.npy')

ax1.plot(res[:, 1], res[:, 2], 'o')
ax2.plot(res[:, 1], res[:, 3], 'o', label = r'$g = ' + str(g) + '$')

'''

ax1.set_xlabel(r'$t$', fontsize = 24)
ax2.set_xlabel(r'$t$', fontsize = 24)

ax1.set_ylabel(r'$S$', fontsize = 24, labelpad = 1.0)
ax2.set_ylabel(r'$E$', fontsize = 24, labelpad = 1.0)

ax2.legend(prop={'size': 15})
ax1.tick_params(axis='both', which='major', labelsize=24)
ax2.tick_params(axis='both', which='major', labelsize=24)
ax1.set_yscale('log')
plt.savefig('plotField.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )
plt.show()

