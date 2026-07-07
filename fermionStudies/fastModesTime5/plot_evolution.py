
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

res1, res2, res3 = np.load('fastModes0.npy'), np.load('fastModes1.npy'), np.load('fastModes5.npy')
idxL, idxR = 350, 450
res1, res2, res3 = res1[idxL:idxR], res2[idxL:idxR], res3[idxL:idxR]
res1, res2, res3 = res1[:, idxL:idxR], res2[:, idxL:idxR], res3[:, idxL:idxR]

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 6))

left, right = -50, 50
bottom, top = -50, 50
extent = [left, right, bottom, top]


axes[0].imshow(abs(res1)**2, extent = extent)
axes[1].imshow(abs(res2)**2, extent = extent)
axes[2].imshow(abs(res3)**2, extent = extent)


axes[0].set_title(r'$t = 5 + 0$')
axes[1].set_title(r'$t = 5 + 10$')
axes[2].set_title(r'$t = 5 + 50$')

plt.savefig('coherenceSpread.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )
plt.show()


fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 6))

res1, res2, res3 = np.load('fastModes0.npy'), np.load('fastModes1.npy'), np.load('fastModes9.npy')
N = 800
res1, res2, res3 = res1[:N, :N], res2[:N, :N], res3[:N, :N]
res1, res2, res3 = res1*np.conj(res1), res2*np.conj(res2), res3*np.conj(res3)

res1, res2, res3 = [np.trace(res1, offset = n) for n in range(-N, N)], [np.trace(res2, offset = n) for n in range(-N, N)], [np.trace(res3, offset = n) for n in range(-N, N)]
res1, res2, res3 = np.array(res1), np.array(res2), np.array(res3)
res1, res2, res3 = res1/res1.sum(), res2/res2.sum(), res3/res3.sum()

ax.plot([n for n in range(-100, 100)], res1[N-100:N+100], 'o', label = r'$t = 5+0$')
ax.plot([n for n in range(-100, 100)], res2[N-100:N+100], 'o', label = r'$t = 5+10$')
ax.plot([n for n in range(-100, 100)], res3[N-100:N+100], 'o', label = r'$t = 5+50$')

ax.tick_params(axis='both', which='major', labelsize=24)
ax.tick_params(axis='both', which='major', labelsize=24)
plt.legend(fontsize = 24, loc = 'upper left', handletextpad = 0)

plt.savefig('coherenceSpread2.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )
plt.show()



