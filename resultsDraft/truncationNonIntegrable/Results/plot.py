
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl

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

'''
mpl.rcParams['lines.markersize'] = 7
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.major.width'] = 2
mpl.rcParams['ytick.major.width'] = 2
'''

for J2 in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:

    fig, ax = plt.subplots()
    fig.suptitle(r'$J_2 = ' + str(J2) + '$')

    axins = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(.05, .05, .3, .3),
                        bbox_transform=ax.transAxes)

    for tol in [15, 20, 25, 30, 35, 40, 45][::-1]:

        aux = np.load('./res_tol_entropy_' + str(tol) + '_J2_' + str(J2) + '_.npy')

        ax.plot(aux[:, 0], aux[:, 3])
        axins.plot(aux[:, 0], aux[:, 2])    

    axins.set_yscale('log')

    ax.set_ylim(1.96, 2.02)
    ax.axhline( y = 2, color = 'k', ls = '--')

    plt.savefig('ene_J2_' + str(J2) + '.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 ) 

    plt.show()

    fig, ax = plt.subplots()
    fig.suptitle(r'$J_2 = ' + str(J2) + '$')

    '''
    axins = inset_axes(ax, width="100%", height="100%",
                        bbox_to_anchor=(.65, .65, .3, .3),
                        bbox_transform=ax.transAxes)
    '''

    for tol in [15, 20, 25, 30, 35, 40, 45][::-1]:

        aux = np.load('./res_tol_entropy_' + str(tol) + '_J2_' + str(J2) + '_.npy')

        ax.plot(aux[:, 0], aux[:, 4])

    #ax.axhline(y = 0.8750, color = 'k', ls = 'solid', label = 'GGE')
    ax.axhline(y = 0.854, color = 'k', ls = 'dashdot', label = 'Diagonal ensemble')
    ax.axhline(y = 0.841, color = 'k', ls = 'dashed', label = 'Thermal state in the correct sector')
    #ax.axhline(y = 0.8296, color = 'k', ls = 'dashed', label = 'Thermal J2 = 0.1')

    ax.legend()

    plt.savefig('mag_J2_' + str(J2) + '.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 ) 

    plt.show()
        
