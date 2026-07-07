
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

fig, (ax1, ax2, ax3) =  plt.subplots(nrows = 1, ncols = 3, figsize = (12, 5))

'''
ax1.set_xlabel(r'$t$', fontsize = 24)
ax2.set_xlabel(r'$t$', fontsize = 24)

ax1.set_ylabel(r'$S$', fontsize = 24, labelpad = 1.0)
ax2.set_ylabel(r'$E$', fontsize = 24, labelpad = 1.0)

ax2.legend(prop={'size': 15})

'''
def dispersion_relation(k, h, N):
    return np.sqrt( (h - np.cos( 2*np.pi*k/N ) )**2 + np.sin( 2*np.pi*k/N )**2 )

def bogoliouv_angle(k, h, N):

    mat = np.zeros((2, 2), dtype = complex)

    mat[0, 0], mat[1, 1] = h/2 - np.cos(2*np.pi*k/N), -h/2
    mat[0, 1], mat[1, 0] = 1j*np.sin(2*np.pi*k/N)/2, -1j*np.sin(2*np.pi*k/N)/2

    theta1 = np.arctan2(np.sin(2*np.pi*k/N)/(np.cos(2*np.pi*k/N) - h), 1)
    theta2 = np.arctan2(-np.sin(2*np.pi*k/N)/(np.cos(2*np.pi*k/N) - h), -1)

    c_basis = np.zeros((2, 2), dtype = complex)

    c_basis[0, 0], c_basis[1, 1] = np.cos(theta1/2), np.cos(theta1/2)
    c_basis[0, 1], c_basis[1, 0] = 1j*np.sin(theta1/2), 1j*np.sin(theta1/2)

    mat = c_basis.T.conj()@mat@c_basis

    if mat[0, 0] >= mat[1, 1]:
        return theta1

    else:
        return theta2

def occupation_number_plus_k(k, h_0, h, N):
    return 1/2 + np.cos(bogoliouv_angle(k, h_0, N) - bogoliouv_angle(k, h, N))/2

def occupation_number_minus_k(k, h_0, h, N):
    return 1/2 - np.cos(bogoliouv_angle(k, h_0, N) - bogoliouv_angle(k, h, N))/2

def coherence(k, h_0, h, N):
    return np.sin(bogoliouv_angle(k, h_0, N) - bogoliouv_angle(k, h, N))/2

def group_velocity(k, h, N):
    return h*np.sin( 2*np.pi*k/N )/dispersion_relation(k, h, N)

h_0, h, N = 1e5, .9, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax1.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], label = 'occupation number +k', ls = '-', c = 'C1')
ax1.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], label = 'coherence between opposite momenta', ls = '-', c = 'C3')
ax1.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], label = 'group velocity', ls = '-', c = 'C4')

h_0, h, N = 1e5, .5, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax2.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], ls = '--', c = 'C1')
ax2.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], ls = '--', c = 'C3')
ax2.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], ls = '--', c = 'C4')

h_0, h, N = 1e5, .1, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax3.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], ls = ':', c = 'C1')
ax3.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], ls = ':', c = 'C3')
ax3.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], ls = ':', c = 'C4')

ax1.axhline(y = 0, color = 'k', ls = '--')
ax2.axhline(y = 0, color = 'k', ls = '--')
ax3.axhline(y = 0, color = 'k', ls = '--')

ax1.set_xlabel(r'$k$', fontsize = 24, labelpad = 1.0)
ax2.set_xlabel(r'$k$', fontsize = 24, labelpad = 1.0)
ax3.set_xlabel(r'$k$', fontsize = 24, labelpad = 1.0)

ax1.set_ylim(-1.1, 1.1)
ax2.set_ylim(-1.1, 1.1)
ax3.set_ylim(-1.1, 1.1)

ax1.tick_params(axis='both', which='major', labelsize=24)
ax2.tick_params(axis='both', which='major', labelsize=24)
ax3.tick_params(axis='both', which='major', labelsize=24)

lines = ax3.get_lines()
legend3 = ax3.legend(lines, ["Occupation number", "Coherence between opposite momenta", "Group velocity"])
ax3.add_artist(legend3)

#plt.savefig('occupation_number.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )

plt.show()


