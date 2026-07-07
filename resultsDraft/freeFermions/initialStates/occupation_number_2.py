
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

fig, (ax1, ax2, ax3, ax4) =  plt.subplots(nrows = 1, ncols = 4, figsize = (32, 6))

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

# Plot group velocity, occupation numbers, coherences

color = ['orchid', 'cornflowerblue', 'lightcoral', 'sandybrown']

h = 0.5
h_0, N = 1e5, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax1.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], label = r'$\langle b^\dagger_k b_k \rangle$', ls = '-', c = color[0])
ax1.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], label = r'$\langle b_{-k} b_k \rangle$', ls = '--', c = color[0])
ax1.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], label = r'$v_k^g$', ls = ':', c = 'k')#color[0])
ax1.text(-2.8, 0.85, s = r'$g = 0.5$', fontsize = 30)

h = 1.0
h_0, N = 1e5, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax2.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], ls = '-', c = color[1])
ax2.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], ls = '--', c = color[1])
ax2.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], ls = ':', c = color[1])
ax2.text(-2.8, 0.85, s = r'$g = 1.0$', fontsize = 30)

h = 1.5
h_0, N = 1e5, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax3.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], ls = '-', c = color[2])
ax3.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], ls = '--', c = color[2])
ax3.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], ls = ':', c = color[2])
ax3.text(-2.8, 0.85, s = r'$g = 1.5$', fontsize = 30)

h = 2.0
h_0, N = 1e5, 10001
momenta = np.arange( -(N-1)/2, (N-1)/2)

ax4.plot(2*np.pi*momenta/N, [1 - occupation_number_plus_k(k, h_0, h, N) for k in momenta], label = r'$\langle b^\dagger_k b_k \rangle$', ls = '-', c = color[3])
ax4.plot(2*np.pi*momenta/N, [coherence(k, h_0, h, N) for k in momenta], label = r'$\langle b_{-k} b_k \rangle$', ls = '--', c = color[3])
ax4.plot(2*np.pi*momenta/N, [group_velocity(k, h, N) for k in momenta], label = r'$v_k^g$', ls = ':', c = color[3])
ax4.text(-2.8, 0.85, s = r'$g = 2.0$', fontsize = 30)

# Make the legend

ax1.legend(loc = 'lower right', fontsize = 32, frameon = False, borderaxespad = 0, handletextpad = 0.5)

leg = ax1.get_legend()
hl_dict = {handle.get_label(): handle for handle in leg.legendHandles}

print(hl_dict)

hl_dict[r'$\langle b^\dagger_k b_k \rangle$'].set_color('black')
hl_dict[r'$\langle b_{-k} b_k \rangle$'].set_color('black')
hl_dict[r'$v_k^g$'].set_color('black')

# Rest of the stuff

ax1.axhline(y = 0, color = 'tab:gray', ls = '-', lw = 2)
ax2.axhline(y = 0, color = 'tab:gray', ls = '-', lw = 2)
ax3.axhline(y = 0, color = 'tab:gray', ls = '-', lw = 2)
ax4.axhline(y = 0, color = 'tab:gray', ls = '-', lw = 2)

ax1.set_xlabel(r'$k$', fontsize = 32, labelpad = 1.0)
ax2.set_xlabel(r'$k$', fontsize = 32, labelpad = 1.0)
ax3.set_xlabel(r'$k$', fontsize = 32, labelpad = 1.0)
ax4.set_xlabel(r'$k$', fontsize = 32, labelpad = 1.0)

ax1.set_ylim(-1.1, 1.1)
ax2.set_ylim(-1.1, 1.1)
ax3.set_ylim(-1.1, 1.1)
ax4.set_ylim(-1.1, 1.1)

ax1.tick_params(axis='both', which='major', labelsize=32)
ax2.tick_params(axis='both', which='major', labelsize=32)
ax3.tick_params(axis='both', which='major', labelsize=32)
ax4.tick_params(axis='both', which='major', labelsize=32)

plt.savefig('occupation_number.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )

plt.show()


