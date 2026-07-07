
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
import subprocess
from scipy.integrate import quad

def exactDispersionRelation(J, g, k):
    return abs(J) * np.sqrt(np.sin(k) ** 2 + (g - np.cos(k)) ** 2)

def gl(g, l, t):
    def func(phi):
        e = exactDispersionRelation(1, g, phi)
        return np.exp(-1j * phi * l) * (np.cos(phi) - g - 1j * np.sin(phi)) * (
                    g - np.cos(phi) - 1j * np.sin(phi) * np.cos(2 * e * t)) / e ** 2

    def realFunc(phi):
        return np.real(func(phi))

    def imagFunc(phi):
        return np.imag(func(phi))

    realIntegral = quad(realFunc, 0, 2 * np.pi)
    imagIntegral = quad(imagFunc, 0, 2 * np.pi)

    return realIntegral[0] / (2 * np.pi) + 1j * imagIntegral[0] / (2 * np.pi)


def fl(g, l, t):
    def func(phi):
        e = exactDispersionRelation(1, g, phi)
        return np.exp(-1j * phi * l) * np.sin(phi) * np.sin(2 * e * t) / e

    def realFunc(phi):
        return np.real(func(phi))

    def imagFunc(phi):
        return np.imag(func(phi))

    realIntegral = quad(realFunc, 0, 2 * np.pi)
    imagIntegral = quad(imagFunc, 0, 2 * np.pi)

    return realIntegral[0] / (-1j * 2 * np.pi) + 1j * imagIntegral[0] / (-1j * 2 * np.pi)


def exactEntanglementEntropy(g, L, t):
    def P(g, l, t):
        return np.array([[-fl(g, l, t), gl(g, l, t)], [-gl(g, -l, t), fl(g, l, t)]])

    correlationMatrix = np.zeros((2 * L, 2 * L), dtype=np.complex128)

    for row in range(L):
        for column in range(L):
            l = row - column
            correlationMatrix[2 * row:2 * (row + 1), 2 * column:2 * (column + 1)] = P(g, l, t)

    schValues = np.real(1j * np.linalg.eig(correlationMatrix)[0])
    schValues = schValues[schValues > 0]
    schValues[schValues > 1] = 1

    def H(x):
        if (x > 0) and (x < 1):
            return (- (1 + x) * np.log2(1 / 2 + x / 2) - (1 - x) * np.log2(1 / 2 - x / 2)) / 2
        else:
            return 0

    schValues = [H(item) for item in schValues]
    return sum(schValues)

def entanglementSpectrum(g, L, t):
    def P(g, l, t):
        return np.array([[-fl(g, l, t), gl(g, l, t)], [-gl(g, -l, t), fl(g, l, t)]])

    correlationMatrix = np.zeros((2 * L, 2 * L), dtype=np.complex128)

    for row in range(L):
        for column in range(L):
            l = row - column
            correlationMatrix[2 * row:2 * (row + 1), 2 * column:2 * (column + 1)] = P(g, l, t)

    schValues = np.real(1j * np.linalg.eig(correlationMatrix)[0])
    schValues = schValues[schValues > 0]
    schValues[schValues > 1] = 1

    def spectrum(x):
        return np.log((1+x)/(1-x))/2

    schValues = [spectrum(item) for item in schValues]
    schValues.sort()
    return schValues


def exactTransverseMagnetization(t, J, g):

    return (1/np.pi)*quad(lambda k:
        (np.cos(2*exactDispersionRelation(J, g, k)*t)*np.sin(k)**2 + (np.cos(k) - g)**2)/exactDispersionRelation(J, g, k)**2, 0, np.pi)[0]
       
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

for g in [2]:

    exact = np.zeros((len(np.arange(0, 50, 0.1)), 2), dtype = complex)
    exact[:, 0] = np.arange(0, 50, 0.1)
    exact[:, 1] = [exactTransverseMagnetization(2*t, J = 1, g = g) for t in np.arange(0, 50, 0.1)]

    fig, ax = plt.subplots(1, 1, figsize = (8, 6))
    color = ['C0', 'C1']
    k = 0    

    #fig.suptitle(r'$g = \infty \rightarrow g = 2$', fontsize = 24)

    insax_bond_dimension = inset_axes(ax, "100%", "100%",
                       bbox_to_anchor=(.2, .675, .70, .3),
                       bbox_transform=ax.transAxes)

    insax_bond_dimension.set_yscale('log')

    color = ['C0', 'C1']
    k = 0    

    for tol in [0, 15]:

        res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
        print(res.shape)
        insax_bond_dimension.plot(res[:, 0], res[:, 2], color[k])
        k += 1

    insax_bond_dimension.tick_params(axis='both', which='major', labelsize=16)
    insax_bond_dimension.set_ylabel(r'$D$', fontsize = 24, labelpad = -5)

    color = ['C0', 'C1']
    k = 0   

    for tol in [0, 15]:

        res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
        print(res.shape)
        ax.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

        k += 1

    ax.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k')    
    ax.set_ylim(0.75, 1.02)
    ax.set_xlabel(r'$t$', fontsize = 24)
    ax.set_ylabel(r'$\langle X \rangle$', fontsize = 24, labelpad = 5)
    ax.tick_params(axis='both', which='major', labelsize=24)

    insax1 = inset_axes(ax, "100%", "100%",
                       bbox_to_anchor=(.2, .1, .3, .27),
                       bbox_transform=ax.transAxes)

    color = ['C0', 'C1']
    k = 0    

    for tol in [0, 15]:

        res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')
        print(res.shape)
        insax1.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

        k += 1

    insax1.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k') 

    insax1.set_ylim(0.85, 0.9)
    insax1.set_xlim(1, 8)

    # Vertical lines for the cuts

    for x in [2.6, 3.9, 5.0, 5.7, 6.8, 7.9, 8.6, 9.7, 10.7]:
        insax1.axvline(x = x, color = 'k', ls = '--', linewidth = 1)

    insax1.tick_params(axis='both', which='major', labelsize=16)

    res_inset1 = mark_inset(ax, insax1, loc1 = 1, loc2 = 3, edgecolor = 'gray', alpha = 0.3)

    insax2 = inset_axes(ax, "100%", "100%",
                       bbox_to_anchor=(.65, .1, .3, .27),
                       bbox_transform=ax.transAxes)

    color = ['C0', 'C1']
    k = 0    

    for tol in [0, 15]:

        res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')  
        print(res.shape)       
        insax2.plot(res[:, 0], res[:, 4]/res[:, 3], color[k])

        k += 1

    insax2.plot(exact[:, 0], exact[:, 1], ls = '--', color = 'k') 

    insax2.set_ylim(0.85, 0.9)
    insax2.set_xlim(45, 50)

    insax2.tick_params(axis='both', which='major', labelsize=16)

    res_inset2 = mark_inset(ax, insax2, loc1 = 2, loc2 = 4, edgecolor = 'gray', alpha = 0.3)

    plt.savefig('luca.pdf', bbox_inches='tight', format = 'pdf', dpi = 600 )   

    plt.show()


