
import numpy as np
import matplotlib.pyplot as plt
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

for g in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2]:

    fig, axs = plt.subplots(1, 3, figsize = (18, 6))
    color = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6']
    k = 0    

    fig.suptitle('g = ' + str(g))

    for tol in [0, 5, 10, 15, 20, 25, 30]:

        res = np.load('./res_tol_entropy' + str(tol) + '_g' + str(g) + '_.npy')

        axs[0].plot(res[:, 0], res[:, 4]/res[:, 3], color[k])
        axs[1].plot(res[:, 0], res[:, 5]/res[:, 3], color[k])
        axs[2].plot(res[:, 0], res[:, 2], color[k])

        k += 1

    axs[0].plot(np.arange(0, 50, 0.1), [exactTransverseMagnetization(2*t, J = 1, g = g) for t in np.arange(0, 50, 0.1)], ls = '--', color = 'k')    
    axs[1].plot(np.arange(0, 50, 0.1), g*np.ones((len(np.arange(0, 50, 0.1)))), ls = '--', color = 'k')
    axs[2].set_yscale('log')

    plt.show()

        


