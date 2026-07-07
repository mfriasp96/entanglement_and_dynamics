
import numpy as np
import matplotlib.pyplot as plt
from matrixProductStates import mps, fixedMPS
from scipy.linalg import expm
from copy import deepcopy

np.set_printoptions(precision = 2, linewidth = 1000)

N, J1, J2, g, h, deltaT = 8, 1, 0.1, 2, 0, 0.001

H = mps.nextTearestNeighbourIsingMPO(J1, J2, g, h, N)
psi = mps(N, dPhys = 2, dVirt = 2, A = [np.eye(2).reshape(2, 2, 1, 1)/np.sqrt(2)]*N)

iden = fixedMPS(N, dPhys = 2, dVirt = 2, A = [np.eye(2).reshape(2, 2, 1, 1)]*N)

proj = np.zeros((2, 2, 2, 2), dtype = complex)
proj[:, :, 0, 0], proj[:, :, 1, 1] = mps.sigma0, mps.sigmaX

l, r = np.ones((1, 2), dtype = complex)/2, np.ones((2, 1), dtype = complex)

l, r = np.tensordot(proj, l, axes = (2, 1)), np.tensordot(proj, r, axes = (-1, 0))
l, r = np.transpose(l, axes = (0, 1, 3, 2)), r

proj = fixedMPS(N, dPhys = 2, dVirt = 2, A = [l] + [proj]*(N-2) + [r])

beta = 0

for n in range(1000):

    print([item.shape[2] for item in psi.A])

    psi.timeDependentVariationalPrincipleStep(H, deltaT)
    beta += deltaT

    ########################################################3

    print('non projected ene', psi.expectationValue(H)/(N*psi.expectationValue(iden)), 'beta', beta)

    rho = psi.reducedDensityMatrix(int(N/2) - 1)
    rho /= np.trace(rho)

    print('non projected sigmaX', np.trace(rho@mps.sigmaX))

    #####################################################333

    projThermalState = deepcopy(psi)
    projThermalState.applyMPO(proj)

    print('ene', projThermalState.expectationValue(H)/(N*projThermalState.expectationValue(iden)), 'beta', beta)

    rho = projThermalState.reducedDensityMatrix(int(N/2) - 1)
    rho /= np.trace(rho)

    print('sigmaX', np.trace(rho@mps.sigmaX))


    

    
    

