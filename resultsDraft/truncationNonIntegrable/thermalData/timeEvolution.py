
import numpy as np
from uMPS import *
import time
from scipy.sparse.linalg import svds

startTime = time.time()

psi = uMPS([ np.eye(4).reshape(4, 4, 1, 1)/4, np.ones((1, 1, 1, 1))])
N, deltaT, xc, blockSize = 50000, 0.001j, 2000, 2
J1, J2, g, h = 1, 0.0, 2.0, 0

uOneBody, uTwoBody, uThreeBody = uMPS.blockNextNearestNeighbourIsingMPO(J1, J2, g, h, deltaT)

# Construct the projector in a given parity sector. The symmetry is given by \prod_n X_n, and the
# initial state is invariant under it . Then, the projector is
# 1/2*( I + \prod_n X_n)

proj = np.zeros((2, 2, 2, 2), dtype = complex)
proj[:, :, 0, 0] = np.eye(2)
proj[:, :, 1, 1] = np.array([[1, 0], 
                             [0, -1]])

proj = np.tensordot(proj, proj, axes = (2, 3))
proj = np.transpose(proj, axes = (0, 3, 2, 5, 1, 4))
proj = proj.reshape(4, 2, 2, 4)

proj = [proj, np.eye(2).reshape(1, 2, 2, 1)]

res, neg = [], []

for step in range(N):   

    psi.applyMPO(uOneBody)
    psi.applyMPO(uTwoBody)
    psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)
    psi.applyMPO(uThreeBody)
    psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)

    if step == 10:
        psi.applyMPO(proj)
        psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)

    print(step, psi.A[0].shape, psi.A[1].shape, time.time() - startTime, psi.lamb[0].shape)

    # Compute the reduced density matrix

    rho = np.tensordot(np.diag(psi.lamb[0]), psi.A[0], axes = (-1, 2))
    rho = np.tensordot(rho, psi.A[1], axes = (-1, 2))
    rho = np.tensordot(rho, psi.A[0], axes = (-1, 2))

    rho = np.tensordot(rho, rho.conj(), axes = ([0, 2, 4, 6, 7], [0, 2, 4, 6, 7]))

    rho = rho.reshape(2**4, 2**4)
    rho /= np.trace(rho)

    rho = rho.reshape((2,)*8)

    # H = \sum_n J1 Z_n Z_n+1 + J2 Z_n Z_n+2 + g X_n + h Z_n

    sigmaX, sigmaZ = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])

    # Single body term

    x = np.trace(rho.reshape(2, 8, 2, 8), axis1 = 1, axis2 = 3)
    
    x, z = np.trace(x@sigmaX), np.trace(x@sigmaZ)

    # Nearest neighbours term

    z_z_1 = np.trace(rho.reshape(4, 4, 4, 4), axis1 = 1, axis2 = 3).reshape(2, 2, 2, 2)

    z_z_1 = np.tensordot(z_z_1, sigmaZ, axes = ([1, 3], [0, 1]))
    z_z_1 = np.trace(z_z_1@sigmaZ)

    # Next to nearest neighbours term

    z_z_2 = np.trace(rho.reshape((2,)*8), axis1 = 3, axis2 = 7)    
    z_z_2 = np.trace(z_z_2, axis1 = 1, axis2 = 4)  

    z_z_2 = np.tensordot(z_z_2, sigmaZ, axes = ([1, 3], [0, 1]))
    z_z_2 = np.trace(z_z_2@sigmaZ)

    ene = J1*z_z_1 + J2*z_z_2 + g*x + h*z

    print((step+1)*deltaT, ene, x)

  


    

