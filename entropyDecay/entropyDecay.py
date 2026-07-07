
import numpy as np
from uMPS import *
import time
import sys

np.set_printoptions(linewidth = 200)

startTime = time.time()

psi = uMPS([ np.ones((2, 1, 1, 1))/np.sqrt(2) ])
N, deltaT, xc, xFast = 5000, 0.01, 2000, 2
J1, J2, g, h = float(sys.argv[-4]), float(sys.argv[-3]), float(sys.argv[-2]), float(sys.argv[-1])
blockSize, attempt = 2, 0

print('J1, J2, g, h', J1, J2, g, h)

uOneBody, uTwoBody, uThreeBody = uMPS.nextNearestNeighbourIsingMPO(J1, J2, g, h, deltaT)

res_ph, res_entropy = [], []

for step in range(N):
   
    psi.applyMPO(uOneBody)
    psi.applyMPO(uTwoBody)
    psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)
    psi.applyMPO(uThreeBody)
    psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)

    print(step, psi.A[0].shape, psi.lamb[0].shape, time.time() - startTime)

    rho = np.tensordot( np.diag(psi.lamb[0]), psi.A[0], axes = (-1, 2))
    rho = np.tensordot( rho, psi.A[0], axes = (-1, 2))
    rho = np.tensordot( rho, psi.A[0], axes = (-1, 2))

    rho = np.tensordot(rho, rho.conj(), axes = ([0, 2, 4, 6, 7], [0, 2, 4, 6, 7]))
        
    sigma0, sigmaX, sigmaZ = np.array([[1, 0], [0, 1]]), np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])

    h_dens = J1*np.tensordot(np.tensordot(sigmaZ, sigmaZ, axes = 0), sigma0, axes = 0) + J2*np.tensordot(np.tensordot(sigmaZ, sigma0, axes = 0), sigmaZ, axes = 0) + \
            g*np.tensordot(np.tensordot(sigmaX, sigma0, axes = 0), sigma0, axes = 0) + h*np.tensordot(np.tensordot(sigmaZ, sigma0, axes = 0), sigma0, axes = 0)

    h_dens = np.transpose(h_dens, axes = (0, 2, 4, 1, 3, 5)).reshape(8, 8)

    sigmaX, sigmaZ = np.tensordot(np.tensordot(sigmaX, sigma0, axes = 0), sigma0, axes = 0), np.tensordot(np.tensordot(sigmaZ, sigma0, axes = 0), sigma0, axes = 0)
    sigmaX, sigmaZ = np.transpose(sigmaX, axes = (0, 2, 4, 1, 3, 5)).reshape(8, 8), np.transpose(sigmaZ, axes = (0, 2, 4, 1, 3, 5)).reshape(8, 8)

    print('trace', np.trace(rho.reshape(8, 8)), 'ene', np.trace(rho.reshape(8, 8)@h_dens)/np.trace(rho.reshape(8, 8)), \
                        'sigma X', np.trace(rho.reshape(8, 8)@sigmaX)/np.trace(rho.reshape(8, 8)), 'sigmaZ', np.trace(rho.reshape(8, 8)@sigmaZ)/np.trace(rho.reshape(8, 8)))

    res_ph.append([(step+1)*deltaT, np.trace(rho.reshape(8, 8)), np.trace(rho.reshape(8, 8)@h_dens)/np.trace(rho.reshape(8, 8)), \
                                np.trace(rho.reshape(8, 8)@sigmaX)/np.trace(rho.reshape(8, 8)), np.trace(rho.reshape(8, 8)@sigmaZ)/np.trace(rho.reshape(8, 8))])                      

    if step%10 == 0 and psi.xc() > 30: 

        newPsi = uMPS(psi.A, psi.lamb)
        newPsi.truncate(xc1 = int(newPsi.xc()/xFast)*xFast, xc2 = int(newPsi.xc()/xFast)*xFast, initGuess = False)

        tensor = newPsi.waveFunction(np.diag(newPsi.lamb[0]), [newPsi.A[0]]*blockSize, np.eye(len(newPsi.lamb[0])))
             
        shape = list(tensor.shape)
        tensor = tensor.reshape(-1, shape[-2], shape[-1])

        norm = tensor.flatten()@np.conj(tensor.flatten())
        tensor = tensor/np.sqrt(norm)

        lst = []

        if tensor.shape[1]%xFast == 0:

            for attempt in range(100):

                print('attempt', attempt, 'tensor shape', tensor.shape, 'xc fast', xFast, 'neg', np.array([1, attempt/100], dtype = float))

                shape = list(tensor.shape)
                u1, u2, top, bottom = uMPS.factorizeBlockNegativity(tensor, shape[0], int(shape[1]/xFast), xFast, neg = np.array([1, attempt/100], dtype = float))

                # After factorization compute the entanglement entropy and negativity across the block

                aux = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
                aux = np.tensordot(aux, np.conj(u2), axes = (1, 0))

                aux = np.tensordot(aux, np.conj(aux), axes = ([0, 1, 3], [0, 1, 3]))
                w, v = np.linalg.eigh(aux.reshape(xFast**2, xFast**2))
                w = w/np.sum(w)
                sch = np.copy(w)
                v = v[:, -1].reshape(xFast, xFast)

                dist = uMPS.distance(tensor, top, bottom, u1, u2)
                neg = 2*np.log2(np.sum(bottom))

                aux = np.transpose(aux, axes = (2, 1, 0, 3)).reshape(xFast**2, xFast**2)
                w = np.linalg.eigh(aux)[0]   
                w = w/np.sum(w)

                print('step, blockSize, xSlow, xFast, attempt', step, int(newPsi.xc()/xFast), xFast)
                print('ee', -np.sum(np.log2(sch)*sch), 'logNeg', np.log2(np.sum(abs(w))), 2*np.log2(np.sum(uMPS.svd(v)[1])))
                print(np.sqrt(sch[::-1]), np.sum(sch[:-1]), np.sum(sch))
                print('---------------------------------------------------------------------------------------------------------')

                lst.append([(step+1)*deltaT, attempt, dist, neg, -np.sum(np.log2(sch)*sch), np.log2(np.sum(abs(w))), 2*np.log2(np.sum(uMPS.svd(v)[1]))])

            res_entropy.append(lst)

    np.save('./Results2/res_ph_J1_' + str(J1) + '_J2_' + str(J2) + '_g_' + str(g) + '_h_' + str(h) + '.npy', np.array(res_ph))
    np.save('./Results2/res_entropy_J1_' + str(J1) + '_J2_' + str(J2) + '_g_' + str(g) + '_h_' + str(h) + '.npy', np.array(res_entropy))



    



    




