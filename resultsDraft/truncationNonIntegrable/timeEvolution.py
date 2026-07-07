
import numpy as np
from uMPS import *
import time
from scipy.optimize import minimize
from scipy.sparse.linalg import svds
import sys

startTime = time.time()

tolEntropy, tolNegativity = int(sys.argv[-1]), 0.2
psi = uMPS([ np.ones((4, 1, 1, 1))/2, np.ones((1, 1, 1, 1))])
N, deltaT, xc, blockSize, xFast = 5000, 0.01, 2000, 2, 2
J1, J2, g, h = 1, 0.1, 2.0, 0

uOneBody, uTwoBody, uThreeBody = uMPS.blockNextNearestNeighbourIsingMPO(J1, J2, g, h, deltaT)

res, neg = [], []

for step in range(N):   

    if step%10 == 0 and psi.xc() > 30 and tolEntropy > 0: 

        entropies, unitaries = [], []

        newPsi = uMPS(psi.A, psi.lamb)   
        newPsi.truncate(xc1 = int(newPsi.xc()/xFast)*xFast, xc2 = int(newPsi.xc()/xFast)*xFast)

        if newPsi.A[0].shape[2] != newPsi.A[1].shape[2]:
            newPsi = uMPS(psi.A, psi.lamb) 
            newPsi.truncate(xc1 = int(newPsi.xc()/xFast - 1)*xFast, xc2 = int(newPsi.xc()/xFast - 1)*xFast)

        if newPsi.A[0].shape[2] != newPsi.A[1].shape[2]:
            newPsi = uMPS(psi.A, psi.lamb) 
            newPsi.truncate(xc1 = int(newPsi.xc()/xFast - 2)*xFast, xc2 = int(newPsi.xc()/xFast - 2)*xFast)

        if newPsi.A[0].shape[2] != newPsi.A[1].shape[2] or newPsi.xc()%xFast != 0:
            pass
        else:
            tensor = newPsi.waveFunction(np.diag(newPsi.lamb[0]), [newPsi.A[0]], np.eye(len(newPsi.lamb[1])))

            for attempt in range(10):
                 
                shape = list(tensor.shape)
                tensor = tensor.reshape(-1, shape[-2], shape[-1])

                norm = tensor.flatten()@np.conj(tensor.flatten())
                tensor = tensor/np.sqrt(norm)

                shape = list(tensor.shape)
                u1, u2, top, bottom = uMPS.factorizeBlock(tensor, shape[0], int(shape[1]/xFast), xFast)

                # After factorization compute the entanglement entropy and negativity across the block

                aux = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
                aux = np.tensordot(aux, np.conj(u2), axes = (1, 0))

                aux = np.tensordot(aux, np.conj(aux), axes = ([0, 1, 3], [0, 1, 3]))
                w, v = np.linalg.eigh(aux.reshape(xFast**2, xFast**2))
                w = w/np.sum(w)
                sch = np.copy(w)
                v = v[:, -1].reshape(xFast, xFast)

                aux = np.transpose(aux, axes = (2, 1, 0, 3)).reshape(xFast**2, xFast**2)
                w = np.linalg.eigh(aux)[0]   
                w = w/np.sum(w)

                print('step, blockSize, xSlow, xFast, attempt', step, blockSize, int(newPsi.xc()/xFast), xFast)
                print('ee', -np.sum(np.log2(sch)*sch), 'logNeg', np.log2(np.sum(abs(w))), 2*np.log2(np.sum(uMPS.svd(v)[1])))
                print(np.sqrt(sch[::-1]), np.sum(sch[:-1]), np.sum(sch))
                print('---------------------------------------------------------------------------------------------------------')

                if np.log2(np.sum(abs(w))) > tolNegativity:

                    entropies.append([attempt, -np.sum(np.log2(sch)*sch), np.log2(np.sum(abs(w)))])
                    unitaries.append([np.copy(u1), np.copy(u2)])

        entropies.append([10, 1, 0])
        entropies = np.array(entropies)

        idx = np.argmin(entropies[:, 1])
        
        print('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
        for item in entropies:
            print(item)
        print('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
        
        if entropies[idx, 1] < tolEntropy*1e-3 and entropies[idx, 2] > tolNegativity:

            auxState = [np.copy(psi.A[0]), np.copy(psi.A[1]), np.copy(psi.lamb[0]), np.copy(psi.lamb[1])]

            [u1, u2] = unitaries[idx]

            print('chosen unitary', entropies[idx, 0], entropies[idx, 1], entropies[idx, 2])

            aux = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
            aux = np.tensordot(aux, np.conj(u2), axes = (1, 0))

            aux = np.tensordot(aux, np.conj(aux), axes = ([0, 1, 3], [0, 1, 3]))
            w, v = np.linalg.eigh(aux.reshape(xFast**2, xFast**2))
            w = w/np.sum(w)
            sch = np.copy(w)
            v = v[:, -1].reshape(xFast, xFast)

            aux = np.transpose(aux, axes = (2, 1, 0, 3)).reshape(xFast**2, xFast**2)
            w = np.linalg.eigh(aux)[0]   
            w = w/np.sum(w)

            print('step, blockSize, xSlow, xFast, attempt', step, blockSize, int(newPsi.xc()/xFast), xFast)
            print('ee', -np.sum(np.log2(sch)*sch), 'logNeg', np.log2(np.sum(abs(w))), 2*np.log2(np.sum(uMPS.svd(v)[1])))
            print(np.sqrt(sch[::-1]), np.sum(sch[:-1]), np.sum(sch))
            print('---------------------------------------------------------------------------------------------------------')


            dPhys, dPurification, dSlow, dVirt = 4, 4, int(newPsi.xc()/xFast), newPsi.xc()

            left, right = np.tensordot(tensor, np.conj(tensor), axes = (-1, -1)), np.tensordot(tensor, np.conj(tensor), axes = (1, 1))

            # CONSTRUCT THE GUESS TO PASS TO THE OPTIMIZATION

            aux = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
            aux = np.tensordot(aux, np.conj(u2), axes = (1, 0))
            aux = np.transpose(aux, axes = (0, 1, 3, 2, 4)).reshape(-1, xFast**2)

            u, s, v = uMPS.svd(aux)

            B = u[:, 0].reshape(dPhys, dSlow, dSlow)
            A = np.tensordot(u1, v[0].reshape(2, 2), axes = (2, 0))
            C = np.tensordot(u2, v[0].reshape(2, 2), axes = (2, 0))
            A, C = np.transpose(A, axes = (2, 0, 1)), np.transpose(C, axes = (2, 1, 0))

            print(A.shape, B.shape, C.shape)

            A, B, C = [np.real(A), np.imag(A)], [np.real(B), np.imag(B)], [np.real(C), np.imag(C)]
            A, B, C = np.array(A).reshape(-1), np.array(B).reshape(-1), np.array(C).reshape(-1)
            guess = list(A) + list(B) + list(C)
            guess = np.array(guess)

            Nfeval = 0

            def callbackF(tensor):

                global Nfeval
                if Nfeval%10**3 == 0:
                    print('{0:4d}  {1: 3.12f} {2: 3.12f} {3: 3.12f}'.format(Nfeval, uMPS.costFun(tensor, dSlow, dPhys, dPurification, dVirt, left, right)[0], 
                    uMPS.traceDistance(tensor, dSlow, dPhys, dPurification, dVirt, left, right)[0], uMPS.traceDistance(tensor, dSlow, dPhys, dPurification, dVirt, left, right)[1]), time.time() - startTime)
                Nfeval += 1

            print('---------------------------------------------------------------')
            result = minimize(uMPS.costFun, guess, (dSlow, dPhys, dPurification, dVirt, left, right), method = 'CG', callback = callbackF, jac = True, tol = 1e-15, options={'maxiter': 10**4})
            Nfeval = 0
            print('---------------------------------------------------------------')

            tensor = result.x

            idx1, idx2 = dPurification*dVirt*dSlow, 2*dPhys*dSlow*dSlow

            # CONSTRUCT THE THREE PIECES

            A, B, C = tensor[:idx1].reshape(2, -1), tensor[idx1:idx1+idx2].reshape(2, -1), tensor[idx1+idx2:].reshape(2, -1)
            A, B, C = A[0] + 1j*A[1], B[0] + 1j*B[1], C[0] + 1j*C[1]

            A, B, C = A.reshape(int(dPurification/2), dVirt, dSlow), B.reshape(dPhys, 1, dSlow, dSlow), C.reshape(int(dPurification/2), dSlow, dVirt)

            C = np.tensordot(C, newPsi.A[1], axes = (-1, 2))
            C = np.tensordot(C, np.diag(1/psi.lamb[0]), axes = (-1, 0))
            C = np.tensordot(C, A, axes = (-1, 1))

            print(B.shape, C.shape)

            B, C = B, np.transpose(C, axes = (2, 0, 4, 3, 1, 5)).reshape(1, -1, dSlow, dSlow)
            psi = uMPS([B, C])
        
            
            rho = np.tensordot(np.diag(psi.lamb[1]), psi.A[1], axes = (-1, 2))
            rho = np.tensordot(rho, np.conj(rho), axes = ([0, -1], [0, -1]))

            shape = list(rho.shape)
            w, v = np.linalg.eigh(rho.reshape(shape[0]*shape[1], shape[2]*shape[3]))
            w = w/np.sum(w)

            w = w[ w > psi.tol]
            v = v[:, -min(len(w), 1000):]

            psi.A[1] = np.tensordot(np.transpose(np.conj(v)), psi.A[1], axes = (-1, 1))
            psi.A[1] = np.transpose(psi.A[1], axes = (1, 0, 2, 3))

            #############################################################################################3333

            print(psi.A[0].shape, psi.A[1].shape)            

            psi.truncate(xc1 = xc, xc2 = xc)
            
            print(psi.A[0].shape, psi.A[1].shape, auxState[0].shape, auxState[1].shape, auxState[2].shape, auxState[3].shape)

            rhoFormer = np.tensordot(np.diag(auxState[2]), auxState[0], axes = (-1, 2))
            rhoFormer = np.tensordot(rhoFormer, np.conj(rhoFormer), axes = ([0, 2, -1], [0, 2, -1]))
            rhoFormer /= np.trace(rhoFormer)


            rhoCurrent = np.tensordot(np.diag(psi.lamb[0]), psi.A[0], axes = (-1, 2))
            rhoCurrent = np.tensordot(rhoCurrent, np.conj(rhoCurrent), axes = ([0, 2, -1], [0, 2, -1]))
            rhoCurrent /= np.trace(rhoCurrent)

            w, v = np.linalg.eigh(rhoCurrent - rhoFormer)
            print(0.5*np.sum(abs(w)))

            rhoFormer = np.tensordot(np.diag(auxState[2]), auxState[0], axes = (-1, 2))
            rhoFormer = np.tensordot(rhoFormer, auxState[1], axes = (-1, 2))
            rhoFormer = np.tensordot(rhoFormer, auxState[0], axes = (-1, 2))           
            rhoFormer = np.tensordot(rhoFormer, np.conj(rhoFormer), axes = ([0, 2, 3, 4, 6, 7], [0, 2, 3, 4, 6, 7]))
            rhoFormer /= np.trace(rhoFormer.reshape(16, 16))


            rhoCurrent = np.tensordot(np.diag(psi.lamb[0]), psi.A[0], axes = (-1, 2))
            rhoCurrent = np.tensordot(rhoCurrent, psi.A[1], axes = (-1, 2))
            rhoCurrent = np.tensordot(rhoCurrent, psi.A[0], axes = (-1, 2))           
            rhoCurrent = np.tensordot(rhoCurrent, np.conj(rhoCurrent), axes = ([0, 2, 3, 4, 6, 7], [0, 2, 3, 4, 6, 7]))
            rhoCurrent /= np.trace(rhoCurrent.reshape(16, 16))

            w, v = np.linalg.eigh(rhoCurrent.reshape(16, 16) - rhoFormer.reshape(16, 16))
            print(0.5*np.sum(abs(w)))

    psi.applyMPO(uOneBody)
    psi.applyMPO(uTwoBody)
    psi.truncate(xc1 = xc, xc2 = xc, initGuess = False)
    psi.applyMPO(uThreeBody)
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

    res.append([(step+1)*deltaT, len(psi.A[0][0]), len(psi.lamb[0]), ene, x])
    np.save('./res.npy', np.array(res))

    print(res[-1])

    

