
import autograd.numpy as np
import matplotlib.pyplot as plt
from tools import *
from scipy.optimize import minimize
from autograd import grad

np.random.seed(0)
np.set_printoptions(precision = 3, threshold = 1000, linewidth = 1000)

N, J, g0, g1 = 8*10**2, 1, 10**4, 0.5

A, B = -g0*np.diag(np.ones(N)) + J*(np.diag(np.ones(N-1), k = 1) + np.diag(np.ones(N-1), k = -1))/2,  J*(np.diag(np.ones(N-1), k = 1) - np.diag(np.ones(N-1), k = -1))/2

H = np.zeros((2*N, 2*N))
H[:N, :N], H[N:, N:] = A, -A
H[:N, N:], H[N:, :N] = B, -B

w, v = np.linalg.eigh(H)

idx = [2*N-1-k for k in range(N)] + [k for k in range(N)]
w, v = w[idx], v[:, idx]

aux1, aux2 = np.transpose(np.conj(v))[:N, :N], np.transpose(np.conj(v))[:N, N:]
aux1, aux2 = np.transpose(np.conj(aux1)), np.transpose(aux2)

print('cbasis', np.amax(abs(aux1@np.transpose(aux2) + aux2@np.transpose(aux1))))
print('cbasis', np.amax(abs(aux1@np.transpose(np.conj(aux1)) + aux2@np.transpose(np.conj(aux2)) - np.eye(N))))

# DEFINE THE SYMBOL MATRIX AND TRANSFORM IT TO THE SPATIAL BASIS

cMatrix = np.zeros((2*N, 2*N))
cMatrix[N:, N:] = np.eye(N)

def cBasis(cMatrix, v1, v2, N):
 
    """
    
    Function that takes as an input the symbol matrix of a gaussian fermionic state in a basis d, d^dagger, and transforms it to the basis

    c = \sum v1 d + v2 d^dagger

    Parameters
    ----------
    
    Returns
    ----------

    """

    newCorrelationMatrix = np.zeros((2*N, 2*N), dtype = np.complex128)

    newCorrelationMatrix[:N, :N] = np.conj(v1)@cMatrix[:N, :N]@np.transpose(v1) + np.conj(v2)@cMatrix[N:, :N]@np.transpose(v1) \
                                   + np.conj(v1)@cMatrix[:N, N:]@np.transpose(v2) + np.conj(v2)@cMatrix[N:, N:]@np.transpose(v2) 
    newCorrelationMatrix[N:, :N] = v1@cMatrix[N:, :N]@np.transpose(v1) + v2@cMatrix[:N, :N]@np.transpose(v1) + v1@cMatrix[N:, N:]@np.transpose(v2) \
                                   + v2@cMatrix[:N, N:]@np.transpose(v2)
    newCorrelationMatrix[N:, N:] = v1@cMatrix[N:, N:]@np.transpose(np.conj(v1)) + v2@cMatrix[:N, N:]@np.transpose(np.conj(v1)) \
                                   + v1@cMatrix[N:, :N]@np.transpose(np.conj(v2)) + v2@cMatrix[:N, :N]@np.transpose(np.conj(v2))
    newCorrelationMatrix[:N, N:] = np.conj(v1)@cMatrix[:N, N:]@np.transpose(np.conj(v1)) + np.conj(v2)@cMatrix[N:, N:]@np.transpose(np.conj(v1)) \
                                   + np.conj(v1)@cMatrix[:N, :N]@np.transpose(np.conj(v2)) + np.conj(v2)@cMatrix[N:, :N]@np.transpose(np.conj(v2))    

    return newCorrelationMatrix
   
cMatrix = cBasis(cMatrix, aux1, aux2, N) #SYMBOL MATRIX IN THE SPATIAL BASIS

# FIND THE BASIS WHERE THE EVOLVING HAMILTONIAN IS QUADRATIC

A, B = -g1*np.diag(np.ones(N)) + J*(np.diag(np.ones(N-1), k = 1) + np.diag(np.ones(N-1), k = -1))/2,  J*(np.diag(np.ones(N-1), k = 1) - np.diag(np.ones(N-1), k = -1))/2

H = np.zeros((2*N, 2*N))
H[:N, :N], H[N:, N:] = A, -A
H[:N, N:], H[N:, :N] = B, -B

w, v = np.linalg.eigh(H)
idx = [2*N-1-k for k in range(N)] + [k for k in range(N)]
w, v = w[idx], v[:, idx]

# FIX THE ZERO MODE PROBLEM

if np.any(abs(w) < 1e-15):

    degW, degV = w[abs(w) < 1e-15], v[:, abs(w) < 1e-15]

    mu1, gamma1, mu2, gamma2 = degV[:N, 0], degV[N:, 0], degV[:N, 1], degV[N:, 1]

    a, b, c = gamma2@mu2, gamma2@mu1 + mu1@gamma2, gamma1@mu1

    x = -b + np.sqrt( b**2 - 4*a*c)
    x /= 2*a

    a, b = 1/np.sqrt( 1 + abs(x)**2), x/np.sqrt( 1 + abs(x**2) )

    mu1, gamma1 = a*mu1 + b*mu2, a*gamma1 + b*gamma2

    degV[:N, 0], degV[N:, 0] = mu1, gamma1
    degV[:N, 1], degV[N:, 1] = gamma1.conj(), mu1.conj()

    v[:, abs(w) < 1e-15] = degV

else:
    
    pass

# WRITE THE SYMBOL MATRIX IN THIS NEW BASIS

aux1, aux2 = np.transpose(np.conj(v))[:N, :N], np.transpose(np.conj(v))[:N, N:]

print('cbasis', np.amax(abs(aux1@np.transpose(aux2) + aux2@np.transpose(aux1))))
print('cbasis', np.amax(abs(aux1@np.transpose(np.conj(aux1)) + aux2@np.transpose(np.conj(aux2)) - np.eye(N))))


spatialMatrix = np.copy(cMatrix)

nSteps, deltaT, trace = 10**2, 0.1, 4
tol = 1e-2

timeEvolution = np.zeros((2*N, 2*N), dtype = np.complex128)
timeEvolution[:N, :N], timeEvolution[N:, N:] = np.conj(aux1), aux1
timeEvolution[:N, N:], timeEvolution[N:, :N] = np.conj(aux2), aux2

ev = np.array([np.exp(+1j*2*deltaT*w[:N]), np.exp(-1j*2*deltaT*w[:N])])
ev = ev.reshape(-1)

timeEvolution = np.transpose(np.conj(timeEvolution))@np.diag(ev)@timeEvolution

# EVOLVE THE SYMBOL MATRIX IN THIS BASIS

res = []

for t in range(nSteps):

    print('time', t*deltaT)

    # CREATE THE CORRELATION MATRICES OF THE LEFT, BLOCK AND RIGHT

    left = spatialMatrix[[int(n) for n in np.arange(0, (N-trace)/2)] + [N+int(n) for n in np.arange(0, (N-trace)/2)]]
    left = left[:, [int(n) for n in np.arange(0, (N-trace)/2)] + [N+int(n) for n in np.arange(0, (N-trace)/2)]]    

    block = spatialMatrix[[int(n) for n in np.arange((N-trace)/2, (N+trace)/2)] + [N+int(n) for n in np.arange((N-trace)/2, (N+trace)/2)]]
    block = block[:, [int(n) for n in np.arange((N-trace)/2, (N+trace)/2)] + [N+int(n) for n in np.arange((N-trace)/2, (N+trace)/2)]]

    right = spatialMatrix[[int(n) for n in np.arange((N+trace)/2, N)] + [N+int(n) for n in np.arange((N+trace)/2, N)]]
    right = right[:, [int(n) for n in np.arange((N+trace)/2, N)] + [N+int(n) for n in np.arange((N+trace)/2, N)]]

    print('sizes', left.shape, block.shape, right.shape)
    print('hermiticity', np.amax(abs( left - left.T.conj() )), np.amax(abs( block - block.T.conj() )), np.amax(abs( right - right.T.conj() )))   

    # CONSTRUCT A REDUCED DENSITY MATRIX CONSISTING OF THE MODES ON THE LEFT AND THE RIGHT THAT ARE ENTANGLED WITH SOMETHING

    gammaLeft,  muLeft,  dLeft,  tdLeft  = diag(left, tol)
    gammaBlock, muBlock, dBlock, tdBlock = diag(block, tol)
    gammaRight, muRight, dRight, tdRight = diag(right, tol)  

    if t*deltaT >= 4:

        leftRight = np.delete(spatialMatrix, [int(n) for n in np.arange((N-trace)/2, (N+trace)/2)] + [N+int(n) for n in np.arange((N-trace)/2, (N+trace)/2)], axis = 0)
        leftRight = np.delete(leftRight, [int(n) for n in np.arange((N-trace)/2, (N+trace)/2)] + [N+int(n) for n in np.arange((N-trace)/2, (N+trace)/2)], axis = 1)

        print('left right size', leftRight.shape)
        print('hermicity', np.amax(abs( leftRight - leftRight.T.conj() )))

        cBasis = np.block([[gammaLeft, np.zeros((tdLeft, dLeft)), muLeft, np.zeros((tdLeft, dLeft))],
                           [np.zeros((tdRight, dRight)), gammaRight, np.zeros((tdRight, dRight)), muRight],
                           [muLeft.conj(), np.zeros((tdLeft, dLeft)), gammaLeft.conj(), np.zeros((tdLeft, dLeft))],
                           [np.zeros((tdRight, dRight)), muRight.conj(), np.zeros((tdRight, dRight)), gammaRight.conj()]])

        print('cBasis size', cBasis.shape)
        print('isometry', np.amax(abs( cBasis@cBasis.T.conj() - np.eye(2*(tdLeft + tdRight)) )))
        print('unitary', np.amax(abs( cBasis.T.conj()@cBasis - np.eye(2*(dLeft + dRight)) )))

        projLeftRight = cBasis@leftRight@cBasis.T.conj()

        # OPTIMIZE THE ENTANGLEMENT IN THIS PARTITION

        def entanglementOpt(x):

            # CONSTRUCT THE HAMILTONIAN

            alphaL, betaL, alphaR, betaR = x[:2*tdLeft**2], x[2*tdLeft**2:4*tdLeft**2], x[4*tdLeft**2:4*tdLeft**2 + 2*tdRight**2], x[4*tdLeft**2 + 2*tdRight**2:4*tdLeft**2 + 4*tdRight**2]
            alphaL, betaL, alphaR, betaR = alphaL[:tdLeft**2] + 1j*alphaL[tdLeft**2:], betaL[:tdLeft**2] + 1j*betaL[tdLeft**2:], alphaR[:tdRight**2] + 1j*alphaR[tdRight**2:], betaR[:tdRight**2] + 1j*betaR[tdRight**2:]
            alphaL, betaL, alphaR, betaR = alphaL.reshape(tdLeft, tdLeft), betaL.reshape(tdLeft, tdLeft), alphaR.reshape(tdRight, tdRight), betaR.reshape(tdRight, tdRight)

            alphaL, alphaR = alphaL + np.conj(alphaL.T), alphaR + np.conj(alphaR.T)
            betaL, betaR = betaL - betaL.T, betaR - betaR.T

            hL = np.block([[alphaL, -np.conj(betaL)],
                          [betaL,  -np.conj(alphaL)]])

            hR = np.block([[alphaR, -np.conj(betaR)],
                          [betaR,  -np.conj(alphaR)]])

            wL, vL = np.linalg.eigh(hL)
            wR, vR = np.linalg.eigh(hR)

            # CONSTRUCT THE CHANGE OF BASIS

            gammaL, muL = np.conj(vL.T)[:tdLeft, :tdLeft], np.conj(vL.T)[:tdLeft, tdLeft:]
            gammaR, muR = np.conj(vR.T)[:tdRight, :tdRight], np.conj(vR.T)[:tdRight, tdRight:]

            cBasis = np.block([[gammaL, np.zeros((tdLeft, tdLeft)), muL, np.zeros((tdLeft, tdLeft))],
                               [np.zeros((tdRight, tdRight)), gammaR, np.zeros((tdRight, tdRight)), muR],
                               [np.conj(muL), np.zeros((tdLeft, tdLeft)), np.conj(gammaL), np.zeros((tdLeft, tdLeft))],
                               [np.zeros((tdRight, tdRight)), np.conj(muR), np.zeros((tdRight, tdRight)), np.conj(gammaR)]])     

            diag = np.block([ wL[:tdLeft], wR[:tdRight], wL[tdLeft:][::-1], wR[tdRight:][::-1] ])

            aux = np.conj(cBasis.T)@np.diag(np.exp(1j*diag))@cBasis@projLeftRight@np.conj(cBasis.T)@np.diag(np.exp(-1j*diag))@cBasis

            idx = [0] + [tdLeft] + [tdLeft + tdRight] + [2*tdLeft + tdRight]

            aux = aux[:, idx]
            aux = aux[idx]

            if np.random.randint(10000) == 0:

                print(-np.trace(aux@aux))        
                w, v = np.linalg.eigh(aux)
                print(w)
                print(aux)
                print('entropy', -np.sum(w*np.log2(w)))

            return -np.trace(aux@aux) 

        

        def entanglementFunc(x):

            # CONSTRUCT THE HAMILTONIAN

            alphaL, betaL, alphaR, betaR = x[:2*tdLeft**2], x[2*tdLeft**2:4*tdLeft**2], x[4*tdLeft**2:4*tdLeft**2 + 2*tdRight**2], x[4*tdLeft**2 + 2*tdRight**2:4*tdLeft**2 + 4*tdRight**2]
            alphaL, betaL, alphaR, betaR = alphaL[:tdLeft**2] + 1j*alphaL[tdLeft**2:], betaL[:tdLeft**2] + 1j*betaL[tdLeft**2:], alphaR[:tdRight**2] + \
                                            1j*alphaR[tdRight**2:], betaR[:tdRight**2] + 1j*betaR[tdRight**2:]
            alphaL, betaL, alphaR, betaR = alphaL.reshape(tdLeft, tdLeft), betaL.reshape(tdLeft, tdLeft), alphaR.reshape(tdRight, tdRight), betaR.reshape(tdRight, tdRight)

            alphaL, alphaR = alphaL + np.conj(alphaL.T), alphaR + np.conj(alphaR.T)
            betaL, betaR = betaL - betaL.T, betaR - betaR.T

            hL = np.block([[alphaL, -np.conj(betaL)],
                          [betaL,  -np.conj(alphaL)]])

            hR = np.block([[alphaR, -np.conj(betaR)],
                          [betaR,  -np.conj(alphaR)]])

            wL, vL = np.linalg.eigh(hL)
            wR, vR = np.linalg.eigh(hR)

            # CONSTRUCT THE CHANGE OF BASIS

            gammaL, muL = np.conj(vL.T)[:tdLeft, :tdLeft], np.conj(vL.T)[:tdLeft, tdLeft:]
            gammaR, muR = np.conj(vR.T)[:tdRight, :tdRight], np.conj(vR.T)[:tdRight, tdRight:]

            localcBasis = np.block([[gammaL, np.zeros((tdLeft, tdLeft)), muL, np.zeros((tdLeft, tdLeft))],
                               [np.zeros((tdRight, tdRight)), gammaR, np.zeros((tdRight, tdRight)), muR],
                               [np.conj(muL), np.zeros((tdLeft, tdLeft)), np.conj(gammaL), np.zeros((tdLeft, tdLeft))],
                               [np.zeros((tdRight, tdRight)), np.conj(muR), np.zeros((tdRight, tdRight)), np.conj(gammaR)]])     

            diag = np.block([ wL[:tdLeft], wR[:tdRight], wL[tdLeft:][::-1], wR[tdRight:][::-1] ])

            aux = np.conj(localcBasis.T)@np.diag(np.exp(1j*diag))@localcBasis@projLeftRight@np.conj(localcBasis.T)@np.diag(np.exp(-1j*diag))@localcBasis

            idx = [0] + [tdLeft] + [tdLeft + tdRight] + [2*tdLeft + tdRight]

            # ANALYZE THE SOLUTION

            modePair = aux[:, idx]
            modePair = modePair[idx]

            print(modePair)
        
            w, v = np.linalg.eigh(modePair)

            modeSingle = modePair[[0, 2]][:, [0, 2]]
            
            wL = np.linalg.eigvalsh(modeSingle)

            global t
            print(t, t*deltaT)

            res.append([t*deltaT, -np.sum(w*np.log2(w)), -np.sum(wL*np.log2(wL)), 2*np.log2(np.sum(np.sqrt(wL)))])
            np.save('res' + str(g1) + '.npy', np.array(res))

            print('fast slow entropy', -np.sum(w*np.log2(w)), 'left right entropy', -np.sum(wL*np.log2(wL)), 'renyi 1/2 entropy', 2*np.log2(np.sum(np.sqrt(wL))))

            '''
            
            # UNDO THE CHANGE OF BASIS

            aux = np.zeros((2*(tdLeft + tdRight), 2*(tdLeft + tdRight)), dtype = complex)

            aux[np.ix_(idx, idx)] = modePair
            np.fill_diagonal(aux, 0)

            aux = localcBasis@np.diag(np.exp(-1j*diag))@localcBasis.T.conj()@aux@localcBasis@np.diag(np.exp(1j*diag))@localcBasis.T.conj()

            global cBasis

            aux = cBasis.T.conj()@aux@cBasis

            fastModes = np.ones((2*N, 2*N), dtype = complex)   
            fastModes *= 1e-30

            idx = [int(n) for n in np.arange(0, (N-trace)/2)] + [int(n) for n in np.arange((N+trace)/2, N)] + \
                            [N+int(n) for n in np.arange(0, (N-trace)/2)] + [N+int(n) for n in np.arange((N+trace)/2, N)]

            fastModes[np.ix_(idx, idx)] = aux

            fig, ax = plt.subplots()
            im = ax.imshow(abs(fastModes))
            plt.show()

            for t in range(10):

                np.save('fastModes' + str(t) + '.npy', fastModes)

                for iteration in range(10):

                    fastModes = timeEvolution@fastModes@np.conj(np.transpose(timeEvolution)) 

                fig, ax = plt.subplots()
                plt.title('time t =' + str(10*(t+1)))
                im = ax.imshow(abs(fastModes))
                plt.show()          

                fig, ax = plt.subplots()
                plt.title('time t =' + str(10*(t+1)))
                im = ax.imshow(np.log(abs(fastModes)))
                plt.show()   

            '''         
            
        x0 = 1-2*np.random.rand(4*tdLeft**2 + 4*tdRight**2)
        g = grad(entanglementOpt)    

        sol = minimize(entanglementOpt, x0)
        print('fun', sol.fun, 'success', sol.success, 'status', sol.status, 'message', sol.message)

        print('----------------------------------')
        if t*deltaT < 4:
            pass
        else:
            entanglementFunc(sol.x)       

        

    else:

        print('insufficient dimension')

    # CONTINUE WITH THE EVOLUTION

    spatialMatrix = timeEvolution@spatialMatrix@np.conj(np.transpose(timeEvolution))  
    print('-------------------------------------------------------------------')




