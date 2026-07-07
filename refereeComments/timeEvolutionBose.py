
import numpy as np
from matrixProductStates import *
import matplotlib.pyplot
from copy import deepcopy
from factorize import factorizeBlock, factorizeBlockFixedEntropy

np.random.seed(0)
np.set_printoptions(linewidth = 200, precision = 4)

nSteps, deltaT = 1000, 0.01
J, U, maxN = -1, 0, 5
bDim = 200
xFast = 2
N = 100

#vec1, vec2 = np.zeros((maxN), dtype = complex), np.zeros((maxN), dtype = complex)
#vec1[0], vec2[1] = 1, 1
#vec1, vec2 = vec1.reshape(maxN, 1, 1, 1), vec2.reshape(maxN, 1, 1, 1)
#psi = mps(N = N, dPhys = maxN, dVirt = 1, A = [vec1, vec2]*(N//2))

vec = np.zeros((maxN, 1, 1, 1))
vec[0], vec[1] = 1, 1

psi = mps(N = N, dPhys = maxN, dVirt = 1, A = [vec]*N)

idx = psi.canonicalCenter
psi.A[idx] /= np.sqrt(psi.A[idx].flatten()@psi.A[idx].flatten().conj())

W1, W2 = psi.evolutionboseHubbard(J, U, deltaT, maxN)

res = []

for step in range(nSteps+1):
      
    print('time', "{:4.2f}".format(step*deltaT), 'bond dimensions', [item.shape[2] for item in psi.A])  

    """ 
    # Compute occupations
    
    occupation = []
    
    for n in range(N):
    
        psi.canonicalForm(newCanonicalCenter = n)
        rho = np.tensordot(psi.A[n], psi.A[n].conj(), axes = ([1, 2, 3], [1, 2, 3]))
        
        assert np.amax(abs( rho - rho.T.conj() )) < 1e-14, "hermiticity condition"
        w, v = np.linalg.eigh(rho)
        assert w.min() > -1e-14, "positivity condition"
        
        occupation.append(np.diag(rho))
        
    occupation = np.array(occupation)
    print(occupation)
    input()
    
    idx = 19
    
    psi.canonicalForm(newCanonicalCenter = idx)
    rho = np.tensordot(psi.A[idx], psi.A[idx].conj(), axes = ([1, 2, 3], [1, 2, 3]))
    res.append([step*deltaT] + [item for item in rho.flatten()])
    np.save('res_max3.npy', np.array(res))
    """
    
    psi.applyMPO(W1)
    psi.applyMPO(W2)
    psi.applyMPO(W1)
    psi.truncateSingularValueDecomposition(bDim)
              
    # Factorization
    
    if (psi.A[19].shape[-1] < 30) or (psi.A[19].shape[2]%xFast != 0) or (psi.A[20].shape[3]%xFast != 0):
        pass
    else: 
        
        psi.canonicalForm(newCanonicalCenter = 19)
        
        tensor = np.tensordot(psi.A[19], psi.A[20], axes = (-1, 2))
        tensor = np.transpose(tensor, axes = (0, 1, 3, 4, 2, 5))
        
        print('tensor shape', tensor.shape)
        
        shape = tensor.shape
        tensor = tensor.reshape(-1, shape[-2], shape[-1])
        print('norm', tensor.flatten()@tensor.flatten().conj(), 'tensor shape', tensor.shape)
        
        #factorizeBlockFixedEntropy(tensor, tensor.shape[0], tensor.shape[1]//xFast, xFast, neg = 0.6) 
        factorizeBlock(tensor, tensor.shape[0], tensor.shape[1]//xFast, xFast)
        
        
        
    
