
import numpy as np
from matrixProductStates import *
import matplotlib.pyplot
from copy import deepcopy
from factorize import factorizeBlock, factorizeBlockFixedEntropy

np.random.seed(0)
np.set_printoptions(linewidth = 200, precision = 4)

nSteps, deltaT = 1000, 0.01
xFast = 2

J, alpha, dPhys, dVirt, bDim = 1, 10, 2, 1, 500
N = 40

psi = mps(N = N, dPhys = 2, dVirt = 1, A = [np.ones((dPhys, dVirt, 1, 1))]*N)
idx = psi.canonicalCenter
psi.A[idx] /= np.sqrt(psi.A[idx].flatten()@psi.A[idx].flatten().conj())

W_II = psi.WII_LongRangeXY(J, alpha, deltaT)

for step in range(nSteps+1):
      
    print('time', "{:4.2f}".format(step*deltaT), 'bond dimensions', [item.shape[2] for item in psi.A])  

    psi.applyMPO(W_II)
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
        
        factorizeBlockFixedEntropy(tensor, tensor.shape[0], tensor.shape[1]//xFast, xFast, neg = 1) 
        
        
    
