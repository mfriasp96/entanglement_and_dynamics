
import autograd.numpy as np
import matplotlib.pyplot as plt

def diag(correlationMatrix, tol = None):

    w, v = np.linalg.eigh(correlationMatrix)  
    dim = correlationMatrix.shape[0]/2  
    dim = int(dim)

    idx = [k for k in range(dim)] + [2*dim - 1 - k for k in range(dim)]
    w, v = w[idx], v[:, idx]

    # ADD A TOLERANCE TO KEEP ONLY SOME OF THE EIGENVALUES

    if tol == None:
        pass

    else:

        idx = (w > tol) & (w < 1-tol)
        w, v = w[idx], v[:, idx]

    truncatedDim = w.shape[0]/2 
    truncatedDim = int(truncatedDim)

    if truncatedDim > 0:

        # IDENTIFY THE PARTS FROM THE EIGENVALUES

        gamma, mu = v[:dim, :truncatedDim], v[dim:, :truncatedDim]
        gamma, mu = gamma.T.conj(), mu.T.conj()

        #assert np.amax(abs(gamma@gamma.T.conj() + mu@mu.T.conj() - np.eye(truncatedDim))) < 1e-12, 'first condition'
        #assert np.amax(abs(gamma@mu.T + mu@gamma.T)) < 1e-12, 'second condition'

        print(np.amax(abs(gamma@gamma.T.conj() + mu@mu.T.conj() - np.eye(truncatedDim))), 1e-12, 'first condition')
        print(np.amax(abs(gamma@mu.T + mu@gamma.T)), 1e-12, 'second condition')

        # CHANGE OF BASIS

        cBasis = np.zeros((2*truncatedDim, 2*dim), dtype = complex)
        cBasis[:truncatedDim, :dim], cBasis[:truncatedDim, dim:] = gamma, mu
        cBasis[truncatedDim:, :dim], cBasis[truncatedDim:, dim:] = mu.conj(), gamma.conj()

        # assert np.amax(abs( cBasis@cBasis.T.conj() - np.eye(2*truncatedDim) )) < 1e-12, 'isometry condition'  
        # assert np.amax(abs( cBasis.T.conj()@cBasis - np.eye(2*dim) )) < 1e-13, 'unitary condition'

        return gamma, mu, dim, truncatedDim

    else:

        return np.zeros((truncatedDim, dim)), np.zeros((truncatedDim, dim)), dim, truncatedDim

    
