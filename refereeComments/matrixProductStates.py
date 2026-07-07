
import numpy as np
from scipy.linalg.lapack import zgesvd
from scipy.linalg import expm, sqrtm
from copy import deepcopy
import matplotlib.pyplot as plt

class mps:
    """Matrix product states (operators).

    Parameters
    ----------

    Attributes
    ----------

    """

    tol, tolSVD = 1e-16, 1e-8
    sigmaX, sigmaY, sigmaZ = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])

    def __init__(self, N, dPhys, dVirt, A = None):

        self.N, self.dPhys, self.dVirt = N, dPhys, dVirt

        if A is None:
            self.A = [np.ones((self.dPhys, self.dVirt, 1, 1))/np.sqrt(self.dPhys) for n in range(self.N)]
        else:
            self.A = [item for item in A]

        self.rightCanonicalForm()
        self.canonicalCenter = self.N-1
        
    def singularValueDecomposition(matrix):

        try:
            u, s, v = np.linalg.svd(matrix, full_matrices = False)
        except np.linalg.LinAlgError:
            u, s, v = zgesvd(matrix, full_matrices = 0)[:3]

        return u, s, v

    def thinSingularValueDecomposition(matrix):
    
        u, s, v = mps.singularValueDecomposition(matrix)
        s = s[ s/np.sqrt(np.sum(s**2)) > mps.tolSVD ]

        u, s, v = u[:, :len(s)], s, v[:len(s)]
        
        return u, s, v

    def rightCanonicalForm(self):

        for n in range(self.N-1):

            shape = self.A[n].shape

            q, r = np.linalg.qr(self.A[n].reshape(shape[0]*shape[1]*shape[2], shape[3]), mode = 'reduced')

            self.A[n] = q.reshape(shape[0], shape[1], shape[2], -1)
            self.A[n+1] = np.tensordot(self.A[n+1], r, axes = (2, 1))
            self.A[n+1] = np.transpose(self.A[n+1], axes = (0, 1, 3, 2))

        self.canonicalCenter = self.N-1

    def canonicalForm(self, newCanonicalCenter):
  
        if self.canonicalCenter < newCanonicalCenter:
            for n in range(self.canonicalCenter, newCanonicalCenter):

                shape = self.A[n].shape
                u, s, v = mps.singularValueDecomposition(self.A[n].reshape(shape[0]*shape[1]*shape[2], shape[3]))

                self.A[n] = u.reshape(shape[0], shape[1], shape[2], -1)
                self.A[n+1] = np.tensordot(self.A[n+1], np.diag(s)@v, axes = (2, 1))
                self.A[n+1] = np.transpose(self.A[n+1], axes = (0, 1, 3, 2))
                
        if self.canonicalCenter > newCanonicalCenter:
            for n in range(self.canonicalCenter, newCanonicalCenter, -1):

                shape = self.A[n].shape
                u, s, v = mps.singularValueDecomposition(np.transpose(self.A[n], axes = (2, 0, 1, 3)).reshape(shape[2], shape[0]*shape[1]*shape[3]))

                self.A[n] = np.transpose(v.reshape(-1, shape[0], shape[1], shape[3]), axes = (1, 2, 0, 3))
                self.A[n-1] = np.tensordot(self.A[n-1], u@np.diag(s), axes = (-1, 0))

        self.canonicalCenter = newCanonicalCenter

    def truncateSingularValueDecomposition(self, bDim = None):

        self.rightCanonicalForm()

        for n in range(self.canonicalCenter, 0, -1):

            shape = self.A[n].shape

            u, s, v = mps.thinSingularValueDecomposition(np.transpose(self.A[n], axes = (2, 0, 1, 3)).reshape(shape[2], shape[0]*shape[1]*shape[3]))

            if bDim != None:
                u, s, v = u[:, :bDim], s[:bDim], v[:bDim]

            self.A[n] = np.transpose(v.reshape(-1, shape[0], shape[1], shape[3]), axes = (1, 2, 0, 3))
            self.A[n-1] = np.tensordot(self.A[n-1], u@np.diag(s), axes = (-1, 0))

        self.canonicalCenter = 0

    def complexSymmetricSVD(matrix):

        u, s, v = mps.singularValueDecomposition(matrix)
        d = v@u.conj()

        shape = d.shape
        # print(d)
        # assert np.amax(abs( abs(d) - np.eye(shape[0]) )) < mps.tolSVD, " degenerate singular values"

        d = sqrtm(d)
        newU, newV = u@d, d.conj()@v

        # assert np.amax(abs( newU - newV.T )) < mps.tolSVD, "non symmetric result"
        # assert np.amax(abs( matrix - newU@np.diag(s)@newU.T )) < mps.tolSVD, "error resulting SVD"

        return newU, s
        
    def truncateHastings(self, bDim = None):

        self.rightCanonicalForm()    
        contraction = np.ones((1, 1), dtype = complex)
        rEnv = [contraction.copy()]

        # COMPUTE RIGHT ENVIRONMENTS

        for n in range(self.N, 0, -1):

            if n != self.N-1:

                contraction = np.tensordot(self.A[n-1], contraction, axes = (-1, 0))
                contraction = np.tensordot(contraction, self.A[n-1], axes = ([0, 1, 3], [0, 1, 3]))

                rEnv.insert(0, contraction.copy())

            else:

                contraction = np.tensordot(self.A[n-1], contraction, axes = (-1, 0))

                shape = self.A[n-1].shape[0]
                X = 1-2*np.random.rand(shape, shape) # + 1j*(1-2*np.random.rand(shape, shape))
                X = X + X.T

                contraction = np.tensordot(X, contraction, axes = (-1, 0))
                contraction = np.tensordot(contraction, self.A[n-1], axes = ([0, 1, 3], [0, 1, 3]))

                rEnv.insert(0, contraction.copy())

        # TRUNCATE AT EACH BOND

        for n in range(self.N-1):

            u, s = mps.complexSymmetricSVD(rEnv[n+1])
            
            self.A[n], self.A[n+1] = np.tensordot(self.A[n], u, axes = (-1, 0)), np.tensordot(self.A[n+1], u.conj().T, axes = (2, -1))
            self.A[n], self.A[n+1] = self.A[n], np.transpose(self.A[n+1], axes = (0, 1, 3, 2))

            newDimension = min( len(s[ s/np.sqrt(np.sum(s**2)) > mps.tolSVD ]), bDim)

            self.A[n], self.A[n+1] = self.A[n][:, :, :, :newDimension], self.A[n+1][:, :, :newDimension]        

        self.rightCanonicalForm()
              

    def truncateSweeps(self, bDim):

        psi = deepcopy(self)
        psi.truncateSingularValueDecomposition(bDim)

        # COMPUTE THE RIGHT ENVIRONMENT

        rEnv = [np.ones((1, 1), dtype = complex)]

        for n in range(self.N-1, 0, -1):

            aux = np.tensordot(self.A[n], rEnv[0], axes = (-1, 0))
            aux = np.tensordot(aux, psi.A[n].conj(), axes = ([0, 1, 3], [0, 1, 3]))

            rEnv.insert(0, aux.copy())

        # START THE SWEEPS

        for iteration in range(10):
    
            # SWEEP RIGHT

            lEnv = [np.ones((1, 1), dtype = complex)]

            for n in range(self.N-1):

                # FIX THE TENSOR IN A GIVEN SITE

                aux = np.tensordot(lEnv[n], self.A[n], axes = (0, 2))
                aux = np.tensordot(aux, rEnv[n], axes = (3, 0))
                psi.A[n] = np.transpose(aux, axes = (1, 2, 0, 3))  

                # MOVE THE CANONICAL FORM TO THE RIGHT

                shape = psi.A[n].shape
                q, r = np.linalg.qr(psi.A[n].reshape(shape[0]*shape[1]*shape[2], shape[3]), mode = 'reduced')

                psi.A[n], psi.A[n+1] = q.reshape(shape[0], shape[1], shape[2], -1), np.transpose(np.tensordot(psi.A[n+1], r, axes = (2, -1)), axes = (0, 1, 3, 2))

                # COMPUTE THE LEFT ENVIRONMENT

                aux = np.tensordot(self.A[n], lEnv[n], axes = (2, 0))
                aux = np.tensordot(aux, psi.A[n].conj(), axes = ([0, 1, 3], [0, 1, 2]))

                lEnv.append(aux.copy())

            # SWEEP LEFT

            rEnv = [np.ones((1, 1), dtype = complex)]

            for n in range(self.N-1, 0, -1):

                # FIX THE TENSOR IN A GIVEN SITE

                aux = np.tensordot(lEnv[n], self.A[n], axes = (0, 2))
                aux = np.tensordot(aux, rEnv[0], axes = (3, 0))
                psi.A[n] = np.transpose(aux, axes = (1, 2, 0, 3))  

                # MOVE THE CANONICAL FORM TO THE LEFT
    
                shape = psi.A[n].shape
                u, s, v = mps.thinSingularValueDecomposition(np.transpose(psi.A[n], axes = (2, 0, 1, 3)).reshape(shape[2], shape[0]*shape[1]*shape[3]))

                psi.A[n] = np.transpose(v.reshape(-1, shape[0], shape[1], shape[3]), axes = (1, 2, 0, 3))
                psi.A[n-1] = np.tensordot(psi.A[n-1], u@np.diag(s), axes = (-1, 0))    

                shape = psi.A[n].shape
                q, r = np.linalg.qr(np.transpose(psi.A[n], axes = (0, 1, 3, 2)).reshape(shape[0]*shape[1]*shape[3], shape[2]), mode = 'reduced')

                psi.A[n], psi.A[n-1] = np.transpose(q.reshape(shape[0], shape[1], shape[3], -1), axes = (0, 1, 3, 2)), np.tensordot(psi.A[n-1], r, axes = (-1, -1))
                
                # COMPUTE THE RIGHT ENVIRONMENT

                aux = np.tensordot(self.A[n], rEnv[0], axes = (-1, 0))
                aux = np.tensordot(aux, psi.A[n].conj(), axes = ([0, 1, 3], [0, 1, 3]))

                rEnv.insert(0, aux.copy())

        psi.A[0] /= np.sqrt(psi.A[0].flatten()@psi.A[0].flatten().conj())
        psi.canonicalCenter = 0

        return psi       

    def reducedDensityMatrix(self, *x):

        if len(x) == 1:

            x = x[0]

            self.canonicalForm(x)
            rdm = np.tensordot(self.A[x], self.A[x].conj(), axes = ([1, 2, 3], [1, 2, 3]))

        elif len(x) == 2:

            x, y = min(x), max(x)

            self.canonicalForm(y)
            rdm = np.tensordot(self.A[x], self.A[x].conj(), axes = ([1, 2], [1, 2]))
            rdm = np.transpose(rdm, axes = [1, 3, 0, 2])

            for n in range(x+1, y):

                rdm = np.tensordot(self.A[n], rdm, axes = (2, 0))
                rdm = np.tensordot(rdm, self.A[n].conj(), axes = ([0, 1, 3], [0, 1, 2]))
                rdm = np.transpose(rdm, axes = (0, 3, 1, 2))

            rdm = np.tensordot(self.A[y], rdm, axes = (2, 0))
            rdm = np.tensordot(rdm, self.A[y].conj(), axes = ([1, 2, 3], [1, 3, 2]))
            rdm = np.transpose(rdm, axes = (1, 0, 2, 3))
    
        return rdm            

    def trace(self):

        aux = np.ones((1))
        for n in range(self.N):
            aux = aux@np.trace(self.A[n], axis1 = 0, axis2 = 1)
        return aux.item()

    def entropyReducedDensityMatrix(self, *x):

        if len(x) == 1:

            x = x[0]
            self.canonicalForm(x)
            rdm = np.tensordot(self.A[x], self.A[x].conj(), axes = ([1, 2, 3], [1, 2, 3]))

        elif len(x) == 2:

            x, y = min(x), max(x)
            self.canonicalForm(x)
            rdm = np.tensordot(self.A[x], self.A[x].conj(), axes = ([0, 1], [0, 1]))
            rdm = np.transpose(rdm, axes = (1, 3, 0, 2))

            for n in range(x+1, y+1):
    
                rdm = np.tensordot(self.A[n], rdm, axes = (2, 0))
                rdm = np.tensordot(rdm, self.A[n].conj(), axes = ([0, 1, 3], [0, 1, 2]))
                rdm = np.transpose(rdm, axes = (0, 3, 1, 2)) 

            rdm = np.transpose(rdm, axes = (2, 0, 3, 1))
            shape = rdm.shape
            rdm = rdm.reshape(shape[0]*shape[1], shape[2]*shape[3])

        rdm /= np.trace(rdm)
        w = np.linalg.eigvalsh(rdm)
        w[ w < self.tol] = self.tol

        return -(w*np.log2(w)).sum()

    def entropiesMatrixProductState(self):

        self.canonicalForm(0)

        entropies = []

        for n in range(0, self.N-1):

            shape = self.A[n].shape
            u, s, v = mps.thinSingularValueDecomposition(self.A[n].reshape(-1, shape[3]))

            self.A[n] = u.reshape(shape[0], shape[1], shape[2], -1)
            self.A[n+1] = np.tensordot(np.diag(s)@v, self.A[n+1], axes = (-1, 2))
            self.A[n+1] = np.transpose(self.A[n+1], axes = (1, 2, 0, 3))

            s = s/np.sqrt(np.sum(s**2))

            entropies.append( -np.sum(s**2*np.log2(s**2)))

        self.canonicalCenter = self.N - 1
        self.canonicalForm(0)

        return entropies

    def applyMPO(self, mpo):

        for n in range(self.N):

            self.A[n] = np.tensordot(mpo[n], self.A[n], axes = (1, 0))
            self.A[n] = np.transpose(self.A[n], axes = (0, 3, 1, 4, 2, 5))

            shape = self.A[n].shape
            self.A[n] = self.A[n].reshape(shape[0], shape[1], shape[2]*shape[3], shape[4]*shape[5])

    def applyMPOVirtual(self, mpo):

        for n in range(self.N):

            self.A[n] = np.tensordot(self.A[n], mpo[n], axes = (1, 1))
            self.A[n] = np.transpose(self.A[n], axes = (0, 3, 1, 4, 2, 5))     

            shape = self.A[n].shape
            self.A[n] = self.A[n].reshape(shape[0], shape[1], shape[2]*shape[3], shape[4]*shape[5])

    def expValueMPO(self, mpo):

        contraction = np.ones((1, 1, 1))

        for n in range(self.N):

            contraction = np.tensordot(self.A[n], contraction, axes = (2, 0))
            contraction = np.tensordot(contraction, mpo[n], axes = ([0, 3], [1, 2]))
            contraction = np.tensordot(contraction, self.A[n].conj(), axes = ([0, 2, 3], [1, 2, 0]))

        return contraction.item()

    def norm(self):
    
        contraction = np.ones((1, 1), dtype = complex)

        for n in range(self.N):

            contraction = np.tensordot(self.A[n], contraction, axes = (2, 0))
            contraction = np.tensordot(contraction, self.A[n].conj(), axes = ([0, 1, 3], [0, 1, 2]))

        return contraction.item()

    def scalarProduct(self, psi):

        contraction = np.ones((1, 1), dtype = complex)

        for n in range(self.N):

            contraction = np.tensordot(self.A[n], contraction, axes = (2, 0))
            contraction = np.tensordot(contraction, psi.A[n].conj(), axes = ([0, 1, 3], [0, 1, 2]))

        return contraction.item()

      

    ##########################################################################################################################

    def longRangeXY(self, J, alpha):

        W = np.zeros((4, 4, 2, 2), dtype = complex)

        exp = np.exp(-alpha)

        W[0, 0], W[3, 3] = np.eye(2), np.eye(2)
        W[1, 1], W[2, 2] = exp*np.eye(2), exp*np.eye(2)

        W[0, 1], W[0, 2] = mps.sigmaX, mps.sigmaY
        W[1, 3], W[2, 3] = J*mps.sigmaX, J*mps.sigmaY

        W = np.transpose(W, axes = (2, 3, 0, 1))

        vLeft, vRight = np.zeros((1, 4)), np.zeros((4, 1))
        vLeft[0, 0], vRight[-1, 0] = 1, 1

        W0, W1 = np.tensordot(W, vLeft, axes = (2, 1)), np.tensordot(W, vRight, axes = (3, 0))
        W0, W1 = np.transpose(W0, axes = (0, 1, 3, 2)), W1
        
        return [W0] + [W]*(self.N-2) + [W1]

    def WI_LongRangeXY(self, J, alpha, deltaT):

        W = np.zeros((3, 3, 2, 2), dtype = complex)

        exp = np.exp(-alpha)

        W[0, 0] = np.eye(2)
        W[1, 1], W[2, 2] = exp*np.eye(2), exp*np.eye(2)
        W[0, 1], W[0, 2] = np.sqrt(-1j*deltaT)*mps.sigmaX, np.sqrt(-1j*deltaT)*mps.sigmaY
        W[1, 0], W[2, 0] = np.sqrt(-1j*deltaT)*J*mps.sigmaX, np.sqrt(-1j*deltaT)*J*mps.sigmaY

        W = np.transpose(W, axes = (2, 3, 0, 1))

        vLeft, vRight = np.zeros((1, 3)), np.zeros((3, 1))
        vLeft[0, 0], vRight[0, 0] = 1, 1

        W0, W1 = np.tensordot(W, vLeft, axes = (2, 1)), np.tensordot(W, vRight, axes = (3, 0))
        W0, W1 = np.transpose(W0, axes = (0, 1, 3, 2)), W1
        
        return [W0] + [W]*(self.N-2) + [W1]

    def WII_LongRangeXY(self, J, alpha, deltaT):

        # First, define the matrices of operators A, B, C, D in the sense of PhysRevB.91.165112

        A, B, C, D = np.zeros((2, 2, 2, 2), dtype = complex), np.zeros((2, 1, 2, 2), dtype = complex), np.zeros((1, 2, 2, 2), dtype = complex), \
                        np.zeros((1, 1, 2, 2), dtype = complex)

        A[0, 0], A[1, 1] = np.exp(-alpha)*np.eye(2), np.exp(-alpha)*np.eye(2)
        B[0, 0], B[1, 0] = J*self.sigmaX, J*self.sigmaY
        C[0, 0], C[0, 1] = self.sigmaX, self.sigmaY
        D[0, 0] = np.zeros((2, 2))

        # Construct the bosonic operators

        WA_II, WB_II, WC_II, WD_II = np.zeros((2, 2, 2, 2), dtype = complex), np.zeros((2, 1, 2, 2), dtype = complex), np.zeros((1, 2, 2, 2), dtype = complex), \
                        np.zeros((1, 1, 2, 2), dtype = complex)

        for nx in range(2):
            for ny in range(2):

                F = np.zeros((4, 4, 2, 2), dtype = complex)

                # Diagonal elements

                F[0, 0], F[1, 1], F[2, 2], F[3, 3] = -1j*deltaT*D[0, 0], -1j*deltaT*D[0, 0], -1j*deltaT*D[0, 0], -1j*deltaT*D[0, 0]

                # A elements

                F[3, 0] = A[nx, ny]

                # B elements

                F[2, 0], F[3, 1] = np.sqrt(-1j*deltaT)*B[nx, 0], np.sqrt(-1j*deltaT)*B[nx, 0]

                # C elements

                F[1, 0], F[3, 2] = np.sqrt(-1j*deltaT)*C[0, ny], np.sqrt(-1j*deltaT)*C[0, ny]

                F = np.transpose(F, axes = (0, 2, 1, 3)).reshape(8, 8)

                vec = np.zeros((4), dtype = complex)
                vec[0] = 1

                F = expm(F).reshape(4, 2, 4, 2)[:, :, 0]
    
                WA_II[nx, ny] = F[3].copy()
                WB_II[nx,  0] = F[2].copy()
                WC_II[ 0, ny] = F[1].copy()
                WD_II[ 0,  0] = F[0].copy()

        W_II = np.zeros((3, 3, 2, 2), dtype = complex)

        W_II[0, 0] = WD_II[0, 0]
        W_II[1:, 0], W_II[0, 1:] = WB_II[:, 0], WC_II[0]
        W_II[1:, 1:] = WA_II

        W_II = np.transpose(W_II, axes = (2, 3, 0, 1))

        vLeft, vRight = np.zeros((1, 3)), np.zeros((3, 1))
        vLeft[0, 0], vRight[0, 0] = 1, 1

        W0, W1 = np.tensordot(W_II, vLeft, axes = (2, 1)), np.tensordot(W_II, vRight, axes = (3, 0))
        W0, W1 = np.transpose(W0, axes = (0, 1, 3, 2)), W1
        
        return [W0] + [W_II]*(self.N-2) + [W1]
        
        
    def evolutionboseHubbard(self, J, U, deltaT, maxN):
    
        # The hamiltonian is \sum_j -J(a_j^\dagger a_j+1 + hc) + U n_j (n_j -1)/2 
        # In order to construct the mpo that implements the evolution, we use trotterization
        # Split the Hamiltonian into one and two body terms
        
        # Compute the one body terms
        
        H1 = np.zeros((maxN, maxN), dtype = complex)
        
        for n in range(maxN):
        
            H1[n, n] = (U/2)*n*(n-1)
            
        exp_H1 = expm(-1j*H1*deltaT/2)
        
        # Compute the two body terms
        # Create the anhilation operator
        
        a = np.zeros((maxN, maxN), dtype = complex)        
        
        for n in range(1, maxN):
        
            a[n-1, n] = np.sqrt(n)
 
        hopping = np.tensordot(a.T.conj(), a, axes = 0) + np.tensordot(a, a.T.conj(), axes = 0)
        hopping = np.transpose(hopping, axes = (0, 2, 1, 3)).reshape(maxN**2, maxN**2)
       
        exp_H2 = expm(-1j*(-J)*hopping*deltaT)       
        exp_H2 = exp_H2.reshape(maxN, maxN, maxN, maxN)
        
        exp_H2 = np.transpose(exp_H2, axes = (0, 2, 1, 3)).reshape(maxN**2, maxN**2)
        u, s, v = np.linalg.svd(exp_H2)
        u, s, v = u, s[s/np.sqrt(np.sum(s**2)) > 1e-14], v
        
        u, s, v = u[:, :len(s)], s, v[:len(s)]
        
        left, right = u@np.diag(np.sqrt(s)), np.diag(np.sqrt(s))@v
        left, right = left.reshape(maxN, maxN, -1), right.reshape(-1, maxN, maxN)
        
        center = np.tensordot(right, left, axes = (2, 0))
        center = np.transpose(center, axes = (1, 2, 0, 3))
        
        W1, W2 = [exp_H1.reshape(maxN, maxN, 1, 1)]*self.N, [left.reshape(maxN, maxN, 1, -1)] + \
                 [center]*(self.N-2) + [np.transpose(right, axes = (1, 2, 0)).reshape(maxN, maxN, -1, 1)]
                 
        return W1, W2
        
        
    def evolutionBoseIsing(self, J, U, g, deltaT, maxN):
    
        # The hamiltonian is \sum_j -J(a_j^\dagger a_j+1 + hc) + U n_j (n_j -1)/2 
        # In order to construct the mpo that implements the evolution, we use trotterization
        # Split the Hamiltonian into one and two body terms
        
        # Compute the one body terms
        
        H1 = np.zeros((maxN, maxN), dtype = complex)
        
        for n in range(maxN):
        
            H1[n, n] = (U/2)*n*(n-1) + g*n
                       
        exp_H1 = expm(-1j*H1*deltaT/2)
        
        # Compute the two body terms
        # Create the anhilation operator
        
        a = np.zeros((maxN, maxN), dtype = complex)
        
        a = np.array([[0, 1, 0],
                      [0, 0, 0.1],
                      [0, 0, 0]])
            
        hopping = np.tensordot(a.T.conj(), a, axes = 0) + np.tensordot(a, a.T.conj(), axes = 0)
        hopping += np.tensordot(a, a, axes = 0) + np.tensordot(a.T.conj(), a.T.conj(), axes = 0)
        hopping = np.transpose(hopping, axes = (0, 2, 1, 3)).reshape(maxN**2, maxN**2)
       
        exp_H2 = expm(-1j*(-J)*hopping*deltaT)       
        exp_H2 = exp_H2.reshape(maxN, maxN, maxN, maxN)
        
        exp_H2 = np.transpose(exp_H2, axes = (0, 2, 1, 3)).reshape(maxN**2, maxN**2)
        u, s, v = np.linalg.svd(exp_H2)
        u, s, v = u, s[s/np.sqrt(np.sum(s**2)) > 1e-14], v
        
        u, s, v = u[:, :len(s)], s, v[:len(s)]
        
        left, right = u@np.diag(np.sqrt(s)), np.diag(np.sqrt(s))@v

        left, right = left.reshape(maxN, maxN, -1), right.reshape(-1, maxN, maxN)
        
        center = np.tensordot(right, left, axes = (2, 0))
        center = np.transpose(center, axes = (1, 2, 0, 3))
        
        W1, W2 = [exp_H1.reshape(maxN, maxN, 1, 1)]*self.N, [left.reshape(maxN, maxN, 1, -1)] + \
                 [center]*(self.N-2) + [np.transpose(right, axes = (1, 2, 0)).reshape(maxN, maxN, -1, 1)]
                 
        return W1, W2
        
        
        
        
        
        
        
    
        


                



        
        

        

        


        


        

        

    

           


      

            

        
    
         
