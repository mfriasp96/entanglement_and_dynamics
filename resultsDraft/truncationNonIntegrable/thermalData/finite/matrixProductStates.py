
import numpy as np
from scipy.linalg.lapack import zgesvd
from scipy.linalg import expm, sqrtm
from copy import deepcopy
from scipy.sparse.linalg import LinearOperator, expm_multiply

class mps:
    """Matrix product states (operators).

    Parameters
    ----------

    Attributes
    ----------

    """

    tol, tolSVD = 1e-24, 1e-12
    sigma0, sigmaX, sigmaY, sigmaZ = np.eye(2, dtype = complex), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])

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

    def applyMPO(self, mpo):

        for n in range(self.N):

            self.A[n] = np.tensordot(mpo.A[n], self.A[n], axes = (1, 0))
            self.A[n] = np.transpose(self.A[n], axes = (0, 3, 1, 4, 2, 5))

            shape = self.A[n].shape
            self.A[n] = self.A[n].reshape(shape[0], shape[1], shape[2]*shape[3], shape[4]*shape[5])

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
             

    def lanczosEvolutionSingleSite(psi, L, R, delta, D1, D2):

        # CODE THAT TAKES THE CANONICAL CENTER OF AN MPS, ON ONE SITE, PSI, AND EVOLVES IT FOR A TIME DELTAT UNDER THE ACTION OF THE OPERATOR delta LxR
        # D1 AND D2 ARE THE BOND DIMENSIONS ON BOTH SIDES OF THE CANONICAL CENTER

        d = psi.shape[0]

        def mv(v):

            v = v.reshape(D1, -1, D2)

            v = np.tensordot(R, v, axes = ([2, 3], [1, 2]))
            v = np.tensordot(L, v, axes = ([2, 1], [2, 3]))

            return delta*v.flatten()

        A = LinearOperator((d*D1*D2, d*D1*D2), matvec = mv, rmatvec = mv)

        # COMPUTE THE TRACE OF THE LINEAR OPERATOR

        tr = np.trace(L, axis1 = 0, axis2 = 1)@np.trace(np.trace(R, axis1 = 1, axis2 = 3), axis1 = 0, axis2 = 1)
        tr = tr.item()

        psi = np.transpose(psi, axes = (2, 0, 3, 1)).reshape(d*D1*D2, -1)

        psi = expm_multiply(A, psi, traceA = tr)
     
        psi = psi.reshape(D1, d, D2, -1)
        psi = np.transpose(psi, axes = (1, 3, 0, 2))

        return psi


    def alternativeEvolutionSingleSite(psi, L, R, delta, D1, D2):

        # CODE THAT TAKES THE CANONICAL CENTER OF AN MPS, ON ONE SITE, PSI, AND EVOLVES IT FOR A TIME DELTAT UNDER THE ACTION OF THE OPERATOR delta LxR
        # D1 AND D2 ARE THE BOND DIMENSIONS ON BOTH SIDES OF THE CANONICAL CENTER

        d = psi.shape[0]

        op = np.tensordot(L, R, axes = (2, 4))
        op = np.transpose(op, axes = (0, 2, 3, 1, 4, 5))

        shape = op.shape
        op = op.reshape(shape[0]*shape[1]*shape[2], shape[3]*shape[4]*shape[5])

        psi = np.transpose(psi, axes = (2, 0, 3, 1)).reshape(d*D1*D2, -1)

        psi = expm(delta*op)@psi
     
        psi = psi.reshape(D1, d, D2, -1)
        psi = np.transpose(psi, axes = (1, 3, 0, 2))

        return psi

    def expectationValue(self, H):
        
        rEnv = np.ones((1, 1, 1), dtype = complex)

        for n in range(self.N)[::-1]:
    
            rEnv = np.tensordot(self.A[n], rEnv, axes = (3, 0))
            rEnv = np.tensordot(rEnv, H.A[n], axes = ([0, 3], [1, 3]))

            rEnv = np.tensordot(rEnv, self.A[n].conj(), axes = ([0, 3, 2], [1, 0, 3]))
    
        return rEnv.item()        

    def timeDependentVariationalPrincipleStep(self, H, delta):

        # FIRST; WE NEED TO PUT THE MPS IN RIGHT CANONICAL FORM

        self.canonicalForm(0)

        # SECOND; COMPUTE THE LEFT AND RIGHT ENVIRONMENTS

        lEnv, rEnv = [np.ones((1, 1, 1), dtype = complex)], [np.ones((1, 1, 1), dtype = complex)]

        for n in range(self.N)[::-1]:
    
            aux = np.tensordot(self.A[n], rEnv[0], axes = (3, 0))
            aux = np.tensordot(aux, H.A[n], axes = ([0, 3], [1, 3]))
            aux = np.tensordot(aux, self.A[n].conj(), axes = ([0, 3, 2], [1, 0, 3]))

            rEnv.insert(0, aux.copy())

        # NOW START TO EVOLVE FROM THE LEFT

        for n in range(self.N-1):
        
            # DOUBLE SITE

            L, R = lEnv[n].copy(), rEnv[n+2].copy()
      
            R = np.tensordot(H.A[n+1], R, axes = (-1, 1))
            R = np.tensordot(H.A[n], R, axes = (-1, 2))

            L, R = np.transpose(L, axes = (2, 0, 1)), np.transpose(R, axes = (0, 3, 6, 1, 4, 5, 2))
            shape = R.shape

            R = R.reshape(shape[0]*shape[1], shape[2], shape[3]*shape[4], shape[5], shape[6])

            psi = np.tensordot(self.A[n], self.A[n+1], axes = (-1, 2))
            psi = np.transpose(psi, axes = (0, 3, 1, 4, 2, 5))

            shape = psi.shape
            psi = psi.reshape(shape[0]*shape[1], shape[2]*shape[3], shape[4], shape[5])

            D1, D2 = shape[4], shape[5]

            mps.lanczosEvolutionSingleSite(psi, L, R, delta/2, D1, D2)
            psi = mps.lanczosEvolutionSingleSite(psi, L, R, delta/2, D1, D2)

            # RECONSTRUCT THE PIECES

            psi = psi.reshape(shape[0], shape[1], shape[2], shape[3], shape[4], shape[5])
            psi = np.transpose(psi, axes = (0, 2, 4, 1, 3, 5))

            u, s, v = mps.thinSingularValueDecomposition(psi.reshape(shape[0]*shape[2]*shape[4], -1))
            u, v = u, np.diag(s)@v

            u, v = u.reshape(shape[0], shape[2], shape[4], -1), v.reshape(-1, shape[1], shape[3], shape[5])

            self.A[n], self.A[n+1] = u, np.transpose(v, axes = (1, 2, 0, 3))

            if n == self.N-2:
                break
            else:
                pass

            # COMPUTE THE ENVIRONMENT TO THE LEFT

            aux = np.tensordot(self.A[n], lEnv[-1], axes = (2, 0))
            aux = np.tensordot(aux, H.A[n], axes = ([0, 3], [1, 2]))
            aux = np.tensordot(aux, self.A[n].conj(), axes = ([0, 2, 3], [1, 2, 0]))

            lEnv.append(aux.copy())

            # SINGLE SITE

            L, R = lEnv[n+1].copy(), rEnv[n+2].copy()

            R = np.tensordot(H.A[n+1], R, axes = (-1, 1))
            L, R = np.transpose(L, axes = (2, 0, 1)), np.transpose(R, axes = (0, 4, 1, 3, 2))

            shape = self.A[n+1].shape
            D1, D2 = shape[2], shape[3]

            mps.lanczosEvolutionSingleSite(self.A[n+1], L, R, -delta/2, D1, D2)
            self.A[n+1] = mps.lanczosEvolutionSingleSite(self.A[n+1], L, R, -delta/2, D1, D2)

        # ITERATE IN THE OTHER DIRECTION

        for n in range(self.N-1)[::-1]:

            # DOUBLE SITE

            L, R = lEnv[n].copy(), rEnv[n+2].copy()
      
            R = np.tensordot(H.A[n+1], R, axes = (-1, 1))
            R = np.tensordot(H.A[n], R, axes = (-1, 2))

            L, R = np.transpose(L, axes = (2, 0, 1)), np.transpose(R, axes = (0, 3, 6, 1, 4, 5, 2))
            shape = R.shape

            R = R.reshape(shape[0]*shape[1], shape[2], shape[3]*shape[4], shape[5], shape[6])

            psi = np.tensordot(self.A[n], self.A[n+1], axes = (-1, 2))
            psi = np.transpose(psi, axes = (0, 3, 1, 4, 2, 5))

            shape = psi.shape
            psi = psi.reshape(shape[0]*shape[1], shape[2]*shape[3], shape[4], shape[5])

            D1, D2 = shape[4], shape[5]

            mps.lanczosEvolutionSingleSite(psi, L, R, delta/2, D1, D2)
            psi = mps.lanczosEvolutionSingleSite(psi, L, R, delta/2, D1, D2)

            # RECONSTRUCT THE PIECES

            psi = psi.reshape(shape[0], shape[1], shape[2], shape[3], shape[4], shape[5])
            psi = np.transpose(psi, axes = (0, 2, 4, 1, 3, 5))

            u, s, v = mps.thinSingularValueDecomposition(psi.reshape(shape[0]*shape[2]*shape[4], -1))
            u, v = u@np.diag(s), v

            u, v = u.reshape(shape[0], shape[2], shape[4], -1), v.reshape(-1, shape[1], shape[3], shape[5])

            self.A[n], self.A[n+1] = u, np.transpose(v, axes = (1, 2, 0, 3))

            if n == 0:
                break
            else:
                pass

            # COMPUTE THE ENVIRONMENT TO THE RIGHT

            aux = np.tensordot(self.A[n+1], rEnv[n+2], axes = (3, 0))
            aux = np.tensordot(aux, H.A[n+1], axes = ([0, 3], [1, 3]))
            aux = np.tensordot(aux, self.A[n+1].conj(), axes = ([0, 3, 2], [1, 0, 3]))

            rEnv[n+1] = aux.copy()

            # SINGLE SITE

            L, R = lEnv[n].copy(), rEnv[n+1].copy()

            R = np.tensordot(H.A[n], R, axes = (-1, 1))
            L, R = np.transpose(L, axes = (2, 0, 1)), np.transpose(R, axes = (0, 4, 1, 3, 2))

            shape = self.A[n].shape
            D1, D2 = shape[2], shape[3]

            mps.lanczosEvolutionSingleSite(self.A[n], L, R, -delta/2, D1, D2)
            self.A[n] = mps.lanczosEvolutionSingleSite(self.A[n], L, R, -delta/2, D1, D2)

    def toDense(self):
    
        vec = np.ones((1, 1, 1))

        for n in range(self.N):

            vec = np.tensordot(vec, self.A[n], axes = (-1, 2))
            vec = np.transpose(vec, axes = (0, 2, 1, 3, 4))

            shape = vec.shape
            vec = vec.reshape(shape[0]*shape[1], shape[2]*shape[3], shape[4])

        shape = vec.shape
        return vec.reshape(shape[0], shape[1])

    def nextTearestNeighbourIsingMPO(J1, J2, g, h, N):

        # H = \sum_n ( J1 Z_n Z_n+1 + J2 Z_n Z_n+2 + g X_n + h Z_n)

        W = np.zeros((2, 2, 5, 5), dtype = complex)

        W[:, :, 0, 0], W[:, :, 0, 1], W[:, :, 0, 2], W[:, :, 0, 4] = mps.sigma0, J1*mps.sigmaZ, J2*mps.sigmaZ, g*mps.sigmaX + h*mps.sigmaZ
        W[:, :, 1, 4] = mps.sigmaZ
        W[:, :, 2, 3] = mps.sigma0
        W[:, :, 3, 4] = mps.sigmaZ
        W[:, :, 4, 4] = mps.sigma0

        l, r = np.zeros((1, 5), dtype = complex), np.zeros((5, 1), dtype = complex)
        l[0, 0], r[4, 0] = 1, 1

        l, r = np.tensordot(W, l, axes = (2, -1)), np.tensordot(W, r, axes = (-1, 0))
        l, r = np.transpose(l, axes = (0, 1, 3, 2)), r

        H = fixedMPS(N = N, dPhys = 2, dVirt = 2, A = [l] + [W]*(N-2) + [r])
           
        return H       

class fixedMPS:
    """Matrix product states (operators).

    Parameters
    ----------

    Attributes
    ----------

    """

    def __init__(self, N, dPhys, dVirt, A = None):

        self.N, self.dPhys, self.dVirt = N, dPhys, dVirt

        if A is None:
            self.A = [np.ones((self.dPhys, self.dVirt, 1, 1))/np.sqrt(self.dPhys) for n in range(self.N)]
        else:
            self.A = [item for item in A]

    def addSiteMPS(self, location, tensor = np.ones((1, 1, 1, 1), dtype = complex)):

        self.A.insert(location, tensor)
        self.N = len(self.A)

    def toDense(self):
    
        vec = np.ones((1, 1, 1))

        for n in range(self.N):

            vec = np.tensordot(vec, self.A[n], axes = (-1, 2))
            vec = np.transpose(vec, axes = (0, 2, 1, 3, 4))

            shape = vec.shape
            vec = vec.reshape(shape[0]*shape[1], shape[2]*shape[3], shape[4])

        shape = vec.shape
        return vec.reshape(shape[0], shape[1])




        


        

        

    

           


      

            

        
    
         
