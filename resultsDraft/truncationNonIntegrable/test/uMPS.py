
import numpy as np
from scipy.linalg.lapack import zgesvd
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import minimize, approx_fprime, check_grad

class uMPS:
    """Matrix product operator, finite (MPO) or infinite (iMPO).

    Parameters
    ----------
    A : list of numpy ndarrays
        Defines the tensor at each site that constitutes the unit cell.
    lamb: list of numpy ndarrays
        List of singular values at each bond.

    Attributes
    ----------
    L : int
        Length of the unit cell.
    d : int
        Physical dimension of the local site.
    canonical: bool
        Whether the MPS is in right canonical form.
    tolSVD: float
        Class atribute.
    """

    tolSVD, maxiter, tol = 1e-5, 2e2, 1e-10

    def __init__(self, A, lamb = None):
        
        self.A = A
        self.L = len(self.A)   
        self.d = len(self.A[0])
        self.canonical = False

        if lamb is None:
            self.lamb = [np.ones((self.A[n].shape[2])) for n in range(self.L)] 
        else:
            self.canonical = True
            self.lamb = lamb

    def xc(self):
        return self.A[0].shape[2]

    def svd(matrix):
        try:
            return np.linalg.svd(matrix, full_matrices = False)
        except np.linalg.LinAlgError:
            np.save('matrix.npy', matrix)
            return zgesvd(matrix, full_matrices = 0)[:3]

    def applyMPO(self, M):
        """ Function function function

        Parameters
        ----------
        M: numpy ndarray    
            Matrix represeting at each site the MPO to apply to your state.

        """
    
        self.canonical = False
        
        for n in range(self.L):
            shapeMPO, shapeMPS = list(M[n].shape), list(self.A[n].shape)

            self.A[n] = np.tensordot(M[n], self.A[n], axes = (-1, 0))
            self.A[n] = np.transpose(self.A[n], axes = (0, 3, 1, 4, 2, 5)).reshape(shapeMPO[0], shapeMPS[1], shapeMPO[1]*shapeMPS[2], shapeMPO[2]*shapeMPS[3])

    
    def squareRootMatrix(matrix):
        """

        Parameters
        ----------
        matrix: float
            Matrix to compute the SVD.

        Returns
        ----------
        squareRootMatrix: numpy.ndarray
            Matrix constructing the MPO
        """

        w, v = np.linalg.eigh(matrix)
        w, v = w[::-1], v[:, ::-1]
        return v@np.diag(np.sqrt(w.astype(complex))) 

    def fixedPoint(self, vec, leftToRight, maxiter, tol):
        """ Function function function

        Parameters
        ----------
        leftToRight: numpy ndarray    
            Matrix represeting at each site the MPO to apply to your state.
        maxiter:
            Parameter parameter parameter
        tol:
            Parameter parameter parameter

        Returns
        -------
        fixedPoint : numpy ndarray
            Return return return.

        """

        if leftToRight == True:
            aux = [np.copy(item) for item in self.A]              
            
            if self.canonical == True:
                return np.diag(self.lamb[0])
            else:
                pass

        if leftToRight == False:

            aux = [np.transpose(item, axes = (0, 1, 3, 2)) for item in self.A[::-1]]

            if self.canonical == True:
                return np.eye(self.xc())
            else:
                pass

        norm = np.conj(vec.flatten())@vec.flatten()
        vec = vec/np.sqrt(norm)

        convergence, eigVal = 1, 0.1

        for iteration in range(int(maxiter)):

            if iteration < maxiter and abs(convergence) > tol:
                vecOld = np.copy(vec)
    
                # Apply iteratively the unit cell transfer operator 

                for n in range(self.L):

                    vec = np.tensordot(aux[n], vec, axes = (2, 0))
                    vec = np.tensordot(vec, np.conj(aux[n]), axes = ([0, 1, 3], [0, 1, 2]))

                convergence = np.conj(vec.flatten())@vecOld.flatten()/eigVal - 1
                eigVal = np.conj(vec.flatten())@vecOld.flatten()
                norm = np.conj(vec.flatten())@vec.flatten()
                vec = vec/np.sqrt(norm)

            else:
                break

        idx = np.argmax(abs(np.diag(vec)))
        vec /= vec[idx, idx]/abs(vec[idx, idx])

        fixedPoint = uMPS.squareRootMatrix(vec)
        return fixedPoint

    def waveFunction(self, L, A, R):
        """ Function function function

        Parameters
        ----------
        leftToRight: numpy ndarray    
            Matrix represeting at each site the MPO to apply to your state.
        maxiter:
            Parameter parameter parameter
        tol:
            Parameter parameter parameter

        Returns
        -------
        fixedPoint : numpy ndarray
            Return return return.

        """
        
        tensor = np.eye(A[0].shape[2])
        
        for item in A:
            tensor = np.tensordot(tensor, item, axes = (-1, 2))

        tensor = np.tensordot(tensor, L, axes = (0, 0))
        tensor = np.tensordot(tensor, R, axes = (-2, 0))

        return tensor

    def truncate(self, xc1, xc2, initGuess = False):
        """ Function function function

        Parameters
        ----------
        xc1, xc2: int, int    
            Maximum bond dimension across the outer bond of the unit cell, and maximum bond dimension across the interior of the unit cell.


        """

        if initGuess == True:
            aux = np.tensordot(np.eye(2), np.diag(self.lamb[0]**2), axes = 0)
            aux = np.transpose(aux, axes = (0, 2, 1, 3)).reshape(2*len(self.lamb[0]), -1)
            L, R = self.fixedPoint(vec = aux, leftToRight = True, maxiter = self.maxiter, tol = self.tol), self.fixedPoint(vec = np.eye(2*len(self.lamb[0])), \
                                                                            leftToRight = False, maxiter = self.maxiter, tol = self.tol)   
        else:     
            L, R = self.fixedPoint(vec = np.eye(self.xc()), leftToRight = True, maxiter = self.maxiter, tol = self.tol), self.fixedPoint(vec = np.eye(self.xc()), \
                                                                            leftToRight = False, maxiter = self.maxiter, tol = self.tol)
        
        waveFunc = self.waveFunction(L, self.A, R)
        
        u, s, v = uMPS.svd(np.transpose(L)@R)
        s = s[s/np.sqrt(np.sum(s**2)) > self.tolSVD]
        u, s, v = u[:, :len(s)], s, v[:len(s)]

        if len(s) > xc1:
            u, s, v = u[:, :xc1], s[:xc1], v[:xc1]

        waveFunc = np.tensordot(waveFunc, np.diag(1/s)@np.conj(np.transpose(u)), axes = (-2, -1))
        waveFunc = np.tensordot(waveFunc, np.conj(np.transpose(v)), axes = (-2, 0))
        
        shape = list(waveFunc.shape)
        aux = uMPS([waveFunc.reshape(-1, 1, shape[-2], shape[-1])])
        startingPoint = np.transpose(L)@R@np.conj(np.transpose(v))
        startingPoint = np.transpose(startingPoint)@np.conj(startingPoint)
        L = aux.fixedPoint(vec = startingPoint, leftToRight = True, maxiter = self.maxiter, tol = self.tol)
        leftFixedPoint = np.tensordot(L, np.conj(L), axes = (1, 1))    

        w, v = np.linalg.eigh(leftFixedPoint)
        w, v = w[::-1], v[:, ::-1]
        
        # Set the largest elements in each column to have phase zero

        for n in range(v.shape[1]):
            idx = np.argmax(abs(v[:, n]))
            phase = v[idx, n]/abs(v[idx, n])
            v[:, n] = v[:, n]/phase

        waveFunc = np.tensordot(waveFunc, v, axes = (-2, 0))
        waveFunc = np.tensordot(waveFunc, np.conj(v), axes = (-2, 0))

        waveFunc = np.tensordot(waveFunc, np.diag(np.sqrt(w)), axes = (-2, 0))
        waveFunc = np.swapaxes(waveFunc, axis1 = -1, axis2 = -2)

        shapeWaveFunc = list(waveFunc.shape)
        waveFunc = waveFunc.reshape(-1, shapeWaveFunc[-2], shapeWaveFunc[-1])

        for n in range(self.L-1):

            n = -1 - n
            shapeA = list(self.A[n].shape)
            aux = int(waveFunc.shape[0]/(shapeA[0]*shapeA[1]))
            waveFunc = waveFunc.reshape(aux, shapeA[0]*shapeA[1], shapeWaveFunc[-2], -1)
            waveFunc = np.transpose(waveFunc, axes = (0, 2, 1, 3))
            u, s, v = uMPS.svd(waveFunc.reshape(aux*shapeWaveFunc[-2], -1))

            s = s[s/np.sqrt(np.sum(s**2)) > self.tolSVD]
            u, s, v = u[:, :len(s)], s, v[:len(s)]

            if len(s) > xc2:
                u, s, v = u[:, :xc2], s[:xc2], v[:xc2]
            
            shape = list(u.shape)
            waveFunc = np.tensordot(u, np.diag(s), axes = (-1, 0)).reshape(-1, shapeWaveFunc[-2], shape[1])
            v = v.reshape(shape[1], shapeA[0], shapeA[1], -1)
            self.A[n] = np.transpose(v, axes = (1, 2, 0, 3))
            self.lamb[n] = np.copy(s)

        shapeA, shapeWaveFunc = list(self.A[0].shape), list(waveFunc.shape)
        waveFunc = np.tensordot(waveFunc, np.diag(1/np.sqrt(w.astype(complex))), axes = (1, 0))
        waveFunc = np.transpose(waveFunc, axes = (0, 2, 1)).reshape(shapeA[0], shapeA[1], shapeWaveFunc[1], shapeWaveFunc[2])

        self.A[0] = np.copy(waveFunc)
        self.lamb[0] = np.copy(np.sqrt(w.astype(complex)))
        self.canonical = True

    def truncate_even(self, xc1, xc2, initGuess = False):
        """ Function function function

        Parameters
        ----------
        xc1, xc2: int, int    
            Maximum bond dimension across the outer bond of the unit cell, and maximum bond dimension across the interior of the unit cell.


        """

        if initGuess == True:

            aux = np.tensordot(np.eye(2), np.diag(self.lamb[0]**2), axes = 0)
            aux = np.transpose(aux, axes = (0, 2, 1, 3)).reshape(2*len(self.lamb[0]), -1)
            L, R = self.fixedPoint(vec = aux, leftToRight = True, maxiter = self.maxiter, tol = self.tol), self.fixedPoint(vec = np.eye(2*len(self.lamb[0])), \
                                                                            leftToRight = False, maxiter = self.maxiter, tol = self.tol)   
        else:     
            L, R = self.fixedPoint(vec = np.eye(self.xc()), leftToRight = True, maxiter = self.maxiter, tol = self.tol), self.fixedPoint(vec = np.eye(self.xc()), \
                                                                            leftToRight = False, maxiter = self.maxiter, tol = self.tol)
        
        waveFunc = self.waveFunction(L, self.A, R)
        
        u, s, v = uMPS.svd(np.transpose(L)@R)
        s = s[s/np.sqrt(np.sum(s**2)) > self.tolSVD]
        u, s, v = u[:, :len(s)], s, v[:len(s)]

        bd = len(s)

        if len(s) > xc1:
            u, s, v = u[:, :xc1], s[:xc1], v[:xc1]

        waveFunc = np.tensordot(waveFunc, np.diag(1/s)@np.conj(np.transpose(u)), axes = (-2, -1))
        waveFunc = np.tensordot(waveFunc, np.conj(np.transpose(v)), axes = (-2, 0))
        
        shape = list(waveFunc.shape)
        aux = uMPS([waveFunc.reshape(-1, 1, shape[-2], shape[-1])])
        startingPoint = np.transpose(L)@R@np.conj(np.transpose(v))
        startingPoint = np.transpose(startingPoint)@np.conj(startingPoint)
        L = aux.fixedPoint(vec = startingPoint, leftToRight = True, maxiter = self.maxiter, tol = self.tol)
        leftFixedPoint = np.tensordot(L, np.conj(L), axes = (1, 1))    

        w, v = np.linalg.eigh(leftFixedPoint)
        w, v = w[::-1], v[:, ::-1]
        
        # Set the largest elements in each column to have phase zero

        for n in range(v.shape[1]):
            idx = np.argmax(abs(v[:, n]))
            phase = v[idx, n]/abs(v[idx, n])
            v[:, n] = v[:, n]/phase

        waveFunc = np.tensordot(waveFunc, v, axes = (-2, 0))
        waveFunc = np.tensordot(waveFunc, np.conj(v), axes = (-2, 0))

        waveFunc = np.tensordot(waveFunc, np.diag(np.sqrt(w)), axes = (-2, 0))
        waveFunc = np.swapaxes(waveFunc, axis1 = -1, axis2 = -2)

        shapeWaveFunc = list(waveFunc.shape)
        waveFunc = waveFunc.reshape(-1, shapeWaveFunc[-2], shapeWaveFunc[-1])

        for n in range(self.L-1):

            n = -1 - n
            shapeA = list(self.A[n].shape)
            aux = int(waveFunc.shape[0]/(shapeA[0]*shapeA[1]))
            waveFunc = waveFunc.reshape(aux, shapeA[0]*shapeA[1], shapeWaveFunc[-2], -1)
            waveFunc = np.transpose(waveFunc, axes = (0, 2, 1, 3))
            u, s, v = uMPS.svd(waveFunc.reshape(aux*shapeWaveFunc[-2], -1))

            if len(s) > bd:
                u, s, v = u[:, :xc2], s[:xc2], v[:xc2]
            
            shape = list(u.shape)
            waveFunc = np.tensordot(u, np.diag(s), axes = (-1, 0)).reshape(-1, shapeWaveFunc[-2], shape[1])
            v = v.reshape(shape[1], shapeA[0], shapeA[1], -1)
            self.A[n] = np.transpose(v, axes = (1, 2, 0, 3))
            self.lamb[n] = np.copy(s)

        shapeA, shapeWaveFunc = list(self.A[0].shape), list(waveFunc.shape)
        waveFunc = np.tensordot(waveFunc, np.diag(1/np.sqrt(w.astype(complex))), axes = (1, 0))
        waveFunc = np.transpose(waveFunc, axes = (0, 2, 1)).reshape(shapeA[0], shapeA[1], shapeWaveFunc[1], shapeWaveFunc[2])

        self.A[0] = np.copy(waveFunc)
        self.lamb[0] = np.copy(np.sqrt(w.astype(complex)))
        self.canonical = True

    #################################################FACTORIZE FAST AND SLOW DEGREES OF FREEDOM ###############################################################

    def approxTensor(top, bottom, u1, u2):

        appTensor = np.tensordot(top, u1, axes = (1, 1))
        appTensor = np.tensordot(appTensor, np.diag(bottom), axes = (-1, 0))
        appTensor = np.tensordot(appTensor, u2, axes = ([1, 3], [1, 2]))

        return appTensor

    def distance(tensor, top, bottom, u1, u2):
        A, B = tensor.flatten(), uMPS.approxTensor(top, bottom, u1, u2).flatten()

        return np.sum(abs(A - B)**2)

    def factorizeBlock(tensor, d, xSlow, xFast):

        # Initialize a set of random tensors
        top, bottom = np.random.rand(d, xSlow, xSlow), np.ones(xFast)/np.sqrt(xFast)
        u1, u2 = np.random.rand(xSlow*xFast, xSlow*xFast), np.random.rand(xSlow*xFast, xSlow*xFast)
        u1, u2 = uMPS.svd(u1)[0].reshape(xSlow*xFast, xSlow, xFast), uMPS.svd(u2)[0].reshape(xSlow*xFast, xSlow, xFast)

        norm = uMPS.approxTensor(top, bottom, u1, u2).flatten()
        norm = norm@np.conj(norm)

        top = top/np.sqrt(norm)

        distOld = uMPS.distance(tensor, top, bottom, u1, u2)

        for step in range(10**4):

            # Optimize over the left unitary. Compute the environment

            env = np.tensordot(top, u2, axes = (2, 1))
            env = np.tensordot(env, np.diag(bottom), axes = (3, -1))
            env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 2]))

            env = env.reshape(xSlow*xFast, xSlow*xFast)
            v, s, w = uMPS.svd(env)

            u1 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
            u1 = u1.reshape(xSlow*xFast, xSlow, xFast)

            # print(step, distance(tensor, top, bottom, u1, u2), time.time() - startTime)

            # Optimize over the right unitary. Compute the environment

            env = np.tensordot(top, u1, axes = (1, 1))
            env = np.tensordot(env, np.diag(bottom), axes = (-1, 0))
            env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 1]))

            env = env.reshape(xSlow*xFast, xSlow*xFast)
            v, s, w = uMPS.svd(env)

            u2 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
            u2 = u2.reshape(xSlow*xFast, xSlow, xFast)

            # print(step, distance(tensor, top, bottom, u1, u2), time.time() - startTime)

            # Optimize over the top tensor and lower tensor. Compute the environment

            overlap = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
            overlap = np.tensordot(overlap, np.conj(u2), axes = (1, 0))
            rho = np.tensordot(overlap, np.conj(overlap), axes = ([0, 1, 3], [0, 1, 3]))
            rho = rho.reshape(xFast**2, xFast**2)
            w, v = np.linalg.eigh(rho)

            bottom = v[:, -1].reshape(xFast, xFast)
            top = np.tensordot(overlap, bottom, axes = ([2, 4], [0, 1]))
            u, bottom, v = uMPS.svd(bottom)

            u1, u2 = np.tensordot(u1, u, axes = (-1, 0)), np.tensordot(u2, v, axes = (-1, -1))

            dist = uMPS.distance(tensor, top, bottom, u1, u2)

            if abs(dist - distOld)/distOld < 1e-7 or dist < 1e-10 or 2*np.log2(np.sum(bottom)) < 0.1:

            #    print('hasta aqui', step)
                return u1, u2, top, bottom

            else:
                distOld = dist

        return u1, u2, top, bottom

    ########################################################CORRECT ANSTATZ####################################################################################

    def costFun(tensor, dSlow, dPhys, dPurification, dVirt, left, right):

        idx1, idx2 = dPurification*dVirt*dSlow, 2*dPhys*dSlow*dSlow

        # Construct the three pieces

        A, B, C = tensor[:idx1].reshape(2, -1), tensor[idx1:idx1+idx2].reshape(2, -1), tensor[idx1+idx2:].reshape(2, -1)
        A, B, C = A[0] + 1j*A[1], B[0] + 1j*B[1], C[0] + 1j*C[1]

        A, B, C = A.reshape(int(dPurification/2), dVirt, dSlow), B.reshape(dPhys, dSlow, dSlow), C.reshape(int(dPurification/2), dSlow, dVirt)

        tensor = np.tensordot(B, A, axes = (1, -1))
        tensor = np.tensordot(tensor, C, axes = (1, 1))
        tensor = np.transpose(tensor, axes = (0, 2, 4, 1, 3)).reshape(dPhys, dVirt, dVirt, dPurification)

        rhoLeft, rhoRight = np.tensordot(tensor, np.conj(tensor), axes = ([-2, -1], [-2, -1])), np.tensordot(tensor, np.conj(tensor), axes = ([-3, -1], [-3, -1]))
        normRhoLeft, normRhoRight = rhoLeft/np.trace(rhoLeft.reshape(dPhys*dVirt, -1)), rhoRight/np.trace(rhoRight.reshape(dPhys*dVirt, -1))
        normRhoLeft, normRhoRight = normRhoLeft - left, normRhoRight - right

        wLeft, vLeft = np.linalg.eigh(normRhoLeft.reshape(dPhys*dVirt, -1))
        wRight, vRight = np.linalg.eigh(normRhoRight.reshape(dPhys*dVirt, -1))

        # DEFINE FOR LATER RETURN THE COST FUNCTION

        fun = 0.5*np.sum(wLeft**2) + 0.5*np.sum(wRight**2)

        # COMPUTE THE GRADIENT OF THE TWO DENSITY MATRICES

        gradLeft, gradRight = 0.5*np.conj(vLeft)@np.diag(2*wLeft)@np.transpose(vLeft), 0.5*np.conj(vRight)@np.diag(2*wRight)@np.transpose(vRight)
        gradLeft, gradRight = gradLeft.reshape(dPhys, dVirt, dPhys, dVirt), gradRight.reshape(dPhys, dVirt, dPhys, dVirt)

        gradLeft = -tensor*(gradLeft.reshape(-1)@rhoLeft.reshape(-1)/np.trace(rhoLeft.reshape(dPhys*dVirt, -1))**2) + \
                        np.tensordot(gradLeft, tensor, axes = ([0, 1], [0, 1]))/np.trace(rhoLeft.reshape(dPhys*dVirt, -1))
        gradRight = -tensor*(gradRight.reshape(-1)@rhoRight.reshape(-1)/np.trace(rhoRight.reshape(dPhys*dVirt, -1))**2) + \
                        np.transpose(np.tensordot(gradRight, tensor, axes = ([0, 1], [0, 2]))/np.trace(rhoRight.reshape(dPhys*dVirt, -1)), axes = (0, 2, 1, 3))
        
        grad = 2*(gradLeft + gradRight)
        grad = grad.reshape(dPhys, dVirt, dVirt, int(dPurification/2), int(dPurification/2))

        gradA = np.tensordot(grad, np.conj(C), axes = ([2, 4], [2, 0]))
        gradA = np.tensordot(gradA, np.conj(B), axes = ([0, 3], [0, 2]))
        gradA = np.transpose(gradA, axes = (1, 0, 2))

        gradB = np.tensordot(grad, np.conj(C), axes = ([2, 4], [2, 0]))
        gradB = np.tensordot(gradB, np.conj(A), axes = ([1, 2], [1, 0]))
        gradB = np.transpose(gradB, axes = (0, 2, 1))

        gradC = np.tensordot(grad, np.conj(A), axes = ([1, 3], [1, 0]))
        gradC = np.tensordot(gradC, np.conj(B), axes = ([0, 3], [0, 1]))
        gradC = np.transpose(gradC, axes = (1, 2, 0))

        grad = list(np.real(gradA).reshape(-1)) + list(np.imag(gradA).reshape(-1)) + list(np.real(gradB).reshape(-1)) + list(np.imag(gradB).reshape(-1)) + \
                    list(np.real(gradC).reshape(-1)) + list(np.imag(gradC).reshape(-1))
        grad = np.array(grad)

        return (fun, grad)


    def traceDistance(tensor, dSlow, dPhys, dPurification, dVirt, left, right):

        idx1, idx2 = dPurification*dVirt*dSlow, 2*dPhys*dSlow*dSlow

        # CONSTRUCT THE THREE PIECES

        A, B, C = tensor[:idx1].reshape(2, -1), tensor[idx1:idx1+idx2].reshape(2, -1), tensor[idx1+idx2:].reshape(2, -1)
        A, B, C = A[0] + 1j*A[1], B[0] + 1j*B[1], C[0] + 1j*C[1]

        A, B, C = A.reshape(int(dPurification/2), dVirt, dSlow), B.reshape(dPhys, dSlow, dSlow), C.reshape(int(dPurification/2), dSlow, dVirt)

        tensor = np.tensordot(B, A, axes = (1, -1))
        tensor = np.tensordot(tensor, C, axes = (1, 1))
        tensor = np.transpose(tensor, axes = (0, 2, 4, 1, 3)).reshape(dPhys, dVirt, dVirt, dPurification)

        rhoLeft, rhoRight = np.tensordot(tensor, np.conj(tensor), axes = ([-2, -1], [-2, -1])), np.tensordot(tensor, np.conj(tensor), axes = ([-3, -1], [-3, -1]))
        normRhoLeft, normRhoRight = rhoLeft/np.trace(rhoLeft.reshape(dPhys*dVirt, -1)), rhoRight/np.trace(rhoRight.reshape(dPhys*dVirt, -1))
        normRhoLeft, normRhoRight = normRhoLeft - left, normRhoRight - right

        wLeft, vLeft = np.linalg.eigh(normRhoLeft.reshape(dPhys*dVirt, -1))
        wRight, vRight = np.linalg.eigh(normRhoRight.reshape(dPhys*dVirt, -1))

        # DEFINE FOR LATER RETURN THE COST FUNCTION
       
        return [0.5*np.sum(abs(wLeft)), 0.5*np.sum(abs(wRight))]

    ########################################################OPTIMIZE UNITARY###################################################################################

    def entanglementEntropy(self, bond, alpha = 1):

        aux = self.lamb[bond]
        aux = aux/np.sqrt(np.sum(aux**2))

        if alpha == 1:
            return -np.sum(aux**2*np.log2(aux**2))
        else:
            return np.log2(np.sum(aux**(2*alpha)))/(1-alpha)

    def applyPurificationUnitary(self, u):

         self.canonical = False
         
         for n in range(self.L):
            tensor = u[n]
            shapeMPO, shapeMPS = list(tensor.shape), list(self.A[n].shape)

            self.A[n] = np.tensordot(tensor, self.A[n], axes = (-1, 1))
            self.A[n] = np.transpose(self.A[n], axes = (3, 0, 1, 4, 2, 5)).reshape(shapeMPS[0], shapeMPO[0], shapeMPO[1]*shapeMPS[2], shapeMPO[2]*shapeMPS[3])

    ########################################################MPOS###############################################################################################

    

    def oneBodyMPO(J, g, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        M = np.cos(step*g)*np.eye(2) - 1j*np.sin(step*g)*np.array([[0, 1], [1, 0]])
        M = M.reshape(2, 2, 1, 1)

        return [np.transpose(M, axes = (0, 2, 3, 1))]

    def compressedOneBodyMPO(J, g, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        M = np.cos(step*g)*np.eye(2) - 1j*np.sin(step*g)*np.array([[0, 1], [1, 0]])
        M = M.reshape(2, 2, 1, 1)
        M = np.transpose(M, axes = (0, 2, 3, 1))

        M = np.tensordot(M, M, axes = (2, 1))
        M = np.transpose(M, axes = (0, 3, 1, 4, 2, 5)).reshape(4, 1, 1, 4)

        return [M, np.ones((1, 1, 1, 1))]

    def twoBodyMPO(J, g, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        cos, sin = np.cos(J*step), np.sin(J*step)

        M0, M1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M = np.tensordot(M0, np.eye(2), axes = 0) + np.tensordot(M1, np.array([[1, 0], [0, -1]]), axes = 0)
        M = np.transpose(M, axes = (2, 0, 1, 3))

        return [M]

    def compressedTwoBodyMPO(J, g, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        cos, sin = np.cos(J*step), np.sin(J*step)

        M0, M1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M = np.tensordot(M0, np.eye(2), axes = 0) + np.tensordot(M1, np.array([[1, 0], [0, -1]]), axes = 0)
        M = np.transpose(M, axes = (2, 0, 1, 3))

        M = np.tensordot(M, M, axes = (2, 1))
        M = np.transpose(M, axes = (0, 3, 1, 4, 2, 5)).reshape(4, 2, 2, 4)

        return [M, np.eye(2).reshape(1, 2, 2, 1)]

    def nextNearestNeighbourIsingMPO(J1, J2, g, h, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        sigmaX, sigmaZ = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])

        # 1st: construct the one body mpo

        M1 = expm(-1j*step*(g*sigmaX + h*sigmaZ))
        M1 = M1.reshape(2, 2, 1, 1)
        M1 = np.transpose(M1, axes = (0, 2, 3, 1))

        # 2nd: construct the two body mpo

        cos, sin = np.cos(J1*step), np.sin(J1*step)

        M2_0, M2_1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M2 = np.tensordot(M2_0, np.eye(2), axes = 0) + np.tensordot(M2_1, np.array([[1, 0], [0, -1]]), axes = 0)
        M2 = np.transpose(M2, axes = (2, 0, 1, 3))

        # 3rd: construct the three body mpo

        cos, sin = np.cos(J2*step), np.sin(J2*step)

        M3_0, M3_1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M3 = np.tensordot(M3_0, np.eye(2), axes = 0) + np.tensordot(M3_1, np.array([[1, 0], [0, -1]]), axes = 0)
        M3 = np.transpose(M3, axes = (2, 0, 1, 3))

        M3 = np.tensordot(M3, np.eye(2), axes = 0)
        M3 = np.transpose(M3, axes = (0, 4, 1, 2, 5, 3))

        shape = M3.shape
        M3 = M3.reshape(shape[0], shape[1]*shape[2], shape[3]*shape[4], shape[5])

        return [M1], [M2], [M3]

    def blockNextNearestNeighbourIsingMPO(J1, J2, g, h, step):

        """

        Parameters
        ----------
        J, g: float
            Matrix to compute the SVD.
        step: float
            Whether we want in return the leftmost matrix to be square.

        Returns
        ----------
        M: numpy.ndarray
            Matrix constructing the MPO
        """

        sigmaX, sigmaZ = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])

        # 1st: construct the one body mpo

        M1 = expm(-1j*step*(g*sigmaX + h*sigmaZ))
        M1 = M1.reshape(2, 2, 1, 1)
        M1 = np.transpose(M1, axes = (0, 2, 3, 1))

        # 2nd: construct the two body mpo

        cos, sin = np.cos(J1*step), np.sin(J1*step)

        M2_0, M2_1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M2 = np.tensordot(M2_0, np.eye(2), axes = 0) + np.tensordot(M2_1, np.array([[1, 0], [0, -1]]), axes = 0)
        M2 = np.transpose(M2, axes = (2, 0, 1, 3))

        # 3rd: construct the three body mpo

        cos, sin = np.cos(J2*step), np.sin(J2*step)

        M3_0, M3_1 = np.array([[cos, 0], [0, -1j*sin]]), np.array([[0, np.sqrt(-1j*sin*cos)], [np.sqrt(-1j*sin*cos), 0]])

        M3 = np.tensordot(M3_0, np.eye(2), axes = 0) + np.tensordot(M3_1, np.array([[1, 0], [0, -1]]), axes = 0)
        M3 = np.transpose(M3, axes = (2, 0, 1, 3))

        M3 = np.tensordot(M3, np.eye(2), axes = 0)
        M3 = np.transpose(M3, axes = (0, 4, 1, 2, 5, 3))

        shape = M3.shape
        M3 = M3.reshape(shape[0], shape[1]*shape[2], shape[3]*shape[4], shape[5])

        # 4th, block a couple of sites


        M1, M2, M3 = np.tensordot(M1, M1, axes = (2, 1)), np.tensordot(M2, M2, axes = (2, 1)), np.tensordot(M3, M3, axes = (2, 1))
        M1, M2, M3 = np.transpose(M1, axes = (0, 3, 1, 4, 2, 5)), np.transpose(M2, axes = (0, 3, 1, 4, 2, 5)), np.transpose(M3, axes = (0, 3, 1, 4, 2, 5))
        shape1, shape2, shape3 = M1.shape, M2.shape, M3.shape

        M1, M2, M3 = M1.reshape(shape1[0]*shape1[1], shape1[2], shape1[3], shape1[4]*shape1[5]), M2.reshape(shape2[0]*shape2[1], shape2[2], shape2[3], shape2[4]*shape2[5]), \
                        M3.reshape(shape3[0]*shape3[1], shape3[2], shape3[3], shape3[4]*shape3[5])

        return [M1, np.eye(1).reshape(1, 1, 1, 1)], [M2, np.eye(2).reshape(1, 2, 2, 1)], [M3, np.eye(4).reshape(1, 4, 4, 1)]

    ########################################################################

    def exactDispersionRelation(J, g, k):
        return abs(J) * np.sqrt(np.sin(k) ** 2 + (g - np.cos(k)) ** 2)


    def gl(g, l, t):
        def func(phi):
            e = uMPS.exactDispersionRelation(1, g, phi)
            return np.exp(-1j * phi * l) * (np.cos(phi) - g - 1j * np.sin(phi)) * (
                        g - np.cos(phi) - 1j * np.sin(phi) * np.cos(2 * e * t)) / e ** 2

        def realFunc(phi):
            return np.real(func(phi))

        def imagFunc(phi):
            return np.imag(func(phi))

        realIntegral = quad(realFunc, 0, 2 * np.pi)
        imagIntegral = quad(imagFunc, 0, 2 * np.pi)

        return realIntegral[0] / (2 * np.pi) + 1j * imagIntegral[0] / (2 * np.pi)


    def fl(g, l, t):
        def func(phi):
            e = uMPS.exactDispersionRelation(1, g, phi)
            return np.exp(-1j * phi * l) * np.sin(phi) * np.sin(2 * e * t) / e

        def realFunc(phi):
            return np.real(func(phi))

        def imagFunc(phi):
            return np.imag(func(phi))

        realIntegral = quad(realFunc, 0, 2 * np.pi)
        imagIntegral = quad(imagFunc, 0, 2 * np.pi)

        return realIntegral[0] / (-1j * 2 * np.pi) + 1j * imagIntegral[0] / (-1j * 2 * np.pi)


    def exactEntanglementEntropy(g, L, t):
        def P(g, l, t):
            return np.array([[-fl(g, l, t), gl(g, l, t)], [-gl(g, -l, t), fl(g, l, t)]])

        correlationMatrix = np.zeros((2 * L, 2 * L), dtype=np.complex128)

        for row in range(L):
            for column in range(L):
                l = row - column
                correlationMatrix[2 * row:2 * (row + 1), 2 * column:2 * (column + 1)] = P(g, l, t)

        schValues = np.real(1j * np.linalg.eig(correlationMatrix)[0])
        schValues = schValues[schValues > 0]
        schValues[schValues > 1] = 1

        def H(x):
            if (x > 0) and (x < 1):
                return (- (1 + x) * np.log2(1 / 2 + x / 2) - (1 - x) * np.log2(1 / 2 - x / 2)) / 2
            else:
                return 0

        schValues = [H(item) for item in schValues]
        return sum(schValues)

    def entanglementSpectrum(g, L, t):
        def P(g, l, t):
            return np.array([[-fl(g, l, t), gl(g, l, t)], [-gl(g, -l, t), fl(g, l, t)]])

        correlationMatrix = np.zeros((2 * L, 2 * L), dtype=np.complex128)

        for row in range(L):
            for column in range(L):
                l = row - column
                correlationMatrix[2 * row:2 * (row + 1), 2 * column:2 * (column + 1)] = P(g, l, t)

        schValues = np.real(1j * np.linalg.eig(correlationMatrix)[0])
        schValues = schValues[schValues > 0]
        schValues[schValues > 1] = 1

        def spectrum(x):
            return np.log((1+x)/(1-x))/2

        schValues = [spectrum(item) for item in schValues]
        schValues.sort()
        return schValues


    def exactTransverseMagnetization(t, J, g):

        return (1/np.pi)*quad(lambda k:
            (np.cos(2*uMPS.exactDispersionRelation(J, g, k)*t)*np.sin(k)**2 + (np.cos(k) - g)**2)/uMPS.exactDispersionRelation(J, g, k)**2, 0, np.pi)[0]

                   


