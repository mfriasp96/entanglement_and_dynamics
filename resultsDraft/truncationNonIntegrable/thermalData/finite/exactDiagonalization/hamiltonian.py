
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, lil_matrix, dok_matrix
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.optimize import fsolve
import sys
import matplotlib.pyplot as plt

class hamiltonian:


    def __init__(self, N, J1, J2, g, h):

        self.N = N
        self.J1, self.J2, self.g, self.h = J1, J2, g, h
        self.H = lil_matrix((2**N, 2**N), dtype = float)

    def intToArray(self, state):

        state = '0'*self.N + str(bin(state))[2:]
        state = state[-self.N:]

        array = np.zeros((self.N), dtype = int)

        for i in range(self.N):

                if state[i] == '0':
                    array[i] = 0
                else:
                    array[i] = 1

        return array
 
    def arrayToInt(self, array):

        state = ''

        for i in range(self.N):

                if array[i] == 0:
                    state += '0'
                else:
                    state += '1'

        state = int(state, 2)

        return state   

    def applyPauli(array, which, i):

        returnArray = array.copy()

        if which == 'X':
            if array[i] == 0:
                returnArray[i] = 1
            else:
                returnArray[i] = 0

            prefactor = 1

        elif which == 'Y':

            if array[i] == 0:
                returnArray[i] = 1
                prefactor = 1j
            else:
                returnArray[i] = 0
                prefactor = -1j

        else:
            if array[i] == 0:
                prefactor = 1
            else:
                prefactor = -1

        return returnArray, prefactor

                                 
    def constructIsingHamiltonian(self):

        # H = \sum_{<ij>} J Z_i Z_j + \sum_i g X_i

        for state in range(2**self.N):

            if state%2**12 == 0:
                print('hamiltonian construction', state)

            array = self.intToArray(state)
       
            # ONE BODY TERMS

            for i in range(self.N):

                actedArray, prefactor = hamiltonian.applyPauli(array, 'X', i)
                actedState, prefactor = self.arrayToInt(actedArray), self.g*prefactor

                self.H[actedState, state] += prefactor

                actedArray, prefactor = hamiltonian.applyPauli(array, 'Z', i)
                actedState, prefactor = self.arrayToInt(actedArray), self.h*prefactor

                self.H[actedState, state] += prefactor

            # TWO BODY TERMS

            # HORIZONTAL COUPLINGS

            for i in range(self.N):
            
                actedArray, prefactor1 = hamiltonian.applyPauli(array, 'Z', i)
                actedArray, prefactor2 = hamiltonian.applyPauli(actedArray, 'Z', (i+1)%self.N)

                actedState, prefactor = self.arrayToInt(actedArray), self.J1*prefactor1*prefactor2

                self.H[actedState, state] += prefactor
        
                actedArray, prefactor1 = hamiltonian.applyPauli(array, 'Z', i)
                actedArray, prefactor2 = hamiltonian.applyPauli(actedArray, 'Z', (i+2)%self.N)

                actedState, prefactor = self.arrayToInt(actedArray), self.J2*prefactor1*prefactor2

                self.H[actedState, state] += prefactor

        self.H = self.H.tocsr()

    def constructSigmaX(self):

        # O = X_0

        self.X = lil_matrix((2**N, 2**N), dtype = float)

        for state in range(2**self.N):

            if state%2**12 == 0:
                print('hamiltonian construction', state)

            array = self.intToArray(state)

            actedArray, prefactor = hamiltonian.applyPauli(array, 'X', 0)
            actedState, prefactor = self.arrayToInt(actedArray), prefactor

            self.X[actedState, state] += prefactor

        self.X = self.X.tocsr()


# Define the parameters of the simulation
       
N, J1, J2, g, h = int(sys.argv[-2]), 1.0, float(sys.argv[-1]), 2.0, 0.0

print('---------------------------------------------')
print('N', N)

res = [N, J2]

# Construct the Hamiltonian

ising = hamiltonian(N = N, J1 = J1, J2 = J2, g = g, h = h)
ising.constructIsingHamiltonian()
ising.constructSigmaX()

H = ising.H.todense()
X = ising.X.todense()

H, X = np.asarray(H), np.asarray(X)

# Compute first the diagonal ensemble

state = np.ones((2**N))
state /= np.sqrt(state.conj()@state)

w, v = np.linalg.eigh(H)

state = v.T.conj()@state
diagEnsemble = np.diag(state**2)

diagEnsemble = v@diagEnsemble@v.T.conj()

print('diag ensemble', np.trace(diagEnsemble), np.trace(diagEnsemble@X))

res.append(np.trace(diagEnsemble@X))

sigmaX = np.array([[0, 1],
                   [1, 0]])

# Construct the parity operator and the translation operator

t, p = np.eye(2**N).reshape([2]*(2*N)), np.eye(1)

for n in range(N):
    p = np.tensordot(p, sigmaX, axes = 0)
    p = np.transpose(p, axes = (0, 2, 1, 3))
    shape = p.shape

    p = p.reshape(shape[0]*shape[1], shape[2]*shape[3])

t, p = np.transpose(t, axes = ([n for n in range(1, N)] + [0] + [N + n for n in range(N)])).reshape(2**N, 2**N), p

# Stay in the momentum sector we are interested in 

w_t, v_t = np.linalg.eig(t)

print('unitarity momentum', np.amax(abs( v_t@v_t.T.conj() - np.eye(2**N) )))

idx_t = np.where( abs(w_t - 1) < 1e-15 )[0]
w_t, v_t = w_t[idx_t], v_t[:, idx_t]

H, p, X = v_t.T.conj()@H@v_t, v_t.T.conj()@p@v_t, v_t.T.conj()@X@v_t

# Stay in the parity sector we are interested in 

w_p, v_p = np.linalg.eig(p)

print('unitarity parity', np.amax(abs( v_p@v_p.T.conj() - np.eye(len(v_p)) )))

idx_p = np.where( abs(w_p - 1) < 1e-15 )[0]
w_p, v_p = w_p[idx_p], v_p[:, idx_p]

H, X = v_p.T.conj()@H@v_p, v_p.T.conj()@X@v_p

w, v = np.linalg.eigh(H)

def f(beta):

    return np.sum(w*np.exp(-beta*w))/np.sum(np.exp(-beta*w)) - 2*N

beta = fsolve(f, 0)

rho = v@np.diag(np.exp(-beta*w))@v.T.conj()
rho /= np.trace(rho)

print('thermal state', np.trace(rho), np.trace(rho@X))

res.append(np.trace(rho@X))
np.save('./Results/res_full_N_' + str(N) + 'J2_' + str(J2) + '.npy', np.array(res))




