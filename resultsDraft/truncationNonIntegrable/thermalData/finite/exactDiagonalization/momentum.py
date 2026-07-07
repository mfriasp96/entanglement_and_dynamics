
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, lil_matrix, dok_matrix, vstack, save_npz
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.optimize import fsolve
import sys
from itertools import combinations
from functools import reduce
import matplotlib.pyplot as plt

np.set_printoptions(precision = 2, linewidth = 200)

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

        # For symmetry reasons, we work in the x basis

        returnArray = array.copy()

        if which == 'Z':

            if array[i] == 0:
                returnArray[i] = 1
            else:
                returnArray[i] = 0

            prefactor = 1

        else: # which == 'X':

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

    def momentum_sector(self, k):

        c_basis = [] 

        for n in range(self.N+1):

            lst = list(combinations(range(self.N), n))
            lst = [ list(item) for item in lst ]

            t = np.zeros((len(lst), len(lst)), dtype = complex)   
            c_basis_n = lil_matrix((len(lst), 2**self.N), dtype = complex)
            
            for idx in lst:

                # Compute the basis transformation from the full hilbert space to the space of fixed magnetization

                array = np.zeros((self.N), dtype = int)
                array[idx] = 1

                c_basis_n[lst.index(idx), self.arrayToInt(array)] = 1

                # Construct the translation operator in the space of fixed magnetization

                idx_t = [(item + 1)%self.N for item in idx]
                idx_t.sort()
    
                idx, idx_t = lst.index(idx), lst.index(idx_t)

                t[idx_t, idx] = 1

            # Diagonalize the translation operator

            w, v = np.linalg.eig(t)

            idx = np.where( abs( np.exp(1j*2*np.pi*k/N) - w) < 1e-15)[0]
            w, v = w[idx], v[:, idx]

            v[ abs(v) < 1e-15 ] = 0
            v = lil_matrix(v)

            c_basis_n = v.T.conj()@c_basis_n
            c_basis.append(c_basis_n)
    
        c_basis = [item.todense() for item in c_basis]

        aux = c_basis[0]

        for n in range(len(c_basis)-1):

            aux = np.vstack((aux, c_basis[n+1]))

        c_basis = aux
        return c_basis

    def parity_momentum_sector(self, k, p):

        # Construct a function that generates for a given parity and momentum, the transformation from the spatial basis of the Hamiltonian
        # to the given momentum and parity sector

        c_basis = []

        # Iterate over all possible occupations, constrainted to having a fixed parity

        if p == 1:
            gen = np.arange(0, self.N+1, 2)
        else:
            gen = np.arange(1, self.N+1, 2)

        for i in gen:

            # Compute a list of all the combinations of states with a given s_z
            
            lst = list(combinations(range(self.N), i))
            lst = [ list(item) for item in lst ]

            # Obtain the representatives

            while len(lst) > 0:

                item = lst[0]
                vec, norm = [], 0

                for n in range(N):
        
                    aux = [ (pos+n)%self.N for pos in item ]
                    aux.sort()

                    if aux in lst: 
                        norm += 1
                        vec.append(aux)
                        lst.remove(aux)

                if item in lst: lst.remove(item)

                # For a given orbit, if the state is normalizable, add it to our matrix that changes the basis

                if abs(np.exp(2*np.pi*1j*k*norm/self.N) - 1) < 1e-15:

                    c_basis_n = lil_matrix((1, 2**self.N), dtype = complex)

                    count = 0

                    for item in vec:
    
                        array = np.zeros((self.N), dtype = int)
                        array[item] = 1

                        idx = self.arrayToInt(array)
                        c_basis_n[0, idx] = np.exp(2*np.pi*1j*count*norm/N)/np.sqrt(norm)
                        
                    c_basis.append(c_basis_n)

                else:
                    pass

        aux = c_basis[0]

        for n in range(len(c_basis)-1):

            print('memory size step n', n, aux.data.nbytes/10**9)
            aux = vstack([aux, c_basis[n+1]])

        c_basis = aux

        return c_basis   
       
# Define the parameters of the simulation

N, J1, J2, g, h = int(sys.argv[-2]), 1.0, float(sys.argv[-1]), 2.0, 0.0

print('---------------------------------------------')
print('N', N)

res = [N, J2]

# Construct the Hamiltonian and the operator of interest

ising = hamiltonian(N = N, J1 = J1, J2 = J2, g = g, h = h)
ising.constructIsingHamiltonian()
ising.constructSigmaX()

c_basis = ising.parity_momentum_sector(k = 0, p = 1)
c_basis = csr_matrix(c_basis)

H_k = c_basis@ising.H@c_basis.T.conj()

# Diagonalize the Hamiltonian

w_k, v_k = np.linalg.eigh(H_k.todense())
w_k, v_k = w_k, np.asarray(v_k)


# Compute the diagonal ensemble

state = np.zeros((2**N), dtype = float)
state[0] = 1

state_k = c_basis@state

diagEnsemble_k = v_k.T.conj()@state_k
diagEnsemble_k = np.diag(diagEnsemble_k**2)

diagEnsemble_k = v_k@diagEnsemble_k@v_k.T.conj()

print(c_basis.T.shape, ising.X.shape, c_basis.shape)

X_k = c_basis@ising.X@c_basis.T.conj()

print(np.trace(diagEnsemble_k), np.trace(diagEnsemble_k@X_k))

res.append(np.trace(diagEnsemble_k@X_k))

# Compute the thermal state

def f(beta):
    return np.sum(w_k*np.exp(-beta*w_k))/np.sum(np.exp(-beta*w_k)) - 2*N

beta = fsolve(f, 0)

rho = v_k@np.diag(np.exp(-beta*w_k))@v_k.T.conj()
rho /= np.trace(rho)

print(np.trace(rho), np.trace(rho@X_k))

res.append(np.trace(rho@X_k))

np.save('./Results/res_sector_N_' + str(N) + 'J2_' + str(J2) + '.npy', np.array(res))


