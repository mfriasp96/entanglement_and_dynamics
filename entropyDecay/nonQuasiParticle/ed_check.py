
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, lil_matrix, dok_matrix, identity
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.optimize import root_scalar
from scipy.special import gammaln
import matplotlib.pyplot as plt

class filter:

    """Sequentially generated states.

    Parameters
    ----------

    Attributes
    ----------

    """

    def __init__(self):

        pass

    # ENUMMERATE THE BASIS

    def intToArray(self, state):

        state = '0'*(self.Ni*self.Nj) + str(bin(state))[2:]
        state = state[-self.Ni*self.Nj:]

        array = np.zeros((self.Ni, self.Nj), dtype = int)

        for i in range(self.Ni):
            for j in range(self.Nj):

                if state[i*self.Nj + j] == '0':
                    array[i, j] = 0
                else:
                    array[i, j] = 1

        return array
 
    def arrayToInt(self, array):

        state = ''

        for i in range(self.Ni):
            for j in range(self.Nj):
                if array[i, j] == 0:
                    state += '0'
                else:
                    state += '1'

        state = int(state, 2)

        return state   

    # ACT WITH PAULI MATRICES

    def applyPauli(array, which, i, j):

        returnArray = array.copy()

        if which == 'X':
            if array[i, j] == 0:
                returnArray[i, j] = 1
            else:
                returnArray[i, j] = 0

            prefactor = 1

        elif which == 'Y':

            if array[i, j] == 0:
                returnArray[i, j] = 1
                prefactor = 1j
            else:
                returnArray[i, j] = 0
                prefactor = -1j

        elif which == 'Z':
            if array[i, j] == 0:
                prefactor = -1
            else:
                prefactor = 1

        elif which == 'N':
            if array[i, j] == 0:
                prefactor = 0
            else:
                prefactor = 1

        elif which == 'P':
            if array[i, j] == 0:
                prefactor = 1
            else:
                prefactor = 0

        return returnArray, prefactor

    ###############################################################################################################################################

    # HAMILTONIANS
                                
    def constructIsingHamiltonian(self, Ni, Nj, J1, J2, g, h):

        # H = \sum_{<ij>} J Z_i Z_j + \sum_i g X_i + \sum_i g Z_i

        self.Ni, self.Nj, self.J1, self.J2, self.g, self.h = Ni, Nj, J1, J2, g, h
        self.H = lil_matrix((2**(self.Ni*self.Nj), 2**(self.Ni*self.Nj)), dtype = complex)

        for state in range(2**(self.Ni*self.Nj)):

            if state%(2**10) == 0:
                print(state)

            array = self.intToArray(state)
       
            # ONE BODY TERMS

            for i in range(self.Ni):
                for j in range(self.Nj):

                    actedArray, prefactor = filter.applyPauli(array, 'X', i, j)
                    actedState, prefactor = self.arrayToInt(actedArray), self.g*prefactor

                    self.H[actedState, state] += prefactor

            for i in range(self.Ni):
                for j in range(self.Nj):

                    actedArray, prefactor = filter.applyPauli(array, 'Z', i, j)
                    actedState, prefactor = self.arrayToInt(actedArray), self.h*prefactor

                    self.H[actedState, state] += prefactor

            # TWO BODY TERMS

            # HORIZONTAL COUPLINGS

            for i in range(self.Ni):
                for j in range(self.Nj-1):  
            
                    actedArray, prefactor1 = filter.applyPauli(array, 'Z', i, j)
                    actedArray, prefactor2 = filter.applyPauli(actedArray, 'Z', i, j+1)

                    actedState, prefactor = self.arrayToInt(actedArray), self.J1*prefactor1*prefactor2

                    self.H[actedState, state] += prefactor

            for i in range(self.Ni):
                for j in range(self.Nj-2):  
            
                    actedArray, prefactor1 = filter.applyPauli(array, 'Z', i, j)
                    actedArray, prefactor2 = filter.applyPauli(actedArray, 'Z', i, j+2)

                    actedState, prefactor = self.arrayToInt(actedArray), self.J2*prefactor1*prefactor2

                    self.H[actedState, state] += prefactor

            # VERTICAL COUPLINGS

            for i in range(self.Ni-1):
                for j in range(self.Nj):  
            
                    actedArray, prefactor1 = filter.applyPauli(array, 'Z', i, j)
                    actedArray, prefactor2 = filter.applyPauli(actedArray, 'Z', i+1, j)

                    actedState, prefactor = self.arrayToInt(actedArray), self.J1*prefactor1*prefactor2

                    self.H[actedState, state] += prefactor

            for i in range(self.Ni-2):
                for j in range(self.Nj):  
            
                    actedArray, prefactor1 = filter.applyPauli(array, 'Z', i, j)
                    actedArray, prefactor2 = filter.applyPauli(actedArray, 'Z', i+2, j)

                    actedState, prefactor = self.arrayToInt(actedArray), self.J2*prefactor1*prefactor2

                    self.H[actedState, state] += prefactor

        self.H = self.H.tocsr()

    def sigmaZ(self):

        op = lil_matrix((2**(self.Ni*self.Nj), 2**(self.Ni*self.Nj)), dtype = complex)

        for state in range(2**(self.Ni*self.Nj)):

            array = self.intToArray(state)
       
            # ONE BODY TERMS

            for i in [int(self.Ni/2)]:#range(self.Ni):
                for j in [int(self.Nj/2)]:#in range(self.Nj):

                    actedArray, prefactor = filter.applyPauli(array, 'Z', i, j)
                    actedState, prefactor = self.arrayToInt(actedArray), prefactor

                    op[actedState, state] += prefactor

        return op

    def sigmaX(self):

        op = lil_matrix((2**(self.Ni*self.Nj), 2**(self.Ni*self.Nj)), dtype = complex)

        for state in range(2**(self.Ni*self.Nj)):

            array = self.intToArray(state)
       
            # ONE BODY TERMS

            for i in [int(self.Ni/2)]:#range(self.Ni):
                for j in [int(self.Nj/2)]:#in range(self.Nj):

                    actedArray, prefactor = filter.applyPauli(array, 'X', i, j)
                    actedState, prefactor = self.arrayToInt(actedArray), prefactor

                    op[actedState, state] += prefactor

        return op


        
N, J1, J2, g, h = 12, 1.0, 0.0, 1.5, 0.5

ising = filter()
ising.constructIsingHamiltonian(Ni = 1, Nj = N, J1 = J1, J2 = J2, g = g, h = h)

state = np.ones((2**N), dtype = complex)
state /= np.sqrt(state.conj()@state)

sigmaZ, sigmaX = ising.sigmaZ(), ising.sigmaX()

vec = expm_multiply(-1j*ising.H, state, start = 0, stop = 10, num = 100)

res_x, res_z, res_ene = [item.conj()@sigmaX@item for item in vec], [item.conj()@sigmaZ@item for item in vec], [item.conj()@ising.H@item for item in vec]
res_x, res_z, res_ene = np.array(res_x), np.array(res_z), np.array(res_ene)/N

res = np.load('./res_ph_J1_' + str(J1) + '_J2_' + str(J2) + '_g_' + str(g) + '_h_' + str(h) + '.npy')

plt.plot(np.linspace(0, 10, 100), res_x, 'o')
plt.plot(np.linspace(0, 10, 100), res_z, 'o')
plt.plot(np.linspace(0, 10, 100), res_ene, 'o')

plt.plot(res[:, 0], res[:, 2], '+k')
plt.plot(res[:, 0], res[:, 3], '+k')
plt.plot(res[:, 0], res[:, 4], '+k')

plt.show()



    

    


