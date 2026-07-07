
import numpy as np
from scipy.linalg import expm

np.set_printoptions(precision=4)

N, J, alpha = 11, 1, 0.5

def createH(N, J, alpha): 

    H = np.zeros((2**N, 2**N), dtype = complex)
    sigmaX, sigmaY = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])

    for i in range(N):
        for j in range(N):  

            if i == j:
                pass
            else:

                dist = abs(i-j) - 1

                X = 1
                for n in range(N):
                    if n != i and n!= j:
                        X = np.tensordot(X, np.eye(2), axes = 0)
                    else:
                        X = np.tensordot(X, sigmaX, axes = 0)

                X = np.transpose(X, axes = [2*k for k in range(N)] + [2*k+1 for k in range(N)]).reshape(2**N, 2**N)
                H += J*np.exp(-alpha*dist)*X/2

                Y = 1
                for n in range(N):
                    if n != i and n!= j:
                        Y = np.tensordot(Y, np.eye(2), axes = 0)
                    else:
                        Y = np.tensordot(Y, sigmaY, axes = 0)

                Y = np.transpose(Y, axes = [2*k for k in range(N)] + [2*k+1 for k in range(N)]).reshape(2**N, 2**N)
                H += J*np.exp(-alpha*dist)*Y/2

    return H


# EXACT DIAGONALIZATION TO FIND THE GROUND STATE

H = createH(N, J, alpha)
print('check hermiticity', np.amax(abs( H - H.T.conj() )))
print('check real', np.amax(abs( H - H.T )))

w, v = np.linalg.eigh(H)
print(w[0])
'''

# TIME EVOLUTION

H = createH(N, J, alpha)
print('check hermiticity', np.amax(abs( H - H.T.conj() )))
print('check real', np.amax(abs( H - H.T )))

sigmaX, sigmaZ = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])

state = np.ones((2**N), dtype = complex)/np.sqrt(2**N)

deltaT, nSteps = 0.01, 100

U = expm(-1j*deltaT*H)

res = []

for step in range(nSteps):

    rho = state.reshape(2, -1)@state.reshape(2, -1).T.conj()
    res.append([step*deltaT, np.trace(rho), np.trace(rho@sigmaX), np.trace(rho@sigmaZ), state.flatten().conj()@state.flatten()])

    state = U@state

res = np.array(res)
np.save('ed.npy', res)    

'''

                
