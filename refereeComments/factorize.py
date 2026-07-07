
import numpy as np
from scipy.linalg.lapack import zgesvd

def svd(matrix):
    try:
        return np.linalg.svd(matrix, full_matrices = False)
    except np.linalg.LinAlgError:
        np.save('matrix.npy', matrix)
        return zgesvd(matrix, full_matrices = 0)[:3]
               
def factorizeBlockFixedEntropy(tensor, d, xSlow, xFast, neg):

    # Initialize a set of random tensors
    top, bottom = np.random.rand(d, xSlow, xSlow), np.array([1, neg])
    top, bottom = top, bottom/np.sqrt(bottom@bottom)
    u1, u2 = np.random.rand(xSlow*xFast, xSlow*xFast), np.random.rand(xSlow*xFast, xSlow*xFast)
    u1, u2 = svd(u1)[0].reshape(xSlow*xFast, xSlow, xFast), svd(u2)[0].reshape(xSlow*xFast, xSlow, xFast)

    norm = approxTensor(top, bottom, u1, u2).flatten()
    norm = norm@np.conj(norm)

    top = top/np.sqrt(norm)

    distOld = distance(tensor, top, bottom, u1, u2)

    for step in range(10**3):

        # Optimize over the left unitary. Compute the environment

        env = np.tensordot(top, u2, axes = (2, 1))
        env = np.tensordot(env, np.diag(bottom), axes = (3, -1))
        env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 2]))

        env = env.reshape(xSlow*xFast, xSlow*xFast)
        v, s, w = svd(env)

        u1 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
        u1 = u1.reshape(xSlow*xFast, xSlow, xFast)

        # Optimize over the right unitary. Compute the environment

        env = np.tensordot(top, u1, axes = (1, 1))
        env = np.tensordot(env, np.diag(bottom), axes = (-1, 0))
        env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 1]))

        env = env.reshape(xSlow*xFast, xSlow*xFast)
        v, s, w = svd(env)

        u2 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
        u2 = u2.reshape(xSlow*xFast, xSlow, xFast)

        # Optimize over the top tensor and lower tensor. Compute the environment

        overlap = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
        overlap = np.tensordot(overlap, np.conj(u2), axes = (1, 0))

        overlap = np.tensordot(overlap, np.diag(bottom), axes = ([2, 4], [0, 1]))        
        top = overlap/np.sum(bottom**2) 
               
        dist = distance(tensor, top, bottom, u1, u2)
        

        if step%100 == 0:
            print('iteration', step, 'distance', dist, 'bottom singular values', bottom)

        
        if (dist < 1e-10) or (2*np.log2(np.sum(bottom)) < 1e-3):
            return u1, u2, top, bottom
        
        else:
            distOld = dist

    return u1, u2, top, bottom

def factorizeBlock(tensor, d, xSlow, xFast):

    # Initialize a set of random tensors
    top, bottom = np.random.rand(d, xSlow, xSlow), np.ones(xFast)/np.sqrt(xFast)
    u1, u2 = np.random.rand(xSlow*xFast, xSlow*xFast), np.random.rand(xSlow*xFast, xSlow*xFast)
    u1, u2 = svd(u1)[0].reshape(xSlow*xFast, xSlow, xFast), svd(u2)[0].reshape(xSlow*xFast, xSlow, xFast)

    norm = approxTensor(top, bottom, u1, u2).flatten()
    norm = norm@np.conj(norm)

    top = top/np.sqrt(norm)

    distOld = distance(tensor, top, bottom, u1, u2)

    for step in range(10**3):

        # Optimize over the left unitary. Compute the environment

        env = np.tensordot(top, u2, axes = (2, 1))
        env = np.tensordot(env, np.diag(bottom), axes = (3, -1))
        env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 2]))

        env = env.reshape(xSlow*xFast, xSlow*xFast)
        v, s, w = svd(env)

        u1 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
        u1 = u1.reshape(xSlow*xFast, xSlow, xFast)

        # Optimize over the right unitary. Compute the environment

        env = np.tensordot(top, u1, axes = (1, 1))
        env = np.tensordot(env, np.diag(bottom), axes = (-1, 0))
        env = np.tensordot(env, np.conj(tensor), axes = ([0, 2], [0, 1]))

        env = env.reshape(xSlow*xFast, xSlow*xFast)
        v, s, w = svd(env)

        u2 = np.transpose(np.conj(w))@np.transpose(np.conj(v))
        u2 = u2.reshape(xSlow*xFast, xSlow, xFast)

        # Optimize over the top tensor and lower tensor. Compute the environment

        overlap = np.tensordot(tensor, np.conj(u1), axes = (1, 0))
        overlap = np.tensordot(overlap, np.conj(u2), axes = (1, 0))
        rho = np.tensordot(overlap, np.conj(overlap), axes = ([0, 1, 3], [0, 1, 3]))
        rho = rho.reshape(xFast**2, xFast**2)
        w, v = np.linalg.eigh(rho)
        
        bottom = v[:, -1].reshape(xFast, xFast)
        top = np.tensordot(overlap, bottom, axes = ([2, 4], [0, 1]))
        u, bottom, v = svd(bottom)

        u1, u2 = np.tensordot(u1, u, axes = (-1, 0)), np.tensordot(u2, v, axes = (-1, -1))

        dist = distance(tensor, top, bottom, u1, u2)
        
        if step%100 == 0:
            print('iteration', step, 'distance', dist, 'bottom singular values', bottom)

        else:
            distOld = dist

    return u1, u2, top, bottom
    
    
def approxTensor(top, bottom, u1, u2):

    appTensor = np.tensordot(top, u1, axes = (1, 1))
    appTensor = np.tensordot(appTensor, np.diag(bottom), axes = (-1, 0))
    appTensor = np.tensordot(appTensor, u2, axes = ([1, 3], [1, 2]))

    return appTensor

def distance(tensor, top, bottom, u1, u2):
    A, B = tensor.flatten(), approxTensor(top, bottom, u1, u2).flatten()

    return np.sum(abs(A - B)**2)

