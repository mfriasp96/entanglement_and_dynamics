
import numpy as np

A0, A1, lamb0, lamb1 = np.load('./A0.npy'), np.load('./A1.npy'), np.load('./lamb0.npy'), np.load('./lamb1.npy')
print(A0.shape, A1.shape, lamb0.shape, lamb1.shape)

lamb0 /= np.sqrt(np.sum(lamb0**2))
lamb1 /= np.sqrt(np.sum(lamb1**2))

xc = A0.shape[2]

vec = np.diag(lamb0**2)
vec = np.tensordot(vec, vec, axes = 0)

print(vec.shape)

print('check two sites')

rho = np.tensordot(np.diag(lamb0), A0, axes = (-1, 2))
rho = np.tensordot(rho, rho.conj(), axes = ([0, 2, 3], [0, 2, 3]))

print('rho squared, rho', np.trace(rho@rho), np.trace(rho))
print('sum lambdas', np.sum(lamb0**2))
print('two renyi entropy', -np.log2(np.trace(rho@rho)))

for n in range(100):

    print(n)

    # Now, run the iterations. First acting with the 0 tensor, then the 1 tensor

    vec = np.tensordot(A0, vec, axes = ([2, 0]))
    vec = np.tensordot(vec, A0.conj(), axes = ([1, 3], [1, 2]))
    vec = np.tensordot(vec, A0, axes = ([4, 2], [0, 2]))
    vec = np.tensordot(vec, A0.conj(), axes = ([4, 0, 2], [1, 0, 2]))

    vec = np.tensordot(A1, vec, axes = ([2, 0]))
    vec = np.tensordot(vec, A1.conj(), axes = ([1, 3], [1, 2]))
    vec = np.tensordot(vec, A1, axes = ([4, 2], [0, 2]))
    vec = np.tensordot(vec, A1.conj(), axes = ([4, 0, 2], [1, 0, 2]))

    aux = np.trace(vec, axis1 = 0, axis2 = 1)
    print(2*np.log(xc), -np.log2(np.trace(aux)))

    print('----------------------------------------------------------------------------')

   
