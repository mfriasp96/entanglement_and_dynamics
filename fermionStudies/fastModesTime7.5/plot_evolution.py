
import numpy as np
import matplotlib.pyplot as plt

res1, res2, res3 = np.load('fastModes0.npy'), np.load('fastModes1.npy'), np.load('fastModes9.npy')
idxL, idxR = 350, 450
res1, res2, res3 = res1[idxL:idxR], res2[idxL:idxR], res3[idxL:idxR]
res1, res2, res3 = res1[:, idxL:idxR], res2[:, idxL:idxR], res3[:, idxL:idxR]

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(10, 6))

axes[0].imshow(abs(res1))
axes[1].imshow(abs(res2))
axes[2].imshow(abs(res3))

plt.show()

res1, res2, res3 = np.load('fastModes0.npy'), np.load('fastModes1.npy'), np.load('fastModes9.npy')
N = 800
res1, res2, res3 = res1[:N, :N], res2[:N, :N], res3[:N, :N]
res1, res2, res3 = res1*np.conj(res1), res2*np.conj(res2), res3*np.conj(res3)

res1, res2, res3 = [np.trace(res1, offset = n) for n in range(-N, N)], [np.trace(res2, offset = n) for n in range(-N, N)], [np.trace(res3, offset = n) for n in range(-N, N)]
res1, res2, res3 = np.array(res1), np.array(res2), np.array(res3)
print('a dagger a', res1.sum(), res2.sum(), res3.sum())

plt.plot(res1[N-100:N+100], 'o')
plt.plot(res2[N-100:N+100], 'o')
plt.plot(res3[N-100:N+100], 'o')
plt.show()

res1, res2, res3 = np.load('fastModes0.npy'), np.load('fastModes1.npy'), np.load('fastModes9.npy')
N = 800
res1, res2, res3 = res1[:N, N:], res2[:N, N:], res3[:N, N:]
res1, res2, res3 = res1*np.conj(res1), res2*np.conj(res2), res3*np.conj(res3)

res1, res2, res3 = [np.trace(res1, offset = n) for n in range(-N, N)], [np.trace(res2, offset = n) for n in range(-N, N)], [np.trace(res3, offset = n) for n in range(-N, N)]
res1, res2, res3 = np.array(res1), np.array(res2), np.array(res3)
print('a a', res1.sum(), res2.sum(), res3.sum())

plt.plot(res1[N-100:N+100], 'o')
plt.plot(res2[N-100:N+100], 'o')
plt.plot(res3[N-100:N+100], 'o')
plt.show()
