
import numpy as np
import matplotlib.pyplot as plt

res2, res3 = np.load('res_max2.npy'), np.load('res_max3.npy')

plt.plot(res2[:, 0], res2[:, 1], 'o')
plt.plot(res3[:, 0], res3[:, 1], 'o')
plt.show()

plt.plot(res2[:, 0], res2[:, 2], 'o')
plt.plot(res3[:, 0], res3[:, 2], 'o')
plt.show()

plt.plot(res2[:, 0], res2[:, 4], 'o')
plt.plot(res3[:, 0], res3[:, 5], 'o')
plt.show()


