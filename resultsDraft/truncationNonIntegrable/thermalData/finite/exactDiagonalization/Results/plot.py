
import numpy as np
import matplotlib.pyplot as plt

for J2 in [0.0, 0.05, 0.1, 0.15, 0.2, 0.4, 0.8, 1.6]:

    res_sector, res_full = [], []

    for N in range(6, 30):

        try:
            aux = np.load('./res_sector_N_' + str(N) + '_J2_' + str(J2) + '.npy')
            res_sector.append(aux)
        except:
            pass

        try:
            aux = np.load('./res_full_N_' + str(N) + '_J2_' + str(J2) + '.npy')
            res_full.append(aux)
        except:
            pass

    res_sector, res_full = np.array(res_sector), np.array(res_full)

    plt.title('J2 = ' + str(J2))

    plt.plot(res_sector[:, 0], res_sector[:, 2], 'oC0')
    plt.plot(res_full[:, 0], res_full[:, 2], '+k')

    plt.plot(res_sector[:, 0], res_sector[:, 3], 'oC1')
    plt.plot(res_full[:, 0], res_full[:, 3], '+k')

    plt.show()
