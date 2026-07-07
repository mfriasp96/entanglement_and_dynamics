
import os
import numpy as np
import matplotlib.pyplot as plt
import imageio

scan = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
print('g')

for g in scan:

    res_dim_4 = np.load('./res_entropy_J1_1.0_J2_0.0_g_' + str(g) + '_h_0.0.npy')

    print('g', g)
    filenames = []

    for t in np.arange(0, 10, 0.1) + 0.01:

        idx_4 = np.where(res_dim_4[:, 0, 0] == t)[0]
    
        if len(idx_4) > 0:
        
            idx_4 = idx_4.item()

            plt.title('T = ' + str(res_dim_4[idx_4, 0, 0]))

            plt.scatter(x = res_dim_4[idx_4, :, 4], y = res_dim_4[idx_4, :, 5], s = 70, alpha = 0.5)
            plt.xlabel('entropy')
            plt.ylabel('negativity')

            plt.axhline(y = 1, color = 'k', ls = '--')

            plt.ylim(-0.1, 1.1)
            plt.xlim(1e-3, 5e-1)
            plt.xscale('log')

            filename = f'{t}.png'
            filenames.append(filename)

            plt.savefig(filename)
            plt.close()

    with imageio.get_writer('mygif_luca_g' + str(g) + '.gif', mode='I') as writer:
        for filename in filenames:
            image = imageio.imread(filename)
            writer.append_data(image)

    for filename in set(filenames):
        os.remove(filename)
        





        
