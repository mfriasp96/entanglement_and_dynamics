
import os
import numpy as np
import matplotlib.pyplot as plt
import imageio

scan = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9]
print('h')

for h in scan:

    res_dim_4 = np.load('./res_larger_dim_entropy_J1_1.0_J2_0.0_g_1.5_h_' + str(h) + '.npy')
    res_dim_2 = np.load('./../nonQuasiParticle2/res_entropy_J1_1.0_J2_0.0_g_1.5_h_' + str(h) + '.npy')

    print('h', h)
    filenames = []

    for t in np.arange(0, 10, 0.1) + 0.01:

        idx_2, idx_4 = np.where(res_dim_2[:, 0, 0] == t)[0], np.where(res_dim_4[:, 0, 0] == t)[0]
    
        if len(idx_2) > 0 and len(idx_4) > 0:
        
            idx_2, idx_4 = idx_2.item(), idx_4.item()

            plt.title('T = ' + str(res_dim_4[idx_4, 0, 0]))

            plt.scatter(x = res_dim_4[idx_4, :, 4], y = res_dim_4[idx_4, :, 5], s = 70, alpha = 0.03)
            plt.scatter(x = res_dim_2[idx_2, :, 2], y = res_dim_2[idx_2, :, 3], s = 70, alpha = 0.03)
            plt.xlabel('entropy')
            plt.ylabel('negativity')

            plt.axhline(y = 1, color = 'k', ls = '--')

            plt.ylim(0, 2)
            plt.xlim(1e-3, 5e-1)
            plt.xscale('log')

            filename = f'{t}.png'
            filenames.append(filename)

            plt.savefig(filename)
            plt.close()

    with imageio.get_writer('mygif_h' + str(h) + '.gif', mode='I') as writer:
        for filename in filenames:
            image = imageio.imread(filename)
            writer.append_data(image)

    for filename in set(filenames):
        os.remove(filename)
        

print('J2')

for J2 in scan:

    res_dim_4 = np.load('./res_larger_dim_entropy_J1_1.0_J2_' + str(J2) + '_g_1.5_h_0.0.npy')
    res_dim_2 = np.load('./../nonQuasiParticle2/res_entropy_J1_1.0_J2_' + str(J2) + '_g_1.5_h_0.0.npy')

    print('J2', J2)
    filenames = []

    for t in np.arange(0, 10, 0.1) + 0.01:

        idx_2, idx_4 = np.where(res_dim_2[:, 0, 0] == t)[0], np.where(res_dim_4[:, 0, 0] == t)[0]
    
        if len(idx_2) > 0 and len(idx_4) > 0:
        
            idx_2, idx_4 = idx_2.item(), idx_4.item()

            plt.title('T = ' + str(res_dim_4[idx_4, 0, 0]))

            plt.scatter(x = res_dim_4[idx_4, :, 4], y = res_dim_4[idx_4, :, 5], s = 70, alpha = 0.03)
            plt.scatter(x = res_dim_2[idx_2, :, 2], y = res_dim_2[idx_2, :, 3], s = 70, alpha = 0.03)
            plt.xlabel('entropy')
            plt.ylabel('negativity')

            plt.axhline(y = 1, color = 'k', ls = '--')

            plt.ylim(0, 2)
            plt.xlim(1e-3, 5e-1)
            plt.xscale('log')

            filename = f'{t}.png'
            filenames.append(filename)

            plt.savefig(filename)
            plt.close()

    with imageio.get_writer('mygif_J2' + str(J2) + '.gif', mode='I') as writer:
        for filename in filenames:
            image = imageio.imread(filename)
            writer.append_data(image)

    for filename in set(filenames):
        os.remove(filename)



        
