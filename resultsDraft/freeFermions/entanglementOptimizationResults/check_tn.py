
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib as mpl
import subprocess
from scipy.integrate import quad
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition

np.set_printoptions(edgeitems = 100)

res_ff = {}

for g in [0.5, 1.0, 1.5, 2.0]:

    print('g', g)

    res_g = []

    for n in range(400):

        aux = []

        try:
            for attempt in range(10):
                aux.append(np.load('./res_g_' + str(g) + '_attempt_' + str(attempt) + '.npy')[n])
                
            aux = np.array(aux)
            aux = aux[ aux[:, 3] > 0.5 ]

            idx = np.argmin(aux[:, 1])

            aux[:, 0] *= min(1, g)

            res_g.append(aux[idx])

        except (IndexError, ValueError) as e:
            pass

    res_g = np.array(res_g)
    print(res_g.shape)

    res_g = res_g[ res_g[:, 0] >= 4]
    res_g = res_g[ res_g[:, 0] <= 9.5]

    if g < 0.9:
        res_g = res_g[::2]

    res_ff[g] = res_g


# Now, the TN results

scan = [2.0, 1.5, 1.0, 0.5]
res_tn = {}

for g in scan:
    
    aux = np.load('./../../entropyDecayIntegrable/res_entropy_J1_1.0_J2_0.0_g_' + str(g) + '_h_0.0.npy')
    print(g, aux.shape)

    store = []

    for n in range(len(aux)):

        try:

            aux_t = aux[n]
            aux_t = aux_t[ aux_t[:, 5] > 0.2 ]

            idx = np.argmin(aux_t[:, 4])

            store.append([min(1, g)*aux_t[idx, 0], aux_t[idx, 4], aux_t[idx, 5]])

        except ValueError:

            pass
        
    store = np.array(store)
    store = store[::max(1, int(1/g))]
    print(g, store.shape)
    res_tn[g] = store

for g in scan:

    aux_g, aux_tn = res_ff[g], res_tn[g]

    print('g = ', g)

    fig, ax = plt.subplots(1, 1, figsize = (8, 6))
    
    ax.plot(aux_g[:, 0], aux_g[:, 1], 'o') 
    ax.plot(aux_tn[:, 0], aux_tn[:, 1], 'o')

    ax.set_yscale('log')

    insax = fig.add_axes([0,0,1,1])
    insax.set_axes_locator(InsetPosition(ax, [.62, .62, .35, .35]))

    insax.plot(aux_g[:, 0], aux_g[:, 3], 'o') 
    insax.plot(aux_tn[:, 0], aux_tn[:, 2], 'o')
        
    plt.show()



