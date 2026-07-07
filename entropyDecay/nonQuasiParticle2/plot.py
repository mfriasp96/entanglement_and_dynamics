
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(linewidth = 200)

res = {}

for h in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    
    res_ph, res_ent = np.load('./res_ph_J1_1.0_J2_0.0_g_1.5_h_' + str(h) + '.npy'), np.load('./res_entropy_J1_1.0_J2_0.0_g_1.5_h_' + str(h) + '.npy')

    print('h', h)
    print(res_ent[-1][-1, 0])

    lst = []
    
    for n in range(len(res_ent)):

        aux = res_ent[n]
        aux = aux[ aux[:, 3] > 0.4 ]

        if len(aux) > 0:

            idx = np.argmin(aux[:, 2])
            lst.append(aux[idx])

    if len(lst) > 0:

        lst = np.array(lst)
        res[h] = lst

    print(lst)

fig, ax1 = plt.subplots()
ax2 = ax1.twinx()

color = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
k = 0

for key in res.keys():

    ax1.plot(res[key][:, 0], res[key][:, 2], 'o' + color[k])
    ax2.plot(res[key][:, 0], res[key][:, 3], '+' + color[k])

    k += 1

plt.legend()
ax1.set_yscale('log')
plt.show()

res = {}

for J2 in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    
    res_ph, res_ent = np.load('./res_ph_J1_1.0_J2_' + str(J2) + '_g_1.5_h_0.0.npy'), np.load('./res_entropy_J1_1.0_J2_' + str(J2) + '_g_1.5_h_0.0.npy')

    print('J2', J2)
    print(res_ent[-1][-1, 0])

    lst = []
    
    for n in range(len(res_ent)):

        aux = res_ent[n]
        aux = aux[ aux[:, 3] > 0.4 ]

        if len(aux) > 0:

            idx = np.argmin(aux[:, 2])
            lst.append(aux[idx])

    lst = np.array(lst)
    
    res[J2] = lst

    print(lst)

fig, ax1 = plt.subplots()
ax2 = ax1.twinx()

color = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
k = 0

for key in res.keys():

    ax1.plot(res[key][:, 0], res[key][:, 2], 'o' + color[k])
    ax2.plot(res[key][:, 0], res[key][:, 3], '+' + color[k])

    k += 1

plt.legend()
ax1.set_yscale('log')
plt.show()
    


