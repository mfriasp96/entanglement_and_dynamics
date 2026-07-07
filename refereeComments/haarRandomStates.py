
import numpy as np
from factorize import factorizeBlock

state = np.random.normal(loc=0.0, scale=1.0, size = 2**21) + 1j*np.random.normal(loc=0.0, scale=1.0, size = 2**21)
state /= np.sqrt(state@state.conj())

state = state.reshape(2, 2**10, 2**10)

factorizeBlock(state, d = 2, xSlow = 2**9, xFast = 2)

