# %%
import numpy as np
from matplotlib import pyplot as plt

import PyCO2SYS as pyco2


temperature = np.linspace(0, 50, num=51)
co2s = pyco2.sys(t=temperature, opt_pH_scale=4, opt_k_carbonic=3)
tk = temperature + 273.15
pk1_HD43 = -(-3404.71 / tk + 14.8435 - 0.032786 * tk)

fig, ax = plt.subplots()
ax.plot(temperature, pk1_HD43, label="HD43")
ax.plot(temperature, co2s.pk1, label="CO2SYS")
ax.legend()

# %%
co2s = pyco2.sys(t=[15, 20], ta=2250, dic=2050)
