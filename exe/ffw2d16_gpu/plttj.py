import numpy as np
import matplotlib.pyplot as plt



def read_data():
    IQ_I_raw = np.loadtxt('IQ_Isig.dat')
    IQ_Q_raw = np.loadtxt('IQ_Qsig.dat')
    if IQ_I_raw.ndim == 1:
        IQ_I_raw = IQ_I_raw.reshape(1, -1)
        IQ_Q_raw = IQ_Q_raw.reshape(1, -1)

    nant, timel = IQ_I_raw.shape
    time = np.loadtxt('time.dat')

    return nant,time,IQ_I_raw,IQ_Q_raw

m = [12,24,48,96,128,150,180,210,256,300,400,512]
m = [12,24,48,96,128,256,512]


m = np.array(m)
r=0.24
k = m/r/100

nant = 4;
# nant,time,IQ_I_raw,IQ_Q_raw = read_data()
sigma_E = np.zeros((nant,len(m)))
sigma_E_nor = np.zeros((nant,len(m)))



if sigma_E.ndim == 1:
    sigma_E = sigma_E.reshape(1, -1)
    sigma_E_nor = sigma_E_nor.reshape(1, -1)
    

lgs=[i+1 for i in range(nant)]

j=0
for mi in m:
    loaded = np.loadtxt('res-m={}.dat'.format(mi))
    if loaded.ndim == 1:
        loaded = loaded.reshape(1, -1)
    sigma_E[:,j] = loaded[:,2]
    
    j=j+1


for i in range(nant):
    dai = sigma_E[i,:]
    sigma_E_nor[i,:] = dai/np.max(dai)

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'legend.fontsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
})


# 绘图
plt.figure(figsize=(8, 6))

# 关键修改：在 plot 中添加 label 参数，传入对应的标签列表
plt.plot(k, sigma_E_nor.T, 'o-', linewidth=2, markersize=8,
         markeredgecolor='black', label=lgs)

# 坐标轴标签
plt.xlabel(r'(k$_\theta$)', fontsize=18)
plt.ylabel(r'($\sigma_E / <A> \rangle$)', fontsize=18)

# 网格
plt.grid(True, which='major', linestyle='--', linewidth=0.8, alpha=0.7)
plt.grid(True, which='minor', linestyle=':', linewidth=0.5, alpha=0.4)
plt.minorticks_on()

# 图例：你已经写了这个，现在因为 plot 里有了 label，这里就能正常显示了
plt.legend(loc='best', frameon=True, shadow=True, fancybox=True)

plt.tight_layout()
plt.show()