import os,subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert
from matplotlib.colors import LinearSegmentedColormap
import re

import getIQ

def update_parameter(file_path, param_name, new_value):
    """
    读取文件并修改指定参数的值，保留原样注释和格式
    :param file_path: 文件路径
    :param param_name: 参数名（如 'turb_mode'）
    :param new_value: 新值（可以是数字、列表等，会自动转换为字符串形式写入）
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 正则表达式解释：
    # 匹配以参数名开头，后面跟等号，然后是原值，最后是可选的行尾注释
    # 例如：turb_mode = 0  # 注释
    pattern = rf'^(\s*{param_name}\s*=\s*)(.*?)((\s*#.*)?)$'
    
    # 替换内容
    new_content, count = re.subn(pattern, rf'\1{new_value}\3', content, flags=re.MULTILINE)

    if count > 0:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"成功将参数 [{param_name}] 修改为: {new_value}")
    else:
        print(f"未找到参数 [{param_name}]，请检查参数名是否正确。")


def read_parameters(file_path):
    """
    读取文件中的所有参数并解析为 Python 字典
    """
    params = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            stripped = line.strip()
            # 跳过空行和纯注释行
            if not stripped or stripped.startswith('#'):
                continue
            
            if '=' in stripped:
                # 分离键和值（去掉行尾注释）
                key, val = stripped.split('=', 1)
                key = key.strip()
                val_clean = val.split('#')[0].strip()
                
                # 使用 eval 将字符串安全的转回 Python 数据类型（如列表、数字）
                try:
                    params[key] = eval(val_clean)
                except Exception:
                    params[key] = val_clean
                    
    return params


def read_data():
    IQ_I_raw = np.loadtxt('IQ_Isig.dat')
    IQ_Q_raw = np.loadtxt('IQ_Qsig.dat')
    if IQ_I_raw.ndim == 1:
        IQ_I_raw = IQ_I_raw.reshape(1, -1)
        IQ_Q_raw = IQ_Q_raw.reshape(1, -1)

    nant, timel = IQ_I_raw.shape
    time = np.loadtxt('time.dat')

    return nant,time,IQ_I_raw,IQ_Q_raw

def getIQ_A_phase_splice(timemin):
    Basic_par = np.loadtxt("Basic_Par.dat")
    nant = int(Basic_par[3])
    slices_tot=int(Basic_par[1])
    time = np.loadtxt("time_slice.dat")
    time_s0 = np.loadtxt("time.dat")
    lent = len(time_s0)
    idxt = np.where(time_s0>timemin*0)[0]

    IQI = np.zeros((nant,slices_tot))
    IQQ = np.zeros((nant,slices_tot))
    AIQ = np.zeros((nant,slices_tot))
    Phase_matrixs = np.zeros((nant,slices_tot))
    A_complexs = np.zeros((nant,slices_tot))
    time_1s = time_s0[idxt]

    for i in range(slices_tot):
        IQ_Ifile = 'IQ_Isig_{}.dat'.format(str(i))
        IQ_Qfile = 'IQ_Qsig_{}.dat'.format(str(i))
        IQ_I_raw = np.loadtxt(IQ_Ifile)
        IQ_Q_raw = np.loadtxt(IQ_Qfile)
       
        if IQ_I_raw.ndim == 1:
            IQ_I_raw = IQ_I_raw.reshape(1, -1)
            IQ_Q_raw = IQ_Q_raw.reshape(1, -1)

        
        IQ_I_raw = IQ_I_raw[:,idxt]
        IQ_Q_raw = IQ_Q_raw[:,idxt]
        
        #time_1s = [i*dtfd for i in range(int(lent/2))]
        IQ_I, IQ_Q = getIQ.dealIQ(time_1s/1e9, IQ_I_raw, IQ_Q_raw)



        # print(np.shape(IQ_I_raw),np.shape(IQI))

        A_complex = IQ_I + 1j * IQ_Q
        Phase_matrix = np.angle(A_complex)
        Amplitude_matrix = np.abs(A_complex)
        AIQ[:,i] = Amplitude_matrix[:,-1]

        Phase_matrixs[:,i] = Phase_matrix[:,-1]



    Phase_matrixs = np.array(Phase_matrixs)
    Phase_matrixs = np.unwrap(Phase_matrixs)
    return nant,AIQ,Phase_matrixs


def get_sigma(nant,Amplitude_matrix,Phase_matrix):

    sigmas=np.zeros((nant,3))


    for i in range(nant): 
        Amplitude_matrix_haf = Amplitude_matrix[i,:]
        Phase_matrix_haf = Phase_matrix[i,:]
        sigma_A = (np.std(Amplitude_matrix_haf, ddof=1))/np.mean(Amplitude_matrix_haf)
        sigma_phase = (np.std(Phase_matrix_haf, ddof=1))
        sigma_E = (sigma_A**2+sigma_phase**2)**0.5
        sigmas[i,0] = sigma_A
        sigmas[i,1] = sigma_phase
        sigmas[i,2] = sigma_E
        #print('ch = {}, sigma_A = {}, sigma_phase={}, sigma_E = {}'.format(i,sigma_A,sigma_phase,sigma_E))
    return sigmas






m = [12,24,48,96,128,256,512]
#m = [12,24,48,96,128,150,180,210,256,300,400,512]

inputfe = 'ffw2d_input.dat'
timemin = 12




for mi in m:
    update_parameter(inputfe, 'turb_m_mode', [mi])
    result = subprocess.run(["mpirun","-np","2","ffw2d"], capture_output=True, text=True)

    nant,Amplitude_matrix,Phase_matrix = getIQ_A_phase_splice(timemin)

    sigmas = get_sigma(nant,Amplitude_matrix,Phase_matrix)

    np.savetxt('res-m={}.dat'.format(mi),sigmas)

    print('finish-m='+str(mi))

    #print("输出结果:", result.stdout)


sigma_E = np.zeros((nant,len(m)))

j=0
for mi in m:
    loaded = np.loadtxt('res-m={}.dat'.format(mi))
    sigma_E[:,j] = loaded[:,2]
    j=j+1

plt.figure()
plt.plot(m,sigma_E.T)
plt.show()
