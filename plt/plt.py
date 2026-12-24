import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert
from matplotlib.colors import LinearSegmentedColormap

import sys


def get_fft2(time, nant, A_complex, freq_span):
    dt = time[1] - time[0]
    fs = 1 / dt
    lag = 10
    
    
    print(len(time))
    N_fft = 819200
    
    freqs = np.fft.fftshift(np.fft.fftfreq(N_fft, d=dt))
    freq = freqs
    
    idx = np.where((freq < freq_span[1]) & (freq > freq_span[0]))[0]
    freq_filtered = freqs[idx]
    psd = np.zeros((nant, len(idx)))
    
    for ch in range(nant):
  
        signal_complex = A_complex[ch, :]
        #signal_complex = np.tile(signal_complex, (lag))
        signal_complex = signal_complex - np.mean(signal_complex)
        window = np.blackman(len(signal_complex))
        signal_complex = signal_complex * window
        fft_vals = np.fft.fftshift(np.fft.fft(signal_complex, n=N_fft))
        amplitude = np.abs(fft_vals) / len(time)
        psd0 = 20 * np.log10(amplitude + 1e-6)
        
        psd[ch, :] = psd0[idx]
        
    return freq_filtered, psd

def get_fft(time,nant,A_complex,freq_span):
    dt = time[1] - time[0]
    fs = 1 / dt
    N = len(time)
    N_fft = 819200
    freqs = np.fft.fftshift(np.fft.fftfreq(N_fft, d=dt))
    freq = freqs / 1e6
    idx = np.where((np.abs(freq) < freq_span[1]) & (freq > freq_span[0]))[0]
    freq = freqs[idx]
    psd = np.zeros((nant,len(freq)))
    for ch in range(nant):
        # Extract the full complex signal: A(t) = I(t) + i*Q(t)
        signal_complex = A_complex[ch, :]
        # signal_complex = Phase_matrix[ch, :]
        # Remove DC offset to eliminate the central 0 Hz spike
        signal_complex = signal_complex - np.mean(signal_complex)
        #window = np.hanning(len(signal_complex))
        window = np.blackman(len(signal_complex))
        signal_complex = signal_complex * window
        # Execute Fast Fourier Transform and center the spectrum
        # fft_vals = np.fft.fftshift(np.fft.fft(signal_complex))
        fft_vals = np.fft.fftshift(np.fft.fft(signal_complex, n=N_fft))
        # Calculate Power Spectral Density (PSD) in dB
        # psd = 20 * np.log10(np.abs(fft_vals) / N_fft + 1e-12)
        psd0 = 20 * np.log10(np.abs(fft_vals) / len(time) + 1e-12)
        # psd = np.log10(np.abs(fft_vals))
        psd[ch,:] = psd0[idx]
    return freq,psd



# Configure matplotlib to ensure proper font rendering for labels
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. Load Data and Preprocessing
# ==========================================
R = np.loadtxt('R.dat')
Z = np.loadtxt('Z.dat')
Edis = np.loadtxt('Edis.dat')
Ey_rece = np.loadtxt('receive_E.dat')

rho2d = np.loadtxt('rho_2d.dat')
time = np.loadtxt('time.dat')


IQIname = 'IQ_Isig.dat'
IQQname = 'IQ_Qsig.dat'
if len(sys.argv) > 1 and int(sys.argv[-1]) != -1:
    IQIname = 'IQ_Isig_{}.dat'.format(sys.argv[-1])
    IQQname = 'IQ_Qsig_{}.dat'.format(sys.argv[-1])
    ne_2d = np.loadtxt('ne_2d.dat')
    ne_base_2d = np.loadtxt('ne_2d_0.dat')
elif len(sys.argv) > 1 and int(sys.argv[-1]) == -1:
  IQIname = 'IQ_Isig_vacuum.dat'
  IQQname = 'IQ_Qsig_vacuum.dat'
  ne_2d = Edis*0
  ne_base_2d = Edis*0
else:
  ne_2d = np.loadtxt('ne_2d.dat')
  ne_base_2d = np.loadtxt('ne_2d_0.dat')

IQ_I_raw = np.loadtxt(IQIname)
IQ_Q_raw = np.loadtxt(IQQname)
Metal = np.loadtxt('antenna_geo.dat')



# Handle dimensions if IQ data is loaded as a 1D array
if IQ_I_raw.ndim == 1:
    IQ_I_raw = IQ_I_raw.reshape(1, -1)
    IQ_Q_raw = IQ_Q_raw.reshape(1, -1)

nant, timel = IQ_I_raw.shape

# Filter data to include only time > 0
idx = np.where(time  > 0)[0]



if (nant<2 and nant>0):
    Ey_rece0 = np.zeros((nant,len(Ey_rece)))
    Ey_rece0[0,:] = Ey_rece
    Ey_rece = Ey_rece0
time = time[idx]
Ey_rece = Ey_rece[:,idx]
IQ_I_raw = IQ_I_raw[:, idx]
IQ_Q_raw = IQ_Q_raw[:, idx]
nx, ny = ne_2d.shape
dne = np.zeros((nx,ny))
# Calculate relative density fluctuation (dne)
dne = np.divide(ne_2d - ne_base_2d, ne_base_2d, out=np.zeros_like(ne_2d), where=(ne_base_2d > 0.0))

# ==========================================
# 2. IQ Filter Function Definition
# ==========================================
def dealIQ(t, I_raw_matrix, Q_raw_matrix):
    dt = t[1] - t[0]         # Automatic calculation of time step (s)
    fs = 1 / dt             # Sampling frequency (Hz)
    cutoff_freq = 3.0e9      # Cutoff frequency set to 3 GHz
    # Normalized cutoff frequency (Wn is relative to Nyquist frequency fs/2)
    Wn = cutoff_freq / (fs / 2)
    # Design a 4th-order lowpass Butterworth filter
    b, a = butter(4, Wn, btype='low')
    I_filtered = np.zeros_like(I_raw_matrix)
    Q_filtered = np.zeros_like(Q_raw_matrix)
    # Apply zero-phase forward-backward filtering across all channels
    for ch in range(I_raw_matrix.shape[0]):
        I_filtered[ch, :] = filtfilt(b, a, I_raw_matrix[ch, :])
        Q_filtered[ch, :] = filtfilt(b, a, Q_raw_matrix[ch, :])
    return I_filtered, Q_filtered



# Execute filtering and balance calibration
IQ_I, IQ_Q = dealIQ(time/1e9, IQ_I_raw, IQ_Q_raw)

# ==========================================
# 3. Signal Demodulation: Amplitude and Phase
# ==========================================
A_complex = IQ_I + 1j * IQ_Q
Amplitude_matrix = np.abs(A_complex)
# Unwrap phase along the time axis (equivalent to MATLAB dim=2)
Phase_matrix = np.unwrap(np.angle(A_complex), axis=-1)



#plt.figure()
#plt.subplot(211)
#plt.plot(time,IQ_I.T)
#plt.subplot(212)
#plt.plot(time,IQ_Q.T)

idxt = np.where(time>12)
lenhaf = int(len(time)/2)

for i in range(nant): 
    Amplitude_matrix_haf = Amplitude_matrix[i,idxt]
    Phase_matrix_haf = Phase_matrix[i,idxt]
    sigma_A = (np.std(Amplitude_matrix_haf, ddof=1))/np.mean(Amplitude_matrix_haf)
    sigma_phase = (np.std(Phase_matrix_haf, ddof=1))
    sigma_E = (sigma_A**2+sigma_phase**2)**0.5
    print('ch = {}, sigma_A = {}, sigma_phase={}, sigma_E = {}'.format(i,sigma_A,sigma_phase,sigma_E))






V_normalized = A_complex / np.abs(A_complex)
I_norm = np.real(V_normalized)
Q_norm = np.imag(V_normalized)

extent=[R.min(), R.max(), Z.min(), Z.max()]

#E_intensity = np.abs(Edis.T)
#plt.figure()
#plt.contour(E_intensity,extent=extent)

# ==========================================
# Plot 1: 2D Electron Density and Fluctuations
# ==========================================
plt.figure(figsize=(12, 5))



plt.subplot(1, 3, 1)
im_ne = plt.imshow(ne_2d.T, extent=extent, origin='lower', aspect='auto', cmap='jet')

colors = [
    (0.3, 0.0, 0.0, 0.0),
    (0.5, 0.0, 0.0, 0.4),
    (1.0, 0.2, 0.2, 0.7),
    (1.0, 1.0, 1.0, 1.0)
]
custom_ramp = LinearSegmentedColormap.from_list('cool_microwave', colors)

E_intensity = np.abs(Edis.T)
im_E = plt.imshow(E_intensity, extent=extent, origin='lower', aspect='auto',
                 cmap=custom_ramp,vmax=1)

plt.contour(Metal.T, extent=extent, origin='lower',colors='green',linewidths=0.5, zorder=10)

plt.title('ne and E field')
plt.xlabel('R (m)')
plt.ylabel('Z (m)')
plt.colorbar(im_ne)

plt.subplot(1, 3, 2)
plt.contour(rho2d.T, extent=extent,levels=[1.0], origin='lower',colors='black',linewidths=0.5, zorder=10)
im2 = plt.imshow(dne.T, extent=[R.min(), R.max(), Z.min(), Z.max()], origin='lower', aspect='auto', cmap='bwr', vmin=np.min(dne), vmax=np.max(dne))
#im2 = plt.imshow(dne.T, extent=[R.min(), R.max(), Z.min(), Z.max()], origin='lower', aspect='auto', cmap='bwr')
im_E = plt.imshow(E_intensity, extent=extent, origin='lower', aspect='auto',
                 cmap=custom_ramp,vmax=1)
plt.contour(Metal.T, extent=extent, origin='lower',colors='green',linewidths=0.5, zorder=10)
plt.title('Density Fluctuation (dne/ne0)')
plt.xlabel('R (m)')
plt.ylabel('Z (m)')
plt.colorbar(im2)
plt.subplot(1, 3, 3)
im3 = plt.imshow(Edis.T, extent=[R.min(), R.max(), Z.min(), Z.max()], origin='lower', aspect='auto', cmap='jet',vmin=-1,vmax=1)
plt.contour(rho2d.T, extent=extent, origin='lower',colors='black',levels=[0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0],linewidths=0.5, zorder=10)
plt.contour(Metal.T, extent=extent, origin='lower',colors='black',linewidths=0.5)
plt.title('rhop and E field')
plt.colorbar(im3)
plt.tight_layout()

# ==========================================
# Plot 2: Midplane Profiles and Field Envelope
# ==========================================

mid = int(ny / 2)
# Compute the 1D Hilbert envelope of the electric field at the midplane
env = np.abs(hilbert(Edis[:, mid]))

plt.figure(figsize=(8, 6))
plt.subplot(2, 1, 1)
plt.plot(R, ne_base_2d[:, mid], 'b-', label='ne')
plt.ylabel('ne (m^-3)')
plt.grid(True)
plt.title('Midplane Radial Profiles')
plt.legend()

#np.savetxt('ne_R.txt',ne_base_2d[:, mid])

plt.subplot(2, 1, 2)
plt.plot(rho2d[:, mid], env, 'r-', label='E-field Envelope')
plt.xlabel('rho (Normalized Radius)')
plt.ylabel('E_dis Envelope (a.u.)')
plt.grid(True)
plt.legend()
plt.tight_layout()

# ==========================================
# Plot 3: Time-domain Signals and Constellation
# ==========================================
nplt = nant + 3+2
nplt = 5
n_rows = 3
n_cols = 2
fig, axes0 = plt.subplots(n_rows, n_cols, figsize=(12, 9))
axes = axes0.flatten()
#fig, axes = plt.subplots(nplt, 1, figsize=(8, 16), sharex=False)
# 1. Received raw Ey field

axes[0].plot(time, Ey_rece.T)
axes[0].set_title('Raw E Received Signal')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True)


sig = A_complex
freq_span = [0.01,1000]
[freq,psd] = get_fft(time/1e9,nant,A_complex,freq_span)
axes[1].plot(freq, psd.T, linewidth=1.5)
axes[1].set_title('IQ complex signal fft')
axes[1].grid(True)
axes[1].set_xlabel('Frequency (MHz)')
axes[1].set_ylabel('Power (dB)')
sig = np.abs(A_complex)
A_IQ = np.zeros((nant,len(time)))
for i in range(nant):
    A_IQ[i,:] = np.abs(A_complex[i, :])
[freq,psd] = get_fft(time/1e9,nant,A_IQ,freq_span)
axes[2].plot(freq, psd.T, linewidth=1.5)
axes[2].set_title('IQ amplitude fft')
axes[2].grid(True)
axes[2].set_xlabel('Frequency (MHz)')
axes[2].set_ylabel('Power (dB)')

# 2. Demodulated I and Q channels for each antenna
#for i in range(3, nant + 3):
    #axes[i].plot(time * 1e9, IQ_I[i-3, :], 'r-', linewidth=1.5, label='I (In-phase)')
    #axes[i].plot(time * 1e9, IQ_Q[i-3, :], 'g-', linewidth=1.5, label='Q (Quadrature)')
    #axes[i].set_title(f'Channel P {i}: Filtered IQ Signals')
    #axes[i].set_ylabel('Amplitude')
    #axes[i].legend()
    #axes[i].grid(True)

# 3. Continuous phase evolution profile
axes[nplt-2].plot(time, Phase_matrix.T, linewidth=1.5)
axes[nplt-2].set_title('IQ Phase')
axes[nplt-2].set_ylabel('Phase (rad)')
axes[nplt-2].grid(True)

# Link time axes for zoom/pan synchronization across time-domain plots
#for ax in axes[:-1]:
    #if ax != axes[0]:
        #ax.sharex(axes[0])

# 4. Normalized I-Q vector constellation plot
ax_iq = axes[nplt-1]
for i in range(nant):
    ax_iq.plot(time, A_IQ[i,:], markersize=2, label=f'Ch {i + 1}')
    ax_iq.set_title('IQ Amplitude')
    ax_iq.grid(True)

ax_iq.set_xlabel('Time (ns)')

plt.tight_layout()



#fig, ax = plt.subplots(1, 1,  sharex=False)

#for i in range(nant):
    #ax.plot(I_norm[i, :], Q_norm[i, :], '.', markersize=2, label=f'Ch {i+1}')
#ax.set_aspect('equal')
#ax.set_xlim([-1.1, 1.1])
#ax.set_ylim([-1.1, 1.1])
#ax.set_title('Normalized I-Q Constellation Diagram')
#ax.set_xlabel('I')
#ax.set_ylabel('Q')
#ax.grid(True)
#plt.tight_layout()

plt.show()


