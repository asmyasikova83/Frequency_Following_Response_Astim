import mne
from pathlib import Path
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

ch_name = ['10', '11', '12', '13',  '16', '17', '18', '4',  '7', '70', '71']

out = fr'C:\Users\msasha\Desktop\AStim\FFR_diamond\raw_fif_{ch_name}_Da_20+_raw.fif'
out_edf = fr'C:\Users\msasha\Desktop\AStim\FFR_diamond\raw_fif_{ch_name}_Da_20+_raw.edf'
raw = mne.io.read_raw_edf(out_edf, preload=True, verbose=True)
#raw_last.filter(l_freq=800, h_freq=1500)

# Расчёт и отрисовка спектральной плотности мощности (PSD)
#psd = raw_last.compute_psd(fmin=0.5, fmax=1500.0, n_fft=4096)
#fig = psd.plot(spatial_colors=False)
#plt.show()

# Grand Average
events, event_id = mne.events_from_annotations(raw)
target_event_id = {
    'In\\6': 3,
    'In\\7': 4,
}

print("Найденные события:", target_event_id)
print("Всего триггеров в raw:", len(events))

# 2. Нарезка raw на эпохи
tmin, tmax = -0.1, 0.3  # окно эпохи в секундах (-100…+300 мс)
raw_aeg = raw.copy().pick([-1])

epochs = mne.Epochs(
    raw_aeg,
    events=events,
    event_id = target_event_id,
    tmin=tmin,
    tmax=tmax,
    baseline=None,
    preload=True,
)


n_fft = 1024
n_per_seg = 1024
n_overlap = 512
fmin = 80
fmax = 1500
# 1. Вычисляем спектр (не вызывая .plot() сразу)
spectrum = epochs.compute_psd(
    method='welch',
    fmin=fmin,
    fmax=fmax,
    n_fft=n_fft,
    n_per_seg=n_per_seg,
    n_overlap=n_overlap,
    verbose=False
)

# 2. Строим график MNE
fig = spectrum.plot(spatial_colors=False, show=False)
ax = fig.axes

# 3. Извлекаем частоты и усредняем PSD по эпохам и каналам -> форма (n_freqs,)
psds, freqs = spectrum.get_data(return_freqs=True)
print('----psds, shape', psds.shape)

psd_mean = psds.mean(axis=(0, 1))

print('----psds.mean(axis=(0, 1), shape', psd_mean, psd_mean.shape)


psd_mean = psds.mean(axis=(0))

print('----psds.mean(axis=(0) , shape', psd_mean, psd_mean.shape)

psd_mean = psds.mean(axis=(0, 1))

print('----psds.mean(axis=(1), shape', psd_mean, psd_mean.shape)

# Переводим PSD (В²/Гц) в спектральную амплитуду (мкВ/√Гц)
spec_amp = np.sqrt(np.maximum(psd_mean, 0.0)) * 1e6

print('----spec_amp', spec_amp)
# 4. Поиск пиков (настройте prominence и distance под ваш сигнал)
peaks, _ = find_peaks(
    spec_amp,
    prominence=0.05 * np.max(spec_amp),  # минимальная выраженность пика (5% от максимума)
    distance=10                          # минимальное расстояние между соседними пиками в отсчётах спектра
)

# 5. Строим график спектральной амплитуды и наносим подписи частот на пики
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(freqs, spec_amp, color='k', lw=1.0)
ax.plot(freqs[peaks], spec_amp[peaks], 'ro', markersize=4, zorder=5)

for idx in peaks:
    freq_val = freqs[idx]
    amp_val = spec_amp[idx]
    ax.annotate(
        f'{freq_val:.1f} Гц',
        xy=(freq_val, amp_val),
        xytext=(0, 6),                   # смещение текста на 6 пунктов вверх от пика
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=9,
        fontweight='bold',
        color='crimson',
        arrowprops=dict(arrowstyle='-', color='crimson', lw=0.6)
    )

ax.set_title('Stimulus spectra', fontsize=12)
ax.set_xlabel('Частота, Гц', fontsize=12)
ax.set_ylabel('Спектральная амплитуда, мкВ/√Гц', fontsize=12)
ax.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

# 3. Усреднение эпох по условию (получаем объект Evoked для одного файла)
#evoked = epochs.average()  # или epochs.average(), если условие одно

# 4. Расчёт Grand Average (если у вас несколько файлов / испытуемых)
# Допустим, evoked_list = [evoked_subj1, evoked_subj2, ...]
#evoked_list = [evoked]  # подставьте сюда список всех ваших evoked
#grand_avg = mne.grand_average(evoked_list)

# 5. Визуализация Grand Average
# Вариант А: все каналы на одном графике («бабочка»)
#fig1 = grand_avg.plot(ylim=dict(eeg=[-1000, 1000]))

