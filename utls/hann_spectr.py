import os
import numpy as np
import matplotlib.pyplot as plt
import mne
from scipy.signal import welch
from mne.preprocessing import ICA, corrmap, create_ecg_epochs, create_eog_epochs
from mne.channels import make_standard_montage

fname = r'C:\Users\msasha\Desktop\кЭЭГ\Даня_Нейровизор мобайл.edf'
# --- Папка для сохранения ---
folder = r'C:\Users\msasha\Desktop\кЭЭГ'
os.makedirs(folder, exist_ok=True)

raw = mne.io.read_raw_edf(
    fname,
    preload=True,           # Загружаем данные в память сразу
    eog=None,             # Автоматическое определение EOG-каналов
    misc=None,            # Автоматическое определение вспомогательных каналов
    stim_channel='auto',  # Автоматическое определение триггерных каналов
    verbose=True          # Подробный вывод процесса
)

#raw.plot(block=True)
d = raw.get_data()
print('raw info', raw.info)


events_bdf, event_dict = mne.events_from_annotations(raw)
print(events_bdf, event_dict)
# --- 2. Извлекаем эпохи сразу для всех типов меток ---
epochs = mne.Epochs(
    raw,                 # или RawArray, если данные уже в памяти
    events_bdf,
    event_dict,
    tmin=0,  # начало эпохи: момент события
    tmax=30,
    baseline=None,
    preload=True,        # сразу грузим в память
    reject=None,         # сюда можно поставить словарь порогов артефактов, например {'eeg': 150e-6}
    verbose=True
)
epochs_ = epochs[1:3]
channels = ['FP1-A1']
data = epochs_.copy().pick(channels).get_data()  # (n_epochs, n_channels, n_times)

psds_dict = {}
freqs_dict = {}

sfreq = raw.info['sfreq']
print('sfreq', sfreq)
win_len_sec = 4.0
#win_len_sec = 0.5  #длина окна, с
nperseg = int(round(win_len_sec * sfreq))     # длина окна в отсчётах
print('nperseg', nperseg)
noverlap = nperseg // 2                         # перекрытие 50 %
print('noverlap', noverlap)
window = 'hann'                                  # окно Ханна

fmin, fmax = 1.5, 4.0   # диапазон частот для графика, Гц
# Welch по каждой эпохе и каналу
freqs, psd = welch(
    data,
    fs=sfreq,
    window=window,
    nperseg=nperseg,
    noverlap=noverlap,
    detrend='constant',  # аналог remove_dc=True в MNE
    axis=-1  # ось времени
)
psds = psd.mean(axis=(0, 1)) * 1e12

fig, ax = plt.subplots(figsize=(10, 6))

for label in event_dict:
    mask = (freqs >= fmin) & (freqs <= fmax)
    ax.plot(freqs[mask], psds[mask],
            lw=1.5, label=f"EC 25 сек  (n=1), Hann 4 s, 50%")

ax.set_xlabel('Частота, Гц', fontsize=16)
ax.set_ylabel('Мощность (мкВ²/Гц)', fontsize=16)
ax.set_title(f'{channels} cпектры Уэлча (Hann 4 с,50 %) EC , длина эпохи 30 сек', fontsize=16)
#ax.legend()
ax.tick_params(axis='both', which='major', labelsize=16)
ax.grid(alpha=0.3, which='both')
fig.tight_layout()

# ============================================================
# 5. Сохранение
# ============================================================
figname = os.path.join(folder, f'spectra_welch_hann4s_{channels}.png')
fig.savefig(figname, dpi=150)
plt.show()
print('Сохранено:', figname)



# --- Собираем спектры всех меток ---


psds_dict = {}   # {метка: спектр (n_freqs,)}
freqs_dict = {}
epochs_by_label = {}

for label, code in event_dict.items():
    epochs_by_label[label] = epochs[label]
    print(f"{label} (код {code}): {len(epochs[label])} эпох")

    data = epochs_by_label[label].get_data()   # (n_epochs, n_channels, n_times)

    # Welch по каждой эпохе и каналу
    freqs, psd = welch(
        data,
        fs=sfreq,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend='constant',     # аналог remove_dc=True в MNE
        axis=-1                 # ось времени
    )
    # psd: (n_epochs, n_channels, n_freqs), единицы В²/Гц

    freqs_dict[label] = freqs
    # усредняем по эпохам и каналам, переводим в мкВ²/Гц
    psds_dict[label] = psd.mean(axis=(0, 1)) * 1e12

    print(f"  длина окна: {nperseg} отсч. ({nperseg/sfreq:.1f} с), "
          f"перекрытие: {noverlap} отсч. ({noverlap/nperseg*100:.0f} %)")

# ============================================================
# 4. Одна фигура со всеми спектрами
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

for label in event_dict:
    mask = (freqs_dict[label] >= fmin) & (freqs_dict[label] <= fmax)
    ax.plot(freqs_dict[label][mask], psds_dict[label][mask],
            lw=1.5, label=f"{label} (n={len(epochs_by_label[label])})")

ax.set_xlabel('Частота, Гц', fontsize=16)
ax.set_ylabel('Мощность (мкВ²/Гц)', fontsize=16)
ax.set_title('Усредненн.cпектры Уэлча (Hann 4 с,50 %) по типам меток, длина эпохи 30 сек', fontsize=16)
ax.legend()
ax.tick_params(axis='both', which='major', labelsize=16)
ax.grid(alpha=0.3, which='both')
fig.tight_layout()

# ============================================================
# 5. Сохранение
# ============================================================
figname = os.path.join(folder, 'spectra_welch_hann4s.png')
fig.savefig(figname, dpi=150)
plt.show()
print('Сохранено:', figname)

##############################################################Channels
#channels = ['O1-A1', 'O2-A2', 'P3-A1', 'P4-A2']
#channels = ['FP1-A1', 'FP2-A2', 'F3-A1', 'F4-A2']
channels = ['FP1-A1']
#channels = ['P4-A2']

freqs_dict = {}
psd_dict = {}   # {метка: массив (n_freqs,) — среднее по каналам}

epochs_by_label = {}
for label, code in event_dict.items():
    epochs_by_label[label] = epochs[label]
    print(f"{label} (код {code}): {len(epochs[label])} эпох")

    data = epochs_by_label[label].copy().pick(channels).get_data()

    # Welch по каждой эпохе и каналу
    freqs, psd = welch(
        data,
        fs=sfreq,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend='constant',     # аналог remove_dc=True в MNE
        axis=-1                 # ось времени
    )
    # psd: (n_epochs, n_channels, n_freqs), единицы В²/Гц

    freqs_dict[label] = freqs
    # усредняем по эпохам и каналам, переводим в мкВ²/Гц
    psds_dict[label] = psd.mean(axis=(0, 1)) * 1e12

    print(f"  длина окна: {nperseg} отсч. ({nperseg/sfreq:.1f} с), "
          f"перекрытие: {noverlap} отсч. ({noverlap/nperseg*100:.0f} %)")

# ============================================================
# 4. Одна фигура со всеми спектрами
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

for label in event_dict:
    mask = (freqs_dict[label] >= fmin) & (freqs_dict[label] <= fmax)
    ax.plot(freqs_dict[label][mask], psds_dict[label][mask],
            lw=1.5, label=f"{label} (n={len(epochs_by_label[label])})")

ax.set_xlabel('Частота, Гц', fontsize=16)
ax.set_ylabel('Мощность (мкВ²/Гц)', fontsize=16)
ax.set_title(f'{channels} cпектры Уэлча (Hann 4 с,50 %) по типам меток, длина эпохи 30 сек', fontsize=16)
ax.legend()
ax.tick_params(axis='both', which='major', labelsize=16)
ax.grid(alpha=0.3, which='both')
fig.tight_layout()

# ============================================================
# 5. Сохранение
# ============================================================
figname = os.path.join(folder, f'spectra_welch_hann4s_{channels}.png')
fig.savefig(figname, dpi=150)
plt.show()
print('Сохранено:', figname)