import numpy as np
import mne
from pathlib import Path

# create_wav
percent_var_pause = 0.1
_SILENCE = 1
max_int16 = np.iinfo(np.int16).max
min_int16 = np.iinfo(np.int16).min
fs_wav = 44100
fs = 10000

# command_line_ffr
base_path = Path(r'C:\Users\msasha\Desktop\AStim\data')

sequences = {
    '6low': [max_int16, min_int16, min_int16, max_int16, min_int16, max_int16],  # 100
    '7low': [max_int16, min_int16, max_int16, min_int16, min_int16, max_int16],  # 110
    '6high': [max_int16, min_int16, min_int16, max_int16, max_int16, min_int16],  # 101
    '7high': [max_int16, min_int16, max_int16, min_int16, max_int16, min_int16]  # 111
}
LABEL_6_FIF = r'In\6'
LABEL_7_FIF = r'In\7'

LABEL_6_BDF = '6_low'
LABEL_7_BDF = '7_low'

#LABEL_6_BDF = 'In\\6'
#LABEL_7_BDF =  'In\\7'
# setup

dummy  = 0
if dummy:
    mse = 0
    hexagone = 0
    substraction = 0
    raw = 0
mse = 1

substraction = 0
hexagone = 0
if hexagone:
    raw = 1
else:
    raw = 0

# 1. Таблица соответствия: имя электрода -> номер канала в BDF
NAME_TO_NUM = {
    'Cz': '8',
    # Кольцо I (9–14)
    'I1': '9', 'I2': '10', 'I3': '11', 'I4': '12', 'I5': '13', 'I6': '14',
    # Кольцо K (15–26)
    'K1': '15', 'K2': '16', 'K3': '17', 'K4': '18', 'K5': '19', 'K6': '20',
    'K7': '21', 'K8': '22', 'K9': '23', 'K10': '24', 'K11': '25', 'K12': '26',
    # Кольцо L (27–44)
    'L1': '27', 'L2': '28', 'L3': '29', 'L4': '30', 'L5': '31', 'L6': '32',
    'L7': '33', 'L8': '34', 'L9': '35', 'L10': '36', 'L11': '37', 'L12': '38',
    'L13': '39', 'L14': '40', 'L15': '41', 'L16': '42', 'L17': '43', 'L18': '44',
    # Кольцо E (45–68)
    'E1': '45', 'E2': '46', 'E3': '47', 'E4': '48', 'E5': '49', 'E6': '50',
    'E7': '51', 'E8': '52', 'E9': '53', 'E10': '54', 'E11': '55', 'E12': '56',
    'E13': '57', 'E14': '58', 'E15': '59', 'E16': '60', 'E17': '61', 'E18': '62',
    'E19': '63', 'E20': '64', 'E21': '65', 'E22': '66', 'E23': '67', 'E24': '68',
    'AEG': '71',
}

# Обратный маппинг: номер канала ('17') -> имя электрода ('K3')
NUM_TO_NAME = {num: name for name, num in NAME_TO_NUM.items()}

# 2. Узлы колец и их 6 окружающих электродов
RING_STENCILS = {
    'Cz':  ['I1', 'I2', 'I3', 'I4', 'I5', 'I6'],
    # Кольцо I
    'I1':  ['I2', 'I6', 'Cz', 'K1', 'K2', 'K12'],
    'I2':  ['I1', 'I3', 'Cz', 'K2', 'K3', 'K4'],
    'I3':  ['I2', 'I4', 'Cz', 'K4', 'K5', 'K6'],
    'I4':  ['I3', 'I5', 'Cz', 'K6', 'K7', 'K8'],
    'I5':  ['I4', 'I6', 'Cz', 'K8', 'K9', 'K10'],
    'I6':  ['I1', 'I5', 'Cz', 'K10', 'K11', 'K12'],
    # Кольцо K
    'K1':  ['I1', 'K2', 'K12', 'L1', 'L2', 'L18'],
    'K2':  ['I1', 'I2', 'K1', 'K3', 'L2', 'L3'],
    'K3':  ['I2', 'K2', 'K4', 'L3', 'L4', 'L5'],
    'K4':  ['I2', 'I3', 'K3', 'K5', 'L5', 'L6'],
    'K5':  ['I3', 'K4', 'K6', 'L6', 'L7', 'L8'],
    'K6':  ['I3', 'I4', 'K5', 'K7', 'L8', 'L9'],
    'K7':  ['I4', 'K6', 'K8', 'L9', 'L10', 'L11'],
    'K8':  ['I4', 'I5', 'K7', 'K9', 'L11', 'L12'],
    'K9':  ['I5', 'K8', 'K10', 'L12', 'L13', 'L14'],
    'K10': ['I5', 'I6', 'K9', 'K11', 'L14', 'L15'],
    'K11': ['I6', 'K10', 'K12', 'L15', 'L17', 'L16'],
    'K12': ['I1', 'I6', 'K1', 'L18', 'L17', 'K11'],
    # Кольцо L
    'L1':  ['K1', 'L2', 'L18', 'E1', 'E2', 'E24'],
    'L2':  ['K1', 'K2', 'L1', 'L3', 'E2', 'E3'],
    'L3':  ['K2', 'K3', 'L2', 'L4', 'E3', 'E4'],
    'L4':  ['K3', 'L3', 'L5', 'E4', 'E5', 'E6'],
    'L5':  ['K3', 'K4', 'L4', 'L6', 'E6', 'E7'],
    'L6':  ['K4', 'K5', 'L5', 'L7', 'E7', 'E8'],
    'L7':  ['K5', 'L6', 'L8', 'E8', 'E9', 'E10'],
    'L8':  ['K5', 'K6', 'L7', 'L9', 'E10', 'E11'],
    'L9':  ['K6', 'K7', 'L8', 'L10', 'E11', 'E12'],
    'L10': ['K7', 'L9', 'L11', 'E12', 'E13', 'E14'],
    'L11': ['K7', 'K8', 'L10', 'L12', 'E14', 'E15'],
    'L12': ['K8', 'K9', 'L11', 'L13', 'E15', 'E16'],
    'L13': ['K9', 'L12', 'L14', 'E16', 'E17', 'E18'],
    'L14': ['K9', 'K10', 'L13', 'L15', 'E18', 'E19'],
    'L15': ['K10', 'K11', 'L14', 'L16', 'E19', 'E20'],
    'L16': ['K11', 'L15', 'L17', 'E20', 'E21', 'E22'],
    'L17': ['K11', 'K12', 'L18', 'L16', 'E22', 'E23'],
    'L18': ['K1', 'K12', 'L1', 'L17', 'E24', 'E23'],
}

# AEG channnel
EXTRA_CHS = ['71']

# 3. Полный словарь маппинга для всех 37 узлов лапласиана (и номера, и имена)
LAPLACIAN_MAPPING = {}
for node_name, neighbors in RING_STENCILS.items():
    center_num = NAME_TO_NUM[node_name]
    neighbor_nums = [NAME_TO_NUM[nb] for nb in neighbors]
    LAPLACIAN_MAPPING[node_name] = {
        'node_name': node_name,
        # Вариант с номерами каналов BDF (только 6 окружающих электродов):
        'laplacian_nums': neighbor_nums,
        'ref_nums': [center_num],
        'aeg_nums': list(EXTRA_CHS),
        # Вариант с именами электродов (только 6 окружающих электродов):
        'laplacian_names': list(neighbors),
        'ref_names': [node_name],
        'aeg_names': [NUM_TO_NAME.get(ch, ch) for ch in EXTRA_CHS],
    }

target_node = 'K3'
use_names = False  # True -> имена ('I2', 'I4'...), False -> номера BDF ('10', '12'...)

if hexagone:
    node_cfg = LAPLACIAN_MAPPING[target_node]
    if use_names:
        laplacian_chs = node_cfg['laplacian_names']
        ref_chs = node_cfg['ref_names']
        aeg_ch = node_cfg['aeg_names']
    else:
        laplacian_chs = node_cfg['laplacian_nums']
        ref_chs = node_cfg['ref_nums']
        aeg_ch = node_cfg['aeg_nums']
    ch_name = ref_chs
else:
    laplacian_chs = []
    aeg_ch = ['71']
    ref_chs = [' ']
    ch_name = ['Fp1-Fp2']
    if dummy:
        ch_name = ['Cz']
        ref_chs = ['A1A2']

info = mne.create_info(
    ch_names=ch_name,
    sfreq=fs,
    ch_types='eeg'
)
info1ch = mne.create_info(
    ch_names=ch_name,
    sfreq=fs,
    ch_types='eeg'
)
info_wav = mne.create_info(
    ch_names=['Cz'],
    sfreq=fs_wav,
    ch_types='eeg'
)
# cleaning, psd, plotting and monitoring params
amp_threshold = 35e-06

multiplier = 1e-6
trim_epo_share = 0.1
sound_delay = 0.00076
freq_res = 10
n_fft = 1024
n_per_seg = 1024
n_overlap = 512
step = 500
start = 100
n_peaks = 10
min_freq_gap = 50
dt_target = 0.035

# waveform correlation
#settings for from Skow, Kraus, 2010
filter_stim = 1
min_lag_ms = 7
max_lag_ms = 10
step_ms = 1
start_transition_stim = 0.0195
end_transition_stim = 0.0442