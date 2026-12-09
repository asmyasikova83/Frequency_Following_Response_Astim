import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import mne

# 1. Mapping table: electrode name -> BDF channel number
NAME_TO_NUM = {
    'Cz': '8',
    # Ring I (9–14)
    'I1': '9', 'I2': '10', 'I3': '11', 'I4': '12', 'I5': '13', 'I6': '14',
    # Ring K (15–26)
    'K1': '15', 'K2': '16', 'K3': '17', 'K4': '18', 'K5': '19', 'K6': '20',
    'K7': '21', 'K8': '22', 'K9': '23', 'K10': '24', 'K11': '25', 'K12': '26',
    # Ring L (27–44)
    'L1': '27', 'L2': '28', 'L3': '29', 'L4': '30', 'L5': '31', 'L6': '32',
    'L7': '33', 'L8': '34', 'L9': '35', 'L10': '36', 'L11': '37', 'L12': '38',
    'L13': '39', 'L14': '40', 'L15': '41', 'L16': '42', 'L17': '43', 'L18': '44',
    # Ring E (45–68)
    'E1': '45', 'E2': '46', 'E3': '47', 'E4': '48', 'E5': '49', 'E6': '50',
    'E7': '51', 'E8': '52', 'E9': '53', 'E10': '54', 'E11': '55', 'E12': '56',
    'E13': '57', 'E14': '58', 'E15': '59', 'E16': '60', 'E17': '61', 'E18': '62',
    'E19': '63', 'E20': '64', 'E21': '65', 'E22': '66', 'E23': '67', 'E24': '68',
}

# 2. Ring nodes and their 6 surrounding electrodes
RING_STENCILS = {
    'Cz':  ['I1', 'I2', 'I3', 'I4', 'I5', 'I6'],
    # Ring I
    'I1':  ['I2', 'I6', 'Cz', 'K1', 'K2', 'K12'],
    'I2':  ['I1', 'I3', 'Cz', 'K2', 'K3', 'K4'],
    'I3':  ['I2', 'I4', 'Cz', 'K4', 'K5', 'K6'],
    'I4':  ['I3', 'I5', 'Cz', 'K6', 'K7', 'K8'],
    'I5':  ['I4', 'I6', 'Cz', 'K8', 'K9', 'K10'],
    'I6':  ['I1', 'I5', 'Cz', 'K10', 'K11', 'K12'],
    # Ring K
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
    # Ring L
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

# AEG channel
EXTRA_CHS = ['71']


def extract_hexagone_fifs(base_dir: Path | None = None) -> Path:
    """
    Prompts the user to select a folder containing a source .bdf file (starting from Desktop),
    creates a 'laplacians' subfolder inside it, and saves individual hexagon .fif files there.
    """
    if base_dir is None:
        desktop = Path.home() / 'Desktop'
        base_dir = desktop if desktop.exists() else Path.home()

    root = tk.Tk()
    root.withdraw()
    selected_dir = filedialog.askdirectory(
        initialdir=str(base_dir),
        title="Выберите папку с исходным .bdf файлом",
    )
    root.destroy()

    if not selected_dir:
        print("Выбор папки отменён.")
        sys.exit(0)

    data_dir = Path(selected_dir)

    # Search for .bdf files in the selected directory
    bdf_files = list(dict.fromkeys(sorted(data_dir.glob('*.bdf')) + sorted(data_dir.glob('*.BDF'))))
    if len(bdf_files) == 0:
        raise FileNotFoundError(f"В папке {data_dir} не найден ни один .bdf файл.")
    elif len(bdf_files) == 1:
        fname = bdf_files[0]
    else:
        root = tk.Tk()
        root.withdraw()
        chosen_bdf = filedialog.askopenfilename(
            initialdir=str(data_dir),
            title="Найдено несколько .bdf — выберите исходный файл",
            filetypes=[("BioSemi BDF", "*.bdf *.BDF")],
        )
        root.destroy()
        if not chosen_bdf:
            sys.exit(0)
        fname = Path(chosen_bdf)

    print(f"Выбран файл: {fname}")

    out_dir = data_dir / 'laplacians'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Выходная директория: {out_dir}")

    # 3. Load all required electrodes (8–68) plus channel 71 from BDF into memory in a single pass
    all_needed_chs = sorted(
        set(EXTRA_CHS)
        | {NAME_TO_NUM[center] for center in RING_STENCILS}
        | {NAME_TO_NUM[nb] for nbs in RING_STENCILS.values() for nb in nbs},
        key=int
    )

    raw_all = mne.io.read_raw_bdf(
        fname,
        include=all_needed_chs,
        preload=True,
        verbose=True
    )

    # 4. Save a separate .fif file for each node of every ring along with AEG channel '71'
    for center_name, neighbor_names in RING_STENCILS.items():
        ch_list = [NAME_TO_NUM[center_name]] + [NAME_TO_NUM[nb] for nb in neighbor_names] + EXTRA_CHS
        out_path = out_dir / f"raw_fif_{center_name}_{ch_list}_{fname.stem}.fif"

        raw_sub = raw_all.copy().pick(ch_list)
        raw_sub.save(out_path, overwrite=True, verbose=False)
        print(f"Сохранено [{center_name}]: {ch_list} -> {out_path.name}")

    return out_dir

if __name__ == '__main__':
    extract_hexagone_fifs()