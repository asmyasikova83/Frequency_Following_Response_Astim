import re
import sys
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import numpy as np
import config as cfg

import time
from datetime import timedelta

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / 'config.py'
TARGET_SCRIPT = PROJECT_DIR / 'command_line_ffr.py'

COMMON_ARGS = [
    '--TS', '250',
    '--TP', '150',
    '--tmin', '-100',
    '--tmax', '300',
    '--N', '800',
]

# Three target runs: F0 (addition) and F1, F2 (subtraction)
RUN_MODES = [
    #{'band': 'F0', 'substraction': 0, 'fmin': '100',  'fmax': '400'},
    {'band': 'F1', 'substraction': 1, 'fmin': '900',  'fmax': '1200'},
    #{'band': 'F2', 'substraction': 1, 'fmin': '1350', 'fmax': '1450'},
]


def select_data_dir() -> Path:
    root = tk.Tk()
    root.withdraw()
    selected_dir = filedialog.askdirectory(
        initialdir=str(cfg.base_path) if cfg.base_path.exists() else str(PROJECT_DIR),
        title="Выберите директорию с FIF-файлами гексагонов и WAV-стимулом",
    )
    root.destroy()

    if not selected_dir:
        print("Выбор директории отменён.")
        sys.exit(0)
    return Path(selected_dir)


def select_stimulus_wav(data_dir: Path) -> Path:
    wav_files = list(dict.fromkeys(sorted(data_dir.glob('*.wav')) + sorted(data_dir.glob('*.WAV'))))
    if not wav_files:
        raise FileNotFoundError(f"В папке {data_dir} не найден ни один .wav файл стимула.")
    if len(wav_files) == 1:
        return wav_files[0]

    root = tk.Tk()
    root.withdraw()
    chosen_wav = filedialog.askopenfilename(
        initialdir=str(data_dir),
        title="Найдено несколько WAV — выберите файл стимула",
        filetypes=[("Audio WAV", "*.wav *.WAV")],
    )
    root.destroy()

    if not chosen_wav:
        sys.exit(0)
    return Path(chosen_wav)


def collect_hexagon_tasks(data_dir: Path) -> list[tuple[str, Path]]:
    fif_files = sorted(data_dir.glob('raw_fif_*_*.fif'))
    tasks = []
    for f in fif_files:
        m = re.match(r'^raw_fif_([A-Za-z0-9]+)_\[', f.name)
        if m and m.group(1) in cfg.RING_STENCILS:
            tasks.append((m.group(1), f))

    if not tasks:
        raise FileNotFoundError(f"В папке {data_dir} не найдены файлы вида raw_fif_<NODE>_['...']_*.fif")

    node_order = list(cfg.RING_STENCILS.keys())
    tasks.sort(key=lambda item: node_order.index(item[0]))
    return tasks


def prepare_config_template(raw_cfg: str) -> tuple[str, str, str]:
    """
    Cleans config.py of temporary variables and duplicate Path imports.
    Returns (original_config_text, base_config_text, path_import_line).
    """
    cleaned_cfg = re.sub(
        r"\n?^(output_dir|mse_band)\s*=.*$",
        "",
        raw_cfg,
        flags=re.MULTILINE,
    )

    path_imports = list(re.finditer(r"^from\s+pathlib\s+import\s+Path\b.*$", cleaned_cfg, flags=re.MULTILINE))
    if len(path_imports) > 1:
        for m in reversed(path_imports[1:]):
            cleaned_cfg = cleaned_cfg[:m.start()] + cleaned_cfg[m.end():]

    original_config_text = cleaned_cfg.rstrip() + "\n"
    base_config_text = original_config_text

    for flag_name in ('mse', 'hexagone'):
        base_config_text, cnt = re.subn(
            rf"^{flag_name}\s*=\s*\d+",
            f"{flag_name} = 1",
            base_config_text,
            flags=re.MULTILINE,
        )
        if cnt == 0:
            raise RuntimeError(f"В файле config.py не найдена строка вида: {flag_name} = ...")

    path_import_line = "" if path_imports else "from pathlib import Path\n"
    return original_config_text, base_config_text, path_import_line


def build_node_config(base_text: str, node: str, sub_flag: int, out_dir: Path, band: str, path_import_line: str) -> str:
    updated_text, count = re.subn(
        r"^target_node\s*=\s*['\"][^'\"]+['\"]",
        f"target_node = '{node}'",
        base_text,
        count=1,
        flags=re.MULTILINE,
    )
    if count == 0:
        raise RuntimeError("В файле config.py не найдена строка вида: target_node = '...'")

    updated_text, sub_cnt = re.subn(
        r"^substraction\s*=\s*\d+",
        f"substraction = {sub_flag}",
        updated_text,
        flags=re.MULTILINE,
    )
    if sub_cnt == 0:
        raise RuntimeError("В файле config.py не найдена строка вида: substraction = ...")

    updated_text += (
        f"\n{path_import_line}"
        f"output_dir = Path(r'{out_dir.as_posix()}')\n"
        f"mse_band = '{band}'\n"
    )
    return updated_text


def read_mse_value(mse_path: Path) -> float | None:
    if not mse_path.exists():
        print(f"[ПРЕДУПРЕЖДЕНИЕ] Файл не найден: {mse_path}")
        return None

    raw_text = mse_path.read_text(encoding='utf-8').strip()
    nums = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?', raw_text)
    if not nums:
        print(f"[ПРЕДУПРЕЖДЕНИЕ] В файле {mse_path} не найдено числовое значение.")
        return None
    return float(nums[-1])


def print_summary(all_mse: dict[str, dict[str, float]]) -> None:
    for mode in RUN_MODES:
        band = mode['band']
        mse_dict = all_mse[band]
        print(f"\n{'=' * 45}")
        print(f"РЕЗУЛЬТАТЫ {band} ({mode['fmin']}–{mode['fmax']} Гц)")
        print(f"{'=' * 45}")

        if not mse_dict:
            print(f"Не удалось считать ни одного значения MSE для {band}.")
            continue

        mean_mse = float(np.mean(list(mse_dict.values())))
        print(f"mean_mse ({band}): {mean_mse:.6g}")

        sorted_mse = sorted(mse_dict.items(), key=lambda item: item[1])
        print(f"\nMSE по узлам для {band} (по возрастанию):")
        print(f"{'Узел':<10}{'MSE':>15}")
        print("-" * 25)
        for node_name, val in sorted_mse:
            print(f"{node_name:<10}{val:>15.6g}")

        min_node, min_val = sorted_mse[0]
        max_node, max_val = sorted_mse[-1]
        print(f"\nНаименьший MSE ({band}): {min_node} ({min_val:.6g})")
        print(f"Наибольший MSE ({band}): {max_node} ({max_val:.6g})")


def main() -> None:
    start_time = time.perf_counter()

    data_dir = select_data_dir()
    stim_path = select_stimulus_wav(data_dir)
    print(f"Выбран стимул: {stim_path.name}")

    tasks = collect_hexagon_tasks(data_dir)
    print(f"Найдено FIF-файлов гексагонов: {len(tasks)}")

    raw_cfg = CONFIG_PATH.read_text(encoding='utf-8')
    original_config_text, base_config_text, path_import_line = prepare_config_template(raw_cfg)

    all_mse: dict[str, dict[str, float]] = {mode['band']: {} for mode in RUN_MODES}

    try:
        for mode in RUN_MODES:
            band = mode['band']
            sub_flag = mode['substraction']
            mode_lbl = 'subtraction' if sub_flag else 'addition'

            print(f"\n{'=' * 65}")
            print(f"ПРОГОН {band} ({mode['fmin']}–{mode['fmax']} Гц, режим: {mode_lbl}, substraction={sub_flag})")
            print(f"{'=' * 65}")

            for i, (node, fif_path) in enumerate(tasks, start=1):
                band_out_dir = data_dir / 'output' / node / band
                band_out_dir.mkdir(parents=True, exist_ok=True)

                print(f"\n[{band} | {i}/{len(tasks)}] Узел: {node} | Папка: {band_out_dir}")

                updated_text = build_node_config(
                    base_config_text, node, sub_flag, band_out_dir, band, path_import_line
                )
                CONFIG_PATH.write_text(updated_text, encoding='utf-8')

                cmd = [
                    sys.executable, str(TARGET_SCRIPT),
                    *COMMON_ARGS,
                    '--fmin', mode['fmin'],
                    '--fmax', mode['fmax'],
                    '--hex', str(fif_path),
                    '--stim', str(stim_path),
                ]
                result = subprocess.run(cmd, cwd=project_dir if 'project_dir' in globals() else PROJECT_DIR)

                if result.returncode != 0:
                    print(f"[ОШИБКА] {band} | Узел {node} завершился с кодом {result.returncode}")
                    continue

                mse_val = read_mse_value(band_out_dir / 'mse.txt')
                if mse_val is not None:
                    all_mse[band][node] = mse_val

    finally:
        CONFIG_PATH.write_text(original_config_text, encoding='utf-8')
        print("\nГотово! Исходный config.py восстановлен.")

    print_summary(all_mse)

    elapsed = time.perf_counter() - start_time
    formatted_time = str(timedelta(seconds=int(elapsed)))
    print(f"\nВремя выполнения: {elapsed:.2f} сек ({formatted_time})")

if __name__ == '__main__':
    main()