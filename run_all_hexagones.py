import re
import sys
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import numpy as np
import config as cfg

project_dir = Path(__file__).resolve().parent
config_path = project_dir / 'config.py'
target_script = project_dir / 'command_line_ffr.py'

root = tk.Tk()
root.withdraw()
selected_dir = filedialog.askdirectory(
    initialdir=str(cfg.base_path) if cfg.base_path.exists() else str(project_dir),
    title="Выберите директорию с FIF-файлами гексагонов и WAV-стимулом",
)
root.destroy()

if not selected_dir:
    print("Выбор директории отменён.")
    sys.exit(0)

data_dir = Path(selected_dir)

wav_files = list(dict.fromkeys(sorted(data_dir.glob('*.wav')) + sorted(data_dir.glob('*.WAV'))))
if len(wav_files) == 0:
    raise FileNotFoundError(f"В папке {data_dir} не найден ни один .wav файл стимула.")
elif len(wav_files) == 1:
    stim_path = wav_files[0]
else:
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
    stim_path = Path(chosen_wav)

print(f"Выбран стимул: {stim_path.name}")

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

print(f"Найдено FIF-файлов гексагонов: {len(tasks)}")

base_args = [
    '--TS', '250',
    '--TP', '150',
    '--fmin', '100',
    '--fmax', '2000',
    '--tmin', '-100',
    '--tmax', '300',
    '--N', '400',
]

original_config_text = re.sub(
    r"\n?^output_dir\s*=.*$",
    "",
    config_path.read_text(encoding='utf-8'),
    flags=re.MULTILINE,
)

# Выставляем mse = 1, substraction = 1 и hexagone = 1 на уровне всего прогона
base_config_text = original_config_text
for flag_name in ('mse', 'substraction', 'hexagone'):
    base_config_text, cnt = re.subn(
        rf"^{flag_name}\s*=\s*\d+",
        f"{flag_name} = 1",
        base_config_text,
        flags=re.MULTILINE,
    )
    if cnt == 0:
        raise RuntimeError(f"В файле config.py не найдена строка вида: {flag_name} = ...")

mse = {}  # словарь {имя_узла: значение_MSE}

try:
    for i, (node, fif_path) in enumerate(tasks, start=1):
        node_out_dir = data_dir / 'output' / node
        node_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{i}/{len(tasks)}] Узел: {node} | Папка: {node_out_dir}")

        updated_text, count = re.subn(
            r"^target_node\s*=\s*['\"][^'\"]+['\"]",
            f"target_node = '{node}'",
            base_config_text,
            count=1,
            flags=re.MULTILINE,
        )
        if count == 0:
            raise RuntimeError("В файле config.py не найдена строка вида: target_node = '...'")

        config_path.write_text(updated_text, encoding='utf-8')

        cmd = (
            [sys.executable, str(target_script)]
            + base_args
            + ['--hex', str(fif_path), '--stim', str(stim_path)]
        )
        result = subprocess.run(cmd, cwd=project_dir)

        if result.returncode != 0:
            print(f"[ОШИБКА] Узел {node} завершился с кодом {result.returncode}")
            continue

        # Считываем MSE из mse.txt (работает как для голого числа, так и для строки вида 'MSE: 0.0123')
        mse_path = node_out_dir / 'mse.txt'
        if mse_path.exists():
            raw_text = mse_path.read_text(encoding='utf-8').strip()
            nums = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?', raw_text)
            if nums:
                mse[node] = float(nums[-1])
            else:
                print(f"[ПРЕДУПРЕЖДЕНИЕ] В файле {mse_path} не найдено числовое значение.")
        else:
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Файл не найден: {mse_path}")

finally:
    config_path.write_text(original_config_text, encoding='utf-8')
    print("\nГотово! Исходный config.py восстановлен.")

# Расчёт среднего и вывод отсортированных результатов (по возрастанию MSE)
if mse:
    mean_mse = float(np.mean(list(mse.values())))
    print(f"\nmean_mse: {mean_mse:.6g}")

    sorted_mse = sorted(mse.items(), key=lambda item: item[1])  # [(node, val), ...] по возрастанию

    print("\nMSE по узлам (по возрастанию):")
    print(f"{'Узел':<10}{'MSE':>15}")
    print("-" * 25)
    for node_name, val in sorted_mse:
        print(f"{node_name:<10}{val:>15.6g}")

    min_node, min_val = sorted_mse[0]
    max_node, max_val = sorted_mse[-1]
    print(f"\nНаименьший MSE: {min_node} ({min_val:.6g})")
    print(f"Наибольший MSE: {max_node} ({max_val:.6g})")
else:
    print("\nНе удалось считать ни одного значения MSE.")