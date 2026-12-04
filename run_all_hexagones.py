import re
import sys
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import config as cfg

# Пути к скриптам проекта
project_dir = Path(__file__).resolve().parent
config_path = project_dir / 'config.py'
target_script = project_dir / 'command_line_ffr.py'

# 1. Запрашиваем директорию с данными один раз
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

# 2. Ищем WAV-файл стимула в выбранной директории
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

# 3. Ищем все файлы гексагонов вида raw_fif_<NODE>_['...']_...fif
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

# Читаем исходный config.py и сразу убираем возможный хвост с output_dir от прошлых запусков
original_config_text = re.sub(
    r"\n?^output_dir\s*=.*$",
    "",
    config_path.read_text(encoding='utf-8'),
    flags=re.MULTILINE,
)

try:
    for i, (node, fif_path) in enumerate(tasks, start=1):
        node_out_dir = data_dir / 'output' / node
        node_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{i}/{len(tasks)}] Узел: {node} | Папка: {node_out_dir}")

        # Обновляем только target_node в config.py (output_dir не трогаем)
        updated_text, count = re.subn(
            r"^target_node\s*=\s*['\"][^'\"]+['\"]",
            f"target_node = '{node}'",
            original_config_text,
            count=1,
            flags=re.MULTILINE,
        )
        if count == 0:
            raise RuntimeError("В файле config.py не найдена строка вида: target_node = '...'")

        config_path.write_text(updated_text, encoding='utf-8')

        # Вызываем command_line_ffr.py
        cmd = (
            [sys.executable, str(target_script)]
            + base_args
            + ['--hex', str(fif_path), '--stim', str(stim_path)]
        )
        result = subprocess.run(cmd, cwd=project_dir)

        if result.returncode != 0:
            print(f"[ОШИБКА] Узел {node} завершился с кодом {result.returncode}")

finally:
    config_path.write_text(original_config_text, encoding='utf-8')
    print("\nГотово! Исходный config.py восстановлен без output_dir.")