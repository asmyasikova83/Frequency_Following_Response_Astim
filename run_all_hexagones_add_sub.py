import re
import sys
import subprocess
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import numpy as np
import config as cfg
import time
from datetime import timedelta
from PIL import Image
import math

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / 'config.py'
TARGET_SCRIPT = PROJECT_DIR / 'command_line_ffr.py'

BASE_ARGS = [
    '--TS', '250',
    '--TP', '150',
    '--fmin', '900',
    '--fmax', '1200',
    '--tmin', '-100',
    '--tmax', '300',
    '--N', '900',
]

MODES_CONFIG = [
#    (0, 'addition', 'mse_addition.txt'),
    (1, 'substraction', 'mse_substraction.txt'),
]

def _select_data_dir() -> Path:
    """
    Helper function to select the working directory via a dialog.
    """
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


def _get_hexagon_tasks(data_dir: Path) -> list[tuple[str, Path]]:
    """
    Finds and sorts hexagon FIF files in the selected folder.
    """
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

def _clean_dir(target_dir: Path) -> None:
    """
    Рекурсивно очищает содержимое папки средствами pathlib (без shutil),
    выводя предупреждение, если какой-то файл занят другой программой.
    """
    if not target_dir.exists():
        return

    for item in sorted(target_dir.rglob('*'), reverse=True):
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                item.rmdir()
        except PermissionError:
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Файл занят другой программой (закройте его): {item}")

def calc_mean_mse_from_file(mse_path: Path) -> float | None:
    """
    Считывает все значения MSE из файла (пропуская счётчики усреднений N)
    и возвращает их среднее арифметическое.
    """
    if not mse_path.exists():
        print(f"[ПРЕДУПРЕЖДЕНИЕ] Файл не найден: {mse_path}")
        return None

    raw_text = mse_path.read_text(encoding='utf-8').strip()
    nums = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?', raw_text)

    # В файле идут пары (N, MSE), поэтому сами значения MSE стоят на нечётных индексах [1::2]
    mse_vals = [float(x) for x in nums[1::2]]

    if not mse_vals:
        print(f"[ПРЕДУПРЕЖДЕНИЕ] В файле {mse_path} не найдены значения MSE.")
        return None

    return float(np.mean(mse_vals))

def merge_and_open_mse_jpegs(
    output_root: Path,
    mode_name: str,
    cols: int = 2,
    padding: int = 20,
    quality: int = 95,
) -> Path | None:
    """
    Проходит по всем узлам в output_root / node / mode_name /,
    собирает найденные JPEG-файлы в единый коллаж и открывает его.
    """
    if not output_root.exists():
        raise FileNotFoundError(f"Папка с результатами не найдена: {output_root}")

    # Сортируем узлы в том же порядке, что и в cfg.RING_STENCILS
    node_order = list(cfg.RING_STENCILS.keys())
    nodes = [d.name for d in output_root.iterdir() if d.is_dir() and d.name in cfg.RING_STENCILS]
    nodes.sort(key=lambda name: node_order.index(name))

    jpeg_paths: list[Path] = []
    for node in nodes:
        mode_dir = output_root / node / mode_name
        if mode_dir.exists():
            # Собираем все .jpg / .jpeg в папке узла (исключая возможный старый сводный файл)
            found = sorted(
                p for p in mode_dir.iterdir()
                if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg')
            )
            jpeg_paths.extend(found)

    if not jpeg_paths:
        print(f"[ПРЕДУПРЕЖДЕНИЕ] JPEG-файлы для режима '{mode_name}' не найдены.")
        return None

    # Открываем изображения (конвертируем в RGB для корректной склейки в JPEG)
    images = []
    for p in jpeg_paths:
        with Image.open(p) as img:
            images.append(img.convert('RGB'))

    # Размер ячейки берём по максимальному изображению
    cell_w = max(img.width for img in images)
    cell_h = max(img.height for img in images)

    n_imgs = len(images)
    cols = min(cols, n_imgs)
    rows = math.ceil(n_imgs / cols)

    canvas_w = cols * cell_w + (cols + 1) * padding
    canvas_h = rows * cell_h + (rows + 1) * padding

    # Создаём общий белый холст
    merged_img = Image.new('RGB', (canvas_w, canvas_h), color='white')

    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        x = padding + c * (cell_w + padding)
        y = padding + r * (cell_h + padding)
        merged_img.paste(img, (x, y))

    merged_path = output_root / f"ALL_NODES_{mode_name}_mse.jpg"
    merged_img.save(merged_path, format='JPEG', quality=quality)
    print(f"Сводный JPEG сохранён ({n_imgs} графиков): {merged_path}")

    # Открываем итоговый JPEG стандартным средством ОС
    if os.name == 'nt':
        os.startfile(merged_path)
    else:
        merged_img.show()

    return merged_path

def merge_jpegs_to_pdf_and_open(
    output_root: Path,
    mode_name: str,
) -> Path | None:
    """
    Проходит по всем узлам в output_root / node / mode_name /,
    собирает все найденные JPEG-файлы в единый многостраничный PDF
    (по одному графику на страницу) и открывает его.
    """
    if not output_root.exists():
        raise FileNotFoundError(f"Папка с результатами не найдена: {output_root}")

    node_order = list(cfg.RING_STENCILS.keys())
    nodes = [d.name for d in output_root.iterdir() if d.is_dir() and d.name in cfg.RING_STENCILS]
    nodes.sort(key=lambda name: node_order.index(name))

    jpeg_paths: list[Path] = []
    for node in nodes:
        mode_dir = output_root / node / mode_name
        if mode_dir.exists():
            found = sorted(
                p for p in mode_dir.iterdir()
                if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg')
            )
            jpeg_paths.extend(found)

    if not jpeg_paths:
        print(f"[ПРЕДУПРЕЖДЕНИЕ] JPEG-файлы для режима '{mode_name}' не найдены.")
        return None

    # Загружаем все изображения в RGB (Pillow требует RGB для сохранения в PDF)
    pages: list[Image.Image] = []
    for p in jpeg_paths:
        with Image.open(p) as img:
            pages.append(img.convert('RGB'))

    pdf_path = output_root / f"ALL_NODES_{mode_name}_mse.pdf"

    # Сохраняем первую страницу и прикрепляем остальные
    pages[0].save(
        pdf_path,
        format='PDF',
        resolution=300.0,
        save_all=True,
        append_images=pages[1:],
    )

    # Закрываем изображения в памяти
    for page in pages:
        page.close()

    print(f"Сводный PDF сохранён ({len(pages)} стр.): {pdf_path}")

    if os.name == 'nt':
        os.startfile(pdf_path)

    return pdf_path

def run_hexagone_calculations(data_dir: Path | None = None) -> Path:
    """
    Performs sequential calculation runs (addition and subtraction)
    # for all nodes and saves the results into the corresponding subfolders
    """
    if data_dir is None:
        data_dir = _select_data_dir()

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

    tasks = _get_hexagon_tasks(data_dir)
    print(f"Найдено FIF-файлов гексагонов: {len(tasks)}")

    # Clean the original config.py of any temporary lines
    # (including duplicate Path imports if any remain at the end)
    raw_cfg = CONFIG_PATH.read_text(encoding='utf-8')
    original_config_text = re.sub(
        r"\n?^(output_dir|mse_band|operation)\s*=.*$",
        "",
        raw_cfg,
        flags=re.MULTILINE,
    ).rstrip() + "\n"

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

    has_path_import = bool(re.search(r"^\s*from\s+pathlib\s+import\s+Path\b", base_config_text, flags=re.MULTILINE))
    path_import_line = "" if has_path_import else "from pathlib import Path\n"

    try:
        for sub_flag, mode_name, mse_filename in MODES_CONFIG:
            # Предварительная очистка папки текущего режима (addition / substraction) во всех узлах
            print(f"\n{'=' * 65}")
            print(f"ПРОГОН: {mode_name.upper()} (substraction = {sub_flag})")
            print(f"{'=' * 65}")

            for i, (node, fif_path) in enumerate(tasks, start=1):
                op_out_dir = data_dir / 'output' / node / mode_name
                _clean_dir(op_out_dir)
                op_out_dir.mkdir(parents=True, exist_ok=True)

                print(f"\n[{mode_name} | {i}/{len(tasks)}] Узел: {node} | Папка: {op_out_dir}")

                updated_text, count = re.subn(
                    r"^target_node\s*=\s*['\"][^'\"]+['\"]",
                    f"target_node = '{node}'",
                    base_config_text,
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
                    f"output_dir = Path(r'{op_out_dir.as_posix()}')\n"
                    f"mse_band = '{mode_name}'\n"
                )
                CONFIG_PATH.write_text(updated_text, encoding='utf-8')

                cmd = (
                    [sys.executable, str(TARGET_SCRIPT)]
                    + BASE_ARGS
                    + ['--hex', str(fif_path), '--stim', str(stim_path)]
                )
                result = subprocess.run(cmd, cwd=PROJECT_DIR)

                if result.returncode != 0:
                    print(f"[ОШИБКА] {mode_name} | Узел {node} завершился с кодом {result.returncode}")
                    continue

                #raw_mse_path = op_out_dir / f'mse_{mode_name}.txt'
                raw_mse_path = op_out_dir / f'mse.txt'
                target_mse_path = op_out_dir / mse_filename

                if raw_mse_path.exists():
                    raw_mse_path.replace(target_mse_path)
                    print(f"Сохранено: {target_mse_path}")
                else:
                    print(f"[ПРЕДУПРЕЖДЕНИЕ] Файл не найден: {raw_mse_path}")

    finally:
        CONFIG_PATH.write_text(original_config_text, encoding='utf-8')
        print("\nГотово! Исходный config.py восстановлен.")

    return data_dir

def print_mse_statistics(data_dir: Path | None = None):
    """
    Функция 2: Независимо считывает готовые файлы MSE с диска и выводит статистику
    по возрастанию среднего MSE.
    """
    if data_dir is None:
        data_dir = _select_data_dir()

    # Определяем список узлов из папок внутри output/
    output_root = data_dir / 'output'
    cfg.output_root = output_root
    if not output_root.exists():
        raise FileNotFoundError(f"Папка с результатами не найдена: {output_root}")

    node_order = list(cfg.RING_STENCILS.keys())
    nodes = [d.name for d in output_root.iterdir() if d.is_dir() and d.name in cfg.RING_STENCILS]
    nodes.sort(key=lambda name: node_order.index(name))

    for _, mode_name, mse_filename in MODES_CONFIG:
        results = []

        for node in nodes:
            mse_path = output_root / node / mode_name / mse_filename
            if not mse_path.exists():
                continue
            mean_mse = calc_mean_mse_from_file(mse_path)
            results.append((node, mean_mse))

        # Сортируем по возрастанию среднего MSE (NaN отправляем в конец списка)
        results.sort(key=lambda item: (math.isnan(item[1]), item[1]))

        print(f"\n{'=' * 45}")
        print(f"РЕЗУЛЬТАТЫ ОПЕРАЦИИ: {mode_name.upper()} (по возрастанию MSE)")
        print(f"{'=' * 45}")

        for node, mean_mse in results:
            print(f"Узел {node}: Среднее MSE по всем усреднениям {mean_mse:.3f}")



full_run = 0

if __name__ == '__main__':
    start_time = time.perf_counter()

    if full_run:
        # Option 1: Full cycle (first run the calculations, then print statistics for the same folder)
        chosen_dir = run_hexagone_calculations()
        print_mse_statistics(chosen_dir)
    else:
        # Option 2: Read and print statistics only without recalculation (uncomment as needed)
        print_mse_statistics()
    for _, mode_name, _ in MODES_CONFIG:
        #merge_and_open_mse_jpegs(cfg.output_root, mode_name, cols=2)
        merge_jpegs_to_pdf_and_open(cfg.output_root, mode_name)
    elapsed = time.perf_counter() - start_time
    formatted_time = str(timedelta(seconds=int(elapsed)))
    print(f"\nВремя выполнения: {elapsed:.2f} сек ({formatted_time})")