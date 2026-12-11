import os
import numpy as np
import mne
from scipy.signal import correlate
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import config as cfg

def compute_mean_std(
    intervals: np.ndarray, bdf: bool, stim: bool, fs_wav: float, fname_bdf, fs_bdf: float, fname_wav, out_dir=None
) -> tuple[float, float]:
    """
    Computes mean and standard deviation (in seconds) for stimulus or pause intervals,
    and saves stimulus interval indices to CSV when stim=True.
    """
    unique_vals, counts = np.unique(intervals, return_counts=True)
    top_intervals = unique_vals[np.argsort(counts)[::-1][:2]]

    print(f"Most common values: {' '.join(map(str, top_intervals))}")

    if bdf:
        test_intervals = top_intervals[:2]
        fs = fs_bdf
    else:
        test_intervals = top_intervals[:1]
        fs = fs_wav

    mask = np.isin(intervals, test_intervals)

    if stim:
        intervals_filtered = intervals[mask]
        boolean_stim = np.where(mask)[0]

        target_dir = Path(
            out_dir
            or getattr(cfg, 'output_path', None)
            or globals().get('output_path')
            or Path.cwd()
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(target_dir / f'boolean_stim_bdf_{bdf}.csv', boolean_stim, fmt='%d', delimiter=',')
    else:
        intervals_filtered = intervals[~mask]

    if len(intervals_filtered) == 0:
        return 0.0, 0.0

    intervals_seconds = intervals_filtered / fs
    mean_interval = round(float(np.mean(intervals_seconds)), 3)
    std_interval = round(float(np.std(intervals_seconds, ddof=1)), 3) if len(intervals_seconds) > 1 else 0.0

    return mean_interval, std_interval


def count_wav_triggers_optimized(data, sequence):
    """
    Detect triggers in wav file
    """
    seq = np.array(sequence)
    corr = correlate(data, seq, mode='valid')
    # Absolute match
    target_corr = np.sum(seq ** 2)
    matches = np.where(corr == target_corr)[0]

    return len(matches), matches.tolist()

def extract_n_events(events, event_dict, label):
    """
    Derives n epochs with label=label
    """
    target_id = event_dict[label]

    indices = np.where(events[:, 2] == target_id)[0]
    available_count = len(indices)

    return available_count

def _compute_jitter_data(intervals_wav_s: np.ndarray, intervals_bdf_s: np.ndarray) -> np.ndarray:
    """
    Computes interval differences (in ms) after removing glued triggers.
    """
    unique_values, counts = np.unique(intervals_bdf_s, return_counts=True)
    most_common_bdf = unique_values[np.argmax(counts)]

    indices_base = np.unique(np.where(intervals_bdf_s > np.round(most_common_bdf, 1))[0])
    indices_to_remove_wav = np.unique(np.concatenate([indices_base, indices_base + 1]))
    indices_to_remove_wav = indices_to_remove_wav[indices_to_remove_wav < len(intervals_wav_s)]

    bdf_corr = np.delete(intervals_bdf_s, indices_base)
    wav_corr = np.delete(intervals_wav_s, indices_to_remove_wav)

    m = min(len(wav_corr), len(bdf_corr))
    diff_ms = 1000.0 * (wav_corr[:m] - bdf_corr[:m])
    return np.round(diff_ms, decimals=3)


def _annotate_kde_modes(ax, data: np.ndarray, mean_count: float) -> None:
    """
    Finds distribution modes via KDE and marks them with vertical lines.
    """
    if len(data) < 2 or np.isclose(data.max(), data.min()):
        return

    kde = gaussian_kde(data)
    x_grid = np.linspace(data.min(), data.max(), 2000)
    peaks, _ = find_peaks(kde(x_grid), distance=50)

    colors = plt.cm.Set2.colors
    window = (data.max() - data.min()) * 0.08

    for i, peak_idx in enumerate(peaks):
        mode_x = round(x_grid[peak_idx])
        local_count = np.sum((data >= mode_x - window) & (data <= mode_x + window))
        if local_count < 5:
            continue

        color = colors[i % len(colors)]
        ax.axvline(mode_x, color=color, linestyle='--', linewidth=1)
        ax.text(
            mode_x, mean_count, f'{mode_x:d} ms',
            color=color, fontsize=14, fontweight='bold', ha='right',
        )


def plot_deviations(ax, intervals_wav_s_with_start, intervals_bdf_s_with_start, folder=None) -> str:
    """
    Plot distribution of time jitter and save raw deviations to data.csv.
    """
    data = _compute_jitter_data(intervals_wav_s_with_start, intervals_bdf_s_with_start)

    target_dir = Path(
        folder
        or getattr(cfg, 'output_path', None)
        or globals().get('output_path')
        or Path.cwd()
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(target_dir / 'data.csv', data, delimiter=',', fmt='%.6f')

    print(f'Значение разницы в минимуме: {data.min()}')
    print(f'Значение разницы в максимуме: {data.max()}')

    counts, _, _ = ax.hist(
        data,
        bins=40,
        alpha=0.25,
        color='lightgray',
        edgecolor='black',
        linewidth=2,
        label='Overall distribution',
    )

    _annotate_kde_modes(ax, data, counts.mean())

    outliers_pct = (np.sum(np.abs(data) > 1) / len(data) * 100) if len(data) > 0 else 0.0
    ax.text(
        0.05, 0.95,
        f' Count Time jitters > 1 ms: \n {outliers_pct:.2f} %',
        color='red',
        fontsize=14,
        fontweight='bold',
        ha='left',
        va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
    )

    title = 'Distribution of deviations of bdf from wav triggers, ms'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim([0, counts.max() + 100])
    ax.set_xlim([data.min() - 100, data.max() + 100])
    ax.set_xlabel('Time, ms', fontsize=16)
    ax.set_ylabel('N triggers', fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(axis='y', alpha=0.3)

    print(f'{title} saved!')
    return title

def prepare_intervals(intervals_bdf_s, intervals_wav_s, folder=None):
    """
    Prepares cumulative and zero-prefixed time intervals for BDF and WAV,
    and loads boolean stimulus trigger masks from CSV files.
    """
    target_dir = Path(
    getattr(cfg, 'output_path')
    )

    intervals_bdf_with_start = np.concatenate([[0], intervals_bdf_s])
    stim_bdf = np.loadtxt(target_dir / 'boolean_stim_bdf_True.csv', dtype=int)

    intervals_wav_s_with_start = np.concatenate([[0], intervals_wav_s])
    intervals_wav_s_cum_with_start = np.concatenate([[0], np.cumsum(intervals_wav_s)])
    stim_wav = np.loadtxt(target_dir / 'boolean_stim_bdf_False.csv', dtype=int)

    return (
        intervals_wav_s_cum_with_start,
        intervals_wav_s_with_start,
        intervals_bdf_with_start,
        stim_wav,
        stim_bdf,
    )

def _draw_trigger_series(ax, times, stim_indices, trim_interval, height, color, linewidth, v_alpha, label):
    """
    Draws vertical trigger markers and horizontal stimulus bars on a single axis.
    """
    trimmed_times = times[:trim_interval]
    ax.vlines(
        trimmed_times,
        ymin=0,
        ymax=height,
        colors=color,
        linewidth=linewidth,
        alpha=v_alpha,
        label=label,
    )

    valid_idx = stim_indices[stim_indices < min(trim_interval, len(times)) - 1]
    if len(valid_idx) > 0:
        ax.hlines(
            y=np.full(len(valid_idx), height, dtype=float),
            xmin=times[valid_idx],
            xmax=times[valid_idx + 1],
            colors=color,
            linewidth=linewidth,
            alpha=0.6,
        )

def plot_triggers(
    ax2, ax3, ax4,
    events_bdf_s, intervals_wav_s_cum_with_start,
    stim_wav, stim_bdf,
    filename_bdf, filename_wav,
    trim_interval=None,
):
    """
    Plots stimulus and trigger timings across three subplots: WAV triggers (ax2),
    BDF triggers (ax3), and their combined overlay (ax4) for visual alignment comparison.
    """
    if trim_interval is None:
        trim_interval = globals().get('trim_interval', 160)

    events_bdf_s_corr = events_bdf_s - events_bdf_s.min()

    wav_cfg = dict(
        times=intervals_wav_s_cum_with_start,
        stim_indices=stim_wav,
        trim_interval=trim_interval,
        height=0.4,
        color='red',
        linewidth=3,
        v_alpha=0.6,
        label=f'WAV {filename_wav}',
    )
    bdf_cfg = dict(
        times=events_bdf_s_corr,
        stim_indices=stim_bdf,
        trim_interval=trim_interval,
        height=0.7,
        color='blue',
        linewidth=2,
        v_alpha=0.4,
        label=f'BDF {filename_bdf}',
    )

    # 1. WAV plot (ax2)
    _draw_trigger_series(ax2, **wav_cfg)
    ax2.set_ylim(0, 0.7)

    # 2. BDF plot (ax3)
    _draw_trigger_series(ax3, **bdf_cfg)
    ax3.set_ylim(0, 1.0)

    # 3. Combined plot WAV + BDF (ax4)
    _draw_trigger_series(ax4, **wav_cfg)
    _draw_trigger_series(ax4, **bdf_cfg)
    ax4.set_ylim(0, 1.4)
    ax4.set_ylabel('Triggers', fontsize=18)
    ax4.set_xlabel('Time (s)', fontsize=18)

    for ax in (ax2, ax3, ax4):
        ax.legend(loc='upper left', fontsize=16)
        ax.grid(axis='x', alpha=0.3)
        ax.tick_params(axis='x', labelsize=16, rotation=45)
        ax.set_yticklabels([])

    ax2.set_xticklabels([])
    ax3.set_xticklabels([])

def _build_trigger_stats_text(dummy: bool, wav_stem: str) -> str:
    """Формирует текстовый блок со статистикой триггеров."""
    label_map = (
        {'In\\6': 'In\\ 6', 'In/6': 'In/ 6', 'In\\7': 'In\\ 7', 'In/7': 'In/ 7'}
        if dummy else
        {'In\\6': '6_low', 'In/6': '6_high', 'In\\7': '7_low', 'In/7': '7_high'}
    )

    parts = wav_stem.split('_')
    n_wav = parts[-3] if len(parts) >= 3 else 'N/A'

    lines = ["Triggers statistics", "-" * 20]
    for display_name, event_label in label_map.items():
        count = extract_n_events(events_bdf, event_dict, label=event_label)
        lines.append(f"{display_name}: {count}")
    lines.append(f"N wav: {n_wav}")

    return "\n".join(lines)


def plot_intervals(
    dummy, events_bdf_tm, intervals_bdf_s, intervals_wav_s, filename_bdf, filename_wav, out_dir=None
) -> None:
    """
    Plots intervals_bdf_ms, intervals_wav_ms on one scale and saves the report to PDF.
    """
    bdf_p = Path(filename_bdf)
    wav_p = Path(filename_wav)
    target_dir = Path(
        out_dir
        or getattr(cfg, 'output_path', None)
        or globals().get('output_path')
        or r'C:\Users\msasha\Desktop\AStim\AstimWavPlayer'
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    (
        intervals_wav_s_cum_with_start,
        intervals_wav_s_with_start,
        intervals_bdf_s_with_start,
        stim_wav,
        stim_bdf,
    ) = prepare_intervals(intervals_bdf_s, intervals_wav_s, folder=target_dir)

    fig = plt.figure(figsize=(40, 12))
    gs = GridSpec(3, 2, width_ratios=[1, 3], wspace=0.3, hspace=0.4)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[2, 1])

    ax_stats = fig.add_subplot(gs[2, 0])
    ax_stats.axis('off')

    title = plot_deviations(ax1, intervals_wav_s_with_start, intervals_bdf_s_with_start, folder=target_dir)
    ax1.set_title(title, fontsize=16)

    # Передаём короткие имена файлов (.name), а не полные пути
    plot_triggers(
        ax2, ax3, ax4,
        events_bdf_tm, intervals_wav_s_cum_with_start,
        stim_wav, stim_bdf,
        bdf_p.name, wav_p.name,
    )
    ax2.set_title('Timing of triggers', fontsize=18)

    text_str = _build_trigger_stats_text(dummy, wav_p.stem)
    ax_stats.text(
        0.5, 0.5, text_str,
        transform=ax_stats.transAxes,
        fontsize=14,
        ha='center',
        va='center',
        bbox=dict(boxstyle="round,pad=1", facecolor="lightblue", alpha=0.7),
        fontfamily='monospace',
    )

    wav_parts = wav_p.stem.split('_')
    n_tag = wav_parts[-3] if len(wav_parts) >= 3 else ''
    pdf_name = f"{bdf_p.stem}_{n_tag}.pdf" if n_tag else f"{bdf_p.stem}.pdf"
    full_path_pdf = target_dir / pdf_name

    fig.suptitle(pdf_name, fontsize=18, fontweight='bold', y=0.98)
    fig.savefig(full_path_pdf, format='pdf', dpi=600, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)

    os.startfile(str(full_path_pdf))


def compute_interval_stat(dummy, events_wav, events_bdf, stat, fs_bdf, fs_wav, fname_bdf, fname_wav):

    """
    Computes statistics for stim, for pause
    """

    # Compute diff betw adjacent indices
    intervals_bdf = np.diff(events_bdf[:, 0])

    intervals_bdf_s = intervals_bdf / fs_bdf

    intervals_wav = np.diff(events_wav)

    intervals_wav_s = intervals_wav / fs_wav


    if stat:
        # Compute stat for stim, for pause
        bdf = True
        stim = True
        mean_stim, std_stim = compute_mean_std(intervals_bdf, bdf, stim, fs_bdf, fname_bdf, fs_bdf, fname_wav)
        stim = False
        mean_pause, std_pause = compute_mean_std(intervals_bdf, bdf, stim, fs_bdf, fname_bdf, fs_bdf, fname_wav)
        print('mean_stim', mean_stim, 'std_stim', std_stim, 'mean_pause', mean_pause, 'std_pause', std_pause)

        bdf = False
        stim = True
        mean_stim, std_stim = compute_mean_std(intervals_wav, bdf, stim, fs_bdf, fname_bdf, fs_bdf, fname_wav)
        stim = False
        mean_pause, std_pause = compute_mean_std(intervals_wav, bdf, stim, fs_bdf, fname_bdf, fs_bdf, fname_wav)
        print('mean_stim', mean_stim, 'std_stim', std_stim, 'mean_pause', mean_pause, 'std_pause', std_pause)

        plot_intervals(dummy, events_bdf[:, 0] / fs_bdf, intervals_bdf_s, intervals_wav_s, fname_bdf, fname_wav)

def keep_low_high_pairs(events, mapping, verbose=True):
    """
    Keeps only valid pairs: '_low' is immediately followed by '_high'.

    Parameters

    events  : np.ndarray of shape (n_events, 3) — MNE events.
    mapping : dict {description: event_id}, for example:
    {'6_low': 1, '6_high': 2, '7_low': 3, '7_high': 4}
    (use your own ID order — check events[:, 2])

    Returns

    events_clean : np.ndarray — only events belonging to low -> high pairs
    n_pairs      : int — number of detected pairs
    """
    events = np.asarray(events)
    id2desc = {v: k for k, v in mapping.items()}

    # Описания для каждой строки; неизвестным меткам ставим '?'
    descs = np.array([id2desc.get(code, '?') for code in events[:, 2]])

    keep = np.zeros(len(events), dtype=bool)
    n_pairs = 0
    i = 0
    while i < len(events) - 1:
        d, d_next = descs[i], descs[i + 1]
        if d.endswith('_low') and d_next == d[:-len('_low')] + '_high':
            keep[i] = keep[i + 1] = True
            n_pairs += 1
            i += 2          # пара найдена — обе строки заняты
        else:
            i += 1          # шагаем дальше по одному, ищем начало пары

    events_clean = events[keep]

    if verbose:
        print(f"Всего событий было:      {len(events)}")
        print(f"Осталось (в парах):      {len(events_clean)}")
        print(f"Найдено пар low → high:  {n_pairs}")
        # Сколько чего выброшено
        unique, counts = np.unique(descs[~keep], return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  удалено '{u}': {c}")

    return events_clean, n_pairs

# Dialog for selecting the directory containing source data (.bdf and .wav)
desktop = Path.home() / 'Desktop'
default_dir = desktop if desktop.exists() else Path.home()
root = tk.Tk()
root.withdraw()
selected_dir = filedialog.askdirectory(
    initialdir=str(default_dir) if default_dir.exists() else str(Path.home() / 'Desktop'),
    title="Выберите папку с данными (.bdf и .wav)",
)
root.destroy()

if not selected_dir:
    print("Выбор директории отменён.")
    sys.exit(0)

data_dir = Path(selected_dir)

# Makes a subfolder 'jitter_report' in the chosen dir
output_dir = data_dir / 'jitter_report'
output_dir.mkdir(parents=True, exist_ok=True)
cfg.output_path = str(output_dir)
output_path = str(output_dir)


# Selects .bdf file in the chosen folder
bdf_files = list(dict.fromkeys(sorted(data_dir.glob('*.bdf')) + sorted(data_dir.glob('*.BDF'))))
if not bdf_files:
    raise FileNotFoundError(f"В папке {data_dir} не найден ни один .bdf файл.")
elif len(bdf_files) == 1:
    bdf_path = bdf_files[0]
else:
    root = tk.Tk()
    root.withdraw()
    chosen_bdf = filedialog.askopenfilename(
        initialdir=str(data_dir),
        title="Найдено несколько BDF — выберите файл записи",
        filetypes=[("BioSemi BDF", "*.bdf *.BDF")],
    )
    root.destroy()
    if not chosen_bdf:
        sys.exit(0)
    bdf_path = Path(chosen_bdf)

# Selects .wav file in the chosen folder
wav_files = list(dict.fromkeys(sorted(data_dir.glob('*.wav')) + sorted(data_dir.glob('*.WAV'))))
if not wav_files:
    raise FileNotFoundError(f"В папке {data_dir} не найден ни один .wav файл стимула.")
elif len(wav_files) == 1:
    wav_path = wav_files[0]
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
    wav_path = Path(chosen_wav)

fname_bdf = str(bdf_path)
fname_wav = str(wav_path)
trim_interval = 160

print(f"Директория данных: {data_dir}")
print(f"Папка сохранения отчётов: {output_dir}")
print(f"BDF: {bdf_path.name} | WAV: {wav_path.name}")

#################################wav constants##################################
_SILENCE = 1
max_int16 = np.iinfo(np.int16).max
min_int16 = np.iinfo(np.int16).min
# 100
seq_6low = [max_int16, min_int16, min_int16, max_int16, min_int16, max_int16]
# 110
seq_7low = [max_int16, min_int16, max_int16, min_int16, min_int16, max_int16]
# 101
seq_6high = [max_int16, min_int16, min_int16, max_int16, max_int16, min_int16]
# 111
seq_7high = [max_int16, min_int16, max_int16, min_int16, max_int16, min_int16]

#####################################bdf######################################
raw = mne.io.read_raw_bdf(
    fname_bdf,
    preload=True,  # Загружаем данные в память сразу
    verbose=True   # Подробный вывод процесса
)

events_bdf, event_dict = mne.events_from_annotations(raw)
unique_ids, counts = np.unique(events_bdf[:, 2], return_counts=True)

print(f"Всего событий: {len(events_bdf)}")
fs_bdf = int(raw.info.get('sfreq'))

fs_wav, stim = wavfile.read(fname_wav)
count_opt_6low, indices_opt_6low = count_wav_triggers_optimized(stim[:, 1], seq_6low)
count_opt_7low, indices_opt_7low = count_wav_triggers_optimized(stim[:, 1], seq_7low)

count_opt_6high, indices_opt_6high = count_wav_triggers_optimized(stim[:, 1], seq_6high)
count_opt_7high, indices_opt_7high = count_wav_triggers_optimized(stim[:, 1], seq_7high)
events_wav = np.concatenate([
    indices_opt_6low,
    indices_opt_6high,
    indices_opt_7low,
    indices_opt_7high,
])

events_wav_sorted = np.sort(events_wav)
filename_bdf = bdf_path.name
filename_wav = wav_path.name
stat = True
dummy = False

# events_bdf_clean, n_pairs = keep_low_high_pairs(events_bdf, event_dict)

compute_interval_stat(dummy, events_wav_sorted, events_bdf, stat, fs_bdf, fs_wav, filename_bdf, filename_wav)
