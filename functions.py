import config as cfg
import numpy as np
import pandas as pd
import os
import mne
import time
import pyedflib.highlevel as highlevel
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.table import Table
from matplotlib.backends.backend_pdf import PdfPages
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from pypdf import PdfReader, PdfWriter
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from mne.decoding import *
from collections import Counter
import random
from scipy import stats
from scipy.stats import pearsonr
from scipy.signal import correlate
from scipy.signal import find_peaks
from scipy.signal import butter, filtfilt
from scipy.io import wavfile
from scipy.io.wavfile import write
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import re
from mne.export import export_raw
import warnings
warnings.filterwarnings(
    'ignore',
    category=FutureWarning,
    module='mne.*'  # или 'pandas.*' и т. д.
)
warnings.filterwarnings("ignore", message=".*EDF format requires equal-length data blocks.*")

info = cfg.info
info_wav = cfg.info_wav
info1ch = cfg.info1ch
fs_wav = cfg.fs_wav
fs = cfg.fs
ref_chs = cfg.ref_chs
sound_delay = cfg.sound_delay
n_fft = cfg.n_fft
n_per_seg = cfg.n_per_seg
n_overlap = cfg.n_overlap
freq_res = cfg.freq_res
ch_label = cfg.target_node if getattr(cfg, 'hexagone', False) else cfg.ch_name

def add_triggers(stimulus, sin_tone, inv, sample_rate):
    """
    Function to make 2 channels, inserts triggers at the start and at the end of the right channel.
    Returns signal with 2 channels - first for the stimuli and the second one  for the triggers
    add 3bit commands as in https://github.com/mcsltd/AStimWavPatcher/tree/master?tab=readme-ov-file
    """
    _SILENCE = cfg._SILENCE
    max_int16 = cfg.max_int16
    min_int16 = cfg.min_int16

    if sin_tone:
        # int16 format
        stimulus = np.int16(stimulus * 32767)

    # Make 2 channels
    size = len(stimulus)
    left = stimulus.copy()

    right = np.zeros(size, dtype=np.int16)

    # Add triggers
    if inv:
        # 110 - set trigger 7 LOW (HIGH (default))
        right[_SILENCE + 0] = max_int16
        right[_SILENCE + 1] = min_int16
        right[_SILENCE + 2] = max_int16
        right[_SILENCE + 3] = min_int16
        right[_SILENCE + 4] = min_int16
        right[_SILENCE + 5] = max_int16

        # 111 - set trigger 7 HIGH (default)
        right[size - 6] = max_int16
        right[size - 5] = min_int16
        right[size - 4] = max_int16
        right[size - 3] = min_int16
        right[size - 2] = max_int16
        right[size - 1] = min_int16

    else:
        # 100 - set trigger 6 LOW (HIGH (default))
        right[_SILENCE + 0] = max_int16
        right[_SILENCE + 1] = min_int16
        right[_SILENCE + 2] = min_int16
        right[_SILENCE + 3] = max_int16
        right[_SILENCE + 4] = min_int16
        right[_SILENCE + 5] = max_int16

        # 101 - set trigger 6 HIGH (default)
        right[size - 6] = max_int16
        right[size - 5] = min_int16
        right[size - 4] = min_int16
        right[size - 3] = max_int16
        right[size - 2] = max_int16
        right[size - 1] = min_int16

    return np.column_stack([left, right])

def average_epochs(data_clean, tmin):
    """
    Function to average epochs across channels and filter
    """

    data_m = np.mean(data_clean, axis=0).squeeze()
    grand_average = mne.EvokedArray(
        data=data_m[np.newaxis, :],
        info=info1ch,
        tmin=tmin
    )

    return grand_average

def butter_bandpass_filter(data):
    """
    Butterworth filter for the data as in  doi: 10.1016/j.heares.2019.107779
    """
    nyquist = 0.5 * fs
    low = cfg.fmin / nyquist
    high = cfg.fmax / nyquist
    b, a = butter(cfg.order, [low, high], btype='band')
    filtered_data = filtfilt(b, a, data)

    return filtered_data

def calculate_snr(epochs):
    """
    Computes SNR
    """
    times = epochs.times * 1000
    erp = epochs.get_data().mean(axis=0)
    e = erp[0,(times > 19.5) & (times < 44.2)]
    e_base = erp[0, (times > -30) & (times < 0)]

    rms = (sum(e ** 2) / len(e)) ** 0.5
    rms_base = (sum(e_base ** 2) / len(e_base)) ** 0.5
    snr = rms / rms_base

    return round(snr, 2)

def clean_epochs(epochs, tmin):
    """
    Function to clean epochs by amplitude (minus cfg.trim_epo_share of epochs with max amps)
    """
    data_stack = epochs.get_data()
    # Max_amps: in each epoch - over time points ansd chans
    max_amps = np.max(np.abs(data_stack), axis=(1, 2))

    if cfg.hexagone:
        # Number of epochs to drop
        n_drop = int(np.ceil(cfg.trim_epo_share * data_stack.shape[0]))
        # Epochs with largest amps
        drop_idx = np.argsort(max_amps)[-n_drop:]
        # Remove noisy epochs
        keep_mask = np.ones(data_stack.shape[0], dtype=bool)
        keep_mask[drop_idx] = False
    else:
        drop_mask = max_amps > cfg.amp_threshold
        drop_idx = np.where(drop_mask)[0]
        keep_mask = ~drop_mask

    if cfg.dummy:
        data_clean = data_stack
    else:
        data_clean = data_stack[keep_mask]
    print(f"Number of removed epochs: {drop_idx.size} from {data_stack.shape[0]} (amp treshold : {cfg.amp_threshold}) V")

    if cfg.hexagone:
        epochs_clean = mne.EpochsArray(
        #over chans
        data=data_clean,
        info=info1ch,
        tmin = tmin,
        event_id=None,
        verbose=False
        )
    else:
        if cfg.dummy:
            info_epochs = info
        else:
            info_epochs = info1ch
        epochs_clean = mne.EpochsArray(
        #over chans
        data=data_clean,
        info=info_epochs,
        tmin = tmin,
        event_id=None,
        verbose=False
        )

    return data_clean, epochs_clean,  drop_idx

def compute_GA(epochs, tmin):
    """
    Preprocessing 4: Grand Average
    """
    snr = calculate_snr(epochs)
    grand_average = average_epochs(epochs.get_data(), tmin)

    fname_operation_edf = (cfg.output_dir / f"{cfg.fname_edf.stem}"
                      ).with_suffix('.edf')
    #save_ga_in_edf_bare(grand_average, fname_operation_edf, cfg.operation, cfg.N)
    #grand_average_to_pdf(grand_average, fname_operation_edf, cfg.operation, cfg.N)

    return grand_average,  epochs, snr

def compute_mse(psds_ffr, psds_stim, n_avg=None):
    """
    Function to compute mean square error of FFR and stim psds
    """
    max_ffr = float(np.max(psds_ffr))
    max_stim = float(np.max(psds_stim))

    psds_ffr_norm = psds_ffr / max_ffr
    psds_stim_norm = psds_stim / max_stim

    diff = psds_ffr_norm - psds_stim_norm
    sq_diff = diff ** 2
    #mse = float(np.mean(sq_diff))
    mse = float(np.sum(sq_diff))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / 'mse.txt'

    if n_avg is not None:
        mode = 'w' if n_avg == cfg.start else 'a'
        with open(fpath, mode, encoding='utf-8') as f:
            f.write(f"N={n_avg}: {mse:.10g}\n")
    else:
        fpath.write_text(f"{mse:.10g}\n", encoding='utf-8')

    return mse

def count_wav_triggers_optimized(wav_fname):
    """
    Counts triggers in a wav
    """

    _, stim_triggers = wavfile.read(wav_fname)
    trigger_signal = stim_triggers[:, 1]

    sequences = cfg.sequences

    results = {}
    for seq_name, seq_data in sequences.items():

        seq = np.array(seq_data)
        corr = correlate(trigger_signal, seq, mode='valid')

        # Absolute match
        target_corr = np.sum(seq ** 2)

        matches = np.where(corr == target_corr)[0]

        results[seq_name] = {
            'count': len(matches),
            'matches': matches.tolist()
        }

    return results

def create_multiple_sin_wav(
        dir,
        frequencies,
        stimulus_duration,
        inter_stimulus_interval,
        num_repetitions,
        sample_rate,
        add_inv,
        A

    ):
    """
    Creates WAV file with sin tones with predefined frequencies.

    Arguments:
    - dirname: directory for saving WAV file;
    - frequency: frequency of sin tone in Hz;
    - stimulus_duration: the length of 1 stimulus in ms;
    - inter_stimulus_interval: the length of ISI in ms;
    - num_repetitions: number of stimuli in WAV;
    - sample_rate: sampling rate 44100 Hz;
    - amplitude: amplitude of a simulus.
    """

    # Make a ramp window
    # Create one original stimulus and an inverted stimulus
    ramp_window, t_stim = make_ramp_window(stimulus_duration, sample_rate, rate = 0.1 , growth_rate = 3.0)
    sin_tone = True
    sinus, inv_sinus = make_stimulus(t_stim, sin_tone, [], add_inv, ramp_window, frequencies, A)

    plot_stim_psd = 1
    if plot_stim_psd:
        fig, axes = plt.subplots(1, 1, figsize=(8, 6))
        spectra_corr = 0
        plot_stim_PSD(axes, cfg.base_path,  spectra_corr, sinus, sin_tone, frequencies, fmin=min(frequencies), fmax=max(frequencies), padding_factor=32, plot=1, save_spectra=0)

    # Make full signal: stimulus + pause + inv stimulus + pause , N reps
    full_signal = make_full_signal(inter_stimulus_interval, sinus, inv_sinus, sin_tone, add_inv, num_repetitions, sample_rate, cfg.percent_var_pause)

    # Save the WAV and the plot of stimuli
    base_name = f'sin_{frequencies}Hz_TS{stimulus_duration:.1f}s_TP{inter_stimulus_interval:.1f}s_N{num_repetitions}_INV{add_inv}'
    save_wav_output(base_name, dir, full_signal, sample_rate, frequencies, stimulus_duration, inter_stimulus_interval, num_repetitions)

def create_repeated_da_syllable_wav(
        dir,
        frequencies,
        stimulus_duration,
        inter_stimulus_interval,
        num_repetitions,
        sample_rate,
        add_inv,
        A,
        wavfname

    ):
    """
    Creates WAV‑файл with syllables.
    """

    # Create one stimulus
    fs, syllable = wavfile.read(wavfname)

    plot_PSD = 1
    if plot_PSD:
        sin_tone = True
        fig, axes = plt.subplots(1, 1, figsize=(8, 6))
        spectra_corr = 0
        plot_stim_PSD(axes, cfg.base_path,  spectra_corr, syllable, sin_tone, frequencies, fmin=min(frequencies), fmax=max(frequencies), padding_factor=32, plot=1, save_apectra=0)
    sin_tone = False
    # Make a full stimulation: stimulus + pause + inv stimulus + pause , N repetitions
    ramp_window, t_stim = make_ramp_window(len(syllable) / sample_rate * 1000, sample_rate, rate=0.1, growth_rate=3.0)
    stimulus, inv_stimulus = make_stimulus(t_stim, sin_tone, syllable, add_inv, ramp_window, frequencies, A)

    # Make full signal: stimulus + pause + inv stimulus + pause , N reps
    full_signal = make_full_signal(inter_stimulus_interval, stimulus, inv_stimulus, sin_tone, add_inv, num_repetitions, sample_rate, cfg.percent_var_pause)
    base_name = f'Da_{frequencies}Hz_TS{stimulus_duration:.1f}s_TP{inter_stimulus_interval:.1f}s_N{num_repetitions}_INV{add_inv}'
    save_wav_output(base_name, dir, full_signal, sample_rate, frequencies, stimulus_duration, inter_stimulus_interval, num_repetitions)

def create_section_table(header_text, rows_data, styles, colWidths):
    """
    Creates a table for pdf report.

    :param header_text: Header string
    :param rows_data: [("Label", "Value"), ...]
    :param styles: ReportLab (styles = getSampleStyleSheet())
    :param colWidths: example [0.4 * usable_width, 0.6 * usable_width]
    """
    data = []
    data.append([Paragraph(f"<b>{header_text}</b>", styles['Normal'])])

    for label, value in rows_data:
        p_label = Paragraph(f"<b>{label}:</b>", styles['Normal'])
        p_value = Paragraph(str(value), styles['Normal'])
        data.append([p_label, p_value])

    t = Table(data, colWidths=colWidths)

    ts = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('LEADING', (0, 0), (-1, -1), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ('GRID', (0, 1), (-1, -1), 0.5, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ])
    t.setStyle(ts)
    return t

def _nice_round(value):
    """Округляет вверх до ближайшего значения вида 1, 2 или 5 × 10^n."""
    if value <= 0:
        return 1.0
    exp = 10.0 ** np.floor(np.log10(value))
    for m in (1, 2, 5, 10):
        if value <= m * exp:
            return m * exp
    return 10.0 * exp


def epochs_to_pdf(epochs, fname,
                  page='A4', margins_mm=10.0,
                  time_scale_mm_s=0.31,
                  amp_scale_min=None, amp_scale_max=None,
                  dpi=150):
    """
    Saves each epoch on a separate PDF page with an automatically calculated scale (uV/mm) based on the page height
    """
    stem = Path(fname).stem
    tail = stem.split(']_', 1)[-1] if ']_' in stem else stem
    fname_pdf = Path(cfg.output_dir) / f"{tail}_N{cfg.N}_epochs_with_bads.pdf"

    fname_anns_csv = cfg.fname_anns_csv

    data = np.asarray(epochs.get_data())
    n_ep, n_ch, n_times = data.shape
    sfreq = epochs.info['sfreq']
    #ch_label = next(iter(epochs.ch_names))

    page_w_mm, page_h_mm = {'A4': (210.0, 297.0)}[page]
    left_margin_mm = max(margins_mm, 16.0)
    right_margin_mm = max(margins_mm, 28.0)
    top_margin_mm = margins_mm
    bottom_margin_mm = margins_mm
    header_h = 8.0
    footer_h = 14.0

    usable_w_mm = page_w_mm - left_margin_mm - right_margin_mm
    usable_h_mm = page_h_mm - top_margin_mm - bottom_margin_mm - header_h - footer_h

    dur = max((n_times - 1) / sfreq, 1e-6)
    time_scale_mm_s = usable_w_mm / dur
    sec_per_page = dur

    fname_pdf = Path(fname_pdf)
    fname_pdf.parent.mkdir(parents=True, exist_ok=True)
    anns = pd.read_csv(fname_anns_csv, sep='\t')

    tmin = epochs.tmin
    t = tmin + np.arange(n_times) / sfreq
    t_start = float(t.item(0))
    t_end = float(t.item(-1))
    x_mm = (t - t_start) * time_scale_mm_s

    slot_h_mm = usable_h_mm / n_ch
    slot_h_cm = slot_h_mm / 10.0
    y_top = n_ch * slot_h_mm

    with PdfPages(fname_pdf) as pdf:
        for i_ep in range(n_ep):
            ep_uv = data[i_ep] * 1e6  # В -> мкВ

            ep_min_all = float(np.nanmin(ep_uv))
            ep_max_all = float(np.nanmax(ep_uv))
            peak = max(abs(ep_min_all), abs(ep_max_all), 1e-6)

            amp_scale = (2.0 * peak) / slot_h_cm
            if amp_scale_min is not None:
                amp_scale = max(amp_scale, amp_scale_min)
            if amp_scale_max is not None:
                amp_scale = min(amp_scale, amp_scale_max)
            amp_scale = _nice_round(amp_scale)

            fig = plt.figure(figsize=(page_w_mm / 25.4, page_h_mm / 25.4), dpi=dpi)
            ax = fig.add_axes([
                left_margin_mm / page_w_mm,
                (bottom_margin_mm + footer_h) / page_h_mm,
                usable_w_mm / page_w_mm,
                usable_h_mm / page_h_mm,
            ])

            n_ticks = 10
            grid_step = sec_per_page / n_ticks
            for s in range(n_ticks + 1):
                ax.axvline(s * grid_step * time_scale_mm_s, color='0.85', lw=0.4, zorder=0)
            for k in range(n_ch + 1):
                ax.axhline(k * slot_h_mm, color='0.9', lw=0.4, zorder=0)

            if t_start <= 0.0 <= t_end:
                x_zero_mm = (0.0 - t_start) * time_scale_mm_s
                ax.axvline(x_zero_mm, color='crimson', linestyle='--', lw=1.6, alpha=0.7, zorder=1)

            mm_per_uv = 10.0 / amp_scale
            amp_tick_pos = []
            amp_tick_labels = []

            for k in range(n_ch):
                y0 = (n_ch - 1 - k) * slot_h_mm
                y_zero = y0 + slot_h_mm * 0.5

                ax.axhline(y_zero, color='0.65', linestyle=':', lw=0.5, zorder=1)
                ax.plot(
                    x_mm,
                    y_zero + ep_uv[k] * mm_per_uv,
                    color='k',
                    lw=0.6,
                    zorder=2,
                )

                ch_min = float(np.nanmin(ep_uv[k]))
                ch_max = float(np.nanmax(ep_uv[k]))
                y_min_mm = y_zero + ch_min * mm_per_uv
                y_max_mm = y_zero + ch_max * mm_per_uv

                ax.axhline(y_min_mm, color='steelblue', linestyle='--', lw=0.45, alpha=0.75, zorder=1)
                ax.axhline(y_max_mm, color='indianred', linestyle='--', lw=0.45, alpha=0.75, zorder=1)

                amp_tick_pos.extend([y_min_mm, y_zero, y_max_mm])
                amp_tick_labels.extend([f'{ch_min:+.1f}', '0', f'{ch_max:+.1f}'])

            ax.set_xlim(0, usable_w_mm)
            xtick_times = [t_start, 0.0, t_end] if (t_start < 0.0 < t_end) else [t_start, t_end]
            xtick_pos_mm = [(ts - t_start) * time_scale_mm_s for ts in xtick_times]
            ax.set_xticks(xtick_pos_mm)
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda x, pos: f'{(t_start + x / time_scale_mm_s) * 1000:+.0f}')
            )
            ax.tick_params(axis='x', labelsize=12, pad=3)
            ax.set_xlabel('Время, мс', fontsize=12, labelpad=4)

            ax.set_ylim(0, y_top)
            ax.set_yticks([])
            ax.set_ylabel(ch_label, fontsize=12, labelpad=6, color='0.15')

            zero_ticks = [(pos, lbl) for pos, lbl in zip(amp_tick_pos, amp_tick_labels) if lbl == '0']
            other_ticks = [(pos, lbl) for pos, lbl in zip(amp_tick_pos, amp_tick_labels) if lbl != '0']

            kept_ticks = list(zero_ticks)
            for pos, lbl in sorted(other_ticks):
                if all(abs(pos - k_pos) >= 3.5 for k_pos, _ in kept_ticks):
                    kept_ticks.append((pos, lbl))

            kept_ticks.sort()
            ax_right = ax.twinx()
            ax_right.set_ylim(0, y_top)
            ax_right.set_yticks([pos for pos, _ in kept_ticks])
            ax_right.set_yticklabels([lbl for _, lbl in kept_ticks], fontsize=12, color='0.25')
            ax_right.tick_params(axis='y', length=3, width=0.5, pad=3)
            ax_right.set_ylabel('Амплитуда, мкВ', fontsize=12, labelpad=6, color='0.15')

            # colontituls
            epo = anns['description'].iloc[i_ep] if i_ep < len(anns) else f'Epoch {i_ep + 1}'

            name2lines = make_name2lines(fname_pdf)

            fig.text(
                left_margin_mm / page_w_mm,
                1 - (top_margin_mm + header_h * 0.5) / page_h_mm,
                name2lines,
                ha='left', va='center',
                multialignment='left',
                fontsize=7, color='0.3',
            )
            fig.text(
                1 - right_margin_mm / page_w_mm,
                1 - (top_margin_mm + header_h * 0.5) / page_h_mm,
                f'{epo}  |  {t_start*1000:+.0f}…{t_end*1000:+.0f} мс  |  '
                f'{amp_scale:g} мкВ/см,  {time_scale_mm_s:.1f} мм/с',
                ha='right', va='center',
                fontsize=8,
            )

            pdf.savefig(fig)
            plt.close(fig)

    print(f'Saved {n_ep} epoch(s) on {n_ep} pages -> {fname_pdf}')

def extract_n_events(events, event_dict, label, n, random_selection=True):
    """
    Derives n epochs with label=label
    """
    target_id = event_dict[label]

    indices = np.where(events[:, 2] == target_id)[0]
    available_count = len(indices)

    if available_count < n[0]:
        print(f'Error: there are less events than {n[0]}, take {available_count}')
        n = available_count

    if random_selection:
        selected_indices = np.random.choice(indices, size=n, replace=False)
    else:
        if isinstance(n, (int, np.integer, float)):
            n_int = int(n)
        else:
            n_int = int(n[0])
        selected_indices = indices[:n_int]

    return available_count, events[selected_indices], selected_indices

def find_nearest_freq(amp_stim, freq_stim, amp_ffr, freq_ffr):
    """
    Find nearest stim frequency to ffr frequency with largest amplitude
    """
    pairs = []
    used_ffr_indices = set()

    # Sort indices using amps
    sorted_stim_indices = np.argsort(amp_stim)

    for idx in sorted_stim_indices:
        stim_val = freq_stim[idx]
        stim_amp = amp_stim[idx]

        # Find nearest FFR freq
        diffs = np.abs(freq_ffr - stim_val)
        best_idx = np.argmin(diffs)
        min_diff = diffs[best_idx]

        #2 * freq_res = 20 Hz
        if min_diff <= 2 * freq_res:
            if best_idx in used_ffr_indices:
                continue

            used_ffr_indices.add(best_idx)

            pair = {
                'stim_freqs': stim_val,
                'stim_amps': stim_amp,
                'ffr_freqs': freq_ffr[best_idx],
                'ffr_amps': amp_ffr[best_idx],
                'diff': min_diff
            }
            pairs.append(pair)
            print(
                f"Stimulus {stim_val:.1f} Hz (Amp: {stim_amp:.5f}) -> Nearest FFR {freq_ffr[best_idx]:.1f} Hz {amp_ffr[best_idx]} ({min_diff:.5f} Hz)")
        else:
            print(f"For stimulus {stim_val:.1f} Hz there is no available spectral peak in FFR (min. difference {min_diff:.2f} > the theashold)")

    return pairs

def grand_average_to_pdf(evoked, fname,
                         operation, N,
                         page='A4', margins_mm=10.0,
                         amp_scale_min=None, amp_scale_max=None,
                         dpi=150):
    """
    Сохраняет Grand Average (усреднённые ВП) на одной странице PDF
    с автоматически рассчитанным масштабом (мкВ/см) по высоте страницы.

    evoked_or_epochs — объект mne.Evoked (результат mne.grand_average() или epochs.average())
                       или mne.Epochs (тогда усреднится автоматически).
    fname            — имя исходного файла или выходного PDF.
    data             — необязательный массив (n_ch, n_times) в вольтах;
                       если None, данные берутся из evoked_or_epochs.
    title            — подпись в правом колонтитуле (например, условие или группа).
    """


    stem = Path(fname).stem
    tail = stem.split(']_', 1)[-1] if ']_' in stem else stem
    fname_pdf = Path(cfg.output_dir) / f"{tail}_N{N}_{operation}_grand_average.pdf"

    ga_data = np.asarray(evoked.get_data())
    n_ch, n_times = ga_data.shape
    sfreq = evoked.info['sfreq']
    #ch_label = next(iter(evoked.ch_names))
    tmin = evoked.tmin

    page_w_mm, page_h_mm = {'A4': (210.0, 297.0)}[page]
    left_margin_mm = max(margins_mm, 16.0)
    right_margin_mm = max(margins_mm, 28.0)
    top_margin_mm = margins_mm
    bottom_margin_mm = margins_mm
    header_h = 8.0
    footer_h = 14.0

    usable_w_mm = page_w_mm - left_margin_mm - right_margin_mm
    usable_h_mm = page_h_mm - top_margin_mm - bottom_margin_mm - header_h - footer_h

    dur = max((n_times - 1) / sfreq, 1e-6)
    time_scale_mm_s = usable_w_mm / dur
    sec_per_page = dur

    ga_uv = ga_data * 1e6                     # В -> мкВ
    slot_h_mm = usable_h_mm / n_ch
    slot_h_cm = slot_h_mm / 10.0

    ga_min_all = float(np.nanmin(ga_uv))
    ga_max_all = float(np.nanmax(ga_uv))
    peak = max(abs(ga_min_all), abs(ga_max_all), 1e-6)

    amp_scale = (2.0 * peak) / slot_h_cm
    if amp_scale_min is not None:
        amp_scale = max(amp_scale, amp_scale_min)
    if amp_scale_max is not None:
        amp_scale = min(amp_scale, amp_scale_max)
    amp_scale = _nice_round(amp_scale)

    fig = plt.figure(figsize=(page_w_mm / 25.4, page_h_mm / 25.4), dpi=dpi)
    ax = fig.add_axes([
        left_margin_mm / page_w_mm,
        (bottom_margin_mm + footer_h) / page_h_mm,
        usable_w_mm / page_w_mm,
        usable_h_mm / page_h_mm,
    ])

    t = tmin + np.arange(n_times) / sfreq
    t_start = float(t.item(0))
    t_end = float(t.item(-1))

    x_mm = (t - t_start) * time_scale_mm_s
    y_top = n_ch * slot_h_mm

    n_ticks = 10
    grid_step = sec_per_page / n_ticks
    for s in range(n_ticks + 1):
        ax.axvline(s * grid_step * time_scale_mm_s, color='0.85', lw=0.4, zorder=0)
    for k in range(n_ch + 1):
        ax.axhline(k * slot_h_mm, color='0.9', lw=0.4, zorder=0)

    if t_start <= 0.0 <= t_end:
        x_zero_mm = (0.0 - t_start) * time_scale_mm_s
        ax.axvline(x_zero_mm, color='crimson', linestyle='--', lw=1.6, alpha=0.7, zorder=1)

    mm_per_uv = 10.0 / amp_scale
    amp_tick_pos = []
    amp_tick_labels = []

    for k in range(n_ch):
        y0 = (n_ch - 1 - k) * slot_h_mm
        y_zero = y0 + slot_h_mm * 0.5

        ax.axhline(y_zero, color='0.65', linestyle=':', lw=0.5, zorder=1)
        ax.plot(
            x_mm,
            y_zero + ga_uv[k] * mm_per_uv,
            color='k',
            lw=0.6,
            zorder=2,
        )

        ch_min = float(np.nanmin(ga_uv[k]))
        ch_max = float(np.nanmax(ga_uv[k]))
        y_min_mm = y_zero + ch_min * mm_per_uv
        y_max_mm = y_zero + ch_max * mm_per_uv

        ax.axhline(y_min_mm, color='steelblue', linestyle='--', lw=0.45, alpha=0.75, zorder=1)
        ax.axhline(y_max_mm, color='indianred', linestyle='--', lw=0.45, alpha=0.75, zorder=1)

        amp_tick_pos.extend([y_min_mm, y_zero, y_max_mm])
        amp_tick_labels.extend([f'{ch_min:+.1f}', '0', f'{ch_max:+.1f}'])

    ax.set_xlim(0, usable_w_mm)
    xtick_times = [t_start, 0.0, t_end] if (t_start < 0.0 < t_end) else [t_start, t_end]
    xtick_pos_mm = [(ts - t_start) * time_scale_mm_s for ts in xtick_times]
    ax.set_xticks(xtick_pos_mm)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f'{(t_start + x / time_scale_mm_s) * 1000:+.0f}')
    )
    ax.tick_params(axis='x', labelsize=12, pad=3)
    ax.set_xlabel('Время, мс', fontsize=12, labelpad=4)

    ax.set_ylim(0, y_top)
    ax.set_yticks([])
    ax.set_ylabel(ch_label, fontsize=12, labelpad=6, color='0.15')

    zero_ticks = [(pos, lbl) for pos, lbl in zip(amp_tick_pos, amp_tick_labels) if lbl == '0']
    other_ticks = [(pos, lbl) for pos, lbl in zip(amp_tick_pos, amp_tick_labels) if lbl != '0']

    kept_ticks = list(zero_ticks)
    for pos, lbl in sorted(other_ticks):
        if all(abs(pos - k_pos) >= 3.5 for k_pos, _ in kept_ticks):
            kept_ticks.append((pos, lbl))

    kept_ticks.sort()
    ax_right = ax.twinx()
    ax_right.set_ylim(0, y_top)
    ax_right.set_yticks([pos for pos, _ in kept_ticks])
    ax_right.set_yticklabels([lbl for _, lbl in kept_ticks], fontsize=12, color='0.25')
    ax_right.tick_params(axis='y', length=3, width=0.5, pad=3)
    ax_right.set_ylabel('Амплитуда, мкВ', fontsize=12, labelpad=6, color='0.15')

    name2lines = make_name2lines(fname_pdf)

    fig.text(
        left_margin_mm / page_w_mm,
        1 - (top_margin_mm + header_h * 0.5) / page_h_mm,
        name2lines,
        ha='left', va='center',
        multialignment='left',
        fontsize=7, color='0.3',
    )
    fig.text(
        1 - right_margin_mm / page_w_mm,
        1 - (top_margin_mm + header_h * 0.5) / page_h_mm,
        f'Grand Average  |  {t_start*1000:+.0f}…{t_end*1000:+.0f} мс  |  '
        f'{amp_scale:g} мкВ/см,  {time_scale_mm_s:.1f} мм/с',
        ha='right', va='center',
        fontsize=8,
    )

    with PdfPages(fname_pdf) as pdf:
        pdf.savefig(fig)
    plt.close(fig)

    print(f'Saved Grand Average -> {fname_pdf}')

def import_and_epoch(fname, ftype,  ch_name, n_6low, n_7low, label_6, label_7,
                     tmin, tmax, export):

    if cfg.hexagone:
        raw_to_epo, raw_aeg, events, event_dict, eeg_registration = import_raw(fname, tmin, ftype)
    else:
        raw_to_epo, _, events, event_dict, eeg_registration= import_raw(fname, tmin, ftype)

    # Preprocessing 2: Epoching with baseline
    available_6low, available_7low, adjusted_events_6low, adjusted_events_7low, sorted_events = select_events(n_6low, n_7low, label_6, label_7, events, event_dict)

    epochs_6low = mne.Epochs(
            raw_to_epo,
            adjusted_events_6low,
            tmin=tmin,
            tmax=tmax,
            baseline=(tmin, 0 + sound_delay),
            preload=True
    )
    data_6low_clean, epochs_6low_clean, drop_idx_6 = clean_epochs(epochs_6low, tmin)

    if export:
        fname_6low_edf = (cfg.output_dir / f"{cfg.fname_edf.stem}"
                     ).with_suffix('.edf')
        #grand_average = average_epochs(data_6low_clean, tmin)
        #save_ga_in_edf_bare(grand_average, fname_6low_edf, '6low', len(adjusted_events_6low))
        #grand_average_to_pdf(grand_average, fname_6low_edf, '6low', len(adjusted_events_6low))

    epochs_7low = mne.Epochs(
            raw_to_epo,
            adjusted_events_7low,
            tmin=tmin,
            tmax=tmax,
            baseline=(tmin, 0 + sound_delay),
            preload=True
    )
    data_7low_clean, epochs_7low_clean, drop_idx_7 = clean_epochs(epochs_7low, tmin)

    if export:
        fname_7low_edf = (cfg.output_dir / f"{cfg.fname_edf.stem}"
                     ).with_suffix('.edf')
        #grand_average = average_epochs(data_7low_clean, tmin)
        #save_ga_in_edf_bare(grand_average, fname_7low_edf, '7low', len(adjusted_events_7low))
        #grand_average_to_pdf(grand_average, fname_7low_edf, '7low', len(adjusted_events_7low))

    n_ep = len(adjusted_events_6low)
    assert n_ep == len(adjusted_events_7low)
    drop_union = np.union1d(drop_idx_6, drop_idx_7)
    keep_mask = np.ones(n_ep, dtype=bool)
    keep_mask[drop_union] = False

    data_6low = epochs_6low.get_data()
    data_7low = epochs_7low.get_data()
    data_6low_clean = data_6low[keep_mask]
    data_7low_clean = data_7low[keep_mask]

    data_sub = data_6low_clean - data_7low_clean

    epochs_sub = mne.EpochsArray(
            data=data_sub,
            info=info1ch,
            tmin=tmin,
            verbose=False)

    if  cfg.substraction:
        cfg.operation = 'substraction'
        epochs_fin = epochs_sub

    epochs_to_save = mne.Epochs(
            raw_to_epo,
            sorted_events,
            tmin=tmin,
            tmax=tmax,
            baseline=(tmin, 0 + sound_delay),
            preload=True
    )
    _, epochs_clean_for_add, drop_union = clean_epochs(epochs_to_save, tmin)

    if not cfg.substraction:
        cfg.operation = 'addition'
        epochs_fin = epochs_clean_for_add
    """
    if export:
        make_save_epochs_bad_annotations(epochs_to_save, drop_union, cfg.fname_edf)
        epochs_to_pdf(epochs_to_save, cfg.fname_edf)
    """
    if cfg.hexagone:
        return epochs_fin, raw_aeg, [], events, event_dict, eeg_registration
    else:
        return epochs_fin, [], [], events, event_dict, eeg_registration

def import_fif(fname, tmin):
    """
    Import fif file
    """
    pfname = Path(fname)

    raw = mne.io.read_raw_fif(fname)
    raw.load_data()
    if cfg.hexagone:
        raw_aeg = raw.copy().pick([-1])
        raw_ref = raw.copy().pick_channels(cfg.ref_chs)
        raw_ch = raw.copy().pick_channels(cfg.laplacian_chs)
        raw_ch_data = butter_bandpass_filter(raw_ch.get_data())
        raw_ref_data = butter_bandpass_filter(raw_ref.get_data())
        # filter diagnostics
        #print('RMS до:      ', np.sqrt(np.mean(raw_ch.get_data() ** 2, axis=1)) * 1e6, 'мкВ')
        #print('RMS после:   ', np.sqrt(np.mean(raw_ch_data ** 2, axis=1)) * 1e6, 'мкВ')
        #print('max |x| до:  ', np.abs(raw_ch.get_data()).max(axis=1) * 1e6, 'мкВ')
        #print('max |x| после:', np.abs(raw_ch_data).max(axis=1) * 1e6, 'мкВ'

        raw_ch_data_av = np.mean(raw_ch_data, axis =0)
        raw_ch_data_minus_k3 = raw_ch_data_av[np.newaxis, ] - raw_ref_data
        raw_selected  = mne.io.RawArray(raw_ch_data_minus_k3, raw_ref.info)
        raw_selected.set_annotations(raw.annotations)
        operation = f'hex_ref{cfg.ref_chs}'
        cfg.operation = operation
        cfg.fname_edf = Path(f'{pfname.stem}_{operation}.edf')

    return raw, raw_selected, raw_aeg

def import_raw(fname, tmin, ftype):
    """
    Imports and filters data if needed
    """
    if cfg.hexagone:
        if ftype == '.fif':
            assert cfg.hexagone == 1, f"Режим hexagone не активирован, но пытаются загрузить данные для гексагона. Текущее значение: {cfg.hexagone}"
            raw, raw_selected, raw_aeg = import_fif(fname, tmin)
        else:
            assert ftype == '.bdf'
            if cfg.dummy:
                raw = mne.io.read_raw_bdf(
                fname,
                #include=ch_name,
                preload=True,
                verbose=True
                )
            else:
                raw = mne.io.read_raw_bdf(
                fname,
                include=cfg.ch_name,
                preload=True,
                verbose=True
                )
        cfg.operation = 'hex'
        pfname = Path(fname)
        cfg.fname_edf = Path(f'{pfname.stem}_{cfg.operation}.edf')
    else:
        assert cfg.hexagone == 0, f"Режим hexagone активирован, но пытаются загрузить данные не для гексагона. Текущее значение: {cfg.hexagone}"
        raw = mne.io.read_raw_bdf(
            fname,
            include=cfg.ch_name,
            preload=True,
            verbose=True
        )
        filtered_signal = butter_bandpass_filter(raw.copy().get_data())
        raw_f = mne.io.RawArray(filtered_signal, raw.info)
        cfg.operation = 'Cz-ref'
        pfname = Path(fname)
        cfg.fname_edf = Path(f'{pfname.stem}_{cfg.operation}.edf')
        if cfg.raw:
            raw_f.set_eeg_reference(ref_channels=ref_chs, projection=False)
            raw_selected = raw_f.copy().pick_channels(cfg.ch_name)

        else:
            raw_selected = raw_f

    ctime = os.path.getctime(fname)
    creation_time = datetime.fromtimestamp(ctime)
    eeg_registration = creation_time.strftime('%Y-%m-%d %H:%M')
    events, event_dict = mne.events_from_annotations(raw)

    if cfg.hexagone:
        return raw_selected, raw_aeg, events, event_dict, eeg_registration
    else:
        return raw_selected, [], events, event_dict, eeg_registration

def load_raw_bdf(base_path):
    """
    Choose BDF/FIF from base_path.
    Returns file_path or None.
    """
    root = tk.Tk()
    root.withdraw()

    initial_dir = str(base_path)

    file_path_str = filedialog.askopenfilename(
        initialdir=initial_dir,
        title="Choose BDF/FIF file",
        filetypes=[
            ("BrainVision BDF files", "*.bdf"),
            ("MNE FIF files", "*.fif")
        ]
    )

    if not file_path_str:
        print("File selection cancelled")
        return None

    file_path = Path(file_path_str)
    ftype = file_path.suffix.lower()

    s = file_path.stem
    m_subj = re.search(r'S(\d+)', s)

    if m_subj:
        subject = f"S{m_subj.group(1)}"
    else:
        subject = 'S_not_defined'

    if 'preamplifier' in s:
        preamplifier = 'preamplifier'
    else:
        preamplifier = ' '
    if 'short' in s:
        short = 'short'
    else:
        short = ' '
    if 'dummy' in s:
        dummy = 'dummy'
        subject = 'hardware noise'
    else:
        dummy = ' '

    print(f"Loaded: {subject}")
    cfg.output_dir = Path(file_path).parent / 'output'
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    return ftype, subject, preamplifier, dummy, short, file_path

def load_stim(base_path):
    """
    Choose WAV from base_path.
    Returns file_path or None.
    """
    root = tk.Tk()
    root.withdraw()

    initial_dir = str(base_path)

    file_path_str = filedialog.askopenfilename(
        initialdir=initial_dir,
        title="Choose WAV file",
        filetypes=[
            ("Audio ", "*.WAV")
        ]
    )

    if not file_path_str:
        print("File selection cancelled")
        return None

    stim_path = Path(file_path_str)

    return stim_path

def load_stim_hex(base_path, stim_file=None):
    """
    Возвращает путь к WAV-стимулу (если передан явно) или автоматически находит
    WAV-файл в директории base_path.
    """
    if stim_file is not None:
        stim_path = Path(stim_file)
        if stim_path.exists():
            return stim_path

    base_dir = Path(base_path)
    wav_files = sorted(base_dir.glob('*.wav')) + sorted(base_dir.glob('*.WAV'))
    # Убираем дубли на Windows (где glob регистронезависим)
    wav_files = list(dict.fromkeys(wav_files))

    if len(wav_files) == 1:
        return wav_files.item(0) if hasattr(wav_files, 'item') else wav_files[0]

    # Если WAV-файлов в папке несколько или ни одного — открываем диалог выбора
    root = tk.Tk()
    root.withdraw()
    file_path_str = filedialog.askopenfilename(
        initialdir=str(base_dir),
        title="Choose WAV file",
        filetypes=[("Audio WAV", "*.wav *.WAV")],
    )
    root.destroy()

    if not file_path_str:
        print("File selection cancelled")
        return None

    return Path(file_path_str)


def load_raw_hex(fif_file):
    """
    Загружает метаданные для конкретного FIF-файла гексагона без диалогового окна.
    Возвращает кортеж в том же формате, что и load_raw_bdf:
    (ftype, subject, preamplifier, dummy, short, file_path)
    """
    file_path = Path(fif_file)
    if not file_path.exists():
        raise FileNotFoundError(f"FIF файл гексагона не найден: {file_path}")

    ftype = file_path.suffix.lower()
    s = file_path.stem

    m_subj = re.search(r'S(\d+)', s)
    subject = f"S{m_subj.group(1)}" if m_subj else 'S_not_defined'

    preamplifier = 'preamplifier' if 'preamplifier' in s else ' '
    short = 'short' if 'short' in s else ' '

    if 'dummy' in s:
        dummy = 'dummy'
        subject = 'hardware noise'
    else:
        dummy = ' '

    print(f"Loaded hex FIF: {file_path.name} ({subject})")
    cfg.output_dir = file_path.parent / 'output' / getattr(cfg, 'target_node', '') / getattr(cfg, 'mse_band', '')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    return ftype, subject, preamplifier, dummy, short, file_path

def make_save_epochs_bad_annotations(orig_epochs, drop_idx,  fname):
    """
    Annotations for BAD epochs
    """
    sfreq = orig_epochs.info['sfreq']
    drop_set = set(drop_idx)

    ep_dur = orig_epochs.tmax - orig_epochs.tmin

    # Anns
    onsets = []
    durations = []
    descriptions = []

    for i in range(len(orig_epochs)):
        onset = i * ep_dur
        onsets.append(onset)
        durations.append(ep_dur)
        descriptions.append(f'BAD_{i}' if i in drop_set else f'epoch_{i}')

    fname_anns_csv = cfg.output_dir / f"{fname.stem}_N{cfg.N}_epochs_with_bads.csv"
    cfg.fname_anns_csv = fname_anns_csv

    df = pd.DataFrame({'description': [str(d) for d in descriptions]})
    df.to_csv(fname_anns_csv, sep='\t', index_label='epoch', encoding='utf-8')
    print(f'Сохранено {len(df)} записей -> {fname_anns_csv}')

    anns = mne.Annotations(onsets, durations, descriptions)

    data_stacked = np.stack([ep for ep in orig_epochs], axis=0)  # (n_epochs, n_ch, n_times)

    data_raw = data_stacked.reshape(data_stacked.shape[1], data_stacked.shape[0] *
                                    data_stacked.shape[2])  # (n_ch, n_total_samples)

    raw_stacked = mne.io.RawArray(data_raw, orig_epochs.info.copy())
    raw_stacked.set_annotations(anns)

    fname_epo_with_bad = (cfg.output_dir / f"{fname.stem}_N{cfg.N}_epochs_with_bads.edf")
    export_raw(fname_epo_with_bad, raw_stacked, fmt='edf', overwrite=True, verbose=True)
    print(f'BAD annotations saved: {fname}')

def make_inv_stimulus(stimulus):
    return (-1) * stimulus

def make_full_signal(inter_stimulus_interval, sinus, inv_sinus, sin_tone, add_inv,num_repetitions, sample_rate, percent_var_pause):
    """
    Concatenates stimuli with pauses in a full signal
    """
    all_stimuli = []

    # Reset ASTIM: false cycle
    inv = False
    _ = add_triggers(sinus, sin_tone, inv, sample_rate)

    # List of all stimuli : original and inverted
    if add_inv:
        for _ in range(num_repetitions // 2):
            inv = False
            stim_triggers = add_triggers(sinus, sin_tone, inv, sample_rate)
            all_stimuli.append(stim_triggers)

            inv = True
            inv_stim_triggers = add_triggers(inv_sinus, sin_tone, inv, sample_rate)
            all_stimuli.append(inv_stim_triggers)
    else:
        assert(add_inv == 0)
        for _ in range(num_repetitions):
            inv = False
            stim_triggers = add_triggers(sinus,  sin_tone, inv, sample_rate)
            all_stimuli.append(stim_triggers)

    random.shuffle(all_stimuli)

    full_signal = []
    for stim in all_stimuli:
        full_signal.append(stim)
        # Add a pause with a varying length
        t_silence = make_pause(inter_stimulus_interval, sample_rate, percent_var_pause)
        silence = np.zeros_like(t_silence)
        isi = np.column_stack([silence, silence])
        isi = np.int16(isi * 32767)
        full_signal.append(isi)
    full_signal = np.concatenate(full_signal)
    return full_signal

def make_name2lines(fname_pdf):
    """
    Breaks fname_pdf into 2 lines to make in shorter
    """
    name_str = fname_pdf.name
    mid = len(name_str) // 2

    # Ищем ближайшее нижнее подчёркивание около середины строки для аккуратного переноса
    split_idx = name_str.rfind('_', 0, mid + 5)
    if split_idx == -1:
        split_idx = name_str.find('_', mid)

    if split_idx != -1:
        name_2lines = f"{name_str[:split_idx]}\n{name_str[split_idx + 1:]}"
    else:
        name_2lines = f"{name_str[:mid]}\n{name_str[mid:]}"

    return name_2lines

def make_pause(inter_stimulus_interval, sample_rate, p):
    """
    The function makes an interstimulus interval of a varying length (+- 20% of TP)
    """
    percent = inter_stimulus_interval * p
    var = random.randint(-percent, percent)
    pause = inter_stimulus_interval + var

    pause_ms = pause / 1000
    n_samples = int(sample_rate * pause_ms)
    t_silence = np.linspace(0, pause_ms, n_samples, endpoint=False)
    return t_silence

def make_prestim_poststim(tmin):
    """
    Function to make prestim and postim intervals
    """

    prestim_interval = (-tmin  + sound_delay) * fs
    poststim_interval = round((0.05 - sound_delay) * fs)

    return round(prestim_interval), round(poststim_interval)

def make_ramp_window(stimulus_duration, sample_rate, rate, growth_rate):
    """
    The function makes a ramp increase of the stimulus using exp and first 10% of the stim
    growth_rate: coefficient of ramp rate
    """
    stim_ms = stimulus_duration / 1000
    n_samples = int(sample_rate * stim_ms)
    t_stim = np.linspace(0, stim_ms, n_samples, endpoint=False)

    ramp_duration_samples = int(len(t_stim) * rate)
    ramp_window = np.ones_like(t_stim)

    # Exponеntial increase of a stimulus, intense at the beggining
    x = np.linspace(0, 1, ramp_duration_samples)
    exp_ramp = (np.exp(growth_rate * x) - 1) / (np.exp(growth_rate) - 1)
    ramp_window[:ramp_duration_samples] = exp_ramp

    #  Exponеntial decay of a stimulus
    x = np.linspace(0, 1, ramp_duration_samples)
    exp_decay = (np.exp(growth_rate * (1 - x)) - 1) / (np.exp(growth_rate) - 1)
    ramp_window[-ramp_duration_samples:] = exp_decay
    return ramp_window, t_stim

def make_stimulus(t_stim, sin_tone, syllable, add_inv, ramp_window, frequencies, A):
    """
    Function to make and original and inverted sinusoidal signals
    """

    if sin_tone:
        sinus = np.zeros_like(t_stim)
        amplitude_factor = [1.0, 0.7, 0.5, 0.3]
        for i in range(len(frequencies)):
            stimulus = amplitude_factor[i]  * ramp_window * np.sin(2 * np.pi * frequencies[i] * t_stim)
            sinus = sinus + stimulus
        sinus /= np.max(np.abs(sinus))
        sinus = A * sinus
    else:
        sinus = syllable
    if add_inv:
        inv_sinus = make_inv_stimulus(sinus)
    else:
        inv_sinus = []

    return sinus, inv_sinus

def make_stim_epochs(stim_padded, tmin, padding_factor, epochs_ffr):
    """
    Function to make stim epochs for coherence with epochs_ffr
    """
    evoked_stim = mne.EvokedArray(
        # (n_channels, n_samples)
        data=stim_padded[np.newaxis, :],
        info=info_wav,
        tmin=tmin
    )
    evoked_stim_resampled = evoked_stim.resample(fs, npad="auto")
    da_stim = evoked_stim_resampled.get_data()
    n_epochs = len(epochs_ffr)
    e_stim = []
    for n in range(n_epochs):
        e_stim.append(da_stim)

    e_stim_filtered = butter_bandpass_filter(e_stim)

    epochs_stim = mne.EpochsArray(
        data=e_stim_filtered,
        info=info1ch,
        tmin=tmin,
        verbose=False
    )

    return epochs_stim

def plot_GA(grand_avg, to_GA, ax, ts, tmin):
    """plot Grand Average"""
    if to_GA:
        evoked = mne.EvokedArray(
            data=grand_avg,
            info=info,
            tmin=tmin
        )
        grand_avg = evoked
    grand_avg.plot(
        spatial_colors=False,
        gfp=False,
        axes=ax,
        show=False,
        verbose=None
    )
    # Remove text with 'Nave' (или 'N$_{\mathrm{ave}}$')
    for txt in ax.texts[:]:
        if 'Nave' in txt.get_text() or 'N$_{\\mathrm{ave}}' in txt.get_text():
            txt.remove()

    data = grand_avg.get_data()
    max_val = np.max(np.abs(data))
    # Keep the graph away from the edges
    y_limit = max_val * 1.5 * 1e6
    ax.set_ylim(-y_limit, y_limit)
    y_tick_val = round(y_limit, 1)
    ax.set_yticks([-y_tick_val, y_tick_val])

    if cfg.dummy:
        ax.set_ylim(-0.05, 0.05)
        ax.set_yticks([-0.05, 0.05])

    ax.set_xlabel('')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x * 1000):d} ms'))
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', which='major', labelsize=10)
    ax.grid(True, alpha=0.3)

def plot_noise_PSD(ax, fname, spectra_corr, grand_average, fmin, fmax, padding_factor, plot, save_spectra):
    """
    Plot Spectral Amplitude of the FFR
    """
    trimmed_ga = trim_ga(grand_average.get_data(), tmin = 0)

    to_GA = True
    ga_data_padded = zero_padding(trimmed_ga, to_GA, padding_factor)
    evoked = mne.EvokedArray(
        data=ga_data_padded,
        info=info1ch,
        # info=info,
        tmin=0
    )

    psd = evoked.compute_psd(
        method='welch',
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,  # без zero-padding
        n_per_seg=n_per_seg,  # длиннее сегмент → лучше разрешение
        n_overlap=n_overlap,  # 50% перекрытия
        verbose=False
    )

    # Frequency resolution: 10_000 / 1024 ≈ 9.77 Гц

    # Compute Spectral Amplitude
    # Convert PSD into Spectral Amplitude

    #data_psd = psd.get_data()  # V²/Hz
    #data_amplitude = np.sqrt(data_psd).flatten() * 1e6  # muV/√Hz

    psds, freqs = psd.get_data(return_freqs=True)
    psd_mean = psds.mean(axis=(0))

    # Переводим PSD (В²/Гц) в спектральную амплитуду (мкВ/√Гц)
    spec_amp = np.sqrt(np.maximum(psd_mean, 0.0)) * 1e6

    # Plot Spectral Amplitude
    data_slice = spec_amp.reshape(1, -1)
    freq_slice = freqs

    if plot:
        if spectra_corr:
            peaks, _ = find_peaks(
                spec_amp,
                prominence=0.05 * np.max(spec_amp),
                distance=10,
            )
            ax.plot(freqs, spec_amp, color='b', lw=2.0)
            ax.plot(freqs[peaks], spec_amp[peaks], 'bo', markersize=4, zorder=5)

            y_max = float(np.nanmax(data_slice))
            y_top = y_max * 1.25  # увеличенный запас сверху под высокие подписи

            if len(peaks) > 0:
                # Поднимаем линию подписей на 5% выше максимального пика
                label_y = float(np.max(spec_amp[peaks])) * 1.1

                for idx in peaks:
                    freq_val = freqs[idx]

                    ax.plot(
                        [freq_val, freq_val],
                        [0, label_y],
                        color='blue',
                        linestyle='--',
                        lw=0.8,
                        alpha=0.8,
                        zorder=3,
                    )

                    ax.annotate(
                        f'{int(freq_val)}',
                        xy=(freq_val, label_y),
                        xytext=(0, 6),
                        textcoords='offset points',
                        ha='center',
                        va='bottom',
                        fontsize=6,
                        fontweight='bold',
                        color='blue',
                    )

            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g} Hz'))
            ax.tick_params(axis='x', labelsize=8)
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.set_ylabel('uV/√Hz')
            ax.set_ylim(0, y_top)
            label_val = round(y_top, 3)
            ax.set_yticks([0, label_val])
    """
    if save_spectra:
        save_spectra_to_pdf(ax, fname, suffix= 'FFR', dpi=300)
    """
    return data_slice, freq_slice

def plot_mse(ax, fname, mse, N):

    ax.plot(N, mse, color='black', marker='o', markersize=8)
    ax.set_ylabel('MSE', fontsize=12)
    ax.set_yticks([0, 3])

    ax.set_xlabel('N averages', fontsize=8)
    ticks = [0, 200, 400, 600, 800, 1000]
    ax.set_xticks(ticks, labels=[str(t) for t in ticks], fontsize=8)

    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    save_mse_to_jpeg(ax, fname, dpi=300)
    #save_mse_to_pdf(ax, fname, dpi=300)

def plot_spectra_with_freq_vals(ax, spectra_corr,  y_top, freq_slice, data_slice):
    """
    Plots spectra with frequency labels
    """
    delta_f = freq_slice[1] - freq_slice[0]

    distance_bins = max(1, int(np.ceil(cfg.min_freq_gap / delta_f)))

    peaks_idx, _ = find_peaks(data_slice, distance=distance_bins, prominence=None)

    sorted_order = np.argsort(data_slice[peaks_idx])[::-1]
    top_peaks_indices = peaks_idx[sorted_order[:cfg.n_peaks]]

    sort_by_freq_order = np.argsort(freq_slice[top_peaks_indices])
    final_peaks_to_plot = top_peaks_indices[sort_by_freq_order]

    y_max = max(data_slice)
    y_top = y_max * 1.1
    amp_to_corr = []
    freq_to_corr = []
    for i, idx in enumerate(final_peaks_to_plot):
        freq_val = freq_slice[idx]
        freq_display = np.round(freq_val)
        freq_to_corr.append(freq_display)

        amp_val = data_slice[idx]
        amp_to_corr.append(amp_val)
        if cfg.dummy:
            spectra_corr = 0
        if spectra_corr:
            ax.axvline(
            x=freq_val,
            alpha=0.8,
            label=f'{i + 1}: {freq_display} Hz',
            linewidth=1.0,
            linestyle='--'
            )

            ax.text(
            x=freq_val,
            y=y_top,
            s=f'{i + 1}',
            ha='center',
            va='bottom',
            fontsize=6,
            color='blue'
            )

        ax.set_xlabel('Frequency (Hz)', fontsize=10)
        ax.legend(fontsize=8, loc='best')
        ax.set_xlabel('Stimulus Spectra, Hz', fontsize=10, loc='left')
        ax.legend(fontsize=6)
        ax.set_xlabel('Hz', loc='right', fontsize=10)
        ax.set_yticks([])
        ax.set_ylim(0, y_top)
        label_val = round(y_top, 3)
        ax.set_yticks([0, label_val])
        if cfg.dummy:
            ax.set_ylim(0, 2e-4)
            ax.set_yticks([0, 2e-4])
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=10)

    return amp_to_corr, freq_to_corr

def plot_stim(stimulus, ax, tmin, tmax, ts):
    """Plot stim"""
    data = stimulus.copy()
    data_stim = data[:, 0]

    # Adjust stim to the timing of ffr epoch
    stim_duration_samples = ts * fs_wav
    n_zeros_front = int(-tmin * fs_wav)
    # more points to be consistent with epochs_ffr
    n_zeros_back = int(tmax * fs_wav - stim_duration_samples + 4)

    data_stim_padded = np.concatenate([
        np.zeros(n_zeros_front),
        data_stim[:int(stim_duration_samples)],
        np.zeros(n_zeros_back)
    ])
    n_points = data_stim_padded.shape[0]
    times_stim = np.linspace(tmin, tmax, n_points, endpoint=False)

    ax.plot(times_stim, data_stim_padded, color='green', linewidth=1.5, )
    ax.set_xlim(tmin, tmax)
    ax.set_yticks([])
    ax.set_ylabel('')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x * 1000):d} ms'))
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', which='major', labelsize=10)
    ax.grid(True, alpha=0.3)

    return data_stim_padded

def plot_stim_PSD_bk(ax, fname, spectra_corr, stimulus, sinus_tone, frequencies, fmin, fmax, padding_factor, plot, save_spectra):
    """
    Plot Spectral Amplitude of the stimulus
    """
    if sinus_tone:
        data_stim = stimulus
    else:
        data_stim = stimulus[:, 0]

    to_GA = False
    data_stim_padded = zero_padding(data_stim, to_GA, padding_factor)

    evoked_stim = mne.EvokedArray(
        data=np.transpose(data_stim_padded),
        info=info_wav,
        tmin=0
    )
    evoked_stim_resampled = evoked_stim.resample(fs, npad="auto")

    psd = evoked_stim_resampled.compute_psd(
        method='welch',
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        n_per_seg=n_per_seg,
        n_overlap=n_overlap,
        verbose=False
    )
    # Frequency resolution: 10_000 / 1024 ≈ 9.77 Гц

    data_psd = psd.get_data()
    data_amplitude = np.sqrt(data_psd).flatten()
    freqs_data = round(psd.freqs)

    y_max = data_amplitude.max()
    y_top = y_max * 1.50  # 50%
    y_bottom = 0

    if plot:
        ax.plot(freqs_data, data_amplitude, 'g-', linewidth=1.5)
        ax.set_ylim(y_bottom, y_top)

        if sinus_tone:
            colors = ['magenta', 'orange', 'blue', 'green']
            for idx, frequency in enumerate(frequencies):
                ax.axvline(
                x=frequency,
                alpha=0.3,
                color=colors[idx % len(colors)],
                label=f'F{idx}: {frequency} H',
                linewidth=2.5
                )
            ax.legend()
            plt.show()

            return []

    if not cfg.dummy:
        amps_stim_to_corr, freqs_stim_to_corr = plot_spectra_with_freq_vals(ax, spectra_corr, y_top,  freqs_data, data_amplitude)
        ax.set_yticks([])
        return data_amplitude, freqs_data, freqs_stim_to_corr
    else:
        return data_amplitude, freqs_data, []


def plot_stim_PSD(ax, fname, spectra_corr, stimulus, sinus_tone, frequencies, fmin, fmax, padding_factor, plot, save_spectra):
    """
    Plot Spectral Amplitude of the stimulus
    """

    if sinus_tone:
        data_stim = stimulus
    else:
        data_stim = stimulus[:, 0]

    to_GA = False
    data_stim_padded = zero_padding(data_stim, to_GA, padding_factor)

    evoked_stim = mne.EvokedArray(
        data=np.transpose(data_stim_padded),
        info=info_wav,
        tmin=0
    )
    evoked_stim_resampled = evoked_stim.resample(fs, npad="auto")

    spectrum = evoked_stim_resampled.compute_psd(
        method='welch',
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        n_per_seg=n_per_seg,
        n_overlap=n_overlap,
        verbose=False
    )
    # Frequency resolution: 10_000 / 1024 ≈ 9.77 Гц

    psds, freqs = spectrum.get_data(return_freqs=True)
    psd_mean = psds.mean(axis= (0))

    # Переводим PSD (В²/Гц) в спектральную амплитуду (мкВ/√Гц)
    spec_amp = np.sqrt(np.maximum(psd_mean, 0.0))

    if plot:
        peaks, _ = find_peaks(
            spec_amp,
            prominence=0.05 * np.max(spec_amp),
            distance=10,
        )
        ax.plot(freqs, spec_amp, color='green', lw=2.0)
        ax.plot(freqs[peaks], spec_amp[peaks], 'go', markersize=4, zorder=5)

        y_max = float(np.nanmax(spec_amp))

        if len(peaks) > 0:
            # Единый уровень по Y для всех подписей — уровень максимального пика
            label_y = float(np.max(spec_amp[peaks])) * 1.1

            for idx in peaks:
                freq_val = freqs[idx]

                # Вертикальный пунктир от уровня максимального пика до оси X (y = 0)
                ax.plot(
                    [freq_val, freq_val],
                    [0, label_y],
                    color='green',
                    linestyle='--',
                    lw=0.8,
                    alpha=0.8,
                    zorder=3,
                )

                # Подпись частоты на одном горизонтальном уровне (label_y)
                ax.annotate(
                    f'{int(freq_val)}',
                    xy=(freq_val, label_y),
                    xytext=(0, 4),
                    textcoords='offset points',
                    ha='center',
                    va='top',
                    fontsize=6,
                    fontweight='bold',
                    color='green',
                )
        ax.set_xlabel('')
        ax.set_yticks([])
        ax.set_ylabel('')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g} Hz'))
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(True, linestyle=':', alpha=0.6)
    """
    if save_spectra:
        save_spectra_to_pdf(ax, fname, suffix= 'STIM_WAV', dpi=300)
    """
    return spec_amp, freqs, []

def plot_stim_PSD_AEG(ax, fname, raw, events, event_dict, plot, save_spectra):
    """
    Plot Spectral Amplitude of the stimulus
    """
    raw_aeg = raw.copy().pick(cfg.aeg_ch)

    event_6_id = event_dict[cfg.LABEL_6_FIF]
    event_7_id = event_dict[cfg.LABEL_7_FIF]

    target_event_id = {
    cfg.LABEL_6_FIF: event_6_id,
    cfg.LABEL_7_FIF: event_7_id,
    }

    epochs = mne.Epochs(
        raw_aeg,
        events=events,
        event_id=target_event_id,
        tmin=cfg.tmin / 1000,
        tmax=cfg.tmax / 1000,
        baseline=None,
        preload=True,
    )

    spectrum = epochs.compute_psd(
        method='welch',
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        n_fft=cfg.n_fft,
        n_per_seg=cfg.n_per_seg,
        n_overlap=cfg.n_overlap,
        verbose=False
    )

    psds, freqs = spectrum.get_data(return_freqs=True)
    psd_mean = psds.mean(axis= (0, 1))

    # Переводим PSD (В²/Гц) в спектральную амплитуду (мкВ/√Гц)
    #spec_amp = np.sqrt(np.maximum(psd_mean, 0.0)) * 1e6
    spec_amp = np.sqrt(np.maximum(psd_mean, 0.0))
    if plot:
        if cfg.hexagone:
            fig, ax = plt.subplots(figsize=(6, 12))
            color = "black"
        else:
            color = 'green'

        peaks, _ = find_peaks(
            spec_amp,
            prominence=0.05 * np.max(spec_amp),
            distance=10,
        )
        ax.plot(freqs, spec_amp, color=color, lw=2.0)
        ax.plot(freqs[peaks], spec_amp[peaks], 'go', markersize=4, zorder=5)

        if len(peaks) > 0:
            # Единый уровень по Y для всех подписей — уровень максимального пика
            label_y = float(np.max(spec_amp[peaks])) * 1.1

            for idx in peaks:
                freq_val = freqs[idx]

                # Вертикальный пунктир от уровня максимального пика до оси X (y = 0)
                ax.plot(
                    [freq_val, freq_val],
                    [0, label_y],
                    color='green',
                    linestyle='--',
                    lw=0.8,
                    alpha=0.8,
                    zorder=3,
                )

                # Подпись частоты на одном горизонтальном уровне (label_y)
                ax.annotate(
                    f'{int(freq_val)}',
                    xy=(freq_val, label_y),
                    xytext=(0, 6),
                    textcoords='offset points',
                    ha='center',
                    va='top',
                    fontsize=6,
                    fontweight='bold',
                    color='green',
                )
        if cfg.hexagone:
            ax.set_title('Stimulus spectra AEG', fontsize=12)
        else:
            ax.set_title('Stimulus spectra WAV', fontsize=12)
        ax.set_title('Stimulus spectra', fontsize=12)
        ax.set_xlabel('')
        ax.set_yticks([])
        ax.set_ylabel('')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g} Hz'))
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
    """
    if save_spectra:
        save_spectra_to_pdf(ax, fname, suffix= 'STIM_AEG', dpi=300)
    """
    return spec_amp, freqs

def plot_waveform_correlation(ax, r, p_val, N):
    """
    Plot correleation of stim and response in the time domain
    """
    if p_val < 0.05:
        # p-val is significant
        ax.plot(N, r, color='green', marker='o', markersize=10)
    else:
        ax.plot(N, r, color='red', marker='o', markersize=10)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10,
               label='R significant, p-val<0.05'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='R insignificant'),
    ]
    ax.legend(handles=legend_elements, loc='best')
    ax.set_ylabel('R value', fontsize=12)
    ax.set_yticks([0, 0.1, 0.3, 0.5, 0.7])
    ax.set_xlabel('N averages', fontsize=8)
    ticks = [0, 250, 500, 1000, 2000, 3000, 4000]
    ax.set_xticks(ticks, labels=[str(t) for t in ticks], fontsize=8)

    ax.grid(True, which='both', linestyle='--', alpha=0.5)

def plot_snr(ax, snr, N):
    """
    Plot snr in the time interval of formant transition [19 - 44 ms]
    """
    ax.plot(N, snr, color='brown', marker='o', markersize=10)
    ax.set_xlabel('N averages', fontsize=8)
    ax.set_ylabel('SNR', fontsize=12)
    ax.set_xticks([0,  500, 1000, 2000, 3000, 4000])
    ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(axis='both', labelsize=8)

    ax.grid(True, which='both', linestyle='--', alpha=0.5)

def prepare_stim_resp_arrays(resp, stim, tmin):
    """
    Function makes arrays of stim and responses for waveform correlation
    """

    if cfg.filter_stim:
        stim_raw= mne.io.RawArray(stim[np.newaxis, :, 0], cfg.info_wav)
        #When performing stimulus-to-response correlations,
        #the stimulus is low-pass filtered to remove the high frequencies
        #that are not present in the response - Skoe 2010
        stim_obj = stim_raw.copy().filter(l_freq=None, h_freq=1500, fir_design='firwin')
    else:
        stim_channel = stim[:, 0]
        stim_channel = stim_channel[np.newaxis,:]
        stim_obj = mne.io.RawArray(stim_channel, info_wav)

    stim_resample = stim_obj.resample(sfreq=fs)

    stim_formant_transition = stim_resample.get_data()[:,int(-tmin + cfg.start_transition_stim * fs):int(-tmin + cfg.end_transition_stim * fs)]
    stim_flat = stim_formant_transition.flatten()  # (N_stim,)

    start_transition_resp = cfg.start_transition_stim + sound_delay
    end_transition_resp = cfg.end_transition_stim + sound_delay
    resp_formant_transition = resp[:,  int(-tmin + start_transition_resp * fs): int(-tmin + end_transition_resp * fs)]
    resp_flat = resp_formant_transition.flatten()  # (N_resp,)

    n_stim = len(stim_flat)
    n_resp = len(resp_flat)

    return n_stim, stim_flat, n_resp, resp_flat

def process_plot_filt(axes, N, fname_stim, fname_data, ftype, ch_name, base_path, n_6low, n_7low,
                      label_6, label_7, preamplifier, dummy, ts, tmin, tmax,  AMP_THRESHOLD,
                                                                                 TREND_THRESHOLD, DIFF_THRESHOLD,
                      padding_factor):

    # Preprocessing 1: Import Raw
    if cfg.hexagone:
        epochs, raw_aeg, bad_indices, events, event_dict, eeg_registration = import_and_epoch(fname_data, ftype, ch_name,
                                                                                 n_6low, n_7low, label_6, label_7,
                                                                                 tmin, tmax, export=1)
    else:
        epochs, _, bad_indices, events, event_dict, eeg_registration = import_and_epoch(fname_data, ftype, ch_name,
                                                                                 n_6low, n_7low, label_6, label_7,
                                                                                 tmin, tmax, export=1)
    #sampl_freq_stim, stimulus = wavfile.read(fname_stim)

    #stimulus_corr = trim_stim(stimulus, ts, sampl_freq_stim)

    # 1st row, 1st col — Stimulus
    ax1 = axes[0, 0]
    #stim_padded = plot_stim(stimulus_corr, ax1, tmin, tmax, ts)

    ax1.set_title('Stimulus waveform', fontsize=12)

    # 1st row, 2d col — Spectral Amplitude of the Stimulus
    ax2 = axes[0, 1]
    """
    sin_tone = False
    spectra_corr = 1

    plot = 0
    _, _, _ = plot_stim_PSD(ax2, cfg.fname_edf, spectra_corr, stimulus_corr, sin_tone, [], cfg.fmin, cfg.fmax,
                            padding_factor, plot, save_spectra=1)
    if cfg.hexagone:
        plot = 0
        _, _ = plot_stim_PSD_AEG(ax2, cfg.fname_edf, raw_aeg, events, event_dict, plot, save_spectra=1) 
    ax2.set_title(f'Stimulus spectra', fontsize=12)

    # 2d row, 1st col — Grand Average FFR
    """
    ax3 = axes[1, 0]
    """
    noise = False
    grand_average, epochs_ffr, snr = compute_GA(epochs, tmin)

    to_GA = False
    plot_GA(grand_average, to_GA, ax3, ts, tmin)
    ax3.set_title(f'{ch_label}: FFR averaged ', fontsize=12)

    # 2d row, 2d col — Spectral Amplitude FFR + Noise
    """
    ax4 = axes[1, 1]
    """
    spectra_corr = 1
    _, _ = plot_noise_PSD(ax4, cfg.fname_edf, spectra_corr, grand_average, cfg.fmin, cfg.fmax, padding_factor, plot, save_spectra=1)
    ax4.set_title(f' {ch_label}: FFR Spectra', fontsize=12)
    """
    ax5 = axes[2, 0]
    ax6 = axes[2, 1]

    step = cfg.step
    averages = np.arange(cfg.start, N, step)

    if cfg.mse:
        #psds_stim, _, _ = plot_stim_PSD(ax2, cfg.fname_edf, 0, stimulus_corr, sin_tone, [], cfg.fmin, cfg.fmax,
        #                                32, plot=0, save_spectra=0)
        plot = 0
        psds_stim, _ = plot_stim_PSD_AEG(ax2, cfg.fname_edf, raw_aeg, events, event_dict, plot, save_spectra=0)
    for n in averages:
        n_6low_, n_7low_ = [n // 2], [n // 2]
        if cfg.hexagone:
            epochs, raw_aeg, bad_indices, events, event_dict, eeg_registration = import_and_epoch(fname_data, ftype,
                                                                                     ch_name,
                                                                                     n_6low_, n_7low_,
                                                                                     label_6, label_7,
                                                                                     tmin, tmax, export=0)
        else:
            epochs, _, bad_indices, events, event_dict, eeg_registration = import_and_epoch(fname_data, ftype,
                                                                                     ch_name,
                                                                                     n_6low_, n_7low_,
                                                                                     label_6, label_7,
                                                                                     tmin, tmax, export=0)
        grand_average, epochs_ffr, snr = compute_GA(epochs, tmin)
        #r, p_val = waveform_correlation(stimulus_corr, grand_average, n, tmin, tmax)
        #plot_waveform_correlation(ax5, r, p_val, n)
        if cfg.mse:
            psds_ffr, freqs_ffr = plot_noise_PSD(ax4, cfg.fname_edf,0, grand_average, cfg.fmin, cfg.fmax, 32, plot=0, save_spectra=0)
            mse = compute_mse(psds_ffr, psds_stim, n_avg=n)
            plot_mse(ax6, cfg.fname_edf, mse, n)
        else:
            plot_snr(ax6, snr, n)

    #ax5.set_title(f'Сorrelation: {ch_label} vs Stim', fontsize=12)
    if cfg.mse:
        ax6.set_title(f'MSE: {ch_label} vs Stim ({cfg.fmin:g}–{cfg.fmax:g}Hz)', fontsize=12)
    else:
        ax6.set_title(f'Signal to Noise Ratio', fontsize=12)

    return bad_indices, events, event_dict, len(epochs_ffr), eeg_registration

def save_edf(fname, container, tmin):
    """
    Save Raw to EDF with annotations.
    If `epochs` is provided, also save the Epochs object as -epo.fif.
    """
    p = Path(fname)

    # 1. Raw --> edf
    p = Path(fname)
    output_dir = cfg.output_dir
    pfname = Path(fname)
    fname_edf = output_dir / f"{pfname.stem}.edf"

    export_raw(fname_edf, container, fmt='edf',
               overwrite=True, verbose=True)
    print(f' Saved successfully {fname_edf}')

def save_ga_in_edf(grand_average, fname):
    # Convert into Raw
    raw_conv = mne.io.RawArray(grand_average.data, grand_average.info)
    raw_conv.set_annotations(None)
    # Save as  EDF
    raw_conv.export(
    fname=fname,
    fmt='edf',
    overwrite=True
    )
    print(f"Data are successfully saved in : {fname}")


def save_ga_in_edf_bare(grand_average, fname, operation, N):
    """
    Grand average in EDF.
    """
    fname = str(fname)
    data = grand_average.data * 1e6          # В -> мкВ
    ch_names = grand_average.ch_names
    sfreq = float(grand_average.info['sfreq'])

    #TODO for BDF
    def fit_range(lo, hi):
        """Округляет до 6 знаков (влезает в 8 символов EDF+) и даёт запас 1%."""
        span = hi - lo if hi > lo else 1.0   # защита от плоского канала
        return round(lo - 0.01 * span, 6), round(hi + 0.01 * span, 6)

    now = datetime.now()

    header = highlevel.make_header(
        patientname='grand_average',
        sex='X',
        equipment='MNE',
        startdate=datetime(now.year, now.month, now.day,
                        now.hour, now.minute, now.second),
        technician='',
        recording_additional='',
    )

    signal_headers = []
    for i, ch in enumerate(ch_names):
        pmin, pmax = fit_range(float(data[i].min()), float(data[i].max()))
        signal_headers.append(highlevel.make_signal_header(
            ch,
            sample_frequency=sfreq,
            physical_min=pmin,
            physical_max=pmax,
            dimension='uV'))
    pfname = Path(fname)
    fname_edf = pfname.with_name(f'{pfname.stem}_N{N}_{operation}_grand_average').with_suffix('.edf')
    highlevel.write_edf(str(fname_edf), signals=[data], signal_headers=signal_headers,
                        header=header, digital=False)
    print(f'Сохранено без аннотаций: {fname_edf}')

def save_signal_plot(signal, filename, frequency, stimulus_duration, inter_stimulus_interval, num_repetitions):
    """
    An auxiliary function plots the stimulus
    """

    plt.rcParams.update({
        'font.size': 20,
        'axes.titlesize': 20,
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 20,
        'figure.titlesize': 22
    })

    # Plot for the left and right channels
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(40, 12))

    # Left channel (with the stimulus)
    # Plot first 1 sec
    ax1.plot(signal[:44000, 0], color='blue', linewidth=1)
    ax1.set_title('Left channel')
    ax1.set_ylabel('Amplitude: stim=np.int16(stim * 32767) ')
    ax1.grid(True)
    ax1.set_ylim(-35000, 35000)  # Фиксированный масштаб для левого подграфика

    # Right channel (with the triggers)
    # Plot first 1 sec
    ax2.plot(signal[:44000, 1], color='red', linewidth=1)
    ax2.set_title('Right channel')
    ax2.set_xlabel('Samples (K)')
    ax2.grid(True)
    ax2.set_ylim(-35000, 35000)  # Фиксированный масштаб для правого подграфика

    fig.suptitle(
        f'{frequency} Hz, TS {stimulus_duration}ms, TP {inter_stimulus_interval}ms,{num_repetitions} repetitions',
        fontsize=22, fontweight='bold')

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def save_pdf(fig, fname_stim, stim_type, fpath_data, ch_name, preamplifier, subject,
             n_6low, n_7low, label_6, label_7, n_epochs_clean, N, TS, TP, eeg_registration, events, event_dict):

    output_dir = cfg.output_dir

    # 1. Prepare data
    available_6low, available_7low, _, _, _= select_events(n_6low, n_7low, label_6, label_7, events, event_dict)
    total_n = available_6low + available_7low

    wav = Path(fname_stim).name
    bdf = Path(fpath_data).name

    wav_triggers = count_wav_triggers_optimized(fname_stim)

    trigger_rows = []
    grand_total = 0

    for key, data in wav_triggers.items():
        count = data.get('count', 0)
        if '_low' in key or 'low' in key:
            trigger_rows.append((f"'{key}'", int(count)))
            grand_total += count
    trigger_rows.append(("Total N", int(grand_total)))
    stimuli_str = ", ".join([f"{key} {value}" for key, value in trigger_rows])

    min_jitter, max_jitter, mean_stim, std_stim, mean_pause, std_pause = time_jitter(events, fname_stim)

    if cfg.substraction:
        n_epochs_clean_corr = 2 * n_epochs_clean
    else:
        n_epochs_clean_corr = n_epochs_clean

    report_data = {
        "Data": [
            ("Data file", bdf),
            ("Date of EEG recording", eeg_registration),
            ("Total number of events", f'6low {available_6low}, 7low {available_7low}, Total {total_n}'),
            ("Number of epochs in analysis", f'6low , 7low , Total {n_epochs_clean}'),
            ("Channel name", f"{ch_label}, GND, ref = {cfg.ref_chs}"),
            ("Mean event time jitter", f'Minimum time jitter {min_jitter} ms, maximum time jitter, ms {max_jitter}  ms'),
            ("Stimulus latency (M +- STD)", f'{int(mean_stim)} +- {int(std_stim)} ms'),
            ("Pause (M +- STD)", f' {int(mean_pause)} +- {int(std_pause)} ms'),
        ],
        "Equipment and software": [
            ("EEG Amplifier", "NVX136"),
            ("Audio stimulator", "AStim"),
            ("Earphones", "Anti-radiation 3.5mm Air Acoustic Tube Earpiece Headset"),
            # ("Earphones", "Nicolet Reusable Tubal Insert Phones 300 Ohm (or TIP300)"),
            ("Audio delay", "0,76 ms"),
            # ("Preamplifier", "MNSENS-ACP, Gain 500, 16.....3000 Hz"),
            ("EEG recording software", "NeoRec 1.6"),
            ("Report generator", "Project FFR 1 https://github.com/asmyasikova83/Frequency_Following_Response_Astim/tree/main")
        ],
        "Stimulus": [
            ("Stimulus file", wav),
            ("Stimuli", f'{stimuli_str}'),
            ("Stimulus latency", f"{TS} ms"),
            ("Pause latency", f"{TP} ms"),
        ],
        "Processing": [
            ("Operation", cfg.operation),
            ("Number of averages", n_epochs_clean_corr),
            ("Filtering", f"Butterworth {cfg.fmin} - {cfg.fmax} Hz, order {cfg.order}")
        ]
    }
    band_val = getattr(cfg, 'band', None)
    band_str = f"{cfg.band}_" if getattr(cfg, 'band', None) else ""
    output_filename = f'FFR_{stim_type}_{subject}_{preamplifier}_hex_{cfg.hexagone}_{band_str}{cfg.operation}_{ch_label}_N{N}_report.pdf'
    output_path = os.path.join(output_dir, output_filename)

    temp_table_pdf = os.path.join(output_dir, "temp_table_page.pdf")
    temp_plot_pdf = os.path.join(output_dir, "temp_plot_page.pdf")

    try:
        # ==========================================
        # Synchronize general settings
        # ==========================================
        page_width, page_height = landscape(A4)
        left_margin = 0.5 * inch
        right_margin = 0.5 * inch
        top_margin = 0.4 * inch
        bottom_margin = 0.4 * inch

        usable_width = page_width - left_margin - right_margin
        pad_inches_val = 0.3

        target_width_inches = (usable_width / 72.0) + (2 * pad_inches_val)
        target_height_inches = page_height / 72.0

        # ==========================================
        # PDF: 1 page (TABLE)
        # ==========================================
        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(
            temp_table_pdf,
            pagesize=landscape(A4),
            leftMargin=left_margin,
            rightMargin=right_margin,
            topMargin=top_margin,
            bottomMargin=bottom_margin,
        )
        elements = []

        title_style = styles['Heading1']
        title_style.alignment = 1
        title_style.fontSize = 14
        elements.append(Paragraph("Frequency Following Response /FFR/ Report", title_style))

        company_style = title_style.clone('CompanyStyle')
        company_style.fontSize = 10
        company_style.alignment = 1
        elements.append(Paragraph("Medical Computer Systems Ltd.", company_style))
        elements.append(Spacer(1, 0.2 * inch))

        date_now = datetime.now().strftime("%Y-%m-%d")

        info_block_data = [
            ["Subject", subject],
            ["Report Date", date_now],
        ]
        col_width_info = [0.4 * usable_width, 0.6 * usable_width]

        info_table = Table(info_block_data, colWidths=col_width_info)
        info_ts = TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('LEADING', (0, 0), (-1, -1), 11),
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('GRID', (0, 0), (-1, -1), 0.3, colors.black),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ])
        info_table.setStyle(info_ts)
        elements.append(info_table)
        elements.append(Spacer(1, 0.1 * inch))

        section_col_widths = [0.4 * usable_width, 0.6 * usable_width]
        for section_title, rows in report_data.items():
            section_table = create_section_table(
                header_text=section_title,
                rows_data=rows,
                styles=styles,
                colWidths=section_col_widths
            )
            elements.append(section_table)
            elements.append(Spacer(1, 0.1 * inch))  # Уменьшен отступ

        doc.build(elements)

        # ==========================================
        # PDF: 2 page (PLOT)
        # ==========================================

        header_parts = [p for p in (band_val, cfg.operation) if p]
        header_text = " | ".join(header_parts)

        fig.set_size_inches(target_width_inches, target_height_inches)

        if header_text:
            fig.suptitle(
                header_text,
                x=0.04,
                y=0.99,
                ha='left',
                va='top',
                fontsize=10,
                color='grey',
            )

        fig.savefig(
            temp_plot_pdf,
            dpi=300,
            bbox_inches='tight',
            pad_inches=pad_inches_val,
            facecolor='white',
            edgecolor='none',
            format='pdf'
        )

        plt.close(fig)
        # ==========================================
        # Merge 1 + 2 PDFs
        # ==========================================
        writer = PdfWriter()
        reader_table = PdfReader(temp_table_pdf)
        writer.append_pages_from_reader(reader_table)

        reader_plots = PdfReader(temp_plot_pdf)
        writer.append_pages_from_reader(reader_plots)

        with open(output_path, "wb") as out:
            writer.write(out)

        print(f"Report created: {output_path}")

    finally:
        for temp_file in [temp_table_pdf, temp_plot_pdf]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    os.startfile(output_path)

def save_wav_output(base_name, dir, full_signal, sample_rate, frequencies, stimulus_duration, inter_stimulus_interval, num_repetitions):
    """
    Function to save full_signal, pic
    """
    wav_filename = f'{base_name}.wav'
    png_filename = f'{base_name}.png'

    wav_path = os.path.join(dir, wav_filename)
    png_path = os.path.join(dir, png_filename)

    save_signal_plot(full_signal, png_path, frequencies, stimulus_duration, inter_stimulus_interval, num_repetitions)

    write(wav_path, sample_rate, full_signal)
    print(f"WAV‑file created: {wav_path}")
    print(f"Plot of the signal saved: {png_path}")

def select_events(n_6low, n_7low,  label_6, label_7, events, event_dict):
        """
        Preprocessing: pick events
        """

        available_6low, selected_events_6low, selected_indices_6low = extract_n_events(
        events,
        event_dict,
        label=label_6,
        n=n_6low,
        random_selection=False
        )
        available_7low, selected_events_7low, selected_indices_7low = extract_n_events(
        events,
        event_dict,
        label=label_7,
        n=n_7low,
        random_selection=False
        )
        if len(selected_events_6low) != len(selected_indices_7low):
            print('-----len(selected_events_6low) != len(selected_indices_7low), take lower N', available_6low, available_7low)

        sorted_indices = np.argsort(selected_events_6low[:, 0])
        adjusted_events_6low = selected_events_6low[sorted_indices]
        sorted_indices = np.argsort(selected_events_7low[:, 0])
        adjusted_events_7low = selected_events_7low[sorted_indices]

        combined_events = np.concatenate([adjusted_events_6low, adjusted_events_7low])
        # Derive indices according to the first col (times)
        sorted_indices = np.argsort(combined_events[:, 0])
        sorted_events = combined_events[sorted_indices]
        #TEST sin TODO
        #sorted_events = selected_events_6low
        #available_7low = []

        return available_6low, available_7low, adjusted_events_6low, adjusted_events_7low, sorted_events

def show_progress(steps, delay, width=20):
    """
    Visualize the string
    """
    print('Parsed the args, starting... ', end='', flush=True)
    for _ in range(steps):
        print('.', end='', flush=True)
        time.sleep(delay)
    print('Done!')

def save_mse_to_jpeg(ax, fname, dpi=300, quality=95):
    """
    Copies the already drawn MSE plot (lines, ticks, labels, and grid)
    from the ax subplot and saves it to a JPEG half the size of an A4 page (210 x 148.5 mm).
    """
    stem = Path(fname).stem
    tail = stem.split(']_', 1)[-1] if ']_' in stem else stem
    fname_jpeg = Path(cfg.output_dir) / f"{tail}_{cfg.operation}_mse.jpg"
    fname_jpeg.parent.mkdir(parents=True, exist_ok=True)

    # Half of A4 (width 210 mm, height 148.5 mm)
    fig_half_a4, ax_jpeg = plt.subplots(figsize=(210.0 / 25.4, 148.5 / 25.4), dpi=dpi)

    # Copy plotted lines
    for line in ax.get_lines():
        ax_jpeg.plot(
            line.get_xdata(),
            line.get_ydata(),
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            marker=line.get_marker(),
            markersize=line.get_markersize(),
            alpha=line.get_alpha(),
            zorder=line.get_zorder(),
        )

    ax_jpeg.set_xlim(ax.get_xlim())
    ax_jpeg.set_ylim(ax.get_ylim())
    ax_jpeg.set_xticks(ax.get_xticks())
    ax_jpeg.set_yticks(ax.get_yticks())
    ax_jpeg.set_xlabel(ax.get_xlabel(), fontsize=11)
    ax_jpeg.set_ylabel(ax.get_ylabel(), fontsize=11)
    ax_jpeg.tick_params(axis='both', which='both', labelsize=10)

    line1 = f"{cfg.target_node} {cfg.operation} MSE (Фильтр: {cfg.fmin:g}–{cfg.fmax:g}Hz)"
    line2 = f"{tail}"
    ax_jpeg.set_title(line1, loc='right', fontsize=10, pad=18)
    ax_jpeg.set_title(line2, loc='left', fontsize=10, pad=6)
    ax_jpeg.grid(True, which='both', linestyle='--', alpha=0.5)

    fig_half_a4.tight_layout()
    fig_half_a4.savefig(
        fname_jpeg,
        format='jpeg',
        dpi=dpi,
        facecolor='white',
        pil_kwargs={'quality': quality},
    )
    plt.close(fig_half_a4)
    print(f'Saved MSE -> {fname_jpeg}')


def save_mse_to_pdf(ax, fname, dpi=300):
    """
    Copies the already drawn MSE plot (lines, ticks, labels, and grid)
    from the ax subplot and saves it to a PDF half the size of an A4 page (210 x 148.5 mm).
    """
    stem = Path(fname).stem
    tail = stem.split(']_', 1)[-1] if ']_' in stem else stem
    #band_str = f"{cfg.band}_" if getattr(cfg, 'band', None) else ""
    fname_pdf = Path(cfg.output_dir) / f"{tail}_{cfg.operation}_mse.pdf"
    fname_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Half of A4 (width 210 mm, height 148.5 mm)
    fig_half_a4, ax_pdf = plt.subplots(figsize=(210.0 / 25.4, 148.5 / 25.4), dpi=dpi)

    # Copy plotted lines
    for line in ax.get_lines():
        ax_pdf.plot(
            line.get_xdata(),
            line.get_ydata(),
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            marker=line.get_marker(),
            markersize=line.get_markersize(),
            alpha=line.get_alpha(),
            zorder=line.get_zorder(),
        )

    ax_pdf.set_xlim(ax.get_xlim())
    ax_pdf.set_ylim(ax.get_ylim())
    ax_pdf.set_xticks(ax.get_xticks())
    ax_pdf.set_yticks(ax.get_yticks())
    ax_pdf.set_xlabel(ax.get_xlabel(), fontsize=11)
    ax_pdf.set_ylabel(ax.get_ylabel(), fontsize=11)
    ax_pdf.tick_params(axis='both', which='both', labelsize=10)

    line1 = f"{cfg.operation} MSE (Фильтр: {cfg.fmin:g}–{cfg.fmax:g}Hz)"
    line2 = f"{tail}"
    ax_pdf.set_title(line1, loc='right', fontsize=10, pad=18)
    ax_pdf.set_title(line2, loc='left', fontsize=10, pad=6)
    ax_pdf.grid(True, which='both', linestyle='--', alpha=0.5)

    fig_half_a4.tight_layout()
    fig_half_a4.savefig(fname_pdf, format='pdf', dpi=dpi)
    plt.close(fig_half_a4)
    print(f'Saved MSE -> {fname_pdf}')

def save_spectra_to_pdf(ax, fname, suffix, dpi=300):
    """
    Copies the already drawn plot (lines, peaks, dashed lines, frequency labels)
    from the ax subplot and saves it to a PDF half the size of an A4 page (210 x 148.5 mm).
    """
    stem = Path(fname).stem
    tail = stem.split(']_', 1)[-1] if ']_' in stem else stem
    fname_pdf = Path(
        cfg.output_dir) / f"{tail}_N{cfg.N}_{cfg.operation}_{suffix}_{cfg.fmin}Hz_{cfg.fmax}Hz_spectra.pdf"
    fname_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Half of A4 (width 210 mm, height 148.5 mm)
    fig_half_a4, ax_pdf = plt.subplots(figsize=(210.0 / 25.4, 148.5 / 25.4), dpi=dpi)

    for line in ax.get_lines():
        ax_pdf.plot(
            line.get_xdata(),
            line.get_ydata(),
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            marker=line.get_marker(),
            markersize=line.get_markersize() * 1.3,
            alpha=line.get_alpha(),
            zorder=line.get_zorder(),
        )

    for txt in ax.texts:
        ax_pdf.annotate(
            txt.get_text(),
            xy=txt.xy,
            xytext=(0, 4),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold',
            color=txt.get_color(),
        )

    ax_pdf.set_xlim(ax.get_xlim())
    ax_pdf.set_ylim(ax.get_ylim())
    ax_pdf.set_yticks(ax.get_yticks())
    ax_pdf.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g} Hz'))
    ax_pdf.tick_params(axis='both', labelsize=10)
    ax_pdf.set_ylabel(ax.get_ylabel(), fontsize=11)
    line1 = f"{suffix} {cfg.operation} Спектр (Фильтр: {cfg.fmin:g}–{cfg.fmax:g}Hz) N={cfg.N}"
    line2 = f"{tail}"
    ax_pdf.set_title(line1, loc='right', fontsize=10, pad=18)
    ax_pdf.set_title(line2, loc='left', fontsize=10, pad=6)
    ax_pdf.grid(True, linestyle=':', alpha=0.6)

    fig_half_a4.tight_layout()
    fig_half_a4.savefig(fname_pdf, format='pdf', dpi=dpi)
    plt.close(fig_half_a4)
    print(f'Saved Spectra -> {fname_pdf}')

def time_jitter(events_bdf, fname_stim):
    """
    Function to compute event time jitter in data file
    """

    def compute_deviations(intervals_wav_s_cum_with_start, intervals_bdf_s_with_start):
        """
        Removes unpaired triggers
        """
        # Remove uncomplete triggers
        unique_values, counts = np.unique(intervals_bdf_s_with_start, return_counts=True)
        most_common_value_bdf = unique_values[np.argmax(counts)]

        # Indices to remove "glued trigger" time interval
        indices_base = np.where(intervals_bdf_s_with_start > np.round(most_common_value_bdf, 1))[0]
        indices_base = np.unique(indices_base)

        # In wav we will have to remove both time intervals with glued trigger
        indices_next = indices_base + 1

        indices_to_remove_wav = np.concatenate([indices_base, indices_next])
        indices_to_remove_wav = np.unique(indices_to_remove_wav)

        intervals_bdf_s_with_start_corr = np.delete(intervals_bdf_s_with_start, indices_base)
        indices_to_remove_wav_corr = indices_to_remove_wav[indices_to_remove_wav < len(intervals_wav_s_cum_with_start)]
        intervals_wav_s_cum_with_start_corr = np.delete(intervals_wav_s_cum_with_start, indices_to_remove_wav_corr)

        m = min(len(intervals_wav_s_cum_with_start_corr), len(intervals_bdf_s_with_start_corr))

        diff_intervals = 1000 * (intervals_wav_s_cum_with_start_corr[:m] - intervals_bdf_s_with_start_corr[:m])
        data = np.round(diff_intervals, decimals=3)

        idx_min = np.argmin(data)
        idx_max = np.argmax(data)

        print('Minimum time jitter, ms:', data[idx_min])
        print('Maximum time jitter, ms:', data[idx_max])

        return data[idx_min],  data[idx_max]

    def prepare_intervals(fname_stim, events_bdf):
        """
        Time intervals for stim and pause
        """
        wav_triggers = count_wav_triggers_optimized(fname_stim)

        indices_opt_6low = []
        indices_opt_6high = []
        indices_opt_7low = []
        indices_opt_7high = []
        for key, data in wav_triggers.items():
            matches = data.get('matches', 0)
            if '6_low' in key or '6low' in key:
                indices_opt_6low.append(matches)
            elif '6_high' in key or '6high' in key:
                indices_opt_6high.append(matches)
            elif '7_low' in key or '7low' in key:
                indices_opt_7low.append(matches)
            else:
                indices_opt_7high.append(matches)

        events_wav = np.concatenate([
            indices_opt_6low,
            indices_opt_6high,
            indices_opt_7low,
            indices_opt_7high,
        ])
        events_wav_flat = np.array(events_wav).flatten()
        events_wav_sorted = np.sort(events_wav_flat)

        # Compute diff betw adjacent indices
        intervals_bdf = np.diff(events_bdf[:, 0])
        intervals_bdf_s = intervals_bdf / fs
        intervals_wav = np.diff(events_wav_sorted)
        intervals_wav_s = intervals_wav / fs_wav

        intervals_bdf_with_start = np.concatenate([[0], intervals_bdf_s])
        intervals_wav_s_with_start = np.concatenate([[0], intervals_wav_s])

        return intervals_wav_s_with_start, intervals_bdf_with_start

    def compute_stim_latency_pause(intervals_bdf_s_with_start):

        counter = Counter(intervals_bdf_s_with_start)
        sorted_counts = counter.most_common()
        most_common_val, most_common_count = sorted_counts[0]

        arr = np.asarray(intervals_bdf_s_with_start, dtype=float)
        center = np.round(most_common_val, 2)
        radius = 0.009  # ±9 мс

        mask = (arr >= center - radius) & (arr <= center + radius)
        stim_latency = arr[mask]
        pause = arr[~mask]

        return 1000 * np.round(np.mean(stim_latency), 3), 1000 * np.round(np.std(stim_latency), 3),1000 * np.round(np.mean(pause), 3), 1000 * np.round(np.std(pause), 3)

    (intervals_wav_s_with_start,
     intervals_bdf_s_with_start) = prepare_intervals(fname_stim, events_bdf)

    mean_stim, std_stim, mean_pause, std_pause =  compute_stim_latency_pause(intervals_bdf_s_with_start)

    min_jitter, max_jitter = compute_deviations(intervals_wav_s_with_start, intervals_bdf_s_with_start)

    return min_jitter, max_jitter, mean_stim, std_stim, mean_pause, std_pause


def trim_ga(resp, tmin):
    """
    Function to cut out the stim interval from the grand average
    """

    prestim_interval, poststim_interval = make_prestim_poststim(tmin)
    resp_trimmed = resp[:, prestim_interval:-poststim_interval - 1]

    return resp_trimmed

def trim_stim(stimulus, stimulus_duration, sample_rate):
    """
    Function to trim stimulus to the required accurate latency
    """
    required_length = int((stimulus_duration) * sample_rate)
    return stimulus[:required_length]


def waveform_correlation(stim, grand_average, n, tmin, tmax):
    """
    Computes pearson's corrrelation between stim and ffr waveform in time domain
    """
    # W — FFR waveform (1D array)
    # S — stimulus waveform (1D array)

    n_stim, stim_arr, n_resp, resp_arr = prepare_stim_resp_arrays(
        grand_average.get_data(), stim, tmin
    )

    step_samples = int(np.round(cfg.step_ms * fs / 1000))

    min_lag_samples = int(np.ceil(cfg.min_lag_ms * fs / 1000))
    max_lag_samples = int(np.floor(cfg.max_lag_ms * fs / 1000))

    results = []

    for lag in range(min_lag_samples, max_lag_samples + 1, step_samples):
        L = min(n_stim - lag, n_resp)
        if L <= 0:
            continue
        stim_shifted = stim_arr[lag: lag + L]
        resp_window = resp_arr[:L]
        r, p_val = pearsonr(stim_shifted, resp_window)

        lag_ms = lag / fs * 1000
        abs_r = abs(r)

        results.append((lag_ms, abs_r, p_val))

    best_lag, best_r, best_p = max(results, key=lambda x: abs(x[1]))
    print("\nBest lag:", best_lag / fs * 1000, "ms, r =", best_r)

    return best_r, best_p

def zero_padding(stimulus, ga, padding_factor):
    """
    Zero padding for fft
    """
    if ga:
        original_length = stimulus.shape[1]
    else:
        original_length = len(stimulus)
    target_length = original_length * padding_factor

    # Add zeros at the end of the signal
    if ga:
        n_channels, original_length = stimulus.shape
        zeros_to_add = target_length - original_length
        zeros_array = np.zeros((n_channels, zeros_to_add))
        stimulus_padded = np.concatenate([stimulus, zeros_array], axis=1)

    else:
        stimulus_padded = np.pad(stimulus, (0, target_length - original_length), mode='constant', constant_values=0)
        stimulus_padded = stimulus_padded[:, np.newaxis]

    return stimulus_padded