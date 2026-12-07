# Frequency_Following_Response_Astim Version 1
Frequency_Following_Response https://en.wikipedia.org/wiki/Frequency_following_response

________________________________________________________________________________________________________________________
## Equipment and software

AStim https://mks.ru/en/products/ep-erp https://docs.mks.ru/ru/file/682f7130953d8#to-docs

Triggers https://github.com/mcsltd/AStimWavPatcher/tree/master

NVX 36 https://mks.ru/en/products/nvx

NVX 136 https://mks.ru/en/products/nvx-136

MCScap https://mks.ru/en/products/mcscap

Electrodes MCScap-CS22 https://mcscap.ru/catalog/tes-elektrody-dlya-stimulyatsii/mcscap-cs22/

NeoRec 1.6 https://docs.mks.ru/en/file/65dd0ac5d6895#to-docs

Detailed description and instruction for Frequency_Following_Response_Astim Version 1 https://docs.mks.ru/download/6a50e1d6de9d5
________________________________________________________________________________________________________________________



## Audio stimuli generation

Script create_wav.py creates WAV with audio stimuli Da syllable or sinusoidal tones with a predefined range of frequencies


Example call:  

               python create_wav.py  --function multiple_sin --F 110 220 440 880 --TS 100 --TP 100 --N 2 --INV 0

               python create_wav.py  --function repeated_da  --TS 100 --TP 100 --N 100 --INV 1 --wavfname '\\MCSSERVER\DB Temp\physionet.org\FFR\stim\DA+20.wav' 

--F frequency


--TS stimulus latency


--TP interstimulus interval (pause) latency 


--N number of stimulus repetitions


--INV add polar (inverted) stimulus

For a detailed description of the arguments, see the help message, which can be shown by running with the -h flag.

## Preprocessing and visualization of FFR

Script command_line_ffr.py creates PDF with a plot of the stimulus, its spectra, grand average of FFR
and FFR spectra, respectively. Additionally, the correlation coefficient R of stimulus waveform and FFR 
waveform over averages (computed over averages) is shown. Signal to Noise Ratio in the time interval of formant transition [19.5 44.2] ms
/DOI: 10.1016/j.heares.2019.107779/ (computed over averages) is displayed.
Data (bfd/fif) and associated stimuli (wav) are selected interactively.

Example call:  

           python command_line_ffr.py --TS 250 --TP 200 --fmin 80 --fmax 1500 --tmin -100 --tmax 300 --N 500

--TS: stimulus latency


--TP: interstimulus interval (pause) latency 


--fmin: lower cutoff frequency for filtering


--fmax: upper cutoff frequency for filtering


--tmin: lower boundary of the time window (ms)


--tmax: upper boundary of the time window (ms)


--N: number of stimulus repetitions

For a detailed description of the arguments, see the help message, which can be shown by running with the -h flag.

## Laplacian FFR (hexagone)

## 1.How to derive .fif data for laplacian FFR analysis

This script `save_raw_fif.py` extracts raw electrode subsets from a multi-channel `.bdf` recording and exports individual `.fif` files required for surface Laplacian (hexagonal stencil) FFR processing.
It maps electrode names across concentric scalp rings (`Cz`, `I1–I6`, `K1–K12`, `L1–L18`,`E1–E24`) to their corresponding BDF channel numbers (`8–68`). 
To optimize disk I/O, the script loads all required EEG channels together with the auxiliary acoustic stim channel (`71`) into memory in a single pass. 
It then iterates over all 37 stencil nodes, picks the central electrode, its 6 surrounding neighbors, and acoustic stim channel `71` (8 channels per file),
and saves each subset to the `laplacians/` output directory using the naming convention `raw_fif_<NODE>_['...']_<SOURCE>.fif`.

Example call:  

            python .\utls\save_raw_fif.py

Key configuration parameters defined inside the script:

- `NAME_TO_NUM`: dictionary mapping electrode labels (`Cz`, `I*`, `K*`, `L*`, `E*`) to BDF channel indices (`8–68`)
- `RING_STENCILS`: dictionary defining the 6 surrounding neighbor electrodes for each of the 37 target nodes
- `EXTRA_CHS`: auxiliary channels appended to every output file (default: acoustic stim channel `['71']`)
- `fname`: path to the input raw `.bdf` file
- `out_dir`: destination directory for the generated `.fif` files

## 2.Preprocessing and visualization of laplacian FFR (hexagone)

Script `run_all_hexagones.py` automates batch processing and visualization of surface Laplacian (hexagonal stencil) FFR across all concentric electrode rings (`Cz`, `I1–I6`, `K1–K12`, `L1–L18`). 

The user interactively selects a data directory containing hexagon `.fif` files (named `raw_fif_<NODE>_['...']_*.fif`) and the associated `.wav` stimulus file (one `.wav` file wirth the associate .fif files). 
For each detected node, the script automatically updates `target_node` in `config.py`, invokes `command_line_ffr.py` with the `--hex` and `--stim` flags, and saves the generated PDFs and metrics into a dedicated subfolder 
(`output/<NODE>/`). After completing all runs, it restores the original `config.py`, reads `mse.txt` from each node's folder, computes the mean MSE across all hexagons, and prints the nodes sorted in ascending order of MSE.

Example call:  

           python run_all_hexagones.py

Default processing parameters passed to `command_line_ffr.py` inside the script:

--TS: 250 (stimulus latency, ms)


--TP: 150 (interstimulus interval / pause latency, ms)


--fmin: 100 (lower cutoff frequency for filtering, Hz)


--fmax: 2000 (upper cutoff frequency for filtering, Hz)


--tmin: -100 (lower boundary of the time window, ms)


--tmax: 300 (upper boundary of the time window, ms)


--N: 4000 (number of stimulus repetitions)

For a detailed description of the underlying processing arguments, see the help message of the core script by running `python command_line_ffr.py -h`.

## Requirements:

            matplotlib==3.8.4
            mne==1.12.1
            numpy==2.3.4
            pandas==2.3.3
            pyedflib==0.1.42
            pypdf==6.13.1
            reportlab==4.5.1
            scipy==1.16.3