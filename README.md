# Speech Signal Reconstruction - Exercise Series 5

This project implements speech signal reconstruction methods for damaged audio files, focusing on forensic audio analysis scenarios where parts of a conversation recording are corrupted or missing.

## Project Overview

The project is divided into three main parts:

1. **Part 1**: Reading and displaying speech signals, creating gaps, and spectrogram analysis
2. **Part 2**: Signal reconstruction using various methods (Cepstrum and LPC)
3. **Part 3**: Noisy signal reconstruction and denoising

## Requirements

- Python 3.7+
- numpy >= 1.21.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── audio.wav                          # Input audio file
├── utils.py                           # Common utility functions
├── part1_signal_analysis.py          # Part 1: Signal reading and analysis
├── part2_reconstruction.py           # Part 2: Reconstruction methods
├── part3_noisy_reconstruction.py     # Part 3: Noisy signal processing
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Usage

### Part 1: Signal Analysis

Reads the audio file, displays the signal, creates a 200ms gap, and plots the spectrogram:

```bash
python part1_signal_analysis.py
```

**Output:**
- `part1_original_signal.png` - Original signal plot

![Original Signal](part1_original_signal.png)

- `part1_damaged_signal.png` - Damaged signal with gap highlighted

![Damaged Signal](part1_damaged_signal.png)

- `part1_اسپکتوگرام_سیگنال_ناقص.png` - Spectrogram of damaged signal

![Spectrogram](part1_اسپکتوگرام_سیگنال_ناقص.png)

### Part 2: Signal Reconstruction

Implements and compares four reconstruction methods:
- Real Cepstrum
- Complex Cepstrum
- Root Cepstrum
- Linear Predictive Coding (LPC)

```bash
python part2_reconstruction.py
```

**Output:**
- `part2_reconstruction_comparison.png` - Comparison of all methods

![Reconstruction Comparison](part2_reconstruction_comparison.png)

- Console output with SNR and MSE metrics for each method

### Part 3: Noisy Signal Reconstruction

Adds different types of noise (Gaussian, Babble, Noisex-92) and performs reconstruction with and without denoising:

```bash
python part3_noisy_reconstruction.py
```

**Output:**
- `part3_noisy_reconstruction_gaussian.png`

![Gaussian Noise Reconstruction](part3_noisy_reconstruction_gaussian.png)

- `part3_noisy_reconstruction_babble.png`

![Babble Noise Reconstruction](part3_noisy_reconstruction_babble.png)

- `part3_noisy_reconstruction_noisex.png`

![Noisex Noise Reconstruction](part3_noisy_reconstruction_noisex.png)

- Console output with SNR comparisons

## Reconstruction Methods

### 1. Real Cepstrum
Uses the real cepstrum to estimate the missing signal segment by analyzing the log-magnitude spectrum.

### 2. Complex Cepstrum
Extends the real cepstrum by including phase information through unwrapped phase analysis.

### 3. Root Cepstrum
Applies a root operation to the magnitude spectrum before computing the cepstrum, providing different emphasis on spectral components.

### 4. Linear Predictive Coding (LPC)
Models the speech signal as an all-pole filter and uses the residual signal to reconstruct missing segments.

## Denoising Methods

- **Wiener Filter**: Simple statistical filtering based on noise power estimation
- **Spectral Subtraction**: Subtracts estimated noise spectrum from the signal spectrum
- **Moving Average**: Simple time-domain smoothing

## Quality Metrics

The project uses two main quality metrics:

- **SNR (Signal-to-Noise Ratio)**: Measured in dB, higher is better
- **MSE (Mean Squared Error)**: Lower is better

## Technical Details

### Gap Creation
- Default gap duration: 200 milliseconds
- Gap position: Middle of the signal (configurable)
- Gap samples are set to zero

### Signal Processing
- Signals are normalized to [-1, 1] range
- Mono conversion for stereo files
- Window functions applied at gap boundaries for smooth transitions

### Noise Addition
- Gaussian noise: White Gaussian noise
- Babble noise: Band-pass filtered noise (0.1-0.4 normalized frequency)
- Noisex-92: White noise (simulated)

## Results

The LPC method typically provides the best reconstruction quality for speech signals, as it models the vocal tract characteristics effectively. Denoising before reconstruction generally improves the final SNR.

## Notes

- Ensure `audio.wav` is in the same directory as the scripts
- All plots are saved as PNG files with 300 DPI resolution
- The code uses Persian labels for plots (can be modified in the code)

## License

This project is for educational purposes as part of a speech processing course.

