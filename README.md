# CUDA Signal Batch Processor

This project processes multiple time-series CSV signals using CUDA and cuFFT.

Operations:
1. Moving average smoothing (CUDA kernel)
2. FFT (cuFFT) and magnitude output to CSV

## Requirements
- CUDA Toolkit (nvcc, cuFFT)
- C++11
- Python3 (for generating synthetic signals)

## Build
From project root:
    make

## Generate sample signals
Run:
    ./scripts/generate_signals.sh

This creates several CSV files in input_signals/.

## Run processing
After building (produces `signalproc`), run:
    ./signalproc

Outputs:
- Smoothed signals saved to output_signals/smoothed_*.csv
- Frequency magnitudes saved to output_signals/spec_*.csv

## Files
- src/main.cu  -- CUDA program (moving average + cuFFT)
- scripts/generate_signals.py -- creates synthetic CSV signals
- scripts/generate_signals.sh -- wrapper to run the Python generator
- Makefile
