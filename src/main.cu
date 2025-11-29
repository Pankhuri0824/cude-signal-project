#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <cuda_runtime.h>
#include <cufft.h>

namespace fs = std::filesystem;

// Simple moving average kernel (window = 5)
__global__ void moving_avg(const float* input, float* output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float sum = 0.0f;
    int count = 0;
    for (int j = -2; j <= 2; ++j) {
        int idx = i + j;
        if (idx >= 0 && idx < N) {
            sum += input[idx];
            ++count;
        }
    }
    output[i] = sum / (float)count;
}

std::vector<float> read_csv_signal(const std::string &path) {
    std::vector<float> data;
    std::ifstream in(path);
    if (!in.is_open()) return data;
    std::string line;
    while (std::getline(in, line)) {
        if(line.size()==0) continue;
        try {
            float v = std::stof(line);
            data.push_back(v);
        } catch(...) { continue; }
    }
    in.close();
    return data;
}

void write_csv(const std::string &path, const std::vector<float> &data) {
    std::ofstream out(path);
    for (auto &v : data) out << v << "\n";
    out.close();
}

int next_pow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

int main() {
    std::string input_folder = "./input_signals/";
    std::string output_folder = "./output_signals/";
    fs::create_directories(output_folder);

    for (const auto &entry : fs::directory_iterator(input_folder)) {
        std::string path = entry.path().string();
        std::cout << "Processing: " << path << std::endl;
        auto signal = read_csv_signal(path);
        if (signal.empty()) {
            std::cout << "Empty or unreadable: " << path << std::endl;
            continue;
        }
        int N = (int)signal.size();
        int Nfft = next_pow2(N);

        // Allocate device arrays
        float *d_in = nullptr, *d_smooth = nullptr;
        cudaMalloc((void**)&d_in, sizeof(float) * Nfft);
        cudaMalloc((void**)&d_smooth, sizeof(float) * Nfft);
        // zero pad
        std::vector<float> padded(Nfft, 0.0f);
        for (int i = 0; i < N; ++i) padded[i] = signal[i];

        cudaMemcpy(d_in, padded.data(), sizeof(float) * Nfft, cudaMemcpyHostToDevice);

        // run moving average kernel (on original length N)
        int threads = 256;
        int blocks = (Nfft + threads - 1) / threads;
        moving_avg<<<blocks, threads>>>(d_in, d_smooth, Nfft);
        cudaDeviceSynchronize();

        // copy smoothed back
        std::vector<float> smoothed(Nfft);
        cudaMemcpy(smoothed.data(), d_smooth, sizeof(float) * Nfft, cudaMemcpyDeviceToHost);

        // write smoothed (only original length)
        std::string base = entry.path().stem().string();
        std::vector<float> smoothed_out(smoothed.begin(), smoothed.begin() + N);
        write_csv(output_folder + "smoothed_" + base + ".csv", smoothed_out);

        // --- FFT using cuFFT ---
        cufftHandle plan;
        cufftReal *d_signal = nullptr;
        cufftComplex *d_freq = nullptr;
        int n = Nfft;
        int out_size = n/2 + 1;

        cudaMalloc((void**)&d_signal, sizeof(cufftReal) * n);
        cudaMalloc((void**)&d_freq, sizeof(cufftComplex) * out_size);

        // copy smoothed data to d_signal
        cudaMemcpy(d_signal, smoothed.data(), sizeof(float) * n, cudaMemcpyHostToDevice);

        if (cufftPlan1d(&plan, n, CUFFT_R2C, 1) != CUFFT_SUCCESS) {
            std::cerr << "cufftPlan1d failed" << std::endl;
        } else {
            if (cufftExecR2C(plan, d_signal, d_freq) != CUFFT_SUCCESS) {
                std::cerr << "cufftExecR2C failed" << std::endl;
            } else {
                // copy back freq domain
                std::vector<cufftComplex> freq(out_size);
                cudaMemcpy(freq.data(), d_freq, sizeof(cufftComplex)*out_size, cudaMemcpyDeviceToHost);
                // compute magnitude
                std::vector<float> mag(out_size);
                for (int i = 0; i < out_size; ++i) {
                    float re = freq[i].x;
                    float im = freq[i].y;
                    mag[i] = sqrtf(re*re + im*im);
                }
                write_csv(output_folder + "spec_" + base + ".csv", mag);
            }
            cufftDestroy(plan);
        }

        cudaFree(d_in);
        cudaFree(d_smooth);
        cudaFree(d_signal);
        cudaFree(d_freq);

        std::cout << "Finished: " << base << std::endl;
    }

    std::cout << "All done." << std::endl;
    return 0;
}
