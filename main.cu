#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <chrono>

#define BLOCK_SIZE 16

void cpu_grayscale(unsigned char* input, unsigned char* output, int width, int height) {
    for (int i = 0; i < width * height; i++) {
        int idx = i * 3;
        output[i] = 0.299f * input[idx] +
                    0.587f * input[idx + 1] +
                    0.114f * input[idx + 2];
    }
}

__global__
void gpu_grayscale(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int gray_idx = y * width + x;
    int rgb_idx = gray_idx * 3;

    output[gray_idx] = 0.299f * input[rgb_idx] +
                       0.587f * input[rgb_idx + 1] +
                       0.114f * input[rgb_idx + 2];
}

__global__
void sobel_naive(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || y <= 0 || x >= width-1 || y >= height-1) return;

    int gx = -input[(y-1)*width + (x-1)] - 2*input[y*width + (x-1)] - input[(y+1)*width + (x-1)]
             + input[(y-1)*width + (x+1)] + 2*input[y*width + (x+1)] + input[(y+1)*width + (x+1)];

    int gy = -input[(y-1)*width + (x-1)] - 2*input[(y-1)*width + x] - input[(y-1)*width + (x+1)]
             + input[(y+1)*width + (x-1)] + 2*input[(y+1)*width + x] + input[(y+1)*width + (x+1)];

    int magnitude = min(255, abs(gx) + abs(gy));
    output[y*width + x] = magnitude;
}

__global__
void sobel_shared(unsigned char* input, unsigned char* output, int width, int height) {

    __shared__ unsigned char tile[BLOCK_SIZE+2][BLOCK_SIZE+2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x = blockIdx.x * BLOCK_SIZE + tx;
    int y = blockIdx.y * BLOCK_SIZE + ty;

    // Load center pixel
    if (x < width && y < height) {
        tile[ty+1][tx+1] = input[y * width + x];
    }

    // Load borders
    if (tx == 0 && x > 0)
        tile[ty+1][0] = input[y * width + (x-1)];

    if (tx == BLOCK_SIZE-1 && x < width-1)
        tile[ty+1][BLOCK_SIZE+1] = input[y * width + (x+1)];

    if (ty == 0 && y > 0)
        tile[0][tx+1] = input[(y-1) * width + x];

    if (ty == BLOCK_SIZE-1 && y < height-1)
        tile[BLOCK_SIZE+1][tx+1] = input[(y+1) * width + x];

    __syncthreads();

    if (x <= 0 || y <= 0 || x >= width-1 || y >= height-1)
        return;

    int gx = -tile[ty][tx] - 2*tile[ty+1][tx] - tile[ty+2][tx]
             + tile[ty][tx+2] + 2*tile[ty+1][tx+2] + tile[ty+2][tx+2];

    int gy = -tile[ty][tx] - 2*tile[ty][tx+1] - tile[ty][tx+2]
             + tile[ty+2][tx] + 2*tile[ty+2][tx+1] + tile[ty+2][tx+2];

    int magnitude = min(255, abs(gx) + abs(gy));

    output[y * width + x] = magnitude;
}

int main() {
    cv::Mat img = cv::imread("dog.jpg");
    int width = img.cols;
    int height = img.rows;

    unsigned char *d_input, *d_gray, *d_sobel;

    size_t rgb_size = width * height * 3;
    size_t gray_size = width * height;

    cudaMalloc(&d_input, rgb_size);
    cudaMalloc(&d_gray, gray_size);
    cudaMalloc(&d_sobel, gray_size);

    cudaMemcpy(d_input, img.data, rgb_size, cudaMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (height + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto start = std::chrono::high_resolution_clock::now();

    gpu_grayscale<<<grid, block>>>(d_input, d_gray, width, height);
    sobel_shared<<<grid, block>>>(d_gray, d_sobel, width, height);

    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();

    std::cout << "GPU time: "
              << std::chrono::duration<double, std::milli>(end - start).count()
              << " ms\n";

    cv::Mat output(height, width, CV_8UC1);
    cudaMemcpy(output.data, d_sobel, gray_size, cudaMemcpyDeviceToHost);

    cv::imwrite("output.jpg", output);

    cudaFree(d_input);
    cudaFree(d_gray);
    cudaFree(d_sobel);

    return 0;
}