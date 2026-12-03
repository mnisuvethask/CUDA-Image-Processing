#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>

#define CHECK(call) \
{ \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(1); \
    } \
}

#define ITERATIONS 100

__global__ void sobelGPU(unsigned char *input,
                         unsigned char *output,
                         int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        if (x == 0 || x == width - 1 ||
            y == 0 || y == height - 1)
        {
            output[y * width + x] = 0;
            return;
        }

        int gx =
            -input[(y-1)*width + (x-1)] +
             input[(y-1)*width + (x+1)] -
             2*input[y*width + (x-1)] +
             2*input[y*width + (x+1)] -
             input[(y+1)*width + (x-1)] +
             input[(y+1)*width + (x+1)];

        int gy =
            -input[(y-1)*width + (x-1)] -
             2*input[(y-1)*width + x] -
             input[(y-1)*width + (x+1)] +
             input[(y+1)*width + (x-1)] +
             2*input[(y+1)*width + x] +
             input[(y+1)*width + (x+1)];

        int magnitude = abs(gx) + abs(gy);
        output[y*width+x] = magnitude > 255 ? 255 : magnitude;
    }
}

void sobelCPU(unsigned char *input, unsigned char *output,
              int width, int height)
{
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            if (x == 0 || x == width-1 ||
                y == 0 || y == height-1)
            {
                output[y*width+x] = 0;
                continue;
            }

            int gx =
                -input[(y-1)*width + (x-1)] +
                 input[(y-1)*width + (x+1)] -
                 2*input[y*width + (x-1)] +
                 2*input[y*width + (x+1)] -
                 input[(y+1)*width + (x-1)] +
                 input[(y+1)*width + (x+1)];

            int gy =
                -input[(y-1)*width + (x-1)] -
                 2*input[(y-1)*width + x] -
                 input[(y-1)*width + (x+1)] +
                 input[(y+1)*width + (x-1)] +
                 2*input[(y+1)*width + x] +
                 input[(y+1)*width + (x+1)];

            int magnitude = abs(gx) + abs(gy);
            output[y*width+x] = magnitude > 255 ? 255 : magnitude;
        }
    }
}

int main()
{
    int width = 512, height = 512;
    size_t size = width * height;

    unsigned char *input = (unsigned char*)malloc(size);
    unsigned char *cpuOutput = (unsigned char*)malloc(size);
    unsigned char *gpuOutput = (unsigned char*)malloc(size);

    FILE *file = fopen("/content/output/grayscale.raw", "rb");

    if (!file) {
        printf("Could not open input image!\n");
        return 1;
    }

    if (fread(input, 1, size, file) != size) {
        printf("Could not read complete image!\n");
        fclose(file);
        return 1;
    }
    fclose(file);

    // CPU execution time
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < ITERATIONS; i++)
        sobelCPU(input, cpuOutput, width, height);

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(
            cpuEnd - cpuStart).count() / ITERATIONS;

    // Allocate GPU memory
    unsigned char *d_input, *d_output;

    CHECK(cudaMalloc((void**)&d_input, size));
    CHECK(cudaMalloc((void**)&d_output, size));

    CHECK(cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((width+15)/16, (height+15)/16);

    // Warm-up
    sobelGPU<<<blocks, threads>>>(d_input, d_output, width, height);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // GPU execution time
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++)
        sobelGPU<<<blocks, threads>>>(d_input, d_output, width, height);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float gpuTotalTime;
    CHECK(cudaEventElapsedTime(&gpuTotalTime, start, stop));

    double gpuTime = gpuTotalTime / ITERATIONS;

    CHECK(cudaMemcpy(gpuOutput, d_output, size, cudaMemcpyDeviceToHost));

    // Verify output
    int differences = 0;

    for (int i = 0; i < size; i++)
        if (cpuOutput[i] != gpuOutput[i])
            differences++;

    double speedup = cpuTime / gpuTime;

    printf("\nCPU average time: %.6f ms\n", cpuTime);
    printf("GPU average kernel time: %.6f ms\n", gpuTime);
    printf("GPU speedup: %.2fx\n", speedup);
    printf("Different output pixels: %d\n", differences);

    // Save results
    file = fopen("/content/results/performance.csv", "w");

    if (file)
    {
        fprintf(file, "Method,Average_Time_ms\n");
        fprintf(file, "CPU,%.6f\n", cpuTime);
        fprintf(file, "GPU,%.6f\n", gpuTime);
        fclose(file);
    }

    printf("Performance results saved successfully!\n");

    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    free(input);
    free(cpuOutput);
    free(gpuOutput);

    return 0;
}
