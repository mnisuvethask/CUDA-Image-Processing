#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CHECK(call) \
{ \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(1); \
    } \
}

__global__ void grayscale(unsigned char *input,
                          unsigned char *output,
                          int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        int idx = (y * width + x) * 3;

        unsigned char b = input[idx];
        unsigned char g = input[idx + 1];
        unsigned char r = input[idx + 2];

        output[y * width + x] =
            0.114f * b + 0.587f * g + 0.299f * r;
    }
}

int main()
{
    int width = 512;
    int height = 512;

    size_t inputSize = width * height * 3;
    size_t outputSize = width * height;

    unsigned char *h_input = (unsigned char*)malloc(inputSize);
    unsigned char *h_output = (unsigned char*)malloc(outputSize);

    FILE *inputFile = fopen(
        "/content/dataset/sample_images/input.raw", "rb");

    if (inputFile == NULL) {
        printf("Could not open input image!\n");
        return 1;
    }

    fread(h_input, 1, inputSize, inputFile);
    fclose(inputFile);

    unsigned char *d_input, *d_output;

    CHECK(cudaMalloc((void**)&d_input, inputSize));
    CHECK(cudaMalloc((void**)&d_output, outputSize));

    CHECK(cudaMemcpy(d_input, h_input, inputSize,
                     cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);

    grayscale<<<blocks, threads>>>(d_input, d_output, width, height);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(h_output, d_output, outputSize,
                     cudaMemcpyDeviceToHost));

    FILE *outputFile = fopen(
        "/content/output/grayscale.raw", "wb");

    if (outputFile == NULL) {
        printf("Could not create output file!\n");
        return 1;
    }

    fwrite(h_output, 1, outputSize, outputFile);
    fclose(outputFile);

    printf("Real image grayscale conversion completed!\n");
    printf("Image dimensions: %d x %d\n", width, height);

    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);

    return 0;
}
