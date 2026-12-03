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

__global__ void sobel(unsigned char *input,
                      unsigned char *output,
                      int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1)
    {
        int gx =
            -input[(y-1)*width + (x-1)] +
             input[(y-1)*width + (x+1)] +
            -2*input[y*width + (x-1)] +
             2*input[y*width + (x+1)] +
            -input[(y+1)*width + (x-1)] +
             input[(y+1)*width + (x+1)];

        int gy =
            -input[(y-1)*width + (x-1)] -
             2*input[(y-1)*width + x] -
             input[(y-1)*width + (x+1)] +
             input[(y+1)*width + (x-1)] +
             2*input[(y+1)*width + x] +
             input[(y+1)*width + (x+1)];

        int magnitude = abs(gx) + abs(gy);

        output[y*width + x] =
            (magnitude > 255) ? 255 : magnitude;
    }
    else if (x < width && y < height)
    {
        output[y*width + x] = 0;
    }
}

int main()
{
    int width = 512;
    int height = 512;
    size_t imageSize = width * height;

    unsigned char *h_input = (unsigned char*)malloc(imageSize);
    unsigned char *h_output = (unsigned char*)malloc(imageSize);

    FILE *file = fopen("/content/output/grayscale.raw", "rb");

    if (file == NULL) {
        printf("Could not open grayscale image!\n");
        return 1;
    }

    fread(h_input, 1, imageSize, file);
    fclose(file);

    unsigned char *d_input, *d_output;

    CHECK(cudaMalloc((void**)&d_input, imageSize));
    CHECK(cudaMalloc((void**)&d_output, imageSize));

    CHECK(cudaMemcpy(d_input, h_input, imageSize,
                     cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);

    sobel<<<blocks, threads>>>(d_input, d_output, width, height);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(h_output, d_output, imageSize,
                     cudaMemcpyDeviceToHost));

    file = fopen("/content/output/sobel.raw", "wb");

    if (file == NULL) {
        printf("Could not save Sobel output!\n");
        return 1;
    }

    fwrite(h_output, 1, imageSize, file);
    fclose(file);

    printf("Sobel edge detection completed successfully!\n");
    printf("Image dimensions: %d x %d\n", width, height);

    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);

    return 0;
}
