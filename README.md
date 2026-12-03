# CUDA-Based Image Processing

## Project Overview
This project demonstrates GPU-accelerated image processing using CUDA C++. It implements image processing operations using parallel computing and compares CPU and GPU execution performance.

## Objectives
- Perform grayscale conversion using CUDA.
- Apply Gaussian blur to an image.
- Detect edges using the Sobel operator.
- Compare CPU and GPU processing performance.

## Technologies Used
- CUDA C++
- Python
- OpenCV
- Google Colab with GPU support

## Project Structure
```text
CUDA-Image-Processing/
├── src/
│   ├── grayscale.cu
│   ├── gaussian_blur.cu
│   ├── sobel.cu
│   └── performance.cu
├── dataset/
│   └── sample_images/
├── output/
├── results/
├── screenshots/
└── README.md
```

## Implemented Operations

### 1. Grayscale Conversion
Converts the original color image into a grayscale image using weighted RGB values.

### 2. Gaussian Blur
Applies a 3×3 Gaussian filter to reduce noise and smooth the image.

### 3. Sobel Edge Detection
Detects image edges using horizontal and vertical Sobel gradients.

### 4. CPU vs GPU Performance Comparison
Compares the execution time of CPU and GPU implementations of Sobel edge detection.

## Performance Results

| Method | Average Execution Time |
|---|---:|
| CPU | 4.968667 ms |
| GPU | 0.019001 ms |

**Measured GPU speedup: 261.50×**

The GPU timing measures kernel execution only and excludes host-to-device and device-to-host memory transfer times. Both implementations produced matching output pixels.

## Output
The processed grayscale, Gaussian blur, and Sobel images are available in the `output` folder. The performance results and graph are available in the `results` folder.

## Conclusion
Thus, the project demonstrates how CUDA parallel programming can accelerate image processing operations and improve execution performance using GPU computing.
