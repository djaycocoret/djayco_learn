#include <stdio.h>
#include <stdlib.h>
#include <OpenCL/opencl.h>
#include "help.h"

void matrix_add_opencl(int rows, int cols, int common_dim, int *A, int *B, int *C) {
    //wrapper for the kernel
    cl_mem d_A, d_B, d_C;  // Device matrices
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue command_queue;
    cl_program program;
    cl_kernel kernel;
    cl_int err;

    err = clGetPlatformIDs(1, &platform, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to get platform ID!\n");
        return;
    }

    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to get device ID!\n");
        return;
    }

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create context!\n");
        return;
    }

    command_queue = clCreateCommandQueue(context, device, 0, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create command queue!\n");
        return;
    }

    d_A = clCreateBuffer(context, CL_MEM_READ_ONLY, rows * cols * sizeof(int), NULL, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create buffer for A!\n");
        return;
    }

    d_B = clCreateBuffer(context, CL_MEM_READ_ONLY, rows * cols * sizeof(int), NULL, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create buffer for B!\n");
        return;
    }

    d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, rows * cols * sizeof(int), NULL, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create buffer for C!\n");
        return;
    }

    err = clEnqueueWriteBuffer(command_queue, d_A, CL_TRUE, 0, rows * cols * sizeof(int), A, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to write buffer A!\n");
        return;
    }

    err = clEnqueueWriteBuffer(command_queue, d_B, CL_TRUE, 0, rows * cols * sizeof(int), B, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to write buffer B!\n");
        return;
    }

    std::string kernelSource = djayco_helper::loadKernelSource("kernels/kernels.cl");
    const char* kernelSourcePtr = kernelSource.c_str();
    size_t kernelSourceLength = kernelSource.length();
    program = clCreateProgramWithSource(context, 1, &kernelSourcePtr, &kernelSourceLength, &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create program!\n");
        return;
    }

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to build program!\n");
        return;
    }

    //this is where you select which kernel to run
    kernel = clCreateKernel(program, "matrix_mul", &err);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to create kernel!\n");
        return;
    }

    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_A);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 0!\n");
        return;
    }

    err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_B);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 1!\n");
        return;
    }

    err = clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_C);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 2!\n");
        return;
    }

    err = clSetKernelArg(kernel, 3, sizeof(int), &rows);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 3!\n");
        return;
    }

    err = clSetKernelArg(kernel, 4, sizeof(int), &cols);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 4!\n");
        return;
    }

    err = clSetKernelArg(kernel, 5, sizeof(int), &common_dim);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to set kernel argument 4!\n");
        return;
    }

    size_t global_work_size[2] = {static_cast<size_t>(rows), static_cast<size_t>(cols)};
    err = clEnqueueNDRangeKernel(command_queue, kernel, 2, NULL, global_work_size, NULL, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to execute kernel!\n");
        return;
    }

    err = clEnqueueReadBuffer(command_queue, d_C, CL_TRUE, 0, rows * cols * sizeof(int), C, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        printf("Error: Failed to read buffer C!\n");
        return;
    }

    clReleaseMemObject(d_A);
    clReleaseMemObject(d_B);
    clReleaseMemObject(d_C);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(command_queue);
    clReleaseContext(context);
}

int main() {
    int rows = 1024;  // square matrices for now
    int cols = 1024;
    int common_dim = 1024;
    int *A, *B, *C;

    A = (int *)malloc(rows * cols * sizeof(int));
    B = (int *)malloc(rows * cols * sizeof(int));
    C = (int *)malloc(rows * cols * sizeof(int));

    for (int i = 0; i < rows * cols; i++) {
        A[i] = i;
        B[i] = i * 2;
    }

    matrix_add_opencl(rows, cols, common_dim, A, B, C);

    for (int i = 0; i < 10; i++) {
        printf("C[%d] = %d\n", i, C[i]);
    }

    free(A);
    free(B);
    free(C);

    return 0;
}
