__kernel void matrix_add(__global int *A, __global int *B, __global int *C, int rows, int cols) {
   int row = get_global_id(0);
   int col = get_global_id(1);
   if (row < rows && col < cols) {
       int index = row * cols + col;
       C[index] = A[index] + B[index];
   }
}

__kernel void matrix_mul(__global int *A, __global int *B, __global int *C, int rows, int cols) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row < rows && col < cols) {
        int sum = 0;
        for (int i = 0; i < cols; i++) { //cols should be common dimension
            sum += A[row * cols + i] * B[i * cols + col];
        }
        C[row * cols + col] = sum;
    }
}
