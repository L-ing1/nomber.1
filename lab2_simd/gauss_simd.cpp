#include <iostream>
#include <vector>
#include <immintrin.h> // AVX 指令集头文件
#include <sys/time.h>
#include <cstdlib>     // 用于 aligned_alloc
#include <cmath>

using namespace std;

// 高精度计时辅助函数
double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// ---------------------------------------------------------
// 1. 平凡算法：串行高斯消去法
// ---------------------------------------------------------
void gauss_elim_serial(double* A, double* b, int N) {
    for (int k = 0; k < N; ++k) {
        double pivot = A[k * N + k];
        // 前向消去
        for (int i = k + 1; i < N; ++i) {
            double factor = A[i * N + k] / pivot;
            for (int j = k + 1; j < N; ++j) {
                A[i * N + j] -= factor * A[k * N + j];
            }
            b[i] -= factor * b[k];
        }
    }
}

// ---------------------------------------------------------
// 2. 优化算法：AVX2 SIMD 高斯消去法 (带消去因子分离)
// ---------------------------------------------------------
void gauss_elim_avx(double* A, double* b, int N) {
    // 动态分配对齐的内存以存放消去因子 (32 字节对齐，适合 AVX2 的 256 位寄存器)
    double* factor_array = (double*)aligned_alloc(32, N * sizeof(double));

    for (int k = 0; k < N; ++k) {
        double pivot = A[k * N + k];

        // 阶段 1：分离因子计算 (串行)
        for (int i = k + 1; i < N; ++i) {
            factor_array[i] = A[i * N + k] / pivot;
        }

        // 阶段 2：应用因子更新矩阵 (SIMD 加速)
        for (int i = k + 1; i < N; ++i) {
            double factor = factor_array[i];
            // 广播因子到向量寄存器 [factor, factor, factor, factor]
            __m256d factor_vec = _mm256_set1_pd(factor);

            int j = k + 1;
            // 每次处理 4 个双精度浮点数 (4 * 64 bits = 256 bits)
            for (; j <= N - 4; j += 4) {
                // 加载 A[i][j..j+3] 和 A[k][j..j+3]
                __m256d a_ij = _mm256_loadu_pd(&A[i * N + j]);
                __m256d a_kj = _mm256_loadu_pd(&A[k * N + j]);
                
                // 执行 FMA: a_ij = a_ij - factor_vec * a_kj
                __m256d result = _mm256_fnmadd_pd(factor_vec, a_kj, a_ij);
                
                // 存回结果
                _mm256_storeu_pd(&A[i * N + j], result);
            }

            // 处理尾部 (剩余不足 4 个的元素)
            for (; j < N; ++j) {
                A[i * N + j] -= factor * A[k * N + j];
            }
            b[i] -= factor * b[k];
        }
    }
    free(factor_array);
}

// ---------------------------------------------------------
// 测试模块
// ---------------------------------------------------------
int main() {
    int N_values[] = {512, 1024, 2048}; // 测试不同规模

    for (int N : N_values) {
        cout << "\n--- 测试矩阵规模 N = " << N << " ---" << endl;

        // 使用 aligned_alloc 分配 32 字节对齐的内存
        double* A_serial = (double*)aligned_alloc(32, N * N * sizeof(double));
        double* b_serial = (double*)aligned_alloc(32, N * sizeof(double));
        double* A_avx    = (double*)aligned_alloc(32, N * N * sizeof(double));
        double* b_avx    = (double*)aligned_alloc(32, N * sizeof(double));

        // 初始化数据 (保证对角占优，避免除零)
        for (int i = 0; i < N; ++i) {
            b_serial[i] = b_avx[i] = rand() % 100;
            for (int j = 0; j < N; ++j) {
                double val = rand() % 100;
                if (i == j) val += 1000.0; // 主对角线元素加大
                A_serial[i * N + j] = A_avx[i * N + j] = val;
            }
        }

        // 测试串行版本
        double start1 = get_time();
        gauss_elim_serial(A_serial, b_serial, N);
        double end1 = get_time();
        cout << "串行算法耗时: " << (end1 - start1) << " 秒" << endl;

        // 测试 AVX 版本
        double start2 = get_time();
        gauss_elim_avx(A_avx, b_avx, N);
        double end2 = get_time();
        cout << "AVX 算法耗时: " << (end2 - start2) << " 秒" << endl;
        
        // 简单验证 (仅比较 b 数组的一个元素)
        if (abs(b_serial[N-1] - b_avx[N-1]) > 1e-5) {
             cout << "警告：结果不一致！" << endl;
        }

        free(A_serial); free(b_serial);
        free(A_avx); free(b_avx);
    }
    return 0;
}
