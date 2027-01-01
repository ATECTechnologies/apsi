/* y[t, o] = sum_b s[o, b] * sum_{i in block b} int8(W[o, i]) * x[t, i], blocks of 32 (apsi/hub_cpu.py: Q8_0).
   Compiled by ANX and loaded into the process; eight partial sums per block keep the adds independent. */
#include <stdint.h>
void apsi_hub_q8_rows(const int8_t *W, const float *S, const float *X, float *Y, int64_t o0, int64_t o1, int64_t I,
                      int64_t T, int64_t O) {
    int64_t nb = I / 32;
    for (int64_t o = o0; o < o1; o++) {
        const int8_t *wrow = W + o * I;
        const float *srow = S + o * nb;
        for (int64_t t = 0; t < T; t++) {
            const float *xrow = X + t * I;
            float acc = 0.0f;
            for (int64_t k = 0; k < nb; k++) {
                const int8_t *w = wrow + 32 * k;
                const float *x = xrow + 32 * k;
                float p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
                for (int j = 0; j < 32; j += 8) {
                    p0 += (float)w[j] * x[j];         p1 += (float)w[j + 1] * x[j + 1];
                    p2 += (float)w[j + 2] * x[j + 2]; p3 += (float)w[j + 3] * x[j + 3];
                    p4 += (float)w[j + 4] * x[j + 4]; p5 += (float)w[j + 5] * x[j + 5];
                    p6 += (float)w[j + 6] * x[j + 6]; p7 += (float)w[j + 7] * x[j + 7];
                }
                acc += (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))) * srow[k];
            }
            Y[t * O + o] = acc;
        }
    }
}
