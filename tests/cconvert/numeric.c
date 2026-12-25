/* numeric kernels: Mandelbrot, Van der Pol by RK4, Collatz */
#include <stdio.h>

long long mandelbrot(int size, int max_iter) {
    long long total = 0;
    for (int py = 0; py < size; py++) {
        double cy = -1.5 + 3.0 * py / size;
        for (int px = 0; px < size; px++) {
            double cx = -2.0 + 3.0 * px / size;
            double zx = 0.0, zy = 0.0;
            int it = 0;
            while (it < max_iter && zx * zx + zy * zy <= 4.0) {
                double nzx = zx * zx - zy * zy + cx;
                zy = 2.0 * zx * zy + cy;
                zx = nzx;
                it++;
            }
            total += it;
        }
    }
    return total;
}

double vanderpol(long long steps) {
    double x = 2.0, v = 0.0;
    const double dt = 0.001;
    for (long long s = 0; s < steps; s++) {
        double k1x = v;
        double k1v = (1.0 - x * x) * v - x;
        double x2 = x + 0.5 * dt * k1x;
        double v2 = v + 0.5 * dt * k1v;
        double k2x = v2;
        double k2v = (1.0 - x2 * x2) * v2 - x2;
        double x3 = x + 0.5 * dt * k2x;
        double v3 = v + 0.5 * dt * k2v;
        double k3x = v3;
        double k3v = (1.0 - x3 * x3) * v3 - x3;
        double x4 = x + dt * k3x;
        double v4 = v + dt * k3v;
        double k4x = v4;
        double k4v = (1.0 - x4 * x4) * v4 - x4;
        x += dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
        v += dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
    }
    return x + v;
}

long long collatz(long long limit) {
    long long best = 0, best_n = 0;
    for (long long n = 1; n < limit; n++) {
        long long x = n, steps = 0;
        while (x != 1) {
            if (x % 2 == 0) x = x / 2;
            else x = 3 * x + 1;
            steps++;
        }
        if (steps > best) { best = steps; best_n = n; }
    }
    return best_n * 1000 + best;
}

int main(void) {
    printf("mandelbrot %lld\n", mandelbrot(120, 100));
    printf("vanderpol %.16g\n", vanderpol(100000));
    printf("collatz %lld\n", collatz(30000));
    return 0;
}
