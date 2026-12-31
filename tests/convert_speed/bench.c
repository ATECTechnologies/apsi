#include <stdio.h>
#include <stdlib.h>

int sieve(int n) {
    char *comp = calloc(n + 1, 1);
    int count = 0;
    for (int i = 2; i <= n; i++) {
        if (!comp[i]) {
            count++;
            for (long j = (long)i * i; j <= n; j += i) comp[j] = 1;
        }
    }
    free(comp);
    return count;
}

double matmul(int n) {
    double *a = malloc(sizeof(double) * n * n), *b = malloc(sizeof(double) * n * n);
    double *c = calloc(n * n, sizeof(double));
    for (int i = 0; i < n * n; i++) { a[i] = i % 7; b[i] = i % 5; }
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
    double s = 0;
    for (int i = 0; i < n * n; i++) s += c[i];
    free(a); free(b); free(c);
    return s;
}

long collatz(int limit) {
    long best = 0;
    for (int s = 1; s < limit; s++) {
        long x = s, steps = 0;
        while (x != 1) { x = (x % 2 == 0) ? x / 2 : 3 * x + 1; steps++; }
        if (steps > best) best = steps;
    }
    return best;
}

int main(void) {
    printf("%d\n", sieve(5000000));
    printf("%g\n", matmul(200));
    printf("%ld\n", collatz(300000));
    return 0;
}
