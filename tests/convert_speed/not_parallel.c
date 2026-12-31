#include <stdio.h>
#include <stdlib.h>

double prefix(int n) {
    double *a = calloc(n, sizeof(double));
    a[0] = 1.0;
    for (int i = 1; i < n; i++) {
        for (int k = 0; k < 2; k++) a[i] = a[i - 1] + 0.5;
    }
    double r = a[n - 1];
    free(a);
    return r;
}

long hist(int n) {
    long *h = calloc(10, sizeof(long));
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) h[(i * 7 + k) % 10] += 1;
    }
    long r = h[3];
    free(h);
    return r;
}

double fsum(int n) {
    double s = 0;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 4; k++) s += 0.1 * i + k;
    }
    return s;
}

void fill(double *a, int i) { a[i] = i; }

double calls(int n) {
    double *a = calloc(n, sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 2; k++) fill(a, (i + k) % n);
    }
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    free(a);
    return s;
}

int last(int n) {
    int x = 0;
    for (int i = 0; i < n; i++) {
        x = i;
        for (int k = 0; k < 2; k++) x += k;
    }
    return x;
}

int main(void) {
    printf("%g %ld %g %g %d\n", prefix(100000), hist(100000), fsum(1000), calls(1000), last(50));
    return 0;
}
