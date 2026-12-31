#include <iostream>
#include <vector>
using namespace std;

int sieve(int n) {
    vector<bool> comp(n + 1, false);
    int count = 0;
    for (int i = 2; i <= n; i++) {
        if (!comp[i]) {
            count++;
            for (long long j = (long long)i * i; j <= n; j += i) comp[j] = true;
        }
    }
    return count;
}

double matmul(int n) {
    vector<double> a(n * n), b(n * n), c(n * n, 0.0);
    for (int i = 0; i < n * n; i++) { a[i] = i % 7; b[i] = i % 5; }
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
        }
    double s = 0;
    for (int i = 0; i < n * n; i++) s += c[i];
    return s;
}

long long collatz(int limit) {
    long long best = 0;
    for (int s = 1; s < limit; s++) {
        long long x = s, steps = 0;
        while (x != 1) { x = (x % 2 == 0) ? x / 2 : 3 * x + 1; steps++; }
        if (steps > best) best = steps;
    }
    return best;
}

int main() {
    cout << sieve(5000000) << endl;
    cout << matmul(200) << endl;
    cout << collatz(300000) << endl;
    return 0;
}
