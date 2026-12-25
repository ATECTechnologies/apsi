/* sorting, structs, 2D arrays, switch, do-while, unsigned hashing, recursion, globals */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int x, y; } Point;
struct Body { double m; Point at; };

static int calls = 0;
static const char *names[] = {"zero", "one", "two", "three"};

int fib(int n) { calls++; return n < 2 ? n : fib(n - 1) + fib(n - 2); }

void sort(int *a, int n) {
    for (int i = 1; i < n; i++) {
        int v = a[i], j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

unsigned int fnv1a(const char *s) {
    unsigned int h = 2166136261u;
    for (int i = 0; i < (int)strlen(s); i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h;
}

const char *kind(int k) {
    switch (k) {
    case 0: return "none";
    case 1: case 2: return "small";
    case 3: return "three";
    default: return "big";
    }
}

Point add(Point a, Point b) { Point r = {a.x + b.x, a.y + b.y}; return r; }

int main(void) {
    int a[8] = {5, -3, 9, 0, 12, -7, 4, 4};
    sort(a, 8);
    for (int i = 0; i < 8; i++) printf("%d%s", a[i], i < 7 ? " " : "\n");
    int grid[3][4];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) grid[r][c] = r * 10 + c;
    int total = 0;
    for (int r = 0; r < 3; r++) for (int c = 0; c < 4; c++) total += grid[r][c];
    printf("grid %d %d\n", total, grid[2][3]);
    int f15 = fib(15);
    printf("fib %d calls %d\n", f15, calls);
    printf("fnv %u %08x\n", fnv1a("hello"), fnv1a("apsi"));
    for (int k = 0; k < 5; k++) printf("%s:%s ", k < 4 ? names[k] : "many", kind(k));
    printf("\n");
    Point p = {1, 2}, q = {10, 20};
    Point s = add(p, q);
    struct Body b = {2.5, {3, 4}};
    b.at = s;
    s.x = 99;
    printf("point %d %d body %.1f %d %d\n", p.x + q.x, s.y, b.m, b.at.x, b.at.y);
    int n = 0, i = 10;
    do { n += i; i -= 3; } while (i > 0);
    printf("do %d %d\n", n, i);
    long long big = 1;
    for (int k = 0; k < 39; k++) big *= 3;
    printf("big %lld %lld %lld\n", big, big / -7, big % -7);
    printf("neg %d %d %d %d\n", -17 / 5, -17 % 5, 17 / -5, 17 % -5);
    int x = -17, y = 5;
    printf("negv %d %d\n", x / y, x % y);
    double *w = malloc(5 * sizeof(double));
    for (int k = 0; k < 5; k++) w[k] = sqrt(k) * 1.5;
    printf("w %.4f %.3e %g %5.1f|%-6d|%+d\n", w[4], w[3], w[2], w[1], 42, 7);
    free(w);
    unsigned char ch = 250; ch += 10;
    short sh = 32767; sh++;
    printf("wrap %d %d %u\n", ch, sh, (unsigned)-1);
    char msg[] = "done";
    printf("%s %c%c %zu\n", msg, msg[0], 'X', strlen(msg));
    return total % 7;
}
