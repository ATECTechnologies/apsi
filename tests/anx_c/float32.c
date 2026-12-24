/* float (single precision) in ANX's x86-64 code: arithmetic, conversions, comparisons with NaN, calls, structs,
   varargs, many arguments; printed as bits so any difference shows */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef struct { float x, y; } V2;
typedef struct { float a; double b; float c; } Mix;
static unsigned bits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static void show(const char *n, float f) { printf("%s %08x\n", n, bits(f)); }
static float add3(float a, float b, float c) { return a + b + c; }
static float many(float a, float b, float c, float d, float e, float f, float g, float h, float i, float j, float k) {
    return a - b + c * d - e / f + g * h - i + j * k;
}
static double mixed(float a, double b, int c, float d) { return a * b + c - d; }
V2 v2add(V2 p, V2 q) { V2 r = {p.x + q.x, p.y * q.y}; return r; }
Mix mk(float a) { Mix m = {a, (double)a * 3.0, -a}; return m; }
static float sum(const float *x, int n) { float s = 0; for (int i = 0; i < n; i++) s += x[i] * 0.5f; return s; }
static float pick(float a, float b, int c) { return c ? a : b; }
static int cmps(float a, float b) {
    return (a < b) | (a <= b) << 1 | (a > b) << 2 | (a >= b) << 3 | (a == b) << 4 | (a != b) << 5 |
           (!(a < b)) << 6 | isnan(a) << 7;
}
volatile float vz = 0.0f, vone = 1.0f, vbig = 3.0e38f, vtiny = 1.0e-38f;
int main(void) {
    float x = 1.1f, y = -2.25f, z = 1.0f / 3.0f;
    show("add", x + y); show("sub", x - y); show("mul", x * z); show("div", y / z);
    show("chain", x * y + z * x - y / x);
    show("neg", -x); show("negzero", -vz); show("abs", fabsf(y)); show("sqrt", sqrtf(x));
    show("inf", vbig * 10.0f); show("ovf", vbig + vbig); show("udf", vtiny * vtiny); show("sub_nrm", vtiny / 1024.0f);
    float nan = vz / vz;
    show("nan", nan == nan ? 1.0f : 0.0f);
    printf("cmp %d %d %d %d\n", cmps(x, y), cmps(y, x), cmps(x, x), cmps(nan, x));
    printf("cmpn %d %d\n", cmps(x, nan), cmps(nan, nan));
    int i = (int)(y * 3.7f); long long l = (long long)(x * 1e10f); unsigned u = (unsigned)(x * 3e9f / 1.1f);
    unsigned long long ul = (unsigned long long)(vbig / 1e20f);
    printf("toint %d %lld %u %llu\n", i, l, u, ul);
    show("fromint", (float)i); show("fromll", (float)(long long)123456789123LL); show("fromull", (float)18446744073709551615ULL);
    show("fromu", (float)4294967295u); show("fromll2", (float)(long long)-9007199254740993LL);
    double d = x; float back = (float)(d * 1.0000001);
    printf("ext %.17g\n", d); show("trunc", back); show("truncbig", (float)1e300);
    show("calls", add3(x, y, z)); show("many", many(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.5f));
    printf("mixed %.17g\n", mixed(x, 2.5, 3, y));
    V2 p = {1.5f, 2.5f}, q = {-0.25f, 4.0f}; V2 r = v2add(p, q); show("v2x", r.x); show("v2y", r.y);
    Mix m = mk(x); show("mixa", m.a); printf("mixb %.17g\n", m.b); show("mixc", m.c);
    float arr[37]; for (int k = 0; k < 37; k++) arr[k] = (float)k * 0.1f - 1.7f;
    show("sum", sum(arr, 37));
    show("pick", pick(x, y, i & 1)); show("pick2", pick(x, y, 0));
    printf("printf %.9g %.3f %e\n", x, y, z);
    uint32_t w = 0x3fc00000u; float f; memcpy(&f, &w, 4); show("bitcast", f * 2.0f);
    float acc = 0.0f; for (int k = 1; k <= 1000; k++) acc += 1.0f / (float)k; show("harm", acc);
    float c1 = 0.1f; double c2 = c1 + 0.1; printf("const %.17g\n", c2);
    show("expf", expf(x)); show("powf", powf(x, y)); show("fminf", fminf(x, nan)); show("fmaxf", fmaxf(nan, y));
    show("floorf", floorf(y)); show("roundf", roundf(2.5f));
    return 0;
}
