/* ANX's own support routines: what a C compiler's helper library gives (libgcc / compiler-rt) for the
   operations ANX x64 does not inline - 128-bit division and conversions - and the processor feature checks of
   __builtin_cpu_supports. Compiled by ANX C itself; linked into every program ANX builds. */
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned __int128 u128;
typedef __int128 i128;

static int clz128(u128 x) {
    u64 hi = (u64)(x >> 64), lo = (u64)x;
    if (hi) return __builtin_clzll(hi);
    if (lo) return 64 + __builtin_clzll(lo);
    return 128;
}

/* n / d and n % d, unsigned: 64-bit division when both fit, else shift and subtract from the top bit down */
static u128 udivmod(u128 n, u128 d, u128 *rem) {
    if (d == 0) { volatile int z = 0; z = 1 / z; }           /* (a division by zero traps, as the hardware's) */
    if ((n >> 64) == 0 && (d >> 64) == 0) {
        u64 a = (u64)n, b = (u64)d;
        if (rem) *rem = a % b;
        return a / b;
    }
    if (d > n) { if (rem) *rem = n; return 0; }
    int shift = clz128(d) - clz128(n);
    d <<= shift;
    u128 q = 0;
    for (int i = 0; i <= shift; i++) {
        q <<= 1;
        if (n >= d) { n -= d; q |= 1; }
        d >>= 1;
    }
    if (rem) *rem = n;
    return q;
}

u128 __udivti3(u128 n, u128 d) { return udivmod(n, d, 0); }
u128 __udivmodti4(u128 n, u128 d, u128 *r) { return udivmod(n, d, r); }
u128 __umodti3(u128 n, u128 d) { u128 r; udivmod(n, d, &r); return r; }
i128 __divti3(i128 n, i128 d) {
    int neg = (n < 0) != (d < 0);
    u128 q = udivmod(n < 0 ? -(u128)n : (u128)n, d < 0 ? -(u128)d : (u128)d, 0);
    return neg ? -(i128)q : (i128)q;
}
i128 __modti3(i128 n, i128 d) {
    u128 r;
    udivmod(n < 0 ? -(u128)n : (u128)n, d < 0 ? -(u128)d : (u128)d, &r);
    return n < 0 ? -(i128)r : (i128)r;
}

/* 128-bit integers to floating point, rounded once: the top 64 bits with a sticky bit for the rest */
static double u128_to_double(u128 u) {
    if ((u >> 64) == 0) return (double)(u64)u;
    int s = 64 - clz128(u);                                    /* bits above the low 64 */
    u64 top = (u64)(u >> s) | (u64)((u & (((u128)1 << s) - 1)) != 0);
    double r = (double)top;
    while (s >= 32) { r *= 4294967296.0; s -= 32; }
    while (s > 0) { r *= 2.0; s--; }
    return r;
}
static float u128_to_float(u128 u) {
    if ((u >> 64) == 0) return (float)(u64)u;
    int s = 64 - clz128(u);
    u64 top = (u64)(u >> s) | (u64)((u & (((u128)1 << s) - 1)) != 0);
    float r = (float)top;
    while (s > 0) { r *= 2.0f; s--; }
    return r;
}
double __floatuntidf(u128 u) { return u128_to_double(u); }
double __floattidf(i128 a) { return a < 0 ? -u128_to_double(-(u128)a) : u128_to_double((u128)a); }
float __floatuntisf(u128 u) { return u128_to_float(u); }
float __floattisf(i128 a) { return a < 0 ? -u128_to_float(-(u128)a) : u128_to_float((u128)a); }

/* floating point to 128-bit integers (toward zero): above 2^64 the value is an exact multiple of 2^64's parts */
u128 __fixunsdfti(double x) {
    if (!(x > 0)) return 0;
    if (x >= 340282366920938463463374607431768211456.0) return ~(u128)0;
    if (x < 18446744073709551616.0) return (u64)x;
    double hi = (double)(u64)(x / 18446744073709551616.0);
    u64 lo = (u64)(x - hi * 18446744073709551616.0);
    return ((u128)(u64)hi << 64) | lo;
}
i128 __fixdfti(double x) {
    if (x < 0) return -(i128)__fixunsdfti(-x);
    return (i128)__fixunsdfti(x);
}

/* __builtin_cpu_supports: cpuid and the operating system's saved register state (xgetbv) */
static int cpu_ready;
static unsigned cpu1_ecx, cpu1_edx, cpu7_ebx, cpu7_ecx, os_avx, os_avx512;
static int streq(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }
void __anx_cpu_init(void) {
    unsigned r[4];
    if (cpu_ready) return;
    __builtin_anx_cpuid(0, 0, r);
    unsigned max = r[0];
    __builtin_anx_cpuid(1, 0, r);
    cpu1_ecx = r[2]; cpu1_edx = r[3];
    if (max >= 7) { __builtin_anx_cpuid(7, 0, r); cpu7_ebx = r[1]; cpu7_ecx = r[2]; }
    if (cpu1_ecx & (1u << 27)) {                               /* OSXSAVE: which registers the system saves */
        u64 x = __builtin_anx_xgetbv(0);
        os_avx = (x & 6) == 6;
        os_avx512 = (x & 0xe6) == 0xe6;
    }
    cpu_ready = 1;
}
int __anx_cpu_supports(const char *f) {
    __anx_cpu_init();
    if (streq(f, "sse2")) return (cpu1_edx >> 26) & 1;
    if (streq(f, "sse3")) return cpu1_ecx & 1;
    if (streq(f, "ssse3")) return (cpu1_ecx >> 9) & 1;
    if (streq(f, "sse4.1")) return (cpu1_ecx >> 19) & 1;
    if (streq(f, "sse4.2")) return (cpu1_ecx >> 20) & 1;
    if (streq(f, "popcnt")) return (cpu1_ecx >> 23) & 1;
    if (streq(f, "avx")) return os_avx && ((cpu1_ecx >> 28) & 1);
    if (streq(f, "fma")) return os_avx && ((cpu1_ecx >> 12) & 1);
    if (streq(f, "avx2")) return os_avx && ((cpu7_ebx >> 5) & 1);
    if (streq(f, "bmi")) return (cpu7_ebx >> 3) & 1;
    if (streq(f, "bmi2")) return (cpu7_ebx >> 8) & 1;
    if (streq(f, "avx512f")) return os_avx512 && ((cpu7_ebx >> 16) & 1);
    if (streq(f, "avx512bw")) return os_avx512 && ((cpu7_ebx >> 30) & 1);
    if (streq(f, "avx512vl")) return os_avx512 && ((cpu7_ebx >> 31) & 1);
    return 0;
}

#if defined(__linux__)
/* what glibc keeps in its static libc_nonshared.a, not in libc.so: given here so no other library is needed */
int __cxa_atexit(void (*)(void *), void *, void *);
int atexit(void (*f)(void)) { return __cxa_atexit((void (*)(void *))f, 0, 0); }
#endif
