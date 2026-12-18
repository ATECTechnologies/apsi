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

/* ANX x64's own helpers: everything through memory, so both calling conventions pass them alike */
void __anx_divmod128(u128 *out, const u128 *a, const u128 *b, int op) {
    i128 n = (i128)*a, d = (i128)*b;
    u128 r;
    switch (op) {
    case 0: *out = udivmod(*a, *b, 0); return;
    case 1: udivmod(*a, *b, &r); *out = r; return;
    case 2: {
        int neg = (n < 0) != (d < 0);
        u128 q = udivmod(n < 0 ? -(u128)n : (u128)n, d < 0 ? -(u128)d : (u128)d, 0);
        *out = neg ? -q : q; return; }
    default:
        udivmod(n < 0 ? -(u128)n : (u128)n, d < 0 ? -(u128)d : (u128)d, &r);
        *out = n < 0 ? -r : r; return;
    }
}
static double u128_to_double(u128 u);
static float u128_to_float(u128 u);
static u128 fixu(double x);
void __anx_i128_conv(void *out, const void *in, int kind) {
    i128 v = kind < 4 ? *(const i128 *)in : 0;
    switch (kind) {
    case 0: *(double *)out = v < 0 ? -u128_to_double(-(u128)v) : u128_to_double((u128)v); return;
    case 1: *(double *)out = u128_to_double((u128)v); return;
    case 2: *(float *)out = v < 0 ? -u128_to_float(-(u128)v) : u128_to_float((u128)v); return;
    case 3: *(float *)out = u128_to_float((u128)v); return;
    case 4: { double x = *(const double *)in; *(i128 *)out = x < 0 ? -(i128)fixu(-x) : (i128)fixu(x); return; }
    default: *(u128 *)out = fixu(*(const double *)in); return;
    }
}

#ifndef _WIN32
/* libgcc's names, for objects of other compilers linked in (Windows passes 128-bit values by address there) */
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

#endif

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
#ifndef _WIN32
double __floatuntidf(u128 u) { return u128_to_double(u); }
double __floattidf(i128 a) { return a < 0 ? -u128_to_double(-(u128)a) : u128_to_double((u128)a); }
float __floatuntisf(u128 u) { return u128_to_float(u); }
float __floattisf(i128 a) { return a < 0 ? -u128_to_float(-(u128)a) : u128_to_float((u128)a); }

#endif

/* floating point to 128-bit integers (toward zero): above 2^64 the value is an exact multiple of 2^64's parts */
static u128 fixu(double x) {
    if (!(x > 0)) return 0;
    if (x >= 340282366920938463463374607431768211456.0) return ~(u128)0;
    if (x < 18446744073709551616.0) return (u64)x;
    double hi = (double)(u64)(x / 18446744073709551616.0);
    u64 lo = (u64)(x - hi * 18446744073709551616.0);
    return ((u128)(u64)hi << 64) | lo;
}
#ifndef _WIN32
u128 __fixunsdfti(double x) { return fixu(x); }
i128 __fixdfti(double x) {
    if (x < 0) return -(i128)fixu(-x);
    return (i128)fixu(x);
}
#endif

#if defined(__x86_64__)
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
#else
void __anx_cpu_init(void) {}
int __anx_cpu_supports(const char *f) { (void)f; return 0; }   /* (x86 feature names: none on ARM64) */
#endif

#if defined(__linux__)
/* what glibc keeps in its static libc_nonshared.a, not in libc.so: given here so no other library is needed */
int __cxa_atexit(void (*)(void *), void *, void *);
int atexit(void (*f)(void)) { return __cxa_atexit((void (*)(void *))f, 0, 0); }
#endif

#if defined(__APPLE__) || defined(__aarch64__)
/* macOS and ARM64: thread-local variables {key or -1, size, initial bytes} (ANX C's lowering of __thread here, as on Windows:
   no __thread_vars section to build), each thread's copy made on first use and freed when the thread ends */
typedef unsigned long anx_key_t;
int pthread_key_create(anx_key_t *, void (*)(void *)); void *pthread_getspecific(anx_key_t);
int pthread_setspecific(anx_key_t, const void *); int pthread_key_delete(anx_key_t);
void *calloc(unsigned long, unsigned long); void *memcpy(void *, const void *, unsigned long); void free(void *);
typedef struct { long long key; long long size; const void *init; } AnxTls;
void *__anx_tls_addr(AnxTls *d) {
    long long k = __atomic_load_n(&d->key, __ATOMIC_ACQUIRE);
    if (k < 0) {
        anx_key_t nk;
        pthread_key_create(&nk, free);
        long long want = -1;
        if (!__atomic_compare_exchange_n(&d->key, &want, (long long)nk, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            pthread_key_delete(nk);                            /* (another thread made it first) */
            k = want;
        } else k = (long long)nk;
    }
    void *p = pthread_getspecific((anx_key_t)k);
    if (!p) {
        p = calloc(1, (unsigned long)(d->size ? d->size : 1));
        if (d->init) memcpy(p, d->init, (unsigned long)d->size);
        pthread_setspecific((anx_key_t)k, p);
    }
    return p;
}
#endif

#if defined(_WIN32)
/* Windows: what the Universal C Runtime keeps in its headers (printf and friends are inline functions over
   __stdio_common_*), thread-local variables, the fiber of the thread, directories (dirent), and the entry point. */
#include <stdarg.h>
#include <stddef.h>
typedef struct _ANX_FILE FILE;
FILE *__acrt_iob_func(unsigned);
int __stdio_common_vfprintf(unsigned long long, FILE *, const char *, void *, va_list);
int __stdio_common_vsprintf(unsigned long long, char *, size_t, const char *, void *, va_list);
int __stdio_common_vsscanf(unsigned long long, const char *, size_t, const char *, void *, va_list);
int __stdio_common_vfscanf(unsigned long long, FILE *, const char *, void *, va_list);
/* printf and friends: ANX's own formatting (anx_printf.c), so the digits are C's (a decimal tie rounds to even) and
   the same as on Linux and macOS; UCRT's would round 0.125 to "0.13". */
#include "anx_printf.c"
size_t fwrite(const void *, size_t, size_t, FILE *);
void *malloc(size_t);
void free(void *);
int vfprintf(FILE *f, const char *fmt, va_list ap) {
    char sb[1024]; va_list aq; va_copy(aq, ap);
    int n = anx_vsnprintf(sb, sizeof sb, fmt, ap);
    if (n < (int)sizeof sb) { va_end(aq); return fwrite(sb, 1, (size_t)n, f) == (size_t)n ? n : -1; }
    char *b = (char *)malloc((size_t)n + 1);
    if (!b) { va_end(aq); return -1; }
    anx_vsnprintf(b, (size_t)n + 1, fmt, aq); va_end(aq);
    int r = fwrite(b, 1, (size_t)n, f) == (size_t)n ? n : -1;
    free(b);
    return r;
}
int fprintf(FILE *f, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vfprintf(f, fmt, ap); va_end(ap); return r; }
int vprintf(const char *fmt, va_list ap) { return vfprintf(__acrt_iob_func(1), fmt, ap); }
int printf(const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vfprintf(__acrt_iob_func(1), fmt, ap); va_end(ap); return r; }
int vsnprintf(char *b, size_t n, const char *fmt, va_list ap) { return anx_vsnprintf(b, n, fmt, ap); }
int snprintf(char *b, size_t n, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vsnprintf(b, n, fmt, ap); va_end(ap); return r; }
int vsprintf(char *b, const char *fmt, va_list ap) { return anx_vsnprintf(b, (size_t)1 << 30, fmt, ap); }
int sprintf(char *b, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vsprintf(b, fmt, ap); va_end(ap); return r; }
int vsscanf(const char *s, const char *fmt, va_list ap) { return __stdio_common_vsscanf(0, s, (size_t)-1, fmt, 0, ap); }
int sscanf(const char *s, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vsscanf(s, fmt, ap); va_end(ap); return r; }
int fscanf(FILE *f, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = __stdio_common_vfscanf(0, f, fmt, 0, ap); va_end(ap); return r; }

/* thread-local variables: {TLS index or -1, size, initial bytes} (ANX C's lowering of __thread on Windows) */
unsigned long TlsAlloc(void); void *TlsGetValue(unsigned long); int TlsSetValue(unsigned long, void *);
void *calloc(size_t, size_t); void *memcpy(void *, const void *, size_t);
typedef struct { long long key; long long size; const void *init; } AnxTls;
void *__anx_tls_addr(AnxTls *d) {
    long long k = __atomic_load_n(&d->key, __ATOMIC_ACQUIRE);
    if (k < 0) {
        long long nk = (long long)TlsAlloc(), want = -1;
        if (!__atomic_compare_exchange_n(&d->key, &want, nk, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) nk = want;
        k = nk;
    }
    void *p = TlsGetValue((unsigned long)k);
    if (!p) {
        p = calloc(1, (size_t)d->size);
        if (d->init) memcpy(p, d->init, (size_t)d->size);
        TlsSetValue((unsigned long)k, p);
    }
    return p;
}

/* GetCurrentFiber(): the fiber data of the thread information block */
void *__anx_current_fiber(void) { return (void *)__builtin_anx_readgs(0x20); }

int _crt_atexit(void (*)(void));
int atexit(void (*f)(void)) { return _crt_atexit(f); }
float fabsf(float x) { union { float f; unsigned u; } v; v.f = x; v.u &= 0x7fffffffu; return v.f; }
size_t strnlen(const char *s, size_t n) { size_t k = 0; while (k < n && s[k]) k++; return k; }
void sincos(double x, double *s, double *c) { double sin(double), cos(double); *s = sin(x); *c = cos(x); }

/* directories: opendir / readdir / closedir over FindFirstFileA */
typedef struct { unsigned long attr; unsigned long t[6]; unsigned long sh, sl, r0, r1; char name[260]; char alt[14];
                 unsigned long ft, ct; unsigned short fl; } AnxFind;      /* (WIN32_FIND_DATAA: FILETIMEs are 4-aligned, cFileName at 44) */
void *FindFirstFileA(const char *, AnxFind *); int FindNextFileA(void *, AnxFind *); int FindClose(void *);
void *malloc(size_t); void free(void *); size_t strlen(const char *); char *strcpy(char *, const char *);
struct dirent { char d_name[260]; unsigned char d_type; };
typedef struct { void *h; int first; AnxFind fd; struct dirent ent; } DIR;
DIR *opendir(const char *path) {
    size_t n = strlen(path);
    char *pat = (char *)malloc(n + 3);
    strcpy(pat, path);
    if (n && path[n - 1] != '/' && path[n - 1] != '\\') pat[n++] = '\\';
    pat[n] = '*'; pat[n + 1] = 0;
    DIR *d = (DIR *)malloc(sizeof(DIR));
    d->h = FindFirstFileA(pat, &d->fd);
    free(pat);
    if (d->h == (void *)(long long)-1) { free(d); return 0; }
    d->first = 1;
    return d;
}
struct dirent *readdir(DIR *d) {
    if (!d->first && !FindNextFileA(d->h, &d->fd)) return 0;
    d->first = 0;
    strcpy(d->ent.d_name, d->fd.name);
    d->ent.d_type = (d->fd.attr & 0x10) ? 4 : 8;
    return &d->ent;
}
int closedir(DIR *d) { FindClose(d->h); free(d); return 0; }

/* the entry point: the C runtime's arguments and environment, main, exit with its result */
int _configure_narrow_argv(int); int _initialize_narrow_environment(void); void _set_app_type(int);
int *__p___argc(void); char ***__p___argv(void); void exit(int);
int main(int, char **);
/* APSI_CRASH_TRACE=1: an access violation (or any fatal exception) prints its code and the address in the image,
   which `APSI_ANX_MAP=1` builds' .map file turns into a function name */
typedef struct { unsigned long code, flags; void *rec, *addr; } AnxExcRec;
typedef struct { AnxExcRec *rec; void *ctx; } AnxExcPtrs;
void *AddVectoredExceptionHandler(unsigned long, long (*)(AnxExcPtrs *));
void *GetModuleHandleA(const char *); void *GetStdHandle(unsigned long);
int WriteFile(void *, const void *, unsigned long, unsigned long *, void *);
char *getenv(const char *);
int GetModuleHandleExA(unsigned long, const void *, void **);
unsigned long GetModuleFileNameA(void *, char *, unsigned long);
static void anx_out(const char *m, unsigned long n) { unsigned long w; WriteFile(GetStdHandle((unsigned long)-12), m, n, &w, 0); }
static void anx_hexline(const char *label, unsigned long long v) {
    char m[64]; unsigned long n = 0;
    while (label[n]) { m[n] = label[n]; n++; }
    for (int i = 15; i >= 0; i--) { m[n + i] = "0123456789abcdef"[v & 15]; v >>= 4; }
    n += 16; m[n++] = '\n'; anx_out(m, n);
}
static long anx_crash(AnxExcPtrs *e) {
    unsigned long c = e->rec->code;
    if (c == 0xC0000005 || c == 0xC00000FD || c == 0xC000001D || c == 0xC0000094 || c == 0xC0000409) {
        unsigned long long base = (unsigned long long)GetModuleHandleA(0), at = (unsigned long long)e->rec->addr;
        unsigned long size = *(unsigned long *)(base + *(unsigned *)(base + 0x3C) + 0x50);
        anx_hexline("anx: exception ", c);
        void *mod = 0; char name[260];
        if (GetModuleHandleExA(6, e->rec->addr, &mod) && mod) {           /* FROM_ADDRESS | UNCHANGED_REFCOUNT */
            unsigned long n = GetModuleFileNameA(mod, name, 259); anx_out("  in ", 5); anx_out(name, n); anx_out("\n", 1);
            anx_hexline("  at offset ", at - (unsigned long long)mod);
        }
        unsigned long long *sp = *(unsigned long long **)((char *)e->ctx + 0x98);   /* CONTEXT.Rsp */
        for (int k = 0, shown = 0; k < 512 && shown < 16; k++)
            if (sp[k] >= base && sp[k] < base + size) { anx_hexline("  called from image+", sp[k] - base); shown++; }
    }
    return 0;                                                 /* EXCEPTION_CONTINUE_SEARCH */
}

void __anx_start(void) {
    if (getenv("APSI_CRASH_TRACE")) AddVectoredExceptionHandler(1, anx_crash);
    _set_app_type(1);                                         /* a console application */
    _configure_narrow_argv(2);                                /* _crt_argv_unexpanded_arguments */
    _initialize_narrow_environment();
    exit(main(*__p___argc(), *__p___argv()));
}
#endif
