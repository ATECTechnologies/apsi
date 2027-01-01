/* Apsi's C library: numbers from text (strtod correctly rounded: exact big-integer arithmetic when the quick
   path cannot decide), integers, sorting, searching, random numbers, paths, running a command. */
#include "sys.h"

void *malloc(size_t); void free(void *); void *memcpy(void *, const void *, size_t); size_t strlen(const char *);
void *memset(void *, int, size_t);
typedef unsigned long long u64;
typedef unsigned int u32;

static int isspace_(int c) { return c == ' ' || (unsigned)c - '\t' < 5; }
static int lower_(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int prefix_ci(const char *s, const char *w) { while (*w) if (lower_((unsigned char)*s++) != *w++) return 0; return 1; }

/* ---- big unsigned integers: 32-bit limbs, least significant first */
#define BN 320
typedef struct { int n; u32 d[BN]; } Big;
static void big_set(Big *a, u64 v) { a->n = 0; while (v) { a->d[a->n++] = (u32)v; v >>= 32; } }
static void big_mul_small(Big *a, u32 m) {
    u64 c = 0;
    for (int k = 0; k < a->n; k++) { u64 t = (u64)a->d[k] * m + c; a->d[k] = (u32)t; c = t >> 32; }
    if (c) a->d[a->n++] = (u32)c;
}
static void big_add_small(Big *a, u32 v) {
    u64 c = v;
    for (int k = 0; k < a->n && c; k++) { u64 t = (u64)a->d[k] + c; a->d[k] = (u32)t; c = t >> 32; }
    if (c) a->d[a->n++] = (u32)c;
}
static void big_pow10(Big *a, int e) {               /* a *= 10^e */
    while (e >= 9) { big_mul_small(a, 1000000000u); e -= 9; }
    static const u32 p[] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    if (e) big_mul_small(a, p[e]);
}
static int big_bits(const Big *a) {
    if (!a->n) return 0;
    return 32 * (a->n - 1) + (32 - __builtin_clz(a->d[a->n - 1]));
}
static void big_shl(Big *a, int s) {
    if (!a->n || !s) return;
    int w = s / 32, b = s % 32;
    int n = a->n + w + 1;
    for (int k = n - 1; k >= 0; k--) {
        int src = k - w;
        u64 hi = src >= 0 && src < a->n ? a->d[src] : 0, lo = src - 1 >= 0 && src - 1 < a->n ? a->d[src - 1] : 0;
        a->d[k] = b ? (u32)((hi << b) | (lo >> (32 - b))) : (u32)hi;
    }
    a->n = n;
    while (a->n && !a->d[a->n - 1]) a->n--;
}
static int big_bit(const Big *a, int i) { return i / 32 < a->n ? (a->d[i / 32] >> (i % 32)) & 1 : 0; }
static int big_low_nonzero(const Big *a, int bits) {  /* any of the lowest `bits` bits set */
    for (int k = 0; k < bits / 32 && k < a->n; k++) if (a->d[k]) return 1;
    if (bits % 32 && bits / 32 < a->n && (a->d[bits / 32] & ((1u << (bits % 32)) - 1))) return 1;
    return 0;
}
/* q = u / v, returns whether the remainder is not zero (Knuth's algorithm D) */
static int big_div(const Big *u, const Big *v, Big *q) {
    if (v->n == 1) {
        u64 r = 0;
        q->n = u->n;
        for (int k = u->n - 1; k >= 0; k--) { u64 t = (r << 32) | u->d[k]; q->d[k] = (u32)(t / v->d[0]); r = t % v->d[0]; }
        while (q->n && !q->d[q->n - 1]) q->n--;
        return r != 0;
    }
    if (u->n < v->n) { q->n = 0; return u->n != 0; }
    static __thread Big un, vn;
    int s = __builtin_clz(v->d[v->n - 1]);
    vn = *v; big_shl(&vn, s);
    un = *u; big_shl(&un, s);
    if (un.n == u->n) un.d[un.n] = 0;
    int m = u->n - v->n, n = v->n;
    if (un.n < u->n + 1) { for (int k = un.n; k <= u->n; k++) un.d[k] = 0; }
    q->n = m + 1;
    for (int j = m; j >= 0; j--) {
        u64 num = ((u64)un.d[j + n] << 32) | un.d[j + n - 1];
        u64 qh = num / vn.d[n - 1], rh = num % vn.d[n - 1];
        while (qh >> 32 || qh * vn.d[n - 2] > ((rh << 32) | un.d[j + n - 2])) {
            qh--; rh += vn.d[n - 1];
            if (rh >> 32) break;
        }
        long long borrow = 0; u64 carry = 0;
        for (int i = 0; i < n; i++) {
            u64 p = qh * vn.d[i] + carry; carry = p >> 32;
            long long t = (long long)un.d[i + j] - (long long)(u32)p + borrow;
            un.d[i + j] = (u32)t; borrow = t >> 32;
        }
        long long t = (long long)un.d[j + n] - (long long)carry + borrow;
        un.d[j + n] = (u32)t;
        if (t < 0) {                                    /* (one too many: add back) */
            qh--;
            u64 c = 0;
            for (int i = 0; i < n; i++) { u64 s2 = (u64)un.d[i + j] + vn.d[i] + c; un.d[i + j] = (u32)s2; c = s2 >> 32; }
            un.d[j + n] += (u32)c;
        }
        q->d[j] = (u32)qh;
    }
    while (q->n && !q->d[q->n - 1]) q->n--;
    for (int k = 0; k < n; k++) if (un.d[k]) return 1;
    return 0;
}

/* q * 2^-s (+ something below q's last bit when sticky), rounded to nearest even in a format of p bits whose
   smallest normal exponent is emin and largest emax; the result's bits (sign left out), *range set when it is
   out of range (infinite, or rounded to a subnormal or zero) */
static u64 round_to(Big *q, long s, int sticky, int p, int emin, int emax, int *range) {
    int bq = big_bits(q);
    if (!bq) { *range = sticky; return 0; }
    long e2 = (long)bq - 1 - s;                        /* value in [2^e2, 2^(e2+1)) */
    int prec = p;
    if (e2 < emin) prec = p - (int)(emin - e2);        /* subnormal: fewer bits */
    u64 mant;
    long exp2;                                         /* value = mant * 2^exp2 */
    if (prec < 0) { *range = 1; return 0; }
    int shift = bq - prec;
    if (shift <= 0) {
        mant = 0; for (int k = q->n - 1; k >= 0; k--) mant = (mant << 32) | q->d[k];
        mant <<= -shift; exp2 = -s + shift;
        if (sticky) { /* (only when q has fewer bits than the format: cannot happen with the callers' shifts) */ }
    } else {
        mant = 0;
        for (int i = bq - 1; i >= shift; i--) mant = (mant << 1) | (u64)big_bit(q, i);
        int half = big_bit(q, shift - 1);
        int rest = sticky || big_low_nonzero(q, shift - 1);
        if (half && (rest || (mant & 1))) mant++;
        exp2 = -s + shift;
        if (prec > 0 && mant >> prec) { mant >>= 1; exp2++; }   /* (rounded up to the next power of two) */
        else if (prec == 0 && mant) { /* the smallest subnormal */ }
    }
    if (!mant) { *range = 1; return 0; }
    int bl = 64 - __builtin_clzll(mant);
    long E = bl - 1 + exp2;
    if (E > emax) { *range = 1; return (u64)(emax - emin + 2) << (p - 1); }   /* infinity */
    if (E >= emin) {
        *range = 0;
        return ((u64)(E - emin + 1) << (p - 1)) | ((mant << (p - bl)) & (((u64)1 << (p - 1)) - 1));
    }
    *range = 1;                                        /* subnormal: mant * 2^exp2 = m * 2^(emin - p + 1) */
    long sh = exp2 - (emin - p + 1);
    return sh >= 0 ? mant << sh : mant >> -sh;
}

static double bits_d(u64 b) { double d; memcpy(&d, &b, 8); return d; }
static float bits_f(u32 b) { float f; memcpy(&f, &b, 4); return f; }

#define MAXD 800
/* text to a float of p bits (53: double, 24: float): the bits, with the sign */
static u64 parse_float(const char *s, char **end, int p, int emin, int emax, int *range) {
    const char *t = s;
    u64 sign = 0;
    int tb = p == 53 ? 64 : 32;
    while (isspace_((unsigned char)*t)) t++;
    if (*t == '+' || *t == '-') { if (*t == '-') sign = (u64)1 << (tb - 1); t++; }
    u64 inf = (u64)(emax - emin + 2) << (p - 1);
    *range = 0;
    if (prefix_ci(t, "inf")) { t += 3; if (prefix_ci(t, "inity")) t += 5; if (end) *end = (char *)t; return sign | inf; }
    if (prefix_ci(t, "nan")) {
        t += 3;
        if (*t == '(') { const char *u = t + 1; while ((*u >= '0' && *u <= '9') || ((*u | 32) >= 'a' && (*u | 32) <= 'z') || *u == '_') u++; if (*u == ')') t = u + 1; }
        if (end) *end = (char *)t;
        return sign | inf | ((u64)1 << (p - 2));
    }
    static __thread Big q, m;
    if (t[0] == '0' && (t[1] | 32) == 'x' &&
        ((t[2] >= '0' && t[2] <= '9') || ((t[2] | 32) >= 'a' && (t[2] | 32) <= 'f') ||
         (t[2] == '.' && ((t[3] >= '0' && t[3] <= '9') || ((t[3] | 32) >= 'a' && (t[3] | 32) <= 'f'))))) {
        t += 2;
        u64 v = 0; int sticky = 0, any = 0; long e = 0, dot = 0;
        for (;; t++) {
            int c = (unsigned char)*t, d;
            if (c == '.' && !dot) { dot = 1; continue; }
            if (c >= '0' && c <= '9') d = c - '0'; else if ((c | 32) >= 'a' && (c | 32) <= 'f') d = (c | 32) - 'a' + 10; else break;
            any = 1;
            if (v >> 60) { if (d) sticky = 1; if (!dot) e += 4; }
            else { v = v * 16 + (u64)d; if (dot) e -= 4; }
        }
        if (!any) { if (end) *end = (char *)s; return 0; }
        if ((*t | 32) == 'p') {
            const char *u = t + 1; int es = 1; long x = 0;
            if (*u == '+' || *u == '-') { if (*u == '-') es = -1; u++; }
            if (*u >= '0' && *u <= '9') { while (*u >= '0' && *u <= '9') { if (x < 100000) x = x * 10 + (*u - '0'); u++; } e += es * x; t = u; }
        }
        if (end) *end = (char *)t;
        big_set(&q, v);
        long sh = 0;
        if (v && big_bits(&q) < p + 2) { sh = p + 2 - big_bits(&q); big_shl(&q, (int)sh); }
        return sign | round_to(&q, sh - e, sticky, p, emin, emax, range);
    }
    char dig[MAXD + 2]; int nd = 0, any = 0, dropped = 0;
    long e10 = 0;
    const char *u = t;
    while (*u == '0') { u++; any = 1; }
    for (; *u >= '0' && *u <= '9'; u++) { any = 1; if (nd < MAXD) dig[nd++] = (char)(*u - '0'); else { if (*u != '0') dropped = 1; e10++; } }
    if (*u == '.') {
        u++;
        if (!nd) while (*u == '0') { u++; e10--; any = 1; }
        for (; *u >= '0' && *u <= '9'; u++) { any = 1; if (nd < MAXD) { dig[nd++] = (char)(*u - '0'); e10--; } else if (*u != '0') dropped = 1; }
    }
    if (!any) { if (end) *end = (char *)s; return 0; }
    if ((*u | 32) == 'e') {
        const char *w = u + 1; int es = 1; long x = 0;
        if (*w == '+' || *w == '-') { if (*w == '-') es = -1; w++; }
        if (*w >= '0' && *w <= '9') { while (*w >= '0' && *w <= '9') { if (x < 100000000) x = x * 10 + (*w - '0'); w++; } e10 += es * x; u = w; }
    }
    if (end) *end = (char *)u;
    while (nd && !dig[nd - 1]) { nd--; e10++; }         /* (trailing zeros: into the exponent) */
    if (!nd) return sign;
    if (dropped) { dig[nd++] = 1; e10--; }              /* (more digits than kept, not all zero: a nudge up) */
    if (nd + e10 > 330) { *range = 1; return sign | inf; }
    if (nd + e10 < -360) { *range = 1; return sign; }
    if (p == 53 && nd <= 15 && e10 >= -22 && e10 <= 22) {   /* the quick path: both exact, one rounding */
        static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14,
                                     1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
        u64 v = 0; for (int k = 0; k < nd; k++) v = v * 10 + (u64)dig[k];
        double d = (double)v;
        d = e10 >= 0 ? d * p10[e10] : d / p10[-e10];
        u64 b; memcpy(&b, &d, 8);
        return sign | b;
    }
    q.n = 0;
    for (int k = 0; k < nd; k++) { big_mul_small(&q, 10); big_add_small(&q, (u32)dig[k]); }
    if (e10 >= 0) {
        big_pow10(&q, (int)e10);
        return sign | round_to(&q, 0, 0, p, emin, emax, range);
    }
    big_set(&m, 1); big_pow10(&m, (int)-e10);
    int s = big_bits(&m) - big_bits(&q) + p + 3;
    if (s < 0) s = 0;
    big_shl(&q, s);
    static __thread Big quo;
    int rem = big_div(&q, &m, &quo);
    return sign | round_to(&quo, s, rem, p, emin, emax, range);
}
double strtod(const char *s, char **end) {
    int range;
    double d = bits_d(parse_float(s, end, 53, -1022, 1023, &range));
    if (range) *__errno_location() = 34;
    return d;
}
long double strtold(const char *s, char **end) { return strtod(s, end); }
float strtof(const char *s, char **end) {
    int range;
    float f = bits_f((u32)parse_float(s, end, 24, -126, 127, &range));
    if (range) *__errno_location() = 34;
    return f;
}
double atof(const char *s) { return strtod(s, 0); }

/* ---- integers */
static u64 to_u(const char *s, char **end, int base, int *neg, int *over) {
    const char *t = s;
    while (isspace_((unsigned char)*t)) t++;
    *neg = 0; *over = 0;
    if (*t == '+' || *t == '-') { *neg = *t == '-'; t++; }
    if ((base == 0 || base == 16) && t[0] == '0' && (t[1] | 32) == 'x' &&
        ((t[2] >= '0' && t[2] <= '9') || ((t[2] | 32) >= 'a' && (t[2] | 32) <= 'f'))) { t += 2; base = 16; }
    else if (base == 0 && t[0] == '0' && (t[1] | 32) == 'b' && (t[2] == '0' || t[2] == '1')) { t += 2; base = 2; }
    else if (base == 0) base = *t == '0' ? 8 : 10;
    if (base < 2 || base > 36) { *__errno_location() = 22; if (end) *end = (char *)s; return 0; }
    u64 v = 0; int any = 0;
    for (;; t++) {
        int c = (unsigned char)*t, d;
        if (c >= '0' && c <= '9') d = c - '0'; else if ((c | 32) >= 'a' && (c | 32) <= 'z') d = (c | 32) - 'a' + 10; else break;
        if (d >= base) break;
        any = 1;
        if (v > (~(u64)0 - (u64)d) / (u64)base) *over = 1; else v = v * (u64)base + (u64)d;
    }
    if (end) *end = (char *)(any ? t : s);
    return v;
}
long long strtoll(const char *s, char **end, int base) {
    int neg, over; u64 v = to_u(s, end, base, &neg, &over);
    if (over || (!neg && v > 0x7fffffffffffffffULL) || (neg && v > 0x8000000000000000ULL)) {
        *__errno_location() = 34; return neg ? (long long)0x8000000000000000ULL : 0x7fffffffffffffffLL;
    }
    return neg ? (long long)(0 - v) : (long long)v;
}
#ifdef _WIN32                                          /* (long is 32 bits there) */
long strtol(const char *s, char **end, int base) {
    long long v = strtoll(s, end, base);
    if (v > 2147483647LL) { *__errno_location() = 34; return 2147483647L; }
    if (v < -2147483647LL - 1) { *__errno_location() = 34; return -2147483647L - 1; }
    return (long)v;
}
#else
long strtol(const char *s, char **end, int base) { return (long)strtoll(s, end, base); }
#endif
long long strtoimax(const char *s, char **end, int base) { return strtoll(s, end, base); }
unsigned long long strtoull(const char *s, char **end, int base) {
    int neg, over; u64 v = to_u(s, end, base, &neg, &over);
    if (over) { *__errno_location() = 34; return ~0ULL; }
    return neg ? 0 - v : v;
}
#ifdef _WIN32
unsigned long strtoul(const char *s, char **end, int base) {
    const char *t = s; while (*t == ' ' || (unsigned)*t - '\t' < 5) t++;
    int neg = *t == '-';
    unsigned long long v = strtoull(s, end, base);
    unsigned long long m = neg ? (unsigned long long)-(long long)v : v;
    if (m > 4294967295ULL && !(neg && (long long)v >= -4294967295LL)) { *__errno_location() = 34; return 4294967295UL; }
    return (unsigned long)v;
}
#else
unsigned long strtoul(const char *s, char **end, int base) { return (unsigned long)strtoull(s, end, base); }
#endif
unsigned long long strtoumax(const char *s, char **end, int base) { return strtoull(s, end, base); }
int atoi(const char *s) { return (int)strtol(s, 0, 10); }
long atol(const char *s) { return strtol(s, 0, 10); }
long long atoll(const char *s) { return strtoll(s, 0, 10); }
int abs(int x) { return x < 0 ? -x : x; }
long labs(long x) { return x < 0 ? -x : x; }
long long llabs(long long x) { return x < 0 ? -x : x; }
typedef struct { int quot, rem; } div_t;
typedef struct { long quot, rem; } ldiv_t;
div_t div(int a, int b) { div_t r = {a / b, a % b}; return r; }
ldiv_t ldiv(long a, long b) { ldiv_t r = {a / b, a % b}; return r; }

/* ---- sorting: merge sort (stable: equal elements keep their order, as glibc's qsort does when it can) */
static void msort(char *a, char *tmp, size_t n, size_t w, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    if (n <= 8) {                                      /* insertion sort */
        for (size_t i = 1; i < n; i++) {
            size_t j = i;
            memcpy(tmp, a + i * w, w);
            while (j > 0 && cmp(a + (j - 1) * w, tmp) > 0) { memcpy(a + j * w, a + (j - 1) * w, w); j--; }
            memcpy(a + j * w, tmp, w);
        }
        return;
    }
    size_t h = n / 2;
    msort(a, tmp, h, w, cmp);
    msort(a + h * w, tmp, n - h, w, cmp);
    if (cmp(a + (h - 1) * w, a + h * w) <= 0) return;  /* (already in order) */
    memcpy(tmp, a, h * w);
    size_t i = 0, j = h, k = 0;
    while (i < h && j < n) {
        if (cmp(a + j * w, tmp + i * w) < 0) { memcpy(a + k * w, a + j * w, w); j++; }
        else { memcpy(a + k * w, tmp + i * w, w); i++; }
        k++;
    }
    if (i < h) memcpy(a + k * w, tmp + i * w, (h - i) * w);
}
void qsort(void *base, size_t n, size_t w, int (*cmp)(const void *, const void *)) {
    if (n < 2 || !w) return;
    char sb[4096];
    size_t need = (n / 2 + 1) * w;
    if (need < w * 9) need = w * 9;
    char *tmp = need <= sizeof sb ? sb : (char *)malloc(need);
    if (!tmp) {                                        /* no memory: a heap sort (not stable) */
        char *a = (char *)base, t[256];
        for (size_t i = 1; i < n; i++)
            for (size_t j = i; j > 0 && cmp(a + (j - 1) * w, a + j * w) > 0; j--)
                for (size_t b = 0; b < w; b += sizeof t) {
                    size_t m = w - b < sizeof t ? w - b : sizeof t;
                    memcpy(t, a + j * w + b, m); memcpy(a + j * w + b, a + (j - 1) * w + b, m); memcpy(a + (j - 1) * w + b, t, m);
                }
        return;
    }
    msort((char *)base, tmp, n, w, cmp);
    if (tmp != sb) free(tmp);
}
void *bsearch(const void *key, const void *base, size_t n, size_t w, int (*cmp)(const void *, const void *)) {
    const char *a = (const char *)base;
    while (n) {
        size_t h = n / 2;
        int c = cmp(key, a + h * w);
        if (!c) return (void *)(a + h * w);
        if (c > 0) { a += (h + 1) * w; n -= h + 1; } else n = h;
    }
    return 0;
}

/* ---- random numbers: rand / random as glibc's additive generator (TYPE_3: the same sequence for a seed) */
static int r_tab[34 + 310];
static int r_i, r_j, r_seeded;
static volatile int r_lock;
static void r_seed(unsigned s) {
    static int t[34];
    t[0] = (int)(s ? s : 1);
    for (int i = 1; i < 31; i++) {
        long long hi = t[i - 1] / 127773, lo = t[i - 1] % 127773;
        long long w = 16807 * lo - 2836 * hi;
        if (w < 0) w += 2147483647;
        t[i] = (int)w;
    }
    for (int i = 0; i < 31; i++) r_tab[i] = t[i];
    r_i = 3; r_j = 0;                                   /* fptr = &state[3], rptr = &state[0] (SEP 3) */
    r_seeded = 1;
    for (int k = 0; k < 310; k++) {                     /* (the first 310 outputs are thrown away) */
        r_tab[r_i] += r_tab[r_j];
        if (++r_i >= 31) r_i = 0;
        if (++r_j >= 31) r_j = 0;
    }
}
long random(void) {
    __lock(&r_lock);
    if (!r_seeded) r_seed(1);
    r_tab[r_i] += r_tab[r_j];
    long r = (long)((unsigned)r_tab[r_i] >> 1);
    if (++r_i >= 31) r_i = 0;
    if (++r_j >= 31) r_j = 0;
    __unlock(&r_lock);
    return r;
}
void srandom(unsigned s) { __lock(&r_lock); r_seed(s); __unlock(&r_lock); }
int rand(void) { return (int)random(); }
void srand(unsigned s) { srandom(s); }
int rand_r(unsigned *s) { *s = *s * 1103515245u + 12345u; return (int)((*s >> 16) & 0x7fff); }
static u64 d48 = 0x1234ABCD330EULL;
double drand48(void) { d48 = (d48 * 0x5DEECE66DULL + 0xB) & 0xFFFFFFFFFFFFULL; return (double)d48 / 281474976710656.0; }
void srand48(long s) { d48 = ((u64)(unsigned)s << 16) | 0x330E; }
long lrand48(void) { d48 = (d48 * 0x5DEECE66DULL + 0xB) & 0xFFFFFFFFFFFFULL; return (long)(d48 >> 17); }

/* ---- paths and commands */
#ifndef _WIN32                                         /* (Linux's: the kernel's paths and processes) */
char *realpath(const char *path, char *resolved) {
    long fd = __sc4(SYS_openat, -100, path, 010000000 | 02000000, 0);   /* O_PATH | O_CLOEXEC */
    if (fd < 0) { *__errno_location() = (int)-fd; return 0; }
    char proc[32] = "/proc/self/fd/";
    int k = 14; long v = fd; char tmp[16]; int n = 0;
    do tmp[n++] = (char)('0' + v % 10); while (v /= 10);
    while (n) proc[k++] = tmp[--n];
    proc[k] = 0;
    char buf[4096];
    long r = __sc4(SYS_readlinkat, -100, proc, buf, sizeof buf - 1);
    __sc1(SYS_close, fd);
    if (r < 0) { *__errno_location() = (int)-r; return 0; }
    buf[r] = 0;
    if (!resolved) { resolved = (char *)malloc((size_t)r + 1); if (!resolved) return 0; }
    memcpy(resolved, buf, (size_t)r + 1);
    return resolved;
}
char *mkdtemp(char *t);
int mkstemps(char *t, int suffix) {
    size_t n = strlen(t);
    if (n < 6 + (size_t)suffix) { *__errno_location() = 22; return -1; }
    char *x = t + n - suffix - 6;
    for (int k = 0; k < 6; k++) if (x[k] != 'X') { *__errno_location() = 22; return -1; }
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    for (int tries = 0; tries < 100; tries++) {
        unsigned char rnd[6];
        __sc3(SYS_getrandom, rnd, 6, 0);
        for (int k = 0; k < 6; k++) x[k] = al[rnd[k] % 62];
        long fd = __sc4(SYS_openat, -100, t, 2 | 0100 | 0200 | 02000000, 0600);   /* O_RDWR|CREAT|EXCL|CLOEXEC */
        if (fd >= 0) return (int)fd;
        if (fd != -17) { *__errno_location() = (int)-fd; return -1; }
    }
    *__errno_location() = 17;
    return -1;
}
int mkstemp(char *t) { return mkstemps(t, 0); }
char *mkdtemp(char *t) {
    size_t n = strlen(t);
    if (n < 6) { *__errno_location() = 22; return 0; }
    char *x = t + n - 6;
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    for (int tries = 0; tries < 100; tries++) {
        unsigned char rnd[6];
        __sc3(SYS_getrandom, rnd, 6, 0);
        for (int k = 0; k < 6; k++) x[k] = al[rnd[k] % 62];
        long r = __sc3(SYS_mkdirat, -100, t, 0700);
        if (r == 0) return t;
        if (r != -17) { *__errno_location() = (int)-r; return 0; }
    }
    return 0;
}
int fork(void); int execve(const char *, char *const[], char *const[]); int waitpid(int, int *, int); void _exit(int);
int system(const char *cmd) {
    if (!cmd) return 1;
    int pid = fork();
    if (pid < 0) return -1;
    if (!pid) {
        char *argv[] = {(char *)"sh", (char *)"-c", (char *)cmd, 0};
        execve("/bin/sh", argv, environ);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && *__errno_location() == 4) ;
    return st;
}
#endif
