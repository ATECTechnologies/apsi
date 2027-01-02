/* Apsi's C library: mathematics.

   Every function is computed in double-double arithmetic (about 106 bits: a pair hi + lo of doubles) and rounded
   once to a double, so a result is the correctly rounded value except when the true value lies within about
   2^-100 of the middle between two doubles. π and 2/π are computed here (big-integer arithmetic, at the first
   call that needs them); no table of anyone else's is used.

   The common functions (exp, exp2, expm1, log, log2, log10, log1p, pow, sin, cos, tan, atan, atan2, asin, acos,
   sinh, cosh, tanh, erf) first try a fast way, Ziv's: small tables made here by the double-double functions at
   the first call, a short series, and a bound on the error; when the bound leaves the rounding certain, that is
   the same correctly rounded double, about 10 to 40 times sooner; otherwise the double-double way decides. */
#include "sys.h"

typedef unsigned long long u64;
typedef struct { double hi, lo; } dd;
/* __anx_math_set_slow(1): every function by its double-double way only (tests/test_libc_math.py compares the fast
   ways against it: the same bits) */
static int math_slow;
void __anx_math_set_slow(int on) { math_slow = on; }
int signgam;

static double mk(u64 b) { union { u64 u; double d; } v; v.u = b; return v.d; }    /* (no call: a register move) */
static u64 bits(double d) { union { u64 u; double d; } v; v.d = d; return v.u; }
#define INF (mk(0x7ff0000000000000ULL))
#define NAN_ (mk(0xfff8000000000000ULL))                 /* (the processor's own NaN for an invalid operation) */
static int isnan_(double x) { return (bits(x) & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }
static int isinf_(double x) { return (bits(x) & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL; }
static int isfin(double x) { return (bits(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL; }
static void erange(void) { *__errno_location() = 34; }
static void edom(void) { *__errno_location() = 33; }

/* ---- double-double arithmetic */
static dd two_sum(double a, double b) { double s = a + b, bb = s - a; dd r = {s, (a - (s - bb)) + (b - bb)}; return r; }
static dd qts(double a, double b) { double s = a + b; dd r = {s, b - (s - a)}; return r; }
static void split(double a, double *h, double *l) {
    if (a > 0x1p995 || a < -0x1p995) {                      /* (scaled down first: 2^27 a would overflow) */
        a *= 0x1p-28;
        double t = 134217729.0 * a, hh = t - (t - a);
        *h = hh * 0x1p28; *l = (a - hh) * 0x1p28;
        return;
    }
    double t = 134217729.0 * a;                            /* 2^27 + 1 */
    *h = t - (t - a); *l = a - *h;
}
static dd two_prod(double a, double b) {
    double p = a * b, ah, al, bh, bl;
    split(a, &ah, &al); split(b, &bh, &bl);
    dd r = {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
    return r;
}
static dd D(double x) { dd r = {x, 0}; return r; }
static dd add(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    s.lo += t.hi; s = qts(s.hi, s.lo); s.lo += t.lo;
    return qts(s.hi, s.lo);
}
static dd neg(dd a) { dd r = {-a.hi, -a.lo}; return r; }
static dd sub(dd a, dd b) { return add(a, neg(b)); }
static dd addd(dd a, double b) { dd s = two_sum(a.hi, b); s.lo += a.lo; return qts(s.hi, s.lo); }
static dd mul(dd a, dd b) { dd p = two_prod(a.hi, b.hi); p.lo += a.hi * b.lo + a.lo * b.hi; return qts(p.hi, p.lo); }
static dd muld(dd a, double b) { dd p = two_prod(a.hi, b); p.lo += a.lo * b; return qts(p.hi, p.lo); }
static dd divv(dd a, dd b) {
    double q1 = a.hi / b.hi;
    dd r = sub(a, muld(b, q1));
    double q2 = r.hi / b.hi;
    r = sub(r, muld(b, q2));
    double q3 = r.hi / b.hi;
    return addd(qts(q1, q2), q3);
}
static dd ddsqrt(dd a) {
    if (a.hi <= 0) return D(a.hi == 0 ? 0 : NAN_);
    double s = __builtin_sqrt(a.hi);
    dd r = sub(a, two_prod(s, s));
    return qts(s, r.hi / (2 * s));
}
static double rnd(dd a) { return a.hi + a.lo; }

/* 2^k as a double (k in the normal range); x * 2^k without errno (internal scaling, exact unless it underflows) */
static double pow2(int k) { return mk((u64)(k + 1023) << 52); }
static double sc(double x, int k) {
    while (k > 1000) { x *= 0x1p1000; k -= 1000; }
    while (k < -1000) { x *= 0x1p-1000; k += 1000; }
    return x * pow2(k);
}
double ldexp(double x, int e);
static double scale_round(dd v, int k) {
    if (v.hi == 0 || !isfin(v.hi)) return v.hi;
    int ex = (int)((bits(v.hi) >> 52) & 0x7ff) - 1023 + k;
    if (ex > 1023) { erange(); return v.hi > 0 ? INF : -INF; }
    if (ex >= -1022) return ldexp(rnd(v), k);
    double t = ldexp(v.hi, k);                             /* rounded into the subnormals; then the rest of v */
    double back = ldexp(t, -k);
    double rem = (v.hi - back) + v.lo;                     /* (v.hi - back: exact) */
    double half = sc(0.5, -1074 - k);                       /* half a subnormal step, before scaling */
    if (rem > half || (rem == half && (bits(t) & 1))) t += 0x1p-1074;
    else if (rem < -half || (rem == -half && (bits(t) & 1))) t -= 0x1p-1074;
    if (t == 0 || (bits(t) & 0x7ff0000000000000ULL) == 0) erange();
    return t;
}

/* ---- the bit functions */
double fabs(double x) { return mk(bits(x) & 0x7fffffffffffffffULL); }
float fabsf(float x) { return (float)fabs(x); }
double copysign(double x, double y) { return mk((bits(x) & 0x7fffffffffffffffULL) | (bits(y) & 0x8000000000000000ULL)); }
float copysignf(float x, float y) { return (float)copysign(x, y); }
double ldexp(double x, int e) {
    if (x == 0 || !isfin(x)) return x;
    u64 b = bits(x);
    int ex = (int)((b >> 52) & 0x7ff);
    if (!ex) { x *= 0x1p54; b = bits(x); ex = (int)((b >> 52) & 0x7ff) - 54; }   /* a subnormal: normalised */
    long ne = (long)ex + e;
    if (ne >= 0x7ff) { erange(); return copysign(INF, x); }
    if (ne > 0) return mk((b & 0x800fffffffffffffULL) | ((u64)ne << 52));
    if (ne < -53) { erange(); return copysign(0.0, x); }
    /* into the subnormals: one rounding, to nearest even */
    u64 m = (b & 0xfffffffffffffULL) | 0x10000000000000ULL;
    int sh = (int)(1 - ne);                                  /* 1 .. 54 */
    u64 q = m >> sh, r = m & ((1ULL << sh) - 1), half = 1ULL << (sh - 1);
    if (r > half || (r == half && (q & 1))) q++;
    if (!q || q < 0x10000000000000ULL) erange();
    return mk((b & 0x8000000000000000ULL) | q);
}
double scalbn(double x, int e) { return ldexp(x, e); }
double scalbln(double x, long e) { return ldexp(x, e > 100000 ? 100000 : e < -100000 ? -100000 : (int)e); }
float ldexpf(float x, int e) { return (float)ldexp(x, e); }
double frexp(double x, int *e) {
    if (x == 0 || !isfin(x)) { *e = 0; return x; }
    u64 b = bits(x);
    int ex = (int)((b >> 52) & 0x7ff), adj = 0;
    if (!ex) { x *= 0x1p54; b = bits(x); ex = (int)((b >> 52) & 0x7ff); adj = 54; }
    *e = ex - 1022 - adj;
    return mk((b & 0x800fffffffffffffULL) | (1022ULL << 52));
}
int ilogb(double x) {
    if (x == 0) return -2147483647 - 1;
    if (!isfin(x)) return isnan_(x) ? -2147483647 - 1 : 2147483647;
    int e; frexp(x, &e); return e - 1;
}
double logb(double x) { if (x == 0) return -INF; if (!isfin(x)) return x * x; return (double)ilogb(x); }
double trunc(double x) {
    u64 b = bits(x);
    int ex = (int)((b >> 52) & 0x7ff) - 1023;
    if (ex >= 52) return x;
    if (ex < 0) return mk(b & 0x8000000000000000ULL);
    return mk(b & ~((1ULL << (52 - ex)) - 1));
}
double floor(double x) { double t = trunc(x); return (t > x) ? t - 1 : t; }
double ceil(double x) { double t = trunc(x); return (t < x) ? t + 1 : t; }
float floorf(float x) { return (float)floor(x); }
float ceilf(float x) { return (float)ceil(x); }
float truncf(float x) { return (float)trunc(x); }
double round(double x) {
    double t = trunc(x);
    if (fabs(x - t) >= 0.5) t += copysign(1.0, x);
    return t;
}
float roundf(float x) { return (float)round(x); }
double rint(double x) {                                      /* to nearest, ties to even (the default mode) */
    if (!isfin(x) || fabs(x) >= 0x1p52) return x;
    double big = copysign(0x1p52, x);
    double r = (x + big) - big;
    return copysign(r, x);
}
double nearbyint(double x) { return rint(x); }
float rintf(float x) { return (float)rint(x); }
long lrint(double x) { return (long)rint(x); }
long long llrint(double x) { return (long long)rint(x); }
long lround(double x) { return (long)round(x); }
long long llround(double x) { return (long long)round(x); }
double modf(double x, double *ip) {
    double t = trunc(x);
    *ip = t;
    if (isinf_(x)) return copysign(0.0, x);
    return copysign(x - t, x);
}
double fmin(double a, double b) { if (isnan_(a)) return b; if (isnan_(b)) return a; if (a == b) return bits(a) >> 63 ? a : b; return a < b ? a : b; }
double fmax(double a, double b) { if (isnan_(a)) return b; if (isnan_(b)) return a; if (a == b) return bits(a) >> 63 ? b : a; return a > b ? a : b; }
float fminf(float a, float b) { return (float)fmin(a, b); }
float fmaxf(float a, float b) { return (float)fmax(a, b); }
double fminimum(double a, double b) {                       /* C23: a NaN wins, -0 < +0 */
    if (isnan_(a) || isnan_(b)) return a + b;
    if (a == b) return (bits(a) >> 63) ? a : b;
    return a < b ? a : b;
}
double fmaximum(double a, double b) {
    if (isnan_(a) || isnan_(b)) return a + b;
    if (a == b) return (bits(a) >> 63) ? b : a;
    return a > b ? a : b;
}
float fminimumf(float a, float b) { return (float)fminimum(a, b); }
float fmaximumf(float a, float b) { return (float)fmaximum(a, b); }
double fdim(double a, double b) { if (isnan_(a) || isnan_(b)) return a + b; return a > b ? a - b : 0; }
double sqrt(double x) { if (x < 0) { edom(); return NAN_; } return __builtin_sqrt(x); }
float sqrtf(float x) { if (x < 0) { edom(); return (float)NAN_; } return (float)__builtin_sqrt((double)x); }
double nextafter(double x, double y) {
    if (isnan_(x) || isnan_(y)) return x + y;
    if (x == y) return y;
    if (x == 0) return copysign(0x1p-1074, y);
    u64 b = bits(x);
    if ((x < y) == (x > 0)) b++; else b--;
    double r = mk(b);
    if (!isfin(r) || (bits(r) & 0x7ff0000000000000ULL) == 0) erange();
    return r;
}

/* fmod: exactly, by the integers' long division */
double fmod(double x, double y) {
    if (isnan_(x) || isnan_(y) || !isfin(x) || y == 0) { if (!isnan_(x) && !isnan_(y)) edom(); return NAN_; }
    if (!isfin(y) || x == 0) return x;
    u64 bx = bits(x), by = bits(y);
    u64 sx = bx & 0x8000000000000000ULL;
    bx &= 0x7fffffffffffffffULL; by &= 0x7fffffffffffffffULL;
    if (bx < by) return x;
    int ex = (int)(bx >> 52), ey = (int)(by >> 52);
    u64 mx = bx & 0xfffffffffffffULL, my = by & 0xfffffffffffffULL;
    if (ex) mx |= 1ULL << 52; else { ex = 1; while (!(mx & (1ULL << 52))) { mx <<= 1; ex--; } }
    if (ey) my |= 1ULL << 52; else { ey = 1; while (!(my & (1ULL << 52))) { my <<= 1; ey--; } }
    for (; ex > ey; ex--) { if (mx >= my) mx -= my; mx <<= 1; }
    if (mx >= my) mx -= my;
    if (!mx) return mk(sx);
    while (!(mx & (1ULL << 52))) { mx <<= 1; ey--; }
    if (ey > 0) return mk(sx | ((u64)ey << 52) | (mx & 0xfffffffffffffULL));
    return mk(sx | (mx >> (1 - ey)));
}
float fmodf(float x, float y) { return (float)fmod(x, y); }
double remainder(double x, double y) {
    if (isnan_(x) || isnan_(y)) return x + y;
    if (!isfin(x) || y == 0) { edom(); return NAN_; }
    double r = fmod(x, y), ay = fabs(y);
    if (fabs(r) * 2 > ay || (fabs(r) * 2 == ay && fmod(trunc(x / y), 2) != 0)) r -= copysign(ay, r);   /* (ties: even quotient) */
    return r;
}

/* ---- π, to many bits: a big integer with π × 2^1216, once */
#define PW 40
static unsigned pi_w[PW];                                   /* π × 2^(32*(PW-1)), least significant word first */
static volatile int pi_state;
static volatile int pi_lock;
static void big_div_small(unsigned *a, int n, unsigned d) {
    u64 r = 0;
    for (int k = n - 1; k >= 0; k--) { u64 t = (r << 32) | a[k]; a[k] = (unsigned)(t / d); r = t % d; }
}
static int big_zero(const unsigned *a, int n) { for (int k = 0; k < n; k++) if (a[k]) return 0; return 1; }
static void big_addsub(unsigned *acc, const unsigned *t, int n, int minus) {
    long long c = 0;
    for (int k = 0; k < n; k++) {
        long long v = (long long)acc[k] + (minus ? -(long long)t[k] : (long long)t[k]) + c;
        acc[k] = (unsigned)v; c = v >> 32;
    }
}
/* acc += m * atan(1/q) in fixed point (the top word: the integer part) */
static void atan_inv(unsigned *acc, unsigned m, unsigned q, int minus) {
    unsigned p[PW], t[PW];
    for (int k = 0; k < PW; k++) p[k] = 0;
    p[PW - 1] = m;
    big_div_small(p, PW, q);                                /* p = m / q */
    unsigned q2 = q * q;
    for (unsigned n = 1; !big_zero(p, PW); n += 2) {
        for (int k = 0; k < PW; k++) t[k] = p[k];
        big_div_small(t, PW, n);
        big_addsub(acc, t, PW, ((n / 2) & 1) ^ minus);
        big_div_small(p, PW, q2);
    }
}
static void pi_init(void) {
    if (pi_state == 2) return;
    __lock(&pi_lock);
    if (pi_state != 2) {
        for (int k = 0; k < PW; k++) pi_w[k] = 0;
        atan_inv(pi_w, 16, 5, 0);                            /* π = 16 atan(1/5) - 4 atan(1/239) (Machin) */
        atan_inv(pi_w, 4, 239, 1);
        __atomic_store_n(&pi_state, 2, __ATOMIC_RELEASE);
    }
    __unlock(&pi_lock);
}
/* the bits of π from bit position `from` below the point (0: the 2^1 bit ... ) as a double-double part */
static double pi_bits(int start, int count) {              /* π's bits [start, start+count) counted from the top */
    double v = 0;                                           /* bit 0: 2^1 (π = 11.0010...) */
    int total = PW * 32;
    for (int i = start; i < start + count; i++) {
        int pos = total - 31 - i;                           /* (the top word holds the integer part: 3) */
        int w = pos / 32, b = pos % 32;
        if (pos < 0 || w >= PW) continue;
        if ((pi_w[w] >> b) & 1) v += ldexp(1.0, 1 - i);
    }
    return v;
}
static dd PI, PI2, PI4;                                     /* π, π/2, π/4 as double-double */
static double PIO2_1, PIO2_2, PIO2_3, PIO2_4;               /* π/2 in parts: 30, 30, 53, 53 bits */
static volatile int consts_ready;
static void consts(void) {
    if (consts_ready) return;
    pi_init();
    double a = pi_bits(0, 53), b = pi_bits(53, 53), c = pi_bits(106, 53);
    PI = add(D(a), add(D(b), D(c)));
    PI2 = muld(PI, 0.5); PI4 = muld(PI, 0.25);
    PIO2_1 = pi_bits(0, 30) / 2; PIO2_2 = pi_bits(30, 30) / 2; PIO2_3 = pi_bits(60, 53) / 2; PIO2_4 = pi_bits(113, 53) / 2;
    __atomic_store_n(&consts_ready, 1, __ATOMIC_RELEASE);
}

/* x mod π/2: the quadrant and the rest (a double-double in [-π/4, π/4]) */
static int reduce(double x, dd *r) {
    consts();
    double ax = fabs(x);
    if (ax <= 0.785398163397448) { *r = D(x); return 0; }
    if (ax < 0x1p23) {                                      /* k * (30-bit part) exact for k < 2^23; the 53-bit parts as products */
        double k = rint(x / PI2.hi);
        dd t = D(x);
        t = addd(t, -(k * PIO2_1)); t = addd(t, -(k * PIO2_2));
        t = add(t, neg(two_prod(k, PIO2_3)));
        t = add(t, neg(two_prod(k, PIO2_4)));
        if (t.hi > PI4.hi) { t = sub(t, PI2); k += 1; }
        else if (t.hi < -PI4.hi) { t = add(t, PI2); k -= 1; }
        *r = t;
        return (int)((long long)k & 3);
    }
    /* a large argument: x = m * 2^e, m an integer of 53 bits; (m * 2^e) * (2/π) mod 4 from the bits of 2/π
       that matter, computed by dividing: x mod (π/2) = x - (π/2) * round(x * 2/π), exactly in big integers */
    int e; double m = frexp(ax, &e);
    u64 mi = (u64)ldexp(m, 53); e -= 53;                   /* ax = mi * 2^e, e >= 0 here */
    /* q = floor(mi * 2^e / (π/2)) and the rest, with π/2 = pi_w / 2^(32*(PW-1)+1) */
    unsigned num[PW + 40], rem_[PW + 40];
    int nw = PW + 40;
    for (int k = 0; k < nw; k++) num[k] = 0;
    int sh = e + 32 * (PW - 1) + 1;                         /* num = mi * 2^sh; den = pi_w: num / den = x / (π/2) */
    int w = sh / 32, b = sh % 32;
    if (w + 3 >= nw) { *r = D(0); return 0; }
    u64 lo = (mi << b), hi = b ? (mi >> (64 - b)) : 0;
    num[w] = (unsigned)lo; num[w + 1] = (unsigned)(lo >> 32); num[w + 2] = (unsigned)hi; num[w + 3] = (unsigned)(hi >> 32);
    /* long division by pi_w, bit by bit from the top (slow, rare: |x| >= 2^27) */
    for (int k = 0; k < nw; k++) rem_[k] = 0;
    u64 q = 0;
    for (int bit = nw * 32 - 1; bit >= 0; bit--) {
        unsigned carry = 0;                                 /* rem = rem * 2 + bit */
        for (int k = 0; k < nw; k++) { unsigned nv = (rem_[k] << 1) | carry; carry = rem_[k] >> 31; rem_[k] = nv; }
        rem_[0] |= (num[bit / 32] >> (bit % 32)) & 1;
        int ge = 1;                                         /* rem >= pi_w ? */
        for (int k = nw - 1; k >= 0; k--) {
            unsigned pv = k < PW ? pi_w[k] : 0;
            if (rem_[k] != pv) { ge = rem_[k] > pv; break; }
        }
        q <<= 1;
        if (ge) { long long c = 0; for (int k = 0; k < nw; k++) { long long v = (long long)rem_[k] - (k < PW ? pi_w[k] : 0) + c; rem_[k] = (unsigned)v; c = v >> 32; } q |= 1; }
    }
    /* the rest: rem / pi_w in [0, 1) of π/2; as a double-double: rem * (π/2) / pi_w = rem / 2^(32(PW-1)+1) */
    dd f = D(0);                                            /* the top words of the rest, each scaled exactly */
    for (int k = PW - 1; k >= PW - 6; k--) f = add(f, D(sc((double)rem_[k], 32 * k - (32 * (PW - 1) + 1))));
    if (f.hi > PI4.hi) { f = sub(f, PI2); q++; }
    if (x < 0) { f = neg(f); q = (u64)(-(long long)q); }
    *r = f;
    return (int)(q & 3);
}

/* sin and cos of a double-double in [-π/4, π/4], by their series */
static dd sin_dd(dd x) {
    dd x2 = mul(x, x), term = x, s = x;
    for (int n = 2; n < 40; n += 2) {
        term = neg(divv(mul(term, x2), D((double)(n * (n + 1)))));
        s = add(s, term);
        if (fabs(term.hi) < 1e-40 * fabs(s.hi) + 1e-320) break;
    }
    return s;
}
static dd cos_dd(dd x) {
    dd x2 = mul(x, x), term = D(1), s = D(1);
    for (int n = 1; n < 40; n += 2) {
        term = neg(divv(mul(term, x2), D((double)(n * (n + 1)))));
        s = add(s, term);
        if (fabs(term.hi) < 1e-40) break;
    }
    return s;
}
/* the fast way (Ziv's): r = j/64 + t, |t| <= 1/128; sin and cos of j/64 from a table made here in double-double,
   short series for t; the absolute errors kept (below 2^-67; the test allows 2^-66 or, for sin t alone, |t| 2^-66) */
static double SC_T[52][4]; static volatile int sc_ready;
static void sc_table(void) {
    for (int j = 0; j < 52; j++) {
        dd a = D((double)j / 64), sv = sin_dd(a), cv = cos_dd(a);
        SC_T[j][0] = sv.hi; SC_T[j][1] = sv.lo; SC_T[j][2] = cv.hi; SC_T[j][3] = cv.lo;
    }
    __atomic_store_n(&sc_ready, 1, __ATOMIC_RELEASE);
}
/* sin r and cos r for a double-double |r| <= π/4 + a little: each as hi + lo with its absolute error bound */
static void sincos_k(dd r, dd *so, double *es, dd *co, double *ec) {
    if (!sc_ready) sc_table();
    double sgn = r.hi < 0 ? -1 : 1;
    double ah = fabs(r.hi), al = sgn * r.lo;                 /* |r| */
    int j = (int)(ah * 64 + 0.5);
    if (j > 51) j = 51;
    double th = ah - (double)j / 64, tl = al;                /* (the first difference exact) */
    double t2 = th * th;
    double t3p = th * t2 * (-1.0 / 6 + t2 * (1.0 / 120 + t2 * (-1.0 / 5040 + t2 * (1.0 / 362880))));   /* sin t - t */
    double c = t2 * (-0.5 + t2 * (1.0 / 24 + t2 * (-1.0 / 720 + t2 * (1.0 / 40320)))) - th * tl;        /* cos t - 1 */
    double stl = tl + t3p;                                   /* sin t = th + stl */
    double Sh = SC_T[j][0], Sl = SC_T[j][1], Ch = SC_T[j][2], Cl = SC_T[j][3];
    if (j == 0) {
        dd v = qts(th, stl);
        so->hi = sgn * v.hi; so->lo = sgn * v.lo; *es = fabs(th) * 0x1p-66;
        dd w = qts(1, c);
        *co = w; *ec = 0x1p-66;
        return;
    }
    dd P = two_prod(Ch, th), A = two_sum(Sh, P.hi);
    dd sv = qts(A.hi, A.lo + (P.lo + Sl + Sh * c + Ch * stl + Cl * th));
    dd P2 = two_prod(Sh, th), B = two_sum(Ch, -P2.hi);
    dd cv = qts(B.hi, B.lo + (-P2.lo + Cl + Ch * c - Sh * stl - Sl * th));
    so->hi = sgn * sv.hi; so->lo = sgn * sv.lo; *es = 0x1p-66;
    *co = cv; *ec = 0x1p-66;
}
static int ziv(dd v, double e, double *out) {
    double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
    if (y1 != y2) return 0;
    *out = y1;
    return 1;
}
double sin(double x) {
    if (!isfin(x)) { if (isinf_(x)) edom(); return x - x; }
    if (fabs(x) < 0x1p-26) return x == 0 ? x : x - x * x * x / 6;   /* (x itself, rounded, except for x's last bit) */
    dd r; int q = reduce(x, &r);
    if (!math_slow) {
        dd sv, cv; double es, ec, f;
        sincos_k(r, &sv, &es, &cv, &ec);
        dd v = (q & 1) ? cv : sv;
        if (q & 2) v = neg(v);
        if (ziv(v, (q & 1) ? ec : es, &f)) return f;
    }
    dd v = (q & 1) ? cos_dd(r) : sin_dd(r);
    if (q & 2) v = neg(v);
    return rnd(v);
}
double cos(double x) {
    if (!isfin(x)) { if (isinf_(x)) edom(); return x - x; }
    if (fabs(x) < 0x1p-27) return 1.0;
    dd r; int q = reduce(x, &r);
    if (!math_slow) {
        dd sv, cv; double es, ec, f;
        sincos_k(r, &sv, &es, &cv, &ec);
        dd v = (q & 1) ? sv : cv;
        if (q == 1 || q == 2) v = neg(v);
        if (ziv(v, (q & 1) ? es : ec, &f)) return f;
    }
    dd v = (q & 1) ? sin_dd(r) : cos_dd(r);
    if (q == 1 || q == 2) v = neg(v);
    return rnd(v);
}
void sincos(double x, double *s, double *c) { *s = sin(x); *c = cos(x); }
double tan(double x) {
    if (!isfin(x)) { if (isinf_(x)) edom(); return x - x; }
    if (fabs(x) < 0x1p-27) return x;
    dd r; int q = reduce(x, &r);
    if (!math_slow) {
        dd sv, cv; double es, ec, f;
        sincos_k(r, &sv, &es, &cv, &ec);
        if (sv.hi != 0) {
            dd t = (q & 1) ? neg(divv(cv, sv)) : divv(sv, cv);
            double rel = es / fabs(sv.hi) + ec / fabs(cv.hi) + 0x1p-98;
            if (ziv(t, fabs(t.hi) * rel * 1.01, &f)) return f;
        }
    }
    dd s = sin_dd(r), c = cos_dd(r);
    return rnd((q & 1) ? neg(divv(c, s)) : divv(s, c));
}
float sinf(float x) { return (float)sin(x); }
float cosf(float x) { return (float)cos(x); }
float tanf(float x) { return (float)tan(x); }

/* ---- exp and log */
static dd LN2;                                               /* ln 2 as a double-double: from its series */
static double LN2_1, LN2_2;                                  /* ln 2 in parts: k * LN2_1 exact for |k| < 2^11 */
static volatile int ln2_ready;
static dd atanh_inv(double q) {                             /* atanh(1/q) = Σ 1 / ((2n+1) q^(2n+1)) */
    dd p = divv(D(1), D(q)), s = p, q2 = D(q * q);
    for (int n = 3; n < 200; n += 2) {
        p = divv(p, q2);
        dd t = divv(p, D((double)n));
        s = add(s, t);
        if (t.hi < 1e-36) break;
    }
    return s;
}
static void ln2_init(void) {
    if (ln2_ready) return;
    /* ln 2 = 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749) */
    dd v = add(sub(muld(atanh_inv(26), 18), muld(atanh_inv(4801), 2)), muld(atanh_inv(8749), 8));
    LN2 = v;
    LN2_1 = mk(bits(v.hi) & 0xfffffff800000000ULL);          /* the top 32 bits */
    LN2_2 = rnd(sub(v, D(LN2_1)));
    __atomic_store_n(&ln2_ready, 1, __ATOMIC_RELEASE);
}
/* e^r for a double-double |r| <= 0.36: the series of e^(r/256), then squared eight times */
static dd expm1_small(dd r) {                                /* e^r - 1 for |r| <= 0.0015 */
    dd term = r, s = r;
    for (int n = 2; n < 30; n++) {
        term = divv(mul(term, r), D((double)n));
        s = add(s, term);
        if (fabs(term.hi) < 1e-36 * fabs(s.hi) + 1e-300) break;
    }
    return s;
}
static dd exp_core(dd r) {                                   /* e^r - 1, |r| <= 0.36 (kept as e^r - 1: no loss near 0) */
    dd t = expm1_small(muld(r, 1.0 / 256));
    for (int k = 0; k < 8; k++) t = add(muld(t, 2), mul(t, t));   /* (1 + t)^2 - 1 = 2t + t^2 */
    return t;
}
/* e^x as k and a double-double: e^x = 2^k * (1 + m) */
static int exp_split(dd x, dd *m) {
    ln2_init();
    double k = rint(x.hi / LN2.hi);
    dd r = addd(x, -k * LN2_1);
    r = sub(r, muld(sub(LN2, D(LN2_1)), k));
    *m = exp_core(r);
    return (int)k;
}
/* the fast way first (Ziv's): 2^(j/128) from a table made here in double-double at the first call, a short
   series for the rest, and the error bound checked: when the bound leaves no doubt about the rounding, that is the
   correctly rounded result; otherwise (about one call in thirty) the double-double way above decides. The
   results are the same as the double-double way's, about thirty times sooner. */
static double EXP_T[128][2]; static double EXP_L1, EXP_L2; static volatile int exp_ready;
static void exp_table(void) {
    ln2_init();
    for (int j = 0; j < 128; j++) {
        dd t = addd(exp_core(muld(LN2, (double)j / 128)), 1);          /* 2^(j/128) */
        EXP_T[j][0] = t.hi; EXP_T[j][1] = t.lo;
    }
    double l = LN2.hi / 128;
    EXP_L1 = mk(bits(l) & 0xfffffffffc000000ULL);             /* 26 bits: N * EXP_L1 exact for |N| < 2^27 */
    EXP_L2 = (l - EXP_L1) + LN2.lo / 128;
    __atomic_store_n(&exp_ready, 1, __ATOMIC_RELEASE);
}
/* e^(xh + xl) as 2^m (hi + lo), relative error below 2^-64 + erel: 0 when out of the fast range */
static int exp_k(double xh, double xl, int *mo, dd *v) {
    if (!exp_ready) exp_table();
    if (!(xh > -708 && xh < 709)) return 0;
    double sh = xh * (128 / 0.6931471805599453) + 0x1.8p52;   /* (the nearest integer, in the low bits) */
    double n = sh - 0x1.8p52;
    int N = (int)(long long)bits(sh), j = N & 127, m = (N - j) / 128;
    if (m < -1021 || m > 1022) return 0;                      /* (subnormal or near overflow: the careful way) */
    double rh = xh - n * EXP_L1;                              /* exact */
    dd rr = two_sum(rh, -(n * EXP_L2));                       /* r = rr.hi + rr.lo, |r| <= ln2 / 256 (+ |xl|) */
    double r = rr.hi, rl = rr.lo + xl;
    double q = r * r * (0.5 + r * (1.0 / 6 + r * (1.0 / 24 + r * (1.0 / 120 + r * (1.0 / 720)))));   /* e^r - 1 - r */
    double th = EXP_T[j][0], tl = EXP_T[j][1];
    dd P = two_prod(th, r);                                    /* th * r exactly */
    dd S = two_sum(th, P.hi);
    double rest = S.lo + (P.lo + th * (q + rl * (1 + r)) + tl * (1 + r + q));
    *v = qts(S.hi, rest); *mo = m;
    return 1;
}
static int exp_fast(double x, double *out) {
    dd v; int m;
    if (!exp_k(x, 0, &m, &v)) return 0;
    double e = v.hi * 0x1p-64;                                /* (the error of the sum: far below; checked below) */
    double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
    if (y1 != y2) return 0;
    *out = y1 * pow2(m);
    return 1;
}
double exp(double x) {
    if (isnan_(x)) return x;
    if (x > 709.782712893384) { erange(); return INF; }
    if (x < -745.1332191019412) { if (x == -INF) return 0; erange(); return 0; }
    if (fabs(x) < 0x1p-54) return 1 + x;
    double f;
    if (!math_slow && exp_fast(x, &f)) return f;
    dd m; int k = exp_split(D(x), &m);
    return scale_round(addd(m, 1), k);
}
float expf(float x) { return (float)exp(x); }
double exp2(double x) {
    if (isnan_(x)) return x;
    if (x >= 1024) { erange(); return INF; }
    if (x < -1075) { if (x == -INF) return 0; erange(); return 0; }
    double k = rint(x);
    if (k == x) return ldexp(1.0, (int)k);
    ln2_init();
    if (!math_slow) {                                                        /* the fast way: e^((x - k) ln 2) by exp's kernel, times 2^k */
        double f = x - k;                                    /* exact */
        dd t = two_prod(f, LN2.hi); t.lo += f * LN2.lo;
        dd v; int m;
        if (exp_k(t.hi, t.lo, &m, &v) && m + (int)k >= -1021 && m + (int)k <= 1022) {
            double e = v.hi * 0x1p-63;
            double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
            if (y1 == y2) return y1 * pow2(m + (int)k);
        }
    }
    dd m = exp_core(muld(LN2, x - k));                     /* (x - k exact; |x-k| <= 0.5: e^(0.347) fits) */
    return scale_round(addd(m, 1), (int)k);
}
double expm1(double x) {
    if (isnan_(x)) return x;
    if (x > 709.782712893384) { erange(); return INF; }
    if (x < -40) return -1.0;
    if (fabs(x) < 0x1p-54) return x;
    if (math_slow) {} else if (fabs(x) < 0.125) {                                   /* the series: x + x^2/2 (exact) + x^3 (...) */
        dd h = two_prod(x, x); h.hi *= 0.5; h.lo *= 0.5;
        double q3 = x * x * x * (1.0 / 6 + x * (1.0 / 24 + x * (1.0 / 120 + x * (1.0 / 720 + x * (1.0 / 5040 + x * (1.0 / 40320
                    + x * (1.0 / 362880 + x * (1.0 / 3628800 + x * (1.0 / 39916800 + x * (1.0 / 479001600 + x * (1.0 / 6227020800.0)))))))))));
        dd S = two_sum(x, h.hi);
        double rest = S.lo + (h.lo + q3), e = fabs(x) * 0x1p-58;
        double y1 = S.hi + (rest + e), y2 = S.hi + (rest - e);
        if (y1 == y2) return y1;
    } else {                                                 /* e^x - 1 from exp's kernel (no great loss from 0.125 on) */
        dd v; int m;
        if (exp_k(x, 0, &m, &v)) {
            dd ev = {v.hi * pow2(m), v.lo * pow2(m)};
            dd E = add(ev, D(-1));
            double e = fabs(E.hi) * 0x1p-60;
            double y1 = E.hi + (E.lo + e), y2 = E.hi + (E.lo - e);
            if (y1 == y2) return y1;
        }
    }
    if (fabs(x) <= 0.36) return rnd(exp_core(D(x)));
    dd m; int k = exp_split(D(x), &m);
    dd e1 = addd(m, 1);
    dd e = {sc(e1.hi, k), sc(e1.lo, k)};                     /* e^x */
    return rnd(addd(e, -1));
}
/* ln of a positive double-double: a first guess, then one Newton step y + X e^-y - 1 */
static double log_guess(double x) {
    int e; double m = frexp(x, &e);
    if (m < 0.70710678118654752) { m *= 2; e--; }
    double s = (m - 1) / (m + 1), s2 = s * s, t = s, sum = 0;
    for (int n = 1; n < 60; n += 2) { sum += t / n; t *= s2; if (fabs(t) < 1e-18 * fabs(sum)) break; }
    ln2_init();
    return 2 * sum + e * LN2.hi;
}
static dd log_dd(dd X) {
    double y0 = log_guess(X.hi) + X.lo / X.hi;             /* (the low part's first-order share) */
    dd m; int k = exp_split(D(-y0), &m);                    /* e^-y0 = 2^k (1 + m) */
    dd Xs = {sc(X.hi, k), sc(X.lo, k)};                     /* X 2^k: about 1 (exact) */
    dd t = mul(Xs, addd(m, 1));                              /* X e^-y0 */
    return add(D(y0), addd(t, -1));
}
/* the fast way first (Ziv's, as exp): x = 2^k m, m near the centre c of one of 128 steps of [1, 2): log x =
   k ln 2 - log c + log1p(m / c - 1), with -log c from a table made here in double-double; near 1 the series of
   log1p alone. Where the bound leaves the rounding in doubt, log_dd decides. */
static double LOG_C[128]; static double LOG_T[128][2]; static volatile int log_ready;
static void log_table(void) {
    ln2_init();
    for (int j = 0; j < 128; j++) {
        double c = 1.0 / (1.0 + (j + 0.5) / 128);
        dd l = log_dd(D(c));
        LOG_C[j] = c; LOG_T[j][0] = -l.hi; LOG_T[j][1] = -l.lo;
    }
    __atomic_store_n(&log_ready, 1, __ATOMIC_RELEASE);
}
/* log x for a normal x > 0 as hi + lo, |error| <= *err */
static dd log_k(double x, double *err) {
    if (!log_ready) log_table();
    u64 b = bits(x);
    if (x > 1 - 1.0 / 64 && x < 1 + 1.0 / 64) {
        double r = x - 1;                                     /* exact */
        dd h = two_prod(r, r); h.hi *= -0.5; h.lo *= -0.5;    /* -r^2 / 2 exactly */
        double q3 = r * r * r * (1.0 / 3 + r * (-0.25 + r * (0.2 + r * (-1.0 / 6 + r * (1.0 / 7 + r * (-0.125
                    + r * (1.0 / 9 + r * (-0.1 + r * (1.0 / 11 + r * (-1.0 / 12 + r * (1.0 / 13)))))))))));
        dd S = two_sum(r, h.hi);
        *err = fabs(r) * 0x1p-63;                             /* (the error: below |r| 2^-66) */
        return qts(S.hi, S.lo + (h.lo + q3));
    }
    int k = (int)((b >> 52) & 0x7ff) - 1023;
    double m = mk((b & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);    /* [1, 2) */
    int j = (int)((b >> 45) & 127);
    double c = LOG_C[j];
    dd t = two_prod(m, c);                                    /* m c, about 1: |m c - 1| < 2^-8 */
    dd rr = two_sum(t.hi - 1, t.lo);                          /* (t.hi - 1 exact) */
    double r = rr.hi;
    double q = r * r * (-0.5 + r * (1.0 / 3 + r * (-0.25 + r * (0.2 + r * (-1.0 / 6 + r * (1.0 / 7 + r * (-0.125)))))));
    dd K = two_prod((double)k, LN2.hi);
    double Klo = (double)k * LN2.lo;
    dd A = two_sum(K.hi, LOG_T[j][0]);
    dd B = two_sum(A.hi, r);
    *err = 0x1p-67;                                           /* (the error, absolute: below 2^-68) */
    return qts(B.hi, B.lo + A.lo + (K.lo + Klo + LOG_T[j][1] + rr.lo + q));
}
static int log_fast(double x, double *out) {
    double e; dd v = log_k(x, &e);
    double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
    if (y1 != y2) return 0;
    *out = y1;
    return 1;
}
double log(double x) {
    if (isnan_(x)) return x;
    if (x < 0) { edom(); return NAN_; }
    if (x == 0) { erange(); return -INF; }
    if (isinf_(x)) return x;
    if (x == 1) return 0;
    if ((bits(x) & 0x7ff0000000000000ULL) == 0) {            /* a subnormal: scaled up first */
        ln2_init();
        return rnd(sub(log_dd(D(x * 0x1p60)), muld(LN2, 60)));
    }
    double f;
    if (!math_slow && log_fast(x, &f)) return f;
    return rnd(log_dd(D(x)));
}
float logf(float x) { return (float)log(x); }
/* log x / C for a double-double C (ln 2, ln 10), Ziv's test on the bound: 0 when in doubt */
static int log_scaled(double x, dd C, double *out) {
    double el; dd L = log_k(x, &el);
    if (L.hi == 0) return 0;
    dd q = divv(L, C);
    double e = fabs(q.hi) * (el / fabs(L.hi) * 1.001 + 0x1p-98);
    double y1 = q.hi + (q.lo + e), y2 = q.hi + (q.lo - e);
    if (y1 != y2) return 0;
    *out = y1;
    return 1;
}
double log2(double x) {
    if (isnan_(x)) return x;
    if (x < 0) { edom(); return NAN_; }
    if (x == 0) { erange(); return -INF; }
    if (isinf_(x)) return x;
    int e; double m = frexp(x, &e);
    if (m == 0.5) return (double)(e - 1);                     /* a power of two: exact */
    ln2_init();
    if (!math_slow && (bits(x) & 0x7ff0000000000000ULL)) {                    /* the fast way: log x / ln 2, the error bound kept */
        double f; if (log_scaled(x, LN2, &f)) return f;
    }
    dd l = (bits(x) & 0x7ff0000000000000ULL) ? log_dd(D(x)) : sub(log_dd(D(x * 0x1p60)), muld(LN2, 60));
    return rnd(divv(l, LN2));
}
static dd LN10;
static volatile int ln10_ready;
double log10(double x) {
    if (isnan_(x)) return x;
    if (x < 0) { edom(); return NAN_; }
    if (x == 0) { erange(); return -INF; }
    if (isinf_(x)) return x;
    if (!ln10_ready) { LN10 = log_dd(D(10)); __atomic_store_n(&ln10_ready, 1, __ATOMIC_RELEASE); }
    ln2_init();
    if (!math_slow && (bits(x) & 0x7ff0000000000000ULL)) { double f; if (log_scaled(x, LN10, &f)) return f; }
    dd l = (bits(x) & 0x7ff0000000000000ULL) ? log_dd(D(x)) : sub(log_dd(D(x * 0x1p60)), muld(LN2, 60));
    return rnd(divv(l, LN10));
}
double log1p(double x) {
    if (isnan_(x)) return x;
    if (x < -1) { edom(); return NAN_; }
    if (x == -1) { erange(); return -INF; }
    if (isinf_(x)) return x;
    if (fabs(x) < 0x1p-54) return x;
    dd X = two_sum(1.0, x);
    if (math_slow) {} else if (fabs(x) < 1.0 / 64) {                                /* the series of log1p: x exact (as log's near 1) */
        double r = x;
        dd h = two_prod(r, r); h.hi *= -0.5; h.lo *= -0.5;
        double q3 = r * r * r * (1.0 / 3 + r * (-0.25 + r * (0.2 + r * (-1.0 / 6 + r * (1.0 / 7 + r * (-0.125
                    + r * (1.0 / 9 + r * (-0.1 + r * (1.0 / 11 + r * (-1.0 / 12 + r * (1.0 / 13)))))))))));
        dd S = two_sum(r, h.hi);
        double rest = S.lo + (h.lo + q3), e = fabs(r) * 0x1p-63;
        double y1 = S.hi + (rest + e), y2 = S.hi + (rest - e);
        if (y1 == y2) return y1;
    } else if (bits(X.hi) & 0x7ff0000000000000ULL) {         /* log(X.hi) + log1p(X.lo / X.hi), the second tiny */
        double el; dd L = log_k(X.hi, &el);
        double c = X.lo / X.hi;
        dd v = qts(L.hi, L.lo + c);
        double e = el + fabs(c) * 0x1p-50;
        double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
        if (y1 == y2) return y1;
    }
    return rnd(log_dd(X));
}
float log10f(float x) { return (float)log10(x); }
float log2f(float x) { return (float)log2(x); }

/* ---- powers */
static int is_int(double y) { return isfin(y) && trunc(y) == y; }
static int is_odd_int(double y) { return is_int(y) && fabs(y) < 0x1p53 && fmod(y, 2) != 0; }
double pow(double x, double y) {
    if (y == 0) return 1;
    if (x == 1) return 1;
    if (isnan_(x) || isnan_(y)) return x + y;
    if (isinf_(y)) {
        double ax = fabs(x);
        if (ax == 1) return 1;
        return (ax < 1) == (y < 0) ? INF : 0;
    }
    if (isinf_(x)) {
        if (x > 0) return y > 0 ? INF : 0;
        if (is_odd_int(y)) return y > 0 ? -INF : -0.0;
        return y > 0 ? INF : 0;
    }
    if (x == 0) {
        int odd = is_odd_int(y);
        if (y < 0) { erange(); return odd ? copysign(INF, x) : INF; }
        return odd ? x : 0;
    }
    double sign = 1;
    if (x < 0) {
        if (!is_int(y)) { edom(); return NAN_; }
        if (is_odd_int(y)) sign = -1;
        x = -x;
    }
    if (y == 1) return sign * x;
    if (fabs(y) > 0x1p62) {                                  /* (|y ln x| > 2^52 unless x is 1: out of range) */
        if (x == 1) return sign;
        erange();
        return sign * ((x > 1) == (y > 0) ? INF : 0.0);
    }
    if (y == 2) { double r = x * x; if (!isfin(r)) erange(); return sign * r; }   /* (one multiply: rounded once) */
    if (y == 0.5) return sign * __builtin_sqrt(x);
    if (!math_slow && (bits(x) & 0x7ff0000000000000ULL) != 0) {              /* the fast way (Ziv's): e^(y log x), the error bound kept */
        double el; dd L = log_k(x, &el);
        dd P = two_prod(y, L.hi); P.lo += y * L.lo; P = qts(P.hi, P.lo);
        double erel = fabs(y) * el + fabs(P.hi) * 0x1p-100 + 0x1p-64;     /* (as a share of the result) */
        dd v; int m;
        if (erel < 0x1p-56 && exp_k(P.hi, P.lo, &m, &v)) {
            double e = v.hi * erel;
            double y1 = v.hi + (v.lo + e), y2 = v.hi + (v.lo - e);
            if (y1 == y2) return sign * (y1 * pow2(m));
        }
    }
    /* e^(y ln x) in double-double */
    dd l;
    ln2_init();
    if ((bits(x) & 0x7ff0000000000000ULL) == 0) l = sub(log_dd(D(x * 0x1p60)), muld(LN2, 60));
    else l = log_dd(D(x));
    dd p = muld(l, y);
    if (p.hi > 709.9) { erange(); return sign * INF; }
    if (p.hi < -745.2) { erange(); return sign * 0.0; }
    dd m; int k = exp_split(p, &m);
    double r = scale_round(addd(m, 1), k);
    if (isinf_(r)) erange();
    return sign * r;
}
float powf(float x, float y) { return (float)pow(x, y); }
double cbrt(double x) {
    if (!isfin(x) || x == 0) return x;
    double ax = fabs(x);
    int e; double m = frexp(ax, &e);
    int r3 = ((e % 3) + 3) % 3;                             /* ax = m 2^e, e = 3q + r3 */
    int q = (e - r3) / 3;
    double mm = ldexp(m, r3);                                /* in [0.5, 4) */
    double y = exp(log(mm) / 3);
    dd Y = D(y);
    for (int it = 0; it < 2; it++) {                         /* Newton in double-double: y - (y^3 - a)/(3y^2) */
        dd y2 = mul(Y, Y), y3 = mul(y2, Y);
        Y = sub(Y, divv(sub(y3, D(mm)), muld(y2, 3)));
    }
    return copysign(ldexp(rnd(Y), q), x);
}
double hypot(double x, double y) {
    if (isinf_(x) || isinf_(y)) return INF;
    if (isnan_(x) || isnan_(y)) return x + y;
    x = fabs(x); y = fabs(y);
    if (x < y) { double t = x; x = y; y = t; }
    if (y == 0) return x;
    int e; frexp(x, &e);
    double sx = ldexp(x, -e), sy = ldexp(y, -e);             /* scaled: no overflow, no underflow of the squares */
    dd s = add(two_prod(sx, sx), two_prod(sy, sy));
    dd r = ddsqrt(s);
    return scale_round(r, e);
}
float hypotf(float x, float y) { return (float)hypot(x, y); }
double fma(double a, double b, double c) {
    if (!isfin(a) || !isfin(b) || !isfin(c)) return a * b + c;
    dd p = two_prod(a, b);                                   /* exact a*b (when it neither overflows nor underflows) */
    dd s = two_sum(p.hi, c);
    double rest = s.lo + p.lo;
    dd t = two_sum(s.hi, rest);
    return t.hi + t.lo;
}

/* ---- inverse trigonometric functions */
static dd atan_dd(dd x) {                                    /* |x| <= 1 */
    int halvings = 0;
    while (fabs(x.hi) > 0.1 && halvings < 6) {             /* atan x = 2 atan(x / (1 + sqrt(1 + x^2))) */
        x = divv(x, addd(ddsqrt(addd(mul(x, x), 1)), 1));
        halvings++;
    }
    dd x2 = mul(x, x), p = x, s = x;
    for (int n = 3; n < 120; n += 2) {
        p = neg(mul(p, x2));
        dd t = divv(p, D((double)n));
        s = add(s, t);
        if (fabs(t.hi) < 1e-36 * fabs(s.hi) + 1e-300) break;
    }
    return muld(s, (double)(1 << halvings));
}
static dd atan_full(dd x) {                                   /* any x */
    consts();
    if (fabs(x.hi) <= 1) return atan_dd(x);
    dd ax = x.hi < 0 ? neg(x) : x;
    dd r = sub(PI2, atan_dd(divv(D(1), ax)));                 /* atan x = π/2 - atan(1/x) */
    return x.hi < 0 ? neg(r) : r;
}
/* the fast way (Ziv's): atan x = atan a + atan((x - a) / (1 + x a)), a = j/64 the nearest, atan a from a table
   made here in double-double, a short series for the rest (|u| <= 1/128); the absolute error kept */
static double AT_T[65][2]; static volatile int at_ready;
static void at_table(void) {
    for (int j = 0; j <= 64; j++) { dd v = atan_dd(D((double)j / 64)); AT_T[j][0] = v.hi; AT_T[j][1] = v.lo; }
    __atomic_store_n(&at_ready, 1, __ATOMIC_RELEASE);
}
static dd atan_k(dd X, double *err) {                          /* |X| <= 1 */
    if (!at_ready) at_table();
    double sgn = X.hi < 0 ? -1 : 1, xh = fabs(X.hi), xl = sgn * X.lo;
    int j = (int)(xh * 64 + 0.5);
    double a = (double)j / 64;
    dd N = two_sum(xh - a, xl);                                /* (xh - a exact) */
    dd P = two_prod(xh, a), Dn = two_sum(1, P.hi);
    Dn = qts(Dn.hi, Dn.lo + P.lo + xl * a);
    double uh = N.hi / Dn.hi;
    dd t = two_prod(uh, Dn.hi);
    double ul = (((N.hi - t.hi) - t.lo) + N.lo - uh * Dn.lo) / Dn.hi;
    double u2 = uh * uh;
    double pl = uh * u2 * (-1.0 / 3 + u2 * (0.2 + u2 * (-1.0 / 7 + u2 * (1.0 / 9 + u2 * (-1.0 / 11)))));
    dd S = two_sum(AT_T[j][0], uh);
    dd v = qts(S.hi, S.lo + (AT_T[j][1] + ul + pl));
    *err = j == 0 ? xh * 0x1p-66 : 0x1p-70;
    v.hi *= sgn; v.lo *= sgn;
    return v;
}
double atan(double x) {
    if (isnan_(x)) return x;
    consts();
    if (isinf_(x)) return copysign(rnd(PI2), x);
    if (fabs(x) < 0x1p-27) return x;
    if (!math_slow) {
        double e, f;
        if (fabs(x) <= 1) { dd v = atan_k(D(x), &e); if (ziv(v, e, &f)) return f; }
        else {
            double ax = fabs(x), qh = 1 / ax;
            dd t = two_prod(qh, ax);
            dd q = qts(qh, ((1 - t.hi) - t.lo) / ax);
            dd v = sub(PI2, atan_k(q, &e));
            if (ziv(v, e + 0x1p-100, &f)) return copysign(f, x);
        }
    }
    return rnd(atan_full(D(x)));
}
double atan2(double y, double x) {
    consts();
    if (isnan_(x) || isnan_(y)) return x + y;
    int sy = (int)(bits(y) >> 63), sx = (int)(bits(x) >> 63);
    if (y == 0) { if (sx) return sy ? -rnd(PI) : rnd(PI); return y; }
    if (x == 0) return sy ? -rnd(PI2) : rnd(PI2);
    if (isinf_(x)) {
        if (isinf_(y)) { dd v = sx ? muld(PI, 0.75) : PI4; return sy ? -rnd(v) : rnd(v); }
        return sx ? (sy ? -rnd(PI) : rnd(PI)) : (sy ? -0.0 : 0.0);
    }
    if (isinf_(y)) return sy ? -rnd(PI2) : rnd(PI2);
    /* the angle of (x, y): atan of the smaller over the larger, then the octant */
    double ax = fabs(x), ay = fabs(y);
    if (!sx && ay < ax * 0x1p-60) return y / x;              /* atan(t) = t to the last bit */
    int e; frexp(ax > ay ? ax : ay, &e);
    double sxv = ldexp(ax, -e), syv = ldexp(ay, -e);
    dd a;
    if (!math_slow) {
        double er, f;
        dd v = (syv <= sxv) ? atan_k(divv(D(syv), D(sxv)), &er) : sub(PI2, atan_k(divv(D(sxv), D(syv)), &er));
        if (sx) v = sub(PI, v);
        if (ziv(v, er + fabs(v.hi) * 0x1p-100, &f)) return sy ? -f : f;
    }
    if (syv <= sxv) a = atan_dd(divv(D(syv), D(sxv)));
    else a = sub(PI2, atan_dd(divv(D(sxv), D(syv))));
    if (sx) a = sub(PI, a);
    return sy ? -rnd(a) : rnd(a);
}
double asin(double x) {
    if (isnan_(x)) return x;
    if (fabs(x) > 1) { edom(); return NAN_; }
    if (fabs(x) < 0x1p-27) return x;
    consts();
    if (fabs(x) == 1) return copysign(rnd(PI2), x);
    dd X = D(fabs(x));
    dd c = ddsqrt(mul(addd(neg(X), 1), addd(X, 1)));       /* sqrt(1 - x^2) = sqrt((1-x)(1+x)) */
    if (!math_slow) {
        double er, f;
        dd v = (X.hi <= c.hi) ? atan_k(divv(X, c), &er) : sub(PI2, atan_k(divv(c, X), &er));
        if (ziv(v, er + fabs(v.hi) * 0x1p-98, &f)) return copysign(f, x);
    }
    dd a = (X.hi <= c.hi) ? atan_dd(divv(X, c)) : sub(PI2, atan_dd(divv(c, X)));
    return copysign(rnd(a), x);
}
double acos(double x) {
    if (isnan_(x)) return x;
    if (fabs(x) > 1) { edom(); return NAN_; }
    consts();
    if (x == 1) return 0;
    if (x == -1) return rnd(PI);
    dd X = D(fabs(x));
    dd s = ddsqrt(mul(addd(neg(X), 1), addd(X, 1)));       /* sin of the angle */
    if (!math_slow) {
        double er, f;
        dd v = (s.hi <= X.hi) ? atan_k(divv(s, X), &er) : sub(PI2, atan_k(divv(X, s), &er));
        if (x < 0) v = sub(PI, v);
        if (ziv(v, er + fabs(v.hi) * 0x1p-98, &f)) return f;
    }
    dd a = (s.hi <= X.hi) ? atan_dd(divv(s, X)) : sub(PI2, atan_dd(divv(X, s)));   /* angle for |x| */
    if (x < 0) a = sub(PI, a);
    return rnd(a);
}
float atanf(float x) { return (float)atan(x); }
float atan2f(float y, float x) { return (float)atan2(y, x); }
float asinf(float x) { return (float)asin(x); }
float acosf(float x) { return (float)acos(x); }

/* ---- hyperbolic functions */
double sinh(double x) {
    if (!isfin(x) || x == 0) return x;
    double ax = fabs(x);
    if (ax < 0x1p-27) return x;
    if (ax > 710.475860073944) { erange(); return copysign(INF, x); }
    if (!math_slow) {                                        /* the fast way (Ziv's) */
        double f;
        if (ax < 0.0625) {                                   /* x + x^3/6 + ... (the rest below |x| 2^-61) */
            double z = x * x;
            double t = x * z * (1.0 / 6 + z * (1.0 / 120 + z * (1.0 / 5040 + z * (1.0 / 362880 + z * (1.0 / 39916800)))));
            if (ziv(qts(x, t), ax * 0x1p-60, &f)) return f;
        } else if (ax < 708) {                               /* (e^a - e^-a) / 2 */
            dd v; int m;
            if (exp_k(ax, 0, &m, &v)) {
                dd ev = {v.hi * pow2(m), v.lo * pow2(m)};
                dd r = muld(sub(ev, divv(D(1), ev)), 0.5);
                double e = fabs(r.hi) * 0x1p-58;             /* ((e^a + e^-a) / (e^a - e^-a) <= 16: 2^-64 each) */
                if (ziv(r, e, &f)) return copysign(f, x);
            }
        }
    }
    if (ax <= 0.36) {                                        /* (E + E/(E+1)) / 2, E = e^x - 1 */
        dd E = exp_core(D(ax));
        return copysign(rnd(muld(add(E, divv(E, addd(E, 1))), 0.5)), x);
    }
    dd m; int k = exp_split(D(ax), &m);
    dd e = addd(m, 1);                                       /* e^ax = 2^k e */
    if (k > 1000) return copysign(scale_round(e, k - 1), x);
    dd ex = muld(e, pow2(k));
    dd r = muld(sub(ex, divv(D(1), ex)), 0.5);
    return copysign(rnd(r), x);
}
double cosh(double x) {
    if (isnan_(x)) return x;
    double ax = fabs(x);
    if (isinf_(x)) return INF;
    if (ax < 0x1p-27) return 1;
    if (ax > 710.475860073944) { erange(); return INF; }
    if (!math_slow && ax < 708) {                            /* the fast way: (e^a + e^-a) / 2, no cancellation */
        dd v; int m; double f;
        if (exp_k(ax, 0, &m, &v)) {
            dd ev = {v.hi * pow2(m), v.lo * pow2(m)};
            dd r = muld(add(ev, divv(D(1), ev)), 0.5);
            if (ziv(r, r.hi * 0x1p-62, &f)) return f;
        }
    }
    if (ax <= 0.36) {                                        /* 1 + E^2 / (2 (E+1)) */
        dd E = exp_core(D(ax));
        return rnd(addd(divv(mul(E, E), muld(addd(E, 1), 2)), 1));
    }
    dd m; int k = exp_split(D(ax), &m);
    dd e = addd(m, 1);
    if (k > 1000) return scale_round(e, k - 1);
    dd ex = muld(e, pow2(k));
    return rnd(muld(add(ex, divv(D(1), ex)), 0.5));
}
double tanh(double x) {
    if (isnan_(x) || x == 0) return x;
    double ax = fabs(x);
    if (ax > 22) return copysign(1.0, x);
    if (ax < 0x1p-27) return x;
    if (!math_slow && ax < 0.0625) {                                       /* the series: tanh x = x + x^3 g(x^2) */
        double z = x * x;
        double g = z * (-1.0 / 3 + z * (2.0 / 15 + z * (-17.0 / 315 + z * (62.0 / 2835 + z * (-1382.0 / 155925 + z * (21844.0 / 6081075
                   + z * (-929569.0 / 638512875 + z * (6404582.0 / 10854718875.0))))))));
        double e = ax * 0x1p-59;                             /* (the error: x^3/3 in doubles, below |x| 2^-61) */
        double y1 = x + (x * g + e), y2 = x + (x * g - e);
        if (y1 == y2) return y1;
    } else if (!math_slow && ax < 18) {                                    /* E = e^(2|x|) - 1 (>= 0.13: no great loss), E / (E + 2) */
        dd v; int m;
        if (exp_k(2 * ax, 0, &m, &v)) {
            dd ev = {v.hi * pow2(m), v.lo * pow2(m)};
            dd E = add(ev, D(-1));
            dd t = divv(E, addd(E, 2));
            double e = t.hi * 0x1p-58;                       /* (e^a / (e^a - 1) <= 8.5 times 2^-64, and the division) */
            double y1 = t.hi + (t.lo + e), y2 = t.hi + (t.lo - e);
            if (y1 == y2) return copysign(y1, x);
        }
    }
    dd E;                                                    /* E = e^(2|x|) - 1; tanh = E / (E + 2) */
    if (ax <= 0.18) E = exp_core(D(2 * ax));
    else { dd m; int k = exp_split(D(2 * ax), &m); E = addd(muld(addd(m, 1), pow2(k)), -1); }
    return copysign(rnd(divv(E, addd(E, 2))), x);
}
double asinh(double x) {
    if (!isfin(x) || x == 0) return x;
    double ax = fabs(x);
    if (ax < 0x1p-27) return x;
    if (ax > 0x1p500) { ln2_init(); return copysign(rnd(add(log_dd(D(ax)), LN2)), x); }
    dd X = D(ax);
    dd s = ddsqrt(addd(mul(X, X), 1));
    dd arg = add(X, s);
    if (ax < 0.5) {                                          /* log1p(x + x^2/(1 + sqrt(1+x^2))): no cancellation */
        dd t = add(X, divv(mul(X, X), addd(s, 1)));
        return copysign(rnd(log_dd(addd(t, 1))), x);
    }
    return copysign(rnd(log_dd(arg)), x);
}
double acosh(double x) {
    if (isnan_(x)) return x;
    if (x < 1) { edom(); return NAN_; }
    if (x == 1) return 0;
    if (isinf_(x)) return x;
    if (x > 0x1p500) { ln2_init(); return rnd(add(log_dd(D(x)), LN2)); }
    dd X = D(x);
    dd s = ddsqrt(mul(addd(X, -1), addd(X, 1)));           /* sqrt((x-1)(x+1)) */
    return rnd(log_dd(add(X, s)));
}
double atanh(double x) {
    if (isnan_(x)) return x;
    double ax = fabs(x);
    if (ax > 1) { edom(); return NAN_; }
    if (ax == 1) { erange(); return copysign(INF, x); }
    if (ax < 0x1p-27) return x;
    dd X = D(ax);                                            /* (1/2) ln((1+x)/(1-x)) */
    dd q = divv(addd(X, 1), addd(neg(X), 1));
    return copysign(rnd(muld(log_dd(q), 0.5)), x);
}
float sinhf(float x) { return (float)sinh(x); }
float coshf(float x) { return (float)cosh(x); }
float tanhf(float x) { return (float)tanh(x); }

/* ---- the error function */
static dd SQRTPI;
static volatile int sqrtpi_ready;
static void sqrtpi_init(void) {
    if (sqrtpi_ready) return;
    consts();
    SQRTPI = ddsqrt(PI);
    __atomic_store_n(&sqrtpi_ready, 1, __ATOMIC_RELEASE);
}
static dd exp_dd(dd x) { dd m; int k = exp_split(x, &m); dd e = addd(m, 1); dd r = {sc(e.hi, k), sc(e.lo, k)}; return r; }
static dd erf_series(double x) {                             /* 2x/√π e^(-x^2) Σ (2x^2)^n / (1·3·…·(2n+1)) */
    sqrtpi_init();
    dd X = D(x), x2 = two_prod(x, x), t = D(1), s = D(1);
    dd tx2 = muld(x2, 2);
    for (int n = 1; n < 400; n++) {
        t = divv(mul(t, tx2), D((double)(2 * n + 1)));
        s = add(s, t);
        if (t.hi < 1e-36 * s.hi) break;
    }
    dd e = exp_dd(neg(x2));
    return divv(muld(mul(mul(X, e), s), 2), SQRTPI);
}
static dd erfc_cf_k(double x, int *k) {                      /* erfc x = 2^k × the result (no underflow inside) */
    sqrtpi_init();
    /* the continued fraction evaluated backwards from enough terms */
    int n = (int)(1000 / x) + 200;
    if (n > 20000) n = 20000;
    dd X = D(x), f = X;
    for (int j = n; j >= 1; j--) f = add(X, divv(D(j * 0.5), f));
    dd m; *k = exp_split(neg(two_prod(x, x)), &m);           /* e^(-x^2) = 2^k (1 + m) */
    return divv(addd(m, 1), mul(SQRTPI, f));
}
static dd erfc_cf(double x) {                                /* e^(-x^2)/√π · 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...)))) */
    int k; dd v = erfc_cf_k(x, &k);
    dd r = {sc(v.hi, k), sc(v.lo, k)};
    return r;
}
/* the fast way (Ziv's): erf(a + t) = erf a + (2/√π) e^(-a^2) Σ (-1)^n H_n(a) t^(n+1) / (n+1)!, a = j/32 the
   nearest, erf a and (2/√π) e^(-a^2) from a table made here in double-double; the error bound from the terms */
static double ERF_T[193][4]; static volatile int erf_ready;
static dd erf_dd_slow(double a) { return a < 3 ? erf_series(a) : addd(neg(erfc_cf(a)), 1); }
static void erf_table(void) {
    sqrtpi_init();
    for (int j = 0; j <= 192; j++) {
        double a = (double)j / 32;
        dd E = j ? erf_dd_slow(a) : D(0);
        dd g = divv(muld(exp_dd(D(-a * a)), 2), SQRTPI);      /* (a^2 exact) */
        ERF_T[j][0] = E.hi; ERF_T[j][1] = E.lo; ERF_T[j][2] = g.hi; ERF_T[j][3] = g.lo;
    }
    __atomic_store_n(&erf_ready, 1, __ATOMIC_RELEASE);
}
static int erf_fast(double ax, double *out) {                  /* 0 <= ax <= 6 */
    if (!erf_ready) erf_table();
    int j = (int)(ax * 32 + 0.5);
    double a = (double)j / 32, t = ax - a;                     /* exact, |t| <= 1/64 */
    double h0 = 1, h1 = 2 * a, rest = 0, absum = 0, tp = t, fact = 1;   /* the terms after the first: n >= 1 */
    for (int n = 1; n < 40; n++) {
        tp *= t; fact *= (n + 1);
        double term = ((n & 1) ? -h1 : h1) * tp / fact;
        rest += term; absum += fabs(term);
        if ((fabs(h1) + fabs(h0)) * fabs(tp) / fact < 0x1p-70 * (fabs(t) + 0x1p-1000)) break;   /* (H_n can be 0) */
        double h2 = 2 * a * h1 - 2 * n * h0; h0 = h1; h1 = h2;
    }
    double gh = ERF_T[j][2], gl = ERF_T[j][3];
    dd P = two_prod(gh, t);
    dd S = two_sum(ERF_T[j][0], P.hi);
    dd v = qts(S.hi, S.lo + (ERF_T[j][1] + P.lo + gl * t + gh * rest + gl * rest));
    double e = gh * absum * 0x1p-48 + gh * fabs(t) * 0x1p-68 + 0x1p-104;   /* (roundings, and the tail left) */
    return ziv(v, e, out);
}
double erf(double x) {
    if (isnan_(x)) return x;
    if (isinf_(x)) return copysign(1.0, x);
    double ax = fabs(x);
    if (ax < 0x1p-28) { sqrtpi_init(); return rnd(divv(muld(D(x), 2), SQRTPI)); }
    if (ax > 6) return copysign(1.0, x);
    if (!math_slow) { double f; if (erf_fast(ax, &f)) return copysign(f, x); }
    if (ax >= 3) return copysign(rnd(addd(neg(erfc_cf(ax)), 1)), x);
    return copysign(rnd(erf_series(ax)), x);
}
double erfc(double x) {
    if (isnan_(x)) return x;
    if (isinf_(x)) return x > 0 ? 0 : 2;
    if (x > 27.3) { erange(); return 0; }
    if (x < -6) return 2;
    double ax = fabs(x);
    dd c;
    if (x >= 3) { int k; dd v = erfc_cf_k(x, &k); return scale_round(v, k); }   /* (small, maybe subnormal: once) */
    if (ax < 3) c = addd(neg(erf_series(ax)), 1);
    else c = erfc_cf(ax);
    if (x < 0) c = addd(neg(c), 2);
    return rnd(c);
}
float erff(float x) { return (float)erf(x); }
float erfcf(float x) { return (float)erfc(x); }

/* ---- the gamma function: Stirling's series from x >= 60 (Bernoulli numbers B2..B28), recurrence below */
static const double bern_num[] = {1, -1, 1, -1, 5, -691, 7, -3617, 43867, -174611, 854513, -236364091, 8553103, -23749461029.0};
static const double bern_den[] = {6, 30, 42, 30, 66, 2730, 6, 510, 798, 330, 138, 2730, 6, 870};
static dd HALF_LN_2PI;
static volatile int lg_ready;
static dd lgamma_big(dd X) {                                  /* ln Γ(X), X >= 60 */
    if (!lg_ready) { consts(); HALF_LN_2PI = muld(log_dd(muld(PI, 2)), 0.5); __atomic_store_n(&lg_ready, 1, __ATOMIC_RELEASE); }
    dd lx = log_dd(X);
    dd r = add(sub(mul(addd(X, -0.5), lx), X), HALF_LN_2PI);
    dd inv = divv(D(1), X), inv2 = mul(inv, inv), p = inv;
    for (int k = 1; k <= 14; k++) {                          /* B_2k / (2k (2k-1) X^(2k-1)) */
        dd b = divv(D(bern_num[k - 1]), D(bern_den[k - 1] * (2.0 * k) * (2.0 * k - 1)));
        dd t = mul(b, p);
        r = add(r, t);
        p = mul(p, inv2);
    }
    return r;
}
/* ln |Γ(x)| for x > 0 as a double-double (x itself a double-double: 1 - x is exact so) */
static dd lgamma_pos_dd(dd x) {
    if (x.hi >= 60) return lgamma_big(x);
    dd prod = D(1); dd X = x;
    int n = 0;
    while (X.hi < 60) { prod = mul(prod, X); X = addd(X, 1); n++; }
    return sub(lgamma_big(X), log_dd(prod));
}
static dd lgamma_pos(double x) { return lgamma_pos_dd(D(x)); }
/* sin(π x) for any double x, with its sign: exact reduction of x mod 2 first */
static dd sinpi_dd(double x) {
    consts();
    double r = fmod(fabs(x), 2.0);                           /* exact, in [0, 2) */
    int neg_ = x < 0;                                        /* sin(-π|x|) = -sin(π|x|) */
    if (r >= 1) { r -= 1; neg_ ^= 1; }                       /* sin(π(r+1)) = -sin(π r) */
    if (r > 0.5) r = 1 - r;                                  /* sin(π r) = sin(π(1-r)) */
    dd a = mul(PI, D(r));
    dd s = r <= 0.25 ? sin_dd(a) : cos_dd(sub(PI2, a));
    return neg_ ? neg(s) : s;
}
double lgamma_r(double x, int *sg) {
    *sg = 1;
    if (isnan_(x)) return x;
    if (isinf_(x)) return INF;
    if (x == 1 || x == 2) return 0;
    if (x <= 0 && trunc(x) == x) { erange(); if (x == 0 && (bits(x) >> 63)) *sg = -1; return INF; }
    if (x > 0x1p1020) { erange(); return INF; }
    if (x > 0) return rnd(lgamma_pos(x));
    /* reflection: ln|Γ(x)| = ln(π / |sin(π x)|) - ln Γ(1 - x) */
    dd s = sinpi_dd(x);
    if (s.hi < 0) *sg = -1;
    consts();
    if (fabs(x) < 0x1p-60) return -log(fabs(x));
    dd as = s.hi < 0 ? neg(s) : s;
    dd l = sub(log_dd(divv(PI, as)), lgamma_pos_dd(two_sum(1, -x)));   /* ln(π / |sin(π x)|) - ln Γ(1 - x) */
    return rnd(l);
}
double lgamma(double x) { return lgamma_r(x, &signgam); }
float lgammaf(float x) { return (float)lgamma(x); }
double tgamma(double x) {
    if (isnan_(x)) return x;
    if (x == INF) return INF;
    if (x == -INF) { edom(); return NAN_; }
    if (x == 0) { erange(); return copysign(INF, x); }
    if (x < 0 && trunc(x) == x) { edom(); return NAN_; }
    if (x > 171.62434338911) { erange(); return INF; }
    if (x > 0 && x == trunc(x) && x <= 23) {                /* (n-1)!: exact */
        double f = 1; for (int k = 2; k < (int)x; k++) f *= k; return f;
    }
    if (x > 0) {
        dd l = lgamma_pos(x);
        dd m; int k = exp_split(l, &m);
        return scale_round(addd(m, 1), k);
    }
    /* Γ(x) = π / (sin(π x) Γ(1 - x)) */
    dd s = sinpi_dd(x);
    if (x < -190) { erange(); return s.hi < 0 ? -0.0 : 0.0; }
    dd l = lgamma_pos_dd(two_sum(1, -x));
    dd m; int k = exp_split(neg(l), &m);                     /* 1/Γ(1-x) = 2^k (1+m) */
    dd v = divv(muld(PI, 1.0), s);
    dd r = mul(v, addd(m, 1));
    return scale_round(r, k);
}
float tgammaf(float x) { return (float)tgamma(x); }

/* ---- complex numbers (as C99 lays them out: two doubles) */
typedef struct { double re, im; } cplx;
double cabs(cplx z) { return hypot(z.re, z.im); }
cplx csqrt(cplx z) {
    double a = z.re, b = z.im;
    cplx r;
    if (isinf_(b)) { r.re = INF; r.im = b; return r; }
    if (isnan_(a)) { r.re = a; r.im = isnan_(b) ? b : NAN_; return r; }
    if (isinf_(a)) {
        if (a > 0) { r.re = a; r.im = isnan_(b) ? b : copysign(0.0, b); }
        else { r.re = isnan_(b) ? b : 0; r.im = copysign(INF, b); }
        return r;
    }
    if (a == 0 && b == 0) { r.re = 0; r.im = b; return r; }
    double h = hypot(a, b), t;
    if (isfin(h) && h < 0x1p1020) t = sqrt((fabs(a) + h) / 2);
    else t = 2 * sqrt((fabs(a) / 4 + hypot(a / 4, b / 4)) / 2);   /* (large: scaled by 1/4 first) */
    if (a >= 0) { r.re = t; r.im = b / (2 * t); }
    else { r.re = fabs(b) / (2 * t); r.im = copysign(t, b); }
    return r;
}
double carg(cplx z) { return atan2(z.im, z.re); }
double creal(cplx z) { return z.re; }
double cimag(cplx z) { return z.im; }

/* long double: the same as double here (ANX's long double is a double) */
double sinl(double x) { return sin(x); }
double cosl(double x) { return cos(x); }
double expl(double x) { return exp(x); }
double logl(double x) { return log(x); }
double powl(double x, double y) { return pow(x, y); }
double sqrtl(double x) { return sqrt(x); }
double fabsl(double x) { return fabs(x); }
double floorl(double x) { return floor(x); }
double ceill(double x) { return ceil(x); }
double fmodl(double x, double y) { return fmod(x, y); }
double ldexpl(double x, int e) { return ldexp(x, e); }
double frexpl(double x, int *e) { return frexp(x, e); }
