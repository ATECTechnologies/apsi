/* Elementary functions for @gpu kernels: there is no libm on the card (the CUDA toolkit's libdevice is not
 * needed or used). Compiled once to LLVM IR for NVPTX by `python -m apsi.native.gen_gpu_math` (gpu_math_ll.py)
 * and linked into every kernel that calls one of them.
 *
 * exp, log, sin, cos and atan follow fdlibm (Sun Microsystems, freely redistributable: "Permission to use, copy,
 * modify, and distribute this software is freely granted, provided that this notice is preserved."), accurate to
 * about 1 ulp; sin / cos reduce the argument with a three-part pi/2 (full accuracy up to |x| ~ 1e5, a few ulp to
 * 1e9). The others are built from these: tan = sin / cos, asin / acos through atan2, sinh / cosh / tanh through
 * exp and expm1, expm1 / log1p by Kahan's correction, pow by exp(y log x) with whole exponents up to 64 by
 * repeated squaring, cbrt by pow and a Newton step: within a few ulp. float versions compute in double. */
typedef unsigned long long u64;
typedef long long i64;

static inline u64 bits(double x) { union { double d; u64 u; } v; v.d = x; return v.u; }
static inline double from(u64 u) { union { double d; u64 u; } v; v.u = u; return v.d; }
static inline double sc2(double x, int k) {                    /* x * 2^k for -2044 < k < 2046 */
    if (k > 1023) { x *= from((u64)(1023 + 1023) << 52); k -= 1023; if (k > 1023) { x *= from((u64)(1023 + 1023) << 52); k -= 1023; if (k > 1023) k = 1023; } }
    else if (k < -1022) { x *= from((u64)1 << 52); k += 1022; if (k < -1022) { x *= from((u64)1 << 52); k += 1022; if (k < -1022) k = -1022; } }
    return x * from((u64)(k + 1023) << 52);
}
static inline double rnd(double x) { return __builtin_rint(x); }

double apsi_gpu_exp(double x) {
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10, inv = 1.44269504088896338700e+00;
    const double P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
                 P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
    if (x != x) return x;
    if (x > 709.782712893383973096) return 1.0 / 0.0;
    if (x < -745.13321910194110842) return 0.0;
    double k = rnd(x * inv);
    double hi = x - k * ln2hi, lo = k * ln2lo, r = hi - lo;
    double t = r * r, c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    return sc2(y, (int)k);
}

double apsi_gpu_log(double x) {
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
    const double L1 = 6.666666666666735130e-01, L2 = 3.999999999940941908e-01, L3 = 2.857142874366239149e-01,
                 L4 = 2.222219843214978396e-01, L5 = 1.818357216161805012e-01, L6 = 1.531383769920937332e-01,
                 L7 = 1.479819860511658591e-01;
    if (x != x) return x;
    if (x < 0) return 0.0 / 0.0;
    if (x == 0) return -1.0 / 0.0;
    if (x == 1.0 / 0.0) return x;
    u64 u = bits(x); int k = 0;
    if ((u >> 52) == 0) { x *= 18014398509481984.0; u = bits(x); k -= 54; }          /* subnormal: scale by 2^54 */
    u64 hx = u >> 32; hx += 0x3ff00000 - 0x3fe6a09e; k += (int)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffff) + 0x3fe6a09e;
    double m = from((hx << 32) | (u & 0xffffffffULL));
    double f = m - 1.0, hfsq = 0.5 * f * f, s = f / (2.0 + f), z = s * s, w = z * z;
    double t1 = w * (L2 + w * (L4 + w * L6)), t2 = z * (L1 + w * (L3 + w * (L5 + w * L7))), R = t2 + t1;
    double dk = (double)k;
    return s * (hfsq + R) + dk * ln2lo - hfsq + f + dk * ln2hi;
}

static double ksin(double x, double y) {
    const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03, S3 = -1.98412698298579493134e-04,
                 S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
    double z = x * x, v = z * x, r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}
static double kcos(double x, double y) {
    const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03, C3 = 2.48015872894767294178e-05,
                 C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
    double z = x * x, r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6))))), hz = 0.5 * z, w = 1.0 - hz;
    return w + (((1.0 - w) - hz) + (z * r - x * y));
}
/* log(x) as hi + lo (about 2^-62 relative) for pow; x > 0, finite */
static double log_dd(double x, double *lo_out) {
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
    const double L1 = 6.666666666666735130e-01, L2 = 3.999999999940941908e-01, L3 = 2.857142874366239149e-01,
                 L4 = 2.222219843214978396e-01, L5 = 1.818357216161805012e-01, L6 = 1.531383769920937332e-01,
                 L7 = 1.479819860511658591e-01;
    u64 u = bits(x); int k = 0;
    if ((u >> 52) == 0) { x *= 18014398509481984.0; u = bits(x); k -= 54; }
    u64 hx = u >> 32; hx += 0x3ff00000 - 0x3fe6a09e; k += (int)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffff) + 0x3fe6a09e;
    double m = from((hx << 32) | (u & 0xffffffffULL));
    double f = m - 1.0, s = f / (2.0 + f), z = s * s, w = z * z;
    double R = z * (L1 + w * (L3 + w * (L5 + w * L7))) + w * (L2 + w * (L4 + w * L6));
    /* log(m) = f - f^2/2 + s(f^2/2 + R): hfsq split exactly with fma */
    double hf = 0.5 * f * f, hfe = __builtin_fma(0.5 * f, f, -hf);
    double corr = s * (hf + R) - hfe;                            /* small */
    double dk = (double)k, a = dk * ln2hi;
    double t1 = a + f, e1 = __builtin_fabs(a) > __builtin_fabs(f) ? (a - t1) + f : (f - t1) + a;
    double t2 = t1 - hf, e2 = __builtin_fabs(t1) > __builtin_fabs(hf) ? (t1 - t2) - hf : (-hf - t2) + t1;
    double lo = e1 + e2 + corr + dk * ln2lo;
    double hi = t2 + lo;
    *lo_out = lo - (hi - t2);
    return hi;
}
static int reduce(double x, double *y0, double *y1) {           /* x = n pi/2 + y0 + y1 */
    const double invpio2 = 6.36619772367581382433e-01, p1 = 1.57079632673412561417e+00, p1t = 6.07710050650619224932e-11,
                 p2 = 6.07710050630396597660e-11, p2t = 2.02226624879595063154e-21, p3 = 2.02226624871116645580e-21,
                 p3t = 8.47842766036889956997e-32;
    double fn = rnd(x * invpio2), r = x - fn * p1, w = fn * p1t;
    double t = r; w = fn * p2; r = t - w; w = fn * p2t - ((t - r) - w);
    double y = r - w; t = r; w = fn * p3; r = t - w; w = fn * p3t - ((t - r) - w); y = r - w;
    *y0 = y; *y1 = (r - y) - w;
    return (int)(i64)fn;
}
double apsi_gpu_sin(double x) {
    if (x != x || x == 1.0 / 0.0 || x == -1.0 / 0.0) return 0.0 / 0.0;
    if (__builtin_fabs(x) < 0.785398163397448279) return ksin(x, 0.0);
    double a, b; int n = reduce(x, &a, &b) & 3;
    return n == 0 ? ksin(a, b) : n == 1 ? kcos(a, b) : n == 2 ? -ksin(a, b) : -kcos(a, b);
}
double apsi_gpu_cos(double x) {
    if (x != x || x == 1.0 / 0.0 || x == -1.0 / 0.0) return 0.0 / 0.0;
    if (__builtin_fabs(x) < 0.785398163397448279) return kcos(x, 0.0);
    double a, b; int n = reduce(x, &a, &b) & 3;
    return n == 0 ? kcos(a, b) : n == 1 ? -ksin(a, b) : n == 2 ? -kcos(a, b) : ksin(a, b);
}
double apsi_gpu_tan(double x) { return apsi_gpu_sin(x) / apsi_gpu_cos(x); }

double apsi_gpu_atan(double x) {
    const double hi[] = {4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01, 1.57079632679489655800e+00};
    const double lo[] = {2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17, 6.12323399573676603587e-17};
    const double T[] = {3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01,
                        -1.11111104054623557880e-01, 9.09088713343650656196e-02, -7.69187620504482999495e-02,
                        6.66107313738753120669e-02, -5.83357013379057348645e-02, 4.97687799461593236017e-02,
                        -3.65315727442169155270e-02, 1.62858201153657823623e-02};
    if (x != x) return x;
    double ax = __builtin_fabs(x), s = x < 0 ? -1.0 : 1.0; int id;
    if (ax < 0.4375) id = -1;
    else if (ax < 1.1875) { if (ax < 0.6875) { id = 0; ax = (2.0 * ax - 1.0) / (2.0 + ax); } else { id = 1; ax = (ax - 1.0) / (ax + 1.0); } }
    else if (ax < 2.4375) { id = 2; ax = (ax - 1.5) / (1.0 + 1.5 * ax); }
    else { id = 3; ax = -1.0 / ax; }
    double z = ax * ax, w = z * z;
    double s1 = z * (T[0] + w * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * T[10])))));
    double s2 = w * (T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * T[9]))));
    if (id < 0) return s * (ax - ax * (s1 + s2));
    double r = hi[id] - ((ax * (s1 + s2) - lo[id]) - ax);
    return s * r;
}
double apsi_gpu_atan2(double y, double x) {
    const double pi = 3.14159265358979311600e+00, pilo = 1.2246467991473531772e-16;
    if (x != x || y != y) return x + y;
    if (x == 1.0) return apsi_gpu_atan(y);
    if (y == 0) return x > 0 || (x == 0 && !(bits(x) >> 63)) ? y : (bits(y) >> 63 ? -pi : pi);
    if (x == 0) return y > 0 ? pi / 2 : -pi / 2;
    double a = apsi_gpu_atan(__builtin_fabs(y / x));
    if (x > 0) return y > 0 ? a : -a;
    a = pi - (a - pilo);
    return y > 0 ? a : -a;
}
double apsi_gpu_asin(double x) { if (__builtin_fabs(x) > 1) return 0.0 / 0.0; return apsi_gpu_atan2(x, __builtin_sqrt((1.0 - x) * (1.0 + x))); }
double apsi_gpu_acos(double x) { if (__builtin_fabs(x) > 1) return 0.0 / 0.0; return apsi_gpu_atan2(__builtin_sqrt((1.0 - x) * (1.0 + x)), x); }

double apsi_gpu_expm1(double x) {
    if (__builtin_fabs(x) < 1e-5) return x + 0.5 * x * x + x * x * x / 6.0;
    double u = apsi_gpu_exp(x);
    if (u == 1.0) return x;
    double um = u - 1.0;
    if (um == -1.0) return -1.0;
    if (u == 1.0 / 0.0) return u;
    return um * x / apsi_gpu_log(u);
}
double apsi_gpu_log1p(double x) {
    double u = 1.0 + x;
    if (u == 1.0) return x;
    if (u == 1.0 / 0.0 || x <= -1.0) return apsi_gpu_log(u);
    return apsi_gpu_log(u) * x / (u - 1.0);
}
double apsi_gpu_sinh(double x) {
    double a = __builtin_fabs(x);
    if (a < 22) { double t = apsi_gpu_expm1(a), r = 0.5 * (t + t / (t + 1.0)); return x < 0 ? -r : r; }
    double r = a < 709.78 ? 0.5 * apsi_gpu_exp(a) : apsi_gpu_exp(0.5 * a) * 0.5 * apsi_gpu_exp(0.5 * a);
    return x < 0 ? -r : r;
}
double apsi_gpu_cosh(double x) {
    double a = __builtin_fabs(x);
    if (a < 709.78) { double e = apsi_gpu_exp(a); return 0.5 * (e + 1.0 / e); }
    double h = apsi_gpu_exp(0.5 * a); return 0.5 * h * h;
}
double apsi_gpu_tanh(double x) {
    double a = __builtin_fabs(x), r;
    if (x != x) return x;
    if (a > 22) r = 1.0;
    else { double t = apsi_gpu_expm1(2.0 * a); r = t / (t + 2.0); }
    return x < 0 ? -r : r;
}
double apsi_gpu_log2(double x) { return apsi_gpu_log(x) * 1.44269504088896338700; }
double apsi_gpu_log10(double x) { return apsi_gpu_log(x) * 0.43429448190325181667; }
double apsi_gpu_exp2(double x) {                 /* 2^k exactly, then e^(f ln 2) for |f| <= 1/2 */
    if (x != x) return x;
    if (x > 1100) return x * 1e300 * 1e300;
    if (x < -1100) return 0.0;
    double k = rnd(x);
    return sc2(apsi_gpu_exp((x - k) * 6.93147180559945286227e-01), (int)k);
}
double apsi_gpu_pow(double x, double y) {
    if (y == 0) return 1.0;
    if (x != x || y != y) return x + y;
    double yi = rnd(y);
    if (yi == y && __builtin_fabs(y) <= 64) {                    /* whole exponents: repeated squaring */
        i64 n = (i64)(y < 0 ? -y : y); double r = 1.0, b = x;
        while (n) { if (n & 1) r *= b; b *= b; n >>= 1; }
        return y < 0 ? 1.0 / r : r;
    }
    if (x < 0) {
        if (yi != y) return 0.0 / 0.0;
        double r = apsi_gpu_pow(-x, y);
        return ((i64)yi & 1) ? -r : r;
    }
    if (x == 0) return y > 0 ? 0.0 : 1.0 / 0.0;
    if (x == 1.0 / 0.0) return y > 0 ? x : 0.0;
    double llo, lhi = log_dd(x, &llo);
    double ph = y * lhi, pl = __builtin_fma(y, lhi, -ph) + y * llo;
    double r = apsi_gpu_exp(ph);
    if (r == 0 || r == 1.0 / 0.0) return r;
    return r + r * pl;
}
double apsi_gpu_cbrt(double x) {
    if (x == 0 || x != x) return x;
    double a = __builtin_fabs(x), r = apsi_gpu_exp(apsi_gpu_log(a) / 3.0);
    r = r - (r * r * r - a) / (3.0 * r * r);
    return x < 0 ? -r : r;
}

#define F1(n) float apsi_gpu_##n##f(float x) { return (float)apsi_gpu_##n((double)x); }
F1(exp) F1(log) F1(sin) F1(cos) F1(tan) F1(atan) F1(asin) F1(acos) F1(expm1) F1(log1p) F1(sinh) F1(cosh) F1(tanh)
F1(log2) F1(log10) F1(exp2) F1(cbrt)
float apsi_gpu_powf(float x, float y) { return (float)apsi_gpu_pow((double)x, (double)y); }
float apsi_gpu_atan2f(float y, float x) { return (float)apsi_gpu_atan2((double)y, (double)x); }
