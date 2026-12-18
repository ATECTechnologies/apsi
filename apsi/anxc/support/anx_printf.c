/* ANX's own printf: the C standard's formatting, digits exact. Windows' C runtime rounds a decimal tie (printf("%.2f",
   0.125)) away from zero; C says to round the exact value as the rounding mode does, to even, as glibc does. With
   this file a program prints the same digits on every system. Included by anx_support.c (Windows); tested against
   glibc on Linux (tests/test_anx_printf.py). Only plain C: no library call but the writer given. */
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { char *buf; size_t cap, len; } AnxOut;

static void anx_put(AnxOut *o, char c) {
    if (o->len + 1 < o->cap) o->buf[o->len] = c;
    o->len++;
}
static void anx_puts(AnxOut *o, const char *s, size_t n) { for (size_t i = 0; i < n; i++) anx_put(o, s[i]); }
static void anx_pad(AnxOut *o, char c, int n) { while (n-- > 0) anx_put(o, c); }

/* the exact decimal digits of a finite double > 0: digits (no leading zero) and the place of the decimal point
   (value = 0.d1d2d3... x 10^point) */
static int anx_exact(double v, char *dig, int *point) {
    union { double d; uint64_t u; } x; x.d = v;
    int be = (int)((x.u >> 52) & 0x7FF);
    uint64_t m = x.u & ((1ULL << 52) - 1);
    if (be) m |= 1ULL << 52; else be = 1;
    int e = be - 1075;                                     /* v = m * 2^e */
    uint32_t big[90]; int n = 0;                           /* base 1e9, least significant first */
    while (m) { big[n++] = (uint32_t)(m % 1000000000u); m /= 1000000000u; }
    int k = 0;
    if (e >= 0) {
        while (e > 0) {                                    /* times 2^e, at most 2^29 at a time */
            int s = e > 29 ? 29 : e; e -= s;
            uint64_t c = 0;
            for (int i = 0; i < n; i++) { uint64_t t = ((uint64_t)big[i] << s) + c; big[i] = (uint32_t)(t % 1000000000u); c = t / 1000000000u; }
            while (c) { big[n++] = (uint32_t)(c % 1000000000u); c /= 1000000000u; }
        }
    } else {
        k = -e;                                            /* m / 2^k = m * 5^k / 10^k */
        int r = k;
        while (r > 0) {
            int s = r > 12 ? 12 : r; r -= s;
            uint64_t f = 1; for (int i = 0; i < s; i++) f *= 5;
            uint64_t c = 0;
            for (int i = 0; i < n; i++) { uint64_t t = (uint64_t)big[i] * f + c; big[i] = (uint32_t)(t % 1000000000u); c = t / 1000000000u; }
            while (c) { big[n++] = (uint32_t)(c % 1000000000u); c /= 1000000000u; }
        }
    }
    int len = 0;                                           /* the digits, most significant first */
    for (int i = n - 1; i >= 0; i--) {
        char t[9]; uint32_t w = big[i];
        for (int j = 8; j >= 0; j--) { t[j] = (char)('0' + w % 10); w /= 10; }
        int j = 0;
        if (len == 0) while (j < 8 && t[j] == '0') j++;
        for (; j < 9; j++) dig[len++] = t[j];
    }
    *point = len - k;
    return len;
}

/* round dig[0..len) to keep `keep` digits (half to even); returns the new length; *point grows on a carry */
static int anx_round(char *dig, int len, int keep, int *point) {
    if (keep >= len) return len;
    if (keep < 0) { dig[0] = '0'; *point += 1; return 0; }   /* below half the last place: nothing kept */
    int up = 0;
    char d = dig[keep];
    if (d > '5') up = 1;
    else if (d == '5') {
        int rest = 0;
        for (int i = keep + 1; i < len; i++) if (dig[i] != '0') { rest = 1; break; }
        up = rest || (keep > 0 && ((dig[keep - 1] - '0') & 1));
    }
    if (up) {
        int i = keep - 1;
        while (i >= 0 && dig[i] == '9') { dig[i] = '0'; i--; }
        if (i >= 0) dig[i]++;
        else {                                             /* 999 -> 1000: one more digit in front */
            for (int j = keep; j > 0; j--) dig[j] = dig[j - 1];
            dig[0] = '1'; *point += 1; return keep + 1;
        }
    }
    return keep;
}

enum { F_MINUS = 1, F_PLUS = 2, F_SPACE = 4, F_HASH = 8, F_ZERO = 16 };

static void anx_emit(AnxOut *o, int flags, int width, const char *pre, int npre, const char *body, int nbody) {
    int padn = width - npre - nbody;
    if (!(flags & F_MINUS) && !(flags & F_ZERO)) anx_pad(o, ' ', padn);
    anx_puts(o, pre, (size_t)npre);
    if (!(flags & F_MINUS) && (flags & F_ZERO)) anx_pad(o, '0', padn);
    anx_puts(o, body, (size_t)nbody);
    if (flags & F_MINUS) anx_pad(o, ' ', padn);
}

static void anx_float(AnxOut *o, double v, char conv, int prec, int flags, int width) {
    char pre[4]; int npre = 0;
    union { double d; uint64_t u; } x; x.d = v;
    int neg = (int)(x.u >> 63);
    if (neg) pre[npre++] = '-'; else if (flags & F_PLUS) pre[npre++] = '+'; else if (flags & F_SPACE) pre[npre++] = ' ';
    int upper = conv == 'F' || conv == 'E' || conv == 'G' || conv == 'A';
    if (((x.u >> 52) & 0x7FF) == 0x7FF) {
        const char *t = (x.u & ((1ULL << 52) - 1)) ? (upper ? "NAN" : "nan") : (upper ? "INF" : "inf");
        anx_emit(o, flags & ~F_ZERO, width, pre, npre, t, 3);
        return;
    }
    if (neg) v = -v;
    static char dig[800]; char body[1200];                 /* (a double has at most 767 significant digits) */
    int point = 0, len = v == 0 ? 0 : anx_exact(v, dig, &point);
    if (len == 0) point = 1;
    char lc = (char)(conv | 32);
    if (prec < 0 && lc != 'a') prec = 6;
    int nb = 0, hash = flags & F_HASH, strip = 0;
    if (lc == 'g') {
        if (prec == 0) prec = 1;
        static char d2[800];                               /* (rounded on a copy: the digits are rounded once below) */
        for (int i = 0; i < len; i++) d2[i] = dig[i];
        int p2 = point;
        if (len) anx_round(d2, len, prec, &p2);
        int X = len ? p2 - 1 : 0;
        if (X < prec && X >= -4) { lc = 'f'; prec = prec - 1 - X; }
        else { lc = 'e'; prec = prec - 1; }
        strip = !hash;
    }
    if (lc == 'a') {                                       /* hexadecimal: 0x1.hhhp+e */
        uint64_t m = x.u & ((1ULL << 52) - 1); int be = (int)((x.u >> 52) & 0x7FF), ex;
        int lead = be ? 1 : 0; ex = v == 0 ? 0 : (be ? be - 1023 : -1022);
        int nd = 13;
        if (prec >= 0 && prec < 13) {                      /* round the fraction to prec hex digits (to even) */
            int drop = (13 - prec) * 4; uint64_t half = 1ULL << (drop - 1), rem = m & ((1ULL << drop) - 1);
            m >>= drop;
            if (rem > half || (rem == half && (m & 1))) { m++; if (m >> (prec * 4)) { m = 0; lead++; } }
            nd = prec;
        } else if (prec < 0) { while (nd > 0 && !(m & 15)) { m >>= 4; nd--; } }
        const char *hx = upper ? "0123456789ABCDEF" : "0123456789abcdef";
        pre[npre++] = '0'; pre[npre++] = upper ? 'X' : 'x';
        body[nb++] = (char)('0' + lead);
        int want = prec >= 0 ? prec : nd;
        if (want > 0 || hash) body[nb++] = '.';
        for (int i = nd - 1, c = 0; c < nd; i--, c++) body[nb++] = hx[(m >> (4 * i)) & 15];
        for (int c = nd; c < want; c++) body[nb++] = '0';
        body[nb++] = upper ? 'P' : 'p'; body[nb++] = ex < 0 ? '-' : '+';
        char t[8]; int nt = 0; int ae = ex < 0 ? -ex : ex; do { t[nt++] = (char)('0' + ae % 10); ae /= 10; } while (ae);
        while (nt) body[nb++] = t[--nt];
        anx_emit(o, flags, width, pre, npre, body, nb);
        return;
    }
    if (lc == 'f') {
        len = len ? anx_round(dig, len, point + prec, &point) : 0;
        if (len == 0) point = 1;                           /* (rounded to zero) */
        if (point <= 0) body[nb++] = '0';
        for (int i = 0; i < point; i++) body[nb++] = i < len ? dig[i] : '0';
        if (prec > 0 || hash) body[nb++] = '.';
        for (int i = 0; i < prec; i++) { int j = point + i; body[nb++] = (j >= 0 && j < len) ? dig[j] : '0'; }
        if (strip) {
            int dot = -1; for (int i = 0; i < nb; i++) if (body[i] == '.') dot = i;
            if (dot >= 0) { while (nb > dot + 1 && body[nb - 1] == '0') nb--; if (nb == dot + 1) nb--; }
        }
    } else {                                               /* e */
        int ex = 0;
        if (len) { len = anx_round(dig, len, prec + 1, &point); ex = point - 1; }
        body[nb++] = len ? dig[0] : '0';
        if (prec > 0 || hash) body[nb++] = '.';
        for (int i = 1; i <= prec; i++) body[nb++] = i < len ? dig[i] : '0';
        if (strip) {
            int dot = -1; for (int i = 0; i < nb; i++) if (body[i] == '.') dot = i;
            if (dot >= 0) { while (nb > dot + 1 && body[nb - 1] == '0') nb--; if (nb == dot + 1) nb--; }
        }
        body[nb++] = upper ? 'E' : 'e'; body[nb++] = ex < 0 ? '-' : '+';
        int ae = ex < 0 ? -ex : ex;
        char t[8]; int nt = 0; do { t[nt++] = (char)('0' + ae % 10); ae /= 10; } while (ae);
        if (nt < 2) t[nt++] = '0';
        while (nt) body[nb++] = t[--nt];
    }
    anx_emit(o, flags, width, pre, npre, body, nb);
}

static void anx_int(AnxOut *o, uint64_t u, int neg, char conv, int prec, int flags, int width) {
    char pre[3]; int npre = 0;
    if (conv == 'd' || conv == 'i') {
        if (neg) pre[npre++] = '-'; else if (flags & F_PLUS) pre[npre++] = '+'; else if (flags & F_SPACE) pre[npre++] = ' ';
    }
    int base = conv == 'o' ? 8 : (conv == 'x' || conv == 'X' || conv == 'p') ? 16 : 10;
    const char *hx = conv == 'X' ? "0123456789ABCDEF" : "0123456789abcdef";
    char t[32]; int nt = 0;
    uint64_t w = u;
    while (w) { t[nt++] = hx[w % (unsigned)base]; w /= (unsigned)base; }
    if ((flags & F_HASH) && u && (conv == 'x' || conv == 'X')) { pre[npre++] = '0'; pre[npre++] = conv; }
    if (conv == 'p') { pre[npre++] = '0'; pre[npre++] = 'x'; }
    char body[80]; int nb = 0;
    int digits = nt;
    if (prec < 0) { if (digits == 0) { t[nt++] = '0'; digits = 1; } }
    if ((flags & F_HASH) && conv == 'o' && (prec <= digits)) prec = digits + (t[digits - 1] != '0' ? 1 : 0);
    for (int i = digits; i < prec; i++) body[nb++] = '0';
    while (nt) body[nb++] = t[--nt];
    if (prec >= 0) flags &= ~F_ZERO;
    anx_emit(o, flags, width, pre, npre, body, nb);
}

int anx_vsnprintf(char *buf, size_t cap, const char *f, va_list ap) {
    AnxOut o = {buf, cap, 0};
    while (*f) {
        if (*f != '%') { anx_put(&o, *f++); continue; }
        f++;
        if (*f == '%') { anx_put(&o, '%'); f++; continue; }
        int flags = 0, width = 0, prec = -1;
        for (;; f++) {
            if (*f == '-') flags |= F_MINUS; else if (*f == '+') flags |= F_PLUS; else if (*f == ' ') flags |= F_SPACE;
            else if (*f == '#') flags |= F_HASH; else if (*f == '0') flags |= F_ZERO; else break;
        }
        if (*f == '*') { width = va_arg(ap, int); if (width < 0) { flags |= F_MINUS; width = -width; } f++; }
        else while (*f >= '0' && *f <= '9') width = width * 10 + (*f++ - '0');
        if (*f == '.') {
            f++; prec = 0;
            if (*f == '*') { prec = va_arg(ap, int); f++; }
            else while (*f >= '0' && *f <= '9') prec = prec * 10 + (*f++ - '0');
        }
        if (flags & F_MINUS) flags &= ~F_ZERO;
        int len = 0;                                       /* 1 h, 2 hh, 3 l, 4 ll, 5 z / j / t, 6 L */
        if (*f == 'h') { f++; len = 1; if (*f == 'h') { f++; len = 2; } }
        else if (*f == 'l') { f++; len = 3; if (*f == 'l') { f++; len = 4; } }
        else if (*f == 'z' || *f == 'j' || *f == 't' || *f == 'q') { f++; len = 5; }
        else if (*f == 'L') { f++; len = 6; }
        else if (*f == 'I') {                              /* Windows' I64 / I32 / I */
            f++; len = 5;
            if (f[0] == '6' && f[1] == '4') f += 2; else if (f[0] == '3' && f[1] == '2') { f += 2; len = 0; }
        }
        char c = *f++;
        switch (c) {
        case 'd': case 'i': {
            int64_t v = len >= 4 ? va_arg(ap, long long) : len == 3 ? (int64_t)va_arg(ap, long) :
                        len == 5 ? (int64_t)va_arg(ap, int64_t) : (int64_t)va_arg(ap, int);
            if (len == 1) v = (short)v; else if (len == 2) v = (signed char)v;
            anx_int(&o, v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v, v < 0, c, prec, flags, width);
            break;
        }
        case 'u': case 'x': case 'X': case 'o': {
            uint64_t v = len >= 4 ? va_arg(ap, unsigned long long) : len == 3 ? (uint64_t)va_arg(ap, unsigned long) :
                         len == 5 ? (uint64_t)va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, unsigned);
            if (len == 1) v = (unsigned short)v; else if (len == 2) v = (unsigned char)v;
            anx_int(&o, v, 0, c, prec, flags, width);
            break;
        }
        case 'p': anx_int(&o, (uint64_t)(uintptr_t)va_arg(ap, void *), 0, 'p', prec, flags, width); break;
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
            double v = len == 6 ? (double)va_arg(ap, long double) : va_arg(ap, double);
            anx_float(&o, v, c, prec, flags, width);
            break;
        }
        case 'c': { char ch = (char)va_arg(ap, int); anx_emit(&o, flags & ~F_ZERO, width, "", 0, &ch, 1); break; }
        case 's': {
            if (len == 3) {                                /* %ls: wide characters, ASCII ones kept */
                const unsigned short *w = va_arg(ap, const unsigned short *);
                if (!w) w = (const unsigned short *)L"(null)";
                char t[512]; int n = 0;
                while (w[n] && n < 511 && (prec < 0 || n < prec)) { t[n] = w[n] < 128 ? (char)w[n] : '?'; n++; }
                anx_emit(&o, flags & ~F_ZERO, width, "", 0, t, n);
                break;
            }
            const char *s = va_arg(ap, const char *);
            if (!s) s = "(null)";
            int n = 0; while (s[n] && (prec < 0 || n < prec)) n++;
            anx_emit(&o, flags & ~F_ZERO, width, "", 0, s, n);
            break;
        }
        case 'n': {
            void *p = va_arg(ap, void *);
            if (len == 4 || len == 5) *(long long *)p = (long long)o.len; else *(int *)p = (int)o.len;
            break;
        }
        default:                                           /* not a conversion: printed as it is */
            anx_put(&o, '%'); if (c) anx_put(&o, c); else f--;
        }
    }
    if (cap) buf[o.len < cap ? o.len : cap - 1] = 0;
    return (int)o.len;
}
