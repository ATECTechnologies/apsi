/* Apsi's C library: memory and string functions, character classes, error texts.
   memcpy / memset use rep movsb / rep stosb for long blocks (fast on every x86-64 of the last decade: ERMSB),
   words for short ones. */
#include "sys.h"

typedef unsigned long long u64;

void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *dp = (unsigned char *)d;
    const unsigned char *sp = (const unsigned char *)s;
    if (n >= 256) { __builtin_anx_movsb(dp, sp, n); return d; }
    if (n >= 8) {                                        /* words, four at a time; the last ones end at the end */
        unsigned char *e = dp + n; const unsigned char *se = sp + n;
        if (n >= 32) {
            while (dp + 32 <= e) {
                u64 a0 = ((const u64 *)sp)[0], a1 = ((const u64 *)sp)[1], a2 = ((const u64 *)sp)[2], a3 = ((const u64 *)sp)[3];
                ((u64 *)dp)[0] = a0; ((u64 *)dp)[1] = a1; ((u64 *)dp)[2] = a2; ((u64 *)dp)[3] = a3;
                dp += 32; sp += 32;
            }
            if (dp < e) {                                /* (overlapping the words already copied: same bytes) */
                u64 a0 = ((const u64 *)(se - 32))[0], a1 = ((const u64 *)(se - 32))[1], a2 = ((const u64 *)(se - 32))[2], a3 = ((const u64 *)(se - 32))[3];
                ((u64 *)(e - 32))[0] = a0; ((u64 *)(e - 32))[1] = a1; ((u64 *)(e - 32))[2] = a2; ((u64 *)(e - 32))[3] = a3;
            }
            return d;
        }
        while (dp + 8 <= e) { *(u64 *)dp = *(const u64 *)sp; dp += 8; sp += 8; }
        if (dp < e) *(u64 *)(e - 8) = *(const u64 *)(se - 8);
        return d;
    }
    while (n--) *dp++ = *sp++;
    return d;
}
void *memmove(void *d, const void *s, size_t n) {
    unsigned char *dp = (unsigned char *)d;
    const unsigned char *sp = (const unsigned char *)s;
    if (dp == sp || !n) return d;
    if (dp >= sp + n || dp + n <= sp) return memcpy(d, s, n);    /* (apart: memcpy, which may read its tail late) */
    if (dp < sp) {                                       /* overlapping, forward: each word read before it is written */
        while (n >= 8) { *(u64 *)dp = *(const u64 *)sp; dp += 8; sp += 8; n -= 8; }
        while (n--) *dp++ = *sp++;
        return d;
    }
    dp += n; sp += n;
    while (n >= 8) { dp -= 8; sp -= 8; n -= 8; *(u64 *)dp = *(const u64 *)sp; }
    while (n--) *--dp = *--sp;
    return d;
}
void *memset(void *d, int c, size_t n) {
    unsigned char *dp = (unsigned char *)d;
    if (n >= 256) { __builtin_anx_stosb(dp, (unsigned char)c, n); return d; }
    u64 w = 0x0101010101010101ULL * (unsigned char)c;
    if (n >= 8) {                                        /* words, four at a time; the last ones end at the end */
        unsigned char *e = dp + n;
        if (n >= 32) {
            while (dp + 32 <= e) { ((u64 *)dp)[0] = w; ((u64 *)dp)[1] = w; ((u64 *)dp)[2] = w; ((u64 *)dp)[3] = w; dp += 32; }
            if (dp < e) { ((u64 *)(e - 32))[0] = w; ((u64 *)(e - 32))[1] = w; ((u64 *)(e - 32))[2] = w; ((u64 *)(e - 32))[3] = w; }
            return d;
        }
        while (dp + 8 <= e) { *(u64 *)dp = w; dp += 8; }
        if (dp < e) *(u64 *)(e - 8) = w;
        return d;
    }
    while (n--) *dp++ = (unsigned char)c;
    return d;
}
int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = (const unsigned char *)a, *y = (const unsigned char *)b;
    while (n >= 8 && *(const u64 *)x == *(const u64 *)y) { x += 8; y += 8; n -= 8; }
    for (; n; n--, x++, y++) if (*x != *y) return *x < *y ? -1 : 1;
    return 0;
}
int bcmp(const void *a, const void *b, size_t n) { return memcmp(a, b, n); }
void *memchr(const void *s, int c, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    unsigned char ch = (unsigned char)c;
    u64 m = 0x0101010101010101ULL * ch;
    while (n >= 8) {                                     /* (a word with a zero byte after the xor has c) */
        u64 w = *(const u64 *)p ^ m;
        if ((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) break;
        p += 8; n -= 8;
    }
    for (; n; n--, p++) if (*p == ch) return (void *)p;
    return 0;
}
void *memrchr(const void *s, int c, size_t n) {
    const unsigned char *p = (const unsigned char *)s + n;
    while (n--) if (*--p == (unsigned char)c) return (void *)p;
    return 0;
}
void *mempcpy(void *d, const void *s, size_t n) { return (char *)memcpy(d, s, n) + n; }
void *memmem(const void *h, size_t hn, const void *nd, size_t nn) {
    if (!nn) return (void *)h;
    const unsigned char *a = (const unsigned char *)h, *b = (const unsigned char *)nd;
    for (size_t i = 0; i + nn <= hn; i++) {
        const unsigned char *p = (const unsigned char *)memchr(a + i, b[0], hn - nn + 1 - i);
        if (!p) return 0;
        i = (size_t)(p - a);
        if (!memcmp(p, b, nn)) return (void *)p;
    }
    return 0;
}

size_t strlen(const char *s) {
    const char *p = s;
    while ((uintptr_t)p & 7) { if (!*p) return (size_t)(p - s); p++; }
    for (;;) {
        u64 w = *(const u64 *)p;                          /* (an aligned word never crosses a page) */
        if ((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) break;
        p += 8;
    }
    while (*p) p++;
    return (size_t)(p - s);
}
size_t strnlen(const char *s, size_t n) { const char *p = (const char *)memchr(s, 0, n); return p ? (size_t)(p - s) : n; }
int strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return (unsigned char)*a - (unsigned char)*b;
}
int strncmp(const char *a, const char *b, size_t n) {
    for (; n; n--, a++, b++) {
        if (*a != *b) return (unsigned char)*a - (unsigned char)*b;
        if (!*a) return 0;
    }
    return 0;
}
int strcoll(const char *a, const char *b) { return strcmp(a, b); }
static int lc(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
int strcasecmp(const char *a, const char *b) {
    while (*a && lc((unsigned char)*a) == lc((unsigned char)*b)) { a++; b++; }
    return lc((unsigned char)*a) - lc((unsigned char)*b);
}
int strncasecmp(const char *a, const char *b, size_t n) {
    for (; n; n--, a++, b++) {
        int x = lc((unsigned char)*a), y = lc((unsigned char)*b);
        if (x != y) return x - y;
        if (!x) return 0;
    }
    return 0;
}
char *strcpy(char *d, const char *s) { memcpy(d, s, strlen(s) + 1); return d; }
char *stpcpy(char *d, const char *s) { size_t n = strlen(s); memcpy(d, s, n + 1); return d + n; }
char *strncpy(char *d, const char *s, size_t n) {
    size_t k = strnlen(s, n);
    memcpy(d, s, k);
    memset(d + k, 0, n - k);
    return d;
}
char *strcat(char *d, const char *s) { strcpy(d + strlen(d), s); return d; }
char *strncat(char *d, const char *s, size_t n) {
    char *e = d + strlen(d);
    size_t k = strnlen(s, n);
    memcpy(e, s, k); e[k] = 0;
    return d;
}
size_t strlcpy(char *d, const char *s, size_t n) {
    size_t k = strlen(s);
    if (n) { size_t m = k < n - 1 ? k : n - 1; memcpy(d, s, m); d[m] = 0; }
    return k;
}
char *strchr(const char *s, int c) {
    char ch = (char)c;
    for (;; s++) { if (*s == ch) return (char *)s; if (!*s) return 0; }
}
char *strchrnul(const char *s, int c) { while (*s && *s != (char)c) s++; return (char *)s; }
char *strrchr(const char *s, int c) {
    const char *r = 0;
    for (;; s++) { if (*s == (char)c) r = s; if (!*s) return (char *)r; }
}
char *strstr(const char *h, const char *n) {
    size_t nn = strlen(n);
    if (!nn) return (char *)h;
    return (char *)memmem(h, strlen(h), n, nn);
}
char *strcasestr(const char *h, const char *n) {
    size_t nn = strlen(n);
    for (; *h; h++) if (!strncasecmp(h, n, nn)) return (char *)h;
    return nn ? 0 : (char *)h;
}
size_t strspn(const char *s, const char *acc) {
    unsigned char t[256] = {0};
    for (; *acc; acc++) t[(unsigned char)*acc] = 1;
    size_t k = 0;
    while (s[k] && t[(unsigned char)s[k]]) k++;
    return k;
}
size_t strcspn(const char *s, const char *rej) {
    unsigned char t[256] = {0};
    for (; *rej; rej++) t[(unsigned char)*rej] = 1;
    size_t k = 0;
    while (s[k] && !t[(unsigned char)s[k]]) k++;
    return k;
}
char *strpbrk(const char *s, const char *acc) { s += strcspn(s, acc); return *s ? (char *)s : 0; }
char *strtok_r(char *s, const char *delim, char **save) {
    if (!s) s = *save;
    if (!s) return 0;
    s += strspn(s, delim);
    if (!*s) { *save = 0; return 0; }
    char *e = s + strcspn(s, delim);
    if (*e) { *e = 0; *save = e + 1; } else *save = 0;
    return s;
}
char *strtok(char *s, const char *delim) { static __thread char *save; return strtok_r(s, delim, &save); }
char *strsep(char **sp, const char *delim) {
    char *s = *sp;
    if (!s) return 0;
    char *e = s + strcspn(s, delim);
    if (*e) { *e = 0; *sp = e + 1; } else *sp = 0;
    return s;
}
void *malloc(size_t);
char *strdup(const char *s) { size_t n = strlen(s) + 1; char *d = (char *)malloc(n); return d ? (char *)memcpy(d, s, n) : 0; }
char *strndup(const char *s, size_t n) {
    size_t k = strnlen(s, n);
    char *d = (char *)malloc(k + 1);
    if (!d) return 0;
    memcpy(d, s, k); d[k] = 0;
    return d;
}
void bzero(void *d, size_t n) { memset(d, 0, n); }
void explicit_bzero(void *d, size_t n) { volatile unsigned char *p = (volatile unsigned char *)d; while (n--) *p++ = 0; }

/* ---- character classes (the C locale) */
int isdigit(int c) { return (unsigned)c - '0' < 10; }
int isupper(int c) { return (unsigned)c - 'A' < 26; }
int islower(int c) { return (unsigned)c - 'a' < 26; }
int isalpha(int c) { return ((unsigned)c | 32) - 'a' < 26; }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int isxdigit(int c) { return isdigit(c) || ((unsigned)c | 32) - 'a' < 6; }
int isspace(int c) { return c == ' ' || (unsigned)c - '\t' < 5; }
int isblank(int c) { return c == ' ' || c == '\t'; }
int iscntrl(int c) { return (unsigned)c < 32 || c == 127; }
int isprint(int c) { return (unsigned)c - 32 < 95; }
int isgraph(int c) { return (unsigned)c - 33 < 94; }
int ispunct(int c) { return isgraph(c) && !isalnum(c); }
int isascii(int c) { return !(c & ~127); }
int toupper(int c) { return islower(c) ? c - 32 : c; }
int tolower(int c) { return isupper(c) ? c + 32 : c; }

/* wide characters: Unicode's simple case pairs of the alphabets with them (Latin, Greek, Coptic, Cyrillic,
   Armenian, Georgian, Cherokee, Glagolitic, Deseret, fullwidth); a code point with no pair maps to itself */
typedef unsigned int wint_t;
typedef struct { unsigned lo, hi; int delta; unsigned char step; } CaseRun;   /* upper in [lo, hi] -> + delta */
static const CaseRun to_lower_runs[] = {
    {0x41, 0x5A, 32, 1}, {0xC0, 0xD6, 32, 1}, {0xD8, 0xDE, 32, 1}, {0x100, 0x12E, 1, 2}, {0x132, 0x136, 1, 2},
    {0x139, 0x147, 1, 2}, {0x14A, 0x176, 1, 2}, {0x178, 0x178, -121, 1}, {0x179, 0x17D, 1, 2}, {0x181, 0x181, 210, 1},
    {0x182, 0x184, 1, 2}, {0x186, 0x186, 206, 1}, {0x187, 0x187, 1, 1}, {0x189, 0x18A, 205, 1}, {0x18B, 0x18B, 1, 1},
    {0x18E, 0x18E, 79, 1}, {0x18F, 0x18F, 202, 1}, {0x190, 0x190, 203, 1}, {0x191, 0x191, 1, 1}, {0x193, 0x193, 205, 1},
    {0x194, 0x194, 207, 1}, {0x196, 0x196, 211, 1}, {0x197, 0x197, 209, 1}, {0x198, 0x198, 1, 1}, {0x19C, 0x19C, 211, 1},
    {0x19D, 0x19D, 213, 1}, {0x19F, 0x19F, 214, 1}, {0x1A0, 0x1A4, 1, 2}, {0x1A7, 0x1A7, 1, 1}, {0x1A9, 0x1A9, 218, 1},
    {0x1AC, 0x1AC, 1, 1}, {0x1AE, 0x1AE, 218, 1}, {0x1AF, 0x1AF, 1, 1}, {0x1B1, 0x1B2, 217, 1}, {0x1B3, 0x1B5, 1, 2},
    {0x1B7, 0x1B7, 219, 1}, {0x1B8, 0x1B8, 1, 1}, {0x1BC, 0x1BC, 1, 1}, {0x1C4, 0x1C4, 2, 1}, {0x1C7, 0x1C7, 2, 1},
    {0x1CA, 0x1CA, 2, 1}, {0x1CD, 0x1DB, 1, 2}, {0x1DE, 0x1EE, 1, 2}, {0x1F1, 0x1F1, 2, 1}, {0x1F4, 0x1F4, 1, 1},
    {0x1F8, 0x21E, 1, 2}, {0x222, 0x232, 1, 2}, {0x370, 0x372, 1, 2}, {0x376, 0x376, 1, 1}, {0x37F, 0x37F, 116, 1},
    {0x386, 0x386, 38, 1}, {0x388, 0x38A, 37, 1}, {0x38C, 0x38C, 64, 1}, {0x38E, 0x38F, 63, 1}, {0x391, 0x3A1, 32, 1},
    {0x3A3, 0x3AB, 32, 1}, {0x3D8, 0x3EE, 1, 2}, {0x3F7, 0x3F7, 1, 1}, {0x3FA, 0x3FA, 1, 1}, {0x400, 0x40F, 80, 1},
    {0x410, 0x42F, 32, 1}, {0x460, 0x480, 1, 2}, {0x48A, 0x4BE, 1, 2}, {0x4C0, 0x4C0, 15, 1}, {0x4C1, 0x4CD, 1, 2},
    {0x4D0, 0x52E, 1, 2}, {0x531, 0x556, 48, 1}, {0x10A0, 0x10C5, 7264, 1}, {0x13A0, 0x13EF, 38864, 1},
    {0x1E00, 0x1E94, 1, 2}, {0x1EA0, 0x1EFE, 1, 2}, {0x1F08, 0x1F0F, -8, 1}, {0x1F18, 0x1F1D, -8, 1},
    {0x1F28, 0x1F2F, -8, 1}, {0x1F38, 0x1F3F, -8, 1}, {0x1F48, 0x1F4D, -8, 1}, {0x1F68, 0x1F6F, -8, 1},
    {0x2C00, 0x2C2F, 48, 1}, {0x2C80, 0x2CE2, 1, 2}, {0xA640, 0xA66C, 1, 2}, {0xA680, 0xA69A, 1, 2},
    {0xA722, 0xA72E, 1, 2}, {0xA732, 0xA76E, 1, 2}, {0xA779, 0xA77B, 1, 2}, {0xA77E, 0xA786, 1, 2},
    {0xA790, 0xA792, 1, 2}, {0xA796, 0xA7A8, 1, 2}, {0xFF21, 0xFF3A, 32, 1}, {0x10400, 0x10427, 40, 1},
};
wint_t towlower(wint_t c) {
    for (size_t k = 0; k < sizeof to_lower_runs / sizeof to_lower_runs[0]; k++) {
        const CaseRun *r = &to_lower_runs[k];
        if (c < r->lo) break;
        if (c <= r->hi && (c - r->lo) % r->step == 0) return (wint_t)((int)c + r->delta);
    }
    return c;
}
wint_t towupper(wint_t c) {
    if (c == 0xFF) return 0x178;
    if (c == 0xB5) return 0x39C;
    if (c == 0x3C2) return 0x3A3;                                   /* (final sigma) */
    for (size_t k = 0; k < sizeof to_lower_runs / sizeof to_lower_runs[0]; k++) {
        const CaseRun *r = &to_lower_runs[k];
        int d = r->delta;
        unsigned lo = (unsigned)((int)r->lo + d), hi = (unsigned)((int)r->hi + d);
        if (c >= lo && c <= hi && (c - lo) % r->step == 0 && towlower((wint_t)((int)c - d)) == c) return (wint_t)((int)c - d);
    }
    return c;
}
int iswupper(wint_t c) { return towlower(c) != c; }
int iswlower(wint_t c) { return towupper(c) != c; }
int iswalpha(wint_t c) { return c < 128 ? isalpha((int)c) : (iswupper(c) || iswlower(c) || (c >= 0xAA && c != 0xD7 && c != 0xF7)); }
int iswdigit(wint_t c) { return c - '0' < 10; }
int iswalnum(wint_t c) { return iswalpha(c) || iswdigit(c); }
int iswspace(wint_t c) { return c < 128 ? isspace((int)c) : (c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000); }
int iswprint(wint_t c) { return c < 128 ? isprint((int)c) : c >= 0xA0; }
int iswpunct(wint_t c) { return c < 128 ? ispunct((int)c) : 0; }
int iswcntrl(wint_t c) { return c < 32 || (c >= 127 && c < 160); }
int iswxdigit(wint_t c) { return c < 128 && isxdigit((int)c); }

/* ---- error texts (Linux's numbers; Windows' are win_crt.c's) */
#ifndef _WIN32
static const char *const err_text[] = {
    "Success", "Operation not permitted", "No such file or directory", "No such process", "Interrupted system call",
    "Input/output error", "No such device or address", "Argument list too long", "Exec format error",
    "Bad file descriptor", "No child processes", "Resource temporarily unavailable", "Cannot allocate memory",
    "Permission denied", "Bad address", "Block device required", "Device or resource busy", "File exists",
    "Invalid cross-device link", "No such device", "Not a directory", "Is a directory", "Invalid argument",
    "Too many open files in system", "Too many open files", "Inappropriate ioctl for device", "Text file busy",
    "File too large", "No space left on device", "Illegal seek", "Read-only file system", "Too many links",
    "Broken pipe", "Numerical argument out of domain", "Numerical result out of range", "Resource deadlock avoided",
    "File name too long", "No locks available", "Function not implemented", "Directory not empty",
    "Too many levels of symbolic links"};
static const struct { int n; const char *t; } err_more[] = {
    {61, "No data available"}, {62, "Timer expired"}, {71, "Protocol error"}, {74, "Bad message"},
    {75, "Value too large for defined data type"}, {84, "Invalid or incomplete multibyte or wide character"},
    {88, "Socket operation on non-socket"}, {89, "Destination address required"}, {90, "Message too long"},
    {91, "Protocol wrong type for socket"}, {92, "Protocol not available"}, {93, "Protocol not supported"},
    {95, "Operation not supported"}, {97, "Address family not supported by protocol"}, {98, "Address already in use"},
    {99, "Cannot assign requested address"}, {100, "Network is down"}, {101, "Network is unreachable"},
    {103, "Software caused connection abort"}, {104, "Connection reset by peer"}, {105, "No buffer space available"},
    {106, "Transport endpoint is already connected"}, {107, "Transport endpoint is not connected"},
    {110, "Connection timed out"}, {111, "Connection refused"}, {112, "Host is down"}, {113, "No route to host"},
    {114, "Operation already in progress"}, {115, "Operation now in progress"}, {122, "Disk quota exceeded"},
    {125, "Operation canceled"}};
char *strerror(int e) {
    if (e >= 0 && e < (int)(sizeof err_text / sizeof err_text[0])) return (char *)err_text[e];
    for (size_t k = 0; k < sizeof err_more / sizeof err_more[0]; k++) if (err_more[k].n == e) return (char *)err_more[k].t;
    static __thread char buf[32];
    char *p = buf + sizeof buf; *--p = 0;
    unsigned u = e < 0 ? (unsigned)-e : (unsigned)e;
    do *--p = (char)('0' + u % 10); while (u /= 10);
    if (e < 0) *--p = '-';
    memcpy(buf, "Unknown error ", 14);
    memmove(buf + 14, p, strlen(p) + 1);
    return buf;
}
#endif
char *strerror(int);
int strerror_r(int e, char *b, size_t n) { const char *t = strerror(e); size_t k = strlen(t); if (k >= n) k = n ? n - 1 : 0; if (n) { memcpy(b, t, k); b[k] = 0; } return 0; }
