/* Apsi's C library: clocks (the kernel's vDSO: no system call for the time), sleeping, calendar time, time zones
   (the system's TZif files, or TZ), strftime. */
#include "sys.h"
#include <time.h>

void *memcpy(void *, const void *, size_t); size_t strlen(const char *); int strcmp(const char *, const char *);
int strncmp(const char *, const char *, size_t); char *getenv(const char *); void *malloc(size_t); void free(void *);
int snprintf(char *, size_t, const char *, ...);

#ifndef _WIN32
/* ---- the vDSO's clock_gettime: found by name in its dynamic symbols */
typedef int (*cgt_fn)(int, struct timespec *);
static cgt_fn vdso_cgt;
void __vdso_init(void) {
    const unsigned char *b = (const unsigned char *)__auxv[33];   /* AT_SYSINFO_EHDR */
    if (!b || b[0] != 0x7f || b[1] != 'E') return;
    unsigned long phoff = *(const unsigned long *)(b + 32);
    unsigned short phnum = *(const unsigned short *)(b + 56);
    long bias = -1;
    const unsigned char *dyn = 0;
    for (int k = 0; k < phnum; k++) {
        const unsigned char *h = b + phoff + 56 * k;
        unsigned t = *(const unsigned *)h;
        unsigned long off = *(const unsigned long *)(h + 8), va = *(const unsigned long *)(h + 16);
        if (t == 1 && bias < 0) bias = (long)((unsigned long)b + off - va);
        if (t == 2) dyn = (const unsigned char *)va;
    }
    if (bias < 0 || !dyn) return;
    dyn += bias;
    const char *strtab = 0; const unsigned char *symtab = 0; const unsigned *hash = 0;
    for (const long *d = (const long *)dyn; d[0]; d += 2) {
        if (d[0] == 5) strtab = (const char *)(d[1] + bias);
        if (d[0] == 6) symtab = (const unsigned char *)(d[1] + bias);
        if (d[0] == 4) hash = (const unsigned *)(d[1] + bias);
    }
    if (!strtab || !symtab || !hash) return;
    unsigned nsym = hash[1];
    for (unsigned k = 0; k < nsym; k++) {
        const unsigned char *s = symtab + 24 * k;
        unsigned name = *(const unsigned *)s;
        unsigned short shndx = *(const unsigned short *)(s + 6);
        unsigned long val = *(const unsigned long *)(s + 8);
        if (shndx && (!strcmp(strtab + name, "__vdso_clock_gettime") || !strcmp(strtab + name, "clock_gettime"))) {
            vdso_cgt = (cgt_fn)(val + bias);
            return;
        }
    }
}
int clock_gettime(clockid_t c, struct timespec *ts) {
    if (vdso_cgt) { int r = vdso_cgt(c, ts); if (!r) return 0; }
    return (int)__ret(__sc2(SYS_clock_gettime, c, ts));
}
int clock_getres(clockid_t c, struct timespec *ts) { return (int)__ret(__sc2(SYS_clock_getres, c, ts)); }
time_t time(time_t *t) {
    struct timespec ts; clock_gettime(0, &ts);
    if (t) *t = ts.tv_sec;
    return ts.tv_sec;
}
int timespec_get(struct timespec *ts, int base) { if (base != 1) return 0; clock_gettime(0, ts); return base; }
struct timeval { long tv_sec, tv_usec; };
int gettimeofday(struct timeval *tv, void *tz) {
    (void)tz; struct timespec ts; clock_gettime(0, &ts);
    if (tv) { tv->tv_sec = ts.tv_sec; tv->tv_usec = ts.tv_nsec / 1000; }
    return 0;
}
clock_t clock(void) {
    struct timespec ts;
    if (clock_gettime(2, &ts)) return (clock_t)-1;                /* CLOCK_PROCESS_CPUTIME_ID */
    return (clock_t)(ts.tv_sec * 1000000 + ts.tv_nsec / 1000);
}
int nanosleep(const struct timespec *a, struct timespec *rem) { return (int)__ret(__sc2(SYS_nanosleep, a, rem)); }
int clock_nanosleep(clockid_t c, int flags, const struct timespec *a, struct timespec *rem) {
    long r = __sc4(SYS_clock_nanosleep, c, flags, a, rem);
    return (int)-r;                                                  /* (the error number itself, not errno) */
}
int usleep(unsigned long us) {
    struct timespec ts = {(time_t)(us / 1000000), (long)(us % 1000000) * 1000};
    return nanosleep(&ts, 0);
}
unsigned sleep(unsigned s) {
    struct timespec ts = {(time_t)s, 0}, rem = {0, 0};
    if (nanosleep(&ts, &rem)) return (unsigned)rem.tv_sec;
    return 0;
}
#else
/* ---- Windows: the clocks of kernel32 (time.h names time _time64 and so on there: UCRT's names) */
typedef struct { unsigned long lo, hi; } tc_FT;
void GetSystemTimePreciseAsFileTime(tc_FT *); int QueryPerformanceCounter(long long *); int QueryPerformanceFrequency(long long *);
void *GetCurrentProcess(void); int GetProcessTimes(void *, tc_FT *, tc_FT *, tc_FT *, tc_FT *);
void GetSystemTimeAsFileTime(tc_FT *);
static long long ft64(tc_FT t) { return (long long)(((unsigned long long)t.hi << 32) | t.lo); }
static long long qpc_hz;
int clock_gettime(int c, struct timespec *ts) {
    if (c == 0) {                                                   /* CLOCK_REALTIME */
        tc_FT ft; GetSystemTimePreciseAsFileTime(&ft);
        long long v = ft64(ft) - 116444736000000000LL;              /* (100 ns since 1601) */
        ts->tv_sec = v / 10000000; ts->tv_nsec = (long)(v % 10000000) * 100;
        return 0;
    }
    if (!qpc_hz) QueryPerformanceFrequency(&qpc_hz);
    long long t; QueryPerformanceCounter(&t);
    ts->tv_sec = t / qpc_hz; ts->tv_nsec = (long)((t % qpc_hz) * 1000000000LL / qpc_hz);
    return 0;
}
time_t time(time_t *t) {
    struct timespec ts; clock_gettime(0, &ts);
    if (t) *t = ts.tv_sec;
    return ts.tv_sec;
}
int timespec_get(struct timespec *ts, int base) { if (base != 1) return 0; clock_gettime(0, ts); return base; }
clock_t clock(void) {                                               /* (UCRT's: milliseconds since the process began) */
    tc_FT c, e, k, u, now;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return (clock_t)-1;
    GetSystemTimeAsFileTime(&now);
    return (clock_t)((ft64(now) - ft64(c)) / 10000);
}
#endif
double difftime(time_t a, time_t b) { return (double)a - (double)b; }

/* ---- the calendar (days from 1970-01-01, proleptic Gregorian) */
static long days_from_civil(long y, int m, int d) {
    y -= m <= 2;
    long era = (y >= 0 ? y : y - 399) / 400;
    long yoe = y - era * 400;
    long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}
static void civil_from_days(long z, long *y, int *m, int *d) {
    z += 719468;
    long era = (z >= 0 ? z : z - 146096) / 146097;
    long doe = z - era * 146097;
    long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    long mp = (5 * doy + 2) / 153;
    *d = (int)(doy - (153 * mp + 2) / 5 + 1);
    *m = (int)(mp < 10 ? mp + 3 : mp - 9);
    *y = yoe + era * 400 + (*m <= 2);
}
static int leap(long y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }
static void fill_tm(long long t, long off, int isdst, const char *zone, struct tm *tm) {
    long long s = t + off;
    long long days = s >= 0 ? s / 86400 : -((-s + 86399) / 86400);
    long rem = (long)(s - days * 86400);
    long y; int m, d;
    civil_from_days((long)days, &y, &m, &d);
    tm->tm_year = (int)(y - 1900); tm->tm_mon = m - 1; tm->tm_mday = d;
    tm->tm_hour = (int)(rem / 3600); tm->tm_min = (int)(rem / 60 % 60); tm->tm_sec = (int)(rem % 60);
    tm->tm_wday = (int)((days % 7 + 11) % 7);                          /* (1970-01-01 was a Thursday) */
    tm->tm_yday = (int)(days - days_from_civil(y, 1, 1));
    tm->tm_isdst = isdst;
#ifndef _WIN32
    tm->tm_gmtoff = off; tm->tm_zone = zone;
#else
    (void)zone;
#endif
}
struct tm *gmtime_r(const time_t *t, struct tm *tm) { fill_tm(*t, 0, 0, "GMT", tm); return tm; }
struct tm *gmtime(const time_t *t) { static __thread struct tm r; return gmtime_r(t, &r); }
struct tm *gmtime_r(const time_t *t, struct tm *tm);
time_t timegm(struct tm *tm);
#ifdef _WIN32
time_t _mkgmtime64(struct tm *tm) { return timegm(tm); }
#endif
time_t timegm(struct tm *tm) {
    long y = tm->tm_year + 1900L + tm->tm_mon / 12; int mo = tm->tm_mon % 12;
    if (mo < 0) { mo += 12; y--; }
    long days = days_from_civil(y, mo + 1, 1) + tm->tm_mday - 1;
    long long t = (long long)days * 86400 + tm->tm_hour * 3600LL + tm->tm_min * 60LL + tm->tm_sec;
    fill_tm(t, 0, 0, "GMT", tm);
    return t;
}

/* ---- time zones: the TZif file (version 2+: 64-bit times) of TZ or /etc/localtime */
static long long *tz_times; static unsigned char *tz_idx; static int tz_n;
static long *tz_off; static unsigned char *tz_dst; static char *tz_abbr; static unsigned char *tz_ai; static int tz_nt;
static int tz_loaded; static volatile int tz_lock;
static long tz_fixed; static char tz_fixed_name[16] = "UTC";
static unsigned long be(const unsigned char *p, int n) { unsigned long v = 0; for (int k = 0; k < n; k++) v = (v << 8) | p[k]; return v; }
#ifdef _WIN32
static int tz_read(const char *path) { (void)path; return 0; }     /* (no TZif files: the system's zone, below) */
typedef struct { long bias; unsigned short sname[32]; unsigned short sdate[8]; long sbias; unsigned short dname[32];
                 unsigned short ddate[8]; long dbias; } tc_TZI;
unsigned long GetTimeZoneInformation(tc_TZI *);
#else
static int tz_read(const char *path) {
    long fd = __sc4(SYS_openat, -100, path, 02000000, 0);
    if (fd < 0) return 0;
    static unsigned char buf[1 << 17];
    long n = 0, r;
    while (n < (long)sizeof buf && (r = __sc3(SYS_read, fd, buf + n, sizeof buf - (size_t)n)) > 0) n += r;
    __sc1(SYS_close, fd);
    if (n < 44 || buf[0] != 'T' || buf[1] != 'Z' || buf[2] != 'i' || buf[3] != 'f') return 0;
    const unsigned char *h = buf;
    int v2 = buf[4] >= '2';
    unsigned long isutc = be(h + 20, 4), isstd = be(h + 24, 4), leapc = be(h + 28, 4), timec = be(h + 32, 4),
                  typec = be(h + 36, 4), charc = be(h + 40, 4);
    int tsz = 4;
    const unsigned char *p = h + 44;
    if (v2) {                                        /* skip the 32-bit block, read the 64-bit one */
        p += timec * 4 + timec + typec * 6 + charc + leapc * 8 + isstd + isutc;
        if (p + 44 > buf + n) return 0;
        h = p;
        isutc = be(h + 20, 4); isstd = be(h + 24, 4); leapc = be(h + 28, 4); timec = be(h + 32, 4);
        typec = be(h + 36, 4); charc = be(h + 40, 4);
        p = h + 44; tsz = 8;
    }
    if (p + timec * (tsz + 1) + typec * 6 + charc > buf + n || !typec) return 0;
    tz_times = (long long *)malloc(sizeof(long long) * (timec + 1));
    tz_idx = (unsigned char *)malloc(timec + 1);
    tz_off = (long *)malloc(sizeof(long) * typec); tz_dst = (unsigned char *)malloc(typec); tz_ai = (unsigned char *)malloc(typec);
    tz_abbr = (char *)malloc(charc + 1);
    if (!tz_times || !tz_idx || !tz_off || !tz_dst || !tz_ai || !tz_abbr) return 0;
    for (unsigned long k = 0; k < timec; k++) {
        unsigned long v = be(p + k * tsz, tsz);
        tz_times[k] = tsz == 8 ? (long long)v : (long long)(int)(unsigned)v;
    }
    p += timec * tsz;
    for (unsigned long k = 0; k < timec; k++) tz_idx[k] = p[k];
    p += timec;
    for (unsigned long k = 0; k < typec; k++) {
        tz_off[k] = (long)(int)(unsigned)be(p + 6 * k, 4); tz_dst[k] = p[6 * k + 4]; tz_ai[k] = p[6 * k + 5];
    }
    p += typec * 6;
    memcpy(tz_abbr, p, charc); tz_abbr[charc] = 0;
    tz_n = (int)timec; tz_nt = (int)typec;
    return 1;
}
#endif
void tzset(void) {
    __lock(&tz_lock);
    if (!tz_loaded) {
        tz_loaded = 1;
        const char *tz = getenv("TZ");
        char path[512];
        if (tz && *tz == ':') tz++;
        if (tz && (!*tz || !strcmp(tz, "UTC") || !strcmp(tz, "UTC0") || !strcmp(tz, "GMT") || !strcmp(tz, "GMT0"))) tz_nt = 0;
        else if (tz && *tz) {
            int ok = 0;
            if (*tz == '/') ok = tz_read(tz);
            else { snprintf(path, sizeof path, "/usr/share/zoneinfo/%s", tz); ok = tz_read(path); }
            if (!ok) {                                  /* a POSIX string's standard part: NAME[+-]hh[:mm] */
                int k = 0;
                while (tz[k] && ((tz[k] | 32) >= 'a' && (tz[k] | 32) <= 'z') && k < 15) { tz_fixed_name[k] = tz[k]; k++; }
                tz_fixed_name[k] = 0;
                int sign = 1; const char *q = tz + k;
                if (*q == '+' || *q == '-') { if (*q == '-') sign = -1; q++; }
                long hh = 0, mm = 0;
                while (*q >= '0' && *q <= '9') hh = hh * 10 + (*q++ - '0');
                if (*q == ':') { q++; while (*q >= '0' && *q <= '9') mm = mm * 10 + (*q++ - '0'); }
                tz_fixed = -sign * (hh * 3600 + mm * 60);   /* (POSIX: west of Greenwich is positive) */
            }
        } else {
#ifdef _WIN32
            /* the system's zone now (its summer time too, when it is in it): one offset for every date */
            tc_TZI z; unsigned long r = GetTimeZoneInformation(&z);
            if (r != 0xFFFFFFFFul) tz_fixed = -60L * (z.bias + (r == 2 ? z.dbias : z.sbias));
            tz_fixed_name[0] = 0;
#else
            tz_read("/etc/localtime");
#endif
        }
    }
    __unlock(&tz_lock);
}
static int tz_type_at(long long t) {
    if (!tz_nt) return -1;
    if (!tz_n || t < tz_times[0]) {                     /* before the first change: the first standard type */
        for (int k = 0; k < tz_nt; k++) if (!tz_dst[k]) return k;
        return 0;
    }
    int lo = 0, hi = tz_n - 1;
    while (lo < hi) { int m = (lo + hi + 1) / 2; if (tz_times[m] <= t) lo = m; else hi = m - 1; }
    return tz_idx[lo];
}
struct tm *localtime_r(const time_t *t, struct tm *tm) {
    tzset();
    int k = tz_type_at(*t);
    if (k < 0) fill_tm(*t, tz_fixed, 0, tz_fixed_name, tm);
    else fill_tm(*t, tz_off[k], tz_dst[k], tz_abbr + tz_ai[k], tm);
    return tm;
}
struct tm *localtime(const time_t *t) { static __thread struct tm r; return localtime_r(t, &r); }
time_t mktime(struct tm *tm) {
    tzset();
    struct tm c = *tm;
    long long u = timegm(&c);                          /* the fields as if UTC, then the zone's offset there */
    long long t = u;
    for (int pass = 0; pass < 3; pass++) {
        int k = tz_type_at(t);
        long off = k < 0 ? tz_fixed : tz_off[k];
        t = u - off;
    }
    if (tm->tm_isdst > 0) {                            /* asked for summer time where the guess gave winter */
        int k = tz_type_at(t);
        if (k >= 0 && !tz_dst[k]) for (int j = 0; j < tz_nt; j++) if (tz_dst[j]) { t = u - tz_off[j]; break; }
    }
    time_t r = (time_t)t;
    localtime_r(&r, tm);
    return r;
}
static const char *wd_name[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
static const char *mo_name[] = {"January", "February", "March", "April", "May", "June", "July", "August",
                                "September", "October", "November", "December"};
char *asctime_r(const struct tm *tm, char *b) {
    snprintf(b, 26, "%.3s %.3s%3d %.2d:%.2d:%.2d %d\n", wd_name[tm->tm_wday % 7], mo_name[tm->tm_mon % 12],
             tm->tm_mday, tm->tm_hour, tm->tm_min, tm->tm_sec, 1900 + tm->tm_year);
    return b;
}
char *asctime(const struct tm *tm) { static __thread char b[32]; return asctime_r(tm, b); }
char *ctime(const time_t *t) { struct tm tm; return asctime(localtime_r(t, &tm)); }

static int iso_week(const struct tm *tm, int *year) {
    int wd = (tm->tm_wday + 6) % 7;                    /* Monday 0 */
    int w = (tm->tm_yday - wd + 10) / 7;
    long y = tm->tm_year + 1900L;
    if (w < 1) {
        y--;
        int dec31_yday = leap(y) ? 365 : 364, dec31_wd = (wd - tm->tm_yday - 1 + 700) % 7;
        w = (dec31_yday - dec31_wd + 10) / 7;
    } else if (w == 53) {
        int days = leap(y) ? 366 : 365;
        if (tm->tm_yday - wd + 3 >= days) { w = 1; y++; }
    }
    *year = (int)y;
    return w;
}
size_t strftime(char *s, size_t max, const char *f, const struct tm *tm) {
    size_t n = 0;
    char tmp[64];
    for (; *f; f++) {
        const char *add = tmp;
        tmp[0] = 0;
        if (*f != '%') { tmp[0] = *f; tmp[1] = 0; }
        else {
            f++;
            char pad = 0;
            if (*f == '-' || *f == '_' || *f == '0') pad = *f++;
            if (*f == 'E' || *f == 'O') f++;
            int y, w;
            switch (*f) {
            case 'a': snprintf(tmp, sizeof tmp, "%.3s", wd_name[tm->tm_wday % 7]); break;
            case 'A': add = wd_name[tm->tm_wday % 7]; break;
            case 'b': case 'h': snprintf(tmp, sizeof tmp, "%.3s", mo_name[tm->tm_mon % 12]); break;
            case 'B': add = mo_name[tm->tm_mon % 12]; break;
            case 'c': snprintf(tmp, sizeof tmp, "%.3s %.3s %2d %.2d:%.2d:%.2d %d", wd_name[tm->tm_wday % 7],
                               mo_name[tm->tm_mon % 12], tm->tm_mday, tm->tm_hour, tm->tm_min, tm->tm_sec, 1900 + tm->tm_year); break;
            case 'C': snprintf(tmp, sizeof tmp, "%02d", (1900 + tm->tm_year) / 100); break;
            case 'd': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : pad == '_' ? "%2d" : "%02d", tm->tm_mday); break;
            case 'e': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : pad == '0' ? "%02d" : "%2d", tm->tm_mday); break;
            case 'D': snprintf(tmp, sizeof tmp, "%02d/%02d/%02d", tm->tm_mon + 1, tm->tm_mday, (tm->tm_year + 1900) % 100); break;
            case 'F': snprintf(tmp, sizeof tmp, "%d-%02d-%02d", 1900 + tm->tm_year, tm->tm_mon + 1, tm->tm_mday); break;
            case 'g': iso_week(tm, &y); snprintf(tmp, sizeof tmp, "%02d", y % 100); break;
            case 'G': iso_week(tm, &y); snprintf(tmp, sizeof tmp, "%d", y); break;
            case 'H': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : pad == '_' ? "%2d" : "%02d", tm->tm_hour); break;
            case 'I': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : pad == '_' ? "%2d" : "%02d", tm->tm_hour % 12 ? tm->tm_hour % 12 : 12); break;
            case 'j': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : "%03d", tm->tm_yday + 1); break;
            case 'k': snprintf(tmp, sizeof tmp, "%2d", tm->tm_hour); break;
            case 'l': snprintf(tmp, sizeof tmp, "%2d", tm->tm_hour % 12 ? tm->tm_hour % 12 : 12); break;
            case 'm': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : pad == '_' ? "%2d" : "%02d", tm->tm_mon + 1); break;
            case 'M': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : "%02d", tm->tm_min); break;
            case 'n': add = "\n"; break;
            case 't': add = "\t"; break;
            case 'p': add = tm->tm_hour < 12 ? "AM" : "PM"; break;
            case 'P': add = tm->tm_hour < 12 ? "am" : "pm"; break;
            case 'r': snprintf(tmp, sizeof tmp, "%02d:%02d:%02d %s", tm->tm_hour % 12 ? tm->tm_hour % 12 : 12, tm->tm_min, tm->tm_sec, tm->tm_hour < 12 ? "AM" : "PM"); break;
            case 'R': snprintf(tmp, sizeof tmp, "%02d:%02d", tm->tm_hour, tm->tm_min); break;
            case 's': { struct tm c = *tm; snprintf(tmp, sizeof tmp, "%lld", (long long)mktime(&c)); break; }
            case 'S': snprintf(tmp, sizeof tmp, pad == '-' ? "%d" : "%02d", tm->tm_sec); break;
            case 'T': snprintf(tmp, sizeof tmp, "%02d:%02d:%02d", tm->tm_hour, tm->tm_min, tm->tm_sec); break;
            case 'u': snprintf(tmp, sizeof tmp, "%d", tm->tm_wday ? tm->tm_wday : 7); break;
            case 'U': snprintf(tmp, sizeof tmp, "%02d", (tm->tm_yday + 7 - tm->tm_wday) / 7); break;
            case 'V': w = iso_week(tm, &y); snprintf(tmp, sizeof tmp, "%02d", w); break;
            case 'w': snprintf(tmp, sizeof tmp, "%d", tm->tm_wday); break;
            case 'W': snprintf(tmp, sizeof tmp, "%02d", (tm->tm_yday + 7 - (tm->tm_wday + 6) % 7) / 7); break;
            case 'x': snprintf(tmp, sizeof tmp, "%02d/%02d/%02d", tm->tm_mon + 1, tm->tm_mday, (tm->tm_year + 1900) % 100); break;
            case 'X': snprintf(tmp, sizeof tmp, "%02d:%02d:%02d", tm->tm_hour, tm->tm_min, tm->tm_sec); break;
            case 'y': snprintf(tmp, sizeof tmp, "%02d", (tm->tm_year + 1900) % 100); break;
            case 'Y': snprintf(tmp, sizeof tmp, "%d", tm->tm_year + 1900); break;
#ifdef _WIN32
            case 'z': { tzset(); long o = tz_fixed; char sg = o < 0 ? '-' : '+'; if (o < 0) o = -o;
                        snprintf(tmp, sizeof tmp, "%c%02ld%02ld", sg, o / 3600, o / 60 % 60); break; }
            case 'Z': tzset(); add = tz_fixed_name; break;
#else
            case 'z': { long o = tm->tm_gmtoff; char sg = o < 0 ? '-' : '+'; if (o < 0) o = -o;
                        snprintf(tmp, sizeof tmp, "%c%02ld%02ld", sg, o / 3600, o / 60 % 60); break; }
            case 'Z': add = tm->tm_zone ? tm->tm_zone : ""; break;
#endif
            case '%': add = "%"; break;
            case 0: f--; add = ""; break;
            default: tmp[0] = '%'; tmp[1] = *f; tmp[2] = 0;
            }
        }
        size_t k = strlen(add);
        if (n + k >= max) return 0;
        memcpy(s + n, add, k); n += k;
    }
    if (n >= max) return 0;
    s[n] = 0;
    return n;
}
