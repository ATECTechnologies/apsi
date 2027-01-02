/* Apsi native runtime: files and folders, model and array files (safetensors, .npy), time, and an HTTP/1.1 server
 * (one event loop over non-blocking sockets: many idle keep-alive clients cost little; the handlers, which are Apsi
 * code, run one at a time on that loop). Included by apsi_tensor.c; the library modules written in Apsi wrap these. */
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <sys/stat.h>
#include <dirent.h>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <direct.h>
#include <io.h>
typedef SOCKET sock_t;
#define SOCK_BAD INVALID_SOCKET
#define sock_close closesocket
#define sock_poll WSAPoll
#define SOCK_WOULDBLOCK(e) ((e) == WSAEWOULDBLOCK)
static int sock_err(void) { return WSAGetLastError(); }
#else
#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <signal.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <fcntl.h>
#include <unistd.h>
typedef int sock_t;
#define SOCK_BAD (-1)
#define sock_close close
#define sock_poll poll
#define SOCK_WOULDBLOCK(e) ((e) == EAGAIN || (e) == EWOULDBLOCK)
static int sock_err(void) { return errno; }
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

static double now_s(void) {                 /* wall-clock seconds since 1970 */
#ifdef _WIN32
    FILETIME ft; GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;     /* 100 ns since 1601 */
    return (double)(t - 116444736000000000ULL) * 1e-7;
#else
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}
/* the bits of floating-point numbers (struct.pack / unpack in Apsi, _py/struct.apsi): IEEE 754, as stored */
/* struct's fast path: formats with an explicit byte order (< > = !) and the codes x c b B ? h H i I l L q Q f d s.
   __st("unpack", fmt, data, offset) -> tuple; __st("pack", fmt, buffer, offset, values) writes into a bytearray
   (buffer none: returns bytes). Anything else, or a value out of range, gives none and the Apsi code in
   _py/struct takes over (with Python's errors). */
static int st_item(const char *f, int64_t *i, int64_t *count, char *code) {
    while (f[*i] == ' ' || f[*i] == '\t' || f[*i] == '\n') (*i)++;
    if (!f[*i]) return 0;
    int64_t c = -1; while (f[*i] >= '0' && f[*i] <= '9') { c = (c < 0 ? 0 : c * 10) + (f[*i] - '0'); (*i)++; if (c > 1 << 24) return -1; }
    if (!f[*i]) return -1;
    *code = f[(*i)++]; *count = c < 0 ? 1 : c; return 1;
}
static int st_size(char c) {
    switch (c) { case 'x': case 'c': case 'b': case 'B': case '?': case 's': return 1; case 'h': case 'H': return 2;
                 case 'i': case 'I': case 'l': case 'L': case 'f': return 4; case 'q': case 'Q': case 'd': return 8; default: return 0; }
}
static int64_t st_calc(const char *f) {
    if (!(f[0] == '<' || f[0] == '>' || f[0] == '=' || f[0] == '!')) return -1;
    int64_t i = 1, total = 0, count; char code; int r;
    while ((r = st_item(f, &i, &count, &code)) == 1) { int sz = st_size(code); if (!sz) return -1; total += sz * count; }
    return r < 0 ? -1 : total;
}
static int st_u64(AV v, uint64_t *out) {                    /* an Int (or bool) as 64 bits; 1 if it is one */
    if (v.t == T_INT || v.t == T_BOOL) { *out = (uint64_t)v.i; return v.i < 0 ? 2 : 1; }
    if (a_is(v, O_BIG)) { char *t = a_big_text(v); if (t[0] == '-' || strlen(t) > 20) { free(t); return 0; }
        errno = 0; unsigned long long x = strtoull(t, NULL, 10); int ok = errno == 0; free(t); *out = (uint64_t)x; return ok; }
    return 0;
}
BI(lb_st) {
    (void)self; (void)kw;
    if (n < 4 || !a_is(a[0], O_STR) || !a_is(a[1], O_STR) || a[3].t != T_INT) return A_NONE;
    const char *op = ((AStr *)a[0].o)->s, *f = ((AStr *)a[1].o)->s; int64_t off = a[3].i;
    int64_t total = st_calc(f); if (total < 0 || off < 0) return A_NONE;
    int little = f[0] == '<' || f[0] == '=';
    if (!strcmp(op, "unpack")) {
        AV d = a[2]; if (a_is(d, O_BYTEARRAY)) d = ((ABArr *)d.o)->data;
        if (!a_is(d, O_BYTES)) return A_NONE;
        AStr *b = (AStr *)d.o; if (off + total > b->len) return A_NONE;
        const unsigned char *p = (const unsigned char *)b->s + off;
        AV out = a_list(0, NULL); int sp = a_ntmp; A_PUSH(out);
        int64_t i = 1, count; char code;
        while (st_item(f, &i, &count, &code) == 1) {
            int sz = st_size(code);
            if (code == 'x') { p += count; continue; }
            if (code == 's') { a_list_append((AList *)out.o, a_bytes((const char *)p, count)); p += count; continue; }
            for (int64_t k = 0; k < count; k++, p += sz) {
                if (code == 'c') { a_list_append((AList *)out.o, a_bytes((const char *)p, 1)); continue; }
                uint64_t u = 0; for (int j = 0; j < sz; j++) u |= (uint64_t)p[little ? j : sz - 1 - j] << (8 * j);
                AV v;
                switch (code) {
                case 'f': { uint32_t w = (uint32_t)u; float x; memcpy(&x, &w, 4); v = a_float(x); break; }
                case 'd': { double x; memcpy(&x, &u, 8); v = a_float(x); break; }
                case '?': v = a_bool(u != 0); break;
                case 'b': v = a_int((int8_t)u); break; case 'h': v = a_int((int16_t)u); break;
                case 'i': case 'l': v = a_int((int32_t)u); break; case 'q': v = a_int((int64_t)u); break;
                case 'Q': if (u >> 63) { char t[24]; snprintf(t, sizeof t, "%llu", (unsigned long long)u); v = a_big_parse(t); } else v = a_int((int64_t)u); break;
                default: v = a_int((int64_t)u); break;
                }
                a_list_append((AList *)out.o, v);
            }
        }
        AList *l = (AList *)out.o; AV t = a_tuple(l->len, l->v); a_ntmp = sp; return t;
    }
    if (!strcmp(op, "pack") && n >= 5 && (a_is(a[4], O_LIST) || a_is(a[4], O_TUPLE))) {
        AList *vals = (AList *)a[4].o; int64_t k = 0;
        unsigned char tmp[256]; unsigned char *buf; int own = 0;
        if (a[2].t == T_NONE) { if (off) return A_NONE; buf = total <= 256 ? tmp : (unsigned char *)malloc((size_t)total + 1); own = total > 256; }
        else { if (!a_is(a[2], O_BYTEARRAY)) return A_NONE; AStr *b = (AStr *)((ABArr *)a[2].o)->data.o; if (off + total > b->len) return A_NONE; buf = (unsigned char *)b->s; }
        /* check every value first, so a failure leaves the buffer as it was (and the Apsi code raises) */
        for (int pass = 0; pass < 2; pass++) {
            unsigned char *p = buf + (a[2].t == T_NONE ? 0 : off); int64_t i = 1, count; char code; k = 0;
            while (st_item(f, &i, &count, &code) == 1) {
                int sz = st_size(code);
                if (code == 'x') { if (pass) memset(p, 0, (size_t)count); p += count; continue; }
                if (code == 's') {
                    if (k >= vals->len) goto fail;
                    AV v = vals->v[k++]; if (a_is(v, O_BYTEARRAY)) v = ((ABArr *)v.o)->data;
                    if (!a_is(v, O_BYTES)) goto fail;
                    if (pass) { AStr *sv = (AStr *)v.o; int64_t m = sv->len < count ? sv->len : count; memcpy(p, sv->s, (size_t)m); memset(p + m, 0, (size_t)(count - m)); }
                    p += count; continue;
                }
                for (int64_t c = 0; c < count; c++, p += sz) {
                    if (k >= vals->len) goto fail;
                    AV v = vals->v[k++]; uint64_t u = 0;
                    if (code == 'f' || code == 'd') {
                        double x; if (v.t == T_FLOAT) x = v.f; else if (v.t == T_INT) x = (double)v.i; else goto fail;
                        if (code == 'f') { float y = (float)x; if (isinf(y) && !isinf(x)) goto fail; uint32_t w; memcpy(&w, &y, 4); u = w; } else memcpy(&u, &x, 8);
                    } else if (code == 'c') {
                        if (!a_is(v, O_BYTES) || ((AStr *)v.o)->len != 1) goto fail; u = (unsigned char)((AStr *)v.o)->s[0];
                    } else if (code == '?') { u = a_truthy(v) ? 1 : 0; }
                    else {
                        int r = st_u64(v, &u); if (!r) goto fail;
                        int sgn = code == 'b' || code == 'h' || code == 'i' || code == 'l' || code == 'q';
                        if (r == 2 && !sgn) goto fail;                                       /* negative into unsigned */
                        if (sz < 8) { int64_t x = (int64_t)u;
                            if (sgn ? (x < -(1LL << (8 * sz - 1)) || x >= (1LL << (8 * sz - 1))) : (u >> (8 * sz)) != 0) goto fail; }
                        else if (sgn && r == 1 && !(v.t == T_INT || v.t == T_BOOL)) goto fail;    /* a big Int into q */
                    }
                    if (pass) for (int j = 0; j < sz; j++) p[little ? j : sz - 1 - j] = (unsigned char)(u >> (8 * j));
                }
            }
            if (k != vals->len) goto fail;
        }
        if (a[2].t == T_NONE) { AV r = a_bytes((const char *)buf, total); if (own) free(buf); return r; }
        return a_bool(1);
    fail:
        if (own) free(buf);
        return A_NONE;
    }
    if (!strcmp(op, "size")) return a_int(total);
    return A_NONE;
}
BI(lb_f64_bits) { (void)self; (void)kw; (void)n; double d = a[0].t == T_INT ? (double)a[0].i : a[0].f; int64_t r; memcpy(&r, &d, 8); return a_int(r); }
BI(lb_bits_f64) { (void)self; (void)kw; (void)n; int64_t b = a[0].i; double d; memcpy(&d, &b, 8); return a_float(d); }
BI(lb_f32_bits) { (void)self; (void)kw; (void)n; float f = (float)(a[0].t == T_INT ? (double)a[0].i : a[0].f); uint32_t r; memcpy(&r, &f, 4); return a_int((int64_t)r); }
BI(lb_bits_f32) { (void)self; (void)kw; (void)n; uint32_t b = (uint32_t)a[0].i; float f; memcpy(&f, &b, 4); return a_float((double)f); }
BI(lb_time) { (void)self; (void)kw; (void)n; (void)a; return a_float(now_s()); }
static int64_t mono_ns(void) {             /* a steady clock in nanoseconds (for real-time loops) */
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER c; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (int64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}
BI(lb_mono_ns) { (void)self; (void)kw; (void)n; (void)a; return a_int(mono_ns()); }
/* __wait_until_ns(deadline, spin): sleep, then spin on the steady clock, so a tick lands within microseconds of its
   deadline while the processor stays mostly idle. The sleep is on an absolute deadline (no drift from the time the
   call took): Linux clock_nanosleep(TIMER_ABSTIME), Windows a high-resolution waitable timer (0.5 ms steps; 1 ms
   Sleep where there is none). How late the system wakes us is learnt as the loop runs (a decaying worst case), and
   the spin covers that: a quiet machine spins a few tens of microseconds, a busy one more, never a fixed guess.
   The spin pauses the core between reads (less power, a hyper-thread sibling keeps its speed). */
#ifdef __linux__
#include <sys/prctl.h>
#include <sched.h>
#include <sys/mman.h>
#endif
static int64_t rt_wake = 60000;                       /* the learnt wake-up lateness, ns */
static inline void rt_relax(void) {
#if defined(__ANXC__) && defined(__x86_64__)
    __builtin_anx_pause();
#elif defined(__ANXC__)
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
#ifdef _WIN32
static HANDLE rt_timer;
#endif
BI(lb_wait_until_ns) {
    (void)self; (void)kw; int64_t dl = a[0].i, spin_max = n > 1 ? a[1].i : 200000;
    int64_t spin = rt_wake + rt_wake / 4 + 20000;
    if (spin > spin_max && spin_max > 0) spin = spin_max;
    int64_t wake = dl - spin, now = mono_ns();
    if (wake > now) {
#ifdef _WIN32
        if (!rt_timer) {
            typedef HANDLE (WINAPI *CWT)(void *, const wchar_t *, DWORD, DWORD);
            CWT cw = (CWT)(void *)GetProcAddress(GetModuleHandleA("kernel32.dll"), "CreateWaitableTimerExW");
            if (cw) rt_timer = cw(NULL, NULL, 0x00000002 /* HIGH_RESOLUTION */, 0x1F0003 /* TIMER_ALL_ACCESS */);
            if (!rt_timer && cw) rt_timer = cw(NULL, NULL, 0, 0x1F0003);
        }
        LARGE_INTEGER due; due.QuadPart = -((wake - now) / 100);   /* relative, 100 ns units */
        if (rt_timer && due.QuadPart < 0 && SetWaitableTimer(rt_timer, &due, 0, NULL, NULL, FALSE)) WaitForSingleObject(rt_timer, INFINITE);
        else Sleep((DWORD)((wake - now) / 1000000));
#elif defined(__linux__)
        struct timespec ts = {(time_t)(wake / 1000000000LL), (long)(wake % 1000000000LL)};
        while (clock_nanosleep(CLOCK_MONOTONIC, 1 /* TIMER_ABSTIME */, &ts, NULL) == EINTR) {}
#else
        int64_t s = wake - now; struct timespec ts = {(time_t)(s / 1000000000LL), (long)(s % 1000000000LL)};
        while (nanosleep(&ts, &ts) && errno == EINTR) {}
#endif
        int64_t late = mono_ns() - wake;                  /* learn how late the system woke us */
        if (late > rt_wake) rt_wake = late > 2000000 ? 2000000 : late;   /* (a worst case counts at once ...) */
        else rt_wake -= (rt_wake - late) / 64;                          /* (... and is forgotten slowly) */
    }
    while (mono_ns() < dl) rt_relax();
    return A_NONE;
}
/* __rt_mode(on): while a real-time loop runs: Windows 1 ms timers, the thread at time-critical priority and in the
   "Pro Audio" multimedia class (the scheduler favours it); Linux no timer slack, real-time priority where allowed
   (SCHED_FIFO; quietly nothing without the right), memory locked so no page fault stalls a tick (where allowed) */
BI(lb_rt_mode) {
    (void)self; (void)kw; (void)n; int on = a_truthy(a[0]);
#ifdef _WIN32
    static HMODULE wm, av; static HANDLE task; static int prio_was = 0;
    typedef unsigned (WINAPI *TP)(unsigned);
    if (!wm) wm = LoadLibraryA("winmm.dll");
    if (wm) { TP f = (TP)(void *)GetProcAddress(wm, on ? "timeBeginPeriod" : "timeEndPeriod"); if (f) f(1); }
    if (on) { prio_was = GetThreadPriority(GetCurrentThread()); SetThreadPriority(GetCurrentThread(), 15 /* TIME_CRITICAL */); }
    else SetThreadPriority(GetCurrentThread(), prio_was);
    if (!av) av = LoadLibraryA("avrt.dll");
    if (av) {
        if (on && !task) {
            typedef HANDLE (WINAPI *AVS)(const wchar_t *, DWORD *);
            AVS f = (AVS)(void *)GetProcAddress(av, "AvSetMmThreadCharacteristicsW"); DWORD idx = 0;
            if (f) task = f(L"Pro Audio", &idx);
        } else if (!on && task) {
            typedef BOOL (WINAPI *AVR)(HANDLE);
            AVR f = (AVR)(void *)GetProcAddress(av, "AvRevertMmThreadCharacteristics");
            if (f) f(task);
            task = NULL;
        }
    }
#elif defined(__linux__)
    prctl(29, on ? 1 : 0, 0, 0, 0);
    static int pol_was = -1; static struct sched_param sp_was;
    if (on) {
        pol_was = sched_getscheduler(0); sched_getparam(0, &sp_was);
        struct sched_param sp; memset(&sp, 0, sizeof sp); sp.sched_priority = 20;
        (void)sched_setscheduler(0, 1 /* SCHED_FIFO */, &sp);   /* (refused without the right: nothing changes) */
        (void)mlockall(1 | 2 /* MCL_CURRENT | MCL_FUTURE */);
    } else if (pol_was >= 0) {
        (void)sched_setscheduler(0, pol_was, &sp_was);
        (void)munlockall();
    }
#else
    (void)on;
#endif
    return A_NONE;
}
BI(lb_sleep) {
    (void)self; (void)kw; (void)n; double s = a_c_f64(a[0]); if (s <= 0) return A_NONE;
#ifdef _WIN32
    Sleep((DWORD)(s * 1000));
#else
    struct timespec ts = {(time_t)s, (long)((s - (double)(time_t)s) * 1e9)}; while (nanosleep(&ts, &ts) && errno == EINTR) {}
#endif
    return A_NONE;
}

/* ------------------------------------------------------------------ files and folders: __fs(op, path, arg) */
static int cmp_names(const void *x, const void *y) { return strcmp(STR(*(const AV *)x)->s, STR(*(const AV *)y)->s); }
static int mkdirs(const char *path) {
    char p[4096]; snprintf(p, sizeof p, "%s", path); size_t n = strlen(p);
    for (size_t i = 1; i <= n; i++) if (p[i] == '/' || p[i] == '\\' || p[i] == 0) {
        char c = p[i]; p[i] = 0;
        if (p[0] && !(i == 2 && p[1] == ':')) {
#ifdef _WIN32
            if (_mkdir(p) && errno != EEXIST) return -1;
#else
            if (mkdir(p, 0777) && errno != EEXIST) return -1;
#endif
        }
        p[i] = c;
    }
    return 0;
}
/* rename that replaces what is there (os.replace): Windows' rename() refuses an existing target */
static int a_replace(const char *from, const char *to) {
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : (errno = EEXIST, -1);
#else
    return rename(from, to);
#endif
}
BI(lb_fs) {
    (void)self; (void)kw; const char *op = lib_str(a[0], "fs")->s, *path = lib_str(a[1], "fs")->s; struct stat st;
    /* apsi run's policy: the path as the host reads it (from the program's folder), checked; messages keep the text */
    int fm = !strcmp(op, "mkdir") || !strcmp(op, "remove") || !strcmp(op, "rmdir") || !strcmp(op, "rename") || !strcmp(op, "append")
             || !strcmp(op, "writeb") || !strcmp(op, "chmod") ? 2 : 1;
    const char *rp = strcmp(op, "cwd") ? a_fs_path(path, fm, "file access") : path;
    if (!strcmp(op, "list")) {
        DIR *d = opendir(rp); if (!d) a_error("FileNotFoundError", "cannot list the folder '%s': %s", path, strerror(errno));
        AV lst = a_list(0, NULL); int sp = a_ntmp; A_PUSH(lst); struct dirent *e;
        while ((e = readdir(d))) { if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue; a_list_append((AList *)lst.o, a_str(e->d_name)); }
        closedir(d);
        AList *l = (AList *)lst.o; qsort(l->v, (size_t)l->len, sizeof(AV), cmp_names);
        a_ntmp = sp; return lst;
    }
    if (!strcmp(op, "isdir")) return a_bool(!stat(rp, &st) && S_ISDIR(st.st_mode));
    if (!strcmp(op, "isfile")) return a_bool(!stat(rp, &st) && S_ISREG(st.st_mode));
    if (!strcmp(op, "size")) { if (stat(rp, &st)) a_error("FileNotFoundError", "no file '%s'", path); return a_int((int64_t)st.st_size); }
    if (!strcmp(op, "mtime")) {                     /* (seconds with their fraction, as Python's getmtime) */
        if (stat(rp, &st)) a_error("FileNotFoundError", "no file '%s'", path);
#if defined(_WIN32)
        return a_float((double)st.st_mtime);
#elif defined(__APPLE__)
        return a_float((double)st.st_mtimespec.tv_sec + st.st_mtimespec.tv_nsec * 1e-9);
#else
        return a_float((double)st.st_mtim.tv_sec + st.st_mtim.tv_nsec * 1e-9);
#endif
    }
    if (!strcmp(op, "atime")) { if (stat(rp, &st)) a_error("FileNotFoundError", "no file '%s'", path); return a_float((double)st.st_atime); }
    if (!strcmp(op, "ctime")) { if (stat(rp, &st)) a_error("FileNotFoundError", "no file '%s'", path); return a_float((double)st.st_ctime); }
    if (!strcmp(op, "mode")) { if (stat(rp, &st)) a_error("FileNotFoundError", "no file '%s'", path); return a_int((int64_t)st.st_mode); }
    if (!strcmp(op, "mkdir")) { if (mkdirs(rp)) a_error("OSError", "cannot make the folder '%s': %s", path, strerror(errno)); return A_NONE; }
    if (!strcmp(op, "remove")) { if (remove(rp)) a_error("OSError", "cannot remove '%s': %s", path, strerror(errno)); return A_NONE; }
    if (!strcmp(op, "rmdir")) {
#ifdef _WIN32
        if (_rmdir(rp))
#else
        if (rmdir(rp))
#endif
            a_error("OSError", "cannot remove the folder '%s': %s", path, strerror(errno));
        return A_NONE;
    }
    if (!strcmp(op, "rename")) { if (a_replace(rp, a_fs_path(lib_str(a[2], "fs")->s, 2, "file access"))) a_error("OSError", "cannot rename '%s': %s", path, strerror(errno)); return A_NONE; }
    if (!strcmp(op, "append")) {
        FILE *f = a_fopen_w(rp, "ab"); if (!f) a_error("IOError", "cannot open '%s': %s", path, strerror(errno));
        AStr *s = lib_str(a[2], "append_text"); fwrite(s->s, 1, (size_t)s->len, f); fclose(f); return A_NONE;
    }
    if (!strcmp(op, "cwd")) { char b[4096]; if (!getcwd(b, sizeof b)) return a_str("."); return a_str(b); }
    if (!strcmp(op, "readb")) {                                      /* the whole file as bytes */
        FILE *f = fopen(rp, "rb"); if (!f) a_error("FileNotFoundError", "[Errno 2] No such file or directory: '%s'", path);
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); if (sz < 0) sz = 0;
        char *buf = (char *)malloc((size_t)sz + 1); size_t got = fread(buf, 1, (size_t)sz, f); fclose(f);
        AV r = a_bytes(buf, (int64_t)got); free(buf); return r;
    }
    if (!strcmp(op, "chmod")) {                                      /* Windows keeps only the read-only bit */
        if (a[2].t != T_INT) a_error("TypeError", "chmod mode must be an integer"); int mode = (int)a[2].i;
#ifdef _WIN32
        int r = _chmod(rp, (mode & 0200) ? 0x0180 : 0x0100);
#else
        int r = chmod(rp, (mode_t)mode);
#endif
        if (r != 0) a_error("FileNotFoundError", "[Errno %d] %s: '%s'", errno, strerror(errno), path);
        return A_NONE;
    }
    if (!strcmp(op, "writeb")) {
        AStr *d = lib_str(a[2], "fs"); FILE *f = a_fopen_w(rp, "wb"); if (!f) a_error("OSError", "cannot write '%s': %s", path, strerror(errno));
        fwrite(d->s, 1, (size_t)d->len, f); fclose(f); return A_NONE;
    }
    a_error("ValueError", "fs: unknown operation '%s'", op);
}

/* ------------------------------------------------------------------ safetensors and .npy */
static unsigned char *read_all(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); if (!f) a_error("FileNotFoundError", "cannot open '%s': %s", path, strerror(errno));
    if (fseek(f, 0, SEEK_END)) { fclose(f); a_error("IOError", "cannot read '%s'", path); }
    long long n = (long long)ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = (unsigned char *)malloc((size_t)n + 1); if (!b) { fclose(f); a_error("MemoryError", "the file '%s' (%lld bytes) does not fit in memory", path, n); }
    if (n && fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); a_error("IOError", "cannot read '%s'", path); }
    fclose(f); *len = (size_t)n; return b;
}
static float half_to_f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (!m) f = s; else { int k = -1; do { k++; m <<= 1; } while (!(m & 1024)); m &= 1023; f = s | (uint32_t)(112 - k) << 23 | m << 13; } }
    else if (e == 31) f = s | 0x7f800000 | m << 13;
    else f = s | (e + 112) << 23 | m << 13;
    float r; memcpy(&r, &f, 4); return r;
}
static void put_tensor_bytes(ATensor *t, const unsigned char *src, const char *code, int64_t count) {
    for (int64_t i = 0; i < count; i++) {
        double v;
        if (!strcmp(code, "F64")) { double x; memcpy(&x, src + 8 * i, 8); v = x; }
        else if (!strcmp(code, "F32")) { float x; memcpy(&x, src + 4 * i, 4); v = x; }
        else if (!strcmp(code, "F16")) { uint16_t x; memcpy(&x, src + 2 * i, 2); v = half_to_f(x); }
        else if (!strcmp(code, "BF16")) { uint16_t x; memcpy(&x, src + 2 * i, 2); uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); v = f; }
        else if (!strcmp(code, "I64")) { int64_t x; memcpy(&x, src + 8 * i, 8); ((int64_t *)t->p)[i] = x; continue; }
        else if (!strcmp(code, "I32")) { int32_t x; memcpy(&x, src + 4 * i, 4); v = x; }
        else if (!strcmp(code, "I16")) { int16_t x; memcpy(&x, src + 2 * i, 2); v = x; }
        else if (!strcmp(code, "I8")) v = (int8_t)src[i];
        else if (!strcmp(code, "U16")) { uint16_t x; memcpy(&x, src + 2 * i, 2); v = x; }
        else if (!strcmp(code, "U8") || !strcmp(code, "BOOL")) v = src[i];
        else a_error("ValueError", "safetensors: the type %s is not supported natively", code);
        t_set(t, i, v);
    }
}
static int st_dtype(const char *code, int *size) {
    static const struct { const char *c; int dt, sz; } m[] = {{"F64", DT_F64, 8}, {"F32", DT_F32, 4}, {"F16", DT_F32, 2}, {"BF16", DT_F32, 2},
        {"I64", DT_I64, 8}, {"I32", DT_I64, 4}, {"I16", DT_I64, 2}, {"I8", DT_I64, 1}, {"U8", DT_U8, 1}, {"U16", DT_I64, 2}, {"BOOL", DT_BOOL, 1}};
    for (size_t i = 0; i < sizeof m / sizeof m[0]; i++) if (!strcmp(m[i].c, code)) { *size = m[i].sz; return m[i].dt; }
    return -1;
}
static AV json_parse_text(const char *s, size_t n) { AV f = a_global_builtin("json_parse"); AV t = a_strn(s, (int64_t)n); return a_call(f, 1, &t, NULL); }
/* the tensor table as Python's json.dumps(sort_keys=True, separators=(",", ":")) writes it (ASCII, \\uXXXX escapes):
 * Apsi checkpoints hash it together with the data */
typedef struct { const char *name; const char *code; int nd; const int64_t *sh; uint64_t a, b; } LayRow;
static int lay_cmp(const void *x, const void *y) { return strcmp(((const LayRow *)x)->name, ((const LayRow *)y)->name); }
static void py_json_str(HCtx *h, const char *s) {
    h_update(h, "\"", 1);
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        uint32_t cp = *p; int k = 1;
        if (cp >= 0xF0) { cp = ((cp & 7) << 18) | ((p[1] & 63) << 12) | ((p[2] & 63) << 6) | (p[3] & 63); k = 4; }
        else if (cp >= 0xE0) { cp = ((cp & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63); k = 3; }
        else if (cp >= 0xC0) { cp = ((cp & 31) << 6) | (p[1] & 63); k = 2; }
        char b[16]; int bl;
        if (cp == '"') bl = snprintf(b, sizeof b, "\\\""); else if (cp == '\\') bl = snprintf(b, sizeof b, "\\\\");
        else if (cp == '\n') bl = snprintf(b, sizeof b, "\\n"); else if (cp == '\r') bl = snprintf(b, sizeof b, "\\r");
        else if (cp == '\t') bl = snprintf(b, sizeof b, "\\t"); else if (cp == 8) bl = snprintf(b, sizeof b, "\\b"); else if (cp == 12) bl = snprintf(b, sizeof b, "\\f");
        else if (cp < 32 || (cp > 126 && cp < 0x10000)) bl = snprintf(b, sizeof b, "\\u%04x", cp);
        else if (cp >= 0x10000) { uint32_t v = cp - 0x10000; bl = snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 1023)); }
        else { b[0] = (char)cp; bl = 1; }
        h_update(h, b, (size_t)bl); p += k;
    }
    h_update(h, "\"", 1);
}
static void layout_hash(HCtx *h, LayRow *rows, int64_t n) {
    qsort(rows, (size_t)n, sizeof(LayRow), lay_cmp);
    h_update(h, "{", 1);
    for (int64_t i = 0; i < n; i++) {
        char b[64]; int bl;
        if (i) h_update(h, ",", 1);
        py_json_str(h, rows[i].name); h_update(h, ":[", 2); py_json_str(h, rows[i].code); h_update(h, ",[", 2);
        for (int d = 0; d < rows[i].nd; d++) { bl = snprintf(b, sizeof b, d ? ",%lld" : "%lld", (long long)rows[i].sh[d]); h_update(h, b, (size_t)bl); }
        bl = snprintf(b, sizeof b, "],[%llu,%llu]]", (unsigned long long)rows[i].a, (unsigned long long)rows[i].b); h_update(h, b, (size_t)bl);
    }
    h_update(h, "}", 1);
}
/* __st_load(path, names_or_none) -> (tensors dict, metadata dict) */
static void *map_private(const char *path, size_t *len);
BI(lb_st_load) {
    (void)self; (void)kw; const char *path = a_fs_path(lib_str(a[0], "load_safetensors")->s, 1, "model files"); size_t len;
    /* a big file is mapped (copy-on-write): its tensors are views on the mapping, no copy and no allocation; the
       mapping goes when the last of them does */
    unsigned char *b = NULL; ATensor *holder = NULL;
    { FILE *pf = fopen(path, "rb"); long long fl = -1; if (pf) { if (!fseek(pf, 0, SEEK_END)) fl = (long long)ftell(pf); fclose(pf); }
#ifdef _WIN32
      if (fl >= ((long long)2 << 30) && !getenv("APSI_NO_MMAP")) {   /* (Windows: a mapped file cannot be saved over) */
#else
      if (fl >= (1 << 20) && !getenv("APSI_NO_MMAP")) {
#endif
          size_t ml = 0; void *mp = map_private(path, &ml);
          if (mp) { int64_t hsh = (int64_t)ml; holder = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR); holder->dt = DT_U8; holder->nd = 1;
                    holder->sh[0] = hsh; holder->n = hsh; holder->p = mp; holder->pad = 2; holder->base = NULL; b = (unsigned char *)mp; len = ml; } } }
    int sp0 = a_ntmp; if (holder) A_PUSH(a_obj(holder));
    if (!b) b = read_all(path, &len);
    if (len < 8) { if (!holder) free(b); a_error("ValueError", "'%s' is not a safetensors file", path); }
    uint64_t hn = le64(b); if (hn > len - 8 || hn > ((uint64_t)100 << 20)) { if (!holder) free(b); a_error("ValueError", "'%s' is not a safetensors file (bad header size)", path); }
    int sp = a_ntmp; AV head = json_parse_text((const char *)b + 8, (size_t)hn); A_PUSH(head);
    if (!a_is(head, O_DICT)) { if (!holder) free(b); a_error("ValueError", "'%s': the header is not a JSON object", path); }
    AV out = a_dict(); A_PUSH(out); AV meta = a_dict(); A_PUSH(meta);
    ADict *H = (ADict *)head.o; const unsigned char *data = b + 8 + hn; uint64_t dlen = len - 8 - hn;
    AV want = n > 1 ? a[1] : A_NONE;
    if (n > 2 && a_truthy(a[2])) {                       /* verify an Apsi checkpoint's SHA-256 */
        AV mv; const char *want_hex = NULL;
        if (a_dict_get(H, a_str("__metadata__"), &mv) && a_is(mv, O_DICT)) { AV sv; if (a_dict_get((ADict *)mv.o, a_str("sha256"), &sv) && a_is(sv, O_STR)) want_hex = STR(sv)->s; }
        if (want_hex) {
            LayRow *rows = (LayRow *)malloc(sizeof(LayRow) * (size_t)(H->nent + 1)); int64_t *shs = (int64_t *)malloc(sizeof(int64_t) * MAXD * (size_t)(H->nent + 1)); int64_t k = 0; uint64_t end = 0;
            for (int64_t i = 0; i < H->nent; i++) {
                if (!H->e[i].used || !a_is(H->e[i].k, O_STR) || !strcmp(STR(H->e[i].k)->s, "__metadata__")) continue;
                AV v = H->e[i].v; AList *sl = (AList *)a_getitem(v, a_str("shape")).o, *ol = (AList *)a_getitem(v, a_str("data_offsets")).o;
                int nd = (int)(sl->len < MAXD ? sl->len : MAXD); for (int d = 0; d < nd; d++) shs[k * MAXD + d] = sl->v[d].i;
                rows[k] = (LayRow){STR(H->e[i].k)->s, STR(a_getitem(v, a_str("dtype")))->s, nd, shs + k * MAXD, (uint64_t)ol->v[0].i, (uint64_t)ol->v[1].i};
                if (rows[k].b > end) end = rows[k].b; k++;
            }
            HCtx hc; h_init(&hc, H_SHA256); layout_hash(&hc, rows, k); free(rows); free(shs);
            if (end > dlen) end = dlen;
            h_update(&hc, data, (size_t)end); uint8_t d[32]; h_final(&hc, d); char got[65]; static const char *hx = "0123456789abcdef";
            for (int i = 0; i < 32; i++) { got[2 * i] = hx[d[i] >> 4]; got[2 * i + 1] = hx[d[i] & 15]; } got[64] = 0;
            if (strcmp(got, want_hex)) { if (!holder) free(b); a_error("ValueError", "%s is damaged or was modified: its data does not match the SHA-256 stored in the file", path); }
        }
    }
    for (int64_t i = 0; i < H->nent; i++) {
        if (!H->e[i].used) continue;
        AV k = H->e[i].k, v = H->e[i].v; if (!a_is(k, O_STR)) continue;
        if (!strcmp(STR(k)->s, "__metadata__")) { if (a_is(v, O_DICT)) a_tmp[sp + 2] = meta = v; continue; }
        if (want.t != T_NONE && !a_contains(want, k)) continue;
        AV dt = a_getitem(v, a_str("dtype")), shp = a_getitem(v, a_str("shape")), off = a_getitem(v, a_str("data_offsets"));
        int esz; int dtn = st_dtype(STR(dt)->s, &esz);
        if (dtn < 0) { if (!holder) free(b); a_error("ValueError", "'%s': tensor '%s' has the type %s, which native programs do not read", path, STR(k)->s, STR(dt)->s); }
        AList *sl = (AList *)shp.o; int64_t sh[MAXD]; if (sl->len > MAXD) { if (!holder) free(b); a_error("ValueError", "too many dimensions"); }
        int64_t count = 1; for (int64_t j = 0; j < sl->len; j++) { sh[j] = sl->v[j].i; count *= sh[j]; }
        int64_t o0 = ((AList *)off.o)->v[0].i, o1 = ((AList *)off.o)->v[1].i;
        if (o0 < 0 || o1 < o0 || (uint64_t)o1 > dlen || o1 - o0 != count * esz) { if (!holder) free(b); a_error("ValueError", "'%s': tensor '%s' has bad offsets", path, STR(k)->s); }
        int same = (dtn == DT_F64 && esz == 8) || (dtn == DT_F32 && esz == 4 && !strcmp(STR(dt)->s, "F32")) || (dtn == DT_I64 && esz == 8) || dtn == DT_BOOL || dtn == DT_U8;
        ATensor *t;
        if (holder && same && ((uintptr_t)(data + o0) % (uintptr_t)esz) == 0) {   /* a view on the mapped file */
            t = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR); t->dt = (uint8_t)dtn; t->nd = (uint8_t)sl->len; t->dev = 0;
            t->n = count; for (int64_t j = 0; j < sl->len; j++) t->sh[j] = sh[j];
            t->p = (void *)(data + o0); t->base = (AObj *)holder; a_own(a_obj(holder)); A_PUSH(a_obj(t));
        } else {
            t = t_new(dtn, (int)sl->len, sh); A_PUSH(a_obj(t));
            if (same) memcpy(t->p, data + o0, (size_t)(count * esz));
            else put_tensor_bytes(t, data + o0, STR(dt)->s, count);
        }
        a_dict_set((ADict *)out.o, k, a_obj(t)); a_ntmp--;
    }
    if (!holder) free(b);
    AV r = ltuple2(out, meta); a_ntmp = sp; return r;
}
static void json_esc(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) { unsigned char c = (unsigned char)*s; if (c == '"' || c == '\\') fprintf(f, "\\%c", c); else if (c < 32) fprintf(f, "\\u%04x", c); else fputc(c, f); }
    fputc('"', f);
}
/* __st_save(path, {name: tensor}, {key: text}) */
BI(lb_st_save) {
    (void)self; (void)kw; const char *path = a_fs_path(lib_str(a[0], "save_safetensors")->s, 2, "saving model files");
    if (!a_is(a[1], O_DICT)) a_error("TypeError", "save_safetensors(path, tensors): tensors is a dict of name -> tensor");
    ADict *D = (ADict *)a[1].o; int sp = a_ntmp;
    int64_t cnt = 0; for (int64_t i = 0; i < D->nent; i++) if (D->e[i].used) cnt++;
    ATensor **ts = (ATensor **)malloc(sizeof(ATensor *) * (size_t)(cnt + 1)); const char **nm = (const char **)malloc(sizeof(char *) * (size_t)(cnt + 1)); int64_t k = 0;
    ATensor **lg = (ATensor **)malloc(sizeof(ATensor *) * (size_t)(cnt + 1)); const char **cd = (const char **)malloc(sizeof(char *) * (size_t)(cnt + 1));
    static const char *codes[] = {"F64", "F32", "I64", "BOOL", "U8"};
    for (int64_t i = 0; i < D->nent; i++) if (D->e[i].used) {
        if (!a_is(D->e[i].k, O_STR)) { free(ts); free(nm); free(lg); free(cd); a_error("TypeError", "save_safetensors: the names are text"); }
        AV v0 = D->e[i].v; const char *tag = NULL;
        if (a_is(v0, O_TUPLE) && ((AList *)v0.o)->len == 2 && a_is(((AList *)v0.o)->v[1], O_STR)) {   /* (tensor, "U8" | "I8" | "U16" | "F32"): stored in that type */
            tag = STR(((AList *)v0.o)->v[1])->s; v0 = ((AList *)v0.o)->v[0];
        }
        AV t = deepval(v0); if (!is_t(t)) t = as_tensor(t); if (TT(t)->dev) t = to_host(t); A_PUSH(t);
        lg[k] = TT(t); ts[k] = TT(t); cd[k] = codes[TT(t)->dt];
        if (tag && (!strcmp(tag, "U8") || !strcmp(tag, "I8")) && TT(t)->dt == DT_U8) cd[k] = tag;   /* one-byte codes: as they are */
        else if (tag && (!strcmp(tag, "U8") || !strcmp(tag, "I8") || !strcmp(tag, "U16") || !strcmp(tag, "F16"))) {
            int w = !strcmp(tag, "U16") || !strcmp(tag, "F16") ? 2 : 1; int64_t nb = TT(t)->n * w;
            ATensor *b = t_new(DT_BOOL, 1, &nb); A_PUSH(a_obj(b));
            for (int64_t q = 0; q < TT(t)->n; q++) {
                long long v = (long long)llround(t_get(TT(t), q));
                if (w == 1) ((uint8_t *)b->p)[q] = (uint8_t)(v & 0xFF);
                else { ((uint8_t *)b->p)[2 * q] = (uint8_t)(v & 0xFF); ((uint8_t *)b->p)[2 * q + 1] = (uint8_t)((v >> 8) & 0xFF); }
            }
            ts[k] = b; cd[k] = tag;
        } else if (tag && !strcmp(tag, "F32") && TT(t)->dt != DT_F32) {
            AV c = tcopy(TT(t), DT_F32); A_PUSH(c); lg[k] = TT(c); ts[k] = TT(c); cd[k] = "F32";
        }
        nm[k++] = STR(D->e[i].k)->s;
    }
    char tmp[4200]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = a_fopen_w(tmp, "wb"); if (!f) { free(ts); free(nm); free(lg); free(cd); a_error("IOError", "cannot write '%s': %s", path, strerror(errno)); }
    /* the header first in a memory buffer, so its length is known */
    char *hb = NULL; size_t hl = 0;
#ifdef _WIN32
    FILE *h = tmpfile();
#else
    FILE *h = open_memstream(&hb, &hl);
#endif
    fputc('{', h); int first = 1;
    char digest_hex[65] = "";
    if (n > 3 && a_truthy(a[3])) {                       /* an Apsi checkpoint: the SHA-256 of the table and the data */
        LayRow *rows = (LayRow *)malloc(sizeof(LayRow) * (size_t)(k + 1)); uint64_t o2 = 0;
        for (int64_t i = 0; i < k; i++) { uint64_t by = (uint64_t)ts[i]->n * (uint64_t)dt_size[ts[i]->dt];
            rows[i] = (LayRow){nm[i], cd[i], lg[i]->nd, lg[i]->sh, o2, o2 + by}; o2 += by; }
        HCtx hc; h_init(&hc, H_SHA256); layout_hash(&hc, rows, k); free(rows);
        for (int64_t i = 0; i < k; i++) h_update(&hc, ts[i]->p, (size_t)ts[i]->n * (size_t)dt_size[ts[i]->dt]);
        uint8_t d[32]; h_final(&hc, d); static const char *hx = "0123456789abcdef";
        for (int i = 0; i < 32; i++) { digest_hex[2 * i] = hx[d[i] >> 4]; digest_hex[2 * i + 1] = hx[d[i] & 15]; } digest_hex[64] = 0;
    }
    if ((n > 2 && a_is(a[2], O_DICT)) || digest_hex[0]) {
        fputs("\"__metadata__\":{", h); int f1 = 1;
        if (n > 2 && a_is(a[2], O_DICT)) { ADict *M = (ADict *)a[2].o;
            for (int64_t i = 0; i < M->nent; i++) if (M->e[i].used) { if (!f1) fputc(',', h); f1 = 0; json_esc(h, STR(a_to_str(M->e[i].k))->s); fputc(':', h); json_esc(h, STR(a_to_str(M->e[i].v))->s); } }
        if (digest_hex[0]) { if (!f1) fputc(',', h); fprintf(h, "\"sha256\":\"%s\"", digest_hex); }
        fputc('}', h); first = 0;
    }
    uint64_t off = 0;
    for (int64_t i = 0; i < k; i++) {
        if (!first) fputc(',', h); first = 0;
        uint64_t bytes = (uint64_t)ts[i]->n * (uint64_t)dt_size[ts[i]->dt];
        json_esc(h, nm[i]); fprintf(h, ":{\"dtype\":\"%s\",\"shape\":[", cd[i]);
        for (int d = 0; d < lg[i]->nd; d++) fprintf(h, d ? ",%lld" : "%lld", (long long)lg[i]->sh[d]);
        fprintf(h, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)(off + bytes)); off += bytes;
    }
    fputc('}', h);
#ifdef _WIN32
    hl = (size_t)ftell(h); hb = (char *)malloc(hl + 8); fseek(h, 0, SEEK_SET); if (fread(hb, 1, hl, h) != hl) hl = 0; fclose(h);
#else
    fclose(h);
#endif
    size_t padded = (hl + 7) & ~(size_t)7; unsigned char lenb[8]; put_le64(lenb, (uint64_t)padded);
    int ok = fwrite(lenb, 1, 8, f) == 8 && fwrite(hb, 1, hl, f) == hl;
    for (size_t i = hl; i < padded; i++) ok = ok && fputc(' ', f) != EOF;
    for (int64_t i = 0; i < k && ok; i++) ok = fwrite(ts[i]->p, (size_t)dt_size[ts[i]->dt], (size_t)ts[i]->n, f) == (size_t)ts[i]->n;
    ok = fclose(f) == 0 && ok; free(hb); free(ts); free(nm); free(lg); free(cd); a_ntmp = sp;
    if (!ok) { remove(tmp); a_error("IOError", "writing '%s' failed (disk full?)", path); }
    remove(path);
    if (a_replace(tmp, path)) a_error("IOError", "cannot replace '%s': %s", path, strerror(errno));   /* a crash never leaves half a file */
    return A_NONE;
}
/* .npy (NumPy's format, version 1 / 2 / 3) */
/* a .npy image in memory -> a tensor; `what` names it in errors (a file, or a member of an .npz) */
static AV npy_parse(const unsigned char *b, size_t len, const char *what) {
    if (len < 12 || memcmp(b, "\x93NUMPY", 6)) a_error("ValueError", "'%s' is not a .npy file", what);
    size_t hl, ho; if (b[6] == 1) { hl = (size_t)b[8] | (size_t)b[9] << 8; ho = 10; } else { hl = le32(b + 8); ho = 12; }
    if (ho + hl > len) a_error("ValueError", "'%s': a broken .npy header", what);
    char head[4096]; size_t cp = hl < sizeof head - 1 ? hl : sizeof head - 1; memcpy(head, b + ho, cp); head[cp] = 0;
    char *d = strstr(head, "descr"), *fo = strstr(head, "fortran_order"), *sh = strstr(head, "shape");
    if (!d || !fo || !sh) a_error("ValueError", "'%s': a broken .npy header", what);
    char descr[16] = ""; { char *q = strchr(d + 6, '\''); if (q) { char *e = strchr(q + 1, '\''); if (e && e - q - 1 < 15) { memcpy(descr, q + 1, (size_t)(e - q - 1)); descr[e - q - 1] = 0; } } }
    if (strstr(fo, "True")) a_error("ValueError", "'%s': Fortran-ordered arrays are not read natively; save with np.ascontiguousarray", what);
    int64_t shp[MAXD]; int nd = 0; char *q = strchr(sh, '(');
    for (q = q ? q + 1 : sh; *q && *q != ')'; ) { while (*q == ' ' || *q == ',') q++; if (*q == ')' || !*q) break; if (nd == MAXD) a_error("ValueError", "too many dimensions"); shp[nd++] = strtoll(q, &q, 10); }
    static const struct { const char *d, *code; } m[] = {{"<f8", "F64"}, {"<f4", "F32"}, {"<f2", "F16"}, {"<i8", "I64"}, {"<i4", "I32"}, {"<i2", "I16"}, {"|i1", "I8"}, {"|u1", "U8"}, {"|b1", "BOOL"}};
    const char *code = NULL; for (size_t i = 0; i < sizeof m / sizeof m[0]; i++) if (!strcmp(m[i].d, descr)) code = m[i].code;
    if (!code) a_error("ValueError", "'%s': the type %s is not read natively (float64/32/16, int64/32/16/8, uint8, bool are)", what, descr);
    int esz; int dt = st_dtype(code, &esz); ATensor *t = t_new(dt, nd, shp);
    if ((uint64_t)t->n * (uint64_t)esz > len - ho - hl) a_error("ValueError", "'%s': the file is shorter than its shape says", what);
    put_tensor_bytes(t, b + ho + hl, code, t->n);
    return a_obj(t);
}
BI(lb_npy_load) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "load_tensor")->s, 1, "model files"); size_t len; unsigned char *b = read_all(path, &len);
    if (len < 12 || memcmp(b, "\x93NUMPY", 6)) { free(b); a_error("ValueError", "'%s' is not a .npy file", path); }
    int sp = a_ntmp; AV r = npy_parse(b, len, path); free(b); a_ntmp = sp;
    return r;
}
/* ---- a .npy file mapped into memory: a tensor bigger than RAM, read and written in place (open_tensor) */
#ifdef _WIN32
void a_unmap(void *p, size_t bytes) { (void)bytes; UnmapViewOfFile(p); }
static void *map_file(const char *path, size_t bytes, int write) {
    HANDLE f = CreateFileA(path, GENERIC_READ | (write ? GENERIC_WRITE : 0), FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    HANDLE m = CreateFileMappingA(f, NULL, write ? PAGE_READWRITE : PAGE_READONLY, 0, 0, NULL); CloseHandle(f);
    if (!m) return NULL;
    void *p = MapViewOfFile(m, write ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, bytes); CloseHandle(m);
    return p;
}
static int map_flush(void *p, size_t bytes) { return FlushViewOfFile(p, bytes) ? 0 : -1; }
static void *map_private(const char *path, size_t *len) {     /* the whole file, copy-on-write (writes stay ours) */
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz; if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) { CloseHandle(f); return NULL; }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_WRITECOPY, 0, 0, NULL); CloseHandle(f);
    if (!m) return NULL;
    void *p = MapViewOfFile(m, FILE_MAP_COPY, 0, 0, 0); CloseHandle(m);
    if (p) *len = (size_t)sz.QuadPart;
    return p;
}
#else
#include <sys/mman.h>
void a_unmap(void *p, size_t bytes) { munmap(p, bytes); }
static void *map_file(const char *path, size_t bytes, int write) {
    int fd = open(path, write ? O_RDWR : O_RDONLY); if (fd < 0) return NULL;
    void *p = mmap(NULL, bytes, PROT_READ | (write ? PROT_WRITE : 0), MAP_SHARED, fd, 0); close(fd);
    return p == MAP_FAILED ? NULL : p;
}
static int map_flush(void *p, size_t bytes) { return msync(p, bytes, MS_SYNC); }
static void *map_private(const char *path, size_t *len) {
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st; if (fstat(fd, &st) || st.st_size <= 0) { close(fd); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0); close(fd);
    if (p == MAP_FAILED) return NULL;
    *len = (size_t)st.st_size;
    return p;
}
#endif
BI(lb_npy_map) {      /* __npy_map(path, shape | none, dtype, mode): mode "w+" makes the file; "r" / "r+" open it */
    (void)self; (void)kw; const char *mode = n > 3 ? lib_str(a[3], "open_tensor")->s : "w+"; const char *path = a_fs_path(lib_str(a[0], "open_tensor")->s, strcmp(mode, "r") ? 3 : 1, "open_tensor()");
    int write = strcmp(mode, "r") != 0;
    if (!strcmp(mode, "w+") || (!strcmp(mode, "r+") && access(path, 0) != 0)) {     /* a new file of zeros */
        int64_t shp[MAXD]; int nd = 0;
        if (a_is(a[1], O_LIST) || a_is(a[1], O_TUPLE)) { AList *L = (AList *)a[1].o; for (int64_t i = 0; i < L->len && nd < MAXD; i++) shp[nd++] = L->v[i].i; }
        else shp[nd++] = a[1].i;
        const char *dn = lib_str(a[2], "open_tensor")->s;
        int dt = !strcmp(dn, "f64") || !strcmp(dn, "float64") ? DT_F64 : !strcmp(dn, "f32") || !strcmp(dn, "float32") ? DT_F32
               : !strcmp(dn, "i64") || !strcmp(dn, "int64") ? DT_I64 : !strcmp(dn, "bool") ? DT_BOOL : -1;
        if (dt < 0) a_error("ValueError", "open_tensor: a native program maps f64, f32, i64 or bool tensors (not %s)", dn);
        static const char *descr[] = {"<f8", "<f4", "<i8", "|b1"};
        char head[512]; int k = snprintf(head, sizeof head, "{'descr': '%s', 'fortran_order': False, 'shape': (", descr[dt]);
        for (int i = 0; i < nd; i++) k += snprintf(head + k, sizeof head - (size_t)k, "%lld,%s", (long long)shp[i], nd > 1 && i < nd - 1 ? " " : "");
        if (nd > 1) k--;
        k += snprintf(head + k, sizeof head - (size_t)k, "), }");
        int total = 10 + k + 1, pad = (64 - total % 64) % 64, hl = k + pad + 1;
        FILE *f = a_fopen_w(path, "wb"); if (!f) a_error("IOError", "cannot write '%s': %s", path, strerror(errno));
        unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)hl, (unsigned char)(hl >> 8)};
        int64_t cnt = 1; for (int i = 0; i < nd; i++) cnt *= shp[i];
        int ok = fwrite(pre, 1, 10, f) == 10 && fwrite(head, 1, (size_t)k, f) == (size_t)k;
        for (int i = 0; i < pad; i++) ok = ok && fputc(' ', f) != EOF;
        ok = ok && fputc('\n', f) != EOF;
        long long body = (long long)cnt * dt_size[dt];
        if (ok && body > 0) ok = fseek(f, (long)(body - 1), SEEK_CUR) == 0 && fputc(0, f) != EOF;   /* sparse: no RAM, no write */
        ok = fclose(f) == 0 && ok; if (!ok) a_error("IOError", "writing '%s' failed (disk full?)", path);
    }
    FILE *f = fopen(path, "rb"); if (!f) a_error("IOError", "no file '%s'", path);
    unsigned char hb[4200]; size_t got = fread(hb, 1, sizeof hb - 1, f); fseek(f, 0, SEEK_END); long long flen = ftell(f); fclose(f);
    if (got < 12 || memcmp(hb, "\x93NUMPY", 6)) a_error("ValueError", "'%s' is not a .npy file", path);
    size_t hl, ho; if (hb[6] == 1) { hl = (size_t)hb[8] | (size_t)hb[9] << 8; ho = 10; } else { hl = le32(hb + 8); ho = 12; }
    if (ho + hl > got) a_error("ValueError", "'%s': a broken .npy header", path);
    char head[4096]; memcpy(head, hb + ho, hl < 4095 ? hl : 4095); head[hl < 4095 ? hl : 4095] = 0;
    char *d = strstr(head, "descr"), *fo = strstr(head, "fortran_order"), *sh = strstr(head, "shape");
    if (!d || !fo || !sh || strstr(fo, "True")) a_error("ValueError", "'%s': not a C-ordered .npy file", path);
    char descr[16] = ""; { char *q = strchr(d + 6, '\''); if (q) { char *e = strchr(q + 1, '\''); if (e && e - q - 1 < 15) { memcpy(descr, q + 1, (size_t)(e - q - 1)); descr[e - q - 1] = 0; } } }
    int dt = !strcmp(descr, "<f8") ? DT_F64 : !strcmp(descr, "<f4") ? DT_F32 : !strcmp(descr, "<i8") ? DT_I64 : !strcmp(descr, "|b1") ? DT_BOOL : -1;
    if (dt < 0) a_error("ValueError", "'%s': %s tensors are not mapped natively (float64, float32, int64, bool are); load_tensor() reads them", path, descr);
    int64_t shp[MAXD]; int nd = 0; char *q = strchr(sh, '(');
    for (q = q ? q + 1 : sh; *q && *q != ')'; ) { while (*q == ' ' || *q == ',') q++; if (*q == ')' || !*q) break; if (nd == MAXD) a_error("ValueError", "too many dimensions"); shp[nd++] = strtoll(q, &q, 10); }
    int64_t cnt = 1; for (int i = 0; i < nd; i++) cnt *= shp[i];
    if ((long long)(ho + hl) + cnt * dt_size[dt] > flen) a_error("ValueError", "'%s': the file is shorter than its shape says", path);
    void *base = map_file(path, (size_t)flen, write);
    if (!base) a_error("IOError", "cannot map '%s' into memory", path);
    ATensor *own = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    own->dt = DT_BOOL; own->nd = 1; own->sh[0] = flen; own->n = flen; own->p = base; own->pad = 2; own->base = NULL;
    int sp = a_ntmp; A_PUSH(a_obj(own));
    ATensor *t = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    t->dt = (uint8_t)dt; t->nd = (uint8_t)nd; t->n = cnt; for (int i = 0; i < nd; i++) t->sh[i] = shp[i];
    t->p = (char *)base + ho + hl; t->base = (AObj *)own; a_own(a_obj(own)); t->pad = write ? 3 : 4;   /* 4: read only */
    a_ntmp = sp; return a_obj(t);
}
BI(lb_npy_flush) {                     /* the pages written so far, onto the disk */
    (void)self; (void)kw; (void)n; AV v = a[0];
    if (!is_t(v) || !TT(v)->base || ((ATensor *)TT(v)->base)->pad != 2) return A_NONE;
    ATensor *own = (ATensor *)TT(v)->base;
    if (map_flush(own->p, (size_t)own->n)) a_error("IOError", "flush: writing the mapped file failed");
    return A_NONE;
}
BI(lb_st_header) {             /* __st_header(path): the JSON header text of a .safetensors file (the tensors unread) */
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "safetensors_info")->s, 1, "model files");
    FILE *f = fopen(path, "rb"); if (!f) a_error("IOError", "no file '%s'", path);
    unsigned char lb[8]; if (fread(lb, 1, 8, f) != 8) { fclose(f); a_error("ValueError", "'%s' is not a .safetensors file", path); }
    uint64_t hl = 0; for (int i = 7; i >= 0; i--) hl = hl << 8 | lb[i];
    if (hl > 100000000ull) { fclose(f); a_error("ValueError", "'%s' is not a .safetensors file", path); }
    char *h = (char *)malloc((size_t)hl + 1); size_t got = fread(h, 1, (size_t)hl, f); fclose(f);
    if (got != hl) { free(h); a_error("ValueError", "'%s' is cut short", path); }
    AV r = a_strn(h, (int64_t)hl); free(h); return r;
}
BI(lb_user_key) {      /* __user_key(): this user's 32-byte signing key (~/.apsi/cache.key, made once, readable by them only) */
    (void)self; (void)kw; (void)n; (void)a;
    char path[4096]; const char *home = getenv("APSI_HOME");
    if (home && *home) snprintf(path, sizeof path, "%s/cache.key", home);
    else {
#ifdef _WIN32
        const char *up = getenv("USERPROFILE");
#else
        const char *up = getenv("HOME");
#endif
        snprintf(path, sizeof path, "%s/.apsi/cache.key", up ? up : ".");
    }
    unsigned char k[33]; FILE *f = fopen(path, "rb");
    if (f) { size_t got = fread(k, 1, 33, f); fclose(f); if (got == 32) return a_bytes((const char *)k, 32); }
    os_random(k, 32);
    char dir[4096]; snprintf(dir, sizeof dir, "%s", path); char *cut = strrchr(dir, '/'); if (cut) { *cut = 0; mkdirs(dir); }
#ifdef _WIN32
    f = fopen(path, "wb");
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600); f = fd >= 0 ? fdopen(fd, "wb") : NULL;
#endif
    if (!f || fwrite(k, 1, 32, f) != 32) { if (f) fclose(f); a_error("IOError", "cannot write the key '%s'", path); }
    fclose(f); return a_bytes((const char *)k, 32);
}
/* ------------------------------------------------------------------ GGUF (llama.cpp / Ollama), as apsi run writes and reads it */
enum { GG_U8, GG_I8, GG_U16, GG_I16, GG_U32, GG_I32, GG_F32, GG_BOOL, GG_STR, GG_ARR, GG_U64, GG_I64, GG_F64 };
enum { GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q8_0 = 8, GT_I8 = 24, GT_I16 = 25, GT_I32 = 26, GT_I64 = 27, GT_F64 = 28, GT_BF16 = 30 };
typedef struct { unsigned char *p; size_t n, cap; } GBuf;
static void gb_put(GBuf *b, const void *d, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 256; b->p = (unsigned char *)realloc(b->p, b->cap); if (!b->p) a_error("MemoryError", "out of memory"); }
    memcpy(b->p + b->n, d, n); b->n += n;
}
static void gb_u32(GBuf *b, uint32_t v) { unsigned char t[4]; for (int i = 0; i < 4; i++) t[i] = (unsigned char)(v >> (8 * i)); gb_put(b, t, 4); }
static void gb_u64(GBuf *b, uint64_t v) { unsigned char t[8]; for (int i = 0; i < 8; i++) t[i] = (unsigned char)(v >> (8 * i)); gb_put(b, t, 8); }
static void gb_str(GBuf *b, const char *s, size_t n) { gb_u64(b, n); gb_put(b, s, n); }
static void gb_pad(GBuf *b, size_t align) { static const unsigned char z[64] = {0}; size_t k = (align - b->n % align) % align; gb_put(b, z, k); }
static uint16_t d2h(double x);
static int gg_type_of(AV v) {
    if (v.t == T_BOOL) return GG_BOOL;
    if (v.t == T_INT) return v.i >= -2147483648LL && v.i < 2147483648LL ? GG_I32 : GG_I64;
    if (v.t == T_FLOAT) return GG_F32;
    if (a_is(v, O_STR)) return GG_STR;
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) return GG_ARR;
    a_error("TypeError", "GGUF metadata holds numbers, text, bools and lists");
}
static void gg_value(GBuf *b, AV v, int t) {
    switch (t) {
    case GG_BOOL: { unsigned char c = (unsigned char)(v.i != 0); gb_put(b, &c, 1); return; }
    case GG_I32: gb_u32(b, (uint32_t)(int32_t)v.i); return;
    case GG_I64: gb_u64(b, (uint64_t)v.i); return;
    case GG_F32: { float f = (float)(v.t == T_INT ? (double)v.i : v.f); uint32_t u; memcpy(&u, &f, 4); gb_u32(b, u); return; }
    case GG_STR: gb_str(b, STR(v)->s, (size_t)STR(v)->len); return;
    case GG_ARR: {
        AList *L = (AList *)v.o;
        if (!L->len) { gb_u32(b, GG_I32); gb_u64(b, 0); return; }
        int t0 = gg_type_of(L->v[0]); gb_u32(b, (uint32_t)t0); gb_u64(b, (uint64_t)L->len);
        for (int64_t i = 0; i < L->len; i++) { if (gg_type_of(L->v[i]) != t0) a_error("TypeError", "GGUF metadata arrays must hold values of one type"); gg_value(b, L->v[i], t0); }
        return; }
    }
}
static uint16_t f_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if (f != f) return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static void gg_q8_0(GBuf *b, const float *x, int64_t n) {        /* ggml Q8_0: f16 scale (amax/127) + 32 int8 */
    for (int64_t k = 0; k < n; k += 32) {
        float amax = 0; for (int j = 0; j < 32; j++) { float v = fabsf(x[k + j]); if (v > amax) amax = v; }
        float d = amax / 127.0f, inv = d != 0 ? 1.0f / d : 0.0f;
        uint16_t h = d2h((double)d); unsigned char hb[2] = {(unsigned char)h, (unsigned char)(h >> 8)}; gb_put(b, hb, 2);
        unsigned char q[32];
        for (int j = 0; j < 32; j++) { float y = x[k + j] * inv; float r = floorf(fabsf(y) + 0.5f); q[j] = (unsigned char)(int8_t)(y < 0 ? -r : y > 0 ? r : 0.0f); }
        gb_put(b, q, 32);
    }
}
static void gg_q4_0(GBuf *b, const float *x, int64_t n) {        /* ggml Q4_0: f16 scale (max/-8) + 16 bytes of 4-bit codes */
    for (int64_t k = 0; k < n; k += 32) {
        int idx = 0; float best = -1; for (int j = 0; j < 32; j++) { float v = fabsf(x[k + j]); if (v > best) { best = v; idx = j; } }
        float mx = x[k + idx], d = mx / -8.0f, inv = d != 0 ? 1.0f / d : 0.0f;
        uint16_t h = d2h((double)d); unsigned char hb[2] = {(unsigned char)h, (unsigned char)(h >> 8)}; gb_put(b, hb, 2);
        unsigned char q[32], o[16];
        for (int j = 0; j < 32; j++) { int v = (int)(int8_t)(int)(x[k + j] * inv + 8.5f); q[j] = (unsigned char)(v > 15 ? 15 : v); }
        for (int j = 0; j < 16; j++) o[j] = (unsigned char)(q[j] | (q[j + 16] << 4));
        gb_put(b, o, 16);
    }
}
/* __gguf_save(path, names, tensors, keys, values, want): want 0 f32, 1 f16, 2 q4_0, 8 q8_0, 30 bf16 */
BI(lb_gguf_save) {
    (void)self; (void)kw; (void)n;
    const char *path = a_fs_path(lib_str(a[0], "save_gguf")->s, 2, "saving model files"); AList *names = (AList *)a[1].o, *ts = (AList *)a[2].o, *ks = (AList *)a[3].o, *vs = (AList *)a[4].o;
    int want = (int)a[5].i; int sp = a_ntmp;
    GBuf head = {0}, data = {0}, infos = {0};
    gb_put(&head, "GGUF", 4); gb_u32(&head, 3); gb_u64(&head, (uint64_t)names->len); gb_u64(&head, (uint64_t)ks->len);
    for (int64_t i = 0; i < ks->len; i++) {
        AStr *k = STR(ks->v[i]); gb_str(&head, k->s, (size_t)k->len);
        if (!strcmp(k->s, "general.alignment") || !strcmp(k->s, "general.file_type")) { gb_u32(&head, GG_U32); gb_u32(&head, (uint32_t)vs->v[i].i); continue; }
        int t = gg_type_of(vs->v[i]); gb_u32(&head, (uint32_t)t); gg_value(&head, vs->v[i], t);
    }
    uint64_t off = 0;
    for (int64_t i = 0; i < names->len; i++) {
        AV tv = deepval(ts->v[i]); if (!is_t(tv)) tv = as_tensor(tv); if (TT(tv)->dev) tv = to_host(tv); A_PUSH(tv);
        ATensor *t = TT(tv); int type; size_t before = data.n;
        if (t->dt == DT_I64) { type = GT_I64; gb_put(&data, t->p, (size_t)t->n * 8); }
        else {
            type = (t->nd >= 2 || want == GT_F16 || want == GT_BF16) ? want : GT_F32;
            if ((type == GT_Q8_0 || type == GT_Q4_0) && (t->nd == 0 || t->sh[t->nd - 1] % 32)) type = want != GT_F32 ? GT_F16 : GT_F32;
            float *f = (float *)malloc(sizeof(float) * (size_t)(t->n ? t->n : 1));
            for (int64_t q = 0; q < t->n; q++) f[q] = (float)t_get(t, q);
            if (type == GT_F32) gb_put(&data, f, (size_t)t->n * 4);
            else if (type == GT_F16) for (int64_t q = 0; q < t->n; q++) { uint16_t h = d2h((double)f[q]); unsigned char hb[2] = {(unsigned char)h, (unsigned char)(h >> 8)}; gb_put(&data, hb, 2); }
            else if (type == GT_BF16) for (int64_t q = 0; q < t->n; q++) { uint16_t h = f_bf16(f[q]); unsigned char hb[2] = {(unsigned char)h, (unsigned char)(h >> 8)}; gb_put(&data, hb, 2); }
            else if (type == GT_Q8_0) gg_q8_0(&data, f, t->n);
            else gg_q4_0(&data, f, t->n);
            free(f);
        }
        AStr *nm = STR(names->v[i]); gb_str(&infos, nm->s, (size_t)nm->len);
        int nd = t->nd ? t->nd : 1; gb_u32(&infos, (uint32_t)nd);
        if (!t->nd) gb_u64(&infos, 1); else for (int d = t->nd - 1; d >= 0; d--) gb_u64(&infos, (uint64_t)t->sh[d]);
        gb_u32(&infos, (uint32_t)type); gb_u64(&infos, off);
        size_t len = data.n - before; gb_pad(&data, 32); off += (uint64_t)(len + ((32 - len % 32) % 32));
    }
    gb_put(&head, infos.p ? infos.p : (unsigned char *)"", infos.n); gb_pad(&head, 32);
    char tmp[4200]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = a_fopen_w(tmp, "wb");
    int ok = f && fwrite(head.p, 1, head.n, f) == head.n && (data.n == 0 || fwrite(data.p, 1, data.n, f) == data.n);
    if (f) ok = fclose(f) == 0 && ok;
    free(head.p); free(data.p); free(infos.p); a_ntmp = sp;
    if (!ok) { remove(tmp); a_error("IOError", "writing '%s' failed", path); }
    if (a_replace(tmp, path)) a_error("IOError", "cannot replace '%s'", path);
    return A_NONE;
}
typedef struct { const unsigned char *b; size_t n, p; } GRd;
static uint64_t gr_take(GRd *r, int bytes) { if (r->p + (size_t)bytes > r->n) a_error("ValueError", "GGUF file is truncated or damaged"); uint64_t v = 0; for (int i = bytes - 1; i >= 0; i--) v = v << 8 | r->b[r->p + (size_t)i]; r->p += (size_t)bytes; return v; }
static AV gr_str(GRd *r) { uint64_t k = gr_take(r, 8); if (k > r->n - r->p) a_error("ValueError", "GGUF file is truncated or damaged"); AV s = a_strn((const char *)r->b + r->p, (int64_t)k); r->p += k; return s; }
static AV gr_value(GRd *r, int t, int depth) {
    switch (t) {
    case GG_U8: return a_int((int64_t)gr_take(r, 1)); case GG_I8: return a_int((int8_t)gr_take(r, 1));
    case GG_U16: return a_int((int64_t)gr_take(r, 2)); case GG_I16: return a_int((int16_t)gr_take(r, 2));
    case GG_U32: return a_int((int64_t)gr_take(r, 4)); case GG_I32: return a_int((int32_t)gr_take(r, 4));
    case GG_U64: return a_int((int64_t)gr_take(r, 8)); case GG_I64: return a_int((int64_t)gr_take(r, 8));
    case GG_F32: { uint32_t u = (uint32_t)gr_take(r, 4); float f; memcpy(&f, &u, 4); return a_float(f); }
    case GG_F64: { uint64_t u = gr_take(r, 8); double d; memcpy(&d, &u, 8); return a_float(d); }
    case GG_BOOL: return a_bool(gr_take(r, 1) != 0);
    case GG_STR: return gr_str(r);
    case GG_ARR: {
        if (depth > 8) a_error("ValueError", "GGUF metadata nested too deep");
        int et = (int)gr_take(r, 4); uint64_t k = gr_take(r, 8); if (k > r->n - r->p) a_error("ValueError", "GGUF file is truncated or damaged");
        AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l);
        for (uint64_t i = 0; i < k; i++) { AV v = gr_value(r, et, depth + 1); a_list_append((AList *)l.o, v); }
        a_ntmp = sp; return l; }
    }
    a_error("ValueError", "GGUF: unknown metadata type %d", t);
}
/* __gguf_read(path): [version, {key: value}, [[name, shape, type, offset], ...], data start] */
BI(lb_gguf_read) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "gguf_info")->s, 1, "model files");
    FILE *f = fopen(path, "rb"); if (!f) a_error("IOError", "no file '%s'", path);
    fseek(f, 0, SEEK_END); long long flen = ftell(f); fseek(f, 0, SEEK_SET);
    size_t cap = (size_t)(flen < (64LL << 20) ? flen : (64LL << 20));     /* the header is at the start: 64 MB is plenty */
    unsigned char *b = (unsigned char *)malloc(cap + 1); size_t got = fread(b, 1, cap, f); fclose(f);
    if (got < 24 || memcmp(b, "GGUF", 4)) { free(b); a_error("ValueError", "%s is not a GGUF file", path); }
    GRd r = {b, got, 4}; int sp = a_ntmp;
    int version = (int)gr_take(&r, 4); if (version != 2 && version != 3) { free(b); a_error("ValueError", "GGUF version %d is not supported (2 and 3 are)", version); }
    uint64_t nt = gr_take(&r, 8), nkv = gr_take(&r, 8);
    AV kvd = a_dict(); A_PUSH(kvd); int64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) { AV k = gr_str(&r); A_PUSH(k); AV v = gr_value(&r, (int)gr_take(&r, 4), 0); a_dict_set((ADict *)kvd.o, k, v);
        if (!strcmp(STR(k)->s, "general.alignment")) { if (v.t != T_INT || v.i < 1 || v.i > (1 << 20)) { free(b); a_error("ValueError", "GGUF file has an invalid general.alignment"); } align = v.i; } }
    AV infos = a_list(0, NULL); A_PUSH(infos);
    for (uint64_t i = 0; i < nt; i++) {
        AV nm = gr_str(&r); A_PUSH(nm); uint32_t nd = (uint32_t)gr_take(&r, 4);
        if (nd > 8) { free(b); a_error("ValueError", "GGUF tensor '%s' has %u dimensions (ggml allows at most 4)", STR(nm)->s, nd); }
        int64_t dims[8]; for (uint32_t d = 0; d < nd; d++) dims[d] = (int64_t)gr_take(&r, 8);
        AV shp = a_list(0, NULL); A_PUSH(shp); for (int d = (int)nd - 1; d >= 0; d--) a_list_append((AList *)shp.o, a_int(dims[d]));
        int64_t t = (int64_t)gr_take(&r, 4), off = (int64_t)gr_take(&r, 8);
        AV row = a_list(0, NULL); A_PUSH(row); a_list_append((AList *)row.o, nm); a_list_append((AList *)row.o, shp); a_list_append((AList *)row.o, a_int(t)); a_list_append((AList *)row.o, a_int(off));
        a_list_append((AList *)infos.o, row);
    }
    int64_t start = (int64_t)r.p + (int64_t)((align - (int64_t)r.p % align) % align); free(b);
    AV out = a_list(0, NULL); A_PUSH(out);
    a_list_append((AList *)out.o, a_int(version)); a_list_append((AList *)out.o, kvd); a_list_append((AList *)out.o, infos); a_list_append((AList *)out.o, a_int(start));
    a_ntmp = sp; return out;
}
/* __gguf_tensor(path, absolute offset, type, shape): one tensor decoded (F32 / F16 / BF16 / F64 / ints / Q8_0 / Q4_0) */
BI(lb_gguf_tensor) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "load_gguf")->s, 1, "model files"); int64_t off = a[1].i; int t = (int)a[2].i;
    AList *S = (AList *)a[3].o; int64_t sh[MAXD]; int nd = 0, cnt = 1; int64_t total = 1;
    for (int64_t i = 0; i < S->len && nd < MAXD; i++) { sh[nd++] = S->v[i].i; total *= S->v[i].i; } (void)cnt;
    size_t bytes = t == GT_F32 || t == GT_I32 ? 4 * (size_t)total : t == GT_F16 || t == GT_BF16 || t == GT_I16 ? 2 * (size_t)total : t == GT_I8 ? (size_t)total
                 : t == GT_F64 || t == GT_I64 ? 8 * (size_t)total : t == GT_Q8_0 ? (size_t)((total + 31) / 32) * 34 : t == GT_Q4_0 ? (size_t)((total + 31) / 32) * 18 : 0;
    if (!bytes && total) a_error("ValueError", "GGUF tensor type %d is not read natively (F32, F16, BF16, F64, ints, Q8_0, Q4_0 are)", t);
    FILE *f = fopen(path, "rb"); if (!f) a_error("IOError", "no file '%s'", path);
    unsigned char *b = (unsigned char *)malloc(bytes + 1);
    if (fseek(f, (long)off, SEEK_SET) || fread(b, 1, bytes, f) != bytes) { fclose(f); free(b); a_error("ValueError", "GGUF tensor points outside the file (corrupt or malicious)"); }
    fclose(f);
    ATensor *o = t_new(t == GT_F64 ? DT_F64 : (t == GT_I8 || t == GT_I16 || t == GT_I32 || t == GT_I64) ? DT_I64 : DT_F32, nd, sh);
    for (int64_t i = 0; i < total; i++) {
        double v;
        switch (t) {
        case GT_F32: { float x; memcpy(&x, b + 4 * i, 4); v = x; break; }
        case GT_F16: { uint16_t x = (uint16_t)(b[2 * i] | b[2 * i + 1] << 8); v = half_to_f(x); break; }
        case GT_BF16: { uint32_t u = (uint32_t)(b[2 * i] | b[2 * i + 1] << 8) << 16; float x; memcpy(&x, &u, 4); v = x; break; }
        case GT_F64: { double x; memcpy(&x, b + 8 * i, 8); v = x; break; }
        case GT_I8: v = (int8_t)b[i]; break;
        case GT_I16: { int16_t x; memcpy(&x, b + 2 * i, 2); v = x; break; }
        case GT_I32: { int32_t x; memcpy(&x, b + 4 * i, 4); v = x; break; }
        case GT_I64: { int64_t x; memcpy(&x, b + 8 * i, 8); ((int64_t *)o->p)[i] = x; continue; }
        case GT_Q8_0: { const unsigned char *blk = b + (i / 32) * 34; float d = half_to_f((uint16_t)(blk[0] | blk[1] << 8)); v = (float)((int8_t)blk[2 + i % 32]) * d; break; }
        default: { const unsigned char *blk = b + (i / 32) * 18; float d = half_to_f((uint16_t)(blk[0] | blk[1] << 8)); int j = (int)(i % 32);
                   int q = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4); v = (float)(q - 8) * d; break; }
        }
        t_set(o, i, v);
    }
    free(b); return a_obj(o);
}
/* a tensor as a .npy image in memory (malloc'd; *len its size) */
static unsigned char *npy_image(ATensor *t, size_t *len) {
    static const char *descr[] = {"<f8", "<f4", "<i8", "|b1"};
    char head[512]; int k = snprintf(head, sizeof head, "{'descr': '%s', 'fortran_order': False, 'shape': (", descr[t->dt]);
    for (int i = 0; i < t->nd; i++) k += snprintf(head + k, sizeof head - (size_t)k, "%lld,%s", (long long)t->sh[i], t->nd > 1 && i < t->nd - 1 ? " " : "");
    if (t->nd > 1) k--;
    k += snprintf(head + k, sizeof head - (size_t)k, "), }");
    int total = 10 + k + 1; int pad = (64 - total % 64) % 64; int hl = k + pad + 1;
    size_t data = (size_t)dt_size[t->dt] * (size_t)t->n, n = 10 + (size_t)hl + data;
    unsigned char *o = (unsigned char *)malloc(n ? n : 1); if (!o) a_error("MemoryError", "out of memory");
    unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0}; pre[8] = (unsigned char)hl; pre[9] = (unsigned char)(hl >> 8);
    memcpy(o, pre, 10); memcpy(o + 10, head, (size_t)k); memset(o + 10 + k, ' ', (size_t)pad); o[10 + k + pad] = '\n';
    if (data) memcpy(o + 10 + hl, t->p, data);
    *len = n; return o;
}
static ATensor *host_tensor(AV v) { v = deepval(v); if (!is_t(v)) v = as_tensor(v); if (TT(v)->dev) v = to_host(v); return TT(v); }
BI(lb_npy_save) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "save_tensor")->s, 2, "saving model files"); ATensor *t = host_tensor(a[1]);
    size_t len; unsigned char *img = npy_image(t, &len);
    FILE *f = a_fopen_w(path, "wb"); if (!f) { free(img); a_error("IOError", "cannot write '%s': %s", path, strerror(errno)); }
    int ok = fwrite(img, 1, len, f) == len; free(img);
    ok = fclose(f) == 0 && ok; if (!ok) a_error("IOError", "writing '%s' failed", path);
    return A_NONE;
}
/* ---- .npz: a zip of .npy files (stored, as np.savez writes them) */
static uint32_t npz_crc(const unsigned char *p, size_t n) {
    static uint32_t tab[256]; static int ready = 0;
    if (!ready) { for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; tab[i] = c; } ready = 1; }
    uint32_t c = 0xFFFFFFFFu; for (size_t i = 0; i < n; i++) c = tab[(c ^ p[i]) & 0xFF] ^ (c >> 8); return c ^ 0xFFFFFFFFu;
}
static void put16(FILE *f, unsigned v) { fputc((int)(v & 255), f); fputc((int)((v >> 8) & 255), f); }
static void put32(FILE *f, uint32_t v) { put16(f, v & 0xFFFF); put16(f, v >> 16); }
static unsigned le16(const unsigned char *p) { return (unsigned)p[0] | (unsigned)p[1] << 8; }
/* __npz_save(path, names, tensors) */
BI(lb_npz_save) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "save_params")->s, 2, "saving model files");
    if (!a_is(a[1], O_LIST) || !a_is(a[2], O_LIST)) a_error("TypeError", "__npz_save: names and tensors are lists");
    AList *names = (AList *)a[1].o, *vals = (AList *)a[2].o; int64_t cnt = vals->len;
    if (cnt > 65535) a_error("ValueError", "save_params: at most 65535 tensors in one .npz");
    FILE *f = a_fopen_w(path, "wb"); if (!f) a_error("IOError", "cannot write '%s': %s", path, strerror(errno));
    uint32_t *offs = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(cnt ? cnt : 1) * 3);
    long pos = 0; int ok = 1;
    for (int64_t i = 0; i < cnt; i++) {
        size_t len; unsigned char *img = npy_image(host_tensor(vals->v[i]), &len);
        if (len > 0xFFFFFFF0u) { free(img); free(offs); fclose(f); a_error("ValueError", "save_params: a tensor over 4 GB does not fit an .npz; use save_model (.apsim)"); }
        const char *nm = STR(a_to_str(names->v[i]))->s; char fn[512]; snprintf(fn, sizeof fn, "%s.npy", nm); unsigned fl = (unsigned)strlen(fn);
        uint32_t crc = npz_crc(img, len); offs[3 * i] = (uint32_t)pos; offs[3 * i + 1] = crc; offs[3 * i + 2] = (uint32_t)len;
        put32(f, 0x04034b50); put16(f, 20); put16(f, 0); put16(f, 0); put16(f, 0); put16(f, 0x21);
        put32(f, crc); put32(f, (uint32_t)len); put32(f, (uint32_t)len); put16(f, fl); put16(f, 0);
        ok = ok && fwrite(fn, 1, fl, f) == fl && fwrite(img, 1, len, f) == len; free(img);
        pos += 30 + (long)fl + (long)len;
    }
    long cd = pos;
    for (int64_t i = 0; i < cnt; i++) {
        const char *nm = STR(a_to_str(names->v[i]))->s; char fn[512]; snprintf(fn, sizeof fn, "%s.npy", nm); unsigned fl = (unsigned)strlen(fn);
        put32(f, 0x02014b50); put16(f, 20); put16(f, 20); put16(f, 0); put16(f, 0); put16(f, 0); put16(f, 0x21);
        put32(f, offs[3 * i + 1]); put32(f, offs[3 * i + 2]); put32(f, offs[3 * i + 2]); put16(f, fl); put16(f, 0); put16(f, 0);
        put16(f, 0); put16(f, 0); put32(f, 0); put32(f, offs[3 * i]);
        ok = ok && fwrite(fn, 1, fl, f) == fl; pos += 46 + (long)fl;
    }
    put32(f, 0x06054b50); put16(f, 0); put16(f, 0); put16(f, (unsigned)cnt); put16(f, (unsigned)cnt);
    put32(f, (uint32_t)(pos - cd)); put32(f, (uint32_t)cd); put16(f, 0);
    free(offs); ok = fclose(f) == 0 && ok; if (!ok) a_error("IOError", "writing '%s' failed", path);
    return A_NONE;
}
/* __npz_load(path) -> [[name, tensor], ...] in the order of the archive */
BI(lb_npz_load) {
    (void)self; (void)kw; (void)n; const char *path = a_fs_path(lib_str(a[0], "load_params")->s, 1, "model files"); size_t len; unsigned char *b = read_all(path, &len);
    long e = -1; for (long i = (long)len - 22; i >= 0 && i >= (long)len - 22 - 65535; i--) if (le32(b + i) == 0x06054b50) { e = i; break; }
    if (e < 0) { free(b); a_error("ValueError", "'%s' is not an .npz file", path); }
    unsigned cnt = le16(b + e + 10); uint32_t cd = le32(b + e + 16);
    int sp = a_ntmp; AV out = a_list(0, NULL); A_PUSH(out);
    size_t q = cd;
    for (unsigned i = 0; i < cnt; i++) {
        if (q + 46 > len || le32(b + q) != 0x02014b50) { free(b); a_error("ValueError", "'%s': a broken .npz directory", path); }
        unsigned method = le16(b + q + 10), fl = le16(b + q + 28), xl = le16(b + q + 30), cl = le16(b + q + 32);
        uint32_t csize = le32(b + q + 20), lo = le32(b + q + 42);
        char nm[512]; unsigned k = fl < sizeof nm - 1 ? fl : sizeof nm - 1; memcpy(nm, b + q + 46, k); nm[k] = 0;
        if (method != 0) { free(b); a_error("ValueError", "'%s': '%s' is compressed (np.savez_compressed); the own runtime reads .npz files written by np.savez or save_params", path, nm); }
        if ((size_t)lo + 30 > len) { free(b); a_error("ValueError", "'%s': a broken .npz entry", path); }
        size_t data = lo + 30 + le16(b + lo + 26) + le16(b + lo + 28);
        if (data + csize > len) { free(b); a_error("ValueError", "'%s': '%s' is cut short", path, nm); }
        if (k > 4 && !strcmp(nm + k - 4, ".npy")) nm[k - 4] = 0;
        AV t = npy_parse(b + data, csize, nm); A_PUSH(t);
        AV pair = a_list(0, NULL); A_PUSH(pair); a_list_append((AList *)pair.o, a_str(nm)); a_list_append((AList *)pair.o, t);
        a_list_append((AList *)out.o, pair);
        q += 46 + fl + xl + cl;
    }
    free(b); a_ntmp = sp;
    return out;
}

/* ------------------------------------------------------------------ the HTTP server */
typedef struct { sock_t fd; char *in; size_t inl, incap; char *out; size_t outl, outpos, outcap; double deadline; int state, close_after; char peer[64];
                 int ws, ws_open, ws_pinged, fragop; int64_t wsid; char *frag; size_t fragl; double ws_seen;
                 void *tls; int hs; void *h2; int pfi; } Conn;     /* pfi: its entry in this round's poll list, -1 none */
/* idle connections give their 8 KB input buffer back to a small pool, so a busy keep-alive connection does not
   malloc and free 8 KB per request while 10k idle ones still hold no buffer */
static _Thread_local char *buf_pool[256]; static _Thread_local int buf_pool_n;
static void pool_give(char *b, size_t cap) { if (b && cap == 8192 && buf_pool_n < 256) buf_pool[buf_pool_n++] = b; else free(b); }
static void conn_park(Conn *c) {          /* every pooled block is 8193 bytes: 8 KB plus a NUL */
    pool_give(c->in, c->incap); c->in = NULL; c->incap = 0;
    pool_give(c->out, c->outcap); c->out = NULL; c->outcap = 0;
}
/* TLS for the server (Apsi's own TLS 1.3, in apsi_net.c): io returns bytes, 0 when closed, -1 to wait, -2 on an error;
   hs returns 1 when the handshake is done, 0 / 2 to wait for reading / writing, -1 on an error */
static int srv_tls_setup(const char *cert, const char *key, char *err, size_t errn);
static void *srv_tls_new(sock_t fd);
static int srv_tls_hs(void *ssl);
static long srv_tls_io(void *ssl, char *buf, size_t n, int write);
static int srv_tls_pending(void *ssl);
static void srv_tls_free(void *ssl);
static long conn_recv(Conn *c, char *b, size_t n) {
    if (c->tls) return srv_tls_io(c->tls, b, n, 0);
    long g = (long)recv(c->fd, b, (int)n, 0);
    if (g < 0) return SOCK_WOULDBLOCK(sock_err()) ? -1 : -2;
    return g;
}
static long conn_send(Conn *c, const char *b, size_t n) {
    if (c->tls) { long r = srv_tls_io(c->tls, (char *)b, n, 1); return r == 0 ? -2 : r; }
    long g = (long)send(c->fd, b, (int)n, MSG_NOSIGNAL);
    if (g < 0) return SOCK_WOULDBLOCK(sock_err()) ? -1 : -2;
    return g;
}
/* read what has arrived (a TLS record may hold more than one poll reports): 1 read, 0 nothing yet, -1 closed */
static int conn_fill(Conn *c) {
    int any = 0;
    for (;;) {
        if (!c->in && buf_pool_n) { c->in = buf_pool[--buf_pool_n]; c->incap = 8192; }
        if (c->incap - c->inl < 4096) { size_t n2 = c->incap ? c->incap * 2 : 8192; char *q = (char *)realloc(c->in, n2 + 1); if (!q) return -1; c->in = q; c->incap = n2; }
        long got = conn_recv(c, c->in + c->inl, c->incap - c->inl);
        if (got == -1) return any;
        if (got <= 0) return -1;
        c->inl += (size_t)got; any = 1;
        if (!c->tls || !srv_tls_pending(c->tls)) return 1;
    }
}
enum { C_HEAD = 0, C_BODY, C_WRITE, C_IDLE, C_WS, C_H2 };
static volatile sig_atomic_t http_stop = 0;
static void http_on_signal(int s) { (void)s; http_stop = 1; }
static const char *reason(int st) {
    switch (st) {
    case 101: return "Switching Protocols"; case 200: return "OK"; case 201: return "Created"; case 202: return "Accepted"; case 204: return "No Content"; case 206: return "Partial Content";
    case 301: return "Moved Permanently"; case 302: return "Found"; case 303: return "See Other"; case 304: return "Not Modified"; case 307: return "Temporary Redirect"; case 308: return "Permanent Redirect";
    case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found"; case 405: return "Method Not Allowed";
    case 408: return "Request Timeout"; case 409: return "Conflict"; case 411: return "Length Required"; case 413: return "Content Too Large"; case 415: return "Unsupported Media Type";
    case 421: return "Misdirected Request"; case 422: return "Unprocessable Content"; case 429: return "Too Many Requests"; case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error"; case 501: return "Not Implemented"; case 502: return "Bad Gateway"; case 503: return "Service Unavailable"; case 504: return "Gateway Timeout";
    default: return "Status";
    }
}
static void out_add(Conn *c, const char *s, size_t n) {
    if (c->outl + n + 1 > (size_t)-1 / 2) return;
    if (c->outl + n + 1 > c->outcap || !c->out) {          /* grows by doubling: one answer is a few appends, not a realloc each */
        if (!c->out && buf_pool_n) { c->out = buf_pool[--buf_pool_n]; c->outcap = 8192; }
        size_t cap = c->outcap < 8192 ? 8192 : c->outcap;
        while (cap < c->outl + n + 1) cap *= 2;
        if (cap != c->outcap || !c->out) { char *p = (char *)realloc(c->out, cap + 1); if (!p) return; c->out = p; c->outcap = cap; }
    }
    memcpy(c->out + c->outl, s, n); c->outl += n;
}
/* an answer was sent: a small buffer stays for the next one, a big one goes back */
static void out_done(Conn *c) {
    if (c->outcap > 65536) { free(c->out); c->out = NULL; c->outcap = 0; }
    c->outl = c->outpos = 0;
}
/* Lingering close: the write side is shut first and what the peer still sends is read and dropped for up to
   2 s, so a last frame (an HTTP/2 GOAWAY, an error response) is not destroyed by the TCP reset that closing
   a socket with unread input causes. */
#define LINGER_MAX 512
static struct { sock_t fd; double until; } lg[LINGER_MAX];
static int lg_n;
static int linger_drain(sock_t fd) {                /* 1 when the peer has closed or the socket failed */
    char buf[16384];
    for (int k = 0; k < 64; k++) {
        int r = (int)recv(fd, buf, sizeof buf, 0);
        if (r > 0) continue;
        if (r == 0) return 1;
        return SOCK_WOULDBLOCK(sock_err()) ? 0 : 1;
    }
    return 0;
}
static void linger_close(sock_t fd, double now) {
#ifdef _WIN32
    shutdown(fd, SD_SEND);
#else
    shutdown(fd, SHUT_WR);
#endif
    if (linger_drain(fd) || lg_n == LINGER_MAX) { sock_close(fd); return; }
    lg[lg_n].fd = fd; lg[lg_n].until = now + 2.0; lg_n++;
}
static void linger_tick(double now) {
    for (int k = 0; k < lg_n; k++)
        if (now > lg[k].until || linger_drain(lg[k].fd)) { sock_close(lg[k].fd); lg[k] = lg[--lg_n]; k--; }
}
static void linger_all(void) { for (int k = 0; k < lg_n; k++) sock_close(lg[k].fd); lg_n = 0; }

static void respond_raw(Conn *c, int status, const char *ctype, const char *body, size_t bl, int close_after, const char *extra) {
    char h[512]; int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: %s\r\n\r\n",
        status, reason(status), ctype, bl, extra ? extra : "", close_after ? "close" : "keep-alive");
    out_add(c, h, (size_t)k); out_add(c, body, bl);
    c->close_after |= close_after; c->state = C_WRITE;
}
static void respond_error(Conn *c, int status, const char *msg) {
    char b[256]; int k = snprintf(b, sizeof b, "{\"error\":\"%s\",\"status\":%d}", msg, status);
    respond_raw(c, status, "application/json", b, (size_t)k, 1, "X-Content-Type-Options: nosniff\r\n");
}
static int tok_char(int ch) { return ch > 32 && ch < 127 && !strchr("()<>@,;:\\\"/[]?={}", ch); }
typedef struct { AV handler; int64_t max_body; double t_head, t_body, t_idle; int log; int64_t served; AV ws_handler; double ping; int64_t max_message;
                 double shed, round_start; int64_t shed_count, per_ip;
                 AV defaults; } Srv;   /* defaults: [name, value] pairs every answer gets unless it set that header itself */
/* the server's connections (one server runs at a time): __ws_send / __ws_close reach a WebSocket by its id */
static Conn *srv_cs = NULL; static int srv_nc = 0;
static void ws_frame(Conn *c, int op, const char *data, size_t n) {
    unsigned char h[10]; size_t k = 0; h[k++] = (unsigned char)(0x80 | op);
    if (n < 126) h[k++] = (unsigned char)n;
    else if (n < 65536) { h[k++] = 126; h[k++] = (unsigned char)(n >> 8); h[k++] = (unsigned char)n; }
    else { h[k++] = 127; for (int i = 7; i >= 0; i--) h[k++] = (unsigned char)((uint64_t)n >> (8 * i)); }
    out_add(c, (const char *)h, k); if (n) out_add(c, data, n);
}
static void ws_event(Srv *S, const char *kind, Conn *c, AV data) {
    if (S->ws_handler.t == T_NONE) return;
    int sp = a_ntmp; AV args[3] = {a_str(kind), a_int(c->wsid), data}; A_PUSH(args[0]); A_PUSH(data);
    int64_t id = c->wsid; AHandler h;
    if (!A_TRY(h)) { a_call(S->ws_handler, 3, args, NULL); a_handler = h.prev; }
    else { AV m = a_to_str(a_exc); fprintf(stderr, "[apsi web] websocket %lld %s handler failed: %s\n", (long long)id, kind, STR(m)->s); }
    a_ntmp = sp;
}
static int utf8_ok(const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; ) {
        unsigned char c = p[i]; size_t k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!k || i + k > n) return 0;
        for (size_t j = 1; j < k; j++) if ((p[i + j] & 0xC0) != 0x80) return 0;
        i += k;
    }
    return 1;
}
static void ws_fail(Conn *c, int code, const char *why) {
    char b[128]; size_t n = strlen(why); if (n > 120) n = 120; b[0] = (char)(code >> 8); b[1] = (char)code; memcpy(b + 2, why, n);
    ws_frame(c, 8, b, n + 2); c->close_after = 1;
}
/* the frames that have arrived on a WebSocket: control frames answered here, messages to the program */
static void ws_frames(Srv *S, Conn *c) {
    for (;;) {
        if (c->close_after) { c->inl = 0; return; }
        unsigned char *p = (unsigned char *)c->in; size_t n = c->inl;
        if (n < 2) return;
        int fin = p[0] & 0x80, op = p[0] & 0x0F; uint64_t len = p[1] & 0x7F; size_t at = 2;
        if (p[0] & 0x70) { ws_fail(c, 1002, "reserved bits set"); return; }
        if (!(p[1] & 0x80)) { ws_fail(c, 1002, "client frames must be masked"); return; }
        if (len == 126) { if (n < 4) return; len = ((uint64_t)p[2] << 8) | p[3]; at = 4; }
        else if (len == 127) { if (n < 10) return; len = 0; for (int i = 0; i < 8; i++) len = (len << 8) | p[2 + i]; at = 10; }
        if (op >= 8 && (len > 125 || !fin)) { ws_fail(c, 1002, "bad control frame"); return; }
        if (c->fragl + len > (uint64_t)S->max_message) { ws_fail(c, 1009, "message too big"); return; }
        if (n < at + 4 + len) return;
        unsigned char *m = p + at, *d = p + at + 4;
        for (uint64_t i = 0; i < len; i++) d[i] ^= m[i & 3];
        size_t used = at + 4 + (size_t)len;
        c->ws_seen = now_s(); c->ws_pinged = 0;
        if (op == 9) ws_frame(c, 10, (const char *)d, (size_t)len);
        else if (op == 10) {}
        else if (op == 8) {
            int code = len >= 2 ? (d[0] << 8) | d[1] : 1005;
            ws_frame(c, 8, (const char *)d, len >= 2 ? 2 : 0); c->close_after = 1;
            if (c->ws_open) { c->ws_open = 0; ws_event(S, "close", c, a_int(code)); }
        } else if (op == 1 || op == 2 || op == 0) {
            if (op != 0 && c->fragl) { ws_fail(c, 1002, "new message inside a fragmented one"); return; }
            if (op == 0 && !c->fragl && !c->fragop) { ws_fail(c, 1002, "unexpected continuation"); return; }
            if (op != 0) c->fragop = op;
            char *q = (char *)realloc(c->frag, c->fragl + (size_t)len + 1); if (!q) { c->close_after = 1; return; }
            c->frag = q; memcpy(c->frag + c->fragl, d, (size_t)len); c->fragl += (size_t)len;
            if (fin) {
                int text = c->fragop == 1; size_t L = c->fragl; c->fragl = 0; c->fragop = 0;
                memmove(c->in, c->in + used, c->inl - used); c->inl -= used; used = 0;
                if (text && !utf8_ok((unsigned char *)c->frag, L)) { ws_fail(c, 1007, "invalid UTF-8"); return; }
                AV msg = text ? a_strn(c->frag, (int64_t)L) : a_bytes(c->frag, (int64_t)L);
                ws_event(S, "message", c, msg);
                continue;
            }
        } else { ws_fail(c, 1002, "unknown opcode"); return; }
        memmove(c->in, c->in + used, c->inl - used); c->inl -= used;
    }
}
static Conn *ws_find(int64_t id) { for (int i = 0; i < srv_nc; i++) if (srv_cs[i].ws && srv_cs[i].wsid == id && !srv_cs[i].close_after) return &srv_cs[i]; return NULL; }
BI(lb_ws_send) {      /* __ws_send(id, text or bytes, binary): queue a message; false when that socket is gone */
    (void)self; (void)kw; (void)n; Conn *c = ws_find(a[0].i); if (!c) return a_bool(0);
    AV d = a[1]; int bin = n > 2 && a_truthy(a[2]);
    if (!(a_is(d, O_STR) || a_is(d, O_BYTES))) d = a_to_str(d);
    if (c->outl - c->outpos > (8u << 20)) return a_bool(0);          /* a receiver that does not read: back-pressure */
    ws_frame(c, bin || a_is(d, O_BYTES) ? 2 : 1, STR(d)->s, (size_t)STR(d)->len); return a_bool(1);
}
BI(lb_ws_close) {     /* __ws_close(id, code, reason) */
    (void)self; (void)kw; Conn *c = ws_find(a[0].i); if (!c) return A_NONE;
    int code = n > 1 ? (int)a[1].i : 1000; const char *why = n > 2 && a_is(a[2], O_STR) ? STR(a[2])->s : "";
    char b[128]; size_t L = strlen(why); if (L > 120) L = 120; b[0] = (char)(code >> 8); b[1] = (char)code; memcpy(b + 2, why, L);
    ws_frame(c, 8, b, L + 2); c->close_after = 1; c->ws_open = 0; return A_NONE;
}
/* a whole request is in c->in: call the program and queue its answer; returns the bytes the request used, 0: wait for more */
static size_t http_request(Srv *S, Conn *c) {
    char *end = NULL; size_t hlen = 0;
    for (char *z = c->inl >= 4 ? memchr(c->in, '\n', c->inl) : NULL; z; z = memchr(z + 1, '\n', c->inl - (size_t)(z + 1 - c->in)))
        if (z - c->in >= 3 && z[-1] == '\r' && z[-2] == '\n' && z[-3] == '\r') { end = z + 1; break; }   /* (line ends only) */
    if (!end) { if (c->inl > 16384) respond_error(c, 431, "headers too large"); return 0; }
    hlen = (size_t)(end - c->in);
    if (hlen > 16384) { respond_error(c, 431, "headers too large"); return 0; }
    /* the request line */
    char *p = c->in, *le = strstr(p, "\r\n"); char method[16], target[8192], ver[16];
    { char *sp1 = memchr(p, ' ', (size_t)(le - p)), *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(le - sp1 - 1)) : NULL;
      if (!sp1 || !sp2 || sp1 - p >= 16 || sp2 - sp1 - 1 >= 8192 || le - sp2 - 1 >= 16 || sp2 - sp1 - 1 < 1) { respond_error(c, 400, "bad request line"); return 0; }
      memcpy(method, p, (size_t)(sp1 - p)); method[sp1 - p] = 0; memcpy(target, sp1 + 1, (size_t)(sp2 - sp1 - 1)); target[sp2 - sp1 - 1] = 0;
      memcpy(ver, sp2 + 1, (size_t)(le - sp2 - 1)); ver[le - sp2 - 1] = 0; }
    for (char *m = method; *m; m++) if (!tok_char((unsigned char)*m)) { respond_error(c, 400, "bad method"); return 0; }
    if (strcmp(ver, "HTTP/1.1") && strcmp(ver, "HTTP/1.0")) { respond_error(c, 505 == 505 ? 400 : 400, "unsupported HTTP version"); return 0; }
    if (target[0] != '/' && strcmp(method, "OPTIONS")) { respond_error(c, 400, "bad target"); return 0; }
    for (char *t = target; *t; t++) if ((unsigned char)*t <= 32 || *t == 127) { respond_error(c, 400, "bad target"); return 0; }
    /* the headers */
    int sp = a_ntmp; AV hd = a_dict(); A_PUSH(hd); int nh = 0; int64_t clen = -1; int keep = !strcmp(ver, "HTTP/1.1"); int chunked = 0;
    for (char *q = le + 2; q < end - 2; ) {
        char *e = strstr(q, "\r\n"); if (!e || e > end - 2) break;
        if (*q == ' ' || *q == '\t') { a_ntmp = sp; respond_error(c, 400, "folded headers are not accepted"); return 0; }
        char *colon = memchr(q, ':', (size_t)(e - q)); if (!colon || colon == q) { a_ntmp = sp; respond_error(c, 400, "bad header"); return 0; }
        if (++nh > 100) { a_ntmp = sp; respond_error(c, 431, "too many headers"); return 0; }
        for (char *z = q; z < colon; z++) { if (!tok_char((unsigned char)*z)) { a_ntmp = sp; respond_error(c, 400, "bad header name"); return 0; } *z = (char)((*z >= 'A' && *z <= 'Z') ? *z + 32 : *z); }
        char *v = colon + 1; while (v < e && (*v == ' ' || *v == '\t')) v++; char *ve = e; while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        AV key = a_strn(q, colon - q); A_PUSH(key); AV val = a_strn(v, ve - v); A_PUSH(val);
        if (!strcmp(STR(key)->s, "content-length")) {
            if (clen >= 0) { a_ntmp = sp; respond_error(c, 400, "duplicate Content-Length"); return 0; }
            char *z; long long L = strtoll(STR(val)->s, &z, 10); if (*z || L < 0 || STR(val)->len == 0) { a_ntmp = sp; respond_error(c, 400, "bad Content-Length"); return 0; }
            clen = L;
        }
        if (!strcmp(STR(key)->s, "transfer-encoding")) {
            const char *te = STR(val)->s;
            if (strcmp(te, "chunked") && strcmp(te, "Chunked")) { a_ntmp = sp; respond_error(c, 501, "only the chunked transfer coding is accepted"); return 0; }
            if (chunked) { a_ntmp = sp; respond_error(c, 400, "duplicate Transfer-Encoding"); return 0; }
            chunked = 1;
        }
        if (!strcmp(STR(key)->s, "connection")) { if (strstr(STR(val)->s, "close") || strstr(STR(val)->s, "Close")) keep = 0; else if (strstr(STR(val)->s, "eep-alive")) keep = 1; }
        AV old; if (a_dict_get((ADict *)hd.o, key, &old)) { AV parts[3] = {old, a_str(", "), val}; val = a_concat_strs(3, parts); A_PUSH(val); }
        a_dict_set((ADict *)hd.o, key, val); a_ntmp = sp + 1;
        q = e + 2;
    }
    AV cbody = A_NONE; size_t used_raw = 0;
    if (chunked) {                    /* a chunked body: decoded here; with Content-Length too it is refused (smuggling) */
        if (clen >= 0) { a_ntmp = sp; respond_error(c, 400, "both Content-Length and Transfer-Encoding"); return 0; }
        size_t pos = hlen, total = 0; int done = 0;
        char *buf = NULL; size_t cap = 0;
        for (;;) {
            char *e = NULL;
            for (size_t i = pos; i + 1 < c->inl; i++) if (c->in[i] == '\r' && c->in[i + 1] == '\n') { e = c->in + i; break; }
            if (!e) break;                                            /* the size line is not all here */
            if (e - (c->in + pos) > 64) { free(buf); a_ntmp = sp; respond_error(c, 400, "bad chunk size"); return 0; }
            char *z; unsigned long long sz = strtoull(c->in + pos, &z, 16);
            if (z == c->in + pos || (*z != '\r' && *z != ';')) { free(buf); a_ntmp = sp; respond_error(c, 400, "bad chunk size"); return 0; }
            size_t at = (size_t)(e - c->in) + 2;
            if (sz == 0) {                                            /* trailers (ignored) up to an empty line */
                size_t q = at; int ok = 0;
                while (q + 1 < c->inl) {
                    char *le2 = NULL; for (size_t i = q; i + 1 < c->inl; i++) if (c->in[i] == '\r' && c->in[i + 1] == '\n') { le2 = c->in + i; break; }
                    if (!le2) break;
                    if (le2 == c->in + q) { q += 2; ok = 1; break; }
                    q = (size_t)(le2 - c->in) + 2;
                }
                if (ok) { used_raw = q - hlen; done = 1; }
                break;
            }
            if (sz > (unsigned long long)S->max_body || total + sz > (size_t)S->max_body) { free(buf); a_ntmp = sp; respond_error(c, 413, "body too large"); return 0; }
            if (at + sz + 2 > c->inl) break;                          /* the chunk is not all here */
            if (c->in[at + sz] != '\r' || c->in[at + sz + 1] != '\n') { free(buf); a_ntmp = sp; respond_error(c, 400, "bad chunk"); return 0; }
            if (total + sz > cap) { cap = (total + sz) * 2 + 64; buf = realloc(buf, cap); }
            memcpy(buf + total, c->in + at, sz); total += sz;
            pos = at + sz + 2;
        }
        if (!done) { free(buf); a_ntmp = sp; if (c->state == C_HEAD) { c->state = C_BODY; c->deadline = now_s() + S->t_body; } return 0; }
        cbody = a_strn(buf ? buf : "", (int64_t)total); free(buf); A_PUSH(cbody);
        clen = (int64_t)used_raw;
    }
    if (clen < 0) clen = 0;
    if (!chunked && clen > S->max_body) { a_ntmp = sp; respond_error(c, 413, "body too large"); return 0; }
    if (c->inl < hlen + (size_t)clen) { a_ntmp = sp; if (c->state == C_HEAD) { c->state = C_BODY; c->deadline = now_s() + S->t_body; } return 0; }
    /* the request, to the program: (method, path, query, target, headers, peer, version, body) (lib/web.apsi) */
    char *qm = strchr(target, '?'); AV path = a_strn(target, qm ? qm - target : (int64_t)strlen(target)); A_PUSH(path);
    /* the keys and the usual values made once (a request allocates only what is its own) */
    static AV rk[14]; static int rk_ready;
    if (!rk_ready) {
        const char *names[14] = {"method", "path", "query", "target", "headers", "peer", "version", "body",
                                 "GET", "POST", "HTTP/1.1", "HTTP/1.0", "", "127.0.0.1"};
        for (int i = 0; i < 14; i++) rk[i] = a_str(names[i]);
        a_root(rk, 14); rk_ready = 1;
    }
    AV rv[8];
    rv[0] = !strcmp(method, "GET") ? rk[8] : !strcmp(method, "POST") ? rk[9] : a_str(method); A_PUSH(rv[0]);
    rv[1] = path; rv[2] = qm && qm[1] ? a_str(qm + 1) : rk[12]; A_PUSH(rv[2]);
    rv[3] = qm ? a_str(target) : path; A_PUSH(rv[3]); rv[4] = hd;
    rv[5] = !strcmp(c->peer, "127.0.0.1") ? rk[13] : a_str(c->peer); A_PUSH(rv[5]);
    rv[6] = !strcmp(ver, "HTTP/1.1") ? rk[10] : !strcmp(ver, "HTTP/1.0") ? rk[11] : a_str(ver); A_PUSH(rv[6]);
    rv[7] = chunked ? cbody : (clen > 0 ? a_strn(c->in + hlen, clen) : rk[12]); A_PUSH(rv[7]);
    AV req = a_tuple(8, rv); A_PUSH(req);
    AV res = A_NONE; AHandler h; double t0 = now_s(); int failed = 0;
    if (S->shed > 0 && t0 - S->round_start > S->shed) {
        /* overloaded: this round of the event loop has run longer than shed_after, so the requests still waiting in
           it get a quick 503 with Retry-After instead of an answer that comes too late (and the server stays quick
           for the requests after) */
        a_ntmp = sp; S->shed_count++;
        const char *b = "{\"error\":\"the server is overloaded, try again\",\"status\":503}";
        respond_raw(c, 503, "application/json", b, strlen(b), 0, "Retry-After: 1\r\nX-Content-Type-Options: nosniff\r\n");
        return hlen + (size_t)clen;
    }
    if (!A_TRY(h)) { res = a_call(S->handler, 1, &req, NULL); a_handler = h.prev; }
    else { failed = 1; AV m = a_to_str(a_exc); fprintf(stderr, "[apsi web] %s %s: %s\n", method, target, STR(m)->s); }
    A_PUSH(res);
    if (failed || !a_is(res, O_TUPLE) || ((AList *)res.o)->len != 3) respond_error(c, 500, "internal error");
    else {
        AList *t = (AList *)res.o; int status = t->v[0].t == T_INT ? (int)t->v[0].i : 500;
        AV body = t->v[2]; if (!a_is(body, O_STR) && !a_is(body, O_BYTES)) body = a_to_str(body); A_PUSH(body);   /* (bytes as they are) */
        char line[160]; int k;
        {   /* "HTTP/1.1 200 OK\r\n" without printf (every response) */
            const char *rs = reason(status); size_t rl = strlen(rs);
            memcpy(line, "HTTP/1.1 ", 9); k = 9;
            if (status >= 100 && status <= 999) { line[k++] = (char)('0' + status / 100); line[k++] = (char)('0' + status / 10 % 10); line[k++] = (char)('0' + status % 10); }
            else k += snprintf(line + k, 16, "%d", status);
            line[k++] = ' '; if (rl > 120) rl = 120; memcpy(line + k, rs, rl); k += (int)rl; line[k++] = '\r'; line[k++] = '\n';
        }
        out_add(c, line, (size_t)k);
        AV hs = t->v[1];
        if (a_is(hs, O_DICT)) {       /* the response's own headers as a dict, then the server's defaults it lacks */
            ADict *d = (ADict *)hs.o;
            for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) {
                AV hk = a_to_str(d->e[i].k); A_PUSH(hk); AV hv = a_to_str(d->e[i].v); A_PUSH(hv);
                if (strpbrk(STR(hk)->s, "\r\n:") || strpbrk(STR(hv)->s, "\r\n") || !strcmp(STR(hk)->s, "X-Apsi-WS-Id")) continue;
                out_add(c, STR(hk)->s, (size_t)STR(hk)->len); out_add(c, ": ", 2); out_add(c, STR(hv)->s, (size_t)STR(hv)->len); out_add(c, "\r\n", 2);
            }
            if (a_is(S->defaults, O_LIST)) for (int64_t i = 0; i < ((AList *)S->defaults.o)->len; i++) {
                AV pr = ((AList *)S->defaults.o)->v[i]; AV dv;
                if (!a_is(pr, O_LIST) || ((AList *)pr.o)->len != 2) continue;
                AV hk = ((AList *)pr.o)->v[0], hv = ((AList *)pr.o)->v[1];
                if (!a_is(hk, O_STR) || !a_is(hv, O_STR) || a_dict_get((ADict *)hs.o, hk, &dv)) continue;
                out_add(c, STR(hk)->s, (size_t)STR(hk)->len); out_add(c, ": ", 2); out_add(c, STR(hv)->s, (size_t)STR(hv)->len); out_add(c, "\r\n", 2);
            }
        }
        if (a_is(hs, O_LIST) || a_is(hs, O_TUPLE)) for (int64_t i = 0; i < ((AList *)hs.o)->len; i++) {
            AV pr = ((AList *)hs.o)->v[i]; if (!(a_is(pr, O_LIST) || a_is(pr, O_TUPLE)) || ((AList *)pr.o)->len != 2) continue;
            AV hk = a_to_str(((AList *)pr.o)->v[0]); A_PUSH(hk); AV hv = a_to_str(((AList *)pr.o)->v[1]); A_PUSH(hv);
            if (strpbrk(STR(hk)->s, "\r\n:") || strpbrk(STR(hv)->s, "\r\n")) continue;      /* no header injection */
            if (!strcmp(STR(hk)->s, "X-Apsi-WS-Id")) continue;
            out_add(c, STR(hk)->s, (size_t)STR(hk)->len); out_add(c, ": ", 2); out_add(c, STR(hv)->s, (size_t)STR(hv)->len); out_add(c, "\r\n", 2);
        }
        int head_only = !strcmp(method, "HEAD");
        if (status == 101) {          /* a WebSocket: the program accepted the upgrade and named the socket */
            out_add(c, "\r\n", 2); c->ws = 1; c->state = C_WRITE; c->close_after = 0;
            AV idv = A_NONE; if (a_is(hs, O_LIST) || a_is(hs, O_TUPLE)) for (int64_t i = 0; i < ((AList *)hs.o)->len; i++) {
                AV pr = ((AList *)hs.o)->v[i]; if ((a_is(pr, O_LIST) || a_is(pr, O_TUPLE)) && ((AList *)pr.o)->len == 2 && a_is(((AList *)pr.o)->v[0], O_STR) && !strcmp(STR(((AList *)pr.o)->v[0])->s, "X-Apsi-WS-Id")) idv = ((AList *)pr.o)->v[1]; }
            c->wsid = idv.t == T_INT ? idv.i : atoll(a_is(idv, O_STR) ? STR(idv)->s : "0");
        } else {
        {   /* Content-Length and Connection without printf */
            char dg[24]; int nd = 0; unsigned long long L = (unsigned long long)STR(body)->len;
            do { dg[nd++] = (char)('0' + L % 10); L /= 10; } while (L);
            memcpy(line, "Content-Length: ", 16); k = 16;
            while (nd) line[k++] = dg[--nd];
            const char *cv = keep ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n";
            size_t cl = strlen(cv); memcpy(line + k, cv, cl); k += (int)cl;
        }
        out_add(c, line, (size_t)k); if (!head_only) out_add(c, STR(body)->s, (size_t)STR(body)->len);
        c->state = C_WRITE; c->close_after |= !keep;
        }
        if (S->log) fprintf(stderr, "[apsi web] %s %s %d %.1f ms\n", method, target, status, (now_s() - t0) * 1e3);
    }
    a_ntmp = sp; S->served++;
    return hlen + (size_t)clen;
}
static void set_nonblock(sock_t fd) {
#ifdef _WIN32
    u_long one = 1; ioctlsocket(fd, FIONBIO, &one);
#else
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
#endif
}
/* a response's headers as [name, value] pairs: a dict comes with the server's defaults it lacks (for HTTP/2) */
static AV hs_pairs(Srv *S, AV hs) {
    if (!a_is(hs, O_DICT)) return hs;
    AV out = a_list(0, NULL); A_PUSH(out); ADict *d = (ADict *)hs.o;
    for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { AV kv[2] = {d->e[i].k, d->e[i].v}; a_list_append((AList *)out.o, a_list(2, kv)); }
    if (a_is(S->defaults, O_LIST)) for (int64_t i = 0; i < ((AList *)S->defaults.o)->len; i++) {
        AV pr = ((AList *)S->defaults.o)->v[i]; AV dv;
        if (a_is(pr, O_LIST) && ((AList *)pr.o)->len == 2 && !a_dict_get(d, ((AList *)pr.o)->v[0], &dv)) a_list_append((AList *)out.o, pr);
    }
    return out;
}
#include "apsi_h2.c"
/* connections per client address: an open-addressing table of (address hash, count) */
static uint64_t *pc_key; static int64_t *pc_n; static size_t pc_cap;
static int peer_local(const char *ip) { return !strncmp(ip, "127.", 4) || !strcmp(ip, "::1") || !strncmp(ip, "::ffff:127.", 11); }
static int64_t peer_count(const char *ip, int delta) {
    uint64_t h = 1469598103934665603ULL; for (const char *q = ip; *q; q++) h = (h ^ (unsigned char)*q) * 1099511628211ULL;
    if (!h) h = 1;
    if (!pc_cap) { pc_cap = 1 << 14; pc_key = (uint64_t *)calloc(pc_cap, 8); pc_n = (int64_t *)calloc(pc_cap, 8); if (!pc_key || !pc_n) { pc_cap = 0; return 0; } }
    size_t i = (size_t)h & (pc_cap - 1), first_free = (size_t)-1;
    for (size_t k = 0; k < pc_cap; k++, i = (i + 1) & (pc_cap - 1)) {
        if (pc_key[i] == h) { pc_n[i] += delta; if (pc_n[i] <= 0) { pc_n[i] = 0; } return pc_n[i]; }
        if (!pc_key[i]) { if (first_free == (size_t)-1) first_free = i; break; }
        if (!pc_n[i] && first_free == (size_t)-1) first_free = i;
    }
    if (delta <= 0 || first_free == (size_t)-1) return 0;
    pc_key[first_free] = h; pc_n[first_free] = delta; return delta;
}
static const char *nkids_note(int nproc) { return nproc > 1 ? " (in this process; the others stopped with it)" : ""; }
/* __http_serve(host, port, handler, options): runs until Ctrl+C (or SIGTERM); returns the number of requests served */
BI(lb_http_serve) {
    (void)self; (void)kw; const char *host = lib_str(a[0], "serve")->s; int64_t port = a[1].i; AV opt = n > 3 ? a[3] : A_NONE;
    a_listen_check(host, port, "app.run() (listening)");                    /* as apsi run */
    Srv S = {a[2], 1 << 20, 10, 30, 15, 1, 0, A_NONE, 20.0, 16 << 20, 0.5, 0, 0, 1000}; int64_t maxc = 10000; const char *tls_cert = NULL, *tls_key = NULL; int tls_on = 0;
    int nproc = 1, is_child = 0;
    if (a_is(opt, O_DICT)) {
        AV v; ADict *o = (ADict *)opt.o;
        if (a_dict_get(o, a_str("max_body"), &v)) S.max_body = v.i;
        if (a_dict_get(o, a_str("header_timeout"), &v)) S.t_head = a_c_f64(v);
        if (a_dict_get(o, a_str("body_timeout"), &v)) S.t_body = a_c_f64(v);
        if (a_dict_get(o, a_str("keepalive_timeout"), &v)) S.t_idle = a_c_f64(v);
        if (a_dict_get(o, a_str("max_connections"), &v)) maxc = v.i;
        if (a_dict_get(o, a_str("shed_after"), &v) && (v.t == T_FLOAT || v.t == T_INT)) S.shed = v.t == T_FLOAT ? v.f : (double)v.i;
        if (a_dict_get(o, a_str("max_per_client"), &v) && v.t == T_INT) S.per_ip = v.i;
        if (a_dict_get(o, a_str("default_headers"), &v) && a_is(v, O_LIST)) S.defaults = v;
        if (a_dict_get(o, a_str("log"), &v)) S.log = a_truthy(v);
        if (a_dict_get(o, a_str("ws"), &v)) S.ws_handler = v;
        if (a_dict_get(o, a_str("ping"), &v)) S.ping = a_c_f64(v);
        if (a_dict_get(o, a_str("max_message"), &v)) S.max_message = v.i;
        if (a_dict_get(o, a_str("tls_cert"), &v) && a_is(v, O_STR)) { AV k2; tls_cert = STR(v)->s; if (a_dict_get(o, a_str("tls_key"), &k2) && a_is(k2, O_STR)) tls_key = STR(k2)->s; }
        if (a_dict_get(o, a_str("processes"), &v) && v.t == T_INT && v.i > 1) nproc = (int)(v.i > 256 ? 256 : v.i);
    }
    int sp = a_ntmp; A_PUSH(S.handler); A_PUSH(S.ws_handler); A_PUSH(opt);
    if (tls_cert) { char err[300]; if (!srv_tls_setup(tls_cert, tls_key ? tls_key : tls_cert, err, sizeof err)) a_error("OSError", "serve: %s", err); tls_on = 1; }
#ifdef _WIN32
    WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd);
#else
    signal(SIGPIPE, SIG_IGN);
    {   /* every connection is a file: the usual soft limit (1024) would refuse clients long before max_connections */
        struct rlimit rl;
        if (!getrlimit(RLIMIT_NOFILE, &rl) && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < (rlim_t)maxc + 64) {
            rlim_t want = (rlim_t)maxc + 64;
            if (rl.rlim_max != RLIM_INFINITY && want > rl.rlim_max) want = rl.rlim_max;
            rl.rlim_cur = want; setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
#endif
    struct addrinfo hints, *ai = NULL; memset(&hints, 0, sizeof hints); hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
    char ps[16]; snprintf(ps, sizeof ps, "%lld", (long long)port);
    if (getaddrinfo(*host ? host : NULL, ps, &hints, &ai) || !ai) a_error("OSError", "serve: cannot use the address %s:%lld", host, (long long)port);
    sock_t L = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (L == SOCK_BAD) { freeaddrinfo(ai); a_error("OSError", "serve: no socket"); }
    int one = 1; setsockopt(L, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof one);
    if (bind(L, ai->ai_addr, (int)ai->ai_addrlen) || listen(L, 511)) { int e = sock_err(); freeaddrinfo(ai); sock_close(L);
        a_error("OSError", "serve: cannot listen on %s:%lld (error %d)%s", host, (long long)port, e, e == 98 || e == 10048 ? ": the port is in use; pick another port= or stop the other program" : ""); }
    freeaddrinfo(ai); set_nonblock(L);
    http_stop = 0; void (*old_int)(int) = signal(SIGINT, http_on_signal);
#ifdef SIGTERM
    void (*old_term)(int) = signal(SIGTERM, http_on_signal);
#endif
    fprintf(stderr, "[apsi web] listening on %s://%s:%lld  (%d process%s, Ctrl+C stops)\n", tls_on ? "https" : "http", *host ? host : "0.0.0.0", (long long)port,
            nproc, nproc > 1 ? "es" : "");
#ifndef _WIN32
    /* processes=N: N copies of the program from this point on share the listening socket (each its own event loop,
       its own memory), as apsi run's processes= does; the first one stops the others when it stops */
    pid_t kids[256]; int nkids = 0;
    if (nproc > 1) {
        fflush(stdout); fflush(stderr);
        for (int k = 1; k < nproc; k++) {
            pid_t pid = fork();
            if (pid == 0) {
                is_child = 1;
#ifdef __linux__
                prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
                break;
            }
            if (pid > 0) kids[nkids++] = pid;
        }
    }
#endif
    int cap = 64; srv_cs = (Conn *)calloc((size_t)cap, sizeof(Conn)); srv_nc = 0;
    struct pollfd *pf = (struct pollfd *)calloc((size_t)cap + 1, sizeof(struct pollfd));
    while (!http_stop || srv_nc) {
        int np = 0;
        if (!http_stop && srv_nc < maxc) { pf[np].fd = L; pf[np].events = POLLIN; pf[np].revents = 0; np++; }
        int base = np;
        for (int i = 0; i < srv_nc; i++) { srv_cs[i].pfi = np; pf[np].fd = srv_cs[i].fd; pf[np].events = srv_cs[i].hs ? (short)(srv_cs[i].hs == 3 ? POLLOUT : POLLIN) : srv_cs[i].state == C_WRITE ? POLLOUT : (srv_cs[i].state == C_WS || srv_cs[i].state == C_H2) ? (short)(POLLIN | (srv_cs[i].outl > srv_cs[i].outpos ? POLLOUT : 0)) : POLLIN; pf[np].revents = 0; np++; }
        int ready = 0;                             /* (TLS data already read and decrypted: no wait) */
        for (int i = 0; i < srv_nc; i++) if (srv_cs[i].tls && !srv_cs[i].hs && srv_tls_pending(srv_cs[i].tls)) ready = 1;
        int r = sock_poll(pf, (unsigned)np, ready ? 0 : 250);
        double t = now_s(); S.round_start = t;
        if (http_stop) for (int i = 0; i < srv_nc; i++) if (srv_cs[i].state != C_WRITE) srv_cs[i].deadline = 0;     /* shutting down: finish answers only */
        if (r > 0 && base && (pf[0].revents & POLLIN)) for (int acc = 0; acc < 64 && srv_nc < maxc; acc++) {
            struct sockaddr_storage sa; socklen_t sl = sizeof sa; sock_t fd = accept(L, (struct sockaddr *)&sa, &sl);
            if (fd == SOCK_BAD) break;
            set_nonblock(fd); setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
            if (srv_nc == cap) { cap *= 2; srv_cs = (Conn *)realloc(srv_cs, sizeof(Conn) * (size_t)cap); pf = (struct pollfd *)realloc(pf, sizeof(struct pollfd) * ((size_t)cap + 1)); }
            Conn *c = &srv_cs[srv_nc++]; memset(c, 0, sizeof *c); c->fd = fd; c->deadline = t + S.t_head; c->state = C_IDLE; c->pfi = -1;
            if (tls_on) { c->tls = srv_tls_new(fd); if (!c->tls) { sock_close(fd); srv_nc--; continue; } c->hs = 1; }
            if (sa.ss_family == AF_INET) inet_ntop(AF_INET, &((struct sockaddr_in *)&sa)->sin_addr, c->peer, sizeof c->peer);
            else inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&sa)->sin6_addr, c->peer, sizeof c->peer);
            if (S.per_ip > 0 && !peer_local(c->peer) && peer_count(c->peer, 1) > S.per_ip) {
                /* one address holding more than max_per_client connections (a flood from one machine): refused,
                   so it cannot take the connections every other client needs */
                peer_count(c->peer, -1);
                static const char busy[] = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nRetry-After: 5\r\nConnection: close\r\n\r\n";
                (void)send(fd, busy, sizeof busy - 1, 0);
                if (c->tls) srv_tls_free(c->tls);
                sock_close(fd); srv_nc--; continue;
            }
        }
        for (int i = 0; i < srv_nc; i++) {
            Conn *c = &srv_cs[i]; short ev = c->pfi >= base && c->pfi < np && pf[c->pfi].fd == c->fd ? pf[c->pfi].revents : 0;
            if (c->tls && !c->hs && srv_tls_pending(c->tls)) ev |= POLLIN;
            int drop = 0;
            if (ev & (POLLERR | POLLNVAL)) drop = 1;
            else if (c->hs) {                          /* the TLS handshake, step by step */
                if (ev & (POLLIN | POLLOUT | POLLHUP)) { int h = srv_tls_hs(c->tls); if (h < 0) drop = 1; else if (h == 1) c->hs = 0; else c->hs = h == 2 ? 3 : 1; }
                if (!drop && t > c->deadline) drop = 1;
                goto next;
            }
            else if (c->state == C_WS) {
                if ((ev & POLLOUT) && c->outl > c->outpos) {
                    long put = conn_send(c, c->out + c->outpos, c->outl - c->outpos);
                    if (put < 0) { if (put == -2) drop = 1; goto next; }
                    c->outpos += (size_t)put;
                    if (c->outpos == c->outl) { out_done(c); if (c->close_after) { drop = 1; goto next; } }
                }
                if (ev & (POLLIN | POLLHUP)) {
                    int f = conn_fill(c);
                    if (f < 0) { drop = 1; goto next; }
                    if (!f) goto next;
                    ws_frames(&S, c);
                    c = &srv_cs[i];                     /* a handler may have accepted nothing, but stay safe */
                }
                if (http_stop && !c->close_after) { ws_frame(c, 8, "\x03\xe9", 2); c->close_after = 1; }
                if (S.ping > 0 && t - c->ws_seen > S.ping && !c->ws_pinged) { ws_frame(c, 9, "apsi", 4); c->ws_pinged = 1; }
                if (S.ping > 0 && t - c->ws_seen > 2 * S.ping) drop = 1;
                if (c->close_after && c->outl == c->outpos) drop = 1;
                goto next;
            }
            else if (c->state == C_H2) {                /* HTTP/2: frames both ways on one connection */
                if ((ev & POLLOUT) && c->outl > c->outpos) {
                    long put = conn_send(c, c->out + c->outpos, c->outl - c->outpos);
                    if (put < 0) { if (put == -2) drop = 1; goto next; }
                    c->outpos += (size_t)put;
                    if (c->outpos == c->outl) out_done(c);
                }
                if (ev & (POLLIN | POLLHUP)) {
                    int f = conn_fill(c);
                    if (f < 0) { drop = 1; goto next; }
                    if (f) { c->deadline = t + S.t_idle; h2_frames(&S, c); c = &srv_cs[i]; }
                }
                if (http_stop && !c->close_after) h2_goaway(c, (H2 *)c->h2, 0);
                if (c->close_after && c->outl == c->outpos) drop = 1;
                if (!drop && t > c->deadline && !((H2 *)c->h2)->nst) drop = 1;
                goto next;
            }
            else if (c->state != C_WRITE && (ev & (POLLIN | POLLHUP))) {
                int f = conn_fill(c);
                if (f < 0) { drop = 1; goto next; }
                if (!f) goto next;
                if (c->state == C_IDLE || c->state == C_HEAD) {     /* HTTP/2 with prior knowledge (or after ALPN h2) */
                    int h2s = c->inl ? h2_start(c) : 0;
                    if (h2s < 0) goto next;
                    if (h2s > 0) { c->state = C_H2; c->deadline = t + S.t_idle; h2_frames(&S, c); c = &srv_cs[i]; goto next; }
                }
                if (c->state == C_IDLE) { c->state = C_HEAD; c->deadline = t + S.t_head; }
                if (c->inl > 16384 + (size_t)S.max_body + 64) { respond_error(c, 413, "request too large"); goto next; }
                size_t used = http_request(&S, c); c = &srv_cs[i];
                if (used) { memmove(c->in, c->in + used, c->inl - used); c->inl -= used; }
                if (c->state == C_WRITE) ev |= POLLOUT;   /* the answer goes out now, not one poll later */
            }
            if (c->state == C_WRITE && (ev & POLLOUT)) {
                long put = conn_send(c, c->out + c->outpos, c->outl - c->outpos);
                if (put < 0) { if (put == -2) drop = 1; goto next; }
                c->outpos += (size_t)put;
                if (c->outpos == c->outl) {
                    out_done(c);
                    if (c->ws) {                       /* the upgrade is answered: the socket is open */
                        c->state = C_WS; c->ws_open = 1; c->ws_seen = t; c->deadline = 1e300;
                        ws_event(&S, "open", c, A_NONE); c = &srv_cs[i];
                        if (c->inl) ws_frames(&S, c);
                        goto next;
                    }
                    if (c->close_after || http_stop) { drop = 1; goto next; }
                    c->state = C_IDLE; c->deadline = t + S.t_idle;
                    if (!c->inl && c->in) conn_park(c);   /* idle: memory stays flat */
                    if (c->inl) { c->state = C_HEAD; size_t used = http_request(&S, c); if (used) { memmove(c->in, c->in + used, c->inl - used); c->inl -= used; } }   /* a pipelined request */
                }
            }
            if (!drop && c->state != C_WRITE && t > c->deadline) {
                if (c->state == C_HEAD || c->state == C_BODY) respond_error(c, 408, "request timeout"); else drop = 1;
            }
        next:
            if (drop) {
                if (c->ws && c->ws_open) { c->ws_open = 0; ws_event(&S, "close", c, a_int(1006)); c = &srv_cs[i]; }
                if (c->h2) h2_free(c);
                if (S.per_ip > 0 && !peer_local(c->peer)) peer_count(c->peer, -1);
                if (c->tls) srv_tls_free(c->tls); linger_close(c->fd, t); conn_park(c); free(c->frag); srv_cs[i] = srv_cs[--srv_nc]; i--; }
        }
        linger_tick(t);
        a_gc_safe();
    }
    linger_all();
    sock_close(L); free(srv_cs); srv_cs = NULL; srv_nc = 0; free(pf);
#ifndef _WIN32
    if (is_child) { fflush(stdout); fflush(stderr); _exit(0); }        /* a copy ends here: the program goes on once */
    for (int k = 0; k < nkids; k++) kill(kids[k], SIGTERM);
    for (int k = 0; k < nkids; k++) waitpid(kids[k], NULL, 0);
#endif
    signal(SIGINT, old_int);
#ifdef SIGTERM
    signal(SIGTERM, old_term);
#endif
    fprintf(stderr, "[apsi web] stopped after %lld requests%s", (long long)S.served, nkids_note(nproc));
    if (S.shed_count) fprintf(stderr, " (%lld answered 503 while overloaded)", (long long)S.shed_count);
    fputc('\n', stderr);
    a_ntmp = sp;
    return a_int(S.served);
}

/* ------------------------------------------------------------------ @gpu functions on the card */
int a_gpu_user_kernel(const char *nptx, void **fn, void **mod); void *a_gpu_user_global(void *mod, const char *name, size_t *bytes);
void a_gpu_user_launch(void *fn, unsigned grid, unsigned block, void *dargs); void a_gpu_free(void *p);
void a_gpu_download(void *dst, const void *src, size_t n); void a_gpu_sync(void);
static int gk_match(const char *kinds, int np, AV *a) {
    const char *c = kinds;
    for (int i = 0; i < np; i++) {
        char k = *c++;
        if (k == 'i') { if (a[i].t != T_INT) return 0; }
        else if (k == 'f') { if (a[i].t != T_FLOAT && a[i].t != T_INT) return 0; }
        else if (k == 'F') { if (a[i].t != T_FLOAT) return 0; }
        else if (k == 'b') { if (a[i].t != T_BOOL) return 0; }
        else {
            int nd = *c++ - '0';
            if (!is_t(a[i])) return 0;
            ATensor *t = TT(a[i]);
            if (t->nd != nd) return 0;
            int dt = t->dev ? DT_F32 : t->dt;
            if ((k == 'S' && dt != DT_F32) || (k == 'D' && dt != DT_F64)) return 0;
        }
    }
    return 1;
}
static const char *gk_errors[] = {"", "index %lld is out of range for an axis of length %lld",
    "integer overflow: the result does not fit in 64 bits", "division by zero", "assertion failed",
    "negative exponent %lld for an Int power", "shapes do not match: an axis of length %lld cannot broadcast to %lld",
    "out of memory allocating %lld bytes", "negative tensor size %lld", "the function ended without a return",
    "min/max/argmin/argmax of an empty tensor", "cannot convert NaN or infinity (or a too large number) to Int", "a condition failed"};
/* APSI_GPU_TRACE=1: every step of a @gpu call on stderr, at once (where a stalled call stopped) */
static int gk_trace = -1;
#define GKT(...) do { if (gk_trace < 0) { const char *e_ = getenv("APSI_GPU_TRACE"); gk_trace = e_ && *e_ && strcmp(e_, "0"); } \
                      if (gk_trace) { fprintf(stderr, "[gpu] " __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } } while (0)
int a_gpu_kernel_run(const AGk *g, AV *a, AV ranger, AV *out) {
    if (!a_gpu_available()) return 0;
    GKT("%s: start", g->name);
    const AGkVar *v = NULL;
    for (int i = 0; i < g->nvar && !v; i++) if (gk_match(g->vars[i].kinds, g->nparams, a)) v = &g->vars[i];
    if (!v) return 0;
    void *fn = NULL, *mod = NULL;
    if (!a_gpu_user_kernel(v->nptx, &fn, &mod)) return 0;
    int sp = a_ntmp;
    AV r = a_call(ranger, g->nparams, a, NULL); A_PUSH(r);
    AV st = a_getitem(r, a_int(0)), en = a_getitem(r, a_int(1)), sv = a_getitem(r, a_int(2));
    if (st.t != T_INT || en.t != T_INT || sv.t != T_INT) { a_ntmp = sp; return 0; }
    if (sv.i == 0) a_error("ValueError", "range() step must not be zero");
    int64_t span = en.i - st.i, step = sv.i;
    int64_t trips = (span + (step > 0 ? step - 1 : step + 1)) / step; if (trips < 0) trips = 0;
    GKT("%s: range %lld .. %lld step %lld: %lld threads", g->name, (long long)st.i, (long long)en.i, (long long)step, (long long)trips);
    AV init = g->ret_red >= 0 ? a_getitem(r, a_int(3)) : A_NONE; A_PUSH(init);
    int64_t nslots = 0;
    for (int i = 0; i < g->nparams; i++) nslots += is_t(a[i]) ? 2 + 2 * TT(a[i])->nd : 1;
    int64_t *slots = (int64_t *)calloc((size_t)(nslots ? nslots : 1), 8);
    void **tmp = (void **)calloc((size_t)g->nparams + 1, sizeof(void *));
    int64_t q = 0;
    for (int i = 0; i < g->nparams; i++) {
        if (!is_t(a[i])) {
            if (a[i].t == T_INT) slots[q++] = a[i].i;
            else if (a[i].t == T_BOOL) slots[q++] = a[i].i ? 1 : 0;
            else { double d = a[i].f; memcpy(&slots[q++], &d, 8); }
            continue;
        }
        ATensor *t = TT(a[i]);
        void *p = t->p;
        size_t bytes = (size_t)t->n * (size_t)(t->dev ? 4 : dt_size[t->dt]);
        if (!t->dev) { p = a_gpu_alloc(bytes); tmp[i] = p; a_gpu_upload(p, t->p, bytes); }
        slots[q++] = (int64_t)(size_t)p; slots[q++] = 0;
        for (int d = 0; d < t->nd; d++) slots[q++] = t->sh[d];
        int64_t s = 1, strides[MAXD];
        for (int d = t->nd - 1; d >= 0; d--) { strides[d] = s; s *= t->sh[d]; }
        for (int d = 0; d < t->nd; d++) slots[q++] = strides[d];
    }
    /* a float parameter given a whole number: the kernel reads a double */
    { const char *c = v->kinds; int64_t qq = 0;
      for (int i = 0; i < g->nparams; i++) { char k = *c++; if (k == 'S' || k == 'D') { c++; qq += 2 + 2 * TT(a[i])->nd; continue; }
          if (k == 'f' && a[i].t == T_INT) { double d = (double)a[i].i; memcpy(&slots[qq], &d, 8); } qq++; } }
    void *dargs = a_gpu_alloc((size_t)(nslots ? nslots : 1) * 8);
    a_gpu_upload(dargs, slots, (size_t)(nslots ? nslots : 1) * 8);
    size_t gb = 0; int64_t zero[16] = {0}, kr[2] = {0, trips};
    void *gr = a_gpu_user_global(mod, "apsi_krange", &gb); if (gr) a_gpu_upload(gr, kr, 16);
    void *ge = a_gpu_user_global(mod, "apsi_err", &gb); if (ge) a_gpu_upload(ge, zero, gb < 64 ? gb : 64);
    void *gred = a_gpu_user_global(mod, "apsi_red", &gb); if (gred) a_gpu_upload(gred, zero, gb < 128 ? gb : 128);
    GKT("%s: arguments on the card, launching %lld blocks of 256", g->name, (long long)((trips + 255) / 256));
    if (trips > 0) a_gpu_user_launch(fn, (unsigned)((trips + 255) / 256), 256, dargs);
    GKT("%s: launched, waiting for the card", g->name);
    a_gpu_sync();
    GKT("%s: the card finished", g->name);
    int64_t err[8] = {0}, red[16] = {0};
    if (ge) a_gpu_download(err, ge, 64);
    if (gred && g->nred) a_gpu_download(red, gred, 128);
    for (int i = 0; i < g->nparams; i++) if (tmp[i]) {
        ATensor *t = TT(a[i]);
        if (g->written[i] == '1' && !err[0]) a_gpu_download(t->p, tmp[i], (size_t)t->n * (size_t)dt_size[t->dt]);
        a_gpu_free(tmp[i]);
    }
    a_gpu_free(dargs); free(slots); free(tmp);
    GKT("%s: results back (error code %lld)", g->name, (long long)err[0]);
    if (err[0]) {
        int64_t c = err[0] > 0 && err[0] <= 12 ? err[0] : 0;
        if (c) a_error("RuntimeError", gk_errors[c], (long long)err[3], (long long)err[4]);
        a_error("RuntimeError", "@gpu %s(): error %lld on the card", g->name, (long long)err[0]);
    }
    *out = A_NONE;
    if (g->ret_red >= 0) {
        int j = g->ret_red;
        if (g->red_types[j] == 'i') *out = a_int((init.t == T_INT ? init.i : (int64_t)init.f) + red[j]);
        else { double d; memcpy(&d, &red[j], 8); *out = a_float((init.t == T_INT ? (double)init.i : init.f) + d); }
    }
    a_ntmp = sp;
    return 1;
}

extern int64_t apsi_err[8];
int a_native_loop(int nvar, const ANLoopVar *vars, int n, AV *a, AV *red) {
    const ANLoopVar *v = NULL;
    for (int i = 0; i < nvar && !v; i++) if (gk_match(vars[i].kinds, n, a)) v = &vars[i];
    if (!v) return 0;
    int64_t nslots = 0;
    for (int i = 0; i < n; i++) { if (is_t(a[i]) && TT(a[i])->dev) return 0; nslots += is_t(a[i]) ? 2 + 2 * TT(a[i])->nd : 1; }
    int64_t stack[64], *slots = nslots <= 64 ? stack : (int64_t *)malloc(sizeof(int64_t) * (size_t)nslots), q = 0;
    const char *c = v->kinds;
    for (int i = 0; i < n; i++) {
        char k = *c++;
        if (k == 'S' || k == 'D') {
            c++; ATensor *t = TT(a[i]);
            slots[q++] = (int64_t)(size_t)t->p; slots[q++] = 0;
            for (int d = 0; d < t->nd; d++) slots[q++] = t->sh[d];
            int64_t st = 1, strides[MAXD];
            for (int d = t->nd - 1; d >= 0; d--) { strides[d] = st; st *= t->sh[d]; }
            for (int d = 0; d < t->nd; d++) slots[q++] = strides[d];
        } else if (k == 'i') slots[q++] = a[i].i;
        else { double d = a[i].t == T_INT ? (double)a[i].i : a[i].f; memcpy(&slots[q++], &d, 8); }
    }
    apsi_err[0] = 0;
    int64_t r = v->fn(slots);
    if (slots != stack) free(slots);
    if (apsi_err[0]) { apsi_err[0] = 0; return 0; }      /* an error: the ordinary loop runs and reports it */
    double d; memcpy(&d, &r, 8); *red = a_float(d);
    return 1;
}

/* the parts of a @gpu function with several parallel fors: all on the card, in order, or none (checked first) */
int a_gpu_kernels_run(const AGk *const *gs, int n, AV *a, AV rangers, AV *out) {
    if (!a_gpu_available()) return 0;
    for (int p = 0; p < n; p++) {
        const AGkVar *v = NULL; void *fn, *mod;
        for (int i = 0; i < gs[p]->nvar && !v; i++) if (gk_match(gs[p]->vars[i].kinds, gs[p]->nparams, a)) v = &gs[p]->vars[i];
        GKT("%s: part %d of %d: %s", gs[p]->name, p + 1, n, v ? "loading the kernel" : "no variant for these arguments");
        if (!v || !a_gpu_user_kernel(v->nptx, &fn, &mod)) return 0;
        GKT("%s: part %d of %d: kernel loaded", gs[p]->name, p + 1, n);
    }
    for (int p = 0; p < n; p++)
        if (!a_gpu_kernel_run(gs[p], a, a_getitem(rangers, a_int(p + 1)), out))
            a_error("RuntimeError", "@gpu %s(): part %d of %d could not run on the card after the earlier parts did", gs[p]->name, p + 1, n);
    return 1;
}

/* ------------------------------------------------------------------ small global built-ins */
static int64_t ival(AV v, const char *what) { if (v.t == T_INT || v.t == T_BOOL) return v.i; a_error("TypeError", "%s takes whole numbers", what); }
/* band / bor / bxor / bnot: Ints of any size (past 64 bits through the big-number code, as apsi run) */
static int bigish(AV v) { return a_is(v, O_BIG); }
#define BITOP(nm, op, cop) BI(nm) { (void)self; (void)kw; (void)n; \
    if (bigish(a[0]) || bigish(a[1]) || !(a[0].t == T_INT || a[0].t == T_BOOL) || !(a[1].t == T_INT || a[1].t == T_BOOL)) \
        return a_binop(op, a[0], a[1]);   /* sets, dicts (or), bool tensors: as the operator */ \
    return a_int(ival(a[0], #nm + 3) cop ival(a[1], #nm + 3)); }
BITOP(lg_band, OP_AND, &)
BITOP(lg_bor, OP_OR, |)
BITOP(lg_bxor, OP_XOR, ^)
/* quot / rem: C's division (toward zero) and remainder (the sign of the dividend) */
static AV quot_rem(AV x, AV y, int want_rem) {
    if ((x.t == T_INT || x.t == T_BOOL) && (y.t == T_INT || y.t == T_BOOL)) {
        if (y.i == 0) a_error("ZeroDivisionError", want_rem ? "rem by zero" : "quot by zero");
        if (y.i == -1) return want_rem ? a_int(0) : a_binop(OP_SUB, a_int(0), x);
        return a_int(want_rem ? x.i % y.i : x.i / y.i);
    }
    if (bigish(x) || bigish(y)) {                       /* big numbers: floor division, then toward zero */
        AV q = a_binop(OP_FLOORDIV, x, y), r = a_binop(OP_MOD, x, y);
        if (a_test(r) && (a_lt(x, a_int(0)) != a_lt(y, a_int(0)))) {
            q = a_binop(OP_ADD, q, a_int(1));
            r = a_binop(OP_SUB, r, y);
        }
        return want_rem ? r : q;
    }
    double fx = x.t == T_FLOAT ? x.f : x.t == T_INT || x.t == T_BOOL ? (double)x.i : 0, fy;
    fy = y.t == T_FLOAT ? y.f : y.t == T_INT || y.t == T_BOOL ? (double)y.i : 0;
    if (!((x.t == T_FLOAT || x.t == T_INT || x.t == T_BOOL) && (y.t == T_FLOAT || y.t == T_INT || y.t == T_BOOL)))
        a_error("TypeError", "quot / rem take numbers");
    if (fy == 0) a_error("ZeroDivisionError", want_rem ? "rem by zero" : "quot by zero");
    return a_float(want_rem ? fmod(fx, fy) : trunc(fx / fy));
}
BI(lg_quot) { (void)self; (void)kw; (void)n; return quot_rem(a[0], a[1], 0); }
BI(lg_rem) { (void)self; (void)kw; (void)n; return quot_rem(a[0], a[1], 1); }
BI(lg_bnot) { (void)self; (void)kw; (void)n; if (bigish(a[0])) return a_binop(OP_SUB, a_big_neg(a[0]), a_int(1)); return a_int(~ival(a[0], "bnot")); }
BI(lg_shl) { (void)self; (void)kw; (void)n; int64_t k = ival(a[1], "shl"); if (k < 0 || k > 63) a_error("ValueError", "shl: the shift is 0 to 63"); return a_int((int64_t)((uint64_t)ival(a[0], "shl") << k)); }
BI(lg_shr) { (void)self; (void)kw; (void)n; int64_t k = ival(a[1], "shr"); if (k < 0 || k > 63) a_error("ValueError", "shr: the shift is 0 to 63"); return a_int(ival(a[0], "shr") >> k); }
BI(lg_platform) {
    (void)self; (void)kw; (void)n; (void)a;
#ifdef _WIN32
    return a_str("windows");
#elif defined(__APPLE__)
    return a_str("macos");
#else
    return a_str("linux");
#endif
}
BI(lg_id) { (void)self; (void)kw; (void)n; return a[0].t == T_OBJ ? a_int((int64_t)(intptr_t)a[0].o) : a_int((int64_t)a[0].i ^ ((int64_t)a[0].t << 56)); }
BI(lg_nbytes) {
    (void)self; (void)kw; (void)n; AV v = deepval(a[0]);
    if (is_t(v)) return a_int(TT(v)->n * (int64_t)dt_size[TT(v)->dt]);
    if (a_is(v, O_STR)) return a_int(STR(v)->len);
    return a_int(8);
}
BI(lg_format) { (void)self; (void)kw; return a_format(a[0], n > 1 ? lib_str(a[1], "format")->s : ""); }
BI(lg_native_threads) { (void)self; (void)kw; (void)n; (void)a; return a_int(a_threads()); }
BI(lg_native_info) {
    (void)self; (void)kw; (void)n; (void)a; AV d = a_dict(); int sp = a_ntmp; A_PUSH(d); ADict *D = (ADict *)d.o;
#if defined(__x86_64__) || defined(_M_X64)
    a_dict_set(D, a_str("arch"), a_str("x86_64"));
    __builtin_cpu_init();
    AV simd = a_list(0, NULL); A_PUSH(simd);
    if (__builtin_cpu_supports("sse4.2")) a_list_append((AList *)simd.o, a_str("sse4.2"));
    if (__builtin_cpu_supports("avx2")) a_list_append((AList *)simd.o, a_str("avx2"));
    if (__builtin_cpu_supports("fma")) a_list_append((AList *)simd.o, a_str("fma"));
    if (__builtin_cpu_supports("avx512f")) a_list_append((AList *)simd.o, a_str("avx512f"));
    a_dict_set(D, a_str("simd"), simd);
#elif defined(__aarch64__)
    a_dict_set(D, a_str("arch"), a_str("arm64")); AV simd = a_list(0, NULL); A_PUSH(simd); a_list_append((AList *)simd.o, a_str("neon")); a_dict_set(D, a_str("simd"), simd);
#else
    a_dict_set(D, a_str("arch"), a_str("other"));
#endif
    a_dict_set(D, a_str("threads"), a_int(a_threads()));
#ifdef _WIN32
    {   /* Windows has no /proc: the rated clock from the registry, the physical cores from the processor table */
        DWORD mhz = 0, sz = sizeof mhz;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "~MHz",
                         RRF_RT_REG_DWORD, NULL, &mhz, &sz) == ERROR_SUCCESS && mhz > 0)
            a_dict_set(D, a_str("ghz"), a_float(mhz / 1000.0));
        DWORD len = 0;
        GetLogicalProcessorInformation(NULL, &len);
        if (len) {
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION *pi = malloc(len);
            if (pi && GetLogicalProcessorInformation(pi, &len)) {
                int cores = 0;
                for (DWORD k = 0; k < len / sizeof *pi; k++) if (pi[k].Relationship == RelationProcessorCore) cores++;
                if (cores > 0) a_dict_set(D, a_str("cores"), a_int(cores));
            }
            free(pi);
        }
    }
#endif
    AV nm[1] = {A_NONE}; (void)nm;
    a_dict_set(D, a_str("os"), lg_platform(0, NULL, NULL, A_NONE));
    a_dict_set(D, a_str("engine"), a_str("native"));
    a_ntmp = sp; return d;
}
static const TEnt lib_globals[] = {
    {"band", lg_band}, {"bor", lg_bor}, {"bxor", lg_bxor}, {"quot", lg_quot}, {"rem", lg_rem}, {"bnot", lg_bnot}, {"shl", lg_shl}, {"shr", lg_shr},
    {"platform", lg_platform}, {"id", lg_id}, {"nbytes", lg_nbytes}, {"format", lg_format},
    {"native_threads", lg_native_threads}, {"_native_info", lg_native_info},
    {NULL, NULL}};

BI(lb_gen_step) { (void)self; (void)kw; return a_gen_step(a[0], n > 1 ? a[1] : A_NONE); }
BI(lb_is_coro) { (void)self; (void)kw; (void)n; return a_bool(a_is_coro(a[0])); }
BI(lb_builtin) { (void)self; (void)kw; (void)n; return a_global_builtin(lib_str(a[0], "builtin")->s); }
#ifdef _WIN32
int __stdcall SetEnvironmentVariableA(const char *, const char *);   /* (kernel32) */
#endif
BI(lb_setenv) {
    (void)self; (void)kw; (void)n; const char *k = lib_str(a[0], "setenv")->s;
#ifdef _WIN32
    _putenv_s(k, a[1].t == T_NONE ? "" : lib_str(a[1], "setenv")->s);
    /* (and the process's own copy: child processes and every C runtime in it see the value) */
    SetEnvironmentVariableA(k, a[1].t == T_NONE ? NULL : lib_str(a[1], "setenv")->s);
#else
    if (a[1].t == T_NONE) unsetenv(k); else setenv(k, lib_str(a[1], "setenv")->s, 1);
#endif
    return A_NONE;
}
extern int a_argc; extern char **a_argv;
#ifndef _WIN32
extern char **environ;
#endif
BI(lb_argv) {                                /* the program's arguments after its own name; __argv(true) keeps the name */
    (void)self; (void)kw; AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l);
    for (int i = n > 0 && a_truthy(a[0]) ? 0 : 1; i < a_argc; i++) a_list_append((AList *)l.o, a_str(a_argv[i]));
    a_ntmp = sp; return l;
}
BI(lb_environ_names) {
    (void)self; (void)kw; (void)n; (void)a; AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l);
#ifdef _WIN32
    char **env = _environ;
#else
    char **env = environ;
#endif
    for (char **e = env; e && *e; e++) { const char *q = strchr(*e, '='); if (q && q != *e) a_list_append((AList *)l.o, a_strn(*e, q - *e)); }
    a_ntmp = sp; return l;
}
BI(lb_rec_dict) {                           /* a record's (or an instance's) fields as a new dict */
    (void)self; (void)kw; (void)n; if (!a_is(a[0], O_INST)) return a[0];
    ADict *d = ((AInst *)a[0].o)->attrs; AV out = a_dict(); int sp = a_ntmp; A_PUSH(out);
    for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set((ADict *)out.o, d->e[i].k, d->e[i].v);
    a_ntmp = sp; return out;
}
BI(lb_is_rec) { (void)self; (void)kw; (void)n; return a_bool(a_is(a[0], O_INST) && ((AInst *)a[0].o)->cls->name && !strcmp(((AInst *)a[0].o)->cls->name->s, "record")); }
/* __localtime(form): "stamp" -> 2026-11-25 07:30:12.345, "iso" -> 2026-11-25T07:30:12.345+07:00, "date" */
BI(lb_localtime) {
    (void)self; (void)kw; const char *form = n ? lib_str(a[0], "localtime")->s : "stamp";
    double t = now_s(); time_t sec = (time_t)t; int ms = (int)((t - (double)sec) * 1000); struct tm tmv;
#ifdef _WIN32
    localtime_s(&tmv, &sec);
#else
    localtime_r(&sec, &tmv);
#endif
    char b[64];
    if (!strcmp(form, "utc")) {                                  /* 2026-01-02T03:04:05Z */
#ifdef _WIN32
        gmtime_s(&tmv, &sec);
#else
        gmtime_r(&sec, &tmv);
#endif
        strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tmv); return a_str(b);
    }
    if (!strcmp(form, "date")) strftime(b, sizeof b, "%Y-%m-%d", &tmv);
    else if (!strcmp(form, "iso")) {
        char z[16]; strftime(z, sizeof z, "%z", &tmv); size_t k = strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", &tmv);
        snprintf(b + k, sizeof b - k, ".%03d%.3s:%.2s", ms, z, z[0] ? z + 3 : "00");
    } else { size_t k = strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", &tmv); snprintf(b + k, sizeof b - k, ".%03d", ms); }
    return a_str(b);
}
/* __at_exit(fn): fn() when the program ends (its end, exit(), SystemExit or an error), the last given first;
   an error in one is shown and the rest still run (Python's atexit). __at_exit(fn, true): before all of them
   (the files a program left open: Python has closed those already when its exit functions run) */
#define AT_EXIT_MAX 64
static AV at_exit_fns[AT_EXIT_MAX + 1]; static int at_exit_n = 0, at_exit_rooted = 0;   /* [AT_EXIT_MAX]: the first */
static void at_exit_run(void) {
    static int running = 0;
    if (running) return;
    running = 1;
    if (at_exit_fns[AT_EXIT_MAX].t != T_NONE) {
        AV f = at_exit_fns[AT_EXIT_MAX]; at_exit_fns[AT_EXIT_MAX] = A_NONE; AHandler h;
        if (!A_TRY(h)) { a_call(f, 0, NULL, NULL); a_handler = h.prev; }
    }
    while (at_exit_n > 0) {
        AV f = at_exit_fns[--at_exit_n]; at_exit_fns[at_exit_n] = A_NONE;
        AHandler h;
        if (!A_TRY(h)) { a_call(f, 0, NULL, NULL); a_handler = h.prev; }
        else { AV m = a_to_str(a_exc); fprintf(stderr, "Exception ignored in atexit callback: %s\n", STR(m)->s); }
    }
    fflush(stdout);
}
BI(lb_at_exit) {
    (void)self; (void)kw; (void)n;
    if (!at_exit_rooted) { at_exit_rooted = 1; a_root(at_exit_fns, AT_EXIT_MAX + 1); atexit(at_exit_run); }
    if (n > 1 && a_truthy(a[1])) { at_exit_fns[AT_EXIT_MAX] = a[0]; return a[0]; }
    if (at_exit_n >= AT_EXIT_MAX) a_error("RuntimeError", "too many exit functions (%d)", AT_EXIT_MAX);
    at_exit_fns[at_exit_n++] = a[0];
    return a[0];
}
/* __hex08(n): n as 8 hex digits (the web server's request ids, every request) */
BI(lb_hex08) { (void)self; (void)kw; (void)n; char b[24]; snprintf(b, sizeof b, "%08llx", (unsigned long long)a[0].i); return a_str(b); }
/* __stdin_read(n): up to n bytes of standard input (fewer at its end; b"" there); __stdin_read(-1): one line with
   its "\n" (sys.stdin.buffer of converted programs: the language server reads Content-Length bodies) */
BI(lb_stdin_read) {
    (void)self; (void)kw;
    int64_t want = n > 0 && a[0].t == T_INT ? a[0].i : -1;
    size_t cap = want > 0 ? (size_t)want : 256, len = 0;
    char *b = (char *)malloc(cap + 1);
    if (!b) a_error("MemoryError", "out of memory");
    fflush(stdout);                                  /* (what was written before is out first) */
    if (want >= 0) len = fread(b, 1, (size_t)want, stdin);
    else {
        int c;
        while ((c = fgetc(stdin)) != EOF) {
            if (len + 1 >= cap) { cap *= 2; char *nb = (char *)realloc(b, cap + 1); if (!nb) { free(b); a_error("MemoryError", "out of memory"); } b = nb; }
            b[len++] = (char)c;
            if (c == '\n') break;
        }
    }
    AV r = a_bytes(b, (int64_t)len);
    free(b);
    return r;
}
BI(lb_isatty) {                       /* __isatty() is standard error; __isatty(fd) the given one */
    (void)self; (void)kw;
    int fd = n > 0 && a[0].t == T_INT ? (int)a[0].i : 2;
#ifdef _WIN32
    return a_bool(_isatty(fd));
#else
    return a_bool(isatty(fd));
#endif
}
/* ------------------------------------------------------------------ numeric formats (use precision)
   __qfmt(x, fmt, "enc" | "dec"): round-to-nearest-even codes of BF16, the OCP minifloats (FP8 E4M3 / E5M2,
   FP6 E3M2 / E2M3, FP4 E2M1) and symmetric integers, and their decoded FP32 values: bit-exact with apsi run. */
typedef struct { int kind, e, m, bias, finite_only, nan_top, qmax; } QFmt;   /* kind: 1 bf16, 2 minifloat, 3 int */
static int qfmt_get(const char *nm, QFmt *f) {
    memset(f, 0, sizeof *f);
    if (!strcmp(nm, "bf16")) { f->kind = 1; return 1; }
    if (!strcmp(nm, "f16")) { f->kind = 4; return 1; }
    if (!strcmp(nm, "f32")) { f->kind = 5; return 1; }
    static const struct { const char *n; int e, m, b, fo, nt; } mf[] = {
        {"fp8_e4m3", 4, 3, 7, 1, 1}, {"fp8_e5m2", 5, 2, 15, 0, 0}, {"fp6_e3m2", 3, 2, 3, 1, 0},
        {"fp6_e2m3", 2, 3, 1, 1, 0}, {"fp4_e2m1", 2, 1, 1, 1, 0}};
    for (int i = 0; i < 5; i++) if (!strcmp(nm, mf[i].n)) { f->kind = 2; f->e = mf[i].e; f->m = mf[i].m; f->bias = mf[i].b; f->finite_only = mf[i].fo; f->nan_top = mf[i].nt; return 1; }
    if (!strcmp(nm, "int8")) { f->kind = 3; f->qmax = 127; return 1; }
    if (!strcmp(nm, "int4")) { f->kind = 3; f->qmax = 7; return 1; }
    return 0;
}
static double qmf_value(const QFmt *f, int code) {
    int e = code >> f->m, m = code & ((1 << f->m) - 1), top = (1 << f->e) - 1;
    double v = e == 0 ? ((double)m / (1 << f->m)) * pow(2.0, 1 - f->bias) : (1 + (double)m / (1 << f->m)) * pow(2.0, e - f->bias);
    if (!f->finite_only && e == top) v = m == 0 ? INFINITY : NAN;
    if (f->nan_top && e == top && m == (1 << f->m) - 1) v = NAN;
    return v;
}
static uint16_t d2h(double x) {                          /* float64 -> IEEE half, round to nearest even (as numpy) */
    uint16_t sg = signbit(x) ? 0x8000 : 0; double a = fabs(x);
    if (a != a) return 0x7E00;
    if (a >= 65520.0) return sg | 0x7C00;
    if (a < ldexp(1.0, -14)) return sg | (uint16_t)rint(a / ldexp(1.0, -24));
    int ex; frexp(a, &ex); int e = ex - 1; double q = rint((ldexp(a, -e) - 1) * 1024);
    if (q >= 1024) { q = 0; e++; }
    if (e > 15) return sg | 0x7C00;
    return sg | (uint16_t)((e + 15) << 10) | (uint16_t)q;
}
static double h2d(uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023; double v;
    if (e == 0) v = ldexp((double)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexp(1 + m / 1024.0, e - 15);
    return (h & 0x8000) ? -v : v;
}
BI(lb_qfmt) {
    (void)self; (void)kw; if (n < 3) a_error("TypeError", "__qfmt(x, fmt, op)");
    QFmt f; if (!qfmt_get(lib_str(a[1], "precision")->s, &f)) a_error("ValueError", "unknown numeric format '%s'", lib_str(a[1], "precision")->s);
    int dec = !strcmp(lib_str(a[2], "precision")->s, "dec");
    ATensor *X = lf64(a[0], "precision"); int sp = a_ntmp; A_PUSH(a_obj(X));
    ATensor *Y = t_new(DT_F64, X->nd, X->sh); A_PUSH(a_obj(Y));
    const double *x = (const double *)X->p; double *y = (double *)Y->p; int64_t cnt = X->n;
    if (f.kind == 4) for (int64_t i = 0; i < cnt; i++) y[i] = dec ? h2d((uint16_t)(int64_t)x[i]) : (double)d2h(x[i]);
    else if (f.kind == 5) for (int64_t i = 0; i < cnt; i++) y[i] = (float)x[i];
    else if (f.kind == 1) {
        for (int64_t i = 0; i < cnt; i++) {
            if (!dec) { float v = (float)x[i]; uint32_t u; memcpy(&u, &v, 4);
                        y[i] = v != v ? (double)0x7FC0 : (double)(uint16_t)(((uint64_t)u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
            else { uint32_t u = (uint32_t)(int64_t)x[i] << 16; float v; memcpy(&v, &u, 4); y[i] = v; }
        }
    } else if (f.kind == 3) {
        for (int64_t i = 0; i < cnt; i++) {
            if (dec) { double c = x[i]; y[i] = (float)(c > 127.0 ? c - 256.0 : c); continue; }   /* (1-byte codes: two's complement) */
            double r = rint(x[i]); if (r > f.qmax) r = f.qmax; if (r < -f.qmax) r = -f.qmax; if (r != r) r = 0; y[i] = r + 0.0;   /* an int8 code has no -0 */
        }
    } else {
        int nm = f.e + f.m, ncode = 1 << nm; double tab[128]; int ord[128], k = 0, nan_code = ncode - 1, have_nan = 0;
        for (int c = 0; c < ncode; c++) { tab[c] = qmf_value(&f, c); if (tab[c] != tab[c] && !have_nan) { nan_code = c; have_nan = 1; } }
        for (int c = 0; c < ncode; c++) if (isfinite(tab[c])) ord[k++] = c;
        for (int i = 1; i < k; i++) { int c = ord[i], j = i; while (j > 0 && tab[ord[j - 1]] > tab[c]) { ord[j] = ord[j - 1]; j--; } ord[j] = c; }
        double mx = tab[ord[k - 1]];
        for (int64_t i = 0; i < cnt; i++) {
            if (dec) {
                int64_t c = (int64_t)x[i]; double mag = tab[c & (ncode - 1)]; y[i] = (float)(((c >> nm) & 1) ? -mag : mag); continue;
            }
            double v = x[i];
            if (v != v) { y[i] = nan_code; continue; }
            int sg = signbit(v) ? 1 : 0; double ac = fabs(v); if (ac > mx) ac = mx;
            int lo = 0, hi = k;                                   /* searchsorted (left) */
            while (lo < hi) { int mid = (lo + hi) / 2; if (tab[ord[mid]] < ac) lo = mid + 1; else hi = mid; }
            int idx = lo < 1 ? 1 : lo > k - 1 ? k - 1 : lo;
            double l = tab[ord[idx - 1]], h = tab[ord[idx]];
            int pick = (ac - l) > (h - ac) || ((ac - l) == (h - ac) && (ord[idx] & 1) == 0);
            y[i] = (double)((pick ? ord[idx] : ord[idx - 1]) | (sg << nm));
        }
    }
    if (!dec && (f.kind == 2 || f.kind == 3) && X->nd > 0) {          /* 8-bit codes kept as one byte each */
        ATensor *U = t_new(DT_U8, X->nd, X->sh); uint8_t *u = (uint8_t *)U->p;
        for (int64_t i = 0; i < cnt; i++) u[i] = (uint8_t)((int64_t)y[i] & 255);
        a_ntmp = sp;
        return a_obj(U);
    }
    a_ntmp = sp;
    return X->nd == 0 ? a_float(y[0]) : a_obj(Y);
}
void a_qaxpy8(int64_t n, float *y, const int8_t *b, float x);
int a_qaxpy8x4(int64_t n, float *y, const int8_t *b, int64_t ldb, const float *x);
typedef void (*PoolFnQ)(void *, int64_t);
void a_parallel(PoolFnQ fn, void *ctx, int64_t ntasks);
typedef struct { ATensor *X; const uint8_t *c; float *o; int64_t M, K, N; float s0; const float *cs; int64_t part; } QaxJob;
static void qax_task(void *p, int64_t id) {
    QaxJob *j = (QaxJob *)p;
    int64_t j0 = id * j->part, j1 = j0 + j->part < j->N ? j0 + j->part : j->N;
    if (j0 >= j1) return;
    const float *x = (const float *)j->X->p;
    for (int64_t i = 0; i < j->M; i++) {
        float *y = j->o + i * j->N + j0;
        int64_t k = 0;
        for (; k + 4 <= j->K; k += 4)
            if (!a_qaxpy8x4(j1 - j0, y, (const int8_t *)(j->c + k * j->N + j0), j->N, x + i * j->K + k)) break;
        for (; k < j->K; k++) {
            float a = x[i * j->K + k];
            if (a != 0.0f) a_qaxpy8(j1 - j0, y, (const int8_t *)(j->c + k * j->N + j0), a);
        }
        for (int64_t q = 0; q < j1 - j0; q++) y[q] *= j->cs ? j->cs[j0 + q] : j->s0;
    }
}
/* __qmm(x, codes, fmt, scale): x @ (the 8-bit codes decoded) * scale, never the whole decoded matrix: blocks of
   rows of the codes are decoded into a small FP32 buffer that the FP32 product reads at once (FP8 / FP6 / FP4 /
   INT8 / INT4 weights stay one byte a number). scale: a number, a [1, n] tensor (per column) or [k, 1] (per row). */
BI(lb_qmm) {
    (void)self; (void)kw; if (n < 4) a_error("TypeError", "__qmm(x, codes, fmt, scale)");
    QFmt f; if (!qfmt_get(lib_str(a[2], "precision")->s, &f) || (f.kind != 2 && f.kind != 3))
        a_error("ValueError", "qmatmul: %s codes are not one byte", lib_str(a[2], "precision")->s);
    int sp = a_ntmp;
    AV xv = a[0]; if (!is_t(xv)) { xv = as_tensor(xv); A_PUSH(xv); }
    if (TT(xv)->dev) { xv = to_host(xv); A_PUSH(xv); }
    if (TT(xv)->dt != DT_F32) { xv = tcopy(TT(xv), DT_F32); A_PUSH(xv); }
    ATensor *X = TT(xv), *Cd = is_t(a[1]) ? TT(a[1]) : NULL;
    if (!Cd || Cd->nd != 2) a_error("ValueError", "qmatmul: the codes are a matrix");
    int64_t K = Cd->sh[0], N = Cd->sh[1], M = X->nd == 1 ? 1 : X->sh[0], XK = X->nd == 1 ? X->sh[0] : X->sh[1];
    if (X->nd > 2 || XK != K) a_error("ValueError", "qmatmul: shapes (%lld, %lld) and (%lld, %lld) do not chain", (long long)M, (long long)XK, (long long)K, (long long)N);
    float lut[256];
    if (f.kind == 3) for (int c = 0; c < 256; c++) lut[c] = (float)(int8_t)(uint8_t)c;
    else {
        int nm = f.e + f.m, ncode = 1 << nm;
        for (int c = 0; c < 256; c++) { double mag = qmf_value(&f, c & (ncode - 1)); lut[c] = (float)(((c >> nm) & 1) ? -mag : mag); }
    }
    const float *rs = NULL, *cs = NULL; float s0 = 1.0f; AV sv = a[3];
    if (is_t(sv)) {
        if (TT(sv)->dt != DT_F32) { sv = tcopy(TT(sv), DT_F32); A_PUSH(sv); }
        ATensor *S = TT(sv);
        if (S->n == 1) s0 = ((float *)S->p)[0];
        else if (S->nd == 2 && S->sh[0] == 1 && S->sh[1] == N) cs = (const float *)S->p;
        else if (S->nd == 2 && S->sh[0] == K && S->sh[1] == 1) rs = (const float *)S->p;
        else a_error("ValueError", "qmatmul: a scale of %lld numbers does not fit codes (%lld, %lld)", (long long)S->n, (long long)K, (long long)N);
    } else s0 = (float)a_c_f64(sv);
    int64_t osh[2] = {M, N};
    ATensor *O = t_new(DT_F32, X->nd == 1 ? 1 : 2, X->nd == 1 ? &N : osh); A_PUSH(a_obj(O));
    if (K == 0 || N == 0 || M == 0) { memset(O->p, 0, (size_t)O->n * 4); a_ntmp = sp; return a_obj(O); }
    /* a few rows of x (a vector, a short batch): blocks of 64 K of decoded weights, the product reads each while
       it is in the cache; many rows: the weights decoded once, then one product */
    int64_t kb = M >= 16 ? K : (int64_t)(65536 / (N > 0 ? N : 1));
    if (kb < 16) kb = 16;
    if (kb > K) kb = K;
    static float *qbuf = NULL; static int64_t qcap = 0;      /* kept: no new pages (and their faults) per call */
    if (kb * N > qcap) {
        free(qbuf); qcap = kb * N; qbuf = (float *)malloc((size_t)qcap * 4);
        if (!qbuf) { qcap = 0; a_error("MemoryError", "qmatmul"); }
    }
    float *buf = qbuf;
    const uint8_t *c8 = Cd->dt == DT_U8 ? (const uint8_t *)Cd->p : NULL;
    int64_t qt0 = mono_ns(), qdec = 0;
    if (f.kind == 3 && c8 && M < 16 && !rs) {                   /* int8 / int4 weights, a vector or a few rows: */
        QaxJob j = {X, c8, (float *)O->p, M, K, N, s0, cs};     /* row updates that widen the bytes as they go */
        int64_t parts = N >= 2048 ? (N + 1023) / 1024 : 1;
        memset(O->p, 0, (size_t)O->n * 4);
        j.part = (N + parts - 1) / parts;
        a_parallel(qax_task, &j, parts);
        if (getenv("APSI_QMM_PROF")) fprintf(stderr, "qmm %lldx%lldx%lld: int8 rows %.1f us\n", (long long)M, (long long)K, (long long)N, (mono_ns() - qt0) / 1e3);
        a_ntmp = sp;
        return a_obj(O);
    }
    for (int64_t k0 = 0; k0 < K; k0 += kb) {
        int64_t kk = K - k0 < kb ? K - k0 : kb;
        int64_t qd0 = mono_ns();
        for (int64_t r = 0; r < kk; r++) {
            float rsc = rs ? rs[k0 + r] : 1.0f; float *d = buf + r * N; int64_t base = (k0 + r) * N;
            if (c8) { const uint8_t *src = c8 + base; for (int64_t j = 0; j < N; j++) d[j] = lut[src[j]] * rsc; }
            else for (int64_t j = 0; j < N; j++) d[j] = lut[(int64_t)t_get(Cd, base + j) & 255] * rsc;
        }
        qdec += mono_ns() - qd0;
        a_gemm_ex_f(0, 0, M, N, kk, (const float *)X->p + k0, K, buf, N, (float *)O->p, N, k0 > 0, 1);
    }
    if (getenv("APSI_QMM_PROF")) fprintf(stderr, "qmm %lldx%lldx%lld: decode %.1f us, all %.1f us\n", (long long)M, (long long)K, (long long)N, qdec / 1e3, (mono_ns() - qt0) / 1e3);
    if (qcap > 4194304) { free(qbuf); qbuf = NULL; qcap = 0; }   /* (a big one-off buffer is not kept) */
    float *o = (float *)O->p;
    if (cs) for (int64_t i = 0; i < M; i++) for (int64_t j = 0; j < N; j++) o[i * N + j] *= cs[j];
    else if (s0 != 1.0f) for (int64_t i = 0; i < M * N; i++) o[i] *= s0;
    a_ntmp = sp;
    return a_obj(O);
}
BI(lb_is_traced) { (void)kw; (void)self; return a_bool(n && is_n(a[0])); }   /* recorded by grad() */
/* __frombuffer(bytes, offset, count, size, signed, little): integers packed in bytes as a float64 tensor */
BI(lb_frombuffer) {
    (void)self; (void)kw; (void)n; AStr *b = lib_str(a[0], "frombuffer"); int64_t off = a[1].i, cnt = a[2].i, sz = a[3].i; int sg = a_truthy(a[4]), le = a_truthy(a[5]);
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) a_error("ValueError", "frombuffer: size 1, 2, 4 or 8");
    if (off < 0 || cnt < 0 || off + cnt * sz > b->len) a_error("ValueError", "frombuffer: the data is shorter than %lld values", (long long)cnt);
    int64_t sh[1] = {cnt}; ATensor *T = t_new(DT_F64, 1, sh); double *o = (double *)T->p; const unsigned char *p = (const unsigned char *)b->s + off;
    for (int64_t i = 0; i < cnt; i++, p += sz) {
        uint64_t u = 0; for (int k = 0; k < sz; k++) u |= (uint64_t)p[le ? k : sz - 1 - k] << (8 * k);
        if (sg && sz < 8 && (u >> (8 * sz - 1)) & 1) u |= ~0ULL << (8 * sz);
        o[i] = sg ? (double)(int64_t)u : (double)u;
    }
    return a_obj(T);
}
/* __pk(code, little, value) -> bytes, __upk(bytes, offset, code, little) -> value: one value as struct.pack writes it
   (codes B H I Q b h i q f d ? c) */
static int pk_size(const char *c) { switch (*c) { case 'B': case 'b': case '?': case 'c': return 1; case 'H': case 'h': return 2; case 'I': case 'i': case 'f': return 4; case 'Q': case 'q': case 'd': return 8; } a_error("ValueError", "pack: unknown code '%s'", c); return 0; }
BI(lb_pk) {
    (void)self; (void)kw; (void)n; const char *c = lib_str(a[0], "pack")->s; int le = a_truthy(a[1]), sz = pk_size(c); AV v = a[2];
    unsigned char raw[8]; uint64_t u = 0;
    if (*c == 'f') { float f = (float)(v.t == T_FLOAT ? v.f : (double)v.i); uint32_t w; memcpy(&w, &f, 4); u = w; }
    else if (*c == 'd') { double d = v.t == T_FLOAT ? v.f : (double)v.i; memcpy(&u, &d, 8); }
    else if (*c == 'c') { AStr *t = lib_str(v, "pack"); u = (unsigned char)t->s[0]; }
    else if (*c == '?') u = a_truthy(v) ? 1 : 0;
    else u = (uint64_t)(v.t == T_FLOAT ? (int64_t)v.f : v.i);
    for (int k = 0; k < sz; k++) raw[le ? k : sz - 1 - k] = (unsigned char)(u >> (8 * k));
    return a_bytes((const char *)raw, sz);
}
BI(lb_upk) {
    (void)self; (void)kw; (void)n; AStr *b = lib_str(a[0], "unpack"); int64_t off = a[1].i; const char *c = lib_str(a[2], "unpack")->s; int le = a_truthy(a[3]), sz = pk_size(c);
    if (off < 0 || off + sz > b->len) a_error("ValueError", "unpack: %d bytes needed at %lld", sz, (long long)off);
    const unsigned char *p = (const unsigned char *)b->s + off; uint64_t u = 0;
    for (int k = 0; k < sz; k++) u |= (uint64_t)p[le ? k : sz - 1 - k] << (8 * k);
    switch (*c) {
    case 'f': { uint32_t w = (uint32_t)u; float f; memcpy(&f, &w, 4); return a_float((double)f); }
    case 'd': { double d; memcpy(&d, &u, 8); return a_float(d); }
    case '?': return a_bool(u != 0);
    case 'c': { char ch = (char)u; unsigned char uc = (unsigned char)u; if (uc < 128) return a_strn(&ch, 1); char t2[2] = {(char)(0xC0 | (uc >> 6)), (char)(0x80 | (uc & 63))}; return a_strn(t2, 2); }
    case 'b': return a_int((int8_t)u); case 'h': return a_int((int16_t)u); case 'i': return a_int((int32_t)u);
    default: return a_int((int64_t)u);
    }
}
BI(lb_dec);
BI(lb_re);
/* __mt(op, …): CPython's Mersenne Twister, so Python's random gives the same numbers in native programs
   ("seed", [32-bit words]) ("u32") ("random") ("state") */
static uint32_t mt[624]; static int mti = 625;
static void mt_init(uint32_t s) { mt[0] = s; for (mti = 1; mti < 624; mti++) mt[mti] = 1812433253u * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) + (uint32_t)mti; }
static void mt_init_by_array(const uint32_t *key, int len) {
    mt_init(19650218u); int i = 1, j = 0;
    for (int k = 624 > len ? 624 : len; k; k--) { mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j; i++; j++; if (i >= 624) { mt[0] = mt[623]; i = 1; } if (j >= len) j = 0; }
    for (int k = 623; k; k--) { mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i; i++; if (i >= 624) { mt[0] = mt[623]; i = 1; } }
    mt[0] = 0x80000000u;
}
static uint32_t mt_u32(void) {
    static const uint32_t mag01[2] = {0, 0x9908b0dfu}; uint32_t y;
    if (mti >= 624) {
        if (mti == 625) mt_init(5489u);
        int kk;
        for (kk = 0; kk < 624 - 397; kk++) { y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu); mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag01[y & 1]; }
        for (; kk < 623; kk++) { y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu); mt[kk] = mt[kk + (397 - 624)] ^ (y >> 1) ^ mag01[y & 1]; }
        y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu); mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 1];
        mti = 0;
    }
    y = mt[mti++]; y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18;
    return y;
}
BI(lb_mt) {
    (void)self; (void)kw; const char *op = lib_str(a[0], "__mt")->s;
    if (!strcmp(op, "seed")) {
        AList *l = (AList *)a[1].o; int len = (int)l->len; uint32_t *key = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(len ? len : 1));
        for (int i = 0; i < len; i++) key[i] = (uint32_t)l->v[i].i;
        if (!len) { key[0] = 0; len = 1; }
        mt_init_by_array(key, len); free(key); return A_NONE;
    }
    if (!strcmp(op, "u32")) return a_int((int64_t)mt_u32());
    if (!strcmp(op, "random")) { uint32_t x = mt_u32() >> 5, y = mt_u32() >> 6; return a_float((x * 67108864.0 + y) * (1.0 / 9007199254740992.0)); }
    if (!strcmp(op, "getstate")) { AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l); for (int i = 0; i < 624; i++) a_list_append((AList *)l.o, a_int(mt[i])); a_list_append((AList *)l.o, a_int(mti)); a_ntmp = sp; return l; }
    if (!strcmp(op, "setstate")) { AList *l = (AList *)a[1].o; if (l->len != 625) a_error("ValueError", "state vector is the wrong size"); for (int i = 0; i < 624; i++) mt[i] = (uint32_t)l->v[i].i; mti = (int)l->v[624].i; return A_NONE; }
    if (!strcmp(op, "fresh")) { uint32_t k[4]; k[0] = (uint32_t)time(NULL); k[1] = (uint32_t)(uintptr_t)&k; k[2] = (uint32_t)clock(); k[3] = 0x9e3779b9u; mt_init_by_array(k, 4); return A_NONE; }
    (void)n; a_error("ValueError", "__mt: unknown operation '%s'", op); return A_NONE;
}
extern int a_pymode;
BI(lb_subclass) {                                             /* __subclass(C, B): C is B or derives from it */
    (void)self; (void)kw; (void)n;
    if (!a_is(a[0], O_CLASS)) a_error("TypeError", "issubclass() arg 1 must be a class");
    if (a_is(a[1], O_TUPLE) || a_is(a[1], O_LIST)) { AList *l = (AList *)a[1].o; for (int64_t i = 0; i < l->len; i++) { AV r = lb_subclass(2, (AV[]){a[0], l->v[i]}, NULL, self); if (r.i) return r; } return a_bool(0); }
    if (!a_is(a[1], O_CLASS)) return a_bool(0);
    A_EACH_CLASS(c, (AClass *)a[0].o) if ((AObj *)c == a[1].o) return a_bool(1);
    return a_bool(0);
}
BI(lb_pymode) { (void)self; (void)kw; if (n) a_pymode = a_truthy(a[0]); return a_bool(a_pymode); }
extern int a_pytext;
BI(lb_pytext) { (void)self; (void)kw; if (n) a_pytext = a_truthy(a[0]); return a_bool(a_pytext); }
BI(lb_task) { (void)self; return a_task_new(n, a, kw); }               /* __task(f, args...) */
void a_set_threads(int n);
BI(lb_set_threads) { (void)self; (void)kw; (void)n; a_set_threads((int)a[0].i); return a_int(a_threads()); }
BI(lb_in_task) { (void)self; (void)kw; (void)n; (void)a; return a_bool(a_in_task()); }
BI(lb_suspend) { (void)self; (void)kw; return a_yield(n ? a[0] : A_NONE); }
BI(lb_cpu_count) {
    (void)self; (void)kw; (void)n; (void)a;
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); return a_int((int64_t)si.dwNumberOfProcessors);
#else
    long c = sysconf(_SC_NPROCESSORS_ONLN); return a_int(c > 0 ? c : 1);
#endif
}
BI(lb_setraw) { (void)self; (void)kw; (void)n; if (!a_is(a[0], O_INST)) a_error("TypeError", "__setraw: an object"); a_dict_set(((AInst *)a[0].o)->attrs, a[1], a[2]); return A_NONE; }
#define APSI_VERSION "3.12.2"                                  /* kept equal to apsi.__version__ by the tests */
BI(lb_apsi_version) { (void)n; (void)a; (void)kw; (void)self; return a_str(APSI_VERSION); }
BI(lb_frame);
BI(lb_sqlite);
BI(lb_net);
BI(lb_ct);
BI(lb_is_cplx);
BI(lb_ckron);
BI(lb_arity) {                                                /* required positional parameters of an Apsi function */
    (void)kw; (void)self; AV f = n ? a[0] : A_NONE; int d = n > 1 ? (int)a[1].i : -1;
    if (a_is(f, O_BOUND)) { AV g = ((ABound *)f.o)->fn; if (a_is(g, O_FUNC) && ((AFunc *)g.o)->nreq > 0) return a_int(((AFunc *)g.o)->nreq - 1); return a_int(d); }
    if (a_is(f, O_BUILTIN) && a_is(((ABuiltin *)f.o)->self, O_FUNC)) f = ((ABuiltin *)f.o)->self;   /* machine code's wrapper: its body */
    if (a_is(f, O_FUNC) && ((AFunc *)f.o)->nreq >= 0) return a_int(((AFunc *)f.o)->nreq);
    return a_int(d);
}
BI(lb_is_dev) { (void)self; (void)kw; (void)n; AV v = deepval(a[0]); return a_bool(is_t(v) && TT(v)->dev); }
/* __meminfo(): [RAM total, RAM available, swap total, swap free, this process's resident bytes, 1-minute load]
   from the operating system (the cgroup limit is read by lib/memory.apsi); __disk_free(path): free bytes there */
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif
#if !defined(_WIN32)
#include <sys/statvfs.h>
#endif
BI(lb_meminfo) {
    (void)self; (void)kw; (void)n; (void)a;
    double total = 0, avail = 0, swt = 0, swf = 0, rss = 0, load = 0;
#ifdef _WIN32
    MEMORYSTATUSEX m; m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) { total = (double)m.ullTotalPhys; avail = (double)m.ullAvailPhys;
        swt = m.ullTotalPageFile > m.ullTotalPhys ? (double)(m.ullTotalPageFile - m.ullTotalPhys) : 0;
        swf = m.ullAvailPageFile > m.ullAvailPhys ? (double)(m.ullAvailPageFile - m.ullAvailPhys) : 0; }
    {   typedef struct { DWORD cb, PageFaultCount; SIZE_T PeakWorkingSetSize, WorkingSetSize, a, b, c, d, e, f; } PMC;
        typedef BOOL (WINAPI *GPMI)(HANDLE, PMC *, DWORD);
        HMODULE k = GetModuleHandleA("kernel32.dll"); GPMI f = k ? (GPMI)(void *)GetProcAddress(k, "K32GetProcessMemoryInfo") : NULL;
        PMC pm; memset(&pm, 0, sizeof pm); pm.cb = sizeof pm;
        if (f && f(GetCurrentProcess(), &pm, sizeof pm)) rss = (double)pm.WorkingSetSize; }
#elif defined(__APPLE__)
    { int64_t mem = 0; size_t len = sizeof mem; if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) total = (double)mem; }
    { vm_statistics64_data_t vs; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT; vm_size_t page = 4096; host_page_size(mach_host_self(), &page);
      if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &c) == KERN_SUCCESS)
          avail = (double)page * (double)(vs.free_count + vs.inactive_count + vs.purgeable_count + vs.speculative_count); }
    { struct xsw_usage sw; size_t len = sizeof sw; if (sysctlbyname("vm.swapusage", &sw, &len, NULL, 0) == 0) { swt = (double)sw.xsu_total; swf = (double)sw.xsu_avail; } }
    { mach_task_basic_info_data_t ti; mach_msg_type_number_t c = MACH_TASK_BASIC_INFO_COUNT;
      if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&ti, &c) == KERN_SUCCESS) rss = (double)ti.resident_size; }
    { double l[1]; if (getloadavg(l, 1) == 1) load = l[0]; }
#else
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) { char line[256]; double fr = -1;
        while (fgets(line, sizeof line, f)) { char k[64]; double v;
            if (sscanf(line, "%63[^:]: %lf", k, &v) == 2) { v *= 1024;
                if (!strcmp(k, "MemTotal")) total = v; else if (!strcmp(k, "MemAvailable")) avail = v; else if (!strcmp(k, "MemFree")) fr = v;
                else if (!strcmp(k, "SwapTotal")) swt = v; else if (!strcmp(k, "SwapFree")) swf = v; } }
        fclose(f); if (avail == 0 && fr >= 0) avail = fr; }
    if (total == 0) { long pg = sysconf(_SC_PAGESIZE); total = (double)pg * (double)sysconf(_SC_PHYS_PAGES); avail = (double)pg * (double)sysconf(_SC_AVPHYS_PAGES); }
    f = fopen("/proc/self/statm", "r");
    if (f) { long sz, res; if (fscanf(f, "%ld %ld", &sz, &res) == 2) rss = (double)res * (double)sysconf(_SC_PAGESIZE); fclose(f); }
    { double l[1]; if (getloadavg(l, 1) == 1) load = l[0]; }
#endif
    AV v[6] = {a_float(total), a_float(avail), a_float(swt), a_float(swf), a_float(rss), a_float(load)};
    return a_list(6, v);
}
BI(lb_disk_free) {
    (void)self; (void)kw; (void)n;
    const char *p = STR(a_to_str(a[0]))->s;
#ifdef _WIN32
    ULARGE_INTEGER fr; if (GetDiskFreeSpaceExA(p, &fr, NULL, NULL)) return a_float((double)fr.QuadPart);
    return a_float(0.0);
#else
    struct statvfs st; if (statvfs(p, &st) == 0) return a_float((double)st.f_bavail * (double)st.f_frsize);
    return a_float(0.0);
#endif
}

static const TEnt lib_builtins[] = {
    {"__hash", lb_hash}, {"__pbkdf2", lb_pbkdf2}, {"__hmac", lb_hmac}, {"__b64enc", lb_b64enc}, {"__b64dec", lb_b64dec}, {"__crc32", lb_crc32},
    {"__st", lb_st}, {"__f64_bits", lb_f64_bits}, {"__bits_f64", lb_bits_f64}, {"__f32_bits", lb_f32_bits}, {"__bits_f32", lb_bits_f32},
    {"__secure_eq", lb_secure_eq}, {"__encrypt", lb_encrypt}, {"__decrypt", lb_decrypt}, {"__new_key", lb_new_key}, {"__pq_seal_keypair", lb_pq_seal_keypair}, {"__pq_seal", lb_pq_seal}, {"__pq_open", lb_pq_open}, {"__pq_kem_keypair", lb_pq_kem_keypair}, {"__pq_encapsulate", lb_pq_encapsulate}, {"__pq_decapsulate", lb_pq_decapsulate}, {"__pq_sign_keypair", lb_pq_sign_keypair}, {"__pq_sign", lb_pq_sign}, {"__pq_verify", lb_pq_verify}, {"__key_from_password", lb_key_from_password}, {"__random_bytes", lb_random_bytes}, {"__secure_randint", lb_secure_randint},
    {"__password_hash", lb_password_hash}, {"__password_verify", lb_password_verify},
    {"__la", lb_la}, {"__fft", lb_fft}, {"__special", lb_special}, {"__conv2d", lb_conv2d}, {"__maxpool2d", lb_maxpool2d},
    {"__time", lb_time}, {"__sleep", lb_sleep}, {"__fs", lb_fs}, {"__st_load", lb_st_load}, {"__st_save", lb_st_save},
    {"__npy_load", lb_npy_load}, {"__gguf_save", lb_gguf_save}, {"__gguf_read", lb_gguf_read}, {"__gguf_tensor", lb_gguf_tensor}, {"__user_key", lb_user_key}, {"__st_header", lb_st_header}, {"__npy_map", lb_npy_map}, {"__npy_flush", lb_npy_flush}, {"__npy_save", lb_npy_save}, {"__npz_save", lb_npz_save}, {"__npz_load", lb_npz_load}, {"__http_serve", lb_http_serve}, {"__is_dev", lb_is_dev}, {"__frombuffer", lb_frombuffer}, {"__pk", lb_pk}, {"__dec", lb_dec}, {"__re", lb_re}, {"__mt", lb_mt}, {"__pymode", lb_pymode}, {"__pytext", lb_pytext}, {"__subclass", lb_subclass}, {"__task", lb_task}, {"__in_task", lb_in_task}, {"__suspend", lb_suspend}, {"__cpu_count", lb_cpu_count}, {"__set_threads", lb_set_threads}, {"__setraw", lb_setraw}, {"__upk", lb_upk}, {"__frame", lb_frame}, {"__sqlite", lb_sqlite}, {"__net", lb_net}, {"__ct", lb_ct}, {"__is_cplx", lb_is_cplx}, {"__ckron", lb_ckron}, {"__is_traced", lb_is_traced}, {"__qfmt", lb_qfmt}, {"__qmm", lb_qmm}, {"__apsi_version", lb_apsi_version}, {"__arity", lb_arity}, {"__localtime", lb_localtime}, {"__isatty", lb_isatty}, {"__stdin_read", lb_stdin_read}, {"__hex08", lb_hex08}, {"__at_exit", lb_at_exit}, {"__rec_dict", lb_rec_dict}, {"__is_rec", lb_is_rec}, {"__argv", lb_argv}, {"__environ_names", lb_environ_names}, {"__builtin", lb_builtin}, {"__setenv", lb_setenv}, {"__gen_step", lb_gen_step}, {"__is_coro", lb_is_coro}, {"__meminfo", lb_meminfo}, {"__mono_ns", lb_mono_ns}, {"__wait_until_ns", lb_wait_until_ns}, {"__rt_mode", lb_rt_mode}, {"__ws_send", lb_ws_send}, {"__ws_close", lb_ws_close}, {"__disk_free", lb_disk_free},
    {NULL, NULL}};
