/* Apsi's own C library for Windows x64: the functions of the Universal C Runtime that Apsi's programs call, over
   kernel32 only (no ucrtbase.dll, no C runtime of anyone else's). With it a Windows program imports only the
   system's own DLLs (kernel32, ws2_32, bcrypt, winhttp, user32 ...).

   math.c, string.c, stdlib.c and time.c of this folder are compiled for Windows too (the parts that are Linux's
   are left out there); this file adds what is Windows' own:
     the start      _configure_narrow_argv / _initialize_narrow_environment: argv and the environment in UTF-8, from
                    GetCommandLineW / GetEnvironmentStringsW (anx_support.c's __anx_start calls them, then main)
     exit           exit (atexit functions, the streams flushed), _exit, abort, signal (SIGINT over the console)
     errno          _errno (one per thread), strerror with UCRT's numbers
     memory         malloc / calloc / realloc / free over the process heap, _aligned_malloc / _aligned_free
     streams        FILE over file handles: stdin / stdout / stderr (__acrt_iob_func), fopen (UTF-8 names), text
                    mode as UCRT's ("\n" written as "\r\n", "\r\n" read as "\n", unless "b"), buffering, fseek /
                    ftell, tmpfile, remove, and scanf (__stdio_common_vsscanf / vfscanf); printf is anx_support.c's
     files          _stat64, _access, _chmod, _mkdir, _rmdir, _getcwd, _fullpath, _isatty
     the rest       getenv / _putenv_s, _strdup, _stricmp, _strnicmp, _strtoi64 / _strtoui64, locks, _time64 and the
                    other 64-bit time names (time.c does the work)
   setjmp / longjmp are machine code: apsi/anxld/winobj.py. */
#ifdef _WIN32
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>

typedef void *HANDLE;
typedef unsigned long DWORD;
typedef int BOOL;
typedef unsigned short WCHAR;
#define INVALID_HANDLE ((HANDLE)(intptr_t)-1)

/* kernel32 */
HANDLE GetStdHandle(DWORD);
BOOL WriteFile(HANDLE, const void *, DWORD, DWORD *, void *);
BOOL ReadFile(HANDLE, void *, DWORD, DWORD *, void *);
BOOL CloseHandle(HANDLE);
HANDLE CreateFileW(const WCHAR *, DWORD, DWORD, void *, DWORD, DWORD, HANDLE);
BOOL SetFilePointerEx(HANDLE, long long, long long *, DWORD);
DWORD GetFileType(HANDLE);
BOOL GetConsoleMode(HANDLE, DWORD *);
BOOL FlushFileBuffers(HANDLE);
DWORD GetLastError(void);
void SetLastError(DWORD);
HANDLE GetProcessHeap(void);
void *HeapAlloc(HANDLE, DWORD, size_t);
void *HeapReAlloc(HANDLE, DWORD, void *, size_t);
BOOL HeapFree(HANDLE, DWORD, void *);
WCHAR *GetCommandLineW(void);
WCHAR *GetEnvironmentStringsW(void);
BOOL FreeEnvironmentStringsW(WCHAR *);
BOOL SetEnvironmentVariableW(const WCHAR *, const WCHAR *);
int MultiByteToWideChar(unsigned, DWORD, const char *, int, WCHAR *, int);
int WideCharToMultiByte(unsigned, DWORD, const WCHAR *, int, char *, int, const char *, BOOL *);
void ExitProcess(unsigned) __attribute__((noreturn));
BOOL TerminateProcess(HANDLE, unsigned);
HANDLE GetCurrentProcess(void);
DWORD TlsAlloc(void);
void *TlsGetValue(DWORD);
BOOL TlsSetValue(DWORD, void *);
void Sleep(DWORD);
BOOL SwitchToThread(void);
DWORD GetFileAttributesW(const WCHAR *);
BOOL SetFileAttributesW(const WCHAR *, DWORD);
typedef struct { DWORD lo, hi; } WFT;
typedef struct { DWORD attr; WFT created, accessed, written; DWORD size_hi, size_lo; } WFAD;
BOOL GetFileAttributesExW(const WCHAR *, int, WFAD *);
BOOL CreateDirectoryW(const WCHAR *, void *);
BOOL RemoveDirectoryW(const WCHAR *);
BOOL DeleteFileW(const WCHAR *);
DWORD GetCurrentDirectoryW(DWORD, WCHAR *);
DWORD GetFullPathNameW(const WCHAR *, DWORD, WCHAR *, WCHAR **);
DWORD GetTempPathW(DWORD, WCHAR *);
unsigned GetTempFileNameW(const WCHAR *, const WCHAR *, unsigned, WCHAR *);
BOOL SetConsoleCtrlHandler(BOOL (*)(DWORD), BOOL);

void *memcpy(void *, const void *, size_t); void *memset(void *, int, size_t); void *memmove(void *, const void *, size_t);
size_t strlen(const char *); int strncmp(const char *, const char *, size_t); char *strchr(const char *, int);
int tolower(int); long long strtoll(const char *, char **, int); unsigned long long strtoull(const char *, char **, int);
double strtod(const char *, char **);
int anx_vsnprintf(char *, size_t, const char *, va_list);

/* ---------------------------------------------------------------------------------------------- errno, locks */
static DWORD errno_key = 0xFFFFFFFF;
static int errno_main;
int *_errno(void) {
    if (errno_key == 0xFFFFFFFF) return &errno_main;
    int *p = (int *)TlsGetValue(errno_key);
    if (!p) {
        p = (int *)HeapAlloc(GetProcessHeap(), 8, sizeof(int));     /* HEAP_ZERO_MEMORY */
        if (!p) return &errno_main;
        TlsSetValue(errno_key, p);
    }
    return p;
}
int *__errno_location(void) { return _errno(); }
#define ERRNO (*_errno())
void __lock(volatile int *l) {
    for (int spin = 0;; spin++) {
        int c = 0;
        if (__atomic_compare_exchange_n(l, &c, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
        if (spin < 64) __builtin_anx_pause(); else if (spin < 128) SwitchToThread(); else Sleep(1);
    }
}
void __unlock(volatile int *l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }

/* Windows errors as errno (UCRT's numbers) */
static int win_errno(DWORD e) {
    switch (e) {
    case 2: case 3: case 15: case 123: case 161: return 2;          /* not found, bad name: ENOENT */
    case 5: case 19: case 32: case 33: return 13;                    /* access denied, write protect, in use: EACCES */
    case 80: case 183: return 17;                                    /* EEXIST */
    case 145: return 41;                                             /* ENOTEMPTY */
    case 8: case 14: return 12;                                      /* ENOMEM */
    case 6: return 9;                                                /* EBADF */
    case 87: return 22;                                              /* EINVAL */
    case 112: return 28;                                             /* ENOSPC */
    case 267: return 20;                                             /* ENOTDIR */
    default: return 22;
    }
}
static int fail(void) { ERRNO = win_errno(GetLastError()); return -1; }

static const char *const err_text[] = {
    "No error", "Operation not permitted", "No such file or directory", "No such process", "Interrupted function call",
    "Input/output error", "No such device or address", "Arg list too long", "Exec format error", "Bad file descriptor",
    "No child processes", "Resource temporarily unavailable", "Not enough space", "Permission denied", "Bad address",
    "Unknown error", "Resource device", "File exists", "Improper link", "No such device", "Not a directory",
    "Is a directory", "Invalid argument", "Too many open files in system", "Too many open files",
    "Inappropriate I/O control operation", "Unknown error", "File too large", "No space left on device",
    "Invalid seek", "Read-only file system", "Too many links", "Broken pipe", "Domain error", "Result too large",
    "Unknown error", "Resource deadlock avoided", "Unknown error", "Filename too long", "No locks available",
    "Function not implemented", "Directory not empty", "Illegal byte sequence"};
char *strerror(int e) { return (char *)(e >= 0 && e < (int)(sizeof err_text / sizeof *err_text) ? err_text[e] : "Unknown error"); }

/* ---------------------------------------------------------------------------------------------- memory */
static HANDLE heap;
static HANDLE the_heap(void) { if (!heap) heap = GetProcessHeap(); return heap; }
void *malloc(size_t n) { void *p = HeapAlloc(the_heap(), 0, n ? n : 1); if (!p) ERRNO = 12; return p; }
void *calloc(size_t a, size_t b) {
    if (b && a > (size_t)-1 / b) { ERRNO = 12; return 0; }
    void *p = HeapAlloc(the_heap(), 8, a * b ? a * b : 1);
    if (!p) ERRNO = 12;
    return p;
}
void free(void *p) { if (p) HeapFree(the_heap(), 0, p); }
void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    if (!n) { free(p); return 0; }
    void *q = HeapReAlloc(the_heap(), 0, p, n);
    if (!q) ERRNO = 12;
    return q;
}
void *_aligned_malloc(size_t n, size_t align) {
    if (align < sizeof(void *)) align = sizeof(void *);
    char *raw = (char *)malloc(n + align + sizeof(void *));
    if (!raw) return 0;
    uintptr_t a = ((uintptr_t)(raw + sizeof(void *)) + align - 1) & ~(uintptr_t)(align - 1);
    ((void **)a)[-1] = raw;
    return (void *)a;
}
void _aligned_free(void *p) { if (p) free(((void **)p)[-1]); }

/* ---------------------------------------------------------------------------------------------- UTF-8 <-> UTF-16 */
static WCHAR *wide(const char *s) {                                  /* malloc'd; 0 on failure */
    int n = MultiByteToWideChar(65001, 0, s, -1, 0, 0);
    if (n <= 0) { ERRNO = 22; return 0; }
    WCHAR *w = (WCHAR *)malloc(sizeof(WCHAR) * (size_t)n);
    if (w) MultiByteToWideChar(65001, 0, s, -1, w, n);
    return w;
}
static char *narrow(const WCHAR *w, int wn) {                        /* wn -1: to the terminator; malloc'd */
    int n = WideCharToMultiByte(65001, 0, w, wn, 0, 0, 0, 0);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return 0;
    WideCharToMultiByte(65001, 0, w, wn, s, n, 0, 0);
    s[n] = 0;
    return s;
}

/* ---------------------------------------------------------------------------------------------- the start */
static int argc_v;
static char **argv_v;
char **_environ_v;
int *__p___argc(void) { return &argc_v; }
char ***__p___argv(void) { return &argv_v; }
char ***__p__environ(void) { return &_environ_v; }
void _set_app_type(int t) { (void)t; if (errno_key == 0xFFFFFFFF) errno_key = TlsAlloc(); }
/* the command line into words as Windows' programs split it: spaces outside quotes, 2n backslashes before a quote
   give n and the quote opens or closes, 2n+1 give n and a quote */
int _configure_narrow_argv(int mode) {
    (void)mode;
    const WCHAR *c = GetCommandLineW();
    int cap = 8, n = 0;
    char **v = (char **)malloc(sizeof(char *) * (size_t)cap);
    WCHAR *word = (WCHAR *)malloc(sizeof(WCHAR) * (32768 + 1));
    int first = 1;
    while (*c) {
        while (*c == ' ' || *c == '\t') c++;
        if (!*c) break;
        int k = 0, q = 0;
        if (first) {                                                 /* the program's name: quotes only */
            if (*c == '"') { c++; while (*c && *c != '"') word[k++] = *c++; if (*c) c++; }
            else while (*c && *c != ' ' && *c != '\t') word[k++] = *c++;
            first = 0;
        } else {
            for (;;) {
                if (!*c || (!q && (*c == ' ' || *c == '\t'))) break;
                if (*c == '\\') {
                    int b = 0; while (*c == '\\') { b++; c++; }
                    if (*c == '"') { for (int j = 0; j < b / 2; j++) word[k++] = '\\'; if (b & 1) { word[k++] = '"'; c++; } }
                    else for (int j = 0; j < b; j++) word[k++] = '\\';
                    continue;
                }
                if (*c == '"') {
                    if (q && c[1] == '"') { word[k++] = '"'; c += 2; continue; }   /* "" inside quotes: a quote */
                    q = !q; c++; continue;
                }
                word[k++] = *c++;
            }
        }
        if (n + 2 > cap) { cap *= 2; v = (char **)realloc(v, sizeof(char *) * (size_t)cap); }
        v[n++] = narrow(word, k);
    }
    free(word);
    v[n] = 0;
    argc_v = n; argv_v = v;
    return 0;
}
int _initialize_narrow_environment(void) {
    WCHAR *env = GetEnvironmentStringsW(), *e = env;
    int n = 0;
    for (WCHAR *p = env; *p; ) { while (*p) p++; p++; n++; }
    char **v = (char **)malloc(sizeof(char *) * (size_t)(n + 1));
    int k = 0;
    while (*e) {
        int len = 0; while (e[len]) len++;
        if (e[0] != '=') v[k++] = narrow(e, len);                    /* (=C:=C:\dir: the drives' folders, hidden) */
        e += len + 1;
    }
    v[k] = 0;
    FreeEnvironmentStringsW(env);
    _environ_v = v;
    return 0;
}
char *getenv(const char *name) {
    size_t n = strlen(name);
    if (!_environ_v) return 0;
    for (char **e = _environ_v; *e; e++) {
        size_t j = 0;
        while (j < n && (*e)[j] && tolower((unsigned char)(*e)[j]) == tolower((unsigned char)name[j])) j++;   /* (Windows: any case) */
        if (j == n && (*e)[n] == '=') return *e + n + 1;
    }
    return 0;
}
static volatile int env_lock;
int _putenv_s(const char *name, const char *value) {
    size_t n = strlen(name), m = strlen(value);
    if (!n || strchr(name, '=')) { ERRNO = 22; return 22; }
    char *entry = (char *)malloc(n + m + 2);
    if (!entry) return 12;
    memcpy(entry, name, n); entry[n] = '='; memcpy(entry + n + 1, value, m + 1);
    __lock(&env_lock);
    int cnt = 0; while (_environ_v && _environ_v[cnt]) cnt++;
    int at = -1;
    for (int k = 0; k < cnt; k++) {
        size_t j = 0;
        while (j < n && tolower((unsigned char)_environ_v[k][j]) == tolower((unsigned char)name[j])) j++;
        if (j == n && _environ_v[k][n] == '=') { at = k; break; }
    }
    if (!m) {                                                        /* "": the variable goes */
        if (at >= 0) { for (int k = at; k < cnt; k++) _environ_v[k] = _environ_v[k + 1]; }
        free(entry);
    } else if (at >= 0) _environ_v[at] = entry;
    else {
        char **nv = (char **)realloc(_environ_v, sizeof(char *) * (size_t)(cnt + 2));
        if (!nv) { __unlock(&env_lock); free(entry); return 12; }
        nv[cnt] = entry; nv[cnt + 1] = 0; _environ_v = nv;
    }
    __unlock(&env_lock);
    WCHAR *wn = wide(name), *wv = m ? wide(value) : 0;               /* (the processes it starts see it too) */
    if (wn) SetEnvironmentVariableW(wn, wv);
    free(wn); free(wv);
    return 0;
}

/* ---------------------------------------------------------------------------------------------- exit */
static void (*at_fns[256])(void);
static int at_n;
static volatile int at_lock;
int _crt_atexit(void (*f)(void)) {
    __lock(&at_lock);
    if (at_n >= 256) { __unlock(&at_lock); return -1; }
    at_fns[at_n++] = f;
    __unlock(&at_lock);
    return 0;
}
int __cxa_atexit(void (*f)(void *), void *arg, void *dso) { (void)arg; (void)dso; return _crt_atexit((void (*)(void))f); }
static void flush_all(void);
void _exit(int code) { ExitProcess((unsigned)code); }
void _Exit(int code) { ExitProcess((unsigned)code); }
void exit(int code) {
    while (at_n > 0) { at_n--; at_fns[at_n](); }
    flush_all();
    ExitProcess((unsigned)code);
}
void abort(void) {
    flush_all();
    TerminateProcess(GetCurrentProcess(), 3);                        /* (UCRT's code) */
    ExitProcess(3);
}
typedef void (*sig_fn)(int);
static sig_fn sig_int;
static BOOL on_ctrl(DWORD ev) {
    if ((ev == 0 || ev == 1) && sig_int && sig_int != (sig_fn)1) { sig_int(2); return 1; }   /* CTRL_C / CTRL_BREAK */
    return sig_int == (sig_fn)1;                                     /* SIG_IGN: ignored */
}
sig_fn signal(int s, sig_fn f) {
    if (s == 2 || s == 21) {                                         /* SIGINT, SIGBREAK: over the console */
        sig_fn old = sig_int; sig_int = f;
        SetConsoleCtrlHandler(on_ctrl, f != 0);
        return old;
    }
    return 0;                                                        /* (the others: SIG_DFL, as they stay) */
}
int raise(int s) { if (s == 2 && sig_int && sig_int != (sig_fn)1) { sig_int(2); return 0; } if (s == 22) abort(); return 0; }

/* ---------------------------------------------------------------------------------------------- streams */
enum { F_READ = 1, F_WRITE = 2, F_APPEND = 4, F_TEXT = 8, F_EOF = 16, F_ERR = 32, F_CONSOLE = 64, F_OWN_BUF = 128 };
typedef struct _ANX_FILE {
    HANDLE h;
    int flags, mode;                          /* mode: _IOFBF 0, _IOLBF 0x40, _IONBF 4 (UCRT's values) */
    unsigned char *buf;
    size_t cap, len, pos;                     /* writing: len bytes waiting; reading: bytes pos..len not taken */
    int last;                                 /* 'r' or 'w': what the buffer holds */
    int ungot;                                /* a character from ungetc, or -1 */
    int cr;                                   /* text reading: a '\r' held back at the end of the buffer */
    volatile int lock;
    struct _ANX_FILE *next;
} FILE;
static FILE std_files[3];
static FILE *files;
static volatile int files_lock;
static int std_ready;
static void std_init(void) {
    if (std_ready) return;
    for (int k = 0; k < 3; k++) {
        FILE *f = &std_files[k];
        f->h = GetStdHandle((DWORD)(-10 - k));
        f->flags = (k == 0 ? F_READ : F_WRITE) | F_TEXT;
        f->ungot = -1;
        DWORD m;
        if (f->h && f->h != INVALID_HANDLE && GetFileType(f->h) == 2 && GetConsoleMode(f->h, &m)) f->flags |= F_CONSOLE;
        f->mode = k == 2 ? 4 : (f->flags & F_CONSOLE) ? 0x40 : 0;
    }
    std_ready = 1;
}
FILE *__acrt_iob_func(unsigned k) { std_init(); return &std_files[k < 3 ? k : 2]; }
static int os_write(FILE *f, const unsigned char *p, size_t n) {
    while (n) {
        DWORD w = 0, k = n > (1u << 30) ? (1u << 30) : (DWORD)n;
        if (!WriteFile(f->h, p, k, &w, 0) || (w == 0 && k)) { f->flags |= F_ERR; fail(); return -1; }
        p += w; n -= w;
    }
    return 0;
}
static int flush_locked(FILE *f) {
    if (f->last == 'w' && f->len) {
        int r = os_write(f, f->buf, f->len);
        f->len = 0;
        if (r) return -1;
    }
    if (f->last == 'r') {                                            /* the handle back to where the reader is */
        long long back = (long long)(f->len - f->pos) + (f->ungot >= 0) + f->cr;
        if (back && GetFileType(f->h) == 1) SetFilePointerEx(f->h, -back, 0, 1);
        f->len = f->pos = 0; f->ungot = -1; f->cr = 0;
    }
    f->last = 0;
    return 0;
}
static int ensure_buf(FILE *f) {
    if (f->buf) return 0;
    f->cap = 8192;
    f->buf = (unsigned char *)malloc(f->cap);
    if (!f->buf) return -1;
    f->flags |= F_OWN_BUF;
    return 0;
}
int fflush(FILE *f) {
    if (!f) { flush_all(); return 0; }
    __lock(&f->lock); int r = flush_locked(f); __unlock(&f->lock);
    return r ? -1 : 0;
}
static void flush_all(void) {
    if (std_ready) { fflush(&std_files[1]); fflush(&std_files[2]); }
    __lock(&files_lock);
    for (FILE *f = files; f; f = f->next) fflush(f);
    __unlock(&files_lock);
}
static size_t put_locked(FILE *f, const unsigned char *p, size_t n) {
    if (!(f->flags & F_WRITE)) { f->flags |= F_ERR; ERRNO = 9; return 0; }
    if (f->last == 'r') flush_locked(f);
    if (f->flags & F_APPEND && f->last != 'w') SetFilePointerEx(f->h, 0, 0, 2);
    f->last = 'w';
    if (f->mode == 4 && !(f->flags & F_TEXT)) {                      /* unbuffered, binary: straight out */
        return os_write(f, p, n) ? 0 : n;
    }
    if (ensure_buf(f)) return 0;
    size_t done = 0;
    for (size_t k = 0; k < n; k++) {
        unsigned char c = p[k];
        if (f->len + 2 > f->cap && flush_locked(f)) return done;
        f->last = 'w';
        if (c == '\n' && (f->flags & F_TEXT)) f->buf[f->len++] = '\r';
        f->buf[f->len++] = c;
        done++;
        if (c == '\n' && f->mode == 0x40 && flush_locked(f)) return done;
    }
    if (f->mode == 4 && flush_locked(f)) return done;
    return done;
}
size_t fwrite(const void *p, size_t sz, size_t cnt, FILE *f) {
    if (!sz || !cnt) return 0;
    __lock(&f->lock); size_t r = put_locked(f, (const unsigned char *)p, sz * cnt); __unlock(&f->lock);
    return r / sz;
}
int fputc(int c, FILE *f) { unsigned char b = (unsigned char)c; return fwrite(&b, 1, 1, f) == 1 ? b : -1; }
int fputs(const char *s, FILE *f) { size_t n = strlen(s); return fwrite(s, 1, n, f) == n ? 0 : -1; }
int puts(const char *s) { FILE *o = __acrt_iob_func(1); return fputs(s, o) < 0 || fputc('\n', o) < 0 ? -1 : 0; }
int putchar(int c) { return fputc(c, __acrt_iob_func(1)); }
static int fill(FILE *f) {                                           /* more bytes into the buffer: 0 at the end */
    if (f->last == 'w') flush_locked(f);
    f->last = 'r';
    if (ensure_buf(f)) return 0;
    size_t keep = 0;
    if (f->cr) { f->buf[0] = '\r'; keep = 1; f->cr = 0; }
    if (f == &std_files[0]) { fflush(&std_files[1]); }               /* (a prompt shows before input is read) */
    DWORD r = 0;
    if (!ReadFile(f->h, f->buf + keep, (DWORD)(f->cap - keep), &r, 0)) {
        DWORD e = GetLastError();
        if (e != 109) { f->flags |= F_ERR; ERRNO = win_errno(e); }   /* (ERROR_BROKEN_PIPE: the end) */
        r = 0;
    }
    f->pos = 0; f->len = keep + r;
    if (f->flags & F_TEXT) {                                         /* "\r\n" as "\n"; a last '\r' waits for more */
        size_t w = 0;
        for (size_t k = 0; k < f->len; k++) {
            if (f->buf[k] == '\r') {
                if (k + 1 == f->len && r) { f->cr = 1; break; }
                if (k + 1 < f->len && f->buf[k + 1] == '\n') continue;
            }
            f->buf[w++] = f->buf[k];
        }
        f->len = w;
        if (!w && f->cr) return fill(f);
    }
    return f->len > 0;
}
static int getc_locked(FILE *f) {
    if (!(f->flags & F_READ)) { f->flags |= F_ERR; ERRNO = 9; return -1; }
    if (f->ungot >= 0) { int c = f->ungot; f->ungot = -1; return c; }
    if (f->last != 'r' || f->pos >= f->len) {
        if (!fill(f)) { f->flags |= F_EOF; return -1; }
    }
    return f->buf[f->pos++];
}
int fgetc(FILE *f) { __lock(&f->lock); int c = getc_locked(f); __unlock(&f->lock); return c; }
int getc(FILE *f) { return fgetc(f); }
int getchar(void) { return fgetc(__acrt_iob_func(0)); }
int ungetc(int c, FILE *f) { if (c < 0) return -1; __lock(&f->lock); f->ungot = c & 255; f->flags &= ~F_EOF; __unlock(&f->lock); return c & 255; }
size_t fread(void *p, size_t sz, size_t cnt, FILE *f) {
    if (!sz || !cnt) return 0;
    unsigned char *d = (unsigned char *)p; size_t n = sz * cnt, k = 0;
    __lock(&f->lock);
    while (k < n) {
        if (f->ungot >= 0) { d[k++] = (unsigned char)f->ungot; f->ungot = -1; continue; }
        if (f->last != 'r' || f->pos >= f->len) { if (!fill(f)) { f->flags |= F_EOF; break; } }
        size_t m = f->len - f->pos; if (m > n - k) m = n - k;
        memcpy(d + k, f->buf + f->pos, m); f->pos += m; k += m;
    }
    __unlock(&f->lock);
    return k / sz;
}
char *fgets(char *s, int n, FILE *f) {
    if (n <= 0) return 0;
    int k = 0;
    __lock(&f->lock);
    while (k < n - 1) { int c = getc_locked(f); if (c < 0) break; s[k++] = (char)c; if (c == '\n') break; }
    __unlock(&f->lock);
    if (!k) return 0;
    s[k] = 0;
    return s;
}
int feof(FILE *f) { return (f->flags & F_EOF) != 0; }
int ferror(FILE *f) { return (f->flags & F_ERR) != 0; }
void clearerr(FILE *f) { f->flags &= ~(F_EOF | F_ERR); }
static FILE *new_file(HANDLE h, int flags) {
    FILE *f = (FILE *)calloc(1, sizeof(FILE));
    if (!f) return 0;
    f->h = h; f->flags = flags; f->ungot = -1;
    __lock(&files_lock); f->next = files; files = f; __unlock(&files_lock);
    return f;
}
FILE *fopen(const char *path, const char *mode) {
    int flags = F_TEXT; DWORD access = 0, disp = 0;
    const char *m = mode;
    if (*m == 'r') { flags |= F_READ; access = 0x80000000; disp = 3; }            /* GENERIC_READ, OPEN_EXISTING */
    else if (*m == 'w') { flags |= F_WRITE; access = 0x40000000; disp = 2; }      /* GENERIC_WRITE, CREATE_ALWAYS */
    else if (*m == 'a') { flags |= F_WRITE | F_APPEND; access = 0x40000000; disp = 4; }   /* OPEN_ALWAYS */
    else { ERRNO = 22; return 0; }
    for (m++; *m; m++) {
        if (*m == '+') { flags |= F_READ | F_WRITE; access = 0xC0000000; }
        else if (*m == 'b') flags &= ~F_TEXT;
        else if (*m == 't') flags |= F_TEXT;
        else if (*m == 'x' && disp == 2) disp = 1;                                  /* CREATE_NEW */
    }
    WCHAR *w = wide(path);
    if (!w) return 0;
    HANDLE h = CreateFileW(w, access, 7, 0, disp, 0x80, 0);                        /* any sharing, NORMAL */
    free(w);
    if (h == INVALID_HANDLE) { fail(); return 0; }
    FILE *f = new_file(h, flags);
    if (!f) CloseHandle(h);
    return f;
}
int fclose(FILE *f) {
    if (!f) return -1;
    int r = fflush(f);
    if (f >= std_files && f < std_files + 3) return r;
    __lock(&files_lock);
    for (FILE **pp = &files; *pp; pp = &(*pp)->next) if (*pp == f) { *pp = f->next; break; }
    __unlock(&files_lock);
    if (!CloseHandle(f->h)) r = -1;
    if (f->flags & F_OWN_BUF) free(f->buf);
    free(f);
    return r;
}
int fseek(FILE *f, long off, int whence) {
    __lock(&f->lock);
    long long at = off;
    if (whence == 1 && f->last == 'r') at -= (long long)(f->len - f->pos) + (f->ungot >= 0);
    int r = 0;
    if (f->last == 'w') r = flush_locked(f);
    f->last = 0; f->len = f->pos = 0; f->ungot = -1; f->cr = 0;
    if (!r && !SetFilePointerEx(f->h, at, 0, (DWORD)whence)) r = fail();
    if (!r) f->flags &= ~F_EOF;
    __unlock(&f->lock);
    return r ? -1 : 0;
}
long ftell(FILE *f) {
    __lock(&f->lock);
    long long now = 0;
    if (!SetFilePointerEx(f->h, 0, &now, 1)) { __unlock(&f->lock); fail(); return -1; }
    if (f->last == 'r') now -= (long long)(f->len - f->pos) + (f->ungot >= 0) + f->cr;
    if (f->last == 'w') now += (long long)f->len;
    __unlock(&f->lock);
    if (now > 2147483647LL) { ERRNO = 22; return -1; }               /* (long is 32 bits on Windows) */
    return (long)now;
}
void rewind(FILE *f) { fseek(f, 0, 0); f->flags &= ~F_ERR; }
int setvbuf(FILE *f, char *buf, int mode, size_t size) {
    __lock(&f->lock);
    flush_locked(f);
    if (mode != 0 && mode != 0x40 && mode != 4) { __unlock(&f->lock); return -1; }
    f->mode = mode;
    if (buf && size >= 2) { if (f->flags & F_OWN_BUF) free(f->buf); f->buf = (unsigned char *)buf; f->cap = size; f->flags &= ~F_OWN_BUF; }
    __unlock(&f->lock);
    return 0;
}
int fileno(FILE *f) { return f >= std_files && f < std_files + 3 ? (int)(f - std_files) : 3; }
FILE *tmpfile(void) {
    WCHAR dir[300], name[300];
    static const WCHAR pre[] = {'a', 'p', 's', 'i', 0};
    if (!GetTempPathW(300, dir) || !GetTempFileNameW(dir, pre, 0, name)) { fail(); return 0; }
    HANDLE h = CreateFileW(name, 0xC0000000, 0, 0, 2, 0x04000100, 0);  /* TEMPORARY | DELETE_ON_CLOSE */
    if (h == INVALID_HANDLE) { fail(); return 0; }
    return new_file(h, F_READ | F_WRITE);
}
int remove(const char *path) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    int r = DeleteFileW(w) ? 0 : fail();
    free(w);
    return r;
}

/* scanf: %d %i %u %o %x %X %c %s %[ %n %f %e %g %a %p %%, width, *, hh h l ll j z t L */
typedef struct { const unsigned char *s; size_t left; FILE *f; int taken; } Src;
static int sget(Src *r) {
    if (r->f) { int c = getc_locked(r->f); if (c >= 0) r->taken++; return c; }
    if (!r->left || !*r->s) return -1;
    r->left--; r->taken++;
    return *r->s++;
}
static void sunget(Src *r, int c) {
    if (c < 0) return;
    r->taken--;
    if (r->f) { r->f->ungot = c; return; }
    r->s--; r->left++;
}
static int is_space(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static int vscan(Src *r, const char *fmt, va_list ap) {
    int got = 0, any = 0;
    for (const unsigned char *p = (const unsigned char *)fmt; *p; p++) {
        if (is_space(*p)) { int c; do c = sget(r); while (is_space(c)); sunget(r, c); continue; }
        if (*p != '%' || p[1] == '%') {
            if (*p == '%') p++;
            int c = sget(r);
            if (c != *p) { sunget(r, c); return c < 0 && !any ? -1 : got; }
            continue;
        }
        p++;
        int skip = 0, width = 0, size = 0;                           /* size: -2 hh, -1 h, 1 l, 2 ll / j / z / t / L */
        if (*p == '*') { skip = 1; p++; }
        while (*p >= '0' && *p <= '9') width = width * 10 + (*p++ - '0');
        for (;;) {
            if (*p == 'h') size = size == -1 ? -2 : -1;
            else if (*p == 'l') size = size == 1 ? 2 : 1;
            else if (*p == 'j' || *p == 'z' || *p == 't' || *p == 'L' || *p == 'q') size = 2;
            else if (*p == 'I' && p[1] == '6' && p[2] == '4') { size = 2; p += 2; }
            else break;
            p++;
        }
        int conv = *p;
        if (!conv) break;
        if (conv == 'n') { if (!skip) { int *d = va_arg(ap, int *); *d = r->taken; } continue; }
        if (conv != 'c' && conv != '[') { int c; do c = sget(r); while (is_space(c)); sunget(r, c); }
        if (!width) width = conv == 'c' ? 1 : 1 << 30;
        char tmp[512]; int k = 0;
        if (conv == 'c' || conv == 's' || conv == '[') {
            unsigned char set[256]; int neg = 0;
            if (conv == '[') {
                p++;
                if (*p == '^') { neg = 1; p++; }
                memset(set, 0, sizeof set);
                if (*p == ']') { set[']'] = 1; p++; }
                for (; *p && *p != ']'; p++) {
                    if (p[1] == '-' && p[2] && p[2] != ']') { for (int c = p[0]; c <= p[2]; c++) set[c] = 1; p += 2; }
                    else set[*p] = 1;
                }
            }
            char *d = skip ? 0 : va_arg(ap, char *);
            int n = 0;
            while (n < width) {
                int c = sget(r);
                if (c < 0) break;
                if ((conv == 's' && is_space(c)) || (conv == '[' && (set[c] != 0) == neg)) { sunget(r, c); break; }
                if (d) d[n] = (char)c;
                n++;
            }
            if (!n) return any ? got : -1;
            if (d && conv != 'c') d[n] = 0;
            any = 1;
            if (!skip) got++;
            continue;
        }
        /* numbers: the longest prefix that reads as one, then strtod / strtoll on it */
        int fl = conv == 'f' || conv == 'e' || conv == 'g' || conv == 'a' || conv == 'E' || conv == 'G' || conv == 'F';
        int base = conv == 'd' || conv == 'u' ? 10 : conv == 'o' ? 8 : conv == 'x' || conv == 'X' || conv == 'p' ? 16 : 0;
        int c = sget(r);
        if ((c == '+' || c == '-') && k < width) { tmp[k++] = (char)c; c = sget(r); }
        if (fl) {
            int digits = 0, dot = 0, exp = 0;
            while (c >= 0 && k < width && k < 500) {
                if (c >= '0' && c <= '9') digits = 1;
                else if (c == '.' && !dot && !exp) dot = 1;
                else if ((c == 'e' || c == 'E') && digits && !exp) { exp = 1; tmp[k++] = (char)c; c = sget(r); if (c == '+' || c == '-') { tmp[k++] = (char)c; c = sget(r); } continue; }
                else if ((c | 32) == 'i' || (c | 32) == 'n' || (c | 32) == 'a' || (c | 32) == 'f' || (c | 32) == 't' || (c | 32) == 'y') { if (digits) break; }
                else break;
                tmp[k++] = (char)c; c = sget(r);
            }
        } else {
            if (c == '0' && k < width) {
                tmp[k++] = (char)c; c = sget(r);
                if ((c == 'x' || c == 'X') && (base == 16 || base == 0) && k < width) { tmp[k++] = (char)c; c = sget(r); if (!base) base = 16; }
                else if (!base) base = 8;
            }
            if (!base) base = 10;
            while (c >= 0 && k < width && k < 500) {
                int v = c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'z' ? (c | 32) - 'a' + 10 : 99;
                if (v >= base) break;
                tmp[k++] = (char)c; c = sget(r);
            }
        }
        sunget(r, c);
        tmp[k] = 0;
        char *end;
        if (fl) {
            double v = strtod(tmp, &end);
            if (end == tmp) return any ? got : -1;
            if (!skip) { if (size >= 1) *va_arg(ap, double *) = v; else *va_arg(ap, float *) = (float)v; got++; }
        } else {
            unsigned long long v = (conv == 'd' || conv == 'i') ? (unsigned long long)strtoll(tmp, &end, base) : strtoull(tmp, &end, base);
            if (end == tmp) return any ? got : -1;
            if (!skip) {
                if (conv == 'p') *va_arg(ap, void **) = (void *)(uintptr_t)v;
                else if (size == -2) *va_arg(ap, char *) = (char)v;
                else if (size == -1) *va_arg(ap, short *) = (short)v;
                else if (size == 2) *va_arg(ap, long long *) = (long long)v;
                else if (size == 1) *va_arg(ap, long *) = (long)v;
                else *va_arg(ap, int *) = (int)v;
                got++;
            }
        }
        any = 1;
    }
    return got;
}
int __stdio_common_vsscanf(unsigned long long opts, const char *s, size_t n, const char *fmt, void *loc, va_list ap) {
    (void)opts; (void)loc;
    Src r = {(const unsigned char *)s, n, 0, 0};
    return vscan(&r, fmt, ap);
}
int __stdio_common_vfscanf(unsigned long long opts, FILE *f, const char *fmt, void *loc, va_list ap) {
    (void)opts; (void)loc;
    __lock(&f->lock);
    Src r = {0, 0, f, 0};
    int n = vscan(&r, fmt, ap);
    __unlock(&f->lock);
    return n;
}

/* ---------------------------------------------------------------------------------------------- files */
struct _stat64 { unsigned int st_dev; unsigned short st_ino, st_mode; short st_nlink, st_uid, st_gid; unsigned int st_rdev;
                 long long st_size; long long st_atime, st_mtime, st_ctime; };
static long long ft_unix(WFT t) { long long v = (long long)(((unsigned long long)t.hi << 32) | t.lo); return v / 10000000 - 11644473600LL; }
static int ends_ci(const char *s, const char *e) {
    size_t n = strlen(s), m = strlen(e);
    if (n < m) return 0;
    for (size_t k = 0; k < m; k++) if (tolower((unsigned char)s[n - m + k]) != e[k]) return 0;
    return 1;
}
int _stat64(const char *path, struct _stat64 *st) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    WFAD a;
    BOOL ok = GetFileAttributesExW(w, 0, &a);
    free(w);
    if (!ok) return fail();
    memset(st, 0, sizeof *st);
    unsigned short mode = (a.attr & 0x10) ? 0x4000 | 0x40 : 0x8000;  /* _S_IFDIR (and searchable) / _S_IFREG */
    mode |= 0x100;                                                   /* _S_IREAD */
    if (!(a.attr & 1)) mode |= 0x80;                                 /* _S_IWRITE unless read-only */
    if (!(a.attr & 0x10) && (ends_ci(path, ".exe") || ends_ci(path, ".bat") || ends_ci(path, ".cmd") || ends_ci(path, ".com"))) mode |= 0x40;
    mode |= (mode & 0x1C0) >> 3 | (mode & 0x1C0) >> 6;               /* (as UCRT: the same for group and others) */
    st->st_mode = mode; st->st_nlink = 1;
    st->st_size = (a.attr & 0x10) ? 0 : (long long)(((unsigned long long)a.size_hi << 32) | a.size_lo);
    st->st_atime = ft_unix(a.accessed); st->st_mtime = ft_unix(a.written); st->st_ctime = ft_unix(a.created);
    if (path[0] && path[1] == ':') { int d = tolower((unsigned char)path[0]); if (d >= 'a' && d <= 'z') st->st_dev = st->st_rdev = (unsigned)(d - 'a'); }
    return 0;
}
int _access(const char *path, int mode) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    DWORD a = GetFileAttributesW(w);
    free(w);
    if (a == 0xFFFFFFFF) return fail();
    if ((mode & 2) && (a & 1) && !(a & 0x10)) { ERRNO = 13; return -1; }
    return 0;
}
int _chmod(const char *path, int mode) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    DWORD a = GetFileAttributesW(w);
    int r;
    if (a == 0xFFFFFFFF) r = fail();
    else r = SetFileAttributesW(w, (mode & 0x80) ? a & ~1ul : a | 1) ? 0 : fail();
    free(w);
    return r;
}
int _mkdir(const char *path) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    int r = CreateDirectoryW(w, 0) ? 0 : fail();
    free(w);
    return r;
}
int _rmdir(const char *path) {
    WCHAR *w = wide(path);
    if (!w) return -1;
    int r = RemoveDirectoryW(w) ? 0 : fail();
    free(w);
    return r;
}
static char *into(char *buf, size_t n, char *s) {                    /* s (malloc'd) into buf of n, or s itself */
    if (!s) return 0;
    if (!buf) return s;
    size_t k = strlen(s);
    if (k + 1 > n) { free(s); ERRNO = 34; return 0; }
    memcpy(buf, s, k + 1); free(s);
    return buf;
}
/* (the 64 KB buffers on the heap: these run on a generator's small stack too, reporting an error) */
char *_getcwd(char *buf, int n) {
    WCHAR *w = (WCHAR *)malloc(sizeof(WCHAR) * 32768);
    if (!w) return 0;
    DWORD k = GetCurrentDirectoryW(32768, w);
    if (!k || k >= 32768) { fail(); free(w); return 0; }
    char *r = into(buf, (size_t)n, narrow(w, (int)k));
    free(w);
    return r;
}
char *_fullpath(char *buf, const char *path, size_t n) {
    WCHAR *w = wide(path ? path : ".");
    if (!w) return 0;
    WCHAR *out = (WCHAR *)malloc(sizeof(WCHAR) * 32768);
    if (!out) { free(w); return 0; }
    DWORD k = GetFullPathNameW(w, 32768, out, 0);
    free(w);
    if (!k || k >= 32768) { fail(); free(out); return 0; }
    char *r = into(buf, buf ? n : 0, narrow(out, (int)k));
    free(out);
    return r;
}
int _isatty(int fd) {
    HANDLE h = fd >= 0 && fd < 3 ? GetStdHandle((DWORD)(-10 - fd)) : 0;
    return h && h != INVALID_HANDLE && GetFileType(h) == 2;          /* FILE_TYPE_CHAR */
}

/* ---------------------------------------------------------------------------------------------- strings, numbers */
char *_strdup(const char *s) { size_t n = strlen(s) + 1; char *d = (char *)malloc(n); if (d) memcpy(d, s, n); return d; }
int _stricmp(const char *a, const char *b) {
    for (;; a++, b++) { int x = tolower((unsigned char)*a), y = tolower((unsigned char)*b); if (x != y || !x) return x - y; }
}
int _strnicmp(const char *a, const char *b, size_t n) {
    for (; n; n--, a++, b++) { int x = tolower((unsigned char)*a), y = tolower((unsigned char)*b); if (x != y || !x) return x - y; }
    return 0;
}
long long _strtoi64(const char *s, char **e, int b) { return strtoll(s, e, b); }
unsigned long long _strtoui64(const char *s, char **e, int b) { return strtoull(s, e, b); }

/* ---------------------------------------------------------------------------------------------- time (time.c) */
struct tm;
struct tm *gmtime_r(const long long *, struct tm *); struct tm *localtime_r(const long long *, struct tm *);
int _gmtime64_s(struct tm *tm, const long long *t) { if (!tm || !t) return 22; return gmtime_r(t, tm) ? 0 : 22; }
int _localtime64_s(struct tm *tm, const long long *t) { if (!tm || !t) return 22; return localtime_r(t, tm) ? 0 : 22; }
#endif
