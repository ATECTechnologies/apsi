/* Apsi's C library: the program's start (argc, argv, the environment, the auxiliary vector, the main thread's
   thread-local block), exit and atexit, errno, the environment's variables. */
#include "sys.h"

char **environ;
size_t __page_size = 4096;
unsigned long __auxv[64];
static const unsigned char *tls_image;    /* PT_TLS: the template's bytes, their count, the block's size and alignment */
static size_t tls_filesz, tls_memsz, tls_align = 16;
static size_t tls_block;                  /* the block's size, rounded to its alignment (the thread pointer follows) */

int main(int, char **, char **);
void exit(int) __attribute__((noreturn));
void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);
void __vdso_init(void);
void __stdio_init(void);

/* a thread's block: [TLS copy][descriptor] in one mapping; the descriptor is at the thread pointer */
void *__tls_new(size_t *size, __athread **desc) {
    size_t need = tls_block + sizeof(__athread);
    need = (need + __page_size - 1) / __page_size * __page_size;
    long p = __sc6(SYS_mmap, 0, need, 3, 0x22, -1, 0);             /* PROT_READ|WRITE, MAP_PRIVATE|ANONYMOUS */
    if ((unsigned long)p > (unsigned long)-4096) return 0;
    unsigned char *b = (unsigned char *)p;
    if (tls_filesz) memcpy(b, tls_image, tls_filesz);              /* (the rest: zeros from the kernel) */
    __athread *t = (__athread *)(b + tls_block);
    t->self = t;
    *size = need;
    *desc = t;
    return b;
}

static int tid_main;
void __apsi_start(long *sp) {
    int argc = (int)sp[0];
    char **argv = (char **)(sp + 1);
    environ = argv + argc + 1;
    char **e = environ;
    while (*e) e++;
    unsigned long *av = (unsigned long *)(e + 1);
    for (; av[0]; av += 2)
        if (av[0] < 64) __auxv[av[0]] = av[1];
    if (__auxv[6]) __page_size = __auxv[6];                        /* AT_PAGESZ */
    const unsigned char *ph = (const unsigned char *)__auxv[3];    /* AT_PHDR, AT_PHENT, AT_PHNUM */
    size_t phent = __auxv[4] ? __auxv[4] : 56;
    for (unsigned long k = 0; ph && k < __auxv[5]; k++) {
        const unsigned char *h = ph + k * phent;
        if (*(const unsigned int *)h == 7) {                       /* PT_TLS */
            tls_image = (const unsigned char *)*(const unsigned long *)(h + 16);
            tls_filesz = *(const unsigned long *)(h + 32);
            tls_memsz = *(const unsigned long *)(h + 40);
            tls_align = *(const unsigned long *)(h + 48);
            if (tls_align < 16) tls_align = 16;
        }
    }
    tls_block = (tls_memsz + tls_align - 1) / tls_align * tls_align;
    size_t sz; __athread *t;
    void *map = __tls_new(&sz, &t);
    if (!map) __sc1(SYS_exit_group, 127);
    t->map = 0; t->tls_map = 0;                                    /* (the main thread's: never unmapped) */
    __sc2(SYS_arch_prctl, 0x1002, t);                              /* ARCH_SET_FS */
    t->tid = (int)__sc0(SYS_gettid);
    tid_main = t->tid;
    __vdso_init();
    __stdio_init();
    exit(main(argc, argv, environ));
}

int *__errno_location(void) { return &__self()->errno_v; }

/* ---- exit */
typedef struct { void (*f)(void *); void *arg; } AtExit;
static AtExit at_fns[256];
static int at_n;
static volatile int at_lock;
int __cxa_atexit(void (*f)(void *), void *arg, void *dso) {
    (void)dso;
    __lock(&at_lock);
    if (at_n >= 256) { __unlock(&at_lock); return -1; }
    at_fns[at_n].f = f; at_fns[at_n].arg = arg; at_n++;
    __unlock(&at_lock);
    return 0;
}
/* (atexit: anx_support.c's, over __cxa_atexit) */
void _exit(int code) { for (;;) __sc1(SYS_exit_group, code); }
void _Exit(int code) { _exit(code); }
void exit(int code) {
    while (at_n > 0) { at_n--; at_fns[at_n].f(at_fns[at_n].arg); }
    __stdio_flush_all();
    _exit(code);
}
void abort(void) {
    __stdio_flush_all();
    unsigned long m = 1UL << 5;                                    /* SIGABRT (6) unblocked */
    __sc4(SYS_rt_sigprocmask, 1, &m, 0, 8);                        /* SIG_UNBLOCK */
    __sc3(SYS_tgkill, __sc0(SYS_getpid), __sc0(SYS_gettid), 6);
    struct { void *h; unsigned long flags; void *r; unsigned long mask; } dfl = {0, 0, 0, 0};
    __sc4(SYS_rt_sigaction, 6, &dfl, 0, 8);                        /* (a handler returned: the default, again) */
    __sc3(SYS_tgkill, __sc0(SYS_getpid), __sc0(SYS_gettid), 6);
    _exit(127);
}

/* ---- locks: a word, 0 free, 1 taken, 2 taken with waiters (futex) */
void __lock(volatile int *l) {
    int c = 0;
    if (__atomic_compare_exchange_n(l, &c, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    for (int spin = 0; spin < 100; spin++) {
        c = 0;
        if (*l == 0 && __atomic_compare_exchange_n(l, &c, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
        __builtin_anx_pause();
    }
    if (c != 2) c = __atomic_exchange_n(l, 2, __ATOMIC_ACQUIRE);
    while (c != 0) {
        __sc6(SYS_futex, l, 128, 2, 0, 0, 0);                     /* FUTEX_WAIT_PRIVATE */
        c = __atomic_exchange_n(l, 2, __ATOMIC_ACQUIRE);
    }
}
void __unlock(volatile int *l) {
    if (__atomic_exchange_n(l, 0, __ATOMIC_RELEASE) == 2)
        __sc6(SYS_futex, l, 129, 1, 0, 0, 0);                     /* FUTEX_WAKE_PRIVATE */
}

/* ---- the environment */
size_t strlen(const char *);
int strncmp(const char *, const char *, size_t);
void *malloc(size_t);
void free(void *);
char *getenv(const char *name) {
    size_t n = strlen(name);
    if (!environ) return 0;
    for (char **e = environ; *e; e++)
        if (!strncmp(*e, name, n) && (*e)[n] == '=') return *e + n + 1;
    return 0;
}
char *secure_getenv(const char *name) { return getenv(name); }
static char **own_env;                     /* environ when setenv made it (so it may be grown and freed) */
static int env_cap;
static volatile int env_lock;
static int env_count(void) { int n = 0; if (environ) while (environ[n]) n++; return n; }
static int env_put(char *entry, size_t n, int overwrite) {   /* entry: "NAME=value" (kept); n: NAME's length */
    int cnt = env_count();
    for (int k = 0; k < cnt; k++)
        if (!strncmp(environ[k], entry, n) && environ[k][n] == '=') {
            if (overwrite) environ[k] = entry; else free(entry);
            return 0;
        }
    if (environ != own_env || cnt + 2 > env_cap) {
        int cap = (cnt + 2) * 2;
        char **ne = (char **)malloc(sizeof(char *) * (size_t)cap);
        if (!ne) return -1;
        for (int k = 0; k < cnt; k++) ne[k] = environ[k];
        if (environ == own_env) free(own_env);
        environ = own_env = ne; env_cap = cap;
    }
    environ[cnt] = entry; environ[cnt + 1] = 0;
    return 0;
}
int setenv(const char *name, const char *value, int overwrite) {
    size_t n = strlen(name), m = strlen(value);
    if (!n) { *__errno_location() = 22; return -1; }
    for (size_t k = 0; k < n; k++) if (name[k] == '=') { *__errno_location() = 22; return -1; }
    char *e = (char *)malloc(n + m + 2);
    if (!e) return -1;
    memcpy(e, name, n); e[n] = '='; memcpy(e + n + 1, value, m + 1);
    __lock(&env_lock);
    int r = env_put(e, n, overwrite);
    __unlock(&env_lock);
    return r;
}
int putenv(char *s) {
    size_t n = 0; while (s[n] && s[n] != '=') n++;
    __lock(&env_lock);
    int r = env_put(s, n, 1);
    __unlock(&env_lock);
    return r;
}
int unsetenv(const char *name) {
    size_t n = strlen(name);
    __lock(&env_lock);
    if (environ) {
        int cnt = env_count(), w = 0;
        for (int k = 0; k < cnt; k++)
            if (!(!strncmp(environ[k], name, n) && environ[k][n] == '=')) environ[w++] = environ[k];
        environ[w] = 0;
    }
    __unlock(&env_lock);
    return 0;
}
int clearenv(void) { environ = 0; return 0; }
unsigned long getauxval(unsigned long t) { return t < 64 ? __auxv[t] : 0; }

/* ---- contexts (generators): getcontext / setcontext / swapcontext are machine code (apsi/anxld/startobj.py);
   makecontext sets a context's registers so that it starts fn on its own stack, and returns into uc_link */
#include <ucontext.h>
#include <stdarg.h>
void __anx_ctx_end(void);
void makecontext(ucontext_t *u, void (*fn)(void), int argc, ...) {
    unsigned long top = ((unsigned long)u->uc_stack.ss_sp + u->uc_stack.ss_size) & ~15UL;
    top -= 8;
    *(void **)top = (void *)__anx_ctx_end;                       /* fn's return address */
    u->gregs[0] = (long long)(unsigned long)u->uc_link;            /* rbx: kept across fn (a callee-saved register) */
    u->gregs[6] = (long long)top;                                  /* rsp */
    u->gregs[7] = (long long)(unsigned long)fn;                    /* rip */
    u->gregs[8] = 0;                                               /* rdi: fn's first argument */
    if (argc > 0) { va_list ap; va_start(ap, argc); u->gregs[8] = (long long)va_arg(ap, long); va_end(ap); }
}
