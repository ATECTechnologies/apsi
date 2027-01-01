/* Apsi's C library: threads (clone with their own TLS block), mutexes and condition variables (futexes), keys,
   once, scheduling, the processor count. */
#include "sys.h"
#include <pthread.h>

void *memset(void *, int, size_t);
void __malloc_thread_end(void);
long __anx_clone(unsigned long flags, void *stack, int *ptid, int *ctid, void *tls, int (*fn)(void *), void *arg);

static long futex(volatile int *a, int op, int v, const void *ts, int v3) {
    return __sc6(SYS_futex, a, op, v, ts, 0, v3);
}

/* ---- attributes: stack size and detach state in the opaque bytes */
typedef struct { size_t stack; int detach; void *stackaddr; size_t guard; } Attr;
int pthread_attr_init(pthread_attr_t *a) { memset(a, 0, sizeof *a); ((Attr *)a)->stack = 8u << 20; return 0; }
int pthread_attr_destroy(pthread_attr_t *a) { (void)a; return 0; }
int pthread_attr_setstacksize(pthread_attr_t *a, size_t s) { ((Attr *)a)->stack = s; return 0; }
int pthread_attr_getstacksize(const pthread_attr_t *a, size_t *s) { *s = ((const Attr *)a)->stack; return 0; }
int pthread_attr_setdetachstate(pthread_attr_t *a, int d) { ((Attr *)a)->detach = d; return 0; }
int pthread_attr_getdetachstate(const pthread_attr_t *a, int *d) { *d = ((const Attr *)a)->detach; return 0; }
int pthread_attr_setguardsize(pthread_attr_t *a, size_t g) { ((Attr *)a)->guard = g; return 0; }
int pthread_attr_getstack(const pthread_attr_t *a, void **addr, size_t *size) {
    *addr = ((const Attr *)a)->stackaddr; *size = ((const Attr *)a)->stack; return 0;
}

/* ---- threads */
static __athread *zombies;               /* detached threads that ended: their mappings go at the next create */
static volatile int zombie_lock;
static void reap(void) {
    __lock(&zombie_lock);
    __athread **pp = &zombies;
    while (*pp) {
        __athread *t = *pp;
        if (__atomic_load_n(&t->tid, __ATOMIC_ACQUIRE) == 0) {   /* (the kernel cleared it: off its stack) */
            *pp = t->next;
            void *stk = t->map; size_t ss = t->map_size, tsz = t->tls_size; void *tm = t->tls_map;
            __sc2(SYS_munmap, stk, ss);
            __sc2(SYS_munmap, tm, tsz);
        } else pp = &t->next;
    }
    __unlock(&zombie_lock);
}
static volatile int nkeys;
static void (*key_dtor[128])(void *);
static int thread_main(void *arg) {
    __athread *t = (__athread *)arg;
    t->result = t->fn(t->arg);
    for (int round = 0; round < 4; round++) {          /* keys' destructors (until no value is left) */
        int any = 0;
        for (int k = 0; k < nkeys; k++)
            if (t->keys[k] && key_dtor[k]) { void *v = t->keys[k]; t->keys[k] = 0; key_dtor[k](v); any = 1; }
        if (!any) break;
    }
    __malloc_thread_end();
    __atomic_store_n(&t->done, 1, __ATOMIC_RELEASE);
    if (t->detached) {
        __lock(&zombie_lock);
        t->next = zombies; zombies = t;
        __unlock(&zombie_lock);
    }
    return 0;                                            /* (__anx_clone's child ends the thread) */
}
int pthread_create(pthread_t *out, const pthread_attr_t *attr, void *(*fn)(void *), void *arg) {
    reap();
    size_t ss = attr ? ((const Attr *)attr)->stack : 8u << 20;
    if (ss < 65536) ss = 65536;
    ss = (ss + __page_size - 1) / __page_size * __page_size;
    size_t guard = __page_size;
    long st = __sc6(SYS_mmap, 0, ss + guard, 3, 0x22 | 0x20000, -1, 0);   /* MAP_STACK */
    if ((unsigned long)st > (unsigned long)-4096) return 11;
    __sc3(SYS_mprotect, st, guard, 0);                  /* (the guard page: an overflow faults) */
    size_t tsz; __athread *t;
    void *tm = __tls_new(&tsz, &t);
    if (!tm) { __sc2(SYS_munmap, st, ss + guard); return 11; }
    t->fn = fn; t->arg = arg;
    t->map = (void *)st; t->map_size = ss + guard;
    t->tls_map = tm; t->tls_size = tsz;
    t->detached = attr && ((const Attr *)attr)->detach;
    unsigned long flags = 0x100 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x40000 | 0x80000 | 0x100000 | 0x200000;
    void *top = (void *)((st + (long)ss + (long)guard) & ~15L);
    long r = __anx_clone(flags, top, &t->tid, &t->tid, t, thread_main, t);
    if (r < 0) { __sc2(SYS_munmap, st, ss + guard); __sc2(SYS_munmap, tm, tsz); return (int)-r; }
    *out = (pthread_t)t;
    return 0;
}
int pthread_join(pthread_t th, void **res) {
    __athread *t = (__athread *)th;
    for (;;) {
        int v = __atomic_load_n(&t->tid, __ATOMIC_ACQUIRE);
        if (!v) break;
        futex(&t->tid, 0, v, 0, 0);                     /* FUTEX_WAIT (shared: the kernel wakes it at exit) */
    }
    if (res) *res = t->result;
    void *stk = t->map; size_t ss = t->map_size, tsz = t->tls_size; void *tm = t->tls_map;
    __sc2(SYS_munmap, stk, ss);
    __sc2(SYS_munmap, tm, tsz);
    return 0;
}
int pthread_detach(pthread_t th) {
    __athread *t = (__athread *)th;
    t->detached = 1;
    if (__atomic_load_n(&t->done, __ATOMIC_ACQUIRE)) {   /* (it ended already: reaped at the next create) */
        __lock(&zombie_lock);
        t->next = zombies; zombies = t;
        __unlock(&zombie_lock);
    }
    return 0;
}
pthread_t pthread_self(void) { return (pthread_t)__self(); }
int pthread_equal(pthread_t a, pthread_t b) { return a == b; }
int pthread_kill(pthread_t th, int sig) {
    return (int)-__sc3(SYS_tgkill, __sc0(SYS_getpid), ((__athread *)th)->tid, sig);
}
int pthread_setname_np(pthread_t th, const char *name) {
    if ((__athread *)th == __self()) return (int)-__sc2(SYS_prctl, 15, name);   /* PR_SET_NAME */
    return 0;
}
int pthread_getattr_np(pthread_t th, pthread_attr_t *a) {
    pthread_attr_init(a);
    __athread *t = (__athread *)th;
    if (t->map) { ((Attr *)a)->stackaddr = (char *)t->map + __page_size; ((Attr *)a)->stack = t->map_size - __page_size; }
    else {                                              /* the main thread: its stack's limit, below argv */
        unsigned long lim[2] = {8u << 20, 0};
        __sc4(SYS_prlimit64, 0, 3, 0, lim);
        unsigned long top = ((unsigned long)environ + __page_size) & ~(__page_size - 1);
        ((Attr *)a)->stack = lim[0] > (1ul << 30) ? (1ul << 30) : lim[0];
        ((Attr *)a)->stackaddr = (void *)(top - ((Attr *)a)->stack);
    }
    return 0;
}
void pthread_exit(void *res) { (void)res; __malloc_thread_end(); for (;;) __sc1(SYS_exit, 0); }
int pthread_cancel(pthread_t th) { (void)th; return 38; }   /* ENOSYS: not offered */
int pthread_setcancelstate(int s, int *old) { (void)s; if (old) *old = 0; return 0; }

/* ---- mutexes: a lock word (__lock), a kind, the owner and a count for recursive ones */
typedef struct { volatile int lock; int kind; int owner; int count; } Mutex;
int pthread_mutexattr_init(pthread_mutexattr_t *a) { *(int *)a = 0; return 0; }
int pthread_mutexattr_destroy(pthread_mutexattr_t *a) { (void)a; return 0; }
int pthread_mutexattr_settype(pthread_mutexattr_t *a, int t) { *(int *)a = t; return 0; }
int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a) {
    memset(m, 0, sizeof *m);
    ((Mutex *)m)->kind = a ? *(const int *)a : 0;
    return 0;
}
int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_mutex_lock(pthread_mutex_t *mm) {
    Mutex *m = (Mutex *)mm;
    if (m->kind == 1) {
        int me = __self()->tid;
        if (m->owner == me) { m->count++; return 0; }
        __lock(&m->lock); m->owner = me; m->count = 1;
        return 0;
    }
    __lock(&m->lock);
    return 0;
}
int pthread_mutex_trylock(pthread_mutex_t *mm) {
    Mutex *m = (Mutex *)mm;
    if (m->kind == 1 && m->owner == __self()->tid) { m->count++; return 0; }
    int z = 0;
    if (!__atomic_compare_exchange_n(&m->lock, &z, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 16;   /* EBUSY */
    if (m->kind == 1) { m->owner = __self()->tid; m->count = 1; }
    return 0;
}
int pthread_mutex_unlock(pthread_mutex_t *mm) {
    Mutex *m = (Mutex *)mm;
    if (m->kind == 1) { if (--m->count) return 0; m->owner = 0; }
    __unlock(&m->lock);
    return 0;
}

/* ---- condition variables: a sequence number the waiters sleep on */
typedef struct { volatile int seq; } Cond;
int pthread_condattr_init(pthread_condattr_t *a) { (void)a; return 0; }
int pthread_condattr_destroy(pthread_condattr_t *a) { (void)a; return 0; }
int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) { (void)a; memset(c, 0, sizeof *c); return 0; }
int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
static int cond_wait(pthread_cond_t *cc, pthread_mutex_t *m, const struct timespec *abs) {
    Cond *c = (Cond *)cc;
    int s = __atomic_load_n(&c->seq, __ATOMIC_ACQUIRE);
    Mutex *mx = (Mutex *)m;
    int cnt = mx->count;                                /* (a recursive mutex: released whole, taken back whole) */
    if (mx->kind == 1) { mx->count = 0; mx->owner = 0; }
    __unlock(&mx->lock);
    long r = abs ? futex(&c->seq, 9 | 128 | 256, s, abs, -1)   /* FUTEX_WAIT_BITSET_PRIVATE | CLOCK_REALTIME */
                 : futex(&c->seq, 128, s, 0, 0);
    __lock(&mx->lock);
    if (mx->kind == 1) { mx->owner = __self()->tid; mx->count = cnt; }
    return r == -110 ? 110 : 0;                         /* ETIMEDOUT */
}
int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) { return cond_wait(c, m, 0); }
int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *abs) { return cond_wait(c, m, abs); }
int pthread_cond_signal(pthread_cond_t *cc) {
    Cond *c = (Cond *)cc;
    __atomic_add_fetch(&c->seq, 1, __ATOMIC_RELEASE);
    futex(&c->seq, 129, 1, 0, 0);
    return 0;
}
int pthread_cond_broadcast(pthread_cond_t *cc) {
    Cond *c = (Cond *)cc;
    __atomic_add_fetch(&c->seq, 1, __ATOMIC_RELEASE);
    futex(&c->seq, 129, 0x7fffffff, 0, 0);
    return 0;
}

/* ---- read-write locks (one holder at a time: correct, not concurrent readers) */
int pthread_rwlock_init(pthread_rwlock_t *l, const void *a) { (void)a; memset(l, 0, sizeof *l); return 0; }
int pthread_rwlock_destroy(pthread_rwlock_t *l) { (void)l; return 0; }
int pthread_rwlock_rdlock(pthread_rwlock_t *l) { __lock((volatile int *)l); return 0; }
int pthread_rwlock_wrlock(pthread_rwlock_t *l) { __lock((volatile int *)l); return 0; }
int pthread_rwlock_unlock(pthread_rwlock_t *l) { __unlock((volatile int *)l); return 0; }

/* ---- once and keys */
int pthread_once(pthread_once_t *o, void (*f)(void)) {
    volatile int *s = (volatile int *)o;
    int z = 0;
    if (__atomic_load_n(s, __ATOMIC_ACQUIRE) == 2) return 0;
    if (__atomic_compare_exchange_n(s, &z, 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        f();
        __atomic_store_n(s, 2, __ATOMIC_RELEASE);
        futex(s, 129, 0x7fffffff, 0, 0);
        return 0;
    }
    while (__atomic_load_n(s, __ATOMIC_ACQUIRE) != 2) futex(s, 128, 1, 0, 0);
    return 0;
}
int pthread_key_create(pthread_key_t *k, void (*d)(void *)) {
    int n = __atomic_fetch_add(&nkeys, 1, __ATOMIC_ACQ_REL);
    if (n >= 128) return 11;
    key_dtor[n] = d;
    *k = (pthread_key_t)n;
    return 0;
}
int pthread_key_delete(pthread_key_t k) { if (k < 128) key_dtor[k] = 0; return 0; }
void *pthread_getspecific(pthread_key_t k) { return k < 128 ? __self()->keys[k] : 0; }
int pthread_setspecific(pthread_key_t k, const void *v) { if (k >= 128) return 22; __self()->keys[k] = (void *)v; return 0; }
int pthread_sigmask(int how, const void *set, void *old) { return (int)-__sc4(SYS_rt_sigprocmask, how, set, old, 8); }

/* ---- scheduling and processors */
int sched_yield(void) { return (int)__ret(__sc0(SYS_sched_yield)); }
int sched_getparam(int pid, struct sched_param *p) { return (int)__ret(__sc2(SYS_sched_getparam, pid, p)); }
int sched_setparam(int pid, const struct sched_param *p) { return (int)__ret(__sc2(SYS_sched_setparam, pid, p)); }
int sched_getscheduler(int pid) { return (int)__ret(__sc1(SYS_sched_getscheduler, pid)); }
int sched_setscheduler(int pid, int pol, const struct sched_param *p) { return (int)__ret(__sc3(SYS_sched_setscheduler, pid, pol, p)); }
int sched_getaffinity(int pid, size_t n, void *set) { long r = __sc3(SYS_sched_getaffinity, pid, n, set); return r < 0 ? (int)__ret(r) : 0; }
int __cpus_online(void) {
    long fd = __sc4(SYS_openat, -100, "/sys/devices/system/cpu/online", 02000000, 0);
    if (fd >= 0) {                                      /* "0-3,8-11": the ranges counted */
        char b[256]; long n = __sc3(SYS_read, fd, b, sizeof b - 1); __sc1(SYS_close, fd);
        if (n > 0) {
            b[n] = 0; int count = 0; const char *p = b;
            while (*p >= '0' && *p <= '9') {
                long a = 0, z;
                while (*p >= '0' && *p <= '9') a = a * 10 + (*p++ - '0');
                z = a;
                if (*p == '-') { p++; z = 0; while (*p >= '0' && *p <= '9') z = z * 10 + (*p++ - '0'); }
                count += (int)(z - a + 1);
                if (*p == ',') p++;
            }
            if (count > 0) return count;
        }
    }
    unsigned long set[16] = {0};
    long r = __sc3(SYS_sched_getaffinity, 0, sizeof set, set);
    int c = 0;
    if (r > 0) for (int k = 0; k < 16; k++) c += __builtin_popcountll(set[k]);
    return c > 0 ? c : 1;
}
int get_nprocs(void) { return __cpus_online(); }

/* barriers: the last thread to arrive starts a new generation and wakes the others */
typedef struct { unsigned count; volatile int waiting, gen; } Barrier;
int pthread_barrier_init(pthread_barrier_t *b, const pthread_barrierattr_t *a, unsigned count) {
    (void)a;
    if (count == 0) return 22;                              /* EINVAL */
    Barrier *x = (Barrier *)b;
    x->count = count; x->waiting = 0; x->gen = 0;
    return 0;
}
int pthread_barrier_destroy(pthread_barrier_t *b) { (void)b; return 0; }
int pthread_barrier_wait(pthread_barrier_t *b) {
    Barrier *x = (Barrier *)b;
    int g = __atomic_load_n(&x->gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&x->waiting, 1, __ATOMIC_ACQ_REL) == (int)x->count) {
        __atomic_store_n(&x->waiting, 0, __ATOMIC_RELAXED);
        __atomic_add_fetch(&x->gen, 1, __ATOMIC_RELEASE);
        futex(&x->gen, 129, 0x7fffffff, 0, 0);               /* FUTEX_WAKE_PRIVATE: all */
        return -1;
    }
    while (__atomic_load_n(&x->gen, __ATOMIC_ACQUIRE) == g)
        futex(&x->gen, 128, g, 0, 0);                        /* FUTEX_WAIT_PRIVATE */
    return 0;
}
