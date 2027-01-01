/* The runtime of @native functions inside apsi run (compiled by ANX C, loaded into the process by
   apsi/anxld/inproc.py): the error slots, the parallel regions' state and their chunk runner, and the calls
   back into Python. The same protocol as before in LLVM IR (engine.py): a worker spins on a generation counter,
   claims chunks with an atomic counter; chunk boundaries never depend on the number of threads. */
typedef long long i64;

i64 apsi_err[8];
i64 apsi_pstate[64];
unsigned long long apsi_native_stack_floor;

enum { P_GEN = 0, P_INF = 8, P_SPIN = 16, P_BUSY = 24, P_NTH = 32, P_CNT = 40, P_FN = 48, P_CTX = 49, P_LO = 50,
       P_HI = 51, P_N = 52, P_STOP = 56 };

/* calls back into Python, set by engine.py */
void (*apsi_wake_cb)(i64);
void (*apsi_matmul_cb)(i64, void *, void *, void *);
i64 (*apsi_gemm_cb)(i64, void *, void *, void *, i64, i64, i64);
void (*apsi_print_cb)(i64, void *);
double (*apsi_round_digits_cb)(double, i64);
void apsi_wake(i64 k) { apsi_wake_cb(k); }
void apsi_matmul(i64 code, void *a, void *b, void *out) { apsi_matmul_cb(code, a, b, out); }
i64 apsi_gemm(i64 code, void *a, void *b, void *c, i64 m, i64 n, i64 k) { return apsi_gemm_cb(code, a, b, c, m, n, k); }
void apsi_print(i64 site, void *slots) { apsi_print_cb(site, slots); }
double apsi_round_digits(double x, i64 nd) { return apsi_round_digits_cb(x, nd); }

/* what Apsi's C library (libc/math.c, loaded with this file) asks of its surroundings here */
static int errno_v;
int *__errno_location(void) { return &errno_v; }
void __lock(volatile int *l) { while (__atomic_exchange_n(l, 1, __ATOMIC_ACQUIRE)) __builtin_anx_pause(); }
void __unlock(volatile int *l) { __atomic_store_n(l, 0, __ATOMIC_RELEASE); }

static i64 ld(int k) { return __atomic_load_n(&apsi_pstate[k], __ATOMIC_SEQ_CST); }

void apsi_runner(void *chunk, void *ctx, i64 lo, i64 hi, i64 n, i64 *counter) {
    void (*fn)(void *, i64, i64, i64) = (void (*)(void *, i64, i64, i64))chunk;
    i64 len = hi - lo, base = len / n, rem = len % n;
    i64 nth = __atomic_load_n(&apsi_pstate[P_NTH], __ATOMIC_RELAXED);
    if (nth <= 0) nth = 1;
    i64 q = n / (nth * 8), step = q > 1 ? q : 1;           /* several chunks per claim: fewer contended lines */
    for (;;) {
        i64 first = __atomic_fetch_add(counter, step, __ATOMIC_SEQ_CST);
        if (first >= n) return;
        i64 end = first + step > n ? n : first + step;
        for (i64 id = first; id < end; id++) {
            if (__atomic_load_n(&apsi_err[0], __ATOMIC_RELAXED)) return;
            i64 extra = id < rem ? id : rem;
            i64 a = lo + id * base + extra;
            i64 b = a + base + (id < rem);
            fn(ctx, a, b, id);
        }
    }
}

static void wait_idle(void) { while (ld(P_INF)) __builtin_anx_pause(); }

void apsi_parallel(void *chunk, void *ctx, i64 lo, i64 hi, i64 n) {
    i64 nth = __atomic_load_n(&apsi_pstate[P_NTH], __ATOMIC_RELAXED);
    i64 zero = 0;
    if (nth <= 1 || n <= 1 ||
        !__atomic_compare_exchange_n(&apsi_pstate[P_BUSY], &zero, 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        i64 lc = 0;                                          /* nested, one thread, or another region runs */
        apsi_runner(chunk, ctx, lo, hi, n, &lc);
        return;
    }
    i64 g = ld(P_GEN);
    __atomic_store_n(&apsi_pstate[P_GEN], g + 1, __ATOMIC_SEQ_CST);   /* odd: the job is being written */
    wait_idle();
    apsi_pstate[P_FN] = (i64)chunk; apsi_pstate[P_CTX] = (i64)ctx;
    apsi_pstate[P_LO] = lo; apsi_pstate[P_HI] = hi; apsi_pstate[P_N] = n;
    __atomic_store_n(&apsi_pstate[P_CNT], 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&apsi_pstate[P_GEN], g + 2, __ATOMIC_SEQ_CST);   /* even: published */
    i64 asleep = (nth - 1) - ld(P_SPIN);
    if (asleep > 0) apsi_wake(asleep);
    apsi_runner(chunk, ctx, lo, hi, n, &apsi_pstate[P_CNT]);
    /* close the job before its context (on this thread's stack) goes away: a late worker finds nothing */
    __atomic_store_n(&apsi_pstate[P_CNT], 4611686018427387904LL, __ATOMIC_SEQ_CST);
    wait_idle();
    __atomic_store_n(&apsi_pstate[P_BUSY], 0, __ATOMIC_SEQ_CST);
}

/* a worker thread: runs every job it sees; returns to Python (which sleeps) after `limit` idle spins */
void apsi_worker(i64 limit) {
    __atomic_fetch_add(&apsi_pstate[P_SPIN], 1, __ATOMIC_SEQ_CST);
    i64 last = -2, i = 0;
    for (;;) {
        i64 g = ld(P_GEN);
        if (!(g & 1) && g != last) {
            __atomic_fetch_add(&apsi_pstate[P_INF], 1, __ATOMIC_SEQ_CST);
            if (ld(P_GEN) != g) { __atomic_fetch_sub(&apsi_pstate[P_INF], 1, __ATOMIC_SEQ_CST); i = 0; continue; }
            apsi_runner((void *)apsi_pstate[P_FN], (void *)apsi_pstate[P_CTX], apsi_pstate[P_LO], apsi_pstate[P_HI],
                        apsi_pstate[P_N], &apsi_pstate[P_CNT]);
            __atomic_fetch_sub(&apsi_pstate[P_INF], 1, __ATOMIC_SEQ_CST);
            last = g; i = 0;
            continue;
        }
        i++;
        __builtin_anx_pause();
        if (i >= limit || __atomic_load_n(&apsi_pstate[P_STOP], __ATOMIC_RELAXED)) break;
    }
    __atomic_fetch_sub(&apsi_pstate[P_SPIN], 1, __ATOMIC_SEQ_CST);
}
