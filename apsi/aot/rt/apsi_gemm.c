/* Apsi native runtime: matrix products on the CPU, and the worker threads every parallel loop shares.
 * The product is the usual packed form (as in BLIS / OpenBLAS): B is packed in KC x NR column panels, A in
 * MR x KC row panels, and a register-blocked micro-kernel written with vector types does the work; clang turns it
 * into AVX2 / AVX-512 FMA code when the program is built for this machine (-march=native). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <sys/resource.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

#ifndef APSI_GEMM_AVX_COPY
/* ================================================================== the worker threads */
typedef void (*PoolFn)(void *ctx, int64_t task);
static int pool_n = 0;                    /* threads, the calling one included */
static volatile int64_t pool_next, pool_ntasks, pool_done;
static PoolFn pool_fn; static void *pool_ctx;
static volatile int64_t pool_gen = 0;
#ifdef _WIN32
static SRWLOCK pool_lock = SRWLOCK_INIT; static CONDITION_VARIABLE pool_cv = CONDITION_VARIABLE_INIT, pool_cv_done = CONDITION_VARIABLE_INIT;
#define LOCK() AcquireSRWLockExclusive(&pool_lock)
#define UNLOCK() ReleaseSRWLockExclusive(&pool_lock)
#define WAIT(cv) SleepConditionVariableSRW(&(cv), &pool_lock, INFINITE, 0)
#define WAKE_ALL(cv) WakeAllConditionVariable(&(cv))
#else
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t pool_cv = PTHREAD_COND_INITIALIZER, pool_cv_done = PTHREAD_COND_INITIALIZER;
#define LOCK() pthread_mutex_lock(&pool_lock)
#define UNLOCK() pthread_mutex_unlock(&pool_lock)
#define WAIT(cv) pthread_cond_wait(&(cv), &pool_lock)
#define WAKE_ALL(cv) pthread_cond_broadcast(&(cv))
#endif
#if defined(__ANXC__) && defined(__x86_64__)
#define POOL_PAUSE() __builtin_anx_pause()
#elif defined(__x86_64__) && defined(__GNUC__)
#define POOL_PAUSE() __builtin_ia32_pause()
#else
#define POOL_PAUSE() ((void)0)
#endif
#ifndef POOL_SPIN
#define POOL_SPIN 20000          /* pause loops (about 50-100 us) a thread waits awake before it sleeps: products in a */
#endif                           /* row (a training step, a benchmark) find the helpers awake, with no wake-up cost */
static void pool_work(void) {
    for (;;) {
        int64_t t = __atomic_fetch_add(&pool_next, 1, __ATOMIC_ACQ_REL);
        if (t >= pool_ntasks) break;
        pool_fn(pool_ctx, t);
        if (__atomic_add_fetch(&pool_done, 1, __ATOMIC_ACQ_REL) == pool_ntasks) { LOCK(); WAKE_ALL(pool_cv_done); UNLOCK(); }
    }
}
#ifdef _WIN32
static DWORD WINAPI pool_thread(LPVOID p)
#else
static void *pool_thread(void *p)
#endif
{
    (void)p;
    int64_t seen = 0;
    /* the helpers run a little below normal priority: the desktop and other programs stay responsive */
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 5);
#endif
    for (;;) {
        for (int s = 0; s < POOL_SPIN && __atomic_load_n(&pool_gen, __ATOMIC_ACQUIRE) == seen; s++) POOL_PAUSE();
        LOCK();
        while (pool_gen == seen) WAIT(pool_cv);
        seen = pool_gen;
        UNLOCK();
        pool_work();
    }
#ifndef _WIN32
    return NULL;
#endif
}
static int pool_cap = 0;                  /* set_threads(n): work is split for at most n threads */
void a_set_threads(int n) { pool_cap = n > 0 ? n : 0; }
int a_threads(void) {
    if (!pool_n) {
        const char *e = getenv("APSI_THREADS");
        int n;
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si); n = (int)si.dwNumberOfProcessors;
#else
        long c = sysconf(_SC_NPROCESSORS_ONLN); n = c > 0 ? (int)c : 1;
#endif
        if (n > 2) n -= 1;                 /* one core is left to the operating system and other programs */
        if (e && atoi(e) > 0) n = atoi(e);
        if (n > 64) n = 64;
        pool_n = n;
        for (int i = 1; i < n; i++) {
#ifdef _WIN32
            CloseHandle(CreateThread(NULL, 0, pool_thread, NULL, 0, NULL));
#else
            pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
            pthread_create(&th, &at, pool_thread, NULL); pthread_attr_destroy(&at);
#endif
        }
    }
    return pool_cap && pool_cap < pool_n ? pool_cap : pool_n;
}
static volatile int pool_busy = 0;
/* run fn(ctx, 0 .. ntasks-1) on every core; nested calls run in the calling thread */
void a_parallel(PoolFn fn, void *ctx, int64_t ntasks) {
    if (ntasks <= 0) return;
    if (ntasks == 1 || a_threads() == 1 || __atomic_exchange_n(&pool_busy, 1, __ATOMIC_ACQ_REL)) {
        for (int64_t t = 0; t < ntasks; t++) fn(ctx, t);
        return;
    }
    LOCK();
    pool_fn = fn; pool_ctx = ctx; pool_ntasks = ntasks; pool_done = 0;
    __atomic_store_n(&pool_next, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&pool_gen, pool_gen + 1, __ATOMIC_RELEASE);   /* (after the work's fields: a spinning helper
                                                                      that sees it sees them) */
    WAKE_ALL(pool_cv);
    UNLOCK();
    pool_work();
    for (int s = 0; s < POOL_SPIN && __atomic_load_n(&pool_done, __ATOMIC_ACQUIRE) < ntasks; s++) POOL_PAUSE();
    LOCK();
    while (__atomic_load_n(&pool_done, __ATOMIC_ACQUIRE) < ntasks) WAIT(pool_cv_done);
    UNLOCK();
    __atomic_store_n(&pool_busy, 0, __ATOMIC_RELEASE);
}

#else
typedef void (*PoolFn)(void *ctx, int64_t task);
void a_parallel(PoolFn fn, void *ctx, int64_t ntasks); int a_threads(void);
#endif
#ifdef _WIN32
#include <malloc.h>
#define ALLOC64(n) _aligned_malloc((n), 64)
#define FREE64(p) _aligned_free(p)
#else
#define ALLOC64(n) aligned_alloc(64, (((n) + 63) / 64) * 64)
#define FREE64(p) free(p)
#endif
/* ================================================================== the matrix product
   One implementation for float64 and float32 (GEMM_T below), chosen by shape rather than one path for all:
   - packed (as in BLIS / OpenBLAS): B in KC x NR column panels (packed by every core in parallel), A in MR x KC row
     panels, a register-blocked micro-kernel written with vector types (clang makes AVX2 / AVX-512 FMA code of it
     with -march=native); rows and columns are split over the cores so a short and wide product keeps them all busy
   - a row of A times B (M = 1) and A times a column (N = 1): streamed at memory speed, split over the cores
   - a thin inner size (K <= 16): no packing at all, each core updates its rows
   - any layout: A and B can be transposed or strided (lda / ldb), C strided (ldc), so views and transposes need
     no copy; batches of products of any sizes share the cores as one list of tiles (a_gemm_batch_*) */
#define MR 6
#ifndef KC
#define KC 256
#endif
#ifndef MC
#define MC 96
#endif
#ifndef NC
#define NC 2048
#endif
#ifndef DIRECT_WORK
#define DIRECT_WORK 4.5e6        /* M * N * K up to about 165^3: B read in place (packing it would cost more) */
#ifndef A2_DIRECT_WORK
#define A2_DIRECT_WORK 2e7       /* the same with ANX's AVX2 kernels, float */
#endif
#ifndef A2_DIRECT_WORK_D
#define A2_DIRECT_WORK_D 4e6     /* ... double: B's 8-column panel read down rows 2 KB apart (n = 256) thrashes L1 */
#endif
#ifndef Z_DIRECT_WORK
#define Z_DIRECT_WORK 2e7        /* the same with AVX-512, A read in place too: up to about 270^3 */
#endif
#endif
#ifdef __AVX512F__
#define VB 64
#elif defined(__ANXC__) && defined(__x86_64__) && !defined(__AVX__)
#define VB 16                     /* ANX for any x86-64: SSE2's 16-byte vectors */
#else
#define VB 32
#endif
#define SSE_KERNEL 0
#if defined(__ANXC__) && defined(__AVX__) && VB == 32 && MR == 6
#define ANX_KERNEL 1      /* ANX compiles the micro-kernel below to its own register-blocked machine code */
#else
#define ANX_KERNEL 0
#if defined(__ANXC__) && VB == 16 && MR == 6
#undef SSE_KERNEL
#define SSE_KERNEL 1      /* ... and an SSE2 one where there is no AVX (the sums through c0 / c1) */
#else
#define __builtin_anx_gemmk(...) ((void)0)
#define __builtin_anx_gemms(...) ((void)0)
#endif
#define __builtin_anx_vdot(...) ((void)0)
#define __builtin_anx_axpy(...) ((void)0)
#define __builtin_anx_gemmd(...) ((void)0)
#endif
#define GKSS(T) ((int)sizeof(T) + 16)     /* ANX's SSE2 kernels: 24 double, 20 float */
/* One build for every x86-64 processor: the runtime is compiled for x86-64 itself (no AVX), and apsi_gemm_avx.c
   compiles this file again with ANX's AVX2 / AVX-512 kernels (#pragma anx avx), apsi_gemm_avx1.c with the AVX
   kernels without FMA (#pragma anx avx1, Sandy / Ivy Bridge); the products go to the best the processor has (and the
   system saves the ymm registers). APSI_AVX=0: neither, 1: the AVX one. */
#if defined(__ANXC__) && defined(__x86_64__) && !defined(__AVX__) && !defined(APSI_GEMM_AVX_COPY)
#define GEMM_DISPATCH 1
static int gemm_avx_state = -1;
static int gemm_avx(void) {           /* 2: AVX2 and FMA, 1: AVX, 0: neither (or the system not saving ymm) */
    if (gemm_avx_state < 0) {
        uint32_t r1[4] = {0}, r7[4] = {0};
        __builtin_anx_cpuid(0, 0, r1);
        int top = (int)r1[0], lv = 0;
        __builtin_anx_cpuid(1, 0, r1);
        if (((r1[2] >> 27) & 1) && ((r1[2] >> 28) & 1) && (__builtin_anx_xgetbv(0) & 6) == 6) {   /* OSXSAVE AVX */
            lv = 1;
            if (top >= 7) { __builtin_anx_cpuid(7, 0, r7); if (((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1)) lv = 2; }
        }
        const char *e = getenv("APSI_AVX");
        gemm_avx_state = e && e[0] == '0' ? 0 : e && e[0] == '1' && lv > 1 ? 1 : lv;   /* (APSI_AVX=1: AVX alone) */
    }
    return gemm_avx_state;
}
#else
#define GEMM_DISPATCH 0
#endif
#ifdef APSI_GEMM_AVX_COPY
#define GEMM_API static          /* (the copy's own entry points: a_gemm_avx_run_* only) */
#else
#define GEMM_API
#endif
/* the code of the element type for ANX's kernels: 8 double, 4 float; 40 / 36 the same in 512-bit registers */
#define GKS(T) ((int)sizeof(T) + VB - 32)
typedef double vd_t __attribute__((vector_size(VB), aligned(8)));
typedef float vf_t __attribute__((vector_size(VB), aligned(4)));

typedef struct { int ta, tb; int64_t M, N, K, lda, ldb, ldc; const void *A, *B; void *C; int add; } GemmP;
/* AVX-512 (ANX on a processor with it, and the system saving its registers): the same products with 8 rows x 2
   512-bit vectors of sums (zmm16-31) per micro-kernel step, twice the work of a step of the AVX2 kernel;
   APSI_AVX512=0: never */
static int z_try_d(const GemmP *g, int parallel);
static int z_try_f(const GemmP *g, int parallel);
static inline int z_try_zd(const GemmP *g, int parallel) { (void)g; (void)parallel; return 0; }
static inline int z_try_zf(const GemmP *g, int parallel) { (void)g; (void)parallel; return 0; }

#if GEMM_DISPATCH                 /* the copies' products: AVX2 and FMA (apsi_gemm_avx.c), AVX alone (apsi_gemm_avx1.c) */
#define GEMM_AVX_DECL(S) void a_gemm_avx_run_##S(const GemmP *g, int parallel); void a_gemm_avx1_run_##S(const GemmP *g, int parallel);
#define GEMM_AVX_GO(S) { int lv_ = gemm_avx(); if (lv_ == 2) { a_gemm_avx_run_##S(g, parallel); return; }             \
                         if (lv_ == 1) { a_gemm_avx1_run_##S(g, parallel); return; } }
#else
#define GEMM_AVX_DECL(S)
#define GEMM_AVX_GO(S)
#endif
#define GEMM_T(T, S, VT)                                                                                          \
enum { VL_##S = VB / (int)sizeof(T), NR_##S = 2 * VL_##S };                                                       \
static inline T at_a_##S(const GemmP *g, int64_t i, int64_t k) { const T *A = (const T *)g->A; return g->ta ? A[k * g->lda + i] : A[i * g->lda + k]; } \
static inline T at_b_##S(const GemmP *g, int64_t k, int64_t j) { const T *B = (const T *)g->B; return g->tb ? B[j * g->ldb + k] : B[k * g->ldb + j]; } \
static inline void kern_##S(int64_t kc, const T *a, const T *b, T *c, int64_t ldc, int mr, int nr, int add) {    \
    if (ANX_KERNEL && mr == MR && nr == NR_##S) {         /* a whole tile: the kernel writes C itself (a packed  \
        panel of B is B in place with rows NR apart): no copy of the sums through memory */                      \
        __builtin_anx_gemmd(GKS(T), kc, a, b, (int64_t)NR_##S * (int64_t)sizeof(T), c, ldc * (int64_t)sizeof(T), add); \
        return;                                                                                                   \
    }                                                                                                             \
    VT c0[MR], c1[MR];                                                                                            \
    if (ANX_KERNEL) {                                     /* an edge tile written in place too: mr            \
        rows, nr columns (the last vector masked), one vector when nr fits in one */                              \
        int64_t lb = (int64_t)NR_##S * (int64_t)sizeof(T), lc = ldc * (int64_t)sizeof(T);                         \
        int64_t how = add | (nr << 8) | (mr << 16);                                                               \
        if (nr <= VL_##S) __builtin_anx_gemmd(GKS(T) + 300, kc, a, b, lb, c, lc, how);                            \
        else __builtin_anx_gemmd(GKS(T) + 400, kc, a, b, lb, c, lc, how);                                         \
        return;                                                                                                   \
    }                                                                                                             \
    if (ANX_KERNEL) __builtin_anx_gemmk(GKS(T), kc, a, b, c0, c1);  /* ANX: its own machine code for this */ \
    else if (SSE_KERNEL) __builtin_anx_gemmk(GKSS(T), kc, a, b, c0, c1);                                          \
    else {                                                                                                        \
    for (int i = 0; i < MR; i++) { c0[i] = (VT){0}; c1[i] = (VT){0}; }                                            \
    for (int64_t p = 0; p < kc; p++) {                                                                            \
        VT b0, b1; memcpy(&b0, b + p * NR_##S, VB); memcpy(&b1, b + p * NR_##S + VL_##S, VB);                     \
        const T *ap = a + p * MR;                                                                                 \
        for (int i = 0; i < MR; i++) { VT x = (VT){0} + ap[i]; c0[i] += x * b0; c1[i] += x * b1; }               \
    }                                                                                                             \
    }                                                                                                             \
    if (mr == MR && nr == NR_##S) {                                                                               \
        for (int i = 0; i < MR; i++) {                                                                            \
            T *ci = c + i * ldc; VT o0 = c0[i], o1 = c1[i];                                                       \
            if (add) { VT p0, p1; memcpy(&p0, ci, VB); memcpy(&p1, ci + VL_##S, VB); o0 += p0; o1 += p1; }       \
            memcpy(ci, &o0, VB); memcpy(ci + VL_##S, &o1, VB);                                                    \
        }                                                                                                         \
    } else                                                                                                        \
        for (int i = 0; i < mr; i++) for (int j = 0; j < nr; j++) {                                               \
            T v = j < VL_##S ? c0[i][j] : c1[i][j - VL_##S]; c[i * ldc + j] = add ? c[i * ldc + j] + v : v; }    \
}                                                                                                                 \
/* the same micro-kernel with B read in place (its rows ldb elements apart, NR columns from b): small and medium  \
   products skip packing B */                                                                                     \
static inline void kerns_##S(int64_t kc, const T *a, const T *b, int64_t ldb, T *c, int64_t ldc, int mr, int add) { \
    if (ANX_KERNEL && mr == MR) {                     /* a whole tile: the sums go straight to C */               \
        __builtin_anx_gemmd(GKS(T), kc, a, b, ldb * (int64_t)sizeof(T), c, ldc * (int64_t)sizeof(T), add); \
        return;                                                                                                   \
    }                                                                                                             \
    if (ANX_KERNEL) {                                 /* the first mr rows straight to C as well */              \
        __builtin_anx_gemmd(GKS(T) + 400, kc, a, b, ldb * (int64_t)sizeof(T), c, ldc * (int64_t)sizeof(T),       \
                            add | (NR_##S << 8) | (mr << 16));                                                    \
        return;                                                                                                   \
    }                                                                                                             \
    VT c0[MR], c1[MR];                                                                                            \
    if (ANX_KERNEL) __builtin_anx_gemms(GKS(T), kc, a, b, ldb * (int64_t)sizeof(T), c0, c1);               \
    else if (SSE_KERNEL) __builtin_anx_gemms(GKSS(T), kc, a, b, ldb * (int64_t)sizeof(T), c0, c1);               \
    else {                                                                                                        \
    for (int i = 0; i < MR; i++) { c0[i] = (VT){0}; c1[i] = (VT){0}; }                                            \
    for (int64_t p = 0; p < kc; p++) {                                                                            \
        VT b0, b1; memcpy(&b0, b + p * ldb, VB); memcpy(&b1, b + p * ldb + VL_##S, VB);                           \
        const T *ap = a + p * MR;                                                                                 \
        for (int i = 0; i < MR; i++) { VT x = (VT){0} + ap[i]; c0[i] += x * b0; c1[i] += x * b1; }               \
    }                                                                                                             \
    }                                                                                                             \
    for (int i = 0; i < mr; i++) {                                                                                \
        T *ci = c + i * ldc; VT o0 = c0[i], o1 = c1[i];                                                           \
        if (add) { VT p0, p1; memcpy(&p0, ci, VB); memcpy(&p1, ci + VL_##S, VB); o0 += p0; o1 += p1; }           \
        memcpy(ci, &o0, VB); memcpy(ci + VL_##S, &o1, VB);                                                        \
    }                                                                                                             \
}                                                                                                                 \
/* B[pc.., jc..] -> NR-wide panels; panel q of the block goes to out + q * kc * NR */                             \
static void pack_b_##S(const GemmP *g, int64_t pc, int64_t kc, int64_t jc, int64_t nc, int64_t q, T *out) {       \
    int64_t j = q * NR_##S, w = nc - j < NR_##S ? nc - j : NR_##S;                                                \
    out += q * kc * NR_##S;                                                                                       \
    if (!g->tb && w == NR_##S) {                                                                                  \
        const T *B = (const T *)g->B + pc * g->ldb + jc + j;                                                      \
        for (int64_t p = 0; p < kc; p++, out += NR_##S) memcpy(out, B + p * g->ldb, sizeof(T) * NR_##S);          \
    } else for (int64_t p = 0; p < kc; p++, out += NR_##S)                                                        \
        for (int64_t c = 0; c < NR_##S; c++) out[c] = c < w ? at_b_##S(g, pc + p, jc + j + c) : (T)0;              \
}                                                                                                                 \
static void pack_a_##S(const GemmP *g, int64_t ic, int64_t mc, int64_t pc, int64_t kc, T *out) {                  \
    for (int64_t i = 0; i < mc; i += MR) {                                                                        \
        int64_t h = mc - i < MR ? mc - i : MR;                                                                    \
        if (!g->ta && h == MR) {                                                                                  \
            const T *A = (const T *)g->A + (ic + i) * g->lda + pc;                                                \
            for (int64_t p = 0; p < kc; p++, out += MR) for (int r = 0; r < MR; r++) out[r] = A[r * g->lda + p]; \
        } else for (int64_t p = 0; p < kc; p++, out += MR)                                                        \
            for (int64_t r = 0; r < MR; r++) out[r] = r < h ? at_a_##S(g, ic + i + r, pc + p) : (T)0;             \
    }                                                                                                             \
}                                                                                                                 \
typedef struct { const GemmP *g; T *Bp; int64_t pc, kc, jc, nc, ns, chunk, mt; int add; } Blk_##S;              \
static void packb_task_##S(void *p, int64_t q) { Blk_##S *b = (Blk_##S *)p; pack_b_##S(b->g, b->pc, b->kc, b->jc, b->nc, q, b->Bp); } \
static void tile_task_##S(void *p, int64_t t) {                                                                   \
    Blk_##S *b = (Blk_##S *)p; const GemmP *g = b->g;                                                             \
    int64_t ib = t / b->ns, js = t % b->ns, ic = ib * MC, mc = g->M - ic < MC ? g->M - ic : MC;                   \
    int64_t j0 = js * b->chunk, j1 = j0 + b->chunk < b->nc ? j0 + b->chunk : b->nc;                               \
    static _Thread_local T Ap[MC * KC] __attribute__((aligned(64)));                                              \
    pack_a_##S(g, ic, mc, b->pc, b->kc, Ap);                                                                      \
    T *C = (T *)g->C;                                                                                             \
    for (int64_t jr = j0; jr < j1; jr += NR_##S)                                                                  \
        for (int64_t ir = 0; ir < mc; ir += MR)                                                                   \
            kern_##S(b->kc, Ap + ir * b->kc, b->Bp + jr * b->kc, C + (ic + ir) * g->ldc + b->jc + jr, g->ldc,      \
                     (int)(mc - ir < MR ? mc - ir : MR), (int)(b->nc - jr < NR_##S ? b->nc - jr : NR_##S), b->add); \
}                                                                                                                 \
static void packed_##S(const GemmP *g, int parallel) {                                                            \
    int th = parallel ? a_threads() : 1;                                                                          \
    int64_t kcm = g->K < KC ? g->K : KC, ncm = g->N < NC ? g->N : NC;   /* (only what this product needs: a  */ \
    T *Bp = (T *)ALLOC64(sizeof(T) * (size_t)kcm * (size_t)((ncm + NR_##S - 1) / NR_##S * NR_##S) + 64); /* small one maps no pages) */ \
    for (int64_t jc = 0; jc < g->N; jc += NC) {                                                                   \
        int64_t nc = g->N - jc < NC ? g->N - jc : NC, panels = (nc + NR_##S - 1) / NR_##S;                        \
        for (int64_t pc = 0; pc < g->K; pc += KC) {                                                               \
            int64_t kc = g->K - pc < KC ? g->K - pc : KC;                                                         \
            Blk_##S b = {g, Bp, pc, kc, jc, nc, 1, nc, (g->M + MC - 1) / MC, g->add || pc > 0};                   \
            if (th > 1 && panels > 1 && kc * nc >= 65536) a_parallel(packb_task_##S, &b, panels);  /* big: all cores */ \
            else for (int64_t q = 0; q < panels; q++) packb_task_##S(&b, q);                                     \
            if (th > 1 && b.mt < th * 2) {                     /* few row blocks: split the columns too */        \
                int64_t want = (th * 2 + b.mt - 1) / b.mt; b.ns = want < panels ? want : panels;                  \
                b.chunk = (panels + b.ns - 1) / b.ns * NR_##S; b.ns = (nc + b.chunk - 1) / b.chunk;              \
            }                                                                                                     \
            if (th > 1) a_parallel(tile_task_##S, &b, b.mt * b.ns);                                               \
            else for (int64_t t = 0; t < b.mt * b.ns; t++) tile_task_##S(&b, t);                                  \
        }                                                                                                         \
    }                                                                                                             \
    FREE64(Bp);                                                                                                   \
}                                                                                                                 \
/* C[i, j0..j1] (=, += with add) = sum_k A[i, k] * B[k, j0..j1] for B not transposed: four vectors of columns at a \
   time held in registers over the whole of K (each B row is read once, contiguous), the remainder by one vector,    \
   then one by one */                                                                                             \
static void rowvec_##S(const GemmP *g, int64_t i, int64_t j0, int64_t j1, T *c) {                                  \
    const T *B = (const T *)g->B; int64_t K = g->K, ldb = g->ldb, j = j0;                                         \
    for (; j + 4 * VL_##S <= j1; j += 4 * VL_##S) {                                                               \
        VT v0 = (VT){0}, v1 = (VT){0}, v2 = (VT){0}, v3 = (VT){0};                                                \
        const T *b = B + j;                                                                                       \
        for (int64_t k = 0; k < K; k++, b += ldb) {                                                               \
            VT x = (VT){0} + at_a_##S(g, i, k), y0, y1, y2, y3;                                                   \
            memcpy(&y0, b, VB); memcpy(&y1, b + VL_##S, VB); memcpy(&y2, b + 2 * VL_##S, VB); memcpy(&y3, b + 3 * VL_##S, VB); \
            v0 += x * y0; v1 += x * y1; v2 += x * y2; v3 += x * y3;                                               \
        }                                                                                                         \
        T *o = c + j;                                                                                             \
        if (g->add) { VT p0, p1, p2, p3; memcpy(&p0, o, VB); memcpy(&p1, o + VL_##S, VB); memcpy(&p2, o + 2 * VL_##S, VB); memcpy(&p3, o + 3 * VL_##S, VB); v0 += p0; v1 += p1; v2 += p2; v3 += p3; } \
        memcpy(o, &v0, VB); memcpy(o + VL_##S, &v1, VB); memcpy(o + 2 * VL_##S, &v2, VB); memcpy(o + 3 * VL_##S, &v3, VB); \
    }                                                                                                             \
    for (; j + VL_##S <= j1; j += VL_##S) {                                                                       \
        VT v0 = (VT){0}; const T *b = B + j;                                                                      \
        for (int64_t k = 0; k < K; k++, b += ldb) { VT x = (VT){0} + at_a_##S(g, i, k), y; memcpy(&y, b, VB); v0 += x * y; } \
        if (g->add) { VT p0; memcpy(&p0, c + j, VB); v0 += p0; }                                                  \
        memcpy(c + j, &v0, VB);                                                                                   \
    }                                                                                                             \
    for (; j < j1; j++) {                                                                                         \
        T v = 0; for (int64_t k = 0; k < K; k++) v += at_a_##S(g, i, k) * B[k * ldb + j];                       \
        c[j] = g->add ? c[j] + v : v;                                                                             \
    }                                                                                                             \
}                                                                                                                 \
/* rows lo..hi of C without packing: for M = 1 and N = 1 and a thin K, which only stream memory */                \
typedef struct { const GemmP *g; int64_t step; const T *bt; } Rows_##S;                                                        \
static void rows_task_##S(void *p, int64_t t) {                                                                   \
    Rows_##S *r = (Rows_##S *)p; const GemmP *g = r->g; T *C = (T *)g->C;                                         \
    if (g->M == 1) {                                  /* a row times B: columns t*step.. of the result */        \
        int64_t j0 = t * r->step, j1 = j0 + r->step < g->N ? j0 + r->step : g->N, w = j1 - j0;                    \
        if (!g->tb && w >= 4 * VL_##S) {              /* B's rows streamed whole: vector sums kept in L1 */      \
            VT av[512 / VL_##S]; int64_t nv = w / VL_##S;                                                         \
            for (int64_t q = 0; q < nv; q++) av[q] = (VT){0};                                                    \
            const T *bk = (const T *)g->B + j0; int64_t k = 0;                                                    \
            if (ANX_KERNEL && VB == 32 && (nv & 1) == 0) {         /* ANX: its own loop, y and b streamed, x in a register */ \
                for (; k < g->K; k++, bk += g->ldb) {                                                             \
                    T x = at_a_##S(g, 0, k);                                                                      \
                    __builtin_anx_axpy((int)sizeof(T), nv / 2, (T *)av, bk, &x, &x);                              \
                }                                                                                                 \
            }                                                                                                     \
            for (; k + 2 <= g->K; k += 2, bk += 2 * g->ldb) {                                                     \
                VT x0 = (VT){0} + at_a_##S(g, 0, k), x1 = (VT){0} + at_a_##S(g, 0, k + 1);                         \
                const T *bk1 = bk + g->ldb;                                                                       \
                for (int64_t q = 0; q < nv; q++) {                                                                \
                    VT y0, y1; memcpy(&y0, bk + q * VL_##S, VB); memcpy(&y1, bk1 + q * VL_##S, VB);               \
                    av[q] += x0 * y0 + x1 * y1;                                                                   \
                }                                                                                                 \
            }                                                                                                     \
            for (; k < g->K; k++, bk += g->ldb) {                                                                 \
                VT x0 = (VT){0} + at_a_##S(g, 0, k);                                                              \
                for (int64_t q = 0; q < nv; q++) { VT y0; memcpy(&y0, bk + q * VL_##S, VB); av[q] += x0 * y0; }   \
            }                                                                                                     \
            T *o = C + j0;                                                                                        \
            for (int64_t q = 0; q < nv; q++) {                                                                    \
                VT v = av[q]; if (g->add) { VT p0; memcpy(&p0, o + q * VL_##S, VB); v += p0; }                    \
                memcpy(o + q * VL_##S, &v, VB);                                                                   \
            }                                                                                                     \
            if (nv * VL_##S < w) rowvec_##S(g, 0, j0 + nv * VL_##S, j1, C);                                       \
            return;                                                                                               \
        }                                                                                                         \
        T acc[512]; for (int64_t j = 0; j < w; j++) acc[j] = 0;                                                   \
        for (int64_t k = 0; k < g->K; k++) {                                                                      \
            T x = at_a_##S(g, 0, k);                                                                              \
            if (!g->tb) { const T *b = (const T *)g->B + k * g->ldb + j0; for (int64_t j = 0; j < w; j++) acc[j] += x * b[j]; } \
            else for (int64_t j = 0; j < w; j++) acc[j] += x * at_b_##S(g, k, j0 + j);                          \
        }                                                                                                         \
        for (int64_t j = 0; j < w; j++) C[(j0 + j)] = g->add ? C[j0 + j] + acc[j] : acc[j];                       \
        return;                                                                                                   \
    }                                                                                                             \
    int64_t i0 = t * r->step, i1 = i0 + r->step < g->M ? i0 + r->step : g->M;                                     \
    for (int64_t i = i0; i < i1; i++) {                                                                           \
        T *c = C + i * g->ldc;                                                                                    \
        if (r->bt) {                                  /* a few columns: dot products with B's columns, side by side */ \
            const T *a = (const T *)g->A + i * g->lda;                                                            \
            for (int64_t j = 0; j < g->N; j++) {                                                                  \
                const T *b = r->bt + j * g->K; VT v0 = (VT){0}, v1 = (VT){0}; int64_t k = 0;                      \
                if (ANX_KERNEL && VB == 32) { int64_t it = g->K / (2 * VL_##S); __builtin_anx_vdot((int)sizeof(T), it, a, b, &v0, &v1); k = it * 2 * VL_##S; } \
                else for (; k + 2 * VL_##S <= g->K; k += 2 * VL_##S) {                                            \
                    VT x0, x1, y0, y1; memcpy(&x0, a + k, VB); memcpy(&x1, a + k + VL_##S, VB);                   \
                    memcpy(&y0, b + k, VB); memcpy(&y1, b + k + VL_##S, VB); v0 += x0 * y0; v1 += x1 * y1;        \
                }                                                                                                 \
                v0 += v1; T v = 0; for (int q = 0; q < VL_##S; q++) v += v0[q];                                   \
                for (; k < g->K; k++) v += a[k] * b[k];                                                           \
                c[j] = g->add ? c[j] + v : v;                                                                     \
            }                                                                                                     \
            continue;                                                                                             \
        }                                                                                                         \
        if (g->N == 1) {                              /* a row of A dot the column of B */                       \
            T v = 0; int64_t k = 0;                                                                               \
            if (!g->ta && (g->tb || g->ldb == 1)) {                                                               \
                const T *a = (const T *)g->A + i * g->lda, *b = (const T *)g->B; VT v0 = (VT){0}, v1 = (VT){0};  \
                if (ANX_KERNEL && VB == 32) { int64_t it = g->K / (2 * VL_##S); __builtin_anx_vdot((int)sizeof(T), it, a, b, &v0, &v1); k = it * 2 * VL_##S; } \
                else for (; k + 2 * VL_##S <= g->K; k += 2 * VL_##S) {                                            \
                    VT x0, x1, y0, y1; memcpy(&x0, a + k, VB); memcpy(&x1, a + k + VL_##S, VB);                   \
                    memcpy(&y0, b + k, VB); memcpy(&y1, b + k + VL_##S, VB); v0 += x0 * y0; v1 += x1 * y1;        \
                }                                                                                                 \
                v0 += v1; for (int q = 0; q < VL_##S; q++) v += v0[q];                                            \
            }                                                                                                     \
            for (; k < g->K; k++) v += at_a_##S(g, i, k) * at_b_##S(g, k, 0);                                     \
            c[0] = g->add ? c[0] + v : v;                                                                         \
            continue;                                                                                             \
        }                                                                                                         \
        if (!g->tb) { rowvec_##S(g, i, 0, g->N, c); continue; }   /* thin K / few rows: vectors over the columns */ \
        for (int64_t j0 = 0; j0 < g->N; j0 += 256) {  /* thin K: C[i, j..] = sum_k A[i, k] * B[k, j..], once */ \
            int64_t w = g->N - j0 < 256 ? g->N - j0 : 256; T acc[256];                                            \
            for (int64_t j = 0; j < w; j++) acc[j] = g->add ? c[j0 + j] : (T)0;                                   \
            for (int64_t k = 0; k < g->K; k++) {                                                                  \
                T x = at_a_##S(g, i, k);                                                                          \
                if (!g->tb) { const T *b = (const T *)g->B + k * g->ldb + j0; for (int64_t j = 0; j < w; j++) acc[j] += x * b[j]; } \
                else for (int64_t j = 0; j < w; j++) acc[j] += x * at_b_##S(g, k, j0 + j);                       \
            }                                                                                                     \
            memcpy(c + j0, acc, sizeof(T) * (size_t)w);                                                           \
        }                                                                                                         \
    }                                                                                                             \
}                                                                                                                 \
/* small and medium products (B not transposed, at least one NR-wide column block): A packed once per row block    \
   (cheap: M x K), B read where it lies by the micro-kernel, the last narrow columns through a small packed panel;  \
   the row blocks split over the cores when it pays */                                                            \
typedef struct { const GemmP *g; int64_t nfull; const T *Btail; } Dir_##S;                                       \
static void direct_task_##S(void *p, int64_t ib) {                                                                \
    Dir_##S *d = (Dir_##S *)p; const GemmP *g = d->g;                                                            \
    static _Thread_local T Ap[MR * KC] __attribute__((aligned(64)));                                              \
    const T *B = (const T *)g->B; T *C = (T *)g->C;                                                              \
    int64_t i0 = ib * MR, mr = g->M - i0 < MR ? g->M - i0 : MR;                                                   \
    for (int64_t pc = 0; pc < g->K; pc += KC) {                                                                   \
        int64_t kc = g->K - pc < KC ? g->K - pc : KC; int add = g->add || pc > 0;                                 \
        if (ANX_KERNEL && g->M >= MR && !g->ta) {   /* ANX's kernels: A's rows read in place, no packing        \
            (for small products packing A cost more than the multiply-adds); a last block of fewer rows is the    \
            matrix's last 8 rows, the ones the block before did skipped (bits 24-31) */                           \
            int64_t skip = MR - mr, r0 = i0 - skip;                                                               \
            const T *Ar = (const T *)g->A + r0 * g->lda + pc;                                                     \
            int64_t es = (int64_t)sizeof(T), la = (g->lda << 32) | (skip << 24), j = 0;                          \
            for (; j < d->nfull; j += NR_##S) {                                                                   \
                if (!skip) __builtin_anx_gemmd(GKS(T) + 500, kc, Ar, B + pc * g->ldb + j, g->ldb * es,            \
                                               C + r0 * g->ldc + j, g->ldc * es, add | la);                       \
                else __builtin_anx_gemmd(GKS(T) + 700, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                  \
                                         C + r0 * g->ldc + j, g->ldc * es,                                        \
                                         add | ((int64_t)NR_##S << 8) | ((int64_t)MR << 16) | la);               \
            }                                                                                                     \
            if (j < g->N) {                                                                                       \
                int64_t nr = g->N - j, how = add | (nr << 8) | ((int64_t)MR << 16) | la;                         \
                if (!d->Btail && nr <= VL_##S)        /* (the kernel's kind: a constant, so two calls) */         \
                    __builtin_anx_gemmd(GKS(T) + 600, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                   \
                                        C + r0 * g->ldc + j, g->ldc * es, how);                                   \
                else if (!d->Btail)                                                                               \
                    __builtin_anx_gemmd(GKS(T) + 700, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                   \
                                        C + r0 * g->ldc + j, g->ldc * es, how);                                   \
                else if (nr <= VL_##S) __builtin_anx_gemmd(GKS(T) + 600, kc, Ar, d->Btail + pc * NR_##S, NR_##S * es, \
                                                    C + r0 * g->ldc + j, g->ldc * es, how);                       \
                else __builtin_anx_gemmd(GKS(T) + 700, kc, Ar, d->Btail + pc * NR_##S, NR_##S * es,               \
                                         C + r0 * g->ldc + j, g->ldc * es, how);                                  \
            }                                                                                                     \
            continue;                                                                                             \
        }                                                                                                                  \
        if (ANX_KERNEL && g->M >= MR && g->ta) {    /* A transposed (backpropagation's A^T @ g): its columns   \
            read in place as well, k steps lda apart (kinds 800-1000) */                                          \
            int64_t skip = MR - mr, r0 = i0 - skip;                                                               \
            const T *Ar = (const T *)g->A + pc * g->lda + r0;                                                     \
            int64_t es = (int64_t)sizeof(T), la = (g->lda << 32) | (skip << 24), j = 0;                          \
            for (; j < d->nfull; j += NR_##S) {                                                                   \
                if (!skip) __builtin_anx_gemmd(GKS(T) + 800, kc, Ar, B + pc * g->ldb + j, g->ldb * es,            \
                                               C + r0 * g->ldc + j, g->ldc * es, add | la);                       \
                else __builtin_anx_gemmd(GKS(T) + 1000, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                  \
                                         C + r0 * g->ldc + j, g->ldc * es,                                        \
                                         add | ((int64_t)NR_##S << 8) | ((int64_t)MR << 16) | la);               \
            }                                                                                                     \
            if (j < g->N) {                                                                                       \
                int64_t nr = g->N - j, how = add | (nr << 8) | ((int64_t)MR << 16) | la;                         \
                if (!d->Btail && nr <= VL_##S)        /* (the kernel's kind: a constant, so two calls) */         \
                    __builtin_anx_gemmd(GKS(T) + 900, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                   \
                                        C + r0 * g->ldc + j, g->ldc * es, how);                                   \
                else if (!d->Btail)                                                                               \
                    __builtin_anx_gemmd(GKS(T) + 1000, kc, Ar, B + pc * g->ldb + j, g->ldb * es,                   \
                                        C + r0 * g->ldc + j, g->ldc * es, how);                                   \
                else if (nr <= VL_##S) __builtin_anx_gemmd(GKS(T) + 900, kc, Ar, d->Btail + pc * NR_##S, NR_##S * es, \
                                                    C + r0 * g->ldc + j, g->ldc * es, how);                       \
                else __builtin_anx_gemmd(GKS(T) + 1000, kc, Ar, d->Btail + pc * NR_##S, NR_##S * es,               \
                                         C + r0 * g->ldc + j, g->ldc * es, how);                                  \
            }                                                                                                     \
            continue;                                                                                             \
        }                                                                                                         \
        pack_a_##S(g, i0, mr, pc, kc, Ap);                                                                        \
        int64_t j = 0;                                                                                            \
        for (; j < d->nfull; j += NR_##S)                                                                         \
            kerns_##S(kc, Ap, B + pc * g->ldb + j, g->ldb, C + i0 * g->ldc + j, g->ldc, (int)mr, add);            \
        if (j < g->N && !d->Btail && g->N - j <= VL_##S)   /* (AVX-512: B in place, its last vector masked) */  \
            __builtin_anx_gemmd(GKS(T) + 300, kc, Ap, B + pc * g->ldb + j, g->ldb * (int64_t)sizeof(T),            \
                                C + i0 * g->ldc + j, g->ldc * (int64_t)sizeof(T),                                  \
                                add | ((g->N - j) << 8) | (mr << 16));                                            \
        else if (j < g->N && !d->Btail)                                                                           \
            __builtin_anx_gemmd(GKS(T) + 400, kc, Ap, B + pc * g->ldb + j, g->ldb * (int64_t)sizeof(T),            \
                                C + i0 * g->ldc + j, g->ldc * (int64_t)sizeof(T),                                  \
                                add | ((g->N - j) << 8) | (mr << 16));                                            \
        else if (j < g->N)                    /* the last narrow columns: packed once for all row blocks */       \
            kern_##S(kc, Ap, d->Btail + pc * NR_##S, C + i0 * g->ldc + j, g->ldc, (int)mr, (int)(g->N - j), add); \
    }                                                                                                             \
}                                                                                                                 \
static void direct_##S(const GemmP *g, int th) {                                                                  \
    Dir_##S d = {g, g->N / NR_##S * NR_##S, NULL};                                                                \
    T *bt = NULL;                                                                                                 \
    if (d.nfull < g->N && !ANX_KERNEL) {   /* (packed per row block it cost more than the product              \
        for N = 100; ANX's kernels read it in place, the last vector's loads masked) */                           \
        bt = (T *)ALLOC64(sizeof(T) * (size_t)(g->K * NR_##S));                                                   \
        for (int64_t pc = 0; pc < g->K; pc += KC) {                                                               \
            int64_t kc = g->K - pc < KC ? g->K - pc : KC;                                                         \
            pack_b_##S(g, pc, kc, d.nfull, g->N - d.nfull, 0, bt + pc * NR_##S);                                  \
        }                                                                                                         \
        d.Btail = bt;                                                                                             \
    }                                                                                                             \
    int64_t blocks = (g->M + MR - 1) / MR;                                                                        \
    if (th > 1 && blocks > 1) a_parallel(direct_task_##S, &d, blocks);                                            \
    else for (int64_t b = 0; b < blocks; b++) direct_task_##S(&d, b);                                            \
    if (bt) FREE64(bt);                                                                                           \
}                                                                                                                 \
GEMM_AVX_DECL(S)                                                                                                  \
static void run_##S(const GemmP *g, int parallel) {                                                               \
    if (g->M <= 0 || g->N <= 0) return;                                                                           \
    GEMM_AVX_GO(S)                                                                                                \
    if (g->K <= 0) { if (!g->add) for (int64_t i = 0; i < g->M; i++) memset((T *)g->C + i * g->ldc, 0, sizeof(T) * (size_t)g->N); return; } \
    if (VB == 32 && z_try_##S(g, parallel)) return;          /* AVX-512: from 8 x 8 up (tiny ones included) */  \
    if (ANX_KERNEL && !g->tb && g->M >= 2 && g->N >= 2 && g->M * g->N * g->K >= 32 &&                            \
        (double)g->M * g->N * g->K <= (VB == 64 ? Z_DIRECT_WORK : sizeof(T) == 8 ? A2_DIRECT_WORK_D : A2_DIRECT_WORK)) {                              \
        direct_##S(g, parallel && (double)g->M * g->N * g->K > 1.5e6 ? a_threads() : 1); return; }              \
    if (!g->ta && !g->tb && g->M <= 16 && g->N <= 16 && g->K <= 16 && g->M * g->N * g->K <= 1024) {   /* tiny: straight from A and B, no set-up */ \
        const T *A = (const T *)g->A, *B = (const T *)g->B; T *C = (T *)g->C; int64_t N = g->N;                  \
        for (int64_t i = 0; i < g->M; i++) {                                                                      \
            T acc[16] = {0}; const T *a = A + i * g->lda;                                                         \
            for (int64_t k = 0; k < g->K; k++) { T x = a[k]; const T *b = B + k * g->ldb; for (int64_t j = 0; j < N; j++) acc[j] += x * b[j]; } \
            T *c = C + i * g->ldc; if (g->add) for (int64_t j = 0; j < N; j++) c[j] += acc[j]; else for (int64_t j = 0; j < N; j++) c[j] = acc[j]; \
        }                                                                                                         \
        return;                                                                                                   \
    }                                                                                                             \
    double work = (double)g->M * g->N * g->K; int th = parallel && work > 1.5e6 ? a_threads() : 1;   /* below ~115^3 waking threads costs more than it saves */                  \
    if (g->N <= 8 && g->N > 1 && g->K >= 32 && g->M >= 8 && !g->ta) {   /* a few columns: B's columns side by side */ \
        T *bt = (T *)malloc(sizeof(T) * (size_t)(g->N * g->K));                                                   \
        for (int64_t k = 0; k < g->K; k++) for (int64_t j = 0; j < g->N; j++) bt[j * g->K + k] = at_b_##S(g, k, j); \
        int64_t tasks = th > 1 ? th * 4 : 1; if (tasks > g->M) tasks = g->M;                                      \
        Rows_##S r = {g, (g->M + tasks - 1) / tasks, bt}; tasks = (g->M + r.step - 1) / r.step;                    \
        if (th > 1 && tasks > 1) a_parallel(rows_task_##S, &r, tasks); else for (int64_t t = 0; t < tasks; t++) rows_task_##S(&r, t); \
        free(bt); return;                                                                                         \
    }                                                                                                             \
    if (g->M == 1 || g->N == 1 || (!ANX_KERNEL && (g->K <= 8 || (g->K <= 32 && g->N >= 2048) || (g->M < 4 && !g->ta)))) { \
        Rows_##S r = {g, 1, NULL};                                                                                      \
        int64_t tasks;                                                                                            \
        if (g->M == 1) { r.step = 512; tasks = (g->N + 511) / 512; }                                              \
        else { tasks = th > 1 ? th * 4 : 1; if (tasks > g->M) tasks = g->M; r.step = (g->M + tasks - 1) / tasks; tasks = (g->M + r.step - 1) / r.step; } \
        if (th > 1 && tasks > 1) a_parallel(rows_task_##S, &r, tasks); else for (int64_t t = 0; t < tasks; t++) rows_task_##S(&r, t); \
        return;                                                                                                   \
    }                                                                                                             \
    if (!g->tb && g->N >= (VB == 64 ? VL_##S : NR_##S) && g->M >= MR && work <= (VB == 64 ? Z_DIRECT_WORK : DIRECT_WORK)) { direct_##S(g, th); return; }  /* small, medium: \
                                                                                                  no packing of B */ \
    packed_##S(g, th > 1);                                                                                        \
}                                                                                                                 \
/* C (ldc) = / += op(A) @ op(B): op = transpose when ta / tb; A is M x K as used (K x M stored when ta) */        \
GEMM_API void a_gemm_ex_##S(int ta, int tb, int64_t M, int64_t N, int64_t K, const T *A, int64_t lda, const T *B, int64_t ldb, \
                   T *C, int64_t ldc, int add, int parallel) {                                                    \
    GemmP g = {ta, tb, M, N, K, lda, ldb, ldc, A, B, C, add};                                                     \
    run_##S(&g, parallel);                                                                                        \
}                                                                                                                 \
/* C = A (M x K) @ B (K x N), or C += with add; all row-major and contiguous */                                    \
GEMM_API void a_gemm_##S(const T *A, const T *B, T *C, int64_t M, int64_t N, int64_t K, int parallel, int add) {  \
    a_gemm_ex_##S(0, 0, M, N, K, A, K, B, N, C, N, add, parallel);                                                \
}                                                                                                                 \
/* n products of any sizes at once: the small ones run one per core, the large ones use every core in turn */    \
typedef struct { const GemmP *ps; } Batch_##S;                                                                    \
static void batch_task_##S(void *p, int64_t t) { run_##S(&((Batch_##S *)p)->ps[t], 0); }                          \
GEMM_API void a_gemm_batch_##S(int64_t n, const int *ta, const int *tb, const int64_t *M, const int64_t *N, const int64_t *K, \
                      const T *const *A, const int64_t *lda, const T *const *B, const int64_t *ldb, T *const *C,  \
                      const int64_t *ldc, int add) {                                                              \
    GemmP *ps = (GemmP *)malloc(sizeof(GemmP) * (size_t)(n > 0 ? n : 1)); int64_t small = 0;                      \
    for (int64_t i = 0; i < n; i++) {                                                                             \
        GemmP g = {ta ? ta[i] : 0, tb ? tb[i] : 0, M[i], N[i], K[i], lda ? lda[i] : (ta && ta[i] ? M[i] : K[i]),  \
                   ldb ? ldb[i] : (tb && tb[i] ? K[i] : N[i]), ldc ? ldc[i] : N[i], A[i], B[i], C[i], add};       \
        if ((double)M[i] * N[i] * K[i] >= 4e6) run_##S(&g, 1);         /* big enough to fill the cores alone */   \
        else ps[small++] = g;                                                                                     \
    }                                                                                                             \
    Batch_##S b = {ps}; a_parallel(batch_task_##S, &b, small);                                                    \
    free(ps);                                                                                                     \
}
GEMM_T(double, d, vd_t)
GEMM_T(float, f, vf_t)
#if defined(APSI_GEMM_AVX_COPY) && APSI_GEMM_AVX_COPY == 1
void a_gemm_avx_run_d(const GemmP *g, int parallel) { run_d(g, parallel); }
void a_gemm_avx_run_f(const GemmP *g, int parallel) { run_f(g, parallel); }
#elif defined(APSI_GEMM_AVX_COPY)
void a_gemm_avx1_run_d(const GemmP *g, int parallel) { run_d(g, parallel); }
void a_gemm_avx1_run_f(const GemmP *g, int parallel) { run_f(g, parallel); }
#endif
/* the row update of a product with int8 weights (precision.qmatmul): y[0..n) += x * b[0..n), the bytes widened
   to floats in the vector registers, so the weights cross memory at one byte a number (AVX2: ANX's dq8 kernel) */
#if defined(APSI_GEMM_AVX_COPY) && APSI_GEMM_AVX_COPY == 1 && ANX_KERNEL
void a_gemm_avx_qaxpy8(int64_t n, float *y, const int8_t *b, float x) {
    int64_t it = n / 16; float xs = x;
    if (it > 0) __builtin_anx_dq8(4, it, y, b, &xs, 0);
    for (int64_t j = it * 16; j < n; j++) y[j] += x * (float)b[j];
}
#elif !defined(APSI_GEMM_AVX_COPY)
void a_gemm_avx_qaxpy8(int64_t n, float *y, const int8_t *b, float x);
#if defined(__ANXC__) && defined(__AVX__) && ANX_KERNEL
static int qax_avx2 = -1;                       /* (the runtime built for this processor: AVX2 itself, checked once) */
#endif
void a_qaxpy8(int64_t n, float *y, const int8_t *b, float x) {
#if GEMM_DISPATCH
    if (gemm_avx() >= 2) { a_gemm_avx_qaxpy8(n, y, b, x); return; }
#elif defined(__ANXC__) && defined(__AVX__) && ANX_KERNEL
    if (qax_avx2 < 0) {
        uint32_t r1[4] = {0}, r7[4] = {0};
        __builtin_anx_cpuid(0, 0, r1);
        int top = (int)r1[0];
        __builtin_anx_cpuid(1, 0, r1);
        if (top >= 7) __builtin_anx_cpuid(7, 0, r7);
        qax_avx2 = ((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1) && ((r1[2] >> 27) & 1);   /* AVX2, FMA, OSXSAVE */
    }
    if (qax_avx2) {
        int64_t it = n / 16; float xs = x;
        if (it > 0) __builtin_anx_dq8(4, it, y, b, &xs, 0);
        for (int64_t j = it * 16; j < n; j++) y[j] += x * (float)b[j];
        return;
    }
#endif
    for (int64_t j = 0; j < n; j++) y[j] += x * (float)b[j];
}
/* four rows at once: y += x[0] b[0..n) + x[1] b[ldb..] + x[2] b[2 ldb..] + x[3] b[3 ldb..] (y crosses once) */
int a_qaxpy8x4(int64_t n, float *y, const int8_t *b, int64_t ldb, const float *x) {
#if defined(__ANXC__) && defined(__AVX__) && ANX_KERNEL && !GEMM_DISPATCH
    if (qax_avx2 > 0) {
        int64_t it = n / 16;
        if (it > 0) __builtin_anx_dq8x4(4, it, y, b, x, (void *)(intptr_t)ldb);
        for (int64_t j = it * 16; j < n; j++) y[j] += x[0] * b[j] + x[1] * b[ldb + j] + x[2] * b[2 * ldb + j] + x[3] * b[3 * ldb + j];
        return 1;
    }
#endif
    (void)n; (void)y; (void)b; (void)ldb; (void)x;
    return 0;                                   /* (not here: four single rows instead) */
}
#endif
#if ANX_KERNEL
#undef VB
#undef MR
#define VB 64
#define MR 8
typedef double vdz_t __attribute__((vector_size(64), aligned(8)));
typedef float vfz_t __attribute__((vector_size(64), aligned(4)));
GEMM_T(double, zd, vdz_t)
GEMM_T(float, zf, vfz_t)
#undef VB
#undef MR
#define VB 32
#define MR 6
static int gemm_z = -1;
static int has_z(void) {
    if (gemm_z < 0) {
        uint32_t r1[4] = {0}, r7[4] = {0};
        __builtin_anx_cpuid(1, 0, r1); __builtin_anx_cpuid(7, 0, r7);
        const char *e = getenv("APSI_AVX512");
        int ok = ((r7[1] >> 16) & 1) && ((r1[2] >> 27) & 1) && !(e && e[0] == '0');   /* AVX512F, OSXSAVE */
        if (ok) ok = (__builtin_anx_xgetbv(0) & 0xE6) == 0xE6;    /* the system saves the ymm, zmm and k registers */
        gemm_z = ok;
    }
    return gemm_z;
}
/* worth it once the product fills a few 8 x 2-vector tiles; the shapes the AVX2 paths keep (one row, one column,
   a thin K) never come here */
/* from 8 x 8 up, and small ones (2 x 2 ...) too: one masked tile beats the scalar loops */
#define Z_OK(g) (!(g)->ta && (((g)->M >= 8 && (g)->N >= 8) || ((g)->M >= 2 && (g)->N >= 2 &&                     \
                 (double)(g)->M * (g)->N * (g)->K <= 65536.0 && (g)->M * (g)->N * (g)->K >= 32)) && has_z())
static int z_try_d(const GemmP *g, int parallel) { if (!Z_OK(g)) return 0; run_zd(g, parallel); return 1; }
static int z_try_f(const GemmP *g, int parallel) { if (!Z_OK(g)) return 0; run_zf(g, parallel); return 1; }
#else
static int z_try_d(const GemmP *g, int parallel) { (void)g; (void)parallel; return 0; }
static int z_try_f(const GemmP *g, int parallel) { (void)g; (void)parallel; return 0; }
#endif

#ifndef APSI_GEMM_AVX_COPY
/* ================================================================== for @native functions (aot/llvm_native.py)
   The typed machine code of an @native function reports errors in apsi_err and hands loop nests it recognised as
   a matrix product to apsi_gemm (as apsi/native/engine.py does under the Python host). A tensor is described by
   {data, base, shape[2], strides[2]} (strides in elements). 0: done here; 1: the loops must run (nothing written). */
int64_t apsi_err[8];
/* the lowest stack address machine code may reach (recursive functions compiled without @native check it at each
   call and hand the call to the ordinary body, which reports the recursion depth, instead of overrunning the
   stack); set by a_init from the ordinary code's own limit; 0: no check */
uintptr_t apsi_native_stack_floor;
static int lay(const int64_t *d, int *trans, int64_t *ld) {
    if (d[5] == 1) { *trans = 0; *ld = d[4]; return 1; }
    if (d[4] == 1) { *trans = 1; *ld = d[5]; return 1; }
    return 0;
}
int64_t apsi_gemm(int64_t code, void *da, void *db, void *dc, int64_t M, int64_t N, int64_t K) {
    const int64_t *a = (const int64_t *)da, *b = (const int64_t *)db, *c = (const int64_t *)dc;
    int f64 = code / 100 == 8, mode = (int)(code % 100), ta, tb, tc; int64_t lda, ldb, ldc, es = f64 ? 8 : 4;
    if (M <= 0) return 0;
    if (K > 0 && (M > a[2] || K > a[3])) return 1;
    if (N <= 0) return 0;
    if (M > c[2] || N > c[3] || (K > 0 && (K > b[2] || N > b[3]))) return 1;
    if (!lay(a, &ta, &lda) || !lay(b, &tb, &ldb) || !lay(c, &tc, &ldc) || tc) return 1;
    char *cp = (char *)(intptr_t)c[0], *ce = cp + ((c[2] - 1) * c[4] + (c[3] - 1) * c[5] + 1) * es;
    for (int w = 0; w < 2; w++) {                              /* C must not overlap A or B */
        const int64_t *d = w ? b : a; char *p = (char *)(intptr_t)d[0], *e = p + ((d[2] - 1) * d[4] + (d[3] - 1) * d[5] + 1) * es;
        if (p < ce && cp < e) return 1;
    }
    if (K <= 0) { if (mode == 1) for (int64_t i = 0; i < M; i++) memset(cp + i * ldc * es, 0, (size_t)(N * es)); return 0; }
    if (f64) a_gemm_ex_d(ta, tb, M, N, K, (const double *)(intptr_t)a[0], lda, (const double *)(intptr_t)b[0], ldb, (double *)cp, ldc, mode != 1, 1);
    else a_gemm_ex_f(ta, tb, M, N, K, (const float *)(intptr_t)a[0], lda, (const float *)(intptr_t)b[0], ldb, (float *)cp, ldc, mode != 1, 1);
    return 0;
}
/* parallel for inside @native code (aot/llvm_native.py): chunks [0, n) of [lo, hi) on every core, the same chunk
   boundaries as under the Python host (apsi/native/engine.py apsi_runner), so reductions add up in the same order */
typedef struct { void (*fn)(void *, int64_t, int64_t, int64_t); void *ctx; int64_t lo, base, rem; } NatPar;
static void natpar_task(void *p, int64_t id) {
    NatPar *q = (NatPar *)p;
    if (__atomic_load_n(&apsi_err[0], __ATOMIC_RELAXED)) return;
    int64_t extra = id < q->rem ? id : q->rem, a = q->lo + id * q->base + extra, b = a + q->base + (id < q->rem);
    q->fn(q->ctx, a, b, id);
}
static int64_t par_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (int64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
#endif
}
typedef struct { NatPar *q; int64_t off; } NatOff;
static void natoff_task(void *p, int64_t id) { NatOff *o = (NatOff *)p; natpar_task(o->q, id + o->off); }
/* The first chunks run in the calling thread; when they have taken more than 30 µs, the rest go to the pool. A
   short loop (a few µs of work) so never pays for waking threads, and the chunks are the same either way, so the
   results are too. */
void apsi_parallel(void *chunk, void *ctx, int64_t lo, int64_t hi, int64_t n) {
    if (n <= 0) return;
    NatPar q = {(void (*)(void *, int64_t, int64_t, int64_t))chunk, ctx, lo, (hi - lo) / n, (hi - lo) % n};
    int64_t k = 0;
    if (a_threads() > 1) {
        int64_t t0 = par_now_ns();
        while (k < n) {
            natpar_task(&q, k++);
            if (par_now_ns() - t0 > 30000) break;
        }
        if (k < n) { NatOff o = {&q, k}; a_parallel(natoff_task, &o, n - k); }
        return;
    }
    a_parallel(natpar_task, &q, n);
}
#endif
