/* Apsi's C library: malloc and friends.

   Blocks of up to 256 KB come in size classes (16-byte steps to 1 KB, then four classes per power of two) carved
   from 4 MB regions; each thread keeps its own free lists (no lock on the common path), a thread with too many
   free blocks of a class gives half back to the shared list. Larger blocks are their own mapping (realloc grows
   them with mremap: no copy). Every block has a 16-byte header before it: its class, or its mapping's size. */
#include "sys.h"

void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);

#define NCLASS 96
#define SMALL_MAX (256u << 10)
#define LARGE_FLAG (1ULL << 63)
#define ALIGNED_MARK 0xA11A11A11A11ULL
#define REGION (4u << 20)

static size_t class_size[NCLASS];
static int nclass;
static unsigned char class_of_16[65];                  /* s <= 1024: (s + 15) / 16 -> class */

typedef struct Free { struct Free *next; } Free;
typedef struct { Free *head; int n; } Bin;
static __thread Bin cache[NCLASS];
static Free *shared[NCLASS];
static int shared_n[NCLASS];
static volatile int lock_;
static unsigned char *bump, *bump_end;

static void init_classes(void) {
    int k = 0;
    for (size_t s = 16; s <= 1024; s += 16) class_size[k++] = s;
    for (size_t p = 1024; p < SMALL_MAX; p *= 2)
        for (int q = 1; q <= 4; q++) class_size[k++] = p + p / 4 * (size_t)q;
    nclass = k;
    for (int s = 0; s <= 64; s++) class_of_16[s] = (unsigned char)(s ? s - 1 : 0);
}
static int class_for(size_t n) {
    if (n <= 1024) return class_of_16[(n + 15) >> 4];
    int lo = 64, hi = nclass - 1;                      /* the first class that holds n */
    while (lo < hi) { int m = (lo + hi) / 2; if (class_size[m] >= n) hi = m; else lo = m + 1; }
    return lo;
}

static void *map(size_t n) {
    long p = __sc6(SYS_mmap, 0, n, 3, 0x22, -1, 0);
    return (unsigned long)p > (unsigned long)-4096 ? 0 : (void *)p;
}

/* a few blocks of class c for this thread (the lock is held) */
static Free *refill(int c, int want) {
    Free *h = shared[c];
    int got = 0;
    Free *first = h, *last = 0;
    while (h && got < want) { last = h; h = h->next; got++; }
    if (got) {
        last->next = 0;
        shared[c] = h; shared_n[c] -= got;
        cache[c].n += got;
        return first;
    }
    size_t step = class_size[c] + 16;
    if (want * step > REGION / 4) want = (int)(REGION / 4 / step);
    if (want < 1) want = 1;
    if ((size_t)(bump_end - bump) < step * (size_t)want) {
        size_t rs = REGION;
        if (step * (size_t)want > rs) rs = (step * (size_t)want + __page_size - 1) / __page_size * __page_size;
        unsigned char *r = (unsigned char *)map(rs);
        if (!r) return 0;
        bump = r; bump_end = r + rs;
    }
    Free *out = 0;
    for (int k = 0; k < want; k++) {
        unsigned long long *hd = (unsigned long long *)bump;
        hd[0] = (unsigned long long)c; hd[1] = 0;
        Free *f = (Free *)(bump + 16);
        f->next = out; out = f;
        bump += step;
    }
    cache[c].n += want;
    return out;
}

void *malloc(size_t n) {
    if (!nclass) init_classes();                       /* (the main thread's first call: no other thread yet) */
    if (n <= SMALL_MAX) {
        int c = class_for(n ? n : 1);
        Bin *b = &cache[c];
        Free *f = b->head;
        if (!f) {
            int want = class_size[c] <= 1024 ? 64 : class_size[c] <= 16384 ? 8 : 2;
            __lock(&lock_);
            f = refill(c, want);
            __unlock(&lock_);
            if (!f) { *__errno_location() = 12; return 0; }
        }
        b->head = f->next;
        b->n--;
        return f;
    }
    size_t total = (n + 16 + __page_size - 1) / __page_size * __page_size;
    if (total < n) { *__errno_location() = 12; return 0; }
    unsigned long long *hd = (unsigned long long *)map(total);
    if (!hd) { *__errno_location() = 12; return 0; }
    hd[0] = LARGE_FLAG | total; hd[1] = 0;
    return hd + 2;
}

static void give_back(int c) {                         /* half of this thread's free blocks of class c */
    Bin *b = &cache[c];
    int k = b->n / 2;
    Free *h = b->head, *last = h;
    for (int i = 1; i < k; i++) last = last->next;
    b->head = last->next; b->n -= k;
    __lock(&lock_);
    last->next = shared[c]; shared[c] = h; shared_n[c] += k;
    __unlock(&lock_);
}

void free(void *p) {
    if (!p) return;
    unsigned long long *hd = (unsigned long long *)p - 2;
    if (hd[1] == ALIGNED_MARK) { free((void *)hd[0]); return; }
    if (hd[0] & LARGE_FLAG) { __sc2(SYS_munmap, hd, hd[0] & ~LARGE_FLAG); return; }
    int c = (int)hd[0];
    Bin *b = &cache[c];
    Free *f = (Free *)p;
    f->next = b->head; b->head = f; b->n++;
    if (b->n > (class_size[c] <= 1024 ? 512 : 32)) give_back(c);
}

/* a thread that ends gives its free blocks to the shared lists */
void __malloc_thread_end(void) {
    for (int c = 0; c < nclass; c++) {
        Bin *b = &cache[c];
        if (!b->head) continue;
        Free *last = b->head;
        while (last->next) last = last->next;
        __lock(&lock_);
        last->next = shared[c]; shared[c] = b->head; shared_n[c] += b->n;
        __unlock(&lock_);
        b->head = 0; b->n = 0;
    }
}

size_t malloc_usable_size(void *p) {
    if (!p) return 0;
    unsigned long long *hd = (unsigned long long *)p - 2;
    if (hd[1] == ALIGNED_MARK) return 0;
    if (hd[0] & LARGE_FLAG) return (size_t)(hd[0] & ~LARGE_FLAG) - 16;
    return class_size[hd[0]];
}

void *calloc(size_t a, size_t b) {
    size_t n = a * b;
    if (b && n / b != a) { *__errno_location() = 12; return 0; }
    void *p = malloc(n);
    if (!p) return 0;
    if (!(((unsigned long long *)p - 2)[0] & LARGE_FLAG)) memset(p, 0, n);   /* (a new mapping is zeros) */
    return p;
}

void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    if (!n) { free(p); return 0; }
    unsigned long long *hd = (unsigned long long *)p - 2;
    if (hd[1] != ALIGNED_MARK) {
        if (hd[0] & LARGE_FLAG) {
            size_t have = (size_t)(hd[0] & ~LARGE_FLAG);
            if (n > SMALL_MAX) {
                size_t total = (n + 16 + __page_size - 1) / __page_size * __page_size;
                if (total == have) return p;
                long r = __sc5(SYS_mremap, hd, have, total, 1, 0);       /* MREMAP_MAYMOVE */
                if ((unsigned long)r > (unsigned long)-4096) { *__errno_location() = 12; return 0; }
                unsigned long long *nh = (unsigned long long *)r;
                nh[0] = LARGE_FLAG | total;
                return nh + 2;
            }
        } else if (n <= class_size[hd[0]] && (hd[0] == 0 || n > class_size[hd[0]] / 2)) return p;
    }
    size_t old = malloc_usable_size(p);
    if (hd[1] == ALIGNED_MARK)                          /* (what the raw block holds past the aligned start) */
        old = malloc_usable_size((void *)hd[0]) - (size_t)((unsigned char *)p - (unsigned char *)hd[0]);
    void *q = malloc(n);
    if (!q) return 0;
    memcpy(q, p, old < n ? old : n);
    free(p);
    return q;
}

void *aligned_alloc(size_t al, size_t n) {
    if (al <= 16) return malloc(n);
    unsigned char *raw = (unsigned char *)malloc(n + al + 16);
    if (!raw) return 0;
    uintptr_t u = ((uintptr_t)raw + 16 + al - 1) & ~(uintptr_t)(al - 1);
    unsigned long long *hd = (unsigned long long *)u - 2;
    hd[0] = (unsigned long long)raw; hd[1] = ALIGNED_MARK;
    return (void *)u;
}
void *memalign(size_t al, size_t n) { return aligned_alloc(al, n); }
int posix_memalign(void **out, size_t al, size_t n) {
    void *p = aligned_alloc(al, n);
    if (!p) return 12;
    *out = p;
    return 0;
}
void *valloc(size_t n) { return aligned_alloc(__page_size, n); }
