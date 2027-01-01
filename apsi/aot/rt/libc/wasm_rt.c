/* The runtime of apsi build --wasm (with math.c): errno, memset/memcpy/memmove, and malloc: blocks from the linear memory past the module's data, grown by memory.grow.
   Sizes in classes of 16 bytes up to 1 KB, then powers of two; a freed block goes on its class's list. A block
   has an 16-byte header holding its class. One thread (WebAssembly without threads). */
typedef unsigned long size_t;

extern long __wasm_memory_grow(long pages);   /* (the back end's own: memory.grow and memory.size, in pages) */
extern long __wasm_memory_size(void);
extern long __wasm_heap_base(void);

#define NCLASS 96
static void *freelist[NCLASS];
static char *top, *limit;

static int class_of(size_t n, size_t *size) {
    if (n <= 1024) {
        size_t s = (n + 15) & ~(size_t)15;
        if (s == 0) s = 16;
        *size = s;
        return (int)(s / 16) - 1;                  /* 0..63 */
    }
    int k = 11;
    while (((size_t)1 << k) < n) k++;
    *size = (size_t)1 << k;
    return 64 + (k - 11);
}

static void *take(size_t bytes) {
    if (!top) {
        top = (char *)((__wasm_heap_base() + 15) & ~15L);
        limit = (char *)(__wasm_memory_size() * 65536);
    }
    while (top + bytes > limit) {
        long want = (long)((top + bytes - limit + 65535) / 65536);
        if (want < 16) want = 16;
        if (__wasm_memory_grow(want) < 0) return 0;
        limit += want * 65536;
    }
    char *p = top;
    top += bytes;
    return p;
}

void *malloc(size_t n) {
    size_t size;
    int c = class_of(n, &size);
    if (c >= NCLASS) return 0;
    void *b = freelist[c];
    if (b) {
        freelist[c] = *(void **)b;
        return b;
    }
    char *h = take(size + 16);
    if (!h) return 0;
    *(long *)h = c;
    *(long *)(h + 8) = (long)size;
    return h + 16;
}

void free(void *p) {
    if (!p) return;
    long c = *(long *)((char *)p - 16);
    *(void **)p = freelist[c];
    freelist[c] = p;
}

void *calloc(size_t n, size_t m) {
    size_t t = n * m;
    if (m && t / m != n) return 0;
    char *p = malloc(t);
    if (p) for (size_t i = 0; i < t; i++) p[i] = 0;
    return p;
}

void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    size_t old = (size_t)*(long *)((char *)p - 8);
    if (n <= old) return p;
    char *q = malloc(n);
    if (!q) return 0;
    for (size_t i = 0; i < old; i++) q[i] = ((char *)p)[i];
    free(p);
    return q;
}

void *memset(void *d, int c, size_t n) {
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}

void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}

void *memmove(void *d, const void *s, size_t n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    if (p < q) while (n--) *p++ = *q++;
    else { p += n; q += n; while (n--) *--p = *--q; }
    return d;
}

static int errno_v;
int *__errno_location(void) { return &errno_v; }

/* the parallel loops of the native compiler: one thread here, so the chunks in order (as jit_rt.c splits them) */
extern long long apsi_err[8];
void apsi_parallel(void *chunk, void *ctx, long long lo, long long hi, long long n) {
    void (*fn)(void *, long long, long long, long long) = (void (*)(void *, long long, long long, long long))chunk;
    long long len = hi - lo, base = len / n, rem = len % n;
    for (long long id = 0; id < n; id++) {
        if (apsi_err[0]) return;
        long long extra = id < rem ? id : rem;
        long long a = lo + id * base + extra;
        fn(ctx, a, a + base + (id < rem), id);
    }
}
