/* zlib for native programs (lib/_py/zlib.apsi, gzip.apsi). Included at the end of apsi_tensor.c.
   The system's zlib is used when there is one (libz.so.1, libz.dylib, zlib1.dll): the bytes are then the same as
   Python's, which uses that library too. Without it, Apsi's own deflate and inflate (RFC 1950 / 1951 / 1952) below:
   the streams are valid and Python reads them, but compressed bytes can differ from zlib's.
     __zlib("compress", data, level, wbits, memlevel, strategy) -> bytes
     __zlib("decompress", data, wbits, bufsize)                  -> bytes   (ValueError "zlib: ..." on bad data)
     __zlib("crc32", data, start)  __zlib("adler32", data, start) -> int
     __zlib("copen", level, wbits, memlevel, strategy) -> handle   __zlib("cfeed", h, data, flush) -> bytes
     __zlib("dopen", wbits) -> handle   __zlib("dfeed", h, data, max_length) -> [out, eof, unused, tail]
     __zlib("close", h)   __zlib("version") -> "1.3.1" (the system's) or "apsi"   __zlib("system") -> bool */
#ifdef _WIN32
#else
#include <dlfcn.h>
#endif

/* ---- the system's zlib, loaded when first needed */
typedef struct {
    const uint8_t *next_in; unsigned int avail_in; unsigned long total_in;
    uint8_t *next_out; unsigned int avail_out; unsigned long total_out;
    const char *msg; void *state; void *zalloc, *zfree, *opaque;
    int data_type; unsigned long adler, reserved;
} ZStream;
static struct {
    int tried, ok;
    const char *(*version)(void);
    int (*deflateInit2_)(ZStream *, int, int, int, int, int, const char *, int);
    int (*deflate)(ZStream *, int);
    int (*deflateEnd)(ZStream *);
    int (*inflateInit2_)(ZStream *, int, const char *, int);
    int (*inflate)(ZStream *, int);
    int (*inflateEnd)(ZStream *);
    unsigned long (*crc32)(unsigned long, const uint8_t *, unsigned int);
    unsigned long (*adler32)(unsigned long, const uint8_t *, unsigned int);
} zsys;
static int zsys_load(void) {
    if (zsys.tried) return zsys.ok;
    zsys.tried = 1;
    if (getenv("APSI_OWN_ZLIB")) return 0;                       /* tests: Apsi's own deflate and inflate */
#ifdef _WIN32
    static const char *names[] = {"zlib1.dll", "zlib.dll", NULL};
    HMODULE lib = NULL;
    for (int i = 0; names[i] && !lib; i++) lib = LoadLibraryA(names[i]);
#define ZSYM(f) (void *)GetProcAddress(lib, f)
#elif defined(__APPLE__)
    static const char *names[] = {"libz.1.dylib", "libz.dylib", "/usr/lib/libz.1.dylib", NULL};
    void *lib = NULL;
    for (int i = 0; names[i] && !lib; i++) lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
#define ZSYM(f) dlsym(lib, f)
#else
    static const char *names[] = {"libz.so.1", "libz.so", NULL};
    void *lib = NULL;
    for (int i = 0; names[i] && !lib; i++) lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
#define ZSYM(f) dlsym(lib, f)
#endif
    if (!lib) return 0;
    *(void **)&zsys.version = ZSYM("zlibVersion");
    *(void **)&zsys.deflateInit2_ = ZSYM("deflateInit2_");
    *(void **)&zsys.deflate = ZSYM("deflate");
    *(void **)&zsys.deflateEnd = ZSYM("deflateEnd");
    *(void **)&zsys.inflateInit2_ = ZSYM("inflateInit2_");
    *(void **)&zsys.inflate = ZSYM("inflate");
    *(void **)&zsys.inflateEnd = ZSYM("inflateEnd");
    *(void **)&zsys.crc32 = ZSYM("crc32");
    *(void **)&zsys.adler32 = ZSYM("adler32");
#undef ZSYM
    zsys.ok = zsys.version && zsys.deflateInit2_ && zsys.deflate && zsys.deflateEnd && zsys.inflateInit2_ &&
              zsys.inflate && zsys.inflateEnd && zsys.crc32 && zsys.adler32;
    return zsys.ok;
}

/* ---- a growing byte buffer and checksums */
typedef struct { uint8_t *b; size_t n, cap; } ZBuf;
static void zbuf_need(ZBuf *z, size_t k) {
    if (z->n + k <= z->cap) return;
    size_t c = z->cap ? z->cap : 4096;
    while (c < z->n + k) c *= 2;
    uint8_t *nb = (uint8_t *)realloc(z->b, c);
    if (!nb) { free(z->b); a_error("MemoryError", "zlib: out of memory"); }
    z->b = nb; z->cap = c;
}
static void zbuf_put(ZBuf *z, const uint8_t *p, size_t k) { zbuf_need(z, k); memcpy(z->b + z->n, p, k); z->n += k; }
static void zbuf_byte(ZBuf *z, int c) { zbuf_need(z, 1); z->b[z->n++] = (uint8_t)c; }
static AV zbuf_bytes(ZBuf *z) { AV r = a_bytes((const char *)z->b, (int64_t)z->n); free(z->b); z->b = NULL; z->n = z->cap = 0; return r; }

static uint32_t z_crc_table[256];
static uint32_t z_crc32(uint32_t crc, const uint8_t *p, size_t n) {
    if (!z_crc_table[1]) for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; z_crc_table[i] = c; }
    crc = ~crc;
    while (n--) crc = z_crc_table[(crc ^ *p++) & 255] ^ (crc >> 8);
    return ~crc;
}
static uint32_t z_adler32(uint32_t adler, const uint8_t *p, size_t n) {
    uint32_t a = adler & 0xFFFF, b = adler >> 16;
    while (n) {
        size_t k = n < 5552 ? n : 5552; n -= k;
        while (k--) { a += *p++; b += a; }
        a %= 65521; b %= 65521;
    }
    return (b << 16) | a;
}

/* ---- Apsi's own deflate: LZ77 with hash chains (lazy matching from level 4, as zlib), then per block the cheapest
   of stored, fixed and dynamic Huffman codes */
static const uint16_t z_len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t z_len_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t z_dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t z_dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
static const uint8_t z_cl_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

typedef struct { ZBuf out; uint32_t acc; int nb; } ZBits;
static void zb_bits(ZBits *w, uint32_t v, int k) {
    w->acc |= v << w->nb; w->nb += k;
    while (w->nb >= 8) { zbuf_byte(&w->out, (int)(w->acc & 255)); w->acc >>= 8; w->nb -= 8; }
}
static void zb_align(ZBits *w) { if (w->nb > 0) zb_bits(w, 0, 8 - w->nb); }
static uint32_t z_rev(uint32_t c, int len) { uint32_t r = 0; while (len--) { r = (r << 1) | (c & 1); c >>= 1; } return r; }

/* code lengths of at most `limit` bits for the counts (a Huffman tree; halved counts until it fits) */
static void z_lengths(const uint32_t *freq0, int n, int limit, uint8_t *len) {
    uint32_t freq[320]; int used = 0, last = -1;
    for (int i = 0; i < n; i++) { freq[i] = freq0[i]; len[i] = 0; if (freq[i]) { used++; last = i; } }
    if (used == 0) return;
    if (used == 1) { len[last] = 1; len[last == 0 ? 1 : 0] = 1; return; }   /* a complete code of two */
    for (;;) {
        uint64_t w[640]; int parent[640], alive[640], m = 0, leaf[320];
        for (int i = 0; i < n; i++) if (freq[i]) { w[m] = freq[i]; parent[m] = -1; alive[m] = 1; leaf[m] = i; m++; }
        int leaves = m, left = m;
        while (left > 1) {
            int a = -1, b = -1;
            for (int i = 0; i < m; i++) if (alive[i]) {
                if (a < 0 || w[i] < w[a]) { b = a; a = i; } else if (b < 0 || w[i] < w[b]) b = i;
            }
            alive[a] = alive[b] = 0; w[m] = w[a] + w[b]; parent[m] = -1; alive[m] = 1; parent[a] = parent[b] = m; m++; left--;
        }
        int maxl = 0;
        for (int i = 0; i < leaves; i++) { int d = 0; for (int p = i; parent[p] >= 0; p = parent[p]) d++; len[leaf[i]] = (uint8_t)d; if (d > maxl) maxl = d; }
        if (maxl <= limit) return;
        for (int i = 0; i < n; i++) if (freq[i]) freq[i] = (freq[i] >> 1) | 1;
    }
}
static void z_codes(const uint8_t *len, int n, uint16_t *code) {    /* canonical codes, bit-reversed for writing */
    int count[16] = {0}, next[16]; for (int i = 0; i < n; i++) count[len[i]]++;
    count[0] = 0; int c = 0;
    for (int b = 1; b < 16; b++) { c = (c + count[b - 1]) << 1; next[b] = c; }
    for (int i = 0; i < n; i++) code[i] = len[i] ? (uint16_t)z_rev((uint32_t)next[len[i]]++, len[i]) : 0;
}
static int z_len_code(int l) { int c = 0; while (c < 28 && z_len_base[c + 1] <= l) c++; return c; }
static int z_dist_code(int d) { int c = 0; while (c < 29 && z_dist_base[c + 1] <= d) c++; return c; }

typedef struct { uint16_t lit; uint16_t dist; } ZSym;     /* dist 0: a literal (lit < 256) or the length lit */

/* the code-length sequence of a dynamic block's two trees, run-length coded with 16 / 17 / 18 */
static int z_rle(const uint8_t *lens, int n, uint8_t *sym, uint8_t *extra) {
    int k = 0;
    for (int i = 0; i < n;) {
        int v = lens[i], r = 1;
        while (i + r < n && lens[i + r] == v) r++;
        int used = r;
        if (v == 0 && r >= 3) { int t = r > 138 ? 138 : r; if (t >= 11) { sym[k] = 18; extra[k++] = (uint8_t)(t - 11); } else { sym[k] = 17; extra[k++] = (uint8_t)(t - 3); } used = t; }
        else if (v != 0 && r >= 4) { sym[k] = (uint8_t)v; extra[k++] = 0; int t = r - 1 > 6 ? 6 : r - 1; sym[k] = 16; extra[k++] = (uint8_t)(t - 3); used = t + 1; }
        else { sym[k] = (uint8_t)v; extra[k++] = 0; used = 1; }
        i += used;
    }
    return k;
}

static void z_block(ZBits *w, const ZSym *s, int ns, const uint8_t *raw, size_t rlen, int final) {
    uint32_t lf[286] = {0}, df[30] = {0};
    for (int i = 0; i < ns; i++) {
        if (!s[i].dist) lf[s[i].lit]++;
        else { lf[257 + z_len_code(s[i].lit)]++; df[z_dist_code(s[i].dist)]++; }
    }
    lf[256] = 1;
    { int any = 0; for (int i = 0; i < 30; i++) any |= df[i] != 0; if (!any) df[0] = 1; }   /* (a distance tree, as zlib writes) */
    uint8_t ll[286], dl[30]; z_lengths(lf, 286, 15, ll); z_lengths(df, 30, 15, dl);
    int hlit = 286; while (hlit > 257 && !ll[hlit - 1]) hlit--;
    int hdist = 30; while (hdist > 1 && !dl[hdist - 1]) hdist--;
    uint8_t all[316]; memcpy(all, ll, (size_t)hlit); memcpy(all + hlit, dl, (size_t)hdist);
    uint8_t rs[316], rx[316]; int nr = z_rle(all, hlit + hdist, rs, rx);
    uint32_t cf[19] = {0}; for (int i = 0; i < nr; i++) cf[rs[i]]++;
    uint8_t cl[19]; z_lengths(cf, 19, 7, cl);
    int hclen = 19; while (hclen > 4 && !cl[z_cl_order[hclen - 1]]) hclen--;
    /* sizes in bits of the three ways to write the block */
    uint64_t dyn = 3 + 5 + 5 + 4 + 3 * (uint64_t)hclen, fix = 3;
    for (int i = 0; i < nr; i++) dyn += cl[rs[i]] + (rs[i] == 16 ? 2 : rs[i] == 17 ? 3 : rs[i] == 18 ? 7 : 0);
    for (int i = 0; i < 286; i++) if (lf[i]) {
        int fl = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        int ex = i > 256 ? z_len_extra[i - 257] : 0;
        dyn += (uint64_t)lf[i] * (ll[i] + ex); fix += (uint64_t)lf[i] * (fl + ex);
    }
    for (int i = 0; i < 30; i++) if (df[i]) { dyn += (uint64_t)df[i] * (dl[i] + z_dist_extra[i]); fix += (uint64_t)df[i] * (5 + z_dist_extra[i]); }
    uint64_t stored = 0; { size_t left = rlen; int first = 1; while (left || first) { size_t k = left > 65535 ? 65535 : left; stored += (first ? 8 : 40) + 32 + 8 * (uint64_t)k; left -= k; first = 0; } stored += 3; }
    if (stored < dyn && stored < fix) {
        size_t off = 0;
        do {
            size_t k = rlen - off > 65535 ? 65535 : rlen - off;
            int last = final && off + k == rlen;
            zb_bits(w, (uint32_t)last, 1); zb_bits(w, 0, 2); zb_align(w);
            zbuf_byte(&w->out, (int)(k & 255)); zbuf_byte(&w->out, (int)(k >> 8));
            zbuf_byte(&w->out, (int)(~k & 255)); zbuf_byte(&w->out, (int)((~k >> 8) & 255));
            zbuf_put(&w->out, raw + off, k); off += k;
        } while (off < rlen);
        return;
    }
    uint16_t lc[286], dc[30];
    if (fix <= dyn) {
        for (int i = 0; i < 286; i++) ll[i] = (uint8_t)(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
        for (int i = 0; i < 30; i++) dl[i] = 5;
        z_codes(ll, 286, lc); z_codes(dl, 30, dc);
        zb_bits(w, (uint32_t)final, 1); zb_bits(w, 1, 2);
    } else {
        z_codes(ll, 286, lc); z_codes(dl, 30, dc);
        uint16_t cc[19]; z_codes(cl, 19, cc);
        zb_bits(w, (uint32_t)final, 1); zb_bits(w, 2, 2);
        zb_bits(w, (uint32_t)(hlit - 257), 5); zb_bits(w, (uint32_t)(hdist - 1), 5); zb_bits(w, (uint32_t)(hclen - 4), 4);
        for (int i = 0; i < hclen; i++) zb_bits(w, cl[z_cl_order[i]], 3);
        for (int i = 0; i < nr; i++) {
            zb_bits(w, cc[rs[i]], cl[rs[i]]);
            if (rs[i] == 16) zb_bits(w, rx[i], 2); else if (rs[i] == 17) zb_bits(w, rx[i], 3); else if (rs[i] == 18) zb_bits(w, rx[i], 7);
        }
    }
    for (int i = 0; i < ns; i++) {
        if (!s[i].dist) { zb_bits(w, lc[s[i].lit], ll[s[i].lit]); continue; }
        int c = z_len_code(s[i].lit), d = z_dist_code(s[i].dist);
        zb_bits(w, lc[257 + c], ll[257 + c]); if (z_len_extra[c]) zb_bits(w, (uint32_t)(s[i].lit - z_len_base[c]), z_len_extra[c]);
        zb_bits(w, dc[d], dl[d]); if (z_dist_extra[d]) zb_bits(w, (uint32_t)(s[i].dist - z_dist_base[d]), z_dist_extra[d]);
    }
    zb_bits(w, lc[256], ll[256]);
}

static const struct { int good, lazy, nice, chain; } z_cfg[10] = {
    {0, 0, 0, 0}, {4, 4, 8, 4}, {4, 5, 16, 8}, {4, 6, 32, 32}, {4, 4, 16, 16}, {8, 16, 32, 32},
    {8, 16, 128, 128}, {8, 32, 128, 256}, {32, 128, 258, 1024}, {32, 258, 258, 4096}};
#define Z_WIN 32768
#define Z_BLOCK 16383
static void z_match(const uint8_t *p, size_t n, size_t at, const int32_t *head_prev, int chain, int nice, int good_len,
                    int *best_len, int *best_dist) {
    int bl = *best_len, bd = 0; size_t maxl = n - at < 258 ? n - at : 258;
    if (bl >= (int)maxl) return;
    if (bl >= good_len) chain >>= 2;
    for (int32_t c = head_prev[at]; c >= 0 && at - (size_t)c <= Z_WIN && chain-- > 0; c = head_prev[c]) {
        const uint8_t *a = p + at, *b = p + c;
        if (b[bl] != a[bl] || b[0] != a[0]) continue;
        size_t l = 0; while (l < maxl && a[l] == b[l]) l++;
        if ((int)l > bl) { bl = (int)l; bd = (int)(at - (size_t)c); if (bl >= nice || l == maxl) break; }
    }
    if (bd) { *best_len = bl; *best_dist = bd; }
}
static void z_deflate_own(const uint8_t *p, size_t n, int level, ZBits *w) {
    if (level < 0) level = 6;
    if (level > 9) level = 9;
    if (level == 0) {                                            /* stored blocks only */
        size_t off = 0;
        do { size_t k = n - off > 65535 ? 65535 : n - off; int last = off + k == n;
             zb_bits(w, (uint32_t)last, 1); zb_bits(w, 0, 2); zb_align(w);
             zbuf_byte(&w->out, (int)(k & 255)); zbuf_byte(&w->out, (int)(k >> 8)); zbuf_byte(&w->out, (int)(~k & 255)); zbuf_byte(&w->out, (int)((~k >> 8) & 255));
             zbuf_put(&w->out, p + off, k); off += k; } while (off < n);
        return;
    }
    int32_t *prev = (int32_t *)malloc((n + 1) * sizeof(int32_t)), *head = (int32_t *)malloc(sizeof(int32_t) << 15);
    ZSym *syms = (ZSym *)malloc(sizeof(ZSym) * (Z_BLOCK + 2));
    if (!prev || !head || !syms) { free(prev); free(head); free(syms); a_error("MemoryError", "zlib: out of memory"); }
    for (int i = 0; i < 1 << 15; i++) head[i] = -1;
    size_t inserted = 0;
#define Z_HASH(i) ((((uint32_t)p[i] << 10) ^ ((uint32_t)p[(i) + 1] << 5) ^ p[(i) + 2]) & 0x7FFF)
#define Z_INSERT_TO(lim) while (inserted < (lim)) { if (inserted + 2 < n) { uint32_t h = Z_HASH(inserted); prev[inserted] = head[h]; head[h] = (int32_t)inserted; } else prev[inserted] = -1; inserted++; }
    int ns = 0; size_t bstart = 0, i = 0;
    int lazy = level >= 4, chain = z_cfg[level].chain, nice = z_cfg[level].nice, good = z_cfg[level].good, lazy_lim = z_cfg[level].lazy;
    while (i < n) {
        Z_INSERT_TO(i + 1);
        int len = 2, dist = 0;
        if (i + 2 < n) z_match(p, n, i, prev, chain, nice, good, &len, &dist);
        if (dist && lazy && len < lazy_lim && i + 3 < n) {     /* a longer match one byte on: a literal first */
            Z_INSERT_TO(i + 2);
            int l2 = len, d2 = 0; z_match(p, n, i + 1, prev, chain, nice, good, &l2, &d2);
            if (d2 && l2 > len) { syms[ns].lit = p[i]; syms[ns].dist = 0; ns++; i++; len = l2; dist = d2; }
        }
        if (dist && len >= 3) { syms[ns].lit = (uint16_t)len; syms[ns].dist = (uint16_t)dist; ns++; i += (size_t)len; }
        else { syms[ns].lit = p[i]; syms[ns].dist = 0; ns++; i++; }
        if (ns >= Z_BLOCK) { z_block(w, syms, ns, p + bstart, i - bstart, i >= n); bstart = i; ns = 0; }
    }
    if (ns || n == 0 || bstart < n) z_block(w, syms, ns, p + bstart, n - bstart, 1);
#undef Z_INSERT_TO
#undef Z_HASH
    free(prev); free(head); free(syms);
}

/* ---- Apsi's own inflate */
typedef struct { const uint8_t *p; size_t n, pos; uint32_t acc; int nb; int err; } ZIn;
static int zi_bits(ZIn *r, int k) {
    while (r->nb < k) { if (r->pos >= r->n) { r->err = 1; return 0; } r->acc |= (uint32_t)r->p[r->pos++] << r->nb; r->nb += 8; }
    int v = (int)(r->acc & ((1u << k) - 1)); r->acc >>= k; r->nb -= k; return v;
}
typedef struct { int16_t count[16]; int16_t sym[320]; } ZHuff;
static int zi_build(ZHuff *h, const uint8_t *len, int n) {
    int16_t offs[16]; memset(h->count, 0, sizeof h->count);
    for (int i = 0; i < n; i++) h->count[len[i]]++;
    if (h->count[0] == n) return 0;
    int left = 1; for (int b = 1; b < 16; b++) { left <<= 1; left -= h->count[b]; if (left < 0) return -1; }
    offs[1] = 0; for (int b = 1; b < 15; b++) offs[b + 1] = (int16_t)(offs[b] + h->count[b]);
    for (int i = 0; i < n; i++) if (len[i]) h->sym[offs[len[i]]++] = (int16_t)i;
    return left;
}
static int zi_decode(ZIn *r, const ZHuff *h) {
    int code = 0, first = 0, index = 0;
    for (int b = 1; b < 16; b++) {
        code |= zi_bits(r, 1); if (r->err) return -1;
        int c = h->count[b];
        if (code - c < first) return h->sym[index + (code - first)];
        index += c; first += c; first <<= 1; code <<= 1;
    }
    return -2;
}
/* inflate raw deflate data from r into out; 0, or an error message as Python's zlib words it */
static const char *z_inflate_own(ZIn *r, ZBuf *out) {
    int last = 0;
    while (!last) {
        last = zi_bits(r, 1); int type = zi_bits(r, 2);
        if (r->err) return "incomplete or truncated stream";
        if (type == 0) {
            r->acc = 0; r->nb = 0;
            if (r->pos + 4 > r->n) return "incomplete or truncated stream";
            unsigned len = r->p[r->pos] | (unsigned)r->p[r->pos + 1] << 8, nlen = r->p[r->pos + 2] | (unsigned)r->p[r->pos + 3] << 8;
            r->pos += 4;
            if ((len ^ 0xFFFF) != nlen) return "invalid stored block lengths";
            if (r->pos + len > r->n) return "incomplete or truncated stream";
            zbuf_put(out, r->p + r->pos, len); r->pos += len;
            continue;
        }
        if (type == 3) return "invalid block type";
        ZHuff lh, dh; uint8_t lens[320];
        if (type == 1) {
            for (int i = 0; i < 288; i++) lens[i] = (uint8_t)(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
            zi_build(&lh, lens, 288);
            for (int i = 0; i < 30; i++) lens[i] = 5;
            zi_build(&dh, lens, 30);
        } else {
            int hlit = zi_bits(r, 5) + 257, hdist = zi_bits(r, 5) + 1, hclen = zi_bits(r, 4) + 4;
            if (r->err) return "incomplete or truncated stream";
            if (hlit > 286 || hdist > 30) return "too many length or distance symbols";
            uint8_t cl[19] = {0}; for (int i = 0; i < hclen; i++) cl[z_cl_order[i]] = (uint8_t)zi_bits(r, 3);
            ZHuff ch; if (zi_build(&ch, cl, 19) != 0) return "invalid code lengths set";
            int k = 0;
            while (k < hlit + hdist) {
                int s = zi_decode(r, &ch); if (s < 0) return r->err ? "incomplete or truncated stream" : "invalid code lengths set";
                if (s < 16) { lens[k++] = (uint8_t)s; continue; }
                int rep = 0, v = 0;
                if (s == 16) { if (!k) return "invalid bit length repeat"; v = lens[k - 1]; rep = 3 + zi_bits(r, 2); }
                else if (s == 17) rep = 3 + zi_bits(r, 3); else rep = 11 + zi_bits(r, 7);
                if (k + rep > hlit + hdist) return "invalid bit length repeat";
                while (rep--) lens[k++] = (uint8_t)v;
            }
            if (!lens[256]) return "invalid code -- missing end-of-block";
            int e1 = zi_build(&lh, lens, hlit); if (e1 < 0 || (e1 > 0 && hlit - lh.count[0] != 1)) return "invalid literal/lengths set";
            int e2 = zi_build(&dh, lens + hlit, hdist); if (e2 < 0 || (e2 > 0 && hdist - dh.count[0] != 1)) return "invalid distances set";
        }
        for (;;) {
            int s = zi_decode(r, &lh);
            if (s < 0) return r->err ? "incomplete or truncated stream" : "invalid literal/length code";
            if (s < 256) { zbuf_byte(out, s); continue; }
            if (s == 256) break;
            s -= 257; if (s >= 29) return "invalid literal/length code";
            int len = z_len_base[s] + zi_bits(r, z_len_extra[s]);
            int ds = zi_decode(r, &dh); if (ds < 0 || ds >= 30) return r->err ? "incomplete or truncated stream" : "invalid distance code";
            size_t dist = (size_t)z_dist_base[ds] + (size_t)zi_bits(r, z_dist_extra[ds]);
            if (r->err) return "incomplete or truncated stream";
            if (dist > out->n) return "invalid distance too far back";
            zbuf_need(out, (size_t)len);
            for (int i = 0; i < len; i++) { out->b[out->n] = out->b[out->n - dist]; out->n++; }
        }
    }
    r->acc = 0; r->nb = 0;
    return NULL;
}

/* ---- the wrappers (wbits as Python: 9..15 zlib, -9..-15 raw, 25..31 gzip, 40..47 zlib or gzip when reading) */
static int z_kind(int wbits) { return wbits < 0 ? 0 : wbits > 24 && wbits < 32 ? 2 : wbits >= 40 ? 3 : 1; }
static AV z_compress_own(const uint8_t *p, size_t n, int level, int wbits) {
    ZBits w = {{0}, 0, 0}; int kind = z_kind(wbits);
    if (level < 0) level = 6;
    if (kind == 1) {
        int wb = wbits < 9 ? 9 : wbits > 15 ? 15 : wbits;
        int flags = level < 2 ? 0 : level < 6 ? 1 : level == 6 ? 2 : 3;
        unsigned h = ((8u + ((unsigned)(wb - 8) << 4)) << 8) | ((unsigned)flags << 6); h += 31 - h % 31;
        zbuf_byte(&w.out, (int)(h >> 8)); zbuf_byte(&w.out, (int)(h & 255));
    } else if (kind == 2) {
#ifdef _WIN32
        int os_code = 10;
#else
        int os_code = 3;
#endif
        uint8_t g[10] = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, (uint8_t)(level == 9 ? 2 : level == 1 ? 4 : 0), (uint8_t)os_code};
        zbuf_put(&w.out, g, 10);
    }
    z_deflate_own(p, n, level, &w);
    zb_align(&w);
    if (kind == 1) { uint32_t a = z_adler32(1, p, n); uint8_t t[4] = {(uint8_t)(a >> 24), (uint8_t)(a >> 16), (uint8_t)(a >> 8), (uint8_t)a}; zbuf_put(&w.out, t, 4); }
    else if (kind == 2) { uint32_t c = z_crc32(0, p, n); uint8_t t[8] = {(uint8_t)c, (uint8_t)(c >> 8), (uint8_t)(c >> 16), (uint8_t)(c >> 24), (uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16), (uint8_t)(n >> 24)}; zbuf_put(&w.out, t, 8); }
    return zbuf_bytes(&w.out);
}
/* the whole stream: out gets the data, *used how many input bytes the stream took; 0 or an error message */
static const char *z_decompress_own(const uint8_t *p, size_t n, int wbits, ZBuf *out, size_t *used) {
    int kind = z_kind(wbits); size_t pos = 0;
    if (kind == 3) kind = n >= 2 && p[0] == 0x1f && p[1] == 0x8b ? 2 : 1;
    if (kind == 1) {
        if (n < 2) return "incomplete or truncated stream";
        if ((p[0] & 15) != 8 || ((unsigned)p[0] << 8 | p[1]) % 31) return "incorrect header check";
        if (p[1] & 0x20) return "need dictionary";
        pos = 2;
    } else if (kind == 2) {
        if (n < 10) return "incomplete or truncated stream";
        if (p[0] != 0x1f || p[1] != 0x8b) return "incorrect header check";
        if (p[2] != 8) return "unknown compression method";
        int fl = p[3]; pos = 10;
        if (fl & 4) { if (pos + 2 > n) return "incomplete or truncated stream"; pos += 2 + (p[pos] | (size_t)p[pos + 1] << 8); }
        if (fl & 8) { while (pos < n && p[pos]) pos++; pos++; }
        if (fl & 16) { while (pos < n && p[pos]) pos++; pos++; }
        if (fl & 2) pos += 2;
        if (pos > n) return "incomplete or truncated stream";
    }
    ZIn r = {p, n, pos, 0, 0, 0};
    const char *e = z_inflate_own(&r, out);
    if (e) return e;
    pos = r.pos;
    if (kind == 1) {
        if (pos + 4 > n) return "incomplete or truncated stream";
        uint32_t a = (uint32_t)p[pos] << 24 | (uint32_t)p[pos + 1] << 16 | (uint32_t)p[pos + 2] << 8 | p[pos + 3];
        if (a != z_adler32(1, out->b, out->n)) return "incorrect data check";
        pos += 4;
    } else if (kind == 2) {
        if (pos + 8 > n) return "incomplete or truncated stream";
        uint32_t c = p[pos] | (uint32_t)p[pos + 1] << 8 | (uint32_t)p[pos + 2] << 16 | (uint32_t)p[pos + 3] << 24;
        if (c != z_crc32(0, out->b, out->n)) return "incorrect data check";
        pos += 8;
    }
    *used = pos;
    return NULL;
}

/* ---- streams: the system's zlib, or (without it) the input kept and done at the end */
#define Z_STREAMS 64
typedef struct { int used, comp, sys, done, level, wbits; ZStream zs; ZBuf in; } ZObj;
static ZObj z_objs[Z_STREAMS];
static int z_new(void) { for (int i = 0; i < Z_STREAMS; i++) if (!z_objs[i].used) { memset(&z_objs[i], 0, sizeof z_objs[i]); z_objs[i].used = 1; return i; } a_error("RuntimeError", "zlib: too many open streams"); }
static ZObj *z_get(AV h) { if (h.t != T_INT || h.i < 0 || h.i >= Z_STREAMS || !z_objs[h.i].used) a_error("ValueError", "zlib: the stream is closed"); return &z_objs[h.i]; }
static void z_sys_error(const char *what, int code, ZStream *zs) {
    a_error("ValueError", "zlib: Error %d while %s: %s", code, what, zs->msg ? zs->msg : code == -3 ? "invalid input data" : code == -5 ? "incomplete or truncated stream" : "error");
}

BI(tb_zlib) {
    (void)self; (void)kw;
    const char *op = lib_str(a[0], "zlib")->s;
    if (!strcmp(op, "system")) return a_bool(zsys_load());
    if (!strcmp(op, "version")) return zsys_load() ? a_str(zsys.version()) : a_str("apsi");
    if (!strcmp(op, "crc32") || !strcmp(op, "adler32")) {
        AStr *d = lib_str(a[1], "zlib"); int crc = op[0] == 'c';
        uint32_t v = n > 2 && a[2].t == T_INT ? (uint32_t)a[2].i : crc ? 0 : 1;
        const uint8_t *p = (const uint8_t *)d->s; size_t k = (size_t)d->len;
        if (zsys_load()) { while (k) { unsigned c = k > 1u << 30 ? 1u << 30 : (unsigned)k; v = (uint32_t)(crc ? zsys.crc32(v, p, c) : zsys.adler32(v, p, c)); p += c; k -= c; } }
        else v = crc ? z_crc32(v, p, k) : z_adler32(v, p, k);
        return a_int((int64_t)v);
    }
    if (!strcmp(op, "compress")) {
        AStr *d = lib_str(a[1], "zlib.compress");
        int level = n > 2 ? (int)a[2].i : -1, wbits = n > 3 ? (int)a[3].i : 15, mem = n > 4 ? (int)a[4].i : 8, strat = n > 5 ? (int)a[5].i : 0;
        if (level < -1 || level > 9) a_error("ValueError", "zlib: Bad compression level");
        if (!zsys_load()) return z_compress_own((const uint8_t *)d->s, (size_t)d->len, level, wbits);
        ZStream zs; memset(&zs, 0, sizeof zs);
        int rc = zsys.deflateInit2_(&zs, level, 8, wbits, mem, strat, zsys.version(), (int)sizeof zs);
        if (rc) a_error("ValueError", "zlib: Error %d while compressing data: %s", rc, rc == -2 ? "Bad compression level" : "error");
        ZBuf out = {0}; zs.next_in = (const uint8_t *)d->s; zs.avail_in = (unsigned)d->len;
        do { zbuf_need(&out, 65536); zs.next_out = out.b + out.n; zs.avail_out = 65536; rc = zsys.deflate(&zs, 4); out.n = (size_t)(zs.next_out - out.b); } while (rc == 0);
        zsys.deflateEnd(&zs);
        if (rc != 1) { free(out.b); a_error("ValueError", "zlib: Error %d while compressing data", rc); }
        return zbuf_bytes(&out);
    }
    if (!strcmp(op, "decompress")) {
        AStr *d = lib_str(a[1], "zlib.decompress");
        int wbits = n > 2 ? (int)a[2].i : 15;
        ZBuf out = {0};
        if (!zsys_load()) {
            size_t used = 0; const char *e = z_decompress_own((const uint8_t *)d->s, (size_t)d->len, wbits, &out, &used);
            if (e) { free(out.b); a_error("ValueError", "zlib: Error %d while decompressing data: %s", strstr(e, "truncated") ? -5 : -3, e); }
            return zbuf_bytes(&out);
        }
        ZStream zs; memset(&zs, 0, sizeof zs);
        int rc = zsys.inflateInit2_(&zs, wbits, zsys.version(), (int)sizeof zs);
        if (rc) a_error("ValueError", "zlib: Error %d while preparing to decompress data", rc);
        zs.next_in = (const uint8_t *)d->s; zs.avail_in = (unsigned)d->len;
        do { zbuf_need(&out, 65536); zs.next_out = out.b + out.n; zs.avail_out = 65536; rc = zsys.inflate(&zs, 0); out.n = (size_t)(zs.next_out - out.b); } while (rc == 0 && (zs.avail_in || !zs.avail_out));
        if (rc == 0) rc = -5;                                     /* the input ended before the stream did */
        if (rc != 1) { ZStream c = zs; zsys.inflateEnd(&zs); free(out.b); z_sys_error("decompressing data", rc, &c); }
        zsys.inflateEnd(&zs);
        return zbuf_bytes(&out);
    }
    if (!strcmp(op, "copen") || !strcmp(op, "dopen")) {
        int k = z_new(); ZObj *z = &z_objs[k]; z->comp = op[0] == 'c';
        z->level = z->comp && n > 1 ? (int)a[1].i : -1; z->wbits = z->comp ? (n > 2 ? (int)a[2].i : 15) : (n > 1 ? (int)a[1].i : 15);
        if (zsys_load()) {
            z->sys = 1;
            int rc = z->comp ? zsys.deflateInit2_(&z->zs, z->level, 8, z->wbits, n > 3 ? (int)a[3].i : 8, n > 4 ? (int)a[4].i : 0, zsys.version(), (int)sizeof z->zs)
                             : zsys.inflateInit2_(&z->zs, z->wbits, zsys.version(), (int)sizeof z->zs);
            if (rc) { z->used = 0; a_error("ValueError", "zlib: Error %d while preparing the stream", rc); }
        }
        return a_int(k);
    }
    if (!strcmp(op, "close")) {
        if (a[1].t == T_INT && a[1].i >= 0 && a[1].i < Z_STREAMS && z_objs[a[1].i].used) {
            ZObj *z = &z_objs[a[1].i];
            if (z->sys) { if (z->comp) zsys.deflateEnd(&z->zs); else zsys.inflateEnd(&z->zs); }
            free(z->in.b); z->used = 0;
        }
        return A_NONE;
    }
    if (!strcmp(op, "cfeed")) {                                  /* data, flush mode (0 none, 2 sync, 3 full, 4 finish) */
        ZObj *z = z_get(a[1]); AStr *d = lib_str(a[2], "compress"); int fl = n > 3 ? (int)a[3].i : 0;
        if (z->done) a_error("ValueError", "zlib: Error -2 while compressing data: inconsistent stream state");
        if (!z->sys) {
            zbuf_put(&z->in, (const uint8_t *)d->s, (size_t)d->len);
            if (fl != 4) return a_bytes("", 0);                  /* (Apsi's own deflate: everything at the end) */
            z->done = 1;
            AV r = z_compress_own(z->in.b ? z->in.b : (const uint8_t *)"", z->in.n, z->level, z->wbits);
            free(z->in.b); z->in.b = NULL; z->in.n = z->in.cap = 0; return r;
        }
        ZBuf out = {0}; int rc;
        z->zs.next_in = (const uint8_t *)d->s; z->zs.avail_in = (unsigned)d->len;
        do { zbuf_need(&out, 65536); z->zs.next_out = out.b + out.n; z->zs.avail_out = 65536; rc = zsys.deflate(&z->zs, fl); out.n = (size_t)(z->zs.next_out - out.b); }
        while (rc == 0 && (z->zs.avail_in || !z->zs.avail_out || (fl == 4)));
        if (rc == 1) z->done = 1;
        else if (rc != 0 && rc != -5) { free(out.b); a_error("ValueError", "zlib: Error %d while compressing data", rc); }
        return zbuf_bytes(&out);
    }
    if (!strcmp(op, "dfeed")) {                                  /* -> [out, eof, unused data, unconsumed tail] */
        ZObj *z = z_get(a[1]); AStr *d = lib_str(a[2], "decompress"); int64_t maxlen = n > 3 && a[3].t == T_INT ? a[3].i : 0;
        AV it[4];
        if (z->done) { it[0] = a_bytes("", 0); it[1] = a_bool(1); it[2] = a_bytes(d->s, d->len); it[3] = a_bytes("", 0); return a_list(4, it); }
        if (!z->sys) {
            zbuf_put(&z->in, (const uint8_t *)d->s, (size_t)d->len);
            ZBuf out = {0}; size_t used = 0;
            const char *e = z_decompress_own(z->in.b, z->in.n, z->wbits, &out, &used);
            if (e && strstr(e, "truncated")) { free(out.b); it[0] = a_bytes("", 0); it[1] = a_bool(0); it[2] = a_bytes("", 0); it[3] = a_bytes("", 0); return a_list(4, it); }
            if (e) { free(out.b); a_error("ValueError", "zlib: Error -3 while decompressing data: %s", e); }
            z->done = 1;
            it[2] = a_bytes((const char *)z->in.b + used, (int64_t)(z->in.n - used));
            free(z->in.b); z->in.b = NULL; z->in.n = z->in.cap = 0;
            int sp = a_ntmp; A_PUSH(it[2]);
            it[0] = zbuf_bytes(&out); A_PUSH(it[0]); it[1] = a_bool(1); it[3] = a_bytes("", 0);
            AV r = a_list(4, it); a_ntmp = sp; return r;
        }
        ZBuf out = {0}; int rc = 0;
        z->zs.next_in = (const uint8_t *)d->s; z->zs.avail_in = (unsigned)d->len;
        for (;;) {
            size_t room = 65536; if (maxlen > 0 && out.n + room > (size_t)maxlen) room = (size_t)maxlen - out.n;
            if (room == 0) break;
            zbuf_need(&out, room); z->zs.next_out = out.b + out.n; z->zs.avail_out = (unsigned)room;
            rc = zsys.inflate(&z->zs, 0); out.n = (size_t)(z->zs.next_out - out.b);
            if (rc != 0 || (!z->zs.avail_in && z->zs.avail_out)) break;
        }
        if (rc == 1) z->done = 1;
        else if (rc != 0 && rc != -5) { ZStream c = z->zs; free(out.b); z_sys_error("decompressing data", rc, &c); }
        int sp = a_ntmp;
        size_t left = z->zs.avail_in;
        it[2] = z->done ? a_bytes((const char *)z->zs.next_in, (int64_t)left) : a_bytes("", 0); A_PUSH(it[2]);
        it[3] = z->done ? a_bytes("", 0) : a_bytes((const char *)z->zs.next_in, (int64_t)left); A_PUSH(it[3]);
        it[0] = zbuf_bytes(&out); A_PUSH(it[0]); it[1] = a_bool(z->done);
        AV r = a_list(4, it); a_ntmp = sp; return r;
    }
    a_error("ValueError", "zlib: unknown operation '%s'", op);
}
