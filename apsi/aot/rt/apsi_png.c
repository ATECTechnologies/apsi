/* PNG reading for gfx.image: Apsi's own inflate (RFC 1951) and PNG filters, no zlib.
   Reads 8-bit and 16-bit grey, grey+alpha, RGB, RGBA and palette images (1/2/4/8 bits), with tRNS,
   not interlaced (Adam7 images are refused with a clear message). Output: RGBA, 8 bits a channel, rows top first. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const uint8_t *p; size_t n, pos; uint32_t bits; int nb; int bad; } PngBits;
typedef struct { uint16_t cnt[16], sym[320]; } PngHuff;

static int png_need(PngBits *b, int k) {
    while (b->nb < k) {
        if (b->pos >= b->n) { b->bad = 1; return 0; }
        b->bits |= (uint32_t)b->p[b->pos++] << b->nb; b->nb += 8;
    }
    return 1;
}
static uint32_t png_get(PngBits *b, int k) {
    if (k == 0) return 0;
    if (!png_need(b, k)) return 0;
    uint32_t v = b->bits & ((1u << k) - 1); b->bits >>= k; b->nb -= k; return v;
}
static int png_build(PngHuff *h, const uint8_t *len, int n) {
    uint16_t off[16]; memset(h->cnt, 0, sizeof h->cnt);
    for (int i = 0; i < n; i++) h->cnt[len[i]]++;
    h->cnt[0] = 0; off[1] = 0;
    for (int i = 1; i < 15; i++) off[i + 1] = off[i] + h->cnt[i];
    for (int i = 0; i < n; i++) if (len[i]) h->sym[off[len[i]]++] = (uint16_t)i;
    return 0;
}
static int png_decode(PngBits *b, const PngHuff *h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
        code |= (int)png_get(b, 1);
        int c = h->cnt[len];
        if (code - c < first) return h->sym[index + (code - first)];
        index += c; first += c; first <<= 1; code <<= 1;
        if (b->bad) return -1;
    }
    b->bad = 1; return -1;
}
static const uint16_t png_lbase[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
static const uint8_t png_lext[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
static const uint16_t png_dbase[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
static const uint8_t png_dext[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};

/* inflate a zlib stream into out (cap bytes, the size the image needs); returns bytes written or -1 */
static int64_t png_inflate(const uint8_t *src, size_t n, uint8_t *out, size_t cap) {
    if (n < 2) return -1;
    PngBits b = {src + 2, n - 2, 0, 0, 0, 0};          /* (the 2-byte zlib header) */
    size_t o = 0; int last = 0;
    PngHuff lit, dist;
    while (!last) {
        last = (int)png_get(&b, 1);
        int type = (int)png_get(&b, 2);
        if (b.bad) return -1;
        if (type == 0) {                                 /* stored */
            b.bits = 0; b.nb = 0;
            if (b.pos + 4 > b.n) return -1;
            size_t len = b.p[b.pos] | (b.p[b.pos + 1] << 8); b.pos += 4;
            if (b.pos + len > b.n || o + len > cap) return -1;
            memcpy(out + o, b.p + b.pos, len); o += len; b.pos += len;
            continue;
        }
        uint8_t lens[320];
        if (type == 1) {                                 /* fixed codes */
            int i = 0;
            for (; i < 144; i++) lens[i] = 8;
            for (; i < 256; i++) lens[i] = 9;
            for (; i < 280; i++) lens[i] = 7;
            for (; i < 288; i++) lens[i] = 8;
            png_build(&lit, lens, 288);
            for (i = 0; i < 30; i++) lens[i] = 5;
            png_build(&dist, lens, 30);
        } else if (type == 2) {                          /* dynamic codes */
            int hlit = (int)png_get(&b, 5) + 257, hdist = (int)png_get(&b, 5) + 1, hclen = (int)png_get(&b, 4) + 4;
            static const uint8_t ord[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
            uint8_t cl[19] = {0};
            for (int i = 0; i < hclen; i++) cl[ord[i]] = (uint8_t)png_get(&b, 3);
            PngHuff ch; png_build(&ch, cl, 19);
            int i = 0;
            while (i < hlit + hdist) {
                int s = png_decode(&b, &ch);
                if (s < 0) return -1;
                if (s < 16) lens[i++] = (uint8_t)s;
                else {
                    int rep, v = 0;
                    if (s == 16) { if (!i) return -1; v = lens[i - 1]; rep = 3 + (int)png_get(&b, 2); }
                    else if (s == 17) rep = 3 + (int)png_get(&b, 3);
                    else rep = 11 + (int)png_get(&b, 7);
                    if (i + rep > hlit + hdist) return -1;
                    while (rep--) lens[i++] = (uint8_t)v;
                }
            }
            png_build(&lit, lens, hlit);
            png_build(&dist, lens + hlit, hdist);
        } else return -1;
        for (;;) {
            int s = png_decode(&b, &lit);
            if (s < 0) return -1;
            if (s < 256) { if (o >= cap) return -1; out[o++] = (uint8_t)s; continue; }
            if (s == 256) break;
            s -= 257;
            if (s >= 29) return -1;
            size_t len = png_lbase[s] + png_get(&b, png_lext[s]);
            int d = png_decode(&b, &dist);
            if (d < 0 || d >= 30) return -1;
            size_t back = png_dbase[d] + png_get(&b, png_dext[d]);
            if (back > o || o + len > cap) return -1;
            for (size_t k = 0; k < len; k++, o++) out[o] = out[o - back];
        }
        if (b.bad) return -1;
    }
    return (int64_t)o;
}

static uint32_t png_be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static int png_paeth(int a, int b, int c) {
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/* decode a PNG file's bytes; on success *rgba is malloc'd (w * h * 4) and 0 is returned, else an error message */
static const char *png_read(const uint8_t *f, size_t n, uint8_t **rgba, int *pw, int *ph) {
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (n < 8 || memcmp(f, sig, 8)) return "not a PNG file";
    size_t pos = 8; uint32_t w = 0, h = 0; int depth = 0, ctype = 0, inter = 0;
    uint8_t pal[256 * 4]; int npal = 0; int trns_g = -1, trns_r = -1, trns_gg = -1, trns_b = -1;
    for (int i = 0; i < 256; i++) { pal[i * 4] = pal[i * 4 + 1] = pal[i * 4 + 2] = 0; pal[i * 4 + 3] = 255; }
    uint8_t *idat = NULL; size_t nidat = 0, capidat = 0;
    while (pos + 12 <= n) {
        uint32_t len = png_be32(f + pos); const uint8_t *type = f + pos + 4, *d = f + pos + 8;
        if (pos + 12 + (size_t)len > n) break;
        if (!memcmp(type, "IHDR", 4) && len >= 13) {
            w = png_be32(d); h = png_be32(d + 4); depth = d[8]; ctype = d[9]; inter = d[12];
        } else if (!memcmp(type, "PLTE", 4)) {
            npal = (int)(len / 3); if (npal > 256) npal = 256;
            for (int i = 0; i < npal; i++) { pal[i * 4] = d[i * 3]; pal[i * 4 + 1] = d[i * 3 + 1]; pal[i * 4 + 2] = d[i * 3 + 2]; }
        } else if (!memcmp(type, "tRNS", 4)) {
            if (ctype == 3) for (uint32_t i = 0; i < len && i < 256; i++) pal[i * 4 + 3] = d[i];
            else if (ctype == 0 && len >= 2) trns_g = d[0] << 8 | d[1];
            else if (ctype == 2 && len >= 6) { trns_r = d[0] << 8 | d[1]; trns_gg = d[2] << 8 | d[3]; trns_b = d[4] << 8 | d[5]; }
        } else if (!memcmp(type, "IDAT", 4)) {
            if (nidat + len > capidat) { capidat = (nidat + len) * 2; idat = (uint8_t *)realloc(idat, capidat); }
            memcpy(idat + nidat, d, len); nidat += len;
        } else if (!memcmp(type, "IEND", 4)) break;
        pos += 12 + (size_t)len;
    }
    if (!w || !h || w > 32768 || h > 32768) { free(idat); return "a PNG without a valid size"; }
    if (inter) { free(idat); return "interlaced PNG files are not read (save it without interlacing)"; }
    int ch = ctype == 0 ? 1 : ctype == 2 ? 3 : ctype == 3 ? 1 : ctype == 4 ? 2 : ctype == 6 ? 4 : 0;
    if (!ch || !(depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) { free(idat); return "an unsupported PNG colour type"; }
    size_t bpp_bits = (size_t)ch * depth, stride = (w * bpp_bits + 7) / 8, bpp = (bpp_bits + 7) / 8;
    size_t raw_n = (stride + 1) * h;
    uint8_t *raw = (uint8_t *)malloc(raw_n);
    int64_t got = idat ? png_inflate(idat, nidat, raw, raw_n) : -1;
    free(idat);
    if (got != (int64_t)raw_n) { free(raw); return "a damaged PNG (its pixels do not inflate)"; }
    for (uint32_t y = 0; y < h; y++) {                   /* undo the row filters in place */
        uint8_t *r = raw + y * (stride + 1), ft = r[0], *c = r + 1, *u = y ? raw + (y - 1) * (stride + 1) + 1 : NULL;
        for (size_t i = 0; i < stride; i++) {
            int a = i >= bpp ? c[i - bpp] : 0, b = u ? u[i] : 0, cc = (u && i >= bpp) ? u[i - bpp] : 0;
            switch (ft) {
            case 1: c[i] = (uint8_t)(c[i] + a); break;
            case 2: c[i] = (uint8_t)(c[i] + b); break;
            case 3: c[i] = (uint8_t)(c[i] + ((a + b) >> 1)); break;
            case 4: c[i] = (uint8_t)(c[i] + png_paeth(a, b, cc)); break;
            default: break;
            }
        }
    }
    uint8_t *o = (uint8_t *)malloc((size_t)w * h * 4);
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *c = raw + y * (stride + 1) + 1;
        for (uint32_t x = 0; x < w; x++) {
            uint8_t *px = o + ((size_t)y * w + x) * 4;
            int v[4];
            for (int k = 0; k < ch; k++) {
                if (depth == 16) v[k] = c[(x * ch + k) * 2] << 8 | c[(x * ch + k) * 2 + 1];
                else if (depth == 8) v[k] = c[x * ch + k];
                else { size_t bit = (size_t)x * depth; v[k] = (c[bit >> 3] >> (8 - depth - (int)(bit & 7))) & ((1 << depth) - 1); }
            }
            int maxv = (1 << depth) - 1;
            #define PNG_8(q) (depth == 16 ? (q) >> 8 : depth == 8 ? (q) : (q) * 255 / maxv)
            if (ctype == 3) { memcpy(px, pal + (v[0] & 255) * 4, 4); }
            else if (ctype == 0) { px[0] = px[1] = px[2] = (uint8_t)PNG_8(v[0]); px[3] = v[0] == trns_g ? 0 : 255; }
            else if (ctype == 4) { px[0] = px[1] = px[2] = (uint8_t)PNG_8(v[0]); px[3] = (uint8_t)PNG_8(v[1]); }
            else if (ctype == 2) { px[0] = (uint8_t)PNG_8(v[0]); px[1] = (uint8_t)PNG_8(v[1]); px[2] = (uint8_t)PNG_8(v[2]);
                                   px[3] = (v[0] == trns_r && v[1] == trns_gg && v[2] == trns_b) ? 0 : 255; }
            else { for (int k = 0; k < 4; k++) px[k] = (uint8_t)PNG_8(v[k]); }
            #undef PNG_8
        }
    }
    free(raw);
    *rgba = o; *pw = (int)w; *ph = (int)h;
    return NULL;
}
