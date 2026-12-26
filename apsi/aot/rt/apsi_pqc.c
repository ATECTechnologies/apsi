/* Post-quantum cryptography for Apsi: ML-KEM (FIPS 203) key encapsulation and ML-DSA (FIPS 204) signatures, all
   parameter sets (ML-KEM-512 / 768 / 1024, ML-DSA-44 / 65 / 87), written from the standards and checked against
   NIST's ACVP vectors (tests/test_pqc.py). Self-contained (its own Keccak), constant-time in the secret paths: no
   branch or memory index depends on a secret; the decapsulation's implicit rejection is a masked copy.

   The *_internal functions take the randomness as arguments (the standards' deterministic cores, for the test
   vectors); the library wraps them with the system's secure random generator. */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

/* ------------------------------------------------------------------------------------------------ Keccak */
#define PQ_ROL(x, n) (((x) << (n)) | ((x) >> (64 - (n))))
static const uint64_t pq_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL, 0x000000000000808bULL,
    0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL, 0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
/* one round from S into T: theta's column parities and their mix (10 values), then plane by plane: the five lanes
   that rho and pi bring to plane y, chi across them, out to T (few values live at once: no spills) */
#define PQ_PLANE(T, y, S, i0, r0, i1, r1, i2, r2, i3, r3, i4, r4, d0, d1, d2, d3, d4) do { \
    uint64_t b0 = PQ_ROLN(S[i0] ^ d0, r0), b1 = PQ_ROLN(S[i1] ^ d1, r1), b2 = PQ_ROLN(S[i2] ^ d2, r2), \
             b3 = PQ_ROLN(S[i3] ^ d3, r3), b4 = PQ_ROLN(S[i4] ^ d4, r4); \
    T[5 * y] = b0 ^ (~b1 & b2); T[5 * y + 1] = b1 ^ (~b2 & b3); T[5 * y + 2] = b2 ^ (~b3 & b4); \
    T[5 * y + 3] = b3 ^ (~b4 & b0); T[5 * y + 4] = b4 ^ (~b0 & b1); } while (0)
#define PQ_ROLN(x, n) ((n) ? PQ_ROL(x, (n) ? (n) : 1) : (x))
static void pq_round(uint64_t *T, const uint64_t *S, uint64_t rc) {
    uint64_t c0 = S[0] ^ S[5] ^ S[10] ^ S[15] ^ S[20], c1 = S[1] ^ S[6] ^ S[11] ^ S[16] ^ S[21],
             c2 = S[2] ^ S[7] ^ S[12] ^ S[17] ^ S[22], c3 = S[3] ^ S[8] ^ S[13] ^ S[18] ^ S[23],
             c4 = S[4] ^ S[9] ^ S[14] ^ S[19] ^ S[24];
    uint64_t d0 = c4 ^ PQ_ROL(c1, 1), d1 = c0 ^ PQ_ROL(c2, 1), d2 = c1 ^ PQ_ROL(c3, 1), d3 = c2 ^ PQ_ROL(c4, 1),
             d4 = c3 ^ PQ_ROL(c0, 1);
    PQ_PLANE(T, 0, S, 0, 0, 6, 44, 12, 43, 18, 21, 24, 14, d0, d1, d2, d3, d4);
    T[0] ^= rc;
    PQ_PLANE(T, 1, S, 3, 28, 9, 20, 10, 3, 16, 45, 22, 61, d3, d4, d0, d1, d2);
    PQ_PLANE(T, 2, S, 1, 1, 7, 6, 13, 25, 19, 8, 20, 18, d1, d2, d3, d4, d0);
    PQ_PLANE(T, 3, S, 4, 27, 5, 36, 11, 10, 17, 15, 23, 56, d4, d0, d1, d2, d3);
    PQ_PLANE(T, 4, S, 2, 62, 8, 55, 14, 39, 15, 41, 21, 2, d2, d3, d4, d0, d1);
}
static void pq_keccak(uint64_t *A) {            /* Keccak-f[1600]: two rounds a step, A -> E -> A */
    uint64_t E[25];
    for (int r = 0; r < 24; r += 2) { pq_round(E, A, pq_rc[r]); pq_round(A, E, pq_rc[r + 1]); }
}
typedef struct { uint64_t s[25]; int rate, pos; } PqSponge;   /* absorb, then squeeze (pos: bytes used of the block) */
static void sp_init(PqSponge *k, int rate) { memset(k, 0, sizeof *k); k->rate = rate; }
/* (the state's bytes are its lanes little-endian: on little-endian machines, x86-64 and ARM64, they are its memory,
   so whole runs of bytes go in and out with one xor or copy; elsewhere byte by byte) */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define PQ_LE 0
#else
#define PQ_LE 1
#endif
static void sp_absorb(PqSponge *k, const uint8_t *p, size_t n) {
    while (n) {
        size_t room = (size_t)(k->rate - k->pos), m = n < room ? n : room;
        if (PQ_LE) {
            uint8_t *st = (uint8_t *)k->s + k->pos;
            size_t i = 0;
            for (; i + 8 <= m; i += 8) { uint64_t a, b; memcpy(&a, st + i, 8); memcpy(&b, p + i, 8); a ^= b; memcpy(st + i, &a, 8); }
            for (; i < m; i++) st[i] ^= p[i];
        } else {
            for (size_t i = 0; i < m; i++) k->s[(k->pos + i) / 8] ^= (uint64_t)p[i] << (8 * ((k->pos + i) % 8));
        }
        k->pos += (int)m; p += m; n -= m;
        if (k->pos == k->rate) { pq_keccak(k->s); k->pos = 0; }
    }
}
static void sp_finish(PqSponge *k, uint8_t pad) {
    k->s[k->pos / 8] ^= (uint64_t)pad << (8 * (k->pos % 8));
    k->s[(k->rate - 1) / 8] ^= 0x80ULL << (8 * ((k->rate - 1) % 8));
    pq_keccak(k->s);
    k->pos = 0;
}
static void sp_squeeze(PqSponge *k, uint8_t *out, size_t n) {
    while (n) {
        if (k->pos == k->rate) { pq_keccak(k->s); k->pos = 0; }
        size_t room = (size_t)(k->rate - k->pos), m = n < room ? n : room;
        if (PQ_LE) memcpy(out, (const uint8_t *)k->s + k->pos, m);
        else for (size_t i = 0; i < m; i++) out[i] = (uint8_t)(k->s[(k->pos + i) / 8] >> (8 * ((k->pos + i) % 8)));
        k->pos += (int)m; out += m; n -= m;
    }
}
/* SHA3-256 / SHA3-512 / SHAKE-128 / SHAKE-256 of up to three pieces */
static void pq_hash(int kind, uint8_t *out, size_t outlen, const uint8_t *a, size_t na, const uint8_t *b, size_t nb,
                    const uint8_t *c, size_t nc) {
    PqSponge k;
    int rate = kind == 256 ? 136 : kind == 512 ? 72 : kind == 128 ? 168 : 136;      /* 256 / 512 SHA3; 128 / -256 SHAKE */
    sp_init(&k, rate);
    if (na) sp_absorb(&k, a, na);
    if (nb) sp_absorb(&k, b, nb);
    if (nc) sp_absorb(&k, c, nc);
    sp_finish(&k, (kind == 256 || kind == 512) ? 0x06 : 0x1F);
    sp_squeeze(&k, out, outlen);
}
#define SHA3_256(o, a, na, b, nb) pq_hash(256, o, 32, a, na, b, nb, NULL, 0)
#define SHA3_512(o, a, na, b, nb) pq_hash(512, o, 64, a, na, b, nb, NULL, 0)
#define SHAKE256(o, no, a, na, b, nb) pq_hash(-256, o, no, a, na, b, nb, NULL, 0)

/* ------------------------------------------------------------------------------------------------ ML-KEM */
#define KQ 3329
typedef struct { int16_t c[256]; } KPoly;
static int16_t kzeta[128], kgamma[128];
static int kready;

static int16_t kpow(int b, int e) { int r = 1; while (e--) r = r * b % KQ; return (int16_t)r; }
static int brv7(int i) { int r = 0; for (int k = 0; k < 7; k++) r |= ((i >> k) & 1) << (6 - k); return r; }
static void k_init(void) {
    if (kready) return;
    for (int i = 0; i < 128; i++) { kzeta[i] = kpow(17, brv7(i)); kgamma[i] = kpow(17, 2 * brv7(i) + 1); }
    kready = 1;
}
static int16_t kmodq(int32_t x) {                      /* constant time: x in [-2^24, 2^24] -> [0, q) */
    /* Barrett: t = round(x / q) from one multiply by 2^26 / q (20159); x - t q is then within q/2 + 23 of 0, and
       one masked add of q puts it in [0, q) (checked for every x in the range: tests/test_pqc.py) */
    int64_t X = x;                                       /* (all in 64 bits: one value of x, not two widths) */
    int64_t t = (X * 20159 + (1 << 25)) >> 26;
    int32_t r = (int32_t)(X - t * KQ);
    r += (r >> 31) & KQ;
    return (int16_t)r;
}
static int16_t kadd(int32_t x) { x -= KQ; x += (x >> 31) & KQ; return (int16_t)x; }   /* [0, 2q) -> [0, q) */
static int16_t ksub(int32_t x) { x += (x >> 31) & KQ; return (int16_t)x; }              /* (-q, q) -> [0, q) */
static void k_ntt(KPoly *f) {
    int i = 1;
    for (int len = 128; len >= 2; len >>= 1)
        for (int st = 0; st < 256; st += 2 * len) {
            int32_t z = kzeta[i++];
            int16_t *x = f->c + st, *y = x + len;            /* (both read before either is written) */
            for (int j = 0; j < len; j++) {
                int32_t u = x[j], t = kmodq(z * y[j]);
                y[j] = ksub(u - t);
                x[j] = kadd(u + t);
            }
        }
}
static void k_intt(KPoly *f) {
    int i = 127;
    for (int len = 2; len <= 128; len <<= 1)
        for (int st = 0; st < 256; st += 2 * len) {
            int32_t z = kzeta[i--];
            int16_t *x = f->c + st, *y = x + len;
            for (int j = 0; j < len; j++) {
                int32_t u = x[j], v = y[j];
                x[j] = kadd(u + v);
                y[j] = kmodq(z * (v - u));
            }
        }
    for (int j = 0; j < 256; j++) f->c[j] = kmodq(f->c[j] * 3303);
}
static void k_mul_acc(KPoly *r, const KPoly *a, const KPoly *b) {      /* r += a * b in the NTT domain */
    for (int i = 0; i < 128; i++) {
        int32_t a0 = a->c[2 * i], a1 = a->c[2 * i + 1], b0 = b->c[2 * i], b1 = b->c[2 * i + 1];
        int32_t c0 = kmodq(a0 * b0 + kmodq(a1 * b1) * kgamma[i]);
        int32_t c1 = kmodq(a0 * b1 + a1 * b0);
        r->c[2 * i] = kadd(r->c[2 * i] + c0);
        r->c[2 * i + 1] = kadd(r->c[2 * i + 1] + c1);
    }
}
static void k_sample_ntt(KPoly *a, const uint8_t rho[32], uint8_t j, uint8_t i) {
    /* SampleNTT: 12-bit candidates from SHAKE-128 three bytes at a time, read a whole block (168 bytes: 56 triples)
       at once; below q kept (the matrix is public: rejection on it leaks nothing) */
    PqSponge k;
    uint8_t ij[2] = {j, i}, b[168];
    sp_init(&k, 168);
    sp_absorb(&k, rho, 32);
    sp_absorb(&k, ij, 2);
    sp_finish(&k, 0x1F);
    int n = 0;
    while (n < 256) {
        sp_squeeze(&k, b, 168);
        for (int p = 0; p < 168 && n < 256; p += 3) {
            int d1 = b[p] | ((b[p + 1] & 15) << 8), d2 = (b[p + 1] >> 4) | (b[p + 2] << 4);
            if (d1 < KQ) a->c[n++] = (int16_t)d1;
            if (d2 < KQ && n < 256) a->c[n++] = (int16_t)d2;
        }
    }
}
static void k_cbd(KPoly *f, int eta, const uint8_t s[32], uint8_t nonce) {
    /* CBD_eta: each coefficient is (eta bits summed) - (the next eta bits summed), worked on whole words: the
       bits of 2 eta-bit pairs counted with masks and shifts (no branch, no index on the secret bits) */
    uint8_t buf[192 + 8];
    SHAKE256(buf, 64 * (size_t)eta, s, 32, &nonce, 1);
    if (eta == 2) {
        for (int w = 0; w < 32; w++) {                     /* 4 bytes: 8 coefficients */
            uint32_t t = (uint32_t)buf[4 * w] | (uint32_t)buf[4 * w + 1] << 8 | (uint32_t)buf[4 * w + 2] << 16 |
                         (uint32_t)buf[4 * w + 3] << 24;
            uint32_t d = (t & 0x55555555u) + ((t >> 1) & 0x55555555u);
            for (int j = 0; j < 8; j++) {
                int x = (int)((d >> (4 * j)) & 3), y = (int)((d >> (4 * j + 2)) & 3);
                int v = x - y;
                f->c[8 * w + j] = (int16_t)(v + ((v >> 31) & KQ));
            }
        }
    } else {                                              /* eta 3: 3 bytes, 4 coefficients */
        for (int w = 0; w < 64; w++) {
            uint32_t t = (uint32_t)buf[3 * w] | (uint32_t)buf[3 * w + 1] << 8 | (uint32_t)buf[3 * w + 2] << 16;
            uint32_t d = (t & 0x00249249u) + ((t >> 1) & 0x00249249u) + ((t >> 2) & 0x00249249u);
            for (int j = 0; j < 4; j++) {
                int x = (int)((d >> (6 * j)) & 7), y = (int)((d >> (6 * j + 3)) & 7);
                int v = x - y;
                f->c[4 * w + j] = (int16_t)(v + ((v >> 31) & KQ));
            }
        }
    }
}
static void k_encode(uint8_t *out, const KPoly *f, int d) {           /* ByteEncode_d */
    uint32_t acc = 0; int bits = 0, o = 0;
    for (int i = 0; i < 256; i++) {
        acc |= (uint32_t)(f->c[i] & ((1 << d) - 1)) << bits;
        bits += d;
        while (bits >= 8) { out[o++] = (uint8_t)acc; acc >>= 8; bits -= 8; }
    }
}
static void k_decode(KPoly *f, const uint8_t *in, int d) {            /* ByteDecode_d (d = 12: mod q) */
    uint32_t acc = 0; int bits = 0, o = 0;
    for (int i = 0; i < 256; i++) {
        while (bits < d) { acc |= (uint32_t)in[o++] << bits; bits += 8; }
        int v = (int)(acc & ((1u << d) - 1));
        acc >>= d; bits -= d;
        f->c[i] = (int16_t)(d == 12 ? kadd(v) : v);       /* (v < 2^12 < 2q) */
    }
}
static void k_compress(KPoly *f, int d) {
    for (int i = 0; i < 256; i++)
        f->c[i] = (int16_t)(((((uint32_t)f->c[i] << d) + KQ / 2) / KQ) & ((1u << d) - 1));
}
static void k_decompress(KPoly *f, int d) {
    for (int i = 0; i < 256; i++) f->c[i] = (int16_t)(((uint32_t)f->c[i] * KQ + (1u << (d - 1))) >> d);
}

typedef struct { int k, eta1, du, dv; } KParams;
static int k_params(int k, KParams *p) {
    if (k != 2 && k != 3 && k != 4) return 0;
    p->k = k; p->eta1 = k == 2 ? 3 : 2; p->du = k == 4 ? 11 : 10; p->dv = k == 4 ? 5 : 4;
    return 1;
}
size_t apsi_mlkem_sizes(int k, int which) {           /* 0: encapsulation key, 1: decapsulation key, 2: ciphertext */
    KParams p;
    if (!k_params(k, &p)) return 0;
    return which == 0 ? 384u * k + 32 : which == 1 ? 768u * k + 96 : 32u * (p.du * k + p.dv);
}

static void kpke_encrypt(const KParams *p, const uint8_t *ek, const uint8_t m[32], const uint8_t r[32], uint8_t *c) {
    int k = p->k;
    KPoly t[4], y[4], u[4], v, e, mu;
    const uint8_t *rho = ek + 384 * k;
    for (int i = 0; i < k; i++) k_decode(&t[i], ek + 384 * i, 12);
    uint8_t n = 0;
    for (int i = 0; i < k; i++) { k_cbd(&y[i], p->eta1, r, n++); k_ntt(&y[i]); }
    for (int i = 0; i < k; i++) {                        /* u = NTT^-1(A^T y) + e1 */
        memset(&u[i], 0, sizeof u[i]);
        for (int j = 0; j < k; j++) { KPoly a; k_sample_ntt(&a, rho, (uint8_t)i, (uint8_t)j); k_mul_acc(&u[i], &a, &y[j]); }
    }
    for (int i = 0; i < k; i++) {
        k_intt(&u[i]);
        k_cbd(&e, 2, r, n++);
        for (int j = 0; j < 256; j++) u[i].c[j] = kmodq(u[i].c[j] + e.c[j]);
    }
    memset(&v, 0, sizeof v);
    for (int i = 0; i < k; i++) k_mul_acc(&v, &t[i], &y[i]);
    k_intt(&v);
    k_cbd(&e, 2, r, n++);
    k_decode(&mu, m, 1);
    k_decompress(&mu, 1);
    for (int j = 0; j < 256; j++) v.c[j] = kmodq(v.c[j] + e.c[j] + mu.c[j]);
    for (int i = 0; i < k; i++) { k_compress(&u[i], p->du); k_encode(c + 32 * p->du * i, &u[i], p->du); }
    k_compress(&v, p->dv);
    k_encode(c + 32 * p->du * k, &v, p->dv);
}

int apsi_mlkem_keygen_internal(int k, const uint8_t d[32], const uint8_t z[32], uint8_t *ek, uint8_t *dk) {
    KParams p;
    if (!k_params(k, &p)) return -1;
    k_init();
    uint8_t g[64], kb = (uint8_t)k;
    SHA3_512(g, d, 32, &kb, 1);
    const uint8_t *rho = g, *sigma = g + 32;
    KPoly s[4], e, t;
    uint8_t n = 0;
    for (int i = 0; i < k; i++) { k_cbd(&s[i], p.eta1, sigma, n++); k_ntt(&s[i]); }
    for (int i = 0; i < k; i++) {
        memset(&t, 0, sizeof t);
        for (int j = 0; j < k; j++) { KPoly a; k_sample_ntt(&a, rho, (uint8_t)j, (uint8_t)i); k_mul_acc(&t, &a, &s[j]); }
        k_cbd(&e, p.eta1, sigma, (uint8_t)(k + i));
        k_ntt(&e);
        for (int j = 0; j < 256; j++) t.c[j] = kmodq(t.c[j] + e.c[j]);
        k_encode(ek + 384 * i, &t, 12);
    }
    (void)n;
    memcpy(ek + 384 * k, rho, 32);
    for (int i = 0; i < k; i++) k_encode(dk + 384 * i, &s[i], 12);
    memcpy(dk + 384 * k, ek, 384 * k + 32);
    SHA3_256(dk + 768 * k + 32, ek, 384 * k + 32, NULL, 0);
    memcpy(dk + 768 * k + 64, z, 32);
    memset(s, 0, sizeof s); memset(g, 0, sizeof g);
    return 0;
}

static int k_ek_ok(int k, const uint8_t *ek) {        /* the modulus check of FIPS 203 7.2 */
    for (int i = 0; i < k; i++) {
        KPoly f; uint8_t b[384];
        k_decode(&f, ek + 384 * i, 12);
        k_encode(b, &f, 12);
        if (memcmp(b, ek + 384 * i, 384)) return 0;
    }
    return 1;
}

int apsi_mlkem_encaps_internal(int k, const uint8_t *ek, const uint8_t m[32], uint8_t K[32], uint8_t *c) {
    KParams p;
    if (!k_params(k, &p)) return -1;
    k_init();
    if (!k_ek_ok(k, ek)) return -2;
    uint8_t h[32], g[64];
    SHA3_256(h, ek, 384 * k + 32, NULL, 0);
    SHA3_512(g, m, 32, h, 32);
    kpke_encrypt(&p, ek, m, g + 32, c);
    memcpy(K, g, 32);
    memset(g, 0, sizeof g);
    return 0;
}

int apsi_mlkem_decaps(int k, const uint8_t *dk, const uint8_t *c, uint8_t K[32]) {
    KParams p;
    if (!k_params(k, &p)) return -1;
    k_init();
    const uint8_t *ek = dk + 384 * k, *h = dk + 768 * k + 32, *z = dk + 768 * k + 64;
    uint8_t hc[32];
    SHA3_256(hc, ek, 384 * k + 32, NULL, 0);
    if (memcmp(hc, h, 32)) return -2;                  /* the hash check of FIPS 203 7.3 (public data) */
    /* m' = Decrypt(dk_pke, c) */
    KPoly s, u[4], v, w;
    for (int i = 0; i < k; i++) { k_decode(&u[i], c + 32 * p.du * i, p.du); k_decompress(&u[i], p.du); k_ntt(&u[i]); }
    k_decode(&v, c + 32 * p.du * k, p.dv);
    k_decompress(&v, p.dv);
    memset(&w, 0, sizeof w);
    for (int i = 0; i < k; i++) { k_decode(&s, dk + 384 * i, 12); k_mul_acc(&w, &s, &u[i]); }
    k_intt(&w);
    for (int j = 0; j < 256; j++) w.c[j] = kmodq(v.c[j] - w.c[j]);
    k_compress(&w, 1);
    uint8_t m[32], g[64], kbar[32];
    k_encode(m, &w, 1);
    SHA3_512(g, m, 32, h, 32);
    SHAKE256(kbar, 32, z, 32, c, 32u * (p.du * k + p.dv));
    size_t clen = 32u * (p.du * k + p.dv);
    uint8_t c2[1600];
    kpke_encrypt(&p, ek, m, g + 32, c2);
    uint8_t diff = 0;
    for (size_t i = 0; i < clen; i++) diff |= c[i] ^ c2[i];
    uint8_t mask = (uint8_t)(-(int)((diff | (uint8_t)-diff) >> 7));   /* 0xFF when the ciphertexts differ */
    for (int i = 0; i < 32; i++) K[i] = (uint8_t)((g[i] & ~mask) | (kbar[i] & mask));
    memset(&s, 0, sizeof s); memset(m, 0, sizeof m); memset(g, 0, sizeof g); memset(&w, 0, sizeof w);
    return 0;
}

/* ------------------------------------------------------------------------------------------------ ML-DSA */
#define DQ 8380417
#define DD 13
typedef struct { int32_t c[256]; } DPoly;
typedef struct { int k, l, eta, tau, beta, gamma1, gamma2, omega, lambda; } DParams;
static int32_t dzeta[256];
static int dready;

static int d_params(int set, DParams *p) {
    if (set == 44) { DParams q = {4, 4, 2, 39, 78, 1 << 17, (DQ - 1) / 88, 80, 128}; *p = q; return 1; }
    if (set == 65) { DParams q = {6, 5, 4, 49, 196, 1 << 19, (DQ - 1) / 32, 55, 192}; *p = q; return 1; }
    if (set == 87) { DParams q = {8, 7, 2, 60, 120, 1 << 19, (DQ - 1) / 32, 75, 256}; *p = q; return 1; }
    return 0;
}
static int32_t d_mont(int64_t a);
/* x mod q in [0, q) for |x| < q 2^31 (a sum of up to 7 products of coefficients): two Montgomery steps, x 2^-32
   and then times 2^64 mod q, so no division: as fast on every processor and the same time for every value
   (a division's time can depend on the secret it divides) */
static int32_t dmod(int64_t x) { int32_t r = d_mont((int64_t)d_mont(x) * 2365951); r += (r >> 31) & DQ; return r; }
static int brv8(int i) { int r = 0; for (int k = 0; k < 8; k++) r |= ((i >> k) & 1) << (7 - k); return r; }
static int32_t dzm[256], dzm_inv[256];          /* the zetas times 2^32 mod q (Montgomery form), and of q - zeta */
static void d_init(void) {
    if (dready) return;
    for (int i = 0; i < 256; i++) {
        int64_t r = 1; for (int e = brv8(i); e > 0; e--) r = r * 1753 % DQ;
        dzeta[i] = (int32_t)r;
        dzm[i] = (int32_t)((r << 32) % DQ);
        dzm_inv[i] = (int32_t)((((int64_t)DQ - r) << 32) % DQ);
    }
    dready = 1;
}
/* Montgomery reduction: a * 2^-32 mod q in (-q, q), for |a| < q 2^31 (q^-1 mod 2^32 = 58728449); no division */
static int32_t d_mont(int64_t a) {
    int32_t t = (int32_t)((uint32_t)(int32_t)a * 58728449u);
    return (int32_t)((a - (int64_t)t * DQ) >> 32);
}
static int32_t d_norm(int32_t r) { r += (r >> 31) & DQ; return r; }                 /* (-q, q) -> [0, q) */
static void d_ntt(DPoly *w) {
    /* lazy: no correction inside (a coefficient grows by under q a level: |c| < 9q after 8 levels, and z c stays
       inside d_mont's range); one reduction at the end puts every coefficient back in [0, q) */
    int m = 0;
    for (int len = 128; len >= 1; len >>= 1)
        for (int st = 0; st < 256; st += 2 * len) {
            int64_t z = dzm[++m];
            int32_t *x = w->c + st, *y = x + len;
            for (int j = 0; j < len; j++) {
                int32_t u = x[j], t = d_mont(z * y[j]);
                y[j] = u - t;
                x[j] = u + t;
            }
        }
    for (int j = 0; j < 256; j++) {
        int32_t a = w->c[j];
        a -= ((a + (1 << 22)) >> 23) * DQ;              /* |a| < 9q -> (-q, q) */
        w->c[j] = d_norm(a);
    }
}
static void d_intt(DPoly *w) {
    int m = 256;
    for (int len = 1; len < 256; len <<= 1)
        for (int st = 0; st < 256; st += 2 * len) {
            int64_t z = dzm_inv[--m];
            int32_t *x = w->c + st, *y = x + len;
            for (int j = 0; j < len; j++) {
                int32_t u = x[j], v = y[j];
                x[j] = d_norm(u + v - DQ);
                y[j] = d_norm(d_mont(z * ((int64_t)u - v + DQ)));
            }
        }
    for (int j = 0; j < 256; j++) w->c[j] = d_norm(d_mont((int64_t)w->c[j] * 16382));   /* 256^-1 2^32 mod q */
}
static void d_pmul(DPoly *r, const DPoly *a, const DPoly *b) { for (int i = 0; i < 256; i++) r->c[i] = dmod((int64_t)a->c[i] * b->c[i]); }
/* (every polynomial here has its coefficients in [0, q): a sum or difference needs one masked correction) */
static void d_add(DPoly *r, const DPoly *a, const DPoly *b) { for (int i = 0; i < 256; i++) r->c[i] = d_norm(a->c[i] + b->c[i] - DQ); }
static void d_sub(DPoly *r, const DPoly *a, const DPoly *b) { for (int i = 0; i < 256; i++) r->c[i] = d_norm(a->c[i] - b->c[i]); }
static void d_macc(DPoly *r, const DPoly *a, const DPoly *x, int n) {   /* r = a[0] x[0] + ... + a[n-1] x[n-1] */
    for (int i = 0; i < 256; i++) {                     /* (n <= 7 products below 2^46 each: one reduction) */
        int64_t acc = 0;
        for (int s = 0; s < n; s++) acc += (int64_t)a[s].c[i] * x[s].c[i];
        r->c[i] = dmod(acc);
    }
}
static int32_t d_center(int32_t r) { return r > (DQ - 1) / 2 ? r - DQ : r; }    /* [0, q) -> (-q/2, q/2] */

static void d_rej_ntt(DPoly *a, const uint8_t rho[32], uint8_t s, uint8_t r) {
    PqSponge k; uint8_t b[3], sr[2] = {s, r};
    sp_init(&k, 168); sp_absorb(&k, rho, 32); sp_absorb(&k, sr, 2); sp_finish(&k, 0x1F);
    int n = 0;
    while (n < 256) {
        sp_squeeze(&k, b, 3);
        int32_t z = b[0] | (b[1] << 8) | ((b[2] & 127) << 16);
        if (z < DQ) a->c[n++] = z;
    }
}
static void d_rej_bounded(DPoly *a, const uint8_t rho[64], uint16_t idx, int eta) {
    PqSponge k; uint8_t b, ib[2] = {(uint8_t)idx, (uint8_t)(idx >> 8)};
    sp_init(&k, 136); sp_absorb(&k, rho, 64); sp_absorb(&k, ib, 2); sp_finish(&k, 0x1F);
    int n = 0;
    while (n < 256) {
        sp_squeeze(&k, &b, 1);
        int z[2] = {b & 15, b >> 4};
        for (int t = 0; t < 2 && n < 256; t++) {
            if (eta == 2 && z[t] < 15) a->c[n++] = dmod(2 - z[t] % 5);
            else if (eta == 4 && z[t] < 9) a->c[n++] = dmod(4 - z[t]);
        }
    }
}
/* packing: n values of `bits` bits, value = b - w (BitPack) or w (SimpleBitPack: b = 0, sign +) */
static void d_pack(uint8_t *out, const DPoly *w, int bits, int32_t b, int neg) {
    uint64_t acc = 0; int nb = 0, o = 0;
    for (int i = 0; i < 256; i++) {
        int32_t v = neg ? b - d_center(w->c[i]) : w->c[i];
        acc |= (uint64_t)(uint32_t)v << nb; nb += bits;
        while (nb >= 8) { out[o++] = (uint8_t)acc; acc >>= 8; nb -= 8; }
    }
}
static void d_unpack(DPoly *w, const uint8_t *in, int bits, int32_t b, int neg) {
    uint64_t acc = 0; int nb = 0, o = 0;
    for (int i = 0; i < 256; i++) {
        while (nb < bits) { acc |= (uint64_t)in[o++] << nb; nb += 8; }
        int32_t v = (int32_t)(acc & ((1ULL << bits) - 1)); acc >>= bits; nb -= bits;
        w->c[i] = neg ? d_norm(b - v) : v;                /* (|b - v| < 2^20 < q) */
    }
}
static int bitlen(int32_t x) { int n = 0; while (x) { n++; x >>= 1; } return n; }

size_t apsi_mldsa_sizes(int set, int which) {         /* 0 public key, 1 secret key, 2 signature */
    DParams p;
    if (!d_params(set, &p)) return 0;
    int eb = bitlen(2 * p.eta), gb = 1 + bitlen(p.gamma1 - 1);
    if (which == 0) return 32 + 320u * p.k;
    if (which == 1) return 128 + 32u * ((p.k + p.l) * eb) + 416u * p.k;
    return (size_t)p.lambda / 4 + 32u * p.l * gb + p.omega + p.k;
}

static void d_power2round(int32_t r, int32_t *r1, int32_t *r0) {
    int32_t r1_ = (r + (1 << (DD - 1)) - 1) >> DD;     /* r0 = r mod± 2^13 in (-2^12, 2^12] */
    *r1 = r1_; *r0 = r - (r1_ << DD);
}
static void d_decompose(const DParams *p, int32_t r, int32_t *r1, int32_t *r0) {
    /* r in [0, q): r1 = round(r / 2 gamma2) from multiplies and shifts, 0 in place of the top value (r - r0 = q - 1
       wraps), r0 = r - r1 2 gamma2 taken below (q - 1) / 2; no branch, no division (constant time) */
    int32_t a1 = (r + 127) >> 7;
    if (p->gamma2 == (DQ - 1) / 32) {
        a1 = (a1 * 1025 + (1 << 21)) >> 22;
        a1 &= 15;
    } else {
        a1 = (a1 * 11275 + (1 << 23)) >> 24;
        a1 ^= ((43 - a1) >> 31) & a1;
    }
    int32_t a0 = r - a1 * 2 * p->gamma2;
    a0 -= (((DQ - 1) / 2 - a0) >> 31) & DQ;
    *r1 = a1; *r0 = a0;
}
static int32_t d_usehint(const DParams *p, int h, int32_t r) {
    int32_t m = (DQ - 1) / (2 * p->gamma2), r1, r0;
    d_decompose(p, r, &r1, &r0);
    int32_t up = r1 + 1, dn = r1 - 1;
    up &= -(int32_t)(up != m);                            /* (r1 + 1) mod m, (r1 - 1) mod m without a division */
    dn += m & -(int32_t)(dn < 0);
    return h ? (r0 > 0 ? up : dn) : r1;
}
static void d_expand_a(const DParams *p, DPoly *A, const uint8_t rho[32]) {
    for (int r = 0; r < p->k; r++) for (int s = 0; s < p->l; s++) d_rej_ntt(&A[r * p->l + s], rho, (uint8_t)s, (uint8_t)r);
}
static void d_sample_in_ball(const DParams *p, DPoly *c, const uint8_t *ct) {
    PqSponge k; uint8_t s[8], j;
    sp_init(&k, 136); sp_absorb(&k, ct, (size_t)p->lambda / 4); sp_finish(&k, 0x1F);
    sp_squeeze(&k, s, 8);
    uint64_t h = 0; for (int i = 0; i < 8; i++) h |= (uint64_t)s[i] << (8 * i);
    memset(c, 0, sizeof *c);
    for (int i = 256 - p->tau; i < 256; i++) {
        do sp_squeeze(&k, &j, 1); while (j > i);
        c->c[i] = c->c[j];
        c->c[j] = (h >> (i + p->tau - 256)) & 1 ? DQ - 1 : 1;
    }
}
static void d_w1_encode(const DParams *p, uint8_t *out, const DPoly *w1) {
    int bits = p->gamma2 == (DQ - 1) / 88 ? 6 : 4;
    for (int i = 0; i < p->k; i++) d_pack(out + 32 * bits * i, &w1[i], bits, 0, 0);
}

int apsi_mldsa_keygen_internal(int set, const uint8_t xi[32], uint8_t *pk, uint8_t *sk) {
    DParams p;
    if (!d_params(set, &p)) return -1;
    d_init();
    int k = p.k, l = p.l, eb = bitlen(2 * p.eta);
    uint8_t seed[128], kl[2] = {(uint8_t)k, (uint8_t)l};
    SHAKE256(seed, 128, xi, 32, kl, 2);
    const uint8_t *rho = seed, *rhop = seed + 32, *K = seed + 96;
    DPoly A[56], s1[7], s1h[7], s2[8], t, t1, t0;
    d_expand_a(&p, A, rho);
    for (int r = 0; r < l; r++) { d_rej_bounded(&s1[r], rhop, (uint16_t)r, p.eta); s1h[r] = s1[r]; d_ntt(&s1h[r]); }
    for (int r = 0; r < k; r++) d_rej_bounded(&s2[r], rhop, (uint16_t)(r + l), p.eta);
    memcpy(pk, rho, 32);
    uint8_t *t0out = sk + 128 + 32 * ((k + l) * eb);
    for (int r = 0; r < k; r++) {
        DPoly acc;
        d_macc(&acc, &A[r * l], s1h, l);
        d_intt(&acc);
        d_add(&t, &acc, &s2[r]);
        for (int i = 0; i < 256; i++) d_power2round(t.c[i], &t1.c[i], &t0.c[i]);
        d_pack(pk + 32 + 320 * r, &t1, 10, 0, 0);
        for (int i = 0; i < 256; i++) t0.c[i] = dmod(t0.c[i]);
        d_pack(t0out + 416 * r, &t0, 13, 1 << (DD - 1), 1);
    }
    memcpy(sk, rho, 32);
    memcpy(sk + 32, K, 32);
    SHAKE256(sk + 64, 64, pk, 32 + 320u * k, NULL, 0);
    for (int r = 0; r < l; r++) d_pack(sk + 128 + 32 * eb * r, &s1[r], eb, p.eta, 1);
    for (int r = 0; r < k; r++) d_pack(sk + 128 + 32 * eb * (l + r), &s2[r], eb, p.eta, 1);
    memset(seed, 0, sizeof seed); memset(s1, 0, sizeof s1); memset(s2, 0, sizeof s2); memset(s1h, 0, sizeof s1h);
    return 0;
}

/* mu = H(tr || M', 64); M' = message (internal), or 0 || len(ctx) || ctx || message (pure ML-DSA) */
static int d_mu(const uint8_t tr[64], const uint8_t *msg, size_t mlen, int external, const uint8_t *ctx, size_t clen,
                uint8_t mu[64]);
int apsi_mldsa_mu(int set, const uint8_t *pk, const uint8_t *msg, size_t mlen, int external, const uint8_t *ctx,
                  size_t clen, uint8_t mu[64]) {
    DParams p;
    if (!d_params(set, &p) || clen > 255) return -1;
    uint8_t tr[64];
    SHAKE256(tr, 64, pk, 32 + 320u * p.k, NULL, 0);
    return d_mu(tr, msg, mlen, external, ctx, clen, mu);
}
/* the same from the secret key (its bytes 64..127 are tr = H(pk)) */
int apsi_mldsa_mu_sk(int set, const uint8_t *sk, const uint8_t *msg, size_t mlen, int external, const uint8_t *ctx,
                     size_t clen, uint8_t mu[64]) {
    DParams p;
    if (!d_params(set, &p) || clen > 255) return -1;
    return d_mu(sk + 64, msg, mlen, external, ctx, clen, mu);
}
static int d_mu(const uint8_t tr[64], const uint8_t *msg, size_t mlen, int external, const uint8_t *ctx, size_t clen,
                uint8_t mu[64]) {
    PqSponge k;
    sp_init(&k, 136);
    sp_absorb(&k, tr, 64);
    if (external) { uint8_t h[2] = {0, (uint8_t)clen}; sp_absorb(&k, h, 2); if (clen) sp_absorb(&k, ctx, clen); }
    if (mlen) sp_absorb(&k, msg, mlen);
    sp_finish(&k, 0x1F);
    sp_squeeze(&k, mu, 64);
    return 0;
}

int apsi_mldsa_sign_mu(int set, const uint8_t *sk, const uint8_t mu[64], const uint8_t rnd[32], uint8_t *sig) {
    DParams p;
    if (!d_params(set, &p)) return -1;
    d_init();
    int k = p.k, l = p.l, eb = bitlen(2 * p.eta), gb = 1 + bitlen(p.gamma1 - 1);
    const uint8_t *rho = sk, *K = sk + 32;
    DPoly A[56], s1[7], s2[8], t0[8], y[7], yh[7], w[8], w1[8], c, z[7], cs2, ct0, h[8];
    for (int r = 0; r < l; r++) { d_unpack(&s1[r], sk + 128 + 32 * eb * r, eb, p.eta, 1); d_ntt(&s1[r]); }
    for (int r = 0; r < k; r++) { d_unpack(&s2[r], sk + 128 + 32 * eb * (l + r), eb, p.eta, 1); d_ntt(&s2[r]); }
    for (int r = 0; r < k; r++) { d_unpack(&t0[r], sk + 128 + 32 * eb * (k + l) + 416 * r, 13, 1 << (DD - 1), 1); d_ntt(&t0[r]); }
    d_expand_a(&p, A, rho);
    uint8_t rhopp[64];
    pq_hash(-256, rhopp, 64, K, 32, rnd, 32, mu, 64);
    uint8_t w1b[8 * 32 * 6], ct[64];
    for (int kappa = 0; kappa < 65536 * 4; kappa += l) {
        for (int r = 0; r < l; r++) {                        /* ExpandMask */
            uint8_t buf[32 * 20], ib[2] = {(uint8_t)(kappa + r), (uint8_t)((kappa + r) >> 8)};
            SHAKE256(buf, 32u * gb, rhopp, 64, ib, 2);
            d_unpack(&y[r], buf, gb, p.gamma1, 1);
            yh[r] = y[r]; d_ntt(&yh[r]);
        }
        for (int r = 0; r < k; r++) {
            d_macc(&w[r], &A[r * l], yh, l);
            d_intt(&w[r]);
            for (int i = 0; i < 256; i++) { int32_t r0; d_decompose(&p, w[r].c[i], &w1[r].c[i], &r0); }
        }
        d_w1_encode(&p, w1b, w1);
        int wl = (p.gamma2 == (DQ - 1) / 88 ? 6 : 4) * 32 * k;
        pq_hash(-256, ct, (size_t)p.lambda / 4, mu, 64, w1b, (size_t)wl, NULL, 0);
        d_sample_in_ball(&p, &c, ct);
        d_ntt(&c);
        int ok = 1;
        for (int r = 0; r < l && ok; r++) {
            DPoly cs1; d_pmul(&cs1, &c, &s1[r]); d_intt(&cs1);
            d_add(&z[r], &y[r], &cs1);
            for (int i = 0; i < 256; i++) { int32_t v = d_center(z[r].c[i]); if (v >= p.gamma1 - p.beta || -v >= p.gamma1 - p.beta) ok = 0; }
        }
        int ones = 0;
        for (int r = 0; r < k && ok; r++) {
            d_pmul(&cs2, &c, &s2[r]); d_intt(&cs2);
            DPoly wcs; d_sub(&wcs, &w[r], &cs2);
            int32_t hb[256];                                 /* HighBits(w - cs2) */
            for (int i = 0; i < 256; i++) {
                int32_t r0; d_decompose(&p, wcs.c[i], &hb[i], &r0);
                if (r0 >= p.gamma2 - p.beta || -r0 >= p.gamma2 - p.beta) ok = 0;
            }
            if (!ok) break;
            d_pmul(&ct0, &c, &t0[r]); d_intt(&ct0);
            for (int i = 0; i < 256; i++) {
                int32_t v = d_center(ct0.c[i]); if (v >= p.gamma2 || -v >= p.gamma2) ok = 0;
                /* MakeHint(-ct0, w - cs2 + ct0): HighBits(w - cs2 + ct0) != HighBits(w - cs2) */
                int32_t rr = d_norm(wcs.c[i] + ct0.c[i] - DQ), a1, a0;
                d_decompose(&p, rr, &a1, &a0);
                h[r].c[i] = a1 != hb[i]; ones += h[r].c[i];
            }
        }
        if (!ok || ones > p.omega) continue;
        memcpy(sig, ct, (size_t)p.lambda / 4);
        uint8_t *zo = sig + p.lambda / 4;
        for (int r = 0; r < l; r++) d_pack(zo + 32 * gb * r, &z[r], gb, p.gamma1, 1);
        uint8_t *ho = zo + 32 * gb * l;
        memset(ho, 0, (size_t)p.omega + k);
        int idx = 0;
        for (int r = 0; r < k; r++) {
            for (int i = 0; i < 256; i++) if (h[r].c[i]) ho[idx++] = (uint8_t)i;
            ho[p.omega + r] = (uint8_t)idx;
        }
        memset(s1, 0, sizeof s1); memset(s2, 0, sizeof s2); memset(y, 0, sizeof y); memset(rhopp, 0, sizeof rhopp);
        return 0;
    }
    return -3;
}

int apsi_mldsa_verify_mu(int set, const uint8_t *pk, const uint8_t mu[64], const uint8_t *sig, size_t siglen) {
    DParams p;
    if (!d_params(set, &p)) return -1;
    if (siglen != apsi_mldsa_sizes(set, 2)) return 0;
    d_init();
    int k = p.k, l = p.l, gb = 1 + bitlen(p.gamma1 - 1);
    DPoly A[56], t1[8], z[7], c, h[8], w1[8];
    const uint8_t *ct = sig, *zo = sig + p.lambda / 4, *ho = zo + 32 * gb * l;
    int idx = 0;                                          /* HintBitUnpack, with its malformation checks */
    for (int r = 0; r < k; r++) {
        memset(&h[r], 0, sizeof h[r]);
        int end = ho[p.omega + r];
        if (end < idx || end > p.omega) return 0;
        int first = idx;
        while (idx < end) {
            if (idx > first && ho[idx - 1] >= ho[idx]) return 0;
            h[r].c[ho[idx]] = 1; idx++;
        }
    }
    for (int i = idx; i < p.omega; i++) if (ho[i]) return 0;
    for (int r = 0; r < l; r++) {
        d_unpack(&z[r], zo + 32 * gb * r, gb, p.gamma1, 1);
        for (int i = 0; i < 256; i++) { int32_t v = d_center(z[r].c[i]); if (v >= p.gamma1 - p.beta || -v >= p.gamma1 - p.beta) return 0; }
        d_ntt(&z[r]);
    }
    for (int r = 0; r < k; r++) {
        d_unpack(&t1[r], pk + 32 + 320 * r, 10, 0, 0);
        for (int i = 0; i < 256; i++) t1[r].c[i] = dmod((int64_t)t1[r].c[i] << DD);
        d_ntt(&t1[r]);
    }
    d_expand_a(&p, A, pk);
    d_sample_in_ball(&p, &c, ct);
    d_ntt(&c);
    for (int r = 0; r < k; r++) {
        DPoly acc, tmp; memset(&acc, 0, sizeof acc);
        d_macc(&acc, &A[r * l], z, l);
        d_pmul(&tmp, &c, &t1[r]); d_sub(&acc, &acc, &tmp);
        d_intt(&acc);
        for (int i = 0; i < 256; i++) w1[r].c[i] = d_usehint(&p, h[r].c[i], acc.c[i]);
    }
    uint8_t w1b[8 * 32 * 6], ct2[64];
    d_w1_encode(&p, w1b, w1);
    int wl = (p.gamma2 == (DQ - 1) / 88 ? 6 : 4) * 32 * k;
    pq_hash(-256, ct2, (size_t)p.lambda / 4, mu, 64, w1b, (size_t)wl, NULL, 0);
    return memcmp(ct, ct2, (size_t)p.lambda / 4) == 0;
}

/* ------------------------------------------------------------------------------------------------ Ascon-AEAD128
   (NIST SP 800-232): the second, independent cipher of Apsi's layered encryption (a permutation design next to
   ChaCha20's ARX). Checked against the Ascon team's KAT (tests/pqc). */
static uint64_t as_ror(uint64_t x, int n) { return x >> n | x << (-n & 63); }
static void as_round(uint64_t *x, uint8_t c) {
    uint64_t t[5];
    x[2] ^= c;
    x[0] ^= x[4]; x[4] ^= x[3]; x[2] ^= x[1];
    for (int i = 0; i < 5; i++) t[i] = x[i] ^ (~x[(i + 1) % 5] & x[(i + 2) % 5]);
    t[1] ^= t[0]; t[0] ^= t[4]; t[3] ^= t[2]; t[2] = ~t[2];
    x[0] = t[0] ^ as_ror(t[0], 19) ^ as_ror(t[0], 28);
    x[1] = t[1] ^ as_ror(t[1], 61) ^ as_ror(t[1], 39);
    x[2] = t[2] ^ as_ror(t[2], 1) ^ as_ror(t[2], 6);
    x[3] = t[3] ^ as_ror(t[3], 10) ^ as_ror(t[3], 17);
    x[4] = t[4] ^ as_ror(t[4], 7) ^ as_ror(t[4], 41);
}
static void as_p(uint64_t *x, int rounds) { for (int r = 12 - rounds; r < 12; r++) as_round(x, (uint8_t)(((15 - r) << 4) | r)); }
static uint64_t as_load(const uint8_t *b, size_t n) { uint64_t x = 0; for (size_t i = 0; i < n; i++) x |= (uint64_t)b[i] << (8 * i); return x; }
static void as_store(uint8_t *b, uint64_t x, size_t n) { for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(x >> (8 * i)); }
static uint64_t as_clear(uint64_t x, size_t n) { for (size_t i = 0; i < n; i++) x &= ~(0xFFULL << (8 * i)); return x; }
#define AS_IV (1ULL | (12ULL << 16) | (8ULL << 20) | (128ULL << 24) | (16ULL << 40))
static void as_start(uint64_t *x, const uint8_t k[16], const uint8_t n[16], const uint8_t *ad, size_t adlen) {
    uint64_t K0 = as_load(k, 8), K1 = as_load(k + 8, 8);
    x[0] = AS_IV; x[1] = K0; x[2] = K1; x[3] = as_load(n, 8); x[4] = as_load(n + 8, 8);
    as_p(x, 12);
    x[3] ^= K0; x[4] ^= K1;
    if (adlen) {
        while (adlen >= 16) { x[0] ^= as_load(ad, 8); x[1] ^= as_load(ad + 8, 8); as_p(x, 8); ad += 16; adlen -= 16; }
        if (adlen >= 8) { x[0] ^= as_load(ad, 8); x[1] ^= as_load(ad + 8, adlen - 8); x[1] ^= 1ULL << (8 * (adlen - 8)); }
        else { x[0] ^= as_load(ad, adlen); x[0] ^= 1ULL << (8 * adlen); }
        as_p(x, 8);
    }
    x[4] ^= 0x80ULL << 56;
}
static void as_finish(uint64_t *x, const uint8_t k[16], uint8_t tag[16]) {
    uint64_t K0 = as_load(k, 8), K1 = as_load(k + 8, 8);
    x[2] ^= K0; x[3] ^= K1;
    as_p(x, 12);
    x[3] ^= K0; x[4] ^= K1;
    as_store(tag, x[3], 8); as_store(tag + 8, x[4], 8);
}
void apsi_ascon_encrypt(const uint8_t k[16], const uint8_t n[16], const uint8_t *ad, size_t adlen, const uint8_t *m,
                        size_t mlen, uint8_t *c, uint8_t tag[16]) {
    uint64_t x[5];
    as_start(x, k, n, ad, adlen);
    while (mlen >= 16) {
        x[0] ^= as_load(m, 8); x[1] ^= as_load(m + 8, 8);
        as_store(c, x[0], 8); as_store(c + 8, x[1], 8);
        as_p(x, 8); m += 16; c += 16; mlen -= 16;
    }
    if (mlen >= 8) {
        x[0] ^= as_load(m, 8); x[1] ^= as_load(m + 8, mlen - 8);
        as_store(c, x[0], 8); as_store(c + 8, x[1], mlen - 8);
        x[1] ^= 1ULL << (8 * (mlen - 8));
    } else {
        x[0] ^= as_load(m, mlen); as_store(c, x[0], mlen);
        x[0] ^= 1ULL << (8 * mlen);
    }
    as_finish(x, k, tag);
}
/* 0 when the tag matches (m filled), -1 otherwise (m zeroed) */
int apsi_ascon_decrypt(const uint8_t k[16], const uint8_t n[16], const uint8_t *ad, size_t adlen, const uint8_t *c,
                       size_t clen, const uint8_t tag[16], uint8_t *m) {
    uint64_t x[5];
    uint8_t *m0 = m; size_t n0 = clen;
    as_start(x, k, n, ad, adlen);
    while (clen >= 16) {
        uint64_t c0 = as_load(c, 8), c1 = as_load(c + 8, 8);
        as_store(m, x[0] ^ c0, 8); as_store(m + 8, x[1] ^ c1, 8);
        x[0] = c0; x[1] = c1;
        as_p(x, 8); m += 16; c += 16; clen -= 16;
    }
    if (clen >= 8) {
        uint64_t c0 = as_load(c, 8), c1 = as_load(c + 8, clen - 8);
        as_store(m, x[0] ^ c0, 8); as_store(m + 8, x[1] ^ c1, clen - 8);
        x[0] = c0; x[1] = as_clear(x[1], clen - 8) | c1;
        x[1] ^= 1ULL << (8 * (clen - 8));
    } else {
        uint64_t c0 = as_load(c, clen);
        as_store(m, x[0] ^ c0, clen);
        x[0] = as_clear(x[0], clen) | c0;
        x[0] ^= 1ULL << (8 * clen);
    }
    uint8_t t2[16], d = 0;
    as_finish(x, k, t2);
    for (int i = 0; i < 16; i++) d |= t2[i] ^ tag[i];
    if (d) { memset(m0, 0, n0); return -1; }
    return 0;
}

/* ------------------------------------------------------------------------------------------------ X25519 (RFC 7748)
   The classical half of the hybrid key exchange. */
typedef int64_t fe[10];
static const int fe_bits[10] = {26, 25, 26, 25, 26, 25, 26, 25, 26, 25};
static void fe_carry(fe h, int64_t h0, int64_t h1, int64_t h2, int64_t h3, int64_t h4, int64_t h5, int64_t h6,
                     int64_t h7, int64_t h8, int64_t h9) {
    int64_t c;
    c = (h0 + ((int64_t)1 << 25)) >> 26; h1 += c; h0 -= c * ((int64_t)1 << 26);
    c = (h4 + ((int64_t)1 << 25)) >> 26; h5 += c; h4 -= c * ((int64_t)1 << 26);
    c = (h1 + ((int64_t)1 << 24)) >> 25; h2 += c; h1 -= c * ((int64_t)1 << 25);
    c = (h5 + ((int64_t)1 << 24)) >> 25; h6 += c; h5 -= c * ((int64_t)1 << 25);
    c = (h2 + ((int64_t)1 << 25)) >> 26; h3 += c; h2 -= c * ((int64_t)1 << 26);
    c = (h6 + ((int64_t)1 << 25)) >> 26; h7 += c; h6 -= c * ((int64_t)1 << 26);
    c = (h3 + ((int64_t)1 << 24)) >> 25; h4 += c; h3 -= c * ((int64_t)1 << 25);
    c = (h7 + ((int64_t)1 << 24)) >> 25; h8 += c; h7 -= c * ((int64_t)1 << 25);
    c = (h4 + ((int64_t)1 << 25)) >> 26; h5 += c; h4 -= c * ((int64_t)1 << 26);
    c = (h8 + ((int64_t)1 << 25)) >> 26; h9 += c; h8 -= c * ((int64_t)1 << 26);
    c = (h9 + ((int64_t)1 << 24)) >> 25; h0 += c * 19; h9 -= c * ((int64_t)1 << 25);
    c = (h0 + ((int64_t)1 << 25)) >> 26; h1 += c; h0 -= c * ((int64_t)1 << 26);
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4; h[5] = h5; h[6] = h6; h[7] = h7; h[8] = h8; h[9] = h9;
}
static void fe_mul(fe h, const fe f, const fe g) {
    int64_t f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4], f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8], f9 = f[9];
    int64_t g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3], g4 = g[4], g5 = g[5], g6 = g[6], g7 = g[7], g8 = g[8], g9 = g[9];
    int64_t h0 = f0 * g0 + f1 * (g9 * 38) + f2 * (g8 * 19) + f3 * (g7 * 38) + f4 * (g6 * 19) + f5 * (g5 * 38) + f6 * (g4 * 19) + f7 * (g3 * 38) + f8 * (g2 * 19) + f9 * (g1 * 38);
    int64_t h1 = f0 * g1 + f1 * g0 + f2 * (g9 * 19) + f3 * (g8 * 19) + f4 * (g7 * 19) + f5 * (g6 * 19) + f6 * (g5 * 19) + f7 * (g4 * 19) + f8 * (g3 * 19) + f9 * (g2 * 19);
    int64_t h2 = f0 * g2 + f1 * (g1 * 2) + f2 * g0 + f3 * (g9 * 38) + f4 * (g8 * 19) + f5 * (g7 * 38) + f6 * (g6 * 19) + f7 * (g5 * 38) + f8 * (g4 * 19) + f9 * (g3 * 38);
    int64_t h3 = f0 * g3 + f1 * g2 + f2 * g1 + f3 * g0 + f4 * (g9 * 19) + f5 * (g8 * 19) + f6 * (g7 * 19) + f7 * (g6 * 19) + f8 * (g5 * 19) + f9 * (g4 * 19);
    int64_t h4 = f0 * g4 + f1 * (g3 * 2) + f2 * g2 + f3 * (g1 * 2) + f4 * g0 + f5 * (g9 * 38) + f6 * (g8 * 19) + f7 * (g7 * 38) + f8 * (g6 * 19) + f9 * (g5 * 38);
    int64_t h5 = f0 * g5 + f1 * g4 + f2 * g3 + f3 * g2 + f4 * g1 + f5 * g0 + f6 * (g9 * 19) + f7 * (g8 * 19) + f8 * (g7 * 19) + f9 * (g6 * 19);
    int64_t h6 = f0 * g6 + f1 * (g5 * 2) + f2 * g4 + f3 * (g3 * 2) + f4 * g2 + f5 * (g1 * 2) + f6 * g0 + f7 * (g9 * 38) + f8 * (g8 * 19) + f9 * (g7 * 38);
    int64_t h7 = f0 * g7 + f1 * g6 + f2 * g5 + f3 * g4 + f4 * g3 + f5 * g2 + f6 * g1 + f7 * g0 + f8 * (g9 * 19) + f9 * (g8 * 19);
    int64_t h8 = f0 * g8 + f1 * (g7 * 2) + f2 * g6 + f3 * (g5 * 2) + f4 * g4 + f5 * (g3 * 2) + f6 * g2 + f7 * (g1 * 2) + f8 * g0 + f9 * (g9 * 38);
    int64_t h9 = f0 * g9 + f1 * g8 + f2 * g7 + f3 * g6 + f4 * g5 + f5 * g4 + f6 * g3 + f7 * g2 + f8 * g1 + f9 * g0;
    fe_carry(h, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9);
}
static void fe_sq(fe h, const fe f) {
    int64_t f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4], f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8], f9 = f[9];
    int64_t h0 = f0 * f0 + f1 * (f9 * 76) + f2 * (f8 * 38) + f3 * (f7 * 76) + f4 * (f6 * 38) + f5 * (f5 * 38);
    int64_t h1 = f0 * (f1 * 2) + f2 * (f9 * 38) + f3 * (f8 * 38) + f4 * (f7 * 38) + f5 * (f6 * 38);
    int64_t h2 = f0 * (f2 * 2) + f1 * (f1 * 2) + f3 * (f9 * 76) + f4 * (f8 * 38) + f5 * (f7 * 76) + f6 * (f6 * 19);
    int64_t h3 = f0 * (f3 * 2) + f1 * (f2 * 2) + f4 * (f9 * 38) + f5 * (f8 * 38) + f6 * (f7 * 38);
    int64_t h4 = f0 * (f4 * 2) + f1 * (f3 * 4) + f2 * f2 + f5 * (f9 * 76) + f6 * (f8 * 38) + f7 * (f7 * 38);
    int64_t h5 = f0 * (f5 * 2) + f1 * (f4 * 2) + f2 * (f3 * 2) + f6 * (f9 * 38) + f7 * (f8 * 38);
    int64_t h6 = f0 * (f6 * 2) + f1 * (f5 * 4) + f2 * (f4 * 2) + f3 * (f3 * 2) + f7 * (f9 * 76) + f8 * (f8 * 19);
    int64_t h7 = f0 * (f7 * 2) + f1 * (f6 * 2) + f2 * (f5 * 2) + f3 * (f4 * 2) + f8 * (f9 * 38);
    int64_t h8 = f0 * (f8 * 2) + f1 * (f7 * 4) + f2 * (f6 * 2) + f3 * (f5 * 4) + f4 * f4 + f9 * (f9 * 38);
    int64_t h9 = f0 * (f9 * 2) + f1 * (f8 * 2) + f2 * (f7 * 2) + f3 * (f6 * 2) + f4 * (f5 * 2);
    fe_carry(h, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9);
}
static void fe_add(fe h, const fe f, const fe g) { for (int i = 0; i < 10; i++) h[i] = f[i] + g[i]; }
static void fe_sub(fe h, const fe f, const fe g) { for (int i = 0; i < 10; i++) h[i] = f[i] - g[i]; }
static void fe_mul121665(fe h, const fe f) {
    fe_carry(h, f[0] * 121665, f[1] * 121665, f[2] * 121665, f[3] * 121665, f[4] * 121665, f[5] * 121665,
             f[6] * 121665, f[7] * 121665, f[8] * 121665, f[9] * 121665);
}
static void fe_cswap(fe f, fe g, int b) {                  /* by a mask: no branch on the secret bit */
    int64_t m = -(int64_t)b;
    for (int i = 0; i < 10; i++) { int64_t t = m & (f[i] ^ g[i]); f[i] ^= t; g[i] ^= t; }
}
static void fe_frombytes(fe h, const uint8_t s[32]) {      /* the low 255 bits, limb by limb */
    int pos = 0;
    for (int i = 0; i < 10; i++) {
        int64_t v = 0;
        for (int b = 0; b < fe_bits[i]; b++) { int k = pos + b; v |= (int64_t)((s[k >> 3] >> (k & 7)) & 1) << b; }
        h[i] = v; pos += fe_bits[i];
    }
}
static void fe_tobytes(uint8_t s[32], const fe f) {        /* fully reduced, little-endian */
    int64_t h[10];
    for (int i = 0; i < 10; i++) h[i] = f[i];
    for (int r = 0; r < 3; r++)
        for (int i = 0; i < 10; i++) {
            int64_t c = h[i] >> fe_bits[i];
            h[i] -= c * ((int64_t)1 << fe_bits[i]);
            if (i < 9) h[i + 1] += c; else h[0] += 19 * c;
        }
    uint8_t t[32] = {0}, u[32];
    int pos = 0;
    for (int i = 0; i < 10; i++) {
        for (int b = 0; b < fe_bits[i]; b++) { int k = pos + b; t[k >> 3] |= (uint8_t)(((h[i] >> b) & 1) << (k & 7)); }
        pos += fe_bits[i];
    }
    /* t < 2^255: minus p once when t >= p (masks, no branch) */
    static const uint8_t p[32] = {0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                  0xff, 0xff, 0xff, 0x7f};
    int borrow = 0;
    for (int i = 0; i < 32; i++) { int d = t[i] - p[i] - borrow; u[i] = (uint8_t)d; borrow = (d >> 8) & 1; }
    uint8_t keep = (uint8_t)(-borrow);                    /* borrow: t < p, keep t */
    for (int i = 0; i < 32; i++) s[i] = (uint8_t)((t[i] & keep) | (u[i] & (uint8_t)~keep));
}
static void fe_sqn(fe h, const fe f, int n) { fe_sq(h, f); for (int i = 1; i < n; i++) fe_sq(h, h); }
static void fe_invert(fe out, const fe z) {                /* z^(p-2), p = 2^255 - 19 */
    fe t0, t1, t2, t3;
    fe_sq(t0, z); fe_sqn(t1, t0, 2); fe_mul(t1, z, t1); fe_mul(t0, t0, t1);
    fe_sq(t2, t0); fe_mul(t1, t1, t2);
    fe_sqn(t2, t1, 5); fe_mul(t1, t2, t1);
    fe_sqn(t2, t1, 10); fe_mul(t2, t2, t1);
    fe_sqn(t3, t2, 20); fe_mul(t2, t3, t2);
    fe_sqn(t2, t2, 10); fe_mul(t1, t2, t1);
    fe_sqn(t2, t1, 50); fe_mul(t2, t2, t1);
    fe_sqn(t3, t2, 100); fe_mul(t2, t3, t2);
    fe_sqn(t2, t2, 50); fe_mul(t1, t2, t1);
    fe_sqn(t1, t1, 5); fe_mul(out, t1, t0);
}
/* out = scalar * point (32 bytes each, little-endian u-coordinates); 0, or -1 for the all-zero result
   (a low-order point: refused, as RFC 7748 allows). Field elements in 10 limbs of 25.5 bits (products fit int64),
   a constant-time Montgomery ladder (swaps by masks, no secret branch) */
int apsi_x25519(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]) {
    uint8_t z[32];
    fe x1, x2, z2, x3, z3, a, aa, b, bb, e, c, d, da, cb;
    memcpy(z, scalar, 32);
    z[31] = (uint8_t)((z[31] & 127) | 64); z[0] &= 248;
    fe_frombytes(x1, point);
    for (int i = 0; i < 10; i++) { x2[i] = z2[i] = z3[i] = 0; x3[i] = x1[i]; }
    x2[0] = z3[0] = 1;
    int swap = 0;
    for (int t = 254; t >= 0; t--) {
        int k = (z[t >> 3] >> (t & 7)) & 1;
        swap ^= k;
        fe_cswap(x2, x3, swap); fe_cswap(z2, z3, swap);
        swap = k;
        fe_add(a, x2, z2); fe_sq(aa, a);
        fe_sub(b, x2, z2); fe_sq(bb, b);
        fe_sub(e, aa, bb);
        fe_add(c, x3, z3); fe_sub(d, x3, z3);
        fe_mul(da, d, a); fe_mul(cb, c, b);
        fe_add(x3, da, cb); fe_sq(x3, x3);
        fe_sub(z3, da, cb); fe_sq(z3, z3); fe_mul(z3, z3, x1);
        fe_mul(x2, aa, bb);
        fe_mul121665(z2, e); fe_add(z2, z2, aa); fe_mul(z2, z2, e);
    }
    fe_cswap(x2, x3, swap); fe_cswap(z2, z3, swap);
    fe_invert(z2, z2); fe_mul(x2, x2, z2);
    fe_tobytes(out, x2);
    memset(z, 0, sizeof z);
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++) acc |= out[i];
    return acc ? 0 : -1;
}

/* ------------------------------------------------------------------------------------------------ ChaCha20-Poly1305
   (RFC 8439), for the outer layer of seal (this file stands alone: the Python side loads it as a library). */
static uint32_t cc_rol(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }
static uint32_t cc_le32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static void cc_block(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t s[16], x[16];
    s[0] = 0x61707865; s[1] = 0x3320646e; s[2] = 0x79622d32; s[3] = 0x6b206574;
    for (int i = 0; i < 8; i++) s[4 + i] = cc_le32(key + 4 * i);
    s[12] = ctr; s[13] = cc_le32(nonce); s[14] = cc_le32(nonce + 4); s[15] = cc_le32(nonce + 8);
    memcpy(x, s, sizeof s);
#define QR(a, b, c, d) x[a] += x[b]; x[d] = cc_rol(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = cc_rol(x[b] ^ x[c], 12); \
    x[a] += x[b]; x[d] = cc_rol(x[d] ^ x[a], 8); x[c] += x[d]; x[b] = cc_rol(x[b] ^ x[c], 7);
    for (int i = 0; i < 10; i++) { QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
                                   QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14) }
#undef QR
    for (int i = 0; i < 16; i++) { uint32_t v = x[i] + s[i]; out[4 * i] = (uint8_t)v; out[4 * i + 1] = (uint8_t)(v >> 8);
                                   out[4 * i + 2] = (uint8_t)(v >> 16); out[4 * i + 3] = (uint8_t)(v >> 24); }
}
static void cc_xor(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *in, uint8_t *out, size_t n) {
    uint8_t ks[64];
    for (size_t i = 0; i < n; i += 64) {
        cc_block(key, (uint32_t)(1 + i / 64), nonce, ks);
        for (size_t j = 0; j < 64 && i + j < n; j++) out[i + j] = in[i + j] ^ ks[j];
    }
}
typedef struct { uint32_t r[5], h[5], pad[4]; } PqPoly;
static void pp_init(PqPoly *p, const uint8_t k[32]) {
    p->r[0] = cc_le32(k) & 0x3ffffff; p->r[1] = (cc_le32(k + 3) >> 2) & 0x3ffff03;
    p->r[2] = (cc_le32(k + 6) >> 4) & 0x3ffc0ff; p->r[3] = (cc_le32(k + 9) >> 6) & 0x3f03fff;
    p->r[4] = (cc_le32(k + 12) >> 8) & 0x00fffff;
    memset(p->h, 0, sizeof p->h);
    for (int i = 0; i < 4; i++) p->pad[i] = cc_le32(k + 16 + 4 * i);
}
static void pp_block(PqPoly *p, const uint8_t *m, uint32_t hibit) {
    uint32_t r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    h0 += cc_le32(m) & 0x3ffffff; h1 += (cc_le32(m + 3) >> 2) & 0x3ffffff; h2 += (cc_le32(m + 6) >> 4) & 0x3ffffff;
    h3 += (cc_le32(m + 9) >> 6) & 0x3ffffff; h4 += (cc_le32(m + 12) >> 8) | hibit;
    uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
    uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
    uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
    uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
    uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;
    uint32_t c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffff;
    d1 += c; c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffff;
    d2 += c; c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffff;
    d3 += c; c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffff;
    d4 += c; c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffff;
    h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    p->h[0] = h0; p->h[1] = h1; p->h[2] = h2; p->h[3] = h3; p->h[4] = h4;
}
static void pp_padded(PqPoly *p, const uint8_t *m, size_t n) {
    while (n >= 16) { pp_block(p, m, 1u << 24); m += 16; n -= 16; }
    if (n) { uint8_t b[16] = {0}; memcpy(b, m, n); pp_block(p, b, 1u << 24); }
}
static void pp_finish(PqPoly *p, uint8_t tag[16]) {
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4], c;
    c = h1 >> 26; h1 &= 0x3ffffff; h2 += c; c = h2 >> 26; h2 &= 0x3ffffff; h3 += c; c = h3 >> 26; h3 &= 0x3ffffff;
    h4 += c; c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffff; uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff; uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    uint32_t g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1;
    h0 = (h0 & ~mask) | (g0 & mask); h1 = (h1 & ~mask) | (g1 & mask); h2 = (h2 & ~mask) | (g2 & mask);
    h3 = (h3 & ~mask) | (g3 & mask); h4 = (h4 & ~mask) | (g4 & mask);
    h0 = h0 | (h1 << 26); h1 = (h1 >> 6) | (h2 << 20); h2 = (h2 >> 12) | (h3 << 14); h3 = (h3 >> 18) | (h4 << 8);
    uint64_t f = (uint64_t)h0 + p->pad[0]; uint32_t o[4];
    o[0] = (uint32_t)f; f = (uint64_t)h1 + p->pad[1] + (f >> 32); o[1] = (uint32_t)f;
    f = (uint64_t)h2 + p->pad[2] + (f >> 32); o[2] = (uint32_t)f; f = (uint64_t)h3 + p->pad[3] + (f >> 32); o[3] = (uint32_t)f;
    for (int i = 0; i < 4; i++) { tag[4 * i] = (uint8_t)o[i]; tag[4 * i + 1] = (uint8_t)(o[i] >> 8);
                                  tag[4 * i + 2] = (uint8_t)(o[i] >> 16); tag[4 * i + 3] = (uint8_t)(o[i] >> 24); }
}
static void cc_tag(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *ad, size_t an, const uint8_t *ct,
                   size_t n, uint8_t tag[16]) {
    uint8_t otk[64], lens[16]; PqPoly p;
    cc_block(key, 0, nonce, otk);
    pp_init(&p, otk);
    pp_padded(&p, ad, an); pp_padded(&p, ct, n);
    for (int i = 0; i < 8; i++) { lens[i] = (uint8_t)((uint64_t)an >> (8 * i)); lens[8 + i] = (uint8_t)((uint64_t)n >> (8 * i)); }
    pp_block(&p, lens, 1u << 24);
    pp_finish(&p, tag);
    memset(otk, 0, sizeof otk);
}
void apsi_chacha_seal(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *ad, size_t an,
                      const uint8_t *m, size_t n, uint8_t *c, uint8_t tag[16]) {
    cc_xor(key, nonce, m, c, n);
    cc_tag(key, nonce, ad, an, c, n, tag);
}
int apsi_chacha_open(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *ad, size_t an,
                     const uint8_t *c, size_t n, const uint8_t tag[16], uint8_t *m) {
    uint8_t t2[16], d = 0;
    cc_tag(key, nonce, ad, an, c, n, t2);
    for (int i = 0; i < 16; i++) d |= t2[i] ^ tag[i];
    if (d) return -1;
    cc_xor(key, nonce, c, m, n);
    return 0;
}

/* ------------------------------------------------------------------------------------------------ seal / open
   Apsi's layered public-key encryption (format "APQ1"):
     key exchange: X25519 and ML-KEM (512 / 768 / 1024 by level 1 / 3 / 5) together: the keys stay secret while
       either one holds (classical or quantum attacker);
     keys: SHAKE256("apsi seal v1" || level || x25519 secret || ML-KEM secret || ephemeral public key || ML-KEM
       ciphertext || SHA3-256(recipient public key)) -> 32 bytes for ChaCha20-Poly1305, 16 for Ascon-AEAD128;
     data: Ascon-AEAD128 inside, ChaCha20-Poly1305 outside (two unrelated designs: both must fail), each bound to the
       header and the caller's associated data. Every message has fresh keys (zero nonces are then safe).
   public key  = "APQK" 1 level | X25519 public (32) | ML-KEM encapsulation key
   secret key  = "APQS" 1 level | X25519 secret (32) | ML-KEM decapsulation key | SHA3-256(public key)
   token       = "APQ1" level | ephemeral X25519 public (32) | ML-KEM ciphertext | outer ciphertext | outer tag (16),
                 where the outer plaintext is the inner ciphertext || inner tag (16). */
static int lvl_k(int level) { return level == 1 ? 2 : level == 3 ? 3 : level == 5 ? 4 : 0; }
size_t apsi_seal_sizes(int level, int which) {        /* 0 public key, 1 secret key, 2 token overhead */
    int k = lvl_k(level);
    if (!k) return 0;
    if (which == 0) return 6 + 32 + apsi_mlkem_sizes(k, 0);
    if (which == 1) return 6 + 32 + apsi_mlkem_sizes(k, 1) + 32;
    return 5 + 32 + apsi_mlkem_sizes(k, 2) + 16 + 16;
}
/* rnd: 96 random bytes (d, z of ML-KEM, then the X25519 secret) */
int apsi_seal_keypair(int level, const uint8_t rnd[96], uint8_t *pub, uint8_t *sec) {
    int k = lvl_k(level);
    if (!k) return -1;
    size_t ek = apsi_mlkem_sizes(k, 0), dk = apsi_mlkem_sizes(k, 1);
    static const uint8_t nine[32] = {9};
    memcpy(pub, "APQK", 4); pub[4] = 1; pub[5] = (uint8_t)level;
    memcpy(sec, "APQS", 4); sec[4] = 1; sec[5] = (uint8_t)level;
    memcpy(sec + 6, rnd + 64, 32);
    if (apsi_x25519(pub + 6, sec + 6, nine)) return -1;
    apsi_mlkem_keygen_internal(k, rnd, rnd + 32, pub + 38, sec + 38);
    SHA3_256(sec + 38 + dk, pub, 38 + ek, NULL, 0);
    return 0;
}
static void seal_keys(int level, const uint8_t *ssx, const uint8_t *ssk, const uint8_t *eph, const uint8_t *ct,
                      size_t ctlen, const uint8_t *pubhash, uint8_t keys[48]) {
    PqSponge s; uint8_t lv = (uint8_t)level;
    sp_init(&s, 136);
    sp_absorb(&s, (const uint8_t *)"apsi seal v1", 12); sp_absorb(&s, &lv, 1);
    sp_absorb(&s, ssx, 32); sp_absorb(&s, ssk, 32); sp_absorb(&s, eph, 32); sp_absorb(&s, ct, ctlen);
    sp_absorb(&s, pubhash, 32);
    sp_finish(&s, 0x1F);
    sp_squeeze(&s, keys, 48);
}
/* rnd: 64 random bytes (the ephemeral X25519 secret, the ML-KEM message); out: apsi_seal_sizes(level, 2) + mlen */
int apsi_seal(const uint8_t *pub, size_t publen, const uint8_t rnd[64], const uint8_t *ad, size_t adlen,
              const uint8_t *m, size_t mlen, uint8_t *out) {
    if (publen < 6 || memcmp(pub, "APQK", 4) || pub[4] != 1) return -1;
    int level = pub[5], k = lvl_k(level);
    if (!k || publen != apsi_seal_sizes(level, 0)) return -1;
    size_t ctlen = apsi_mlkem_sizes(k, 2);
    static const uint8_t nine[32] = {9};
    uint8_t ssx[32], ssk[32], keys[48], pubhash[32], zero[16] = {0};
    memcpy(out, "APQ1", 4); out[4] = (uint8_t)level;
    if (apsi_x25519(out + 5, rnd, nine)) return -1;
    if (apsi_x25519(ssx, rnd, pub + 6)) return -2;      /* a low-order X25519 key: refused */
    if (apsi_mlkem_encaps_internal(k, pub + 38, rnd + 32, ssk, out + 37)) return -2;
    SHA3_256(pubhash, pub, publen, NULL, 0);
    seal_keys(level, ssx, ssk, out + 5, out + 37, ctlen, pubhash, keys);
    size_t hdr = 37 + ctlen;
    /* associated data of both layers: the header, then the caller's */
    size_t an = hdr + adlen;
    uint8_t *aad = (uint8_t *)malloc(an ? an : 1);
    if (!aad) return -3;
    memcpy(aad, out, hdr); if (adlen) memcpy(aad + hdr, ad, adlen);
    uint8_t *inner = (uint8_t *)malloc(mlen + 16);
    if (!inner) { free(aad); return -3; }
    apsi_ascon_encrypt(keys + 32, zero, aad, an, m, mlen, inner, inner + mlen);
    apsi_chacha_seal(keys, zero, aad, an, inner, mlen + 16, out + hdr, out + hdr + mlen + 16);
    memset(inner, 0, mlen + 16); free(inner); free(aad);
    memset(ssx, 0, 32); memset(ssk, 0, 32); memset(keys, 0, 48);
    return 0;
}
/* m: tokenlen - apsi_seal_sizes(level, 2) bytes; 0, -1 malformed, -4 does not open (wrong key or changed) */
int apsi_open(const uint8_t *sec, size_t seclen, const uint8_t *tok, size_t toklen, const uint8_t *ad, size_t adlen,
              uint8_t *m) {
    if (seclen < 6 || memcmp(sec, "APQS", 4) || sec[4] != 1) return -1;
    int level = sec[5], k = lvl_k(level);
    if (!k || seclen != apsi_seal_sizes(level, 1)) return -1;
    if (toklen < apsi_seal_sizes(level, 2) || memcmp(tok, "APQ1", 4) || tok[4] != level) return -1;
    size_t ctlen = apsi_mlkem_sizes(k, 2), dk = apsi_mlkem_sizes(k, 1), hdr = 37 + ctlen;
    size_t mlen = toklen - apsi_seal_sizes(level, 2);
    uint8_t ssx[32], ssk[32], keys[48], zero[16] = {0};
    if (apsi_x25519(ssx, sec + 6, tok + 5)) return -4;
    if (apsi_mlkem_decaps(k, sec + 38, tok + 37, ssk)) return -1;
    seal_keys(level, ssx, ssk, tok + 5, tok + 37, ctlen, sec + 38 + dk, keys);
    size_t an = hdr + adlen;
    uint8_t *aad = (uint8_t *)malloc(an ? an : 1), *inner = (uint8_t *)malloc(mlen + 16);
    if (!aad || !inner) { free(aad); free(inner); return -3; }
    memcpy(aad, tok, hdr); if (adlen) memcpy(aad + hdr, ad, adlen);
    int r = apsi_chacha_open(keys, zero, aad, an, tok + hdr, mlen + 16, tok + hdr + mlen + 16, inner);
    if (r == 0) r = apsi_ascon_decrypt(keys + 32, zero, aad, an, inner, mlen, inner + mlen, m);
    memset(inner, 0, mlen + 16); free(inner); free(aad);
    memset(ssx, 0, 32); memset(ssk, 0, 32); memset(keys, 0, 48);
    return r ? -4 : 0;
}
