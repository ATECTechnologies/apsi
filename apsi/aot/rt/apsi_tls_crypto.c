/* Apsi's own cryptography for TLS 1.3 (apsi_tls.c): SHA-256/384/512, HMAC, HKDF, AES-GCM, ChaCha20-Poly1305,
   X25519, P-256 and P-384 (ECDH, ECDSA), RSA (PKCS#1 v1.5 and PSS), big integers. Written from the standards
   (FIPS 180-4, FIPS 197, SP 800-38D, RFC 8439, RFC 7748, FIPS 186-4, RFC 8017, RFC 6979); no other library. */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

/* ================================================================================================ hashes */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } tl_Sha256;
typedef struct { uint64_t h[8]; uint64_t len; uint8_t buf[128]; size_t n; int out; } tl_Sha512;   /* out: 48 = 384 */

static const uint32_t tl_K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};
#define tl_ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define tl_ROR64(x, n) (((x) >> (n)) | ((x) << (64 - (n))))
static void tl_sha256_block(tl_Sha256 *s, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = tl_ROR32(w[i - 15], 7) ^ tl_ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = tl_ROR32(w[i - 2], 17) ^ tl_ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (tl_ROR32(e, 6) ^ tl_ROR32(e, 11) ^ tl_ROR32(e, 25)) + ((e & f) ^ (~e & g)) + tl_K256[i] + w[i];
        uint32_t t2 = (tl_ROR32(a, 2) ^ tl_ROR32(a, 13) ^ tl_ROR32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}
static void tl_sha256_init(tl_Sha256 *s) {
    static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(s->h, iv, 32); s->len = 0; s->n = 0;
}
static void tl_sha256_update(tl_Sha256 *s, const void *data, size_t n) {
    const uint8_t *p = data;
    s->len += n;
    while (n) {
        size_t k = 64 - s->n; if (k > n) k = n;
        memcpy(s->buf + s->n, p, k); s->n += k; p += k; n -= k;
        if (s->n == 64) { tl_sha256_block(s, s->buf); s->n = 0; }
    }
}
static void tl_sha256_final(tl_Sha256 *s, uint8_t out[32]) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80; tl_sha256_update(s, &pad, 1);
    uint8_t z = 0; while (s->n != 56) tl_sha256_update(s, &z, 1);
    uint8_t L[8]; for (int i = 0; i < 8; i++) L[i] = (uint8_t)(bits >> (56 - 8 * i));
    tl_sha256_update(s, L, 8);
    for (int i = 0; i < 8; i++) { out[4 * i] = s->h[i] >> 24; out[4 * i + 1] = s->h[i] >> 16; out[4 * i + 2] = s->h[i] >> 8; out[4 * i + 3] = s->h[i]; }
}

static const uint64_t tl_K512[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL,
    0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL, 0x12835b0145706fbeULL,
    0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL, 0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL, 0x983e5152ee66dfabULL,
    0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL,
    0x53380d139d95b3dfULL, 0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL, 0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL,
    0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL,
    0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL, 0xca273eceea26619cULL,
    0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL,
    0x113f9804bef90daeULL, 0x1b710b35131c471bULL, 0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
static void tl_sha512_block(tl_Sha512 *s, const uint8_t *p) {
    uint64_t w[80];
    for (int i = 0; i < 16; i++) { uint64_t v = 0; for (int j = 0; j < 8; j++) v = v << 8 | p[8 * i + j]; w[i] = v; }
    for (int i = 16; i < 80; i++) {
        uint64_t s0 = tl_ROR64(w[i - 15], 1) ^ tl_ROR64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        uint64_t s1 = tl_ROR64(w[i - 2], 19) ^ tl_ROR64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 80; i++) {
        uint64_t t1 = h + (tl_ROR64(e, 14) ^ tl_ROR64(e, 18) ^ tl_ROR64(e, 41)) + ((e & f) ^ (~e & g)) + tl_K512[i] + w[i];
        uint64_t t2 = (tl_ROR64(a, 28) ^ tl_ROR64(a, 34) ^ tl_ROR64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}
static void tl_sha512_init_out(tl_Sha512 *s, int out) {
    static const uint64_t iv512[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                                      0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    static const uint64_t iv384[8] = {0xcbbb9d5dc1059ed8ULL, 0x629a292a367cd507ULL, 0x9159015a3070dd17ULL, 0x152fecd8f70e5939ULL,
                                      0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL, 0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa4ULL};
    memcpy(s->h, out == 48 ? iv384 : iv512, 64); s->len = 0; s->n = 0; s->out = out;
}
static void tl_sha512_update(tl_Sha512 *s, const void *data, size_t n) {
    const uint8_t *p = data;
    s->len += n;
    while (n) {
        size_t k = 128 - s->n; if (k > n) k = n;
        memcpy(s->buf + s->n, p, k); s->n += k; p += k; n -= k;
        if (s->n == 128) { tl_sha512_block(s, s->buf); s->n = 0; }
    }
}
static void tl_sha512_final(tl_Sha512 *s, uint8_t *out) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80; tl_sha512_update(s, &pad, 1);
    uint8_t z = 0; while (s->n != 112) tl_sha512_update(s, &z, 1);
    uint8_t L[16] = {0}; for (int i = 0; i < 8; i++) L[8 + i] = (uint8_t)(bits >> (56 - 8 * i));
    tl_sha512_update(s, L, 16);
    for (int i = 0; i < s->out / 8; i++) for (int j = 0; j < 8; j++) out[8 * i + j] = (uint8_t)(s->h[i] >> (56 - 8 * j));
}

/* one interface over the three: hash id 0 = SHA-256, 1 = SHA-384, 2 = SHA-512 */
typedef struct { int id; union { tl_Sha256 a; tl_Sha512 b; } u; } tl_Hash;
static int tl_hash_len(int id) { return id == 0 ? 32 : id == 1 ? 48 : 64; }
static int tl_hash_block(int id) { return id == 0 ? 64 : 128; }
static void tl_hash_init(tl_Hash *h, int id) { h->id = id; if (id == 0) tl_sha256_init(&h->u.a); else tl_sha512_init_out(&h->u.b, id == 1 ? 48 : 64); }
static void tl_hash_update(tl_Hash *h, const void *p, size_t n) { if (h->id == 0) tl_sha256_update(&h->u.a, p, n); else tl_sha512_update(&h->u.b, p, n); }
static void tl_hash_final(tl_Hash *h, uint8_t *out) { if (h->id == 0) tl_sha256_final(&h->u.a, out); else tl_sha512_final(&h->u.b, out); }
static void tl_hash_copy_final(const tl_Hash *h, uint8_t *out) { tl_Hash t = *h; tl_hash_final(&t, out); }   /* the digest so far */
static void tl_hash_once(int id, const void *p, size_t n, uint8_t *out) { tl_Hash h; tl_hash_init(&h, id); tl_hash_update(&h, p, n); tl_hash_final(&h, out); }

static void tl_hmac(int id, const uint8_t *key, size_t kn, const uint8_t *msg, size_t mn, uint8_t *out) {
    uint8_t k[128] = {0}, pad[128], inner[64];
    int B = tl_hash_block(id), L = tl_hash_len(id);
    if (kn > (size_t)B) { tl_hash_once(id, key, kn, k); } else memcpy(k, key, kn);
    tl_Hash h;
    for (int i = 0; i < B; i++) pad[i] = k[i] ^ 0x36;
    tl_hash_init(&h, id); tl_hash_update(&h, pad, B); tl_hash_update(&h, msg, mn); tl_hash_final(&h, inner);
    for (int i = 0; i < B; i++) pad[i] = k[i] ^ 0x5c;
    tl_hash_init(&h, id); tl_hash_update(&h, pad, B); tl_hash_update(&h, inner, L); tl_hash_final(&h, out);
}
static void tl_hkdf_extract(int id, const uint8_t *salt, size_t sn, const uint8_t *ikm, size_t in, uint8_t *prk) {
    uint8_t z[64] = {0};
    if (!salt) { salt = z; sn = tl_hash_len(id); }
    tl_hmac(id, salt, sn, ikm, in, prk);
}
static void tl_hkdf_expand(int id, const uint8_t *prk, const uint8_t *info, size_t infon, uint8_t *out, size_t n) {
    uint8_t t[64], buf[64 + 300]; size_t tn = 0; int L = tl_hash_len(id);
    for (uint8_t c = 1; n; c++) {
        memcpy(buf, t, tn); memcpy(buf + tn, info, infon); buf[tn + infon] = c;
        tl_hmac(id, prk, L, buf, tn + infon + 1, t); tn = L;
        size_t k = n < (size_t)L ? n : (size_t)L;
        memcpy(out, t, k); out += k; n -= k;
    }
}

/* ================================================================================================ AES */
static uint8_t tl_SBOX[256], tl_INV_SBOX[256];
static uint32_t tl_TE0[256];
static int tl_aes_ready;
static uint8_t tl_xt(uint8_t x) { return (uint8_t)((x << 1) ^ ((x >> 7) * 0x1b)); }
static void tl_aes_tables(void) {
    if (tl_aes_ready) return;
    uint8_t p = 1, q = 1;                                  /* the S-box from the multiplicative inverse (FIPS 197) */
    do {
        p = p ^ (uint8_t)(p << 1) ^ (p & 0x80 ? 0x1b : 0);
        q ^= q << 1; q ^= q << 2; q ^= q << 4; if (q & 0x80) q ^= 0x09;
        uint8_t x = q ^ (uint8_t)((q << 1) | (q >> 7)) ^ (uint8_t)((q << 2) | (q >> 6)) ^ (uint8_t)((q << 3) | (q >> 5)) ^ (uint8_t)((q << 4) | (q >> 4));
        tl_SBOX[p] = x ^ 0x63;
    } while (p != 1);
    tl_SBOX[0] = 0x63;
    for (int i = 0; i < 256; i++) tl_INV_SBOX[tl_SBOX[i]] = (uint8_t)i;
    for (int i = 0; i < 256; i++) {
        uint8_t s = tl_SBOX[i], s2 = tl_xt(s), s3 = s2 ^ s;
        tl_TE0[i] = (uint32_t)s2 << 24 | (uint32_t)s << 16 | (uint32_t)s << 8 | s3;
    }
    tl_aes_ready = 1;
}
typedef struct { uint32_t rk[60]; int nr; } tl_Aes;
static void tl_aes_setkey(tl_Aes *a, const uint8_t *key, int bits) {
    tl_aes_tables();
    int nk = bits / 32; a->nr = nk + 6;
    for (int i = 0; i < nk; i++) a->rk[i] = (uint32_t)key[4 * i] << 24 | (uint32_t)key[4 * i + 1] << 16 | (uint32_t)key[4 * i + 2] << 8 | key[4 * i + 3];
    uint8_t rc = 1;
    for (int i = nk; i < 4 * (a->nr + 1); i++) {
        uint32_t t = a->rk[i - 1];
        if (i % nk == 0) {
            t = (uint32_t)tl_SBOX[(t >> 16) & 255] << 24 | (uint32_t)tl_SBOX[(t >> 8) & 255] << 16 | (uint32_t)tl_SBOX[t & 255] << 8 | tl_SBOX[t >> 24];
            t ^= (uint32_t)rc << 24; rc = tl_xt(rc);
        } else if (nk > 6 && i % nk == 4) {
            t = (uint32_t)tl_SBOX[t >> 24] << 24 | (uint32_t)tl_SBOX[(t >> 16) & 255] << 16 | (uint32_t)tl_SBOX[(t >> 8) & 255] << 8 | tl_SBOX[t & 255];
        }
        a->rk[i] = a->rk[i - nk] ^ t;
    }
}
#define tl_ROT8(x) (((x) >> 8) | ((x) << 24))
static void tl_aes_encrypt(const tl_Aes *a, const uint8_t in[16], uint8_t out[16]) {
    uint32_t s[4], t[4];
    for (int i = 0; i < 4; i++) s[i] = ((uint32_t)in[4 * i] << 24 | (uint32_t)in[4 * i + 1] << 16 | (uint32_t)in[4 * i + 2] << 8 | in[4 * i + 3]) ^ a->rk[i];
    for (int r = 1; r < a->nr; r++) {
        for (int i = 0; i < 4; i++)
            t[i] = tl_TE0[s[i] >> 24] ^ tl_ROT8(tl_TE0[(s[(i + 1) & 3] >> 16) & 255]) ^ tl_ROT8(tl_ROT8(tl_TE0[(s[(i + 2) & 3] >> 8) & 255])) ^
                   tl_ROT8(tl_ROT8(tl_ROT8(tl_TE0[s[(i + 3) & 3] & 255]))) ^ a->rk[4 * r + i];
        memcpy(s, t, 16);
    }
    for (int i = 0; i < 4; i++) {
        uint32_t v = (uint32_t)tl_SBOX[s[i] >> 24] << 24 | (uint32_t)tl_SBOX[(s[(i + 1) & 3] >> 16) & 255] << 16 |
                     (uint32_t)tl_SBOX[(s[(i + 2) & 3] >> 8) & 255] << 8 | tl_SBOX[s[(i + 3) & 3] & 255];
        v ^= a->rk[4 * a->nr + i];
        out[4 * i] = v >> 24; out[4 * i + 1] = v >> 16; out[4 * i + 2] = v >> 8; out[4 * i + 3] = (uint8_t)v;
    }
}

/* GCM: GHASH with Shoup's 4-bit table */
typedef struct { tl_Aes aes; uint64_t hl[16], hh[16]; } tl_Gcm;
static const uint64_t tl_GCM_R4[16] = {0x0000, 0x1C20, 0x3840, 0x2460, 0x7080, 0x6CA0, 0x48C0, 0x54E0, 0xE100, 0xFD20, 0xD940, 0xC560, 0x9180, 0x8DA0, 0xA9C0, 0xB5E0};
static void tl_gcm_setkey(tl_Gcm *g, const uint8_t *key, int bits) {
    uint8_t h[16] = {0};
    tl_aes_setkey(&g->aes, key, bits);
    tl_aes_encrypt(&g->aes, h, h);
    uint64_t vh = 0, vl = 0;
    for (int i = 0; i < 8; i++) { vh = vh << 8 | h[i]; vl = vl << 8 | h[8 + i]; }
    g->hl[8] = vl; g->hh[8] = vh; g->hl[0] = 0; g->hh[0] = 0;
    for (int i = 4; i > 0; i >>= 1) {
        uint32_t t = (uint32_t)(vl & 1) * 0xe1000000U;
        vl = (vh << 63) | (vl >> 1); vh = (vh >> 1) ^ ((uint64_t)t << 32);
        g->hl[i] = vl; g->hh[i] = vh;
    }
    for (int i = 2; i <= 8; i *= 2) {
        uint64_t l = g->hl[i], hh = g->hh[i];
        for (int j = 1; j < i; j++) { g->hh[i + j] = hh ^ g->hh[j]; g->hl[i + j] = l ^ g->hl[j]; }
    }
}
static void tl_gcm_mult(const tl_Gcm *g, const uint8_t x[16], uint8_t out[16]) {
    uint8_t lo = x[15] & 0xf;
    uint64_t zh = g->hh[lo], zl = g->hl[lo];
    for (int i = 15; i >= 0; i--) {
        lo = x[i] & 0xf; uint8_t hi = x[i] >> 4;
        if (i != 15) {
            uint8_t rem = (uint8_t)(zl & 0xf);
            zl = (zh << 60) | (zl >> 4); zh = zh >> 4; zh ^= tl_GCM_R4[rem] << 48;
            zh ^= g->hh[lo]; zl ^= g->hl[lo];
        }
        uint8_t rem = (uint8_t)(zl & 0xf);
        zl = (zh << 60) | (zl >> 4); zh = zh >> 4; zh ^= tl_GCM_R4[rem] << 48;
        zh ^= g->hh[hi]; zl ^= g->hl[hi];
    }
    for (int i = 0; i < 8; i++) { out[i] = (uint8_t)(zh >> (56 - 8 * i)); out[8 + i] = (uint8_t)(zl >> (56 - 8 * i)); }
}
static void tl_gcm_ghash(const tl_Gcm *g, uint8_t y[16], const uint8_t *p, size_t n) {
    while (n) {
        size_t k = n < 16 ? n : 16;
        for (size_t i = 0; i < k; i++) y[i] ^= p[i];
        tl_gcm_mult(g, y, y); p += k; n -= k;
    }
}
/* seal (enc=1) or open (enc=0): 12-byte nonce; returns 0 when the tag does not match */
static int tl_gcm_crypt(const tl_Gcm *g, const uint8_t nonce[12], const uint8_t *aad, size_t an, const uint8_t *in, size_t n,
                     uint8_t *out, uint8_t tag[16], int enc) {
    uint8_t j0[16], ctr[16], ks[16], y[16] = {0}, len[16], t[16];
    memcpy(j0, nonce, 12); j0[12] = 0; j0[13] = 0; j0[14] = 0; j0[15] = 1;
    tl_gcm_ghash(g, y, aad, an);
    if (!enc) tl_gcm_ghash(g, y, in, n);
    memcpy(ctr, j0, 16);
    for (size_t off = 0; off < n; off += 16) {
        for (int i = 15; i >= 12; i--) if (++ctr[i]) break;
        tl_aes_encrypt(&g->aes, ctr, ks);
        size_t k = n - off < 16 ? n - off : 16;
        for (size_t i = 0; i < k; i++) out[off + i] = in[off + i] ^ ks[i];
    }
    if (enc) tl_gcm_ghash(g, y, out, n);
    uint64_t ab = (uint64_t)an * 8, cb = (uint64_t)n * 8;
    for (int i = 0; i < 8; i++) { len[i] = (uint8_t)(ab >> (56 - 8 * i)); len[8 + i] = (uint8_t)(cb >> (56 - 8 * i)); }
    tl_gcm_ghash(g, y, len, 16);
    tl_aes_encrypt(&g->aes, j0, t);
    for (int i = 0; i < 16; i++) t[i] ^= y[i];
    if (enc) { memcpy(tag, t, 16); return 1; }
    uint8_t d = 0; for (int i = 0; i < 16; i++) d |= t[i] ^ tag[i];
    return d == 0;
}

/* ================================================================================================ ChaCha20-Poly1305 */
#define tl_ROL32(x, n) (((x) << (n)) | ((x) >> (32 - (n))))
#define tl_QR(a, b, c, d) a += b; d ^= a; d = tl_ROL32(d, 16); c += d; b ^= c; b = tl_ROL32(b, 12); a += b; d ^= a; d = tl_ROL32(d, 8); c += d; b ^= c; b = tl_ROL32(b, 7);
static uint32_t tl_le32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static void tl_put_le32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void tl_chacha_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t s[16], x[16];
    s[0] = 0x61707865; s[1] = 0x3320646e; s[2] = 0x79622d32; s[3] = 0x6b206574;
    for (int i = 0; i < 8; i++) s[4 + i] = tl_le32(key + 4 * i);
    s[12] = counter; s[13] = tl_le32(nonce); s[14] = tl_le32(nonce + 4); s[15] = tl_le32(nonce + 8);
    memcpy(x, s, 64);
    for (int i = 0; i < 10; i++) {
        tl_QR(x[0], x[4], x[8], x[12]) tl_QR(x[1], x[5], x[9], x[13]) tl_QR(x[2], x[6], x[10], x[14]) tl_QR(x[3], x[7], x[11], x[15])
        tl_QR(x[0], x[5], x[10], x[15]) tl_QR(x[1], x[6], x[11], x[12]) tl_QR(x[2], x[7], x[8], x[13]) tl_QR(x[3], x[4], x[9], x[14])
    }
    for (int i = 0; i < 16; i++) tl_put_le32(out + 4 * i, x[i] + s[i]);
}
static void tl_chacha20_xor(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], const uint8_t *in, uint8_t *out, size_t n) {
    uint8_t ks[64];
    for (size_t off = 0; off < n; off += 64, counter++) {
        tl_chacha_block(key, counter, nonce, ks);
        size_t k = n - off < 64 ? n - off : 64;
        for (size_t i = 0; i < k; i++) out[off + i] = in[off + i] ^ ks[i];
    }
}
/* Poly1305 (26-bit limbs, as poly1305-donna) */
typedef struct { uint32_t r[5], h[5], pad[4]; } tl_Poly;
static void tl_poly_init(tl_Poly *p, const uint8_t key[32]) {
    p->r[0] = tl_le32(key) & 0x3ffffff; p->r[1] = (tl_le32(key + 3) >> 2) & 0x3ffff03; p->r[2] = (tl_le32(key + 6) >> 4) & 0x3ffc0ff;
    p->r[3] = (tl_le32(key + 9) >> 6) & 0x3f03fff; p->r[4] = (tl_le32(key + 12) >> 8) & 0x00fffff;
    memset(p->h, 0, sizeof p->h);
    for (int i = 0; i < 4; i++) p->pad[i] = tl_le32(key + 16 + 4 * i);
}
static void tl_poly_block(tl_Poly *p, const uint8_t *m, uint32_t hibit) {
    uint32_t r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    h0 += tl_le32(m) & 0x3ffffff; h1 += (tl_le32(m + 3) >> 2) & 0x3ffffff; h2 += (tl_le32(m + 6) >> 4) & 0x3ffffff;
    h3 += (tl_le32(m + 9) >> 6) & 0x3ffffff; h4 += (tl_le32(m + 12) >> 8) | hibit;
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
static void tl_poly_update(tl_Poly *p, const uint8_t *m, size_t n) {          /* (whole 16-byte blocks, zero padded) */
    while (n) {
        uint8_t b[16] = {0};
        size_t k = n < 16 ? n : 16;
        memcpy(b, m, k);
        tl_poly_block(p, b, 1 << 24);
        m += k; n -= k;
    }
}
static void tl_poly_final(tl_Poly *p, uint8_t tag[16]) {
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4], c;
    c = h1 >> 26; h1 &= 0x3ffffff; h2 += c; c = h2 >> 26; h2 &= 0x3ffffff; h3 += c; c = h3 >> 26; h3 &= 0x3ffffff;
    h4 += c; c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffff;
    uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff;
    uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    uint32_t g4 = h4 + c - (1U << 26);
    uint32_t mask = (g4 >> 31) - 1;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask; mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1; h2 = (h2 & mask) | g2; h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;
    h0 = (h0 | (h1 << 26)); h1 = ((h1 >> 6) | (h2 << 20)); h2 = ((h2 >> 12) | (h3 << 14)); h3 = ((h3 >> 18) | (h4 << 8));
    uint64_t f = (uint64_t)h0 + p->pad[0]; h0 = (uint32_t)f;
    f = (uint64_t)h1 + p->pad[1] + (f >> 32); h1 = (uint32_t)f;
    f = (uint64_t)h2 + p->pad[2] + (f >> 32); h2 = (uint32_t)f;
    f = (uint64_t)h3 + p->pad[3] + (f >> 32); h3 = (uint32_t)f;
    tl_put_le32(tag, h0); tl_put_le32(tag + 4, h1); tl_put_le32(tag + 8, h2); tl_put_le32(tag + 12, h3);
}
static int tl_chachapoly_crypt(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad, size_t an,
                            const uint8_t *in, size_t n, uint8_t *out, uint8_t tag[16], int enc) {
    uint8_t blk[64], t[16], lens[16];
    tl_chacha_block(key, 0, nonce, blk);
    tl_Poly p; tl_poly_init(&p, blk);
    tl_poly_update(&p, aad, an);
    if (!enc) tl_poly_update(&p, in, n);
    else { tl_chacha20_xor(key, 1, nonce, in, out, n); tl_poly_update(&p, out, n); }
    for (int i = 0; i < 8; i++) { lens[i] = (uint8_t)((uint64_t)an >> (8 * i)); lens[8 + i] = (uint8_t)((uint64_t)n >> (8 * i)); }
    tl_poly_block(&p, lens, 1 << 24);
    tl_poly_final(&p, t);
    if (enc) { memcpy(tag, t, 16); return 1; }
    uint8_t d = 0; for (int i = 0; i < 16; i++) d |= t[i] ^ tag[i];
    if (d) return 0;
    tl_chacha20_xor(key, 1, nonce, in, out, n);
    return 1;
}

/* ================================================================================================ X25519 (RFC 7748) */
typedef int64_t tl_gf[16];
static void tl_gf_car(tl_gf o) {
    for (int i = 0; i < 16; i++) {
        o[i] += (int64_t)1 << 16;
        int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c << 16;
    }
}
static void tl_gf_sel(tl_gf p, tl_gf q, int b) {
    int64_t c = ~(int64_t)(b - 1);
    for (int i = 0; i < 16; i++) { int64_t t = c & (p[i] ^ q[i]); p[i] ^= t; q[i] ^= t; }
}
static void tl_gf_pack(uint8_t o[32], const tl_gf n) {
    tl_gf m, t; memcpy(t, n, sizeof(tl_gf));
    tl_gf_car(t); tl_gf_car(t); tl_gf_car(t);
    for (int j = 0; j < 2; j++) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; i++) { m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1); m[i - 1] &= 0xffff; }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        int b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        tl_gf_sel(t, m, 1 - b);
    }
    for (int i = 0; i < 16; i++) { o[2 * i] = (uint8_t)t[i]; o[2 * i + 1] = (uint8_t)(t[i] >> 8); }
}
static void tl_gf_unpack(tl_gf o, const uint8_t n[32]) {
    for (int i = 0; i < 16; i++) o[i] = n[2 * i] + ((int64_t)n[2 * i + 1] << 8);
    o[15] &= 0x7fff;
}
static void tl_gf_add(tl_gf o, const tl_gf a, const tl_gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] + b[i]; }
static void tl_gf_sub(tl_gf o, const tl_gf a, const tl_gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] - b[i]; }
static void tl_gf_mul(tl_gf o, const tl_gf a, const tl_gf b) {
    int64_t t[31] = {0};
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; i++) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; i++) o[i] = t[i];
    tl_gf_car(o); tl_gf_car(o);
}
static void tl_gf_inv(tl_gf o, const tl_gf i) {
    tl_gf c; memcpy(c, i, sizeof(tl_gf));
    for (int a = 253; a >= 0; a--) { tl_gf_mul(c, c, c); if (a != 2 && a != 4) tl_gf_mul(c, c, i); }
    memcpy(o, c, sizeof(tl_gf));
}
static void tl_x25519(uint8_t q[32], const uint8_t n[32], const uint8_t p[32]) {
    uint8_t z[32]; tl_gf x, a, b, c, d, e, f; static const tl_gf k121665 = {0xDB41, 1};
    memcpy(z, n, 32); z[31] = (z[31] & 127) | 64; z[0] &= 248;
    tl_gf_unpack(x, p);
    for (int i = 0; i < 16; i++) { b[i] = x[i]; d[i] = a[i] = c[i] = 0; }
    a[0] = d[0] = 1;
    for (int i = 254; i >= 0; --i) {
        int r = (z[i >> 3] >> (i & 7)) & 1;
        tl_gf_sel(a, b, r); tl_gf_sel(c, d, r);
        tl_gf_add(e, a, c); tl_gf_sub(a, a, c); tl_gf_add(c, b, d); tl_gf_sub(b, b, d);
        tl_gf_mul(d, e, e); tl_gf_mul(f, a, a); tl_gf_mul(a, c, a); tl_gf_mul(c, b, e);
        tl_gf_add(e, a, c); tl_gf_sub(a, a, c); tl_gf_mul(b, a, a); tl_gf_sub(c, d, f);
        tl_gf_mul(a, c, k121665); tl_gf_add(a, a, d); tl_gf_mul(c, c, a); tl_gf_mul(a, d, f);
        tl_gf_mul(d, b, x); tl_gf_mul(b, e, e);
        tl_gf_sel(a, b, r); tl_gf_sel(c, d, r);
    }
    tl_gf_inv(c, c); tl_gf_mul(a, a, c); tl_gf_pack(q, a);
}
static void tl_x25519_base(uint8_t q[32], const uint8_t n[32]) { static const uint8_t nine[32] = {9}; tl_x25519(q, n, nine); }

/* ================================================================================================ big integers */
/* little-endian 32-bit limbs; sizes up to 4096 + a little (RSA), fixed per call */
#define tl_BN_MAX 130
typedef struct { uint32_t d[tl_BN_MAX]; int n; } tl_Bn;         /* n: limbs in use (the value's width for the modulus) */
static void tl_bn_from_bytes(tl_Bn *a, const uint8_t *p, size_t len, int limbs) {
    memset(a, 0, sizeof *a); a->n = limbs;
    for (size_t i = 0; i < len; i++) { size_t bit = (len - 1 - i) * 8; if (bit / 32 < tl_BN_MAX) a->d[bit / 32] |= (uint32_t)p[i] << (bit % 32); }
}
static void tl_bn_to_bytes(const tl_Bn *a, uint8_t *p, size_t len) {
    for (size_t i = 0; i < len; i++) { size_t bit = (len - 1 - i) * 8; p[i] = bit / 32 < tl_BN_MAX ? (uint8_t)(a->d[bit / 32] >> (bit % 32)) : 0; }
}
static int tl_bn_cmp(const uint32_t *a, const uint32_t *b, int n) {
    for (int i = n - 1; i >= 0; i--) if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}
static uint32_t tl_bn_sub_n(uint32_t *r, const uint32_t *a, const uint32_t *b, int n) {
    int64_t c = 0;
    for (int i = 0; i < n; i++) { c += (int64_t)a[i] - b[i]; r[i] = (uint32_t)c; c >>= 32; }
    return (uint32_t)(c & 1);
}
static uint32_t tl_bn_add_n(uint32_t *r, const uint32_t *a, const uint32_t *b, int n) {
    uint64_t c = 0;
    for (int i = 0; i < n; i++) { c += (uint64_t)a[i] + b[i]; r[i] = (uint32_t)c; c >>= 32; }
    return (uint32_t)c;
}
static int tl_bn_is_zero(const uint32_t *a, int n) { uint32_t o = 0; for (int i = 0; i < n; i++) o |= a[i]; return o == 0; }
static int tl_bn_bits(const uint32_t *a, int n) {
    for (int i = n - 1; i >= 0; i--) if (a[i]) { int b = 32; while (!(a[i] >> (b - 1))) b--; return i * 32 + b; }
    return 0;
}

/* Montgomery arithmetic modulo an odd m of n limbs */
typedef struct { uint32_t m[tl_BN_MAX], rr[tl_BN_MAX], one[tl_BN_MAX]; uint32_t minv; int n; } tl_Mont;
static void tl_mont_mul(const tl_Mont *M, uint32_t *r, const uint32_t *a, const uint32_t *b) {
    int n = M->n;
    uint32_t t[2 * tl_BN_MAX + 2];
    memset(t, 0, sizeof(uint32_t) * (n + 2));
    for (int i = 0; i < n; i++) {
        uint64_t c = 0;
        for (int j = 0; j < n; j++) { c += (uint64_t)a[j] * b[i] + t[j]; t[j] = (uint32_t)c; c >>= 32; }
        c += t[n]; t[n] = (uint32_t)c; t[n + 1] = (uint32_t)(c >> 32);
        uint32_t q = t[0] * M->minv;
        c = ((uint64_t)q * M->m[0] + t[0]) >> 32;
        for (int j = 1; j < n; j++) { c += (uint64_t)q * M->m[j] + t[j]; t[j - 1] = (uint32_t)c; c >>= 32; }
        c += t[n]; t[n - 1] = (uint32_t)c; c >>= 32;
        t[n] = t[n + 1] + (uint32_t)c;
    }
    if (t[n] || tl_bn_cmp(t, M->m, n) >= 0) tl_bn_sub_n(t, t, M->m, n);
    memcpy(r, t, sizeof(uint32_t) * n);
}
/* x mod m for x of xn limbs (schoolbook, bit by bit: only when a Montgomery form is set up) */
static void tl_bn_mod(uint32_t *r, const uint32_t *x, int xn, const uint32_t *m, int n) {
    uint32_t a[tl_BN_MAX + 1];
    memset(a, 0, sizeof a);
    for (int i = xn * 32 - 1; i >= 0; i--) {
        uint32_t top = a[n - 1] >> 31;                     /* a = 2a + bit */
        for (int k = n - 1; k > 0; k--) a[k] = (a[k] << 1) | (a[k - 1] >> 31);
        a[0] = (a[0] << 1) | ((x[i / 32] >> (i % 32)) & 1);
        if (top || tl_bn_cmp(a, m, n) >= 0) tl_bn_sub_n(a, a, m, n);
    }
    memcpy(r, a, sizeof(uint32_t) * n);
}
static void tl_mont_init(tl_Mont *M, const uint32_t *m, int n) {
    memset(M, 0, sizeof *M);
    M->n = n; memcpy(M->m, m, sizeof(uint32_t) * n);
    uint32_t x = 1;                                         /* -m^-1 mod 2^32 by Newton */
    for (int i = 0; i < 5; i++) x *= 2 - m[0] * x;
    M->minv = (uint32_t)(0 - x);
    uint32_t big[2 * tl_BN_MAX + 1]; memset(big, 0, sizeof big);
    big[2 * n] = 1;                                         /* R^2 mod m */
    tl_bn_mod(M->rr, big, 2 * n + 1, m, n);
    uint32_t one[tl_BN_MAX] = {1};
    tl_mont_mul(M, M->one, one, M->rr);                        /* R mod m */
}
static void tl_mont_to(const tl_Mont *M, uint32_t *r, const uint32_t *a) { tl_mont_mul(M, r, a, M->rr); }
static void tl_mont_from(const tl_Mont *M, uint32_t *r, const uint32_t *a) { uint32_t one[tl_BN_MAX] = {1}; tl_mont_mul(M, r, a, one); }
/* r = a^e mod m (a < m, in normal form); a window of 4 bits */
static void tl_mont_pow(const tl_Mont *M, uint32_t *r, const uint32_t *a, const uint32_t *e, int en) {
    int n = M->n;
    uint32_t (*tab)[tl_BN_MAX] = malloc(sizeof(uint32_t) * tl_BN_MAX * 16);
    uint32_t acc[tl_BN_MAX];
    memcpy(tab[0], M->one, sizeof(uint32_t) * n);
    tl_mont_to(M, tab[1], a);
    for (int i = 2; i < 16; i++) tl_mont_mul(M, tab[i], tab[i - 1], tab[1]);
    memcpy(acc, M->one, sizeof(uint32_t) * n);
    int bits = tl_bn_bits(e, en);
    int top = (bits + 3) / 4 * 4;
    for (int i = top - 4; i >= 0; i -= 4) {
        for (int k = 0; k < 4; k++) tl_mont_mul(M, acc, acc, acc);
        int w = (e[i / 32] >> (i % 32)) & 15;
        tl_mont_mul(M, acc, acc, tab[w]);
    }
    tl_mont_from(M, r, acc);
    free(tab);
}

/* ================================================================================================ RSA */
typedef struct { tl_Bn n, e; int bytes; tl_Bn d, p, q, dp, dq, qinv; int priv; } tl_RsaKey;
static void tl_mgf1(int hid, const uint8_t *seed, size_t sn, uint8_t *mask, size_t n) {
    uint8_t buf[64 + 4], h[64]; int L = tl_hash_len(hid);
    memcpy(buf, seed, sn);
    for (uint32_t c = 0; n; c++) {
        buf[sn] = c >> 24; buf[sn + 1] = c >> 16; buf[sn + 2] = c >> 8; buf[sn + 3] = (uint8_t)c;
        tl_hash_once(hid, buf, sn + 4, h);
        size_t k = n < (size_t)L ? n : (size_t)L;
        memcpy(mask, h, k); mask += k; n -= k;
    }
}
/* the public operation: out = sig^e mod n (bytes long); 0 if sig >= n */
static int tl_rsa_public(const tl_RsaKey *k, const uint8_t *sig, size_t sn, uint8_t *out) {
    if (sn != (size_t)k->bytes) return 0;
    int limbs = (k->bytes + 3) / 4;
    tl_Bn s; tl_bn_from_bytes(&s, sig, sn, limbs);
    if (tl_bn_cmp(s.d, k->n.d, limbs) >= 0) return 0;
    tl_Mont *M = malloc(sizeof(tl_Mont)); tl_mont_init(M, k->n.d, limbs);
    tl_Bn r; memset(&r, 0, sizeof r);
    tl_mont_pow(M, r.d, s.d, k->e.d, k->e.n);
    free(M);
    tl_bn_to_bytes(&r, out, sn);
    return 1;
}
static const uint8_t tl_DI_SHA256[] = {0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05, 0x00, 0x04, 0x20};
static const uint8_t tl_DI_SHA384[] = {0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02, 0x05, 0x00, 0x04, 0x30};
static const uint8_t tl_DI_SHA512[] = {0x30, 0x51, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03, 0x05, 0x00, 0x04, 0x40};
static int tl_rsa_pkcs1_verify(const tl_RsaKey *k, int hid, const uint8_t *digest, const uint8_t *sig, size_t sn) {
    uint8_t em[520];
    if (sn > sizeof em || !tl_rsa_public(k, sig, sn, em)) return 0;
    const uint8_t *di = hid == 0 ? tl_DI_SHA256 : hid == 1 ? tl_DI_SHA384 : tl_DI_SHA512;
    size_t dl = hid == 0 ? sizeof tl_DI_SHA256 : hid == 1 ? sizeof tl_DI_SHA384 : sizeof tl_DI_SHA512, hl = tl_hash_len(hid);
    size_t t = dl + hl;
    if (sn < t + 11) return 0;
    if (em[0] != 0 || em[1] != 1) return 0;
    for (size_t i = 2; i < sn - t - 1; i++) if (em[i] != 0xff) return 0;
    if (em[sn - t - 1] != 0) return 0;
    return !memcmp(em + sn - t, di, dl) && !memcmp(em + sn - hl, digest, hl);
}
static int tl_rsa_pss_verify(const tl_RsaKey *k, int hid, const uint8_t *digest, const uint8_t *sig, size_t sn) {
    uint8_t em[520], db[520], h2[64], m[8 + 64 + 64];
    if (sn > sizeof em || !tl_rsa_public(k, sig, sn, em)) return 0;
    int bits = tl_bn_bits(k->n.d, (k->bytes + 3) / 4);
    size_t embits = bits - 1, emlen = (embits + 7) / 8, hl = tl_hash_len(hid), sl = hl;
    const uint8_t *e = em + (sn - emlen);
    if (sn - emlen > 1 || (sn > emlen && em[0])) return 0;
    if (emlen < hl + sl + 2 || e[emlen - 1] != 0xbc) return 0;
    size_t dbl = emlen - hl - 1;
    const uint8_t *h = e + dbl;
    if (e[0] & (uint8_t)(0xff << (8 - (8 * emlen - embits)))) return 0;
    tl_mgf1(hid, h, hl, db, dbl);
    for (size_t i = 0; i < dbl; i++) db[i] ^= e[i];
    db[0] &= (uint8_t)(0xff >> (8 * emlen - embits));
    for (size_t i = 0; i < dbl - sl - 1; i++) if (db[i]) return 0;
    if (db[dbl - sl - 1] != 1) return 0;
    memset(m, 0, 8); memcpy(m + 8, digest, hl); memcpy(m + 8 + hl, db + dbl - sl, sl);
    tl_hash_once(hid, m, 8 + hl + sl, h2);
    return !memcmp(h2, h, hl);
}
/* the private operation with the CRT: out = x^d mod n */
static int tl_rsa_private(const tl_RsaKey *k, const uint8_t *x, uint8_t *out) {
    int limbs = (k->bytes + 3) / 4, pl = k->p.n, ql = k->q.n;
    tl_Bn X; tl_bn_from_bytes(&X, x, k->bytes, limbs);
    tl_Mont *Mp = malloc(sizeof(tl_Mont)), *Mq = malloc(sizeof(tl_Mont));
    tl_mont_init(Mp, k->p.d, pl); tl_mont_init(Mq, k->q.d, ql);
    uint32_t xp[tl_BN_MAX], xq[tl_BN_MAX], m1[tl_BN_MAX], m2[tl_BN_MAX], h[tl_BN_MAX];
    tl_bn_mod(xp, X.d, limbs, k->p.d, pl); tl_bn_mod(xq, X.d, limbs, k->q.d, ql);
    tl_mont_pow(Mp, m1, xp, k->dp.d, k->dp.n);
    tl_mont_pow(Mq, m2, xq, k->dq.d, k->dq.n);
    /* h = qinv (m1 - m2) mod p */
    uint32_t m2p[tl_BN_MAX]; memset(m2p, 0, sizeof m2p);
    uint32_t m2x[tl_BN_MAX]; memset(m2x, 0, sizeof m2x); memcpy(m2x, m2, sizeof(uint32_t) * ql);
    tl_bn_mod(m2p, m2x, ql > pl ? ql : pl, k->p.d, pl);
    if (tl_bn_sub_n(h, m1, m2p, pl)) tl_bn_add_n(h, h, k->p.d, pl);
    uint32_t a[tl_BN_MAX], b[tl_BN_MAX];
    tl_mont_to(Mp, a, h); tl_mont_to(Mp, b, k->qinv.d); tl_mont_mul(Mp, a, a, b); tl_mont_from(Mp, h, a);
    /* out = m2 + h q */
    tl_Bn r; memset(&r, 0, sizeof r);
    for (int i = 0; i < pl; i++) {
        uint64_t c = 0;
        for (int j = 0; j < ql; j++) { c += (uint64_t)h[i] * k->q.d[j] + r.d[i + j]; r.d[i + j] = (uint32_t)c; c >>= 32; }
        for (int j = i + ql; c && j < tl_BN_MAX; j++) { c += r.d[j]; r.d[j] = (uint32_t)c; c >>= 32; }
    }
    uint64_t c = 0;
    for (int i = 0; i < tl_BN_MAX; i++) { c += (uint64_t)r.d[i] + (i < ql ? m2[i] : 0); r.d[i] = (uint32_t)c; c >>= 32; }
    free(Mp); free(Mq);
    tl_bn_to_bytes(&r, out, k->bytes);
    return 1;
}

/* ================================================================================================ elliptic curves */
/* short Weierstrass y^2 = x^3 - 3x + b over P-256 or P-384, Jacobian coordinates, Montgomery field */
typedef struct { int n, bytes; tl_Mont F, N; uint32_t b[tl_BN_MAX], gx[tl_BN_MAX], gy[tl_BN_MAX], order[tl_BN_MAX]; } tl_Curve;
typedef struct { uint32_t x[12], y[12], z[12]; } tl_Pt;      /* (Montgomery form; z = 0: infinity) */
static tl_Curve tl_CURVES[2];
static int tl_curves_ready;
static void tl_hex_limbs(uint32_t *d, const char *hex, int n) {
    memset(d, 0, sizeof(uint32_t) * n);
    int len = (int)strlen(hex);
    for (int i = 0; i < len; i++) {
        int c = hex[len - 1 - i];
        int v = c <= '9' ? c - '0' : (c | 32) - 'a' + 10;
        d[i / 8] |= (uint32_t)v << (4 * (i % 8));
    }
}
static void tl_curves_init(void) {
    if (tl_curves_ready) return;
    static const char *P[2] = {"ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff"};
    static const char *B[2] = {"5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
        "b3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef"};
    static const char *GX[2] = {"6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296",
        "aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7"};
    static const char *GY[2] = {"4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5",
        "3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f"};
    static const char *N[2] = {"ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
        "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973"};
    for (int c = 0; c < 2; c++) {
        tl_Curve *C = &tl_CURVES[c];
        C->n = c ? 12 : 8; C->bytes = c ? 48 : 32;
        uint32_t t[tl_BN_MAX];
        tl_hex_limbs(t, P[c], C->n); tl_mont_init(&C->F, t, C->n);
        tl_hex_limbs(C->order, N[c], C->n); tl_mont_init(&C->N, C->order, C->n);
        tl_hex_limbs(t, B[c], C->n); tl_mont_to(&C->F, C->b, t);
        tl_hex_limbs(t, GX[c], C->n); tl_mont_to(&C->F, C->gx, t);
        tl_hex_limbs(t, GY[c], C->n); tl_mont_to(&C->F, C->gy, t);
    }
    tl_curves_ready = 1;
}
static void tl_fadd(const tl_Curve *C, uint32_t *r, const uint32_t *a, const uint32_t *b) {
    if (tl_bn_add_n(r, a, b, C->n) || tl_bn_cmp(r, C->F.m, C->n) >= 0) tl_bn_sub_n(r, r, C->F.m, C->n);
}
static void tl_fsub(const tl_Curve *C, uint32_t *r, const uint32_t *a, const uint32_t *b) {
    if (tl_bn_sub_n(r, a, b, C->n)) tl_bn_add_n(r, r, C->F.m, C->n);
}
static void tl_fmul(const tl_Curve *C, uint32_t *r, const uint32_t *a, const uint32_t *b) { tl_mont_mul(&C->F, r, a, b); }
/* a^(p-2): the inverse (Montgomery form in and out) */
static void tl_finv(const tl_Curve *C, uint32_t *r, const uint32_t *a) {
    uint32_t e[tl_BN_MAX], two[tl_BN_MAX] = {2}, acc[tl_BN_MAX], base[tl_BN_MAX];
    tl_bn_sub_n(e, C->F.m, two, C->n);
    memcpy(acc, C->F.one, sizeof(uint32_t) * C->n); memcpy(base, a, sizeof(uint32_t) * C->n);
    for (int i = tl_bn_bits(e, C->n) - 1; i >= 0; i--) {
        tl_fmul(C, acc, acc, acc);
        if ((e[i / 32] >> (i % 32)) & 1) tl_fmul(C, acc, acc, base);
    }
    memcpy(r, acc, sizeof(uint32_t) * C->n);
}
static void tl_pt_double(const tl_Curve *C, tl_Pt *r, const tl_Pt *p) {
    int n = C->n;
    if (tl_bn_is_zero(p->z, n)) { *r = *p; return; }
    uint32_t d[12], s[12], m[12], t[12], x3[12], y3[12], z3[12], zz[12], yy[12];
    tl_fmul(C, zz, p->z, p->z);
    tl_fsub(C, t, p->x, zz); tl_fadd(C, m, p->x, zz); tl_fmul(C, m, m, t); tl_fadd(C, t, m, m); tl_fadd(C, m, t, m);   /* 3(x-z^2)(x+z^2) */
    tl_fmul(C, yy, p->y, p->y);
    tl_fmul(C, s, p->x, yy); tl_fadd(C, s, s, s); tl_fadd(C, s, s, s);                                          /* 4xy^2 */
    tl_fmul(C, x3, m, m); tl_fsub(C, x3, x3, s); tl_fsub(C, x3, x3, s);
    tl_fmul(C, d, yy, yy); tl_fadd(C, d, d, d); tl_fadd(C, d, d, d); tl_fadd(C, d, d, d);                          /* 8y^4 */
    tl_fsub(C, t, s, x3); tl_fmul(C, y3, m, t); tl_fsub(C, y3, y3, d);
    tl_fmul(C, z3, p->y, p->z); tl_fadd(C, z3, z3, z3);
    memcpy(r->x, x3, 4 * n); memcpy(r->y, y3, 4 * n); memcpy(r->z, z3, 4 * n);
}
static void tl_pt_add(const tl_Curve *C, tl_Pt *r, const tl_Pt *p, const tl_Pt *q) {
    int n = C->n;
    if (tl_bn_is_zero(p->z, n)) { *r = *q; return; }
    if (tl_bn_is_zero(q->z, n)) { *r = *p; return; }
    uint32_t z1z1[12], z2z2[12], u1[12], u2[12], s1[12], s2[12], h[12], rr[12], hh[12], hhh[12], v[12], t[12];
    tl_fmul(C, z1z1, p->z, p->z); tl_fmul(C, z2z2, q->z, q->z);
    tl_fmul(C, u1, p->x, z2z2); tl_fmul(C, u2, q->x, z1z1);
    tl_fmul(C, s1, p->y, q->z); tl_fmul(C, s1, s1, z2z2);
    tl_fmul(C, s2, q->y, p->z); tl_fmul(C, s2, s2, z1z1);
    tl_fsub(C, h, u2, u1); tl_fsub(C, rr, s2, s1);
    if (tl_bn_is_zero(h, n)) {
        if (tl_bn_is_zero(rr, n)) { tl_pt_double(C, r, p); return; }
        memset(r, 0, sizeof *r); return;                   /* p = -q */
    }
    tl_Pt o;
    tl_fmul(C, hh, h, h); tl_fmul(C, hhh, hh, h); tl_fmul(C, v, u1, hh);
    tl_fmul(C, o.x, rr, rr); tl_fsub(C, o.x, o.x, hhh); tl_fsub(C, o.x, o.x, v); tl_fsub(C, o.x, o.x, v);
    tl_fsub(C, t, v, o.x); tl_fmul(C, o.y, rr, t); tl_fmul(C, t, s1, hhh); tl_fsub(C, o.y, o.y, t);
    tl_fmul(C, o.z, p->z, q->z); tl_fmul(C, o.z, o.z, h);
    *r = o;
}
static void tl_pt_affine(const tl_Curve *C, const tl_Pt *p, uint32_t *x, uint32_t *y) {    /* out of Montgomery form too */
    uint32_t zi[12], z2[12], t[12];
    tl_finv(C, zi, p->z); tl_fmul(C, z2, zi, zi);
    tl_fmul(C, t, p->x, z2); tl_mont_from(&C->F, x, t);
    tl_fmul(C, t, p->y, z2); tl_fmul(C, t, t, zi); tl_mont_from(&C->F, y, t);
}
/* k P: a fixed pattern (double, then add or add into a dummy) for the secret scalars */
static void tl_pt_mul(const tl_Curve *C, tl_Pt *r, const tl_Pt *p, const uint32_t *k) {
    tl_Pt acc, dummy; memset(&acc, 0, sizeof acc);
    for (int i = C->n * 32 - 1; i >= 0; i--) {
        tl_pt_double(C, &acc, &acc);
        if ((k[i / 32] >> (i % 32)) & 1) tl_pt_add(C, &acc, &acc, p); else tl_pt_add(C, &dummy, &acc, p);
    }
    *r = acc;
}
static void tl_pt_gen(const tl_Curve *C, tl_Pt *g) { memcpy(g->x, C->gx, 4 * C->n); memcpy(g->y, C->gy, 4 * C->n); memcpy(g->z, C->F.one, 4 * C->n); }
/* a point from its uncompressed encoding (04 x y), checked to be on the curve */
static int tl_pt_decode(const tl_Curve *C, tl_Pt *p, const uint8_t *s, size_t len) {
    int n = C->n, B = C->bytes;
    if (len != (size_t)(1 + 2 * B) || s[0] != 4) return 0;
    tl_Bn x, y; tl_bn_from_bytes(&x, s + 1, B, n); tl_bn_from_bytes(&y, s + 1 + B, B, n);
    if (tl_bn_cmp(x.d, C->F.m, n) >= 0 || tl_bn_cmp(y.d, C->F.m, n) >= 0) return 0;
    tl_mont_to(&C->F, p->x, x.d); tl_mont_to(&C->F, p->y, y.d); memcpy(p->z, C->F.one, 4 * n);
    uint32_t l[12], r[12], t[12];
    tl_fmul(C, l, p->y, p->y);
    tl_fmul(C, r, p->x, p->x); tl_fmul(C, r, r, p->x);
    tl_fadd(C, t, p->x, p->x); tl_fadd(C, t, t, p->x); tl_fsub(C, r, r, t); tl_fadd(C, r, r, C->b);
    return tl_bn_cmp(l, r, n) == 0;
}
/* the scalar of a digest (leftmost bits), reduced mod the order */
static void tl_digest_scalar(const tl_Curve *C, const uint8_t *h, size_t hl, uint32_t *e) {
    size_t B = C->bytes;
    uint8_t buf[64] = {0};
    if (hl > B) hl = B;
    memcpy(buf + (B - hl), h, hl);
    tl_Bn t; tl_bn_from_bytes(&t, buf, B, C->n);
    if (tl_bn_cmp(t.d, C->order, C->n) >= 0) tl_bn_sub_n(t.d, t.d, C->order, C->n);
    memcpy(e, t.d, 4 * C->n);
}
static void tl_ninv(const tl_Curve *C, uint32_t *r, const uint32_t *a) {              /* a^-1 mod order, normal form */
    uint32_t e[tl_BN_MAX], two[tl_BN_MAX] = {2}, acc[tl_BN_MAX], base[tl_BN_MAX];
    tl_bn_sub_n(e, C->order, two, C->n);
    tl_mont_to(&C->N, base, a); memcpy(acc, C->N.one, 4 * C->n);
    for (int i = tl_bn_bits(e, C->n) - 1; i >= 0; i--) {
        tl_mont_mul(&C->N, acc, acc, acc);
        if ((e[i / 32] >> (i % 32)) & 1) tl_mont_mul(&C->N, acc, acc, base);
    }
    tl_mont_from(&C->N, r, acc);
}
static void tl_nmul(const tl_Curve *C, uint32_t *r, const uint32_t *a, const uint32_t *b) {   /* a b mod order */
    uint32_t x[tl_BN_MAX], y[tl_BN_MAX];
    tl_mont_to(&C->N, x, a); tl_mont_to(&C->N, y, b); tl_mont_mul(&C->N, x, x, y); tl_mont_from(&C->N, r, x);
}
static int tl_ecdsa_verify(int curve, const uint8_t *pub, size_t publen, const uint8_t *h, size_t hl, const uint8_t *r_, size_t rl, const uint8_t *s_, size_t sl) {
    tl_curves_init();
    const tl_Curve *C = &tl_CURVES[curve];
    int n = C->n;
    tl_Pt Q, G, a, b;
    if (!tl_pt_decode(C, &Q, pub, publen)) return 0;
    while (rl > (size_t)C->bytes && !*r_) { r_++; rl--; }
    while (sl > (size_t)C->bytes && !*s_) { s_++; sl--; }
    if (rl > (size_t)C->bytes || sl > (size_t)C->bytes) return 0;
    tl_Bn r, s; tl_bn_from_bytes(&r, r_, rl, n); tl_bn_from_bytes(&s, s_, sl, n);
    if (tl_bn_is_zero(r.d, n) || tl_bn_is_zero(s.d, n) || tl_bn_cmp(r.d, C->order, n) >= 0 || tl_bn_cmp(s.d, C->order, n) >= 0) return 0;
    uint32_t e[12], w[12], u1[12], u2[12], x[12], y[12];
    tl_digest_scalar(C, h, hl, e);
    tl_ninv(C, w, s.d); tl_nmul(C, u1, e, w); tl_nmul(C, u2, r.d, w);
    tl_pt_gen(C, &G);
    tl_pt_mul(C, &a, &G, u1); tl_pt_mul(C, &b, &Q, u2); tl_pt_add(C, &a, &a, &b);
    if (tl_bn_is_zero(a.z, n)) return 0;
    tl_pt_affine(C, &a, x, y);
    if (tl_bn_cmp(x, C->order, n) >= 0) tl_bn_sub_n(x, x, C->order, n);
    return tl_bn_cmp(x, r.d, n) == 0;
}
/* RFC 6979 deterministic k with HMAC of the digest's hash; (r, s) as two big-endian numbers of the curve's size */
static int tl_ecdsa_sign(int curve, const uint8_t *priv, int hid, const uint8_t *h, size_t hl, uint8_t *r_out, uint8_t *s_out) {
    tl_curves_init();
    const tl_Curve *C = &tl_CURVES[curve];
    int n = C->n, B = C->bytes, L = tl_hash_len(hid);
    uint8_t V[64], K[64], buf[64 + 1 + 48 + 48], t[64];
    uint32_t d[12], e[12], k[12], x[12], y[12], r[12], s[12], ki[12];
    tl_Bn db; tl_bn_from_bytes(&db, priv, B, n); memcpy(d, db.d, 4 * n);
    tl_digest_scalar(C, h, hl, e);
    uint8_t eb[48]; tl_Bn eb_; memset(&eb_, 0, sizeof eb_); memcpy(eb_.d, e, 4 * n); tl_bn_to_bytes(&eb_, eb, B);
    memset(V, 1, L); memset(K, 0, L);
    for (int round = 0; round < 2; round++) {
        memcpy(buf, V, L); buf[L] = (uint8_t)round; memcpy(buf + L + 1, priv, B); memcpy(buf + L + 1 + B, eb, B);
        tl_hmac(hid, K, L, buf, L + 1 + 2 * B, K); tl_hmac(hid, K, L, V, L, V);
    }
    for (int tries = 0; tries < 64; tries++) {
        size_t got = 0;
        while (got < (size_t)B) { tl_hmac(hid, K, L, V, L, V); size_t c = B - got < (size_t)L ? B - got : (size_t)L; memcpy(t + got, V, c); got += c; }
        tl_Bn kb; tl_bn_from_bytes(&kb, t, B, n); memcpy(k, kb.d, 4 * n);
        if (!tl_bn_is_zero(k, n) && tl_bn_cmp(k, C->order, n) < 0) {
            tl_Pt G, P; tl_pt_gen(C, &G); tl_pt_mul(C, &P, &G, k); tl_pt_affine(C, &P, x, y);
            memcpy(r, x, 4 * n); if (tl_bn_cmp(r, C->order, n) >= 0) tl_bn_sub_n(r, r, C->order, n);
            if (!tl_bn_is_zero(r, n)) {
                uint32_t rd[12], sum[12];
                tl_nmul(C, rd, r, d);
                if (tl_bn_add_n(sum, e, rd, n) || tl_bn_cmp(sum, C->order, n) >= 0) tl_bn_sub_n(sum, sum, C->order, n);
                tl_ninv(C, ki, k); tl_nmul(C, s, ki, sum);
                if (!tl_bn_is_zero(s, n)) {
                    tl_Bn o; memset(&o, 0, sizeof o); memcpy(o.d, r, 4 * n); tl_bn_to_bytes(&o, r_out, B);
                    memset(&o, 0, sizeof o); memcpy(o.d, s, 4 * n); tl_bn_to_bytes(&o, s_out, B);
                    return 1;
                }
            }
        }
        memcpy(buf, V, L); buf[L] = 0; tl_hmac(hid, K, L, buf, L + 1, K); tl_hmac(hid, K, L, V, L, V);
    }
    return 0;
}
/* ECDH: the shared x of priv * peer (B bytes); the public point of a private key */
static int tl_ecdh(int curve, const uint8_t *priv, const uint8_t *peer, size_t peerlen, uint8_t *out) {
    tl_curves_init();
    const tl_Curve *C = &tl_CURVES[curve];
    tl_Pt P, R; uint32_t x[12], y[12];
    if (!tl_pt_decode(C, &P, peer, peerlen)) return 0;
    tl_Bn k; tl_bn_from_bytes(&k, priv, C->bytes, C->n);
    tl_pt_mul(C, &R, &P, k.d);
    if (tl_bn_is_zero(R.z, C->n)) return 0;
    tl_pt_affine(C, &R, x, y);
    tl_Bn o; memset(&o, 0, sizeof o); memcpy(o.d, x, 4 * C->n); tl_bn_to_bytes(&o, out, C->bytes);
    return 1;
}
static void tl_ec_public(int curve, const uint8_t *priv, uint8_t *pub) {             /* 04 x y */
    tl_curves_init();
    const tl_Curve *C = &tl_CURVES[curve];
    tl_Pt G, P; uint32_t x[12], y[12];
    tl_Bn k; tl_bn_from_bytes(&k, priv, C->bytes, C->n);
    tl_pt_gen(C, &G); tl_pt_mul(C, &P, &G, k.d); tl_pt_affine(C, &P, x, y);
    tl_Bn o; pub[0] = 4;
    memset(&o, 0, sizeof o); memcpy(o.d, x, 4 * C->n); tl_bn_to_bytes(&o, pub + 1, C->bytes);
    memset(&o, 0, sizeof o); memcpy(o.d, y, 4 * C->n); tl_bn_to_bytes(&o, pub + 1 + C->bytes, C->bytes);
}
