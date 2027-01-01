/* test hooks over Apsi's own TLS (tests/test_tls.py loads this with ANX, in process) */
#include "../../apsi/aot/rt/apsi_tls.c"
void *tt_client(const char *host, int verify, const char *alpn) { return atls_client(host, verify, alpn); }
static TlsCreds *g_creds;
const char *tt_creds(const char *cert, const char *key) { static char err[300]; g_creds = tls_load_creds(cert, key, err, sizeof err); return g_creds ? "" : err; }
void *tt_server(void) { return atls_server(g_creds); }
void tt_feed(void *t, const uint8_t *p, size_t n) { atls_feed(t, p, n); }
size_t tt_out(void *t, uint8_t *buf, size_t cap) { ATls *x = t; size_t k = x->out.n < cap ? x->out.n : cap; memcpy(buf, x->out.p, k); tl_buf_drop(&x->out, k); return k; }
int tt_state(void *t) { return ((ATls *)t)->state; }
const char *tt_err(void *t) { return ((ATls *)t)->err; }
const char *tt_alpn(void *t) { return ((ATls *)t)->alpn; }
int tt_write(void *t, const uint8_t *p, size_t n) { return atls_write(t, p, n); }
size_t tt_read(void *t, uint8_t *p, size_t n) { return atls_read(t, p, n); }
void tt_free(void *t) { atls_free(t); }
void tt_sha(int id, const uint8_t *p, size_t n, uint8_t *out) { tl_hash_once(id, p, n, out); }
void tt_hmac(int id, const uint8_t *k, size_t kn, const uint8_t *m, size_t mn, uint8_t *out) { tl_hmac(id, k, kn, m, mn, out); }
int tt_gcm(const uint8_t *key, int bits, const uint8_t *nonce, const uint8_t *aad, size_t an, const uint8_t *in, size_t n, uint8_t *out, uint8_t *tag, int enc) {
    tl_Gcm g; tl_gcm_setkey(&g, key, bits); return tl_gcm_crypt(&g, nonce, aad, an, in, n, out, tag, enc); }
int tt_chacha(const uint8_t *key, const uint8_t *nonce, const uint8_t *aad, size_t an, const uint8_t *in, size_t n, uint8_t *out, uint8_t *tag, int enc) {
    return tl_chachapoly_crypt(key, nonce, aad, an, in, n, out, tag, enc); }
void tt_x25519(uint8_t *q, const uint8_t *n, const uint8_t *p) { tl_x25519(q, n, p); }
int tt_ecdsa_verify(int c, const uint8_t *pub, size_t pl, const uint8_t *h, size_t hl, const uint8_t *r, size_t rl, const uint8_t *s, size_t sl) { return tl_ecdsa_verify(c, pub, pl, h, hl, r, rl, s, sl); }
int tt_nanchors(void) { tl_load_anchors(); return tl_n_anchors; }
int tt_sign(int scheme, const uint8_t *m, size_t n, uint8_t *sig) { size_t sn = 0; if (!tl_sign_content(g_creds, scheme, m, n, sig, &sn)) return -1; return (int)sn; }
