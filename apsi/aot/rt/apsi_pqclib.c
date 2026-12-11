/* use pqc in compiled programs: the builtins behind aot/lib/pqc.apsi (apsi_pqc.c does the work; the same code as
   apsi run --python, which loads apsi_pqc.c as a library). */
static AStr *pq_in(AV v, const char *what) {
    if (a_is(v, O_BYTEARRAY)) v = ((ABArr *)v.o)->data;
    if (!a_is(v, O_STR) && !a_is(v, O_BYTES)) a_error("TypeError", "%s takes bytes or Str", what);
    return (AStr *)v.o;
}
static AV pq_pair(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
    int sp = a_ntmp;
    AV x = a_bytes((const char *)a, (int64_t)na); A_PUSH(x);
    AV y = a_bytes((const char *)b, (int64_t)nb); A_PUSH(y);
    AV it[2] = {x, y};
    AV r = a_tuple(2, it);
    a_ntmp = sp;
    return r;
}
/* __pq_seal_keypair(level) */
BI(lb_pq_seal_keypair) {
    (void)self; (void)kw; (void)n;
    int lv = (int)a[0].i;
    size_t np = apsi_seal_sizes(lv, 0), ns = apsi_seal_sizes(lv, 1);
    uint8_t rnd[96], *pub = (uint8_t *)malloc(np), *sec = (uint8_t *)malloc(ns);
    os_random(rnd, 96);
    apsi_seal_keypair(lv, rnd, pub, sec);
    AV r = pq_pair(pub, np, sec, ns);
    memset(sec, 0, ns); memset(rnd, 0, 96); free(pub); free(sec);
    return r;
}
/* __pq_seal(public, body bytes, aad) */
BI(lb_pq_seal) {
    (void)self; (void)kw; (void)n;
    AStr *pub = pq_in(a[0], "pqc.seal"), *m = pq_in(a[1], "pqc.seal"), *ad = pq_in(a[2], "pqc.seal");
    if (pub->len < 6) a_error("RuntimeError", "pqc.seal: not a public key from pqc.keypair");
    size_t ov = apsi_seal_sizes((uint8_t)pub->s[5], 2);
    if (!ov) a_error("RuntimeError", "pqc.seal: not a public key from pqc.keypair");
    uint8_t rnd[64], *out = (uint8_t *)malloc(ov + (size_t)m->len);
    os_random(rnd, 64);
    int r = apsi_seal((const uint8_t *)pub->s, (size_t)pub->len, rnd, (const uint8_t *)ad->s, (size_t)ad->len,
                      (const uint8_t *)m->s, (size_t)m->len, out);
    memset(rnd, 0, 64);
    if (r) { free(out); a_error("RuntimeError", r == -1 ? "pqc.seal: not a public key from pqc.keypair" : "pqc.seal: the public key is invalid"); }
    AV v = a_bytes((const char *)out, (int64_t)(ov + (size_t)m->len));
    free(out);
    return v;
}
/* __pq_open(secret, token, aad) -> body bytes */
BI(lb_pq_open) {
    (void)self; (void)kw; (void)n;
    AStr *sec = pq_in(a[0], "pqc.open"), *tok = pq_in(a[1], "pqc.open"), *ad = pq_in(a[2], "pqc.open");
    if (sec->len < 6 || tok->len < 5) a_error("RuntimeError", "pqc.open: not a secret key / token of pqc");
    size_t ov = apsi_seal_sizes((uint8_t)sec->s[5], 2);
    if (!ov || (size_t)tok->len <= ov) a_error("RuntimeError", "pqc.open: not a secret key and token of pqc (or of another level)");
    size_t mlen = (size_t)tok->len - ov;
    uint8_t *m = (uint8_t *)malloc(mlen);
    int r = apsi_open((const uint8_t *)sec->s, (size_t)sec->len, (const uint8_t *)tok->s, (size_t)tok->len,
                      (const uint8_t *)ad->s, (size_t)ad->len, m);
    if (r) { free(m); a_error("RuntimeError", r == -1 ? "pqc.open: not a secret key and token of pqc (or of another level)" :
                               "pqc.open: the token does not open with this key (another key, or the token or the aad was changed)"); }
    AV v = a_bytes((const char *)m, (int64_t)mlen);
    memset(m, 0, mlen); free(m);
    return v;
}
static int pq_k_of(size_t len, int which) { for (int k = 2; k <= 4; k++) if (apsi_mlkem_sizes(k, which) == len) return k; return 0; }
static int pq_s_of(size_t len, int which) { static const int s[3] = {44, 65, 87}; for (int i = 0; i < 3; i++) if (apsi_mldsa_sizes(s[i], which) == len) return s[i]; return 0; }
/* __pq_kem_keypair(k) */
BI(lb_pq_kem_keypair) {
    (void)self; (void)kw; (void)n;
    int k = (int)a[0].i;
    size_t ne = apsi_mlkem_sizes(k, 0), nd = apsi_mlkem_sizes(k, 1);
    uint8_t rnd[64], *ek = (uint8_t *)malloc(ne), *dk = (uint8_t *)malloc(nd);
    os_random(rnd, 64);
    apsi_mlkem_keygen_internal(k, rnd, rnd + 32, ek, dk);
    AV r = pq_pair(ek, ne, dk, nd);
    memset(dk, 0, nd); memset(rnd, 0, 64); free(ek); free(dk);
    return r;
}
BI(lb_pq_encapsulate) {
    (void)self; (void)kw; (void)n;
    AStr *ek = pq_in(a[0], "pqc.encapsulate");
    int k = pq_k_of((size_t)ek->len, 0);
    if (!k) a_error("RuntimeError", "pqc.encapsulate: not an ML-KEM key");
    uint8_t m[32], K[32], c[1600];
    os_random(m, 32);
    if (apsi_mlkem_encaps_internal(k, (const uint8_t *)ek->s, m, K, c)) a_error("RuntimeError", "pqc.encapsulate: the key is invalid (FIPS 203 modulus check)");
    AV r = pq_pair(K, 32, c, apsi_mlkem_sizes(k, 2));
    memset(K, 0, 32); memset(m, 0, 32);
    return r;
}
BI(lb_pq_decapsulate) {
    (void)self; (void)kw; (void)n;
    AStr *dk = pq_in(a[0], "pqc.decapsulate"), *c = pq_in(a[1], "pqc.decapsulate");
    int k = pq_k_of((size_t)dk->len, 1);
    if (!k) a_error("RuntimeError", "pqc.decapsulate: not an ML-KEM key");
    if ((size_t)c->len != apsi_mlkem_sizes(k, 2)) a_error("RuntimeError", "pqc.decapsulate: the ciphertext is not of this key's level");
    uint8_t K[32];
    if (apsi_mlkem_decaps(k, (const uint8_t *)dk->s, (const uint8_t *)c->s, K)) a_error("RuntimeError", "pqc.decapsulate: the key is invalid (FIPS 203 hash check)");
    AV r = a_bytes((const char *)K, 32);
    memset(K, 0, 32);
    return r;
}
BI(lb_pq_sign_keypair) {
    (void)self; (void)kw; (void)n;
    int s = (int)a[0].i;
    size_t np = apsi_mldsa_sizes(s, 0), ns = apsi_mldsa_sizes(s, 1);
    uint8_t xi[32], *pk = (uint8_t *)malloc(np), *sk = (uint8_t *)malloc(ns);
    os_random(xi, 32);
    apsi_mldsa_keygen_internal(s, xi, pk, sk);
    AV r = pq_pair(pk, np, sk, ns);
    memset(sk, 0, ns); memset(xi, 0, 32); free(pk); free(sk);
    return r;
}
/* __pq_sign(sk, msg, ctx) */
BI(lb_pq_sign) {
    (void)self; (void)kw; (void)n;
    AStr *sk = pq_in(a[0], "pqc.sign"), *m = pq_in(a[1], "pqc.sign"), *ctx = pq_in(a[2], "pqc.sign");
    int s = pq_s_of((size_t)sk->len, 1);
    if (!s) a_error("RuntimeError", "pqc.sign: not an ML-DSA secret key");
    if (ctx->len > 255) a_error("RuntimeError", "pqc.sign: the context is at most 255 bytes");
    uint8_t mu[64], rnd[32], sig[4700];
    apsi_mldsa_mu_sk(s, (const uint8_t *)sk->s, (const uint8_t *)m->s, (size_t)m->len, 1, (const uint8_t *)ctx->s, (size_t)ctx->len, mu);
    os_random(rnd, 32);
    if (apsi_mldsa_sign_mu(s, (const uint8_t *)sk->s, mu, rnd, sig)) a_error("RuntimeError", "pqc.sign failed");
    return a_bytes((const char *)sig, (int64_t)apsi_mldsa_sizes(s, 2));
}
/* __pq_verify(pk, msg, sig, ctx) */
BI(lb_pq_verify) {
    (void)self; (void)kw; (void)n;
    AStr *pk = pq_in(a[0], "pqc.verify"), *m = pq_in(a[1], "pqc.verify"), *sig = pq_in(a[2], "pqc.verify"), *ctx = pq_in(a[3], "pqc.verify");
    int s = pq_s_of((size_t)pk->len, 0);
    if (!s) a_error("RuntimeError", "pqc.verify: not an ML-DSA public key");
    if (ctx->len > 255) return a_bool(0);
    uint8_t mu[64];
    apsi_mldsa_mu(s, (const uint8_t *)pk->s, (const uint8_t *)m->s, (size_t)m->len, 1, (const uint8_t *)ctx->s, (size_t)ctx->len, mu);
    return a_bool(apsi_mldsa_verify_mu(s, (const uint8_t *)pk->s, mu, (const uint8_t *)sig->s, (size_t)sig->len) == 1);
}
