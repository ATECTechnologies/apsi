/* Apsi's own TLS 1.3 (RFC 8446), client and server, over apsi_tls_crypto.c: no OpenSSL.
     cipher suites  TLS_AES_128_GCM_SHA256, TLS_AES_256_GCM_SHA384, TLS_CHACHA20_POLY1305_SHA256
     key exchange   tl_x25519 (and secp256r1 when a server asks for it: HelloRetryRequest)
     signatures     ecdsa_secp256r1_sha256, ecdsa_secp384r1_sha384, rsa_pss_rsae_sha256/384/512; in certificates
                    also rsa_pkcs1_sha256/384/512
     certificates   X.509 chains checked against the system's trust store (PEM bundles; APSI_CA_FILE, SSL_CERT_FILE),
                    host names (subjectAltName, wildcards of one label), dates, basicConstraints
   The engine is driven by bytes: feed what came from the network, send what it gives back; so the same code serves
   blocking clients and the non-blocking server. TLS 1.2 is not spoken (a server without 1.3 gets a clear error). */
#include "apsi_tls_crypto.c"
#include <stdio.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
/* the system's root store through crypt32.dll (loaded when first needed): the few declarations used */
typedef struct { DWORD dwCertEncodingType; BYTE *pbCertEncoded; DWORD cbCertEncoded; void *pCertInfo; void *hCertStore; } tl_CERT_CONTEXT;
#else
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#endif

/* ---------------------------------------------------------------------------------------------- randomness */
static void tls_random(uint8_t *p, size_t n) {
#ifdef _WIN32
    HMODULE adv = LoadLibraryA("advapi32.dll");
    BOOLEAN (WINAPI *gen)(PVOID, ULONG) = adv ? (BOOLEAN (WINAPI *)(PVOID, ULONG))GetProcAddress(adv, "SystemFunction036") : NULL;
    if (gen && gen(p, (ULONG)n)) return;
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(rand() ^ GetTickCount());     /* (never: RtlGenRandom is there) */
#else
    static int fd = -1;
    if (fd < 0) fd = open("/dev/urandom", O_RDONLY);
    size_t got = 0;
    while (got < n) { ssize_t k = read(fd, p + got, n - got); if (k <= 0) break; got += (size_t)k; }
#endif
}

/* ---------------------------------------------------------------------------------------------- DER */
typedef struct { const uint8_t *p; size_t n; } tl_Der;
/* the next element: tag, its contents; 0 at the end or on a malformed element */
static int tl_der_next(tl_Der *d, int *tag, tl_Der *out) {
    if (d->n < 2) return 0;
    *tag = d->p[0];
    size_t len = d->p[1], h = 2;
    if (len & 0x80) {
        int k = len & 0x7f;
        if (k < 1 || k > 4 || d->n < 2 + (size_t)k) return 0;
        len = 0; for (int i = 0; i < k; i++) len = len << 8 | d->p[2 + i];
        h = 2 + k;
    }
    if (d->n - h < len) return 0;
    out->p = d->p + h; out->n = len;
    d->p += h + len; d->n -= h + len;
    return 1;
}
static int tl_der_expect(tl_Der *d, int tag, tl_Der *out) { int t; return tl_der_next(d, &t, out) && t == tag; }
/* the whole element (header included) that starts d */
static int tl_der_raw(tl_Der *d, tl_Der *out) { const uint8_t *s = d->p; int t; tl_Der c; if (!tl_der_next(d, &t, &c)) return 0; out->p = s; out->n = (size_t)(d->p - s); return 1; }
static int tl_oid_is(tl_Der o, const uint8_t *v, size_t n) { return o.n == n && !memcmp(o.p, v, n); }
static const uint8_t tl_OID_RSA[] = {0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01};
static const uint8_t tl_OID_RSA_SHA256[] = {0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0b};
static const uint8_t tl_OID_RSA_SHA384[] = {0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0c};
static const uint8_t tl_OID_RSA_SHA512[] = {0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0d};
static const uint8_t tl_OID_EC[] = {0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01};
static const uint8_t tl_OID_P256[] = {0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07};
static const uint8_t tl_OID_P384[] = {0x2b, 0x81, 0x04, 0x00, 0x22};
static const uint8_t tl_OID_ECDSA_SHA256[] = {0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02};
static const uint8_t tl_OID_ECDSA_SHA384[] = {0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x03};
static const uint8_t tl_OID_ECDSA_SHA512[] = {0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x04};
static const uint8_t tl_OID_SAN[] = {0x55, 0x1d, 0x11};
static const uint8_t tl_OID_BASIC[] = {0x55, 0x1d, 0x13};
static const uint8_t tl_OID_CN[] = {0x55, 0x04, 0x03};

/* a public key: RSA (n, e) or EC (curve, point) */
typedef struct { int kind; tl_RsaKey rsa; int curve; uint8_t pt[97]; size_t ptlen; } tl_PubKey;    /* kind 1 RSA, 2 EC */
static int tl_spki_parse(tl_Der raw, tl_PubKey *k) {               /* raw: the whole SubjectPublicKeyInfo element */
    tl_Der spki, alg, a, oid, bits;
    memset(k, 0, sizeof *k);
    if (!tl_der_expect(&raw, 0x30, &spki)) return 0;
    if (!tl_der_expect(&spki, 0x30, &alg) || !tl_der_expect(&spki, 0x03, &bits) || bits.n < 1) return 0;
    a = alg;
    if (!tl_der_expect(&a, 0x06, &oid)) return 0;
    bits.p++; bits.n--;                                     /* (the unused-bits byte) */
    if (tl_oid_is(oid, tl_OID_RSA, sizeof tl_OID_RSA)) {
        tl_Der seq, nn, ee;
        if (!tl_der_expect(&bits, 0x30, &seq) || !tl_der_expect(&seq, 0x02, &nn) || !tl_der_expect(&seq, 0x02, &ee)) return 0;
        while (nn.n && !*nn.p) { nn.p++; nn.n--; }
        if (nn.n < 128 || nn.n > 512 || ee.n > 8) return 0;
        k->kind = 1; k->rsa.bytes = (int)nn.n;
        tl_bn_from_bytes(&k->rsa.n, nn.p, nn.n, (int)(nn.n + 3) / 4);
        tl_bn_from_bytes(&k->rsa.e, ee.p, ee.n, 2);
        return 1;
    }
    if (tl_oid_is(oid, tl_OID_EC, sizeof tl_OID_EC)) {
        tl_Der cur;
        if (!tl_der_expect(&a, 0x06, &cur)) return 0;
        if (tl_oid_is(cur, tl_OID_P256, sizeof tl_OID_P256)) k->curve = 0;
        else if (tl_oid_is(cur, tl_OID_P384, sizeof tl_OID_P384)) k->curve = 1;
        else return 0;
        if (bits.n > sizeof k->pt) return 0;
        k->kind = 2; memcpy(k->pt, bits.p, bits.n); k->ptlen = bits.n;
        return 1;
    }
    return 0;
}

typedef struct {
    tl_Der raw, tbs, issuer, subject, spki, sig, sigalg, san, cn;
    int64_t not_before, not_after; int is_ca, has_basic;
} tl_Cert;
static int64_t tl_der_time(tl_Der t, int tag) {                  /* UTCTime / GeneralizedTime -> seconds since 1970 */
    const uint8_t *p = t.p; int Y, i = 0;
    if (tag == 0x17) { if (t.n < 13) return 0; Y = (p[0] - '0') * 10 + (p[1] - '0'); Y += Y < 50 ? 2000 : 1900; i = 2; }
    else { if (t.n < 15) return 0; Y = (p[0] - '0') * 1000 + (p[1] - '0') * 100 + (p[2] - '0') * 10 + (p[3] - '0'); i = 4; }
    int M = (p[i] - '0') * 10 + (p[i + 1] - '0'), D = (p[i + 2] - '0') * 10 + (p[i + 3] - '0');
    int h = (p[i + 4] - '0') * 10 + (p[i + 5] - '0'), m = (p[i + 6] - '0') * 10 + (p[i + 7] - '0');
    int s = (p[i + 8] - '0') * 10 + (p[i + 9] - '0');
    int64_t y = Y - (M <= 2); int64_t era = (y >= 0 ? y : y - 399) / 400; int64_t yoe = y - era * 400;   /* days from civil */
    int64_t doy = (153 * (M + (M > 2 ? -3 : 9)) + 2) / 5 + D - 1, doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    int64_t days = era * 146097 + doe - 719468;
    return days * 86400 + h * 3600 + m * 60 + s;
}
static int tl_cert_parse(const uint8_t *p, size_t n, tl_Cert *c) {
    memset(c, 0, sizeof *c);
    tl_Der all = {p, n}, cert, tbs, t, v;
    int tag;
    if (!tl_der_raw(&all, &c->raw)) return 0;
    all.p = p; all.n = n;
    if (!tl_der_expect(&all, 0x30, &cert)) return 0;
    tl_Der cc = cert;
    if (!tl_der_raw(&cc, &c->tbs)) return 0;
    cc = cert; tl_der_expect(&cc, 0x30, &tbs);
    tl_Der sa, sv;
    if (!tl_der_expect(&cc, 0x30, &sa) || !tl_der_expect(&cc, 0x03, &sv) || sv.n < 1) return 0;
    { tl_Der o; if (!tl_der_expect(&sa, 0x06, &o)) return 0; c->sigalg = o; }
    c->sig.p = sv.p + 1; c->sig.n = sv.n - 1;
    if (tbs.n && tbs.p[0] == 0xa0) tl_der_next(&tbs, &tag, &v);                       /* version */
    if (!tl_der_next(&tbs, &tag, &v)) return 0;                                      /* serial */
    if (!tl_der_expect(&tbs, 0x30, &v)) return 0;                                    /* signature algorithm */
    if (!tl_der_raw(&tbs, &c->issuer)) return 0;
    tl_Der val;
    if (!tl_der_expect(&tbs, 0x30, &val)) return 0;
    if (!tl_der_next(&val, &tag, &t)) return 0; c->not_before = tl_der_time(t, tag);
    if (!tl_der_next(&val, &tag, &t)) return 0; c->not_after = tl_der_time(t, tag);
    tl_Der subj_copy = tbs;
    if (!tl_der_raw(&tbs, &c->subject)) return 0;
    { tl_Der s; if (tl_der_expect(&subj_copy, 0x30, &s)) {                              /* the subject's CN (no SAN) */
        tl_Der set; while (tl_der_next(&s, &tag, &set)) { tl_Der atv, o, str; if (tl_der_expect(&set, 0x30, &atv) && tl_der_expect(&atv, 0x06, &o) &&
            tl_oid_is(o, tl_OID_CN, sizeof tl_OID_CN) && tl_der_next(&atv, &tag, &str)) c->cn = str; } } }
    if (!tl_der_raw(&tbs, &c->spki)) return 0;
    while (tbs.n) {
        if (!tl_der_next(&tbs, &tag, &v)) break;
        if (tag != 0xa3) continue;
        tl_Der exts; if (!tl_der_expect(&v, 0x30, &exts)) break;
        tl_Der e;
        while (tl_der_expect(&exts, 0x30, &e)) {
            tl_Der oid, val2; int t2;
            if (!tl_der_expect(&e, 0x06, &oid)) break;
            if (!tl_der_next(&e, &t2, &val2)) break;
            if (t2 == 0x01) { if (!tl_der_next(&e, &t2, &val2)) break; }            /* critical */
            if (t2 != 0x04) continue;
            if (tl_oid_is(oid, tl_OID_SAN, sizeof tl_OID_SAN)) c->san = val2;
            if (tl_oid_is(oid, tl_OID_BASIC, sizeof tl_OID_BASIC)) {
                tl_Der bc; c->has_basic = 1;
                if (tl_der_expect(&val2, 0x30, &bc) && bc.n >= 3 && bc.p[0] == 0x01 && bc.p[2]) c->is_ca = 1;
            }
        }
    }
    return 1;
}
/* a signature over data by key, named by its X.509 algorithm */
static int tl_cert_sig_ok(const tl_Cert *c, const tl_PubKey *k) {
    uint8_t h[64]; int hid;
    if (tl_oid_is(c->sigalg, tl_OID_RSA_SHA256, sizeof tl_OID_RSA_SHA256) || tl_oid_is(c->sigalg, tl_OID_ECDSA_SHA256, sizeof tl_OID_ECDSA_SHA256)) hid = 0;
    else if (tl_oid_is(c->sigalg, tl_OID_RSA_SHA384, sizeof tl_OID_RSA_SHA384) || tl_oid_is(c->sigalg, tl_OID_ECDSA_SHA384, sizeof tl_OID_ECDSA_SHA384)) hid = 1;
    else if (tl_oid_is(c->sigalg, tl_OID_RSA_SHA512, sizeof tl_OID_RSA_SHA512) || tl_oid_is(c->sigalg, tl_OID_ECDSA_SHA512, sizeof tl_OID_ECDSA_SHA512)) hid = 2;
    else return 0;
    tl_hash_once(hid, c->tbs.p, c->tbs.n, h);
    int rsa = c->sigalg.n == 9;
    if (rsa) return k->kind == 1 && tl_rsa_pkcs1_verify(&k->rsa, hid, h, c->sig.p, c->sig.n);
    if (k->kind != 2) return 0;
    tl_Der s = {c->sig.p, c->sig.n}, seq, r, ss;
    if (!tl_der_expect(&s, 0x30, &seq) || !tl_der_expect(&seq, 0x02, &r) || !tl_der_expect(&seq, 0x02, &ss)) return 0;
    return tl_ecdsa_verify(k->curve, k->pt, k->ptlen, h, tl_hash_len(hid), r.p, r.n, ss.p, ss.n);
}
static int tl_name_match(const char *pat, size_t pn, const char *host) {
    size_t hn = strlen(host);
    if (pn && pat[pn - 1] == '.') pn--;
    if (hn && host[hn - 1] == '.') hn--;
    if (pn >= 2 && pat[0] == '*' && pat[1] == '.') {          /* one label, not across dots */
        const char *dot = memchr(host, '.', hn);
        if (!dot || dot == host) return 0;
        size_t rest = hn - (size_t)(dot - host);
        if (rest != pn - 1) return 0;
        for (size_t i = 0; i < rest; i++) if ((dot[i] | 32) != (pat[1 + i] | 32)) return 0;
        return 1;
    }
    if (pn != hn) return 0;
    for (size_t i = 0; i < hn; i++) if ((pat[i] | 32) != (host[i] | 32)) return 0;
    return 1;
}
static int tl_cert_names_host(const tl_Cert *c, const char *host) {
    unsigned a, b, cc, d;
    int is_ip = sscanf(host, "%u.%u.%u.%u", &a, &b, &cc, &d) == 4;
    if (c->san.n) {
        tl_Der san = c->san, seq, v; int tag;
        if (!tl_der_expect(&san, 0x30, &seq)) return 0;
        while (tl_der_next(&seq, &tag, &v)) {
            if (tag == 0x82 && !is_ip && tl_name_match((const char *)v.p, v.n, host)) return 1;
            if (tag == 0x87 && is_ip && v.n == 4 && v.p[0] == a && v.p[1] == b && v.p[2] == cc && v.p[3] == d) return 1;
        }
        return 0;
    }
    return c->cn.n && !is_ip && tl_name_match((const char *)c->cn.p, c->cn.n, host);
}

/* ---------------------------------------------------------------------------------------------- the trust store */
typedef struct { uint8_t *der; size_t n; tl_Cert c; } tl_Anchor;
static tl_Anchor *tl_anchors; static int tl_n_anchors, tl_anchors_loaded;
static int tl_b64v(int c) { return c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1; }
/* every "-----BEGIN <label>-----" block of a PEM text, decoded, to fn(der, n, arg) */
static int tl_pem_each(const char *text, size_t tn, const char *label, void (*fn)(const uint8_t *, size_t, void *), void *arg) {
    char begin[64], end[64]; int count = 0;
    snprintf(begin, sizeof begin, "-----BEGIN %s-----", label); snprintf(end, sizeof end, "-----END %s-----", label);
    const char *p = text, *stop = text + tn;
    while (p < stop) {
        const char *b = strstr(p, begin); if (!b || b >= stop) break;
        b += strlen(begin);
        const char *e = strstr(b, end); if (!e) break;
        uint8_t *out = malloc((size_t)(e - b) * 3 / 4 + 4); size_t on = 0; uint32_t acc = 0; int bits = 0;
        for (const char *q = b; q < e; q++) {
            int v = tl_b64v((unsigned char)*q); if (v < 0) continue;
            acc = acc << 6 | (uint32_t)v; bits += 6;
            if (bits >= 8) { bits -= 8; out[on++] = (uint8_t)(acc >> bits); }
        }
        fn(out, on, arg); free(out); count++;
        p = e + strlen(end);
    }
    return count;
}
static void tl_add_anchor(const uint8_t *der, size_t n, void *arg) {
    (void)arg;
    tl_Anchor a; a.der = malloc(n); memcpy(a.der, der, n); a.n = n;
    if (!tl_cert_parse(a.der, n, &a.c)) { free(a.der); return; }
    tl_anchors = realloc(tl_anchors, sizeof(tl_Anchor) * (tl_n_anchors + 1)); tl_anchors[tl_n_anchors++] = a;
}
static char *tl_read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    size_t cap = 1 << 16, len = 0; char *buf = malloc(cap);
    for (;;) { if (len + 4096 > cap) { cap *= 2; buf = realloc(buf, cap); } size_t k = fread(buf + len, 1, cap - len - 1, f); if (!k) break; len += k; }
    fclose(f); buf[len] = 0; *n = len; return buf;
}
static void tl_load_pem_file(const char *path) {
    size_t n; char *t = tl_read_file(path, &n); if (!t) return;
    tl_pem_each(t, n, "CERTIFICATE", tl_add_anchor, NULL);
    tl_pem_each(t, n, "TRUSTED CERTIFICATE", tl_add_anchor, NULL);
    free(t);
}
static void tl_load_anchors(void) {
    if (tl_anchors_loaded) return;
    tl_anchors_loaded = 1;
    const char *env[] = {getenv("APSI_CA_FILE"), getenv("SSL_CERT_FILE")};
    for (int i = 0; i < 2; i++) if (env[i] && *env[i]) tl_load_pem_file(env[i]);
    if (tl_n_anchors && env[0] && *env[0]) return;             /* (APSI_CA_FILE alone, when it names tl_anchors) */
#ifdef _WIN32
    HMODULE c32 = LoadLibraryA("crypt32.dll");              /* the system's own roots */
    void *(WINAPI *open_)(void *, const char *) = c32 ? (void *(WINAPI *)(void *, const char *))GetProcAddress(c32, "CertOpenSystemStoreA") : NULL;
    const tl_CERT_CONTEXT *(WINAPI *next_)(void *, const tl_CERT_CONTEXT *) = c32 ? (const tl_CERT_CONTEXT *(WINAPI *)(void *, const tl_CERT_CONTEXT *))GetProcAddress(c32, "CertEnumCertificatesInStore") : NULL;
    BOOL (WINAPI *close_)(void *, DWORD) = c32 ? (BOOL (WINAPI *)(void *, DWORD))GetProcAddress(c32, "CertCloseStore") : NULL;
    void *st = open_ && next_ ? open_(NULL, "ROOT") : NULL;
    if (st) {
        const tl_CERT_CONTEXT *c = NULL;
        while ((c = next_(st, c)) != NULL) tl_add_anchor(c->pbCertEncoded, c->cbCertEncoded, NULL);
        if (close_) close_(st, 0);
    }
#else
    static const char *files[] = {"/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
                                  "/etc/ssl/ca-bundle.pem", "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
                                  "/etc/ssl/cert.pem", "/usr/local/etc/openssl/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem", NULL};
    for (int i = 0; files[i] && !tl_n_anchors; i++) tl_load_pem_file(files[i]);
    if (!tl_n_anchors) {                                       /* a directory of one certificate per file */
        DIR *d = opendir("/etc/ssl/certs");
        if (d) { struct dirent *e; char path[512];
            while ((e = readdir(d)) != NULL) { size_t l = strlen(e->d_name);
                if (l > 4 && (!strcmp(e->d_name + l - 4, ".pem") || !strcmp(e->d_name + l - 4, ".crt"))) {
                    snprintf(path, sizeof path, "/etc/ssl/certs/%s", e->d_name); tl_load_pem_file(path); } }
            closedir(d); }
    }
#endif
}
/* the chain the server sent (leaf first) against the tl_anchors: "" when good, else why not */
static const char *tl_verify_chain(tl_Cert *chain, int n, const char *host) {
    tl_load_anchors();
    if (!n) return "the server sent no certificate";
    int64_t now = (int64_t)time(NULL);
    if (!tl_cert_names_host(&chain[0], host)) return "the certificate does not name this host";
    const tl_Cert *cur = &chain[0];
    for (int depth = 0; depth < 10; depth++) {
        if (now < cur->not_before) return "a certificate is not valid yet";
        if (now > cur->not_after) return "a certificate has expired";
        for (int i = 0; i < tl_n_anchors; i++) {               /* a trust anchor issued it (or is it) */
            tl_Cert *a = &tl_anchors[i].c;
            if (a->subject.n == cur->issuer.n && !memcmp(a->subject.p, cur->issuer.p, a->subject.n)) {
                tl_PubKey k;
                if (cur->raw.n == a->raw.n && !memcmp(cur->raw.p, a->raw.p, a->raw.n)) return "";
                if (tl_spki_parse(a->spki, &k) && tl_cert_sig_ok(cur, &k)) return "";
            }
        }
        const tl_Cert *next = NULL;
        for (int i = 1; i < n && !next; i++) {
            tl_Cert *c = &chain[i];
            if (c == cur) continue;
            if (c->subject.n == cur->issuer.n && !memcmp(c->subject.p, cur->issuer.p, c->subject.n)) {
                tl_PubKey k;
                if (c->has_basic && !c->is_ca) continue;
                if (tl_spki_parse(c->spki, &k) && tl_cert_sig_ok(cur, &k)) next = c;
            }
        }
        if (!next) return tl_n_anchors ? "unable to get local issuer certificate" : "no trusted certificates on this system (APSI_CA_FILE can name a PEM bundle)";
        cur = next;
    }
    return "the certificate chain is too long";
}

/* ---------------------------------------------------------------------------------------------- the connection */
typedef struct { uint8_t *p; size_t n, cap; } tl_Buf;
static void tl_buf_add(tl_Buf *b, const void *p, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 256; b->p = realloc(b->p, b->cap); }
    memcpy(b->p + b->n, p, n); b->n += n;
}
static void tl_buf_u8(tl_Buf *b, int v) { uint8_t x = (uint8_t)v; tl_buf_add(b, &x, 1); }
static void tl_buf_u16(tl_Buf *b, int v) { uint8_t x[2] = {(uint8_t)(v >> 8), (uint8_t)v}; tl_buf_add(b, x, 2); }
static void tl_buf_u24(tl_Buf *b, size_t v) { uint8_t x[3] = {(uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v}; tl_buf_add(b, x, 3); }
static void tl_buf_drop(tl_Buf *b, size_t n) { memmove(b->p, b->p + n, b->n - n); b->n -= n; }
static void tl_buf_put16_at(tl_Buf *b, size_t at, size_t v) { b->p[at] = (uint8_t)(v >> 8); b->p[at + 1] = (uint8_t)v; }
static void tl_buf_put24_at(tl_Buf *b, size_t at, size_t v) { b->p[at] = (uint8_t)(v >> 16); b->p[at + 1] = (uint8_t)(v >> 8); b->p[at + 2] = (uint8_t)v; }

typedef struct { int suite, hid, klen; uint8_t key[32], iv[12]; uint64_t seq; tl_Gcm gcm; int on; } tl_Dir;
enum { tl_ST_START, tl_ST_WAIT_SH, tl_ST_WAIT_EE, tl_ST_WAIT_CERT, tl_ST_WAIT_CV, tl_ST_WAIT_FIN, tl_ST_S_WAIT_CH, tl_ST_S_WAIT_FIN, ST_OPEN, ST_CLOSED, ST_ERROR };
/* the server's own credentials */
typedef struct { uint8_t **certs; size_t *lens; int n; int kind; tl_RsaKey rsa; int curve; uint8_t ecpriv[48]; } TlsCreds;
typedef struct ATls {
    int server, state, verify, hrr, group, suite, hid;
    char host[256], err[300], alpn[16];
    const char *alpn_offer;                                   /* client: "h2,http/1.1" style list, or NULL */
    tl_Buf in, out, plain, hs, ch;                               /* network in, network out, plaintext in, handshake bytes,
                                                                 the client's last ClientHello */
    tl_Hash th;                                                  /* the transcript */
    uint8_t xpriv[32], ppriv[32], secret[64], hs_secret[64], c_hs[64], s_hs[64], c_ap[64], s_ap[64], master[64];
    tl_Dir rd, wr;
    tl_Cert chain[10]; int nchain; uint8_t *chain_der[10];
    tl_PubKey leaf;
    const TlsCreds *creds;
    uint8_t session_id[32]; size_t sid_len;
    int ccs_sent, peer_closed;
} ATls;

static void tls_fail(ATls *t, const char *msg) {
    if (getenv("APSI_TLS_DEBUG")) fprintf(stderr, "[tls %s] %s\n", t->server ? "server" : "client", msg); if (t->state != ST_ERROR) snprintf(t->err, sizeof t->err, "%s", msg); t->state = ST_ERROR; }
static void tl_set_keys(ATls *t, tl_Dir *d, const uint8_t *secret) {
    int L = tl_hash_len(t->hid);
    uint8_t info[64];
    d->suite = t->suite; d->hid = t->hid; d->klen = t->suite == 0x1302 ? 32 : t->suite == 0x1303 ? 32 : 16; d->seq = 0;
    /* HKDF-Expand-Label(secret, "key", "", klen) and "iv" */
    size_t n = 0; info[n++] = 0; info[n++] = (uint8_t)d->klen; info[n++] = 9; memcpy(info + n, "tls13 key", 9); n += 9; info[n++] = 0;
    tl_hkdf_expand(t->hid, secret, info, n, d->key, d->klen);
    n = 0; info[n++] = 0; info[n++] = 12; info[n++] = 8; memcpy(info + n, "tls13 iv", 8); n += 8; info[n++] = 0;
    tl_hkdf_expand(t->hid, secret, info, n, d->iv, 12);
    if (d->suite != 0x1303) tl_gcm_setkey(&d->gcm, d->key, d->klen * 8);
    d->on = 1; (void)L;
}
static void tl_expand_label(int hid, const uint8_t *secret, const char *label, const uint8_t *ctx, size_t cn, uint8_t *out, size_t n) {
    uint8_t info[300]; size_t k = 0, ll = strlen(label);
    info[k++] = (uint8_t)(n >> 8); info[k++] = (uint8_t)n; info[k++] = (uint8_t)(6 + ll);
    memcpy(info + k, "tls13 ", 6); k += 6; memcpy(info + k, label, ll); k += ll;
    info[k++] = (uint8_t)cn; memcpy(info + k, ctx, cn); k += cn;
    tl_hkdf_expand(hid, secret, info, k, out, n);
}
static void tl_derive_secret(ATls *t, const uint8_t *secret, const char *label, int with_transcript, uint8_t *out) {
    uint8_t h[64]; int L = tl_hash_len(t->hid);
    if (with_transcript) tl_hash_copy_final(&t->th, h); else tl_hash_once(t->hid, "", 0, h);
    tl_expand_label(t->hid, secret, label, h, L, out, L);
}
static void tl_nonce_for(const tl_Dir *d, uint8_t n[12]) {
    memcpy(n, d->iv, 12);
    for (int i = 0; i < 8; i++) n[11 - i] ^= (uint8_t)(d->seq >> (8 * i));
}
/* one record out: type 22/23/21 inside, 23 outside once keys are on */
static void tl_send_record(ATls *t, int type, const uint8_t *p, size_t n) {
    while (n || type == 21) {
        size_t k = n > 16384 ? 16384 : n;
        if (!t->wr.on) {
            uint8_t h[5] = {(uint8_t)type, 3, 3, (uint8_t)(k >> 8), (uint8_t)k};
            tl_buf_add(&t->out, h, 5); tl_buf_add(&t->out, p, k);
        } else {
            size_t clen = k + 1 + 16;
            uint8_t h[5] = {23, 3, 3, (uint8_t)(clen >> 8), (uint8_t)clen};
            uint8_t *pt = malloc(k + 1), *ct = malloc(k + 1), nonce[12], tag[16];
            memcpy(pt, p, k); pt[k] = (uint8_t)type;
            tl_nonce_for(&t->wr, nonce);
            if (t->wr.suite == 0x1303) tl_chachapoly_crypt(t->wr.key, nonce, h, 5, pt, k + 1, ct, tag, 1);
            else tl_gcm_crypt(&t->wr.gcm, nonce, h, 5, pt, k + 1, ct, tag, 1);
            t->wr.seq++;
            tl_buf_add(&t->out, h, 5); tl_buf_add(&t->out, ct, k + 1); tl_buf_add(&t->out, tag, 16);
            free(pt); free(ct);
        }
        p += k; n -= k;
        if (type == 21) break;
    }
}
static void tl_send_hs(ATls *t, const uint8_t *msg, size_t n) {
    tl_hash_update(&t->th, msg, n); tl_send_record(t, 22, msg, n); }
static void tl_send_alert(ATls *t, int desc) { uint8_t a[2] = {(uint8_t)(desc == 0 ? 1 : 2), (uint8_t)desc}; tl_send_record(t, 21, a, 2); }

/* ---- the client's messages */
static void tl_ext_begin(tl_Buf *b, int type, size_t *at) { tl_buf_u16(b, type); *at = b->n; tl_buf_u16(b, 0); }
static void tl_ext_end(tl_Buf *b, size_t at) { tl_buf_put16_at(b, at, b->n - at - 2); }
static void tl_client_hello(ATls *t) {
    tl_Buf b = {0}; size_t at, ext, len_at;
    uint8_t rnd[32]; tls_random(rnd, 32);
    tl_buf_u8(&b, 1); len_at = b.n; tl_buf_u24(&b, 0);
    tl_buf_u16(&b, 0x0303); tl_buf_add(&b, rnd, 32);
    if (!t->sid_len) { t->sid_len = 32; tls_random(t->session_id, 32); }       /* (middlebox compatibility) */
    tl_buf_u8(&b, (int)t->sid_len); tl_buf_add(&b, t->session_id, t->sid_len);
    tl_buf_u16(&b, 6); tl_buf_u16(&b, 0x1301); tl_buf_u16(&b, 0x1303); tl_buf_u16(&b, 0x1302);
    tl_buf_u8(&b, 1); tl_buf_u8(&b, 0);
    ext = b.n; tl_buf_u16(&b, 0);
    if (t->host[0] && !(t->host[0] >= '0' && t->host[0] <= '9')) {            /* SNI (not for an IP address) */
        size_t hl = strlen(t->host);
        tl_ext_begin(&b, 0, &at); tl_buf_u16(&b, (int)hl + 3); tl_buf_u8(&b, 0); tl_buf_u16(&b, (int)hl); tl_buf_add(&b, t->host, hl); tl_ext_end(&b, at);
    }
    tl_ext_begin(&b, 10, &at); tl_buf_u16(&b, 4); tl_buf_u16(&b, 0x001d); tl_buf_u16(&b, 0x0017); tl_ext_end(&b, at);      /* groups */
    tl_ext_begin(&b, 13, &at);                                                                                   /* signatures */
    static const int sigs[] = {0x0403, 0x0503, 0x0804, 0x0805, 0x0806, 0x0401, 0x0501, 0x0601};
    tl_buf_u16(&b, 2 * 8); for (int i = 0; i < 8; i++) tl_buf_u16(&b, sigs[i]); tl_ext_end(&b, at);
    if (t->alpn_offer && *t->alpn_offer) {                                                                    /* ALPN */
        tl_ext_begin(&b, 16, &at); size_t l_at = b.n; tl_buf_u16(&b, 0);
        const char *s = t->alpn_offer;
        while (*s) { const char *e = strchr(s, ','); size_t l = e ? (size_t)(e - s) : strlen(s); tl_buf_u8(&b, (int)l); tl_buf_add(&b, s, l); s += l; if (*s) s++; }
        tl_buf_put16_at(&b, l_at, b.n - l_at - 2); tl_ext_end(&b, at);
    }
    tl_ext_begin(&b, 43, &at); tl_buf_u8(&b, 2); tl_buf_u16(&b, 0x0304); tl_ext_end(&b, at);                              /* versions */
    tl_ext_begin(&b, 45, &at); tl_buf_u8(&b, 1); tl_buf_u8(&b, 1); tl_ext_end(&b, at);                                    /* psk modes */
    tl_ext_begin(&b, 51, &at); size_t ks_at = b.n; tl_buf_u16(&b, 0);                                               /* key share */
    if (t->group == 0x0017) {
        uint8_t pub[65];
        do tls_random(t->ppriv, 32); while (!(t->ppriv[0] | t->ppriv[1]));
        t->ppriv[0] &= 0x7f;                                                  /* (below the order) */
        tl_ec_public(0, t->ppriv, pub);
        tl_buf_u16(&b, 0x0017); tl_buf_u16(&b, 65); tl_buf_add(&b, pub, 65);
    } else {
        uint8_t pub[32]; tls_random(t->xpriv, 32); tl_x25519_base(pub, t->xpriv);
        tl_buf_u16(&b, 0x001d); tl_buf_u16(&b, 32); tl_buf_add(&b, pub, 32);
    }
    tl_buf_put16_at(&b, ks_at, b.n - ks_at - 2); tl_ext_end(&b, at);
    tl_buf_put16_at(&b, ext, b.n - ext - 2);
    tl_buf_put24_at(&b, len_at, b.n - len_at - 3);
    tl_send_hs(t, b.p, b.n);
    free(t->ch.p); t->ch = b;                               /* (kept: the transcript starts once the hash is known) */
}
static const uint8_t tl_HRR_RANDOM[32] = {0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
                                       0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C};
static void tl_key_schedule_hs(ATls *t, const uint8_t *shared, size_t sn) {
    uint8_t early[64], derived[64]; int L = tl_hash_len(t->hid);
    tl_hkdf_extract(t->hid, NULL, 0, (const uint8_t *)"\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0", L, early);
    tl_derive_secret(t, early, "derived", 0, derived);
    tl_hkdf_extract(t->hid, derived, L, shared, sn, t->hs_secret);
    tl_derive_secret(t, t->hs_secret, "c hs traffic", 1, t->c_hs);
    tl_derive_secret(t, t->hs_secret, "s hs traffic", 1, t->s_hs);
}
static void tl_key_schedule_ap(ATls *t) {
    uint8_t derived[64], zero[64] = {0}; int L = tl_hash_len(t->hid);
    tl_derive_secret(t, t->hs_secret, "derived", 0, derived);
    tl_hkdf_extract(t->hid, derived, L, zero, L, t->master);
    tl_derive_secret(t, t->master, "c ap traffic", 1, t->c_ap);
    tl_derive_secret(t, t->master, "s ap traffic", 1, t->s_ap);
}
static void tl_finished_mac(ATls *t, const uint8_t *base, uint8_t *out) {
    uint8_t fk[64], h[64]; int L = tl_hash_len(t->hid);
    tl_expand_label(t->hid, base, "finished", NULL, 0, fk, L);
    tl_hash_copy_final(&t->th, h);
    tl_hmac(t->hid, fk, L, h, L, out);
}
/* the signed content of CertificateVerify */
static size_t tl_cv_content(ATls *t, int server, uint8_t *out) {
    memset(out, 0x20, 64);
    const char *ctx = server ? "TLS 1.3, server CertificateVerify" : "TLS 1.3, client CertificateVerify";
    size_t n = 64; memcpy(out + n, ctx, strlen(ctx)); n += strlen(ctx); out[n++] = 0;
    tl_hash_copy_final(&t->th, out + n); n += tl_hash_len(t->hid);
    return n;
}
static int tl_verify_cv(ATls *t, int scheme, const uint8_t *sig, size_t sn) {
    uint8_t content[200], h[64]; size_t cn = tl_cv_content(t, 1, content);
    const tl_PubKey *k = &t->leaf;
    if (scheme == 0x0403 || scheme == 0x0503) {
        int curve = scheme == 0x0403 ? 0 : 1, hid = scheme == 0x0403 ? 0 : 1;
        if (k->kind != 2 || k->curve != curve) return 0;
        tl_hash_once(hid, content, cn, h);
        tl_Der s = {sig, sn}, seq, r, ss;
        if (!tl_der_expect(&s, 0x30, &seq) || !tl_der_expect(&seq, 0x02, &r) || !tl_der_expect(&seq, 0x02, &ss)) return 0;
        return tl_ecdsa_verify(curve, k->pt, k->ptlen, h, tl_hash_len(hid), r.p, r.n, ss.p, ss.n);
    }
    if (scheme >= 0x0804 && scheme <= 0x0806) {
        int hid = scheme - 0x0804;
        if (k->kind != 1) return 0;
        tl_hash_once(hid, content, cn, h);
        return tl_rsa_pss_verify(&k->rsa, hid, h, sig, sn);
    }
    return 0;
}
/* ---- handshake messages in (client) */
static void tl_client_handle(ATls *t, int type, const uint8_t *m, size_t n, const uint8_t *whole, size_t wn) {
    tl_Der d = {m, n};
    (void)d;
    if (t->state == tl_ST_WAIT_SH) {
        if (type != 2) { tls_fail(t, "TLS: the server did not answer with a ServerHello"); return; }
        if (n < 38) { tls_fail(t, "TLS: a short ServerHello"); return; }
        const uint8_t *p = m + 2; int is_hrr = !memcmp(p, tl_HRR_RANDOM, 32); p += 32;
        size_t sl = *p++; p += sl;
        int suite = p[0] << 8 | p[1]; p += 3;
        size_t el = (size_t)(p[0] << 8 | p[1]); p += 2;
        const uint8_t *e = p, *eend = p + el;
        int version = 0x0303, group = 0; const uint8_t *share = NULL; size_t share_n = 0;
        while (e + 4 <= eend) {
            int et = e[0] << 8 | e[1]; size_t len = (size_t)(e[2] << 8 | e[3]); const uint8_t *v = e + 4;
            if (et == 43 && len >= 2) version = v[0] << 8 | v[1];
            if (et == 51) { group = v[0] << 8 | v[1]; if (!is_hrr && len >= 4) { share_n = (size_t)(v[2] << 8 | v[3]); share = v + 4; } }
            e = v + len;
        }
        if (version != 0x0304) { tls_fail(t, "TLS: the server does not speak TLS 1.3 (Apsi's own TLS has no 1.2)"); return; }
        if (suite != 0x1301 && suite != 0x1302 && suite != 0x1303) { tls_fail(t, "TLS: the server chose an unknown cipher suite"); return; }
        t->suite = suite; t->hid = suite == 0x1302 ? 1 : 0;
        if (is_hrr) {
            if (t->hrr || (group != 0x0017 && group != 0x001d)) { tls_fail(t, "TLS: the server's retry request names no group we have"); return; }
            t->hrr = 1; t->group = group;
            /* the transcript: message_hash(ClientHello1), the retry request, then the new ClientHello */
            uint8_t h1[64], msg[4 + 64];
            tl_hash_once(t->hid, t->ch.p, t->ch.n, h1);
            tl_hash_init(&t->th, t->hid);
            msg[0] = 254; msg[1] = 0; msg[2] = 0; msg[3] = (uint8_t)tl_hash_len(t->hid); memcpy(msg + 4, h1, tl_hash_len(t->hid));
            tl_hash_update(&t->th, msg, 4 + tl_hash_len(t->hid));
            tl_hash_update(&t->th, whole, wn);
            tl_client_hello(t);
            return;
        }
        /* the transcript in the suite's hash: ClientHello (kept) + ServerHello */
        if (!t->hrr) { tl_hash_init(&t->th, t->hid); tl_hash_update(&t->th, t->ch.p, t->ch.n); }
        tl_hash_update(&t->th, whole, wn);
        uint8_t shared[48]; size_t sn;
        if (group == 0x001d && share && share_n == 32) { tl_x25519(shared, t->xpriv, share); sn = 32;
            uint8_t z = 0; for (int i = 0; i < 32; i++) z |= shared[i]; if (!z) { tls_fail(t, "TLS: a bad key share"); return; } }
        else if (group == 0x0017 && share && share_n == 65) { if (!tl_ecdh(0, t->ppriv, share, 65, shared)) { tls_fail(t, "TLS: a bad key share"); return; } sn = 32; }
        else { tls_fail(t, "TLS: the server's key share is missing"); return; }
        tl_key_schedule_hs(t, shared, sn);
        tl_set_keys(t, &t->rd, t->s_hs); tl_set_keys(t, &t->wr, t->c_hs);
        t->state = tl_ST_WAIT_EE;
        return;
    }
    if (t->state == tl_ST_WAIT_EE) {
        if (type != 8) { tls_fail(t, "TLS: no EncryptedExtensions"); return; }
        if (n >= 2) {
            const uint8_t *e = m + 2, *eend = m + 2 + (size_t)(m[0] << 8 | m[1]);
            while (e + 4 <= eend && eend <= m + n) {
                int et = e[0] << 8 | e[1]; size_t len = (size_t)(e[2] << 8 | e[3]); const uint8_t *v = e + 4;
                if (et == 16 && len >= 4 && v[2] < sizeof t->alpn) { memcpy(t->alpn, v + 3, v[2]); t->alpn[v[2]] = 0; }
                e = v + len;
            }
        }
        tl_hash_update(&t->th, whole, wn); t->state = tl_ST_WAIT_CERT; return;
    }
    if (t->state == tl_ST_WAIT_CERT) {
        if (type == 13) { tls_fail(t, "TLS: the server asks for a client certificate (not supported)"); return; }
        if (type != 11 || n < 4) { tls_fail(t, "TLS: no Certificate"); return; }
        size_t cl = m[0]; const uint8_t *p = m + 1 + cl; size_t total = (size_t)(p[0] << 16 | p[1] << 8 | p[2]); p += 3;
        const uint8_t *end = p + total;
        if (end > m + n) { tls_fail(t, "TLS: a malformed Certificate"); return; }
        while (p + 3 <= end && t->nchain < 10) {
            size_t len = (size_t)(p[0] << 16 | p[1] << 8 | p[2]); p += 3;
            if (p + len > end) break;
            uint8_t *der = malloc(len); memcpy(der, p, len);
            t->chain_der[t->nchain] = der;
            if (!tl_cert_parse(der, len, &t->chain[t->nchain])) { tls_fail(t, "TLS: a certificate that cannot be read"); return; }
            t->nchain++; p += len;
            if (p + 2 > end) break;
            size_t el = (size_t)(p[0] << 8 | p[1]); p += 2 + el;
        }
        if (!t->nchain || !tl_spki_parse(t->chain[0].spki, &t->leaf)) { tls_fail(t, "TLS: the server's key is of a kind Apsi's TLS does not know"); return; }
        if (t->verify) {
            const char *why = tl_verify_chain(t->chain, t->nchain, t->host);
            if (*why) { char m2[300]; snprintf(m2, sizeof m2, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: %s", why); tls_fail(t, m2); return; }
        }
        tl_hash_update(&t->th, whole, wn); t->state = tl_ST_WAIT_CV; return;
    }
    if (t->state == tl_ST_WAIT_CV) {
        if (type != 15 || n < 4) { tls_fail(t, "TLS: no CertificateVerify"); return; }
        int scheme = m[0] << 8 | m[1]; size_t sl = (size_t)(m[2] << 8 | m[3]);
        if (4 + sl > n || !tl_verify_cv(t, scheme, m + 4, sl)) { tls_fail(t, "TLS: the server's signature does not verify"); return; }
        tl_hash_update(&t->th, whole, wn); t->state = tl_ST_WAIT_FIN; return;
    }
    if (t->state == tl_ST_WAIT_FIN) {
        uint8_t mac[64]; int L = tl_hash_len(t->hid);
        if (type != 20 || n != (size_t)L) { tls_fail(t, "TLS: no Finished"); return; }
        tl_finished_mac(t, t->s_hs, mac);
        uint8_t dd = 0; for (int i = 0; i < L; i++) dd |= mac[i] ^ m[i];
        if (dd) { tls_fail(t, "TLS: the server's Finished does not match"); return; }
        tl_hash_update(&t->th, whole, wn);
        tl_key_schedule_ap(t);
        if (!t->ccs_sent) { uint8_t c = 1; tl_Dir w = t->wr; t->wr.on = 0; tl_send_record(t, 20, &c, 1); t->wr = w; t->ccs_sent = 1; }
        uint8_t fin[4 + 64]; fin[0] = 20; fin[1] = 0; fin[2] = 0; fin[3] = (uint8_t)L;
        tl_finished_mac(t, t->c_hs, fin + 4);
        tl_send_hs(t, fin, 4 + L);
        tl_set_keys(t, &t->rd, t->s_ap); tl_set_keys(t, &t->wr, t->c_ap);
        t->state = ST_OPEN; return;
    }
    if (t->state == ST_OPEN) {
        if (type == 4) return;                              /* NewSessionTicket: no resumption kept */
        if (type == 24) {                                   /* KeyUpdate */
            uint8_t next[64]; int L = tl_hash_len(t->hid);
            tl_expand_label(t->hid, t->s_ap, "traffic upd", NULL, 0, next, L); memcpy(t->s_ap, next, L); tl_set_keys(t, &t->rd, t->s_ap);
            if (n >= 1 && m[0] == 1) { uint8_t ku[5] = {24, 0, 0, 1, 0}; tl_send_record(t, 22, ku, 5);
                tl_expand_label(t->hid, t->c_ap, "traffic upd", NULL, 0, next, L); memcpy(t->c_ap, next, L); tl_set_keys(t, &t->wr, t->c_ap); }
            return;
        }
        tls_fail(t, "TLS: an unexpected handshake message");
    }
}

/* ---- the server's side */
static int tl_sign_content(const TlsCreds *c, int scheme, const uint8_t *content, size_t cn, uint8_t *sig, size_t *sn);
static int tl_sign_cv(ATls *t, int scheme, uint8_t *sig, size_t *sn) {
    uint8_t content[200]; size_t cn = tl_cv_content(t, 1, content);   /* (the server signs "server") */
    return tl_sign_content(t->creds, scheme, content, cn, sig, sn);
}
static int tl_sign_content(const TlsCreds *c, int scheme, const uint8_t *content, size_t cn, uint8_t *sig, size_t *sn) {
    uint8_t h[64];
    if (scheme == 0x0403 || scheme == 0x0503) {
        int hid = scheme == 0x0403 ? 0 : 1;
        uint8_t r[48], s[48]; int B = c->curve ? 48 : 32;
        tl_hash_once(hid, content, cn, h);
        if (!tl_ecdsa_sign(c->curve, c->ecpriv, hid, h, tl_hash_len(hid), r, s)) return 0;
        tl_Buf b = {0};                                         /* SEQUENCE { INTEGER r, INTEGER s } */
        uint8_t *parts[2] = {r, s}; tl_Buf ints = {0};
        for (int k = 0; k < 2; k++) { const uint8_t *v = parts[k]; int l = B; while (l > 1 && !*v) { v++; l--; }
            tl_buf_u8(&ints, 2); tl_buf_u8(&ints, l + (v[0] >= 0x80)); if (v[0] >= 0x80) tl_buf_u8(&ints, 0); tl_buf_add(&ints, v, l); }
        tl_buf_u8(&b, 0x30); tl_buf_u8(&b, (int)ints.n); tl_buf_add(&b, ints.p, ints.n);
        memcpy(sig, b.p, b.n); *sn = b.n; free(b.p); free(ints.p);
        return 1;
    }
    int hid = scheme - 0x0804, L = tl_hash_len(hid);                  /* RSA-PSS, salt the hash's size */
    tl_hash_once(hid, content, cn, h);
    int bits = tl_bn_bits(c->rsa.n.d, (c->rsa.bytes + 3) / 4);
    size_t embits = bits - 1, emlen = (embits + 7) / 8, dbl = emlen - L - 1;
    uint8_t salt[64], m[8 + 128], H[64], db[520], mask[520], em[520];
    tls_random(salt, L);
    memset(m, 0, 8); memcpy(m + 8, h, L); memcpy(m + 8 + L, salt, L); tl_hash_once(hid, m, 8 + 2 * L, H);
    memset(db, 0, dbl); db[dbl - L - 1] = 1; memcpy(db + dbl - L, salt, L);
    tl_mgf1(hid, H, L, mask, dbl);
    for (size_t i = 0; i < dbl; i++) db[i] ^= mask[i];
    db[0] &= (uint8_t)(0xff >> (8 * emlen - embits));
    size_t off = (size_t)c->rsa.bytes - emlen;
    memset(em, 0, off); memcpy(em + off, db, dbl); memcpy(em + off + dbl, H, L); em[off + emlen - 1] = 0xbc;
    tl_rsa_private(&c->rsa, em, sig); *sn = (size_t)c->rsa.bytes;
    return 1;
}
static void tl_server_handle(ATls *t, int type, const uint8_t *m, size_t n, const uint8_t *whole, size_t wn) {
    if (t->state == tl_ST_S_WAIT_CH) {
        if (type != 1 || n < 40) { tls_fail(t, "TLS: no ClientHello"); return; }
        const uint8_t *p = m + 2 + 32, *end = m + n;
        size_t sl = *p++; if (sl > 32) { tls_fail(t, "TLS: a bad ClientHello"); return; }
        memcpy(t->session_id, p, sl); t->sid_len = sl; p += sl;
        size_t cl = (size_t)(p[0] << 8 | p[1]); const uint8_t *cs = p + 2; p += 2 + cl;
        int suite = 0;
        for (size_t i = 0; i + 1 < cl && !suite; i += 2) { int s = cs[i] << 8 | cs[i + 1]; if (s == 0x1301 || s == 0x1303 || s == 0x1302) suite = s; }
        p += 1 + *p;                                        /* compression */
        int v13 = 0, have_sig = 0, sigok_ec = 0, sigok_pss = 0; const uint8_t *share = NULL; int share_group = 0; size_t share_n = 0;
        const uint8_t *alpn = NULL; size_t alpn_n = 0; int groups_x = 0, groups_p = 0;
        if (p + 2 <= end) {
            const uint8_t *e = p + 2, *eend = p + 2 + (size_t)(p[0] << 8 | p[1]);
            if (eend > end) eend = end;
            while (e + 4 <= eend) {
                int et = e[0] << 8 | e[1]; size_t len = (size_t)(e[2] << 8 | e[3]); const uint8_t *v = e + 4;
                if (v + len > eend) break;
                if (et == 43) for (size_t i = 1; i + 1 < len; i += 2) if ((v[i] << 8 | v[i + 1]) == 0x0304) v13 = 1;
                if (et == 13) { have_sig = 1; for (size_t i = 2; i + 1 < len; i += 2) { int s = v[i] << 8 | v[i + 1];
                    if (s == (t->creds->curve ? 0x0503 : 0x0403)) sigok_ec = 1; if (s == 0x0804) sigok_pss = 1; } }
                if (et == 10) for (size_t i = 2; i + 1 < len; i += 2) { int g = v[i] << 8 | v[i + 1]; if (g == 0x1d) groups_x = 1; if (g == 0x17) groups_p = 1; }
                if (et == 51) { const uint8_t *k = v + 2, *kend = v + len;
                    while (k + 4 <= kend) { int g = k[0] << 8 | k[1]; size_t kl = (size_t)(k[2] << 8 | k[3]);
                        if ((g == 0x1d && kl == 32) || (g == 0x17 && kl == 65 && !share)) { if (!share || g == 0x1d) { share = k + 4; share_group = g; share_n = kl; } }
                        k += 4 + kl; } }
                if (et == 16) { alpn = v + 2; alpn_n = len >= 2 ? len - 2 : 0; }
                e = v + len;
            }
        }
        if (!v13) { tl_send_alert(t, 70); tls_fail(t, "TLS: the client does not speak TLS 1.3"); return; }
        if (!suite) { tl_send_alert(t, 40); tls_fail(t, "TLS: no common cipher suite"); return; }
        int scheme = t->creds->kind == 2 ? (sigok_ec ? (t->creds->curve ? 0x0503 : 0x0403) : 0) : (sigok_pss ? 0x0804 : 0);
        if (!have_sig || !scheme) { tl_send_alert(t, 40); tls_fail(t, "TLS: no common signature scheme"); return; }
        t->suite = suite; t->hid = suite == 0x1302 ? 1 : 0;
        if (!share) {                                       /* HelloRetryRequest for a group it offered */
            if (t->hrr || (!groups_x && !groups_p)) { tl_send_alert(t, 40); tls_fail(t, "TLS: no common group"); return; }
            t->hrr = 1;
            uint8_t h1[64], msg[68]; tl_hash_once(t->hid, whole, wn, h1);
            tl_hash_init(&t->th, t->hid);
            msg[0] = 254; msg[1] = 0; msg[2] = 0; msg[3] = (uint8_t)tl_hash_len(t->hid); memcpy(msg + 4, h1, tl_hash_len(t->hid));
            tl_hash_update(&t->th, msg, 4 + tl_hash_len(t->hid));
            tl_Buf b = {0}; size_t at, ext, len_at;
            tl_buf_u8(&b, 2); len_at = b.n; tl_buf_u24(&b, 0); tl_buf_u16(&b, 0x0303); tl_buf_add(&b, tl_HRR_RANDOM, 32);
            tl_buf_u8(&b, (int)t->sid_len); tl_buf_add(&b, t->session_id, t->sid_len); tl_buf_u16(&b, suite); tl_buf_u8(&b, 0);
            ext = b.n; tl_buf_u16(&b, 0);
            tl_ext_begin(&b, 43, &at); tl_buf_u16(&b, 0x0304); tl_ext_end(&b, at);
            tl_ext_begin(&b, 51, &at); tl_buf_u16(&b, groups_x ? 0x1d : 0x17); tl_ext_end(&b, at);
            tl_buf_put16_at(&b, ext, b.n - ext - 2); tl_buf_put24_at(&b, len_at, b.n - len_at - 3);
            tl_send_hs(t, b.p, b.n); free(b.p);
            uint8_t c = 1; tl_send_record(t, 20, &c, 1); t->ccs_sent = 1;
            return;
        }
        if (!t->hrr) tl_hash_init(&t->th, t->hid);
        tl_hash_update(&t->th, whole, wn);
        /* ALPN: h2 when offered (and not turned off), else http/1.1 */
        if (alpn) {
            const char *pick = NULL;
            for (size_t i = 0; i < alpn_n; ) { size_t l = alpn[i]; if (i + 1 + l > alpn_n) break;
                if (l == 2 && !memcmp(alpn + i + 1, "h2", 2) && !getenv("APSI_NO_HTTP2")) { pick = "h2"; break; }
                if (l == 8 && !memcmp(alpn + i + 1, "http/1.1", 8)) pick = "http/1.1";
                i += 1 + l; }
            if (pick) snprintf(t->alpn, sizeof t->alpn, "%s", pick);
        }
        uint8_t shared[32], pub[65]; size_t pubn;
        if (share_group == 0x1d) {
            tls_random(t->xpriv, 32); tl_x25519_base(pub, t->xpriv); pubn = 32; tl_x25519(shared, t->xpriv, share);
        } else {
            do tls_random(t->ppriv, 32); while (!(t->ppriv[0] | t->ppriv[1]));
            t->ppriv[0] &= 0x7f; tl_ec_public(0, t->ppriv, pub); pubn = 65;
            if (!tl_ecdh(0, t->ppriv, share, share_n, shared)) { tl_send_alert(t, 47); tls_fail(t, "TLS: a bad key share"); return; }
        }
        tl_Buf b = {0}; size_t at, ext, len_at; uint8_t rnd[32]; tls_random(rnd, 32);
        tl_buf_u8(&b, 2); len_at = b.n; tl_buf_u24(&b, 0); tl_buf_u16(&b, 0x0303); tl_buf_add(&b, rnd, 32);
        tl_buf_u8(&b, (int)t->sid_len); tl_buf_add(&b, t->session_id, t->sid_len); tl_buf_u16(&b, suite); tl_buf_u8(&b, 0);
        ext = b.n; tl_buf_u16(&b, 0);
        tl_ext_begin(&b, 43, &at); tl_buf_u16(&b, 0x0304); tl_ext_end(&b, at);
        tl_ext_begin(&b, 51, &at); tl_buf_u16(&b, share_group); tl_buf_u16(&b, (int)pubn); tl_buf_add(&b, pub, pubn); tl_ext_end(&b, at);
        tl_buf_put16_at(&b, ext, b.n - ext - 2); tl_buf_put24_at(&b, len_at, b.n - len_at - 3);
        tl_send_hs(t, b.p, b.n); b.n = 0;
        if (!t->ccs_sent) { uint8_t c = 1; tl_send_record(t, 20, &c, 1); t->ccs_sent = 1; }
        tl_key_schedule_hs(t, shared, 32);
        tl_set_keys(t, &t->wr, t->s_hs); tl_set_keys(t, &t->rd, t->c_hs);
        /* EncryptedExtensions */
        tl_buf_u8(&b, 8); len_at = b.n; tl_buf_u24(&b, 0); ext = b.n; tl_buf_u16(&b, 0);
        if (t->alpn[0]) { size_t l = strlen(t->alpn); tl_ext_begin(&b, 16, &at); tl_buf_u16(&b, (int)l + 1); tl_buf_u8(&b, (int)l); tl_buf_add(&b, t->alpn, l); tl_ext_end(&b, at); }
        tl_buf_put16_at(&b, ext, b.n - ext - 2); tl_buf_put24_at(&b, len_at, b.n - len_at - 3);
        tl_send_hs(t, b.p, b.n); b.n = 0;
        /* Certificate */
        tl_buf_u8(&b, 11); len_at = b.n; tl_buf_u24(&b, 0); tl_buf_u8(&b, 0); size_t list_at = b.n; tl_buf_u24(&b, 0);
        for (int i = 0; i < t->creds->n; i++) { tl_buf_u24(&b, t->creds->lens[i]); tl_buf_add(&b, t->creds->certs[i], t->creds->lens[i]); tl_buf_u16(&b, 0); }
        tl_buf_put24_at(&b, list_at, b.n - list_at - 3); tl_buf_put24_at(&b, len_at, b.n - len_at - 3);
        tl_send_hs(t, b.p, b.n); b.n = 0;
        /* CertificateVerify */
        uint8_t sig[520]; size_t sn;
        if (!tl_sign_cv(t, scheme, sig, &sn)) { tls_fail(t, "TLS: cannot sign"); free(b.p); return; }
        tl_buf_u8(&b, 15); tl_buf_u24(&b, 4 + sn); tl_buf_u16(&b, scheme); tl_buf_u16(&b, (int)sn); tl_buf_add(&b, sig, sn);
        tl_send_hs(t, b.p, b.n); b.n = 0;
        /* Finished */
        int L = tl_hash_len(t->hid);
        uint8_t fin[4 + 64]; fin[0] = 20; fin[1] = 0; fin[2] = 0; fin[3] = (uint8_t)L;
        tl_finished_mac(t, t->s_hs, fin + 4);
        tl_send_hs(t, fin, 4 + L);
        free(b.p);
        tl_key_schedule_ap(t);                                  /* (the transcript up to the server's Finished) */
        tl_set_keys(t, &t->wr, t->s_ap);
        t->state = tl_ST_S_WAIT_FIN;
        return;
    }
    if (t->state == tl_ST_S_WAIT_FIN) {
        uint8_t mac[64]; int L = tl_hash_len(t->hid);
        if (type != 20 || n != (size_t)L) { tl_send_alert(t, 10); tls_fail(t, "TLS: no client Finished"); return; }
        tl_finished_mac(t, t->c_hs, mac);
        uint8_t dd = 0; for (int i = 0; i < L; i++) dd |= mac[i] ^ m[i];
        if (dd) { tl_send_alert(t, 51); tls_fail(t, "TLS: the client's Finished does not match"); return; }
        tl_hash_update(&t->th, whole, wn);
        tl_set_keys(t, &t->rd, t->c_ap);
        t->state = ST_OPEN;
        return;
    }
    if (t->state == ST_OPEN) {
        if (type == 24) {
            uint8_t next[64]; int L = tl_hash_len(t->hid);
            tl_expand_label(t->hid, t->c_ap, "traffic upd", NULL, 0, next, L); memcpy(t->c_ap, next, L); tl_set_keys(t, &t->rd, t->c_ap);
            if (n >= 1 && m[0] == 1) { uint8_t ku[5] = {24, 0, 0, 1, 0}; tl_send_record(t, 22, ku, 5);
                tl_expand_label(t->hid, t->s_ap, "traffic upd", NULL, 0, next, L); memcpy(t->s_ap, next, L); tl_set_keys(t, &t->wr, t->s_ap); }
            return;
        }
        tl_send_alert(t, 10); tls_fail(t, "TLS: an unexpected handshake message");
    }
}

/* ---- records in */
static void tl_handle_plain(ATls *t, int type, const uint8_t *p, size_t n) {
    if (type == 21) {
        if (n >= 2 && p[1] == 0) { t->peer_closed = 1; if (t->state == ST_OPEN) t->state = ST_CLOSED; return; }
        char m[96]; snprintf(m, sizeof m, "TLS: the peer sent alert %d", n >= 2 ? p[1] : -1); tls_fail(t, m); return;
    }
    if (type == 23) {
        if (t->state != ST_OPEN && t->state != ST_CLOSED) { tls_fail(t, "TLS: data before the handshake ended"); return; }
        tl_buf_add(&t->plain, p, n); return;
    }
    if (type == 20) return;                                  /* change_cipher_spec: ignored */
    if (type != 22) { tls_fail(t, "TLS: an unknown record type"); return; }
    tl_buf_add(&t->hs, p, n);
    while (t->state != ST_ERROR && t->hs.n >= 4) {
        size_t len = (size_t)(t->hs.p[1] << 16 | t->hs.p[2] << 8 | t->hs.p[3]);
        if (len > 1 << 17) { tls_fail(t, "TLS: a handshake message too long"); return; }
        if (t->hs.n < 4 + len) break;
        int mt = t->hs.p[0];
        uint8_t *msg = malloc(4 + len); memcpy(msg, t->hs.p, 4 + len);
        tl_buf_drop(&t->hs, 4 + len);
        if (t->server) tl_server_handle(t, mt, msg + 4, len, msg, 4 + len);
        else tl_client_handle(t, mt, msg + 4, len, msg, 4 + len);
        free(msg);
    }
}
static void tl_process_in(ATls *t) {
    while (t->state != ST_ERROR && t->in.n >= 5) {
        int type = t->in.p[0]; size_t len = (size_t)(t->in.p[3] << 8 | t->in.p[4]);
        if (len > 16384 + 256) { tls_fail(t, "TLS: a record too long"); return; }
        if (t->in.n < 5 + len) return;
        const uint8_t *body = t->in.p + 5;
        if (t->rd.on && type == 23) {
            if (len < 17) { tls_fail(t, "TLS: a short record"); return; }
            uint8_t *pt = malloc(len), nonce[12];
            tl_nonce_for(&t->rd, nonce);
            int ok = t->rd.suite == 0x1303 ? tl_chachapoly_crypt(t->rd.key, nonce, t->in.p, 5, body, len - 16, pt, (uint8_t *)body + len - 16, 0)
                                           : tl_gcm_crypt(&t->rd.gcm, nonce, t->in.p, 5, body, len - 16, pt, (uint8_t *)body + len - 16, 0);
            t->rd.seq++;
            if (!ok) { free(pt); tl_send_alert(t, 20); tls_fail(t, "TLS: a record failed its integrity check"); return; }
            size_t k = len - 16;
            while (k && !pt[k - 1]) k--;                      /* (padding) */
            if (!k) { free(pt); tls_fail(t, "TLS: a record with no type"); return; }
            int inner = pt[k - 1];
            tl_buf_drop(&t->in, 5 + len);
            tl_handle_plain(t, inner, pt, k - 1);
            free(pt);
        } else {
            uint8_t *copy = malloc(len + 1); memcpy(copy, body, len);
            tl_buf_drop(&t->in, 5 + len);
            if (t->rd.on && type != 20 && type != 21) { char m[80]; snprintf(m, sizeof m, "TLS: a plaintext record (type %d) after the keys", type); free(copy); tls_fail(t, m); return; }
            tl_handle_plain(t, type, copy, len);
            free(copy);
        }
    }
}

/* ---------------------------------------------------------------------------------------------- the interface */
static ATls *atls_client(const char *host, int verify, const char *alpn) {
    ATls *t = calloc(1, sizeof(ATls));
    snprintf(t->host, sizeof t->host, "%s", host ? host : "");
    t->verify = verify; t->alpn_offer = alpn; t->group = 0x001d;
    tl_hash_init(&t->th, 0);
    tl_client_hello(t);
    t->state = tl_ST_WAIT_SH;
    return t;
}
static ATls *atls_server(const TlsCreds *c) {
    ATls *t = calloc(1, sizeof(ATls));
    t->server = 1; t->creds = c; t->state = tl_ST_S_WAIT_CH;
    tl_hash_init(&t->th, 0);
    return t;
}
/* network bytes in */
static void atls_feed(ATls *t, const uint8_t *p, size_t n) {
    if (t->state == ST_ERROR) return;
    tl_buf_add(&t->in, p, n);
    tl_process_in(t);
}
static int atls_write(ATls *t, const void *p, size_t n) {
    if (t->state != ST_OPEN) return -1;
    tl_send_record(t, 23, p, n);
    return (int)n;
}
static size_t atls_read(ATls *t, void *p, size_t cap) {
    size_t k = t->plain.n < cap ? t->plain.n : cap;
    memcpy(p, t->plain.p, k); tl_buf_drop(&t->plain, k);
    return k;
}
static void atls_close(ATls *t) { if (t->state == ST_OPEN && t->wr.on) tl_send_alert(t, 0); }
static void atls_free(ATls *t) {
    if (!t) return;
    free(t->in.p); free(t->out.p); free(t->plain.p); free(t->hs.p); free(t->ch.p);
    for (int i = 0; i < t->nchain; i++) free(t->chain_der[i]);
    memset(t, 0, sizeof *t); free(t);
}

/* ---- the server's credentials from PEM files */
typedef struct { TlsCreds *c; } tl_CredLoad;
static void tl_cred_cert(const uint8_t *der, size_t n, void *arg) {
    TlsCreds *c = arg;
    c->certs = realloc(c->certs, sizeof(uint8_t *) * (c->n + 1)); c->lens = realloc(c->lens, sizeof(size_t) * (c->n + 1));
    c->certs[c->n] = malloc(n); memcpy(c->certs[c->n], der, n); c->lens[c->n] = n; c->n++;
}
static int tl_der_int_into(tl_Der *d, tl_Bn *b) {
    tl_Der v; if (!tl_der_expect(d, 0x02, &v)) return 0;
    while (v.n > 1 && !*v.p) { v.p++; v.n--; }
    if (v.n > 4 * (tl_BN_MAX - 2)) return 0;
    tl_bn_from_bytes(b, v.p, v.n, (int)(v.n + 3) / 4);
    return 1;
}
static int tl_rsa_priv_parse(tl_Der seq, tl_RsaKey *k) {          /* PKCS#1 RSAPrivateKey */
    tl_Der v; tl_Bn ver;
    if (!tl_der_int_into(&seq, &ver)) return 0;
    tl_Der nn = seq; if (!tl_der_expect(&nn, 0x02, &v)) return 0;
    while (v.n && !*v.p) { v.p++; v.n--; }
    k->bytes = (int)v.n;
    if (!tl_der_int_into(&seq, &k->n) || !tl_der_int_into(&seq, &k->e) || !tl_der_int_into(&seq, &k->d) || !tl_der_int_into(&seq, &k->p) ||
        !tl_der_int_into(&seq, &k->q) || !tl_der_int_into(&seq, &k->dp) || !tl_der_int_into(&seq, &k->dq) || !tl_der_int_into(&seq, &k->qinv)) return 0;
    k->n.n = (k->bytes + 3) / 4;
    /* the primes' limb counts: their real width */
    k->p.n = (tl_bn_bits(k->p.d, tl_BN_MAX) + 31) / 32; k->q.n = (tl_bn_bits(k->q.d, tl_BN_MAX) + 31) / 32;
    k->priv = 1;
    return 1;
}
typedef struct { TlsCreds *c; int ok; } tl_KeyLoad;
static void tl_ec_priv_parse(tl_Der seq, TlsCreds *c, int curve_hint) {   /* SEC1 ECPrivateKey */
    tl_Der v, k; tl_Bn ver; int tag;
    if (!tl_der_int_into(&seq, &ver) || !tl_der_expect(&seq, 0x04, &k)) return;
    int curve = curve_hint;
    while (seq.n && tl_der_next(&seq, &tag, &v)) {
        if (tag == 0xa0) { tl_Der o; if (tl_der_expect(&v, 0x06, &o)) curve = tl_oid_is(o, tl_OID_P384, sizeof tl_OID_P384) ? 1 : tl_oid_is(o, tl_OID_P256, sizeof tl_OID_P256) ? 0 : -1; }
    }
    if (curve < 0) return;
    int B = curve ? 48 : 32;
    if (k.n > (size_t)B) return;
    memset(c->ecpriv, 0, sizeof c->ecpriv); memcpy(c->ecpriv + (B - k.n), k.p, k.n);
    c->curve = curve; c->kind = 2;
}
static void tl_key_pkcs8(const uint8_t *der, size_t n, void *arg) {
    tl_KeyLoad *L = arg; tl_Der d = {der, n}, seq, alg, oid, key; tl_Bn ver;
    if (!tl_der_expect(&d, 0x30, &seq) || !tl_der_int_into(&seq, &ver) || !tl_der_expect(&seq, 0x30, &alg) || !tl_der_expect(&alg, 0x06, &oid) ||
        !tl_der_expect(&seq, 0x04, &key)) return;
    tl_Der inner;
    if (tl_oid_is(oid, tl_OID_RSA, sizeof tl_OID_RSA)) { if (tl_der_expect(&key, 0x30, &inner) && tl_rsa_priv_parse(inner, &L->c->rsa)) { L->c->kind = 1; L->ok = 1; } }
    else if (tl_oid_is(oid, tl_OID_EC, sizeof tl_OID_EC)) {
        tl_Der cur; int hint = 0; if (tl_der_expect(&alg, 0x06, &cur)) hint = tl_oid_is(cur, tl_OID_P384, sizeof tl_OID_P384) ? 1 : tl_oid_is(cur, tl_OID_P256, sizeof tl_OID_P256) ? 0 : -1;
        if (hint >= 0 && tl_der_expect(&key, 0x30, &inner)) { tl_ec_priv_parse(inner, L->c, hint); L->ok = L->c->kind == 2; }
    }
}
static void tl_key_rsa(const uint8_t *der, size_t n, void *arg) { tl_KeyLoad *L = arg; tl_Der d = {der, n}, seq; if (tl_der_expect(&d, 0x30, &seq) && tl_rsa_priv_parse(seq, &L->c->rsa)) { L->c->kind = 1; L->ok = 1; } }
static void tl_key_ec(const uint8_t *der, size_t n, void *arg) { tl_KeyLoad *L = arg; tl_Der d = {der, n}, seq; if (tl_der_expect(&d, 0x30, &seq)) { tl_ec_priv_parse(seq, L->c, 0); L->ok = L->c->kind == 2; } }
static TlsCreds *tls_load_creds(const char *cert, const char *key, char *err, size_t errn) {
    size_t n; char *t = tl_read_file(cert, &n);
    if (!t) { snprintf(err, errn, "TLS: cannot read the certificate %s", cert); return NULL; }
    TlsCreds *c = calloc(1, sizeof(TlsCreds));
    tl_pem_each(t, n, "CERTIFICATE", tl_cred_cert, c); free(t);
    if (!c->n) { snprintf(err, errn, "TLS: no certificate in %s", cert); free(c); return NULL; }
    t = tl_read_file(key, &n);
    if (!t) { snprintf(err, errn, "TLS: cannot read the private key %s", key); return NULL; }
    tl_KeyLoad L = {c, 0};
    tl_pem_each(t, n, "PRIVATE KEY", tl_key_pkcs8, &L);
    if (!L.ok) tl_pem_each(t, n, "RSA PRIVATE KEY", tl_key_rsa, &L);
    if (!L.ok) tl_pem_each(t, n, "EC PRIVATE KEY", tl_key_ec, &L);
    free(t);
    if (!L.ok) { snprintf(err, errn, "TLS: the private key in %s is not RSA or an EC key on P-256 / P-384", key); return NULL; }
    /* the key must match the certificate */
    tl_Cert leaf; tl_PubKey pk;
    if (!tl_cert_parse(c->certs[0], c->lens[0], &leaf) || !tl_spki_parse(leaf.spki, &pk) || pk.kind != c->kind) { snprintf(err, errn, "TLS: the private key does not match the certificate"); return NULL; }
    if (pk.kind == 1 && (pk.rsa.bytes != c->rsa.bytes || memcmp(pk.rsa.n.d, c->rsa.n.d, 4 * ((c->rsa.bytes + 3) / 4)))) { snprintf(err, errn, "TLS: the private key does not match the certificate"); return NULL; }
    if (pk.kind == 2) { uint8_t pub[97]; tl_ec_public(c->curve, c->ecpriv, pub);
        if (pk.curve != c->curve || pk.ptlen != (size_t)(1 + 2 * (c->curve ? 48 : 32)) || memcmp(pub, pk.pt, pk.ptlen)) { snprintf(err, errn, "TLS: the private key does not match the certificate"); return NULL; } }
    return c;
}
