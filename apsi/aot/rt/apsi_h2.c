/* HTTP/2 for the native server (RFC 9113, HPACK RFC 7541): cleartext with prior knowledge (h2c) and over TLS
   (ALPN "h2"). Included by apsi_lib.c after the HTTP/1.1 server; the program's handler is the same: a request dict
   (version "HTTP/2", ":authority" as host) in, (status, headers, body) out. Streams are answered when their
   request ends; flow control is honoured both ways (the window the client grants, WINDOW_UPDATE for what we read).
   Not here: server push, priorities (ignored, as RFC 9113 allows), WebSocket over HTTP/2 (RFC 8441). */
/* RFC 7541 Appendix B: the HPACK Huffman code of each byte (and EOS, 256) as (code, bits) */
static const struct { uint32_t code; uint8_t bits; } h2_huff[257] = {
    {0x1ff8u,13}, {0x7fffd8u,23}, {0xfffffe2u,28}, {0xfffffe3u,28}, {0xfffffe4u,28}, {0xfffffe5u,28}, {0xfffffe6u,28}, {0xfffffe7u,28},
    {0xfffffe8u,28}, {0xffffeau,24}, {0x3ffffffcu,30}, {0xfffffe9u,28}, {0xfffffeau,28}, {0x3ffffffdu,30}, {0xfffffebu,28}, {0xfffffecu,28},
    {0xfffffedu,28}, {0xfffffeeu,28}, {0xfffffefu,28}, {0xffffff0u,28}, {0xffffff1u,28}, {0xffffff2u,28}, {0x3ffffffeu,30}, {0xffffff3u,28},
    {0xffffff4u,28}, {0xffffff5u,28}, {0xffffff6u,28}, {0xffffff7u,28}, {0xffffff8u,28}, {0xffffff9u,28}, {0xffffffau,28}, {0xffffffbu,28},
    {0x14u,6}, {0x3f8u,10}, {0x3f9u,10}, {0xffau,12}, {0x1ff9u,13}, {0x15u,6}, {0xf8u,8}, {0x7fau,11},
    {0x3fau,10}, {0x3fbu,10}, {0xf9u,8}, {0x7fbu,11}, {0xfau,8}, {0x16u,6}, {0x17u,6}, {0x18u,6},
    {0x0u,5}, {0x1u,5}, {0x2u,5}, {0x19u,6}, {0x1au,6}, {0x1bu,6}, {0x1cu,6}, {0x1du,6},
    {0x1eu,6}, {0x1fu,6}, {0x5cu,7}, {0xfbu,8}, {0x7ffcu,15}, {0x20u,6}, {0xffbu,12}, {0x3fcu,10},
    {0x1ffau,13}, {0x21u,6}, {0x5du,7}, {0x5eu,7}, {0x5fu,7}, {0x60u,7}, {0x61u,7}, {0x62u,7},
    {0x63u,7}, {0x64u,7}, {0x65u,7}, {0x66u,7}, {0x67u,7}, {0x68u,7}, {0x69u,7}, {0x6au,7},
    {0x6bu,7}, {0x6cu,7}, {0x6du,7}, {0x6eu,7}, {0x6fu,7}, {0x70u,7}, {0x71u,7}, {0x72u,7},
    {0xfcu,8}, {0x73u,7}, {0xfdu,8}, {0x1ffbu,13}, {0x7fff0u,19}, {0x1ffcu,13}, {0x3ffcu,14}, {0x22u,6},
    {0x7ffdu,15}, {0x3u,5}, {0x23u,6}, {0x4u,5}, {0x24u,6}, {0x5u,5}, {0x25u,6}, {0x26u,6},
    {0x27u,6}, {0x6u,5}, {0x74u,7}, {0x75u,7}, {0x28u,6}, {0x29u,6}, {0x2au,6}, {0x7u,5},
    {0x2bu,6}, {0x76u,7}, {0x2cu,6}, {0x8u,5}, {0x9u,5}, {0x2du,6}, {0x77u,7}, {0x78u,7},
    {0x79u,7}, {0x7au,7}, {0x7bu,7}, {0x7ffeu,15}, {0x7fcu,11}, {0x3ffdu,14}, {0x1ffdu,13}, {0xffffffcu,28},
    {0xfffe6u,20}, {0x3fffd2u,22}, {0xfffe7u,20}, {0xfffe8u,20}, {0x3fffd3u,22}, {0x3fffd4u,22}, {0x3fffd5u,22}, {0x7fffd9u,23},
    {0x3fffd6u,22}, {0x7fffdau,23}, {0x7fffdbu,23}, {0x7fffdcu,23}, {0x7fffddu,23}, {0x7fffdeu,23}, {0xffffebu,24}, {0x7fffdfu,23},
    {0xffffecu,24}, {0xffffedu,24}, {0x3fffd7u,22}, {0x7fffe0u,23}, {0xffffeeu,24}, {0x7fffe1u,23}, {0x7fffe2u,23}, {0x7fffe3u,23},
    {0x7fffe4u,23}, {0x1fffdcu,21}, {0x3fffd8u,22}, {0x7fffe5u,23}, {0x3fffd9u,22}, {0x7fffe6u,23}, {0x7fffe7u,23}, {0xffffefu,24},
    {0x3fffdau,22}, {0x1fffddu,21}, {0xfffe9u,20}, {0x3fffdbu,22}, {0x3fffdcu,22}, {0x7fffe8u,23}, {0x7fffe9u,23}, {0x1fffdeu,21},
    {0x7fffeau,23}, {0x3fffddu,22}, {0x3fffdeu,22}, {0xfffff0u,24}, {0x1fffdfu,21}, {0x3fffdfu,22}, {0x7fffebu,23}, {0x7fffecu,23},
    {0x1fffe0u,21}, {0x1fffe1u,21}, {0x3fffe0u,22}, {0x1fffe2u,21}, {0x7fffedu,23}, {0x3fffe1u,22}, {0x7fffeeu,23}, {0x7fffefu,23},
    {0xfffeau,20}, {0x3fffe2u,22}, {0x3fffe3u,22}, {0x3fffe4u,22}, {0x7ffff0u,23}, {0x3fffe5u,22}, {0x3fffe6u,22}, {0x7ffff1u,23},
    {0x3ffffe0u,26}, {0x3ffffe1u,26}, {0xfffebu,20}, {0x7fff1u,19}, {0x3fffe7u,22}, {0x7ffff2u,23}, {0x3fffe8u,22}, {0x1ffffecu,25},
    {0x3ffffe2u,26}, {0x3ffffe3u,26}, {0x3ffffe4u,26}, {0x7ffffdeu,27}, {0x7ffffdfu,27}, {0x3ffffe5u,26}, {0xfffff1u,24}, {0x1ffffedu,25},
    {0x7fff2u,19}, {0x1fffe3u,21}, {0x3ffffe6u,26}, {0x7ffffe0u,27}, {0x7ffffe1u,27}, {0x3ffffe7u,26}, {0x7ffffe2u,27}, {0xfffff2u,24},
    {0x1fffe4u,21}, {0x1fffe5u,21}, {0x3ffffe8u,26}, {0x3ffffe9u,26}, {0xffffffdu,28}, {0x7ffffe3u,27}, {0x7ffffe4u,27}, {0x7ffffe5u,27},
    {0xfffecu,20}, {0xfffff3u,24}, {0xfffedu,20}, {0x1fffe6u,21}, {0x3fffe9u,22}, {0x1fffe7u,21}, {0x1fffe8u,21}, {0x7ffff3u,23},
    {0x3fffeau,22}, {0x3fffebu,22}, {0x1ffffeeu,25}, {0x1ffffefu,25}, {0xfffff4u,24}, {0xfffff5u,24}, {0x3ffffeau,26}, {0x7ffff4u,23},
    {0x3ffffebu,26}, {0x7ffffe6u,27}, {0x3ffffecu,26}, {0x3ffffedu,26}, {0x7ffffe7u,27}, {0x7ffffe8u,27}, {0x7ffffe9u,27}, {0x7ffffeau,27},
    {0x7ffffebu,27}, {0xffffffeu,28}, {0x7ffffecu,27}, {0x7ffffedu,27}, {0x7ffffeeu,27}, {0x7ffffefu,27}, {0x7fffff0u,27}, {0x3ffffeeu,26},
    {0x3fffffffu,30},
};
typedef struct { int16_t kid[2]; int16_t sym; } H2Node;
static H2Node h2_tree[600]; static int h2_ntree = 0;
static void h2_tree_build(void) {
    if (h2_ntree) return;
    h2_ntree = 1; h2_tree[0].kid[0] = h2_tree[0].kid[1] = -1; h2_tree[0].sym = -1;
    for (int s = 0; s < 257; s++) {
        int n = 0;
        for (int b = h2_huff[s].bits - 1; b >= 0; b--) {
            int bit = (h2_huff[s].code >> b) & 1;
            if (h2_tree[n].kid[bit] < 0) { int m = h2_ntree++; h2_tree[m].kid[0] = h2_tree[m].kid[1] = -1; h2_tree[m].sym = -1; h2_tree[n].kid[bit] = (int16_t)m; }
            n = h2_tree[n].kid[bit];
        }
        h2_tree[n].sym = (int16_t)s;
    }
}
/* Huffman-decoded bytes of p[0..n) into out (cap); the length, or -1 when malformed */
static long h2_unhuff(const unsigned char *p, size_t n, char *out, size_t cap) {
    h2_tree_build();
    int node = 0, depth = 0, ones = 1; size_t k = 0;
    for (size_t i = 0; i < n; i++) for (int b = 7; b >= 0; b--) {
        int bit = (p[i] >> b) & 1;
        node = h2_tree[node].kid[bit]; depth++; ones &= bit;
        if (node < 0) return -1;
        if (h2_tree[node].sym >= 0) {
            if (h2_tree[node].sym == 256 || k >= cap) return -1;
            out[k++] = (char)h2_tree[node].sym; node = 0; depth = 0; ones = 1;
        }
    }
    if (depth > 7 || !ones) return -1;                              /* padding: at most 7 one bits */
    return (long)k;
}
static const char *h2_static[62][2] = {{"", ""},
    {":authority", ""}, {":method", "GET"}, {":method", "POST"}, {":path", "/"}, {":path", "/index.html"}, {":scheme", "http"},
    {":scheme", "https"}, {":status", "200"}, {":status", "204"}, {":status", "206"}, {":status", "304"}, {":status", "400"},
    {":status", "404"}, {":status", "500"}, {"accept-charset", ""}, {"accept-encoding", "gzip, deflate"}, {"accept-language", ""},
    {"accept-ranges", ""}, {"accept", ""}, {"access-control-allow-origin", ""}, {"age", ""}, {"allow", ""}, {"authorization", ""},
    {"cache-control", ""}, {"content-disposition", ""}, {"content-encoding", ""}, {"content-language", ""}, {"content-length", ""},
    {"content-location", ""}, {"content-range", ""}, {"content-type", ""}, {"cookie", ""}, {"date", ""}, {"etag", ""}, {"expect", ""},
    {"expires", ""}, {"from", ""}, {"host", ""}, {"if-match", ""}, {"if-modified-since", ""}, {"if-none-match", ""}, {"if-range", ""},
    {"if-unmodified-since", ""}, {"last-modified", ""}, {"link", ""}, {"location", ""}, {"max-forwards", ""}, {"proxy-authenticate", ""},
    {"proxy-authorization", ""}, {"range", ""}, {"referer", ""}, {"refresh", ""}, {"retry-after", ""}, {"server", ""}, {"set-cookie", ""},
    {"strict-transport-security", ""}, {"transfer-encoding", ""}, {"user-agent", ""}, {"vary", ""}, {"via", ""}, {"www-authenticate", ""}};
typedef struct { char *name, *value; size_t size; } H2Ent;
typedef struct {
    int32_t id; int open, ended; char *hb; size_t hbl; char *body; size_t bodyl; int64_t window;
    char *out; size_t outl, outpos; int out_end; AV req;
} H2Stream;
typedef struct {
    H2Ent *dyn; int ndyn; size_t dynsize, dynmax;                  /* the decoder's dynamic table (newest first) */
    H2Stream *st; int nst; int32_t last_id, cont_id;
    int64_t conn_window, init_window; uint32_t max_frame; int goaway;
    double win_t0; int64_t win_ctl, win_rst, win_empty;            /* abuse counters of the current second */
} H2;
/* Limits against the known HTTP/2 floods, per connection and second: frames that cost the server work but carry no
   request (SETTINGS, PING, PRIORITY, WINDOW_UPDATE: CVE-2019-9512/9515), streams opened and reset at once ("rapid
   reset", CVE-2023-44487), empty DATA / HEADERS frames (CVE-2019-9518). Past one, GOAWAY with ENHANCE_YOUR_CALM. */
#define H2_MAX_CTL_PER_S 1000
#define H2_MAX_RST_PER_S 200
#define H2_MAX_EMPTY_PER_S 1000
#define H2_MAX_BACKLOG (8 << 20)                                   /* answers queued but not read by the client */
static void h2_dyn_evict(H2 *h) {
    while (h->ndyn && h->dynsize > h->dynmax) { H2Ent *e = &h->dyn[--h->ndyn]; h->dynsize -= e->size; free(e->name); free(e->value); }
}
static void h2_dyn_add(H2 *h, const char *n, size_t nl, const char *v, size_t vl) {
    size_t sz = nl + vl + 32;
    if (sz > h->dynmax) { while (h->ndyn) { H2Ent *e = &h->dyn[--h->ndyn]; free(e->name); free(e->value); } h->dynsize = 0; return; }
    h->dynsize += sz; h2_dyn_evict(h);
    h->dyn = (H2Ent *)realloc(h->dyn, sizeof(H2Ent) * (size_t)(h->ndyn + 1));
    memmove(h->dyn + 1, h->dyn, sizeof(H2Ent) * (size_t)h->ndyn);
    h->dyn[0].name = (char *)malloc(nl + 1); memcpy(h->dyn[0].name, n, nl); h->dyn[0].name[nl] = 0;
    h->dyn[0].value = (char *)malloc(vl + 1); memcpy(h->dyn[0].value, v, vl); h->dyn[0].value[vl] = 0;
    h->dyn[0].size = sz; h->ndyn++;
}
static int h2_int(const unsigned char **p, const unsigned char *e, int prefix, uint64_t *out) {
    if (*p >= e) return 0;
    uint64_t mask = (1u << prefix) - 1, v = **p & mask; (*p)++;
    if (v < mask) { *out = v; return 1; }
    int m = 0;
    for (;;) { if (*p >= e || m > 56) return 0; unsigned char b = **p; (*p)++; v += (uint64_t)(b & 127) << m; m += 7; if (!(b & 128)) break; }
    *out = v; return 1;
}
static int h2_str(const unsigned char **p, const unsigned char *e, char *buf, size_t cap, size_t *len) {
    if (*p >= e) return 0;
    int huff = **p & 0x80; uint64_t n;
    if (!h2_int(p, e, 7, &n) || n > (uint64_t)(e - *p)) return 0;
    if (huff) { long k = h2_unhuff(*p, (size_t)n, buf, cap); if (k < 0) return 0; *len = (size_t)k; }
    else { if (n > cap) return 0; memcpy(buf, *p, (size_t)n); *len = (size_t)n; }
    *p += n; return 1;
}
static int h2_lookup(H2 *h, uint64_t i, const char **n, const char **v) {
    if (i >= 1 && i <= 61) { *n = h2_static[i][0]; *v = h2_static[i][1]; return 1; }
    if (i >= 62 && i - 62 < (uint64_t)h->ndyn) { *n = h->dyn[i - 62].name; *v = h->dyn[i - 62].value; return 1; }
    return 0;
}
/* the header block of a request as a headers dict, the pseudo headers in method/path/authority; 0: malformed */
static int h2_headers(H2 *h, const unsigned char *p, size_t n, AV hd, char *method, char *path, size_t pathcap, char *auth) {
    const unsigned char *e = p + n; static char nb[16384], vb[65536]; int count = 0, regular = 0;
    method[0] = path[0] = auth[0] = 0;
    while (p < e) {
        const char *nm = NULL, *vl = NULL; size_t nl = 0, vll = 0; int add = 0;
        if (*p & 0x80) { uint64_t i; if (!h2_int(&p, e, 7, &i) || !h2_lookup(h, i, &nm, &vl)) return 0; nl = strlen(nm); vll = strlen(vl); }
        else if ((*p & 0xe0) == 0x20) { uint64_t sz; if (!h2_int(&p, e, 5, &sz) || sz > 65536) return 0; h->dynmax = (size_t)sz; h2_dyn_evict(h); continue; }
        else {
            int prefix = (*p & 0xc0) == 0x40 ? 6 : 4; add = prefix == 6; uint64_t i;
            if (!h2_int(&p, e, prefix, &i)) return 0;
            if (i) { const char *dv; if (!h2_lookup(h, i, &nm, &dv)) return 0; nl = strlen(nm); }
            else { if (!h2_str(&p, e, nb, sizeof nb - 1, &nl)) return 0; nm = nb; }
            if (!h2_str(&p, e, vb, sizeof vb - 1, &vll)) return 0; vl = vb;
            if (nm != nb) { if (nl >= sizeof nb) return 0; memcpy(nb, nm, nl); nm = nb; }     /* a copy: adding may evict */
            if (add) h2_dyn_add(h, nb, nl, vb, vll);
        }
        if (++count > 100) return 0;
        for (size_t z = 0; z < nl; z++) if (nm[z] >= 'A' && nm[z] <= 'Z') return 0;          /* names are lowercase */
        if (nl && nm[0] == ':') {
            if (regular) return 0;                                                            /* pseudo headers first */
            if (nl == 7 && !memcmp(nm, ":method", 7) && vll < 16) { memcpy(method, vl, vll); method[vll] = 0; }
            else if (nl == 5 && !memcmp(nm, ":path", 5) && vll < pathcap) { memcpy(path, vl, vll); path[vll] = 0; }
            else if (nl == 10 && !memcmp(nm, ":authority", 10) && vll < 256) { memcpy(auth, vl, vll); auth[vll] = 0; }
            else if (!(nl == 7 && !memcmp(nm, ":scheme", 7))) return 0;
            continue;
        }
        regular = 1;
        if ((nl == 10 && !memcmp(nm, "connection", 10)) || (nl == 17 && !memcmp(nm, "transfer-encoding", 17))) return 0;
        AV key = a_strn(nm, (int64_t)nl); A_PUSH(key); AV val = a_strn(vl, (int64_t)vll); A_PUSH(val);
        AV old;
        if (a_dict_get((ADict *)hd.o, key, &old)) {
            AV parts[3] = {old, a_str(nl == 6 && !memcmp(nm, "cookie", 6) ? "; " : ", "), val}; val = a_concat_strs(3, parts); A_PUSH(val);
        }
        a_dict_set((ADict *)hd.o, key, val);
    }
    if (auth[0]) { AV k = a_str("host"), o; if (!a_dict_get((ADict *)hd.o, k, &o)) a_dict_set((ADict *)hd.o, k, a_str(auth)); }
    return method[0] && (path[0] || !strcmp(method, "OPTIONS"));
}
static void h2_frame(Conn *c, int type, int flags, uint32_t sid, const char *data, size_t n) {
    unsigned char hd[9] = {(unsigned char)(n >> 16), (unsigned char)(n >> 8), (unsigned char)n, (unsigned char)type, (unsigned char)flags,
                           (unsigned char)((sid >> 24) & 0x7f), (unsigned char)(sid >> 16), (unsigned char)(sid >> 8), (unsigned char)sid};
    out_add(c, (const char *)hd, 9); if (n) out_add(c, data, n);
}
static void h2_rst(Conn *c, uint32_t sid, uint32_t code) { char b[4] = {(char)(code >> 24), (char)(code >> 16), (char)(code >> 8), (char)code}; h2_frame(c, 3, 0, sid, b, 4); }
static void h2_goaway(Conn *c, H2 *h, uint32_t code) {
    char b[8] = {(char)((h->last_id >> 24) & 0x7f), (char)(h->last_id >> 16), (char)(h->last_id >> 8), (char)h->last_id, (char)(code >> 24), (char)(code >> 16), (char)(code >> 8), (char)code};
    h2_frame(c, 7, 0, 0, b, 8); h->goaway = 1; c->close_after = 1;
}
static void h2_hstr(char **o, size_t *ol, size_t *cap, const char *s, size_t n, int prefix_byte) {
    /* a literal string (no Huffman) after an optional first byte */
    size_t need = *ol + n + 12; if (need > *cap) { *cap = need * 2; *o = (char *)realloc(*o, *cap); }
    if (prefix_byte >= 0) (*o)[(*ol)++] = (char)prefix_byte;
    if (n < 127) (*o)[(*ol)++] = (char)n;
    else { (*o)[(*ol)++] = 127; size_t v = n - 127; while (v >= 128) { (*o)[(*ol)++] = (char)(0x80 | (v & 127)); v >>= 7; } (*o)[(*ol)++] = (char)v; }
    memcpy(*o + *ol, s, n); *ol += n;
}
/* a header field "literal without indexing, indexed name" (RFC 7541 6.2.2): name idx of the static table */
static void h2_hidx(char **o, size_t *ol, size_t *cap, int idx, const char *v, size_t n) {
    if (idx < 15) { h2_hstr(o, ol, cap, v, n, idx); return; }
    size_t need = *ol + 2; if (need > *cap) { *cap = need * 2 + 64; *o = (char *)realloc(*o, *cap); }
    (*o)[(*ol)++] = 0x0f; (*o)[(*ol)++] = (char)(idx - 15);
    h2_hstr(o, ol, cap, v, n, -1);
}
static H2Stream *h2_stream(H2 *h, int32_t id) { for (int i = 0; i < h->nst; i++) if (h->st[i].id == id) return &h->st[i]; return NULL; }
static void h2_stream_free(H2 *h, H2Stream *s) {
    free(s->hb); free(s->body); free(s->out);
    *s = h->st[--h->nst];
}
/* send what the windows allow of each stream's answer */
static void h2_pump(Conn *c, H2 *h) {
    for (int i = 0; i < h->nst; i++) {
        H2Stream *s = &h->st[i];
        if (!s->out_end) continue;
        while (s->outpos < s->outl && h->conn_window > 0 && s->window > 0) {
            size_t k = s->outl - s->outpos; if (k > h->max_frame) k = h->max_frame;
            if ((int64_t)k > h->conn_window) k = (size_t)h->conn_window; if ((int64_t)k > s->window) k = (size_t)s->window;
            int last = s->outpos + k == s->outl;
            h2_frame(c, 0, last ? 1 : 0, (uint32_t)s->id, s->out + s->outpos, k);
            s->outpos += k; h->conn_window -= (int64_t)k; s->window -= (int64_t)k;
        }
        if (s->outpos == s->outl) { h2_stream_free(h, s); i--; }
    }
}
/* the request of a stream has ended: call the program, queue the answer */
static void h2_answer(Srv *S, Conn *c, H2 *h, H2Stream *s) {
    int sp = a_ntmp; char method[16], path[8192], auth[256];
    AV hd = a_dict(); A_PUSH(hd);
    if (!h2_headers(h, (const unsigned char *)s->hb, s->hbl, hd, method, path, sizeof path, auth)) {
        a_ntmp = sp; h2_goaway(c, h, 9); return;                    /* COMPRESSION_ERROR / a malformed block */
    }
    AV req = a_dict(); A_PUSH(req); ADict *R = (ADict *)req.o;
    char *qm = strchr(path, '?'); AV pth = a_strn(path, qm ? qm - path : (int64_t)strlen(path)); A_PUSH(pth);
    a_dict_set(R, a_str("method"), a_str(method)); a_dict_set(R, a_str("path"), pth); a_dict_set(R, a_str("query"), a_str(qm ? qm + 1 : ""));
    a_dict_set(R, a_str("target"), a_str(path)); a_dict_set(R, a_str("headers"), hd); a_dict_set(R, a_str("peer"), a_str(c->peer));
    a_dict_set(R, a_str("version"), a_str("HTTP/2")); a_dict_set(R, a_str("body"), a_strn(s->body ? s->body : "", (int64_t)s->bodyl));
    AV res = A_NONE; AHandler hh; double t0 = now_s(); int failed = 0;
    if (!A_TRY(hh)) { res = a_call(S->handler, 1, &req, NULL); a_handler = hh.prev; }
    else { failed = 1; AV m = a_to_str(a_exc); fprintf(stderr, "[apsi web] %s %s: %s\n", method, path, STR(m)->s); }
    A_PUSH(res);
    int status = 500; AV body = a_str("{\"error\":\"internal error\",\"status\":500}"); AV hs = A_NONE;
    if (!failed && a_is(res, O_TUPLE) && ((AList *)res.o)->len == 3) {
        AList *t = (AList *)res.o; status = t->v[0].t == T_INT ? (int)t->v[0].i : 500;
        body = t->v[2]; if (!a_is(body, O_STR)) body = a_to_str(body); hs = t->v[1];
    }
    A_PUSH(body); hs = hs_pairs(S, hs); A_PUSH(hs);
    A_PUSH(body);
    if (status == 101) { status = 501; body = a_str("{\"error\":\"WebSocket needs HTTP/1.1\",\"status\":501}"); A_PUSH(body); hs = A_NONE; }
    char *o = NULL; size_t ol = 0, cap = 0; char st[8]; int sl = snprintf(st, sizeof st, "%d", status);
    h2_hidx(&o, &ol, &cap, 8, st, (size_t)sl);                       /* :status */
    int have_ct = 0;
    if (a_is(hs, O_LIST) || a_is(hs, O_TUPLE)) for (int64_t i = 0; i < ((AList *)hs.o)->len; i++) {
        AV pr = ((AList *)hs.o)->v[i]; if (!(a_is(pr, O_LIST) || a_is(pr, O_TUPLE)) || ((AList *)pr.o)->len != 2) continue;
        AV hk = a_to_str(((AList *)pr.o)->v[0]); A_PUSH(hk); AV hv = a_to_str(((AList *)pr.o)->v[1]); A_PUSH(hv);
        if (strpbrk(STR(hk)->s, "\r\n:") || strpbrk(STR(hv)->s, "\r\n")) continue;
        char low[256]; size_t kl = (size_t)STR(hk)->len; if (kl >= sizeof low || !kl) continue;
        for (size_t z = 0; z < kl; z++) { char ch = STR(hk)->s[z]; low[z] = (char)(ch >= 'A' && ch <= 'Z' ? ch + 32 : ch); }
        low[kl] = 0;
        if (!strcmp(low, "connection") || !strcmp(low, "keep-alive") || !strcmp(low, "transfer-encoding") || !strcmp(low, "upgrade")
            || !strcmp(low, "content-length") || !strcmp(low, "x-apsi-ws-id")) continue;
        if (!strcmp(low, "content-type")) have_ct = 1;
        h2_hstr(&o, &ol, &cap, low, kl, 0x00); h2_hstr(&o, &ol, &cap, STR(hv)->s, (size_t)STR(hv)->len, -1);
    }
    if (!have_ct && status >= 400) h2_hidx(&o, &ol, &cap, 31, "application/json", 16);          /* content-type */
    char cl[24]; int cll = snprintf(cl, sizeof cl, "%lld", (long long)STR(body)->len);
    h2_hidx(&o, &ol, &cap, 28, cl, (size_t)cll);                                                 /* content-length */
    int head_only = !strcmp(method, "HEAD"), empty = head_only || STR(body)->len == 0;
    /* the header block: one HEADERS frame and CONTINUATION frames as max_frame allows */
    size_t at = 0;
    while (at < ol || at == 0) {
        size_t k = ol - at; if (k > h->max_frame) k = h->max_frame;
        int last = at + k == ol;
        h2_frame(c, at == 0 ? 1 : 9, (last ? 4 : 0) | (at == 0 && empty ? 1 : 0), (uint32_t)s->id, o + at, k);
        at += k; if (last) break;
    }
    free(o);
    if (S->log) fprintf(stderr, "[apsi web] %s %s %d %.1f ms (HTTP/2)\n", method, path, status, (now_s() - t0) * 1e3);
    S->served++;
    if (empty) { free(s->out); s->out = NULL; s->outl = s->outpos = 0; s->out_end = 1; }
    else { s->out = (char *)malloc((size_t)STR(body)->len); memcpy(s->out, STR(body)->s, (size_t)STR(body)->len); s->outl = (size_t)STR(body)->len; s->outpos = 0; s->out_end = 1; }
    a_ntmp = sp;
    h2_pump(c, h);
}
static void h2_settings_ack(Conn *c) { h2_frame(c, 4, 1, 0, NULL, 0); }
/* the frames in c->in; returns 0, or -1 to close the connection */
static int h2_frames(Srv *S, Conn *c) {
    H2 *h = (H2 *)c->h2; size_t pos = 0; int rc = 0;
    while (c->inl - pos >= 9 && !h->goaway) {
        const unsigned char *f = (const unsigned char *)c->in + pos;
        uint32_t len = ((uint32_t)f[0] << 16) | ((uint32_t)f[1] << 8) | f[2]; int type = f[3], flags = f[4];
        int32_t sid = (int32_t)((((uint32_t)f[5] & 0x7f) << 24) | ((uint32_t)f[6] << 16) | ((uint32_t)f[7] << 8) | f[8]);
        if (len > 16384) { h2_goaway(c, h, 6); break; }                          /* FRAME_SIZE_ERROR: we announce 16384 */
        if (c->inl - pos < 9 + (size_t)len) break;
        const unsigned char *p = f + 9; size_t n = len;
        pos += 9 + len;
        if (h->cont_id && (type != 9 || sid != h->cont_id)) { h2_goaway(c, h, 1); break; }
        if (S->round_start - h->win_t0 >= 1.0) { h->win_t0 = S->round_start; h->win_ctl = h->win_rst = h->win_empty = 0; }
        if (type == 2 || type == 4 || type == 6 || type == 8) h->win_ctl++;
        else if (type == 3) h->win_rst++;
        else if ((type == 0 || type == 9) && len == 0 && !(flags & 1)) h->win_empty++;
        if (h->win_ctl > H2_MAX_CTL_PER_S || h->win_rst > H2_MAX_RST_PER_S || h->win_empty > H2_MAX_EMPTY_PER_S ||
            c->outl - c->outpos > H2_MAX_BACKLOG) { h2_goaway(c, h, 11); break; }          /* ENHANCE_YOUR_CALM */
        switch (type) {
        case 0: {                                                                  /* DATA */
            H2Stream *s = sid ? h2_stream(h, sid) : NULL;
            if (!sid) { h2_goaway(c, h, 1); goto done; }
            size_t pad = 0; if (flags & 8) { if (!n) { h2_goaway(c, h, 1); goto done; } pad = p[0]; p++; n--; if (pad > n) { h2_goaway(c, h, 1); goto done; } n -= pad; }
            if (len) {                                                             /* what we read: the client may send it again */
                char w[4] = {(char)((len >> 24) & 0x7f), (char)(len >> 16), (char)(len >> 8), (char)len}; h2_frame(c, 8, 0, 0, w, 4);
                if (s && !(flags & 1)) h2_frame(c, 8, 0, (uint32_t)sid, w, 4);
            }
            if (!s || s->ended) { h2_rst(c, (uint32_t)sid, 5); break; }            /* STREAM_CLOSED */
            if ((int64_t)(s->bodyl + n) > S->max_body) {
                h2_rst(c, (uint32_t)sid, 11); h2_stream_free(h, s); break;          /* ENHANCE_YOUR_CALM: too large */
            }
            s->body = (char *)realloc(s->body, s->bodyl + n + 1); memcpy(s->body + s->bodyl, p, n); s->bodyl += n;
            if (flags & 1) { s->ended = 1; h2_answer(S, c, h, s); }
            break;
        }
        case 1: case 9: {                                                          /* HEADERS, CONTINUATION */
            if (!sid || (sid % 2) == 0) { h2_goaway(c, h, 1); goto done; }
            H2Stream *s = h2_stream(h, sid);
            if (type == 1) {
                if (s || sid <= h->last_id) { h2_goaway(c, h, 1); goto done; }
                if (h->nst >= 100) { h2_rst(c, (uint32_t)sid, 7); h->last_id = sid; break; }   /* REFUSED_STREAM */
                h->st = (H2Stream *)realloc(h->st, sizeof(H2Stream) * (size_t)(h->nst + 1));
                s = &h->st[h->nst++]; memset(s, 0, sizeof *s); s->id = sid; s->window = h->init_window; h->last_id = sid;
                size_t pad = 0;
                if (flags & 8) { if (!n) { h2_goaway(c, h, 1); goto done; } pad = p[0]; p++; n--; }
                if (flags & 0x20) { if (n < 5) { h2_goaway(c, h, 1); goto done; } p += 5; n -= 5; }
                if (pad > n) { h2_goaway(c, h, 1); goto done; } n -= pad;
                s->ended = flags & 1;
            } else if (!s) { h2_goaway(c, h, 1); goto done; }
            if (s->hbl + n > 65536) { h2_goaway(c, h, 11); goto done; }
            s->hb = (char *)realloc(s->hb, s->hbl + n + 1); memcpy(s->hb + s->hbl, p, n); s->hbl += n;
            if (flags & 4) { h->cont_id = 0; if (s->ended) h2_answer(S, c, h, s); }
            else h->cont_id = sid;
            break;
        }
        case 3: { H2Stream *s = h2_stream(h, sid); if (s) h2_stream_free(h, s); break; }   /* RST_STREAM */
        case 4:                                                                    /* SETTINGS */
            if (sid) { h2_goaway(c, h, 1); goto done; }
            if (flags & 1) break;
            if (n % 6) { h2_goaway(c, h, 6); goto done; }
            for (size_t i = 0; i < n; i += 6) {
                int id = (p[i] << 8) | p[i + 1]; uint32_t v = ((uint32_t)p[i + 2] << 24) | ((uint32_t)p[i + 3] << 16) | ((uint32_t)p[i + 4] << 8) | p[i + 5];
                if (id == 4) {
                    if (v > 0x7fffffff) { h2_goaway(c, h, 3); goto done; }
                    for (int k = 0; k < h->nst; k++) h->st[k].window += (int64_t)v - h->init_window;
                    h->init_window = v;
                } else if (id == 5) { if (v < 16384 || v > 16777215) { h2_goaway(c, h, 1); goto done; } h->max_frame = v; }
            }
            h2_settings_ack(c); h2_pump(c, h);
            break;
        case 6: if (n != 8 || sid) { h2_goaway(c, h, 1); goto done; } if (!(flags & 1)) h2_frame(c, 6, 1, 0, (const char *)p, 8); break;   /* PING */
        case 7: h->goaway = 1; c->close_after = 1; break;                         /* GOAWAY */
        case 8: {                                                                  /* WINDOW_UPDATE */
            if (n != 4) { h2_goaway(c, h, 6); goto done; }
            uint32_t inc = (((uint32_t)p[0] & 0x7f) << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
            if (!inc) { if (sid) h2_rst(c, (uint32_t)sid, 1); else h2_goaway(c, h, 1); break; }
            if (!sid) { h->conn_window += inc; if (h->conn_window > 0x7fffffff) { h2_goaway(c, h, 3); goto done; } }   /* FLOW_CONTROL_ERROR */
            else { H2Stream *s = h2_stream(h, sid); if (s) { s->window += inc; if (s->window > 0x7fffffff) { h2_rst(c, (uint32_t)sid, 3); h2_stream_free(h, s); } } }
            h2_pump(c, h);
            break;
        }
        default: break;                                                            /* PRIORITY and unknown frames */
        }
    }
done:
    if (pos) { memmove(c->in, c->in + pos, c->inl - pos); c->inl -= pos; }
    if (h->goaway) c->close_after = 1;
    return rc;
}
static const char H2_PREFACE[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
/* the client's preface: start HTTP/2 on this connection (our SETTINGS first); 1 started, 0 not HTTP/2, -1 wait */
static int h2_start(Conn *c) {
    size_t k = c->inl < 24 ? c->inl : 24;
    if (memcmp(c->in, H2_PREFACE, k)) return 0;
    if (c->inl < 24) return -1;
    H2 *h = (H2 *)calloc(1, sizeof(H2));
    h->dynmax = 4096; h->conn_window = 65535; h->init_window = 65535; h->max_frame = 16384;
    c->h2 = h;
    memmove(c->in, c->in + 24, c->inl - 24); c->inl -= 24;
    static const char set[] = {0, 3, 0, 0, 0, 100,  0, 4, 0, 0x10, 0, 0};    /* 100 streams, a 1 MB window per stream */
    h2_frame(c, 4, 0, 0, set, sizeof set);
    char w[4] = {0, 0x0f, 0, 0}; h2_frame(c, 8, 0, 0, w, 4);                 /* the connection window: about 1 MB */
    return 1;
}
static void h2_free(Conn *c) {
    H2 *h = (H2 *)c->h2; if (!h) return;
    while (h->nst) h2_stream_free(h, &h->st[0]);
    for (int i = 0; i < h->ndyn; i++) { free(h->dyn[i].name); free(h->dyn[i].value); }
    free(h->dyn); free(h->st); free(h); c->h2 = NULL;
}
