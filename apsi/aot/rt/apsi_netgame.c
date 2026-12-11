/* use netgame: networking for real-time online games over UDP (the same C code for both engines; it follows
   apsi_pqc.c in one translation unit).

   - Connections start with a hybrid key exchange, X25519 and ML-KEM-512 together (safe while either holds, also
     against a quantum attacker), mixed with an optional pre-shared key (key=: then a man in the middle cannot pose
     as the server); every packet after that is sealed with ChaCha20-Poly1305, one key each way, a 64-bit counter
     as the nonce, and replayed or forged packets are dropped. The client's first packet is at least as large as
     the server's answer, so the server cannot be used to amplify an attack.
   - Two kinds of messages: unreliable (state that the next update replaces) and reliable ordered (events, chat,
     anything that must arrive): acknowledged with a 32-packet window in every packet header, sent again when not
     acknowledged in time, delivered once and in order; reliable messages of any size are split and joined.
   - Round-trip time and loss per peer; keep-alives; a peer silent for 10 s is disconnected.
   - delta / undelta: a state as its difference to one the peer already has (XOR, then runs of zeros), so an
     update costs bytes proportional to what changed. */

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <bcrypt.h>
typedef SOCKET ng_sock;
#define NG_BAD INVALID_SOCKET
#define ng_closesock closesocket
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
typedef int ng_sock;
#define NG_BAD (-1)
#define ng_closesock close
#endif
#include <time.h>

#define NG_MTU 1200
#define NG_MAX_PEERS 256
#define NG_FRAG 1000                                  /* bytes of a reliable message per piece */
#define NG_RTX 512                                    /* reliable messages waiting for their acknowledgement */
#define NG_TIMEOUT 10.0

static char ng_err[300];
const char *ng_error(void) { return ng_err; }

static int ng_random(uint8_t *out, size_t n) {
#ifdef _WIN32
    return BCryptGenRandom(NULL, out, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#elif defined(__linux__)
    size_t got = 0;
    while (got < n) { ssize_t k = getrandom(out + got, n - got, 0); if (k < 0) { if (errno == EINTR) continue; return 0; } got += (size_t)k; }
    return 1;
#else
    arc4random_buf(out, n);
    return 1;
#endif
}

static double ng_now(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static void ng_wr16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void ng_wr32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void ng_wr64(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static uint32_t ng_rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static uint32_t ng_rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint64_t ng_rd64(const uint8_t *p) { uint64_t v = 0; for (int i = 7; i >= 0; i--) v = (v << 8) | p[i]; return v; }
static int ng_seq_newer(uint16_t a, uint16_t b) { return (int16_t)(a - b) > 0; }

enum { P_CONNECT = 1, P_CHALLENGE = 2, P_RESPONSE = 3, P_ACCEPT = 4, P_DATA = 6, P_DISCONNECT = 7 };

typedef struct { uint16_t id; uint8_t more; uint16_t len; uint8_t *data; double sent; int nsent; } NgOut;   /* reliable, waiting */
typedef struct { int used; uint16_t id; uint8_t more; uint16_t len; uint8_t *data; } NgIn;                   /* reliable, early */
typedef struct NgEvent { struct NgEvent *next; int kind, peer, reliable; int len; uint8_t data[]; } NgEvent;

typedef struct {
    int state;                                        /* 0 free, 1 connecting, 2 connected */
    struct sockaddr_storage addr; socklen_t alen;
    uint8_t ktx[32], krx[32];                         /* this side's sending / receiving keys */
    uint64_t session, ctr_tx, ctr_rx_max, rx_window;  /* replay window: 64 counters below the highest seen */
    uint16_t seq, ack, msg_tx, msg_rx;                /* packet sequence, latest received, reliable message ids */
    uint32_t ack_bits;
    double sent_at[256]; uint16_t sent_seq[256]; uint16_t sent_msgs[256][24]; uint8_t sent_nmsg[256];
    NgOut out[NG_RTX]; int nout;
    NgIn early[64];
    uint8_t *joining; size_t joined;                  /* a reliable message coming in pieces */
    uint8_t *unrel; int nunrel;                       /* unreliable messages for the next packet */
    double last_rx, last_tx, rtt, loss;
    uint64_t pkts_sent, pkts_acked, pkts_lost, bytes_tx, bytes_rx;
    int need_ack;                                     /* packets came in since we last sent: acknowledge soon */
    /* client side of the handshake */
    uint8_t x_sec[32], x_pub[32], kem_dk[1632], kem_ek[800], nonce[8], cookie[16];
} NgPeer;

typedef struct {
    int used, server, max_peers;
    ng_sock fd;
    uint32_t game;
    uint8_t psk[32]; int has_psk;
    NgPeer *peers;                                    /* server: max_peers; client: 1 */
    NgEvent *head, *tail;
    double started, last_hello;
    uint8_t secret[32];                               /* server: makes the cookies */
} NgEndpoint;
static NgEndpoint ng_eps[16];

static void ng_event(NgEndpoint *e, int kind, int peer, int reliable, const uint8_t *d, int n) {
    NgEvent *ev = (NgEvent *)malloc(sizeof *ev + (size_t)(n > 0 ? n : 0));
    if (!ev) return;
    ev->next = NULL; ev->kind = kind; ev->peer = peer; ev->reliable = reliable; ev->len = n;
    if (n > 0) memcpy(ev->data, d, (size_t)n);
    if (e->tail) e->tail->next = ev; else e->head = ev;
    e->tail = ev;
}

static void ng_peer_reset(NgPeer *p) {
    for (int i = 0; i < p->nout; i++) free(p->out[i].data);
    for (int i = 0; i < 64; i++) free(p->early[i].data);
    free(p->joining); free(p->unrel);
    memset(p, 0, sizeof *p);
}

/* keys: SHAKE256("apsi netgame v1" || game || x25519 secret || ML-KEM secret || pre-shared key || client public ||
   ML-KEM ciphertext || nonce) -> client-to-server key, server-to-client key, session id */
static void ng_keys(const NgEndpoint *e, const uint8_t xs[32], const uint8_t ks[32], const uint8_t cpub[32],
                    const uint8_t *ct, const uint8_t nonce[8], uint8_t out[72]) {
    uint8_t in[15 + 4 + 32 + 32 + 32 + 32 + 768 + 8], *p = in;
    memcpy(p, "apsi netgame v1", 15); p += 15;
    ng_wr32(p, e->game); p += 4;
    memcpy(p, xs, 32); p += 32; memcpy(p, ks, 32); p += 32;
    memcpy(p, e->psk, 32); p += 32;
    memcpy(p, cpub, 32); p += 32; memcpy(p, ct, 768); p += 768; memcpy(p, nonce, 8); p += 8;
    SHAKE256(out, 72, in, (size_t)(p - in), NULL, 0);
    memset(in, 0, sizeof in);
}

static int ng_sendto(NgEndpoint *e, NgPeer *p, const uint8_t *b, size_t n) {
    static double drop = -1;                          /* APSI_NETGAME_DROP=0.3: lose 30 % of packets (testing) */
    if (drop < 0) { const char *d = getenv("APSI_NETGAME_DROP"); drop = d ? atof(d) : 0.0; }
    if (drop > 0) { uint8_t r8; ng_random(&r8, 1); if (r8 < drop * 256.0) { p->last_tx = ng_now(); return (int)n; } }
    int r = (int)sendto(e->fd, (const char *)b, (int)n, 0, (const struct sockaddr *)&p->addr, (int)p->alen);
    if (r > 0) { p->bytes_tx += (uint64_t)r; p->last_tx = ng_now(); }
    return r;
}

/* a sealed packet: type | session (8) | counter (8) | ciphertext | tag (16) */
static int ng_send_sealed(NgEndpoint *e, NgPeer *p, int type, const uint8_t *pt, size_t n) {
    uint8_t b[NG_MTU + 64];
    if (n + 33 > sizeof b) return -1;
    b[0] = (uint8_t)type; ng_wr64(b + 1, p->session); ng_wr64(b + 9, ++p->ctr_tx);
    uint8_t nonce[12] = {0};
    ng_wr64(nonce, p->ctr_tx); nonce[8] = (uint8_t)(e->server ? 1 : 0);
    apsi_chacha_seal(p->ktx, nonce, b, 17, pt, n, b + 17, b + 17 + n);
    return ng_sendto(e, p, b, 17 + n + 16);
}

static int ng_open_sealed(NgEndpoint *e, NgPeer *p, const uint8_t *b, size_t n, uint8_t *pt) {
    if (n < 33) return -1;
    uint64_t ctr = ng_rd64(b + 9);
    if (ctr == 0 || (p->ctr_rx_max >= 64 && ctr <= p->ctr_rx_max - 64)) return -1;                      /* too old */
    if (ctr <= p->ctr_rx_max && ((p->rx_window >> (p->ctr_rx_max - ctr)) & 1)) return -1;               /* replayed */
    uint8_t nonce[12] = {0};
    ng_wr64(nonce, ctr); nonce[8] = (uint8_t)(e->server ? 0 : 1);
    if (apsi_chacha_open(p->krx, nonce, b, 17, b + 17, n - 33, b + n - 16, pt) != 0) return -1;      /* forged */
    if (ctr > p->ctr_rx_max) {
        uint64_t sh = ctr - p->ctr_rx_max;
        p->rx_window = sh >= 64 ? 1 : (p->rx_window << sh) | 1;
        p->ctr_rx_max = ctr;
    } else p->rx_window |= 1ULL << (p->ctr_rx_max - ctr);
    return (int)(n - 33);
}

/* ---- packets with messages: seq (2) | ack (2) | ack bits (4) | messages:
   unreliable: 0 | len (2) | bytes;  reliable: 1 | id (2) | more (1) | len (2) | bytes */
static void ng_flush(NgEndpoint *e, NgPeer *p, int force) {
    double now = ng_now();
    uint8_t pt[NG_MTU];
    size_t n = 8;
    uint16_t slot = p->seq & 255;
    p->sent_nmsg[slot] = 0;
    double resend = p->rtt > 0 ? p->rtt * 1.25 + 0.005 : 0.1;
    for (int i = 0; i < p->nout && n + 6 + p->out[i].len <= NG_MTU - 64 && p->sent_nmsg[slot] < 24; i++) {
        NgOut *o = &p->out[i];
        if ((uint16_t)(o->id - p->out[0].id) >= 64) break;   /* the receiver keeps 64 early messages: no further */
        if (o->nsent && now - o->sent < resend) continue;
        pt[n] = 1; ng_wr16(pt + n + 1, o->id); pt[n + 3] = o->more; ng_wr16(pt + n + 4, o->len);
        memcpy(pt + n + 6, o->data, o->len); n += 6 + o->len;
        o->sent = now; o->nsent++;
        p->sent_msgs[slot][p->sent_nmsg[slot]++] = o->id;
    }
    int used = 0;
    while (used < p->nunrel) {
        uint16_t len = (uint16_t)ng_rd16(p->unrel + used + 1);
        if (n + 3 + len > NG_MTU - 64) break;
        memcpy(pt + n, p->unrel + used, 3u + len); n += 3u + len; used += 3 + len;
    }
    if (used) { memmove(p->unrel, p->unrel + used, (size_t)(p->nunrel - used)); p->nunrel -= used; }
    if (n == 8 && !force) return;
    ng_wr16(pt, p->seq); ng_wr16(pt + 2, p->ack); ng_wr32(pt + 4, p->ack_bits);
    p->sent_at[slot] = now; p->sent_seq[slot] = p->seq;
    p->seq++;
    p->pkts_sent++;
    ng_send_sealed(e, p, P_DATA, pt, n);
    if (p->nunrel) ng_flush(e, p, 0);                  /* more unreliable bytes than one packet holds */
}

static void ng_acked(NgPeer *p, uint16_t s) {
    uint16_t slot = s & 255;
    if (p->sent_seq[slot] != s || p->sent_at[slot] == 0) return;
    double r = ng_now() - p->sent_at[slot];
    p->rtt = p->rtt == 0 ? r : p->rtt * 0.9 + r * 0.1;
    p->sent_at[slot] = 0;
    p->pkts_acked++;
    for (int k = 0; k < p->sent_nmsg[slot]; k++) {
        uint16_t id = p->sent_msgs[slot][k];
        for (int i = 0; i < p->nout; i++)
            if (p->out[i].id == id) {                 /* (the queue stays in id order) */
                free(p->out[i].data);
                memmove(&p->out[i], &p->out[i + 1], sizeof p->out[0] * (size_t)(p->nout - i - 1));
                p->nout--;
                break;
            }
    }
}

static void ng_deliver(NgEndpoint *e, int pi, NgPeer *p, uint8_t more, const uint8_t *d, uint16_t len) {
    if (!more && !p->joining) { ng_event(e, 3, pi, 1, d, len); return; }
    uint8_t *j = (uint8_t *)realloc(p->joining, p->joined + len + 1);
    if (!j) return;
    p->joining = j;
    memcpy(j + p->joined, d, len); p->joined += len;
    if (!more) { ng_event(e, 3, pi, 1, p->joining, (int)p->joined); free(p->joining); p->joining = NULL; p->joined = 0; }
}

static void ng_on_data(NgEndpoint *e, int pi, NgPeer *p, const uint8_t *pt, int n) {
    if (n < 8) return;
    uint16_t s = (uint16_t)ng_rd16(pt), ack = (uint16_t)ng_rd16(pt + 2);
    uint32_t bits = ng_rd32(pt + 4);
    if (ng_seq_newer(s, p->ack)) {
        uint32_t sh = (uint16_t)(s - p->ack);
        p->ack_bits = sh >= 32 ? 0 : (p->ack_bits << sh);
        if (sh <= 32) p->ack_bits |= 1u << (sh - 1);
        p->ack = s;
    } else if (s != p->ack) {
        uint32_t sh = (uint16_t)(p->ack - s);
        if (sh > 32) return;                           /* (too late to matter) */
        if (p->ack_bits & (1u << (sh - 1))) return;    /* (a packet seen before) */
        p->ack_bits |= 1u << (sh - 1);
    } else return;
    p->need_ack = 1;
    ng_acked(p, ack);
    for (int k = 0; k < 32; k++) if (bits & (1u << k)) ng_acked(p, (uint16_t)(ack - 1 - k));
    int i = 8;
    while (i < n) {
        if (pt[i] == 0 && i + 3 <= n) {
            uint16_t len = (uint16_t)ng_rd16(pt + i + 1);
            if (i + 3 + len > n) break;
            ng_event(e, 3, pi, 0, pt + i + 3, len);
            i += 3 + len;
        } else if (pt[i] == 1 && i + 6 <= n) {
            uint16_t id = (uint16_t)ng_rd16(pt + i + 1), len = (uint16_t)ng_rd16(pt + i + 4);
            uint8_t more = pt[i + 3];
            if (i + 6 + len > n) break;
            const uint8_t *d = pt + i + 6;
            i += 6 + len;
            if (id == p->msg_rx) {
                ng_deliver(e, pi, p, more, d, len);
                p->msg_rx++;
                for (int again = 1; again;) {           /* messages that arrived early, now in order */
                    again = 0;
                    for (int k = 0; k < 64; k++)
                        if (p->early[k].used && p->early[k].id == p->msg_rx) {
                            ng_deliver(e, pi, p, p->early[k].more, p->early[k].data, p->early[k].len);
                            free(p->early[k].data); p->early[k].data = NULL; p->early[k].used = 0;
                            p->msg_rx++; again = 1;
                        }
                }
            } else if (ng_seq_newer(id, p->msg_rx) && (uint16_t)(id - p->msg_rx) < 4096) {
                int have = 0, free_k = -1;
                for (int k = 0; k < 64; k++) { if (p->early[k].used && p->early[k].id == id) have = 1; if (!p->early[k].used && free_k < 0) free_k = k; }
                if (!have && free_k >= 0) {
                    NgIn *x = &p->early[free_k];
                    x->data = (uint8_t *)malloc(len ? len : 1);
                    if (x->data) { memcpy(x->data, d, len); x->used = 1; x->id = id; x->more = more; x->len = len; }
                }
            }
        } else break;
    }
}

/* ---- the handshake */
static void ng_hello(NgEndpoint *e) {                 /* client: CONNECT, padded to at least the answer's size */
    NgPeer *p = &e->peers[0];
    uint8_t b[NG_MTU];
    memset(b, 0, sizeof b);
    b[0] = P_CONNECT; ng_wr32(b + 1, e->game); memcpy(b + 5, p->nonce, 8); memcpy(b + 13, p->x_pub, 32);
    memcpy(b + 45, p->kem_ek, 800);
    ng_sendto(e, p, b, 900);
    e->last_hello = ng_now();
}

static void ng_server_packet(NgEndpoint *e, const uint8_t *b, int n, const struct sockaddr_storage *from, socklen_t alen) {
    double now = ng_now();
    if (b[0] == P_CONNECT) {
        if (n < 900 || ng_rd32(b + 1) != e->game) return;
        /* the answer: our X25519 public key, an ML-KEM ciphertext and a cookie bound to the address */
        uint8_t xsec[32], xpub[32], basept[32] = {9}, xs[32], m[32], ks[32], ct[768], k72[72], cookie[16];
        if (!ng_random(xsec, 32) || !ng_random(m, 32)) return;
        apsi_x25519(xpub, xsec, basept);
        if (apsi_x25519(xs, xsec, b + 13) != 0) return;
        if (apsi_mlkem_encaps_internal(2, b + 45, m, ks, ct) != 0) return;
        ng_keys(e, xs, ks, b + 13, ct, b + 5, k72);
        uint8_t cin[32 + 128 + 8];
        memcpy(cin, e->secret, 32); memset(cin + 32, 0, 128); memcpy(cin + 32, from, alen < 128 ? alen : 128);
        memcpy(cin + 160, k72 + 64, 8);
        SHAKE256(cookie, 16, cin, sizeof cin, NULL, 0);
        /* a pending peer (keys ready) in a free slot; the slot becomes a peer when the cookie comes back */
        int slot = -1;
        for (int i = 0; i < e->max_peers; i++)
            if (e->peers[i].state == 1 && e->peers[i].alen == alen && !memcmp(&e->peers[i].addr, from, alen)) { slot = i; break; }
        if (slot < 0) for (int i = 0; i < e->max_peers; i++) if (!e->peers[i].state) { slot = i; break; }
        if (slot < 0) {                                /* full: the oldest pending one makes room */
            double oldest = 1e300;
            for (int i = 0; i < e->max_peers; i++) if (e->peers[i].state == 1 && e->peers[i].last_rx < oldest) { oldest = e->peers[i].last_rx; slot = i; }
        }
        if (slot < 0) return;                          /* every slot is a connected player */
        NgPeer *p = &e->peers[slot];
        ng_peer_reset(p);
        p->state = 1; memcpy(&p->addr, from, alen); p->alen = alen;
        memcpy(p->krx, k72, 32); memcpy(p->ktx, k72 + 32, 32); p->session = ng_rd64(k72 + 64);
        memcpy(p->cookie, cookie, 16); memcpy(p->nonce, b + 5, 8);
        p->last_rx = now;
        uint8_t r[5 + 8 + 32 + 768 + 16];
        r[0] = P_CHALLENGE; ng_wr32(r + 1, e->game); memcpy(r + 5, b + 5, 8); memcpy(r + 13, xpub, 32); memcpy(r + 45, ct, 768);
        memcpy(r + 813, cookie, 16);
        ng_sendto(e, p, r, sizeof r);
        memset(xsec, 0, 32); memset(xs, 0, 32); memset(ks, 0, 32); memset(k72, 0, 72);
        return;
    }
    if (n < 33) return;
    uint64_t sess = ng_rd64(b + 1);
    for (int i = 0; i < e->max_peers; i++) {
        NgPeer *p = &e->peers[i];
        if (!p->state || p->session != sess || p->alen != alen || memcmp(&p->addr, from, alen)) continue;
        uint8_t pt[NG_MTU];
        int m = ng_open_sealed(e, p, b, (size_t)n, pt);
        if (m < 0) return;
        p->last_rx = now; p->bytes_rx += (uint64_t)n;
        if (b[0] == P_RESPONSE && p->state == 1) {
            if (m < 24 || memcmp(pt, p->nonce, 8) || memcmp(pt + 8, p->cookie, 16)) return;
            p->state = 2; p->seq = 1;                    /* (packet 0 is never sent: ack 0 means nothing yet) */
            uint8_t a[4]; ng_wr32(a, (uint32_t)i);
            ng_send_sealed(e, p, P_ACCEPT, a, 4);
            ng_event(e, 1, i, 1, NULL, 0);
        } else if (b[0] == P_RESPONSE && p->state == 2) {
            uint8_t a[4]; ng_wr32(a, (uint32_t)i);          /* (our ACCEPT was lost) */
            ng_send_sealed(e, p, P_ACCEPT, a, 4);
        } else if (b[0] == P_DATA && p->state == 2) ng_on_data(e, i, p, pt, m);
        else if (b[0] == P_DISCONNECT && p->state == 2) { ng_event(e, 2, i, 1, NULL, 0); ng_peer_reset(p); }
        return;
    }
}

static void ng_client_packet(NgEndpoint *e, const uint8_t *b, int n) {
    NgPeer *p = &e->peers[0];
    double now = ng_now();
    if (b[0] == P_CHALLENGE) {
        if (p->state != 1 || n < 829 || ng_rd32(b + 1) != e->game || memcmp(b + 5, p->nonce, 8)) return;
        uint8_t xs[32], ks[32], k72[72];
        if (apsi_x25519(xs, p->x_sec, b + 13) != 0) return;
        if (apsi_mlkem_decaps(2, p->kem_dk, b + 45, ks) != 0) return;
        ng_keys(e, xs, ks, p->x_pub, b + 45, p->nonce, k72);
        memcpy(p->ktx, k72, 32); memcpy(p->krx, k72 + 32, 32); p->session = ng_rd64(k72 + 64);
        memcpy(p->cookie, b + 813, 16);
        p->state = 3;                                  /* keys made: answering */
        uint8_t r[24]; memcpy(r, p->nonce, 8); memcpy(r + 8, p->cookie, 16);
        ng_send_sealed(e, p, P_RESPONSE, r, 24);
        memset(xs, 0, 32); memset(ks, 0, 32); memset(k72, 0, 72);
        return;
    }
    if (n < 33 || (p->state != 2 && p->state != 3) || ng_rd64(b + 1) != p->session) return;
    uint8_t pt[NG_MTU];
    int m = ng_open_sealed(e, p, b, (size_t)n, pt);
    if (m < 0) return;
    p->last_rx = now; p->bytes_rx += (uint64_t)n;
    if (b[0] == P_ACCEPT && p->state == 3) { p->state = 2; p->seq = 1; ng_event(e, 1, 0, 1, NULL, 0); }
    else if (b[0] == P_DATA && p->state == 2) ng_on_data(e, 0, p, pt, m);
    else if (b[0] == P_DISCONNECT) { ng_event(e, 2, 0, 1, NULL, 0); p->state = 0; }
}

/* ---- the API */
static NgEndpoint *ng_get(int id) { return id > 0 && id < 16 && ng_eps[id].used ? &ng_eps[id] : NULL; }

static uint32_t ng_game_id(const char *game) {        /* FNV-1a of the game's name: other games' packets are ignored */
    uint32_t h = 2166136261u;
    for (const char *c = game ? game : "apsi"; *c; c++) { h ^= (uint8_t)*c; h *= 16777619u; }
    return h;
}

/* server: host NULL or "" for every address; client: the server's host. psk: 32 bytes or NULL. id > 0, or -1 */
int ng_open(int server, const char *host, int port, int max_peers, const char *game, const uint8_t *psk) {
#ifdef _WIN32
    static int wsa; if (!wsa) { WSADATA w; WSAStartup(MAKEWORD(2, 2), &w); wsa = 1; }
#endif
    int id = 1;
    while (id < 16 && ng_eps[id].used) id++;
    if (id == 16) { snprintf(ng_err, sizeof ng_err, "more than 15 network endpoints"); return -1; }
    if (port < 0 || port > 65535) { snprintf(ng_err, sizeof ng_err, "port %d is not 0..65535", port); return -1; }
    if (server && (max_peers < 1 || max_peers > NG_MAX_PEERS)) { snprintf(ng_err, sizeof ng_err, "max_players is 1..%d", NG_MAX_PEERS); return -1; }
    NgEndpoint *e = &ng_eps[id];
    memset(e, 0, sizeof *e);
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_DGRAM;
    if (server) hints.ai_flags = AI_PASSIVE;
    char ps[16]; snprintf(ps, sizeof ps, "%d", port);
    int rc = getaddrinfo(server && (!host || !*host) ? NULL : host, ps, &hints, &ai);
    if (rc || !ai) { snprintf(ng_err, sizeof ng_err, "cannot resolve '%s'", host ? host : ""); return -1; }
    struct addrinfo *use = NULL;                       /* the first address a socket can be made (and bound) for */
    e->fd = NG_BAD;
    int any = server && (!host || !*host);            /* every address: IPv6 with IPv4 too first, when there is IPv6 */
    for (int pass = any ? 0 : 1; pass < 2 && e->fd == NG_BAD; pass++)
    for (struct addrinfo *q = ai; q && e->fd == NG_BAD; q = q->ai_next) {
        if (pass == 0 && q->ai_family != AF_INET6) continue;
        e->fd = socket(q->ai_family, SOCK_DGRAM, 0);
        if (e->fd == NG_BAD) continue;
        if (q->ai_family == AF_INET6) { int off = 0; setsockopt(e->fd, IPPROTO_IPV6, IPV6_V6ONLY, (const char *)&off, sizeof off); }
        if (server && bind(e->fd, q->ai_addr, (int)q->ai_addrlen) != 0) { ng_closesock(e->fd); e->fd = NG_BAD; continue; }
        use = q;
    }
    if (e->fd == NG_BAD) {
        freeaddrinfo(ai);
        if (server) snprintf(ng_err, sizeof ng_err, "cannot listen on UDP port %d (in use, or needs other rights)", port);
        else snprintf(ng_err, sizeof ng_err, "no UDP socket for '%s'", host ? host : "");
        return -1;
    }
#ifdef _WIN32
    u_long nb = 1; ioctlsocket(e->fd, FIONBIO, &nb);
#else
    fcntl(e->fd, F_SETFL, fcntl(e->fd, F_GETFL, 0) | O_NONBLOCK);
#endif
    int big = 1 << 20;
    setsockopt(e->fd, SOL_SOCKET, SO_RCVBUF, (const char *)&big, sizeof big);
    setsockopt(e->fd, SOL_SOCKET, SO_SNDBUF, (const char *)&big, sizeof big);
    e->server = server; e->game = ng_game_id(game); e->max_peers = server ? max_peers : 1;
    if (psk) { memcpy(e->psk, psk, 32); e->has_psk = 1; }
    e->peers = (NgPeer *)calloc((size_t)e->max_peers, sizeof(NgPeer));
    if (!e->peers) { ng_closesock(e->fd); freeaddrinfo(ai); snprintf(ng_err, sizeof ng_err, "out of memory"); return -1; }
    e->started = ng_now();
    if (server) ng_random(e->secret, 32);
    else {
        NgPeer *p = &e->peers[0];
        memcpy(&p->addr, use->ai_addr, use->ai_addrlen); p->alen = (socklen_t)use->ai_addrlen;
        uint8_t basept[32] = {9}, d[32], z[32];
        if (!ng_random(p->x_sec, 32) || !ng_random(p->nonce, 8) || !ng_random(d, 32) || !ng_random(z, 32)) {
            snprintf(ng_err, sizeof ng_err, "no secure random numbers from the system"); ng_closesock(e->fd); free(e->peers); freeaddrinfo(ai); return -1;
        }
        apsi_x25519(p->x_pub, p->x_sec, basept);
        apsi_mlkem_keygen_internal(2, d, z, p->kem_ek, p->kem_dk);
        p->state = 1; p->last_rx = ng_now();
        ng_hello(e);
    }
    freeaddrinfo(ai);
    e->used = 1;
    return id;
}

/* receive and answer everything waiting; send what is due. Call once a frame (or more often). */
int ng_update(int id) {
    NgEndpoint *e = ng_get(id);
    if (!e) { snprintf(ng_err, sizeof ng_err, "closed"); return -1; }
    uint8_t b[2048];
    for (int k = 0; k < 4096; k++) {
        struct sockaddr_storage from; socklen_t alen = sizeof from;
        int n = (int)recvfrom(e->fd, (char *)b, sizeof b, 0, (struct sockaddr *)&from, &alen);
        if (n <= 0) break;
        if (e->server) ng_server_packet(e, b, n, &from, alen);
        else {
            NgPeer *p = &e->peers[0];
            if (alen == p->alen && !memcmp(&from, &p->addr, alen)) ng_client_packet(e, b, n);   /* only the server */
        }
    }
    double now = ng_now();
    for (int i = 0; i < e->max_peers; i++) {
        NgPeer *p = &e->peers[i];
        if (!p->state) continue;
        if (now - p->last_rx > (p->state == 2 ? NG_TIMEOUT : 5.0)) {          /* silent: gone */
            int was = p->state == 2;
            if (e->server) ng_peer_reset(p); else p->state = 0;
            if (was || !e->server) ng_event(e, 2, i, 1, NULL, 0);
            continue;
        }
        if (!e->server && p->state == 1 && now - e->last_hello > 0.25) ng_hello(e);            /* CONNECT again */
        if (!e->server && p->state == 3 && now - p->last_tx > 0.25) {
            uint8_t r[24]; memcpy(r, p->nonce, 8); memcpy(r + 8, p->cookie, 16);
            ng_send_sealed(e, p, P_RESPONSE, r, 24);
        }
        if (p->state == 2) {
            /* acknowledgements right away when packets came in; a keep-alive at least every 100 ms */
            ng_flush(e, p, p->need_ack || now - p->last_tx > 0.1);
            p->need_ack = 0;
            double late = p->rtt * 4 > 0.25 ? p->rtt * 4 : 0.25;          /* not acknowledged by now: lost */
            for (int k = 0; k < 256; k++)
                if (p->sent_at[k] != 0 && now - p->sent_at[k] > late) { p->sent_at[k] = 0; p->pkts_lost++; }
            uint64_t seen = p->pkts_acked + p->pkts_lost;
            if (seen) p->loss = (double)p->pkts_lost / (double)seen;
        }
    }
    return 0;
}

int ng_send(int id, int peer, int reliable, const uint8_t *d, size_t n) {
    NgEndpoint *e = ng_get(id);
    if (!e) { snprintf(ng_err, sizeof ng_err, "closed"); return -1; }
    if (peer < 0 || peer >= e->max_peers || e->peers[peer].state != 2) { snprintf(ng_err, sizeof ng_err, "player %d is not connected", peer); return -1; }
    NgPeer *p = &e->peers[peer];
    if (!reliable) {
        if (n > NG_MTU - 120) { snprintf(ng_err, sizeof ng_err, "an unreliable message is at most %d bytes (send it reliable=true, or send less: netgame.delta)", NG_MTU - 120); return -1; }
        uint8_t *u = (uint8_t *)realloc(p->unrel, (size_t)p->nunrel + 3 + n);
        if (!u) return -1;
        p->unrel = u; u[p->nunrel] = 0; ng_wr16(u + p->nunrel + 1, (uint32_t)n); memcpy(u + p->nunrel + 3, d, n);
        p->nunrel += 3 + (int)n;
        return 0;
    }
    size_t pieces = n ? (n + NG_FRAG - 1) / NG_FRAG : 1;
    if (p->nout + (int)pieces > NG_RTX) { snprintf(ng_err, sizeof ng_err, "too many reliable messages waiting for player %d (the connection is too slow or lost)", peer); return -1; }
    for (size_t k = 0; k < pieces; k++) {
        size_t off = k * NG_FRAG, len = n - off < NG_FRAG ? n - off : NG_FRAG;
        NgOut *o = &p->out[p->nout++];
        memset(o, 0, sizeof *o);
        o->id = p->msg_tx++; o->more = (uint8_t)(k + 1 < pieces); o->len = (uint16_t)len;
        o->data = (uint8_t *)malloc(len ? len : 1);
        if (len) memcpy(o->data, d + off, len);
    }
    return 0;
}

/* the next event: kind 1 connected, 2 disconnected, 3 message; its length (bytes copied up to cap), or -1: none */
int ng_next(int id, int *kind, int *peer, int *reliable, uint8_t *buf, size_t cap) {
    NgEndpoint *e = ng_get(id);
    if (!e || !e->head) return -1;
    NgEvent *ev = e->head;
    *kind = ev->kind; *peer = ev->peer; *reliable = ev->reliable;
    int n = ev->len;
    if (buf && n > 0) memcpy(buf, ev->data, (size_t)n < cap ? (size_t)n : cap);
    e->head = ev->next;
    if (!e->head) e->tail = NULL;
    free(ev);
    return n;
}

int ng_peek_len(int id) { NgEndpoint *e = ng_get(id); return e && e->head ? e->head->len : -1; }

void ng_stats(int id, int peer, double *rtt_ms, double *loss, double *sent, double *received) {
    NgEndpoint *e = ng_get(id);
    NgPeer *p = e && peer >= 0 && peer < e->max_peers ? &e->peers[peer] : NULL;
    *rtt_ms = p ? p->rtt * 1000.0 : 0; *loss = p ? p->loss : 0;
    *sent = p ? (double)p->bytes_tx : 0; *received = p ? (double)p->bytes_rx : 0;
}

int ng_connected(int id, int peer) {
    NgEndpoint *e = ng_get(id);
    return e && peer >= 0 && peer < e->max_peers && e->peers[peer].state == 2;
}

void ng_kick(int id, int peer) {
    NgEndpoint *e = ng_get(id);
    if (!e || peer < 0 || peer >= e->max_peers || e->peers[peer].state != 2) return;
    for (int k = 0; k < 3; k++) ng_send_sealed(e, &e->peers[peer], P_DISCONNECT, (const uint8_t *)"", 0);
    if (e->server) ng_peer_reset(&e->peers[peer]); else e->peers[peer].state = 0;
}

void ng_close(int id) {
    NgEndpoint *e = ng_get(id);
    if (!e) return;
    for (int i = 0; i < e->max_peers; i++) { if (e->peers[i].state == 2) ng_kick(id, i); ng_peer_reset(&e->peers[i]); }
    while (e->head) { NgEvent *n = e->head->next; free(e->head); e->head = n; }
    ng_closesock(e->fd);
    free(e->peers);
    memset(e, 0, sizeof *e);
}

int ng_port(int id) {                                 /* the port bound (a server given port 0 gets a free one) */
    NgEndpoint *e = ng_get(id);
    if (!e) return -1;
    struct sockaddr_storage a; socklen_t l = sizeof a;
    if (getsockname(e->fd, (struct sockaddr *)&a, &l)) return -1;
    return a.ss_family == AF_INET6 ? ntohs(((struct sockaddr_in6 *)&a)->sin6_port) : ntohs(((struct sockaddr_in *)&a)->sin_port);
}

/* ---- delta: cur as (base XOR cur) in runs: zeros (varint) | literal length (varint) | literal bytes ... */
static size_t ng_vput(uint8_t *o, size_t at, size_t cap, uint64_t v, int *ok) {
    do { if (at >= cap) { *ok = 0; return at; } o[at++] = (uint8_t)((v & 127) | (v > 127 ? 128 : 0)); v >>= 7; } while (v);
    return at;
}
static size_t ng_vget(const uint8_t *d, size_t at, size_t n, uint64_t *v, int *ok) {
    *v = 0;
    for (int sh = 0; sh < 63; sh += 7) {
        if (at >= n) { *ok = 0; return at; }
        uint8_t b = d[at++];
        *v |= (uint64_t)(b & 127) << sh;
        if (!(b & 128)) return at;
    }
    *ok = 0;
    return at;
}

size_t ng_delta_bound(size_t nc) { return 10 + nc + (nc / 4 + 1) * 20; }

/* the delta's length (out holds ng_delta_bound(nc) bytes), or -1 */
long ng_delta(const uint8_t *base, size_t nb, const uint8_t *cur, size_t nc, uint8_t *out, size_t cap) {
    int ok = 1;
    size_t at = ng_vput(out, 0, cap, nc, &ok), i = 0;
#define NG_SAME(k) (((k) < nb ? base[k] : 0) == cur[k])
    while (ok && i < nc) {
        size_t z = i;
        while (z < nc && NG_SAME(z)) z++;
        size_t l = z;
        while (l < nc) {                               /* a literal ends where 4 bytes in a row are unchanged */
            if (NG_SAME(l)) {
                size_t m = l;
                while (m < nc && m < l + 4 && NG_SAME(m)) m++;
                if (m - l >= 4 || m == nc) break;
                l = m;
            } else l++;
        }
        at = ng_vput(out, at, cap, z - i, &ok);
        at = ng_vput(out, at, cap, l - z, &ok);
        if (!ok || at + (l - z) > cap) return -1;
        for (size_t k = z; k < l; k++) out[at++] = cur[k] ^ (k < nb ? base[k] : 0);
        i = l;
    }
#undef NG_SAME
    return ok ? (long)at : -1;
}

long ng_undelta(const uint8_t *base, size_t nb, const uint8_t *d, size_t nd, uint8_t *out, size_t cap) {
    int ok = 1;
    uint64_t nc, z, l;
    size_t at = ng_vget(d, 0, nd, &nc, &ok), i = 0;
    if (!ok || nc > cap) return -1;
    while (ok && i < nc) {
        at = ng_vget(d, at, nd, &z, &ok); at = ng_vget(d, at, nd, &l, &ok);
        if (!ok || i + z + l > nc || at + l > nd) return -1;
        for (uint64_t k = 0; k < z; k++, i++) out[i] = i < nb ? base[i] : 0;
        for (uint64_t k = 0; k < l; k++, i++) out[i] = d[at++] ^ (i < nb ? base[i] : 0);
    }
    return ok && at == nd ? (long)nc : -1;
}
