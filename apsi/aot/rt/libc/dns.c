/* Apsi's C library: addresses and names. getaddrinfo reads /etc/hosts, then asks the name servers of
   /etc/resolv.conf itself (DNS over UDP, TCP when the answer is truncated; the search list for short names). */
#include "sys.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <netdb.h>

void *malloc(size_t); void free(void *); void *calloc(size_t, size_t); void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t); size_t strlen(const char *); int strcmp(const char *, const char *);
int strcasecmp(const char *, const char *); char *strdup(const char *); int snprintf(char *, size_t, const char *, ...);
int memcmp(const void *, const void *, size_t);
#define AF_INET 2
#define AF_INET6 10

/* ---- text <-> address */
static int pton4(const char *s, unsigned char *out) {
    int n = 0;
    for (int k = 0; k < 4; k++) {
        if (*s < '0' || *s > '9') return 0;
        int v = 0, digits = 0;
        while (*s >= '0' && *s <= '9') { v = v * 10 + (*s++ - '0'); if (++digits > 3 || v > 255) return 0; }
        out[n++] = (unsigned char)v;
        if (k < 3) { if (*s != '.') return 0; s++; }
    }
    return *s == 0;
}
static int hexv(int c) { return c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1; }
static int pton6(const char *s, unsigned char *out) {
    unsigned short w[8]; int n = 0, gap = -1;
    if (s[0] == ':' && s[1] == ':') { gap = 0; s += 2; if (!*s) goto done; }
    for (;;) {
        const char *st = s;
        int v = 0, digits = 0;
        while (hexv((unsigned char)*s) >= 0) { v = v * 16 + hexv((unsigned char)*s++); if (++digits > 4) return 0; }
        if (*s == '.' && n <= 6) {                         /* an IPv4 tail */
            unsigned char v4[4];
            if (!pton4(st, v4)) return 0;
            w[n++] = (unsigned short)(v4[0] << 8 | v4[1]); w[n++] = (unsigned short)(v4[2] << 8 | v4[3]);
            break;
        }
        if (!digits) return 0;
        if (n >= 8) return 0;
        w[n++] = (unsigned short)v;
        if (!*s) break;
        if (*s != ':') return 0;
        s++;
        if (*s == ':') { if (gap >= 0) return 0; gap = n; s++; if (!*s) break; }
    }
done:
    if (gap < 0 && n != 8) return 0;
    if (gap >= 0 && n > 7) return 0;
    unsigned short full[8] = {0};
    if (gap < 0) for (int k = 0; k < 8; k++) full[k] = w[k];
    else {
        for (int k = 0; k < gap; k++) full[k] = w[k];
        for (int k = gap; k < n; k++) full[8 - (n - k)] = w[k];
    }
    for (int k = 0; k < 8; k++) { out[2 * k] = (unsigned char)(full[k] >> 8); out[2 * k + 1] = (unsigned char)full[k]; }
    return 1;
}
int inet_pton(int af, const char *s, void *d) {
    if (af == AF_INET) return pton4(s, (unsigned char *)d);
    if (af == AF_INET6) return pton6(s, (unsigned char *)d);
    *__errno_location() = 97;
    return -1;
}
const char *inet_ntop(int af, const void *a, char *b, socklen_t n) {
    const unsigned char *p = (const unsigned char *)a;
    char t[64];
    if (af == AF_INET) snprintf(t, sizeof t, "%d.%d.%d.%d", p[0], p[1], p[2], p[3]);
    else if (af == AF_INET6) {
        unsigned short w[8];
        for (int k = 0; k < 8; k++) w[k] = (unsigned short)(p[2 * k] << 8 | p[2 * k + 1]);
        int best = -1, bl = 0;                              /* the longest run of zero words (2 or more) */
        for (int k = 0; k < 8; ) {
            if (!w[k]) { int j = k; while (j < 8 && !w[j]) j++; if (j - k > bl && j - k >= 2) { best = k; bl = j - k; } k = j; }
            else k++;
        }
        int o = 0;
        if (best == 0 && bl == 5 && w[5] == 0xffff) {       /* ::ffff:a.b.c.d */
            snprintf(t, sizeof t, "::ffff:%d.%d.%d.%d", p[12], p[13], p[14], p[15]);
        } else {
            for (int k = 0; k < 8; k++) {
                if (k == best) { t[o++] = ':'; if (k == 0) t[o++] = ':'; k += bl - 1; continue; }
                o += snprintf(t + o, sizeof t - (size_t)o, "%x", w[k]);
                if (k < 7) t[o++] = ':';
            }
            t[o] = 0;
        }
    } else { *__errno_location() = 97; return 0; }
    size_t k = strlen(t);
    if (k >= n) { *__errno_location() = 28; return 0; }
    memcpy(b, t, k + 1);
    return b;
}
in_addr_t inet_addr(const char *s) { unsigned char a[4]; if (!pton4(s, a)) return 0xffffffffu; in_addr_t v; memcpy(&v, a, 4); return v; }
int inet_aton(const char *s, struct in_addr *a) { return pton4(s, (unsigned char *)&a->s_addr); }
char *inet_ntoa(struct in_addr a) { static __thread char b[16]; inet_ntop(AF_INET, &a, b, sizeof b); return b; }

/* ---- results */
typedef struct { int family; unsigned char addr[16]; } Addr;
#define MAXA 32
static int add_addr(Addr *out, int n, int fam, const unsigned char *a) {
    int len = fam == AF_INET ? 4 : 16;
    for (int k = 0; k < n; k++) if (out[k].family == fam && !memcmp(out[k].addr, a, (size_t)len)) return n;
    if (n >= MAXA) return n;
    out[n].family = fam; memcpy(out[n].addr, a, (size_t)len);
    return n + 1;
}

/* /etc/hosts: the addresses listed for name */
static int from_hosts(const char *name, int fam, Addr *out, int n) {
    long fd = __sc4(SYS_openat, -100, "/etc/hosts", 02000000, 0);
    if (fd < 0) return n;
    static char buf[65536];
    long len = 0, r;
    while (len < (long)sizeof buf - 1 && (r = __sc3(SYS_read, fd, buf + len, sizeof buf - 1 - (size_t)len)) > 0) len += r;
    __sc1(SYS_close, fd);
    buf[len] = 0;
    char *p = buf;
    while (*p) {
        char *line = p;
        while (*p && *p != '\n') p++;
        if (*p) *p++ = 0;
        char *h = line; while (*h && *h != '#') h++; *h = 0;
        char *tok[16]; int nt = 0;
        for (char *q = line; *q && nt < 16; ) {
            while (*q == ' ' || *q == '\t' || *q == '\r') *q++ = 0;
            if (!*q) break;
            tok[nt++] = q;
            while (*q && *q != ' ' && *q != '\t' && *q != '\r') q++;
        }
        if (nt < 2) continue;
        int hit = 0;
        for (int k = 1; k < nt; k++) if (!strcasecmp(tok[k], name)) hit = 1;
        if (!hit) continue;
        unsigned char a[16];
        if (pton4(tok[0], a) && fam != AF_INET6) n = add_addr(out, n, AF_INET, a);
        else if (pton6(tok[0], a) && fam != AF_INET) n = add_addr(out, n, AF_INET6, a);
    }
    return n;
}

/* ---- DNS */
typedef struct { unsigned char addr[16]; int fam; } NS;
static int read_conf(NS *ns, char search[6][256], int *nsearch, int *ndots, int *timeout, int *attempts) {
    int n = 0; *nsearch = 0; *ndots = 1; *timeout = 5; *attempts = 2;
    long fd = __sc4(SYS_openat, -100, "/etc/resolv.conf", 02000000, 0);
    if (fd >= 0) {
        static char buf[8192];
        long len = __sc3(SYS_read, fd, buf, sizeof buf - 1);
        __sc1(SYS_close, fd);
        if (len < 0) len = 0;
        buf[len] = 0;
        for (char *p = buf; *p; ) {
            char *line = p;
            while (*p && *p != '\n') p++;
            if (*p) *p++ = 0;
            char *tok[8]; int nt = 0;
            for (char *q = line; *q && nt < 8; ) {
                while (*q == ' ' || *q == '\t' || *q == '\r') *q++ = 0;
                if (!*q || *q == '#' || *q == ';') break;
                tok[nt++] = q;
                while (*q && *q != ' ' && *q != '\t' && *q != '\r') q++;
            }
            if (nt >= 2 && !strcmp(tok[0], "nameserver") && n < 3) {
                if (pton4(tok[1], ns[n].addr)) ns[n++].fam = AF_INET;
                else if (pton6(tok[1], ns[n].addr)) ns[n++].fam = AF_INET6;
            } else if (nt >= 2 && (!strcmp(tok[0], "search") || !strcmp(tok[0], "domain"))) {
                *nsearch = 0;
                for (int k = 1; k < nt && *nsearch < 6; k++) {
                    size_t l = strlen(tok[k]);
                    if (l < 255) { memcpy(search[*nsearch], tok[k], l + 1); (*nsearch)++; }
                }
            } else if (nt >= 2 && !strcmp(tok[0], "options")) {
                for (int k = 1; k < nt; k++) {
                    const char *o = tok[k];
                    if (!memcmp(o, "ndots:", 6)) *ndots = o[6] - '0';
                    else if (!memcmp(o, "timeout:", 8)) { int v = 0; for (const char *c = o + 8; *c >= '0' && *c <= '9'; c++) v = v * 10 + (*c - '0'); if (v > 0) *timeout = v; }
                    else if (!memcmp(o, "attempts:", 9)) { int v = o[9] - '0'; if (v > 0) *attempts = v; }
                }
            }
        }
    }
    if (!n) { ns[0].fam = AF_INET; ns[0].addr[0] = 127; ns[0].addr[1] = 0; ns[0].addr[2] = 0; ns[0].addr[3] = 1; n = 1; }
    return n;
}
static int make_query(unsigned char *q, const char *name, int type, unsigned short id) {
    int n = 0;
    q[n++] = (unsigned char)(id >> 8); q[n++] = (unsigned char)id;
    q[n++] = 1; q[n++] = 0;                                 /* recursion desired */
    q[n++] = 0; q[n++] = 1; q[n++] = 0; q[n++] = 0; q[n++] = 0; q[n++] = 0; q[n++] = 0; q[n++] = 0;
    const char *p = name;
    while (*p) {
        const char *d = p; while (*d && *d != '.') d++;
        int l = (int)(d - p);
        if (l == 0 || l > 63 || n + l + 2 > 300) return -1;
        q[n++] = (unsigned char)l; memcpy(q + n, p, (size_t)l); n += l;
        p = *d ? d + 1 : d;
    }
    q[n++] = 0;
    q[n++] = 0; q[n++] = (unsigned char)type; q[n++] = 0; q[n++] = 1;
    return n;
}
static int skip_name(const unsigned char *m, int len, int p) {
    while (p < len) {
        int l = m[p];
        if (!l) return p + 1;
        if ((l & 0xC0) == 0xC0) return p + 2;
        p += l + 1;
    }
    return -1;
}
/* the answer's addresses of the type asked for; -1: no such name; -2: failure */
static int parse_answer(const unsigned char *m, int len, unsigned short id, int type, Addr *out, int *n) {
    if (len < 12 || (m[0] << 8 | m[1]) != id) return -2;
    int rcode = m[3] & 15;
    if (rcode == 3) return -1;
    if (rcode) return -2;
    int qd = m[4] << 8 | m[5], an = m[6] << 8 | m[7];
    int p = 12;
    for (int k = 0; k < qd; k++) { p = skip_name(m, len, p); if (p < 0) return -2; p += 4; }
    for (int k = 0; k < an && p < len; k++) {
        p = skip_name(m, len, p);
        if (p < 0 || p + 10 > len) return -2;
        int t = m[p] << 8 | m[p + 1], rdl = m[p + 8] << 8 | m[p + 9];
        p += 10;
        if (p + rdl > len) return -2;
        if (t == type && type == 1 && rdl == 4) *n = add_addr(out, *n, AF_INET, m + p);
        if (t == type && type == 28 && rdl == 16) *n = add_addr(out, *n, AF_INET6, m + p);
        p += rdl;
    }
    return 0;
}
static int query_tcp(const NS *s, const unsigned char *q, int ql, unsigned char *ans, int cap, int timeout) {
    long fd = __sc3(SYS_socket, s->fam, 1 | 02000000, 0);
    if (fd < 0) return -1;
    unsigned char sa[28] = {0}; int sl;
    if (s->fam == AF_INET) { sa[0] = AF_INET; sa[2] = 0; sa[3] = 53; memcpy(sa + 4, s->addr, 4); sl = 16; }
    else { sa[0] = AF_INET6; sa[2] = 0; sa[3] = 53; memcpy(sa + 8, s->addr, 16); sl = 28; }
    struct { long s, us; } tv = {timeout, 0};
    __sc5(SYS_setsockopt, fd, 1, 20, &tv, sizeof tv);       /* SO_RCVTIMEO */
    __sc5(SYS_setsockopt, fd, 1, 21, &tv, sizeof tv);       /* SO_SNDTIMEO */
    int got = -1;
    if (__sc3(SYS_connect, fd, sa, sl) == 0) {
        unsigned char lenb[2] = {(unsigned char)(ql >> 8), (unsigned char)ql};
        if (__sc6(SYS_sendto, fd, lenb, 2, 0, 0, 0) == 2 && __sc6(SYS_sendto, fd, q, ql, 0, 0, 0) == ql) {
            unsigned char lb[2]; int k = 0;
            while (k < 2) { long r = __sc6(SYS_recvfrom, fd, lb + k, 2 - k, 0, 0, 0); if (r <= 0) break; k += (int)r; }
            if (k == 2) {
                int want = lb[0] << 8 | lb[1];
                if (want <= cap) {
                    k = 0;
                    while (k < want) { long r = __sc6(SYS_recvfrom, fd, ans + k, want - k, 0, 0, 0); if (r <= 0) break; k += (int)r; }
                    if (k == want) got = want;
                }
            }
        }
    }
    __sc1(SYS_close, fd);
    return got;
}
static int dns_lookup(const char *name, int type, Addr *out, int *n) {
    NS ns[3]; char search[6][256]; int nsearch, ndots, timeout, attempts;
    int nns = read_conf(ns, search, &nsearch, &ndots, &timeout, &attempts);
    int dots = 0; for (const char *c = name; *c; c++) dots += *c == '.';
    size_t nl = strlen(name);
    int absolute = nl && name[nl - 1] == '.';
    char names[8][512]; int nn = 0;
    if (absolute || dots >= ndots) { snprintf(names[nn++], 512, "%.*s", (int)(absolute ? nl - 1 : nl), name); }
    if (!absolute) for (int k = 0; k < nsearch && nn < 7; k++) snprintf(names[nn++], 512, "%s.%s", name, search[k]);
    if (!absolute && dots < ndots) snprintf(names[nn++], 512, "%s", name);
    int result = -1;
    for (int which = 0; which < nn; which++) {
        unsigned char q[320], ans[4096];
        unsigned short id;
        __sc3(SYS_getrandom, &id, sizeof id, 0);
        int ql = make_query(q, names[which], type, id);
        if (ql < 0) continue;
        int answered = 0;
        for (int att = 0; att < attempts && !answered; att++)
            for (int s = 0; s < nns && !answered; s++) {
                long fd = __sc3(SYS_socket, ns[s].fam, 2 | 02000000, 0);
                if (fd < 0) continue;
                unsigned char sa[28] = {0}; int sl;
                if (ns[s].fam == AF_INET) { sa[0] = AF_INET; sa[3] = 53; memcpy(sa + 4, ns[s].addr, 4); sl = 16; }
                else { sa[0] = AF_INET6; sa[3] = 53; memcpy(sa + 8, ns[s].addr, 16); sl = 28; }
                if (__sc3(SYS_connect, fd, sa, sl) == 0 && __sc6(SYS_sendto, fd, q, ql, 0, 0, 0) == ql) {
                    struct { int fd; short ev, rev; } pf = {(int)fd, 1, 0};
                    long pr = __sc3(SYS_poll, &pf, 1, timeout * 1000);
                    if (pr > 0) {
                        long r = __sc6(SYS_recvfrom, fd, ans, sizeof ans, 0, 0, 0);
                        if (r >= 12) {
                            int len = (int)r;
                            if (ans[2] & 2) len = query_tcp(&ns[s], q, ql, ans, sizeof ans, timeout);   /* truncated */
                            if (len >= 12) {
                                int pa = parse_answer(ans, len, id, type, out, n);
                                if (pa == 0) { answered = 1; result = 0; }
                                else if (pa == -1) { answered = 1; }     /* (no such name here: the next name) */
                            }
                        }
                    }
                }
                __sc1(SYS_close, fd);
            }
        if (*n) return 0;
        (void)result;
    }
    return *n ? 0 : -1;
}

/* ---- getaddrinfo */
static int service_port(const char *s, int *port) {
    if (!s) { *port = 0; return 0; }
    int v = 0, digits = 0;
    for (const char *c = s; *c; c++) { if (*c < '0' || *c > '9') { digits = -1; break; } v = v * 10 + (*c - '0'); digits++; }
    if (digits > 0) { if (v > 65535) return -1; *port = v; return 0; }
    static const struct { const char *n; int p; } known[] = {{"http", 80}, {"https", 443}, {"ftp", 21}, {"ssh", 22},
        {"smtp", 25}, {"domain", 53}, {"pop3", 110}, {"imap", 143}, {"imaps", 993}, {"pop3s", 995}, {"telnet", 23}};
    for (size_t k = 0; k < sizeof known / sizeof known[0]; k++) if (!strcmp(known[k].n, s)) { *port = known[k].p; return 0; }
    return -1;
}
int getaddrinfo(const char *node, const char *service, const struct addrinfo *hints, struct addrinfo **res) {
    int fam = hints ? hints->ai_family : 0, st = hints ? hints->ai_socktype : 0, pr = hints ? hints->ai_protocol : 0;
    int flags = hints ? hints->ai_flags : 0;
    if (fam != 0 && fam != AF_INET && fam != AF_INET6) return -6;      /* EAI_FAMILY */
    if (!node && !service) return -2;
    int port;
    if (service_port(service, &port)) return -8;                        /* EAI_SERVICE */
    Addr a[MAXA]; int n = 0;
    unsigned char b[16];
    if (!node) {
        memset(b, 0, 16);
        if (!(flags & 1)) { if (fam != AF_INET6) { b[0] = 127; b[3] = 1; n = add_addr(a, n, AF_INET, b); memset(b, 0, 16); b[15] = 1; if (fam != AF_INET) n = add_addr(a, n, AF_INET6, b); } else { b[15] = 1; n = add_addr(a, n, AF_INET6, b); } }
        else { if (fam != AF_INET6) n = add_addr(a, n, AF_INET, b); if (fam != AF_INET) n = add_addr(a, n, AF_INET6, b); }
    } else if (pton4(node, b)) { if (fam == AF_INET6) return -2; n = add_addr(a, n, AF_INET, b); }
    else if (pton6(node, b)) { if (fam == AF_INET) return -2; n = add_addr(a, n, AF_INET6, b); }
    else if (flags & 4) return -2;                                      /* AI_NUMERICHOST */
    else {
        if (!strcasecmp(node, "localhost") || !strcasecmp(node, "localhost.")) {
            memset(b, 0, 16);
            if (fam != AF_INET6) { b[0] = 127; b[3] = 1; n = add_addr(a, n, AF_INET, b); }
            memset(b, 0, 16); b[15] = 1;
            if (fam != AF_INET) n = add_addr(a, n, AF_INET6, b);
        } else n = from_hosts(node, fam, a, n);
        if (!n) {
            if (fam != AF_INET6) dns_lookup(node, 1, a, &n);
            if (fam != AF_INET) { int m = n; dns_lookup(node, 28, a, &n); (void)m; }
            if (!n) return -2;                                           /* EAI_NONAME */
        }
    }
    struct addrinfo *head = 0, **tail = &head;
    static const int types[2][2] = {{1, 6}, {2, 17}};
    for (int k = 0; k < n; k++)
        for (int t = 0; t < 2; t++) {
            if (st && st != types[t][0]) continue;
            if (!st && pr && pr != types[t][1]) continue;
            size_t sl = a[k].family == AF_INET ? sizeof(struct sockaddr_in) : sizeof(struct sockaddr_in6);
            struct addrinfo *ai = (struct addrinfo *)calloc(1, sizeof *ai + sl);
            if (!ai) { while (head) { struct addrinfo *nx = head->ai_next; free(head->ai_canonname); free(head); head = nx; } return -10; }
            ai->ai_family = a[k].family; ai->ai_socktype = st ? st : types[t][0]; ai->ai_protocol = pr ? pr : types[t][1];
            ai->ai_addrlen = (socklen_t)sl;
            ai->ai_addr = (struct sockaddr *)(ai + 1);
            unsigned char *s = (unsigned char *)ai->ai_addr;
            s[0] = (unsigned char)a[k].family; s[2] = (unsigned char)(port >> 8); s[3] = (unsigned char)port;
            if (a[k].family == AF_INET) memcpy(s + 4, a[k].addr, 4); else memcpy(s + 8, a[k].addr, 16);
            if ((flags & 2) && !head && node) ai->ai_canonname = strdup(node);
            *tail = ai; tail = &ai->ai_next;
        }
    *res = head;
    return head ? 0 : -2;
}
void freeaddrinfo(struct addrinfo *ai) { while (ai) { struct addrinfo *n = ai->ai_next; free(ai->ai_canonname); free(ai); ai = n; } }
const char *gai_strerror(int e) {
    switch (e) {
    case -1: return "Bad value for ai_flags";
    case -2: return "Name or service not known";
    case -3: return "Temporary failure in name resolution";
    case -4: return "Non-recoverable failure in name resolution";
    case -6: return "ai_family not supported";
    case -7: return "ai_socktype not supported";
    case -8: return "Servname not supported for ai_socktype";
    case -10: return "Memory allocation failure";
    case -11: return "System error";
    }
    return "Unknown error";
}
int getnameinfo(const struct sockaddr *sa, socklen_t sl, char *host, socklen_t hl, char *serv, socklen_t svl, int flags) {
    (void)sl; (void)flags;
    const unsigned char *s = (const unsigned char *)sa;
    int fam = s[0] | s[1] << 8;
    if (host && hl) { if (!inet_ntop(fam, fam == AF_INET ? s + 4 : s + 8, host, hl)) return -6; }
    if (serv && svl) snprintf(serv, svl, "%d", s[2] << 8 | s[3]);
    return 0;
}
struct hostent *gethostbyname(const char *name) {
    static struct hostent h; static char *list[9]; static unsigned char addrs[8][4]; static char nm[256];
    struct addrinfo hints, *r = 0;
    memset(&hints, 0, sizeof hints); hints.ai_family = AF_INET; hints.ai_socktype = 1;
    if (getaddrinfo(name, 0, &hints, &r)) return 0;
    int k = 0;
    for (struct addrinfo *p = r; p && k < 8; p = p->ai_next) { memcpy(addrs[k], (unsigned char *)p->ai_addr + 4, 4); list[k] = (char *)addrs[k]; k++; }
    list[k] = 0;
    freeaddrinfo(r);
    snprintf(nm, sizeof nm, "%s", name);
    h.h_name = nm; h.h_aliases = list + k; h.h_addrtype = AF_INET; h.h_length = 4; h.h_addr_list = list;
    return &h;
}
