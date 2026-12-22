/* use netgame in compiled programs: the builtins behind aot/lib/netgame.apsi (apsi_netgame.c does the work) */

BI(lb_ng_open) {                                       /* __ng_open(server, host, port, max_players, key, game) */
    (void)self; (void)kw; (void)n;
    int server = a_truthy(a[0]);
    const char *host = a[1].t == T_NONE ? "" : STR(a[1])->s;
    int64_t port = a[2].i;
    if (server) a_listen_check(*host ? host : "0.0.0.0", port, "netgame.host() (listening)");
    else if (a_policy_on()) a_net_check(*host ? host : "0.0.0.0", port, "netgame.connect()");
    uint8_t k[32], *kp = NULL;
    if (a[4].t != T_NONE) {                            /* any length: SHA3-256 of it (as apsi/netgame.py) */
        if (!a_is(a[4], O_BYTES) && !a_is(a[4], O_STR)) a_error("TypeError", "netgame: key is Bytes or a Str, not %s", a_tname(a[4]));
        AStr *ks = STR(a[4]);
        pq_hash(256, k, 32, (const uint8_t *)ks->s, (size_t)ks->len, NULL, 0, NULL, 0);
        kp = k;
    }
    int id = ng_open(server, host, (int)port, (int)a[3].i, STR(a[5])->s, kp);
    memset(k, 0, sizeof k);
    if (id <= 0) a_error("ConnectionError", "netgame.%s: %s", server ? "host" : "connect", ng_error());
    return a_int(id);
}

BI(lb_ng_update) {                                     /* -> [("connect", p), ("disconnect", p), ("message", p, data, reliable)] */
    (void)self; (void)kw; (void)n;
    int id = (int)a[0].i;
    ng_update(id);
    AV out = a_list(0, NULL);
    int sp = a_ntmp; A_PUSH(out);
    for (;;) {
        int need = ng_peek_len(id);
        if (need < 0) break;
        uint8_t *buf = (uint8_t *)malloc((size_t)(need > 0 ? need : 1));
        int kind, peer, rel;
        int len = ng_next(id, &kind, &peer, &rel, buf, (size_t)(need > 0 ? need : 1));
        AV ev;
        if (kind == 3) {
            AV it[4] = {a_str("message"), a_int(peer), a_bytes((const char *)buf, len), a_bool(rel)};
            ev = a_tuple(4, it);
        } else {
            AV it[2] = {a_str(kind == 1 ? "connect" : "disconnect"), a_int(peer)};
            ev = a_tuple(2, it);
        }
        free(buf);
        a_list_append((AList *)out.o, ev);
    }
    a_ntmp = sp;
    return out;
}

BI(lb_ng_send) {                                       /* __ng_send(id, peer, data, reliable) */
    (void)self; (void)kw; (void)n;
    if (!a_is(a[2], O_BYTES) && !a_is(a[2], O_STR)) a_error("TypeError", "netgame.send: data is Bytes or a Str, not %s", a_tname(a[2]));
    AStr *d = STR(a[2]);
    if (ng_send((int)a[0].i, (int)a[1].i, a_truthy(a[3]), (const uint8_t *)d->s, (size_t)d->len) != 0)
        a_error("ConnectionError", "netgame.send: %s", ng_error());
    return A_NONE;
}

BI(lb_ng_info) {                                       /* __ng_info(id, what, peer): connected, port, stats, kick, close */
    (void)self; (void)kw; (void)n;
    int id = (int)a[0].i, peer = (int)a[2].i;
    const char *w = STR(a[1])->s;
    if (!strcmp(w, "connected")) return a_bool(ng_connected(id, peer));
    if (!strcmp(w, "port")) return a_int(ng_port(id));
    if (!strcmp(w, "kick")) { ng_kick(id, peer); return A_NONE; }
    if (!strcmp(w, "close")) { ng_close(id); return A_NONE; }
    double r, l, s, rc;
    ng_stats(id, peer, &r, &l, &s, &rc);
    AV it[4] = {a_float(r), a_float(l), a_int((int64_t)s), a_int((int64_t)rc)};
    return a_tuple(4, it);
}

BI(lb_ng_delta) {                                      /* __ng_delta(base, current, back) */
    (void)self; (void)kw; (void)n;
    AStr *b = STR(a[0]), *c = STR(a[1]);
    if (!a_truthy(a[2])) {
        size_t cap = ng_delta_bound((size_t)c->len);
        uint8_t *o = (uint8_t *)malloc(cap);
        long k = ng_delta((const uint8_t *)b->s, (size_t)b->len, (const uint8_t *)c->s, (size_t)c->len, o, cap);
        AV r = a_bytes((const char *)o, k < 0 ? 0 : k);
        free(o);
        if (k < 0) a_error("ValueError", "netgame.delta: failed");
        return r;
    }
    for (size_t cap = 1 << 20;; cap *= 8) {
        uint8_t *o = (uint8_t *)malloc(cap);
        long k = ng_undelta((const uint8_t *)b->s, (size_t)b->len, (const uint8_t *)c->s, (size_t)c->len, o, cap);
        if (k >= 0) { AV r = a_bytes((const char *)o, k); free(o); return r; }
        free(o);
        if (cap >= ((size_t)1 << 30)) a_error("ValueError", "netgame.undelta: not a delta of this base");
    }
}

static const TEnt ng_builtins[] = {
    {"__ng_open", lb_ng_open}, {"__ng_update", lb_ng_update}, {"__ng_send", lb_ng_send}, {"__ng_info", lb_ng_info},
    {"__ng_delta", lb_ng_delta}, {NULL, NULL}};
