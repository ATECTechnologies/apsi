/* pcm_decode / pcm_encode: sound samples between bytes and Float32 tensors [frames, channels] (use audio).
   Included from apsi_tensor.c; apsi/pcm.py is the same for apsi run. */
BI(tb_pcm_decode) {   /* pcm_decode(data, bits, channels=1, float=false): -1..1; 8-bit is unsigned (WAV's) */
    (void)self; (void)kw;
    AStr *d = lib_str(a[0], "pcm_decode");
    int64_t bits = n > 1 && a[1].t == T_INT ? a[1].i : 16, ch = n > 2 && a[2].t == T_INT ? a[2].i : 1;
    int fl = n > 3 && a_truthy(a[3]);
    if (ch < 1 || ch > 64) a_error("ValueError", "pcm_decode: channels is 1 to 64");
    if (fl ? (bits != 32 && bits != 64) : (bits != 8 && bits != 16 && bits != 24 && bits != 32))
        a_error("ValueError", "pcm_decode: %lld-bit %s samples are not read", (long long)bits, fl ? "float" : "integer");
    int64_t bpf = bits / 8 * ch, frames = d->len / bpf, sh[2] = {frames, ch};
    ATensor *t = t_new(DT_F32, 2, sh);
    float *o = (float *)t->p; const uint8_t *p = (const uint8_t *)d->s; int64_t m = frames * ch;
    if (fl && bits == 32) memcpy(o, p, (size_t)m * 4);
    else if (fl) for (int64_t i = 0; i < m; i++) { double v; memcpy(&v, p + 8 * i, 8); o[i] = (float)v; }
    else if (bits == 8) for (int64_t i = 0; i < m; i++) o[i] = ((int)p[i] - 128) / 128.0f;
    else if (bits == 16) for (int64_t i = 0; i < m; i++) o[i] = (int16_t)(p[2 * i] | p[2 * i + 1] << 8) / 32768.0f;
    else if (bits == 24) for (int64_t i = 0; i < m; i++) {
        int32_t v = (int32_t)((uint32_t)p[3 * i] << 8 | (uint32_t)p[3 * i + 1] << 16 | (uint32_t)p[3 * i + 2] << 24) >> 8;
        o[i] = v / 8388608.0f;
    } else for (int64_t i = 0; i < m; i++) { int32_t v; memcpy(&v, p + 4 * i, 4); o[i] = (float)(v / 2147483648.0); }
    return a_obj(t);
}
BI(tb_pcm_encode) {   /* pcm_encode(t, bits=16, float=false): x * 2^(bits-1) rounded and clipped, little-endian */
    (void)self; (void)kw;
    int sp = a_ntmp; AV v = as_tensor(a[0]); A_PUSH(v);
    if (on_dev(v)) { v = to_host(v); A_PUSH(v); }
    if (TT(v)->dt != DT_F32) { v = tcopy(TT(v), DT_F32); A_PUSH(v); }
    int64_t bits = n > 1 && a[1].t == T_INT ? a[1].i : 16; int fl = n > 2 && a_truthy(a[2]);
    if (fl ? (bits != 32) : (bits != 8 && bits != 16 && bits != 24 && bits != 32))
        a_error("ValueError", "pcm_encode: %lld-bit %s samples are not written", (long long)bits, fl ? "float" : "integer");
    ATensor *t = TT(v); int64_t m = t->n, b = bits / 8;
    char *out = malloc((size_t)(m * b) + 1); if (!out) a_error("MemoryError", "pcm_encode");
    const float *x = (const float *)t->p; uint8_t *q = (uint8_t *)out;
    for (int64_t i = 0; i < m; i++) {
        float f = x[i]; if (!(f == f)) f = 0.0f;
        if (fl) { memcpy(q + 4 * i, &f, 4); continue; }
        double top = (double)(1LL << (bits - 1)), g = f > 2.0f ? 2.0 : f < -2.0f ? -2.0 : (double)f;
        double r = nearbyint(g * top); if (r > top - 1) r = top - 1; if (r < -top) r = -top;
        int64_t s = (int64_t)r;
        if (bits == 8) q[i] = (uint8_t)(s + 128);
        else if (bits == 16) { q[2 * i] = (uint8_t)s; q[2 * i + 1] = (uint8_t)(s >> 8); }
        else if (bits == 24) { q[3 * i] = (uint8_t)s; q[3 * i + 1] = (uint8_t)(s >> 8); q[3 * i + 2] = (uint8_t)(s >> 16); }
        else { int32_t w = (int32_t)s; memcpy(q + 4 * i, &w, 4); }
    }
    AV r = a_bytes(out, m * b); free(out); a_ntmp = sp;
    return r;
}
