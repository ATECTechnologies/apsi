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

/* ------------------------------------------------------------------ the speakers (use audio: audio.output)
   Linux: ALSA (libasound, opened when a program asks for sound); Windows: waveOut (winmm.dll). 16-bit samples.
   APSI_AUDIO_DEVICE names the ALSA device ("null" in tests: no sound card needed). apsi/pcm.py: the same. */
#define AO_MAX 8
#ifdef _WIN32
typedef struct { uint16_t tag, ch; uint32_t rate, bps; uint16_t align, bits, extra; } AoFmt;
typedef struct AoHdr { char *data; uint32_t len, rec; uintptr_t user; uint32_t flags, loops; struct AoHdr *next; uintptr_t res; } AoHdr;
#define AO_NBUF 8
static struct { void *h; int ch; int64_t frames_per_buf; AoHdr hdr[AO_NBUF]; char *mem; int next; } ao_dev[AO_MAX];
static struct { int tried; uint32_t (WINAPI *open)(void **, uint32_t, const AoFmt *, uintptr_t, uintptr_t, uint32_t);
    uint32_t (WINAPI *prep)(void *, AoHdr *, uint32_t); uint32_t (WINAPI *unprep)(void *, AoHdr *, uint32_t);
    uint32_t (WINAPI *write)(void *, AoHdr *, uint32_t); uint32_t (WINAPI *reset)(void *); uint32_t (WINAPI *close)(void *); } wo;
static int wo_load(void) {
    if (wo.tried) return wo.open != NULL;
    wo.tried = 1; HMODULE lib = LoadLibraryA("winmm.dll"); if (!lib) return 0;
    *(void **)&wo.open = (void *)GetProcAddress(lib, "waveOutOpen"); *(void **)&wo.prep = (void *)GetProcAddress(lib, "waveOutPrepareHeader");
    *(void **)&wo.unprep = (void *)GetProcAddress(lib, "waveOutUnprepareHeader"); *(void **)&wo.write = (void *)GetProcAddress(lib, "waveOutWrite");
    *(void **)&wo.reset = (void *)GetProcAddress(lib, "waveOutReset"); *(void **)&wo.close = (void *)GetProcAddress(lib, "waveOutClose");
    return wo.open && wo.prep && wo.unprep && wo.write && wo.reset && wo.close;
}
static int ao_open(int64_t rate, int64_t ch, int64_t latency) {
    if (!wo_load()) return 0;
    int s = 1; while (s < AO_MAX && ao_dev[s].h) s++; if (s >= AO_MAX) return 0;
    AoFmt f = {1, (uint16_t)ch, (uint32_t)rate, (uint32_t)(rate * ch * 2), (uint16_t)(ch * 2), 16, 0};
    void *h = NULL; if (wo.open(&h, 0xFFFFFFFFu /* WAVE_MAPPER */, &f, 0, 0, 0) != 0) return 0;
    int64_t fpb = latency / AO_NBUF; if (fpb < 64) fpb = 64;
    ao_dev[s].h = h; ao_dev[s].ch = (int)ch; ao_dev[s].frames_per_buf = fpb; ao_dev[s].next = 0;
    ao_dev[s].mem = calloc(AO_NBUF, (size_t)(fpb * ch * 2));
    for (int i = 0; i < AO_NBUF; i++) { AoHdr *x = &ao_dev[s].hdr[i]; memset(x, 0, sizeof *x); x->data = ao_dev[s].mem + (size_t)i * (size_t)(fpb * ch * 2); x->flags = 1 /* WHDR_DONE */; }
    return s;
}
static int64_t ao_space(int s) { int64_t k = 0; for (int i = 0; i < AO_NBUF; i++) if (ao_dev[s].hdr[i].flags & 1) k += ao_dev[s].frames_per_buf; return k; }
static int64_t ao_write(int s, const char *p, int64_t frames) {
    int64_t done = 0, bpf = ao_dev[s].ch * 2;
    while (done < frames) {
        AoHdr *x = &ao_dev[s].hdr[ao_dev[s].next];
        if (!(x->flags & 1)) break;                                   /* that buffer still playing: full */
        if (x->flags & 2 /* WHDR_PREPARED */) wo.unprep(ao_dev[s].h, x, sizeof *x);
        int64_t k = frames - done; if (k > ao_dev[s].frames_per_buf) k = ao_dev[s].frames_per_buf;
        memcpy(x->data, p + done * bpf, (size_t)(k * bpf)); x->len = (uint32_t)(k * bpf); x->flags = 0;
        wo.prep(ao_dev[s].h, x, sizeof *x); wo.write(ao_dev[s].h, x, sizeof *x);
        ao_dev[s].next = (ao_dev[s].next + 1) % AO_NBUF; done += k;
    }
    return done;
}
static void ao_close(int s) {
    wo.reset(ao_dev[s].h);
    for (int i = 0; i < AO_NBUF; i++) if (ao_dev[s].hdr[i].flags & 2) wo.unprep(ao_dev[s].h, &ao_dev[s].hdr[i], sizeof(AoHdr));
    wo.close(ao_dev[s].h); free(ao_dev[s].mem); ao_dev[s].h = NULL;
}
#elif defined(__APPLE__)
static int ao_open(int64_t rate, int64_t ch, int64_t latency) { (void)rate; (void)ch; (void)latency; return 0; }
static int64_t ao_space(int s) { (void)s; return 0; }
static int64_t ao_write(int s, const char *p, int64_t frames) { (void)s; (void)p; (void)frames; return 0; }
static void ao_close(int s) { (void)s; }
static struct { void *h; int ch; } ao_dev[AO_MAX];
#else
static struct { void *h; int ch; } ao_dev[AO_MAX];
static struct { int tried; int (*open)(void **, const char *, int, int); int (*set)(void *, int, int, unsigned, unsigned, int, unsigned);
    long (*avail)(void *); long (*writei)(void *, const void *, unsigned long); int (*recover)(void *, int, int);
    int (*drain)(void *); int (*close)(void *); } al;
static int al_load(void) {
    if (al.tried) return al.open != NULL;
    al.tried = 1; void *lib = dlopen("libasound.so.2", RTLD_NOW | RTLD_LOCAL); if (!lib) return 0;
    *(void **)&al.open = dlsym(lib, "snd_pcm_open"); *(void **)&al.set = dlsym(lib, "snd_pcm_set_params");
    *(void **)&al.avail = dlsym(lib, "snd_pcm_avail_update"); *(void **)&al.writei = dlsym(lib, "snd_pcm_writei");
    *(void **)&al.recover = dlsym(lib, "snd_pcm_recover"); *(void **)&al.drain = dlsym(lib, "snd_pcm_drain");
    *(void **)&al.close = dlsym(lib, "snd_pcm_close");
    if (!(al.open && al.set && al.avail && al.writei && al.recover && al.close)) { al.open = NULL; return 0; }
    return 1;
}
static int ao_open(int64_t rate, int64_t ch, int64_t latency) {
    if (!al_load()) return 0;
    int s = 1; while (s < AO_MAX && ao_dev[s].h) s++; if (s >= AO_MAX) return 0;
    const char *dev = getenv("APSI_AUDIO_DEVICE"); void *h = NULL;
    if (al.open(&h, dev && *dev ? dev : "default", 0 /* PLAYBACK */, 1 /* NONBLOCK */) < 0) return 0;
    unsigned lat_us = (unsigned)(latency * 1000000 / (rate > 0 ? rate : 48000));
    if (al.set(h, 2 /* S16_LE */, 3 /* RW_INTERLEAVED */, (unsigned)ch, (unsigned)rate, 1, lat_us) < 0) { al.close(h); return 0; }
    ao_dev[s].h = h; ao_dev[s].ch = (int)ch; return s;
}
static int64_t ao_space(int s) { long k = al.avail(ao_dev[s].h); if (k < 0) { al.recover(ao_dev[s].h, (int)k, 1); k = al.avail(ao_dev[s].h); } return k < 0 ? 0 : k; }
static int64_t ao_write(int s, const char *p, int64_t frames) {
    int64_t done = 0;
    while (done < frames) {
        long k = al.writei(ao_dev[s].h, p + done * ao_dev[s].ch * 2, (unsigned long)(frames - done));
        if (k == -11 /* EAGAIN: full */) break;
        if (k < 0) { if (al.recover(ao_dev[s].h, (int)k, 1) < 0) break; continue; }
        done += k;
    }
    return done;
}
static void ao_close(int s) { if (al.drain) al.drain(ao_dev[s].h); al.close(ao_dev[s].h); ao_dev[s].h = NULL; }
#endif
static int ao_ok(AV v) { return v.t == T_INT && v.i > 0 && v.i < AO_MAX && ao_dev[v.i].h; }
BI(tb_audio_out) {   /* audio_device("open", rate, ch, latency) / ("space", h) / ("write", h, bytes) / ("close", h) */
    (void)self; (void)kw;
    const char *op = lib_str(a[0], "audio")->s;
    if (!strcmp(op, "open")) return a_int(ao_open(n > 1 ? a[1].i : 48000, n > 2 ? a[2].i : 2, n > 3 ? a[3].i : 2048));
    if (n < 2 || !ao_ok(a[1])) return a_int(0);
    int s = (int)a[1].i;
    if (!strcmp(op, "space")) return a_int(ao_space(s));
    if (!strcmp(op, "write")) { AStr *d = lib_str(a[2], "audio"); return a_int(ao_write(s, d->s, d->len / (ao_dev[s].ch * 2))); }
    if (!strcmp(op, "close")) { ao_close(s); return a_int(0); }
    a_error("ValueError", "audio: unknown device operation %s", op);
}
