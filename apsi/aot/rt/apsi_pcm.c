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
/* the kernel's own PCM interface first (/dev/snd/pcmC<card>D<device>p through ioctls: no library); when the device
   is held by a sound server (PipeWire, PulseAudio) or missing, the system's libasound, which reaches the server */
#include <sys/ioctl.h>
#include <fcntl.h>
typedef struct { unsigned int bits[8]; } kp_mask;
typedef struct { unsigned int min, max; unsigned int flags; } kp_interval;     /* openmin:1 openmax:1 integer:1 empty:1 */
typedef struct { unsigned int flags; kp_mask masks[3]; kp_mask mres[5]; kp_interval intervals[12]; kp_interval ires[9];
                 unsigned int rmask, cmask, info, msbits, rate_num, rate_den; unsigned long fifo_size; unsigned char reserved[64]; } kp_hw_params;
typedef struct { long result; void *buf; unsigned long frames; } kp_xferi;
#define KP_HW_PARAMS 0xC2604111u
#define KP_PREPARE 0x4140u
#define KP_DRAIN 0x4144u
#define KP_STATUS 0x80984120u
#define KP_WRITEI 0x40184150u
_Static_assert(sizeof(kp_hw_params) == 608, "snd_pcm_hw_params is 608 bytes on 64-bit Linux");
static struct { int fd; int ch; } kp_dev[AO_MAX];
static int kp_open(int64_t rate, int64_t ch, int64_t latency) {
    const char *dev = getenv("APSI_AUDIO_DEVICE");
    int card = 0, device = 0;
    if (dev && *dev) { if (sscanf(dev, "hw:%d,%d", &card, &device) < 1) return -1; }    /* (another name: libasound's) */
    char path[64]; snprintf(path, sizeof path, "/dev/snd/pcmC%dD%dp", card, device);
    int fd = open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    kp_hw_params hp; memset(&hp, 0, sizeof hp);
    for (int i = 0; i < 3; i++) memset(hp.masks[i].bits, 0, sizeof hp.masks[i].bits);
    hp.masks[0].bits[0] = 1u << 3;                      /* access: RW_INTERLEAVED */
    hp.masks[1].bits[0] = 1u << 2;                      /* format: S16_LE */
    hp.masks[2].bits[0] = 1u << 0;                      /* subformat: STD */
    for (int i = 0; i < 12; i++) { hp.intervals[i].min = 0; hp.intervals[i].max = ~0u; }
    hp.intervals[8 - 8].min = hp.intervals[8 - 8].max = 16;                                   /* sample bits */
    hp.intervals[9 - 8].min = hp.intervals[9 - 8].max = (unsigned)(16 * ch);                  /* frame bits */
    hp.intervals[10 - 8].min = hp.intervals[10 - 8].max = (unsigned)ch;                       /* channels */
    hp.intervals[11 - 8].min = hp.intervals[11 - 8].max = (unsigned)rate;                     /* rate */
    hp.intervals[15 - 8].min = 2;                                                            /* periods: 2 or more */
    unsigned want = (unsigned)(latency > 0 ? latency : 2048);
    hp.intervals[17 - 8].min = want / 2 > 64 ? want / 2 : 64; hp.intervals[17 - 8].max = want * 4;   /* buffer size */
    hp.rmask = ~0u;
    if (ioctl(fd, KP_HW_PARAMS, &hp) < 0 || ioctl(fd, KP_PREPARE) < 0) { close(fd); return -1; }
    int s = 1; while (s < AO_MAX && (ao_dev[s].h || kp_dev[s].fd)) s++;
    if (s >= AO_MAX) { close(fd); return 0; }
    kp_dev[s].fd = fd + 1; kp_dev[s].ch = (int)ch;      /* (fd + 1: 0 means unused) */
    ao_dev[s].h = (void *)(intptr_t)-1; ao_dev[s].ch = (int)ch;
    return s;
}
static int64_t kp_space(int s) {
    unsigned char st[152];
    if (ioctl(kp_dev[s].fd - 1, KP_STATUS, st) < 0) return 0;
    int state; memcpy(&state, st, 4);
    if (state == 4) { ioctl(kp_dev[s].fd - 1, KP_PREPARE); if (ioctl(kp_dev[s].fd - 1, KP_STATUS, st) < 0) return 0; }   /* XRUN */
    unsigned long avail; memcpy(&avail, st + 64, 8);
    return (int64_t)avail;
}
static int64_t kp_write(int s, const char *p, int64_t frames) {
    int fd = kp_dev[s].fd - 1; int64_t done = 0;
    while (done < frames) {
        kp_xferi x = {0, (void *)(p + done * kp_dev[s].ch * 2), (unsigned long)(frames - done)};
        if (ioctl(fd, KP_WRITEI, &x) < 0) {
            if (errno == EAGAIN) break;
            if (errno == EPIPE || errno == 86 /* ESTRPIPE: suspended */) { if (ioctl(fd, KP_PREPARE) < 0) break; continue; }   /* underrun */
            break;
        }
        done += x.result > 0 ? x.result : 0;
        if (x.result <= 0) break;
    }
    return done;
}
static int ao_open(int64_t rate, int64_t ch, int64_t latency) {
    int k = getenv("APSI_AUDIO_LIBASOUND") ? -1 : kp_open(rate, ch, latency);
    if (k >= 0) return k;
    if (!al_load()) return 0;
    int s = 1; while (s < AO_MAX && (ao_dev[s].h || kp_dev[s].fd)) s++; if (s >= AO_MAX) return 0;
    const char *dev = getenv("APSI_AUDIO_DEVICE"); void *h = NULL;
    if (al.open(&h, dev && *dev ? dev : "default", 0 /* PLAYBACK */, 1 /* NONBLOCK */) < 0) return 0;
    unsigned lat_us = (unsigned)(latency * 1000000 / (rate > 0 ? rate : 48000));
    if (al.set(h, 2 /* S16_LE */, 3 /* RW_INTERLEAVED */, (unsigned)ch, (unsigned)rate, 1, lat_us) < 0) { al.close(h); return 0; }
    ao_dev[s].h = h; ao_dev[s].ch = (int)ch; return s;
}
static int64_t ao_space(int s) { if (kp_dev[s].fd) return kp_space(s); long k = al.avail(ao_dev[s].h); if (k < 0) { al.recover(ao_dev[s].h, (int)k, 1); k = al.avail(ao_dev[s].h); } return k < 0 ? 0 : k; }
static int64_t ao_write(int s, const char *p, int64_t frames) {
    if (kp_dev[s].fd) return kp_write(s, p, frames);
    int64_t done = 0;
    while (done < frames) {
        long k = al.writei(ao_dev[s].h, p + done * ao_dev[s].ch * 2, (unsigned long)(frames - done));
        if (k == -11 /* EAGAIN: full */) break;
        if (k < 0) { if (al.recover(ao_dev[s].h, (int)k, 1) < 0) break; continue; }
        done += k;
    }
    return done;
}
static void ao_close(int s) {
    if (kp_dev[s].fd) {                                  /* (the rest played: blocking, then drained) */
        int fd = kp_dev[s].fd - 1; int fl = fcntl(fd, F_GETFL); fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
        ioctl(fd, KP_DRAIN); close(fd); kp_dev[s].fd = 0; ao_dev[s].h = NULL; return;
    }
    if (al.drain) al.drain(ao_dev[s].h); al.close(ao_dev[s].h); ao_dev[s].h = NULL;
}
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

/* flac_decode(data) -> [Float32 tensor [frames, channels] in -1..1, rate, bits, tags]: every part of FLAC (fixed and
   LPC prediction, Rice / Rice2 / escaped residuals, wasted bits, the stereo decorrelations, 4..32 bits, 1..8
   channels), each frame's CRC-16 checked. apsi/flac.py is the same for apsi run. */
typedef struct { const uint8_t *b; int64_t n, pos; } FlBits;
static void fl_fail(const char *why) { a_error("ValueError", "flac_decode: %s", why); }
static uint64_t fl_read(FlBits *r, int k) {
    if (k == 0) return 0;
    if (r->pos + k > r->n * 8) fl_fail("the file ends inside a frame");
    uint64_t v = 0;
    for (int i = 0; i < k; i++) { int64_t p = r->pos + i; v = (v << 1) | ((r->b[p >> 3] >> (7 - (p & 7))) & 1); }
    r->pos += k;
    return v;
}
static int64_t fl_signed(FlBits *r, int k) {
    if (k == 0) return 0;
    uint64_t v = fl_read(r, k);
    return (v >> (k - 1)) & 1 ? (int64_t)v - ((int64_t)1 << k) : (int64_t)v;
}
static uint64_t fl_unary(FlBits *r) {
    uint64_t n = 0;
    for (;;) {
        int64_t byte = r->pos >> 3;
        if (byte >= r->n) fl_fail("the file ends inside a frame");
        unsigned cur = ((unsigned)r->b[byte] << (r->pos & 7)) & 0xFF;
        if (cur) {
            int z = 0; while (!(cur & 0x80)) { cur <<= 1; z++; }
            r->pos += z + 1;
            return n + (uint64_t)z;
        }
        int step = 8 - (int)(r->pos & 7);
        n += (uint64_t)step; r->pos += step;
    }
}
static void fl_residual(FlBits *r, int64_t *s, int order, int64_t bs) {
    int method = (int)fl_read(r, 2);
    if (method > 1) fl_fail("an unknown residual coding");
    int pbits = method == 0 ? 4 : 5, esc = method == 0 ? 15 : 31;
    int po = (int)fl_read(r, 4);
    int64_t parts = (int64_t)1 << po;
    if (((bs >> po) < order && parts > 1) || bs % parts) fl_fail("a bad residual partition");
    int64_t i = order;
    for (int64_t part = 0; part < parts; part++) {
        int64_t n = (bs >> po) - (part == 0 ? order : 0);
        int k = (int)fl_read(r, pbits);
        if (k == esc) { int w = (int)fl_read(r, 5); for (int64_t j = 0; j < n; j++) s[i++] = fl_signed(r, w); }
        else for (int64_t j = 0; j < n; j++) {
            uint64_t u = (fl_unary(r) << k) | fl_read(r, k);
            s[i++] = (int64_t)(u >> 1) ^ -(int64_t)(u & 1);
        }
    }
}
static void fl_subframe(FlBits *r, int64_t *s, int64_t bs, int bps) {
    if (fl_read(r, 1)) fl_fail("a bad subframe");
    int t = (int)fl_read(r, 6), wasted = 0;
    if (fl_read(r, 1)) { wasted = (int)fl_unary(r) + 1; bps -= wasted; }
    if (bps < 1 || bps > 33) fl_fail("a bad sample size");
    if (t == 0) { int64_t v = fl_signed(r, bps); for (int64_t i = 0; i < bs; i++) s[i] = v; }
    else if (t == 1) { for (int64_t i = 0; i < bs; i++) s[i] = fl_signed(r, bps); }
    else if ((t >= 8 && t <= 12) || t >= 32) {
        int order = t <= 12 ? t - 8 : t - 31;
        if (order > bs) fl_fail("a predictor longer than its block");
        for (int i = 0; i < order; i++) s[i] = fl_signed(r, bps);
        int64_t coef[32]; int shift = 0;
        if (t >= 32) {
            int prec = (int)fl_read(r, 4) + 1;
            if (prec == 16) fl_fail("a bad LPC precision");
            shift = (int)fl_signed(r, 5);
            for (int j = 0; j < order; j++) coef[j] = fl_signed(r, prec);
            if (shift < 0) fl_fail("a negative LPC shift");
        }
        fl_residual(r, s, order, bs);
        if (t <= 12) {
            if (order == 1) for (int64_t i = 1; i < bs; i++) s[i] += s[i - 1];
            else if (order == 2) for (int64_t i = 2; i < bs; i++) s[i] += 2 * s[i - 1] - s[i - 2];
            else if (order == 3) for (int64_t i = 3; i < bs; i++) s[i] += 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3];
            else if (order == 4) for (int64_t i = 4; i < bs; i++) s[i] += 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4];
        } else for (int64_t i = order; i < bs; i++) {
            int64_t acc = 0;
            for (int j = 0; j < order; j++) acc += coef[j] * s[i - j - 1];
            s[i] += acc >> shift;
        }
    } else fl_fail("a reserved subframe type");
    if (wasted) for (int64_t i = 0; i < bs; i++) s[i] = (int64_t)((uint64_t)s[i] << wasted);
}
static unsigned fl_crc16(const uint8_t *p, int64_t n) {
    static unsigned tab[256]; static int made = 0;
    if (!made) { for (unsigned i = 0; i < 256; i++) { unsigned c = i << 8; for (int k = 0; k < 8; k++) c = c & 0x8000 ? ((c << 1) ^ 0x8005) & 0xFFFF : (c << 1) & 0xFFFF; tab[i] = c; } made = 1; }
    unsigned c = 0;
    for (int64_t i = 0; i < n; i++) c = ((c << 8) & 0xFFFF) ^ tab[(c >> 8) ^ p[i]];
    return c;
}
BI(tb_flac_decode) {
    (void)self; (void)kw;
    if (n < 1) a_error("TypeError", "flac_decode(data)");
    AStr *d = lib_str(a[0], "flac_decode");
    const uint8_t *b = (const uint8_t *)d->s; int64_t len = d->len;
    if (len < 4 || memcmp(b, "fLaC", 4)) fl_fail("not a FLAC file (no fLaC at its start)");
    int64_t p = 4; int last = 0; int64_t rate = 0, ch = 0, bps = 0, total = 0;
    int sp = a_ntmp;
    AV tags = a_dict(); A_PUSH(tags);
    while (!last) {
        if (p + 4 > len) fl_fail("the file ends inside its metadata");
        last = b[p] & 0x80; int kind = b[p] & 0x7F; int64_t m = ((int64_t)b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3];
        if (p + 4 + m > len) fl_fail("the file ends inside its metadata");
        const uint8_t *body = b + p + 4;
        if (kind == 0 && m >= 34) {
            uint64_t v = 0; for (int i = 10; i < 18; i++) v = (v << 8) | body[i];
            rate = (int64_t)(v >> 44); ch = (int64_t)((v >> 41) & 7) + 1; bps = (int64_t)((v >> 36) & 31) + 1;
            total = (int64_t)(v & (((uint64_t)1 << 36) - 1));
        } else if (kind == 4 && m >= 8) {
            int64_t q = 0;
            #define LE32(x) ((int64_t)body[x] | ((int64_t)body[x + 1] << 8) | ((int64_t)body[x + 2] << 16) | ((int64_t)body[x + 3] << 24))
            q = 4 + LE32(0);
            if (q + 4 <= m) {
                int64_t cnt = LE32(q); q += 4;
                for (int64_t k = 0; k < cnt && q + 4 <= m; k++) {
                    int64_t ln = LE32(q); q += 4;
                    if (ln < 0 || q + ln > m) break;
                    const char *kv = (const char *)body + q; const char *eq = memchr(kv, '=', (size_t)ln);
                    if (eq) {
                        char key[256]; size_t kl = (size_t)(eq - kv) < 255 ? (size_t)(eq - kv) : 255;
                        for (size_t z = 0; z < kl; z++) key[z] = kv[z] >= 'A' && kv[z] <= 'Z' ? (char)(kv[z] + 32) : kv[z];
                        key[kl] = 0;
                        AV val = a_strn(eq + 1, (int64_t)(ln - (eq - kv) - 1)); A_PUSH(val);
                        a_dict_set((ADict *)tags.o, a_str(key), val);
                    }
                    q += ln;
                }
            }
            #undef LE32
        }
        p += 4 + m;
    }
    if (!rate) fl_fail("no STREAMINFO block");
    int64_t cap = total > 0 ? total : 4096, got = 0;
    int64_t *out = (int64_t *)malloc((size_t)(cap * ch) * sizeof(int64_t));
    int64_t *sub[8] = {0};
    int64_t subcap = 0;
    if (!out) a_error("MemoryError", "flac_decode");
    while (p + 2 <= len && (!total || got < total)) {
        if (b[p] != 0xFF || (b[p + 1] & 0xFE) != 0xF8) { free(out); for (int c = 0; c < 8; c++) free(sub[c]); fl_fail("a frame does not start where it should (damaged file)"); }
        int64_t start = p;
        FlBits r = {b, len, (p + 2) * 8};
        int bsc = (int)fl_read(&r, 4), rc = (int)fl_read(&r, 4), ca = (int)fl_read(&r, 4), sc = (int)fl_read(&r, 3);
        fl_read(&r, 1);
        unsigned first = (unsigned)fl_read(&r, 8); int nb = 0;
        while (nb < 8 && (first & (0x80u >> nb))) nb++;
        if (nb == 1 || nb > 7) fl_fail("a bad frame number");
        for (int i = 0; i < nb - 1; i++) fl_read(&r, 8);
        int64_t bs;
        if (bsc == 1) bs = 192;
        else if (bsc >= 2 && bsc <= 5) bs = (int64_t)576 << (bsc - 2);
        else if (bsc == 6) bs = (int64_t)fl_read(&r, 8) + 1;
        else if (bsc == 7) bs = (int64_t)fl_read(&r, 16) + 1;
        else if (bsc >= 8) bs = (int64_t)256 << (bsc - 8);
        else fl_fail("a reserved block size");
        if (rc == 12) fl_read(&r, 8); else if (rc == 13 || rc == 14) fl_read(&r, 16); else if (rc == 15) fl_fail("a bad sample rate code");
        static const int sizes[8] = {0, 8, 12, 0, 16, 20, 24, 32};
        int fbps = sc == 0 ? (int)bps : sizes[sc];
        if (!fbps) fl_fail("a reserved sample size");
        fl_read(&r, 8);
        if (ca > 10) fl_fail("a reserved channel assignment");
        int nch = ca < 8 ? ca + 1 : 2;
        if (nch != ch) fl_fail("a frame with another channel count");
        if (bs > subcap) { for (int c = 0; c < nch; c++) { free(sub[c]); sub[c] = (int64_t *)malloc((size_t)bs * sizeof(int64_t)); if (!sub[c]) a_error("MemoryError", "flac_decode"); } subcap = bs; }
        for (int c = 0; c < nch; c++) {
            int side = (ca == 8 && c == 1) || (ca == 9 && c == 0) || (ca == 10 && c == 1);
            fl_subframe(&r, sub[c], bs, fbps + side);
        }
        r.pos = (r.pos + 7) & ~(int64_t)7;
        int64_t end = r.pos >> 3;
        if (end + 2 > len) fl_fail("the file ends inside a frame");
        if (fl_crc16(b + start, end - start) != (unsigned)((b[end] << 8) | b[end + 1])) fl_fail("a frame's CRC does not match (damaged file)");
        if (ca == 8) for (int64_t i = 0; i < bs; i++) sub[1][i] = sub[0][i] - sub[1][i];
        else if (ca == 9) for (int64_t i = 0; i < bs; i++) sub[0][i] = sub[0][i] + sub[1][i];
        else if (ca == 10) for (int64_t i = 0; i < bs; i++) {
            int64_t s = sub[1][i], m = (int64_t)((uint64_t)sub[0][i] << 1) | (s & 1);
            sub[0][i] = (m + s) >> 1; sub[1][i] = (m - s) >> 1;
        }
        if (got + bs > cap) {
            while (got + bs > cap) cap *= 2;
            int64_t *o2 = (int64_t *)realloc(out, (size_t)(cap * ch) * sizeof(int64_t));
            if (!o2) a_error("MemoryError", "flac_decode");
            out = o2;
        }
        for (int64_t i = 0; i < bs; i++) for (int c = 0; c < ch; c++) out[(got + i) * ch + c] = sub[c][i];
        got += bs;
        p = end + 2;
    }
    for (int c = 0; c < 8; c++) free(sub[c]);
    if (total && got < total) { free(out); a_error("ValueError", "flac_decode: the file ends after %lld of its %lld samples (cut short)", (long long)got, (long long)total); }
    if (total && got > total) got = total;
    int64_t sh[2] = {got, ch};
    ATensor *t = t_new(DT_F32, 2, sh);
    double scale = (double)((int64_t)1 << (bps - 1));
    for (int64_t i = 0; i < got * ch; i++) ((float *)t->p)[i] = (float)((double)out[i] / scale);
    free(out);
    AV tv = a_obj(t); A_PUSH(tv);
    AV items[4] = {tv, a_int(rate), a_int(bps), tags};
    AV res = a_list(4, items);
    a_ntmp = sp;
    return res;
}
