/* use gfx in compiled programs: the builtins behind aot/lib/gfx.apsi. The stages are SPIR-V (a @vertex /
   @fragment function's value); what each binding is (a uniform block with its std140 fields, a texture) is read
   from the "apsi-resources" note Apsi's SPIR-V writer puts in every drawing stage (apsi/shader/spirv.py). */

#include "apsi_png.c"

typedef struct { char kind; char name[64]; int binding; int size; char fields[2048]; } GRes;

static int gfx_note(const AStr *spv, GRes *res, int nmax, int *nres) {
    const uint32_t *w = (const uint32_t *)spv->s;
    size_t nw = (size_t)spv->len / 4;
    if (nw < 5 || w[0] != 0x07230203u) return 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xFFFF, wc = w[i] >> 16;
        if (!wc || i + wc > nw) break;
        if (op == 4) {
            const char *s = (const char *)(w + i + 1);
            size_t cap = (wc - 1) * 4;
            if (strnlen(s, cap) < cap && !strncmp(s, "apsi-resources", 14)) {
                const char *p = s + 14;
                while (*p == ';') {
                    p++;
                    const char *e = strchr(p, ';');
                    size_t len = e ? (size_t)(e - p) : strlen(p);
                    char item[2300];
                    if (len >= sizeof item) len = sizeof item - 1;
                    memcpy(item, p, len); item[len] = 0;
                    GRes r;
                    memset(&r, 0, sizeof r);
                    int used = 0;
                    if (sscanf(item, "%c %63s %d %d %n", &r.kind, r.name, &r.binding, &r.size, &used) >= 3) {
                        if (r.kind == 'U' && used > 0) snprintf(r.fields, sizeof r.fields, "%s", item + used);
                        if (r.binding >= 0 && r.binding < nmax) {
                            if (r.binding + 1 > *nres) *nres = r.binding + 1;
                            res[r.binding] = r;
                        }
                    }
                    p += len;
                }
                return 1;
            }
        }
        i += wc;
    }
    return 0;
}

/* the numbers of v (a number, nested lists / tuples, a tensor), row by row, into out (at most cap): how many */
static int64_t gfx_floats(AV v, float *out, int64_t cap) {
    if (v.t == T_INT || v.t == T_BOOL) { if (cap > 0) out[0] = (float)v.i; return 1; }
    if (v.t == T_FLOAT) { if (cap > 0) out[0] = (float)v.f; return 1; }
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) {
        AList *l = (AList *)v.o;
        int64_t n = 0;
        for (int64_t i = 0; i < l->len; i++) n += gfx_floats(l->v[i], out + (n < cap ? n : cap), cap > n ? cap - n : 0);
        return n;
    }
    if (is_t(v)) {
        int sp = a_ntmp;
        AV h = to_host(v); A_PUSH(h);
        ATensor *t = TT(h);
        int64_t m = t->n < cap ? t->n : cap;            /* (whole arrays converted in one loop, not one by one) */
        if (m > 0) {
            if (t->dt == DT_F32) memcpy(out, t->p, (size_t)m * 4);
            else if (t->dt == DT_F64) { const double *d = (const double *)t->p; for (int64_t i = 0; i < m; i++) out[i] = (float)d[i]; }
            else for (int64_t i = 0; i < m; i++) out[i] = (float)t_get(t, i);
        }
        a_ntmp = sp;
        return t->n;
    }
    a_error("TypeError", "gfx: a number, a list of numbers or a tensor was expected, not %s", a_tname(v));
    return 0;
}

static AV gfx_member(AV v, const char *name, const char *what) {
    AV out;
    if (a_is(v, O_DICT)) {
        if (a_dict_get((ADict *)v.o, a_str(name), &out)) return out;
    } else if (a_is(v, O_INST)) {
        if (a_dict_get(((AInst *)v.o)->attrs, a_str(name), &out)) return out;
    } else a_error("TypeError", "gfx: %s is a struct value or a dict of its fields, not %s", what, a_tname(v));
    a_error("KeyError", "gfx: %s has no field %s", what, name);
    return A_NONE;
}

/* a uniform block (std140) from a struct value or dict, by the note's fields "name:type:offset" */
static void gfx_pack(const GRes *r, AV v, uint8_t *buf) {
    memset(buf, 0, (size_t)r->size);
    char fs[2048];
    snprintf(fs, sizeof fs, "%s", r->fields);
    for (char *tok = strtok(fs, " "); tok; tok = strtok(NULL, " ")) {
        char *c1 = strchr(tok, ':'), *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if (!c1 || !c2) continue;
        *c1 = 0; *c2 = 0;
        const char *type = c1 + 1;
        int off = atoi(c2 + 1);
        AV x = v;                                      /* a.b: nested struct fields */
        char path[256];
        snprintf(path, sizeof path, "%s", tok);
        for (char *seg = path, *dot; seg; seg = dot ? dot + 1 : NULL) {
            dot = strchr(seg, '.');
            if (dot) *dot = 0;
            x = gfx_member(x, seg, r->name);
        }
        float tmp[16];
        int need = type[0] == 'M' ? (type[1] - '0') * (type[1] - '0') : (type[0] == 'V' || type[1] == 'V') ?
                   type[strlen(type) - 1] - '0' : 1;
        int64_t got = gfx_floats(x, tmp, 16);
        if (got != need)
            a_error("ValueError", "gfx: field %s of %s is %s: give %d numbers, not %lld", tok, r->name, type, need, (long long)got);
        if (type[0] == 'M') {                          /* column-major, 16 bytes a column; the value row by row */
            int n = type[1] - '0';
            for (int col = 0; col < n; col++) for (int row = 0; row < n; row++)
                memcpy(buf + off + 16 * col + 4 * row, &tmp[row * n + col], 4);
        } else if (type[0] == 'I' || type[0] == 'U' || type[0] == 'B') {
            for (int k = 0; k < need; k++) { int32_t iv = (int32_t)tmp[k]; memcpy(buf + off + 4 * k, &iv, 4); }
        } else if (type[0] == 'D') {
            double d = tmp[0]; memcpy(buf + off, &d, 8);
        } else memcpy(buf + off, tmp, 4 * (size_t)need);
    }
}

static AV gfx_tensor(const float *p, int nd, const int64_t *sh) {
    ATensor *t = t_new(DT_F64, nd, sh);
    for (int64_t i = 0; i < t->n; i++) ((double *)t->p)[i] = p[i];
    return a_obj(t);
}

/* __gfx_draw(vs, fs or none, vertices, resources, width, height, clear, cull, keep) */
BI(lb_gfx_draw) {
    (void)self; (void)kw;
    if (n < 9) a_error("TypeError", "gfx.draw: missing arguments");
    if (!a_is(a[0], O_BYTES)) a_error("TypeError", "gfx.draw: the first argument is a @vertex function");
    int depth_only = a[1].t == T_NONE;
    if (!depth_only && !a_is(a[1], O_BYTES)) a_error("TypeError", "gfx.draw: the second argument is a @fragment function");
    AStr *vs = (AStr *)a[0].o, *fs = depth_only ? NULL : (AStr *)a[1].o;
    GRes res[32];
    memset(res, 0, sizeof res);
    int nres = 0;
    gfx_note(vs, res, 32, &nres);
    if (fs) gfx_note(fs, res, 32, &nres);
    int win = n > 9 && a[9].t == T_INT ? (int)a[9].i : 0;      /* a window to present to (gfx.window) */
    int64_t w = a[4].t == T_INT ? a[4].i : 0, h = a[5].t == T_INT ? a[5].i : 0;
    if (!win && (w < 1 || h < 1 || w > 16384 || h > 16384)) a_error("ValueError", "gfx.draw: width and height are 1..16384");
    /* vertices */
    uint32_t comps[16] = {0};
    int nin = spv_vertex_inputs((const uint32_t *)vs->s, (size_t)vs->len / 4, comps, 16);
    uint32_t vfloats = 0;
    for (int i = 0; i < nin; i++) vfloats += comps[i];
    int64_t nv = gfx_floats(a[2], NULL, 0);
    if (!vfloats || nv % vfloats) a_error("ValueError", "gfx.draw: %lld numbers do not make whole vertices of %u floats (the vertex stage's inputs side by side)", (long long)nv, vfloats);
    int64_t nverts = nv / vfloats;
    if (nverts % 3) a_error("ValueError", "gfx.draw: triangles need a multiple of 3 vertices, not %lld", (long long)nverts);
    float *verts = (float *)malloc((size_t)(nv ? nv : 1) * 4);
    gfx_floats(a[2], verts, nv);
    /* resources by binding */
    int kinds[32];
    const void *datas[32];
    size_t sizes[32];
    uint32_t tw[32], th[32];
    void *owned[32];
    memset(owned, 0, sizeof owned);
    if (!a_is(a[3], O_DICT) && a[3].t != T_NONE) a_error("TypeError", "gfx.draw: resources is a dict {name: value}");
    for (int i = 0; i < nres; i++) {
        kinds[i] = -1; datas[i] = NULL; sizes[i] = 0; tw[i] = th[i] = 0;
        GRes *r = &res[i];
        if (!r->kind) continue;
        if (r->kind == 'B') a_error("TypeError", "gfx.draw: Buffer parameters (%s) are for kernels", r->name);
        AV v;
        if (a[3].t == T_NONE || !a_dict_get((ADict *)a[3].o, a_str(r->name), &v))
            a_error("KeyError", "gfx.draw: no value for %s (resources is a dict: {\"%s\": ...})", r->name, r->name);
        if (r->kind == 'U') {
            uint8_t *b = (uint8_t *)malloc((size_t)r->size);
            owned[i] = b;
            gfx_pack(r, v, b);
            kinds[i] = 0; datas[i] = b; sizes[i] = (size_t)r->size;
        } else {                                       /* a texture: kept on the card, or an image tensor */
            AV hv = v;
            if (a_is(v, O_INST) || a_is(v, O_DICT)) hv = gfx_member(v, "handle", r->name);
            if (hv.t == T_INT) {
                if (hv.i <= 0) a_error("RuntimeError", "gfx.draw: texture %s was freed", r->name);
                kinds[i] = 2; sizes[i] = (size_t)hv.i;
                continue;
            }
            int sp = a_ntmp;
            AV t = is_t(v) ? to_host(v) : t_from(v, DT_F64); A_PUSH(t);
            ATensor *tt = TT(t);
            if (!(tt->nd == 2 || (tt->nd == 3 && tt->sh[2] >= 1 && tt->sh[2] <= 4)))
                a_error("ValueError", "gfx.draw: texture %s is an image (height, width, 1..4 channels)", r->name);
            int64_t ih = tt->sh[0], iw = tt->sh[1], c = tt->nd == 3 ? tt->sh[2] : 1;
            float *rgba = (float *)malloc((size_t)(iw * ih * 16));
            owned[i] = rgba;
            for (int64_t p = 0; p < iw * ih; p++) {
                float px[4] = {0, 0, 0, 1};
                for (int64_t k = 0; k < c; k++) px[k] = (float)t_get(tt, p * c + k);
                if (c == 1) px[1] = px[2] = px[0];
                memcpy(rgba + 4 * p, px, 16);
            }
            a_ntmp = sp;
            kinds[i] = 1; datas[i] = rgba; sizes[i] = (size_t)(iw * ih * 16); tw[i] = (uint32_t)iw; th[i] = (uint32_t)ih;
        }
    }
    float clear[4] = {0, 0, 0, 1};
    if (a[6].t != T_NONE && gfx_floats(a[6], clear, 4) != 4) a_error("ValueError", "gfx.draw: clear is 4 numbers (red, green, blue, alpha)");
    int cull = a[7].t == T_INT ? (int)a[7].i : a_truthy(a[7]) ? 1 : 0, keep = a_truthy(a[8]);   /* draw flags */
    int mids[256], nm = 0;                            /* meshes kept on the card (gfx.mesh): a list of handles */
    if (n > 10 && (a_is(a[10], O_LIST) || a_is(a[10], O_TUPLE))) {
        AList *l = (AList *)a[10].o;
        for (int64_t i = 0; i < l->len && nm < 256; i++) if (l->v[i].t == T_INT) mids[nm++] = (int)l->v[i].i;
    }
    if (win) {
        apsi_vk_meshes(mids, nm);
        int rc = apsi_win_present(win, (const uint32_t *)vs->s, (size_t)vs->len, fs ? (const uint32_t *)fs->s : NULL,
                                  fs ? (size_t)fs->len : 0, verts, (uint32_t)nverts, vfloats, nres, kinds, datas, sizes,
                                  tw, th, clear, cull);
        free(verts);
        for (int i = 0; i < nres; i++) free(owned[i]);
        if (rc != 0) a_error("RuntimeError", "gfx: %s", apsi_vk_error());
        return A_NONE;
    }
    float *color = NULL, *depth = NULL;
    if (!keep) {
        if (depth_only) depth = (float *)malloc((size_t)(w * h * 4));
        else color = (float *)malloc((size_t)(w * h * 16));
    }
    int kept = a[8].t == T_INT && a[8].i > 0 ? (int)a[8].i : 0;    /* (a texture handle: drawn into again) */
    apsi_vk_meshes(mids, nm);
    int rc = apsi_vk_draw((const uint32_t *)vs->s, (size_t)vs->len, fs ? (const uint32_t *)fs->s : NULL,
                          fs ? (size_t)fs->len : 0, verts, (uint32_t)nverts, vfloats, nres, kinds, datas, sizes,
                          tw, th, (uint32_t)w, (uint32_t)h, clear, cull, color, depth,
                          keep && !depth_only ? &kept : NULL, keep && depth_only ? &kept : NULL);
    free(verts);
    for (int i = 0; i < nres; i++) free(owned[i]);
    if (rc != 0) {
        free(color); free(depth);
        const char *m = apsi_vk_error();
        a_error("RuntimeError", "gfx: %s%s", m, strstr(m, "loader") || strstr(m, "no device") ?
                " (install a GPU driver, or Mesa's lavapipe to draw on the processor)" : "");
    }
    if (keep) return a_int(kept);
    AV out;
    if (depth_only) { int64_t sh[2] = {h, w}; out = gfx_tensor(depth, 2, sh); free(depth); }
    else { int64_t sh[3] = {h, w, 4}; out = gfx_tensor(color, 3, sh); free(color); }
    return out;
}

/* __gfx_texture(image[, flags]) -> handle */
BI(lb_gfx_texture) {
    (void)self; (void)kw; (void)n;
    int sp = a_ntmp;
    AV t = is_t(a[0]) ? to_host(a[0]) : t_from(a[0], DT_F64); A_PUSH(t);
    ATensor *tt = TT(t);
    if (!(tt->nd == 2 || (tt->nd == 3 && tt->sh[2] >= 1 && tt->sh[2] <= 4)))
        a_error("ValueError", "gfx.texture: an image (height, width, 1..4 channels)");
    int64_t ih = tt->sh[0], iw = tt->sh[1], c = tt->nd == 3 ? tt->sh[2] : 1;
    float *rgba = (float *)malloc((size_t)(iw * ih * 16));
    for (int64_t p = 0; p < iw * ih; p++) {
        float px[4] = {0, 0, 0, 1};
        for (int64_t k = 0; k < c; k++) px[k] = (float)t_get(tt, p * c + k);
        if (c == 1) px[1] = px[2] = px[0];
        memcpy(rgba + 4 * p, px, 16);
    }
    a_ntmp = sp;
    /* flags (gfx.texture's options): 1 repeat, 2 a mipmap chain, 4 eight bits a channel */
    int64_t fl = n >= 2 && a[1].t == T_INT ? a[1].i : 0;
    int k = fl & 6 ? apsi_vk_texture_mips(rgba, (uint32_t)iw, (uint32_t)ih, (int)(fl & 4), (int)(fl & 1))
                   : apsi_vk_texture(rgba, (uint32_t)iw, (uint32_t)ih, 4);
    free(rgba);
    if (k <= 0) a_error("RuntimeError", "gfx: %s", apsi_vk_error());
    return a_int(k);
}

/* __gfx_mesh(vertices, floats a vertex): the handle of the vertices kept on the card */
BI(lb_gfx_mesh) {
    (void)self; (void)kw; (void)n;
    int64_t nv = gfx_floats(a[0], NULL, 0), per = a[1].t == T_INT ? a[1].i : 0;
    if (per < 1 || nv % per || (nv / per) % 3 || nv == 0)
        a_error("ValueError", "gfx.mesh: rows of floats, whole triangles (a multiple of 3 rows)");
    float *v = (float *)malloc((size_t)nv * 4);
    gfx_floats(a[0], v, nv);
    int h = apsi_vk_mesh(v, (uint32_t)(nv / per), (uint32_t)per);
    free(v);
    if (h <= 0) a_error("RuntimeError", "gfx.mesh: %s", apsi_vk_error());
    return a_int(h);
}
BI(lb_gfx_mesh_free) { (void)self; (void)kw; (void)n; if (a[0].t == T_INT) apsi_vk_mesh_free((int)a[0].i); return A_NONE; }
/* __gfx_save(image, path): an image (height, width, 1..4 channels, values 0..1, rows top first) as a PNG file
   (RGBA, 8 bits; the data in stored deflate blocks: no compression, written at once) */
static uint32_t png_crc_tab[256];
static uint32_t png_crc(uint32_t c, const uint8_t *p, size_t n) {
    if (!png_crc_tab[1]) for (uint32_t i = 0; i < 256; i++) { uint32_t x = i; for (int k = 0; k < 8; k++) x = x & 1 ? 0xedb88320u ^ (x >> 1) : x >> 1; png_crc_tab[i] = x; }
    c = ~c;
    for (size_t i = 0; i < n; i++) c = png_crc_tab[(c ^ p[i]) & 255] ^ (c >> 8);
    return ~c;
}
static void png_put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }
static void png_chunk(FILE *f, const char *type, const uint8_t *d, size_t n) {
    uint8_t h[8]; png_put32(h, (uint32_t)n); memcpy(h + 4, type, 4);
    fwrite(h, 1, 8, f); if (n) fwrite(d, 1, n, f);
    uint32_t c = png_crc(png_crc(0, (const uint8_t *)type, 4), d, n);
    uint8_t t[4]; png_put32(t, c); fwrite(t, 1, 4, f);
}
BI(lb_gfx_save) {
    (void)self; (void)kw; (void)n;
    int sp = a_ntmp;
    AV t = is_t(a[0]) ? to_host(a[0]) : t_from(a[0], DT_F64); A_PUSH(t);
    ATensor *tt = TT(t);
    if (!(tt->nd == 2 || (tt->nd == 3 && tt->sh[2] >= 1 && tt->sh[2] <= 4)))
        a_error("ValueError", "gfx.save: an image (height, width, 1..4 channels)");
    int64_t h = tt->sh[0], w = tt->sh[1], c = tt->nd == 3 ? tt->sh[2] : 1;
    size_t row = (size_t)w * 4 + 1, raw_n = row * (size_t)h;
    uint8_t *raw = (uint8_t *)malloc(raw_n);
    for (int64_t y = 0; y < h; y++) {
        uint8_t *r = raw + (size_t)y * row; r[0] = 0;
        for (int64_t x = 0; x < w; x++) {
            double px[4] = {0, 0, 0, 1};
            for (int64_t k = 0; k < c; k++) px[k] = t_get(tt, (y * w + x) * c + k);
            if (c < 3) px[1] = px[2] = px[0];
            if (c == 2) px[3] = t_get(tt, (y * w + x) * c + 1);
            for (int k = 0; k < 4; k++) { double v = px[k] < 0 ? 0 : px[k] > 1 ? 1 : px[k]; r[1 + x * 4 + k] = (uint8_t)(v * 255.0 + 0.5); }
        }
    }
    size_t nblk = raw_n / 65535 + 1, zn = 2 + raw_n + nblk * 5 + 4;
    uint8_t *z = (uint8_t *)malloc(zn), *q = z;
    *q++ = 0x78; *q++ = 0x01;
    uint32_t s1 = 1, s2 = 0;
    for (size_t off = 0; off < raw_n || off == 0; ) {
        size_t k = raw_n - off > 65535 ? 65535 : raw_n - off;
        *q++ = off + k >= raw_n ? 1 : 0; *q++ = (uint8_t)k; *q++ = (uint8_t)(k >> 8); *q++ = (uint8_t)~k; *q++ = (uint8_t)(~k >> 8);
        memcpy(q, raw + off, k); q += k;
        for (size_t i = 0; i < k; i++) { s1 = (s1 + raw[off + i]) % 65521; s2 = (s2 + s1) % 65521; }
        off += k;
        if (!k) break;
    }
    png_put32(q, s2 << 16 | s1); q += 4;
    const char *path = STR(a_to_str(a[1]))->s;
    FILE *f = fopen(a_fs_path(path, 2, "writing an image"), "wb");
    if (!f) { free(raw); free(z); a_error("OSError", "gfx.save: cannot write '%s'", path); }
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
    uint8_t ih[13]; png_put32(ih, (uint32_t)w); png_put32(ih + 4, (uint32_t)h); ih[8] = 8; ih[9] = 6; ih[10] = ih[11] = ih[12] = 0;
    png_chunk(f, "IHDR", ih, 13);
    png_chunk(f, "IDAT", z, (size_t)(q - z));
    png_chunk(f, "IEND", NULL, 0);
    fclose(f);
    free(raw); free(z);
    a_ntmp = sp;
    return A_NONE;
}

/* __gfx_image(path): a PNG file as an image (height, width, 4), values 0..1, rows top first */
BI(lb_gfx_image) {
    (void)self; (void)kw; (void)n;
    const char *path = STR(a_to_str(a[0]))->s;
    int64_t en = 0; const unsigned char *ed = a_embedded(path, &en);   /* (built into the program: no permission asked) */
    FILE *f = ed ? NULL : fopen(a_fs_path(path, 1, "reading an image"), "rb");
    if (!f && !ed) a_error("FileNotFoundError", "gfx.image: no such file: '%s'", path);
    uint8_t *buf = NULL; size_t nb = 0, cap = 0, k;
    if (ed) { buf = (uint8_t *)malloc((size_t)en + 1); memcpy(buf, ed, (size_t)en); nb = (size_t)en; }
    else {
        for (;;) {
            if (nb + 65536 > cap) { cap = cap ? cap * 2 : 1 << 17; buf = (uint8_t *)realloc(buf, cap); }
            k = fread(buf + nb, 1, 65536, f); if (!k) break; nb += k;
        }
        fclose(f);
    }
    uint8_t *px = NULL; int w = 0, h = 0;
    const char *err = png_read(buf, nb, &px, &w, &h);
    free(buf);
    if (err) a_error("ValueError", "gfx.image: %s: %s", path, err);
    int64_t sh[3] = {h, w, 4};
    ATensor *t = t_new(DT_F64, 3, sh);
    for (int64_t i = 0; i < t->n; i++) ((double *)t->p)[i] = px[i] * (1.0 / 255.0);
    free(px);
    return a_obj(t);
}

/* __gfx_transform(vertices (n, f), m (4x4), pos, normal): the vertices with their position (3 floats at pos) moved
   by m and their normal (at normal, -1: none) turned by m, everything else as it was: one pass, one new array */
BI(lb_gfx_transform) {
    (void)self; (void)kw; (void)n;
    int sp = a_ntmp;
    AV vt = is_t(a[0]) ? to_host(a[0]) : t_from(a[0], DT_F64); A_PUSH(vt);
    ATensor *v = TT(vt);
    if (v->nd != 2 || v->sh[1] < 3) a_error("ValueError", "gfx.transform: vertices are rows of floats (n, at least 3)");
    float m[16];
    if (gfx_floats(a[1], m, 16) != 16) a_error("ValueError", "gfx.transform: a 4 x 4 matrix");
    int64_t rows = v->sh[0], f = v->sh[1], pos = a[2].i, nor = a[3].i;
    if (pos < 0 || pos + 3 > f || nor + 3 > f) a_error("ValueError", "gfx.transform: position or normal beyond a row");
    ATensor *o = t_new(DT_F32, 2, v->sh);
    float *op = (float *)o->p;
    for (int64_t r = 0; r < rows; r++) {
        float *row = op + r * f;
        if (v->dt == DT_F32) memcpy(row, (float *)v->p + r * f, (size_t)f * 4);
        else if (v->dt == DT_F64) { const double *d = (const double *)v->p + r * f; for (int64_t k = 0; k < f; k++) row[k] = (float)d[k]; }
        else for (int64_t k = 0; k < f; k++) row[k] = (float)t_get(v, r * f + k);
        float x = row[pos], y = row[pos + 1], z = row[pos + 2];
        row[pos] = m[0] * x + m[1] * y + m[2] * z + m[3];
        row[pos + 1] = m[4] * x + m[5] * y + m[6] * z + m[7];
        row[pos + 2] = m[8] * x + m[9] * y + m[10] * z + m[11];
        if (nor >= 0) {
            x = row[nor]; y = row[nor + 1]; z = row[nor + 2];
            row[nor] = m[0] * x + m[1] * y + m[2] * z;
            row[nor + 1] = m[4] * x + m[5] * y + m[6] * z;
            row[nor + 2] = m[8] * x + m[9] * y + m[10] * z;
        }
    }
    a_ntmp = sp;
    return a_obj(o);
}

/* __gfx_place(vertices, x, y, z, ax, ay, az, degrees, sx, sy, sz): the matrix translate @ rotate(axis, degrees) @
   scale made here and applied as __gfx_transform does (position from column 0, normal from column 3) */
BI(lb_gfx_place) {
    (void)self; (void)kw;
    if (n < 11) a_error("TypeError", "gfx.place: vertices, position, axis, degrees, scale");
    double v[10];
    for (int i = 0; i < 10; i++) {
        if (a[i + 1].t == T_INT || a[i + 1].t == T_BOOL) v[i] = (double)a[i + 1].i;
        else if (a[i + 1].t == T_FLOAT) v[i] = a[i + 1].f;
        else a_error("TypeError", "gfx.place: numbers for the position, axis, angle and scale");
    }
    double ax = v[3], ay = v[4], az = v[5], len = sqrt(ax * ax + ay * ay + az * az), h = v[6] * 3.14159265358979323846 / 360.0;
    double x = 0, y = 0, z = 0, w = 1;
    if (len > 0) { double s = sin(h) / len; x = ax * s; y = ay * s; z = az * s; w = cos(h); }
    double r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                   2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                   2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
    AV m[16];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) m[i * 4 + j] = a_float(r[i * 3 + j] * v[7 + j]);
        m[i * 4 + 3] = a_float(v[i]);
    }
    m[12] = m[13] = m[14] = a_float(0); m[15] = a_float(1);
    AV args[4] = {a[0], a_list(16, m), a_int(0), a_int(3)};
    return lb_gfx_transform(4, args, NULL, A_NONE);
}

BI(lb_gfx_texture_free) { (void)self; (void)kw; (void)n; if (a[0].t == T_INT) apsi_vk_texture_free((int)a[0].i); return A_NONE; }

/* __gfx_sdf(mask) -> the signed distance field (pixels), a tensor (height, width) */
BI(lb_gfx_sdf) {
    (void)self; (void)kw; (void)n;
    int sp = a_ntmp;
    AV t = is_t(a[0]) ? to_host(a[0]) : t_from(a[0], DT_F64); A_PUSH(t);
    ATensor *tt = TT(t);
    if (tt->nd != 2 && tt->nd != 3) a_error("ValueError", "gfx.sdf: a mask is (height, width) numbers");
    int64_t h = tt->sh[0], w = tt->sh[1], c = tt->nd == 3 ? tt->sh[2] : 1;
    int64_t pick = (c == 2 || c == 4) ? c - 1 : 0;   /* (the alpha channel of an image) */
    float *m = (float *)malloc((size_t)(w * h) * 4), *o = (float *)malloc((size_t)(w * h) * 4);
    for (int64_t i = 0; i < w * h; i++) m[i] = (float)t_get(tt, i * c + pick);
    a_ntmp = sp;
    if (apsi_sdf(m, w, h, o) != 0) { free(m); free(o); a_error("MemoryError", "gfx.sdf: out of memory"); }
    int64_t sh[2] = {h, w};
    AV r = gfx_tensor(o, 2, sh);
    free(m); free(o);
    return r;
}

/* windows: __gfx_win_open(title, w, h, vsync) -> id; __gfx_win_poll(id) -> bool; __gfx_win_key(id, name, mode);
   __gfx_win_mouse(id) -> (x, y, buttons, pressed, wheel); __gfx_win_size(id) -> (w, h); __gfx_win_title; __gfx_win_close */
BI(lb_gfx_win_open) {
    (void)self; (void)kw; (void)n;
    int id = apsi_win_open(STR(a[0])->s, (int)a[1].i, (int)a[2].i, a[3].t == T_INT ? (int)a[3].i : a_truthy(a[3]));   /* (1 vsync, 2 full screen) */
    if (id <= 0) a_error("RuntimeError", "gfx.window: %s", apsi_vk_error());
    return a_int(id);
}
BI(lb_gfx_win_poll) { (void)self; (void)kw; (void)n; return a_bool(apsi_win_poll((int)a[0].i)); }
BI(lb_gfx_win_key) {
    (void)self; (void)kw; (void)n;
    int r = apsi_win_key((int)a[0].i, STR(a[1])->s, (int)a[2].i);
    if (r < 0) a_error("KeyError", "gfx: no key named \"%s\" (letters, digits, space, enter, escape, tab, backspace, left, right, up, down, shift, ctrl, alt, f1..f12, delete, home, end, pageup, pagedown)", STR(a[1])->s);
    return a_bool(r);
}
BI(lb_gfx_win_mouse) {
    (void)self; (void)kw; (void)n;
    double x, y, wh; int b, p;
    apsi_win_mouse((int)a[0].i, &x, &y, &b, &p, &wh);
    AV items[5] = {a_float(x), a_float(y), a_int(b), a_int(p), a_float(wh)};
    return a_tuple(5, items);
}
BI(lb_gfx_win_size) {
    (void)self; (void)kw; (void)n;
    int w, h;
    apsi_win_size((int)a[0].i, &w, &h);
    AV items[3] = {a_int(w), a_int(h), a_int(apsi_win_refresh((int)a[0].i))};   /* (the screen's Hz third) */
    return a_tuple(3, items);
}
BI(lb_gfx_win_title) { (void)self; (void)kw; (void)n; apsi_win_title((int)a[0].i, STR(a[1])->s); return A_NONE; }
BI(lb_gfx_win_close) { (void)self; (void)kw; (void)n; apsi_win_close((int)a[0].i); return A_NONE; }

BI(lb_gfx_device) { (void)self; (void)kw; (void)n; (void)a; return a_str(apsi_vk_draw_device()); }

static const TEnt gfx_builtins[] = {
    {"__gfx_draw", lb_gfx_draw}, {"__gfx_texture", lb_gfx_texture}, {"__gfx_texture_free", lb_gfx_texture_free}, {"__gfx_image", lb_gfx_image}, {"__gfx_save", lb_gfx_save}, {"__gfx_transform", lb_gfx_transform}, {"__gfx_place", lb_gfx_place},
    {"__gfx_mesh", lb_gfx_mesh}, {"__gfx_mesh_free", lb_gfx_mesh_free},
    {"__gfx_device", lb_gfx_device}, {"__gfx_sdf", lb_gfx_sdf}, {"__gfx_win_open", lb_gfx_win_open},
    {"__gfx_win_poll", lb_gfx_win_poll}, {"__gfx_win_key", lb_gfx_win_key}, {"__gfx_win_mouse", lb_gfx_win_mouse},
    {"__gfx_win_size", lb_gfx_win_size}, {"__gfx_win_title", lb_gfx_win_title}, {"__gfx_win_close", lb_gfx_win_close},
    {NULL, NULL}};
