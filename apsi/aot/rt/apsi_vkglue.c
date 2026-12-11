/* Calling a @kernel function: kernel(n, args...) runs the body once per index 0..n-1 (n: an Int, or a tuple for
   2-D / 3-D grids) on the GPU through Vulkan, and on the processor when there is no Vulkan device (or
   APSI_VK=0). Lists and tensors given for Buffer parameters are copied to the card as 32-bit numbers and, when the
   kernel writes them, back into the same list / tensor. */
static int vk_grid(AV g, int nids, uint32_t out[3]) {
    out[0] = out[1] = out[2] = 1;
    if (g.t == T_INT) { if (nids != 1 || g.i < 0 || g.i > 0xFFFFFFFFLL) return 0; out[0] = (uint32_t)g.i; return 1; }
    if (g.t == T_OBJ && (g.o->kind == O_TUPLE || g.o->kind == O_LIST)) {
        AList *l = (AList *)g.o;
        if (l->len != nids) return 0;
        for (int i = 0; i < nids; i++) {
            if (l->v[i].t != T_INT || l->v[i].i < 0 || l->v[i].i > 0xFFFFFFFFLL) return 0;
            out[i] = (uint32_t)l->v[i].i;
        }
        return 1;
    }
    return 0;
}

static int vk_off(void) {
    const char *e = getenv("APSI_VK");
    return e && *e == '0';
}

A_CC AV a_vk_kernel(const AVkMeta *m, int n, AV *a, AV body) {
    if (n != m->nargs + 1) a_error("TypeError", "%s() takes the grid size and %d more arguments (%d given)", m->name, m->nargs, n - 1);
    uint32_t grid[3];
    if (!vk_grid(a[0], m->nids, grid))
        a_error("TypeError", "%s(): the grid is %s", m->name, m->nids == 1 ? "an Int >= 0" : "a tuple of Ints >= 0");
    if (!vk_off() && apsi_vk_init()) {
        unsigned char pc[256];
        void *ptrs[64]; size_t sizes[64]; int wr[64]; int nb = 0;
        memset(pc, 0, sizeof pc);
        memcpy(pc, grid, 12);
        int ok = m->pc_size <= sizeof pc;
        for (int k = 0; k < m->nargs && ok; k++) {
            AV v = a[1 + k];
            char kd = m->kinds[k];
            if (kd == 'f') { float f = v.t == T_FLOAT ? (float)v.f : v.t == T_INT ? (float)v.i : 0; if (v.t != T_FLOAT && v.t != T_INT) ok = 0; memcpy(pc + m->pc_off[k], &f, 4); }
            else if (kd == 'i') { if (v.t != T_INT) { ok = 0; break; } int32_t x = (int32_t)v.i; memcpy(pc + m->pc_off[k], &x, 4); }
            else {
                int64_t len; int isf = kd == 'F';
                if (v.t == T_OBJ && v.o->kind == O_LIST) len = ((AList *)v.o)->len;
                else if (v.t == T_OBJ && v.o->kind == O_TENSOR && !((ATensor *)v.o)->dev) len = ((ATensor *)v.o)->n;
                else { ok = 0; break; }
                void *buf = malloc((size_t)(len ? len : 1) * 4);
                if (v.o->kind == O_LIST) {
                    AV *xs = ((AList *)v.o)->v;
                    for (int64_t i = 0; i < len; i++) {
                        if (isf) { float f; if (xs[i].t == T_FLOAT) f = (float)xs[i].f; else if (xs[i].t == T_INT) f = (float)xs[i].i; else { ok = 0; break; } ((float *)buf)[i] = f; }
                        else { if (xs[i].t != T_INT) { ok = 0; break; } ((int32_t *)buf)[i] = (int32_t)xs[i].i; }
                    }
                } else {
                    ATensor *t = (ATensor *)v.o;
                    for (int64_t i = 0; i < len; i++) {
                        double d = t->dt == DT_F64 ? ((double *)t->p)[i] : t->dt == DT_F32 ? ((float *)t->p)[i] :
                                   t->dt == DT_I64 ? (double)((int64_t *)t->p)[i] : ((uint8_t *)t->p)[i];
                        if (isf) ((float *)buf)[i] = (float)d; else ((int32_t *)buf)[i] = (int32_t)d;
                    }
                }
                ptrs[nb] = buf; sizes[nb] = (size_t)len * 4; wr[nb] = m->written[nb] == '1'; nb++;
            }
        }
        if (ok) {
            uint32_t g[3];
            for (int d = 0; d < 3; d++) g[d] = (grid[d] + m->local[d] - 1) / m->local[d];
            if (apsi_vk_run(m->code, m->nbytes, g[0] ? g[0] : 1, g[1] ? g[1] : 1, g[2] ? g[2] : 1, pc, m->pc_size, nb, ptrs, sizes, wr) == 0) {
                int b = 0;
                for (int k = 0; k < m->nargs; k++) {
                    char kd = m->kinds[k];
                    if (kd != 'F' && kd != 'I') continue;
                    AV v = a[1 + k];
                    if (wr[b]) {
                        if (v.o->kind == O_LIST) {
                            AList *l = (AList *)v.o;
                            for (int64_t i = 0; i < l->len; i++)
                                l->v[i] = kd == 'F' ? a_float(((float *)ptrs[b])[i]) : a_int(((int32_t *)ptrs[b])[i]);
                        } else {
                            ATensor *t = (ATensor *)v.o;
                            for (int64_t i = 0; i < t->n; i++) {
                                double d = kd == 'F' ? ((float *)ptrs[b])[i] : ((int32_t *)ptrs[b])[i];
                                if (t->dt == DT_F64) ((double *)t->p)[i] = d; else if (t->dt == DT_F32) ((float *)t->p)[i] = (float)d;
                                else if (t->dt == DT_I64) ((int64_t *)t->p)[i] = (int64_t)d;
                            }
                        }
                    }
                    free(ptrs[b]); b++;
                }
                return A_NONE;
            }
        }
        for (int b = 0; b < nb; b++) free(ptrs[b]);
    }
    /* the processor: the body for every index (the same results, in 64-bit numbers) */
    AV args[70];
    if (m->nargs + m->nids > 64) a_error("TypeError", "%s(): too many arguments", m->name);
    for (int k = 0; k < m->nargs; k++) args[m->nids + k] = a[1 + k];
    for (uint32_t z = 0; z < grid[2]; z++)
        for (uint32_t y = 0; y < grid[1]; y++)
            for (uint32_t x = 0; x < grid[0]; x++) {
                args[0] = a_int(x);
                if (m->nids > 1) args[1] = a_int(y);
                if (m->nids > 2) args[2] = a_int(z);
                a_call(body, m->nids + m->nargs, args, NULL);
            }
    return A_NONE;
}
