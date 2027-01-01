/* Apsi native runtime: tensors (n-dimensional arrays), their maths, and reverse-mode automatic differentiation.
 * Tensors are contiguous, row-major; float64 by default as in Apsi, with float32, int64 and bool. Every operation
 * broadcasts like NumPy. A value being differentiated is a Node: the operations on it are recorded, and grad()
 * walks them backwards with the same generic operations, so gradients work on numbers, quantities and tensors. */
#include "apsi_rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>                       /* before windows.h: the HTTP server's sockets (apsi_lib.c) */
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

enum { DT_F64 = 0, DT_F32, DT_I64, DT_BOOL, DT_U8 };   /* DT_U8: the codes of a quantised tensor (1 byte each); any other use sees int64 (as_tensor) */
static const char *dt_name[] = {"float64", "float32", "int64", "bool", "uint8"};
static const int dt_size[] = {8, 4, 8, 1, 1};
#define MAXD 8
typedef struct ATensor { AObj h; uint8_t dt, nd, dev, pad; int64_t sh[MAXD]; int64_t n; void *p; AObj *base; } ATensor;   /* base: the tensor whose buffer this one shares (a reshape) */
typedef struct ANode { AObj h; AV val; int op; AV a, b, x; AV grad; int64_t id; int seen; int lvl; } ANode;   /* lvl: the grad() call that recorded it */
#define TT(v) ((ATensor *)(v).o)
#define ND(v) ((ANode *)(v).o)

static int is_t(AV v) { return v.t == T_OBJ && v.o->kind == O_TENSOR; }
int a_tensor_f64_view(AV v, int nd, double **p, int64_t *sh) {
    if (!is_t(v)) return 0;
    ATensor *t = TT(v);
    if (t->dev || t->dt != DT_F64 || t->nd != nd) return 0;
    *p = (double *)t->p;
    for (int d = 0; d < nd; d++) sh[d] = t->sh[d];
    return 1;
}
static int is_n(AV v) { return v.t == T_OBJ && v.o->kind == O_NODE; }
static int is_num(AV v) { return v.t == T_INT || v.t == T_FLOAT || v.t == T_BOOL; }
static AV tcopy(struct ATensor *a, int dt);
void a_gpu_upload(void *dst, const void *src, size_t n); void a_gpu_copy(void *dst, const void *src, size_t n);
static AV t_softmax(AV v, int ax, int logsm);
static int on_dev(AV v); static AV to_host(AV v); static AV to_dev(AV v);
static AV d_ewise(int op, AV av, AV bv); static AV d_unary(int u, AV v); static AV d_reduce(int op, AV v, AV axis, int keep, int ddof);
static AV d_matmul(AV av, AV bv); static AV d_permute(AV v, const int *perm); static AV d_softmax(AV v, int ax, int logsm);
static void d_fill(ATensor *o, float v); static ATensor *d_new(int dt, int nd, const int64_t *sh);

/* ------------------------------------------------------------------ making tensors */
void a_gpu_free(void *p);
/* buffers of collected tensors are kept for the next tensors of the same size: no fresh pages, warm caches. Many
   are kept (a loop makes thousands of temporaries between collections): on Windows a freed heap block is given back to
   the system, and each new one then costs a page fault per 4 KB. Free lists by size, kept in the buffers themselves. */
#define POOL_B 512
#define POOL_MAX ((size_t)512 << 20)
typedef struct PoolBuf { struct PoolBuf *next; size_t bytes; } PoolBuf;
static PoolBuf *pool[POOL_B];
static size_t pool_bytes = 0;
static unsigned pool_hash(size_t bytes) { uint64_t h = (uint64_t)bytes * 0x9E3779B97F4A7C15ull; return (unsigned)(h >> 55) & (POOL_B - 1); }
static void *pool_get(size_t bytes) {
    if (bytes < 16) return NULL;
    PoolBuf **q = &pool[pool_hash(bytes)];
    for (PoolBuf *b = *q; b; q = &b->next, b = b->next)
        if (b->bytes == bytes) { *q = b->next; pool_bytes -= bytes; return b; }
    return NULL;
}
static void pool_put(void *p, size_t bytes) {
    if (bytes < 16 || pool_bytes + bytes > POOL_MAX) { free(p); return; }
    PoolBuf *b = (PoolBuf *)p; unsigned h = pool_hash(bytes);
    b->bytes = bytes; b->next = pool[h]; pool[h] = b; pool_bytes += bytes;
}
void a_unmap(void *p, size_t bytes);
static void tfree(AObj *o) {
    ATensor *t = (ATensor *)o;
    if (t->base) return;                       /* a view: the buffer is its base's */
    if (t->pad == 2) { a_unmap(t->p, (size_t)t->n); return; }   /* a file mapped into memory (open_tensor) */
    if (t->dev) a_gpu_free(t->p); else pool_put(t->p, (size_t)t->n * (size_t)dt_size[t->dt]);
}
static void tmark(AObj *o) { (void)o; }
static ATensor *t_new(int dt, int nd, const int64_t *sh) {
    ATensor *t = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    t->dt = (uint8_t)dt; t->nd = (uint8_t)nd; t->n = 1;
    for (int i = 0; i < nd; i++) { if (sh[i] < 0) a_error("ValueError", "negative dimension"); t->sh[i] = sh[i]; t->n *= sh[i]; }
    size_t bytes = (size_t)t->n * (size_t)dt_size[dt];
    t->p = pool_get(bytes);
    if (!t->p) t->p = malloc(bytes ? bytes : 1);          /* not cleared: every maker writes every element (t_zeros clears) */
    if (!t->p) a_error("MemoryError", "cannot allocate a tensor of %lld elements", (long long)t->n);
    a_note_alloc(bytes);
    return t;
}
static ATensor *t_zeros(int dt, int nd, const int64_t *sh) { ATensor *t = t_new(dt, nd, sh); memset(t->p, 0, (size_t)t->n * (size_t)dt_size[dt]); return t; }
static ATensor *t_like(ATensor *a, int dt) {
    if (a->dev) { ATensor *o = d_new(dt, a->nd, a->sh); d_fill(o, 0.0f); return o; }
    return t_zeros(dt, a->nd, a->sh);
}
#ifdef APSI_CHECK_DEV
static inline double t_get_at(ATensor *t, int64_t i, const char *fn, int line) {
    if (t->dev) a_error("RuntimeError", "internal: a host read of a tensor on the card (%s, line %d)", fn, line);
#define t_get(t, i) t_get_at((t), (i), __func__, __LINE__)
#else
static inline double t_get(ATensor *t, int64_t i) {
#endif
    switch (t->dt) {
    case DT_F64: return ((double *)t->p)[i];
    case DT_F32: return ((float *)t->p)[i];
    case DT_I64: return (double)((int64_t *)t->p)[i];
    default: return ((uint8_t *)t->p)[i];
    }
}
static inline void t_set(ATensor *t, int64_t i, double v) {
    switch (t->dt) {
    case DT_F64: ((double *)t->p)[i] = v; break;
    case DT_F32: ((float *)t->p)[i] = (float)v; break;
    case DT_I64: ((int64_t *)t->p)[i] = (int64_t)v; break;
    case DT_U8: ((uint8_t *)t->p)[i] = (uint8_t)((int64_t)v & 255); break;
    default: ((uint8_t *)t->p)[i] = v != 0; break;
    }
}
static AV t_scalar(ATensor *t, int64_t i) {
    switch (t->dt) {
    case DT_I64: return a_int(((int64_t *)t->p)[i]);
    case DT_BOOL: return a_bool(((uint8_t *)t->p)[i]);
    case DT_U8: return a_int(((uint8_t *)t->p)[i]);
    default: return a_float(t_get(t, i));
    }
}
static int64_t prod(const int64_t *s, int nd) { int64_t n = 1; for (int i = 0; i < nd; i++) n *= s[i]; return n; }

/* nested lists -> a tensor */
static int infer(AV v, int depth, int64_t *sh, int *nd, int *dt) {
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) {
        AList *l = (AList *)v.o;
        if (depth >= MAXD) a_error("ValueError", "too many dimensions");
        if (depth >= *nd) { *nd = depth + 1; sh[depth] = l->len; }
        else if (sh[depth] != l->len) a_error("ValueError", "a tensor needs lists of equal length (ragged nesting)");
        for (int64_t i = 0; i < l->len; i++) infer(l->v[i], depth + 1, sh, nd, dt);
        return 1;
    }
    if (is_t(v)) {
        ATensor *t = TT(v);
        for (int i = 0; i < t->nd; i++) {
            if (depth + i >= *nd) { *nd = depth + i + 1; sh[depth + i] = t->sh[i]; }
            else if (sh[depth + i] != t->sh[i]) a_error("ValueError", "a tensor needs parts of equal shape");
        }
        if (t->dt == DT_F64 || t->dt == DT_F32) *dt = DT_F64; else if (t->dt == DT_I64 && *dt == DT_BOOL) *dt = DT_I64;
        return 1;
    }
    if (depth != *nd && *nd > 0 && depth < *nd) a_error("ValueError", "a tensor needs lists of equal length (ragged nesting)");
    if (v.t == T_FLOAT) *dt = DT_F64;
    else if (v.t == T_INT) { if (*dt == DT_BOOL) *dt = DT_I64; }
    else if (v.t == T_BOOL) {}
    else if (is_n(v)) *dt = DT_F64;
    else a_error("TypeError", "a tensor holds numbers, not %s", a_is(v, O_STR) ? "text" : "this value");
    return 0;
}
static void fill_from(ATensor *t, AV v, int64_t *pos) {
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) { AList *l = (AList *)v.o; for (int64_t i = 0; i < l->len; i++) fill_from(t, l->v[i], pos); return; }
    if (is_t(v)) { ATensor *s = TT(v); for (int64_t i = 0; i < s->n; i++) t_set(t, (*pos)++, t_get(s, i)); return; }
    if (is_n(v)) v = ND(v)->val;
    t_set(t, (*pos)++, v.t == T_FLOAT ? v.f : (double)v.i);
}
static int dt_from_name(AV d) {
    if (d.t == T_NONE) return -1;
    const char *s = a_is(d, O_STR) ? ((AStr *)d.o)->s : a_is(d, O_BUILTIN) ? ((ABuiltin *)d.o)->name : "";   /* dtype=bool / int / float */
    if (!strcmp(s, "float")) return DT_F64;
    if (!strcmp(s, "float64") || !strcmp(s, "f64") || !strcmp(s, "fp64")) return DT_F64;
    if (!strcmp(s, "float32") || !strcmp(s, "f32") || !strcmp(s, "fp32") || !strcmp(s, "f16") || !strcmp(s, "fp16") || !strcmp(s, "bf16")) return DT_F32;
    if (!strcmp(s, "int64") || !strcmp(s, "i64") || !strcmp(s, "int") || !strcmp(s, "int8") || !strcmp(s, "uint8") || !strcmp(s, "int4") || !strcmp(s, "i32") || !strcmp(s, "int32") || !strcmp(s, "int16") || !strcmp(s, "uint16") || !strcmp(s, "uint32") || !strcmp(s, "uint64")) return DT_I64;   /* integers are held as int64 */
    if (!strcmp(s, "bool")) return DT_BOOL;
    a_error("ValueError", "unknown dtype '%s'", s);
}
static AV kwget(ADict *kw, const char *name) { AV v; if (kw && a_dict_get(kw, a_str(name), &v)) return v; return A_NONE; }
AV t_from(AV v, int dt) {
    int64_t sh[MAXD]; int nd = 0, d = DT_BOOL;
    infer(v, 0, sh, &nd, &d);
    if (dt >= 0) d = dt;
    ATensor *t = t_new(d, nd, sh);
    int64_t pos = 0; fill_from(t, v, &pos);
    return a_obj(t);
}
static AV tcopy(ATensor *a, int dt) {
    if (a->dev) {
        if (dt < 0 || dt == DT_F32 || dt == DT_F64 || dt == a->dt) { ATensor *o = d_new(dt < 0 ? a->dt : dt, a->nd, a->sh); a_gpu_copy(o->p, a->p, (size_t)a->n * 4); return a_obj(o); }
        int sp = a_ntmp; AV h = to_host(a_obj(a)); A_PUSH(h); AV r = tcopy(TT(h), dt); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r;
    }
    ATensor *t = t_like(a, dt < 0 ? a->dt : dt);
    if (t->dt == a->dt) memcpy(t->p, a->p, (size_t)a->n * (size_t)dt_size[a->dt]);
    else if (a->dt == DT_BOOL && t->dt == DT_F32) { const uint8_t *x = (const uint8_t *)a->p; float *r = (float *)t->p; for (int64_t i = 0; i < a->n; i++) r[i] = (float)x[i]; }
    else if (a->dt == DT_BOOL && t->dt == DT_F64) { const uint8_t *x = (const uint8_t *)a->p; double *r = (double *)t->p; for (int64_t i = 0; i < a->n; i++) r[i] = (double)x[i]; }
    else if (a->dt == DT_F32 && t->dt == DT_F64) { const float *x = (const float *)a->p; double *r = (double *)t->p; for (int64_t i = 0; i < a->n; i++) r[i] = (double)x[i]; }
    else if (a->dt == DT_F64 && t->dt == DT_F32) { const double *x = (const double *)a->p; float *r = (float *)t->p; for (int64_t i = 0; i < a->n; i++) r[i] = (float)x[i]; }
    else for (int64_t i = 0; i < a->n; i++) t_set(t, i, t_get(a, i));
    return a_obj(t);
}
static AV as_tensor(AV v) {
    while (v.t == T_OBJ && v.o->kind == O_NODE) v = ((ANode *)v.o)->val;   /* a value nested grad() calls recorded */
    if (is_t(v)) return TT(v)->dt == DT_U8 ? tcopy(TT(v), DT_I64) : v;   /* (codes: every other operation sees int64) */
    if (is_num(v)) { ATensor *t = t_new(v.t == T_FLOAT ? DT_F64 : v.t == T_INT ? DT_I64 : DT_BOOL, 0, NULL); t_set(t, 0, v.t == T_FLOAT ? v.f : (double)v.i); return a_obj(t); }
    return t_from(v, -1);
}
static int shape_args(int n, AV *a, int64_t *sh) {
    if (n == 1 && (a_is(a[0], O_LIST) || a_is(a[0], O_TUPLE))) {
        AList *l = (AList *)a[0].o; if (l->len > MAXD) a_error("ValueError", "too many dimensions");
        for (int64_t i = 0; i < l->len; i++) sh[i] = l->v[i].i;
        return (int)l->len;
    }
    if (n > MAXD) a_error("ValueError", "too many dimensions");
    for (int i = 0; i < n; i++) { if (a[i].t != T_INT) a_error("TypeError", "a shape is whole numbers"); sh[i] = a[i].i; }
    return n;
}

/* ------------------------------------------------------------------ printing (as Apsi prints NumPy arrays) */
typedef struct { char *p; int64_t n, cap; } TB;
static void tb_put(TB *b, const char *s) {
    int64_t k = (int64_t)strlen(s);
    if (b->n + k + 1 > b->cap) { b->cap = (b->n + k + 1) * 2 + 64; b->p = (char *)realloc(b->p, (size_t)b->cap); }
    memcpy(b->p + b->n, s, (size_t)k); b->n += k; b->p[b->n] = 0;
}
static void elem_text(ATensor *t, int64_t i, char *out, int width) {
    char s[64];
    if (t->dt == DT_BOOL) snprintf(s, sizeof s, "%s", t_get(t, i) != 0 ? "true" : "false");
    else if (t->dt == DT_I64) snprintf(s, sizeof s, "%lld", (long long)((int64_t *)t->p)[i]);
    else if (t->dt == DT_U8) snprintf(s, sizeof s, "%d", (int)((uint8_t *)t->p)[i]);
    else {
        double v = t_get(t, i);
        if (isnan(v)) snprintf(s, sizeof s, "nan");
        else if (isinf(v)) snprintf(s, sizeof s, v > 0 ? "inf" : "-inf");
        else {
            snprintf(s, sizeof s, "%.6g", v);
            if (!strchr(s, '.') && !strchr(s, 'e') && !strchr(s, 'n')) strcat(s, ".");
        }
    }
    if (width > 0) snprintf(out, 64, "%*s", width, s); else strcpy(out, s);
}
static int summarize(ATensor *t) { return t->n > 40; }
static void print_rec(TB *b, ATensor *t, int ax, int64_t off, int64_t stride_total, int width, int indent, int sum) {
    int64_t len = t->sh[ax];
    int64_t inner = stride_total / (len ? len : 1);
    tb_put(b, "[");
    int last = ax == t->nd - 1;
    int line = indent + 1;
    for (int64_t i = 0; i < len; i++) {
        if (sum && len > 6 && i == 3) {
            if (last) { tb_put(b, "..., "); line += 5; }
            else {
                tb_put(b, "...,");
                for (int k = 0; k < t->nd - ax - 1; k++) tb_put(b, "\n");
                for (int k = 0; k <= indent; k++) tb_put(b, " ");
            }
            i = len - 3;
        }
        if (last) {
            char s[64]; elem_text(t, off + i, s, width);
            int k = (int)strlen(s);
            if (i > 0 && line + k + 2 > 100) { if (b->n && b->p[b->n - 1] == ' ') b->p[--b->n] = 0; tb_put(b, "\n"); for (int q = 0; q <= indent; q++) tb_put(b, " "); line = indent + 1; }
            tb_put(b, s); line += k;
            if (i < len - 1) { tb_put(b, ", "); line += 2; }
        } else {
            print_rec(b, t, ax + 1, off + i * inner, inner, width, indent + 1, sum);
            if (i < len - 1) {
                tb_put(b, ",");
                for (int k = 0; k < t->nd - ax - 1; k++) tb_put(b, "\n");
                for (int k = 0; k <= indent; k++) tb_put(b, " ");
            }
        }
    }
    tb_put(b, "]");
}
char *t_text(AV v, int top) {
    if (on_dev(v)) { int sp = a_ntmp; AV h = to_host(v); A_PUSH(h); char *s = t_text(h, top); a_ntmp = sp; return s; }
    ATensor *t = TT(v);
    TB b = {0};
    if (!top && t->n > 8) {
        char s[128]; int k = snprintf(s, sizeof s, "Tensor[");
        for (int i = 0; i < t->nd; i++) k += snprintf(s + k, sizeof s - (size_t)k, i ? "x%lld" : "%lld", (long long)t->sh[i]);
        snprintf(s + k, sizeof s - (size_t)k, "]");
        tb_put(&b, s); return b.p;
    }
    if (t->nd == 0) { char s[64]; elem_text(t, 0, s, 0); tb_put(&b, s); return b.p; }
    int width = 0, sum = summarize(t);
    if (t->dt == DT_I64 || t->dt == DT_U8) for (int64_t i = 0; i < t->n; i++) { char s[64]; elem_text(t, i, s, 0); int k = (int)strlen(s); if (k > width) width = k; }
    if (t->n == 0) { tb_put(&b, "[]"); return b.p; }
    print_rec(&b, t, 0, 0, t->n, width, 0, sum);
    return b.p;
}

/* ------------------------------------------------------------------ broadcasting element-wise operations */
enum { E_ADD, E_SUB, E_MUL, E_DIV, E_POW, E_MOD, E_FLOORDIV, E_MAX, E_MIN, E_LT, E_LE, E_GT, E_GE, E_EQ, E_NE, E_AND, E_OR, E_XOR, E_ATAN2 };
static int bshape(ATensor *a, ATensor *b, int64_t *out) {
    int nd = a->nd > b->nd ? a->nd : b->nd;
    for (int i = 0; i < nd; i++) {
        int64_t x = i < nd - a->nd ? 1 : a->sh[i - (nd - a->nd)];
        int64_t y = i < nd - b->nd ? 1 : b->sh[i - (nd - b->nd)];
        if (x != y && x != 1 && y != 1) {
            char s1[64] = "", s2[64] = "";
            for (int k = 0; k < a->nd; k++) snprintf(s1 + strlen(s1), 64 - strlen(s1), k ? "x%lld" : "%lld", (long long)a->sh[k]);
            for (int k = 0; k < b->nd; k++) snprintf(s2 + strlen(s2), 64 - strlen(s2), k ? "x%lld" : "%lld", (long long)b->sh[k]);
            a_error("ValueError", "shapes [%s] and [%s] do not broadcast", s1, s2);
        }
        out[i] = x == 1 ? y : x;
    }
    return nd;
}
static void bstrides(ATensor *a, int nd, const int64_t *osh, int64_t *st) {
    int64_t s = 1;
    for (int i = nd - 1; i >= 0; i--) {
        int ai = i - (nd - a->nd);
        if (ai < 0 || a->sh[ai] == 1) st[i] = 0; else { st[i] = s; }
        if (ai >= 0) s *= a->sh[ai];
    }
    (void)osh;
}
static inline double eop(int op, double x, double y) {
    switch (op) {
    case E_ADD: return x + y; case E_SUB: return x - y; case E_MUL: return x * y; case E_DIV: return x / y;
    case E_POW: return pow(x, y);
    case E_MOD: { double r = fmod(x, y); if (r != 0 && ((r < 0) != (y < 0))) r += y; return r; }
    case E_FLOORDIV: return floor(x / y);
    case E_MAX: return x > y || isnan(x) ? x : y; case E_MIN: return x < y || isnan(x) ? x : y;
    case E_LT: return x < y; case E_LE: return x <= y; case E_GT: return x > y; case E_GE: return x >= y;
    case E_EQ: return x == y; case E_NE: return x != y;
    case E_AND: return (x != 0) && (y != 0); case E_OR: return (x != 0) || (y != 0); case E_XOR: return (x != 0) != (y != 0);
    case E_ATAN2: return atan2(x, y);
    default: return NAN;
    }
}
static int res_dt(int op, ATensor *a, ATensor *b) {
    if (op >= E_LT && op <= E_XOR) return DT_BOOL;
    if (op == E_DIV || op == E_ATAN2) return (a->dt == DT_F32 && (b->dt == DT_F32 || b->nd == 0)) ? DT_F32 : DT_F64;
    int fa = a->dt <= DT_F32, fb = b->dt <= DT_F32;
    if (fa || fb) {
        if (a->dt == DT_F64 || b->dt == DT_F64) {
            if (a->dt == DT_F32 && b->nd == 0 && b->dt != DT_F64) return DT_F32;
            if (b->dt == DT_F32 && a->nd == 0 && a->dt != DT_F64) return DT_F32;
            if (a->dt == DT_F32 && b->nd == 0) return DT_F32;      /* a scalar does not widen a float32 tensor */
            if (b->dt == DT_F32 && a->nd == 0) return DT_F32;
            return DT_F64;
        }
        return DT_F32;
    }
    if (op == E_POW && b->dt == DT_I64) return DT_I64;
    return DT_I64;
}

/* broadcasting in rows: the last axis runs with stride 0 or 1 on each side, which the compiler vectorizes */
/* rows of the output: the switch on the operation and on which side broadcasts is taken once, outside */
#define ROW_WALK(BODY)                                                                                         \
    for (int64_t q = 0; q < rows; q++) {                                                                       \
        const T *xa = x + ia, *yb = y + ib; T *rr = r + q * L;                                                 \
        BODY                                                                                                   \
        for (int d = nd - 2; d >= 0; d--) {                                                                    \
            idx[d]++; ia += sa[d]; ib += sb[d];                                                                \
            if (idx[d] < osh[d]) break;                                                                        \
            ia -= sa[d] * osh[d]; ib -= sb[d] * osh[d]; idx[d] = 0;                                            \
        }                                                                                                      \
    }
#define ROW_OP(OPX)                                                                                            \
    if (xs && ys) { ROW_WALK(for (int64_t i = 0; i < L; i++) rr[i] = OPX(xa[i], yb[i]);) }                    \
    else if (xs) { ROW_WALK(T v = yb[0]; for (int64_t i = 0; i < L; i++) rr[i] = OPX(xa[i], v);) }            \
    else if (ys) { ROW_WALK(T v = xa[0]; for (int64_t i = 0; i < L; i++) rr[i] = OPX(v, yb[i]);) }            \
    else { ROW_WALK(T v = OPX(xa[0], yb[0]); for (int64_t i = 0; i < L; i++) rr[i] = v;) }
#define OADD(p, q) ((p) + (q))
#define OSUB(p, q) ((p) - (q))
#define OMUL(p, q) ((p) * (q))
#define ODIV(p, q) ((p) / (q))
#define OGEN(p, q) ((T)eop(op, (p), (q)))
#define ROW_LOOP(T)                                                                                            \
    {                                                                                                          \
        const T *x = (const T *)A->p, *y = (const T *)B->p; T *r = (T *)o->p;                                 \
        int64_t L = osh[nd - 1], rows = o->n / (L ? L : 1), xs = sa[nd - 1], ys = sb[nd - 1];                   \
        int64_t idx[MAXD] = {0}, ia = 0, ib = 0;                                                              \
        switch (op) {                                                                                         \
        case E_ADD: ROW_OP(OADD) break; case E_SUB: ROW_OP(OSUB) break;                                       \
        case E_MUL: ROW_OP(OMUL) break; case E_DIV: ROW_OP(ODIV) break;                                       \
        default: ROW_OP(OGEN) break;                                                                          \
        }                                                                                                      \
    }
static AV ewise_rows(int op, ATensor *A, ATensor *B, int dt, int nd0, const int64_t *osh0) {
    int64_t sa0[MAXD], sb0[MAXD];
    bstrides(A, nd0, osh0, sa0); bstrides(B, nd0, osh0, sb0);
    if ((sa0[nd0 - 1] != 0 && sa0[nd0 - 1] != 1) || (sb0[nd0 - 1] != 0 && sb0[nd0 - 1] != 1)) return A_NONE;
    ATensor *o = t_new(dt, nd0, osh0);
    /* merge neighbouring axes that walk the same way on both sides: longer inner rows */
    int64_t osh[MAXD], sa[MAXD], sb[MAXD]; int nd = 0;
    for (int d = 0; d < nd0; d++) {
        if (osh0[d] == 1) continue;
        if (nd > 0 && sa[nd - 1] == sa0[d] * osh0[d] && sb[nd - 1] == sb0[d] * osh0[d]) {
            osh[nd - 1] *= osh0[d]; sa[nd - 1] = sa0[d]; sb[nd - 1] = sb0[d];
        } else { osh[nd] = osh0[d]; sa[nd] = sa0[d]; sb[nd] = sb0[d]; nd++; }
    }
    if (nd == 0) { osh[0] = 1; sa[0] = 0; sb[0] = 0; nd = 1; }
    if ((sa[nd - 1] != 0 && sa[nd - 1] != 1) || (sb[nd - 1] != 0 && sb[nd - 1] != 1)) { osh[nd] = 1; sa[nd] = 0; sb[nd] = 0; nd++; }
    if (dt == DT_F64) { typedef double T; ROW_LOOP(T) } else { typedef float T; ROW_LOOP(T) }
    return a_obj(o);
}

static int same_shape(ATensor *a, ATensor *b) {
    if (a->nd != b->nd) return 0;
    for (int i = 0; i < a->nd; i++) if (a->sh[i] != b->sh[i]) return 0;
    return 1;
}
/* ANX on x86-64: the vector kernels below, used when the processor has them (checked once): 1 AVX, 2 AVX2 too;
   the runtime itself is built for any x86-64. APSI_AVX=0: none. */
#if defined(__ANXC__) && defined(__x86_64__)
#define ANX_VEC 1
static int cpu_vec_state = -1;
static int cpu_vec(void) {
    if (cpu_vec_state < 0) {
        uint32_t r1[4] = {0}, r7[4] = {0};
        __builtin_anx_cpuid(0, 0, r1);
        int top = (int)r1[0], lv = 0;
        __builtin_anx_cpuid(1, 0, r1);
        if (((r1[2] >> 27) & 1) && ((r1[2] >> 28) & 1) && (__builtin_anx_xgetbv(0) & 6) == 6) {   /* OSXSAVE AVX, ymm saved */
            lv = 1;
            if (top >= 7) { __builtin_anx_cpuid(7, 0, r7); if ((r7[1] >> 5) & 1) lv = 2; }
        }
        const char *e = getenv("APSI_AVX");
        cpu_vec_state = e && e[0] == '0' ? 0 : lv;
    }
    return cpu_vec_state;
}
static int has_avx2(void) { return cpu_vec() >= 2; }
static int sse41_state = -1;
static int has_sse41(void) {                          /* SSE4.1 (roundps, pmovsxdq): the 128-bit kernels */
    if (sse41_state < 0) {
        uint32_t r1[4] = {0};
        __builtin_anx_cpuid(1, 0, r1);
        const char *e = getenv("APSI_SSE41");
        sse41_state = ((r1[2] >> 19) & 1) && !(e && e[0] == '0');
    }
    return sse41_state;
}
#else
#define ANX_VEC 0
#endif
/* ANX with AVX: the four arithmetic ops over arrays in 256-bit vectors (one kernel per op, type and form:
   code = float32 + 2 op + 8 mode, mode 0 two arrays, 1 y one number, 2 x one number). 1 when done */
#if ANX_VEC
#define VB4A(F, M, n, x, y, r) (op == E_ADD ? (__builtin_anx_vbin(F + 8 * M, n, x, y, r), 1) :                  \
    op == E_SUB ? (__builtin_anx_vbin(F + 2 + 8 * M, n, x, y, r), 1) :                                        \
    op == E_MUL ? (__builtin_anx_vbin(F + 4 + 8 * M, n, x, y, r), 1) :                                        \
    op == E_DIV ? (__builtin_anx_vbin(F + 6 + 8 * M, n, x, y, r), 1) : 0)
#define VB4S(F, M, n, x, y, r) (op == E_ADD ? (__builtin_anx_vbin(F + 32 + 8 * M, n, x, y, r), 1) :             \
    op == E_SUB ? (__builtin_anx_vbin(F + 34 + 8 * M, n, x, y, r), 1) :                                       \
    op == E_MUL ? (__builtin_anx_vbin(F + 36 + 8 * M, n, x, y, r), 1) :                                       \
    op == E_DIV ? (__builtin_anx_vbin(F + 38 + 8 * M, n, x, y, r), 1) : 0)   /* (SSE2: every x86-64) */
#define VB4(F, M, n, x, y, r) (cpu_vec() >= 1 ? VB4A(F, M, n, x, y, r) : VB4S(F, M, n, x, y, r))
#else
#define VB4(F, M, n, x, y, r) 0
#endif
static AV ewise(int op, AV av, AV bv) {
    if (on_dev(av) || on_dev(bv)) return d_ewise(op, av, bv);
    ATensor *a = TT(av), *b = TT(bv);
    int64_t osh[MAXD]; int nd = bshape(a, b, osh);
    int dt = res_dt(op, a, b);
    ATensor *o = t_new(dt, nd, osh);
    if (dt == DT_I64 && (op == E_FLOORDIV || op == E_MOD)) {
        for (int64_t i = 0; i < b->n; i++) if (t_get(b, i) == 0) a_error("ZeroDivisionError", "integer division by zero in a tensor");
    }
    /* x ** 1 and x ** 2 of a float tensor (the backward pass of x ** 2 makes x ** 1): x and x * x, what pow
       gives (exactly rounded) */
    if (op == E_POW && b->n == 1 && b->nd <= a->nd && a->dt == dt && (dt == DT_F64 || dt == DT_F32) && t_get(b, 0) == 1.0) {
        memcpy(o->p, a->p, (size_t)o->n * (size_t)dt_size[dt]);
        return a_obj(o);
    }
    if (op == E_POW && b->n == 1 && b->nd <= a->nd && a->dt == dt && (dt == DT_F64 || dt == DT_F32) && t_get(b, 0) == 2.0) {
        int64_t n = o->n;
        if (dt == DT_F64) { const double *x = (const double *)a->p; double *r = (double *)o->p;
            for (int64_t i = 0; i < n; i++) r[i] = x[i] * x[i]; }
        else { const float *x = (const float *)a->p; float *r = (float *)o->p;
#if ANX_VEC
            if (cpu_vec() >= 1) __builtin_anx_vbin(1 + 4, n, x, x, r); else __builtin_anx_vbin(1 + 4 + 32, n, x, x, r);
#else
            for (int64_t i = 0; i < n; i++) r[i] = x[i] * x[i];
#endif
        }
        return a_obj(o);
    }
    /* the fast paths: same shapes, or a scalar on one side, in float64 / float32 */
    if (dt == DT_F64 && a->dt == DT_F64 && b->dt == DT_F64 && (same_shape(a, b) || (a->n == 1 && a->nd <= b->nd) || (b->n == 1 && b->nd <= a->nd))) {
        double *x = (double *)a->p, *y = (double *)b->p, *r = (double *)o->p;
        int64_t n = o->n, sa = a->n == 1 ? 0 : 1, sb = b->n == 1 ? 0 : 1;
        if (sb == 0 && sa == 1) {            /* tensor op number: a loop the compiler vectorizes */
            double v = y[0];
            if (VB4(0, 1, n, x, &v, r)) return a_obj(o);
            switch (op) {
            case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = x[i] + v; return a_obj(o);
            case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = x[i] - v; return a_obj(o);
            case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = x[i] * v; return a_obj(o);
            case E_DIV: for (int64_t i = 0; i < n; i++) r[i] = x[i] / v; return a_obj(o);
            default: break;
            }
        } else if (sa == 0 && sb == 1) {
            double v = x[0];
            if (VB4(0, 2, n, &v, y, r)) return a_obj(o);
            switch (op) {
            case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = v + y[i]; return a_obj(o);
            case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = v - y[i]; return a_obj(o);
            case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = v * y[i]; return a_obj(o);
            case E_DIV: for (int64_t i = 0; i < n; i++) r[i] = v / y[i]; return a_obj(o);
            default: break;
            }
        } else if (sa == 1 && sb == 1) {
            if (VB4(0, 0, n, x, y, r)) return a_obj(o);
            switch (op) {
            case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = x[i] + y[i]; return a_obj(o);
            case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = x[i] - y[i]; return a_obj(o);
            case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = x[i] * y[i]; return a_obj(o);
            case E_DIV: for (int64_t i = 0; i < n; i++) r[i] = x[i] / y[i]; return a_obj(o);
            default: break;
            }
        }
        switch (op) {
        case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] + y[i * sb]; return a_obj(o);
        case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] - y[i * sb]; return a_obj(o);
        case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] * y[i * sb]; return a_obj(o);
        case E_DIV: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] / y[i * sb]; return a_obj(o);
        default: for (int64_t i = 0; i < n; i++) r[i] = eop(op, x[i * sa], y[i * sb]); return a_obj(o);
        }
    }
    if (dt == DT_F32 && (a->dt == DT_F32 || a->n == 1) && (b->dt == DT_F32 || b->n == 1) && (same_shape(a, b) || (a->n == 1 && a->nd <= b->nd) || (b->n == 1 && b->nd <= a->nd))) {
        float *r = (float *)o->p; int64_t n = o->n;
        if (a->dt == DT_F32 && b->dt == DT_F32) {
            float *x = (float *)a->p, *y = (float *)b->p; int64_t sa = a->n == 1 ? 0 : 1, sb = b->n == 1 ? 0 : 1;
            if (sa == 1 && sb == 1 && op <= E_DIV && VB4(1, 0, n, x, y, r)) {
            } else if (sa == 1 && sb == 0 && op <= E_DIV && VB4(1, 1, n, x, y, r)) {
            } else if (sa == 0 && sb == 1 && op <= E_DIV && VB4(1, 2, n, x, y, r)) {
            } else if (sa == 1 && sb == 1 && op <= E_DIV) {
                switch (op) {
                case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = x[i] + y[i]; break;
                case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = x[i] - y[i]; break;
                case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = x[i] * y[i]; break;
                default: for (int64_t i = 0; i < n; i++) r[i] = x[i] / y[i]; break;
                }
            } else for (int64_t i = 0; i < n; i++) r[i] = (float)eop(op, x[i * sa], y[i * sb]);
        } else if (a->dt == DT_F32) {
            float *x = (float *)a->p; double y = t_get(b, 0); float yf = (float)y;
            if (op < E_DIV && VB4(1, 1, n, x, &yf, r)) return a_obj(o);   /* (x / y: in double, as below) */
            switch (op) {
            case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = x[i] + yf; break;
            case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = x[i] - yf; break;
            case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = x[i] * yf; break;
            default: for (int64_t i = 0; i < n; i++) r[i] = (float)eop(op, x[i], y);
            }
        }
        else {
            double x = t_get(a, 0); float *y = (float *)b->p; float xf = (float)x;
            if (op < E_DIV && VB4(1, 2, n, &xf, y, r)) return a_obj(o);   /* (x / y: in double, as below) */
            switch (op) {
            case E_ADD: for (int64_t i = 0; i < n; i++) r[i] = xf + y[i]; break;
            case E_SUB: for (int64_t i = 0; i < n; i++) r[i] = xf - y[i]; break;
            case E_MUL: for (int64_t i = 0; i < n; i++) r[i] = xf * y[i]; break;
            default: for (int64_t i = 0; i < n; i++) r[i] = (float)eop(op, x, y[i]);
            }
        }
        return a_obj(o);
    }
    if (dt == DT_BOOL && op >= E_LT && op <= E_NE && (a->dt == DT_F32 || a->dt == DT_F64) && (b->dt == DT_F32 || b->dt == DT_F64)
        && (same_shape(a, b) || (a->n == 1 && a->nd <= b->nd) || (b->n == 1 && b->nd <= a->nd))) {
        /* comparisons of float tensors (masks): one tight loop instead of one generic step per element */
        uint8_t *r = (uint8_t *)o->p; int64_t n = o->n;
#define CMP_LOOP(TA, TB) do { const TA *x = (const TA *)a->p; const TB *y = (const TB *)b->p; \
        int64_t sa = a->n == 1 ? 0 : 1, sb = b->n == 1 ? 0 : 1; \
        switch (op) { \
        case E_LT: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] < y[i * sb]; break; \
        case E_LE: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] <= y[i * sb]; break; \
        case E_GT: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] > y[i * sb]; break; \
        case E_GE: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] >= y[i * sb]; break; \
        case E_EQ: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] == y[i * sb]; break; \
        default: for (int64_t i = 0; i < n; i++) r[i] = x[i * sa] != y[i * sb]; break; } } while (0)
        if (a->dt == DT_F32 && b->dt == DT_F32) CMP_LOOP(float, float);
        else if (a->dt == DT_F32 && b->n == 1 && op <= E_GE && (double)(float)t_get(b, 0) == t_get(b, 0)) {
            float yv = (float)t_get(b, 0); const float *x = (const float *)a->p;      /* the number is exact in float32 */
            switch (op) {
            case E_LT: for (int64_t i = 0; i < n; i++) r[i] = x[i] < yv; break;
            case E_LE: for (int64_t i = 0; i < n; i++) r[i] = x[i] <= yv; break;
            case E_GT: for (int64_t i = 0; i < n; i++) r[i] = x[i] > yv; break;
            default: for (int64_t i = 0; i < n; i++) r[i] = x[i] >= yv; break;
            }
        }
        else if (a->dt == DT_F64 && b->dt == DT_F64) CMP_LOOP(double, double);
        else if (a->dt == DT_F32) CMP_LOOP(float, double);
        else CMP_LOOP(double, float);
#undef CMP_LOOP
        return a_obj(o);
    }
    if ((dt == DT_F64 || dt == DT_F32) && nd >= 1 && o->n > 0 && op <= E_MIN) {
        int sp = a_ntmp;
        AV ca = a->dt == dt ? av : tcopy(a, dt); A_PUSH(ca);
        AV cb = b->dt == dt ? bv : tcopy(b, dt); A_PUSH(cb);
        AV r = ewise_rows(op, TT(ca), TT(cb), dt, nd, osh);
        a_ntmp = sp;
        if (r.t != T_NONE) return r;
    }
    int64_t sa[MAXD], sb[MAXD], idx[MAXD] = {0};
    bstrides(a, nd, osh, sa); bstrides(b, nd, osh, sb);
    int64_t ia = 0, ib = 0;
    for (int64_t i = 0; i < o->n; i++) {
        if (dt == DT_I64 && a->dt != DT_F64 && b->dt != DT_F64 && a->dt != DT_F32 && b->dt != DT_F32) {
            int64_t x = (int64_t)t_get(a, ia), y = (int64_t)t_get(b, ib), r;
            switch (op) {
            case E_ADD: r = x + y; break; case E_SUB: r = x - y; break; case E_MUL: r = x * y; break;
            case E_FLOORDIV: r = x / y; if ((x % y != 0) && ((x < 0) != (y < 0))) r--; break;
            case E_MOD: r = x % y; if (r != 0 && ((r < 0) != (y < 0))) r += y; break;
            case E_POW: { r = 1; for (int64_t k = 0; k < y; k++) r *= x; break; }
            case E_MAX: r = x > y ? x : y; break; case E_MIN: r = x < y ? x : y; break;
            default: r = (int64_t)eop(op, (double)x, (double)y);
            }
            ((int64_t *)o->p)[i] = r;
        } else t_set(o, i, eop(op, t_get(a, ia), t_get(b, ib)));
        for (int d = nd - 1; d >= 0; d--) {
            idx[d]++; ia += sa[d]; ib += sb[d];
            if (idx[d] < osh[d]) break;
            ia -= sa[d] * osh[d]; ib -= sb[d] * osh[d]; idx[d] = 0;
        }
    }
    return a_obj(o);
}
enum { U_NEG, U_ABS, U_EXP, U_LOG, U_SQRT, U_SIN, U_COS, U_TAN, U_TANH, U_RELU, U_SIGMOID, U_GELU, U_SOFTPLUS,
       U_FLOOR, U_CEIL, U_ROUND, U_NOT, U_LOG1P, U_EXPM1, U_ASIN, U_ACOS, U_ATAN, U_SINH, U_COSH, U_SIGN, U_ISNAN,
       U_ISFINITE, U_LOG2, U_LOG10, U_ERF, U_SQUARE, U_RSQRT, U_SILU, U_GELU_ERF };
static inline double uop(int op, double x) {
    switch (op) {
    case U_NEG: return -x; case U_ABS: return fabs(x); case U_EXP: return exp(x); case U_LOG: return log(x);
    case U_SQRT: return sqrt(x); case U_SIN: return sin(x); case U_COS: return cos(x); case U_TAN: return tan(x);
    case U_TANH: return tanh(x); case U_RELU: return x > 0 ? x : 0; case U_SIGMOID: return 1 / (1 + exp(-x));
    case U_GELU: return 0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    case U_GELU_ERF: return 0.5 * x * (1 + erf(x * 0.7071067811865476));
    case U_SOFTPLUS: return x > 30 ? x : log1p(exp(x));
    case U_FLOOR: return floor(x); case U_CEIL: return ceil(x); case U_ROUND: return nearbyint(x); case U_NOT: return x == 0;
    case U_LOG1P: return log1p(x); case U_EXPM1: return expm1(x); case U_ASIN: return asin(x); case U_ACOS: return acos(x);
    case U_ATAN: return atan(x); case U_SINH: return sinh(x); case U_COSH: return cosh(x);
    case U_SIGN: return (x > 0) - (x < 0); case U_ISNAN: return isnan(x); case U_ISFINITE: return isfinite(x);
    case U_LOG2: return log2(x); case U_LOG10: return log10(x); case U_ERF: return erf(x); case U_SQUARE: return x * x;
    case U_RSQRT: return 1 / sqrt(x); case U_SILU: return x / (1 + exp(-x));
    default: return NAN;
    }
}

/* ------------------------------------------------------------------ vector-friendly exp / expm1 / tanh (float64)
 * branch-free so that loops over arrays become SIMD code; about 1 ulp (exp) and 2 ulp (expm1, tanh) */
static inline double vexpm1_r(double r) {         /* expm1 on |r| <= ln2/2, Taylor to r^14 */
    double p = 1.0 / 87178291200.0;
    p = p * r + 1.0 / 6227020800.0; p = p * r + 1.0 / 479001600.0; p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0; p = p * r + 1.0 / 362880.0; p = p * r + 1.0 / 40320.0; p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0; p = p * r + 1.0 / 120.0; p = p * r + 1.0 / 24.0; p = p * r + 1.0 / 6.0; p = p * r + 0.5;
    return r + r * r * p;
}
static inline double vldexp(double x, double k) {      /* x * 2^k for whole k in [-1022, 1023], no int conversion */
    double m = k + 6755399441055744.0;                   /* 2^52 + 2^51: k now sits in the low bits */
    uint64_t b; memcpy(&b, &m, 8); b = (b + 1023) << 52;
    double s; memcpy(&s, &b, 8); return x * s;
}
static inline double vexp(double x) {
    double xc = x > 709.78 ? 709.78 : (x < -708.0 ? -708.0 : x);
    double k = __builtin_rint(xc * 1.4426950408889634);
    double r = (xc - k * 0.6931471803691238) - k * 1.9082149292705877e-10;
    double y = vldexp(vexpm1_r(r) + 1.0, k - 1.0) * 2.0;     /* (k up to 1024) */
    y = x > 709.78 ? __builtin_inf() : y;
    y = x < -745.2 ? 0.0 : y;
    return x != x ? x : y;
}
static inline double vexpm1(double x) {
    double xc = x > 709.0 ? 709.0 : (x < -60.0 ? -60.0 : x);
    double k = __builtin_rint(xc * 1.4426950408889634);
    double r = (xc - k * 0.6931471803691238) - k * 1.9082149292705877e-10;
    double e = vexpm1_r(r);
    double y = k == 0.0 ? e : vldexp(e + 1.0, k) - 1.0;
    return x != x ? x : (x > 709.78 ? __builtin_inf() : y);
}
static inline double vtanh(double x) {
    double ax = x < 0 ? -x : x;
    double e = vexpm1(-2.0 * (ax > 20.0 ? 20.0 : ax));   /* e^{-2|x|} - 1, exact for small x */
    double t = -e / (e + 2.0);
    return x < 0 ? -t : t;
}
static void vec_unary(int op, const double *x, double *r, int64_t n) {
    switch (op) {
    case U_EXP: for (int64_t i = 0; i < n; i++) r[i] = vexp(x[i]); break;
    case U_TANH: for (int64_t i = 0; i < n; i++) r[i] = vtanh(x[i]); break;
    case U_SIGMOID: for (int64_t i = 0; i < n; i++) r[i] = 1.0 / (1.0 + vexp(-x[i])); break;
    case U_GELU: for (int64_t i = 0; i < n; i++) { double v = x[i]; r[i] = 0.5 * v * (1.0 + vtanh(0.7978845608028654 * (v + 0.044715 * v * v * v))); } break;
    case U_SILU: for (int64_t i = 0; i < n; i++) r[i] = x[i] / (1.0 + vexp(-x[i])); break;
    case U_RELU: for (int64_t i = 0; i < n; i++) r[i] = x[i] > 0 ? x[i] : 0.0; break;
    case U_NEG: for (int64_t i = 0; i < n; i++) r[i] = -x[i]; break;
    case U_SQRT: for (int64_t i = 0; i < n; i++) r[i] = __builtin_sqrt(x[i]); break;
    case U_SQUARE: for (int64_t i = 0; i < n; i++) r[i] = x[i] * x[i]; break;
    case U_ABS: for (int64_t i = 0; i < n; i++) r[i] = x[i] < 0 ? -x[i] : x[i]; break;
    default: for (int64_t i = 0; i < n; i++) r[i] = uop(op, x[i]); break;
    }
}

static AV unary(int op, AV v) {
    if (on_dev(v)) return d_unary(op, v);
    ATensor *a = TT(v);
    int dt = a->dt;
    if (op == U_NOT || op == U_ISNAN || op == U_ISFINITE) dt = DT_BOOL;
    else if (dt == DT_BOOL || (dt == DT_I64 && !(op == U_NEG || op == U_ABS || op == U_RELU || op == U_SIGN || op == U_SQUARE || op == U_FLOOR || op == U_CEIL || op == U_ROUND))) dt = DT_F64;
    ATensor *o = t_like(a, dt);
#if ANX_VEC
    if (a->dt == DT_F64 && dt == DT_F64 && (op == U_EXP || op == U_TANH || op == U_SIGMOID) && has_avx2()) {
        if (op == U_EXP) __builtin_anx_vun(0, a->n, a->p, o->p);              /* ANX's 4-lane kernels (the code: */
        else if (op == U_TANH) __builtin_anx_vun(2, a->n, a->p, o->p);        /* a constant) */
        else __builtin_anx_vun(4, a->n, a->p, o->p);
        return a_obj(o);
    }
    if (a->dt == DT_F64 && dt == DT_F64 && (op == U_EXP || op == U_TANH || op == U_SIGMOID) && has_sse41()) {
        if (op == U_EXP) __builtin_anx_vun(64, a->n, a->p, o->p);             /* ... 2 lanes in SSE */
        else if (op == U_TANH) __builtin_anx_vun(66, a->n, a->p, o->p);
        else __builtin_anx_vun(68, a->n, a->p, o->p);
        return a_obj(o);
    }
#endif
    if (a->dt == DT_F64 && dt == DT_F64) vec_unary(op, (const double *)a->p, (double *)o->p, a->n);
    else if (a->dt == DT_F32 && dt == DT_F32) {
        float *x = (float *)a->p, *r = (float *)o->p; int64_t n = a->n;
        switch (op) {                        /* the common ones as loops the compiler vectorizes */
        case U_ABS: for (int64_t i = 0; i < n; i++) r[i] = fabsf(x[i]); break;
        case U_NEG: for (int64_t i = 0; i < n; i++) r[i] = -x[i]; break;
        case U_SQRT: for (int64_t i = 0; i < n; i++) r[i] = sqrtf(x[i]); break;
        case U_RELU: for (int64_t i = 0; i < n; i++) r[i] = x[i] > 0.0f ? x[i] : 0.0f; break;
#if ANX_VEC
        case U_EXP: if (has_avx2()) { __builtin_anx_vun(1, n, x, r); break; }      /* ANX's 8-lane kernels; 4 in SSE */
                    if (has_sse41()) { __builtin_anx_vun(65, n, x, r); break; } goto slow;
        case U_TANH: if (has_avx2()) { __builtin_anx_vun(3, n, x, r); break; }
                     if (has_sse41()) { __builtin_anx_vun(67, n, x, r); break; } goto slow;
        case U_SIGMOID: if (has_avx2()) { __builtin_anx_vun(5, n, x, r); break; }
                        if (has_sse41()) { __builtin_anx_vun(69, n, x, r); break; } goto slow;
        slow:
#endif
        default: for (int64_t i = 0; i < n; i++) r[i] = (float)uop(op, x[i]);
        }
    }
    else for (int64_t i = 0; i < a->n; i++) t_set(o, i, uop(op, t_get(a, i)));
    return a_obj(o);
}

/* ------------------------------------------------------------------ matrix products (apsi_gemm.c) */
void a_gemm_d(const double *A, const double *B, double *C, int64_t M, int64_t N, int64_t K, int parallel, int add);
void a_gemm_f(const float *A, const float *B, float *C, int64_t M, int64_t N, int64_t K, int parallel, int add);
void a_gemm_ex_d(int ta, int tb, int64_t M, int64_t N, int64_t K, const double *A, int64_t lda, const double *B, int64_t ldb, double *C, int64_t ldc, int add, int parallel);
void a_gemm_ex_f(int ta, int tb, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc, int add, int parallel);
int a_threads(void);
/* op(x) @ op(y) of two host 2-d tensors of one dtype with either transposed in place (no transposed copy):
   the products of backpropagation, g @ B^T and A^T @ g. A_NONE when they do not qualify */
static AV mm_trans(int tx, AV xv, int ty, AV yv) {
    if (!is_t(xv) || !is_t(yv)) return A_NONE;
    ATensor *x = TT(xv), *y = TT(yv);
    if (x->dev || y->dev || x->nd != 2 || y->nd != 2 || x->dt != y->dt || (x->dt != DT_F64 && x->dt != DT_F32)) return A_NONE;
    int64_t M = tx ? x->sh[1] : x->sh[0], K = tx ? x->sh[0] : x->sh[1], K2 = ty ? y->sh[1] : y->sh[0], N = ty ? y->sh[0] : y->sh[1];
    if (K != K2) return A_NONE;
    int64_t sh[2] = {M, N}; ATensor *o = t_new(x->dt, 2, sh);
    if (x->dt == DT_F64) a_gemm_ex_d(tx, ty, M, N, K, (const double *)x->p, x->sh[1], (const double *)y->p, y->sh[1], (double *)o->p, N, 0, 1);
    else a_gemm_ex_f(tx, ty, M, N, K, (const float *)x->p, x->sh[1], (const float *)y->p, y->sh[1], (float *)o->p, N, 0, 1);
    return a_obj(o);
}
void a_parallel(void (*fn)(void *, int64_t), void *ctx, int64_t ntasks);
typedef struct { ATensor *a, *b, *o; int64_t M, N, K; int nb, ba, bb; const int64_t *bsh; int dt; int par; } MMJob;
static void mm_one(void *p, int64_t q) {
    MMJob *j = (MMJob *)p; ATensor *a = j->a, *b = j->b;
    int64_t ia = 0, ib = 0, rem = q, mul_a = 1, mul_b = 1;
    for (int i = j->nb - 1; i >= 0; i--) {
        int64_t d = rem % j->bsh[i]; rem /= j->bsh[i];
        int ai = i - (j->nb - j->ba), bi = i - (j->nb - j->bb);
        if (ai >= 0) { if (a->sh[ai] != 1) ia += d * mul_a; mul_a *= a->sh[ai]; }
        if (bi >= 0) { if (b->sh[bi] != 1) ib += d * mul_b; mul_b *= b->sh[bi]; }
    }
    int64_t M = j->M, N = j->N, K = j->K;
    if (j->dt == DT_F64) a_gemm_d((double *)a->p + ia * M * K, (double *)b->p + ib * K * N, (double *)j->o->p + q * M * N, M, N, K, j->par, 0);
    else a_gemm_f((float *)a->p + ia * M * K, (float *)b->p + ib * K * N, (float *)j->o->p + q * M * N, M, N, K, j->par, 0);
}
/* a sum / dot product written as one loop over float64 vectors (apsi/idioms.py match_reduce): the same additions
   in the same order as the loop; None = the loop runs */
AV a_idiom_reduce(AV sv, AV av, AV bv, AV Nv) {
    if (sv.t != T_FLOAT || !is_t(av) || Nv.t != T_INT) return A_NONE;
    ATensor *a = TT(av), *b = NULL;
    if (a->dev || a->nd != 1 || a->dt != DT_F64) return A_NONE;
    if (bv.t != T_NONE) { if (!is_t(bv)) return A_NONE; b = TT(bv); if (b->dev || b->nd != 1 || b->dt != DT_F64) return A_NONE; }
    int64_t N = Nv.i;
    if (N <= 0) return sv;
    if (N > a->sh[0] || (b && N > b->sh[0])) return A_NONE;
    const double *x = (const double *)a->p; double s = sv.f;
    if (b) { const double *y = (const double *)b->p; for (int64_t i = 0; i < N; i++) { double p = x[i] * y[i]; s += p; } }
    else for (int64_t i = 0; i < N; i++) s += x[i];
    return a_float(s);
}
/* a matrix times a vector written as two loops (apsi/idioms.py match_gemv): y[:M] (+)= a[:M, :N] @ x[:N], or with
   a[:N, :M] transposed; 0 = the loops run (nothing was written) */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
#define GEMV_EXACT(NAME, T) \
static void NAME(int mode, int trans, int64_t M, int64_t N, const T *a, int64_t lda, const T *x, T *y) { \
    if (!trans) { \
        for (int64_t i = 0; i < M; i++) { \
            const T *r = a + i * lda; T acc = mode == 1 ? (T)0 : y[i]; \
            for (int64_t j = 0; j < N; j++) { T p = r[j] * x[j]; acc = acc + p; } \
            y[i] = acc; \
        } \
    } else { \
        if (mode == 1) for (int64_t i = 0; i < M; i++) y[i] = (T)0; \
        for (int64_t j = 0; j < N; j++) { \
            const T *r = a + j * lda; T xj = x[j]; \
            for (int64_t i = 0; i < M; i++) { T p = r[i] * xj; y[i] = y[i] + p; } \
        } \
    } \
}
GEMV_EXACT(gemv_exact_d, double)
GEMV_EXACT(gemv_exact_f, float)
#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
int a_idiom_gemv(int mode, int trans, AV av, AV xv, AV yv, AV Mv, AV Nv) {
    if (!is_t(av) || !is_t(xv) || !is_t(yv) || Mv.t != T_INT || Nv.t != T_INT) return 0;
    ATensor *a = TT(av), *x = TT(xv), *y = TT(yv);
    if (a->dev || x->dev || y->dev || a->nd != 2 || x->nd != 1 || y->nd != 1 || a->dt != x->dt || x->dt != y->dt
        || (a->dt != DT_F64 && a->dt != DT_F32)) return 0;
    int64_t M = Mv.i, N = Nv.i, es = a->dt == DT_F64 ? 8 : 4;
    if (M <= 0) return 1;
    int64_t rows = trans ? a->sh[1] : a->sh[0], cols = trans ? a->sh[0] : a->sh[1];
    if (M > y->sh[0] || (N > 0 && (M > rows || N > cols || N > x->sh[0]))) return 0;
    char *yp = (char *)y->p, *ye = yp + y->n * es;
    if (((char *)a->p < ye && yp < (char *)a->p + a->n * es) || ((char *)x->p < ye && yp < (char *)x->p + x->n * es)) return 0;
    if (N <= 0) { if (mode == 1) memset(yp, 0, (size_t)(M * es)); return 1; }
    /* the loops' own order, so the result is the one the loops give, bit for bit: each y[i] adds a(i, j) * x[j] for
       j = 0, 1, ... one after another (no fused multiply-add) */
    int64_t lda = a->sh[1];
    if (a->dt == DT_F64) gemv_exact_d(mode, trans, M, N, (const double *)a->p, lda, (const double *)x->p, (double *)y->p);
    else gemv_exact_f(mode, trans, M, N, (const float *)a->p, lda, (const float *)x->p, (float *)y->p);
    return 1;
}
/* a matrix product written as three loops (apsi/idioms.py found it): c[:M, :N] (+)= a[:M, :K] @ b[:K, :N] with the
   packed product when the arrays are 2-d host float64 / float32 of one type, the bounds are inside them and c does
   not share memory with a or b; 0 = the loops run (nothing was written) */
int a_idiom_gemm(int mode, AV av, AV bv, AV cv, AV Mv, AV Nv, AV Kv) {
    if (!is_t(av) || !is_t(bv) || !is_t(cv) || Mv.t != T_INT || Nv.t != T_INT || Kv.t != T_INT) return 0;
    ATensor *a = TT(av), *b = TT(bv), *c = TT(cv);
    if (a->dev || b->dev || c->dev || a->nd != 2 || b->nd != 2 || c->nd != 2 || a->dt != b->dt || b->dt != c->dt
        || (a->dt != DT_F64 && a->dt != DT_F32)) return 0;
    int64_t M = Mv.i, N = Nv.i, K = Kv.i, es = a->dt == DT_F64 ? 8 : 4;
    if (M <= 0) return 1;
    if (K > 0 && (M > a->sh[0] || K > a->sh[1])) return 0;
    if (N <= 0) return 1;
    if (M > c->sh[0] || N > c->sh[1] || (K > 0 && (K > b->sh[0] || N > b->sh[1]))) return 0;
    char *cp = (char *)c->p, *ce = cp + c->n * es;
    if (((char *)a->p < ce && cp < (char *)a->p + a->n * es) || ((char *)b->p < ce && cp < (char *)b->p + b->n * es)) return 0;
    if (K <= 0) { if (mode == 1) for (int64_t i = 0; i < M; i++) memset(cp + i * c->sh[1] * es, 0, (size_t)(N * es)); return 1; }
    if (a->dt == DT_F64) a_gemm_ex_d(0, 0, M, N, K, (const double *)a->p, a->sh[1], (const double *)b->p, b->sh[1], (double *)c->p, c->sh[1], mode != 1, 1);
    else a_gemm_ex_f(0, 0, M, N, K, (const float *)a->p, a->sh[1], (const float *)b->p, b->sh[1], (float *)c->p, c->sh[1], mode != 1, 1);
    return 1;
}
/* two matrices of one float type on the host: straight to the product (a small function, so that a small product
   pays for no more than this) */
static int matmul2(AV av, AV bv, AV *r) {
    ATensor *a = TT(av), *b = TT(bv);
    if (a->dev || b->dev || a->nd != 2 || b->nd != 2 || a->dt != b->dt || (a->dt != DT_F64 && a->dt != DT_F32) ||
        a->sh[1] != b->sh[0]) return 0;
    int64_t M = a->sh[0], K = a->sh[1], N = b->sh[1], osh[2] = {M, N};
    ATensor *o = t_new(a->dt, 2, osh);
    if (a->dt == DT_F64) a_gemm_d((const double *)a->p, (const double *)b->p, (double *)o->p, M, N, K, 1, 0);
    else a_gemm_f((const float *)a->p, (const float *)b->p, (float *)o->p, M, N, K, 1, 0);
    *r = a_obj(o);
    return 1;
}
static AV matmul(AV av, AV bv) {
    if (on_dev(av) || on_dev(bv)) return d_matmul(av, bv);
    ATensor *a = TT(av), *b = TT(bv);
    { AV r; if (matmul2(av, bv, &r)) return r; }
    if (a->nd == 0 || b->nd == 0) a_error("ValueError", "matmul needs tensors with at least 1 dimension; use * for scalars");
    int dt = (a->dt == DT_F32 && b->dt == DT_F32) ? DT_F32 : DT_F64;
    int a1 = a->nd == 1, b1 = b->nd == 1;
    int64_t M = a1 ? 1 : a->sh[a->nd - 2], K = a->sh[a->nd - 1];
    int64_t Kb = b1 ? b->sh[0] : b->sh[b->nd - 2], N = b1 ? 1 : b->sh[b->nd - 1];
    if (K != Kb) a_error("ValueError", "matmul: inner sizes differ (%lld and %lld)", (long long)K, (long long)Kb);
    int ba = a->nd > 2 ? a->nd - 2 : 0, bb = b->nd > 2 ? b->nd - 2 : 0;
    int nb = ba > bb ? ba : bb; int64_t bsh[MAXD];
    for (int i = 0; i < nb; i++) {
        int64_t x = i < nb - ba ? 1 : a->sh[i - (nb - ba)], y = i < nb - bb ? 1 : b->sh[i - (nb - bb)];
        if (x != y && x != 1 && y != 1) a_error("ValueError", "matmul: batch shapes do not broadcast");
        bsh[i] = x == 1 ? y : x;
    }
    int64_t osh[MAXD]; int ond = 0;
    for (int i = 0; i < nb; i++) osh[ond++] = bsh[i];
    if (!a1) osh[ond++] = M;
    if (!b1) osh[ond++] = N;
    ATensor *o = t_new(dt, ond, osh);
    AV ac = a->dt == dt ? av : tcopy(a, dt); int sp = a_ntmp; A_PUSH(ac);
    AV bc = b->dt == dt ? bv : tcopy(b, dt); A_PUSH(bc);
    A_PUSH(a_obj(o));
    int64_t nbatch = prod(bsh, nb);
    /* a stack of products with no broadcasting of b and a 2-d b: one tall product */
    if (b->nd == 2 && !a1 && nb > 0) {
        MMJob j1 = {TT(ac), TT(bc), o, M * nbatch, N, K, 0, 0, 0, bsh, dt, 1};
        mm_one(&j1, 0);
    } else {
        MMJob jb = {TT(ac), TT(bc), o, M, N, K, nb, ba, bb, bsh, dt, 0};
        int small = (double)M * N * K < 2e6;
        if (nbatch > 1 && small) a_parallel(mm_one, &jb, nbatch);            /* many small products: one per core */
        else { jb.par = 1; for (int64_t q = 0; q < nbatch; q++) mm_one(&jb, q); }
    }
    a_ntmp = sp;
    if (ond == 0) return t_scalar(o, 0);
    return a_obj(o);
}

/* ------------------------------------------------------------------ reductions */
enum { R_SUM, R_MEAN, R_MAX, R_MIN, R_PROD, R_ARGMAX, R_ARGMIN, R_ANY, R_ALL, R_VAR, R_STD, R_LOGSUMEXP };

/* sum / mean / max / min of float64 or float32 in typed loops (pairwise blocks for the sums, like NumPy) */
#define RED_T(T)                                                                                               \
    static double sum_##T(const T *x, int64_t n, int64_t st) {                                                 \
        if (n <= 128) { double s0 = 0, s1 = 0, s2 = 0, s3 = 0; int64_t i = 0;                                  \
            if (st == 1) for (; i + 4 <= n; i += 4) { s0 += x[i]; s1 += x[i + 1]; s2 += x[i + 2]; s3 += x[i + 3]; } \
            for (; i < n; i++) s0 += x[i * st]; return (s0 + s1) + (s2 + s3); }                                \
        int64_t h = n / 2; h -= h % 8; return sum_##T(x, h, st) + sum_##T(x + h * st, n - h, st);              \
    }
RED_T(double) RED_T(float)
static int fast_reduce(int op, ATensor *a, int64_t outer, int64_t len, int64_t inner, ATensor *o) {
    if (!(a->dt == DT_F64 || a->dt == DT_F32) || !(op == R_SUM || op == R_MEAN || op == R_MAX || op == R_MIN)) return 0;
    for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < inner; q++) {
        int64_t base = p * len * inner + q; double acc;
        if (op == R_SUM || op == R_MEAN) {
            acc = a->dt == DT_F64 ? sum_double((const double *)a->p + base, len, inner) : sum_float((const float *)a->p + base, len, inner);
            if (op == R_MEAN) acc /= (double)len;
        } else {
            acc = t_get(a, base);
            if (a->dt == DT_F64) { const double *x = (const double *)a->p + base; for (int64_t k = 1; k < len; k++) { double v = x[k * inner]; if (op == R_MAX ? (v > acc || v != v) : (v < acc || v != v)) acc = v; } }
            else { const float *x = (const float *)a->p + base; for (int64_t k = 1; k < len; k++) { double v = x[k * inner]; if (op == R_MAX ? (v > acc || v != v) : (v < acc || v != v)) acc = v; } }
        }
        t_set(o, p * inner + q, acc);
    }
    return 1;
}

static int norm_axis(int ax, int nd) { if (ax < 0) ax += nd; if (ax < 0 || ax >= nd) a_error("ValueError", "axis %d is out of range for %d dimensions", ax, nd); return ax; }
static AV reduce(int op, AV v, AV axis, int keep, int ddof) {
    if (on_dev(v)) return d_reduce(op, v, axis, keep, ddof);
    ATensor *a = TT(v);
    if (axis.t == T_NONE && (a->dt == DT_F64 || a->dt == DT_F32) && (op == R_SUM || op == R_MEAN || op == R_MAX || op == R_MIN) && a->n > 0) {
        ATensor tmp1; tmp1.dt = DT_F64; double res; tmp1.p = &res; tmp1.dev = 0;
        fast_reduce(op, a, 1, a->n, 1, &tmp1);
        if (keep) { int64_t sh[MAXD]; for (int i = 0; i < a->nd; i++) sh[i] = 1; ATensor *o = t_new(a->dt, a->nd, sh); t_set(o, 0, res); return a_obj(o); }
        return a_float(res);
    }
    if (axis.t == T_NONE) {
        double acc; int64_t best = 0;
        if (a->n == 0 && (op == R_MAX || op == R_MIN || op == R_ARGMAX || op == R_ARGMIN)) a_error("ValueError", "max/min of an empty tensor");
        switch (op) {
        case R_SUM: case R_MEAN: { double s = 0, c = 0; for (int64_t i = 0; i < a->n; i++) { double y = t_get(a, i) - c, t = s + y; c = (t - s) - y; s = t; } acc = op == R_MEAN ? s / (double)a->n : s;
            if (op == R_SUM && a->dt == DT_I64) return a_int((int64_t)s); if (op == R_SUM && a->dt == DT_BOOL) return a_int((int64_t)s); break; }
        case R_MAX: acc = t_get(a, 0); for (int64_t i = 1; i < a->n; i++) { double x = t_get(a, i); if (x > acc || isnan(x)) acc = x; } if (a->dt == DT_I64) return a_int((int64_t)acc); break;
        case R_MIN: acc = t_get(a, 0); for (int64_t i = 1; i < a->n; i++) { double x = t_get(a, i); if (x < acc || isnan(x)) acc = x; } if (a->dt == DT_I64) return a_int((int64_t)acc); break;
        case R_PROD: acc = 1; for (int64_t i = 0; i < a->n; i++) acc *= t_get(a, i); if (a->dt == DT_I64) return a_int((int64_t)acc); break;
        case R_ARGMAX: for (int64_t i = 1; i < a->n; i++) if (t_get(a, i) > t_get(a, best)) best = i; return a_int(best);
        case R_ARGMIN: for (int64_t i = 1; i < a->n; i++) if (t_get(a, i) < t_get(a, best)) best = i; return a_int(best);
        case R_ANY: for (int64_t i = 0; i < a->n; i++) if (t_get(a, i) != 0) return a_bool(1); return a_bool(0);
        case R_ALL: for (int64_t i = 0; i < a->n; i++) if (t_get(a, i) == 0) return a_bool(0); return a_bool(1);
        case R_VAR: case R_STD: { double m = 0; for (int64_t i = 0; i < a->n; i++) m += t_get(a, i); m /= (double)a->n; double s = 0; for (int64_t i = 0; i < a->n; i++) { double d = t_get(a, i) - m; s += d * d; } acc = s / (double)(a->n - ddof); if (op == R_STD) acc = sqrt(acc); break; }
        case R_LOGSUMEXP: { double m = -INFINITY; for (int64_t i = 0; i < a->n; i++) if (t_get(a, i) > m) m = t_get(a, i); if (!isfinite(m)) m = 0; double s = 0; for (int64_t i = 0; i < a->n; i++) s += exp(t_get(a, i) - m); acc = log(s) + m; break; }
        default: acc = NAN;
        }
        if (keep) { int64_t sh[MAXD]; for (int i = 0; i < a->nd; i++) sh[i] = 1; ATensor *o = t_new(a->dt == DT_F32 ? DT_F32 : DT_F64, a->nd, sh); t_set(o, 0, acc); return a_obj(o); }
        return a_float(acc);
    }
    int ax = norm_axis((int)axis.i, a->nd);
    int64_t outer = prod(a->sh, ax), len = a->sh[ax], inner = prod(a->sh + ax + 1, a->nd - ax - 1);
    int64_t osh[MAXD]; int ond = 0;
    for (int i = 0; i < a->nd; i++) { if (i == ax) { if (keep) osh[ond++] = 1; } else osh[ond++] = a->sh[i]; }
    int dt = (op == R_ARGMAX || op == R_ARGMIN) ? DT_I64 : (op == R_ANY || op == R_ALL) ? DT_BOOL :
             ((op == R_SUM || op == R_MAX || op == R_MIN || op == R_PROD) && (a->dt == DT_I64 || a->dt == DT_BOOL)) ? DT_I64 :
             a->dt == DT_F32 ? DT_F32 : DT_F64;
    ATensor *o = t_new(dt, ond, osh);
    if (fast_reduce(op, a, outer, len, inner, o)) { if (ond == 0) return t_scalar(o, 0); return a_obj(o); }
    for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < inner; q++) {
        int64_t base = p * len * inner + q;
        double acc = 0; int64_t best = 0;
        switch (op) {
        case R_SUM: case R_MEAN: for (int64_t k = 0; k < len; k++) acc += t_get(a, base + k * inner); if (op == R_MEAN) acc /= (double)len; break;
        case R_MAX: acc = t_get(a, base); for (int64_t k = 1; k < len; k++) { double x = t_get(a, base + k * inner); if (x > acc) acc = x; } break;
        case R_MIN: acc = t_get(a, base); for (int64_t k = 1; k < len; k++) { double x = t_get(a, base + k * inner); if (x < acc) acc = x; } break;
        case R_PROD: acc = 1; for (int64_t k = 0; k < len; k++) acc *= t_get(a, base + k * inner); break;
        case R_ARGMAX: for (int64_t k = 1; k < len; k++) if (t_get(a, base + k * inner) > t_get(a, base + best * inner)) best = k; acc = (double)best; break;
        case R_ARGMIN: for (int64_t k = 1; k < len; k++) if (t_get(a, base + k * inner) < t_get(a, base + best * inner)) best = k; acc = (double)best; break;
        case R_ANY: for (int64_t k = 0; k < len; k++) if (t_get(a, base + k * inner) != 0) { acc = 1; break; } break;
        case R_ALL: acc = 1; for (int64_t k = 0; k < len; k++) if (t_get(a, base + k * inner) == 0) { acc = 0; break; } break;
        case R_VAR: case R_STD: { double m = 0; for (int64_t k = 0; k < len; k++) m += t_get(a, base + k * inner); m /= (double)len;
            for (int64_t k = 0; k < len; k++) { double d = t_get(a, base + k * inner) - m; acc += d * d; } acc /= (double)(len - ddof); if (op == R_STD) acc = sqrt(acc); break; }
        case R_LOGSUMEXP: { double m = -INFINITY; for (int64_t k = 0; k < len; k++) { double x = t_get(a, base + k * inner); if (x > m) m = x; } if (!isfinite(m)) m = 0;
            for (int64_t k = 0; k < len; k++) acc += exp(t_get(a, base + k * inner) - m); acc = log(acc) + m; break; }
        }
        t_set(o, p * inner + q, acc);
    }
    if (ond == 0) return t_scalar(o, 0);
    return a_obj(o);
}

/* ------------------------------------------------------------------ shapes */
static AV reshape(AV v, int nd, int64_t *sh) {
    ATensor *a = TT(v); int64_t known = 1; int neg = -1;
    for (int i = 0; i < nd; i++) { if (sh[i] == -1) { if (neg >= 0) a_error("ValueError", "only one -1 in a shape"); neg = i; } else known *= sh[i]; }
    if (neg >= 0) { if (known == 0 || a->n % known) a_error("ValueError", "cannot reshape %lld elements", (long long)a->n); sh[neg] = a->n / known; known *= sh[neg]; }
    if (known != a->n) a_error("ValueError", "cannot reshape %lld elements into a shape of %lld", (long long)a->n, (long long)known);
    /* a view on the same buffer, as NumPy's reshape */
    ATensor *o = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    o->dt = a->dt; o->nd = (uint8_t)nd; o->dev = a->dev; o->n = a->n; o->p = a->p;
    o->base = a->base ? a->base : (AObj *)a;
    for (int i = 0; i < nd; i++) o->sh[i] = sh[i];
    return a_obj(o);
}
static AV permute(AV v, const int *perm) {
    if (on_dev(v)) return d_permute(v, perm);
    ATensor *a = TT(v); int nd = a->nd; int64_t osh[MAXD], ist[MAXD], ost[MAXD], idx[MAXD] = {0};
    int64_t s = 1; for (int i = nd - 1; i >= 0; i--) { ist[i] = s; s *= a->sh[i]; }
    for (int i = 0; i < nd; i++) { osh[i] = a->sh[perm[i]]; ost[i] = ist[perm[i]]; }
    ATensor *o = t_new(a->dt, nd, osh);
    int es = dt_size[a->dt]; int64_t src = 0;
    if (perm[nd - 1] == nd - 1) {                 /* the last axis stays: copy whole rows */
        int64_t L = osh[nd - 1], rows = o->n / (L ? L : 1);
        for (int64_t r = 0; r < rows; r++) {
            memcpy((char *)o->p + r * L * es, (char *)a->p + src * es, (size_t)(L * es));
            for (int d = nd - 2; d >= 0; d--) { idx[d]++; src += ost[d]; if (idx[d] < osh[d]) break; src -= ost[d] * osh[d]; idx[d] = 0; }
        }
        return a_obj(o);
    }
    if (es == 8 || es == 4) {
        int64_t L = osh[nd - 1], ls = ost[nd - 1], rows = o->n / (L ? L : 1);
        for (int64_t r = 0; r < rows; r++) {
            if (es == 8) { double *dst = (double *)o->p + r * L; const double *s = (const double *)a->p + src; for (int64_t i = 0; i < L; i++) dst[i] = s[i * ls]; }
            else { float *dst = (float *)o->p + r * L; const float *s = (const float *)a->p + src; for (int64_t i = 0; i < L; i++) dst[i] = s[i * ls]; }
            for (int d = nd - 2; d >= 0; d--) { idx[d]++; src += ost[d]; if (idx[d] < osh[d]) break; src -= ost[d] * osh[d]; idx[d] = 0; }
        }
        return a_obj(o);
    }
    for (int64_t i = 0; i < o->n; i++) {
        memcpy((char *)o->p + i * es, (char *)a->p + src * es, (size_t)es);
        for (int d = nd - 1; d >= 0; d--) { idx[d]++; src += ost[d]; if (idx[d] < osh[d]) break; src -= ost[d] * osh[d]; idx[d] = 0; }
    }
    return a_obj(o);
}
static __attribute__((unused)) AV transpose2(AV v) {
    ATensor *a = TT(v);
    if (a->nd < 2) return v;
    int perm[MAXD]; for (int i = 0; i < a->nd; i++) perm[i] = i;
    perm[a->nd - 1] = a->nd - 2; perm[a->nd - 2] = a->nd - 1;
    if (a->nd > 2) return permute(v, perm);
    int full[MAXD] = {1, 0}; return permute(v, full);
}
static AV t_concat_host(AV items, int ax, int stack);
static AV t_concat(AV items, int ax, int stack) {
    AList *l = (AList *)items.o; int any = 0;
    for (int64_t i = 0; i < l->len; i++) if (on_dev(l->v[i])) any = 1;
    if (!any) return t_concat_host(items, ax, stack);
    int sp = a_ntmp; AV hs = a_list(l->len, l->v); A_PUSH(hs);
    for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = to_host(l->v[i]); A_WB(hs.o, a_wv_); ((AList *)hs.o)->v[i] = a_wv_; }
    AV r = t_concat_host(hs, ax, stack); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r;
}
static AV t_concat_host(AV items, int ax, int stack) {
    AList *l = (AList *)items.o;
    if (!l->len) a_error("ValueError", "nothing to concatenate");
    int sp = a_ntmp;
    AList *ts = (AList *)a_list(l->len, l->v).o; A_PUSH(a_obj(ts));
    int dt = DT_BOOL;
    for (int64_t i = 0; i < l->len; i++) {
        { AV a_wv_ = as_tensor(l->v[i]); A_WB(ts, a_wv_); ts->v[i] = a_wv_; }
        int d = TT(ts->v[i])->dt;
        if (d == DT_F64 || (d == DT_F32 && dt != DT_F64)) dt = d; else if (d == DT_I64 && dt == DT_BOOL) dt = d;
    }
    ATensor *f = TT(ts->v[0]);
    int nd = f->nd + (stack ? 1 : 0);
    ax = norm_axis(ax, nd);
    int64_t osh[MAXD];
    for (int i = 0, j = 0; i < nd; i++) { if (stack && i == ax) osh[i] = (int64_t)l->len; else osh[i] = f->sh[j++]; }
    if (!stack) {
        osh[ax] = 0;
        for (int64_t i = 0; i < l->len; i++) {
            ATensor *t = TT(ts->v[i]);
            if (t->nd != f->nd) a_error("ValueError", "concat needs tensors with the same number of dimensions");
            for (int d = 0; d < nd; d++) if (d != ax && t->sh[d] != f->sh[d]) a_error("ValueError", "concat: shapes differ off the joining axis");
            osh[ax] += t->sh[ax];
        }
    } else for (int64_t i = 0; i < l->len; i++) {
        ATensor *t = TT(ts->v[i]);
        if (t->nd != f->nd) a_error("ValueError", "stack needs tensors of the same shape");
        for (int d = 0; d < f->nd; d++) if (t->sh[d] != f->sh[d]) a_error("ValueError", "stack needs tensors of the same shape");
    }
    ATensor *o = t_new(dt, nd, osh);
    int64_t outer = prod(osh, ax), off = 0;
    int64_t inner_o = prod(osh + ax + 1, nd - ax - 1);
    for (int64_t i = 0; i < l->len; i++) {
        ATensor *t = TT(ts->v[i]);
        int64_t len = stack ? 1 : t->sh[ax];
        for (int64_t p = 0; p < outer; p++) for (int64_t k = 0; k < len * inner_o; k++)
            t_set(o, p * osh[ax] * inner_o + off * inner_o + k, t_get(t, p * len * inner_o + k));
        off += len;
    }
    a_ntmp = sp;
    return a_obj(o);
}

/* ------------------------------------------------------------------ indexing */
static int64_t idx_norm(int64_t i, int64_t n) {
    int64_t k = i < 0 ? i + n : i;
    if (k < 0 || k >= n) a_error("IndexError", "index %lld is out of range for an axis of size %lld", (long long)i, (long long)n);
    return k;
}
typedef struct { int kind; int64_t start, step, len; AV list; } Sel;   /* 0 an index, 1 a range, 2 a list of positions */
static void slice_sel(AV s, int64_t n, Sel *o) {
    ASlice *sl = (ASlice *)s.o;
    int64_t step = sl->step.t == T_NONE ? 1 : sl->step.i, a, b;
    if (step == 0) a_error("ValueError", "slice step cannot be zero");
    if (step > 0) {
        a = sl->lo.t == T_NONE ? 0 : sl->lo.i; b = sl->hi.t == T_NONE ? n : sl->hi.i;
        if (a < 0) a += n; if (a < 0) a = 0; if (a > n) a = n; if (b < 0) b += n; if (b < 0) b = 0; if (b > n) b = n;
        o->len = b > a ? (b - a + step - 1) / step : 0;
    } else {
        a = sl->lo.t == T_NONE ? n - 1 : sl->lo.i; b = sl->hi.t == T_NONE ? -1 - n : sl->hi.i;
        if (a < 0) a += n; if (a < -1) a = -1; if (a >= n) a = n - 1; if (b < 0) b += n; if (b < -1) b = -1; if (b >= n) b = n - 1;
        o->len = a > b ? (a - b - step - 1) / (-step) : 0;
    }
    o->kind = 1; o->start = a; o->step = step;
}
static int build_sels(ATensor *a, AV index, Sel *sels, int *newaxes) {
    AV items[MAXD + 1]; int ni = 0;
    if (a_is(index, O_TUPLE)) { AList *l = (AList *)index.o; if (l->len > MAXD) a_error("IndexError", "too many indices"); for (int64_t i = 0; i < l->len; i++) items[ni++] = l->v[i]; }
    else items[ni++] = index;
    for (int i = 0; i < ni; i++) if (items[i].t == T_OBJ && items[i].o == a_ellipsis().o) {   /* `...`: as many whole axes as needed */
        int fill = a->nd - (ni - 1); if (fill < 0) a_error("IndexError", "too many indices for a tensor of %d dimensions", a->nd);
        AV rest[MAXD + 1]; int nr = 0;
        for (int j = i + 1; j < ni; j++) rest[nr++] = items[j];
        AV whole = a_obj(&((ASlice *)a_ellipsis().o)->h);
        for (int k = 0; k < fill; k++) items[i + k] = whole;
        for (int j = 0; j < nr; j++) items[i + fill + j] = rest[j];
        ni = i + fill + nr; break;
    }
    if (ni > a->nd) a_error("IndexError", "too many indices for a tensor of %d dimensions", a->nd);
    for (int d = 0; d < a->nd; d++) {
        if (d >= ni) { sels[d] = (Sel){1, 0, 1, a->sh[d], A_NONE}; continue; }
        AV it = items[d];
        if (it.t == T_INT || it.t == T_BOOL) sels[d] = (Sel){0, idx_norm(it.i, a->sh[d]), 0, 1, A_NONE};
        else if (a_is(it, O_SLICE)) slice_sel(it, a->sh[d], &sels[d]);
        else if (a_is(it, O_LIST) || is_t(it)) {
            AV t = is_t(it) ? it : t_from(it, -1);
            if (TT(t)->dt == DT_BOOL) {             /* a mask: the positions where it is true */
                if (TT(t)->nd != 1 && !(ni == 1 && TT(t)->nd == a->nd)) a_error("IndexError", "a boolean mask must match the tensor");
                if (TT(t)->nd > 1) return -1;
                AList *pos = (AList *)a_list(0, NULL).o;
                for (int64_t i = 0; i < TT(t)->n; i++) if (t_get(TT(t), i) != 0) a_list_append(pos, a_int(i));
                t = t_from(a_obj(pos), DT_I64);
            }
            sels[d] = (Sel){2, 0, 0, TT(t)->n, t};
            for (int64_t i = 0; i < TT(t)->n; i++) idx_norm((int64_t)t_get(TT(t), i), a->sh[d]);
        } else a_error("TypeError", "a tensor index is a number, a slice, or a list of positions");
    }
    *newaxes = 0;
    return 0;
}
static int64_t sel_pos(Sel *s, int64_t k, int64_t n) {
    if (s->kind == 0) return s->start;
    if (s->kind == 1) return s->start + k * s->step;
    int64_t i = (int64_t)t_get(TT(s->list), k); return i < 0 ? i + n : i;
}

/* NumPy's rule for two or more lists of positions: they go together (zipped), not as an outer product */
static int n_adv(Sel *sels, int nd) { int k = 0; for (int d = 0; d < nd; d++) if (sels[d].kind == 2) k++; return k; }
static void zip_walk(ATensor *a, Sel *sels, ATensor *o, ATensor *src, int mode) {
    /* mode 0: o[...] = a[sel]; 1: a[sel] = src (broadcast); 2: a[sel] += src */
    int nd = a->nd; int64_t k = -1;
    for (int d = 0; d < nd; d++) if (sels[d].kind == 2) { if (k < 0 || k == 1) k = sels[d].len; else if (sels[d].len != k && sels[d].len != 1) a_error("IndexError", "lists of positions of different lengths"); }
    int64_t st[MAXD], s = 1; for (int d = nd - 1; d >= 0; d--) { st[d] = s; s *= a->sh[d]; }
    int64_t rest_sh[MAXD]; int nr = 0; int rest_ax[MAXD];
    for (int d = 0; d < nd; d++) if (sels[d].kind == 1) { rest_ax[nr] = d; rest_sh[nr++] = sels[d].len; }
    int64_t inner = prod(rest_sh, nr), out_i = 0;
    int64_t osh[MAXD]; osh[0] = k; memcpy(osh + 1, rest_sh, sizeof(int64_t) * (size_t)nr);
    int64_t sst[MAXD];
    if (src) { ATensor shp; shp.nd = (uint8_t)(nr + 1); memcpy(shp.sh, osh, sizeof osh); int64_t tmp[MAXD]; bshape(&shp, src, tmp); bstrides(src, nr + 1, osh, sst); }
    for (int64_t p = 0; p < k; p++) {
        int64_t base = 0;
        for (int d = 0; d < nd; d++) {
            if (sels[d].kind == 2) base += sel_pos(&sels[d], sels[d].len == 1 ? 0 : p, a->sh[d]) * st[d];
            else if (sels[d].kind == 0) base += sels[d].start * st[d];
        }
        int64_t cnt[MAXD] = {0};
        for (int64_t q = 0; q < inner; q++) {
            int64_t off = base;
            for (int r = 0; r < nr; r++) off += sel_pos(&sels[rest_ax[r]], cnt[r], a->sh[rest_ax[r]]) * st[rest_ax[r]];
            if (mode == 0) t_set(o, out_i, t_get(a, off));
            else {
                int64_t si = p * (sst[0]);
                for (int r = 0; r < nr; r++) si += cnt[r] * sst[r + 1];
                double x = t_get(src, si);
                t_set(a, off, mode == 2 ? t_get(a, off) + x : x);
            }
            out_i++;
            for (int r = nr - 1; r >= 0; r--) { if (++cnt[r] < rest_sh[r]) break; cnt[r] = 0; }
        }
    }
}

static AV t_getitem_host(AV v, AV index);
static AV host_index(AV index) {
    if (on_dev(index)) return to_host(index);
    if (a_is(index, O_TUPLE)) {
        AList *l = (AList *)index.o; int any = 0;
        for (int64_t i = 0; i < l->len; i++) if (on_dev(l->v[i])) any = 1;
        if (!any) return index;
        AV out = a_tuple(l->len, l->v); int sp = a_ntmp; A_PUSH(out);
        for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = to_host(l->v[i]); A_WB(out.o, a_wv_); ((AList *)out.o)->v[i] = a_wv_; }
        a_ntmp = sp; return out;
    }
    return index;
}
static AV nd_index(AV index) {          /* a block of positions with 2 or more axes (NumPy: the result takes its shape) */
    if (a_is(index, O_LIST)) { int sp = a_ntmp; AV t = t_from(index, -1); a_ntmp = sp; if (TT(t)->nd >= 2 && TT(t)->dt != DT_BOOL) return t; return A_NONE; }
    if (is_t(index) && TT(index)->nd >= 2 && TT(index)->dt != DT_BOOL) return index;
    return A_NONE;
}
static AV t_getitem(AV v, AV index) {
    AV ndi = nd_index(index);
    if (ndi.t != T_NONE) {
        int sp = a_ntmp; A_PUSH(ndi);
        int64_t flat[1] = {TT(ndi)->n}; AV f = reshape(ndi, 1, flat); A_PUSH(f);
        AV r = t_getitem(v, f); A_PUSH(r);
        ATensor *R = TT(r), *I = TT(ndi); int64_t sh[MAXD]; int nd = 0;
        for (int i = 0; i < I->nd; i++) sh[nd++] = I->sh[i];
        for (int i = 1; i < R->nd; i++) sh[nd++] = R->sh[i];
        AV out = reshape(r, nd, sh); a_ntmp = sp; return out;
    }
    int sp = a_ntmp;
    AV hi = host_index(index); A_PUSH(hi);
    if (!on_dev(v)) { AV r = t_getitem_host(v, hi); a_ntmp = sp; return r; }
    AV h = to_host(v); A_PUSH(h);
    AV r = t_getitem_host(h, hi);
    if (is_t(r)) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
/* x[lo:hi] (and x[lo:hi, :, ...]) on the first axis with step 1: a view on the same buffer, as NumPy gives, so
   writing into it writes into x (memory.chunks, row blocks); anything else is a copy */
static int full_slice(AV s) { return a_is(s, O_SLICE) && ((ASlice *)s.o)->lo.t == T_NONE && ((ASlice *)s.o)->hi.t == T_NONE && ((ASlice *)s.o)->step.t == T_NONE; }
static AV row_view(ATensor *a, AV index) {
    AV s0 = index;
    if (a_is(index, O_TUPLE)) {
        AList *l = (AList *)index.o; if (l->len < 1 || l->len > a->nd) return A_NONE;
        for (int64_t k = 1; k < l->len; k++) if (!full_slice(l->v[k])) return A_NONE;
        s0 = l->v[0];
    }
    if (!a_is(s0, O_SLICE) || a->nd < 1) return A_NONE;
    ASlice *sl = (ASlice *)s0.o;
    if (!(sl->step.t == T_NONE || (sl->step.t == T_INT && sl->step.i == 1))) return A_NONE;
    if ((sl->lo.t != T_NONE && sl->lo.t != T_INT) || (sl->hi.t != T_NONE && sl->hi.t != T_INT)) return A_NONE;
    int64_t n0 = a->sh[0], lo = sl->lo.t == T_INT ? sl->lo.i : 0, hi = sl->hi.t == T_INT ? sl->hi.i : n0;
    if (lo < 0) lo += n0; if (hi < 0) hi += n0;
    if (lo < 0) lo = 0; if (hi > n0) hi = n0; if (lo > n0) lo = n0; if (hi < lo) hi = lo;
    int64_t row = n0 ? a->n / n0 : 0;
    ATensor *o = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    o->dt = a->dt; o->nd = a->nd; o->dev = a->dev;
    for (int k = 0; k < a->nd; k++) o->sh[k] = a->sh[k];
    o->sh[0] = hi - lo; o->n = (hi - lo) * row;
    o->p = (char *)a->p + (size_t)(lo * row) * (size_t)dt_size[a->dt];
    o->base = a->base ? a->base : (AObj *)a;
    return a_obj(o);
}
static AV t_getitem_host(AV v, AV index) {
    ATensor *a = TT(v);
    { AV rv = row_view(a, index); if (rv.t != T_NONE) return rv; }
    if ((index.t == T_INT || index.t == T_BOOL) && a->nd == 1) return t_scalar(a, idx_norm(index.i, a->sh[0]));
    if (is_t(index) && TT(index)->dt == DT_BOOL && TT(index)->nd == a->nd && a->nd > 1) {
        ATensor *m = TT(index); int64_t cnt = 0;
        for (int64_t i = 0; i < m->n; i++) if (t_get(m, i) != 0) cnt++;
        ATensor *o = t_new(a->dt, 1, &cnt); int64_t k = 0;
        for (int64_t i = 0; i < a->n; i++) if (t_get(m, i) != 0) t_set(o, k++, t_get(a, i));
        return a_obj(o);
    }
    Sel sels[MAXD]; int na;
    int sp = a_ntmp;
    build_sels(a, index, sels, &na);
    for (int d = 0; d < a->nd; d++) if (sels[d].kind == 2) A_PUSH(sels[d].list);
    if (n_adv(sels, a->nd) >= 2) {
        int64_t k = 1, osh[MAXD]; int ond = 1;
        for (int d = 0; d < a->nd; d++) if (sels[d].kind == 2 && sels[d].len != 1) k = sels[d].len;
        osh[0] = k; for (int d = 0; d < a->nd; d++) if (sels[d].kind == 1) osh[ond++] = sels[d].len;
        ATensor *o = t_new(a->dt, ond, osh);
        zip_walk(a, sels, o, NULL, 0);
        a_ntmp = sp; return a_obj(o);
    }
    int64_t osh[MAXD]; int ond = 0;
    for (int d = 0; d < a->nd; d++) if (sels[d].kind != 0) osh[ond++] = sels[d].len;
    ATensor *o = t_new(a->dt, ond, osh);
    int64_t st[MAXD], s = 1; for (int d = a->nd - 1; d >= 0; d--) { st[d] = s; s *= a->sh[d]; }
    int64_t cnt[MAXD] = {0};
    int es = dt_size[a->dt];
    int last = a->nd - 1;
    if (a->nd > 0 && sels[last].kind == 1 && sels[last].step == 1 && o->n > 0) {     /* whole runs of the last axis */
        int64_t run = sels[last].len, nruns = o->n / (run ? run : 1);
        for (int64_t r = 0; r < nruns; r++) {
            int64_t src = sels[last].start;
            for (int d = 0; d < last; d++) src += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
            memcpy((char *)o->p + r * run * es, (char *)a->p + src * es, (size_t)(run * es));
            for (int d = last - 1; d >= 0; d--) { if (sels[d].kind == 0) continue; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; }
        }
        a_ntmp = sp;
        if (ond == 0) return t_scalar(o, 0);
        return a_obj(o);
    }
    if (a->nd >= 2 && sels[last].kind == 0 && sels[last - 1].kind == 1 && o->n > 0 && (es == 4 || es == 8)) {
        /* x[..., k]: one strided run per row of the axis before it (a channel of an image) */
        int64_t run = sels[last - 1].len, nruns = o->n / (run ? run : 1);
        int64_t k = sel_pos(&sels[last], 0, a->sh[last]), step = sels[last - 1].step * st[last - 1];
        for (int64_t r = 0; r < nruns; r++) {
            int64_t src = k * st[last] + sels[last - 1].start * st[last - 1];
            for (int d = 0; d < last - 1; d++) src += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
            if (es == 4) { const uint32_t *x = (const uint32_t *)a->p + src; uint32_t *y = (uint32_t *)o->p + r * run; for (int64_t i = 0; i < run; i++) y[i] = x[i * step]; }
            else { const uint64_t *x = (const uint64_t *)a->p + src; uint64_t *y = (uint64_t *)o->p + r * run; for (int64_t i = 0; i < run; i++) y[i] = x[i * step]; }
            for (int d = last - 2; d >= 0; d--) { if (sels[d].kind == 0) continue; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; }
        }
        a_ntmp = sp;
        return a_obj(o);
    }
    for (int64_t i = 0; i < o->n; i++) {
        int64_t src = 0;
        for (int d = 0; d < a->nd; d++) src += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
        memcpy((char *)o->p + i * es, (char *)a->p + src * es, (size_t)es);
        for (int d = a->nd - 1; d >= 0; d--) { if (sels[d].kind == 0) continue; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; }
    }
    a_ntmp = sp;
    if (ond == 0) return t_scalar(o, 0);
    return a_obj(o);
}
static void t_setitem_host(AV v, AV index, AV val, int add);
static void t_setitem(AV v, AV index, AV val, int add) {
    if (is_t(v) && TT(v)->pad == 4) a_error("ValueError", "this tensor is a file opened read-only (open_tensor(..., mode=\"r\"))");
    AV ndi = nd_index(index);
    if (ndi.t != T_NONE) {
        int sp = a_ntmp; A_PUSH(ndi);
        int64_t flat[1] = {TT(ndi)->n}; AV f = reshape(ndi, 1, flat); A_PUSH(f);
        AV tv = as_tensor(val); A_PUSH(tv);
        if (TT(tv)->n > 1) {
            int64_t sh[MAXD]; int nd = 0; sh[nd++] = TT(ndi)->n;
            for (int i = TT(ndi)->nd; i < TT(tv)->nd; i++) sh[nd++] = TT(tv)->sh[i];
            tv = reshape(tv, nd, sh); A_PUSH(tv);
        }
        t_setitem(v, f, tv, add); a_ntmp = sp; return;
    }
    int sp = a_ntmp;
    AV hi = host_index(index); A_PUSH(hi);
    AV hv = on_dev(val) ? to_host(val) : val; A_PUSH(hv);
    if (!on_dev(v)) { t_setitem_host(v, hi, hv, add); a_ntmp = sp; return; }
    AV h = to_host(v); A_PUSH(h);
    t_setitem_host(h, hi, hv, add);
    AV f = TT(h)->dt == DT_F32 ? h : tcopy(TT(h), DT_F32); A_PUSH(f);
    a_gpu_upload(TT(v)->p, TT(f)->p, (size_t)TT(v)->n * 4);        /* written back in place */
    a_ntmp = sp;
}
static void t_setitem_host(AV v, AV index, AV val, int add) {
    ATensor *a = TT(v);
    if (is_t(index) && TT(index)->dt == DT_BOOL && TT(index)->nd == a->nd && a->nd > 1) {
        ATensor *m = TT(index); AV src = as_tensor(val); int64_t k = 0;
        for (int64_t i = 0; i < a->n; i++) if (t_get(m, i) != 0) { double x = t_get(TT(src), TT(src)->n == 1 ? 0 : k++); t_set(a, i, add ? t_get(a, i) + x : x); }
        return;
    }
    Sel sels[MAXD]; int na;
    int sp = a_ntmp;
    build_sels(a, index, sels, &na);
    for (int d = 0; d < a->nd; d++) if (sels[d].kind == 2) A_PUSH(sels[d].list);
    if (n_adv(sels, a->nd) >= 2) {
        AV src = as_tensor(val); A_PUSH(src);
        zip_walk(a, sels, NULL, TT(src), add ? 2 : 1);
        a_ntmp = sp; return;
    }
    int64_t osh[MAXD]; int ond = 0;
    for (int d = 0; d < a->nd; d++) if (sels[d].kind != 0) osh[ond++] = sels[d].len;
    AV src = as_tensor(val); A_PUSH(src);
    ATensor *s = TT(src);
    int64_t total = prod(osh, ond);
    /* the value broadcasts against the selection */
    int64_t sst[MAXD]; ATensor shp; shp.nd = (uint8_t)ond; memcpy(shp.sh, osh, sizeof osh);
    int64_t tmp[MAXD]; bshape(&shp, s, tmp);
    bstrides(s, ond, osh, sst);
    int64_t st[MAXD], q = 1; for (int d = a->nd - 1; d >= 0; d--) { st[d] = q; q *= a->sh[d]; }
    int64_t cnt[MAXD] = {0}, ocnt[MAXD] = {0};
    int last = a->nd - 1;
    if (a->nd > 0 && sels[last].kind == 1 && sels[last].step == 1 && s->n == total && total > 0 && s->dt == a->dt && (a->dt == DT_F64 || a->dt == DT_F32)) {
        int64_t run = sels[last].len, nruns = total / (run ? run : 1);       /* whole runs of the last axis */
        for (int64_t r = 0; r < nruns; r++) {
            int64_t dst = sels[last].start;
            for (int d = 0; d < last; d++) dst += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
            if (a->dt == DT_F64) { double *x = (double *)a->p + dst; const double *y = (const double *)s->p + r * run; if (add) for (int64_t i = 0; i < run; i++) x[i] += y[i]; else memcpy(x, y, (size_t)run * 8); }
            else { float *x = (float *)a->p + dst; const float *y = (const float *)s->p + r * run; if (add) for (int64_t i = 0; i < run; i++) x[i] += y[i]; else memcpy(x, y, (size_t)run * 4); }
            for (int d = last - 1; d >= 0; d--) { if (sels[d].kind == 0) continue; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; }
        }
        a_ntmp = sp; return;
    }
    if (a->nd > 0 && sels[last].kind == 1 && sels[last].step == 1 && s->n == 1 && total > 0 && !add && (a->dt == DT_F64 || a->dt == DT_F32)) {
        int64_t run = sels[last].len, nruns = total / (run ? run : 1);       /* x[...] = number: fill whole runs */
        double xv = t_get(s, 0);
        for (int64_t r = 0; r < nruns; r++) {
            int64_t dst = sels[last].start;
            for (int d = 0; d < last; d++) dst += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
            if (a->dt == DT_F64) { double *x = (double *)a->p + dst; for (int64_t i = 0; i < run; i++) x[i] = xv; }
            else { float *x = (float *)a->p + dst; float fv = (float)xv; for (int64_t i = 0; i < run; i++) x[i] = fv; }
            for (int d = last - 1; d >= 0; d--) { if (sels[d].kind == 0) continue; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; }
        }
        a_ntmp = sp; return;
    }
    for (int64_t i = 0; i < total; i++) {
        int64_t dst = 0, si = 0;
        for (int d = 0; d < a->nd; d++) dst += sel_pos(&sels[d], cnt[d], a->sh[d]) * st[d];
        for (int d = 0; d < ond; d++) si += ocnt[d] * sst[d];
        double x = t_get(s, si);
        t_set(a, dst, add ? t_get(a, dst) + x : x);
        for (int d = a->nd - 1, od = ond - 1; d >= 0; d--) { if (sels[d].kind == 0) continue; ocnt[od]++; if (++cnt[d] < sels[d].len) break; cnt[d] = 0; ocnt[od] = 0; od--; }
    }
    a_ntmp = sp;
}


/* ================================================================== tensors on the card (float32 storage) */
#include "kernels.h"
int a_gpu_available(void); const char *a_gpu_name(void); void *a_gpu_alloc(size_t bytes);
void a_gpu_download(void *dst, const void *src, size_t n);
void a_gpu_launch(const char *name, KArgs *k, unsigned grid, unsigned block);
void a_gpu_info(size_t *free_b, size_t *total_b); void a_gpu_sync(void);
static int on_dev(AV v) { return is_t(v) && TT(v)->dev; }
static ATensor *d_new(int dt, int nd, const int64_t *sh) {      /* contents undefined */
    ATensor *t = (ATensor *)a_alloc(sizeof(ATensor), O_TENSOR);
    t->dt = (uint8_t)(dt == DT_F64 ? DT_F32 : dt); t->nd = (uint8_t)nd; t->n = 1; t->dev = 1;
    for (int i = 0; i < nd; i++) { t->sh[i] = sh[i]; t->n *= sh[i]; }
    t->p = a_gpu_alloc((size_t)t->n * 4);
    a_note_alloc((size_t)t->n * 4);
    return t;
}
static unsigned grid_for(int64_t n) { int64_t g = (n + 255) / 256; if (g > 262144) g = 262144; return (unsigned)(g ? g : 1); }
static KArgs kargs(void) { KArgs k; memset(&k, 0, sizeof k); return k; }
static void d_fill(ATensor *o, float v) { KArgs k = kargs(); k.n = o->n; k.c = (float *)o->p; k.s = v; a_gpu_launch("k_fill", &k, grid_for(o->n), 256); }
static AV to_host(AV v) {
    if (!on_dev(v)) return v;
    ATensor *d = TT(v);
    ATensor *h = t_new(DT_F32, d->nd, d->sh);
    a_gpu_download(h->p, d->p, (size_t)d->n * 4);
    if (d->dt == DT_F32) return a_obj(h);
    int sp = a_ntmp; A_PUSH(a_obj(h));
    AV r = tcopy(h, d->dt); a_ntmp = sp; return r;
}
static AV to_dev(AV v) {
    if (on_dev(v)) return v;
    int sp = a_ntmp;
    v = as_tensor(v); A_PUSH(v);
    ATensor *h = TT(v);
    AV f = h->dt == DT_F32 ? v : tcopy(h, DT_F32); A_PUSH(f);
    ATensor *d = d_new(h->dt == DT_F64 ? DT_F32 : h->dt, h->nd, h->sh);
    a_gpu_upload(d->p, TT(f)->p, (size_t)h->n * 4);
    a_ntmp = sp;
    return a_obj(d);
}
static const int e2k[] = {K_ADD, K_SUB, K_MUL, K_DIV, K_POW, K_MOD, K_FLOORDIV, K_MAX, K_MIN, K_LT, K_LE, K_GT, K_GE, K_EQ, K_NE, K_AND, K_OR, -1, -1};
static AV d_ewise(int op, AV av, AV bv) {
    int kop = e2k[op];
    int sp = a_ntmp;
    int dt = (op >= E_LT && op <= E_XOR) ? DT_BOOL : DT_F32;
    if (kop < 0) { AV ha = to_host(av); A_PUSH(ha); AV hb = to_host(bv); A_PUSH(hb); AV r = ewise(op, ha, hb); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r; }
    ATensor *a = TT(av), *b = TT(bv);
    if (!a->dev && a->n == 1) {           /* a number on the host side: a scalar argument */
        ATensor *o = d_new(dt, b->nd, b->sh);
        KArgs k = kargs(); k.n = o->n; k.op = kop; k.a = (float *)b->p; k.c = (float *)o->p; k.s = (float)t_get(a, 0); k.flag = 1;
        if (a->nd > b->nd) { a_ntmp = sp; AV hb = to_host(bv); A_PUSH(hb); AV r = ewise(op, av, hb); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r; }
        a_gpu_launch("k_scalar", &k, grid_for(o->n), 256); return a_obj(o);
    }
    if (!b->dev && b->n == 1 && b->nd <= a->nd) {
        ATensor *o = d_new(dt, a->nd, a->sh);
        KArgs k = kargs(); k.n = o->n; k.op = kop; k.a = (float *)a->p; k.c = (float *)o->p; k.s = (float)t_get(b, 0);
        a_gpu_launch("k_scalar", &k, grid_for(o->n), 256); return a_obj(o);
    }
    AV da = to_dev(av); A_PUSH(da); AV db = to_dev(bv); A_PUSH(db);
    a = TT(da); b = TT(db);
    int64_t osh[MAXD]; int nd = bshape(a, b, osh);
    ATensor *o = d_new(dt, nd, osh);
    KArgs k = kargs(); k.n = o->n; k.op = kop; k.nd = nd; k.a = (float *)a->p; k.b = (float *)b->p; k.c = (float *)o->p;
    int64_t sa[MAXD], sb[MAXD]; bstrides(a, nd, osh, sa); bstrides(b, nd, osh, sb);
    for (int i = 0; i < nd; i++) { k.sh[i] = osh[i]; k.sa[i] = sa[i]; k.sb[i] = sb[i]; }
    if (a->n == o->n && b->n == o->n) { k.nd = 1; k.sh[0] = o->n; k.sa[0] = 1; k.sb[0] = 1; }
    a_gpu_launch("k_binary", &k, grid_for(o->n), 256);
    a_ntmp = sp;
    return a_obj(o);
}
static int u2k(int u) {
    switch (u) {
    case U_NEG: return KU_NEG; case U_ABS: return KU_ABS; case U_EXP: return KU_EXP; case U_LOG: return KU_LOG;
    case U_SQRT: return KU_SQRT; case U_TANH: return KU_TANH; case U_RELU: return KU_RELU; case U_SIGMOID: return KU_SIGMOID;
    case U_GELU: return KU_GELU; case U_GELU_ERF: return KU_GELU_ERF; case U_SOFTPLUS: return KU_SOFTPLUS; case U_SILU: return KU_SILU;
    case U_SQUARE: return KU_SQUARE; case U_RSQRT: return KU_RSQRT; case U_SIGN: return KU_SIGN; case U_NOT: return KU_NOT;
    default: return -1;
    }
}
static AV d_unary(int u, AV v) {
    int ku = u2k(u);
    if (ku < 0) { int sp = a_ntmp; AV h = to_host(v); A_PUSH(h); AV r = unary(u, h); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r; }
    ATensor *a = TT(v), *o = d_new(u == U_NOT ? DT_BOOL : DT_F32, a->nd, a->sh);
    KArgs k = kargs(); k.n = a->n; k.op = ku; k.a = (float *)a->p; k.c = (float *)o->p;
    a_gpu_launch("k_unary", &k, grid_for(a->n), 256);
    return a_obj(o);
}
static AV d_reduce(int op, AV v, AV axis, int keep, int ddof) {
    ATensor *a = TT(v);
    if ((op == R_VAR || op == R_STD) && a->n > 0) {      /* on the card too: the mean, the squares around it, their mean */
        int sp = a_ntmp;
        AV m = d_reduce(R_MEAN, v, axis, 1, 0); A_PUSH(m);
        AV d = d_ewise(E_SUB, v, m); A_PUSH(d);
        AV q = d_ewise(E_MUL, d, d); A_PUSH(q);
        AV s = d_reduce(R_SUM, q, axis, keep, 0); A_PUSH(s);
        int64_t len = axis.t == T_NONE ? a->n : a->sh[norm_axis((int)axis.i, a->nd)];
        double den = (double)(len - ddof);
        AV r;
        if (!is_t(s)) { double x = (s.t == T_INT ? (double)s.i : s.f) / den; r = a_float(op == R_STD ? sqrt(x) : x); }
        else { AV dv = as_tensor(a_float(den)); A_PUSH(dv); r = d_ewise(E_DIV, s, dv); if (op == R_STD) { A_PUSH(r); r = d_unary(U_SQRT, r); } }
        a_ntmp = sp; return r;
    }
    int kop = op == R_SUM ? K_SUM : op == R_MEAN ? K_MEAN : op == R_MAX ? K_MAX : op == R_MIN ? K_MIN :
              (op == R_ARGMAX && a->n < (1 << 24)) ? K_ARGMAX : (op == R_ARGMIN && a->n < (1 << 24)) ? K_ARGMIN : -1;
    if (kop < 0 || a->n == 0) { int sp = a_ntmp; AV h = to_host(v); A_PUSH(h); AV r = reduce(op, h, axis, keep, ddof); if (is_t(r)) { A_PUSH(r); r = to_dev(r); } a_ntmp = sp; return r; }
    int64_t outer, len, inner, osh[MAXD]; int ond = 0;
    if (axis.t == T_NONE) { outer = 1; len = a->n; inner = 1; if (keep) for (int i = 0; i < a->nd; i++) osh[ond++] = 1; }
    else {
        int ax = norm_axis((int)axis.i, a->nd);
        outer = prod(a->sh, ax); len = a->sh[ax]; inner = prod(a->sh + ax + 1, a->nd - ax - 1);
        for (int i = 0; i < a->nd; i++) { if (i == ax) { if (keep) osh[ond++] = 1; } else osh[ond++] = a->sh[i]; }
    }
    int arg = kop == K_ARGMAX || kop == K_ARGMIN;
    ATensor *o = d_new(arg ? DT_I64 : DT_F32, ond, osh);
    KArgs k = kargs(); k.op = kop; k.len = len; k.inner = inner; k.a = (float *)a->p; k.c = (float *)o->p;
    a_gpu_launch("k_reduce", &k, (unsigned)(outer * inner), 256);
    if (ond == 0) { float x; a_gpu_download(&x, o->p, 4); return arg ? a_int((int64_t)x) : a_float(x); }
    return a_obj(o);
}
int a_gpu_gemm_blas(const float *A, const float *B, float *C, int64_t M, int64_t N, int64_t K, int64_t batch, int64_t sa, int64_t sb);
static AV d_matmul(AV av, AV bv) {
    int sp = a_ntmp;
    AV da = to_dev(av); A_PUSH(da); AV db = to_dev(bv); A_PUSH(db);
    ATensor *a = TT(da), *b = TT(db);
    int ok = a->nd >= 2 && b->nd >= 2;
    int64_t M = 0, K = 0, N = 0, batch = 1, sa0 = 0, sb0 = 0; int64_t osh[MAXD]; int ond = 0;
    if (a->nd >= 1 && b->nd >= 1 && (a->nd == 1) != (b->nd == 1) && !(a->nd == 1 && b->nd > 2)) {
        /* vectors stay on the card: matrix @ vector, vector @ matrix, vector @ vector */
        K = a->sh[a->nd - 1];
        int64_t kb = b->sh[0];
        if (kb != K) a_error("ValueError", "matmul: inner sizes differ (%lld and %lld)", (long long)K, (long long)kb);
        if (b->nd == 1) {                         /* (..., M, K) @ (K,) -> (..., M) */
            N = 1; M = a->n / (K ? K : 1);
            for (int i = 0; i < a->nd - 1; i++) osh[ond++] = a->sh[i];
        } else {                                  /* (K,) @ (K, N) -> (N,) */
            M = 1; N = b->sh[1]; osh[ond++] = N;
        }
        ATensor *o = d_new(DT_F32, ond, osh);
        if (!K) { d_fill(o, 0.0f); a_ntmp = sp; return a_obj(o); }
        KArgs k = kargs(); k.M = M; k.N = N; k.K = K; k.a = (float *)a->p; k.b = (float *)b->p; k.c = (float *)o->p;
        if (N == 1) a_gpu_launch("k_gemv", &k, (unsigned)M, 256);
        else a_gpu_launch("k_gevm", &k, (unsigned)((N + 255) / 256), 256);
        a_ntmp = sp;
        return a_obj(o);
    }
    if (ok) {
        K = a->sh[a->nd - 1]; N = b->sh[b->nd - 1];
        if (b->sh[b->nd - 2] != K) a_error("ValueError", "matmul: inner sizes differ (%lld and %lld)", (long long)K, (long long)b->sh[b->nd - 2]);
        if (b->nd == 2) { M = a->n / K; for (int i = 0; i < a->nd - 1; i++) osh[ond++] = a->sh[i]; osh[ond++] = N; }
        else if (a->nd == b->nd) {
            for (int i = 0; i < a->nd - 2; i++) if (a->sh[i] != b->sh[i]) ok = 0;
            M = a->sh[a->nd - 2]; batch = prod(a->sh, a->nd - 2); sa0 = M * K; sb0 = K * N;
            for (int i = 0; i < a->nd - 1; i++) osh[ond++] = a->sh[i]; osh[ond++] = N;
        } else if (a->nd == 2) {
            M = a->sh[0]; batch = prod(b->sh, b->nd - 2); sa0 = 0; sb0 = K * N;
            for (int i = 0; i < b->nd - 2; i++) osh[ond++] = b->sh[i]; osh[ond++] = M; osh[ond++] = N;
        } else ok = 0;
    }
    if (!ok) { AV ha = to_host(da); A_PUSH(ha); AV hb = to_host(db); A_PUSH(hb); AV r = matmul(ha, hb); if (is_t(r)) { A_PUSH(r); r = to_dev(r); } a_ntmp = sp; return r; }
    ATensor *o = d_new(DT_F32, ond, osh);
    if (a_gpu_gemm_blas((const float *)a->p, (const float *)b->p, (float *)o->p, M, N, K, batch, sa0, sb0)) { a_ntmp = sp; return a_obj(o); }
    KArgs k = kargs(); k.M = M; k.N = N; k.K = K; k.a = (float *)a->p; k.b = (float *)b->p; k.c = (float *)o->p; k.sa[0] = sa0; k.sb[0] = sb0;
    /* large products: 128 x 128 tiles (8 x 8 a thread); small or thin ones: 64 x 64 tiles, so the card has blocks
       enough to fill it and no tile is mostly padding */
    int64_t big = ((M + 127) / 128) * ((N + 127) / 128) * batch;
    if (N == 1) a_gpu_launch("k_gemv", &k, (unsigned)(M * batch), 256);            /* thin shapes: no empty tiles */
    else if (M == 1) a_gpu_launch("k_gevm", &k, (unsigned)(((N + 255) / 256) * batch), 256);
    else if (M >= 128 && N >= 128 && big >= 24) a_gpu_launch("k_gemm128", &k, (unsigned)big, 256);
    else a_gpu_launch("k_gemm", &k, (unsigned)(((M + 63) / 64) * ((N + 63) / 64) * batch), 256);
    a_ntmp = sp;
    return a_obj(o);
}
static AV d_permute(AV v, const int *perm) {
    ATensor *a = TT(v); int nd = a->nd; int64_t ist[MAXD], s = 1;
    for (int i = nd - 1; i >= 0; i--) { ist[i] = s; s *= a->sh[i]; }
    int64_t osh[MAXD]; for (int i = 0; i < nd; i++) osh[i] = a->sh[perm[i]];
    ATensor *o = d_new(a->dt, nd, osh);
    KArgs k = kargs(); k.n = a->n; k.nd = nd; k.a = (float *)a->p; k.c = (float *)o->p;
    for (int i = 0; i < nd; i++) { k.sh[i] = osh[i]; k.sa[i] = ist[perm[i]]; }
    a_gpu_launch("k_permute", &k, grid_for(a->n), 256);
    return a_obj(o);
}
static AV d_softmax(AV v, int ax, int logsm) {
    ATensor *a = TT(v); ax = norm_axis(ax, a->nd);
    if (ax != a->nd - 1) { int sp = a_ntmp; AV h = to_host(v); A_PUSH(h); AV r = t_softmax(h, ax, logsm); A_PUSH(r); r = to_dev(r); a_ntmp = sp; return r; }
    ATensor *o = d_new(DT_F32, a->nd, a->sh);
    KArgs k = kargs(); k.len = a->sh[a->nd - 1]; k.a = (float *)a->p; k.c = (float *)o->p; k.flag = logsm;
    a_gpu_launch("k_softmax", &k, (unsigned)(a->n / (k.len ? k.len : 1)), 256);
    return a_obj(o);
}
static AV d_where(AV c, AV a, AV b) {
    int sp = a_ntmp;
    AV dc = to_dev(c); A_PUSH(dc); AV da = to_dev(a); A_PUSH(da); AV db = to_dev(b); A_PUSH(db);
    ATensor *C = TT(dc), *A = TT(da), *B = TT(db);
    int64_t s1[MAXD], s2[MAXD]; int nd1 = bshape(C, A, s1); ATensor tmp; tmp.nd = (uint8_t)nd1; memcpy(tmp.sh, s1, sizeof s1);
    int nd = bshape(&tmp, B, s2);
    ATensor *o = d_new(DT_F32, nd, s2);
    KArgs k = kargs(); k.n = o->n; k.nd = nd; k.a = (float *)A->p; k.b = (float *)B->p; k.d = (float *)C->p; k.c = (float *)o->p;
    int64_t sc[MAXD], sa[MAXD], sb[MAXD]; bstrides(C, nd, s2, sc); bstrides(A, nd, s2, sa); bstrides(B, nd, s2, sb);
    for (int i = 0; i < nd; i++) { k.sh[i] = s2[i]; k.sa[i] = sa[i]; k.sb[i] = sb[i]; k.sc[i] = sc[i]; }
    a_gpu_launch("k_where", &k, grid_for(o->n), 256);
    a_ntmp = sp;
    return a_obj(o);
}

/* ================================================================== automatic differentiation */
enum { N_LEAF, N_ADD, N_SUB, N_MUL, N_DIV, N_POW, N_NEG, N_MATMUL, N_UNARY, N_SUM, N_MEAN, N_RESHAPE, N_TRANSPOSE,
       N_INDEX, N_SOFTMAX, N_LOGSOFTMAX, N_MAXRED, N_CONCAT, N_STACK, N_WHERE, N_MAXIMUM, N_PERMUTE, N_ABS, N_SQRT_Q, N_CONV2D, N_MAXPOOL, N_SEGSUM, N_SCATTER, N_TAYLOR };
static void conv_backward(AV g, AV a, AV b, AV opts); static void pool_backward(AV g, AV a, AV idx);
static int64_t node_ids = 0;
static AV node_new(AV val, int op, AV a, AV b, AV x) {
    ANode *n = (ANode *)a_alloc(sizeof(ANode), O_NODE);
    n->val = val; n->op = op; n->a = a; n->b = b; n->x = x; n->grad = A_NONE; n->id = ++node_ids; n->lvl = 0;
    if (a.t == T_OBJ && a.o->kind == O_NODE && ((ANode *)a.o)->lvl > n->lvl) n->lvl = ((ANode *)a.o)->lvl;
    if (b.t == T_OBJ && b.o->kind == O_NODE && ((ANode *)b.o)->lvl > n->lvl) n->lvl = ((ANode *)b.o)->lvl;
    if (a.t == T_OBJ && a.o->kind == O_LIST)
        for (int64_t i = 0; i < ((AList *)a.o)->len; i++) { AV e = ((AList *)a.o)->v[i]; if (e.t == T_OBJ && e.o->kind == O_NODE && ((ANode *)e.o)->lvl > n->lvl) n->lvl = ((ANode *)e.o)->lvl; }
    return a_obj(n);
}
/* nested grad() calls: a value recorded by an outer call is a constant to an inner one. lift() wraps it in an
   unregistered leaf of the inner level whose value is the outer node, so the inner result stays differentiable
   by the outer call and the inner backward pass never reaches the outer leaves. */
static int lvl_of(AV v) { return v.t == T_OBJ && v.o->kind == O_NODE ? ((ANode *)v.o)->lvl : -1; }
static AV lift(AV v, int L) {
    if (!(v.t == T_OBJ && v.o->kind == O_NODE) || ((ANode *)v.o)->lvl >= L) return v;
    AV r = node_new(v, 0 /* N_LEAF */, A_NONE, A_NONE, A_NONE); ((ANode *)r.o)->lvl = L; return r;
}
static int grad_level = 0;
static AV val_of(AV v) { return is_n(v) ? ND(v)->val : v; }

/* every operation on values, whatever their kind */
AV a_tensor_binop(int op, AV a, AV b);
static AV gv_add(AV a, AV b) { return a_binop(OP_ADD, a, b); }
static AV gv_mul(AV a, AV b) { return a_binop(OP_MUL, a, b); }
static AV gv_div(AV a, AV b) { return a_binop(OP_DIV, a, b); }
static AV gv_neg(AV a) { return a_unop(OP_NEG, a); }

static AV deepval(AV v) { while (is_n(v)) v = ND(v)->val; return v; }
static AV red(int op, int n, AV *a, ADict *kw);
static AV t_reshape_any(AV x, int nd, int64_t *sh);
static AV t_permute_any(AV x, int nd, const int *perm);
static AV t_transpose_any(AV x);
static AV rsum(AV g, AV axis, int keep) {          /* a sum that is itself recorded when g is being differentiated */
    if (!is_n(g)) return reduce(R_SUM, g, axis, keep, 0);
    int sp = a_ntmp; AV kwd = a_dict(); A_PUSH(kwd);
    a_dict_set((ADict *)kwd.o, a_str("keepdims"), a_bool(keep));
    AV r = red(R_SUM, 2, (AV[]){g, axis}, (ADict *)kwd.o); a_ntmp = sp; return r;
}
/* a gradient for a value of a smaller shape: summed over the broadcast axes */
static AV unbroadcast(AV g, AV like) {
    AV gv = deepval(g), lv = deepval(like);
    if (!is_t(gv)) return g;
    if (!is_t(lv)) return rsum(g, A_NONE, 0);
    ATensor *L = TT(lv);
    if (TT(gv)->nd == L->nd) { int same = 1; for (int i = 0; i < L->nd; i++) if (TT(gv)->sh[i] != L->sh[i]) same = 0; if (same) return g; }
    int sp = a_ntmp; A_PUSH(g);
    while (is_t(deepval(g)) && TT(deepval(g))->nd > L->nd) { g = rsum(g, a_int(0), 0); a_tmp[sp] = g; }
    for (int i = 0; i < L->nd; i++) if (is_t(deepval(g)) && L->sh[i] == 1 && TT(deepval(g))->sh[i] != 1) { g = rsum(g, a_int(i), 1); a_tmp[sp] = g; }
    a_ntmp = sp;
    return g;
}
static void acc_grad(AV node, AV g) {
    if (!is_n(node)) return;
    ANode *n = ND(node);
    if (n->grad.t == T_NONE) n->grad = g; else n->grad = gv_add(n->grad, g);
}
/* every node out depends on, inputs before the nodes made from them (iterative: deep graphs do not overflow the stack) */
static void collect_nodes(AV v, AList *out) {
    if (!is_n(v)) return;
    int64_t cap = 256, top = 0;
    AV *stack = (AV *)malloc(sizeof(AV) * (size_t)cap);
    uint8_t *expanded = (uint8_t *)malloc((size_t)cap);
    stack[top] = v; expanded[top++] = 0;
    while (top) {
        AV x = stack[top - 1];
        if (expanded[top - 1]) { top--; a_list_append(out, x); continue; }
        ANode *n = ND(x);
        if (n->seen) { top--; continue; }             /* already placed through another path */
        n->seen = 1; expanded[top - 1] = 1;
        AV kids[2] = {n->a, n->b}; AList *l = NULL;
        if (n->op == N_CONCAT || n->op == N_STACK || n->op == N_TAYLOR) l = (AList *)n->a.o;
        int64_t count = l ? l->len : 2;
        for (int64_t i = 0; i < count; i++) {
            AV c = l ? l->v[i] : kids[i];
            if (!is_n(c) || ND(c)->seen) continue;
            if (top == cap) { cap *= 2; stack = (AV *)realloc(stack, sizeof(AV) * (size_t)cap); expanded = (uint8_t *)realloc(expanded, (size_t)cap); }
            stack[top] = c; expanded[top++] = 0;
        }
    }
    free(stack); free(expanded);
}
static AV unary_grad(int u, AV x, AV y, AV g) {     /* d op(x) / dx times g, from x and y = op(x) */
    AV d;
    int sp = a_ntmp;
    switch (u) {
    case U_EXP: d = y; break;
    case U_LOG: d = a_binop(OP_DIV, a_float(1.0), x); break;
    case U_SQRT: d = a_binop(OP_DIV, a_float(0.5), y); break;
    case U_SIN: d = a_tensor_unary(U_COS, x); break;
    case U_COS: d = a_unop(OP_NEG, a_tensor_unary(U_SIN, x)); break;
    case U_TAN: { AV c = a_tensor_unary(U_COS, x); A_PUSH(c); d = a_binop(OP_DIV, a_float(1.0), a_binop(OP_MUL, c, c)); break; }
    case U_TANH: { AV yy = a_binop(OP_MUL, y, y); A_PUSH(yy); d = a_binop(OP_SUB, a_float(1.0), yy); break; }
    case U_RELU: d = a_binop(OP_MUL, a_tensor_cmp(OP_GT, x, a_float(0.0)), a_float(1.0)); break;
    case U_SIGMOID: { AV one = a_binop(OP_SUB, a_float(1.0), y); A_PUSH(one); d = a_binop(OP_MUL, y, one); break; }
    case U_SOFTPLUS: d = a_tensor_unary(U_SIGMOID, x); break;
    case U_LOG1P: d = a_binop(OP_DIV, a_float(1.0), a_binop(OP_ADD, x, a_float(1.0))); break;
    case U_EXPM1: d = a_binop(OP_ADD, y, a_float(1.0)); break;
    case U_ATAN: d = a_binop(OP_DIV, a_float(1.0), a_binop(OP_ADD, a_binop(OP_MUL, x, x), a_float(1.0))); break;
    case U_SINH: d = a_tensor_unary(U_COSH, x); break;
    case U_COSH: d = a_tensor_unary(U_SINH, x); break;
    case U_SQUARE: d = a_binop(OP_MUL, x, a_float(2.0)); break;
    case U_ABS: d = a_tensor_unary(U_SIGN, x); break;
    case U_SIGN: case U_FLOOR: case U_CEIL: case U_ROUND: {   /* flat almost everywhere */
        AV dx = deepval(x); d = is_t(dx) ? a_obj(t_like(TT(dx), TT(dx)->dt == DT_F32 ? DT_F32 : DT_F64)) : a_float(0.0); break; }
    case U_ASIN: { AV t = a_binop(OP_SUB, a_float(1.0), a_binop(OP_MUL, x, x)); A_PUSH(t); d = a_binop(OP_DIV, a_float(1.0), a_tensor_unary(U_SQRT, t)); break; }
    case U_LOG2: d = a_binop(OP_DIV, a_float(1.4426950408889634), x); break;
    case U_LOG10: d = a_binop(OP_DIV, a_float(0.4342944819032518), x); break;
    case U_ERF: { AV xx = a_binop(OP_MUL, x, x); A_PUSH(xx); AV e = a_tensor_unary(U_EXP, a_unop(OP_NEG, xx)); A_PUSH(e); d = a_binop(OP_MUL, e, a_float(1.1283791670955126)); break; }
    case U_RSQRT: { AV y3 = a_binop(OP_MUL, a_binop(OP_MUL, y, y), y); A_PUSH(y3); d = a_binop(OP_MUL, y3, a_float(-0.5)); break; }
    case U_ACOS: { AV t = a_binop(OP_SUB, a_float(1.0), a_binop(OP_MUL, x, x)); A_PUSH(t); d = a_binop(OP_DIV, a_float(-1.0), a_tensor_unary(U_SQRT, t)); break; }
    case U_SILU: { AV s = a_tensor_unary(U_SIGMOID, x); A_PUSH(s); AV t = a_binop(OP_MUL, x, a_binop(OP_SUB, a_float(1.0), s)); A_PUSH(t); d = a_binop(OP_MUL, s, a_binop(OP_ADD, t, a_float(1.0))); break; }
    case U_GELU: {
        /* d/dx 0.5 x (1 + tanh(k (x + c x^3))) */
        if (!is_t(x)) { double v = x.t == T_FLOAT ? x.f : (double)x.i, k = 0.7978845608028654, u = k * (v + 0.044715 * v * v * v), t = tanh(u);
            d = a_float(0.5 * (1 + t) + 0.5 * v * (1 - t * t) * k * (1 + 3 * 0.044715 * v * v)); break; }
        if (TT(x)->dev) {        /* on the card: the same formula in card operations, no copy to the processor */
            AV x2 = a_binop(OP_MUL, x, x); A_PUSH(x2);
            AV in = a_binop(OP_ADD, x, a_binop(OP_MUL, a_binop(OP_MUL, x2, x), a_float(0.044715))); A_PUSH(in);
            AV t = a_tensor_unary(U_TANH, a_binop(OP_MUL, in, a_float(0.7978845608028654))); A_PUSH(t);
            AV p1 = a_binop(OP_MUL, a_binop(OP_ADD, t, a_float(1.0)), a_float(0.5)); A_PUSH(p1);
            AV om = a_binop(OP_SUB, a_float(1.0), a_binop(OP_MUL, t, t)); A_PUSH(om);
            AV q = a_binop(OP_ADD, a_binop(OP_MUL, x2, a_float(3 * 0.044715)), a_float(1.0)); A_PUSH(q);
            AV p2 = a_binop(OP_MUL, a_binop(OP_MUL, a_binop(OP_MUL, x, om), q), a_float(0.5 * 0.7978845608028654)); A_PUSH(p2);
            d = a_binop(OP_ADD, p1, p2); break;
        }
        ATensor *X = TT(x), *o = t_new(X->dt == DT_F32 ? DT_F32 : DT_F64, X->nd, X->sh);
        if (X->dt == DT_F64) { const double *xs = (const double *)X->p; double *r = (double *)o->p;
            for (int64_t i = 0; i < X->n; i++) { double v = xs[i], k = 0.7978845608028654, u = k * (v + 0.044715 * v * v * v), t = vtanh(u);
                r[i] = 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * k * (1 + 3 * 0.044715 * v * v); } }
        else for (int64_t i = 0; i < X->n; i++) { double v = t_get(X, i), k = 0.7978845608028654, u = k * (v + 0.044715 * v * v * v), t = tanh(u);
            t_set(o, i, 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * k * (1 + 3 * 0.044715 * v * v)); }
        d = a_obj(o); break;
    }
    case U_GELU_ERF: {
        if (!is_t(x)) { double v = x.t == T_FLOAT ? x.f : (double)x.i; d = a_float(0.5 * (1 + erf(v * 0.7071067811865476)) + v * exp(-0.5 * v * v) * 0.3989422804014327); break; }
        if (TT(x)->dev) {        /* on the card: 0.5 (1 + erf(x / sqrt 2)) + x exp(-x^2 / 2) / sqrt(2 pi) */
            AV e = a_tensor_unary(U_ERF, a_binop(OP_MUL, x, a_float(0.7071067811865476))); A_PUSH(e);
            AV p1 = a_binop(OP_MUL, a_binop(OP_ADD, e, a_float(1.0)), a_float(0.5)); A_PUSH(p1);
            AV g2 = a_tensor_unary(U_EXP, a_binop(OP_MUL, a_binop(OP_MUL, x, x), a_float(-0.5))); A_PUSH(g2);
            d = a_binop(OP_ADD, p1, a_binop(OP_MUL, a_binop(OP_MUL, x, g2), a_float(0.3989422804014327))); break;
        }
        ATensor *X = TT(x), *o = t_like(X, X->dt == DT_F32 ? DT_F32 : DT_F64);
        for (int64_t i = 0; i < X->n; i++) { double v = t_get(X, i); t_set(o, i, 0.5 * (1 + erf(v * 0.7071067811865476)) + v * exp(-0.5 * v * v) * 0.3989422804014327); }
        d = a_obj(o); break;
    }
    default: a_error("NotImplementedError", "no derivative for this function");
    }
    A_PUSH(d);
    AV r = a_binop(OP_MUL, g, d);
    a_ntmp = sp;
    return r;
}
static AV expand_axis(AV g, AV like, AV axis, int keep) {   /* the gradient of a reduction, back to the input's shape */
    AV lv = deepval(like);
    if (!is_t(lv)) return g;
    ATensor *L = TT(lv);
    int sp = a_ntmp; A_PUSH(g);
    if (axis.t != T_NONE && !keep) {
        int ax = norm_axis((int)axis.i, L->nd); int64_t sh[MAXD]; int nd = 0;
        for (int i = 0; i < L->nd; i++) sh[nd++] = i == ax ? 1 : L->sh[i];
        g = is_t(deepval(g)) ? t_reshape_any(g, nd, sh) : t_reshape_any(is_n(g) ? g : as_tensor(g), nd, sh);
        A_PUSH(g);
    }
    AV gv = deepval(g);
    if (!is_n(g) && !L->dev && (is_t(gv) ? !TT(gv)->dev : 1)) {      /* a plain copy along the broadcast axes */
        AV gt = as_tensor(gv); A_PUSH(gt);
        int dt = L->dt == DT_F32 ? DT_F32 : DT_F64;
        if (TT(gt)->dt != dt) { gt = tcopy(TT(gt), dt); A_PUSH(gt); }
        ATensor zero; memset(&zero, 0, sizeof zero); zero.dt = (uint8_t)dt; zero.nd = 0; zero.n = 1; double zv = 0; float zf = 0; zero.p = dt == DT_F64 ? (void *)&zv : (void *)&zf;
        int64_t osh[MAXD]; int nd = bshape(L, TT(gt), osh);
        AV r = ewise_rows(E_ADD, TT(gt), &zero, dt, nd, osh);
        if (r.t != T_NONE) { a_ntmp = sp; return r; }
    }
    AV z = a_obj(t_like(L, L->dt == DT_F32 ? DT_F32 : DT_F64)); A_PUSH(z);
    AV r = a_binop(OP_ADD, z, g);
    a_ntmp = sp;
    return r;
}
static AV t_softmax(AV v, int ax, int logsm);
static void taylor_backward(ANode *n, AV g);
static void backward_one(ANode *n) {
    AV g = n->grad, a = n->a, b = n->b, va = val_of(a), vb = val_of(b);
    AV dva = deepval(va), dvb = deepval(vb);
    int sp = a_ntmp; A_PUSH(g);
    switch (n->op) {
    case N_ADD: acc_grad(a, unbroadcast(g, va)); acc_grad(b, unbroadcast(g, vb)); break;
    case N_SUB: acc_grad(a, unbroadcast(g, va)); if (is_n(b)) acc_grad(b, unbroadcast(gv_neg(g), vb)); break;
    case N_MUL: if (is_n(a)) acc_grad(a, unbroadcast(gv_mul(g, vb), va)); if (is_n(b)) acc_grad(b, unbroadcast(gv_mul(g, va), vb)); break;
    case N_DIV:
        if (is_n(a)) acc_grad(a, unbroadcast(gv_div(g, vb), va));
        if (is_n(b)) { AV t = gv_div(gv_mul(g, va), gv_mul(vb, vb)); A_PUSH(t); acc_grad(b, unbroadcast(gv_neg(t), vb)); }
        break;
    case N_POW:
        if (is_n(a)) { AV pm1 = a_binop(OP_SUB, vb, a_float(1.0)); A_PUSH(pm1); AV t = gv_mul(vb, a_binop(OP_POW, va, pm1)); A_PUSH(t); acc_grad(a, unbroadcast(gv_mul(g, t), va)); }
        if (is_n(b)) { AV t = gv_mul(n->val, a_tensor_unary(U_LOG, va)); A_PUSH(t); acc_grad(b, unbroadcast(gv_mul(g, t), vb)); }
        break;
    case N_NEG: acc_grad(a, gv_neg(g)); break;
    case N_CONV2D: conv_backward(g, a, b, n->x); break;
    case N_MAXPOOL: pool_backward(g, a, n->x); break;
    case N_MATMUL: {
        ATensor *A = TT(dva), *B = TT(dvb);
        if (is_n(a)) {
            AV ga;
            if (A->nd == 1 && B->nd == 1) ga = a_binop(OP_MUL, g, vb);
            else if (A->nd == 1) { AV bt = t_transpose_any(vb); A_PUSH(bt); ga = a_tensor_binop(OP_MATMUL, bt, g); }
            else if (B->nd == 1) { AV gg = is_n(g) ? g : as_tensor(g); A_PUSH(gg); ATensor *GT = TT(deepval(gg)); int64_t sh[MAXD]; int nd = GT->nd; memcpy(sh, GT->sh, sizeof(int64_t) * (size_t)nd); sh[nd] = 1; AV g2 = t_reshape_any(gg, nd + 1, sh); A_PUSH(g2);
                int64_t bs[2] = {1, B->sh[0]}; AV b2 = t_reshape_any(vb, 2, bs); A_PUSH(b2); ga = a_tensor_binop(OP_MATMUL, g2, b2); }
            else if ((ga = mm_trans(0, g, 1, vb)).t == T_NONE) { AV bt = t_transpose_any(vb); A_PUSH(bt); ga = a_tensor_binop(OP_MATMUL, g, bt); }
            A_PUSH(ga); acc_grad(a, unbroadcast(ga, va));
        }
        if (is_n(b)) {
            AV gb;
            if (A->nd == 1 && B->nd == 1) gb = a_binop(OP_MUL, g, va);
            else if (A->nd == 1) { int64_t as[2] = {A->sh[0], 1}; AV a2 = t_reshape_any(va, 2, as); A_PUSH(a2); AV gg = is_n(g) ? g : as_tensor(g); A_PUSH(gg); int64_t gs[2] = {1, TT(deepval(gg))->n}; AV g2 = t_reshape_any(gg, 2, gs); A_PUSH(g2); gb = a_tensor_binop(OP_MATMUL, a2, g2); }
            else if ((gb = mm_trans(1, va, 0, g)).t == T_NONE) { AV at = t_transpose_any(va); A_PUSH(at); gb = a_tensor_binop(OP_MATMUL, at, g); }
            A_PUSH(gb); acc_grad(b, unbroadcast(gb, vb));
        }
        break;
    }
    case N_UNARY: acc_grad(a, unary_grad((int)n->x.i, va, n->val, g)); break;
    case N_SUM: acc_grad(a, expand_axis(g, va, ((AList *)n->x.o)->v[0], (int)((AList *)n->x.o)->v[1].i)); break;
    case N_MEAN: {
        AV axis = ((AList *)n->x.o)->v[0]; int keep = (int)((AList *)n->x.o)->v[1].i;
        double cnt = is_t(dva) ? (axis.t == T_NONE ? (double)TT(dva)->n : (double)TT(dva)->sh[norm_axis((int)axis.i, TT(dva)->nd)]) : 1.0;
        AV e = expand_axis(g, va, axis, keep); A_PUSH(e);
        acc_grad(a, a_binop(OP_DIV, e, a_float(cnt))); break;
    }
    case N_MAXRED: {         /* the gradient goes to the places that held the maximum */
        AV axis = ((AList *)n->x.o)->v[0]; int keep = (int)((AList *)n->x.o)->v[1].i;
        AV m = expand_axis(n->val, va, axis, keep); A_PUSH(m);
        AV mask = a_binop(OP_MUL, a_tensor_cmp(OP_EQ, va, m), a_float(1.0)); A_PUSH(mask);
        AV e = expand_axis(g, va, axis, keep); A_PUSH(e);
        acc_grad(a, a_binop(OP_MUL, e, mask)); break;
    }
    case N_RESHAPE: { AV gg = is_n(g) ? g : as_tensor(g); A_PUSH(gg); acc_grad(a, is_t(dva) ? t_reshape_any(gg, TT(dva)->nd, TT(dva)->sh) : rsum(gg, A_NONE, 0)); break; }
    case N_TRANSPOSE: acc_grad(a, t_transpose_any(g)); break;
    case N_PERMUTE: {
        AList *pl = (AList *)n->x.o; int perm[MAXD], inv[MAXD];
        for (int64_t i = 0; i < pl->len; i++) perm[i] = (int)pl->v[i].i;
        for (int64_t i = 0; i < pl->len; i++) inv[perm[i]] = (int)i;
        acc_grad(a, t_permute_any(g, (int)pl->len, inv)); break;
    }
    case N_SEGSUM: acc_grad(a, a_tensor_getitem(g, n->x)); break;      /* the rows each segment took */
    case N_INDEX: {
        AV z = a_obj(t_like(TT(dva), TT(dva)->dt == DT_F32 ? DT_F32 : DT_F64)); A_PUSH(z);
        t_setitem(z, n->x, deepval(g), 1);
        /* keep the outer graph alive so nested grad() sees through indexing */
        if (is_n(g)) { z = node_new(z, N_SCATTER, g, A_NONE, n->x); A_PUSH(z); }
        acc_grad(a, z); break;
    }
    case N_SCATTER: acc_grad(a, a_tensor_getitem(g, n->x)); break;   /* zeros with g placed at x */
    case N_TAYLOR: taylor_backward(n, g); break;
    case N_SOFTMAX: {        /* g_x = y * (g - sum(g * y, axis)) */
        int ax = (int)n->x.i; AV y = n->val;
        AV gy = gv_mul(g, y); A_PUSH(gy);
        AV s = rsum(gy, a_int(ax), 1); A_PUSH(s);
        AV d = a_binop(OP_SUB, g, s); A_PUSH(d);
        acc_grad(a, gv_mul(y, d)); break;
    }
    case N_LOGSOFTMAX: {     /* g_x = g - softmax(x) * sum(g, axis) */
        int ax = (int)n->x.i;
        AV sm = a_tensor_unary(U_EXP, n->val); A_PUSH(sm);
        AV s = rsum(g, a_int(ax), 1); A_PUSH(s);
        AV t = gv_mul(sm, s); A_PUSH(t);
        acc_grad(a, a_binop(OP_SUB, g, t)); break;
    }
    case N_CONCAT: case N_STACK: {
        AList *parts = (AList *)a.o; int ax = (int)n->x.i; int64_t off = 0;
        ATensor *G = TT(deepval(g));
        int gax = norm_axis(ax, G->nd);
        for (int64_t i = 0; i < parts->len; i++) {
            AV p = parts->v[i]; AV pv = as_tensor(deepval(p)); A_PUSH(pv);
            int64_t len = n->op == N_STACK ? 1 : TT(pv)->sh[gax];
            if (is_n(p)) {
                AV sl = a_slice(a_int(off), a_int(off + len), A_NONE); A_PUSH(sl);
                AV items[MAXD]; for (int d = 0; d < G->nd; d++) items[d] = d == gax ? (n->op == N_STACK ? a_int(off) : sl) : a_slice(A_NONE, A_NONE, A_NONE);
                AV idx = a_tuple(G->nd, items); A_PUSH(idx);
                acc_grad(p, a_tensor_getitem(g, idx));
            }
            off += len;
        }
        break;
    }
    case N_WHERE: {
        AV c = n->x; AV z = a_float(0.0);
        if (is_n(a)) { AV r = a_tensor_where(c, g, z); A_PUSH(r); acc_grad(a, unbroadcast(r, va)); }
        if (is_n(b)) { AV r = a_tensor_where(c, z, g); A_PUSH(r); acc_grad(b, unbroadcast(r, vb)); }
        break;
    }
    case N_MAXIMUM: {
        AV m = a_binop(OP_MUL, a_tensor_cmp(OP_GE, va, vb), a_float(1.0)); A_PUSH(m);
        if (is_n(a)) acc_grad(a, unbroadcast(gv_mul(g, m), va));
        if (is_n(b)) { AV inv = a_binop(OP_SUB, a_float(1.0), m); A_PUSH(inv); acc_grad(b, unbroadcast(gv_mul(g, inv), vb)); }
        break;
    }
    default: break;
    }
    a_ntmp = sp;
}
/* d out / d leaves: seeds out with 1 and walks the recorded operations backwards */
static void backward(AV out) {
    int sp = a_ntmp;
    AList *order = (AList *)a_list(0, NULL).o; A_PUSH(a_obj(order));
    collect_nodes(out, order);
    for (int64_t i = 0; i < order->len; i++) ND(order->v[i])->seen = 0;
    AV ov = deepval(ND(out)->val);
    ND(out)->grad = is_t(ov) ? a_binop(OP_ADD, a_obj(t_like(TT(ov), TT(ov)->dt == DT_F32 ? DT_F32 : DT_F64)), a_float(1.0)) : a_float(1.0);
    for (int64_t i = order->len - 1; i >= 0; i--) {
        ANode *n = ND(order->v[i]);
        if (n->grad.t != T_NONE && n->op != N_LEAF) backward_one(n);
    }
    a_ntmp = sp;
}

/* ================================================================== the hooks the core runtime calls */
/* a 0-d result is a plain number, as NumPy gives (apsi run): tensor(2.5) + 1 is the float 3.5 */
static AV scalar0(AV r) {
    if (!is_t(r) || TT(r)->nd != 0 || TT(r)->dev) return r;
    ATensor *t = TT(r);
    if (t->dt == DT_F64) return a_float(((double *)t->p)[0]);
    if (t->dt == DT_I64) return a_int(((int64_t *)t->p)[0]);
    if (t->dt == DT_BOOL) return a_bool(t_get(t, 0) != 0);
    return r;
}
static AV wrap_unary(int u, AV v) {
    if (is_n(v)) { AV r = a_tensor_unary(u, ND(v)->val); int sp = a_ntmp; A_PUSH(r); AV n = node_new(r, N_UNARY, v, A_NONE, a_int(u)); a_ntmp = sp; return n; }
    if (is_t(v)) return scalar0(unary(u, v));
    if (a_is(v, O_QTY) && u == U_ABS) return a_call(a_global_builtin("abs"), 1, &v, NULL);
    if (!is_num(v)) a_error("TypeError", "this function needs a number or a tensor");
    double x = v.t == T_FLOAT ? v.f : (double)v.i;
    if (u == U_RELU && v.t == T_INT) return a_int(v.i > 0 ? v.i : 0);
    if (u == U_ABS && v.t == T_INT) return a_int(v.i < 0 ? -v.i : v.i);
    if (u == U_NEG && v.t == T_INT) return a_int(-v.i);
    return a_float(uop(u, x));
}
AV a_tensor_unary(int u, AV v) { return wrap_unary(u, v); }
AV a_tensor_cmp(int op, AV a, AV b) {
    a = deepval(a); b = deepval(b);
    int e = op == OP_LT ? E_LT : op == OP_LE ? E_LE : op == OP_GT ? E_GT : op == OP_GE ? E_GE : op == OP_EQ ? E_EQ : E_NE;
    if (!is_t(a) && !is_t(b)) return a_bool(a_compare(op, a, b));
    int sp = a_ntmp; AV ta = as_tensor(a); A_PUSH(ta); AV tb = as_tensor(b); A_PUSH(tb);
    AV r = ewise(e, ta, tb); a_ntmp = sp; return r;
}
static AV d_where(AV c, AV a, AV b);
AV a_tensor_where(AV c, AV a, AV b) {
    int sp = a_ntmp;
    if (is_n(a) || is_n(b)) {
        if (is_n(a) && is_n(b) && lvl_of(a) != lvl_of(b)) {
            int L = lvl_of(a) > lvl_of(b) ? lvl_of(a) : lvl_of(b); a = lift(a, L); A_PUSH(a); b = lift(b, L); A_PUSH(b);
        }
        AV v = a_tensor_where(c, val_of(a), val_of(b)); A_PUSH(v);
        AV n = node_new(v, N_WHERE, a, b, c); a_ntmp = sp; return n;
    }
    if (on_dev(val_of(c)) || on_dev(a) || on_dev(b)) { AV r = d_where(val_of(c), a, b); a_ntmp = sp; return r; }
    AV tc = as_tensor(val_of(c)); A_PUSH(tc); AV ta = as_tensor(a); A_PUSH(ta); AV tb = as_tensor(b); A_PUSH(tb);
    ATensor *C = TT(tc), *A = TT(ta), *B = TT(tb);
    {
        int odt = (A->dt == DT_F64 || B->dt == DT_F64) ? DT_F64 : (A->dt == DT_F32 || B->dt == DT_F32) ? DT_F32 : -1;
        int okA = (A->n == 1 && A->nd <= C->nd) ? 1 : (same_shape(C, A) && A->dt == odt) ? 2 : 0;
        int okB = (B->n == 1 && B->nd <= C->nd) ? 1 : (same_shape(C, B) && B->dt == odt) ? 2 : 0;
        if (C->dt == DT_BOOL && odt >= 0 && okA && okB) {     /* masks: one tight loop */
            const uint8_t *c = (const uint8_t *)C->p; int64_t n = C->n;
            ATensor *o = t_new(odt, C->nd, C->sh);
            if (odt == DT_F32) {
                const float *x = okA == 2 ? (const float *)A->p : NULL, *y = okB == 2 ? (const float *)B->p : NULL;
                float xa = okA == 1 ? (float)t_get(A, 0) : 0.0f, yb = okB == 1 ? (float)t_get(B, 0) : 0.0f; float *r = (float *)o->p;
                for (int64_t i = 0; i < n; i++) r[i] = c[i] ? (x ? x[i] : xa) : (y ? y[i] : yb);
            } else {
                const double *x = okA == 2 ? (const double *)A->p : NULL, *y = okB == 2 ? (const double *)B->p : NULL;
                double xa = okA == 1 ? t_get(A, 0) : 0.0, yb = okB == 1 ? t_get(B, 0) : 0.0; double *r = (double *)o->p;
                for (int64_t i = 0; i < n; i++) r[i] = c[i] ? (x ? x[i] : xa) : (y ? y[i] : yb);
            }
            a_ntmp = sp;
            return a_obj(o);
        }
    }
    int64_t s1[MAXD], s2[MAXD]; int nd1 = bshape(C, A, s1); ATensor tmp; tmp.nd = (uint8_t)nd1; memcpy(tmp.sh, s1, sizeof s1);
    int nd = bshape(&tmp, B, s2);
    int dt = (A->dt == DT_F64 || B->dt == DT_F64) ? DT_F64 : (A->dt == DT_F32 || B->dt == DT_F32) ? DT_F32 : A->dt;
    ATensor *o = t_new(dt, nd, s2);
    int64_t sc[MAXD], sa[MAXD], sb[MAXD], idx[MAXD] = {0}, ic = 0, ia = 0, ib = 0;
    bstrides(C, nd, s2, sc); bstrides(A, nd, s2, sa); bstrides(B, nd, s2, sb);
    for (int64_t i = 0; i < o->n; i++) {
        t_set(o, i, t_get(C, ic) != 0 ? t_get(A, ia) : t_get(B, ib));
        for (int d = nd - 1; d >= 0; d--) { idx[d]++; ic += sc[d]; ia += sa[d]; ib += sb[d]; if (idx[d] < s2[d]) break; ic -= sc[d] * s2[d]; ia -= sa[d] * s2[d]; ib -= sb[d] * s2[d]; idx[d] = 0; }
    }
    a_ntmp = sp;
    return a_obj(o);
}
/* a_binop sends here every operation with a tensor or a node on either side */
AV a_tensor_binop(int op, AV a, AV b) {
    if (op == OP_MATMUL && is_t(a) && is_t(b)) { AV r; if (matmul2(a, b, &r)) return r; }
    if (is_n(a) || is_n(b)) {
        int L = lvl_of(a) > lvl_of(b) ? lvl_of(a) : lvl_of(b);
        if (lvl_of(a) != lvl_of(b) && is_n(a) && is_n(b)) {
            int sp0 = a_ntmp; a = lift(a, L); A_PUSH(a); b = lift(b, L); A_PUSH(b);
            AV r = a_tensor_binop(op, a, b); a_ntmp = sp0; return r;
        }
        if (op == OP_MATMUL) { AV v = a_tensor_binop(OP_MATMUL, val_of(a), val_of(b)); int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, N_MATMUL, a, b, A_NONE); a_ntmp = sp; return r; }
        AV v = a_binop(op, val_of(a), val_of(b));
        int nop = op == OP_ADD ? N_ADD : op == OP_SUB ? N_SUB : op == OP_MUL ? N_MUL : op == OP_DIV ? N_DIV : op == OP_POW ? N_POW : -1;
        if (nop < 0) return v;                           /* //, % ...: no derivative, the plain value */
        int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, nop, a, b, A_NONE); a_ntmp = sp; return r;
    }
    int sp = a_ntmp;
    AV ta = as_tensor(a); A_PUSH(ta); AV tb = as_tensor(b); A_PUSH(tb);
    AV r;
    switch (op) {
    case OP_ADD: r = ewise(E_ADD, ta, tb); break; case OP_SUB: r = ewise(E_SUB, ta, tb); break;
    case OP_MUL: r = ewise(E_MUL, ta, tb); break; case OP_DIV: r = ewise(E_DIV, ta, tb); break;
    case OP_POW: r = ewise(E_POW, ta, tb); break; case OP_MOD: r = ewise(E_MOD, ta, tb); break;
    case OP_FLOORDIV: r = ewise(E_FLOORDIV, ta, tb); break;
    case OP_AND: r = ewise(E_AND, ta, tb); break; case OP_OR: r = ewise(E_OR, ta, tb); break; case OP_XOR: r = ewise(E_XOR, ta, tb); break;
    case OP_MATMUL: r = matmul(ta, tb); break;
    default: a_error("TypeError", "this operator does not apply to tensors");
    }
    a_ntmp = sp;
    return scalar0(r);
}
/* a op= b into a's own buffer: a is a temporary the compiled program will not read again (NumPy's elision) */
AV a_tensor_binop_into(int op, AV a, AV b) {
    if (!is_t(a) || is_n(b) || TT(a)->dev || TT(a)->base || (TT(a)->dt != DT_F64 && TT(a)->dt != DT_F32) || !(op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV))
        return a_binop(op, a, b);
    ATensor *A = TT(a);
    if (is_num(b)) {
        double v = b.t == T_FLOAT ? b.f : (double)b.i;
        if (A->dt == DT_F64) { double *x = (double *)A->p; int64_t n = A->n;
            switch (op) { case OP_ADD: for (int64_t i = 0; i < n; i++) x[i] += v; break; case OP_SUB: for (int64_t i = 0; i < n; i++) x[i] -= v; break;
                          case OP_MUL: for (int64_t i = 0; i < n; i++) x[i] *= v; break; default: for (int64_t i = 0; i < n; i++) x[i] /= v; break; } }
        else { float *x = (float *)A->p; float f = (float)v; int64_t n = A->n;
            switch (op) { case OP_ADD: for (int64_t i = 0; i < n; i++) x[i] += f; break; case OP_SUB: for (int64_t i = 0; i < n; i++) x[i] -= f; break;
                          case OP_MUL: for (int64_t i = 0; i < n; i++) x[i] *= f; break; default: for (int64_t i = 0; i < n; i++) x[i] /= f; break; } }
        return a;
    }
    if (!is_t(b) || TT(b)->dev || TT(b)->dt != A->dt || TT(b)->n != A->n || TT(b)->nd != A->nd) return a_binop(op, a, b);
    for (int i = 0; i < A->nd; i++) if (TT(b)->sh[i] != A->sh[i]) return a_binop(op, a, b);
    int64_t n = A->n;
    if (A->dt == DT_F64) { double *x = (double *)A->p; const double *y = (const double *)TT(b)->p;
        switch (op) { case OP_ADD: for (int64_t i = 0; i < n; i++) x[i] += y[i]; break; case OP_SUB: for (int64_t i = 0; i < n; i++) x[i] -= y[i]; break;
                      case OP_MUL: for (int64_t i = 0; i < n; i++) x[i] *= y[i]; break; default: for (int64_t i = 0; i < n; i++) x[i] /= y[i]; break; } }
    else { float *x = (float *)A->p; const float *y = (const float *)TT(b)->p;
        switch (op) { case OP_ADD: for (int64_t i = 0; i < n; i++) x[i] += y[i]; break; case OP_SUB: for (int64_t i = 0; i < n; i++) x[i] -= y[i]; break;
                      case OP_MUL: for (int64_t i = 0; i < n; i++) x[i] *= y[i]; break; default: for (int64_t i = 0; i < n; i++) x[i] /= y[i]; break; } }
    return a;
}
AV a_tensor_neg(AV a) {
    if (is_n(a)) { AV v = a_unop(OP_NEG, ND(a)->val); int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, N_NEG, a, A_NONE, A_NONE); a_ntmp = sp; return r; }
    return unary(U_NEG, a);
}
int a_tensor_truthy(AV v) {
    v = val_of(v); v = to_host(v);
    if (!is_t(v)) return a_truthy(v);
    if (TT(v)->n != 1) a_error("ValueError", "the truth of a tensor with more than one element is ambiguous; use any() or all()");
    return t_get(TT(v), 0) != 0;
}
char *a_tensor_text(AV v, int top) {
    if (is_n(v)) { AV x = ND(v)->val; if (is_t(x)) return t_text(x, top); AV s = a_to_str(x); return strdup(((AStr *)s.o)->s); }
    return t_text(v, top);
}
int64_t a_tensor_len(AV v) { v = val_of(v); if (!is_t(v)) a_error("TypeError", "no len() of a number"); if (TT(v)->nd == 0) a_error("TypeError", "len() of a 0-d tensor"); return TT(v)->sh[0]; }
AV a_tensor_getitem(AV v, AV i) {
    if (is_n(v)) { AV r = a_tensor_getitem(ND(v)->val, i); int sp = a_ntmp; A_PUSH(r); AV n = node_new(r, N_INDEX, v, A_NONE, i); a_ntmp = sp; return n; }
    return t_getitem(v, i);
}
void a_tensor_setitem(AV v, AV i, AV x) { if (is_n(v)) a_error("TypeError", "cannot assign into a value being differentiated"); t_setitem(v, i, val_of(x), 0); }
int a_tensor_eq(AV a, AV b) {
    a = val_of(a); b = val_of(b);
    int sp = a_ntmp; a = to_host(a); A_PUSH(a); b = to_host(b); a_ntmp = sp;
    if (!is_t(a) || !is_t(b)) return 0;
    if (TT(a)->n != TT(b)->n || TT(a)->nd != TT(b)->nd) return 0;
    for (int64_t i = 0; i < TT(a)->n; i++) if (t_get(TT(a), i) != t_get(TT(b), i)) return 0;
    return 1;
}
double a_tensor_float(AV v) { v = to_host(val_of(v)); if (is_t(v)) { if (TT(v)->n != 1) a_error("TypeError", "only a one-element tensor converts to a number"); return t_get(TT(v), 0); } return v.t == T_FLOAT ? v.f : (double)v.i; }

/* ---- reductions and shapes, recorded when differentiated */
static AV axis_kw(int n, AV *a, ADict *kw, int pos) { AV ax = kwget(kw, "axis"); if (ax.t == T_NONE && n > pos) ax = a[pos]; if (ax.t == T_NONE) ax = kwget(kw, "dim"); return ax; }
static AV red(int op, int n, AV *a, ADict *kw);
static AV t_reshape_any(AV x, int nd, int64_t *sh);
/* a reduction over several axes, axis=(0, 2): one axis at a time with the axes kept, then dropped */
static AV red_axes(int op, AV x, AV axes, int keep, ADict *kw) {
    AList *l = (AList *)axes.o; int sp = a_ntmp;
    int nd = TT(as_tensor(val_of(x)))->nd, ax[MAXD], k = 0;
    for (int64_t i = 0; i < l->len; i++) { int v = (int)l->v[i].i; if (v < 0) v += nd; if (v < 0 || v >= nd) a_error("ValueError", "axis %d is out of range for %d dimensions", (int)l->v[i].i, nd); ax[k++] = v; }
    AV kd = a_dict(); A_PUSH(kd); a_dict_set((ADict *)kd.o, a_str("keepdims"), a_bool(1));
    AV dd = kwget(kw, "ddof"); if (dd.t != T_NONE) a_dict_set((ADict *)kd.o, a_str("ddof"), dd);
    AV r;
    if (op == R_VAR || op == R_STD) {                         /* mean of the squared deviations over all the axes */
        AV m = red_axes(R_MEAN, x, axes, 1, NULL); A_PUSH(m);
        AV d = a_binop(OP_SUB, x, m); A_PUSH(d);
        AV v = red_axes(R_MEAN, a_binop(OP_MUL, d, d), axes, 1, NULL); A_PUSH(v);
        int64_t cnt = 1; AV xt = as_tensor(val_of(x)); for (int i = 0; i < k; i++) cnt *= TT(xt)->sh[ax[i]];
        int ddof = dd.t == T_INT ? (int)dd.i : 0;
        if (ddof) v = a_binop(OP_MUL, v, a_float((double)cnt / (double)(cnt - ddof)));
        A_PUSH(v);
        r = op == R_STD ? a_binop(OP_POW, v, a_float(0.5)) : v;
    } else {
        if (op != R_SUM && op != R_MEAN && op != R_MAX && op != R_MIN && op != R_PROD && op != R_ANY && op != R_ALL)
            a_error("TypeError", "this reduction takes one axis");
        r = x; A_PUSH(r);
        for (int i = 0; i < k; i++) { AV args[2] = {r, a_int(ax[i])}; r = red(op, 2, args, (ADict *)kd.o); a_tmp[a_ntmp - 1] = r; }
    }
    if (!keep) {
        AV rt = as_tensor(val_of(r)); int64_t sh[MAXD]; int m = 0;
        for (int i = 0; i < TT(rt)->nd; i++) { int drop = 0; for (int j = 0; j < k; j++) if (ax[j] == i) drop = 1; if (!drop) sh[m++] = TT(rt)->sh[i]; }
        A_PUSH(r); r = t_reshape_any(r, m, sh);
        if (m == 0 && !is_n(r)) r = a_float(t_get(TT(as_tensor(r)), 0));
    }
    a_ntmp = sp; return r;
}
static AV t_reshape_any(AV x, int nd, int64_t *sh);
static AV red(int op, int n, AV *a, ADict *kw) {
    AV x = a[0], axis = axis_kw(n, a, kw, 1);
    int keep = a_truthy(kwget(kw, "keepdims")) || a_truthy(kwget(kw, "keepdim"));
    if ((a_is(axis, O_LIST) || a_is(axis, O_TUPLE)) && (is_t(x) || is_n(x))) return red_axes(op, x, axis, keep, kw);
    if (a_is(x, O_LIST) || a_is(x, O_TUPLE)) {
        int has_t = 0; AList *l = (AList *)x.o;
        for (int64_t i = 0; i < l->len; i++) if (is_t(l->v[i]) || is_n(l->v[i])) has_t = 1;
        if (!has_t && op != R_MEAN && op != R_STD && op != R_VAR) return A_NONE;     /* the list built-in decides */
        if (has_t || op == R_MEAN || op == R_STD || op == R_VAR) {
            if (!has_t) x = t_from(x, -1);
            else { AV acc = l->len ? l->v[0] : a_float(0.0); int sp = a_ntmp; A_PUSH(acc);
                if (op == R_SUM || op == R_MEAN) { for (int64_t i = 1; i < l->len; i++) { acc = a_binop(OP_ADD, acc, l->v[i]); a_tmp[sp] = acc; }
                    if (op == R_MEAN) acc = a_binop(OP_DIV, acc, a_float((double)l->len)); a_ntmp = sp; return acc; }
                a_ntmp = sp; x = t_from(x, -1); }
        }
    }
    if (is_n(x)) {
        int nop = op == R_SUM ? N_SUM : op == R_MEAN ? N_MEAN : (op == R_MAX || op == R_MIN) ? N_MAXRED : -1;
        AV v = red(op, n, (AV[]){ND(x)->val, n > 1 ? a[1] : A_NONE}, kw);
        if (nop < 0) return v;
        int sp = a_ntmp; A_PUSH(v);
        AV info = a_list(2, (AV[]){axis, a_int(keep)}); A_PUSH(info);
        AV r = node_new(v, nop, x, A_NONE, info); a_ntmp = sp; return r;
    }
    if (!is_t(x)) {
        if (is_num(x)) return op == R_ARGMAX || op == R_ARGMIN ? a_int(0) : x;
        x = t_from(x, -1);
    }
    int ddof = (int)(kwget(kw, "ddof").t == T_INT ? kwget(kw, "ddof").i : 0);
    return reduce(op, x, axis, keep, ddof);
}
static AV t_reshape_any(AV x, int nd, int64_t *sh) {
    if (is_n(x)) { int64_t sh2[MAXD]; memcpy(sh2, sh, sizeof(int64_t) * (size_t)nd); AV v = t_reshape_any(ND(x)->val, nd, sh2); int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, N_RESHAPE, x, A_NONE, A_NONE); a_ntmp = sp; return r; }
    return reshape(is_t(x) && TT(x)->dt == DT_U8 ? x : as_tensor(x), nd, sh);   /* (codes keep their bytes) */
}
static AV t_permute_any(AV x, int nd, const int *perm) {
    if (is_n(x)) {
        AV v = t_permute_any(ND(x)->val, nd, perm); int sp = a_ntmp; A_PUSH(v);
        AV pl = a_list(0, NULL); A_PUSH(pl); for (int i = 0; i < nd; i++) a_list_append((AList *)pl.o, a_int(perm[i]));
        AV r = node_new(v, N_PERMUTE, x, A_NONE, pl); a_ntmp = sp; return r;
    }
    return permute(x, perm);
}
static AV t_transpose_any(AV x) {
    AV v = as_tensor(val_of(x)); int nd = TT(v)->nd;
    if (nd < 2) return x;
    int perm[MAXD]; for (int i = 0; i < nd; i++) perm[i] = i; perm[nd - 1] = nd - 2; perm[nd - 2] = nd - 1;
    return t_permute_any(is_n(x) ? x : v, nd, perm);
}
static AV t_softmax(AV v, int ax, int logsm) {
    if (on_dev(v)) return d_softmax(v, ax, logsm);
    ATensor *a = TT(v); ax = norm_axis(ax, a->nd);
    int64_t outer = prod(a->sh, ax), len = a->sh[ax], inner = prod(a->sh + ax + 1, a->nd - ax - 1);
    ATensor *o = t_like(a, a->dt == DT_F32 ? DT_F32 : DT_F64);
    for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < inner; q++) {
        int64_t base = p * len * inner + q; double m = -INFINITY, s = 0;
        for (int64_t k = 0; k < len; k++) { double x = t_get(a, base + k * inner); if (x > m) m = x; }
        if (a->dt == DT_F64 && inner == 1) {
            const double *x = (const double *)a->p + base; double *y = (double *)o->p + base;
            for (int64_t k = 0; k < len; k++) { y[k] = vexp(x[k] - m); s += y[k]; }
            if (logsm) { double ls = log(s); for (int64_t k = 0; k < len; k++) y[k] = x[k] - m - ls; }
            else { double inv = 1.0 / s; for (int64_t k = 0; k < len; k++) y[k] *= inv; }
            continue;
        }
        for (int64_t k = 0; k < len; k++) s += exp(t_get(a, base + k * inner) - m);
        double ls = log(s);
        for (int64_t k = 0; k < len; k++) { double x = t_get(a, base + k * inner) - m; t_set(o, base + k * inner, logsm ? x - ls : exp(x - ls)); }
    }
    return a_obj(o);
}
static AV softmax_any(AV x, int ax, int logsm) {
    if (is_n(x)) { AV v = softmax_any(ND(x)->val, ax, logsm); int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, logsm ? N_LOGSOFTMAX : N_SOFTMAX, x, A_NONE, a_int(ax)); a_ntmp = sp; return r; }
    return t_softmax(as_tensor(x), ax, logsm);
}

/* ================================================================== the built-in functions */
#define BI(name) static A_CC AV name(int n, AV *a, ADict *kw, AV self)
#define UNUSED (void)n; (void)a; (void)kw; (void)self
static AV cast_any(AV x, int dt) {     /* a copy in another dtype; a recorded value stays differentiable (as apsi run) */
    if (is_n(x)) { AV v = cast_any(ND(x)->val, dt); int sp = a_ntmp; A_PUSH(v); AV r = node_new(v, N_RESHAPE, x, A_NONE, A_NONE); a_ntmp = sp; return r; }
    if (is_t(x)) return tcopy(TT(x), dt);
    return t_from(x, dt);
}
BI(tb_tensor) { (void)self; if (!n) a_error("TypeError", "tensor() needs a value"); return cast_any(a[0], dt_from_name(n > 1 ? a[1] : kwget(kw, "dtype"))); }
static AV filled(int n, AV *a, ADict *kw, double v) { int64_t sh[MAXD]; int nd = shape_args(n, a, sh); int dt = dt_from_name(kwget(kw, "dtype")); ATensor *t = t_zeros(dt < 0 ? DT_F64 : dt, nd, sh); if (v != 0) for (int64_t i = 0; i < t->n; i++) t_set(t, i, v); return a_obj(t); }
BI(tb_zeros) { (void)self; return filled(n, a, kw, 0.0); }
BI(tb_ones) { (void)self; return filled(n, a, kw, 1.0); }
BI(tb_full) { UNUSED; if (n > 1 && a_is(a[1], O_QTY)) { AV b2[2] = {a[0], a_float(((AQty *)a[1].o)->v)}; AV r = tb_full(2, b2, kw, self); int sp = a_ntmp; A_PUSH(r); r = a_qty_make(r, ((AQty *)a[1].o)->dim); a_ntmp = sp; return r; }
    int64_t sh[MAXD]; int nd = shape_args(1, a, sh); if (!(a_is(a[0], O_LIST) || a_is(a[0], O_TUPLE))) { nd = 1; sh[0] = a[0].i; } ATensor *t = t_new(a[1].t == T_INT ? DT_I64 : a[1].t == T_BOOL ? DT_BOOL : DT_F64, nd, sh); double v = a[1].t == T_FLOAT ? a[1].f : (double)a[1].i; for (int64_t i = 0; i < t->n; i++) t_set(t, i, v); return a_obj(t); }
BI(tb_zeros_like) { UNUSED; AV x = as_tensor(val_of(a[0])); return a_obj(t_like(TT(x), TT(x)->dt)); }
BI(tb_ones_like) { UNUSED; AV x = as_tensor(val_of(a[0])); ATensor *t = t_like(TT(x), TT(x)->dt); for (int64_t i = 0; i < t->n; i++) t_set(t, i, 1); return a_obj(t); }
BI(tb_eye) { UNUSED; int64_t sh[2] = {a[0].i, n > 1 ? a[1].i : a[0].i}; ATensor *t = t_zeros(DT_F64, 2, sh); for (int64_t i = 0; i < sh[0] && i < sh[1]; i++) t_set(t, i * sh[1] + i, 1); return a_obj(t); }
static AV with_dim_of(AV v, AV like) { return a_is(like, O_QTY) ? a_qty_make(v, ((AQty *)(like).o)->dim) : v; }
static AV plain_num(AV v) { return a_is(v, O_QTY) ? a_float(((AQty *)(v).o)->v) : v; }
BI(tb_arange) {
    UNUSED;
    for (int i = 0; i < n && i < 3; i++) if (a_is(a[i], O_QTY)) {   /* quantities: the unit of the ends */
        AV b[3]; AV unit = a[i];
        for (int j = 0; j < n && j < 3; j++) b[j] = plain_num(a[j]);
        return with_dim_of(tb_arange(n < 3 ? n : 3, b, kw, self), unit);
    }
    AV start = n > 1 ? a[0] : a_int(0), stop = n > 1 ? a[1] : a[0], step = n > 2 ? a[2] : a_int(1);
    int isint = start.t == T_INT && stop.t == T_INT && step.t == T_INT;
    double s0 = start.t == T_FLOAT ? start.f : (double)start.i, s1 = stop.t == T_FLOAT ? stop.f : (double)stop.i, st = step.t == T_FLOAT ? step.f : (double)step.i;
    if (st == 0) a_error("ValueError", "arange step must not be zero");
    int64_t cnt = (int64_t)ceil((s1 - s0) / st); if (cnt < 0) cnt = 0;
    ATensor *t = t_new(isint ? DT_I64 : DT_F64, 1, &cnt);
    for (int64_t i = 0; i < cnt; i++) t_set(t, i, s0 + (double)i * st);
    return a_obj(t);
}
BI(tb_linspace) {
    UNUSED;
    if (a_is(a[0], O_QTY) || a_is(a[1], O_QTY)) {           /* quantities: the same unit at both ends */
        AV unit = a_is(a[0], O_QTY) ? a[0] : a[1];
        AV b[3] = {plain_num(a[0]), plain_num(a[1]), n > 2 ? a[2] : A_NONE};
        if (a_is(a[0], O_QTY) && a_is(a[1], O_QTY) && memcmp(((AQty *)(a[0]).o)->dim, ((AQty *)(a[1]).o)->dim, sizeof(((AQty *)(a[0]).o)->dim)))
            a_error("UnitError", "linspace(): both ends need the same unit");
        return with_dim_of(tb_linspace(n > 2 ? 3 : 2, b, kw, self), unit);
    }
    double s0 = a_tensor_float(a[0]), s1 = a_tensor_float(a[1]); int64_t cnt = n > 2 ? a[2].i : kwget(kw, "n").t == T_INT ? kwget(kw, "n").i : 50;
    ATensor *t = t_new(DT_F64, 1, &cnt);
    for (int64_t i = 0; i < cnt; i++) t_set(t, i, cnt == 1 ? s0 : s0 + (s1 - s0) * (double)i / (double)(cnt - 1));
    if (cnt > 1) t_set(t, cnt - 1, s1);
    return a_obj(t);
}
static AV t_random(int kind, int n, AV *a, AV lo, AV hi) {
    int64_t sh[MAXD]; int nd = shape_args(n, a, sh);
    ATensor *t = t_new(kind == 2 ? DT_I64 : DT_F64, nd, sh);
    for (int64_t i = 0; i < t->n; i++) {
        if (kind == 0) t_set(t, i, a_rand_f());
        else if (kind == 1) t_set(t, i, a_rand_n());
        else ((int64_t *)t->p)[i] = a_rand_int(lo.i, hi.i);
    }
    return a_obj(t);
}
BI(tb_shape) {
    UNUSED; AV x = val_of(a[0]);
    if (a_is(x, O_LIST) || a_is(x, O_TUPLE)) x = t_from(x, -1);
    if (!is_t(x)) return a_tuple(0, NULL);
    AV items[MAXD]; for (int i = 0; i < TT(x)->nd; i++) items[i] = a_int(TT(x)->sh[i]);
    return a_tuple(TT(x)->nd, items);
}
BI(tb_ndim) { UNUSED; AV x = val_of(a[0]); return a_int(is_t(x) ? TT(x)->nd : 0); }
BI(tb_reshape) {
    (void)self; int64_t sh[MAXD]; int nd = shape_args(n - 1, a + 1, sh); (void)kw;
    return t_reshape_any(a[0], nd, sh);
}
BI(tb_flatten) { UNUSED; AV x = as_tensor(val_of(a[0])); int64_t sh[1] = {TT(x)->n}; return t_reshape_any(is_n(a[0]) ? a[0] : x, 1, sh); }
BI(tb_transpose) {
    (void)self; (void)kw;
    if (n > 1 && a[1].t != T_NONE) { AV x = as_tensor(val_of(a[0])); int perm[MAXD]; AList *l = (AList *)a[1].o; for (int64_t i = 0; i < l->len; i++) perm[i] = (int)norm_axis((int)l->v[i].i, TT(x)->nd); return t_permute_any(is_n(a[0]) ? a[0] : x, TT(x)->nd, perm); }
    AV x = is_n(a[0]) ? a[0] : as_tensor(a[0]);
    AV v = val_of(x); int nd = TT(v)->nd; if (nd < 2) return x;
    int perm[MAXD]; for (int i = 0; i < nd; i++) perm[i] = nd - 1 - i;   /* NumPy's transpose: every axis reversed */
    return t_permute_any(x, nd, perm);
}
BI(tb_permute) {
    (void)self; (void)kw; AV x = is_n(a[0]) ? a[0] : as_tensor(a[0]); AV v = val_of(x); int nd = TT(v)->nd; int perm[MAXD];
    if (n == 2 && (a_is(a[1], O_LIST) || a_is(a[1], O_TUPLE))) { AList *l = (AList *)a[1].o; for (int64_t i = 0; i < l->len; i++) perm[i] = norm_axis((int)l->v[i].i, nd); }
    else for (int i = 1; i < n; i++) perm[i - 1] = norm_axis((int)a[i].i, nd);
    return t_permute_any(x, nd, perm);
}
BI(tb_swapaxes) {
    UNUSED; AV x = is_n(a[0]) ? a[0] : as_tensor(a[0]); AV v = val_of(x); int nd = TT(v)->nd; int perm[MAXD];
    for (int i = 0; i < nd; i++) perm[i] = i;
    int p = norm_axis((int)a[1].i, nd), q = norm_axis((int)a[2].i, nd); perm[p] = q; perm[q] = p;
    return t_permute_any(x, nd, perm);
}
BI(tb_unsqueeze) {
    UNUSED; AV v = as_tensor(val_of(a[0])); int nd = TT(v)->nd; int ax = (int)a[1].i; if (ax < 0) ax += nd + 1;
    int64_t sh[MAXD]; for (int i = 0, j = 0; i <= nd; i++) sh[i] = i == ax ? 1 : TT(v)->sh[j++];
    return t_reshape_any(is_n(a[0]) ? a[0] : v, nd + 1, sh);
}
BI(tb_squeeze) {
    (void)self; AV v = as_tensor(val_of(a[0])); AV ax = axis_kw(n, a, kw, 1); int nd = TT(v)->nd; int64_t sh[MAXD]; int k = 0;
    int axi = ax.t == T_NONE ? -1 : norm_axis((int)ax.i, nd);
    for (int i = 0; i < nd; i++) if (!(TT(v)->sh[i] == 1 && (axi < 0 || axi == i))) sh[k++] = TT(v)->sh[i];
    return t_reshape_any(is_n(a[0]) ? a[0] : v, k, sh);
}
static AV join(int n, AV *a, ADict *kw, int stack);
static AV join(int n, AV *a, ADict *kw, int stack) {
    AV items = a[0]; AV ax = axis_kw(n, a, kw, 1); int axi = ax.t == T_NONE ? 0 : (int)ax.i;
    AList *l = (AList *)items.o; int any_node = 0;
    for (int64_t i = 0; i < l->len; i++) if (is_n(l->v[i])) any_node = 1;
    if (!any_node) return t_concat(items, axi, stack);
    int sp = a_ntmp;
    int L = -1, mixed = 0;
    for (int64_t i = 0; i < l->len; i++) if (is_n(l->v[i])) { if (L >= 0 && lvl_of(l->v[i]) != L) mixed = 1; if (lvl_of(l->v[i]) > L) L = lvl_of(l->v[i]); }
    if (mixed) {
        AV lifted = a_list(l->len, l->v); A_PUSH(lifted);
        for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = lift(l->v[i], L); A_WB(lifted.o, a_wv_); ((AList *)lifted.o)->v[i] = a_wv_; }
        items = lifted; l = (AList *)items.o;
    }
    AV vals = a_list(l->len, l->v); A_PUSH(vals);
    for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = val_of(l->v[i]); A_WB(vals.o, a_wv_); ((AList *)vals.o)->v[i] = a_wv_; }
    AV v = join(2, (AV[]){vals, a_int(axi)}, NULL, stack); A_PUSH(v);
    AV keep = a_list(l->len, l->v); A_PUSH(keep);
    AV r = node_new(v, stack ? N_STACK : N_CONCAT, keep, A_NONE, a_int(axi)); a_ntmp = sp; return r;
}
BI(tb_concat) { (void)self; return join(n, a, kw, 0); }
BI(tb_stack) { (void)self; return join(n, a, kw, 1); }
BI(tb_matmul) { UNUSED; return a_tensor_binop(OP_MATMUL, a[0], a[1]); }
static A_CC AV tb_dot_h(int n, AV *a, ADict *kw, AV self);
BI(tb_dot) {
    int any = 0; for (int i = 0; i < n && i < 3; i++) if (on_dev(val_of(a[i]))) any = 1;
    if (!any || is_n(a[0])) return tb_dot_h(n, a, kw, self);
    int sp = a_ntmp; AV h[8]; for (int i = 0; i < n && i < 8; i++) { h[i] = on_dev(val_of(a[i])) ? to_host(val_of(a[i])) : a[i]; A_PUSH(h[i]); }
    AV r = tb_dot_h(n, h, kw, self); if (is_t(r)) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
static A_CC AV tb_dot_h(int n, AV *a, ADict *kw, AV self) {
    UNUSED;
    AV x = val_of(a[0]), y = val_of(a[1]);
    if (is_t(x) && is_t(y) && TT(x)->nd == 1 && TT(y)->nd == 1 && !is_n(a[0]) && !is_n(a[1])) {
        if (TT(x)->n != TT(y)->n) a_error("ValueError", "dot: lengths differ");
        double s = 0; for (int64_t i = 0; i < TT(x)->n; i++) s += t_get(TT(x), i) * t_get(TT(y), i); return a_float(s);
    }
    if (a_is(x, O_LIST)) { AV tx = t_from(x, -1); int sp = a_ntmp; A_PUSH(tx); AV ty = as_tensor(y); A_PUSH(ty); AV r = matmul(tx, ty); a_ntmp = sp; return r; }
    return a_tensor_binop(OP_MATMUL, a[0], a[1]);
}
BI(tb_outer) {
    UNUSED; AV x = as_tensor(val_of(a[0])), y; int sp = a_ntmp; A_PUSH(x); y = as_tensor(val_of(a[1])); A_PUSH(y);
    int64_t s1[2] = {TT(x)->n, 1}, s2[2] = {1, TT(y)->n};
    AV x2 = t_reshape_any(is_n(a[0]) ? a[0] : x, 2, s1); A_PUSH(x2);
    AV y2 = t_reshape_any(is_n(a[1]) ? a[1] : y, 2, s2); A_PUSH(y2);
    AV r = a_binop(OP_MUL, x2, y2); a_ntmp = sp; return r;
}
BI(tb_softmax) { (void)self; AV ax = axis_kw(n, a, kw, 1); return softmax_any(a[0], ax.t == T_NONE ? -1 : (int)ax.i, 0); }
BI(tb_log_softmax) { (void)self; AV ax = axis_kw(n, a, kw, 1); return softmax_any(a[0], ax.t == T_NONE ? -1 : (int)ax.i, 1); }
BI(tb_mean) { (void)self; return red(R_MEAN, n, a, kw); }
BI(tb_prod) { (void)self; AV r = red(R_PROD, n, a, kw); if (r.t != T_NONE) return r; AV acc = a_int(1), it = a_iter(a[0]), x; int sp = a_ntmp; A_PUSH(it); A_PUSH(acc); while (a_next(it, &x)) { acc = a_binop(OP_MUL, acc, x); a_tmp[sp + 1] = acc; } a_ntmp = sp; return acc; }
BI(tb_std) { (void)self; return red(R_STD, n, a, kw); }
BI(tb_var) { (void)self; return red(R_VAR, n, a, kw); }
BI(tb_argmax) { (void)self; return red(R_ARGMAX, n, a, kw); }
BI(tb_argmin) { (void)self; return red(R_ARGMIN, n, a, kw); }
BI(tb_norm) {
    (void)self; AV x = a[0];
    int sp = a_ntmp; AV sq = a_binop(OP_MUL, x, x); A_PUSH(sq);
    AV s = red(R_SUM, n, (AV[]){sq, n > 1 ? a[1] : A_NONE}, kw); A_PUSH(s);
    AV r = a_tensor_unary(U_SQRT, s); a_ntmp = sp; return r;
}
BI(tb_logsumexp) {
    (void)self; AV x = a[0];
    if (is_n(x)) {   /* log(sum(exp(x - m))) + m, with m held constant */
        AV ax = axis_kw(n, a, kw, 1); int sp = a_ntmp;
        AV m = reduce(R_MAX, as_tensor(ND(x)->val), ax, 1, 0); A_PUSH(m);
        AV d = a_binop(OP_SUB, x, m); A_PUSH(d);
        AV e = a_tensor_unary(U_EXP, d); A_PUSH(e);
        AV s = red(R_SUM, 2, (AV[]){e, ax}, NULL); A_PUSH(s);
        AV l = a_tensor_unary(U_LOG, s); A_PUSH(l);
        AV m2 = ax.t == T_NONE ? a_float(t_get(TT(m), 0)) : reshape(m, TT(val_of(l))->nd, TT(val_of(l))->sh); A_PUSH(m2);
        AV r = a_binop(OP_ADD, l, m2); a_ntmp = sp; return r;
    }
    if (a_is(x, O_LIST)) x = t_from(x, -1);
    return reduce(R_LOGSUMEXP, x, axis_kw(n, a, kw, 1), 0, 0);
}
static A_CC AV tb_cumsum_h(int n, AV *a, ADict *kw, AV self);
/* ================================================================== physics-informed networks: a whole network
   in Taylor mode. __taylor_mlp(x [N, d], [W0, b0, W1, b1, ...], act) is Y [1 + 2d, N, m]: the outputs u, then
   their first derivatives along each input axis, then the second ones (d2u/dx_k^2, no mixed ones), for a network
   of linear layers with act between them. Forward and backward are a few matrix products over all 1 + 2d stacks
   at once and one pass over the elements per layer, in float64 (float32 weights give a float32 Y); the gradient
   reaches every W and b. One differentiation only (the gradient of the training loss), not grad of grad. */
enum { TA_TANH, TA_SIN, TA_COS, TA_SIGMOID, TA_SOFTPLUS, TA_SILU, TA_LINEAR };
static int taylor_act(AV name) {
    static const char *nm[] = {"tanh", "sin", "cos", "sigmoid", "softplus", "silu", "linear"};
    if (name.t == T_OBJ && name.o->kind == O_STR) {
        const char *s = ((AStr *)name.o)->s;
        for (int i = 0; i < 7; i++) if (!strcmp(s, nm[i])) return i;
        if (!strcmp(s, "swish")) return TA_SILU;
        if (!strcmp(s, "identity")) return TA_LINEAR;
    }
    a_error("ValueError", "__taylor_mlp: activation tanh, sin, cos, sigmoid, softplus, silu or linear");
    return 0;
}
static inline void taylor_f(int act, double z, double *f) {     /* f, f', f'', f''' at z */
    switch (act) {
    case TA_TANH: { double t = tanh(z), f1 = 1 - t * t, f2 = -2 * t * f1; f[0] = t; f[1] = f1; f[2] = f2; f[3] = -2 * (f1 * f1 + t * f2); break; }
    case TA_SIN: { double sn = sin(z), c = cos(z); f[0] = sn; f[1] = c; f[2] = -sn; f[3] = -c; break; }
    case TA_COS: { double sn = sin(z), c = cos(z); f[0] = c; f[1] = -sn; f[2] = -c; f[3] = sn; break; }
    case TA_SIGMOID: { double sg = 1 / (1 + exp(-z)), f1 = sg * (1 - sg), f2 = f1 * (1 - 2 * sg); f[0] = sg; f[1] = f1; f[2] = f2; f[3] = f2 * (1 - 2 * sg) - 2 * f1 * f1; break; }
    case TA_SOFTPLUS: { double sg = 1 / (1 + exp(-z)), f2 = sg * (1 - sg); f[0] = (z > 0 ? z : 0) + log1p(exp(-fabs(z))); f[1] = sg; f[2] = f2; f[3] = f2 * (1 - 2 * sg); break; }
    case TA_SILU: { double sg = 1 / (1 + exp(-z)), s1 = sg * (1 - sg), s2 = s1 * (1 - 2 * sg), s3 = s2 * (1 - 2 * sg) - 2 * s1 * s1;
        f[0] = z * sg; f[1] = sg + z * s1; f[2] = 2 * s1 + z * s2; f[3] = 3 * s2 + z * s3; break; }
    default: f[0] = z; f[1] = 1; f[2] = 0; f[3] = 0; break;
    }
}
static AV taylor_f64(AV v, const char *what) {          /* a contiguous float64 copy of a tensor's value */
    AV t = as_tensor(deepval(v));
    if (!is_t(t) || TT(t)->dev) a_error("TypeError", "__taylor_mlp: %s must be a tensor on the processor", what);
    return tcopy(TT(t), DT_F64);
}
BI(tb_taylor_mlp) {
    (void)self; (void)kw;
    if (n < 3 || !(a[1].t == T_OBJ && a[1].o->kind == O_LIST)) a_error("TypeError", "__taylor_mlp(x, [W0, b0, W1, b1, ...], act)");
    int sp = a_ntmp;
    AList *pl = (AList *)a[1].o; int64_t L = pl->len / 2; int act = taylor_act(a[2]);
    if (L < 1 || pl->len % 2) a_error("ValueError", "__taylor_mlp: the weights and biases of each layer, in turn");
    if (L > 64) a_error("ValueError", "__taylor_mlp: at most 64 layers");
    AV xv = taylor_f64(a[0], "x"); A_PUSH(xv);
    ATensor *X = TT(xv);
    /* x [N, d]: the derivatives along each of its d axes; or a stack [1 + 2D, N, w] made already (the values, their
       derivatives along D directions, the second ones), as Fourier features or pair directions give */
    if (X->nd != 2 && !(X->nd == 3 && X->sh[0] % 2 == 1)) a_error("ValueError", "__taylor_mlp: x must be [N, d] or a stack [1 + 2D, N, w]");
    int stacked = X->nd == 3;
    int64_t N = stacked ? X->sh[1] : X->sh[0], w0 = stacked ? X->sh[2] : X->sh[1];
    int64_t d = stacked ? (X->sh[0] - 1) / 2 : w0, S = 1 + 2 * d, Ns = S * N;
    int64_t size[65];
    size[0] = w0; int f32 = 0; int64_t total = 0;
    for (int64_t l = 0; l < L; l++) {                  /* the shapes, and the room for what backward needs */
        AV w = deepval(pl->v[2 * l]), b = deepval(pl->v[2 * l + 1]);
        if (!is_t(w) || TT(w)->nd != 2 || TT(w)->sh[0] != size[l])
            a_error("ValueError", "__taylor_mlp: layer %lld: W must be [%lld, out]", (long long)l, (long long)size[l]);
        size[l + 1] = TT(w)->sh[1];
        if (is_t(b) && TT(b)->n != size[l + 1])
            a_error("ValueError", "__taylor_mlp: layer %lld: b must have %lld values", (long long)l, (long long)size[l + 1]);
        if (l == 0) f32 = TT(w)->dt == DT_F32;
        total += size[l] * size[l + 1] + Ns * size[l] + Ns * size[l + 1] + (l ? 3 * N * size[l] : 0);
        /* W, the input stack S, the sums Z, and the derivatives 1-3 of act at the layer's input sums (backward) */
    }
    int64_t tsh[1] = {total}; ATensor *keep = t_new(DT_F64, 1, tsh); AV kv = a_obj(keep); A_PUSH(kv);
    double *at = (double *)keep->p;
    double *Sl = at + size[0] * size[1];                                     /* S_0: x, the unit directions, 0 */
    if (stacked) memcpy(Sl, X->p, sizeof(double) * (size_t)(Ns * w0));
    else {
        for (int64_t q = 0; q < N * d; q++) Sl[q] = ((const double *)X->p)[q];
        for (int64_t k = 0; k < d; k++) for (int64_t q = 0; q < N; q++) for (int64_t j = 0; j < d; j++) {
            Sl[((1 + k) * N + q) * d + j] = j == k; Sl[((1 + d + k) * N + q) * d + j] = 0; }
    }
    double *Z = NULL;
    for (int64_t l = 0; l < L; l++) {
        int64_t H = size[l], O = size[l + 1];
        double *W = at; Sl = at + H * O; Z = Sl + Ns * H;
        if (l > 0) {                                                         /* S_l from the previous sums */
            double *F = W - 3 * N * H, *Zp = F - Ns * H;
            for (int64_t q = 0; q < N; q++) for (int64_t j = 0; j < H; j++) {
                double f[4]; taylor_f(act, Zp[q * H + j], f);
                F[3 * (q * H + j)] = f[1]; F[3 * (q * H + j) + 1] = f[2]; F[3 * (q * H + j) + 2] = f[3];
                Sl[q * H + j] = f[0];
                for (int64_t k = 0; k < d; k++) {
                    double dz = Zp[((1 + k) * N + q) * H + j], d2z = Zp[((1 + d + k) * N + q) * H + j];
                    Sl[((1 + k) * N + q) * H + j] = f[1] * dz;
                    Sl[((1 + d + k) * N + q) * H + j] = f[2] * dz * dz + f[1] * d2z;
                }
            }
        }
        AV wv = taylor_f64(pl->v[2 * l], "W"); memcpy(W, TT(wv)->p, sizeof(double) * (size_t)(H * O));
        a_gemm_ex_d(0, 0, Ns, O, H, Sl, H, W, O, Z, O, 0, 1);
        AV bd = deepval(pl->v[2 * l + 1]);
        if (is_t(bd)) {
            AV bv = taylor_f64(bd, "b"); const double *bb = (const double *)TT(bv)->p;
            for (int64_t q = 0; q < N; q++) for (int64_t j = 0; j < O; j++) Z[q * O + j] += bb[j];
        } else if (is_num(bd)) {
            double bb = bd.t == T_FLOAT ? bd.f : (double)bd.i;
            for (int64_t q = 0; q < N * O; q++) Z[q] += bb;
        }
        at = Z + Ns * O + (l + 1 < L ? 3 * N * O : 0);
    }
    int64_t m = size[L], ysh[3] = {S, N, m};
    ATensor *Y = t_new(f32 ? DT_F32 : DT_F64, 3, ysh);
    if (f32) for (int64_t i = 0; i < Ns * m; i++) ((float *)Y->p)[i] = (float)Z[i];
    else memcpy(Y->p, Z, sizeof(double) * (size_t)(Ns * m));
    AV yv = a_obj(Y); A_PUSH(yv);
    int any = 0; for (int64_t i = 0; i < pl->len; i++) if (is_n(pl->v[i])) any = 1;
    if (!any) { a_ntmp = sp; return yv; }
    AV ctx = a_list(0, NULL); A_PUSH(ctx);
    a_list_append((AList *)ctx.o, kv); a_list_append((AList *)ctx.o, a_int(act)); a_list_append((AList *)ctx.o, a_int(N));
    a_list_append((AList *)ctx.o, a_int(d));
    AV pc = a_list(pl->len, pl->v); A_PUSH(pc);                             /* (the list as it is now) */
    AV r = node_new(yv, N_TAYLOR, pc, A_NONE, ctx);
    a_ntmp = sp; return r;
}
static void taylor_backward(ANode *nd, AV g) {
    if (is_n(g)) a_error("NotImplementedError", "a second derivative through pinn's fused network (__taylor_mlp): use the processor path with grad of grad");
    int sp = a_ntmp;
    AList *pl = (AList *)nd->a.o, *cx = (AList *)nd->x.o;
    double *buf = (double *)TT(cx->v[0])->p; int64_t N = cx->v[2].i, d = cx->v[3].i;
    int64_t L = pl->len / 2, S = 1 + 2 * d, Ns = S * N, size[65], off[65];
    size[0] = TT(deepval(pl->v[0]))->sh[0]; off[0] = 0;
    for (int64_t l = 0; l < L; l++) {
        size[l + 1] = TT(deepval(pl->v[2 * l]))->sh[1];
        off[l + 1] = off[l] + size[l] * size[l + 1] + Ns * size[l] + Ns * size[l + 1] + (l + 1 < L ? 3 * N * size[l + 1] : 0);
    }
    AV gv = taylor_f64(g, "the gradient"); A_PUSH(gv);
    int64_t maxw = 0; for (int64_t l = 0; l <= L; l++) if (size[l] > maxw) maxw = size[l];
    double *G = (double *)malloc(sizeof(double) * (size_t)(Ns * maxw)), *GS = (double *)malloc(sizeof(double) * (size_t)(Ns * maxw));
    if (!G || !GS) a_error("MemoryError", "__taylor_mlp: no memory for the gradient");
    memcpy(G, TT(gv)->p, sizeof(double) * (size_t)(Ns * size[L]));
    for (int64_t l = L - 1; l >= 0; l--) {
        int64_t H = size[l], O = size[l + 1];
        double *W = buf + off[l], *Sl = W + H * O;
        AV wn = pl->v[2 * l], bn = pl->v[2 * l + 1];
        if (is_n(wn)) {                                                      /* dW = S^T G */
            ATensor *WT = TT(deepval(wn)); int64_t sh[2] = {H, O};
            ATensor *gw = t_new(DT_F64, 2, sh); AV gwv = a_obj(gw); A_PUSH(gwv);
            a_gemm_ex_d(1, 0, H, O, Ns, Sl, H, G, O, (double *)gw->p, O, 0, 1);
            if (WT->dt == DT_F32) { gwv = tcopy(gw, DT_F32); A_PUSH(gwv); }
            acc_grad(wn, gwv);
        }
        if (is_n(bn)) {                                                      /* db: the column sums of G's values */
            AV bd = deepval(bn); int64_t sh[1] = {O};
            ATensor *gb = t_zeros(DT_F64, 1, sh); AV gbv = a_obj(gb); A_PUSH(gbv);
            double *o = (double *)gb->p;
            for (int64_t q = 0; q < N; q++) for (int64_t j = 0; j < O; j++) o[j] += G[q * O + j];
            if (!is_t(bd)) { double t = 0; for (int64_t j = 0; j < O; j++) t += o[j]; gbv = a_float(t); }
            else {
                if (TT(bd)->dt == DT_F32) { gbv = tcopy(gb, DT_F32); A_PUSH(gbv); }
                if (TT(bd)->nd != 1) { gbv = t_reshape_any(gbv, TT(bd)->nd, TT(bd)->sh); A_PUSH(gbv); }
            }
            acc_grad(bn, gbv);
        }
        if (l == 0) break;
        a_gemm_ex_d(0, 1, Ns, H, O, G, O, W, O, GS, H, 0, 1);              /* through the layer: G W^T */
        double *F = W - 3 * N * H, *Zp = F - Ns * H;                        /* the previous sums, H wide */
        for (int64_t q = 0; q < N; q++) for (int64_t j = 0; j < H; j++) {
            const double *f = F + 3 * (q * H + j) - 1;                       /* f[1], f[2], f[3] as forward made them */
            double gz = GS[q * H + j] * f[1];
            for (int64_t k = 0; k < d; k++) {
                int64_t i1 = ((1 + k) * N + q) * H + j, i2 = ((1 + d + k) * N + q) * H + j;
                double dz = Zp[i1], d2z = Zp[i2], gdh = GS[i1], gd2h = GS[i2];
                gz += gdh * f[2] * dz + gd2h * (f[3] * dz * dz + f[2] * d2z);
                G[i1] = gdh * f[1] + gd2h * 2 * f[2] * dz;
                G[i2] = gd2h * f[1];
            }
            G[q * H + j] = gz;
        }
    }
    free(G); free(GS);
    a_ntmp = sp;
}
/* segment_sum(data, ids, n): out[k] = the sum of the rows data[i] with ids[i] == k (differentiable) */
static AV seg_sum_any(AV data, AV ids, int64_t n) {
    if (is_n(data)) {
        AV v = seg_sum_any(ND(data)->val, ids, n); int sp = a_ntmp; A_PUSH(v);
        AV r = node_new(v, N_SEGSUM, data, A_NONE, ids); a_ntmp = sp; return r;
    }
    AV d = as_tensor(data); ATensor *D = TT(d);
    if (D->nd < 1) a_error("ValueError", "segment_sum: the data needs at least one axis");
    int64_t sh[MAXD]; sh[0] = n; for (int i = 1; i < D->nd; i++) sh[i] = D->sh[i];
    AV z = a_obj(t_zeros(D->dt == DT_F32 ? DT_F32 : DT_F64, D->nd, sh)); int sp = a_ntmp; A_PUSH(z);
    if (D->sh[0]) t_setitem(z, ids, d, 1);
    a_ntmp = sp; return z;
}
BI(tb_segment_sum) {
    (void)self; (void)kw; if (n < 3) a_error("TypeError", "segment_sum(data, ids, n)");
    AV ids = a[1]; if (!is_t(ids)) ids = t_from(ids, DT_I64);
    return seg_sum_any(a[0], ids, a[2].i);
}
BI(tb_cumsum) {
    int any = 0; for (int i = 0; i < n && i < 3; i++) if (on_dev(val_of(a[i]))) any = 1;
    if (!any || is_n(a[0])) return tb_cumsum_h(n, a, kw, self);
    int sp = a_ntmp; AV h[8]; for (int i = 0; i < n && i < 8; i++) { h[i] = on_dev(val_of(a[i])) ? to_host(val_of(a[i])) : a[i]; A_PUSH(h[i]); }
    AV r = tb_cumsum_h(n, h, kw, self); if (is_t(r)) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
static A_CC AV tb_cumsum_h(int n, AV *a, ADict *kw, AV self) {
    UNUSED; AV x = as_tensor(val_of(a[0])); ATensor *t = TT(x);
    AV axv = n > 1 ? a[1] : kwget(kw, "axis");
    if (axv.t == T_NONE) { int64_t cnt = t->n; ATensor *o = t_new(t->dt == DT_BOOL ? DT_I64 : t->dt, 1, &cnt); double s = 0; for (int64_t i = 0; i < t->n; i++) { s += t_get(t, i); t_set(o, i, s); } return a_obj(o); }
    int ax = norm_axis((int)axv.i, t->nd); int64_t outer = prod(t->sh, ax), len = t->sh[ax], inner = prod(t->sh + ax + 1, t->nd - ax - 1);
    ATensor *o = t_like(t, t->dt == DT_BOOL ? DT_I64 : t->dt);
    for (int64_t p = 0; p < outer; p++) for (int64_t q = 0; q < inner; q++) { double s = 0; for (int64_t k = 0; k < len; k++) { int64_t i = p * len * inner + k * inner + q; s += t_get(t, i); t_set(o, i, s); } }
    return a_obj(o);
}
BI(tb_where) { UNUSED; return a_tensor_where(a[0], a[1], a[2]); }
static A_CC AV tb_clip_h(int n, AV *a, ADict *kw, AV self);
BI(tb_clip) {
    int any = 0; for (int i = 0; i < n && i < 3; i++) if (on_dev(val_of(a[i]))) any = 1;
    if (!any || is_n(a[0])) return tb_clip_h(n, a, kw, self);
    int sp = a_ntmp; AV h[8]; for (int i = 0; i < n && i < 8; i++) { h[i] = on_dev(val_of(a[i])) ? to_host(val_of(a[i])) : a[i]; A_PUSH(h[i]); }
    AV r = tb_clip_h(n, h, kw, self); if (is_t(r)) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
static A_CC AV tb_clip_h(int n, AV *a, ADict *kw, AV self) {
    UNUSED; AV x = a[0];
    int sp = a_ntmp;
    AV lo = a[1], hi = a[2];
    if (is_n(x)) {
        AV r = x;
        if (lo.t != T_NONE) { AV c = a_tensor_cmp(OP_LT, r, lo); A_PUSH(c); r = a_tensor_where(c, lo, r); A_PUSH(r); }
        if (hi.t != T_NONE) { AV c = a_tensor_cmp(OP_GT, r, hi); A_PUSH(c); r = a_tensor_where(c, hi, r); }
        a_ntmp = sp; return r;
    }
    if (!is_t(x)) { if (is_num(x)) { double v = x.t == T_FLOAT ? x.f : (double)x.i; if (lo.t != T_NONE && v < a_tensor_float(lo)) return lo; if (hi.t != T_NONE && v > a_tensor_float(hi)) return hi; return x; } x = t_from(x, -1); }
    ATensor *t = TT(x), *o = t_like(t, t->dt);
    for (int64_t i = 0; i < t->n; i++) { double v = t_get(t, i); if (lo.t != T_NONE && v < a_tensor_float(lo)) v = a_tensor_float(lo); if (hi.t != T_NONE && v > a_tensor_float(hi)) v = a_tensor_float(hi); t_set(o, i, v); }
    return a_obj(o);
}
static int cmp_dbl(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return a < b ? -1 : a > b; }
static A_CC AV tb_sort_h(int n, AV *a, ADict *kw, AV self);
BI(tb_sort) {
    int any = 0; for (int i = 0; i < n && i < 3; i++) if (on_dev(val_of(a[i]))) any = 1;
    if (!any || is_n(a[0])) return tb_sort_h(n, a, kw, self);
    int sp = a_ntmp; AV h[8]; for (int i = 0; i < n && i < 8; i++) { h[i] = on_dev(val_of(a[i])) ? to_host(val_of(a[i])) : a[i]; A_PUSH(h[i]); }
    AV r = tb_sort_h(n, h, kw, self); if (is_t(r)) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
static A_CC AV tb_sort_h(int n, AV *a, ADict *kw, AV self) {
    UNUSED; AV x = val_of(a[0]);
    if (!is_t(x)) return a_call(a_global_builtin("sorted"), n, a, kw);
    ATensor *t = TT(x); AV r = tcopy(t, t->dt == DT_F32 ? DT_F32 : t->dt);
    if (t->nd != 1) a_error("NotImplementedError", "sort of a tensor with more than one dimension");
    double *tmp = (double *)malloc(sizeof(double) * (size_t)(t->n ? t->n : 1));
    for (int64_t i = 0; i < t->n; i++) tmp[i] = t_get(t, i);
    qsort(tmp, (size_t)t->n, sizeof(double), cmp_dbl);
    for (int64_t i = 0; i < t->n; i++) t_set(TT(r), i, tmp[i]);
    free(tmp); return r;
}
#define UFN(nm, code) BI(tb_##nm) { (void)self; (void)kw; (void)n; return wrap_unary(code, a[0]); }
UFN(relu, U_RELU) UFN(sigmoid, U_SIGMOID) UFN(softplus, U_SOFTPLUS) UFN(silu, U_SILU) UFN(t_exp, U_EXP)
UFN(t_log, U_LOG) UFN(t_sqrt, U_SQRT) UFN(t_sin, U_SIN) UFN(t_cos, U_COS) UFN(t_tan, U_TAN) UFN(t_tanh, U_TANH)
UFN(t_abs, U_ABS) UFN(t_floor, U_FLOOR) UFN(t_ceil, U_CEIL) UFN(t_log1p, U_LOG1P) UFN(t_expm1, U_EXPM1)
UFN(t_asin, U_ASIN) UFN(t_acos, U_ACOS) UFN(t_atan, U_ATAN) UFN(t_sinh, U_SINH) UFN(t_cosh, U_COSH)
UFN(t_log2, U_LOG2) UFN(t_log10, U_LOG10) UFN(t_erf, U_ERF) UFN(sign, U_SIGN)
BI(tb_gelu) { (void)self; AV ap = n > 1 ? a[1] : kwget(kw, "approximate"); int erfv = a_is(ap, O_STR) && !strcmp(((AStr *)ap.o)->s, "none"); return wrap_unary(erfv ? U_GELU_ERF : U_GELU, a[0]); }
BI(tb_t_isnan) { UNUSED; AV x = val_of(a[0]); if (is_t(x)) return unary(U_ISNAN, x); return a_bool(x.t == T_FLOAT && isnan(x.f)); }
BI(tb_t_isfinite) { UNUSED; AV x = val_of(a[0]); if (is_t(x)) return unary(U_ISFINITE, x); return a_bool(x.t != T_FLOAT || isfinite(x.f)); }

/* ---- differentiation */
static AV wrap_tree(AV v, AList *leaves) {           /* every number and tensor in v becomes a recorded leaf */
    if (is_n(v) || is_t(v) || v.t == T_FLOAT || v.t == T_INT || a_is(v, O_QTY)) {
        AV x = v.t == T_INT ? a_float((double)v.i) : v;
        AV nd = node_new(x, N_LEAF, A_NONE, A_NONE, A_NONE); a_list_append(leaves, nd); return nd;
    }
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) {
        AList *l = (AList *)v.o; AV out = a_obj(v.o->kind == O_LIST ? (AList *)a_list(l->len, l->v).o : (AList *)a_tuple(l->len, l->v).o);
        int sp = a_ntmp; A_PUSH(out);
        for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = wrap_tree(l->v[i], leaves); A_WB(out.o, a_wv_); ((AList *)out.o)->v[i] = a_wv_; }
        a_ntmp = sp; return out;
    }
    if (a_is(v, O_DICT)) {
        ADict *d = (ADict *)v.o; AV out = a_dict(); int sp = a_ntmp; A_PUSH(out);
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set((ADict *)out.o, d->e[i].k, wrap_tree(d->e[i].v, leaves));
        a_ntmp = sp; return out;
    }
    if (a_is(v, O_INST)) {               /* a record or a struct: its fields */
        AInst *s = (AInst *)v.o; AV out = a_call(a_obj(s->cls), 0, NULL, NULL);
        int sp = a_ntmp; A_PUSH(out);
        ADict *d = s->attrs;
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set(((AInst *)out.o)->attrs, d->e[i].k, wrap_tree(d->e[i].v, leaves));
        a_ntmp = sp; return out;
    }
    return v;
}
static AV grads_tree(AV v) {                         /* the same structure, with each leaf's gradient */
    if (is_n(v)) {
        ANode *n = ND(v);
        if (n->grad.t != T_NONE) return n->grad;
        AV dv = deepval(n->val);
        if (is_t(dv)) return a_obj(t_like(TT(dv), TT(dv)->dt == DT_F32 ? DT_F32 : DT_F64));
        if (is_t(n->val)) return a_obj(t_like(TT(n->val), TT(n->val)->dt == DT_F32 ? DT_F32 : DT_F64));
        return a_float(0.0);
    }
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) {
        AList *l = (AList *)v.o; AV out = v.o->kind == O_LIST ? a_list(l->len, l->v) : a_tuple(l->len, l->v);
        int sp = a_ntmp; A_PUSH(out);
        for (int64_t i = 0; i < l->len; i++) { AV a_wv_ = grads_tree(l->v[i]); A_WB(out.o, a_wv_); ((AList *)out.o)->v[i] = a_wv_; }
        a_ntmp = sp; return out;
    }
    if (a_is(v, O_DICT)) {
        ADict *d = (ADict *)v.o; AV out = a_dict(); int sp = a_ntmp; A_PUSH(out);
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set((ADict *)out.o, d->e[i].k, grads_tree(d->e[i].v));
        a_ntmp = sp; return out;
    }
    if (a_is(v, O_INST)) {
        AInst *s = (AInst *)v.o; AV out = a_call(a_obj(s->cls), 0, NULL, NULL);
        int sp = a_ntmp; A_PUSH(out);
        ADict *d = s->attrs;
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set(((AInst *)out.o)->attrs, d->e[i].k, grads_tree(d->e[i].v));
        a_ntmp = sp; return out;
    }
    return v;
}
static int64_t wrt_index(AV w, int n) {
    if (!(w.t == T_INT)) a_error("TypeError", "grad: wrt must be an argument index or a tuple of indices");
    int64_t i = w.i < 0 ? w.i + n : w.i;
    if (i < 0 || i >= n) a_error("RuntimeError", "grad: wrt=%lld names an argument that was not given", (long long)w.i);
    return i;
}
/* f's gradient at a[0..n): with respect to argument 0, or to the arguments wrt names (an index, or a list or tuple of
   them: then a tuple of gradients) */
static AV run_grad(AV f, AV wrt, int n, AV *a, ADict *kw, int with_value) {
    if (!n) a_error("TypeError", "grad(f)(x) needs an argument");
    int sp = a_ntmp;
    int many = a_is(wrt, O_LIST) || a_is(wrt, O_TUPLE);
    int64_t nw = many ? ((AList *)wrt.o)->len : 1, idx[64];
    if (nw > 64) a_error("ValueError", "grad: at most 64 arguments in wrt");
    for (int64_t j = 0; j < nw; j++) idx[j] = wrt.t == T_NONE ? 0 : wrt_index(many ? ((AList *)wrt.o)->v[j] : wrt, n);
    AV leaves = a_list(0, NULL); A_PUSH(leaves);
    AV args = a_list(n, a); A_PUSH(args);
    int my_level = ++grad_level;
    for (int64_t j = 0; j < nw; j++) {
        int dup = 0; for (int64_t k = 0; k < j; k++) dup |= idx[k] == idx[j];
        if (!dup) ((AList *)args.o)->v[idx[j]] = wrap_tree(((AList *)args.o)->v[idx[j]], (AList *)leaves.o);
    }
    for (int64_t i = 0; i < ((AList *)leaves.o)->len; i++) ND(((AList *)leaves.o)->v[i])->lvl = my_level;
    AV out = a_call(f, n, ((AList *)args.o)->v, kw); A_PUSH(out);
    AV value = val_of(out);
    if (is_n(out)) {
        if (is_t(deepval(value)) && TT(deepval(value))->n != 1) a_error("ValueError", "grad needs a function with one number as its result");
        backward(out);
    }
    AV g;
    if (!many) g = grads_tree(((AList *)args.o)->v[idx[0]]);
    else {
        AV gl = a_list(0, NULL); A_PUSH(gl);
        for (int64_t j = 0; j < nw; j++) a_list_append((AList *)gl.o, grads_tree(((AList *)args.o)->v[idx[j]]));
        g = a_tuple(nw, ((AList *)gl.o)->v);
    }
    A_PUSH(g);
    grad_level = my_level - 1;                       /* an exception leaves it higher: levels only need to grow inward */
    a_ntmp = sp;
    if (!with_value) return g;
    AV pair[2] = {is_t(value) && TT(value)->n == 1 ? t_scalar(TT(value), 0) : value, g};
    return a_tuple(2, pair);
}
static A_CC AV grad_apply(int n, AV *a, ADict *kw, AV self) { return run_grad(self, A_NONE, n, a, kw, 0); }
static A_CC AV vgrad_apply(int n, AV *a, ADict *kw, AV self) { return run_grad(self, A_NONE, n, a, kw, 1); }
static A_CC AV gradw_apply(int n, AV *a, ADict *kw, AV self) { AList *p = (AList *)self.o; return run_grad(p->v[0], p->v[1], n, a, kw, 0); }
static A_CC AV vgradw_apply(int n, AV *a, ADict *kw, AV self) { AList *p = (AList *)self.o; return run_grad(p->v[0], p->v[1], n, a, kw, 1); }
static AV make_grad(int n, AV *a, ADict *kw, int with_value) {
    if (!n) a_error("TypeError", with_value ? "value_and_grad(f) needs a function" : "grad(f) needs a function");
    AV w = n > 1 ? a[1] : kwget(kw, "wrt");
    if (w.t == T_NONE || ((w.t == T_INT) && w.i == 0))
        return a_builtin(with_value ? "value_and_grad" : "grad", with_value ? vgrad_apply : grad_apply, a[0]);
    AV pair[2] = {a[0], w}; AV t = a_tuple(2, pair); A_PUSH(t);
    AV r = a_builtin(with_value ? "value_and_grad" : "grad", with_value ? vgradw_apply : gradw_apply, t);
    a_ntmp--; return r;
}
BI(tb_grad) { UNUSED; return make_grad(n, a, kw, 0); }
BI(tb_value_and_grad) { UNUSED; return make_grad(n, a, kw, 1); }
BI(tb_stop_gradient) { UNUSED; return val_of(a[0]); }


/* ---- trees of values (lists, tuples, dicts, records) */
static int leaf(AV v) { return is_t(v) || is_n(v) || is_num(v) || a_is(v, O_QTY); }
static A_CC AV tb_to_gpu1(int n, AV *a, ADict *kw, AV self); static A_CC AV tb_to_host1(int n, AV *a, ADict *kw, AV self);
static AV tree_map_rec(AV f, int k, AV *trees) {
    AV t0 = trees[0];
    if (leaf(t0) || t0.t == T_NONE) return t0.t == T_NONE ? A_NONE : a_call(f, k, trees, NULL);
    int sp = a_ntmp;
    if (a_is(t0, O_LIST) || a_is(t0, O_TUPLE)) {
        AList *l = (AList *)t0.o; AV out = t0.o->kind == O_LIST ? a_list(l->len, l->v) : a_tuple(l->len, l->v); A_PUSH(out);
        for (int64_t i = 0; i < l->len; i++) {
            AV sub[8];
            for (int j = 0; j < k; j++) {
                if (!(a_is(trees[j], O_LIST) || a_is(trees[j], O_TUPLE)) || ((AList *)trees[j].o)->len != l->len)
                    a_error("ValueError", "tree_map: the trees differ in structure (a list of %lld against %s)", (long long)l->len,
                            a_is(trees[j], O_LIST) || a_is(trees[j], O_TUPLE) ? "a list of another length" : "something that is not a list");
                sub[j] = ((AList *)trees[j].o)->v[i];
            }
            { AV a_wv_ = tree_map_rec(f, k, sub); A_WB(out.o, a_wv_); ((AList *)out.o)->v[i] = a_wv_; }
        }
        a_ntmp = sp; return out;
    }
    if (a_is(t0, O_DICT) || a_is(t0, O_INST)) {
        int inst = a_is(t0, O_INST);
        ADict *d = inst ? ((AInst *)t0.o)->attrs : (ADict *)t0.o;
        AV out = inst ? a_call(a_obj(((AInst *)t0.o)->cls), 0, NULL, NULL) : a_dict(); A_PUSH(out);
        ADict *od = inst ? ((AInst *)out.o)->attrs : (ADict *)out.o;
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) {
            AV sub[8];
            for (int j = 0; j < k; j++) { if (!(a_is(trees[j], O_DICT) || a_is(trees[j], O_INST))) a_error("ValueError", "tree_map: the trees differ in structure"); ADict *dj = a_is(trees[j], O_INST) ? ((AInst *)trees[j].o)->attrs : (ADict *)trees[j].o; if (!a_dict_get(dj, d->e[i].k, &sub[j])) a_error("ValueError", "tree_map: the trees differ in structure"); }
            a_dict_set(od, d->e[i].k, tree_map_rec(f, k, sub));
        }
        a_ntmp = sp; return out;
    }
    return a_call(f, k, trees, NULL);
}
BI(tb_tree_map) { (void)kw; (void)self; if (n < 2 || n > 8) a_error("TypeError", "tree_map(f, tree, ...)"); return tree_map_rec(a[0], n - 1, a + 1); }
static void leaves_rec(AV v, AList *out) {
    if (is_t(v) || is_n(v) || a_is(v, O_QTY) || v.t == T_FLOAT) { a_list_append(out, v); return; }
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) { AList *l = (AList *)v.o; for (int64_t i = 0; i < l->len; i++) leaves_rec(l->v[i], out); return; }
    if (a_is(v, O_DICT) || a_is(v, O_INST)) { ADict *d = a_is(v, O_INST) ? ((AInst *)v.o)->attrs : (ADict *)v.o; for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) leaves_rec(d->e[i].v, out); }
}
BI(tb_tree_leaves) { UNUSED; AV out = a_list(0, NULL); int sp = a_ntmp; A_PUSH(out); leaves_rec(a[0], (AList *)out.o); a_ntmp = sp; return out; }


/* ---- the card */
static AV move_tree(AV v, int dev) {
    if (is_t(v)) return dev ? to_dev(v) : to_host(v);
    if (is_n(v)) return move_tree(ND(v)->val, dev);
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE) || a_is(v, O_DICT) || a_is(v, O_INST)) {
        AV f = a_builtin(dev ? "to_gpu" : "to_host", dev ? tb_to_gpu1 : tb_to_host1, A_NONE);
        int sp = a_ntmp; A_PUSH(f); AV r = tree_map_rec(f, 1, &v); a_ntmp = sp; return r;
    }
    return v;
}
static A_CC AV tb_to_gpu1(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return is_t(a[0]) ? to_dev(a[0]) : a[0]; }
static A_CC AV tb_to_host1(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return is_t(a[0]) ? to_host(a[0]) : a[0]; }
BI(tb_to_gpu) { UNUSED; if (!a_gpu_available()) return a[0]; return move_tree(a[0], 1); }   /* no card: the tensor stays here, as apsi run */
BI(tb_to_host) { UNUSED; return move_tree(a[0], 0); }
BI(tb_gpu_available) { UNUSED; return a_bool(a_gpu_available()); }
/* ------------------------------------------------------------------ frame helpers for use rt (float32 images) */
typedef struct { const float *x; float *y; int64_t w, c, rows_per; int64_t h; } RtGray;
static void rt_gray_part(void *p, int64_t q) {
    RtGray *g = (RtGray *)p;
    int64_t r0 = q * g->rows_per, r1 = r0 + g->rows_per < g->h ? r0 + g->rows_per : g->h;
    for (int64_t r = r0; r < r1; r++) {
        const float *x = g->x + r * g->w * g->c; float *y = g->y + r * g->w;
        for (int64_t i = 0; i < g->w; i++) y[i] = x[i * g->c] * 0.299f + x[i * g->c + 1] * 0.587f + x[i * g->c + 2] * 0.114f;
    }
}
BI(tb_rt_gray) {              /* __rt_gray(img): BT.601 luminance of a float32 H×W×3 (or ×4) image, on every core */
    UNUSED;
    AV v = as_tensor(a[0]);
    if (on_dev(v)) v = to_host(v);
    int sp = a_ntmp; A_PUSH(v);
    if (TT(v)->dt != DT_F32) { v = tcopy(TT(v), DT_F32); A_PUSH(v); }
    ATensor *t = TT(v);
    if (t->nd != 3 || t->sh[2] < 3) a_error("ValueError", "rt.gray: an H x W x 3 image is needed");
    int64_t sh[2] = {t->sh[0], t->sh[1]};
    ATensor *o = t_new(DT_F32, 2, sh);
    RtGray g = {(const float *)t->p, (float *)o->p, t->sh[1], t->sh[2], 0, t->sh[0]};
    int64_t parts = t->n > (1 << 18) ? a_threads() * 2 : 1; if (parts < 1) parts = 1;
    g.rows_per = (t->sh[0] + parts - 1) / parts; if (g.rows_per < 1) g.rows_per = 1;
    parts = (t->sh[0] + g.rows_per - 1) / g.rows_per;
    if (parts > 1) a_parallel(rt_gray_part, &g, parts); else rt_gray_part(&g, 0);
    a_ntmp = sp;
    return a_obj(o);
}
BI(tb_rt_mask) {              /* __rt_mask(a, b, threshold, step): float32 1/0 where |a - b| > threshold, every step-th pixel */
    UNUSED;
    int sp = a_ntmp;
    AV va = as_tensor(a[0]); A_PUSH(va); AV vb = as_tensor(a[1]); A_PUSH(vb);
    if (on_dev(va)) { va = to_host(va); A_PUSH(va); }
    if (on_dev(vb)) { vb = to_host(vb); A_PUSH(vb); }
    if (TT(va)->dt != DT_F32) { va = tcopy(TT(va), DT_F32); A_PUSH(va); }
    if (TT(vb)->dt != DT_F32) { vb = tcopy(TT(vb), DT_F32); A_PUSH(vb); }
    ATensor *A = TT(va), *B = TT(vb);
    if (A->nd != 2 || !same_shape(A, B)) a_error("ValueError", "rt.diff: frame sizes differ");
    float thr = (float)(a[2].t == T_INT ? (double)a[2].i : a[2].f);
    int64_t st = n > 3 ? (a[3].t == T_INT ? a[3].i : (int64_t)a[3].f) : 1; if (st < 1) st = 1;
    int64_t H = A->sh[0], W = A->sh[1], h = (H + st - 1) / st, w = (W + st - 1) / st, sh[2] = {h, w};
    ATensor *o = t_new(DT_F32, 2, sh);
    const float *x = (const float *)A->p, *y = (const float *)B->p; float *r = (float *)o->p;
    for (int64_t i = 0; i < h; i++) {
        const float *xr = x + i * st * W, *yr = y + i * st * W; float *rr = r + i * w;
        for (int64_t j = 0; j < w; j++) rr[j] = fabsf(xr[j * st] - yr[j * st]) > thr ? 1.0f : 0.0f;
    }
    a_ntmp = sp;
    return a_obj(o);
}
static AV rt_f32_host(AV v) {             /* a float32 tensor on the host (pushed by the caller's frame) */
    v = as_tensor(v);
    if (on_dev(v)) v = to_host(v);
    if (TT(v)->dt != DT_F32) { int sp = a_ntmp; A_PUSH(v); v = tcopy(TT(v), DT_F32); a_ntmp = sp; }
    return v;
}
static int64_t rt_int(AV v) { return v.t == T_INT ? v.i : (int64_t)v.f; }
static double rt_num(AV v) { return v.t == T_INT ? (double)v.i : v.f; }
typedef struct { const float *x; float *r; int64_t W, C, st, w, rows_per, h; } RtSub;
static void rt_sub_part(void *p, int64_t q) {
    RtSub *S = (RtSub *)p; int64_t r0 = q * S->rows_per, r1 = r0 + S->rows_per; if (r1 > S->h) r1 = S->h;
    for (int64_t i = r0; i < r1; i++) {
        float *rr = S->r + i * S->w;
        if (S->C == 1) { const float *xr = S->x + i * S->st * S->W; for (int64_t j = 0; j < S->w; j++) rr[j] = xr[j * S->st]; }
        else {                    /* the luminance of just the pixels kept: no full-size gray image on the way */
            const float *xr = S->x + i * S->st * S->W * S->C;
            for (int64_t j = 0; j < S->w; j++) { const float *px = xr + j * S->st * S->C; rr[j] = px[0] * 0.299f + px[1] * 0.587f + px[2] * 0.114f; }
        }
    }
}
BI(tb_rt_sub) {               /* __rt_sub(img, step): every step-th row and column of a 2-D image, or the BT.601 gray of
                                 every step-th pixel of an H x W x 3 (or x 4) image */
    UNUSED;
    int sp = a_ntmp; AV v = rt_f32_host(a[0]); A_PUSH(v);
    ATensor *t = TT(v); int64_t st = rt_int(a[1]); if (st < 1) st = 1;
    int64_t C = t->nd == 3 ? t->sh[2] : 1;
    if (t->nd != 2 && !(t->nd == 3 && C >= 3)) a_error("ValueError", "rt: a 2-D image or an H x W x 3 image is needed");
    int64_t H = t->sh[0], W = t->sh[1], sh[2] = {(H + st - 1) / st, (W + st - 1) / st};
    ATensor *o = t_new(DT_F32, 2, sh);
    RtSub S = {(const float *)t->p, (float *)o->p, W, C, st, sh[1], 0, sh[0]};
    int64_t parts = sh[0] * sh[1] * C > (1 << 17) ? a_threads() * 2 : 1; if (parts < 1) parts = 1;
    S.rows_per = (sh[0] + parts - 1) / parts; if (S.rows_per < 1) S.rows_per = 1;
    parts = (sh[0] + S.rows_per - 1) / S.rows_per;
    if (parts > 1) a_parallel(rt_sub_part, &S, parts); else rt_sub_part(&S, 0);
    a_ntmp = sp; return a_obj(o);
}
typedef struct { const float *x; float *r; int64_t W, c, w, rows_per, h; } RtCells;
static void rt_cells_part(void *p, int64_t q) {
    RtCells *C = (RtCells *)p; int64_t r0 = q * C->rows_per, r1 = r0 + C->rows_per; if (r1 > C->h) r1 = C->h;
    for (int64_t cy = r0; cy < r1; cy++) {
        float *rr = C->r + cy * C->w;
        for (int64_t j = 0; j < C->w; j++) rr[j] = 0;
        for (int64_t i = cy * C->c; i < (cy + 1) * C->c; i++) {
            const float *xr = C->x + i * C->W;
            for (int64_t j = 0; j < C->w; j++) { int n = 0; const float *px = xr + j * C->c; for (int64_t k = 0; k < C->c; k++) n += px[k] != 0.0f; rr[j] += (float)n; }
        }
    }
}
BI(tb_rt_cells) {             /* __rt_cells(mask, c): the number of nonzero pixels in each c×c cell (float32 h×w) */
    UNUSED;
    int sp = a_ntmp; AV v = rt_f32_host(a[0]); A_PUSH(v);
    ATensor *t = TT(v); int64_t c = rt_int(a[1]); if (c < 1) c = 1;
    if (t->nd != 2) a_error("ValueError", "rt.blobs: a 2-D mask is needed");
    int64_t sh[2] = {t->sh[0] / c, t->sh[1] / c};
    ATensor *o = t_new(DT_F32, 2, sh);
    RtCells C = {(const float *)t->p, (float *)o->p, t->sh[1], c, sh[1], 0, sh[0]};
    int64_t parts = t->n > (1 << 18) ? a_threads() * 2 : 1; if (parts < 1) parts = 1;
    C.rows_per = (sh[0] + parts - 1) / parts; if (C.rows_per < 1) C.rows_per = 1;
    parts = sh[0] ? (sh[0] + C.rows_per - 1) / C.rows_per : 0;
    if (parts > 1) a_parallel(rt_cells_part, &C, parts); else if (parts == 1) rt_cells_part(&C, 0);
    a_ntmp = sp; return a_obj(o);
}
/* the median of n floats by selection (Hoare): the element a full sort would put at n/2 */
static float rt_median(float *v, int64_t n) {
    int64_t lo = 0, hi = n - 1, k = n / 2;
    while (lo < hi) {
        float piv = v[(lo + hi) / 2]; int64_t i = lo, j = hi;
        while (i <= j) { while (v[i] < piv) i++; while (v[j] > piv) j--; if (i <= j) { float t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return v[k];
}
typedef struct {
    const float *x; float *m, *va, *pv, *st, *f; const float *ts; uint8_t *raw;
    int64_t H, W, T, gw, rows_per; float rate, hold, k2, md2; int learning, shadows; int64_t nraw[256]; float ghost0; int local; float gain;
} RtBg;
/* the light level that explains a pixel best: its own tile's, a neighbouring tile's (a light edge inside a tile),
   tried in a fixed order so both runtimes choose alike */
static inline float rt_pick_shift_k(const RtBg *B, int64_t y, int64_t tix, float dm, float m, int *kk) {
    int64_t ty = y / B->T, gh = (B->H + B->T - 1) / B->T;
    const float *t = B->ts + ty * B->gw;
    float best = t[tix], e = fabsf(dm - best), c; int k = 0;
    *kk = 0;
    if (!B->local) return best;   /* (no tiles: the gain below is not tried either) */
    if (tix > 0) { c = t[tix - 1]; if (fabsf(dm - c) < e) { e = fabsf(dm - c); best = c; k = 1; } }
    if (tix + 1 < B->gw) { c = t[tix + 1]; if (fabsf(dm - c) < e) { e = fabsf(dm - c); best = c; k = 2; } }
    if (ty > 0) { c = t[tix - B->gw]; if (fabsf(dm - c) < e) { e = fabsf(dm - c); best = c; k = 3; } }
    if (ty + 1 < gh) { c = t[tix + B->gw]; if (fabsf(dm - c) < e) { e = fabsf(dm - c); best = c; k = 4; } }
    if (B->gain != 1.0f) { c = (B->gain - 1.0f) * m; if (fabsf(dm - c) < e) { best = c; k = 5; } }   /* light that scales the scene */
    *kk = k;
    return best;
}
/* the value rt_pick_shift_k chose (its number k), without trying the others again */
static inline float rt_shift_of(const RtBg *B, int64_t y, int64_t tix, int k, float m) {
    const float *t = B->ts + (y / B->T) * B->gw;
    switch (k) {
    case 1: return t[tix - 1];
    case 2: return t[tix + 1];
    case 3: return t[tix - B->gw];
    case 4: return t[tix + B->gw];
    case 5: return (B->gain - 1.0f) * m;
    default: return t[tix];
    }
}
/* pass 1 reads the model and marks each pixel (bit 0 foreground, bit 1 shadow); pass 2 then learns. Two passes, so
   the shadow test's neighbours are always the model before this frame, whichever core runs which rows. */
static void rt_bg_mark(void *p, int64_t q) {
    RtBg *B = (RtBg *)p; int64_t r0 = q * B->rows_per, r1 = r0 + B->rows_per; if (r1 > B->H) r1 = B->H;
    int64_t W = B->W;
    for (int64_t y = r0; y < r1; y++) {
        for (int64_t xb = 0, tix = 0; xb < W; xb += B->T, tix++) {      /* tile by tile: no division per pixel */
          const int64_t xe = xb + B->T < W ? xb + B->T : W;
          for (int64_t xx = xb; xx < xe; xx++) {
            int64_t i = y * W + xx;
            int kk; float x = B->x[i], m = B->m[i], s = rt_pick_shift_k(B, y, tix, x - m, m, &kk);
            float d = x - m - s, sq = d * d, lim = B->va[i] * B->k2; if (lim < B->md2) lim = B->md2;
            int fg = !B->learning && sq > lim, shadow = 0;
            if (fg && B->shadows) {        /* darker by a steady factor with the scene's texture still there: a shadow */
                float xs = x - s, r = (xs + 1.0f) / (m + 1.0f);
                if (r >= 0.45f && r <= 0.95f) {
                    int64_t ir = xx + 1 < W ? i + 1 : i, id = y + 1 < B->H ? i + W : i;
                    float gx = (B->x[ir] - x) - r * (B->m[ir] - m), gy = (B->x[id] - x) - r * (B->m[id] - m);
                    if (fabsf(gx) + fabsf(gy) < 10.0f) { fg = 0; shadow = 1; }
                }
            }
            B->raw[i] = (uint8_t)(fg | (shadow << 1) | (kk << 2));   /* (and which light: pass 2 needs no search) */
          }
        }
    }
}
static void rt_bg_part(void *p, int64_t q) {
    RtBg *B = (RtBg *)p; int64_t r0 = q * B->rows_per, r1 = r0 + B->rows_per; if (r1 > B->H) r1 = B->H;
    int64_t W = B->W, cnt = 0;
    for (int64_t y = r0; y < r1; y++) {
        for (int64_t xb = 0, tix = 0; xb < W; xb += B->T, tix++) {      /* tile by tile: no division per pixel */
          const int64_t xe = xb + B->T < W ? xb + B->T : W;
          for (int64_t xx = xb; xx < xe; xx++) {
            int64_t i = y * W + xx;
            float x = B->x[i], m = B->m[i], va = B->va[i], s = rt_shift_of(B, y, tix, B->raw[i] >> 2, m);
            float d = x - m - s, sq = d * d;
            int fg = B->raw[i] & 1, shadow = (B->raw[i] >> 1) & 1;
            float mv = x - B->pv[i] - s, slim = va * (B->k2 / 4); if (slim < B->md2 / 4) slim = B->md2 / 4;
            int still = fg && mv * mv <= slim;
            B->st[i] = still ? B->st[i] + 1.0f : 0.0f;
            if (B->ghost0 > 0 && fg && B->st[i] < B->ghost0) B->st[i] = B->ghost0;   /* left from learning: goes soon */
            float rr = (fg || shadow) ? 0.0f : B->rate;
            float nm = m + (rr * d + s); B->m[i] = nm;
            float nv = va + rr * (sq - va); B->va[i] = nv > 4.0f ? nv : 4.0f;
            if (B->hold > 0 && B->st[i] >= B->hold) { B->m[i] = x; B->st[i] = 0.0f; fg = 0; }
            B->raw[i] = (uint8_t)fg; cnt += fg;
            B->pv[i] = x;
          }
        }
    }
    B->nraw[q] = cnt;
}
typedef struct { const uint8_t *raw; float *f; int64_t H, W, rows_per; int64_t on[256]; } RtClean;
static void rt_clean_part(void *p, int64_t q) {    /* 3x3 majority: a lone pixel goes, a pinhole closes */
    RtClean *C = (RtClean *)p; int64_t r0 = q * C->rows_per, r1 = r0 + C->rows_per; if (r1 > C->H) r1 = C->H;
    int64_t W = C->W, on = 0;
    uint8_t *vs = (uint8_t *)malloc((size_t)(W + 2));      /* column sums of three rows, with a zero at each end */
    for (int64_t y = r0; y < r1; y++) {
        const uint8_t *a0 = y > 0 ? C->raw + (y - 1) * W : NULL, *a1 = C->raw + y * W, *a2 = y + 1 < C->H ? C->raw + (y + 1) * W : NULL;
        vs[0] = 0; vs[W + 1] = 0;
        for (int64_t x = 0; x < W; x++) vs[x + 1] = (uint8_t)(a1[x] + (a0 ? a0[x] : 0) + (a2 ? a2[x] : 0));
        float *f = C->f + y * W;
        for (int64_t x = 0; x < W; x++) { int n = vs[x] + vs[x + 1] + vs[x + 2]; f[x] = n >= 5 ? 1.0f : 0.0f; on += n >= 5; }
    }
    free(vs);
    C->on[q] = on;
}
/* The light this frame, from samples at every 4th pixel both ways (dm = x - mean, rt = (x + 1) / (mean + 1), ex = was
   foreground last frame): the whole frame's change (*shift), its gain (*gain, 1 when under 3 %) and each tile's
   change (ts, gh x gw): the median of the tile's scene samples, then the median of it and its neighbours, kept only
   when it differs from the whole frame by min_diff or more. The processor and the card share this. */
static void rt_light(const float *dm, const float *rt, const uint8_t *ex, int64_t h4, int64_t w4, int64_t T, float md2,
                     float *shift, float *gain, float *ts, int64_t gh, int64_t gw) {
    int64_t ns = h4 * w4;
    float *smp = (float *)malloc((size_t)(ns + 1) * sizeof(float));
    memcpy(smp, dm, (size_t)ns * sizeof(float));
    *shift = ns ? rt_median(smp, ns) : 0.0f; *gain = 1.0f;
    if (T && ns) {                 /* the whole frame's gain, for light that scales every pixel (exposure, a dimmer) */
        memcpy(smp, rt, (size_t)ns * sizeof(float));
        *gain = rt_median(smp, ns);
        if (fabsf(*gain - 1.0f) < 0.03f) *gain = 1.0f;
    }
    for (int64_t k = 0; k < gh * gw; k++) ts[k] = *shift;
    if (T) for (int64_t ty = 0; ty < gh; ty++) for (int64_t tx = 0; tx < gw; tx++) {   /* each tile's own change */
        int64_t c = 0, T4 = T / 4;
        for (int64_t i = ty * T4; i < h4 && i < (ty + 1) * T4; i++) for (int64_t j = tx * T4; j < w4 && j < (tx + 1) * T4; j++)
            if (!ex || !ex[i * w4 + j]) smp[c++] = dm[i * w4 + j];
        if (c >= 8) ts[ty * gw + tx] = rt_median(smp, c);
    }
    if (T && gh * gw > 1) {        /* light changes over areas, an object is local: the median of each tile and its neighbours */
        float *t2 = (float *)malloc((size_t)(gh * gw) * sizeof(float)), nb[9];
        for (int64_t ty = 0; ty < gh; ty++) for (int64_t tx = 0; tx < gw; tx++) {
            int k = 0;
            for (int64_t yy = ty - 1; yy <= ty + 1; yy++) for (int64_t xx = tx - 1; xx <= tx + 1; xx++)
                if (yy >= 0 && yy < gh && xx >= 0 && xx < gw) nb[k++] = ts[yy * gw + xx];
            t2[ty * gw + tx] = rt_median(nb, k);
        }
        memcpy(ts, t2, (size_t)(gh * gw) * sizeof(float)); free(t2);
        /* a tile follows its own light only when it differs from the whole frame by min_diff or more: smaller
           differences are noise and patterns the per-pixel test already allows for */
        float md = sqrtf(md2);
        for (int64_t k = 0; k < gh * gw; k++) if (fabsf(ts[k] - *shift) < md) ts[k] = *shift;
    }
    free(smp);
}
static AV rt_bg_gpu(int n, AV *a);
BI(tb_rt_bg) {   /* __rt_bg(x, mean, var, prev, still, rate, hold, k2, min2, learning[, fgprev, tile, shadows, clean]):
                   one background step in place -> [mask, light, raw foreground share]. The lighting change is taken
                   out per tile of `tile` pixels (the median change of the tile's pixels that were background in the
                   last frame), so a lamp on one side or a cloud over half the scene does not light up the mask.
                   Foreground is never learned; foreground standing still for `hold` frames becomes background at
                   once (parked objects, ghosts of where something stood while learning). shadows: a pixel darker by
                   a steady factor whose texture is unchanged is a shadow, not an object. clean: a 3x3 majority vote. */
    UNUSED;
    if (on_dev(a[1])) return rt_bg_gpu(n, a);          /* the model lives on the card: the step runs there */
    int sp = a_ntmp; AV vx = rt_f32_host(a[0]); A_PUSH(vx);
    ATensor *X = TT(vx), *M = TT(a[1]), *V = TT(a[2]), *Pv = TT(a[3]), *St = TT(a[4]);
    if (M->dt != DT_F32 || V->dt != DT_F32 || Pv->dt != DT_F32 || St->dt != DT_F32 || !same_shape(X, M) || !same_shape(X, V)
        || !same_shape(X, Pv) || !same_shape(X, St) || M->dev || V->dev || Pv->dev || St->dev)
        a_error("ValueError", "rt.background: the model does not match the frame");
    float rate = (float)rt_num(a[5]), hold = (float)rt_num(a[6]), k2 = (float)rt_num(a[7]), md2 = (float)rt_num(a[8]);
    int learning = a[9].t == T_BOOL ? a[9].i != 0 : rt_int(a[9]) != 0;
    const float *fp = NULL;
    if (n > 10 && a[10].t == T_OBJ) { ATensor *F = TT(a[10]); if (F->dt == DT_F32 && same_shape(X, F) && !F->dev) fp = (const float *)F->p; }
    int64_t T = n > 11 ? rt_int(a[11]) : 0; int shadows = n > 12 && a_truthy(a[12]), clean = n > 13 && a_truthy(a[13]);
    const float *x = (const float *)X->p; float *m = (float *)M->p;
    int64_t nn = X->n, H = X->nd == 2 ? X->sh[0] : 1, W = X->nd == 2 ? X->sh[1] : nn, ns = 0;
    if (T <= 0 || T % 4) T = 0;
    int64_t h4 = (H + 3) / 4, w4 = (W + 3) / 4, Tt = T ? T : (H > W ? H : W) + 4, gh = (H + Tt - 1) / Tt, gw = (W + Tt - 1) / Tt;
    float *dm = (float *)malloc((size_t)(h4 * w4 + 1) * sizeof(float)), *rq = (float *)malloc((size_t)(h4 * w4 + 1) * sizeof(float));
    uint8_t *ex = (uint8_t *)malloc((size_t)(h4 * w4 + 1));
    for (int64_t i = 0; i < h4; i++) for (int64_t j = 0; j < w4; j++) {      /* the samples: every 4th pixel both ways */
        int64_t p = i * 4 * W + j * 4;
        dm[i * w4 + j] = x[p] - m[p]; rq[i * w4 + j] = (x[p] + 1.0f) / (m[p] + 1.0f);
        ex[i * w4 + j] = fp ? (uint8_t)(((int)fp[p]) & 1) : 0;
    }
    float shift, gain; float *ts = (float *)malloc((size_t)(gh * gw) * sizeof(float));
    rt_light(dm, rq, ex, h4, w4, T, md2, &shift, &gain, ts, gh, gw);
    free(dm); free(rq); free(ex);
    ATensor *o = t_new(DT_F32, X->nd, X->sh); AV ov = a_obj(o); A_PUSH(ov);
    uint8_t *raw = (uint8_t *)malloc((size_t)(nn ? nn : 1));
    RtBg B = {x, m, (float *)V->p, (float *)Pv->p, (float *)St->p, (float *)o->p, ts, raw, H, W, Tt, gw, 0, rate, hold, k2, md2,
              learning, shadows, {0}, n > 14 ? (float)rt_num(a[14]) : 0.0f, T > 0, gain};
    int64_t parts = nn > (1 << 17) ? a_threads() * 2 : 1; if (parts < 1) parts = 1; if (parts > 256) parts = 256;
    B.rows_per = (H + parts - 1) / parts; if (B.rows_per < 1) B.rows_per = 1;
    parts = (H + B.rows_per - 1) / B.rows_per;
    if (parts > 1) { a_parallel(rt_bg_mark, &B, parts); a_parallel(rt_bg_part, &B, parts); }
    else { rt_bg_mark(&B, 0); rt_bg_part(&B, 0); }
    int64_t nraw = 0; for (int64_t q = 0; q < parts; q++) nraw += B.nraw[q];
    int64_t non = nraw;
    if (clean) {
        RtClean C; memset(&C, 0, sizeof C);
        C.raw = raw; C.f = (float *)o->p; C.H = H; C.W = W; C.rows_per = B.rows_per;
        if (parts > 1) a_parallel(rt_clean_part, &C, parts); else rt_clean_part(&C, 0);
        non = 0; for (int64_t q = 0; q < parts; q++) non += C.on[q];
    } else for (int64_t i = 0; i < nn; i++) ((float *)o->p)[i] = raw[i];
    free(raw); free(ts);
    AV items[4] = {ov, a_float(shift), a_float(nn ? (double)nraw / (double)nn : 0.0), a_float(nn ? (double)non / (double)nn : 0.0)};
    AV out = a_list(4, items);
    a_ntmp = sp; return out;
}
/* rt.background with its model on the card: the samples come back (1/16 of the pixels), the light is worked out
   here exactly as for the processor, and the two passes and the 3x3 vote run on the card. The mask comes back for
   rt.blobs; the card keeps a copy (clean | 2 x raw) as the next frame's "was foreground". */
static AV rt_bg_gpu(int n, AV *a) {
    int sp = a_ntmp;
    AV vx = on_dev(a[0]) ? a[0] : to_dev(rt_f32_host(a[0])); A_PUSH(vx);
    for (int i = 1; i <= 4; i++) if (!on_dev(a[i]) || TT(a[i])->dt != DT_F32 || !same_shape(TT(vx), TT(a[i])))
        a_error("ValueError", "rt.background: the model does not match the frame");
    ATensor *X = TT(vx), *M = TT(a[1]), *V = TT(a[2]), *Pv = TT(a[3]), *St = TT(a[4]);
    if (X->dt != DT_F32 || X->nd != 2) a_error("ValueError", "rt.background: a 2-D gray frame is needed");
    float rate = (float)rt_num(a[5]), hold = (float)rt_num(a[6]), k2 = (float)rt_num(a[7]), md2 = (float)rt_num(a[8]);
    int learning = a[9].t == T_BOOL ? a[9].i != 0 : rt_int(a[9]) != 0;
    ATensor *F = (n > 10 && on_dev(a[10]) && same_shape(X, TT(a[10]))) ? TT(a[10]) : NULL;
    int64_t T = n > 11 ? rt_int(a[11]) : 0; int shadows = n > 12 && a_truthy(a[12]), clean = n > 13 && a_truthy(a[13]);
    float ghost0 = n > 14 ? (float)rt_num(a[14]) : 0.0f;
    int64_t nn = X->n, H = X->sh[0], W = X->sh[1];
    if (T <= 0 || T % 4) T = 0;
    int64_t h4 = (H + 3) / 4, w4 = (W + 3) / 4, Tt = T ? T : (H > W ? H : W) + 4, gh = (H + Tt - 1) / Tt, gw = (W + Tt - 1) / Tt;
    int64_t s3sh[1] = {3 * h4 * w4};
    ATensor *sd = d_new(DT_F32, 1, s3sh); AV sdv = a_obj(sd); A_PUSH(sdv);
    KArgs k = kargs(); k.n = h4 * w4; k.sh[0] = H; k.sh[1] = W; k.a = (float *)X->p; k.b = (float *)M->p; k.c = (float *)sd->p;
    k.d = F ? (float *)F->p : NULL; k.flag = !clean;
    a_gpu_launch("k_rt_samp", &k, grid_for(k.n), 256);
    float *hs = (float *)malloc((size_t)(3 * h4 * w4 + 1) * sizeof(float));
    a_gpu_download(hs, sd->p, (size_t)(3 * h4 * w4) * sizeof(float));
    float *dm = (float *)malloc((size_t)(h4 * w4 + 1) * sizeof(float)), *rq = (float *)malloc((size_t)(h4 * w4 + 1) * sizeof(float));
    uint8_t *ex = (uint8_t *)malloc((size_t)(h4 * w4 + 1));
    for (int64_t i = 0; i < h4 * w4; i++) { dm[i] = hs[3 * i]; rq[i] = hs[3 * i + 1]; ex[i] = hs[3 * i + 2] != 0.0f; }
    free(hs);
    float shift, gain; float *ts = (float *)malloc((size_t)(gh * gw) * sizeof(float));
    rt_light(dm, rq, F ? ex : NULL, h4, w4, T, md2, &shift, &gain, ts, gh, gw);
    free(dm); free(rq); free(ex);
    int64_t tsh[1] = {gh * gw};
    ATensor *tsd = d_new(DT_F32, 1, tsh); AV tsv = a_obj(tsd); A_PUSH(tsv);
    a_gpu_upload(tsd->p, ts, (size_t)(gh * gw) * sizeof(float)); free(ts);
    ATensor *raw = d_new(DT_F32, 2, X->sh); AV rawv = a_obj(raw); A_PUSH(rawv);
    ATensor *code = d_new(DT_F32, 2, X->sh); AV codev = a_obj(code); A_PUSH(codev);
    k = kargs(); k.n = nn; k.sh[0] = H; k.sh[1] = W; k.M = Tt; k.N = gh; k.K = gw;
    k.flag = (learning ? 1 : 0) | (shadows ? 2 : 0) | (T > 0 ? 4 : 0);
    k.s = rate; k.s2 = hold; k.s3 = k2; k.s4 = md2; k.s5 = gain; k.s6 = ghost0;
    k.a = (float *)X->p; k.b = (float *)M->p; k.c = (float *)raw->p; k.d = (float *)V->p;
    k.sa[0] = (long long)(intptr_t)tsd->p; k.sa[1] = (long long)(intptr_t)Pv->p; k.sa[2] = (long long)(intptr_t)St->p;
    a_gpu_launch("k_rt_mark", &k, grid_for(nn), 256);
    a_gpu_launch("k_rt_learn", &k, grid_for(nn), 256);
    KArgs kc = kargs(); kc.n = nn; kc.sh[0] = H; kc.sh[1] = W; kc.a = (float *)raw->p; kc.c = (float *)code->p;
    a_gpu_launch("k_rt_clean", &kc, grid_for(nn), 256);
    ATensor *o = t_new(DT_F32, 2, X->sh); AV ov = a_obj(o); A_PUSH(ov);
    a_gpu_download(o->p, code->p, (size_t)nn * sizeof(float));
    float *f = (float *)o->p; int64_t nraw = 0, non = 0;
    for (int64_t i = 0; i < nn; i++) {
        int c = (int)f[i], r = (c >> 1) & 1, cl = c & 1;
        nraw += r; non += cl; f[i] = (float)(clean ? cl : r);
    }
    if (!clean) non = nraw;
    AV items[5] = {ov, a_float(shift), a_float(nn ? (double)nraw / (double)nn : 0.0), a_float(nn ? (double)non / (double)nn : 0.0), codev};
    AV out = a_list(5, items);
    a_ntmp = sp; return out;
}
static int rt_cmp_i64(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return x < y ? -1 : x > y; }
/* one group of cells -> the column where two side-by-side things touch, or -1: the column profile (pixels per
   column) has two humps of at least half the highest one, and between them a valley at most half the lower hump */
static int64_t rt_valley(const double *p, int64_t x0, int64_t x1) {
    if (x1 - x0 + 1 < 5) return -1;
    double M = 0; for (int64_t x = x0; x <= x1; x++) if (p[x] > M) M = p[x];
    int64_t best = -1; double bs = 0;
    for (int64_t v = x0 + 2; v <= x1 - 2; v++) {
        double L = 0, R = 0;
        for (int64_t x = x0; x < v; x++) if (p[x] > L) L = p[x];
        for (int64_t x = v + 1; x <= x1; x++) if (p[x] > R) R = p[x];
        double lo = L < R ? L : R;
        if (L < 0.5 * M || R < 0.5 * M || lo <= 0 || p[v] > 0.5 * lo) continue;
        double sc = p[v] / lo;
        if (best < 0 || sc < bs) { best = v; bs = sc; }
    }
    return best;
}
/* split the cells idx[0..n) (indices into the w-wide grid) at valleys, depth first; parts go to out as runs
   separated by -1 */
static void rt_split(const float *c, int64_t w, int64_t *idx, int64_t n, int depth, int64_t *out, int64_t *no, double *prof,
                     double aspect) {
    int64_t x0 = w, x1 = -1, y0 = -1, y1 = -1;
    for (int64_t k = 0; k < n; k++) {
        int64_t x = idx[k] % w, y = idx[k] / w; if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y0 < 0 || y < y0) y0 = y; if (y > y1) y1 = y;
    }
    int64_t v = -1; int left_valley = 0;
    if (depth < 6 && n >= 5) {
        for (int64_t x = x0; x <= x1; x++) prof[x] = 0;
        for (int64_t k = 0; k < n; k++) prof[idx[k] % w] += c[idx[k]];
        v = rt_valley(prof, x0, x1);
        if (v >= 0) left_valley = prof[v - 1] >= prof[v + 1];       /* the valley column joins the higher side */
        else if (aspect > 0) {
            /* no valley, but far wider than one thing of this height (people walking shoulder to shoulder): cut
               at the lowest column near where the first of k equal parts would end */
            double wc = (double)(x1 - x0 + 1), one = aspect * (double)(y1 - y0 + 1);
            if (wc > 1.6 * one) {
                int64_t k = (int64_t)floor(wc / one + 0.5); if (k < 2) k = 2; if (k > 8) k = 8;
                double t = (double)x0 + wc / (double)k, r = 0.25 * wc / (double)k;
                int64_t lo = (int64_t)ceil(t - r), hi = (int64_t)floor(t + r);
                if (lo < x0 + 1) lo = x0 + 1; if (hi > x1) hi = x1;
                for (int64_t x = lo; x <= hi; x++) if (v < 0 || prof[x] < prof[v]) v = x;
            }
        }
    }
    if (v < 0) { for (int64_t k = 0; k < n; k++) out[(*no)++] = idx[k]; out[(*no)++] = -1; return; }
    int64_t nl = 0, nr = 0, *tmp = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    for (int64_t k = 0; k < n; k++) {                   /* stable partition: left cells first, each side in order */
        int64_t x = idx[k] % w;
        if (x < v || (x == v && left_valley)) idx[nl++] = idx[k]; else tmp[nr++] = idx[k];
    }
    memcpy(idx + nl, tmp, (size_t)nr * sizeof(int64_t)); free(tmp);
    rt_split(c, w, idx, nl, depth + 1, out, no, prof, aspect);
    rt_split(c, w, idx + nl, n - nl, depth + 1, out, no, prof, aspect);
}
BI(tb_rt_label) {   /* __rt_label(cells, need_px[, mask, c, split, join]): groups of cells with >= need_px pixels.
                       Without a mask: 8-connected groups -> [[x0, y0, x1, y1, area], ...] in cells.
                       With the mask: cells `join` rows apart still join (the parts of one body), groups of things
                       side by side are split at the valley between them (split), and each part comes back in
                       pixels: [x0, y0, x1, y1, area, cx, cy] (the tight box and centre of its own pixels). */
    UNUSED;
    int sp = a_ntmp; AV v = rt_f32_host(a[0]); A_PUSH(v);
    ATensor *t = TT(v);
    if (t->nd != 2) a_error("ValueError", "rt.blobs: cells must be 2-D");
    int64_t h = t->sh[0], w = t->sh[1], nc = h * w; double need = rt_num(a[1]);
    const float *c = (const float *)t->p;
    const float *mk = NULL; int64_t MW = 0, MH = 0, cs = 1; int split = 0, ry = 1; double aspect = 0.0;
    if (n > 3 && a[2].t == T_OBJ) {
        AV mv = rt_f32_host(a[2]); A_PUSH(mv); ATensor *Mt = TT(mv);
        if (Mt->nd != 2) a_error("ValueError", "rt.blobs: a 2-D mask is needed");
        mk = (const float *)Mt->p; MH = Mt->sh[0]; MW = Mt->sh[1]; cs = rt_int(a[3]); if (cs < 1) cs = 1;
        split = n > 4 && a_truthy(a[4]); ry = 1 + (n > 5 ? (int)rt_int(a[5]) : 0); if (ry < 1) ry = 1;
        aspect = n > 6 && (a[6].t == T_INT || a[6].t == T_FLOAT) ? rt_num(a[6]) : 0.0;
    }
    uint8_t *seen = (uint8_t *)calloc((size_t)(nc ? nc : 1), 1); int64_t *stack = (int64_t *)malloc((size_t)(nc ? nc : 1) * sizeof(int64_t));
    int64_t *mem = (int64_t *)malloc((size_t)(nc ? nc : 1) * sizeof(int64_t)), *parts = (int64_t *)malloc((size_t)(2 * nc + 2) * sizeof(int64_t));
    double *prof = (double *)malloc((size_t)(w ? w : 1) * sizeof(double));
    AV out = a_list(0, NULL); A_PUSH(out);
    for (int64_t s0 = 0; s0 < nc; s0++) {
        if (seen[s0] || c[s0] < need) continue;
        int64_t top = 0, nm = 0, x0 = w, y0 = h, x1 = -1, y1 = -1; double area = 0;
        stack[top++] = s0; seen[s0] = 1;
        while (top) {
            int64_t i = stack[--top], y = i / w, x = i % w;
            mem[nm++] = i;
            area += c[i]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
            for (int dy = -ry; dy <= ry; dy++) { int64_t yy = y + dy; if (yy < 0 || yy >= h) continue;
                for (int dx = -1; dx <= 1; dx++) { int64_t xx = x + dx; if (xx < 0 || xx >= w) continue;
                    int64_t j = yy * w + xx; if (!seen[j] && c[j] >= need) { seen[j] = 1; stack[top++] = j; } } }
        }
        if (!mk) {
            AV it[5] = {a_int(x0), a_int(y0), a_int(x1), a_int(y1), a_float(area)};
            AV g = a_list(5, it); A_PUSH(g); a_list_append((AList *)out.o, g); a_ntmp--;
            continue;
        }
        /* the cells in the order they were found, sorted by index so both runtimes split them alike */
        qsort(mem, (size_t)nm, sizeof(int64_t), rt_cmp_i64);
        int64_t np = 0;
        if (split) rt_split(c, w, mem, nm, 0, parts, &np, prof, aspect);
        else { for (int64_t k = 0; k < nm; k++) parts[np++] = mem[k]; parts[np++] = -1; }
        int64_t k = 0;
        while (k < np) {
            int64_t bx0 = MW, by0 = MH, bx1 = -1, by1 = -1; double sx = 0, sy = 0, npx = 0, ar = 0;
            for (; parts[k] >= 0; k++) {
                int64_t i = parts[k], cy = i / w, cx = i % w; ar += c[i];
                for (int64_t yy = cy * cs; yy < (cy + 1) * cs && yy < MH; yy++) {
                    const float *row = mk + yy * MW;
                    for (int64_t xx = cx * cs; xx < (cx + 1) * cs && xx < MW; xx++) if (row[xx] != 0.0f) {
                        if (xx < bx0) bx0 = xx; if (xx > bx1) bx1 = xx; if (yy < by0) by0 = yy; if (yy > by1) by1 = yy;
                        sx += (double)xx; sy += (double)yy; npx += 1;
                    }
                }
            }
            k++;
            if (npx <= 0) continue;
            AV it[7] = {a_int(bx0), a_int(by0), a_int(bx1), a_int(by1), a_float(ar), a_float(sx / npx), a_float(sy / npx)};
            AV g = a_list(7, it); A_PUSH(g); a_list_append((AList *)out.o, g); a_ntmp--;
        }
    }
    free(seen); free(stack); free(mem); free(parts); free(prof);
    a_ntmp = sp; return out;
}
BI(tb_rt_cap_open); BI(tb_rt_cap_read); BI(tb_rt_cap_close); BI(tb_rt_run); BI(tb_rt_exec); BI(tb_rt_spawn); BI(tb_rt_write); BI(tb_rt_readline); BI(tb_rt_kill); BI(tb_os_pid); BI(tb_os_kill); BI(tb_zlib); BI(tb_pcm_decode); BI(tb_pcm_encode); BI(tb_flac_decode); BI(tb_audio_out);     /* apsi_capture.c */
BI(tb_backend) { UNUSED; return a_str("native"); }
BI(tb_card) { UNUSED; return a_bool(a_gpu_available()); }      /* __card(): tensors can live on a card here */          /* __backend(): shared modules ask which runtime runs them */
BI(tb_gpu_devices) {          /* __gpu_devices(): [[index, name, "major.minor", multiprocessors, memory bytes], ...] */
    UNUSED;
    int a_gpu_device(int, char *, int, int *, int *, int *, size_t *);
    AV out = a_list(0, NULL); int sp = a_ntmp; A_PUSH(out);
    if (!a_gpu_available()) { a_ntmp = sp; return out; }
    for (int i = 0; i < 64; i++) {
        char nm[256] = ""; int ma, mi, sm; size_t mem;
        if (!a_gpu_device(i, nm, sizeof nm, &ma, &mi, &sm, &mem)) break;
        char cc[32]; snprintf(cc, sizeof cc, "%d.%d", ma, mi);
        AV row = a_list(0, NULL); a_list_append(((AList *)out.o), row);          /* rooted through out before more allocations */
        a_list_append(((AList *)row.o), a_int(i)); a_list_append(((AList *)row.o), a_str(nm)); a_list_append(((AList *)row.o), a_str(cc));
        a_list_append(((AList *)row.o), a_int(sm)); a_list_append(((AList *)row.o), a_int((int64_t)mem));
    }
    a_ntmp = sp; return out;
}
BI(tb_gpu_info) {
    UNUSED;
    if (!a_gpu_available()) return a_str(a_gpu_name());
    size_t f, tot; a_gpu_info(&f, &tot);
    const char *a_gpu_blas(void); const char *bl = a_gpu_blas(); const char *m = getenv("APSI_GPU_MATH");
    char s[900]; snprintf(s, sizeof s, "%s, %.1f GB free of %.1f GB, matrix products: %s%s%s", a_gpu_name(), f / 1e9, tot / 1e9,
                          bl ? "cuBLAS " : "Apsi kernels", bl ? bl : "", bl && m ? (strcmp(m, "tf32") == 0 ? " (TF32 Tensor Cores)" : strcmp(m, "bf16") == 0 ? " (BF16 Tensor Cores)" : strcmp(m, "f16") == 0 ? " (FP16 Tensor Cores)" : "") : "");
    return a_str(s);
}
BI(tb_gpu_sync) { UNUSED; a_gpu_sync(); return A_NONE; }

/* ---- records */
BI(tb_record) {
    UNUSED;
    static AV cls; static int made = 0;
    if (!made) { cls = a_class("record", A_NONE, 2, 0, NULL); a_root(&cls, 1); made = 1; }
    AV r = a_call(cls, 0, NULL, NULL);
    if (kw) for (int64_t i = 0; i < kw->nent; i++) if (kw->e[i].used) a_dict_set(((AInst *)r.o)->attrs, kw->e[i].k, kw->e[i].v);
    return r;
}
BI(tb_item) { UNUSED; return a_float(a_tensor_float(a[0])); }
BI(tb_to_float) { UNUSED; AV x = val_of(a[0]); if (is_t(x)) return tcopy(TT(x), DT_F64);
    if (a_is(x, O_INST)) { AV f = a_getattr(x, "__float__"); if (f.t != 255) return a_call(f, 0, NULL, NULL); }
    return a_float(a_tensor_float(x)); }
static A_CC AV tb_tolist_h(int n, AV *a, ADict *kw, AV self);
BI(tb_tolist) {
    int any = 0; for (int i = 0; i < n && i < 3; i++) if (on_dev(val_of(a[i]))) any = 1;
    if (!any || is_n(a[0])) return tb_tolist_h(n, a, kw, self);
    int sp = a_ntmp; AV h[8]; for (int i = 0; i < n && i < 8; i++) { h[i] = on_dev(val_of(a[i])) ? to_host(val_of(a[i])) : a[i]; A_PUSH(h[i]); }
    AV r = tb_tolist_h(n, h, kw, self); if (0) { A_PUSH(r); r = to_dev(r); }
    a_ntmp = sp; return r;
}
static A_CC AV tb_tolist_h(int n, AV *a, ADict *kw, AV self) {
    UNUSED; AV x = val_of(a[0]);
    if (!is_t(x)) return x;
    ATensor *t = TT(x);
    if (t->nd == 0) return t_scalar(t, 0);
    if (t->nd == 1) { AList *l = (AList *)a_list(0, NULL).o; for (int64_t i = 0; i < t->n; i++) a_list_append(l, t_scalar(t, i)); return a_obj(l); }
    int sp = a_ntmp; AList *l = (AList *)a_list(0, NULL).o; A_PUSH(a_obj(l));
    for (int64_t i = 0; i < t->sh[0]; i++) { AV row = t_getitem(x, a_int(i)); A_PUSH(row); AV r = tb_tolist(1, &row, NULL, A_NONE); a_ntmp--; a_list_append(l, r); }
    a_ntmp = sp; return a_obj(l);
}
BI(tb_astype) { UNUSED; if (is_n(a[0])) return cast_any(a[0], dt_from_name(a[1])); AV x = as_tensor(a[0]); return tcopy(TT(x), dt_from_name(a[1])); }
BI(tb_param_count) {
    UNUSED; AV v = a[0];
    if (is_t(val_of(v))) return a_int(TT(val_of(v))->n);
    int64_t total = 0;
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) { AList *l = (AList *)v.o; for (int64_t i = 0; i < l->len; i++) total += tb_param_count(1, &l->v[i], NULL, A_NONE).i; }
    else if (a_is(v, O_DICT) || a_is(v, O_INST)) { ADict *d = a_is(v, O_DICT) ? (ADict *)v.o : ((AInst *)v.o)->attrs; for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) total += tb_param_count(1, &d->e[i].v, NULL, A_NONE).i; }
    else if (is_num(v)) total = 1;
    return a_int(total);
}

/* methods of a tensor: x.shape, x.T, x.sum(), x.reshape(...) */
static AV method_bound(const char *name, ABuiltinFn fn, AV self) { return a_builtin(name, fn, self); }
static AV tm_call(ABuiltinFn fn, int n, AV *a, ADict *kw, AV self) { AV args[9]; args[0] = self; for (int i = 0; i < n && i < 8; i++) args[i + 1] = a[i]; return fn(n + 1, args, kw, A_NONE); }
#define TMD(nm, fn) static A_CC AV tmm_##nm(int n, AV *a, ADict *kw, AV self) { return tm_call(fn, n, a, kw, self); }
static A_CC AV tb_sum_bi(int n, AV *a, ADict *kw, AV self) { (void)self; AV r = red(R_SUM, n, a, kw); if (r.t == T_NONE && !is_t(a[0])) return a_call(a_global_builtin("sum"), n, a, kw); return r; }
static A_CC AV tb_max_bi(int n, AV *a, ADict *kw, AV self) { (void)self; return red(R_MAX, n, a, kw); }
static A_CC AV tb_min_bi(int n, AV *a, ADict *kw, AV self) { (void)self; return red(R_MIN, n, a, kw); }
static A_CC AV tb_any_bi(int n, AV *a, ADict *kw, AV self) { (void)self; return red(R_ANY, n, a, kw); }
static A_CC AV tb_all_bi(int n, AV *a, ADict *kw, AV self) { (void)self; return red(R_ALL, n, a, kw); }
TMD(sum, tb_sum_bi) TMD(mean, tb_mean) TMD(max, tb_max_bi) TMD(min, tb_min_bi) TMD(std, tb_std) TMD(var, tb_var)
TMD(argmax, tb_argmax) TMD(argmin, tb_argmin) TMD(prod, tb_prod) TMD(reshape, tb_reshape) TMD(flatten, tb_flatten)
TMD(transpose, tb_transpose) TMD(permute, tb_permute) TMD(tolist, tb_tolist) TMD(item, tb_item) TMD(astype, tb_astype)
TMD(squeeze, tb_squeeze) TMD(unsqueeze, tb_unsqueeze) TMD(any, tb_any_bi) TMD(all, tb_all_bi) TMD(cumsum, tb_cumsum)
TMD(clip, tb_clip) TMD(norm, tb_norm) TMD(softmax, tb_softmax) TMD(swapaxes, tb_swapaxes) TMD(exp, tb_t_exp)
TMD(log, tb_t_log) TMD(sqrt, tb_t_sqrt) TMD(abs, tb_t_abs) TMD(tanh, tb_t_tanh) TMD(relu, tb_relu) TMD(sigmoid, tb_sigmoid)
TMD(gelu, tb_gelu) TMD(silu, tb_silu) TMD(softplus, tb_softplus) TMD(log_softmax, tb_log_softmax) TMD(sin, tb_t_sin)
TMD(cos, tb_t_cos) TMD(sign, tb_sign) TMD(floor, tb_t_floor) TMD(matmul, tb_matmul) TMD(numpy, tb_to_host) TMD(cpu, tb_to_host)
TMD(to_host, tb_to_host) TMD(to_gpu, tb_to_gpu) TMD(cuda, tb_to_gpu)
static A_CC AV tmm_copy(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; AV x = val_of(self); return tcopy(TT(x), -1); }
AV a_tensor_attr(AV v, const char *name) {
    AV x = val_of(v);
    if (!is_t(x)) { AV none; none.tw = 255; none.i = 0; return none; }
    ATensor *t = TT(x);
    if (!strcmp(name, "shape")) return tb_shape(1, &x, NULL, A_NONE);
    if (!strcmp(name, "ndim")) return a_int(t->nd);
    if (!strcmp(name, "size")) return a_int(t->n);
    if (!strcmp(name, "dtype")) return a_str(dt_name[t->dt]);
    if (!strcmp(name, "T")) return t_transpose_any(is_n(v) ? v : x);
    if (!strcmp(name, "value")) return x;
    if (!strcmp(name, "device")) return a_str(t->dev ? "gpu" : "cpu");
    #define M(nm) if (!strcmp(name, #nm)) return method_bound(#nm, tmm_##nm, v)
    M(sum); M(mean); M(max); M(min); M(std); M(var); M(argmax); M(argmin); M(prod); M(reshape); M(flatten);
    M(transpose); M(permute); M(tolist); M(item); M(astype); M(squeeze); M(unsqueeze); M(any); M(all); M(cumsum);
    M(clip); M(norm); M(softmax); M(swapaxes); M(exp); M(log); M(sqrt); M(abs); M(tanh); M(relu); M(sigmoid); M(copy);
    M(gelu); M(silu); M(softplus); M(log_softmax); M(sin); M(cos); M(sign); M(floor); M(matmul); M(numpy); M(cpu);
    M(to_host); M(to_gpu); M(cuda);
    #undef M
    if (!strcmp(name, "view")) return method_bound("view", tmm_reshape, v);
    AV none; none.tw = 255; none.i = 0; return none;
}

typedef struct { const char *name; ABuiltinFn fn; } TEnt;
static const TEnt tensor_builtins[] = {
    {"tensor", tb_tensor}, {"zeros", tb_zeros}, {"ones", tb_ones}, {"full", tb_full}, {"zeros_like", tb_zeros_like},
    {"ones_like", tb_ones_like}, {"eye", tb_eye}, {"arange", tb_arange}, {"linspace", tb_linspace}, {"shape", tb_shape},
    {"ndim", tb_ndim}, {"reshape", tb_reshape}, {"flatten", tb_flatten}, {"transpose", tb_transpose},
    {"permute", tb_permute}, {"swapaxes", tb_swapaxes}, {"unsqueeze", tb_unsqueeze}, {"squeeze", tb_squeeze},
    {"concat", tb_concat}, {"stack", tb_stack}, {"matmul", tb_matmul}, {"dot", tb_dot}, {"outer", tb_outer},
    {"softmax", tb_softmax}, {"log_softmax", tb_log_softmax}, {"mean", tb_mean}, {"prod", tb_prod}, {"std", tb_std},
    {"var", tb_var}, {"argmax", tb_argmax}, {"argmin", tb_argmin}, {"norm", tb_norm}, {"logsumexp", tb_logsumexp},
    {"cumsum", tb_cumsum}, {"segment_sum", tb_segment_sum}, {"__taylor_mlp", tb_taylor_mlp}, {"where", tb_where}, {"clip", tb_clip}, {"sort", tb_sort}, {"relu", tb_relu},
    {"sigmoid", tb_sigmoid}, {"softplus", tb_softplus}, {"silu", tb_silu}, {"gelu", tb_gelu}, {"sign", tb_sign},
    {"grad", tb_grad}, {"value_and_grad", tb_value_and_grad}, {"stop_gradient", tb_stop_gradient},
    {"record", tb_record}, {"item", tb_item}, {"to_float", tb_to_float}, {"tolist", tb_tolist},
    {"param_count", tb_param_count}, {"tree_map", tb_tree_map}, {"tree_leaves", tb_tree_leaves},
    {"to_gpu", tb_to_gpu}, {"gpu_tensor", tb_to_gpu}, {"to_host", tb_to_host}, {"to_cpu", tb_to_host},
    {"gpu_available", tb_gpu_available}, {"__gpu_info", tb_gpu_info}, {"__gpu_devices", tb_gpu_devices}, {"__backend", tb_backend}, {"__rt_gray", tb_rt_gray}, {"__rt_mask", tb_rt_mask}, {"__rt_sub", tb_rt_sub}, {"__rt_cells", tb_rt_cells}, {"__rt_bg", tb_rt_bg}, {"__rt_label", tb_rt_label}, {"__rt_cap_open", tb_rt_cap_open}, {"__rt_cap_read", tb_rt_cap_read}, {"__rt_cap_close", tb_rt_cap_close}, {"__rt_run", tb_rt_run}, {"__rt_exec", tb_rt_exec}, {"__rt_spawn", tb_rt_spawn}, {"__rt_write", tb_rt_write}, {"__rt_readline", tb_rt_readline}, {"__rt_kill", tb_rt_kill}, {"__os_pid", tb_os_pid}, {"__os_kill", tb_os_kill}, {"__zlib", tb_zlib}, {"pcm_decode", tb_pcm_decode}, {"pcm_encode", tb_pcm_encode}, {"flac_decode", tb_flac_decode}, {"audio_device", tb_audio_out}, {"__card", tb_card}, {"gpu_sync", tb_gpu_sync},
    {NULL, NULL}};
/* the maths built-ins of the core take tensors and nodes through these */
static const TEnt tensor_overrides[] = {
    {"exp", tb_t_exp}, {"log", tb_t_log}, {"sqrt", tb_t_sqrt}, {"sin", tb_t_sin}, {"cos", tb_t_cos},
    {"tan", tb_t_tan}, {"tanh", tb_t_tanh}, {"abs", tb_t_abs}, {"floor", tb_t_floor}, {"ceil", tb_t_ceil},
    {"log1p", tb_t_log1p}, {"expm1", tb_t_expm1}, {"asin", tb_t_asin}, {"acos", tb_t_acos}, {"atan", tb_t_atan},
    {"sinh", tb_t_sinh}, {"cosh", tb_t_cosh}, {"log2", tb_t_log2}, {"log10", tb_t_log10}, {"erf", tb_t_erf},
    {"isnan", tb_t_isnan}, {"isfinite", tb_t_isfinite}, {"sum", tb_sum_bi}, {"max", tb_max_bi}, {"min", tb_min_bi},
    {NULL, NULL}};
#include "apsi_crypto.c"
#include "apsi_pqc.c"
#include "apsi_pqclib.c"
#include "apsi_netgame.c"
#include "apsi_netglue.c"
#include "apsi_linalg.c"
#include "apsi_lib.c"
#include "apsi_frame.c"
#include "apsi_capture.c"
#include "apsi_zlib.c"
#include "apsi_pcm.c"
#include "apsi_sqlite.c"
#include "apsi_net.c"
#include "apsi_cplx.c"
#include "apsi_dec.c"
#include "apsi_re.c"
#include "apsi_vk.c"
#include "apsi_vkglue.c"
#include "apsi_vkgfx.c"
#include "apsi_gfxglue.c"
ABuiltinFn a_tensor_builtin(const char *name, int override_only) {
    for (const TEnt *e = tensor_overrides; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    if (override_only) return NULL;
    if (name[0] == '_' && name[1] == '_') for (const TEnt *e = lib_builtins; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    if (name[0] == '_' && name[1] == '_') for (const TEnt *e = gfx_builtins; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    if (name[0] == '_' && name[1] == '_') for (const TEnt *e = ng_builtins; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    for (const TEnt *e = lib_globals; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    for (const TEnt *e = tensor_builtins; e->name; e++) if (!strcmp(e->name, name)) return e->fn;
    return NULL;
}
void a_tensor_mark(AObj *o) {
    if (o->kind == O_TENSOR) { if (((ATensor *)o)->base) a_mark_value(a_obj(((ATensor *)o)->base)); return; }
    if (o->kind == O_NODE) { ANode *n = (ANode *)o; a_mark_value(n->val); a_mark_value(n->a); a_mark_value(n->b); a_mark_value(n->x); a_mark_value(n->grad); }
}
void a_tensor_each(AObj *o, void (*f)(AV)) {       /* its references, for the incremental old-object marking */
    if (o->kind == O_TENSOR) { if (((ATensor *)o)->base) f(a_obj(((ATensor *)o)->base)); return; }
    if (o->kind == O_NODE) { ANode *n = (ANode *)o; f(n->val); f(n->a); f(n->b); f(n->x); f(n->grad); }
}
size_t a_tensor_bytes(AObj *o) {   /* the host memory its own buffer holds (none when it shares one, or maps a file) */
    ATensor *t = (ATensor *)o;
    if (o->kind != O_TENSOR || t->base || t->dev || t->pad == 2) return 0;
    return (size_t)t->n * (size_t)dt_size[t->dt];
}
void a_tensor_free(AObj *o) { if (o->kind == O_TENSOR) tfree(o); }
void a_tensor_init(void) { a_tensor_random = t_random; (void)tmark; }

/* ---- C functions: a tensor's buffer handed to C without a copy (C may write into it) */
void *a_tensor_ptr(AV v, int kind, const char *what) {
    /* kind: 0 f64, 1 f32, 2 i64, 3 i32, 4 u8 / void (any) */
    if (a_is(v, O_STR) && kind == 4) return ((AStr *)v.o)->s;
    if (!is_t(v)) a_error("TypeError", "%s takes a tensor", what);
    ATensor *t = TT(v);
    if (t->dev) a_error("TypeError", "%s: this tensor is on the GPU; to_host() it first", what);
    int want = kind == 0 ? DT_F64 : kind == 1 ? DT_F32 : kind == 2 ? DT_I64 : -1;
    if (kind == 3) a_error("TypeError", "%s: int32 tensors are not available natively; use ptr_i64", what);
    if (want >= 0 && t->dt != want) a_error("TypeError", "%s needs a %s tensor, not %s", what, dt_name[want], dt_name[t->dt]);
    return t->p;
}

/* x[i, j] and x[i, j] = v on a 2-d tensor in the computer's memory, without building the (i, j) tuple: the loops of
   matrix code read and write elements this way millions of times. Anything else goes the general way. */
AV a_getitem2(AV o, AV i, AV j) {
    if (o.t == T_OBJ && o.o->kind == O_TENSOR && i.t == T_INT && j.t == T_INT) {
        ATensor *a = (ATensor *)o.o;
        if (a->nd == 2 && !a->dev) return t_scalar(a, idx_norm(i.i, a->sh[0]) * a->sh[1] + idx_norm(j.i, a->sh[1]));
    }
    AV ij[2] = {i, j};
    int sp = a_ntmp; AV t = a_tuple(2, ij); A_PUSH(t);
    AV r = a_getitem(o, t); a_ntmp = sp; return r;
}
void a_setitem2(AV o, AV i, AV j, AV v) {
    if (o.t == T_OBJ && o.o->kind == O_TENSOR && i.t == T_INT && j.t == T_INT) {
        ATensor *a = (ATensor *)o.o;
        if (a->nd == 2 && !a->dev && (((a->dt == DT_F64 || a->dt == DT_F32) && (v.t == T_FLOAT || v.t == T_INT)) ||
                                     (a->dt == DT_I64 && v.t == T_INT))) {
            int64_t k = idx_norm(i.i, a->sh[0]) * a->sh[1] + idx_norm(j.i, a->sh[1]);
            if (a->dt == DT_I64) ((int64_t *)a->p)[k] = v.i;
            else t_set(a, k, v.t == T_FLOAT ? v.f : (double)v.i);
            return;
        }
    }
    AV ij[2] = {i, j};
    int sp = a_ntmp; AV t = a_tuple(2, ij); A_PUSH(t);
    a_setitem(o, t, v); a_ntmp = sp;
}
