/* Apsi native runtime (see apsi_rt.h). */
#if defined(__APPLE__) && !defined(__ANXC__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 600                   /* (macOS's SDK hides getcontext / makecontext / swapcontext without it) */
#define _DARWIN_C_SOURCE 1                  /* (and keeps everything else the SDK declares) */
#endif
#include "apsi_rt.h"
#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <stdbool.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif

/* =================================================================== memory: reference counts, no collector */
AFrame *a_frame = NULL;
size_t a_allocated = 0, a_threshold = 4u << 20;      /* bytes allocated between two safe points that free (APSI_MEM_MB) */
typedef struct ARoots { AV *slots; int n; struct ARoots *next; } ARoots;
static ARoots *a_roots = NULL;
AHandler *a_handler = NULL;
AV *a_tmp = NULL; int a_tmpcap = 0;
int a_ntmp = 0;
void a_overflow(void) {                     /* the temporary-root stack is full: grow it, up to a hard cap */
    if (a_tmpcap >= (1 << 24) && a_ntmp >= a_tmpcap) {
        a_ntmp = a_tmpcap - 4096;              /* room to build the error; the handler restores its own depth */
        a_error("RecursionError", "maximum recursion depth exceeded (too many live temporaries)");
    }
    int cap = a_tmpcap ? a_tmpcap * 2 : 65536;
    AV *t = (AV *)realloc(a_tmp, (size_t)cap * sizeof(AV));
    if (!t) { fprintf(stderr, "MemoryError: out of memory\n"); exit(1); }
    a_tmp = t; a_tmpcap = cap;
}
AV a_exc;
const char *a_file = "", *a_source = "";

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "MemoryError: out of memory\n"); exit(3); }
    return p;
}
static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) { fprintf(stderr, "MemoryError: out of memory\n"); exit(3); }
    return q;
}

/* small objects come from free lists by size class (16 bytes apart, up to 256): most objects are small and short-lived,
   and taking one back from a list costs far less than malloc + free each time */
#define POOL_CLASSES 24          /* up to 384 bytes: a small dict (320) too */
#define POOL_KEEP 65536                         /* at most this many spare objects per class are kept */
static AObj *pool_free[POOL_CLASSES + 1]; static int pool_n[POOL_CLASSES + 1];
/* an empty class gets a block of 64 KB cut into objects of its size: one malloc for hundreds of objects. They go back
   to the class's list when collected (never to free()), so a long-running program reuses them */
static void pool_refill(unsigned cls) {
    size_t sz = cls * 16, n = 65536 / sz;
    char *blk = (char *)xmalloc(sz * n);
    for (size_t i = 0; i < n; i++) {
        AObj *o = (AObj *)(blk + i * sz); o->slab = 1; o->gcnext = pool_free[cls]; pool_free[cls] = o;
    }
    pool_n[cls] += (int)n;
}
static void free_obj(AObj *o);
static void *a_alloc_z(size_t size, AKind kind, size_t zero);
void *a_alloc(size_t size, AKind kind) { return a_alloc_z(size, kind, (size_t)-1); }
/* APSI_MEM_VERIFY=1: every live object in a set, and at each safe point every count checked against the
   references objects really hold (a count too low is a store that was not counted: reported, then abort) */
static int mem_stats = -1, mem_verify = -1;
static uintptr_t *vs_k = NULL; static uint32_t *vs_c = NULL; static size_t vs_cap = 0, vs_n = 0;
#define VS_DEAD ((uintptr_t)1)
static size_t vs_slot(uintptr_t k) { uint64_t h = (uint64_t)k * 0x9e3779b97f4a7c15ull; return (size_t)(h >> 20) & (vs_cap - 1); }
static void vs_add(AObj *o);
static void vs_grow(void) {
    uintptr_t *ok = vs_k; size_t oc = vs_cap;
    vs_cap = vs_cap ? vs_cap * 2 : (1u << 16); vs_k = (uintptr_t *)calloc(vs_cap, sizeof(uintptr_t)); free(vs_c); vs_c = (uint32_t *)calloc(vs_cap, sizeof(uint32_t)); vs_n = 0;
    for (size_t i = 0; i < oc; i++) if (ok[i] > VS_DEAD) vs_add((AObj *)ok[i]);
    free(ok);
}
static void vs_add(AObj *o) {
    if ((vs_n + 1) * 2 > vs_cap) vs_grow();
    size_t p = vs_slot((uintptr_t)o);
    while (vs_k[p] > VS_DEAD) p = (p + 1) & (vs_cap - 1);
    vs_k[p] = (uintptr_t)o; vs_n++;
}
static long vs_find(AObj *o) {
    if (!vs_cap) return -1;
    size_t p = vs_slot((uintptr_t)o);
    while (vs_k[p]) { if (vs_k[p] == (uintptr_t)o) return (long)p; p = (p + 1) & (vs_cap - 1); }
    return -1;
}
static void vs_del(AObj *o) { long p = vs_find(o); if (p >= 0) { vs_k[p] = VS_DEAD; vs_n--; } }
/* zero: how many leading bytes are cleared (the rest the caller fills; -1: all) */
static void *a_alloc_z(size_t size, AKind kind, size_t zero) {
    AObj *o;
    unsigned cls = size <= 16 * POOL_CLASSES ? (unsigned)((size + 15) / 16) : 0;
    if (cls && !pool_free[cls]) pool_refill(cls);
    int slab = 0;
    if (cls) { o = pool_free[cls]; pool_free[cls] = o->gcnext; pool_n[cls]--; slab = o->slab; }
    else o = (AObj *)xmalloc(size);
    size_t z = cls ? cls * 16 : size, nz = zero < z ? zero : z;
    if (cls && nz == z) {                          /* a pool size: cleared by stores of a known count (no call) */
        switch (cls) {
        #define Z(k) case k: memset(o, 0, 16 * k); break;
        Z(1) Z(2) Z(3) Z(4) Z(5) Z(6) Z(7) Z(8) Z(9) Z(10) Z(11) Z(12) Z(13) Z(14) Z(15) Z(16) Z(17) Z(18) Z(19) Z(20) Z(21) Z(22) Z(23) Z(24)
        #undef Z
        default: memset(o, 0, nz);
        }
    } else memset(o, 0, nz);
    o->slab = (uint8_t)slab;
    o->pool = (uint8_t)cls;
    o->kind = (uint8_t)kind;
    o->mark = 0;
    o->rc = 0;                                     /* no object holds it yet: in the table of the ones at 0 */
    a_zct(o);
    if (mem_verify) { if (mem_verify < 0) { const char *v = getenv("APSI_MEM_VERIFY"); mem_verify = v && *v && *v != '0'; } if (mem_verify > 0) vs_add(o); }
    a_allocated += size;
    return o;
}

void a_note_alloc(size_t bytes) { a_allocated += bytes; }
void a_root(AV *slots, int n) {
    ARoots *r = (ARoots *)xmalloc(sizeof(ARoots));
    r->slots = slots; r->n = n; r->next = a_roots; a_roots = r;
}

/* the class objects of the built-in exceptions (kept alive as roots) */
#define A_NEXC 47
static AV a_exc_classes[A_NEXC];
static AV a_object_cls;                       /* `object`: object() a bare value, object.__new__(C) an empty C */
static A_CC AV b_object_new(int n, AV *a, ADict *kw, AV self);
static AV builtin_dunder(AV o, const char *name);
static A_CC AV b_int_from_bytes(int n, AV *a, ADict *kw, AV self);
static A_CC AV b_float_fromhex(int n, AV *a, ADict *kw, AV self);
static AV a_intern(const char *name);
static A_CC AV m_dict_update(int n, AV *a, ADict *kw, AV s);
static const char *a_exc_names[A_NEXC] = {
    "BaseException", "Exception", "ArithmeticError", "ZeroDivisionError", "OverflowError", "ValueError", "TypeError",
    "LookupError", "IndexError", "KeyError", "AttributeError", "NameError", "RuntimeError", "NotImplementedError",
    "StopIteration", "AssertionError", "UnitError", "OSError", "RecursionError", "KeyboardInterrupt",
    "FloatingPointError", "FileNotFoundError", "FileExistsError", "PermissionError", "TimeoutError", "ConnectionError",
    "UnicodeError", "MemoryError", "EOFError", "ImportError", "ShapeError", "UserError", "IsADirectoryError",
    "ModuleNotFoundError", "UnicodeDecodeError", "UnicodeEncodeError", "ConnectionRefusedError", "ConnectionResetError",
    "ConnectionAbortedError", "BrokenPipeError", "NotADirectoryError", "SystemExit", "GeneratorExit", "InvalidOperation", "DivisionByZero", "StopAsyncIteration",
    "UnboundLocalError"};
static const int a_exc_base[A_NEXC] = {-1, 0, 1, 2, 2, 1, 1, 1, 7, 7, 1, 1, 1, 12, 1, 1, 5, 1, 12, 0,
    2, 17, 17, 17, 17, 17, 5, 1, 1, 1, 5, 12, 17, 29, 26, 26, 25, 25, 25, 25, 17, 0, 0, 2, 3, 1, 11};

struct AGen; static void gen_free(struct AGen *g); static const char *gen_name(AObj *o);
static AStr *off_str;
static void free_obj(AObj *o) {
    if ((AObj *)off_str == o) off_str = NULL;           /* the remembered place belonged to this string */
    if (mem_verify > 0) vs_del(o);
    switch (o->kind) {
    case O_LIST: case O_TUPLE: if (((AList *)o)->v != (AV *)((AList *)o + 1)) free(((AList *)o)->v); break;
    case O_DICT: case O_SET: { ADict *d = (ADict *)o; if (d->e != d->ie) free(d->e); if (d->idx != d->iidx) free(d->idx); break; }
    case O_INST: {                                     /* the fields' dict made inside it: its tables */
        ADict *d = ((AInst *)o)->attrs;
        if (d && d->owner == o) { if (d->e != d->ie) free(d->e); if (d->idx != d->iidx) free(d->idx); }
        break;
    }
    case O_FUNC: free(((AFunc *)o)->cells); free(((AFunc *)o)->defaults); break;
    case O_CLASS: free(((AClass *)o)->fields); free(((AClass *)o)->mro); free(((AClass *)o)->bases); free(((AClass *)o)->proto); free(((AClass *)o)->bp_e); free(((AClass *)o)->bp_idx); break;
    case O_GEN: gen_free((struct AGen *)o); break;
    case O_TENSOR: a_tensor_free(o); break;
    default: break;
    }
    unsigned cls = o->pool;
    if (cls && (o->slab || pool_n[cls] < POOL_KEEP)) { o->gcnext = pool_free[cls]; pool_free[cls] = o; pool_n[cls]++; return; }
    free(o);
}

static void push_obj(AObj ***v, size_t *n, size_t *cap, AObj *o) {
    if (*n == *cap) { *cap = *cap ? *cap * 2 : 1024; *v = (AObj **)xrealloc(*v, sizeof(AObj *) * *cap); }
    (*v)[(*n)++] = o;
}
/* An object's references to others: the ones its count is kept for (every store into a list, a dict, a field, a
   cell ... counts the value it puts there: a_put / a_own). A generator's frames are not counted: while the
   generator lives they are held the way a running function's frame is (below). */
typedef void (*AVisit)(AV v);
void a_tensor_each(AObj *o, void (*f)(AV));
/* the values an object holds: each_child calls f on each; drop_children releases each (a_drop, inline: the
   freeing pass does this for every object it frees) */
#define EACH_CHILD_BODY(f) \
    switch (o->kind) { \
    case O_LIST: case O_TUPLE: { AList *l = (AList *)o; for (int64_t i = 0; i < l->len; i++) f(l->v[i]); return; } \
    case O_DICT: case O_SET: { \
        ADict *d = (ADict *)o; \
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { f(d->e[i].k); f(d->e[i].v); } else if ((uint8_t)d->e[i].v.tw == A_RESERVED) f(d->e[i].k); \
        return; \
    } \
    case O_FUNC: { \
        AFunc *fn = (AFunc *)o; \
        for (int i = 0; i < fn->ncells; i++) if (fn->cells[i]) f(a_obj(fn->cells[i])); \
        for (int i = 0; i < fn->ndef; i++) f(fn->defaults[i]); \
        return; \
    } \
    case O_CELL: f(((ACell *)o)->v); return; \
    case O_CLASS: { \
        AClass *c = (AClass *)o; \
        if (c->name) f(a_obj(c->name)); \
        for (int i = 0; i < c->ntmpl; i++) if (c->tmpl[i]) f(a_obj(c->tmpl[i])); \
        for (int64_t i = 0; i < c->bp_n; i++) if (c->bp_e[i].k.t == T_OBJ && c->bp_e[i].k.o) f(c->bp_e[i].k); \
        for (int i = 0; i < c->nfields; i++) if (c->fields[i]) f(a_obj(c->fields[i])); \
        if (c->attrs) f(a_obj(c->attrs)); \
        for (int i = 0; i < c->nbases; i++) if (c->bases[i]) f(a_obj(c->bases[i])); \
        return; \
    } \
    case O_INST: { \
        AInst *s = (AInst *)o; f(a_obj(s->cls)); \
        ADict *d = s->attrs; \
        if (d->owner == o) { for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { f(d->e[i].k); f(d->e[i].v); } else if ((uint8_t)d->e[i].v.tw == A_RESERVED) f(d->e[i].k); } \
        else f(a_obj(d)); \
        return; \
    } \
    case O_BOUND: { ABound *b = (ABound *)o; f(b->self); f(b->fn); return; } \
    case O_BUILTIN: f(((ABuiltin *)o)->self); return; \
    case O_ITER: { AIter *it = (AIter *)o; f(it->src); f(it->aux); return; } \
    case O_SLICE: { ASlice *sl = (ASlice *)o; f(sl->lo); f(sl->hi); f(sl->step); return; } \
    case O_QTY: f(((AQty *)o)->tv); if (((AQty *)o)->dtext) f(a_obj(((AQty *)o)->dtext)); return; \
    case O_BYTEARRAY: f(((ABArr *)o)->data); return; \
    case O_NODE: case O_TENSOR: a_tensor_each(o, f); return; \
    default: return; \
    }
static void each_child(AObj *o, AVisit f) {
    EACH_CHILD_BODY(f)
}
static void drop_children(AObj *o) {
    EACH_CHILD_BODY(a_drop)
}
/* the table of objects at 0 (held by no object): each is freed at a safe point unless a frame, a global, a
   temporary or a live generator holds it; a freed object releases what it held, which may free those in turn */
#define M_ZCT 16
#define M_ROOT 32
static AObj **zct = NULL; static size_t zct_n = 0, zct_cap = 0;
void a_zct(AObj *o) { if (!(o->mark & M_ZCT)) { o->mark |= M_ZCT; push_obj(&zct, &zct_n, &zct_cap, o); } }
static AObj **rooted = NULL; static size_t rooted_n = 0, rooted_cap = 0;
static void root_v(AV v) { if (v.t == T_OBJ && v.o && !(v.o->mark & M_ROOT)) { v.o->mark |= M_ROOT; push_obj(&rooted, &rooted_n, &rooted_cap, v.o); } }
static void gens_each(AVisit f);
static void gen_callers_each(AVisit f);
static void roots_each(AVisit f) {
    for (AFrame *fr = a_frame; fr; fr = fr->prev) for (int i = 0; i < fr->n; i++) f(fr->slots[i]);
    for (ARoots *r = a_roots; r; r = r->next) for (int i = 0; i < r->n; i++) f(r->slots[i]);
    for (int i = 0; i < A_NEXC; i++) f(a_exc_classes[i]);
    f(a_object_cls); f(a_exc);
    for (int i = 0; i < a_ntmp; i++) f(a_tmp[i]);
    gen_callers_each(f);
    gens_each(f);
}
static long mem_passes; static double mem_total, mem_max; static long mem_freed, mem_kind[32];
static double mem_now_s(void);
static void mem_report(void) {
    fprintf(stderr, "[apsi mem] %ld passes, %ld objects freed, %.1f ms in all, longest %.2f ms\n", mem_passes, mem_freed, mem_total * 1e3, mem_max * 1e3);
    static const char *kn[] = {"?", "str", "list", "tuple", "dict", "set", "function", "class", "object", "bound method", "range",
        "iterator", "cell", "builtin", "slice", "quantity", "generator", "tensor", "node", "bytes", "complex", "ctensor", "bytearray", "decimal", "big int"};
    fprintf(stderr, "[apsi mem] freed by kind:");
    for (int k = 0; k < 32; k++) if (mem_kind[k]) fprintf(stderr, " %s %ld", k < 25 ? kn[k] : "?", mem_kind[k]);
    fprintf(stderr, "\n");
}
static void mem_check(void);
static void a_reclaim(void) {
    if (mem_stats < 0) { const char *e = getenv("APSI_MEM_STATS"); mem_stats = e && *e && *e != '0'; if (mem_stats) atexit(mem_report); }
    double t0 = mem_stats ? mem_now_s() : 0;
    if (mem_verify) mem_check();
    rooted_n = 0;
    roots_each(root_v);
    for (size_t i = 0; i < zct_n; i++) {               /* (the table grows while it is read: released ones join it) */
        AObj *o = zct[i];
        if (o->rc == 0 && !(o->mark & M_ROOT)) {
            if (o->kind == O_DICT && ((ADict *)o)->owner) { zct[i] = NULL; o->mark &= (uint8_t)~M_ZCT; continue; }   /* (an object's own fields: it) */
            drop_children(o);
            if (mem_stats) mem_kind[o->kind & 31]++;
            free_obj(o); zct[i] = NULL; mem_freed++;
        }
    }
    size_t k = 0;                                      /* the ones still at 0 (held by the stack) stay for the next time */
    for (size_t i = 0; i < zct_n; i++) { AObj *o = zct[i]; if (!o) continue; if (o->rc == 0) zct[k++] = o; else o->mark &= (uint8_t)~M_ZCT; }
    zct_n = k;
    for (size_t i = 0; i < rooted_n; i++) rooted[i]->mark &= (uint8_t)~M_ROOT;
    a_allocated = 0;
    if (mem_stats) { double dt = mem_now_s() - t0; mem_total += dt; if (dt > mem_max) mem_max = dt; mem_passes++; }
}
#include <time.h>
static double mem_now_s(void) { struct timespec ts; timespec_get(&ts, TIME_UTC); return ts.tv_sec + ts.tv_nsec * 1e-9; }
void a_gc_full(void) { a_reclaim(); }
/* APSI_MEM_MB: megabytes allocated between two safe points that free */
void a_gc_config(void) {
    const char *e = getenv("APSI_MEM_MB"); if (e && atoi(e) > 0) a_threshold = (size_t)atoi(e) << 20;
    if (mem_verify < 0) { const char *v = getenv("APSI_MEM_VERIFY"); mem_verify = v && *v && *v != '0'; }
}
static int vf_parent; static long vf_bad;
static void vf_edge(AV v) {
    if (v.t != T_OBJ || !v.o) return;
    AObj *o = a_rc_of(v.o);
    long p = vs_find(o);
    if (p < 0) { if (vf_bad++ < 20) fprintf(stderr, "[apsi mem verify] an object of kind %d holds a freed object (or one made before the check began)\n", vf_parent); return; }
    vs_c[p]++;
}
static AObj *vf_holder; static int vf_shown;
static void vf_who(AV v) {
    if (v.t != T_OBJ || !v.o || vf_shown >= 10) return;
    AObj *o = a_rc_of(v.o); long p = vs_find(o);
    if (p >= 0 && o->rc < vs_c[p]) {
        vf_shown++;
        if (vf_holder->kind == O_LIST) { AList *h = (AList *)vf_holder; fprintf(stderr, "[apsi mem verify]   holder rc %u items:", vf_holder->rc);
            for (int64_t i = 0; i < h->len && i < 8; i++) fprintf(stderr, " %d/%lld", h->v[i].t == T_OBJ ? h->v[i].o->kind : -(int)h->v[i].t,
                h->v[i].t == T_OBJ && (h->v[i].o->kind == O_LIST || h->v[i].o->kind == O_TUPLE) ? (long long)((AList *)h->v[i].o)->len : -1LL); fprintf(stderr, "\n"); }
        fprintf(stderr, "[apsi mem verify]   held by a kind %d object (len %lld): kind %d%s%.40s%s len %lld, first kind %d\n", vf_holder->kind,
                (vf_holder->kind == O_LIST || vf_holder->kind == O_TUPLE) ? (long long)((AList *)vf_holder)->len : -1LL, o->kind,
                o->kind == O_STR ? " \"" : "", o->kind == O_STR ? ((AStr *)o)->s : "", o->kind == O_STR ? "\"" : "",
                (o->kind == O_LIST || o->kind == O_TUPLE) ? (long long)((AList *)o)->len : -1LL,
                (o->kind == O_LIST || o->kind == O_TUPLE) && ((AList *)o)->len ? (((AList *)o)->v[0].t == T_OBJ ? ((AList *)o)->v[0].o->kind : -(int)((AList *)o)->v[0].t) : 0);
    }
}
static void mem_check(void) {                      /* every count against the references really held */
    if (!vs_cap) return;
    memset(vs_c, 0, sizeof(uint32_t) * vs_cap); vf_bad = 0;
    for (size_t i = 0; i < vs_cap; i++) if (vs_k[i] > VS_DEAD) {
        AObj *o = (AObj *)vs_k[i];
        if (o->kind == O_DICT && ((ADict *)o)->owner) continue;     /* (its entries: the object's) */
        vf_parent = o->kind; each_child(o, vf_edge);
    }
    long low = 0, high = 0;
    for (size_t i = 0; i < vs_cap; i++) if (vs_k[i] > VS_DEAD) {
        AObj *o = (AObj *)vs_k[i];
        if (o->rc < vs_c[i]) { if (low++ < 20) fprintf(stderr, "[apsi mem verify] an object of kind %d counts %u references, %u are held (a store not counted)\n", o->kind, o->rc, vs_c[i]); }
        else if (o->rc > vs_c[i]) high++;
    }
    if (high && getenv("APSI_MEM_VERIFY") && atoi(getenv("APSI_MEM_VERIFY")) > 1) fprintf(stderr, "[apsi mem verify] %ld objects count more references than are held (kept too long)\n", high);
    if (low) {                                         /* who holds them: the kind of each holder */
        int shown = 0;
        for (size_t i = 0; i < vs_cap && shown < 10; i++) if (vs_k[i] > VS_DEAD) {
            AObj *o = (AObj *)vs_k[i];
            if (o->kind == O_DICT && ((ADict *)o)->owner) continue;
            vf_holder = o; each_child(o, vf_who); shown = vf_shown;
        }
    }
    if (low || vf_bad) {
        for (AFrame *f = a_frame; f; f = f->prev) fprintf(stderr, "[apsi mem verify]   in %s (line %d)\n", f->name ? f->name : "?", f->pos >> 12);
        fprintf(stderr, "[apsi mem verify] %ld counts too low, %ld references to freed objects\n", low, vf_bad); abort();
    }
}
extern size_t a_dev_since, a_dev_limit;
void a_gc_now(void) { a_reclaim(); a_dev_since = 0; }

static _Noreturn void a_key_error(AV k);
#define QTY(v) ((AQty *)(v).o)
static int same_dim(const int16_t *a, const int16_t *b);
static int is_zero_num(AV v);
struct SB;
static void qty_text(struct SB *b, AQty *q, const char *spec);
static AV qty_binop(int op, AV a, AV b); static int qt(AV v); static AV qval(AV v);
AV a_qty_make(AV val, const int16_t *dim); AV a_qty_cmp(int op, AV a, AV b);
static AV qty_builtin(ABuiltin *f, int n, AV *a, ADict *kw);
static double qty_same(AV a, AV b, const char *verb, int *ok);
static int num(AV v); static double fval(AV v); static const char *tname(AV v); static const char *opname(int op);
/* =================================================================== strings */
static uint64_t fnv(const char *s, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
    return h ? h : 1;
}
static int64_t utf8_count(const char *s, int64_t n, int *ascii) {
    int64_t i = 0;                                   /* ASCII text, eight bytes at a time */
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, s + i, 8); if (w & 0x8080808080808080ull) break; }
    for (; i < n && !((unsigned char)s[i] & 0x80); i++) {}
    if (i == n) { *ascii = 1; return n; }
    int64_t c = i; *ascii = 0;
    for (; i < n; i++) if ((((unsigned char)s[i]) & 0xC0) != 0x80) c++;
    return c;
}
/* an integer in decimal: what printf("%lld") writes, without printf */
static int fmt_i64(char *t, int64_t v) {
    static const char d2[201] = "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
                                "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
                                "8081828384858687888990919293949596979899";
    char buf[24]; int k = 0; uint64_t u = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    while (u >= 100) { unsigned r = (unsigned)(u % 100); u /= 100; buf[k++] = d2[2 * r + 1]; buf[k++] = d2[2 * r]; }
    do { buf[k++] = (char)('0' + u % 10); u /= 10; } while (u);
    int n = 0; if (v < 0) t[n++] = '-';
    while (k) t[n++] = buf[--k];
    t[n] = 0; return n;
}
AV a_strn(const char *s, int64_t n) {
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)n + 1, O_STR);
    memcpy(o->s, s, (size_t)n); o->s[n] = 0; o->len = n;
    o->nchars = utf8_count(o->s, n, &o->ascii);
    return a_obj(o);
}
AV a_str(const char *s) { return a_strn(s, (int64_t)strlen(s)); }
static AV str_ascii(const char *s, int64_t n) {           /* a piece of ASCII text: no counting */
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)n + 1, O_STR);
    memcpy(o->s, s, (size_t)n); o->s[n] = 0; o->len = n; o->nchars = n; o->ascii = 1;
    return a_obj(o);
}
AV a_bytes(const char *s, int64_t n) {
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)n + 1, O_BYTES);
    if (n) memcpy(o->s, s, (size_t)n);
    o->s[n] = 0; o->len = n; o->nchars = n; o->ascii = 1;
    return a_obj(o);
}
#define STR(v) ((AStr *)(v).o)
#define BA(v) ((ABArr *)(v).o)
static AV ba_new(const char *s, int64_t n) {
    int64_t cap = n < 8 ? 8 : n;
    int sp = a_ntmp;
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)cap + 1, O_BYTES);
    if (n) memcpy(o->s, s, (size_t)n);
    o->s[n] = 0; o->len = n; o->nchars = n; o->ascii = 1;
    A_PUSH(a_obj(o));
    ABArr *b = (ABArr *)a_alloc(sizeof(ABArr), O_BYTEARRAY); b->data = a_obj(o); a_own(b->data); b->cap = cap;
    a_ntmp = sp; return a_obj(b);
}
static void ba_reserve(AV v, int64_t need) {
    ABArr *b = BA(v); if (need <= b->cap) return;
    int64_t cap = b->cap * 2 > need ? b->cap * 2 : need;
    AStr *old = STR(b->data);
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)cap + 1, O_BYTES);
    memcpy(o->s, old->s, (size_t)old->len); o->len = old->len; o->s[o->len] = 0; o->nchars = o->len; o->ascii = 1;
    a_put(&b->data, a_obj(o)); b->cap = cap;
}
static AV ba_bytes(AV v) { return a_is(v, O_BYTEARRAY) ? BA(v)->data : v; }   /* the bytes in use (shared; read only) */
static AV ba_from(AV bytes) { return ba_new(STR(bytes)->s, STR(bytes)->len); }
static AV b_bytes_of(AV v);
#define LIST(v) ((AList *)(v).o)
#define DICT(v) ((ADict *)(v).o)

/* byte offset of code point i. A string with non-ASCII text remembers where the last lookup ended, so a loop that
   walks it (s[i] for i in range(len(s))) costs O(1) a step instead of O(i) */
static AStr *off_str = NULL; static int64_t off_ci = 0, off_bi = 0;
static int64_t str_off(AStr *s, int64_t i) {
    if (s->ascii) return i;
    if (i >= s->nchars) return s->len;
    int64_t c = 0, b = 0;
    if (off_str == s) {
        if (i >= off_ci) { c = off_ci; b = off_bi; }
        else if (off_ci - i < i) {                              /* nearer the last place than the start: back up */
            c = off_ci; b = off_bi;
            while (c > i) { b--; while (b > 0 && (((unsigned char)s->s[b]) & 0xC0) == 0x80) b--; c--; }
            off_ci = c; off_bi = b; return b;
        }
    }
    for (; b < s->len; b++) {
        if ((((unsigned char)s->s[b]) & 0xC0) != 0x80) { if (c == i) { off_str = s; off_ci = c; off_bi = b; return b; } c++; }
    }
    return s->len;
}

typedef struct SB { char *p; int64_t n, cap; } SB;
static void sb_put(SB *b, const char *s, int64_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2 + 16; b->p = (char *)xrealloc(b->p, (size_t)b->cap); }
    memcpy(b->p + b->n, s, (size_t)n); b->n += n; b->p[b->n] = 0;
}
static void sb_puts(SB *b, const char *s) { sb_put(b, s, (int64_t)strlen(s)); }
static AV sb_done(SB *b) { AV r = a_strn(b->p ? b->p : "", b->n); free(b->p); return r; }

/* =================================================================== containers */
static AList *new_list(int64_t n, AKind kind) {
    AList *l = (AList *)a_alloc(sizeof(AList), kind);
    l->cap = n > 4 ? n : 4; l->len = n;
    l->v = (AV *)xmalloc(sizeof(AV) * (size_t)l->cap);
    a_allocated += sizeof(AV) * (size_t)l->cap;
    return l;
}
AV a_list(int64_t n, AV *items) {
    AList *l = new_list(n, O_LIST);
    if (n) { memcpy(l->v, items, sizeof(AV) * (size_t)n); a_own_n(items, n); }
    return a_obj(l);
}
AV a_tuple(int64_t n, AV *items) {
    if (n > 0 && n <= 16) {                     /* a small tuple's items inside it: one allocation, not two */
        AList *l = (AList *)a_alloc_z(sizeof(AList) + sizeof(AV) * (size_t)n, O_TUPLE, sizeof(AList));
        l->len = l->cap = n; l->v = (AV *)(l + 1);
        for (int64_t i = 0; i < n; i++) { AV x = items[i]; a_own(x); l->v[i] = x; }   /* (a few items: no call) */
        return a_obj(l);
    }
    AList *l = new_list(n, O_TUPLE);
    if (n) { memcpy(l->v, items, sizeof(AV) * (size_t)n); a_own_n(items, n); }
    return a_obj(l);
}
void a_list_append(AList *l, AV v) {
    if (l->len == l->cap) {
        if (l->v == (AV *)(l + 1)) {            /* (a tuple's inline items, grown by code that builds one) */
            AV *nv = (AV *)xmalloc(sizeof(AV) * (size_t)(l->cap * 2 + 4)); memcpy(nv, l->v, sizeof(AV) * (size_t)l->len);
            l->cap = l->cap * 2 + 4; l->v = nv; a_allocated += sizeof(AV) * (size_t)l->cap;
        } else { l->cap *= 2; l->v = (AV *)xrealloc(l->v, sizeof(AV) * (size_t)l->cap); a_allocated += sizeof(AV) * (size_t)l->len; }
    }
    a_own(v);
    l->v[l->len++] = v;
}

static ADict *new_dict(AKind kind) {
    ADict *d = (ADict *)a_alloc(sizeof(ADict), kind);     /* zeroed: the inline entries are empty */
    d->cap = 4; d->e = d->ie;
    d->icap = 8; d->idx = d->iidx;
    for (int i = 0; i < 8; i++) d->idx[i] = -1;
    return d;
}
AV a_dict(void) { return a_obj(new_dict(O_DICT)); }
AV a_set(void) { return a_obj(new_dict(O_SET)); }

/* where a hash starts its search in the index: the high bits mixed down (FNV's low bits follow the low bits of the
   text's bytes, so keys like "w0" ... "w999" would crowd a few slots) */
static inline uint64_t slot_of(uint64_t h) { h ^= h >> 32; h *= 0x9e3779b97f4a7c15ull; return h ^ (h >> 29); }
/* the index is probed as CPython's dict: the start is the hash's low bits (an Int's hash is itself, so the keys
   0, 1, 2 ... sit side by side: no cache miss per key), then every step mixes in 5 more of the hash's bits, so
   keys of one pattern (multiples of 1024) do not pile up on one run of slots */
#define DPROBE_FIRST(h, mask) ((h) & (mask))
#define DPROBE_NEXT(p, perturb, mask) ((perturb) >>= 5, (p) = ((p) * 5 + 1 + (perturb)) & (mask))
static void dict_rehash(ADict *d) {
    /* compact the entries, then rebuild the index at twice the room */
    int64_t j = 0;
    for (int64_t i = 0; i < d->nent; i++) {
        if (d->e[i].used) d->e[j++] = d->e[i];
        else if ((uint8_t)d->e[i].v.tw == A_RESERVED) a_drop(d->e[i].k);       /* (a place held for a field: gone) */
    }
    d->nent = j;
    int64_t old = d->icap;
    while (d->icap < (d->len + 1) * 3) d->icap *= 2;
    if (d->len >= 0x7fffffff) a_error("MemoryError", "a dict or set of more than 2,147,483,647 entries");
    if (d->idx == d->iidx) { if (d->icap > 8) d->idx = (int32_t *)xmalloc(sizeof(int32_t) * (size_t)d->icap); }
    else if (d->icap != old) d->idx = (int32_t *)xrealloc(d->idx, sizeof(int32_t) * (size_t)d->icap);
    for (int64_t i = 0; i < d->icap; i++) d->idx[i] = -1;
    for (int64_t i = 0; i < d->nent; i++) {
        uint64_t mask = (uint64_t)(d->icap - 1), perturb = d->e[i].hash, p = DPROBE_FIRST(perturb, mask);
        while (d->idx[p] >= 0) DPROBE_NEXT(p, perturb, mask);
        d->idx[p] = (int32_t)i;
    }
}
static int64_t dict_find(ADict *d, AV k, uint64_t h, uint64_t *slot) {
    uint64_t mask = (uint64_t)(d->icap - 1), perturb = h, p = DPROBE_FIRST(h, mask);
    for (;;) {
        int64_t i = d->idx[p];
        if (i == -1) { if (slot) *slot = p; return -1; }
        if (i >= 0 && d->e[i].used && d->e[i].hash == h) {
            AV ek = d->e[i].k;
            if ((ek.t == k.t && ek.i == k.i) || (ek.t == T_OBJ && k.t == T_OBJ && ek.o->kind == O_STR && k.o->kind == O_STR
                    ? (STR(ek)->len == STR(k)->len && !memcmp(STR(ek)->s, STR(k)->s, (size_t)STR(k)->len)) : a_eq(ek, k))) { if (slot) *slot = p; return i; }
        }
        DPROBE_NEXT(p, perturb, mask);
    }
}
static inline uint64_t hash_of(AV k);
uint64_t a_cls_epoch = 1;                  /* moves on whenever a class's attributes change: the classes' cached __new__ / __init__ */
void a_dict_set(ADict *d, AV k, AV v) {
    if (d->is_cls) a_cls_epoch++;
    uint64_t h = hash_of(k), slot;
    int64_t i = dict_find(d, k, h, &slot);
    if (i >= 0) { a_put(&d->e[i].v, v); return; }
    if (d->len < d->nent && d->nent <= 32)             /* a place held for k (an object's field not yet set) */
        for (int64_t j = 0; j < d->nent; j++) {
            ADEnt *e = &d->e[j];
            if (!e->used && (uint8_t)e->v.tw == A_RESERVED && e->hash == h && a_eq(e->k, k)) {
                a_own(v); e->v = v; e->used = 1; d->len++; return;
            }
        }
    if ((d->nent + 1) * 3 > d->icap * 2 || d->nent + 1 > d->cap) {
        if (d->nent + 1 > d->cap) {
            d->cap *= 2;
            if (d->e == d->ie) { ADEnt *ne = (ADEnt *)xmalloc(sizeof(ADEnt) * (size_t)d->cap); memcpy(ne, d->ie, sizeof d->ie); d->e = ne; }
            else d->e = (ADEnt *)xrealloc(d->e, sizeof(ADEnt) * (size_t)d->cap);
        }
        dict_rehash(d);
        dict_find(d, k, h, &slot);
    }
    i = d->nent++;
    a_own(k); a_own(v);
    d->e[i].k = k; d->e[i].v = v; d->e[i].hash = h; d->e[i].used = 1;
    d->idx[slot] = (int32_t)i; d->len++;
}
static inline uint64_t hash_of(AV k) {          /* a string's hash is kept in it; an Int is its own (no call) */
    if (k.t == T_INT || k.t == T_BOOL) return (uint64_t)k.i;
    if (k.t == T_OBJ && k.o->kind == O_STR && ((AStr *)k.o)->hash) return ((AStr *)k.o)->hash;
    return a_hash(k);
}
int a_dict_get(ADict *d, AV k, AV *out) {
    if (d->nent <= 8 && k.t == T_OBJ && k.o->kind == O_STR) {   /* an instance's few fields: look along them */
        uint64_t h = hash_of(k); AStr *ks = (AStr *)k.o;
        for (int64_t j = 0; j < d->nent; j++) {
            ADEnt *e = &d->e[j];
            if (!e->used || e->hash != h || e->k.t != T_OBJ) continue;
            if (e->k.o == k.o || (e->k.o->kind == O_STR && ((AStr *)e->k.o)->len == ks->len && !memcmp(((AStr *)e->k.o)->s, ks->s, (size_t)ks->len))) {
                if (out) *out = e->v;
                return 1;
            }
        }
        return 0;
    }
    int64_t i = dict_find(d, k, hash_of(k), NULL);
    if (i < 0) return 0;
    if (out) *out = d->e[i].v;
    return 1;
}
int a_dict_del(ADict *d, AV k) {
    if (d->is_cls) a_cls_epoch++;
    uint64_t slot;
    int64_t i = dict_find(d, k, a_hash(k), &slot);
    if (i < 0) return 0;
    AV ok = d->e[i].k, ov = d->e[i].v;
    d->e[i].used = 0; d->e[i].k = A_NONE; d->e[i].v = A_NONE; d->idx[slot] = -2; d->len--;
    a_drop(ok); a_drop(ov);
    return 1;
}
static AV dict_get_str(ADict *d, const char *name) {
    AV k = a_intern(name), v;
    if (a_dict_get(d, k, &v)) return v;
    AV none; none.tw = 255; none.i = 0; return none;
}

AV a_range(int64_t a, int64_t b, int64_t step) {
    ARange *r = (ARange *)a_alloc(sizeof(ARange), O_RANGE);
    if (step == 0) a_error("ValueError", "range() step must not be zero");
    r->start = a; r->stop = b; r->step = step;
    return a_obj(r);
}
AV a_slice(AV lo, AV hi, AV step) {
    ASlice *s = (ASlice *)a_alloc(sizeof(ASlice), O_SLICE);
    s->lo = lo; s->hi = hi; s->step = step; a_own(lo); a_own(hi); a_own(step);
    return a_obj(s);
}
AV a_func(const char *name, AFnCode code, int ncells, int ndef) {
    AFunc *f = (AFunc *)a_alloc(sizeof(AFunc), O_FUNC);
    f->name = name; f->code = code; f->ncells = ncells; f->ndef = ndef; f->nreq = -1;
    f->cells = ncells ? (ACell **)xmalloc(sizeof(ACell *) * (size_t)ncells) : NULL;
    for (int i = 0; i < ncells; i++) f->cells[i] = NULL;
    f->defaults = ndef ? (AV *)xmalloc(sizeof(AV) * (size_t)ndef) : NULL;
    for (int i = 0; i < ndef; i++) f->defaults[i] = A_NONE;
    return a_obj(f);
}
/* xs.sort() in machine code: a stable merge sort of n numbers (kind 0: doubles, 1: int64) `stride` apart, as
   Python's sort orders them; 1 (nothing changed) when a double is a NaN */
#define SORT_BODY(T) { \
    T *a = (T *)xmalloc(sizeof(T) * (size_t)n * 2), *b = a + n; \
    for (int64_t i = 0; i < n; i++) a[i] = ((T *)p)[i * stride]; \
    for (int64_t w = 1; w < n; w *= 2) { \
        for (int64_t lo = 0; lo < n; lo += 2 * w) { \
            int64_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, k = lo; \
            while (i < mid && j < hi) b[k++] = a[j] < a[i] ? a[j++] : a[i++]; \
            while (i < mid) b[k++] = a[i++]; \
            while (j < hi) b[k++] = a[j++]; \
        } \
        T *t = a; a = b; b = t; \
    } \
    for (int64_t i = 0; i < n; i++) ((T *)p)[i * stride] = a[i]; \
    free(a < b ? a : b); }
int64_t apsi_sort_num(int64_t kind, void *p, int64_t n, int64_t stride) {
    if (n < 2) return 0;
    if (kind == 0) {
        for (int64_t i = 0; i < n; i++) if (((double *)p)[i * stride] != ((double *)p)[i * stride]) return 1;
        SORT_BODY(double)
    } else SORT_BODY(int64_t)
    return 0;
}

/* a function object like `body` (name, defaults, arity) whose calls go to `code` first: machine code for some
   argument types, which calls `body` (kept in its one cell) for the others */
AV a_func_fast(AV body, AFnCode code) {
    AFunc *b = (AFunc *)body.o;
    AV r = a_func(b->name, code, 1, b->ndef);
    AFunc *f = (AFunc *)r.o;
    for (int i = 0; i < b->ndef; i++) { f->defaults[i] = b->defaults[i]; a_own(f->defaults[i]); }
    f->nreq = b->nreq;
    f->cells[0] = a_cell(body); a_own(a_obj(f->cells[0]));
    return r;
}
ACell *a_cell(AV v) { ACell *c = (ACell *)a_alloc(sizeof(ACell), O_CELL); c->v = v; a_own(v); return c; }
AV a_builtin(const char *name, ABuiltinFn fn, AV self) {
    ABuiltin *b = (ABuiltin *)a_alloc(sizeof(ABuiltin), O_BUILTIN);
    b->name = name; b->fn = fn; b->self = self; a_own(self);
    return a_obj(b);
}
static AClass **c3_mro(AClass *c) {          /* Python's C3 linearisation of c's bases; NULL when there is none */
    int nl = c->nbases + 1, total = 1;
    AClass ***seq = (AClass ***)xmalloc(sizeof(AClass **) * (size_t)nl); int *at = (int *)xmalloc(sizeof(int) * (size_t)nl);
    for (int i = 0; i < c->nbases; i++) { seq[i] = c->bases[i]->mro; at[i] = 0; for (AClass **q = seq[i]; *q; q++) total++; }
    seq[nl - 1] = c->bases; at[nl - 1] = 0;          /* the bases themselves, in order (c->bases is NULL-ended too) */
    AClass **out = (AClass **)xmalloc(sizeof(AClass *) * (size_t)(total + 1)); int n = 0; out[n++] = c;
    for (;;) {
        int left = 0; AClass *pick = NULL;
        for (int i = 0; i < nl && !pick; i++) {
            AClass *h = seq[i][at[i]]; if (!h) continue; left = 1;
            int in_tail = 0;                          /* a good head is in no other list's tail */
            for (int j = 0; j < nl && !in_tail; j++) for (int k = at[j] + 1; seq[j][at[j]] && seq[j][k]; k++) if (seq[j][k] == h) { in_tail = 1; break; }
            if (!in_tail) pick = h;
        }
        if (!left) break;
        if (!pick) { free(seq); free(at); free(out); return NULL; }
        out[n++] = pick;
        for (int i = 0; i < nl; i++) if (seq[i][at[i]] == pick) at[i]++;
    }
    out[n] = NULL; free(seq); free(at); return out;
}
AV a_class(const char *name, AV base, int is_struct, int nfields, const char **fields) {
    AClass *c = (AClass *)a_alloc(sizeof(AClass), O_CLASS);
    /* base: a class, none, or a tuple of classes (class C(A, B)) */
    int nb = 0; AV *bv = &base;
    if (a_is(base, O_TUPLE) || a_is(base, O_LIST)) { nb = (int)LIST(base)->len; bv = LIST(base)->v; } else if (a_is(base, O_CLASS) || a_is(base, O_BUILTIN)) nb = 1;
    c->bases = (AClass **)xmalloc(sizeof(AClass *) * (size_t)(nb + 1)); c->nbases = 0; c->bkind = 0;
    for (int i = 0; i < nb; i++) {
        if (a_is(bv[i], O_BUILTIN)) {                 /* class C(dict) / (list) / (set): its objects hold one */
            const char *bn = ((ABuiltin *)bv[i].o)->name;
            int k = !strcmp(bn, "dict") ? O_DICT : !strcmp(bn, "list") ? O_LIST : !strcmp(bn, "set") ? O_SET :
                    !strcmp(bn, "tuple") ? O_TUPLE : 0;
            if (k && c->bkind && c->bkind != k) a_error("TypeError", "multiple bases have instance lay-out conflict");
            if (k) c->bkind = k;
            continue;                                 /* (other built-in types as bases: plain classes, as before) */
        }
        if (!a_is(bv[i], O_CLASS)) { if (bv[i].t == T_NONE) continue; a_error("TypeError", "a class's bases must be classes, not '%s'", tname(bv[i])); }
        if (((AClass *)bv[i].o)->bkind) {
            if (c->bkind && c->bkind != ((AClass *)bv[i].o)->bkind) a_error("TypeError", "multiple bases have instance lay-out conflict");
            c->bkind = ((AClass *)bv[i].o)->bkind;
        }
        for (int j = 0; j < c->nbases; j++) if ((AObj *)c->bases[j] == bv[i].o) a_error("TypeError", "duplicate base class %s", ((AClass *)bv[i].o)->name->s);
        c->bases[c->nbases++] = (AClass *)bv[i].o;
    }
    c->bases[c->nbases] = NULL;
    c->name = STR(a_str(name)); c->base = c->nbases ? c->bases[0] : NULL;
    if (c->nbases <= 1) {                             /* the common case: this class, then its base's order */
        int k = 0; if (c->base) for (AClass **q = c->base->mro; *q; q++) k++;
        c->mro = (AClass **)xmalloc(sizeof(AClass *) * (size_t)(k + 2)); c->mro[0] = c;
        for (int i = 0; i < k; i++) c->mro[i + 1] = c->base->mro[i];
        c->mro[k + 1] = NULL;
    } else if (!(c->mro = c3_mro(c))) {
        char b[512]; int k = 0; b[0] = 0;
        for (int i = 0; i < c->nbases && k < 400; i++) k += snprintf(b + k, sizeof b - (size_t)k, "%s%s", i ? ", " : "", c->bases[i]->name->s);
        a_error("TypeError", "Cannot create a consistent method resolution order (MRO) for bases %s", b);
    }
    c->attrs = new_dict(O_DICT); c->attrs->is_cls = 1; c->is_struct = is_struct; c->nfields = nfields; a_own(a_obj(c->attrs));
    c->fields = nfields ? (AStr **)xmalloc(sizeof(AStr *) * (size_t)nfields) : NULL;
    for (int i = 0; i < nfields; i++) { c->fields[i] = STR(a_str(fields[i])); a_own(a_obj(c->fields[i])); }
    a_own(a_obj(c->name));
    for (int i = 0; i < c->nbases; i++) a_own(a_obj(c->bases[i]));
    return a_obj(c);
}
static int _BIGPROTO_ON = 1;
static AV new_inst(AClass *c) {
    if (c->proto) {                                    /* the dict of a new object of this class, copied whole */
        AInst *s = (AInst *)a_alloc_z(sizeof(AInst) + sizeof(ADict), O_INST, sizeof(AInst) + sizeof(AObj));
        ADict *fd = (ADict *)(s + 1);
        memcpy((char *)fd + sizeof(AObj), (char *)c->proto + sizeof(AObj), sizeof(ADict) - sizeof(AObj));
        fd->h.kind = O_DICT; fd->e = fd->ie; fd->idx = fd->iidx; fd->owner = (AObj *)s;
        s->cls = c; s->attrs = fd; a_own(a_obj(c));
        for (int64_t i = 0; i < fd->nent; i++) a_own(fd->e[i].k);      /* (the places held for its fields) */
        return a_obj(s);
    }
    /* the object and the dict of its fields in one allocation (one pool block): one allocation per object */
    /* (cleared up to the dict's entries: the entries in use are written below or when set, the index here) */
    AInst *s = (AInst *)a_alloc_z(sizeof(AInst) + sizeof(ADict), O_INST, sizeof(AInst) + offsetof(ADict, ie));
    ADict *fd = (ADict *)(s + 1);
    fd->h.kind = O_DICT; fd->owner = (AObj *)s; fd->is_cls = 0;
    fd->cap = 4; fd->e = fd->ie; fd->icap = 8; fd->idx = fd->iidx;
    for (int i = 0; i < 8; i++) fd->iidx[i] = -1;
    s->cls = c; s->attrs = fd; a_own(a_obj(c));
    if (c->bp_e) {                                     /* 5 to 32 fields: their entries and index, copied whole */
        ADEnt *e = (ADEnt *)xmalloc(sizeof(ADEnt) * (size_t)c->bp_cap);
        int32_t *ix = (int32_t *)xmalloc(sizeof(int32_t) * (size_t)c->bp_icap);
        memcpy(e, c->bp_e, sizeof(ADEnt) * (size_t)c->bp_n);
        memcpy(ix, c->bp_idx, sizeof(int32_t) * (size_t)c->bp_icap);
        fd->e = e; fd->idx = ix; fd->cap = c->bp_cap; fd->icap = c->bp_icap; fd->nent = c->bp_n;
        for (int64_t i = 0; i < fd->nent; i++) a_own(fd->e[i].k);
        a_note_alloc(sizeof(ADEnt) * (size_t)c->bp_cap + sizeof(int32_t) * (size_t)c->bp_icap);
    }
    if (c->ntmpl > 0) {                                /* places for the fields its objects set, in their order */
        ADict *d = s->attrs;
        for (int j = 0; j < c->ntmpl; j++) {
            ADEnt *e = &d->e[j];
            AStr *k = (AStr *)c->tmpl[j];
            e->k.tw = T_OBJ; e->k.o = (AObj *)k; e->v.tw = A_RESERVED; e->v.i = 0; e->hash = k->hash; e->used = 0;
            a_own(e->k);
        }
        memcpy(d->iidx, c->tidx, sizeof d->iidx);       /* (the index as made once for the class) */
        d->nent = c->ntmpl;
    }
    if (c->bkind) {                                    /* the dict / list / set inside an object of class C(dict) */
        int sp = a_ntmp; AV o = a_obj(s); A_PUSH(o);
        AV v = c->bkind == O_LIST ? a_list(0, NULL) : c->bkind == O_TUPLE ? a_tuple(0, NULL) : a_obj(new_dict(c->bkind));
        a_dict_set(s->attrs, a_intern("\001base"), v); a_ntmp = sp;
    }
    return a_obj(s);
}
AV a_inst_base(AV o) {                                 /* that value, or tw 255 when o has none */
    AV v; v.tw = 255; v.i = 0;
    if (a_is(o, O_INST) && ((AInst *)o.o)->cls->bkind) a_dict_get(((AInst *)o.o)->attrs, a_intern("\001base"), &v);
    return v;
}
static AV a_bound(AV self, AV fn) {
    ABound *b = (ABound *)a_alloc(sizeof(ABound), O_BOUND);
    b->self = self; b->fn = fn; a_own(self); a_own(fn);
    return a_obj(b);
}

/* =================================================================== exceptions */
static int exc_index(const char *type) {
    for (int i = 0; i < A_NEXC; i++) if (!strcmp(a_exc_names[i], type)) return i;
    return 12;   /* RuntimeError */
}
static AStr *exc_kind(AClass *c) {            /* the nearest built-in kind; Exception, Error and a raised text: RuntimeError */
    A_EACH_CLASS(x, c)
        for (int i = 0; i < A_NEXC; i++) if ((AObj *)x == a_exc_classes[i].o) {
            if (i == 0 || i == 1 || i == 31) return ((AClass *)a_exc_classes[12].o)->name;
            return x->name;                   /* class Plain(ValueError): its kind is ValueError (as the Python host) */
        }
    return ((AClass *)a_exc_classes[12].o)->name;
}
static AV make_exc(AV cls, AV msg) {
    AV e = new_inst((AClass *)cls.o);
    AInst *s = (AInst *)e.o;
    AV args = a_tuple(1, &msg);
    a_dict_set(s->attrs, a_str("args"), args);
    a_dict_set(s->attrs, a_str("message"), msg);
    a_dict_set(s->attrs, a_str("kind"), a_obj(exc_kind(s->cls)));
    return e;
}
static void print_source_line(int line, int col) {
    const char *p = a_source; int l = 1;
    while (*p && l < line) { if (*p == '\n') l++; p++; }
    if (!*p) return;
    const char *e = strchr(p, '\n'); int n = e ? (int)(e - p) : (int)strlen(p);
    fprintf(stderr, "    %.*s\n    %*s^\n", n, p, col > 1 ? col - 1 : 0, "");
}
static const char **mod_files, **mod_srcs; static const unsigned char *mod_lib; static int mod_n;
void a_modules(const char **files, const char **sources, const unsigned char *internal, int n) { mod_files = files; mod_srcs = sources; mod_lib = internal; mod_n = n; }
static AV class_lookup(AClass *c, const char *name);
static int frame_internal(const AFrame *f) { return f->mod > 0 && f->mod < mod_n && mod_lib[f->mod]; }

/* ---- the debugger (apsi_native debug): a prompt on standard error, commands from standard input */
int a_dbg_on;
typedef struct { const char *fname; int mod; const char *const *names; int n; } ADbgFn;
static ADbgFn dbg_fns[4096]; static int dbg_nfns;
static AV *dbg_g; static const char *const *dbg_gnames; static const int *dbg_gmods; static int dbg_ng;
enum { DBG_RUN, DBG_STEP, DBG_NEXT, DBG_OUT };
static int dbg_mode = DBG_STEP, dbg_depth, dbg_started;
static struct { int mod, line; } dbg_bp[64]; static int dbg_nbp;
void a_dbg_fn(AFrame *fr, const char *const *names, int n) {
    for (int i = 0; i < dbg_nfns; i++) if (dbg_fns[i].fname == fr->name && dbg_fns[i].mod == fr->mod) return;
    if (dbg_nfns < 4096) { dbg_fns[dbg_nfns].fname = fr->name; dbg_fns[dbg_nfns].mod = fr->mod; dbg_fns[dbg_nfns].names = names; dbg_fns[dbg_nfns].n = n; dbg_nfns++; }
}
void a_dbg_globals(AV *g, const char *const *names, const int *mods, int n) {
    dbg_g = g; dbg_gnames = names; dbg_gmods = mods; dbg_ng = n;
    if (getenv("APSI_DEBUG")) a_dbg_on = 1;
}
static const ADbgFn *dbg_names_of(const AFrame *fr) {
    for (int i = 0; i < dbg_nfns; i++) if (dbg_fns[i].fname == fr->name && dbg_fns[i].mod == fr->mod) return &dbg_fns[i];
    return NULL;
}
static int dbg_frames(const AFrame *f) { int d = 0; for (; f; f = f->prev) d++; return d; }
static const char *dbg_file(int mod) { return mod == 0 ? a_file : (mod < mod_n && mod_files && mod_files[mod] ? mod_files[mod] : "?"); }
static const char *dbg_src(int mod) { return mod == 0 ? a_source : (mod < mod_n && mod_srcs ? mod_srcs[mod] : NULL); }
static void dbg_show_line(int mod, int line, int mark) {
    const char *p = dbg_src(mod); int l = 1;
    if (!p) return;
    while (*p && l < line) { if (*p == '\n') l++; p++; }
    if (!*p && l < line) return;
    const char *e = strchr(p, '\n'); int n = e ? (int)(e - p) : (int)strlen(p);
    fprintf(stderr, "%s%4d  %.*s\n", mark ? "->" : "  ", line, n, p);
}
static void dbg_print_value(const char *name, AV v) {
    if (v.t == 255) { fprintf(stderr, "  %s: (not set yet)\n", name); return; }
    AV r = a_repr(v); int sp = a_ntmp; A_PUSH(r);
    fprintf(stderr, "  %s = %s\n", name, STR(r)->s);
    a_ntmp = sp;
}
static int dbg_lookup(AFrame *fr, const char *name, int show) {   /* a local of the frame, else a global of its file */
    const ADbgFn *d = dbg_names_of(fr);
    if (d) for (int i = 1; i < d->n && i < fr->n; i++) if (d->names[i] && !strcmp(d->names[i], name)) {
        AV v = fr->slots[i];
        if (a_is(v, O_CELL)) v = ((ACell *)v.o)->v;
        if (show) dbg_print_value(name, v);
        return 1;
    }
    for (int i = 0; i < dbg_ng; i++) if (dbg_gnames[i] && dbg_gmods[i] == fr->mod && !strcmp(dbg_gnames[i], name)) {
        if (show) dbg_print_value(name, dbg_g[i]);
        return 1;
    }
    return 0;
}
static void dbg_locals(AFrame *fr) {
    const ADbgFn *d = dbg_names_of(fr); int any = 0;
    if (d && strcmp(fr->name, "<module>") != 0)
        for (int i = 1; i < d->n && i < fr->n; i++) if (d->names[i]) {
            AV v = fr->slots[i]; if (a_is(v, O_CELL)) v = ((ACell *)v.o)->v;
            if (v.t == 0 && v.i == 0) continue;                       /* (a slot not reached yet) */
            dbg_print_value(d->names[i], v); any = 1;
        }
    if (!any) fprintf(stderr, "  (no local variables)\n");
}
static void dbg_globals_of(int mod) {
    int any = 0;
    for (int i = 0; i < dbg_ng; i++) if (dbg_gnames[i] && dbg_gmods[i] == mod && dbg_g[i].t != 255) {
        AV v = dbg_g[i];
        if (a_is(v, O_FUNC) || a_is(v, O_CLASS)) continue;           /* (the functions and classes themselves) */
        dbg_print_value(dbg_gnames[i], v); any = 1;
    }
    if (!any) fprintf(stderr, "  (no global variables)\n");
}
void a_dbg_stop(AFrame *fr) {
    int line = fr->pos >> 12, mod = fr->mod;
    if (mod > 0 && mod < mod_n && mod_lib && mod_lib[mod]) return;   /* (the standard library: stepped over) */
    int stop = dbg_mode == DBG_STEP;
    if (dbg_mode == DBG_NEXT && dbg_frames(fr) <= dbg_depth) stop = 1;
    if (dbg_mode == DBG_OUT && dbg_frames(fr) < dbg_depth) stop = 1;
    for (int i = 0; i < dbg_nbp && !stop; i++) if (dbg_bp[i].line == line && dbg_bp[i].mod == mod) stop = 1;
    if (!stop) return;
    int saved_on = a_dbg_on; a_dbg_on = 0;                            /* (printing values runs Apsi code) */
    if (!dbg_started) {
        dbg_started = 1;
        fprintf(stderr, "apsi debug: s step, n next, o out, c continue, b [FILE:]LINE, d LINE, p NAME, l locals, g globals,\n"
                        "            w where, ls source, q quit\n");
    }
    fprintf(stderr, "> %s:%d in %s\n", dbg_file(mod), line, fr->name);
    dbg_show_line(mod, line, 1);
    char cmd[512];
    for (;;) {
        fprintf(stderr, "(apsi) "); fflush(stderr); fflush(stdout);
        if (!fgets(cmd, sizeof cmd, stdin)) { dbg_mode = DBG_RUN; dbg_nbp = 0; break; }
        size_t k = strlen(cmd); while (k && (cmd[k - 1] == '\n' || cmd[k - 1] == '\r' || cmd[k - 1] == ' ')) cmd[--k] = 0;
        char *arg = strchr(cmd, ' '); if (arg) { *arg++ = 0; while (*arg == ' ') arg++; }
        if (!*cmd || !strcmp(cmd, "s") || !strcmp(cmd, "step")) { dbg_mode = DBG_STEP; break; }
        if (!strcmp(cmd, "n") || !strcmp(cmd, "next")) { dbg_mode = DBG_NEXT; dbg_depth = dbg_frames(fr); break; }
        if (!strcmp(cmd, "o") || !strcmp(cmd, "out") || !strcmp(cmd, "finish")) { dbg_mode = DBG_OUT; dbg_depth = dbg_frames(fr); break; }
        if (!strcmp(cmd, "c") || !strcmp(cmd, "continue")) { dbg_mode = DBG_RUN; break; }
        if (!strcmp(cmd, "q") || !strcmp(cmd, "quit")) { fflush(stdout); exit(1); }
        if ((!strcmp(cmd, "b") || !strcmp(cmd, "break")) && arg && *arg) {
            int bm = mod; char *colon = strrchr(arg, ':');
            if (colon) {                                              /* FILE:LINE: the file by its name's end */
                *colon = 0; bm = -1;
                for (int m = 0; m < (mod_n > 1 ? mod_n : 1); m++) {
                    const char *f = dbg_file(m); size_t fl = strlen(f), al = strlen(arg);
                    if (fl >= al && !strcmp(f + fl - al, arg)) { bm = m; break; }
                }
                arg = colon + 1;
                if (bm < 0) { fprintf(stderr, "  no such file\n"); continue; }
            }
            if (dbg_nbp < 64) { dbg_bp[dbg_nbp].mod = bm; dbg_bp[dbg_nbp].line = atoi(arg); dbg_nbp++; }
            fprintf(stderr, "  breakpoint at %s:%d\n", dbg_file(bm), atoi(arg));
            continue;
        }
        if ((!strcmp(cmd, "d") || !strcmp(cmd, "delete")) && arg) {
            int ln = atoi(arg), w = 0;
            for (int i = 0; i < dbg_nbp; i++) if (dbg_bp[i].line != ln) dbg_bp[w++] = dbg_bp[i];
            dbg_nbp = w; continue;
        }
        if ((!strcmp(cmd, "p") || !strcmp(cmd, "print")) && arg) { if (!dbg_lookup(fr, arg, 1)) fprintf(stderr, "  '%s' is not a variable here\n", arg); continue; }
        if (!strcmp(cmd, "l") || !strcmp(cmd, "locals")) { dbg_locals(fr); continue; }
        if (!strcmp(cmd, "g") || !strcmp(cmd, "globals")) { dbg_globals_of(mod); continue; }
        if (!strcmp(cmd, "w") || !strcmp(cmd, "where") || !strcmp(cmd, "bt")) {
            for (AFrame *f = fr; f; f = f->prev) fprintf(stderr, "  %s:%d in %s\n", dbg_file(f->mod), f->pos >> 12, f->name);
            continue;
        }
        if (!strcmp(cmd, "ls") || !strcmp(cmd, "list")) {
            for (int l = line - 3 > 1 ? line - 3 : 1; l <= line + 3; l++) dbg_show_line(mod, l, l == line);
            continue;
        }
        fprintf(stderr, "  commands: s n o c b [FILE:]LINE d LINE p NAME l g w ls q\n");
    }
    a_dbg_on = saved_on;
}
static void print_line_of(const char *src, int line, int col) {
    if (!src) return;
    const char *p = src; int l = 1;
    while (*p && l < line) { if (*p == '\n') l++; p++; }
    if (!*p) return;
    const char *e = strchr(p, '\n'); int n = e ? (int)(e - p) : (int)strlen(p);
    fprintf(stderr, "    %.*s\n    %*s^\n", n, p, col > 1 ? col - 1 : 0, "");
}
static int exc_reports_kind(AInst *s) {                         /* library errors print as "DatabaseError: ..." */
    if (!s) return 0;
    AV v = class_lookup(s->cls, "__report_kind__");
    return v.t != 255 && a_truthy(v);
}
/* An error the runtime itself raised (not a `raise` in the program) is shown in the words apsi run uses, with the
   caret on what failed (the operator, the index, the key, the field): wrap_python_error in interpreter.py. */
extern int a_pymode;
static const char *apsi_type_word(const char *w) {
    static const char *map[][2] = {{"list", "List"}, {"tuple", "Tuple"}, {"string", "Str"}, {"str", "Str"}, {"range object", "Range"},
        {"int", "Int"}, {"float", "Float"}, {"bool", "Bool"}, {"NoneType", "None"}, {"dict", "Dict"}};
    for (size_t i = 0; i < sizeof map / sizeof map[0]; i++) if (!strcmp(map[i][0], w)) return map[i][1];
    return w;
}
static const char *type_hint(const char *m) {
    if (strstr(m, "can only concatenate str") || (strstr(m, "unsupported operand") && strstr(m, "'str'")))
        return "; to join text and a number write str(x) (or an f-string: f\"total {x}\")";
    if (strstr(m, "takes no arguments")) return "; to take arguments, give the class an fn __init__(self, ...)";
    if (strstr(m, "object is not callable")) return "; a value, not a function, is being called (check for a missing operator or a name reused)";
    if (strstr(m, "has no len()")) return "; len() works on text, lists, tuples, dicts, sets and tensors";
    if (strstr(m, "does not support item assignment") && strstr(m, "tuple")) return "; tuples cannot change: use a list ([...]) to change items";
    if (strstr(m, "not subscriptable")) return "; only lists, tuples, text, dicts and tensors can be indexed with [...]";
    if (strstr(m, "unhashable")) return "; dict keys and set items must not change: use a tuple instead of a list";
    return "";
}
static const char *quoted_after(const char *m, const char *key, char *out, size_t n) {   /* key 'NAME' -> NAME */
    const char *p = strstr(m, key); if (!p) return NULL;
    p += strlen(key); const char *e = strchr(p, '\''); if (!e || (size_t)(e - p) >= n) return NULL;
    memcpy(out, p, (size_t)(e - p)); out[e - p] = 0; return out;
}
static const char *friendly_text(const char *cls, const char *m, char *buf, size_t n, char *focus, size_t fn) {
    if (!strcmp(cls, "ZeroDivisionError")) { snprintf(focus, fn, "%s", strstr(m, "modulo") ? "%" : "/"); return "division by zero"; }
    if (!strcmp(cls, "IndexError")) {
        snprintf(focus, fn, "[");
        const char *at = strstr(m, " index out of range");
        if (at) {
            char what[128]; size_t k = (size_t)(at - m) < sizeof what - 1 ? (size_t)(at - m) : sizeof what - 1;
            memcpy(what, m, k); what[k] = 0;
            snprintf(buf, n, "index out of range for this %s (positions start at 0; [-1] is the last element; len() gives the size)", apsi_type_word(what));
        } else if (strstr(m, "out of range")) snprintf(buf, n, "index out of range (positions start at 0; [-1] is the last element; len() gives the size)");
        else snprintf(buf, n, "index out of range: %s", m);
        return buf;
    }
    if (!strcmp(cls, "KeyError")) {
        size_t k = strlen(m);
        if (k >= 2 && m[0] == '\'' && m[k - 1] == '\'') snprintf(focus, fn, "\"%.*s\"", (int)(k - 2), m + 1);
        else if (k && strspn(m, "-0123456789") == k) snprintf(focus, fn, "%s", m);
        snprintf(buf, n, "key not found: %s (use d.get(key, default) when a key may be missing, or `key in d` to check first)", m);
        return buf;
    }
    if (!strcmp(cls, "TypeError")) {
        const char *c = strstr(m, "can only concatenate str (not \"");
        if (c) {
            char t[64]; c += strlen("can only concatenate str (not \""); const char *e = strchr(c, '"');
            size_t k = e && (size_t)(e - c) < sizeof t ? (size_t)(e - c) : 0; memcpy(t, c, k); t[k] = 0;
            const char *w = apsi_type_word(t); char cap[64]; snprintf(cap, sizeof cap, "%s", w);
            if (w == t && cap[0] >= 'a' && cap[0] <= 'z') cap[0] = (char)(cap[0] - 32);
            snprintf(focus, fn, "+");
            snprintf(buf, n, "cannot join Str and %s with '+'%s", cap, type_hint(m));
            return buf;
        }
        if (strstr(m, "has no len()")) snprintf(focus, fn, "len(");
        else if (strstr(m, "item assignment")) snprintf(focus, fn, "[");
        snprintf(buf, n, "%s%s", m, type_hint(m));
        return buf;
    }
    if (!strcmp(cls, "ValueError")) {
        const char *p = strstr(m, "invalid literal for ");
        if (p == m && (!strncmp(m + 20, "int()", 5) || !strncmp(m + 20, "float()", 7))) {
            int isint = !strncmp(m + 20, "int()", 5);
            const char *v = strstr(m, ": "); v = v ? v + 2 : "";
            snprintf(focus, fn, isint ? "int(" : "float(");
            snprintf(buf, n, "%s is not a %s: %s() reads text such as %s", v, isint ? "whole number" : "number", isint ? "int" : "float", isint ? "'42'" : "'3.5'");
            return buf;
        }
        if (strstr(m, "could not convert string to float")) {
            const char *v = strrchr(m, ':'); v = v ? v + 2 : m;
            snprintf(focus, fn, "float(");
            snprintf(buf, n, "%s is not a number: float() reads text such as '3.5'", v);
            return buf;
        }
        return NULL;
    }
    if (!strcmp(cls, "AttributeError")) {
        char nm[200];
        if (quoted_after(m, "has no attribute '", nm, sizeof nm) || quoted_after(m, "has no field or method '", nm, sizeof nm)
            || quoted_after(m, "has no field '", nm, sizeof nm)) snprintf(focus, fn, ".%s", nm);
        return m;
    }
    if (!strcmp(cls, "RecursionError") || (!strcmp(cls, "RuntimeError") && !strcmp(m, "maximum recursion depth exceeded")))
        return "maximum recursion depth exceeded";
    return NULL;
}
/* The kind named in an error report: the kind a program catches (IndexError, KeyError, ...), as apsi run shows it
   (_SHOWN_KINDS in interpreter.py); any other kind is reported as RuntimeError. */
static const char *shown_kind(AInst *s) {
    static const char *kinds[] = {"ZeroDivisionError", "IndexError", "KeyError", "TypeError", "AttributeError", "ValueError",
        "RecursionError", "OverflowError", "NameError", "LookupError", "UnicodeDecodeError", "UnicodeEncodeError",
        "StopIteration", "NotImplementedError", "FileNotFoundError", "IsADirectoryError", "NotADirectoryError",
        "FileExistsError", "TimeoutError", "ConnectionError", "ConnectionRefusedError", "ConnectionResetError", "OSError",
        "EOFError", "MemoryError", "ImportError", "ModuleNotFoundError"};
    if (!s || a_pymode) return "RuntimeError";
    for (size_t i = 0; i < sizeof kinds / sizeof kinds[0]; i++) if (!strcmp(s->cls->name->s, kinds[i])) return kinds[i];
    return "RuntimeError";
}
static const char *const err_hints[][2] = {   /* as errors.ERROR_HINTS */
    {"No such file or directory", "the file or folder does not exist; a relative path starts from the program's folder, and exists(path) checks first"},
    {"IsADirectoryError", "the path names a folder where a file is expected"},
    {"NotADirectoryError", "a part of the path is a file, not a folder"},
    {"FileExistsError", "something with that name is already there"},
    {"Connection refused", "nothing is listening at that address and port: is the server running, and is the port right?"},
    {"Connection reset", "the other side closed the connection; retry, or check its log"},
    {"timed out", "the other side did not answer in time; check the address and the network, or allow more time"},
    {"Name or service not known", "the host name could not be found; check its spelling and the network"},
    {"No space left on device", "the disk is full; free some space and run again"},
    {"Too many open files", "the program keeps files or sockets open; close them (or use `with`) when done"},
    {"division by zero", "the divisor was 0; test it first (if d != 0) or catch the error with try / except"},
    {"maximum recursion depth exceeded", "a function keeps calling itself without reaching its stop case; check the condition that ends it, or write it as a loop"},
};
static const char *err_hint(const char *text) {
    for (size_t i = 0; i < sizeof err_hints / sizeof err_hints[0]; i++) if (strstr(text, err_hints[i][0])) return err_hints[i][1];
    return NULL;
}
static int focus_col(const char *src, int line, int col, const char *focus) {   /* as RuntimeErr.format: one place only */
    const char *p = src; int l = 1;
    while (*p && l < line) { if (*p == '\n') l++; p++; }
    const char *e = strchr(p, '\n'); size_t len = e ? (size_t)(e - p) : strlen(p), fl = strlen(focus);
    size_t from = col > 1 ? (size_t)(col - 1) : 0; long at = -1;
    for (size_t i = from; i + fl <= len; i++) if (!memcmp(p + i, focus, fl)) { if (at >= 0) return col; at = (long)i; }
    if (at < 0) return col;
    return (int)at + 1 + (focus[0] == '.' && fl > 1 ? 1 : 0);
}
static void print_trace(AFrame *from) {       /* as _format_trace: repeated frames folded, a long trace cut short */
    enum { KEEP = 8 };
    const char *names[KEEP]; long counts[KEEP]; int nh = 0;   /* the first KEEP lines */
    const char *tail[KEEP + 1]; long tcount[KEEP + 1]; int nt = 0; long lines = 0;
    const char *cur = NULL; long run = 0;
    for (AFrame *f = from; ; f = f->prev) {
        const char *nm = NULL;
        if (f && f->name && strncmp(f->name, "<module", 7) && strncmp(f->name, "__toplevel_loop_", 16) && !frame_internal(f))
            nm = f->name;                                         /* (a loop the compiler made a function: not shown) */
        if (f && !nm) continue;
        if (nm) { const char *dot = strrchr(nm, '.'); if (dot && dot[1]) nm = dot + 1; }   /* A.m: m(), as apsi run */
        if (f && cur && !strcmp(nm, cur)) { run++; continue; }
        if (cur) {                                                /* one folded line is done */
            if (nh < KEEP) { names[nh] = cur; counts[nh++] = run; }
            else { if (nt == KEEP + 1) { memmove(tail, tail + 1, sizeof tail[0] * KEEP); memmove(tcount, tcount + 1, sizeof tcount[0] * KEEP); nt--; }
                   tail[nt] = cur; tcount[nt++] = run; }
            lines++;
        }
        if (!f) break;
        cur = nm; run = 1;
    }
    for (int i = 0; i < nh; i++) { if (counts[i] > 1) fprintf(stderr, "  in %s()  [%ld nested calls]\n", names[i], counts[i]); else fprintf(stderr, "  in %s()\n", names[i]); }
    int t0 = 0;
    if (lines > 2 * KEEP + 1) { fprintf(stderr, "  ... %ld more frames ...\n", lines - 2 * KEEP); t0 = nt - KEEP; }
    for (int i = t0; i < nt; i++) { if (tcount[i] > 1) fprintf(stderr, "  in %s()  [%ld nested calls]\n", tail[i], tcount[i]); else fprintf(stderr, "  in %s()\n", tail[i]); }
}
_Noreturn void a_raise(AV exc) {
    if (a_is(exc, O_CLASS)) exc = make_exc(exc, a_str(""));
    if (a_is(exc, O_STR)) exc = make_exc(a_exc_classes[31], exc);     /* raise "message" */
    a_exc = exc;
    if (!a_handler) {
        AInst *s = a_is(exc, O_INST) ? (AInst *)exc.o : NULL;
        if (s) {                                                 /* SystemExit not caught: the program ends, as Python */
            int is_exit = 0;
            A_EACH_CLASS(c, s->cls) if (!strcmp(c->name->s, "SystemExit")) { is_exit = 1; break; }
            if (is_exit) {
                AV ar = dict_get_str(s->attrs, "args"), code = A_NONE;
                if (a_is(ar, O_TUPLE) && LIST(ar)->len > 0) code = LIST(ar)->v[0];
                fflush(stdout);
                if (code.t == T_NONE) exit(0);
                if (code.t == T_INT) exit((int)code.i);
                if (code.t == T_BOOL) exit(code.i ? 1 : 0);
                AV m = a_to_str(code);
                fprintf(stderr, "%s\n", STR(m)->s);
                exit(1);
            }
        }
        AV msg = a_to_str(exc);
        AFrame *at = a_frame;                                    /* the error is shown where the program's own code is */
        while (at && frame_internal(at) && at->prev) at = at->prev;
        if (at && frame_internal(at)) at = a_frame;
        if (at && !at->pos && at->prev && !frame_internal(at->prev)) at = at->prev;   /* failed on entry: at the call */
        int pos = at ? at->pos : 0, line = pos >> 12, col = pos & 4095;
        const char *file = at && at->mod > 0 && at->mod < mod_n ? mod_files[at->mod] : a_file;
        const char *src = at && at->mod > 0 && at->mod < mod_n ? mod_srcs[at->mod] : a_source;
        const char *given = getenv("APSI_SHOW_FILE");             /* "full path\nas given": only for this program */
        size_t fl = strlen(a_file);
        if (given && file == a_file && !strncmp(given, a_file, fl) && given[fl] == '\n' && given[fl + 1]) file = given + fl + 1;
        fflush(stdout);
        char fbuf[1200], focus[256] = "";
        const char *shown = NULL;
        AV rtv; int shown_kind_only = 0;
        if (s && !a_pymode && a_dict_get(s->attrs, a_str("__apsi_rt__"), &rtv)) {
            shown = friendly_text(s->cls->name->s, STR(msg)->s, fbuf, sizeof fbuf, focus, sizeof focus);
            shown_kind_only = !strcmp(s->cls->name->s, "PermissionError");
        }
        if (focus[0] && src) col = focus_col(src, line, col, focus);
        if (s && !a_pymode && !strcmp(s->cls->name->s, "ValueError") && strstr(STR(msg)->s, " to unpack"))   /* as _unpack_error */
            fprintf(stderr, "%s:%d:%d: ValueError: %s\n", file, line, col, STR(msg)->s);
        else if (shown_kind_only)                                                       /* as apsi run */
            fprintf(stderr, "%s:%d:%d: PermissionError: %s\n", file, line, col, STR(msg)->s);
        else if (s && !strcmp(s->cls->name->s, "TypeError") && !a_pymode && !strncmp(STR(msg)->s, "argument '", 10)
                 && strstr(STR(msg)->s, "() must be "))                                 /* x: Int checked at the call */
            fprintf(stderr, "%s:%d:%d: TypeError: %s\n", file, line, col, STR(msg)->s);
        else if (s && !strcmp(s->cls->name->s, "AssertionError") && !a_pymode)          /* as apsi run */
            fprintf(stderr, "%s:%d:%d: AssertionError: %s\n", file, line, col, STR(msg)->s);
        else if (exc_reports_kind(s)) fprintf(stderr, "%s:%d:%d: %s: %s\n", file, line, col, s->cls->name->s, STR(msg)->s);
        else if (shown) fprintf(stderr, "%s:%d:%d: %s: %s\n", file, line, col,
                                !a_pymode && !strcmp(shown, "maximum recursion depth exceeded") ? "RecursionError" : shown_kind(s), shown);
        else if (s && shown_kind(s)[0] != 'R') fprintf(stderr, "%s:%d:%d: %s: %s\n", file, line, col, s->cls->name->s, STR(msg)->s);
        else fprintf(stderr, "%s:%d:%d: RuntimeError: %s: %s\n", file, line, col, s ? s->cls->name->s : "Exception", STR(msg)->s);
        print_line_of(src, line, col);
        print_trace(at);
        if (s && !a_pymode && !shown_kind_only && !exc_reports_kind(s)) {
            char ht[1400]; snprintf(ht, sizeof ht, "%s: %s", s->cls->name->s, shown ? shown : STR(msg)->s);
            const char *h = err_hint(ht); if (h) fprintf(stderr, "  hint: %s\n", h);
        }
        exit(1);
    }
    AHandler *h = a_handler;
    a_handler = h->prev;
    a_frame = h->frame;
    a_ntmp = h->ntmp;
    apsi_native_off = h->noff;
    longjmp(h->jb, 1);
}
_Noreturn void a_error(const char *type, const char *fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    AV e = make_exc(a_exc_classes[exc_index(type)], a_str(buf));
    a_dict_set(((AInst *)e.o)->attrs, a_str("__apsi_rt__"), a_bool(1));   /* raised by the runtime, not by `raise` */
    a_raise(e);
}
int a_isinstance(AV v, AV cls) {
    if (cls.t == T_OBJ && cls.o == a_object_cls.o) return 1;   /* everything is an object */
    if (a_is(cls, O_TUPLE)) {
        for (int64_t i = 0; i < LIST(cls)->len; i++) if (a_isinstance(v, LIST(cls)->v[i])) return 1;
        return 0;
    }
    if (a_is(cls, O_BUILTIN)) {               /* int, float, str, list, dict, ... */
        const char *n = ((ABuiltin *)cls.o)->name;
        if (!strcmp(n, "int")) return v.t == T_INT || v.t == T_BOOL || a_is(v, O_BIG);
        if (!strcmp(n, "float")) return v.t == T_FLOAT;
        if (!strcmp(n, "bool")) return v.t == T_BOOL;
        if (!strcmp(n, "str")) return a_is(v, O_STR);
        if (!strcmp(n, "bytes")) return a_is(v, O_BYTES);
        if (!strcmp(n, "bytearray")) return a_is(v, O_BYTEARRAY);
        if (!strcmp(n, "complex")) return a_is(v, O_COMPLEX);
        AV bv = a_inst_base(v); if (bv.t != 255) v = bv;     /* an object of class C(dict) is a dict */
        if (!strcmp(n, "list")) return a_is(v, O_LIST);
        if (!strcmp(n, "tuple")) return a_is(v, O_TUPLE);
        if (!strcmp(n, "dict")) return a_is(v, O_DICT);
        if (!strcmp(n, "set")) return a_is(v, O_SET);
        return 0;
    }
    if (!a_is(cls, O_CLASS) || !a_is(v, O_INST)) return 0;
    A_EACH_CLASS(c, ((AInst *)v.o)->cls) if ((AObj *)c == cls.o) return 1;
    return 0;
}
int a_exc_matches(AV exc, AV cls) { return a_isinstance(exc, cls); }
static A_CC AV b_type(int n, AV *a, ADict *kw, AV self);
extern int a_pymode;
/* except NAME: where NAME holds a value, not an error type: a clear error at the except (pos: line << 12 | col) */
int a_exc_matches_named(AV exc, AV cls, const char *name, int pos) {
    if (!a_is(cls, O_CLASS) && !a_is(cls, O_TUPLE) && !a_is(cls, O_BUILTIN)) {
        if (pos && a_frame) a_frame->pos = pos;
        int saved = a_pymode; a_pymode = 0; AV tn = b_type(1, &cls, NULL, A_NONE); a_pymode = saved;   /* Int, Str … */
        a_error("TypeError", "'except %s:' catches only errors of the type named %s, and '%s' is %s, not an error type; "
                "to catch every error and name it %s, write 'except Exception as %s:' (or 'except as %s:')",
                name, name, name, a_is(tn, O_STR) ? STR(tn)->s : a_tname(cls), name, name, name);
    }
    return a_isinstance(exc, cls);
}

/* =================================================================== hashing, equality, truth */
uint64_t a_hash(AV v) {
    switch (v.t) {
    case T_NONE: return 0x9e3779b97f4a7c15ull;
    case T_BOOL: case T_INT: return (uint64_t)v.i;                 /* (an Int is its own hash, as Python's) */
    case T_FLOAT: {
        if (v.f == floor(v.f) && fabs(v.f) < 9.2e18) return (uint64_t)(int64_t)v.f;
        uint64_t b; memcpy(&b, &v.f, 8); return b * 0xff51afd7ed558ccdull + 7;
    }
    default: break;
    }
    switch (v.o->kind) {
    case O_STR: case O_BYTES: { AStr *s = STR(v); if (!s->hash) s->hash = slot_of(fnv(s->s, s->len)) | 1; return s->hash; }   /* (mixed: FNV's low bits follow the last bytes) */
    case O_DEC: return a_dec_hash(v);
    case O_BIG: return a_big_hash(v);
    case O_COMPLEX: { double re = a_cplx_builtin("real", 1, &v, NULL).f, im = a_cplx_builtin("imag", 1, &v, NULL).f; if (im == 0) return a_hash(a_float(re)); uint64_t x, y; memcpy(&x, &re, 8); memcpy(&y, &im, 8); return x * 1000003ull ^ y; }
    case O_TUPLE: {
        uint64_t h = 0x345678;
        for (int64_t i = 0; i < LIST(v)->len; i++) h = (h ^ a_hash(LIST(v)->v[i])) * 1000003ull;
        return h;
    }
    case O_LIST: case O_DICT: case O_SET: case O_BYTEARRAY: a_error("TypeError", "unhashable type: '%s'", tname(v));
    case O_INST: {                                /* a class's own __hash__ (with its __eq__: equal objects meet) */
        if (((AInst *)v.o)->cls->bkind == O_TUPLE && class_lookup(((AInst *)v.o)->cls, "__hash__").t == 255 &&
            class_lookup(((AInst *)v.o)->cls, "__eq__").t == 255) { AV b = a_inst_base(v); if (b.t != 255) return a_hash(b); }
        AV h = a_getattr(v, "__hash__");
        if (h.t != 255 && !a_is(h, O_BUILTIN)) { AV r = a_call(h, 0, NULL, NULL); if (r.t == T_INT) return (uint64_t)r.i; }
        return (uint64_t)(uintptr_t)v.o * 0x9e3779b97f4a7c15ull;
    }
    default: return (uint64_t)(uintptr_t)v.o * 0x9e3779b97f4a7c15ull;
    }
}
static int num(AV v) { return v.t == T_INT || v.t == T_BOOL || v.t == T_FLOAT; }
static double fval(AV v) { return v.t == T_FLOAT ? v.f : (double)v.i; }
static AV class_lookup(AClass *c, const char *name);
/* a class's __new__, __init__ and __eq__, found again only when some class's attributes have changed */
static void class_cache(AClass *c) {
    c->c_new = (AObj *)c == a_object_cls.o ? (AV){.tw = 255} : class_lookup(c, "__new__");
    c->c_init = class_lookup(c, "__init__");
    c->c_eq = class_lookup(c, "__eq__");
    c->c_epoch = a_cls_epoch;
}
static AV tuple_side(AV x) {                   /* an object of class C(tuple) with no __eq__ of its own: its tuple */
    if (x.t == T_OBJ && x.o->kind == O_INST && ((AInst *)x.o)->cls->bkind == O_TUPLE) {
        AClass *c = ((AInst *)x.o)->cls;
        if (c->c_epoch != a_cls_epoch) class_cache(c);
        if (c->c_eq.t == 255) { AV b = a_inst_base(x); if (b.t != 255) return b; }
    }
    return x;
}
int a_eq(AV a, AV b) {
    if (a.t == T_INT && b.t == T_INT) return a.i == b.i;                                  /* the common cases first */
    if (a.t == T_OBJ && b.t == T_OBJ && a.o->kind == O_STR && b.o->kind == O_STR) {
        AStr *x = STR(a), *y = STR(b);
        if (x == y) return 1;
        if (x->len != y->len || (x->hash && y->hash && x->hash != y->hash)) return 0;
        return !memcmp(x->s, y->s, (size_t)x->len);
    }
    a = tuple_side(a); b = tuple_side(b);
    if (a_is(a, O_DEC) || a_is(b, O_DEC)) { int ok; int c = a_dec_cmp(a, b, &ok); return ok && c == 0; }
    if (a_is(a, O_BIG) || a_is(b, O_BIG)) { AV o = a_is(a, O_BIG) ? b : a; if (o.t == T_INT || o.t == T_BOOL || o.t == T_FLOAT || a_is(o, O_BIG)) return a_truthy(a_big_binop(OP_EQ, a, b)); return 0; }
    if ((a.t == T_OBJ && (a.o->kind == O_COMPLEX || a.o->kind == O_CTENSOR)) || (b.t == T_OBJ && (b.o->kind == O_COMPLEX || b.o->kind == O_CTENSOR))) return a_cplx_eq(a, b);
    if (a_is_tn(a) || a_is_tn(b)) return a_tensor_eq(a, b);
    if ((a_is(a, O_STR) && a_is(b, O_CLASS)) || (a_is(a, O_CLASS) && a_is(b, O_STR))) {   /* type(x) == SomeClass */
        AStr *n = a_is(a, O_STR) ? STR(a) : STR(b); AClass *c = (AClass *)(a_is(a, O_CLASS) ? a.o : b.o);
        return c->name && !strcmp(c->name->s, n->s);
    }
    if (a_is(a, O_QTY) != a_is(b, O_QTY)) {
        AV q = a_is(a, O_QTY) ? a : b, o = a_is(a, O_QTY) ? b : a;
        return is_zero_num(o) && ((AQty *)q.o)->v == 0.0;
    }
    if (num(a) && num(b)) {
        if (a.t == T_FLOAT || b.t == T_FLOAT) return fval(a) == fval(b);
        return a.i == b.i;
    }
    if (!(a.t == T_OBJ && b.t == T_OBJ && a.o == b.o)) {   /* an instance's __eq__ decides against another kind of value */
        int ia = a.t == T_OBJ && a.o->kind == O_INST, ib = b.t == T_OBJ && b.o->kind == O_INST;
        if (ia != ib) {
            AV x = ia ? a : b, y = ia ? b : a;
            AClass *xc = ((AInst *)x.o)->cls;                 /* no __eq__ in its class (cached): not equal */
            if (xc->c_epoch != a_cls_epoch) class_cache(xc);
            if (xc->c_eq.t == 255) return 0;
            AV eq = a_getattr(x, "__eq__");
            if (eq.t != 255) return a_truthy(a_call(eq, 1, &y, NULL));
            return 0;
        }
    }
    if (a.t != b.t) return 0;
    if (a_is(a, O_BYTEARRAY) || a_is(b, O_BYTEARRAY)) {
        AV x = ba_bytes(a), y = ba_bytes(b);
        return a_is(x, O_BYTES) && a_is(y, O_BYTES) && STR(x)->len == STR(y)->len && !memcmp(STR(x)->s, STR(y)->s, (size_t)STR(x)->len);
    }
    if (a.t == T_NONE) return 1;
    if (a.o == b.o) return 1;
    if (a.o->kind != b.o->kind) return 0;
    if (a.o->kind == O_BUILTIN) { ABuiltin *x = (ABuiltin *)a.o, *y = (ABuiltin *)b.o; return x->fn == y->fn && !strcmp(x->name, y->name) && x->self.t == y->self.t && x->self.i == y->self.i; }
    switch (a.o->kind) {
    case O_STR: case O_BYTES: return STR(a)->len == STR(b)->len && !memcmp(STR(a)->s, STR(b)->s, (size_t)STR(a)->len);
    case O_LIST: case O_TUPLE: {
        if (LIST(a)->len != LIST(b)->len) return 0;
        for (int64_t i = 0; i < LIST(a)->len; i++) if (!a_eq(LIST(a)->v[i], LIST(b)->v[i])) return 0;
        return 1;
    }
    case O_DICT: case O_SET: {
        if (DICT(a)->len != DICT(b)->len) return 0;
        for (int64_t i = 0; i < DICT(a)->nent; i++) {
            ADEnt *e = &DICT(a)->e[i]; AV w;
            if (!e->used) continue;
            if (!a_dict_get(DICT(b), e->k, &w)) return 0;
            if (a.o->kind == O_DICT && !a_eq(e->v, w)) return 0;
        }
        return 1;
    }
    case O_INST: {
        AClass *ac = ((AInst *)a.o)->cls;                  /* no __eq__ in its class (cached): two objects differ */
        if (ac->c_epoch != a_cls_epoch) class_cache(ac);
        if (ac->c_eq.t == 255 && !ac->bkind) return 0;       /* (class C(dict) ...: the base's own __eq__) */
        AV eq = a_getattr(a, "__eq__");
        if (eq.t != 255) { AV r = a_call(eq, 1, &b, NULL); return a_truthy(r); }
        return 0;
    }
    case O_RANGE: { ARange *x = (ARange *)a.o, *y = (ARange *)b.o; return x->start == y->start && x->stop == y->stop && x->step == y->step; }
    case O_QTY: if (qt(a) || qt(b)) return same_dim(QTY(a)->dim, QTY(b)->dim) && a_eq(qval(a), qval(b));
        return same_dim(QTY(a)->dim, QTY(b)->dim) && QTY(a)->v == QTY(b)->v;
    default: return 0;
    }
}
int a_truthy(AV v) {
    if (a_is_tn(v)) return a_tensor_truthy(v);
    if (a_is(v, O_COMPLEX)) return a_cplx_eq(v, a_int(0)) == 0;
    switch (v.t) {
    case T_NONE: return 0;
    case T_BOOL: case T_INT: return v.i != 0;
    case T_FLOAT: return v.f != 0.0;
    default: break;
    }
    switch (v.o->kind) {
    case O_STR: case O_BYTES: return STR(v)->len != 0;
    case O_BYTEARRAY: return STR(BA(v)->data)->len != 0;
    case O_DEC: return a_dec_truthy(v);
    case O_BIG: return 1;
    case O_LIST: case O_TUPLE: return LIST(v)->len != 0;
    case O_DICT: case O_SET: return DICT(v)->len != 0;
    case O_RANGE: return a_len(v) != 0;
    case O_QTY: if (qt(v)) return a_tensor_truthy(QTY(v)->tv); return ((AQty *)v.o)->v != 0.0;
    case O_INST: {
        AV f = a_getattr(v, "__bool__");
        if (f.t != 255) return a_truthy(a_call(f, 0, NULL, NULL));
        f = a_getattr(v, "__len__");
        if (f.t != 255) return a_truthy(a_call(f, 0, NULL, NULL));
        return 1;
    }
    default: return 1;
    }
}

/* =================================================================== numbers to text */
static void float_repr(double f, char *out, size_t n) {
    if (isnan(f)) { snprintf(out, n, "nan"); return; }
    if (isinf(f)) { snprintf(out, n, f > 0 ? "inf" : "-inf"); return; }
    if (f == 0.0) { snprintf(out, n, signbit(f) ? "-0.0" : "0.0"); return; }
    {   /* the usual case first: a number with a few decimals (12.99, 0.25, 1500.0) is the integer m over 10^k with
           the smallest k that reads back as f — the digits Python's repr gives, without trying 17 precisions */
        static const double p10[9] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8};
        double a = fabs(f);
        if (a >= 1e-4 && a < 1e15 && n >= 32) for (int k = 0; k <= 8; k++) {
            double m = nearbyint(a * p10[k]);
            if (m >= 9007199254740992.0) break;
            if (m / p10[k] != a) continue;
            uint64_t im = (uint64_t)m, ip = (uint64_t)p10[k], whole = im / ip, frac = im % ip;
            char *o = out; if (f < 0) *o++ = '-';
            o += sprintf(o, "%llu", (unsigned long long)whole);
            *o++ = '.';
            if (k == 0 || frac == 0) { *o++ = '0'; *o = 0; return; }
            char fd[16]; int w = k; fd[w] = 0;
            for (int i = w - 1; i >= 0; i--) { fd[i] = (char)('0' + frac % 10); frac /= 10; }
            while (w > 1 && fd[w - 1] == '0') fd[--w] = 0;
            memcpy(o, fd, (size_t)w + 1); return;
        }
    }
    char e[64]; int p;
    for (p = 0; p < 17; p++) { snprintf(e, sizeof e, "%.*e", p, f); if (strtod(e, NULL) == f) break; }
    /* e = [-]d.ddddde[+-]XX : the shortest digits and the exponent, laid out the way Python's repr does */
    char digs[32]; int nd = 0, neg = e[0] == '-';
    char *q = e + neg;
    for (; *q && *q != 'e'; q++) if (*q != '.') digs[nd++] = *q;
    digs[nd] = 0;
    int ex = atoi(q + 1);
    while (nd > 1 && digs[nd - 1] == '0') digs[--nd] = 0;
    char *o = out; size_t left = n;
    #define PUT(...) do { int w = snprintf(o, left, __VA_ARGS__); o += w; left -= (size_t)w; } while (0)
    if (neg) PUT("-");
    if (ex >= 16 || ex < -4) {
        PUT("%c", digs[0]);
        if (nd > 1) PUT(".%s", digs + 1);
        PUT("e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    } else if (ex < 0) {
        PUT("0.");
        for (int i = 0; i < -ex - 1; i++) PUT("0");
        PUT("%s", digs);
    } else {
        for (int i = 0; i <= ex; i++) PUT("%c", i < nd ? digs[i] : '0');
        PUT(".");
        if (nd > ex + 1) PUT("%s", digs + ex + 1); else PUT("0");
    }
    #undef PUT
}

/* =================================================================== str() and repr() */
static void repr_into(SB *b, AV v, int repr);
static void str_repr(SB *b, AStr *s) {          /* Apsi shows a string inside a container in double quotes */
    sb_put(b, "\"", 1);
    for (int64_t i = 0; i < s->len; i++) {
        char c = s->s[i];
        if (c == '"') sb_put(b, "\\\"", 2); else sb_put(b, &c, 1);
    }
    sb_put(b, "\"", 1);
}
static void py_str_repr(SB *b, AStr *s) {       /* Python's repr, for the messages Python itself would write */
    int dq = memchr(s->s, '\'', (size_t)s->len) && !memchr(s->s, '"', (size_t)s->len);
    char q = dq ? '"' : '\'';
    sb_put(b, &q, 1);
    for (int64_t i = 0; i < s->len; i++) {
        char c = s->s[i];
        if (c == q || c == '\\') { sb_put(b, "\\", 1); sb_put(b, &c, 1); }
        else if (c == '\n') sb_puts(b, "\\n");
        else if (c == '\t') sb_puts(b, "\\t");
        else if (c == '\r') sb_puts(b, "\\r");
        else if ((unsigned char)c < 32 || c == 127) { char e[8]; snprintf(e, sizeof e, "\\x%02x", (unsigned char)c); sb_puts(b, e); }
        else sb_put(b, &c, 1);
    }
    sb_put(b, &q, 1);
}
int a_pymode = 0;                                   /* `use pycompat`: Python's text for None, True, 'strings', ranges */
int a_pytext = 0;                                   /* `use pytext`: only that text (None, True, 'strings', range(a, b)) */
/* CPython's iteration order of a set of Ints (use pycompat): the elements, added in order, into CPython's table
   (linear probes of 9, then perturbation; resized to 4 x used when two thirds full). NULL when not all are Ints. */
static AV *py_set_order(ADict *d, int64_t *count) {
    int64_t n = 0;
    for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { AV k = d->e[i].k; if (k.t != T_INT && k.t != T_BOOL) return NULL; n++; }
    size_t mask = 7, fill = 0; AV *tab = (AV *)calloc(8, sizeof(AV)); char *full = (char *)calloc(8, 1);
    for (int64_t ei = 0; ei < d->nent; ei++) {
        if (!d->e[ei].used) continue;
        AV key = d->e[ei].k; int64_t hv = key.i == -1 ? -2 : key.i; size_t h = (size_t)hv, perturb = h, i = h & mask;
        for (;;) {
            size_t probes = (i + 9 <= mask) ? 9 : 0, j = i; int placed = 0;
            for (size_t p = 0; p <= probes; p++, j++) if (!full[j]) { tab[j] = key; full[j] = 1; placed = 1; break; }
            if (placed) break;
            perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
        }
        fill++;
        if (fill * 5 >= mask * 3) {                              /* set_table_resize(used * 4) */
            size_t used = fill, newsize = 8, minused = used > 50000 ? used * 2 : used * 4;
            while (newsize <= minused) newsize <<= 1;
            AV *nt = (AV *)calloc(newsize, sizeof(AV)); char *nf = (char *)calloc(newsize, 1); size_t nmask = newsize - 1;
            for (size_t q = 0; q <= mask; q++) if (full[q]) {
                AV k2 = tab[q]; int64_t hv2 = k2.i == -1 ? -2 : k2.i; size_t h2 = (size_t)hv2, pert = h2, ii = h2 & nmask;
                for (;;) {
                    if (!nf[ii]) break;
                    int found = 0;
                    if (ii + 9 <= nmask) for (size_t jj = 1; jj <= 9; jj++) if (!nf[ii + jj]) { ii = ii + jj; found = 1; break; }
                    if (found) break;
                    pert >>= 5; ii = (ii * 5 + 1 + pert) & nmask;
                }
                nt[ii] = k2; nf[ii] = 1;
            }
            free(tab); free(full); tab = nt; full = nf; mask = nmask;
        }
    }
    AV *out = (AV *)malloc(sizeof(AV) * (size_t)(n ? n : 1)); int64_t k = 0;
    for (size_t q = 0; q <= mask; q++) if (full[q]) out[k++] = tab[q];
    free(tab); free(full); *count = k; return out;
}

static void repr_into(SB *b, AV v, int repr) {
    char t[64];
    switch (v.t) {
    case T_NONE: sb_puts(b, a_pymode || a_pytext ? "None" : "none"); return;
    case T_BOOL: sb_puts(b, v.i ? (a_pymode || a_pytext ? "True" : "true") : (a_pymode || a_pytext ? "False" : "false")); return;
    case T_INT: fmt_i64(t, v.i); sb_puts(b, t); return;
    case T_FLOAT: float_repr(v.f, t, sizeof t); sb_puts(b, t); return;
    default: break;
    }
    switch (v.o->kind) {
    case O_STR: if (repr) { if (a_pymode || a_pytext) py_str_repr(b, STR(v)); else str_repr(b, STR(v)); } else sb_put(b, STR(v)->s, STR(v)->len); return;
    case O_BYTES: {                                            /* b'...' as Python writes it */
        AStr *s = STR(v); int sq = 0, dq = 0;
        for (int64_t i = 0; i < s->len; i++) { if (s->s[i] == '\'') sq = 1; else if (s->s[i] == '"') dq = 1; }
        char q = sq && !dq ? '"' : '\''; char t2[8];
        sb_puts(b, "b"); sb_put(b, &q, 1);
        for (int64_t i = 0; i < s->len; i++) {
            unsigned char c = (unsigned char)s->s[i];
            if (c == '\\') sb_puts(b, "\\\\"); else if (c == (unsigned char)q) { sb_puts(b, "\\"); sb_put(b, &q, 1); }
            else if (c == '\n') sb_puts(b, "\\n"); else if (c == '\r') sb_puts(b, "\\r"); else if (c == '\t') sb_puts(b, "\\t");
            else if (c < 32 || c >= 127) { snprintf(t2, sizeof t2, "\\x%02x", c); sb_puts(b, t2); }
            else sb_put(b, (char *)&c, 1);
        }
        sb_put(b, &q, 1); return;
    }
    case O_DEC: { char *t = a_dec_text(v); sb_puts(b, t); free(t); return; }
    case O_BIG: { char *t = a_big_text(v); sb_puts(b, t); free(t); return; }
    case O_BYTEARRAY: sb_puts(b, "bytearray("); repr_into(b, BA(v)->data, 1); sb_puts(b, ")"); return;
    case O_LIST: case O_TUPLE: {
        int tup = v.o->kind == O_TUPLE;
        sb_puts(b, tup ? "(" : "[");
        for (int64_t i = 0; i < LIST(v)->len; i++) { if (i) sb_puts(b, ", "); repr_into(b, LIST(v)->v[i], 1); }
        if (tup && LIST(v)->len == 1) sb_puts(b, ",");
        sb_puts(b, tup ? ")" : "]");
        return;
    }
    case O_DICT: case O_SET: {
        int set = v.o->kind == O_SET, first = 1;
        if (set && DICT(v)->len == 0) { sb_puts(b, "set()"); return; }
        if (set && (a_pymode || a_pytext)) {
            int64_t cnt; AV *ord = py_set_order(DICT(v), &cnt);
            if (ord) { sb_puts(b, "{"); for (int64_t i = 0; i < cnt; i++) { if (i) sb_puts(b, ", "); repr_into(b, ord[i], 1); } sb_puts(b, "}"); free(ord); return; }
        }
        sb_puts(b, "{");
        for (int64_t i = 0; i < DICT(v)->nent; i++) {
            ADEnt *e = &DICT(v)->e[i];
            if (!e->used) continue;
            if (!first) sb_puts(b, ", ");
            first = 0;
            repr_into(b, e->k, 1);
            if (!set) { sb_puts(b, ": "); repr_into(b, e->v, 1); }
        }
        sb_puts(b, "}");
        return;
    }
    case O_RANGE: {
        ARange *r = (ARange *)v.o;
        if (a_pymode || a_pytext) snprintf(t, sizeof t, r->step == 1 ? "range(%lld, %lld)" : "range(%lld, %lld, %lld)", (long long)r->start, (long long)r->stop, (long long)r->step);
        else if (r->step == 1) snprintf(t, sizeof t, "%lld..%lld", (long long)r->start, (long long)r->stop);
        else snprintf(t, sizeof t, "range(%lld, %lld, %lld)", (long long)r->start, (long long)r->stop, (long long)r->step);
        sb_puts(b, t); return;
    }
    case O_FUNC: sb_puts(b, "<fn "); sb_puts(b, ((AFunc *)v.o)->name); sb_puts(b, ">"); return;
    case O_BUILTIN: {
        const char *bn = ((ABuiltin *)v.o)->name;
        if (a_pymode) {
            static const char *types[] = {"int", "float", "str", "list", "dict", "tuple", "set", "bool", "bytes", "bytearray", "complex", "object", "type", NULL};
            for (int i = 0; types[i]; i++) if (!strcmp(bn, types[i])) { sb_puts(b, "<class '"); sb_puts(b, bn); sb_puts(b, "'>"); return; }
            sb_puts(b, "<built-in function "); sb_puts(b, bn); sb_puts(b, ">"); return;
        }
        sb_puts(b, "<builtin "); sb_puts(b, bn); sb_puts(b, ">"); return;
    }
    case O_CLASS:
        if (((AClass *)v.o)->is_struct) { sb_puts(b, "<struct "); sb_puts(b, ((AClass *)v.o)->name->s); sb_puts(b, ">"); return; }
        for (int i = 0; i < A_NEXC; i++) if (a_exc_classes[i].t == T_OBJ && a_exc_classes[i].o == v.o) {   /* a built-in exception */
            sb_puts(b, "<class '"); sb_puts(b, ((AClass *)v.o)->name->s); sb_puts(b, "'>"); return;
        }
        sb_puts(b, "<class '__main__."); sb_puts(b, ((AClass *)v.o)->name->s); sb_puts(b, "'>"); return;
    case O_INST: {
        AInst *s = (AInst *)v.o;
        AV f = a_getattr(v, repr ? "__repr__" : "__str__");
        if (f.t == 255 && !repr) f = a_getattr(v, "__repr__");
        if (f.t != 255) { AV r = a_call(f, 0, NULL, NULL); if (a_is(r, O_STR)) { sb_put(b, STR(r)->s, STR(r)->len); return; } }
        AClass *ec = s->cls;
        int is_exc = 0;
        A_EACH_CLASS(c, ec) if ((AObj *)c == a_exc_classes[0].o) is_exc = 1;
        if (is_exc) {
            AV m = dict_get_str(s->attrs, "message");
            AV ar = dict_get_str(s->attrs, "args");
            if (repr && a_is(ar, O_TUPLE) && LIST(ar)->len != 1) {          /* Python: repr of each argument */
                sb_puts(b, ec->name->s); sb_puts(b, "(");
                for (int64_t i = 0; i < LIST(ar)->len; i++) { if (i) sb_puts(b, ", "); if (a_is(LIST(ar)->v[i], O_STR)) py_str_repr(b, STR(LIST(ar)->v[i])); else repr_into(b, LIST(ar)->v[i], 1); }
                sb_puts(b, ")");
            }
            else if (repr && a_is(ar, O_TUPLE) && !a_is(LIST(ar)->v[0], O_STR)) { sb_puts(b, ec->name->s); sb_puts(b, "("); repr_into(b, LIST(ar)->v[0], 1); sb_puts(b, ")"); }
            else if (repr && a_is(ar, O_TUPLE)) { sb_puts(b, ec->name->s); sb_puts(b, "("); py_str_repr(b, STR(LIST(ar)->v[0])); sb_puts(b, ")"); }
            else if (repr) { sb_puts(b, ec->name->s); sb_puts(b, "("); if (m.t != 255 && a_is(m, O_STR)) py_str_repr(b, STR(m)); sb_puts(b, ")"); }
            else if (m.t != 255) repr_into(b, m, 0);
            return;
        }
        if (ec->is_struct == 2) {          /* record(name=value, ...) */
            sb_puts(b, "record("); int first = 1;
            for (int64_t i = 0; i < s->attrs->nent; i++) if (s->attrs->e[i].used) {
                if (!first) sb_puts(b, ", "); first = 0;
                repr_into(b, s->attrs->e[i].k, 0); sb_puts(b, "="); repr_into(b, s->attrs->e[i].v, 1);
            }
            sb_puts(b, ")"); return;
        }
        if (ec->is_struct) {               /* Name(field=value, ...), or its to_str() */
            AV ts = a_getattr(v, "to_str");
            if (ts.t != 255) { AV r = a_to_str(a_call(ts, 0, NULL, NULL)); sb_put(b, STR(r)->s, STR(r)->len); return; }
            sb_puts(b, ec->name->s); sb_puts(b, "(");
            for (int i = 0; i < ec->nfields; i++) {
                AV fv;
                if (i) sb_puts(b, ", ");
                sb_puts(b, ec->fields[i]->s); sb_puts(b, "=");
                if (a_dict_get(s->attrs, a_obj(ec->fields[i]), &fv)) repr_into(b, fv, 1);
            }
            sb_puts(b, ")"); return;
        }
        if (!strncmp(ec->name->s, "module:", 7)) { sb_puts(b, "<module "); sb_puts(b, ec->name->s + 7); sb_puts(b, ">"); return; }
        snprintf(t, sizeof t, " object at %p>", (void *)v.o);
        sb_puts(b, "<__main__."); sb_puts(b, ec->name->s); sb_puts(b, t); return;
    }
    case O_BOUND: sb_puts(b, "<bound method>"); return;
    case O_TENSOR: case O_NODE: { char *s = a_tensor_text(v, !repr); sb_puts(b, s); free(s); return; }
    case O_COMPLEX: case O_CTENSOR: { char *s = a_cplx_text(v, !repr); sb_puts(b, s); free(s); return; }
    case O_GEN: sb_puts(b, "<generator "); sb_puts(b, gen_name(v.o)); sb_puts(b, ">"); return;
    case O_QTY: qty_text(b, (AQty *)v.o, NULL); return;
    case O_SLICE: { ASlice *s = (ASlice *)v.o; sb_puts(b, "slice(");
        AV parts[3] = {s->lo, s->hi, s->step};
        for (int i = 0; i < 3; i++) { if (i) sb_puts(b, ", "); if (parts[i].t == T_NONE) sb_puts(b, "None"); else repr_into(b, parts[i], 1); }
        sb_puts(b, ")"); return; }
    default: sb_puts(b, "<object>"); return;
    }
}
AV a_to_str(AV v) {
    if (a_is(v, O_STR)) return v;
    if (v.t == T_INT) {                                     /* the common case, no builder (digits: ASCII) */
        char t[24]; int n = fmt_i64(t, v.i);
        AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)n + 1, O_STR);
        memcpy(o->s, t, (size_t)n + 1); o->len = n; o->nchars = n; o->ascii = 1;
        return a_obj(o);
    }
    SB b = {0}; repr_into(&b, v, 0); return sb_done(&b);
}
AV a_repr(AV v) { SB b = {0}; repr_into(&b, v, 1); return sb_done(&b); }

AV a_format(AV v, const char *spec) {
    if (!spec || !*spec) return a_to_str(v);
    if (a_is(v, O_QTY)) { SB b = {0}; qty_text(&b, (AQty *)v.o, QTY(v)->tv.t == T_OBJ ? NULL : spec); return sb_done(&b); }
    if (a_is(v, O_DEC)) { char *t = a_dec_format(v, spec); AV r = a_str(t); free(t); return r; }
    if (a_is(v, O_BIG)) { char *t = a_big_format(v, spec); AV r = a_str(t); free(t); return r; }
    /* [[fill]align][sign][0][width][,][.precision][type] */
    char fill = ' ', align = 0, sign = '-', type = 0; int width = -1, prec = -1, comma = 0, zero = 0;
    const char *p = spec;
    if (p[0] && (p[1] == '<' || p[1] == '>' || p[1] == '^' || p[1] == '=')) { fill = p[0]; align = p[1]; p += 2; }
    else if (*p == '<' || *p == '>' || *p == '^' || *p == '=') align = *p++;
    if (*p == '+' || *p == '-' || *p == ' ') sign = *p++;
    int alt = 0; if (*p == '#') { alt = 1; p++; }                 /* 0x / 0o / 0b prefixes */
    if (*p == '0') { zero = 1; p++; }
    if (*p >= '0' && *p <= '9') { width = 0; while (*p >= '0' && *p <= '9') width = width * 10 + (*p++ - '0'); }
    if (*p == ',' || *p == '_') { comma = 1; p++; }
    if (*p == '.') { p++; prec = 0; while (*p >= '0' && *p <= '9') prec = prec * 10 + (*p++ - '0'); }
    if (*p) type = *p;
    char body[512]; int pre = 0;                                  /* sign and 0x prefix: padding with '=' goes after them */
    if (num(v) && type != 's') {
        double f = fval(v);
        int isint = (v.t == T_INT || v.t == T_BOOL) && (type == 0 || type == 'd' || type == 'x' || type == 'X' || type == 'b' || type == 'o');
        if (isint) {
            long long i = (long long)v.i;
            if (type == 'x') snprintf(body, sizeof body, "%llx", i < 0 ? -i : i);
            else if (type == 'X') snprintf(body, sizeof body, "%llX", i < 0 ? -i : i);
            else if (type == 'o') snprintf(body, sizeof body, "%llo", i < 0 ? -i : i);
            else if (type == 'b') { char t[80]; int k = 0; unsigned long long u = (unsigned long long)(i < 0 ? -i : i); do { t[k++] = (char)('0' + (u & 1)); u >>= 1; } while (u); for (int j = 0; j < k; j++) body[j] = t[k - 1 - j]; body[k] = 0; }
            else snprintf(body, sizeof body, "%lld", i < 0 ? -i : i);
            if (alt && (type == 'x' || type == 'X' || type == 'o' || type == 'b')) {
                memmove(body + 2, body, strlen(body) + 1); body[0] = '0'; body[1] = type;
            }
            if (comma) { char t[512]; int n = (int)strlen(body), o = 0; for (int j = 0; j < n; j++) { t[o++] = body[j]; if ((n - j - 1) % 3 == 0 && j < n - 1) t[o++] = ','; } t[o] = 0; strcpy(body, t); }
            if (alt && (type == 'x' || type == 'X' || type == 'o' || type == 'b')) pre = 2;
            if (i < 0) { memmove(body + 1, body, strlen(body) + 1); body[0] = '-'; pre++; }
            else if (sign == '+' || sign == ' ') { memmove(body + 1, body, strlen(body) + 1); body[0] = sign; pre++; }
        } else {
            char t = type ? type : (prec >= 0 ? 'g' : 0);
            if (t == 0) { float_repr(f, body, sizeof body); }
            else if (t == '%') { snprintf(body, sizeof body, "%.*f%%", prec < 0 ? 6 : prec, f * 100.0); }
            else {
                char fmt[16]; snprintf(fmt, sizeof fmt, "%%%s.*%c", comma ? "" : "", t == 'n' ? 'g' : t);
                snprintf(body, sizeof body, fmt, prec < 0 ? 6 : prec, f);
                if (comma) {
                    char *dot = strchr(body, '.'); int ip = dot ? (int)(dot - body) : (int)strlen(body);
                    int neg = body[0] == '-'; char t2[512]; int o = 0;
                    if (neg) t2[o++] = '-';
                    for (int j = neg; j < ip; j++) { t2[o++] = body[j]; if ((ip - j - 1) % 3 == 0 && j < ip - 1) t2[o++] = ','; }
                    t2[o] = 0; strcat(t2, body + ip); strcpy(body, t2);
                }
            }
            if (f >= 0 && (sign == '+' || sign == ' ')) { memmove(body + 1, body, strlen(body) + 1); body[0] = sign; }
        }
        if (!align) align = zero ? '=' : '>';
        if (zero && fill == ' ') fill = '0';
    } else {
        AV s = a_to_str(v);
        int64_t n = STR(s)->len;
        if (prec >= 0) n = str_off(STR(s), prec < STR(s)->nchars ? prec : STR(s)->nchars);
        if (n > (int64_t)sizeof body - 1) n = sizeof body - 1;
        memcpy(body, STR(s)->s, (size_t)n); body[n] = 0;
        if (!align) align = '<';
    }
    int bl; { int a2; bl = (int)utf8_count(body, (int64_t)strlen(body), &a2); }
    if (width <= bl) return a_str(body);
    SB b = {0};
    int pad = width - bl;
    if (align == '<') { sb_puts(&b, body); for (int i = 0; i < pad; i++) sb_put(&b, &fill, 1); }
    else if (align == '^') { for (int i = 0; i < pad / 2; i++) sb_put(&b, &fill, 1); sb_puts(&b, body); for (int i = 0; i < pad - pad / 2; i++) sb_put(&b, &fill, 1); }
    else {
        if (align == '=' && !pre && (body[0] == '-' || body[0] == '+' || body[0] == ' ')) pre = 1;
        if (align != '=') pre = 0;
        sb_put(&b, body, pre); for (int i = 0; i < pad; i++) sb_put(&b, &fill, 1); sb_puts(&b, body + pre);
    }
    return sb_done(&b);
}
static inline int ndigits_u64(uint64_t u) {      /* (comparisons, no division) */
    int d = 1;
    while (u >= 10000) { u /= 10000; d += 4; }
    return d + (u >= 10) + (u >= 100) + (u >= 1000);
}
static const char a_d2[201] = "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
                              "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
                              "8081828384858687888990919293949596979899";
static inline void put_digits(char *end, uint64_t u) {   /* the digits of u, written backwards from end, two at a time */
    while (u >= 100) { uint64_t q = u / 100; unsigned r = (unsigned)(u - q * 100); u = q; end -= 2; end[0] = a_d2[2 * r]; end[1] = a_d2[2 * r + 1]; }
    if (u >= 10) { end -= 2; end[0] = a_d2[2 * u]; end[1] = a_d2[2 * u + 1]; }
    else *--end = (char)('0' + u);
}
static AV concat_small(int n, AV *parts) {     /* (the usual f"item-{i}": no buffers, digits written in place) */
    {
        int64_t total = 0, chars = 0; int ascii = 1, dl[4];
        for (int i = 0; i < n; i++) {
            if (parts[i].t == T_INT) {
                int64_t v = parts[i].i;
                uint64_t u = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
                dl[i] = ndigits_u64(u) + (v < 0);
                total += dl[i]; chars += dl[i];
                continue;
            }
            dl[i] = -1;
            if (!a_is(parts[i], O_STR)) parts[i] = a_to_str(parts[i]);    /* the slots keep it alive */
            AStr *t = STR(parts[i]); total += t->len; chars += t->nchars; ascii &= t->ascii;
        }
        AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)total + 1, O_STR);
        char *w = o->s;
        for (int i = 0; i < n; i++) {
            if (dl[i] >= 0) {
                int64_t v = parts[i].i;
                if (v < 0) *w = '-';
                put_digits(w + dl[i], v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v);
                w += dl[i];
            } else {
                AStr *t = STR(parts[i]); int64_t m = t->len;
                if (m <= 16) for (int64_t k = 0; k < m; k++) w[k] = t->s[k];     /* (short pieces: no call) */
                else memcpy(w, t->s, (size_t)m);
                w += m;
            }
        }
        *w = 0; o->len = total; o->nchars = chars; o->ascii = ascii; o->hash = 0;
        return a_obj(o);
    }
}
AV a_concat_strs(int n, AV *parts) {           /* an f-string: one allocation, the lengths known up front */
    if (n <= 4) return concat_small(n, parts);
    if (n > 16) { SB b = {0}; for (int i = 0; i < n; i++) { AV s = a_to_str(parts[i]); sb_put(&b, STR(s)->s, STR(s)->len); } return sb_done(&b); }
    char num[16][24]; int nl[16]; int64_t total = 0, chars = 0; int ascii = 1;
    for (int i = 0; i < n; i++) {
        nl[i] = -1;
        if (parts[i].t == T_INT) { nl[i] = fmt_i64(num[i], parts[i].i); total += nl[i]; chars += nl[i]; continue; }
        if (!a_is(parts[i], O_STR)) parts[i] = a_to_str(parts[i]);    /* the slots keep it alive */
        AStr *t = STR(parts[i]); total += t->len; chars += t->nchars; ascii &= t->ascii;
    }
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)total + 1, O_STR);
    char *w = o->s;
    for (int i = 0; i < n; i++) {
        if (nl[i] >= 0) { memcpy(w, num[i], (size_t)nl[i]); w += nl[i]; }
        else { AStr *t = STR(parts[i]); memcpy(w, t->s, (size_t)t->len); w += t->len; }
    }
    *w = 0; o->len = total; o->nchars = chars; o->ascii = ascii; o->hash = 0;
    return a_obj(o);
}


/* =================================================================== quantities with units */
static const AUnitName *unit_names; static int n_unit_names;
void a_unit_names(const AUnitName *names, int n) { unit_names = names; n_unit_names = n; }
static int dimless(const int16_t *d) { for (int i = 0; i < 7; i++) if (d[i]) return 0; return 1; }
static int same_dim(const int16_t *a, const int16_t *b) { return !memcmp(a, b, sizeof(int16_t) * 7); }
AV a_qty(double v, const int16_t *dim, const char *text, double scale) {
    if (dimless(dim)) return a_float(text ? v / scale : v);
    AQty *q = (AQty *)a_alloc(sizeof(AQty), O_QTY);
    q->v = v; memcpy(q->dim, dim, sizeof q->dim); q->tv = A_NONE;
    q->dtext = text ? STR(a_str(text)) : NULL; q->dscale = text ? scale : 1.0;
    if (q->dtext) a_own(a_obj(q->dtext));
    return a_obj(q);
}
static void exp_str(SB *b, int e) {            /* an exponent in 60ths */
    char t[32];
    if (e % 60 == 0) snprintf(t, sizeof t, "%d", e / 60);
    else { int g = 60, x = e < 0 ? -e : e; while (x) { int r = g % x; g = x; x = r; } snprintf(t, sizeof t, "(%d/%d)", e / g, 60 / g); }
    sb_puts(b, t);
}
static void unit_string(SB *b, const int16_t *d) {
    for (int i = 0; i < n_unit_names; i++) if (same_dim(unit_names[i].dim, d)) { sb_puts(b, unit_names[i].name); return; }
    static const char *base[7] = {"m", "kg", "s", "A", "K", "mol", "cd"};
    int nnum = 0, nden = 0;
    for (int i = 0; i < 7; i++) { if (d[i] > 0) nnum++; else if (d[i] < 0) nden++; }
    if (!nnum) sb_puts(b, "1");
    int k = 0;
    for (int i = 0; i < 7; i++) if (d[i] > 0) { if (k++) sb_puts(b, "\302\267"); sb_puts(b, base[i]); if (d[i] != 60) { sb_puts(b, "^"); exp_str(b, d[i]); } }
    if (nden) {
        sb_puts(b, "/"); if (nden > 1) sb_puts(b, "(");
        k = 0;
        for (int i = 0; i < 7; i++) if (d[i] < 0) { if (k++) sb_puts(b, "\302\267"); sb_puts(b, base[i]); if (d[i] != -60) { sb_puts(b, "^"); exp_str(b, -d[i]); } }
        if (nden > 1) sb_puts(b, ")");
    }
}
static A_CC AV b_unit_from_text(int n, AV *a, ADict *kw, AV self) {   /* "kg", "m/s^2" ...: 1 in that SI unit (none if unknown) */
    (void)kw; (void)self; if (!n || !a_is(a[0], O_STR)) return A_NONE;
    const char *t = STR(a[0])->s;
    for (int i = 0; i < n_unit_names; i++) if (!strcmp(unit_names[i].name, t)) return a_qty_make(a_float(1.0), unit_names[i].dim);
    static const char *base[7] = {"m", "kg", "s", "A", "K", "mol", "cd"};
    for (int i = 0; i < 7; i++) if (!strcmp(base[i], t)) { int16_t d[7] = {0}; d[i] = 60; return a_qty_make(a_float(1.0), d); }
    return A_NONE;
}
static A_CC AV b_dim_strs(int n, AV *a, ADict *kw, AV self) {     /* __dim_strs(q): the 7 exponents as apsi run writes them ("1", "-1/2") */
    (void)kw; (void)self; if (!n || !a_is(a[0], O_QTY)) return A_NONE;
    AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l);
    for (int i = 0; i < 7; i++) {
        int e = ((AQty *)a[0].o)->dim[i]; char t[32];
        if (e % 60 == 0) snprintf(t, sizeof t, "%d", e / 60);
        else { int g = 60, x = e < 0 ? -e : e; while (x) { int r = g % x; g = x; x = r; } snprintf(t, sizeof t, "%d/%d", e / g, 60 / g); }
        a_list_append((AList *)l.o, a_str(t));
    }
    a_ntmp = sp; return l;
}
static A_CC AV b_with_dims(int n, AV *a, ADict *kw, AV self) {   /* __with_dims(value, ["1", "0", ...]): a quantity of those exponents */
    (void)kw; (void)self; if (n < 2 || !(a_is(a[1], O_LIST) || a_is(a[1], O_TUPLE))) return a[0];
    AList *L = (AList *)a[1].o; int16_t d[7] = {0};
    for (int64_t i = 0; i < L->len && i < 7; i++) {
        const char *t = a_is(L->v[i], O_STR) ? STR(L->v[i])->s : "0"; long num = strtol(t, (char **)&t, 10), den = 1;
        if (*t == '/') den = strtol(t + 1, NULL, 10);
        if (den <= 0 || 60 % den) a_error("ValueError", "a unit exponent %ld/%ld is not supported natively", num, den);
        d[i] = (int16_t)(num * (60 / den));
    }
    return a_qty_make(a[0], d);
}
static A_CC AV b_unit_str(int n, AV *a, ADict *kw, AV self) {      /* __unit_str(q): the SI unit of a quantity, as apsi run's unit_string */
    (void)kw; (void)self; if (!n || !a_is(a[0], O_QTY)) return A_NONE;          /* none: not a quantity */
    SB b = {0}; unit_string(&b, ((AQty *)a[0].o)->dim); AV r = a_str(b.p ? b.p : ""); free(b.p); return r;
}
static const char *dim_desc(const int16_t *d, char *buf, size_t n) {
    if (dimless(d)) { snprintf(buf, n, "a dimensionless number"); return buf; }
    SB b = {0}; unit_string(&b, d); snprintf(buf, n, "[%s]", b.p); free(b.p); return buf;
}
static void qty_text(SB *b, AQty *q, const char *spec) {
    if (a_is(q->tv, O_INST)) {                          /* a measurement with its uncertainty: (x ± s) unit */
        AV shown = q->dtext ? a_binop(OP_DIV, q->tv, a_float(q->dscale)) : q->tv;
        int sp = a_ntmp; A_PUSH(shown); AV t = a_to_str(shown); a_ntmp = sp;
        sb_puts(b, "("); sb_put(b, STR(t)->s, STR(t)->len); sb_puts(b, ") ");
        if (q->dtext) sb_put(b, q->dtext->s, q->dtext->len); else unit_string(b, q->dim);
        return;
    }
    if (q->tv.t == T_OBJ) {
        AV shown = q->dtext ? a_binop(OP_DIV, q->tv, a_float(q->dscale)) : q->tv;
        char *s = a_tensor_text(shown, 1); sb_puts(b, s); free(s); sb_puts(b, " ");
        if (q->dtext) sb_put(b, q->dtext->s, q->dtext->len); else unit_string(b, q->dim);
        return;
    }
    double val = q->dtext ? q->v / q->dscale : q->v;
    AV s = spec && *spec ? a_format(a_float(val), spec) : a_to_str(a_float(val));
    sb_put(b, STR(s)->s, STR(s)->len); sb_puts(b, " ");
    if (q->dtext) sb_put(b, q->dtext->s, q->dtext->len); else unit_string(b, q->dim);
}
static int is_zero_num(AV v) { return (v.t == T_INT && v.i == 0) || (v.t == T_FLOAT && v.f == 0.0); }
static double qty_same(AV a, AV b, const char *verb, int *ok) {   /* b's value when a and b share a's dimension */
    AQty *q = QTY(a); char x[96], y[96];
    *ok = 1;
    if (a_is(b, O_QTY)) {
        if (!same_dim(q->dim, QTY(b)->dim)) a_error("UnitError", "cannot %s %s and %s", verb, dim_desc(q->dim, x, sizeof x), dim_desc(QTY(b)->dim, y, sizeof y));
        return QTY(b)->v;
    }
    if (is_zero_num(b)) return 0.0;
    a_error("UnitError", "cannot %s %s and a dimensionless number", verb, dim_desc(q->dim, x, sizeof x));
}
static AV qty_binop_gen(int op, AV a, AV b);
static AV qty_binop(int op, AV a, AV b) {
    if (qt(a) || qt(b) || a_is_tn(a) || a_is_tn(b) || a_is(a, O_INST) || a_is(b, O_INST)) return qty_binop_gen(op, a, b);
    int16_t d[7]; int ok;
    int qa = a_is(a, O_QTY), qb = a_is(b, O_QTY);
    double x = qa ? QTY(a)->v : (a.t == T_FLOAT ? a.f : (a.t == T_INT || a.t == T_BOOL) ? (double)a.i : NAN);
    double y = qb ? QTY(b)->v : (b.t == T_FLOAT ? b.f : (b.t == T_INT || b.t == T_BOOL) ? (double)b.i : NAN);
    if (isnan(x) && !(a.t == T_FLOAT)) a_error("TypeError", "unsupported operand types: '%s' and a quantity", a.t == T_OBJ ? "object" : "none");
    if (isnan(y) && !(b.t == T_FLOAT)) a_error("TypeError", "unsupported operand types: a quantity and '%s'", b.t == T_OBJ ? "object" : "none");
    switch (op) {
    case OP_ADD: case OP_SUB: case OP_MOD: {
        const char *verb = op == OP_ADD ? "add" : op == OP_SUB ? "subtract" : "take modulo of";
        const int16_t *dim;
        if (qa) { y = qty_same(a, b, verb, &ok); dim = QTY(a)->dim; } else { x = qty_same(b, a, verb, &ok); dim = QTY(b)->dim; }
        double r = op == OP_ADD ? x + y : op == OP_SUB ? x - y : fmod(x, y);
        if (op == OP_MOD && r != 0 && ((r < 0) != (y < 0))) r += y;
        return a_qty(r, dim, NULL, 1);
    }
    case OP_MUL: case OP_DIV:
        for (int i = 0; i < 7; i++) d[i] = (int16_t)((qa ? QTY(a)->dim[i] : 0) + (op == OP_MUL ? 1 : -1) * (qb ? QTY(b)->dim[i] : 0));
        if (op == OP_DIV && y == 0.0) a_error("ZeroDivisionError", "float division by zero");
        return a_qty(op == OP_MUL ? x * y : x / y, d, NULL, 1);
    case OP_FLOORDIV: if (qa) y = qty_same(a, b, "floor-divide", &ok); else x = qty_same(b, a, "floor-divide", &ok); return a_float(floor(x / y));
    case OP_POW: {
        if (qb) a_error("UnitError", "exponent must be dimensionless");
        double p = y, e = p * 60.0;
        if (fabs(e - nearbyint(e)) > 1e-9) a_error("UnitError", "a unit can only be raised to a power in 60ths");
        for (int i = 0; i < 7; i++) d[i] = (int16_t)nearbyint(QTY(a)->dim[i] * p);
        return a_qty(pow(x, p), d, NULL, 1);
    }
    default: a_error("TypeError", "unsupported operand types for %s with a quantity", opname(op));
    }
}

/* ---- quantities whose value is a tensor: the unit rides along, the maths runs on the tensor */
static int qt(AV v) { return a_is(v, O_QTY) && QTY(v)->tv.t == T_OBJ; }
static AV qval(AV v) { return a_is(v, O_QTY) ? (QTY(v)->tv.t == T_OBJ ? QTY(v)->tv : a_float(QTY(v)->v)) : v; }
static const int16_t no_dim[7] = {0};
static const int16_t *qdim(AV v) { return a_is(v, O_QTY) ? QTY(v)->dim : no_dim; }
AV a_qty_make(AV val, const int16_t *dim) {
    if (dimless(dim)) return val;
    if (val.t == T_FLOAT || val.t == T_INT) return a_qty(val.t == T_FLOAT ? val.f : (double)val.i, dim, NULL, 1);
    int sp = a_ntmp; A_PUSH(val);
    AQty *q = (AQty *)a_alloc(sizeof(AQty), O_QTY);
    q->v = 0; memcpy(q->dim, dim, sizeof q->dim); q->tv = val; a_own(val); q->dtext = NULL; q->dscale = 1;
    a_ntmp = sp; return a_obj(q);
}
static void same_or_fail(AV a, AV b, const char *verb) {
    char x[96], y[96];
    if (same_dim(qdim(a), qdim(b))) return;
    if (!a_is(a, O_QTY) && is_zero_num(a)) return;
    if (!a_is(b, O_QTY) && is_zero_num(b)) return;
    a_error("UnitError", "cannot %s %s and %s", verb, dim_desc(qdim(a), x, sizeof x), dim_desc(qdim(b), y, sizeof y));
}
static AV qty_binop_gen(int op, AV a, AV b) {
    int16_t d[7];
    const int16_t *da = qdim(a), *db = qdim(b);
    AV va = qval(a), vb = qval(b);
    int sp = a_ntmp; A_PUSH(va); A_PUSH(vb);
    AV r;
    switch (op) {
    case OP_ADD: case OP_SUB: case OP_MOD:
        same_or_fail(a, b, op == OP_ADD ? "add" : op == OP_SUB ? "subtract" : "take modulo of");
        r = a_binop(op, va, vb); a_ntmp = sp; return a_qty_make(r, a_is(a, O_QTY) ? da : db);
    case OP_MUL: case OP_DIV: case OP_MATMUL:
        for (int i = 0; i < 7; i++) d[i] = (int16_t)(da[i] + (op == OP_DIV ? -1 : 1) * db[i]);
        r = a_binop(op, va, vb); a_ntmp = sp; return a_qty_make(r, d);
    case OP_POW: {
        if (a_is(b, O_QTY)) a_error("UnitError", "exponent must be dimensionless");
        double p = vb.t == T_FLOAT ? vb.f : (double)vb.i;
        for (int i = 0; i < 7; i++) d[i] = (int16_t)nearbyint(da[i] * p);
        r = a_binop(op, va, vb); a_ntmp = sp; return a_qty_make(r, d);
    }
    default: a_error("TypeError", "unsupported operand types for %s with a quantity", opname(op));
    }
}
AV a_qty_cmp(int op, AV a, AV b) { same_or_fail(a, b, "compare"); return a_tensor_cmp(op, qval(a), qval(b)); }
/* built-in functions applied to a tensor with a unit: what happens to the unit */
static AV qty_builtin(ABuiltin *f, int n, AV *a, ADict *kw) {
    static const char *same[] = {"sum", "mean", "max", "min", "norm", "abs", "cumsum", "reshape", "transpose", "flatten",
        "squeeze", "unsqueeze", "std", "clip", "sort", "permute", "swapaxes", "to_gpu", "to_host", "to_cpu", "copy", NULL};
    static const char *plain[] = {"argmax", "argmin", "shape", "ndim", "len", NULL};
    const char *nm = f->name;
    if ((!strcmp(nm, "stack") || !strcmp(nm, "concat") || !strcmp(nm, "tensor")) && n >= 1 && (a_is(a[0], O_LIST) || a_is(a[0], O_TUPLE))) {
        AList *l = LIST(a[0]); if (!l->len || !a_is(l->v[0], O_QTY)) return A_NONE;
        int sp = a_ntmp; AV vals = a_list(l->len, l->v); A_PUSH(vals);
        for (int64_t i = 0; i < l->len; i++) { same_or_fail(l->v[0], l->v[i], "join"); { AV a_wv_ = qval(l->v[i]); a_put(&LIST(vals)->v[i], a_wv_); } }
        AV args[8]; args[0] = vals; for (int i = 1; i < n && i < 8; i++) args[i] = a[i];
        AV r = f->fn(n, args, kw, f->self); A_PUSH(r);
        r = a_qty_make(r, QTY(l->v[0])->dim); a_ntmp = sp; return r;
    }
    if (n >= 2 && (!strcmp(nm, "dot") || !strcmp(nm, "matmul") || !strcmp(nm, "outer") || !strcmp(nm, "cross")) &&
        (a_is(a[0], O_QTY) || a_is(a[1], O_QTY))) {                 /* products: the units multiply */
        int16_t d2[7]; const int16_t *x = qdim(a[0]), *y = qdim(a[1]);
        for (int i = 0; i < 7; i++) d2[i] = (int16_t)(x[i] + y[i]);
        AV args[8]; args[0] = qval(a[0]); args[1] = qval(a[1]); for (int i = 2; i < n && i < 8; i++) args[i] = a[i];
        int sp = a_ntmp; A_PUSH(args[0]); A_PUSH(args[1]);
        AV r = f->fn(n, args, kw, f->self); a_ntmp = sp; return a_qty_make(r, d2);
    }
    if (n < 1 || !qt(a[0])) return A_NONE;
    int16_t d[7]; const int16_t *dim = QTY(a[0])->dim; int keep = 0;
    for (int i = 0; same[i]; i++) if (!strcmp(nm, same[i])) { memcpy(d, dim, sizeof d); keep = 1; }
    if (!strcmp(nm, "sqrt")) { for (int i = 0; i < 7; i++) d[i] = (int16_t)(dim[i] / 2); keep = 1; }
    if (!strcmp(nm, "var")) { for (int i = 0; i < 7; i++) d[i] = (int16_t)(dim[i] * 2); keep = 1; }
    int pl = 0; for (int i = 0; plain[i]; i++) if (!strcmp(nm, plain[i])) pl = 1;
    if (!keep && !pl) return A_NONE;
    AV args[8]; args[0] = QTY(a[0])->tv; for (int i = 1; i < n && i < 8; i++) args[i] = a[i];
    AV r = f->fn(n, args, kw, f->self);
    return pl ? r : a_qty_make(r, d);
}

AV a_as_unit(AV v, const int16_t *dim, const char *text, double scale) {
    char x[96], y[96];
    if (qt(v)) {
        if (!same_dim(QTY(v)->dim, dim)) a_error("UnitError", "cannot express %s in [%s] (%s)", dim_desc(QTY(v)->dim, x, sizeof x), text, dim_desc(dim, y, sizeof y));
        AV r = a_qty_make(QTY(v)->tv, dim); if (a_is(r, O_QTY)) { int sp = a_ntmp; A_PUSH(r); AV t = a_str(text); a_ntmp = sp; if (QTY(r)->dtext) a_drop(a_obj(QTY(r)->dtext)); QTY(r)->dtext = STR(t); a_own(t); QTY(r)->dscale = scale; } return r;
    }
    if (a_is(v, O_QTY)) {
        if (!same_dim(QTY(v)->dim, dim)) a_error("UnitError", "cannot express %s in [%s] (%s)", dim_desc(QTY(v)->dim, x, sizeof x), text, dim_desc(dim, y, sizeof y));
        return a_qty(QTY(v)->v, dim, text, scale);
    }
    if (!num(v)) a_error("TypeError", "cannot convert %s to [%s]", tname(v), text);
    if (!dimless(dim)) a_error("UnitError", "cannot express a dimensionless number in [%s] (%s)", text, dim_desc(dim, y, sizeof y));
    return a_float(fval(v) / scale);
}

/* =================================================================== arithmetic */
static int64_t floordiv_i(int64_t a, int64_t b) {
    if (b == 0) a_error("ZeroDivisionError", "integer division by zero");
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q--;
    return q;
}
static int64_t mod_i(int64_t a, int64_t b) {
    if (b == 0) a_error("ZeroDivisionError", "integer modulo by zero");
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
static double mod_f(double a, double b) {
    if (b == 0.0) a_error("ZeroDivisionError", "float modulo");
    double r = fmod(a, b);
    if (r != 0.0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
static AV seq_repeat(AV s, int64_t k) {
    if (k < 0) k = 0;
    if (a_is(s, O_STR)) {
        SB b = {0};
        for (int64_t i = 0; i < k; i++) sb_put(&b, STR(s)->s, STR(s)->len);
        return sb_done(&b);
    }
    AList *src = LIST(s);
    AList *l = new_list(0, (AKind)s.o->kind);
    for (int64_t i = 0; i < k; i++) for (int64_t j = 0; j < src->len; j++) a_list_append(l, src->v[j]);
    return a_obj(l);
}
static AV inst_op(AV a, AV b, const char *name, const char *rname, int *ok) {
    *ok = 1;
    if (a_is(a, O_INST)) { AV f = a_getattr(a, name); if (f.t != 255) return a_call(f, 1, &b, NULL); }
    if (a_is(b, O_INST) && rname) { AV f = a_getattr(b, rname); if (f.t != 255) return a_call(f, 1, &a, NULL); }
    *ok = 0; return A_NONE;
}
static const char *opname(int op) {
    static const char *n[] = {"", "+", "-", "*", "/", "//", "%", "**", "@", "&", "|", "^", "<<", ">>"};
    return op < (int)(sizeof n / sizeof *n) ? n[op] : "?";
}
static const char *tname(AV v);
static const char *py_tname(AV v) { return v.t == T_NONE ? "NoneType" : tname(v); }   /* Python's name, for its messages */
static const char *tname(AV v) {
    switch (v.t) {
    case T_NONE: return "None"; case T_BOOL: return "bool"; case T_INT: return "int"; case T_FLOAT: return "float";
    default: break;
    }
    switch (v.o->kind) {
    case O_STR: return "str"; case O_BYTES: return "bytes"; case O_BYTEARRAY: return "bytearray"; case O_DEC: return "decimal.Decimal"; case O_BIG: return "int"; case O_COMPLEX: return "complex"; case O_CTENSOR: return "tensor"; case O_LIST: return "list"; case O_TUPLE: return "tuple"; case O_DICT: return "dict";
    case O_SET: return "set"; case O_FUNC: case O_BUILTIN: case O_BOUND: return "function"; case O_CLASS: return "type";
    case O_INST: return ((AInst *)v.o)->cls->name->s; case O_RANGE: return "range";
    default: return "object";
    }
}
static const char *const a_dn[] = {"", "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__", "__matmul__", "__and__", "__or__", "__xor__", "__lshift__", "__rshift__"};
static const char *const a_rn[] = {"", "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "__rfloordiv__", "__rmod__", "__rpow__", "__rmatmul__", "__rand__", "__ror__", "__rxor__", "__rlshift__", "__rrshift__"};
/* "…%s…%5.2f…" % args, as Python (use pycompat): flags - + space # 0, width, .precision, d i u f F e E g G x X o c s r a %, %(key)s */
static AV py_percent(AV fmt, AV args) {
    AStr *f = STR(fmt); SB out = {0}; int sp = a_ntmp; A_PUSH(fmt); A_PUSH(args);
    int is_seq = a_is(args, O_TUPLE); int64_t ai = 0, na = is_seq ? LIST(args)->len : 1;
    for (int64_t i = 0; i < f->len; i++) {
        char c = f->s[i];
        if (c != '%') { sb_put(&out, &c, 1); continue; }
        i++; if (i >= f->len) a_error("ValueError", "incomplete format");
        if (f->s[i] == '%') { sb_puts(&out, "%"); continue; }
        AV val; int have = 0;
        if (f->s[i] == '(') {
            int64_t j = i + 1; while (j < f->len && f->s[j] != ')') j++;
            AV key = a_strn(f->s + i + 1, j - i - 1); A_PUSH(key); val = a_getitem(args, key); have = 1; i = j + 1;
        }
        char flags[8]; int nf = 0; while (i < f->len && strchr("-+ #0", f->s[i]) && nf < 6) flags[nf++] = f->s[i++]; flags[nf] = 0;
        char width[24] = "", prec[24] = ""; int nw = 0, npr = -1;
        if (i < f->len && f->s[i] == '*') { AV w = LIST(args)->v[ai++]; snprintf(width, sizeof width, "%lld", (long long)w.i); i++; }
        else while (i < f->len && f->s[i] >= '0' && f->s[i] <= '9' && nw < 20) width[nw++] = f->s[i++];
        if (nw) width[nw] = 0;
        if (i < f->len && f->s[i] == '.') { i++; npr = 0; while (i < f->len && f->s[i] >= '0' && f->s[i] <= '9' && npr < 20) prec[npr++] = f->s[i++]; prec[npr] = 0; }
        if (i >= f->len) a_error("ValueError", "incomplete format");
        char t = f->s[i];
        if (!have) { if (ai >= na) a_error("TypeError", "not enough arguments for format string"); val = is_seq ? LIST(args)->v[ai++] : (ai++, args); }
        int left = strchr(flags, '-') != NULL, zero = strchr(flags, '0') != NULL && !left, alt = strchr(flags, '#') != NULL;
        char sign = strchr(flags, '+') ? '+' : strchr(flags, ' ') ? ' ' : 0;
        char spec[96]; AV txt;
        if (t == 's' || t == 'r' || t == 'a') {
            AV sv = t == 's' ? a_to_str(val) : a_repr(val); A_PUSH(sv);
            if (npr >= 0) { int64_t k = atoi(prec); if (k < STR(sv)->nchars) sv = a_getitem(sv, a_slice(a_int(0), a_int(k), A_NONE)); A_PUSH(sv); }
            snprintf(spec, sizeof spec, "%s%s", left ? "<" : ">", width); txt = a_format(sv, spec);
        } else if (t == 'c') {
            AV sv = a_is(val, O_STR) ? val : a_call(a_global_builtin("chr"), 1, &val, NULL); A_PUSH(sv);
            snprintf(spec, sizeof spec, "%s%s", left ? "<" : ">", width); txt = a_format(sv, spec);
        } else {
            AV nv = val;
            if (strchr("diuxXoc", t)) { if (nv.t == T_FLOAT) nv = a_int((int64_t)nv.f); else if (!(nv.t == T_INT || nv.t == T_BOOL || a_is(nv, O_BIG))) a_error("TypeError", "%%%c format: a real number is required, not %s", t, tname(nv)); if (nv.t == T_BOOL) nv = a_int(nv.i); }
            else { if (nv.t == T_INT || nv.t == T_BOOL) nv = a_float((double)nv.i); else if (nv.t != T_FLOAT && !a_is(nv, O_BIG) && !a_is(nv, O_DEC)) a_error("TypeError", "must be real number, not %s", tname(nv)); }
            char tt = t == 'i' || t == 'u' ? 'd' : t;
            char sg[2] = {sign, 0};
            snprintf(spec, sizeof spec, "%s%s%s%s%s%s%s%c", left ? "<" : "", sg, alt ? "#" : "", zero ? "0" : "", width, npr >= 0 ? "." : "", npr >= 0 ? prec : "", tt);
            if (tt == 'f' || tt == 'F' || tt == 'e' || tt == 'E' || tt == 'g' || tt == 'G') { if (npr < 0) { snprintf(spec, sizeof spec, "%s%s%s%s%s.6%c", left ? "<" : "", sg, alt ? "#" : "", zero ? "0" : "", width, tt); } }
            A_PUSH(nv); txt = a_format(nv, spec);
        }
        sb_put(&out, STR(txt)->s, STR(txt)->len);
    }
    if (is_seq && ai < na) a_error("TypeError", "not all arguments converted during string formatting");
    a_ntmp = sp; return sb_done(&out);
}
static AV str_concat(AV a, AV b) {                       /* one allocation; the parts' character counts add up */
    int sp = a_ntmp; A_PUSH(a); A_PUSH(b);
    int64_t na = STR(a)->len, nb = STR(b)->len;
    AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)(na + nb) + 1, O_STR);
    memcpy(o->s, STR(a)->s, (size_t)na); memcpy(o->s + na, STR(b)->s, (size_t)nb); o->s[na + nb] = 0;
    o->len = na + nb; o->nchars = STR(a)->nchars + STR(b)->nchars; o->ascii = STR(a)->ascii && STR(b)->ascii;
    a_ntmp = sp; return a_obj(o);
}
AV a_binop(int op, AV a, AV b) {
    if (op == OP_ADD && a.t == T_OBJ && b.t == T_OBJ && a.o->kind == O_STR && b.o->kind == O_STR) return str_concat(a, b);
    if (a.t != T_OBJ && b.t != T_OBJ) {                  /* numbers: straight to their cases */
        if ((a.t == T_INT || a.t == T_BOOL) && (b.t == T_INT || b.t == T_BOOL)) goto ints;
        if ((a.t == T_FLOAT || a.t == T_INT || a.t == T_BOOL) && (b.t == T_FLOAT || b.t == T_INT || b.t == T_BOOL)) goto nums;
    }
    if ((a.t == T_OBJ && a.o->kind == O_DEC) || (b.t == T_OBJ && b.o->kind == O_DEC)) return a_dec_binop(op, a, b);
    if ((a.t == T_OBJ && a.o->kind == O_BIG) || (b.t == T_OBJ && b.o->kind == O_BIG)) {
        if (!((a_is(a, O_INST) || a_is(b, O_INST)) && op >= OP_ADD && op <= OP_SHR) && !a_is_tn(a) && !a_is_tn(b) &&
            !(op == OP_MOD && (a_is(a, O_STR) || a_is(a, O_BYTES)))) return a_big_binop(op, a, b);   /* ("%d" % big: formatting) */
    }
    if ((a_is(a, O_INST) || a_is(b, O_INST)) && op >= OP_ADD && op <= OP_SHR) {   /* a class's operators win over tensors */
        int ok; AV r = inst_op(a, b, a_dn[op], a_rn[op], &ok); if (ok) return r;
    }
    if ((a.t == T_OBJ && (a.o->kind == O_COMPLEX || a.o->kind == O_CTENSOR)) || (b.t == T_OBJ && (b.o->kind == O_COMPLEX || b.o->kind == O_CTENSOR))) return a_cplx_binop(op, a, b);
    if (a_is(a, O_NODE) || a_is(b, O_NODE)) return a_tensor_binop(op, a, b);
    if (a_is(a, O_QTY) || a_is(b, O_QTY)) return qty_binop(op, a, b);
    if (a_is_tn(a) || a_is_tn(b)) return a_tensor_binop(op, a, b);
    if ((a.t == T_INT || a.t == T_BOOL) && (b.t == T_INT || b.t == T_BOOL)) {
ints:;
        int64_t x = a.i, y = b.i, r;
        switch (op) {
        case OP_ADD: if (__builtin_add_overflow(x, y, &r)) return a_big_binop(op, a, b); return a_int(r);
        case OP_SUB: if (__builtin_sub_overflow(x, y, &r)) return a_big_binop(op, a, b); return a_int(r);
        case OP_MUL: if (__builtin_mul_overflow(x, y, &r)) return a_big_binop(op, a, b); return a_int(r);
        case OP_DIV: if (y == 0) a_error("ZeroDivisionError", "division by zero"); return a_float((double)x / (double)y);
        case OP_FLOORDIV: return a_int(floordiv_i(x, y));
        case OP_MOD: return a_int(mod_i(x, y));
        case OP_POW: {
            if (y < 0) return a_float(pow((double)x, (double)y));
            int64_t acc = 1, base = x; int64_t e = y;
            while (e) {
                if (e & 1) { if (__builtin_mul_overflow(acc, base, &acc)) return a_big_binop(op, a, b); }
                e >>= 1;
                if (e && __builtin_mul_overflow(base, base, &base)) return a_big_binop(op, a, b);
            }
            return a_int(acc);
        }
        case OP_AND: return a.t == T_BOOL && b.t == T_BOOL ? a_bool(x & y) : a_int(x & y);
        case OP_OR: return a.t == T_BOOL && b.t == T_BOOL ? a_bool(x | y) : a_int(x | y);
        case OP_XOR: return a.t == T_BOOL && b.t == T_BOOL ? a_bool(x ^ y) : a_int(x ^ y);
        case OP_SHL: if (y < 0) a_error("ValueError", "negative shift count"); if (x == 0) return a_int(0); if (y < 63 && ((x << y) >> y) == x) return a_int(x << y); return a_big_binop(op, a, b);
        case OP_SHR: if (y < 0) a_error("ValueError", "negative shift count"); return a_int(y >= 63 ? (x < 0 ? -1 : 0) : x >> y);
        default: break;
        }
    }
    if (num(a) && num(b)) {
nums:;
        double x = fval(a), y = fval(b);
        switch (op) {
        case OP_ADD: return a_float(x + y);
        case OP_SUB: return a_float(x - y);
        case OP_MUL: return a_float(x * y);
        case OP_DIV: if (y == 0.0) a_error("ZeroDivisionError", "float division by zero"); return a_float(x / y);
        case OP_FLOORDIV: if (y == 0.0) a_error("ZeroDivisionError", "float floor division by zero"); return a_float(floor(x / y));
        case OP_MOD: return a_float(mod_f(x, y));
        case OP_POW:
            if (x == 0.0 && y < 0.0) a_error("ZeroDivisionError", "0.0 cannot be raised to a negative power");
            if (x < 0.0 && isfinite(x) && isfinite(y) && y != floor(y)) {     /* as Python: a negative number to a fractional power is complex (-inf: pow, inf) */
                double m = pow(-x, y), t = y * 3.14159265358979323846;
                return a_cplx(m * cos(t), m * sin(t));
            }
            return a_float(pow(x, y));
        default: break;
        }
    }
    if ((op == OP_ADD && (a_is(a, O_BYTEARRAY) || a_is(b, O_BYTEARRAY)) && (a_is(a, O_BYTES) || a_is(a, O_BYTEARRAY)) && (a_is(b, O_BYTES) || a_is(b, O_BYTEARRAY)))
        || (op == OP_MUL && (a_is(a, O_BYTEARRAY) || a_is(b, O_BYTEARRAY)))) {
        int ba = a_is(a, O_BYTEARRAY); int sp = a_ntmp;
        AV r = a_binop(op, ba_bytes(a), ba_bytes(b)); A_PUSH(r);
        if (ba || op == OP_MUL) r = ba_from(r);
        a_ntmp = sp; return r;
    }
    if (op == OP_ADD && a.t == T_OBJ && b.t == T_OBJ && a.o->kind == b.o->kind) {
        if (a.o->kind == O_STR) return str_concat(a, b);
        if (a.o->kind == O_BYTES) {
            SB s = {0}; sb_put(&s, STR(a)->s, STR(a)->len); sb_put(&s, STR(b)->s, STR(b)->len);
            AV r = a_bytes(s.p ? s.p : "", s.n); free(s.p); return r;
        }
        if (a.o->kind == O_LIST || a.o->kind == O_TUPLE) {
            AList *l = new_list(0, (AKind)a.o->kind);
            for (int64_t i = 0; i < LIST(a)->len; i++) a_list_append(l, LIST(a)->v[i]);
            for (int64_t i = 0; i < LIST(b)->len; i++) a_list_append(l, LIST(b)->v[i]);
            return a_obj(l);
        }
    }
    if (op == OP_MUL && (a_is(a, O_BYTES) || a_is(b, O_BYTES)) && (a.t == T_INT || b.t == T_INT)) {
        AV bs = a_is(a, O_BYTES) ? a : b; int64_t k = a.t == T_INT ? a.i : b.i; SB sb = {0};
        for (int64_t i = 0; i < k; i++) sb_put(&sb, STR(bs)->s, STR(bs)->len);
        AV r = a_bytes(sb.p ? sb.p : "", sb.n); free(sb.p); return r;
    }
    if (op == OP_MUL) {
        if ((a_is(a, O_STR) || a_is(a, O_LIST) || a_is(a, O_TUPLE)) && (b.t == T_INT || b.t == T_BOOL)) return seq_repeat(a, b.i);
        if ((a_is(b, O_STR) || a_is(b, O_LIST) || a_is(b, O_TUPLE)) && (a.t == T_INT || a.t == T_BOOL)) return seq_repeat(b, a.i);
    }
    if (op == OP_MOD && a_is(a, O_STR)) { if (a_pymode) return py_percent(a, b); a_error("TypeError", "%%-formatting of strings: use an f-string"); }
    if ((op == OP_OR || op == OP_AND || op == OP_SUB || op == OP_XOR) && a_is(a, O_SET) && a_is(b, O_SET)) {
        AV r = a_set();
        ADict *x = DICT(a), *y = DICT(b);
        for (int64_t i = 0; i < x->nent; i++) if (x->e[i].used) {
            int inb = a_dict_get(y, x->e[i].k, NULL);
            if (op == OP_OR || (op == OP_AND && inb) || ((op == OP_SUB || op == OP_XOR) && !inb)) a_dict_set(DICT(r), x->e[i].k, A_NONE);
        }
        if (op == OP_OR || op == OP_XOR)
            for (int64_t i = 0; i < y->nent; i++) if (y->e[i].used && (op == OP_OR || !a_dict_get(x, y->e[i].k, NULL))) a_dict_set(DICT(r), y->e[i].k, A_NONE);
        return r;
    }
    if (op == OP_OR && a_is(a, O_DICT) && a_is(b, O_DICT)) {
        AV r = a_dict();
        for (int k = 0; k < 2; k++) { ADict *d = DICT(k ? b : a); for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set(DICT(r), d->e[i].k, d->e[i].v); }
        return r;
    }
    static const char *dn[] = {"", "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__", "__matmul__", "__and__", "__or__", "__xor__", "__lshift__", "__rshift__"};
    static const char *rn[] = {"", "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "__rfloordiv__", "__rmod__", "__rpow__", "__rmatmul__", "__rand__", "__ror__", "__rxor__", "__rlshift__", "__rrshift__"};
    if (op >= OP_ADD && op <= OP_SHR) { int ok; AV r = inst_op(a, b, dn[op], rn[op], &ok); if (ok) return r; }
    if (op == OP_ADD && (a_is(a, O_STR) || a_is(a, O_LIST) || a_is(a, O_TUPLE)) && !a_is(b, (AKind)a.o->kind))   /* Python's words */
        a_error("TypeError", "can only concatenate %s (not \"%s\") to %s", tname(a), tname(b), tname(a));
    if (op == OP_MUL && (a_is(a, O_STR) || a_is(a, O_LIST) || a_is(a, O_TUPLE)) && !num(b))
        a_error("TypeError", "can't multiply sequence by non-int of type '%s'", py_tname(b));
    if (op == OP_MUL && (a_is(b, O_STR) || a_is(b, O_LIST) || a_is(b, O_TUPLE)) && !num(a))
        a_error("TypeError", "can't multiply sequence by non-int of type '%s'", py_tname(a));
    a_error("TypeError", "unsupported operand type(s) for %s: '%s' and '%s'", op == OP_POW ? "** or pow()" : opname(op), py_tname(a), py_tname(b));
}
static AV inst_method(AV o, const char *name);
AV a_unop(int op, AV a) {
    if (a_is(a, O_DEC) && (op == OP_NEG || op == OP_POS)) return a_dec_unop(op, a);
    if ((a_is(a, O_COMPLEX) || a_is(a, O_CTENSOR)) && (op == OP_NEG || op == OP_POS)) return op == OP_NEG ? a_cplx_neg(a) : a;
    if (a_is_tn(a)) {
        if (op == OP_NEG) return a_tensor_neg(a);
        if (op == OP_INV) {                                    /* ~ : logical not of a bool tensor, else -x - 1 */
            AV dt = a_getattr(a, "dtype");
            if (a_is(dt, O_STR) && !strcmp(STR(dt)->s, "bool")) return a_tensor_cmp(OP_EQ, a, a_bool(0));
            AV m = a_tensor_neg(a); int sp = a_ntmp; A_PUSH(m); AV r = a_binop(OP_SUB, m, a_int(1)); a_ntmp = sp; return r;
        }
        if (op == OP_POS) return a;
        if (op == OP_NOT) return a_bool(!a_tensor_truthy(a));
    }
    switch (op) {
    case OP_NOT: return a_bool(!a_truthy(a));
    case OP_NEG:
        if (qt(a)) return a_qty_make(a_unop(OP_NEG, QTY(a)->tv), QTY(a)->dim);
        if (a_is(a, O_QTY)) return a_qty(-QTY(a)->v, QTY(a)->dim, NULL, 1);
        if (a.t == T_INT || a.t == T_BOOL) { if (a.i == INT64_MIN) return a_big_neg(a); return a_int(-a.i); }
        if (a_is(a, O_BIG)) return a_big_neg(a);
        if (a.t == T_FLOAT) return a_float(-a.f);
        if (a_is(a, O_INST)) { AV f = a_getattr(a, "__neg__"); if (f.t != 255) return a_call(f, 0, NULL, NULL); }
        break;
    case OP_POS: if (a_is(a, O_QTY)) return a; if (num(a)) return a.t == T_BOOL ? a_int(a.i) : a; break;
    case OP_INV:
        if (a.t == T_INT || a.t == T_BOOL) return a_int(~a.i);
        if (a_is(a, O_INST)) { AV f = inst_method(a, "__invert__"); if (f.t != 255) return a_call(f, 0, NULL, NULL); }
        break;
    default: break;
    }
    a_error("TypeError", "bad operand type for unary operator: '%s'", tname(a));
}
static int cmp_order(AV a, AV b) {   /* <0, 0, >0 */
    a = ba_bytes(a); b = ba_bytes(b);
    if (a_is(a, O_QTY) || a_is(b, O_QTY)) {
        int ok; double x, y;
        if (a_is(a, O_QTY)) { x = QTY(a)->v; y = qty_same(a, b, "compare", &ok); } else { y = QTY(b)->v; x = qty_same(b, a, "compare", &ok); }
        return x < y ? -1 : x > y;
    }
    if (num(a) && num(b)) {
        if (a.t != T_FLOAT && b.t != T_FLOAT) return a.i < b.i ? -1 : a.i > b.i;
        double x = fval(a), y = fval(b);
        return x < y ? -1 : x > y;
    }
    if ((a_is(a, O_STR) && a_is(b, O_STR)) || (a_is(a, O_BYTES) && a_is(b, O_BYTES))) {
        int64_t n = STR(a)->len < STR(b)->len ? STR(a)->len : STR(b)->len;
        int c = memcmp(STR(a)->s, STR(b)->s, (size_t)n);
        if (c) return c;
        return STR(a)->len < STR(b)->len ? -1 : STR(a)->len > STR(b)->len;
    }
    if ((a_is(a, O_LIST) && a_is(b, O_LIST)) || (a_is(a, O_TUPLE) && a_is(b, O_TUPLE))) {
        int64_t n = LIST(a)->len < LIST(b)->len ? LIST(a)->len : LIST(b)->len;
        for (int64_t i = 0; i < n; i++) {
            if (a_eq(LIST(a)->v[i], LIST(b)->v[i])) continue;
            return cmp_order(LIST(a)->v[i], LIST(b)->v[i]);
        }
        return LIST(a)->len < LIST(b)->len ? -1 : LIST(a)->len > LIST(b)->len;
    }
    if (a_is(a, O_INST)) {
        AV f = a_getattr(a, "__lt__");
        if (f.t != 255) { if (a_truthy(a_call(f, 1, &b, NULL))) return -1; AV g = a_getattr(b, "__lt__"); if (g.t != 255 && a_truthy(a_call(g, 1, &a, NULL))) return 1; return 0; }
    }
    a_error("TypeError", "'<' not supported between '%s' and '%s'", tname(a), tname(b));
}
static int tensor_cmp_applies(int op, AV a, AV b) {
    if (op == OP_IN || op == OP_NOTIN || op == OP_IS || op == OP_ISNOT) return 0;
    if (!(a_is_tn(a) || a_is_tn(b))) return 0;
    if ((op == OP_EQ || op == OP_NE) && (a.t == T_NONE || b.t == T_NONE || a_is(a, O_STR) || a_is(b, O_STR))) return 0;
    return 1;
}
/* a class's rich comparisons (__lt__ ... __eq__) give their own result, with Python's reflected fallback */
static AV class_lookup(AClass *c, const char *name);
static AV inst_method(AV o, const char *name) {               /* a method the class defines (not __getattr__) */
    if (!a_is(o, O_INST)) return (AV){.tw = 255};
    AV v = class_lookup(((AInst *)o.o)->cls, name);
    return a_is(v, O_FUNC) ? a_bound(o, v) : (AV){.tw = 255};
}
static int inst_cmp(int op, AV a, AV b, AV *out) {
    if (!(a_is(a, O_INST) || a_is(b, O_INST))) return 0;
    const char *nm, *rn;
    switch (op) {
    case OP_LT: nm = "__lt__"; rn = "__gt__"; break; case OP_LE: nm = "__le__"; rn = "__ge__"; break;
    case OP_GT: nm = "__gt__"; rn = "__lt__"; break; case OP_GE: nm = "__ge__"; rn = "__le__"; break;
    case OP_EQ: nm = rn = "__eq__"; break; case OP_NE: nm = rn = "__ne__"; break;
    default: return 0;
    }
    if (a_is(a, O_INST)) { AV f = inst_method(a, nm); if (f.t != 255) { *out = a_call(f, 1, &b, NULL); return 1; } }
    if (a_is(b, O_INST)) { AV f = inst_method(b, rn); if (f.t != 255) { *out = a_call(f, 1, &a, NULL); return 1; } }
    if (op == OP_NE) { AV r; if (inst_cmp(OP_EQ, a, b, &r)) { *out = a_bool(!a_truthy(r)); return 1; } }
    if (op == OP_GT || op == OP_GE) {                       /* only __lt__ / __le__ defined: the mirror */
        AV f = inst_method(b, op == OP_GT ? "__lt__" : "__le__");
        if (f.t != 255) { *out = a_call(f, 1, &a, NULL); return 1; }
    }
    return 0;
}
AV a_cmp_slow(int op, AV a, AV b) {
    { AV r; if (inst_cmp(op, a, b, &r)) return r; }
    if ((op == OP_EQ || op == OP_NE) && (a_is(a, O_CTENSOR) || a_is(b, O_CTENSOR))) return a_cplx_binop(op, a, b);
    if ((qt(a) || qt(b)) && op != OP_IN && op != OP_NOTIN && op != OP_IS && op != OP_ISNOT) return a_qty_cmp(op, a, b);
    if (tensor_cmp_applies(op, a, b)) return a_tensor_cmp(op, a, b);
    return a_bool(a_compare(op, a, b));
}
static int a_dict_has(ADict *d, AV k);
int a_compare_x(int op, AV a, AV b) {
    if ((op == OP_LT || op == OP_LE || op == OP_GT || op == OP_GE) && (a_is(a, O_DEC) || a_is(b, O_DEC))) return a_truthy(a_dec_binop(op, a, b));
    if ((op == OP_LT || op == OP_LE || op == OP_GT || op == OP_GE) && (a_is(a, O_BIG) || a_is(b, O_BIG))) return a_truthy(a_big_binop(op, a, b));
    { AV r; if (op != OP_EQ && op != OP_NE && inst_cmp(op, a, b, &r)) return a_truthy(r); }
    if ((qt(a) || qt(b)) && op != OP_IN && op != OP_NOTIN && op != OP_IS && op != OP_ISNOT) return a_tensor_truthy(a_qty_cmp(op, a, b));
    if (tensor_cmp_applies(op, a, b)) return a_tensor_truthy(a_tensor_cmp(op, a, b));
    switch (op) {
    case OP_EQ: return a_eq(a, b);
    case OP_NE: return !a_eq(a, b);
    case OP_IS: if (a_is(a, O_BUILTIN) && a_is(b, O_BUILTIN)) return a_eq(a, b); return a.t == b.t && (a.t == T_NONE || a.i == b.i);
    case OP_ISNOT: if (a_is(a, O_BUILTIN) && a_is(b, O_BUILTIN)) return !a_eq(a, b); return !(a.t == b.t && (a.t == T_NONE || a.i == b.i));
    case OP_IN: return a_contains(b, a);
    case OP_NOTIN: return !a_contains(b, a);
    default: break;
    }
    if ((a.t == T_FLOAT && isnan(a.f)) || (b.t == T_FLOAT && isnan(b.f))) return 0;
    if (a_is(a, O_SET) && a_is(b, O_SET)) {     /* sets: subset order (partial, as in Python) */
        AV x = a, y = b;
        if (op == OP_GT || op == OP_GE) { x = b; y = a; }
        ADict *X = DICT(x), *Y = DICT(y);
        if (X->len > Y->len || ((op == OP_LT || op == OP_GT) && X->len == Y->len)) return 0;
        for (int64_t i = 0; i < X->nent; i++) if (X->e[i].used && !a_dict_has(Y, X->e[i].k)) return 0;
        return 1;
    }
    int c = cmp_order(a, b);
    switch (op) {
    case OP_LT: return c < 0; case OP_LE: return c <= 0; case OP_GT: return c > 0; case OP_GE: return c >= 0;
    default: return 0;
    }
}
int a_contains(AV c, AV x) {
    if (c.t != T_OBJ) a_error("TypeError", "argument of type '%s' is not iterable", tname(c));
    c = ba_bytes(c); x = ba_bytes(x);
    switch (c.o->kind) {
    case O_BYTES: {
        if (x.t == T_INT) { for (int64_t i = 0; i < STR(c)->len; i++) if ((unsigned char)STR(c)->s[i] == x.i) return 1; return 0; }
        if (!a_is(x, O_BYTES)) a_error("TypeError", "a bytes-like object is required, not '%s'", tname(x));
        if (STR(x)->len == 0) return 1;
        for (int64_t i = 0; i + STR(x)->len <= STR(c)->len; i++) if (!memcmp(STR(c)->s + i, STR(x)->s, (size_t)STR(x)->len)) return 1;
        return 0;
    }
    case O_STR: {
        if (!a_is(x, O_STR)) a_error("TypeError", "'in <string>' requires string as left operand");
        if (STR(x)->len == 0) return 1;
        for (int64_t i = 0; i + STR(x)->len <= STR(c)->len; i++) if (!memcmp(STR(c)->s + i, STR(x)->s, (size_t)STR(x)->len)) return 1;
        return 0;
    }
    case O_LIST: case O_TUPLE:                       /* as Python: the same object is in, then == */
        for (int64_t i = 0; i < LIST(c)->len; i++) { AV v = LIST(c)->v[i]; if ((v.t == T_OBJ && x.t == T_OBJ && v.o == x.o) || a_eq(v, x)) return 1; }
        return 0;
    case O_DICT: case O_SET: return a_dict_get(DICT(c), x, NULL);
    case O_RANGE: {
        ARange *r = (ARange *)c.o;
        if (!(x.t == T_INT || x.t == T_BOOL)) { if (x.t == T_FLOAT && x.f == floor(x.f)) x = a_int((int64_t)x.f); else return 0; }
        if (r->step > 0 ? (x.i < r->start || x.i >= r->stop) : (x.i > r->start || x.i <= r->stop)) return 0;
        return (x.i - r->start) % r->step == 0;
    }
    case O_INST: { AV f = a_getattr(c, "__contains__"); if (f.t != 255) return a_truthy(a_call(f, 1, &x, NULL)); break; }
    default: break;
    }
    int sp = a_ntmp; AV it = a_iter(c), v; A_PUSH(it);
    while (a_next(it, &v)) if (a_eq(v, x)) { a_ntmp = sp; return 1; }
    a_ntmp = sp; return 0;
}

/* =================================================================== length, indexing */
static _Noreturn void a_key_error(AV k) {
    SB b = {0};
    if (a_is(k, O_STR)) py_str_repr(&b, STR(k)); else repr_into(&b, k, 1);
    AV m = sb_done(&b);
    AV e = make_exc(a_exc_classes[exc_index("KeyError")], m);    /* str(e) is the key's repr, e.args the key (Python) */
    a_dict_set(((AInst *)e.o)->attrs, a_str("args"), a_tuple(1, &k));
    a_dict_set(((AInst *)e.o)->attrs, a_str("__apsi_rt__"), a_bool(1));
    a_raise(e);
}
int64_t a_len(AV o) {
    if (a_is_tn(o)) return a_tensor_len(o);
    if (a_is(o, O_CTENSOR)) return a_cplx_len(o);
    if (qt(o)) return a_tensor_len(QTY(o)->tv);
    if (o.t == T_OBJ) switch (o.o->kind) {
    case O_STR: return STR(o)->nchars;
    case O_BYTES: return STR(o)->len;
    case O_BYTEARRAY: return STR(BA(o)->data)->len;
    case O_LIST: case O_TUPLE: return LIST(o)->len;
    case O_DICT: case O_SET: return DICT(o)->len;
    case O_RANGE: {
        ARange *r = (ARange *)o.o;
        if (r->step > 0) return r->stop > r->start ? (r->stop - r->start + r->step - 1) / r->step : 0;
        return r->start > r->stop ? (r->start - r->stop - r->step - 1) / (-r->step) : 0;
    }
    case O_INST: { AV f = a_getattr(o, "__len__"); if (f.t != 255) return a_call(f, 0, NULL, NULL).i; break; }
    default: break;
    }
    a_error("TypeError", "object of type '%s' has no len()", tname(o));
}
static int64_t norm_index_of(AV i, int64_t n, const char *what) {   /* the same words as the Python host */
    if (!(i.t == T_INT || i.t == T_BOOL)) {
        char w[32] = "sequence"; if (what) { size_t k = strcspn(what, " "); if (k > 31) k = 31; memcpy(w, what, k); w[k] = 0; }
        a_error("TypeError", "%s indices must be integers or slices, not %s", w, tname(i));
    }
    int64_t k = i.i < 0 ? i.i + n : i.i;
    if (k < 0 || k >= n) {
        if (what) a_error("IndexError", "%s out of range", what);
        a_error("IndexError", "index out of range");
    }
    return k;
}
#define norm_index(i, n) norm_index_of(i, n, NULL)
static void slice_bounds(ASlice *s, int64_t n, int64_t *lo, int64_t *hi, int64_t *st) {
    int64_t step = s->step.t == T_NONE ? 1 : s->step.i;
    if (step == 0) a_error("ValueError", "slice step cannot be zero");
    int64_t a, b;
    if (step > 0) {
        a = s->lo.t == T_NONE ? 0 : s->lo.i; b = s->hi.t == T_NONE ? n : s->hi.i;
        if (a < 0) a += n; if (a < 0) a = 0; if (a > n) a = n;
        if (b < 0) b += n; if (b < 0) b = 0; if (b > n) b = n;
    } else {
        a = s->lo.t == T_NONE ? n - 1 : s->lo.i; b = s->hi.t == T_NONE ? -1 - n : s->hi.i;
        if (a < 0) a += n; if (a < -1) a = -1; if (a >= n) a = n - 1;
        if (b < 0) b += n; if (b < -1) b = -1; if (b >= n) b = n - 1;
    }
    *lo = a; *hi = b; *st = step;
}
AV a_getitem_x(AV o, AV i) {
    if (a_is_tn(o)) return a_tensor_getitem(o, i);
    if (a_is(o, O_CTENSOR)) return a_cplx_getitem(o, i);
    if (qt(o)) return a_qty_make(a_tensor_getitem(QTY(o)->tv, i), QTY(o)->dim);
    if (o.t != T_OBJ) a_error("TypeError", "'%s' object is not subscriptable", tname(o));
    if (o.o->kind == O_BYTEARRAY) { AV r = a_getitem(BA(o)->data, i); if (a_is(r, O_BYTES)) { int sp = a_ntmp; A_PUSH(r); r = ba_from(r); a_ntmp = sp; } return r; }
    if (o.o->kind == O_CLASS) {                       /* C[x]: C.__class_getitem__(x) (a class method, as Python) */
        AV f = class_lookup((AClass *)o.o, "__class_getitem__");
        if (f.t != 255) { AV args[2] = {o, i}; return a_call(f, 2, args, NULL); }
    }
    switch (o.o->kind) {
    case O_LIST: case O_TUPLE: {
        AList *l = LIST(o);
        if (a_is(i, O_SLICE)) {
            int64_t a, b, st; slice_bounds((ASlice *)i.o, l->len, &a, &b, &st);
            AList *r = new_list(0, (AKind)o.o->kind);
            for (int64_t k = a; st > 0 ? k < b : k > b; k += st) a_list_append(r, l->v[k]);
            return a_obj(r);
        }
        return l->v[norm_index_of(i, l->len, a_is(o, O_TUPLE) ? "tuple index" : "list index")];
    }
    case O_BYTES: {
        AStr *s = STR(o);
        if (a_is(i, O_SLICE)) {
            int64_t a, b, st; slice_bounds((ASlice *)i.o, s->len, &a, &b, &st);
            if (st == 1) return a_bytes(s->s + a, b > a ? b - a : 0);     /* (a run of bytes: one copy) */
            SB sb = {0};
            for (int64_t k = a; st > 0 ? k < b : k > b; k += st) sb_put(&sb, s->s + k, 1);
            AV r = a_bytes(sb.p ? sb.p : "", sb.n); free(sb.p); return r;
        }
        if (i.t != T_INT && i.t != T_BOOL) a_error("TypeError", "byte indices must be integers");
        return a_int((unsigned char)s->s[norm_index(i, s->len)]);
    }
    case O_STR: {
        AStr *s = STR(o);
        if (a_is(i, O_SLICE)) {
            int64_t a, b, st; slice_bounds((ASlice *)i.o, s->nchars, &a, &b, &st);
            if (st == 1) { int64_t x = str_off(s, a), y = b > a ? str_off(s, b) : x; return a_strn(s->s + x, y - x); }
            SB sb = {0};
            for (int64_t k = a; st > 0 ? k < b : k > b; k += st) { int64_t x = str_off(s, k), y = str_off(s, k + 1); sb_put(&sb, s->s + x, y - x); }
            return sb_done(&sb);
        }
        int64_t k = norm_index_of(i, s->nchars, "string index"), x = str_off(s, k), y = str_off(s, k + 1);
        return a_strn(s->s + x, y - x);
    }
    case O_DICT: {
        AV v;
        if (!a_dict_get(DICT(o), i, &v)) a_key_error(i);
        return v;
    }
    case O_RANGE: {
        ARange *r = (ARange *)o.o;
        int64_t k = norm_index(i, a_len(o));
        return a_int(r->start + k * r->step);
    }
    case O_INST: {
        AV f = a_getattr(o, "__getitem__"); if (f.t != 255) return a_call(f, 1, &i, NULL);
        if (a_is(i, O_STR) && !strcmp(((AInst *)o.o)->cls->name->s, "record")) {    /* rec["field"], as apsi run */
            AV v; if (a_dict_get(((AInst *)o.o)->attrs, i, &v)) return v;
            a_error("KeyError", "%s", STR(i)->s);
        }
        break;
    }
    case O_BUILTIN: {                    /* list[int], set[str], dict[str, int]: a type hint, the type itself */
        static const char *gen[] = {"list", "dict", "set", "frozenset", "tuple", "type", "str", "int", "float", "bool", "bytes", NULL};
        const char *nm = ((ABuiltin *)o.o)->name;
        for (int k = 0; nm && gen[k]; k++) if (!strcmp(nm, gen[k])) return o;
        break;
    }
    case O_CLASS: {                      /* C[int]: __class_getitem__, or the class itself (a generic's hint) */
        AV f = class_lookup((AClass *)o.o, "__class_getitem__");
        if (f.t != 255) { AV ca[2] = {o, i}; return a_call(f, 2, ca, NULL); }
        return o;
    }
    default: break;
    }
    a_error("TypeError", "'%s' object is not subscriptable", tname(o));
}
void a_setitem_x(AV o, AV i, AV v) {
    if (a_is_tn(o)) { a_tensor_setitem(o, i, v); return; }
    if (a_is(o, O_CTENSOR)) { a_cplx_setitem(o, i, v); return; }
    if (qt(o)) { same_or_fail(o, v, "assign"); a_tensor_setitem(QTY(o)->tv, i, qval(v)); return; }
    if (a_is(o, O_BYTEARRAY)) {
        AStr *t = STR(BA(o)->data);
        if (a_is(i, O_SLICE)) {
            int64_t lo, hi, st; slice_bounds((ASlice *)i.o, t->len, &lo, &hi, &st);
            if (st != 1) a_error("ValueError", "extended slice assignment is not supported");
            if (hi < lo) hi = lo;
            int sp = a_ntmp; AV src = a_is(v, O_BYTES) || a_is(v, O_BYTEARRAY) ? ba_bytes(v) : b_bytes_of(v); A_PUSH(src);
            int64_t m = STR(src)->len, n = t->len - (hi - lo) + m, tail = t->len - hi;
            /* in place: only the tail moves (b[i:j] = same length moves nothing); the source is copied first
               when it is this buffer */
            char *from = STR(src)->s, *own = NULL;
            if (STR(src) == t) { own = (char *)malloc((size_t)m + 1); memcpy(own, from, (size_t)m); from = own; }
            ba_reserve(o, n); t = STR(BA(o)->data);
            if (m != hi - lo) memmove(t->s + lo + m, t->s + hi, (size_t)tail);
            memcpy(t->s + lo, from, (size_t)m); t->len = t->nchars = n; t->s[n] = 0; free(own);
            a_ntmp = sp; return;
        }
        if (v.t != T_INT && v.t != T_BOOL) a_error("TypeError", "'%s' object cannot be interpreted as an integer", tname(v));
        if (v.i < 0 || v.i > 255) a_error("ValueError", "byte must be in range(0, 256)");
        t->s[norm_index(i, t->len)] = (char)v.i; return;
    }
    if (a_is(o, O_LIST)) {
        AList *l = LIST(o);
        if (a_is(i, O_SLICE)) {
            int64_t a, b, st; slice_bounds((ASlice *)i.o, l->len, &a, &b, &st);
            if (st != 1) a_error("ValueError", "extended slice assignment is not supported");
            if (b < a) b = a;
            int sp = a_ntmp; AV src = a_iter(v), x; A_PUSH(src); AList *nl = new_list(0, O_LIST); A_PUSH(a_obj(nl));
            for (int64_t k = 0; k < a; k++) a_list_append(nl, l->v[k]);
            while (a_next(src, &x)) a_list_append(nl, x);
            for (int64_t k = b; k < l->len; k++) a_list_append(nl, l->v[k]);
            AV *tmp = l->v; int64_t olen = l->len; l->v = nl->v; l->len = nl->len; l->cap = nl->cap; nl->v = tmp; nl->len = 0;
            a_drop_n(tmp, olen);                                            /* (the old items leave l) */
            a_ntmp = sp; return;
        }
        a_put(&l->v[norm_index_of(i, l->len, "list assignment index")], v); return;
    }
    if (a_is(o, O_DICT)) { a_dict_set(DICT(o), i, v); return; }
    if (a_is(o, O_INST)) { AV f = a_getattr(o, "__setitem__"); if (f.t != 255) { AV a2[2] = {i, v}; a_call(f, 2, a2, NULL); return; } }
    a_error("TypeError", "'%s' object does not support item assignment", tname(o));
}
void a_delitem(AV o, AV i) {
    if (a_is(o, O_LIST) && a_is(i, O_SLICE)) {          /* del xs[a:b:c] */
        AList *l = LIST(o); int64_t lo, hi, st; slice_bounds((ASlice *)i.o, l->len, &lo, &hi, &st);
        if (st == 1) { if (hi < lo) hi = lo; a_drop_n(l->v + lo, hi - lo); memmove(l->v + lo, l->v + hi, sizeof(AV) * (size_t)(l->len - hi)); l->len -= hi - lo; return; }
        int64_t cnt = 0;                                /* a step: mark the indices, then close up */
        char *gone = (char *)calloc((size_t)l->len + 1, 1);
        if (st > 0) for (int64_t k = lo; k < hi; k += st) gone[k] = 1;
        else for (int64_t k = lo; k > hi; k += st) gone[k] = 1;
        for (int64_t k = 0; k < l->len; k++) { if (!gone[k]) l->v[cnt++] = l->v[k]; else a_drop(l->v[k]); }
        l->len = cnt; free(gone); return;
    }
    if (a_is(o, O_LIST)) {
        AList *l = LIST(o); int64_t k = norm_index(i, l->len);
        AV gone_ = l->v[k]; memmove(l->v + k, l->v + k + 1, sizeof(AV) * (size_t)(l->len - k - 1)); l->len--; a_drop(gone_); return;
    }
    if (a_is(o, O_DICT)) { if (!a_dict_del(DICT(o), i)) a_key_error(i); return; }
    if (a_is(o, O_BYTEARRAY)) {
        if (a_is(i, O_SLICE)) { a_setitem(o, i, a_bytes("", 0)); return; }
        AStr *t = STR(BA(o)->data); int64_t k = norm_index(i, t->len);
        memmove(t->s + k, t->s + k + 1, (size_t)(t->len - k)); t->len--; t->nchars = t->len; return;
    }
    a_error("TypeError", "'%s' object does not support item deletion", tname(o));
}


/* =================================================================== generators: each runs on a stack of its own */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <ucontext.h>
#endif
typedef struct AGen {
    AObj h;
    AFunc *fn; AFnCode body; AV args, kw;     /* what to run */
    AV value;                                 /* the value yielded (or sent in) */
    int state;                                /* 0 new, 1 suspended, 2 running, 3 finished */
    int failed; AV exc;                       /* the body raised: re-raised in the caller */
    AFrame *top, *base;                       /* the generator's frames while it is suspended */
    AFrame *caller_frame; AHandler *caller_handler, *handler; int caller_ntmp;
    struct AGen *outer;
    AV ret; int coro;                         /* the body's return value; an async fn's coroutine */
    int throwing; AV thrown;                  /* close() / throw(): raised where the generator waits */
#ifdef _WIN32
    void *fiber, *caller_fiber;
#else
    ucontext_t ctx, caller; char *stack;
#endif
    char *stack_lo, *caller_lo;
    uintptr_t floor, caller_floor;            /* machine code's recursion limit on its stack (apsi_native_stack_floor) */
    AV *tmp, *caller_tmp; int ntmp, tmpcap, caller_tmpcap;   /* each generator has its own temporary roots */
    struct AGen *live_prev, *live_next;       /* the generators not freed yet: what they hold is held */
} AGen;
static AGen *a_cur_gen = NULL;
extern uintptr_t apsi_native_stack_floor;
static const char *gen_name(AObj *o) { return ((AGen *)o)->fn ? ((AGen *)o)->fn->name : "task"; }
#define GEN_STACK (512 * 1024)

static void gen_each(AGen *g, AVisit f) {    /* (gen_mark with a visitor: the incremental marking) */
    if (g->fn) f(a_obj(g->fn));
    f(g->args); f(g->kw); f(g->value); f(g->exc); f(g->ret); f(g->thrown);
    if (g->state == 1) {
        for (AFrame *fr = g->top; fr; fr = fr->prev) { for (int i = 0; i < fr->n; i++) f(fr->slots[i]); if (fr == g->base) break; }
        for (int i = 0; i < g->ntmp; i++) f(g->tmp[i]);
    }
}
static void gen_callers_each(AVisit f) {
    for (AGen *g = a_cur_gen; g; g = g->outer) for (int i = 0; i < g->caller_ntmp; i++) f(g->caller_tmp[i]);
}
static AGen *gens_live = NULL;
static void gens_each(AVisit f) {             /* what every live generator holds: its fields, its frames, its temporaries */
    for (AGen *g = gens_live; g; g = g->live_next) gen_each(g, f);
}
static void gen_free(AGen *g) {
    if (g->live_prev) g->live_prev->live_next = g->live_next; else if (gens_live == g) gens_live = g->live_next;
    if (g->live_next) g->live_next->live_prev = g->live_prev;
    g->live_prev = g->live_next = NULL;
    free(g->tmp); g->tmp = NULL; g->ntmp = g->tmpcap = 0;
#ifdef _WIN32
    if (g->fiber) DeleteFiber(g->fiber);
#else
    free(g->stack);
#endif
}
static void gen_switch_out(AGen *g) {         /* from the generator back to its caller */
#ifdef _WIN32
    SwitchToFiber(g->caller_fiber);
#else
    swapcontext(&g->ctx, &g->caller);
#endif
}
static void gen_run(AGen *g) {
    AHandler h;
    g->base = NULL;
    g->stack_lo = (char *)&h - (GEN_STACK - 96 * 1024);       /* this generator's own stack */
    a_stack_lo = g->stack_lo;
    /* machine code's recursion gives the call to the ordinary code 64 KB above where that one stops (the main
       thread's limit said nothing of this stack: machine code ran past the generator's stack on Windows) */
    g->floor = (uintptr_t)g->stack_lo + ((uintptr_t)64 << 10);
    apsi_native_stack_floor = g->floor;
    if (!A_TRY(h)) {
        AV r = g->body(g->fn, (int)LIST(g->args)->len, LIST(g->args)->v, g->kw.t == T_NONE ? NULL : DICT(g->kw));
        g->ret = r;
        a_handler = h.prev;
    } else { g->failed = 1; g->exc = a_exc; }
    g->state = 3;
    gen_switch_out(g);
}
#ifdef _WIN32
static void __stdcall gen_entry(void *p) { gen_run((AGen *)p); }
#else
static AGen *gen_starting;
static void gen_entry(void) { gen_run(gen_starting); }
#endif
AV a_gen_new(AFunc *fn, AFnCode body, int n, AV *args, ADict *kw) {
    AGen *g = (AGen *)a_alloc(sizeof(AGen), O_GEN);
    g->live_prev = NULL; g->live_next = gens_live; if (gens_live) gens_live->live_prev = g; gens_live = g;
    g->fn = fn; g->body = body; g->args = A_NONE; g->kw = A_NONE; g->value = A_NONE; g->exc = A_NONE; g->ret = A_NONE; g->coro = 0;
    int sp = a_ntmp; A_PUSH(a_obj(g));
    g->args = a_tuple(n, args);
    if (kw) g->kw = a_obj(kw);
    a_ntmp = sp;
    return a_obj(g);
}
static int gen_resume(AGen *g, AV send, AV *out) {
    if (g->state == 3) return 0;
    if (g->state == 2) a_error("RuntimeError", "generator already running");
    g->caller_frame = a_frame; g->caller_handler = a_handler;
    g->caller_tmp = a_tmp; g->caller_tmpcap = a_tmpcap; g->caller_ntmp = a_ntmp;
    a_tmp = g->tmp; a_tmpcap = g->tmpcap; a_ntmp = g->ntmp;
    g->caller_lo = a_stack_lo; if (g->state != 0) a_stack_lo = g->stack_lo;
    g->caller_floor = apsi_native_stack_floor; if (g->state != 0) apsi_native_stack_floor = g->floor;
    g->outer = a_cur_gen; a_cur_gen = g;
    g->value = send;
    if (g->state == 0) {
        g->state = 2;
        a_handler = NULL;
#ifdef _WIN32
        g->caller_fiber = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiber(NULL);
        /* 512 KB reserved, 16 KB committed: the stack grows as it is used, so 10,000 waiting tasks do not
           commit 5 GB at once (CreateFiber commits its whole size) */
        g->fiber = CreateFiberEx(16 * 1024, GEN_STACK, 0, gen_entry, g);
        if (!g->fiber) a_error("MemoryError", "out of memory (a task's stack)");
        SwitchToFiber(g->fiber);
#else
        g->stack = (char *)xmalloc(GEN_STACK);
        getcontext(&g->ctx);
        g->ctx.uc_stack.ss_sp = g->stack; g->ctx.uc_stack.ss_size = GEN_STACK; g->ctx.uc_link = NULL;
        gen_starting = g;
        makecontext(&g->ctx, gen_entry, 0);
        swapcontext(&g->caller, &g->ctx);
#endif
    } else {
        g->state = 2;
        g->base->prev = g->caller_frame;          /* the generator's frames sit on its caller's while it runs */
        a_frame = g->top; a_handler = g->handler;
#ifdef _WIN32
        g->caller_fiber = GetCurrentFiber();
        SwitchToFiber(g->fiber);
#else
        swapcontext(&g->caller, &g->ctx);
#endif
    }
    a_cur_gen = g->outer;
    a_stack_lo = g->caller_lo;
    apsi_native_stack_floor = g->caller_floor;
    g->tmp = a_tmp; g->tmpcap = a_tmpcap; g->ntmp = a_ntmp;
    a_tmp = g->caller_tmp; a_tmpcap = g->caller_tmpcap;
    a_frame = g->caller_frame; a_handler = g->caller_handler; a_ntmp = g->caller_ntmp;
    if (g->state == 3) {
        gen_free(g);
#ifdef _WIN32
        g->fiber = NULL;
#else
        g->stack = NULL;
#endif
        if (g->failed) { g->failed = 0; AV e = g->exc; g->exc = A_NONE; a_raise(e); }
        return 0;
    }
    *out = g->value;
    return 1;
}
AV a_yield_from(AV src) {                       /* r = yield from g: g's values out, then its return value */
    int sp = a_ntmp; AV it = a_iter(src); A_PUSH(it); AV cur;
    while (a_next(it, &cur)) a_yield(cur);
    AV r = a_is(it, O_GEN) ? ((AGen *)it.o)->ret : A_NONE;
    a_ntmp = sp; return r;
}
AV a_yield(AV v) {
    AGen *g = a_cur_gen;
    if (!g) a_error("RuntimeError", "yield outside a generator");
    /* the generator's outermost frame is the one right above its caller's */
    AFrame *f = a_frame;
    while (f && f->prev != g->caller_frame) f = f->prev;
    g->base = f; g->top = a_frame; g->handler = a_handler;
    g->value = v; g->state = 1;
    gen_switch_out(g);
    if (g->throwing) {                            /* close() or throw(): the exception comes out of this yield */
        g->throwing = 0; AV e = g->thrown; g->thrown = A_NONE;
        if (e.t == T_NONE) a_error("GeneratorExit", "");
        a_raise(e);
    }
    return g->value;                              /* what the caller sent (none for next()) */
}
/* a task of `use parallel`: any callable run on a stack of its own, switched to and from cooperatively */
static A_CC AV task_body(AFunc *fn, int n, AV *a, ADict *kw) { (void)fn; return a_call(a[0], n - 1, a + 1, kw); }
AV a_task_new(int n, AV *args, ADict *kw) { AV g = a_gen_new(NULL, task_body, n, args, kw); ((AGen *)g.o)->coro = 2; return g; }
int a_in_task(void) { return a_cur_gen && a_cur_gen->coro == 2; }
AV a_coro_new(AFunc *fn, AFnCode body, int n, AV *args, ADict *kw) { AV g = a_gen_new(fn, body, n, args, kw); ((AGen *)g.o)->coro = 1; return g; }
/* await x: drive the coroutine x; whatever it yields (a request for the event loop) goes up to ours */
AV a_await(AV x) {
    if (a_is(x, O_GEN)) {
        AGen *g = (AGen *)x.o; AV send = A_NONE, out; int sp = a_ntmp; A_PUSH(x);
        if (g->state == 3) { a_ntmp = sp; return g->ret; }
        while (gen_resume(g, send, &out)) send = a_yield(out);
        a_ntmp = sp; return g->ret;
    }
    if (a_is(x, O_INST)) { AV f = a_getattr(x, "__await__"); if (f.t != 255) return a_await(a_call(f, 0, NULL, NULL)); }
    a_error("TypeError", "object %s can't be used in 'await' (await a coroutine: the call of an async fn, or a task)", tname(x));
}
/* __gen_step(g, send) -> (true, the value it yielded) | (false, its return value) */
AV a_gen_step(AV gv, AV send) {
    if (!a_is(gv, O_GEN)) a_error("TypeError", "not a coroutine");
    AGen *g = (AGen *)gv.o; AV out, p[2];
    if (gen_resume(g, send, &out)) { p[0] = a_bool(1); p[1] = out; } else { p[0] = a_bool(0); p[1] = g->ret; }
    return a_tuple(2, p);
}
int a_is_coro(AV v) { return a_is(v, O_GEN) && ((AGen *)v.o)->coro; }
static const char *exc_class_name(AV e) { return a_is(e, O_INST) ? ((AInst *)e.o)->cls->name->s : ""; }
/* g.close(): GeneratorExit where it waits, so its finally blocks run; a generator not started just ends */
static A_CC AV m_gen_close(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)a; (void)kw; AGen *g = (AGen *)s.o;
    if (g->state == 0) { g->state = 3; return A_NONE; }
    if (g->state != 1) return A_NONE;
    g->throwing = 1; g->thrown = A_NONE;
    AHandler h; AV v;
    if (!A_TRY(h)) {
        int more = gen_resume(g, A_NONE, &v);
        a_handler = h.prev;
        if (more) a_error("RuntimeError", "generator ignored GeneratorExit");
    } else {
        a_handler = h.prev; a_frame = h.frame; a_ntmp = h.ntmp;
        const char *k = exc_class_name(a_exc);
        if (strcmp(k, "GeneratorExit") && strcmp(k, "StopIteration")) a_raise(a_exc);
    }
    return A_NONE;
}
/* g.throw(e): e raised where the generator waits; returns what it yields next */
static A_CC AV m_gen_throw(int n, AV *a, ADict *kw, AV s) {
    (void)kw; AGen *g = (AGen *)s.o; AV e = n ? a[0] : A_NONE;
    if (a_is(e, O_CLASS)) e = a_call(e, 0, NULL, NULL);
    if (g->state != 1) a_raise(e);
    g->throwing = 1; g->thrown = e;
    AV v; if (!gen_resume(g, A_NONE, &v)) a_error("StopIteration", ""); return v;
}
static A_CC AV m_gen_send(int n, AV *a, ADict *kw, AV s) { (void)kw; AV v; if (!gen_resume((AGen *)s.o, n ? a[0] : A_NONE, &v)) a_error("StopIteration", ""); return v; }

/* =================================================================== iteration */
enum { IT_SEQ = 1, IT_STR, IT_DICT, IT_RANGE, IT_INST, IT_ENUM, IT_ZIP, IT_MAP, IT_FILTER, IT_REV, IT_BYTES, IT_SMAP };
static AV new_iter(int kind, AV src) {
    AIter *it = (AIter *)a_alloc(sizeof(AIter), O_ITER);
    it->kind = kind; it->src = src; it->aux = A_NONE; a_own(src);
    return a_obj(it);
}
AV a_iter(AV o) {
    if (qt(o)) {
        int64_t n = a_tensor_len(QTY(o)->tv); int sp = a_ntmp; A_PUSH(o);
        AList *l = new_list(0, O_LIST); A_PUSH(a_obj(l));
        for (int64_t i = 0; i < n; i++) a_list_append(l, a_getitem(o, a_int(i)));
        a_ntmp = sp; return new_iter(IT_SEQ, a_obj(l));
    }
    if (a_is(o, O_CTENSOR)) return new_iter(IT_SEQ, a_cplx_iter_list(o));
    if (a_is_tn(o)) {                 /* a tensor iterates over its first axis */
        int64_t n = a_tensor_len(o); int sp = a_ntmp; A_PUSH(o);
        AList *l = new_list(0, O_LIST); A_PUSH(a_obj(l));
        for (int64_t i = 0; i < n; i++) a_list_append(l, a_tensor_getitem(o, a_int(i)));
        a_ntmp = sp; return new_iter(IT_SEQ, a_obj(l));
    }
    if (o.t != T_OBJ) a_error("TypeError", "'%s' object is not iterable", tname(o));
    switch (o.o->kind) {
    case O_LIST: case O_TUPLE: return new_iter(IT_SEQ, o);
    case O_STR: return new_iter(IT_STR, o);
    case O_BYTES: case O_BYTEARRAY: return new_iter(IT_BYTES, o);
    case O_DICT: case O_SET:
        if (a_pymode && o.o->kind == O_SET) {
            int64_t cnt; AV *ord = py_set_order(DICT(o), &cnt);
            if (ord) { AV l = a_list(cnt, ord); free(ord); return new_iter(IT_SEQ, l); }
        }
        return new_iter(IT_DICT, o);
    case O_RANGE: {
        ARange *r = (ARange *)o.o; AV it = new_iter(IT_RANGE, o);
        ((AIter *)it.o)->pos = r->start; ((AIter *)it.o)->end = r->stop; ((AIter *)it.o)->step = r->step;
        return it;
    }
    case O_ITER: case O_GEN: return o;
    case O_INST: {
        AV f = a_getattr(o, "__iter__");
        if (f.t != 255) {
            AV r = a_call(f, 0, NULL, NULL);
            if (a_is(r, O_ITER) || a_is(r, O_GEN)) return r;
            if (r.t == T_OBJ && r.o->kind != O_INST) return a_iter(r);       /* __iter__ gave a list, a range, ... */
            AV it = new_iter(IT_INST, r); return it;
        }
        break;
    }
    default: break;
    }
    a_error("TypeError", "'%s' object is not iterable", tname(o));
}
int a_next(AV itv, AV *out) {
    if (itv.o->kind == O_GEN) return gen_resume((AGen *)itv.o, A_NONE, out);
    AIter *it = (AIter *)itv.o;
    switch (it->kind) {
    case IT_SEQ: { AList *l = LIST(it->src); if (it->pos >= l->len) return 0; *out = l->v[it->pos++]; return 1; }
    case IT_REV: { AList *l = LIST(it->src); if (it->pos < 0 || it->pos >= l->len) return 0; *out = l->v[it->pos--]; return 1; }
    case IT_BYTES: { AStr *s = STR(ba_bytes(it->src)); if (it->pos >= s->len) return 0; *out = a_int((unsigned char)s->s[it->pos++]); return 1; }
    case IT_STR: {
        AStr *s = STR(it->src); if (it->pos >= s->len) return 0;
        int64_t b = it->pos + 1; while (b < s->len && (((unsigned char)s->s[b]) & 0xC0) == 0x80) b++;
        *out = a_strn(s->s + it->pos, b - it->pos); it->pos = b; return 1;
    }
    case IT_DICT: {
        ADict *d = DICT(it->src);
        while (it->pos < d->nent && !d->e[it->pos].used) it->pos++;
        if (it->pos >= d->nent) return 0;
        *out = d->e[it->pos++].k; return 1;
    }
    case IT_RANGE:
        if (it->step > 0 ? it->pos >= it->end : it->pos <= it->end) return 0;
        *out = a_int(it->pos); it->pos += it->step; return 1;
    case IT_INST: { AV f = a_getattr(it->src, "__next__"); AHandler h;
        if (!A_TRY(h)) { *out = a_call(f, 0, NULL, NULL); a_handler = h.prev; return 1; }
        if (a_exc_matches(a_exc, a_exc_classes[14])) return 0;
        a_raise(a_exc); }
    case IT_ENUM: {
        AV v; if (!a_next(it->aux, &v)) return 0;
        AV p[2] = {a_int(it->pos++), v}; *out = a_tuple(2, p); return 1;
    }
    case IT_ZIP: {
        AList *its = LIST(it->aux); AList *t = new_list(its->len, O_TUPLE); int sp = a_ntmp; A_PUSH(a_obj(t));
        for (int64_t i = 0; i < its->len; i++) t->v[i] = A_NONE;
        for (int64_t i = 0; i < its->len; i++) { AV x_; if (!a_next(its->v[i], &x_)) { a_ntmp = sp; return 0; } a_put(&t->v[i], x_); }
        a_ntmp = sp; *out = a_obj(t); return 1;
    }
    case IT_MAP: { AV v; if (!a_next(it->aux, &v)) return 0; *out = a_call(it->src, 1, &v, NULL); return 1; }
    case IT_SMAP: { AV v; if (!a_next(it->aux, &v)) return 0; int sp = a_ntmp; A_PUSH(v); *out = a_call(it->src, (int)LIST(v)->len, LIST(v)->v, NULL); a_ntmp = sp; return 1; }
    case IT_FILTER: {
        AV v;
        while (a_next(it->aux, &v)) if (it->src.t == T_NONE ? a_truthy(v) : a_truthy(a_call(it->src, 1, &v, NULL))) { *out = v; return 1; }
        return 0;
    }
    default: return 0;
    }
}
int a_unpack_from_dict = 0;          /* set by a for loop over a dict: the error tells how to get keys and values */
#define UNPACK_HINT (a_unpack_from_dict ? " (a dict gives its keys; for its keys and values write: for k, v in d.items())" : "")
void a_unpack(AV v, int n, AV *out) {
    if (a_is(v, O_LIST) || a_is(v, O_TUPLE)) {
        if (LIST(v)->len != n) a_error("ValueError", "expected %d values to unpack, got %lld%s", n, (long long)LIST(v)->len, UNPACK_HINT);
        memcpy(out, LIST(v)->v, sizeof(AV) * (size_t)n); return;
    }
    if (a_is(v, O_STR) || a_is(v, O_DICT) || a_is(v, O_SET) || a_is(v, O_BYTES) || a_is(v, O_TENSOR)) {
        int64_t len = a_len(v);                          /* a sized value: both counts in the error */
        if (len != n) a_error("ValueError", "expected %d values to unpack, got %lld%s", n, (long long)len, UNPACK_HINT);
    }
    int sp = a_ntmp; AV it = a_iter(v); A_PUSH(it); int k = 0; AV x;
    while (a_next(it, &x)) { if (k >= n) a_error("ValueError", "expected %d values to unpack, got more than %d%s", n, n, UNPACK_HINT); out[k++] = x; }
    a_ntmp = sp;
    if (k != n) a_error("ValueError", "expected %d values to unpack, got %d%s", n, k, UNPACK_HINT);
}

/* =================================================================== attributes and calls */
/* names looked up by C code (class_lookup, descriptors): one string object each, made once and kept (owned: a
   count that never drops), in a table that grows; a literal's address remembers its string */
static AObj **intern_tab = NULL; static size_t intern_cap = 0, intern_n = 0;
static AV a_intern_slow(const char *name);
static AV a_intern(const char *name) {         /* the same literal again: found by its address (then checked) */
    static struct { const char *p; AObj *v; } memo[1024];
    unsigned k = (unsigned)(((uintptr_t)name >> 3) * 0x9e3779b97f4a7c15ull >> 54);
    if (memo[k].p == name && !strcmp(((AStr *)memo[k].v)->s, name)) return a_obj(memo[k].v);
    AV v = a_intern_slow(name);
    memo[k].p = name; memo[k].v = v.o;
    return v;
}
static AV a_intern_slow(const char *name) {
    size_t len = strlen(name); uint64_t h = 1469598103934665603ULL; for (size_t i = 0; i < len; i++) h = (h ^ (unsigned char)name[i]) * 1099511628211ULL;
    if ((intern_n + 1) * 2 > intern_cap) {
        size_t oc = intern_cap; AObj **old = intern_tab;
        intern_cap = oc ? oc * 2 : 4096; intern_tab = (AObj **)calloc(intern_cap, sizeof(AObj *));
        for (size_t i = 0; i < oc; i++) if (old[i]) {
            AStr *t = (AStr *)old[i]; uint64_t g = 1469598103934665603ULL;
            for (int64_t j = 0; j < t->len; j++) g = (g ^ (unsigned char)t->s[j]) * 1099511628211ULL;
            size_t q = g & (intern_cap - 1); while (intern_tab[q]) q = (q + 1) & (intern_cap - 1);
            intern_tab[q] = old[i];
        }
        free(old);
    }
    size_t p = h & (intern_cap - 1);
    for (;; p = (p + 1) & (intern_cap - 1)) {
        AStr *t = (AStr *)intern_tab[p];
        if (!t) { AV s = a_strn(name, (int64_t)len); a_own(s); intern_tab[p] = s.o; intern_n++; return s; }
        if ((size_t)t->len == len && !memcmp(t->s, name, len)) return a_obj(&t->h);
    }
}
static AV class_lookup(AClass *c, const char *name) {
    AV k = a_intern(name), v;
    A_EACH_CLASS(x, c) if (a_dict_get(x->attrs, k, &v)) return v;
    v.tw = 255; v.i = 0; return v;
}
static AV method_of(AV self, const char *name);
static A_CC AV b_bytes_fromhex(int n, AV *a, ADict *kw, AV self);
/* property / classmethod / staticmethod objects (made by pycompat): instances of classes with these names */
static A_CC AV b_unbound(int n, AV *a, ADict *kw, AV self) {       /* str.lower, list.append …: the method of the first argument */
    if (n < 1) a_error("TypeError", "unbound method %s needs an argument", STR(self)->s);
    AV bv = a_inst_base(a[0]);                  /* dict.get(self, k) with self of class C(dict): the dict's own */
    AV m = bv.t != 255 ? a_attr(bv, STR(self)->s) : a_attr(a[0], STR(self)->s); return a_call(m, n - 1, a + 1, kw);
}
static int descr_kind(AV v) {
    if (!a_is(v, O_INST)) return 0;
    AClass *c = ((AInst *)v.o)->cls;
    if (!c->dkind) {                     /* (once per class: this runs on every read of an attribute holding an object) */
        const char *n = c->name->s;
        c->dkind = 1 + (!strcmp(n, "property") ? 1 : !strcmp(n, "classmethod") ? 2 : !strcmp(n, "staticmethod") ? 3 : 0);
    }
    return c->dkind - 1;
}
static AV descr_field(AV d, const char *f) { AV v; if (a_dict_get(((AInst *)d.o)->attrs, a_intern(f), &v)) return v; return A_NONE; }
static int class_has_descr(AClass *c) {                        /* any property / classmethod / staticmethod (cached) */
    if (c->has_descr) return c->has_descr > 0;
    int any = 0;
    A_EACH_CLASS(x, c) if (!any) for (int64_t i = 0; i < x->attrs->nent; i++) if (x->attrs->e[i].used && descr_kind(x->attrs->e[i].v)) { any = 1; break; }
    c->has_descr = any ? 1 : -1; return any;
}
static A_CC AV b_str_maketrans(int n, AV *a, ADict *kw, AV self);
static A_CC AV b_dict_fromkeys(int n, AV *a, ADict *kw, AV self);
AV a_getattr(AV o, const char *name) {
    int dunder = name[0] == '_' && name[1] == '_';       /* (the special names below all start with __) */
    if (dunder && a_is(o, O_INST) && !strcmp(name, "__class__")) return a_obj(((AInst *)o.o)->cls);
    if (dunder && a_is(o, O_INST) && !strcmp(name, "__dict__") && class_lookup(((AInst *)o.o)->cls, "__dict__").t == 255)
        return a_obj(((AInst *)o.o)->attrs);          /* the object's own attributes, live (as Python's) */
    if (dunder && a_is(o, O_CLASS) && !strcmp(name, "__dict__")) return a_obj(((AClass *)o.o)->attrs);
    if (a_is(o, O_BUILTIN) && !strcmp(((ABuiltin *)o.o)->name, "bytes") && !strcmp(name, "fromhex")) return a_builtin("fromhex", b_bytes_fromhex, A_NONE);
    if (dunder && a_is(o, O_STR) && !strcmp(name, "__name__")) return o;          /* type(x).__name__: type() gives the name */
    if (a_is(o, O_BUILTIN) && strcmp(name, "__name__")) {
        const char *bn = ((ABuiltin *)o.o)->name;
        if (!strcmp(bn, "int") && !strcmp(name, "from_bytes")) return a_builtin("from_bytes", b_int_from_bytes, A_NONE);
        if (!strcmp(bn, "float") && !strcmp(name, "fromhex")) return a_builtin("fromhex", b_float_fromhex, A_NONE);
        if (!strcmp(bn, "str") && !strcmp(name, "maketrans")) return a_builtin("maketrans", b_str_maketrans, A_NONE);
        if (!strcmp(bn, "dict") && !strcmp(name, "fromkeys")) return a_builtin("fromkeys", b_dict_fromkeys, A_NONE);
        if (!strcmp(bn, "str") || !strcmp(bn, "list") || !strcmp(bn, "dict") || !strcmp(bn, "set") || !strcmp(bn, "bytes") || !strcmp(bn, "tuple") || !strcmp(bn, "int") || !strcmp(bn, "float"))
            return a_builtin(name, b_unbound, a_str(name));
    }
    if (dunder && !strcmp(name, "__name__") && (a_is(o, O_FUNC) || a_is(o, O_BUILTIN) || a_is(o, O_BOUND))) {
        AV f = a_is(o, O_BOUND) ? ((ABound *)o.o)->fn : o;
        if (a_is(f, O_FUNC)) return a_str(((AFunc *)f.o)->name);
        if (a_is(f, O_BUILTIN)) return a_str(((ABuiltin *)f.o)->name);
    }
    if (a_is(o, O_INST)) {
        AInst *s = (AInst *)o.o; AV v;
        if (a_dict_get(s->attrs, a_intern(name), &v)) {            /* (the name's string made once, not per read) */
            int k = descr_kind(v);                       /* a class's property / classmethod copied into the object */
            if (!k) return v;
            if (k == 1) { AV g = descr_field(v, "fget"); return a_call(g, 1, &o, NULL); }
            if (k == 2) return a_bound(a_obj(s->cls), descr_field(v, "f"));
            return descr_field(v, "f");
        }
        v = class_lookup(s->cls, name);
        if (v.t != 255) {
            if (a_is(v, O_FUNC)) return a_bound(o, v);
            switch (descr_kind(v)) {
            case 1: { AV g = descr_field(v, "fget"); if (g.t == T_NONE) a_error("AttributeError", "property '%s' has no getter", name); return a_call(g, 1, &o, NULL); }
            case 2: return a_bound(a_obj(s->cls), descr_field(v, "f"));
            case 3: return descr_field(v, "f");
            default: break;
            }
            return v;
        }
        if (s->cls->bkind && name[0] != '\001') {       /* class C(dict): the dict's own methods, d.get, d[k] ... */
            AV bv = a_inst_base(o);
            if (bv.t != 255) { v = builtin_dunder(bv, name); if (v.t != 255) return v; v = a_getattr(bv, name); if (v.t != 255) return v; }
        }
        v.tw = 255; return v;
    }
    if (a_is(o, O_CLASS)) {
        AV v = class_lookup((AClass *)o.o, name);
        if (v.t != 255) { int k = descr_kind(v); if (k == 2) return a_bound(o, descr_field(v, "f")); if (k == 3) return descr_field(v, "f"); return v; }
        if (!strcmp(name, "__name__")) return a_obj(((AClass *)o.o)->name);
        if (!strcmp(name, "__new__")) return a_builtin("__new__", b_object_new, A_NONE);   /* object.__new__ */
        if (!strcmp(name, "__mro__") || !strcmp(name, "__bases__")) {
            AClass *c = (AClass *)o.o; int m = !strcmp(name, "__mro__"); AClass **q = m ? c->mro : c->bases;
            int k = 0; while (q[k]) k++;
            AV tmp[k + 1]; for (int i = 0; i < k; i++) tmp[i] = a_obj(q[i]);
            if (m && (AObj *)c != a_object_cls.o) tmp[k++] = a_object_cls;          /* object last, as Python */
            else if (!m && k == 0 && (AObj *)c != a_object_cls.o) tmp[k++] = a_object_cls;
            return a_tuple(k, tmp);
        }
        return v;
    }
    if (a_is_tn(o)) return a_tensor_attr(o, name);
    if (a_is(o, O_DEC)) return a_dec_attr(o, name);
    if (a_is(o, O_COMPLEX) || a_is(o, O_CTENSOR)) return a_cplx_attr(o, name);
    if (qt(o)) { AV r = a_tensor_attr(QTY(o)->tv, name); if (a_is(r, O_TENSOR) && !strcmp(name, "T")) return a_qty_make(r, QTY(o)->dim); return r; }
    return method_of(o, name);
}
/* the closest of the names an object has, for "did you mean ...?" (edit distance up to a third of the name) */
static int edit_distance(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b); if (la > 63 || lb > 63) return 99;
    int d[64][64];
    for (size_t i = 0; i <= la; i++) d[i][0] = (int)i;
    for (size_t j = 0; j <= lb; j++) d[0][j] = (int)j;
    for (size_t i = 1; i <= la; i++) for (size_t j = 1; j <= lb; j++) {
        int c = d[i - 1][j - 1] + (a[i - 1] != b[j - 1]), x = d[i - 1][j] + 1, y = d[i][j - 1] + 1;
        d[i][j] = c < x ? (c < y ? c : y) : (x < y ? x : y);
        if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] && d[i - 2][j - 2] + 1 < d[i][j]) d[i][j] = d[i - 2][j - 2] + 1;
    }
    return d[la][lb];
}
static const char *str_methods[] = {"upper", "lower", "strip", "lstrip", "rstrip", "split", "rsplit", "join", "replace", "startswith",
    "endswith", "find", "rfind", "index", "rindex", "count", "isdigit", "isalpha", "isascii", "isspace", "isalnum", "isupper", "islower",
    "title", "capitalize", "swapcase", "ljust", "rjust", "center", "zfill", "partition", "rpartition", "splitlines",
    "removeprefix", "removesuffix", "casefold", "expandtabs", "translate", NULL};
static const char *list_methods[] = {"append", "extend", "pop", "insert", "index", "count", "remove", "reverse", "sort", "clear", "copy", NULL};
static const char *dict_methods[] = {"get", "keys", "values", "items", "pop", "popitem", "setdefault", "update", "clear", "copy", NULL};
static const char *set_methods[] = {"add", "discard", "remove", "clear", "copy", "union", "intersection", "difference",
    "symmetric_difference", "update", "issubset", "issuperset", "isdisjoint", "pop", NULL};
static int lcs_len(const char *a, const char *b) {             /* matching characters, as difflib's ratio counts them */
    size_t la = strlen(a), lb = strlen(b); if (la > 63 || lb > 63) return 0;
    int d[64][64] = {{0}};
    for (size_t i = 1; i <= la; i++) for (size_t j = 1; j <= lb; j++)
        d[i][j] = a[i - 1] == b[j - 1] ? d[i - 1][j - 1] + 1 : (d[i - 1][j] > d[i][j - 1] ? d[i - 1][j] : d[i][j - 1]);
    return d[la][lb];
}
static void consider(const char *want, const char *have, const char **best, int *bd) {
    /* the same choice as the host's did_you_mean: similarity of at least 0.7, or the same name in another case */
    if (!have || have[0] == '_' || !strcmp(want, have)) return;
    int la = (int)strlen(want), lb = (int)strlen(have), score;
    if (la == lb && !strcasecmp(want, have)) score = 999;
    else { int m = lcs_len(want, have); if (10 * 2 * m < 7 * (la + lb)) return; score = 1000 * 2 * m / (la + lb) - 1000; }
    if (-score < *bd) { *bd = -score; *best = have; }
    (void)edit_distance;
}
static const char *attr_hint(AV o, const char *name) {
    const char *best = NULL; int bd = 1 << 30;
    const char **tab = NULL;
    if (o.t == T_OBJ) switch (o.o->kind) {
    case O_STR: tab = str_methods; break;
    case O_LIST: case O_TUPLE: tab = list_methods; break;
    case O_DICT: tab = dict_methods; break;
    case O_SET: tab = set_methods; break;
    case O_INST: {
        ADict *d = ((AInst *)o.o)->attrs;
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used && a_is(d->e[i].k, O_STR)) consider(name, STR(d->e[i].k)->s, &best, &bd);
        A_EACH_CLASS(c, ((AInst *)o.o)->cls)
            for (int64_t i = 0; i < c->attrs->nent; i++) if (c->attrs->e[i].used && a_is(c->attrs->e[i].k, O_STR)) consider(name, STR(c->attrs->e[i].k)->s, &best, &bd);
        break;
    }
    case O_CLASS:
        A_EACH_CLASS(c, (AClass *)o.o)
            for (int64_t i = 0; i < c->attrs->nent; i++) if (c->attrs->e[i].used && a_is(c->attrs->e[i].k, O_STR)) consider(name, STR(c->attrs->e[i].k)->s, &best, &bd);
        break;
    default: break;
    }
    if (tab) for (int i = 0; tab[i]; i++) consider(name, tab[i], &best, &bd);
    return best;
}
static AV qty_attr(AV o, const char *name) {      /* x.value (SI), x.magnitude (in the unit it shows), x.unit */
    AQty *q = (AQty *)o.o;
    AV si = q->tv.t == T_OBJ ? q->tv : a_float(q->v);
    if (!strcmp(name, "value")) return si;
    if (!strcmp(name, "magnitude")) return q->dtext ? a_binop(OP_DIV, si, a_float(q->dscale)) : si;
    if (!strcmp(name, "unit")) {
        if (q->dtext) return a_obj(q->dtext);
        SB b = {0}; unit_string(&b, q->dim); AV r = a_str(b.p ? b.p : ""); free(b.p); return r;
    }
    return (AV){.tw = 255};
}
static A_CC AV b_type(int n, AV *a, ADict *kw, AV self);
static _Noreturn void a_no_attr(AV o, const char *name, const char *hint) {
    SB b = {0}; char hb[160] = "";
    if (hint) snprintf(hb, sizeof hb, " (did you mean '%s'?)", hint);
    if (a_is(o, O_INST)) {
        AInst *s = (AInst *)o.o; AClass *c = s->cls;
        if (!strcmp(c->name->s, "record")) {
            sb_puts(&b, "record has no field '"); sb_puts(&b, name); sb_puts(&b, "' (fields: ");
            int k = 0;
            for (int64_t i = 0; i < s->attrs->nent; i++) if (s->attrs->e[i].used && a_is(s->attrs->e[i].k, O_STR)) {
                if (k++) sb_puts(&b, ", ");
                sb_puts(&b, STR(s->attrs->e[i].k)->s);
            }
            sb_puts(&b, ")"); sb_puts(&b, hb);
            AV m = sb_done(&b); a_error("AttributeError", "%s", STR(m)->s);
        }
        if (c->is_struct) {
            sb_puts(&b, c->name->s); sb_puts(&b, " has no field or method '"); sb_puts(&b, name); sb_puts(&b, "' (it has: ");
            int k = 0;
            for (int i = 0; i < c->nfields; i++) { if (k++) sb_puts(&b, ", "); sb_puts(&b, c->fields[i]->s); }
            for (int64_t i = 0; i < c->attrs->nent; i++) {
                ADEnt *e = &c->attrs->e[i];
                if (!e->used || !a_is(e->k, O_STR) || STR(e->k)->s[0] == '_') continue;
                if (!(a_is(e->v, O_FUNC) || a_is(e->v, O_BUILTIN) || a_is(e->v, O_BOUND))) continue;
                if (k++) sb_puts(&b, ", ");
                sb_puts(&b, STR(e->k)->s);
            }
            if (!k) sb_puts(&b, "nothing");
            sb_puts(&b, ")"); sb_puts(&b, hb);
            AV m = sb_done(&b); a_error("AttributeError", "%s", STR(m)->s);
        }
    }
    AV tn = b_type(1, &o, NULL, A_NONE);
    a_error("AttributeError", "%s has no attribute '%s'%s", a_is(tn, O_STR) ? STR(tn)->s : tname(o), name, hb);
}
/* x.__len__() and the other special methods of the built-in types (Python programs call them by name) */
static A_CC AV dm_len(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_int(a_len(s)); }
static A_CC AV dm_str(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_to_str(s); }
static A_CC AV dm_repr(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_repr(s); }
static A_CC AV dm_hash(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_int((int64_t)a_hash(s)); }
static A_CC AV dm_contains(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_bool(a_contains(s, a[0])); }
static A_CC AV dm_getitem(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_getitem(s, a[0]); }
static A_CC AV dm_iter(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_iter(s); }
static A_CC AV dm_setitem(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; a_setitem(s, a[0], a[1]); return A_NONE; }
static A_CC AV dm_delitem(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; a_delitem(s, a[0]); return A_NONE; }
static A_CC AV dm_eq(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_cmpv(OP_EQ, s, a[0]); }
static A_CC AV dm_ne(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_cmpv(OP_NE, s, a[0]); }
static A_CC AV dm_lt(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_cmpv(OP_LT, s, a[0]); }
static A_CC AV dm_add(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_binop(OP_ADD, s, a[0]); }
static A_CC AV dm_mul(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return a_binop(OP_MUL, s, a[0]); }
/* x.hex() and x.is_integer() of a Float, as Python writes them (x.hex() shows every bit: 0x1.8000000000000p+1) */
static A_CC AV fm_hex(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)a; (void)kw; double x = s.f; char buf[64];
    if (isnan(x)) return a_str("nan");
    if (isinf(x)) return a_str(x < 0 ? "-inf" : "inf");
    uint64_t u; memcpy(&u, &x, 8);
    int neg = (int)(u >> 63), e = (int)((u >> 52) & 0x7ff); uint64_t m = u & ((1ull << 52) - 1);
    if (e == 0 && m == 0) return a_str(neg ? "-0x0.0p+0" : "0x0.0p+0");
    int ex = e == 0 ? -1022 : e - 1023;
    snprintf(buf, sizeof buf, "%s0x%d.%013llxp%+d", neg ? "-" : "", e == 0 ? 0 : 1, (unsigned long long)m, ex);
    return a_str(buf);
}
static A_CC AV fm_is_integer(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return a_bool(isfinite(s.f) && s.f == floor(s.f)); }
/* Int methods: x.to_bytes(n, "little" | "big", signed=False), x.bit_length(), x.bit_count(), int.from_bytes(b, ...) */
static int int_is_neg(AV x) { return x.t == T_INT ? x.i < 0 : a_truthy(a_binop(OP_LT, x, a_int(0))); }
static AV int_abs(AV x) { return int_is_neg(x) ? a_binop(OP_SUB, a_int(0), x) : x; }
static int kw_little(int n, AV *a, ADict *kw, int at) {
    AV bo = n > at ? a[at] : A_NONE; if (kw) { AV v; if (a_dict_get(kw, a_str("byteorder"), &v)) bo = v; }
    if (bo.t == T_NONE) return 0;                                     /* Python 3.11+: "big" by default */
    if (!a_is(bo, O_STR) || (strcmp(STR(bo)->s, "little") && strcmp(STR(bo)->s, "big"))) a_error("ValueError", "byteorder must be either 'little' or 'big'");
    return !strcmp(STR(bo)->s, "little");
}
static int kw_signed(ADict *kw) { AV v; return kw && a_dict_get(kw, a_str("signed"), &v) && a_truthy(v); }
static A_CC AV im_to_bytes(int n, AV *a, ADict *kw, AV x) {
    int64_t len = 1; if (n > 0) len = a[0].i; if (kw) { AV v; if (a_dict_get(kw, a_str("length"), &v)) len = v.i; }
    int little = kw_little(n, a, kw, 1), sg = kw_signed(kw);
    if (len < 0) a_error("ValueError", "length argument must be non-negative");
    int sp = a_ntmp; AV v = x; A_PUSH(v);
    if (int_is_neg(v)) {
        if (!sg) a_error("OverflowError", "can't convert negative int to unsigned");
        v = a_binop(OP_ADD, v, a_binop(OP_SHL, a_int(1), a_int(8 * len))); A_PUSH(v);   /* two's complement */
        if (int_is_neg(v)) a_error("OverflowError", "int too big to convert");
    } else if (sg && len > 0 && !a_truthy(a_binop(OP_LT, v, a_binop(OP_SHL, a_int(1), a_int(8 * len - 1)))))
        a_error("OverflowError", "int too big to convert");
    char *buf = (char *)malloc((size_t)len + 1);
    for (int64_t k = 0; k < len; k++) {
        AV byte = a_binop(OP_AND, v, a_int(255)); buf[little ? k : len - 1 - k] = (char)byte.i;
        v = a_binop(OP_SHR, v, a_int(8)); a_ntmp = sp; A_PUSH(v);
    }
    if (a_truthy(v)) { free(buf); a_error("OverflowError", "int too big to convert"); }
    AV r = a_bytes(buf, len); free(buf); a_ntmp = sp; return r;
}
static A_CC AV im_bit_length(int n, AV *a, ADict *kw, AV x) {
    (void)n; (void)a; (void)kw;
    if (x.t == T_INT || x.t == T_BOOL) { uint64_t u = x.i < 0 ? (uint64_t)(-(x.i + 1)) + 1 : (uint64_t)x.i; return a_int(u ? 64 - __builtin_clzll(u) : 0); }
    int sp = a_ntmp; AV v = int_abs(x); A_PUSH(v); int64_t bits = 0;
    while (a_truthy(v)) { v = a_binop(OP_SHR, v, a_int(1)); a_ntmp = sp; A_PUSH(v); bits++; }
    a_ntmp = sp; return a_int(bits);
}
static A_CC AV im_bit_count(int n, AV *a, ADict *kw, AV x) {
    (void)n; (void)a; (void)kw;
    if (x.t == T_INT || x.t == T_BOOL) { uint64_t u = x.i < 0 ? (uint64_t)(-(x.i + 1)) + 1 : (uint64_t)x.i; return a_int(__builtin_popcountll(u)); }
    int sp = a_ntmp; AV v = int_abs(x); A_PUSH(v); int64_t c = 0;
    while (a_truthy(v)) { c += a_binop(OP_AND, v, a_int(1)).i; v = a_binop(OP_SHR, v, a_int(1)); a_ntmp = sp; A_PUSH(v); }
    a_ntmp = sp; return a_int(c);
}
static A_CC AV b_float_fromhex(int n, AV *a, ADict *kw, AV self) {   /* float.fromhex("0x1.8p+1"), as Python */
    (void)kw; (void)self;
    if (n < 1 || !a_is(a[0], O_STR)) a_error("TypeError", "fromhex() argument must be str");
    const char *t = STR(a[0])->s; while (*t == ' ' || *t == '\t' || *t == '\n') t++;
    char *end; double d = strtod(t, &end);
    while (*end == ' ' || *end == '\t' || *end == '\n') end++;
    if (end == t || *end) a_error("ValueError", "invalid hexadecimal floating-point string");
    return a_float(d);
}
static A_CC AV b_int_from_bytes(int n, AV *a, ADict *kw, AV self) {
    (void)self;
    if (n < 1) a_error("TypeError", "from_bytes() missing required argument 'bytes'");
    AV src = a[0]; if (a_is(src, O_BYTEARRAY)) src = ((ABArr *)src.o)->data;
    if (a_is(src, O_LIST) || a_is(src, O_TUPLE)) src = a_call(a_global_builtin("bytes"), 1, &src, NULL);
    if (!a_is(src, O_BYTES)) a_error("TypeError", "cannot convert '%s' object to bytes", tname(a[0]));
    int little = kw_little(n, a, kw, 1), sg = kw_signed(kw);
    AStr *b = STR(src); int sp = a_ntmp; AV v = a_int(0); A_PUSH(src);
    for (int64_t k = 0; k < b->len; k++) {
        unsigned char c = (unsigned char)b->s[little ? b->len - 1 - k : k];
        v = a_binop(OP_OR, a_binop(OP_SHL, v, a_int(8)), a_int(c)); A_PUSH(v);
    }
    if (sg && b->len && (unsigned char)b->s[little ? b->len - 1 : 0] & 0x80) v = a_binop(OP_SUB, v, a_binop(OP_SHL, a_int(1), a_int(8 * b->len)));
    a_ntmp = sp; return v;
}
static AV builtin_dunder(AV o, const char *name) {
    if (o.t == T_INT || o.t == T_BOOL || a_is(o, O_BIG)) {
        if (!strcmp(name, "to_bytes")) return a_builtin("to_bytes", im_to_bytes, o);
        if (!strcmp(name, "bit_length")) return a_builtin("bit_length", im_bit_length, o);
        if (!strcmp(name, "bit_count")) return a_builtin("bit_count", im_bit_count, o);
    }
    if (o.t == T_FLOAT) {
        if (!strcmp(name, "hex")) return a_builtin("hex", fm_hex, o);
        if (!strcmp(name, "is_integer")) return a_builtin("is_integer", fm_is_integer, o);
    }
    static const struct { const char *n; ABuiltinFn f; } t[] = {{"__len__", dm_len}, {"__str__", dm_str}, {"__repr__", dm_repr},
        {"__hash__", dm_hash}, {"__contains__", dm_contains}, {"__getitem__", dm_getitem}, {"__iter__", dm_iter},
        {"__eq__", dm_eq}, {"__ne__", dm_ne}, {"__lt__", dm_lt}, {"__add__", dm_add}, {"__mul__", dm_mul},
        {"__setitem__", dm_setitem}, {"__delitem__", dm_delitem}};
    if (name[0] != '_' || name[1] != '_' || a_is(o, O_INST) || a_is(o, O_CLASS)) return (AV){.tw = 255};
    for (size_t i = 0; i < sizeof t / sizeof t[0]; i++) if (!strcmp(t[i].n, name)) return a_builtin(t[i].n, t[i].f, o);
    return (AV){.tw = 255};
}
AV a_with_cause(AV e, AV cause) {
    if (a_is(e, O_CLASS)) e = a_call(e, 0, NULL, NULL);
    if (a_is(cause, O_CLASS)) cause = a_call(cause, 0, NULL, NULL);
    if (a_is(e, O_INST)) { a_dict_set(((AInst *)e.o)->attrs, a_str("__cause__"), cause); a_dict_set(((AInst *)e.o)->attrs, a_str("__suppress_context__"), a_bool(1)); }
    return e;
}
AV a_attr(AV o, const char *name) {
    if (a_is(o, O_QTY)) { AV r = qty_attr(o, name); if (r.t != 255) return r; }
    AV v = a_getattr(o, name);
    if (v.t == 255 && a_is(o, O_INST) && strcmp(name, "__getattr__")) {   /* the class's __getattr__, for names it lacks */
        AV f = inst_method(o, "__getattr__");
        if (f.t != 255) { AV k = a_str(name); return a_call(f, 1, &k, NULL); }
    }
    if (v.t == 255) v = builtin_dunder(o, name);
    if (v.t == 255 && a_is(o, O_INST) && (!strcmp(name, "__cause__") || !strcmp(name, "__context__"))) v = A_NONE;
    if (v.t == 255 && a_is(o, O_INST) && !strcmp(name, "__dict__")) {      /* the object's attributes, as a dict */
        ADict *at = ((AInst *)o.o)->attrs; v = a_dict();
        for (int64_t i = 0; i < at->nent; i++) if (at->e[i].used && !(a_is(at->e[i].k, O_STR) && !strncmp(STR(at->e[i].k)->s, "__apsi", 6)))
            a_dict_set(DICT(v), at->e[i].k, at->e[i].v);
    }
    if (v.t == 255) {
        const char *h = attr_hint(o, name);
        if (a_pymode) {
            if (h) a_error("AttributeError", "'%s' object has no attribute '%s'; did you mean '%s'?", tname(o), name, h);
            a_error("AttributeError", "'%s' object has no attribute '%s'", tname(o), name);
        }
        a_no_attr(o, name, h);                                   /* the same words as apsi run */
    }
    return v;
}
void a_setattr(AV o, const char *name, AV v) {
    if (a_is(o, O_INST)) {
        AV pd = class_has_descr(((AInst *)o.o)->cls) ? class_lookup(((AInst *)o.o)->cls, name) : A_NONE;
        if (descr_kind(pd) == 1) { AV st = descr_field(pd, "fset"); if (st.t == T_NONE) a_error("AttributeError", "property '%s' has no setter", name); AV args[2] = {o, v}; a_call(st, 2, args, NULL); return; }
        AV f = class_lookup(((AInst *)o.o)->cls, "__setattr__");      /* the class decides what x.name = v does */
        if (f.t != 255 && a_is(f, O_FUNC)) { int sp = a_ntmp; AV args[3] = {o, a_str(name), v}; A_PUSH(args[1]); a_call(f, 3, args, NULL); a_ntmp = sp; return; }
        a_dict_set(((AInst *)o.o)->attrs, a_intern(name), v); return;
    }
    if (a_is(o, O_CLASS)) { a_dict_set(((AClass *)o.o)->attrs, a_intern(name), v); return; }
    a_error("AttributeError", "cannot set attribute '%s' on '%s'", name, tname(o));
}
void a_delattr(AV o, const char *name) {                      /* del o.name */
    int sp = a_ntmp; AV k = a_str(name); A_PUSH(k);
    if (a_is(o, O_INST)) {
        AV pd = class_has_descr(((AInst *)o.o)->cls) ? class_lookup(((AInst *)o.o)->cls, name) : A_NONE;
        if (descr_kind(pd) == 1) { AV dl = descr_field(pd, "fdel"); if (dl.t == T_NONE || dl.t == 255) a_error("AttributeError", "property '%s' has no deleter", name); a_call(dl, 1, &o, NULL); a_ntmp = sp; return; }
        AV f = class_lookup(((AInst *)o.o)->cls, "__delattr__");
        if (f.t != 255 && a_is(f, O_FUNC)) { AV args[2] = {o, k}; a_call(f, 2, args, NULL); a_ntmp = sp; return; }
        if (!a_dict_del(((AInst *)o.o)->attrs, k)) a_error("AttributeError", "'%s' object has no attribute '%s'", tname(o), name);
        a_ntmp = sp; return;
    }
    if (a_is(o, O_CLASS)) { if (!a_dict_del(((AClass *)o.o)->attrs, k)) a_error("AttributeError", "type object '%s' has no attribute '%s'", tname(o), name); a_ntmp = sp; return; }
    a_error("AttributeError", "cannot delete attribute '%s' of '%s'", name, tname(o));
}
static A_CC AV b_object_setattr(int n, AV *a, ADict *kw, AV self) {   /* object.__setattr__: past the class's own */
    (void)kw;
    if (n < 2 || !a_is(a[0], O_STR)) a_error("TypeError", "__setattr__ takes a name (str) and a value");
    if (a_is(self, O_INST)) { a_dict_set(((AInst *)self.o)->attrs, a[0], a[1]); return A_NONE; }
    a_setattr(self, STR(a[0])->s, a[1]); return A_NONE;
}
static A_CC AV b_base_init(int n, AV *a, ADict *kw, AV self) {   /* dict.__init__(self, ...) of class C(dict) */
    if (a_is(self, O_DICT)) { if (n || kw) m_dict_update(n, a, kw, self); return A_NONE; }
    if (n) { AV m = a_attr(self, a_is(self, O_LIST) ? "extend" : "update"); a_call(m, 1, a, NULL); }
    return A_NONE;
}
static A_CC AV b_noop_init(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; return A_NONE; }
AV a_super_attr(AV self, AV cls, const char *name) {
    /* as Python: the classes after cls in the order of type(self) (one base: cls's base and on) */
    AV v = (AV){.tw = 255};
    if (a_is(cls, O_CLASS)) {
        AClass *own = a_is(self, O_INST) ? ((AInst *)self.o)->cls : a_is(self, O_CLASS) ? (AClass *)self.o : (AClass *)cls.o;
        AClass **q = own->mro; while (*q && (AObj *)*q != cls.o) q++;
        if (!*q) q = ((AClass *)cls.o)->mro;          /* (self not of cls: its own order) */
        AV k = a_intern(name);
        for (q++; *q; q++) if (a_dict_get((*q)->attrs, k, &v)) break;
    }
    if (v.t == 255 && a_inst_base(self).t != 255) {     /* class C(dict): dict's methods */
        AV bv = a_inst_base(self);
        if (!strcmp(name, "__init__")) return a_builtin("__init__", b_base_init, bv);
        v = builtin_dunder(bv, name); if (v.t == 255) v = a_getattr(bv, name);
        if (v.t != 255) return v;
    }
    if (v.t == 255 && (!strcmp(name, "__init__") || !strcmp(name, "__init_subclass__"))) return a_builtin(name, b_noop_init, self);   /* object's */
    if (v.t == 255 && !strcmp(name, "__new__")) return a_builtin("__new__", b_object_new, A_NONE);  /* object.__new__ */
    if (v.t == 255 && !strcmp(name, "__setattr__")) return a_builtin("__setattr__", b_object_setattr, self);
    if (v.t == 255) a_error("AttributeError", "'super' object has no attribute '%s'", name);
    if (!strcmp(name, "__new__")) return v;          /* a static method: the class is passed by the caller */
    return a_is(v, O_FUNC) ? a_bound(self, v) : v;
}
AV a_call_x(AV f, int n, AV *args, ADict *kw) {
    if (f.t != T_OBJ) a_error("TypeError", "'%s' object is not callable", tname(f));
    switch (f.o->kind) {
    case O_FUNC: { AFunc *fn = (AFunc *)f.o; return fn->code(fn, n, args, kw); }
    case O_BUILTIN: {
        ABuiltin *b = (ABuiltin *)f.o;
        /* (a list only matters when it holds quantities: stack / concat / tensor of them) */
        if ((n >= 1 && (a_is(args[0], O_QTY) || (a_is(args[0], O_LIST) && LIST(args[0])->len && a_is(LIST(args[0])->v[0], O_QTY)))) ||
            (n >= 2 && a_is(args[1], O_QTY))) { AV r = qty_builtin(b, n, args, kw); if (r.t != T_NONE) return r; }
        if (n >= 1 && a_is(args[0], O_DEC) && a_dec_wants(b->name, n, args)) return a_dec_builtin(b->name, n, args);
        if (n >= 1 && a_is(args[0], O_BIG)) {
            const char *bn = b->name;
            if (!strcmp(bn, "abs")) return a_truthy(a_big_binop(OP_LT, args[0], a_int(0))) ? a_big_neg(args[0]) : args[0];
            if (!strcmp(bn, "float")) return a_float(a_big_float(args[0]));
            if (!strcmp(bn, "int") || (!strcmp(bn, "round") && (n < 2 || args[1].t == T_NONE || (args[1].t == T_INT && args[1].i >= 0)))) return args[0];
        }
        /* (a_cplx_wants' own first tests, here: a complex argument, a keyword, or one of its names' first letters) */
        #define CPLX_ARG(v) ((v).t == T_OBJ && ((v).o->kind == O_COMPLEX || (v).o->kind == O_CTENSOR))
        if ((kw || (n >= 1 && (CPLX_ARG(args[0]) || (n >= 2 && CPLX_ARG(args[1])) || b->name[0] == 't' || b->name[0] == 'a' ||
             b->name[0] == 'c' || b->name[0] == 's'))) && a_cplx_wants(b->name, n, args, kw)) {
            AV r = a_cplx_builtin(b->name, n, args, kw); if (r.t != 255) return r;
        }
        #undef CPLX_ARG
        return b->fn(n, args, kw, b->self);
    }
    case O_BOUND: {
        ABound *b = (ABound *)f.o;
        AV *a2 = (AV *)__builtin_alloca(sizeof(AV) * (size_t)(n + 1));
        a2[0] = b->self; if (n) memcpy(a2 + 1, args, sizeof(AV) * (size_t)n);
        return a_call(b->fn, n + 1, a2, kw);
    }
    case O_CLASS: {
        AClass *c = (AClass *)f.o;
        AV self;
        if (c->c_epoch != a_cls_epoch) class_cache(c);
        AV nw = c->c_new;
        if (nw.t != 255 && !(a_is(nw, O_BUILTIN) && ((ABuiltin *)nw.o)->fn == b_object_new)) {
            /* as Python: C(...) is C.__new__(C, ...), and __init__ runs only when that gives a C */
            AV *a2 = (AV *)__builtin_alloca(sizeof(AV) * (size_t)(n + 1));
            a2[0] = f; if (n) memcpy(a2 + 1, args, sizeof(AV) * (size_t)n);
            self = a_call(nw, n + 1, a2, kw);
            if (!a_isinstance(self, f)) return self;
            AV in2 = class_lookup(a_is(self, O_INST) ? ((AInst *)self.o)->cls : c, "__init__");   /* type(obj).__init__ */
            if (in2.t != 255) { int sp = a_ntmp; A_PUSH(self); a2[0] = self; a_call(in2, n + 1, a2, kw); a_ntmp = sp; }
            return self;
        }
        self = new_inst(c);
        AV init = c->c_init;
        if (init.t != 255) {
            AV *a2 = (AV *)__builtin_alloca(sizeof(AV) * (size_t)(n + 1));
            a2[0] = self; if (n) memcpy(a2 + 1, args, sizeof(AV) * (size_t)n);
            a_call(init, n + 1, a2, kw);
            if (!c->ntmpl && !c->bkind) {               /* the first object made: the fields it has, in order */
                ADict *d = ((AInst *)self.o)->attrs;
                int ok = d->nent <= 4 && d->len == d->nent && d->nent > 0;
                for (int64_t j = 0; ok && j < d->nent; j++)
                    ok = a_is(d->e[j].k, O_STR) && ((AStr *)d->e[j].k.o)->hash && d->e[j].hash == ((AStr *)d->e[j].k.o)->hash;
                if (ok && d->icap == 8) {
                    for (int i = 0; i < 8; i++) c->tidx[i] = -1;
                    for (int64_t j = 0; j < d->nent; j++) {
                        c->tmpl[j] = d->e[j].k.o; a_own(d->e[j].k);
                        uint64_t h = d->e[j].hash, perturb = h, p = DPROBE_FIRST(h, 7u);
                        while (c->tidx[p] != -1) DPROBE_NEXT(p, perturb, 7u);
                        c->tidx[p] = (int32_t)j;
                    }
                    c->ntmpl = (int)d->nent;
                    ADict *pd = (ADict *)calloc(1, sizeof(ADict));   /* (what new_inst writes, made once) */
                    if (pd) {
                        pd->cap = 4; pd->icap = 8;
                        for (int j = 0; j < c->ntmpl; j++) {
                            ADEnt *e = &pd->ie[j]; AStr *k = (AStr *)c->tmpl[j];
                            e->k.tw = T_OBJ; e->k.o = (AObj *)k; e->v.tw = A_RESERVED; e->v.i = 0; e->hash = k->hash; e->used = 0;
                        }
                        memcpy(pd->iidx, c->tidx, sizeof pd->iidx);
                        pd->nent = c->ntmpl;
                        c->proto = pd;
                    }
                } else {
                    c->ntmpl = -1;
                    /* 5 to 32 fields, all set, string keys: the entries (as places held) and index, made once */
                    int big = d->nent > 4 && d->nent <= 32 && d->len == d->nent && d->e != d->ie && _BIGPROTO_ON;
                    for (int64_t j = 0; big && j < d->nent; j++)
                        big = a_is(d->e[j].k, O_STR) && ((AStr *)d->e[j].k.o)->hash && d->e[j].hash == ((AStr *)d->e[j].k.o)->hash;
                    if (big) {
                        int64_t cap = 8; while (cap < d->nent) cap *= 2;
                        int64_t icap = 8; while (icap < (d->nent + 1) * 3) icap *= 2;
                        ADEnt *e = (ADEnt *)malloc(sizeof(ADEnt) * (size_t)cap);
                        int32_t *ix = (int32_t *)malloc(sizeof(int32_t) * (size_t)icap);
                        if (e && ix) {
                            for (int64_t j = 0; j < d->nent; j++) {
                                e[j].k = d->e[j].k; e[j].hash = d->e[j].hash; e[j].used = 0; a_own(e[j].k);
                                e[j].v.tw = A_RESERVED; e[j].v.i = 0;
                            }
                            for (int64_t q = 0; q < icap; q++) ix[q] = -1;
                            for (int64_t j = 0; j < d->nent; j++) {
                                uint64_t mask = (uint64_t)(icap - 1), perturb = e[j].hash, p = DPROBE_FIRST(perturb, mask);
                                while (ix[p] >= 0) DPROBE_NEXT(p, perturb, mask);
                                ix[p] = (int32_t)j;
                            }
                            c->bp_e = e; c->bp_idx = ix; c->bp_n = d->nent; c->bp_cap = cap; c->bp_icap = icap;
                        } else { free(e); free(ix); }
                    }
                }
            }
            return self;
        }
        int is_exc = 0;
        A_EACH_CLASS(x, c) if ((AObj *)x == a_exc_classes[0].o) is_exc = 1;
        if (is_exc) {
            AV m = n ? a_to_str(args[0]) : a_str("");
            AInst *s = (AInst *)self.o;
            a_dict_set(s->attrs, a_str("args"), a_tuple(n, args));
            a_dict_set(s->attrs, a_str("message"), m);
            a_dict_set(s->attrs, a_str("kind"), a_obj(exc_kind(c)));
            return self;
        }
        /* a struct: its fields in order, by position or by name, defaults from the class */
        AInst *s = (AInst *)self.o;
        int nf = 0; AClass *chain[16]; A_EACH_CLASS(x, c) if (nf < 16) chain[nf++] = x;
        int pos = 0;
        for (int ci = nf - 1; ci >= 0; ci--) for (int i = 0; i < chain[ci]->nfields; i++) {
            AV key = a_obj(chain[ci]->fields[i]), v;
            if (pos < n) v = args[pos];
            else if (kw && a_dict_get(kw, key, &v)) {}
            else {
                AV d = class_lookup(c, chain[ci]->fields[i]->s);
                if (d.t == 255) a_error("TypeError", "%s() missing field '%s'", c->name->s, chain[ci]->fields[i]->s);
                if (a_is(d, O_INST) && !strcmp(((AInst *)d.o)->cls->name->s, "_DefaultFactory"))   /* field(default_factory=...): */
                    d = a_call(a_getattr(d, "factory"), 0, NULL, NULL);                            /* a new value each time */
                v = d;
            }
            a_dict_set(s->attrs, key, v);
            pos++;
        }
        if (n > pos) a_error("TypeError", "%s() takes %d fields, %d given", c->name->s, pos, n);
        return self;
    }
    case O_INST: { AV c = a_getattr(f, "__call__"); if (c.t != 255) return a_call(c, n, args, kw); break; }
    default: break;
    }
    a_error("TypeError", "'%s' object is not callable", tname(f));
}
int a_param(AFunc *f, int n, AV *args, ADict *kw, int i, const char *name, int nparams, AV *out) {
    if (i < n) { *out = args[i]; return 1; }
    if (kw) { AV k = a_intern(name); if (a_dict_get(kw, k, out)) return 1; }
    int d = i - (nparams - f->ndef);
    if (d >= 0 && d < f->ndef) { *out = f->defaults[d]; return 1; }
    a_error("TypeError", "%s() missing argument '%s'", f->name, name);
}
AV a_rest_args(int n, AV *args, int from) { return from < n ? a_list(n - from, args + from) : a_list(0, NULL); }
ADict *a_rest_kw(ADict *kw, int nnames, const char **names) {
    ADict *d = DICT(a_dict());
    if (!kw) return d;
    for (int64_t i = 0; i < kw->nent; i++) {
        if (!kw->e[i].used) continue;
        int named = 0;
        for (int j = 0; j < nnames; j++) if (a_is(kw->e[i].k, O_STR) && !strcmp(STR(kw->e[i].k)->s, names[j])) named = 1;
        if (!named) a_dict_set(d, kw->e[i].k, kw->e[i].v);
    }
    return d;
}

/* =================================================================== methods of built-in types */
/* ---- bytes */
static AStr *need_bytes(AV v, const char *what) { v = ba_bytes(v); if (!a_is(v, O_BYTES)) a_error("TypeError", "%s needs bytes, not '%s'", what, tname(v)); return STR(v); }
/* UTF-16 / UTF-32 (le, be, or with a byte-order mark: "utf-16" / "utf-32", little-endian as Python on x86) */
static int wide_codec(const char *enc, int *width, int *big, int *bom) {
    char e[32]; int k = 0;
    for (const char *p = enc; *p && k < 31; p++) if (*p != '-' && *p != '_') e[k++] = (char)(*p >= 'A' && *p <= 'Z' ? *p + 32 : *p);
    e[k] = 0;
    *bom = 0; *big = 0;
    if (!strncmp(e, "utf16", 5)) *width = 2; else if (!strncmp(e, "utf32", 5)) *width = 4; else return 0;
    const char *rest = e + 5;
    if (!*rest) { *bom = 1; return 1; }
    if (!strcmp(rest, "le")) return 1;
    if (!strcmp(rest, "be")) { *big = 1; return 1; }
    return 0;
}
static void wide_put(SB *b, uint32_t u, int width, int big) {
    unsigned char o[4];
    for (int i = 0; i < width; i++) o[big ? width - 1 - i : i] = (unsigned char)(u >> (8 * i));
    sb_put(b, (const char *)o, width);
}
static AV wide_encode(AStr *t, int width, int big, int bom) {
    SB b = {0}; const unsigned char *p = (const unsigned char *)t->s, *e = p + t->len;
    if (bom) wide_put(&b, 0xFEFF, width, big);
    while (p < e) {
        uint32_t u; int k = *p < 0x80 ? 0 : (*p >> 5) == 6 ? 1 : (*p >> 4) == 14 ? 2 : 3;
        u = k == 0 ? *p : k == 1 ? (*p & 31) : k == 2 ? (*p & 15) : (*p & 7);
        for (int q = 1; q <= k && p + q < e; q++) u = (u << 6) | (p[q] & 63);
        p += k + 1;
        if (width == 2 && u >= 0x10000) { u -= 0x10000; wide_put(&b, 0xD800 | (u >> 10), 2, big); wide_put(&b, 0xDC00 | (u & 0x3FF), 2, big); }
        else wide_put(&b, u, width, big);
    }
    AV r = a_bytes(b.p ? b.p : "", (int64_t)b.n); free(b.p); return r;
}
static AV wide_decode(AStr *t, int width, int big, int bom) {
    const unsigned char *p = (const unsigned char *)t->s; int64_t n = t->len, i = 0;
    if (n % width) a_error("UnicodeDecodeError", "'utf-%d' codec can't decode: truncated data", width * 8);
    #define WGET(at) ({ uint32_t v_ = 0; for (int q = 0; q < width; q++) v_ |= (uint32_t)p[(at) + (big ? width - 1 - q : q)] << (8 * q); v_; })
    if (bom && n >= width) {
        uint32_t m = WGET(0);
        if (m == 0xFEFF) i = width;
        else { big = 1; if (WGET(0) == 0xFEFF) i = width; else big = 0; }
    }
    SB b = {0};
    while (i < n) {
        uint32_t u = WGET(i); i += width;
        if (width == 2 && u >= 0xD800 && u < 0xDC00 && i < n) { uint32_t lo = WGET(i); if (lo >= 0xDC00 && lo < 0xE000) { u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); i += 2; } }
        char o[4]; int k;
        if (u < 0x80) { o[0] = (char)u; k = 1; }
        else if (u < 0x800) { o[0] = (char)(0xC0 | (u >> 6)); o[1] = (char)(0x80 | (u & 63)); k = 2; }
        else if (u < 0x10000) { o[0] = (char)(0xE0 | (u >> 12)); o[1] = (char)(0x80 | ((u >> 6) & 63)); o[2] = (char)(0x80 | (u & 63)); k = 3; }
        else { o[0] = (char)(0xF0 | (u >> 18)); o[1] = (char)(0x80 | ((u >> 12) & 63)); o[2] = (char)(0x80 | ((u >> 6) & 63)); o[3] = (char)(0x80 | (u & 63)); k = 4; }
        sb_put(&b, o, k);
    }
    #undef WGET
    return sb_done(&b);
}
static A_CC AV m_str_encode(int n, AV *a, ADict *kw, AV s) {
    (void)kw; const char *enc = n > 0 ? STR(a_to_str(a[0]))->s : "utf-8";
    { int w, bg, bm; if (wide_codec(enc, &w, &bg, &bm)) return wide_encode(STR(s), w, bg, bm); }
    if (strcmp(enc, "utf-8") && strcmp(enc, "utf8") && strcmp(enc, "UTF-8") && strcmp(enc, "ascii") && strcmp(enc, "latin-1") && strcmp(enc, "latin1"))
        a_error("LookupError", "unknown encoding: %s", enc);
    AStr *t = STR(s);
    if (!strcmp(enc, "ascii")) for (int64_t i = 0; i < t->len; i++) if ((unsigned char)t->s[i] >= 128) a_error("UnicodeEncodeError", "'ascii' codec can't encode character in position %lld", (long long)i);
    if (!strncmp(enc, "latin", 5)) {
        SB b = {0}; const unsigned char *p = (const unsigned char *)t->s, *e = p + t->len;
        while (p < e) { uint32_t c = *p; int k = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0; c &= k == 3 ? 7 : k == 2 ? 15 : k == 1 ? 31 : 127; p++;
            for (int q = 0; q < k && p < e; q++) c = (c << 6) | (*p++ & 63);
            if (c > 255) a_error("UnicodeEncodeError", "'latin-1' codec can't encode character '\\u%04x'", c);
            char ch = (char)c; sb_put(&b, &ch, 1); }
        AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p); return r;
    }
    return a_bytes(t->s, t->len);
}
static A_CC AV m_bytes_decode(int n, AV *a, ADict *kw, AV s) {
    (void)kw; const char *enc = n > 0 ? STR(a_to_str(a[0]))->s : "utf-8"; const char *errors = n > 1 ? STR(a_to_str(a[1]))->s : "strict";
    AStr *t = STR(s);
    { int w, bg, bm; if (wide_codec(enc, &w, &bg, &bm)) return wide_decode(t, w, bg, bm); }
    if (!strncmp(enc, "latin", 5) || !strcmp(enc, "iso-8859-1")) {
        SB b = {0}; for (int64_t i = 0; i < t->len; i++) { unsigned char c = (unsigned char)t->s[i]; if (c < 128) { char ch = (char)c; sb_put(&b, &ch, 1); } else { char u[2] = {(char)(0xC0 | (c >> 6)), (char)(0x80 | (c & 63))}; sb_put(&b, u, 2); } }
        return sb_done(&b);
    }
    /* UTF-8, checked: an invalid sequence is an error unless errors="replace" / "ignore" */
    SB b = {0}; const unsigned char *p = (const unsigned char *)t->s, *e = p + t->len;
    while (p < e) {
        int k = *p < 0x80 ? 0 : (*p >> 5) == 6 ? 1 : (*p >> 4) == 14 ? 2 : (*p >> 3) == 30 ? 3 : -1, ok = k >= 0 && p + k < e + 0 && p + k <= e - 1 + 1;
        if (k > 0) for (int q = 1; q <= k && ok; q++) if (p + q >= e || (p[q] & 0xC0) != 0x80) ok = 0;
        if (!ok || (!strcmp(enc, "ascii") && k)) {
            if (!strcmp(errors, "replace")) { sb_puts(&b, "\xEF\xBF\xBD"); p++; continue; }
            if (!strcmp(errors, "ignore")) { p++; continue; }
            const char *why = !strcmp(enc, "ascii") ? "ordinal not in range(128)" : k < 0 ? "invalid start byte" : p + k >= e ? "unexpected end of data" : "invalid continuation byte";
            free(b.p); a_error("UnicodeDecodeError", "'%s' codec can't decode byte 0x%02x in position %lld: %s", !strcmp(enc, "ascii") ? "ascii" : "utf-8", *p, (long long)(p - (const unsigned char *)t->s), why);
        }
        sb_put(&b, (const char *)p, k + 1); p += k + 1;
    }
    return sb_done(&b);
}
static A_CC AV m_bytes_hex(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AStr *t = STR(s); SB b = {0}; char h[3]; for (int64_t i = 0; i < t->len; i++) { snprintf(h, 3, "%02x", (unsigned char)t->s[i]); sb_put(&b, h, 2); } return sb_done(&b); }
static AV affix_test(int n, AV *a, AV s, int end, int bytes);
static A_CC AV m_bytes_startswith(int n, AV *a, ADict *kw, AV s) { (void)kw; return affix_test(n, a, s, 0, 1); }
static A_CC AV m_bytes_endswith(int n, AV *a, ADict *kw, AV s) { (void)kw; return affix_test(n, a, s, 1, 1); }
static AV bytes_pad(int n, AV *a, AV s, int how) {  /* b.ljust / rjust / center(width[, fill byte]) */
    if (n < 1 || a[0].t != T_INT) a_error("TypeError", "%s() takes an integer width", how == 0 ? "ljust" : how == 1 ? "rjust" : "center");
    char fill = ' ';
    if (n > 1) { AV f = a[1]; if (a_is(f, O_BYTEARRAY)) f = ((ABArr *)f.o)->data;
        if (!a_is(f, O_BYTES) || STR(f)->len != 1) a_error("TypeError", "the fill character must be a byte string of length 1");
        fill = STR(f)->s[0]; }
    AStr *t = STR(s); int64_t w = a[0].i;
    if (w <= t->len) return a_bytes(t->s, t->len);
    int64_t padn = w - t->len, left = how == 1 ? padn : how == 0 ? 0 : padn / 2 + (padn & w & 1);
    char *buf = (char *)malloc((size_t)w + 1);
    memset(buf, fill, (size_t)w); memcpy(buf + left, t->s, (size_t)t->len);
    AV r = a_bytes(buf, w); free(buf); return r;
}
static A_CC AV m_bytes_ljust(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_pad(n, a, s, 0); }
static A_CC AV m_bytes_rjust(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_pad(n, a, s, 1); }
static A_CC AV m_bytes_center(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_pad(n, a, s, 2); }
static A_CC AV m_bytes_ljust_ba(int n, AV *a, ADict *kw, AV s) { (void)kw; AV r = bytes_pad(n, a, ((ABArr *)s.o)->data, 0); return ba_from(r); }
static A_CC AV m_bytes_rjust_ba(int n, AV *a, ADict *kw, AV s) { (void)kw; AV r = bytes_pad(n, a, ((ABArr *)s.o)->data, 1); return ba_from(r); }
static int64_t bytes_find(AStr *t, AStr *p, int64_t from) { for (int64_t i = from < 0 ? 0 : from; i + p->len <= t->len; i++) if (!memcmp(t->s + i, p->s, (size_t)p->len)) return i; return -1; }
static A_CC AV m_bytes_find(int n, AV *a, ADict *kw, AV s) { (void)kw; return a_int(bytes_find(STR(s), need_bytes(a[0], "find"), n > 1 ? a[1].i : 0)); }
static int64_t bytes_rfind(AStr *t, AStr *p, int64_t from, int64_t to) {   /* the last one in [from, to) */
    if (from < 0) from = 0;
    if (to > t->len) to = t->len;
    for (int64_t i = to - p->len; i >= from; i--) if (!memcmp(t->s + i, p->s, (size_t)p->len)) return i;
    return -1;
}
static void bytes_range(int n, AV *a, int64_t len, int64_t *from, int64_t *to) {   /* [start[, end]] as Python's */
    *from = 0; *to = len;
    if (n > 1 && a[1].t != T_NONE) { *from = a[1].i; if (*from < 0) *from += len; if (*from < 0) *from = 0; }
    if (n > 2 && a[2].t != T_NONE) { *to = a[2].i; if (*to < 0) *to += len; if (*to > len) *to = len; }
}
static A_CC AV m_bytes_rfind(int n, AV *a, ADict *kw, AV s) {
    (void)kw; int64_t f, t; bytes_range(n, a, STR(s)->len, &f, &t);
    return a_int(bytes_rfind(STR(s), need_bytes(a[0], "rfind"), f, t));
}
static A_CC AV m_bytes_rindex(int n, AV *a, ADict *kw, AV s) {
    (void)kw; int64_t f, t; bytes_range(n, a, STR(s)->len, &f, &t);
    int64_t r = bytes_rfind(STR(s), need_bytes(a[0], "rindex"), f, t);
    if (r < 0) a_error("ValueError", "subsection not found");
    return a_int(r);
}
static A_CC AV m_bytes_index(int n, AV *a, ADict *kw, AV s) { (void)kw; int64_t r = bytes_find(STR(s), need_bytes(a[0], "index"), n > 1 ? a[1].i : 0); if (r < 0) a_error("ValueError", "subsection not found"); return a_int(r); }
static A_CC AV m_bytes_count(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; AStr *t = STR(s), *p = need_bytes(a[0], "count"); int64_t c = 0, i = 0; if (!p->len) return a_int(t->len + 1); while ((i = bytes_find(t, p, i)) >= 0) { c++; i += p->len; } return a_int(c); }
static A_CC AV m_bytes_split(int n, AV *a, ADict *kw, AV s) {
    (void)kw; AStr *t = STR(s); AV out = a_list(0, NULL); int sp = a_ntmp; A_PUSH(out);
    if (n == 0 || a[0].t == T_NONE) {                         /* on runs of ASCII whitespace */
        int64_t i = 0; while (i < t->len) { while (i < t->len && strchr(" \t\n\r\v\f", t->s[i]) && t->s[i]) i++; if (i >= t->len) break; int64_t j = i; while (j < t->len && !(strchr(" \t\n\r\v\f", t->s[j]) && t->s[j])) j++; a_list_append(LIST(out), a_bytes(t->s + i, j - i)); i = j; }
    } else {
        AStr *p = need_bytes(a[0], "split"); if (!p->len) a_error("ValueError", "empty separator");
        int64_t i = 0, j; while ((j = bytes_find(t, p, i)) >= 0) { a_list_append(LIST(out), a_bytes(t->s + i, j - i)); i = j + p->len; }
        a_list_append(LIST(out), a_bytes(t->s + i, t->len - i));
    }
    a_ntmp = sp; return out;
}
static A_CC AV m_bytes_join(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; AStr *t = STR(s); SB b = {0}; int sp = a_ntmp; AV it = a_iter(a[0]), x; A_PUSH(it); int first = 1;
    while (a_next(it, &x)) { AStr *p = need_bytes(x, "join"); if (!first) sb_put(&b, t->s, t->len); first = 0; sb_put(&b, p->s, p->len); }
    a_ntmp = sp; AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p); return r;
}
static A_CC AV m_bytes_replace(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; AStr *t = STR(s), *p = need_bytes(a[0], "replace"), *q = need_bytes(a[1], "replace"); SB b = {0}; int64_t i = 0, j;
    if (!p->len) { AV r = a_bytes(t->s, t->len); return r; }
    while ((j = bytes_find(t, p, i)) >= 0) { sb_put(&b, t->s + i, j - i); sb_put(&b, q->s, q->len); i = j + p->len; }
    sb_put(&b, t->s + i, t->len - i); AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p); return r;
}
static AV bytes_strip(int n, AV *a, AV s, int left, int right) {
    AStr *t = STR(s); const char *set = " \t\n\r\v\f"; int64_t sl = 6;
    if (n > 0 && a[0].t != T_NONE) { if (!(a_is(a[0], O_BYTES) || a_is(a[0], O_STR))) a_error("TypeError", "a bytes-like object is required"); set = STR(a[0])->s; sl = STR(a[0])->len; }
    int64_t i = 0, j = t->len;
    if (left) while (i < j && memchr(set, t->s[i], (size_t)sl)) i++;
    if (right) while (j > i && memchr(set, t->s[j - 1], (size_t)sl)) j--;
    return a_bytes(t->s + i, j - i);
}
static A_CC AV m_bytes_strip(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_strip(n, a, s, 1, 1); }
static A_CC AV m_bytes_lstrip(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_strip(n, a, s, 1, 0); }
static A_CC AV m_bytes_rstrip(int n, AV *a, ADict *kw, AV s) { (void)kw; return bytes_strip(n, a, s, 0, 1); }
static A_CC AV m_bytes_upper(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AV r = a_bytes(STR(s)->s, STR(s)->len); for (int64_t i = 0; i < STR(r)->len; i++) if (STR(r)->s[i] >= 'a' && STR(r)->s[i] <= 'z') STR(r)->s[i] -= 32; return r; }
static A_CC AV m_bytes_lower(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AV r = a_bytes(STR(s)->s, STR(s)->len); for (int64_t i = 0; i < STR(r)->len; i++) if (STR(r)->s[i] >= 'A' && STR(r)->s[i] <= 'Z') STR(r)->s[i] += 32; return r; }
static A_CC AV b_complex(int n, AV *a, ADict *kw, AV self) { (void)self; if (n == 0) return a_cplx(0, 0); return a_cplx_builtin("complex", n, a, kw); }
static A_CC AV b_bytes(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n == 0) return a_bytes("", 0);
    AV v = a[0];
    if (a_is(v, O_BYTES)) return v;
    if (a_is(v, O_BYTEARRAY)) return a_bytes(STR(BA(v)->data)->s, STR(BA(v)->data)->len);
    if (a_is(v, O_STR)) { if (n < 2) a_error("TypeError", "string argument without an encoding"); return m_str_encode(n - 1, a + 1, NULL, v); }
    if (v.t == T_INT) { if (v.i < 0) a_error("ValueError", "negative count"); char *z = (char *)calloc((size_t)v.i + 1, 1); AV r = a_bytes(z, v.i); free(z); return r; }
    SB b = {0}; int sp = a_ntmp; AV it = a_iter(v), x; A_PUSH(it);
    while (a_next(it, &x)) { if (x.t != T_INT && x.t != T_BOOL) a_error("TypeError", "'%s' object cannot be interpreted as an integer", tname(x)); if (x.i < 0 || x.i > 255) a_error("ValueError", "bytes must be in range(0, 256)"); char c = (char)x.i; sb_put(&b, &c, 1); }
    a_ntmp = sp; AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p); return r;
}
static AV b_bytes_of(AV v) { AV none; none.tw = T_NONE; none.i = 0; return b_bytes(1, &v, NULL, none); }
static A_CC AV b_bytearray(int n, AV *a, ADict *kw, AV self) {
    if (n == 0) return ba_new("", 0);
    AV r = b_bytes(n, a, kw, self); int sp = a_ntmp; A_PUSH(r); r = ba_from(r); a_ntmp = sp; return r;
}
#define BA_READ(f) static A_CC AV f##_ba(int n, AV *a, ADict *kw, AV s) { return f(n, a, kw, ba_bytes(s)); }
#define BA_MAKE(f) static A_CC AV f##_ba(int n, AV *a, ADict *kw, AV s) { AV r = f(n, a, kw, ba_bytes(s)); int sp = a_ntmp; A_PUSH(r); r = ba_from(r); a_ntmp = sp; return r; }
BA_READ(m_bytes_decode) BA_READ(m_bytes_hex) BA_READ(m_bytes_startswith) BA_READ(m_bytes_endswith) BA_READ(m_bytes_find)
BA_READ(m_bytes_count) BA_READ(m_bytes_index) BA_READ(m_bytes_rfind) BA_READ(m_bytes_rindex) BA_MAKE(m_bytes_join) BA_MAKE(m_bytes_replace) BA_MAKE(m_bytes_strip) BA_MAKE(m_bytes_lstrip) BA_MAKE(m_bytes_rstrip)
BA_MAKE(m_bytes_upper) BA_MAKE(m_bytes_lower)
static A_CC AV m_bytes_split_ba(int n, AV *a, ADict *kw, AV s) {
    AV r = m_bytes_split(n, a, kw, ba_bytes(s)); int sp = a_ntmp; A_PUSH(r);
    for (int64_t i = 0; i < LIST(r)->len; i++) { AV a_wv_ = ba_from(LIST(r)->v[i]); a_put(&LIST(r)->v[i], a_wv_); }
    a_ntmp = sp; return r;
}
static int ba_byte(AV v) {
    if (v.t != T_INT && v.t != T_BOOL) a_error("TypeError", "'%s' object cannot be interpreted as an integer", tname(v));
    if (v.i < 0 || v.i > 255) a_error("ValueError", "byte must be in range(0, 256)");
    return (int)v.i;
}
static A_CC AV m_ba_append(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; int c = ba_byte(a[0]); AStr *t = STR(BA(s)->data);
    ba_reserve(s, t->len + 1); t = STR(BA(s)->data); t->s[t->len++] = (char)c; t->s[t->len] = 0; t->nchars = t->len;
    AV none; none.tw = T_NONE; none.i = 0; return none;
}
static A_CC AV m_ba_extend(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; int sp = a_ntmp; AV src = a_is(a[0], O_BYTES) || a_is(a[0], O_BYTEARRAY) ? ba_bytes(a[0]) : b_bytes_of(a[0]); A_PUSH(src);
    int64_t m = STR(src)->len; AStr *t = STR(BA(s)->data);
    char *tmp = (char *)malloc((size_t)m + 1); memcpy(tmp, STR(src)->s, (size_t)m);
    ba_reserve(s, t->len + m); t = STR(BA(s)->data); memcpy(t->s + t->len, tmp, (size_t)m); free(tmp);
    t->len += m; t->s[t->len] = 0; t->nchars = t->len;
    a_ntmp = sp; AV none; none.tw = T_NONE; none.i = 0; return none;
}
static A_CC AV m_ba_pop(int n, AV *a, ADict *kw, AV s) {
    (void)kw; AStr *t = STR(BA(s)->data); if (!t->len) a_error("IndexError", "pop from empty bytearray");
    int64_t k = n > 0 ? norm_index(a[0], t->len) : t->len - 1; int c = (unsigned char)t->s[k];
    memmove(t->s + k, t->s + k + 1, (size_t)(t->len - k)); t->len--; t->nchars = t->len; return a_int(c);
}
static A_CC AV m_ba_insert(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; int c = ba_byte(a[1]); AStr *t = STR(BA(s)->data); int64_t k = a[0].i;
    if (k < 0) k += t->len; if (k < 0) k = 0; if (k > t->len) k = t->len;
    ba_reserve(s, t->len + 1); t = STR(BA(s)->data);
    memmove(t->s + k + 1, t->s + k, (size_t)(t->len - k + 1)); t->s[k] = (char)c; t->len++; t->nchars = t->len;
    AV none; none.tw = T_NONE; none.i = 0; return none;
}
static A_CC AV m_ba_remove(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; int c = ba_byte(a[0]); AStr *t = STR(BA(s)->data);
    for (int64_t k = 0; k < t->len; k++) if ((unsigned char)t->s[k] == c) { memmove(t->s + k, t->s + k + 1, (size_t)(t->len - k)); t->len--; t->nchars = t->len; AV none; none.tw = T_NONE; none.i = 0; return none; }
    a_error("ValueError", "value not found in bytearray"); AV none; none.tw = T_NONE; none.i = 0; return none;
}
static A_CC AV m_ba_reverse(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)a; (void)kw; AStr *t = STR(BA(s)->data);
    for (int64_t i = 0, j = t->len - 1; i < j; i++, j--) { char c = t->s[i]; t->s[i] = t->s[j]; t->s[j] = c; }
    AV none; none.tw = T_NONE; none.i = 0; return none;
}
static A_CC AV m_ba_clear(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AStr *t = STR(BA(s)->data); t->len = t->nchars = 0; t->s[0] = 0; AV none; none.tw = T_NONE; none.i = 0; return none; }
static A_CC AV m_ba_copy(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return ba_from(BA(s)->data); }
static A_CC AV b_bytes_fromhex(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self; AStr *t = STR(a_to_str(a[0])); SB b = {0}; int hi = -1;
    for (int64_t i = 0; i < t->len; i++) {
        char c = t->s[i]; if (c == ' ') continue;
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) { free(b.p); a_error("ValueError", "non-hexadecimal number found in fromhex() arg at position %lld", (long long)i); }
        if (hi < 0) hi = d; else { char ch = (char)(hi * 16 + d); sb_put(&b, &ch, 1); hi = -1; }
    }
    if (hi >= 0) { free(b.p); a_error("ValueError", "non-hexadecimal number found in fromhex() arg at position %lld", (long long)t->len); }
    AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p); return r;
}
#include "apsi_case.h"
static const uint32_t *case_find(const uint32_t (*t)[4], uint32_t n, uint32_t cp) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t mid = (lo + hi) / 2; if (t[mid][0] < cp) lo = mid + 1; else hi = mid; }
    return lo < n && t[lo][0] == cp ? t[lo] : NULL;
}
static int utf8_dec(const unsigned char *p, int64_t n, uint32_t *cp) {
    if (p[0] < 0x80 || n < 2) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0) { *cp = ((p[0] & 0x1Fu) << 6) | (p[1] & 0x3Fu); return 2; }
    if ((p[0] & 0xF0) == 0xE0 && n >= 3) { *cp = ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu); return 3; }
    if (n >= 4) { *cp = ((p[0] & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu); return 4; }
    *cp = p[0]; return 1;
}
static void utf8_put(SB *b, uint32_t c) {
    char t[4]; int k;
    if (c < 0x80) { t[0] = (char)c; k = 1; }
    else if (c < 0x800) { t[0] = (char)(0xC0 | (c >> 6)); t[1] = (char)(0x80 | (c & 0x3F)); k = 2; }
    else if (c < 0x10000) { t[0] = (char)(0xE0 | (c >> 12)); t[1] = (char)(0x80 | ((c >> 6) & 0x3F)); t[2] = (char)(0x80 | (c & 0x3F)); k = 3; }
    else { t[0] = (char)(0xF0 | (c >> 18)); t[1] = (char)(0x80 | ((c >> 12) & 0x3F)); t[2] = (char)(0x80 | ((c >> 6) & 0x3F)); t[3] = (char)(0x80 | (c & 0x3F)); k = 4; }
    sb_put(b, t, k);
}
/* str.translate(table) and str.maketrans(...), as Python's: the table maps code points to a str, a code point or None */
static A_CC AV m_str_translate(int n, AV *a, ADict *kw, AV s) {
    (void)kw; if (n < 1) a_error("TypeError", "translate() takes exactly one argument (0 given)");
    AStr *x = STR(s); SB b = {0}; int64_t i = 0;
    while (i < x->len) {
        uint32_t cp; int k = utf8_dec((const unsigned char *)x->s + i, x->len - i, &cp);
        AV r; int found = 0;
        if (a_is(a[0], O_DICT)) found = a_dict_get(DICT(a[0]), a_int(cp), &r);
        else { AV key = a_int(cp); AHandler h; if (!A_TRY(h)) { r = a_getitem(a[0], key); a_handler = h.prev; found = 1; } }
        if (!found) sb_put(&b, x->s + i, k);
        else if (r.t == T_NONE) {}
        else if (r.t == T_INT) utf8_put(&b, (uint32_t)r.i);
        else { AStr *t = STR(a_to_str(r)); sb_put(&b, t->s, t->len); }
        i += k;
    }
    return sb_done(&b);
}
static A_CC AV b_str_maketrans(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self; AV d = a_dict(); int sp = a_ntmp; A_PUSH(d);
    if (n == 1) {
        if (!a_is(a[0], O_DICT)) a_error("TypeError", "if you give only one argument to maketrans it must be a dict");
        ADict *src = DICT(a[0]);
        for (int64_t i = 0; i < src->nent; i++) if (src->e[i].used) {
            AV k = src->e[i].k;
            if (a_is(k, O_STR)) { uint32_t cp; if (STR(k)->nchars != 1) a_error("ValueError", "string keys in translate table must be of length 1"); utf8_dec((const unsigned char *)STR(k)->s, STR(k)->len, &cp); k = a_int(cp); }
            a_dict_set(DICT(d), k, src->e[i].v);
        }
    } else if (n >= 2) {
        AStr *x = STR(a[0]), *y = STR(a[1]);
        if (x->nchars != y->nchars) a_error("ValueError", "the first two maketrans arguments must have equal length");
        int64_t i = 0, j = 0;
        while (i < x->len) {
            uint32_t c1, c2; int k1 = utf8_dec((const unsigned char *)x->s + i, x->len - i, &c1), k2 = utf8_dec((const unsigned char *)y->s + j, y->len - j, &c2);
            a_dict_set(DICT(d), a_int(c1), a_int(c2)); i += k1; j += k2;
        }
        if (n > 2) { AStr *z = STR(a[2]); i = 0; while (i < z->len) { uint32_t c; int k = utf8_dec((const unsigned char *)z->s + i, z->len - i, &c); a_dict_set(DICT(d), a_int(c), A_NONE); i += k; } }
    }
    a_ntmp = sp; return d;
}
static A_CC AV b_dict_fromkeys(int n, AV *a, ADict *kw, AV self) {     /* dict.fromkeys(keys, value=None) */
    (void)kw; (void)self; AV d = a_dict(); int sp = a_ntmp; A_PUSH(d);
    AV v = n > 1 ? a[1] : A_NONE, it = a_iter(a[0]), k; A_PUSH(it);
    while (a_next(it, &k)) a_dict_set(DICT(d), k, v);
    a_ntmp = sp; return d;
}
static int cased_cp(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 1;
    return c >= 0x80 && (case_find(case_lower, case_lower_n, c) || case_find(case_upper, case_upper_n, c));
}
/* str.lower / str.upper with Python's Unicode mappings (ß -> SS, final sigma, ...); ASCII stays a byte loop */
static AV str_case(AV s, int up) {
    const unsigned char *p = (const unsigned char *)STR(s)->s; int64_t n = STR(s)->len, i;
    for (i = 0; i < n && p[i] < 0x80; i++) {}
    if (i == n) {
        AV r = a_strn(STR(s)->s, n);
        for (int64_t j = 0; j < n; j++) { char c = STR(r)->s[j]; if (up ? (c >= 'a' && c <= 'z') : (c >= 'A' && c <= 'Z')) STR(r)->s[j] = (char)(c + (up ? -32 : 32)); }
        return r;
    }
    SB b = {0}; uint32_t prev = 0;
    for (i = 0; i < n; ) {
        uint32_t c; int k = utf8_dec(p + i, n - i, &c);
        if (c < 0x80) { char ch = (char)c; if (up ? (ch >= 'a' && ch <= 'z') : (ch >= 'A' && ch <= 'Z')) ch = (char)(ch + (up ? -32 : 32)); sb_put(&b, &ch, 1); }
        else if (!up && c == 0x3A3) {             /* sigma at the end of a word is final */
            uint32_t nx = 0; int has_next = 0;
            if (i + k < n) { utf8_dec(p + i + k, n - i - k, &nx); has_next = 1; }
            utf8_put(&b, (prev && cased_cp(prev) && !(has_next && cased_cp(nx))) ? 0x3C2 : 0x3C3);
        } else {
            const uint32_t *m = up ? case_find(case_upper, case_upper_n, c) : case_find(case_lower, case_lower_n, c);
            if (m) { for (int j = 1; j < 4 && m[j]; j++) utf8_put(&b, m[j]); } else sb_put(&b, (const char *)p + i, k);
        }
        prev = c; i += k;
    }
    return sb_done(&b);
}
static A_CC AV m_str_upper(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_case(s, 1); }
static A_CC AV m_str_lower(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_case(s, 0); }
static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static AV strip_any(AV s, int n, AV *a, int left, int right) {
    const char *p = STR(s)->s; int64_t lo = 0, hi = STR(s)->len;
    const char *chars = n && a_is(a[0], O_STR) ? STR(a[0])->s : NULL;
    #define STRIPC(c) (chars ? strchr(chars, (c)) != NULL && (c) != 0 : is_ws(c))
    if (left) while (lo < hi && STRIPC(p[lo])) lo++;
    if (right) while (hi > lo && STRIPC(p[hi - 1])) hi--;
    #undef STRIPC
    return a_strn(p + lo, hi - lo);
}
static A_CC AV m_str_strip(int n, AV *a, ADict *kw, AV s) { (void)kw; return strip_any(s, n, a, 1, 1); }
static A_CC AV m_str_lstrip(int n, AV *a, ADict *kw, AV s) { (void)kw; return strip_any(s, n, a, 1, 0); }
static A_CC AV m_str_rstrip(int n, AV *a, ADict *kw, AV s) { (void)kw; return strip_any(s, n, a, 0, 1); }
static A_CC AV m_str_split(int n, AV *a, ADict *kw, AV s) {
    (void)kw;
    AList *r = new_list(0, O_LIST); const char *p = STR(s)->s; int64_t len = STR(s)->len;
    int64_t maxs = n > 1 ? a[1].i : -1;
    if (n == 0 || a[0].t == T_NONE) {
        int64_t i = 0;
        while (i < len) {
            while (i < len && is_ws(p[i])) i++;
            if (i >= len) break;
            int64_t j = i;
            if (maxs >= 0 && r->len >= maxs) { j = len; while (j > i && is_ws(p[j - 1])) j--; a_list_append(r, a_strn(p + i, j - i)); break; }
            while (j < len && !is_ws(p[j])) j++;
            a_list_append(r, a_strn(p + i, j - i)); i = j;
        }
        return a_obj(r);
    }
    AStr *sep = STR(a[0]);
    if (sep->len == 0) a_error("ValueError", "empty separator");
    int64_t i = 0, start = 0, sl = sep->len;
    int asc = STR(s)->ascii;
    while (i + sl <= len) {
        if (maxs >= 0 && r->len >= maxs) break;
        const char *q = (const char *)memchr(p + i, sep->s[0], (size_t)(len - sl + 1 - i));   /* the next first byte */
        if (!q) break;
        i = q - p;
        if (sl == 1 || !memcmp(p + i, sep->s, (size_t)sl)) {
            a_list_append(r, asc ? str_ascii(p + start, i - start) : a_strn(p + start, i - start));
            i += sl; start = i;
        } else i++;
    }
    a_list_append(r, asc ? str_ascii(p + start, len - start) : a_strn(p + start, len - start));
    return a_obj(r);
}
static A_CC AV m_str_join(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw;
    if (a_is(a[0], O_LIST) || a_is(a[0], O_TUPLE)) {      /* a list of strings: sizes first, one allocation */
        AList *l = (AList *)a[0].o; int64_t tot = 0, nch = 0; int asc = l->len > 1 ? STR(s)->ascii : 1;
        for (int64_t i = 0; i < l->len; i++) {
            AV x = l->v[i];
            if (!a_is(x, O_STR)) a_error("TypeError", "join() needs strings, found %s", tname(x));
            tot += STR(x)->len; nch += STR(x)->nchars; asc &= STR(x)->ascii;
        }
        if (l->len > 1) { tot += STR(s)->len * (l->len - 1); nch += STR(s)->nchars * (l->len - 1); }
        AStr *o = (AStr *)a_alloc(sizeof(AStr) + (size_t)tot + 1, O_STR);
        char *q = o->s;
        for (int64_t i = 0; i < l->len; i++) {
            if (i) { memcpy(q, STR(s)->s, (size_t)STR(s)->len); q += STR(s)->len; }
            AStr *x = STR(l->v[i]); memcpy(q, x->s, (size_t)x->len); q += x->len;
        }
        *q = 0; o->len = tot; o->nchars = nch; o->ascii = asc;
        return a_obj(o);
    }
    SB b = {0}; int sp = a_ntmp; AV it = a_iter(a[0]), x; A_PUSH(it); int first = 1;
    while (a_next(it, &x)) {
        if (!a_is(x, O_STR)) a_error("TypeError", "join() needs strings, found %s", tname(x));
        if (!first) sb_put(&b, STR(s)->s, STR(s)->len);
        first = 0; sb_put(&b, STR(x)->s, STR(x)->len);
    }
    a_ntmp = sp;
    return sb_done(&b);
}
static A_CC AV m_str_replace(int n, AV *a, ADict *kw, AV s) {
    AStr *o = STR(a[0]), *w = STR(a[1]); const char *p = STR(s)->s; int64_t len = STR(s)->len;
    AV cv; int64_t count = n > 2 && a[2].t == T_INT ? a[2].i : (kw && a_dict_get(kw, a_str("count"), &cv) && cv.t == T_INT) ? cv.i : -1;
    if (o->len == 0 || count == 0) return s;
    SB b = {0}; int64_t i = 0;
    while (i < len) {
        if (count != 0 && i + o->len <= len && !memcmp(p + i, o->s, (size_t)o->len)) { sb_put(&b, w->s, w->len); i += o->len; if (count > 0) count--; }
        else { sb_put(&b, p + i, 1); i++; }
    }
    return sb_done(&b);
}
static int64_t byte_at(AV s, int64_t ch);
/* s.startswith(p) / endswith(p): p a text or a tuple of texts, with an optional start and end (characters, as Python) */
static AV affix_test(int n, AV *a, AV s, int end, int bytes) {
    if (n < 1) a_error("TypeError", "%s() takes at least 1 argument (0 given)", end ? "endswith" : "startswith");
    int64_t L = STR(s)->len, lo = 0, hi = L;
    if (n > 1 && a[1].t != T_NONE) { int64_t c = a[1].i; if (bytes) { if (c < 0) c += L; lo = c < 0 ? 0 : c > L ? L : c; } else lo = c >= 0 ? byte_at(s, c) : byte_at(s, c); }
    if (n > 2 && a[2].t != T_NONE) { int64_t c = a[2].i; if (bytes) { if (c < 0) c += L; hi = c < 0 ? 0 : c > L ? L : c; } else hi = byte_at(s, c); }
    if (!bytes && n > 1 && a[1].i > STR(s)->nchars) return a_bool(0);
    int nk = 1; AV *ks = a;
    if (a_is(a[0], O_TUPLE)) { nk = (int)LIST(a[0])->len; ks = LIST(a[0])->v; }
    for (int i = 0; i < nk; i++) {
        AV k = ks[i]; if (bytes && a_is(k, O_BYTEARRAY)) k = ((ABArr *)k.o)->data;
        if (!(bytes ? a_is(k, O_BYTES) : a_is(k, O_STR)))
            a_error("TypeError", "%s first arg must be %s or a tuple of %s, not %s", end ? "endswith" : "startswith",
                    bytes ? "bytes" : "str", bytes ? "bytes" : "str", tname(k));
        AStr *x = STR(k);
        if (hi - lo < x->len) continue;
        if (!memcmp(STR(s)->s + (end ? hi - x->len : lo), x->s, (size_t)x->len)) return a_bool(1);
    }
    return a_bool(0);
}
static A_CC AV m_str_startswith(int n, AV *a, ADict *kw, AV s) { (void)kw; return affix_test(n, a, s, 0, 0); }
static A_CC AV m_str_endswith(int n, AV *a, ADict *kw, AV s) { (void)kw; return affix_test(n, a, s, 1, 0); }
static int64_t byte_at(AV s, int64_t ch) {       /* the byte offset of character ch (negative: from the end) */
    if (ch < 0) { ch += STR(s)->nchars; if (ch < 0) ch = 0; }
    int64_t b = 0, c = 0, L = STR(s)->len;
    while (b < L && c < ch) { b++; while (b < L && (((unsigned char)STR(s)->s[b]) & 0xC0) == 0x80) b++; c++; }
    return b;
}
static A_CC AV m_str_find(int n, AV *a, ADict *kw, AV s) {
    (void)kw;
    AStr *x = STR(a[0]);
    int64_t from = n > 1 && a[1].t == T_INT ? byte_at(s, a[1].i) : 0, to = n > 2 && a[2].t == T_INT ? byte_at(s, a[2].i) : STR(s)->len;
    for (int64_t i = from; i + x->len <= to; i++) if (!memcmp(STR(s)->s + i, x->s, (size_t)x->len)) {
        int64_t c = 0; for (int64_t b = 0; b < i; b++) if ((((unsigned char)STR(s)->s[b]) & 0xC0) != 0x80) c++;
        return a_int(c);
    }
    return a_int(-1);
}
static A_CC AV m_str_count(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; AStr *x = STR(a[0]); int64_t c = 0;
    if (x->len == 0) return a_int(STR(s)->nchars + 1);
    for (int64_t i = 0; i + x->len <= STR(s)->len;) { if (!memcmp(STR(s)->s + i, x->s, (size_t)x->len)) { c++; i += x->len; } else i++; }
    return a_int(c);
}
/* character classes of every code point as Python's str methods give them (rt/apsi_ustr.h, from unicodedata) */
#include "apsi_ustr.h"
static int uclass(uint32_t c, int k) {
    switch (k) {
    case 0: return c < 0x80 ? ((c | 32) >= 'a' && (c | 32) <= 'z') : U_ALPHA(c);
    case 1: return c < 0x80 ? (c >= '0' && c <= '9') : U_DIGIT(c);
    case 2: return c < 0x80 ? (c >= '0' && c <= '9') : U_DECIMAL(c);
    case 3: return c < 0x80 ? (c >= '0' && c <= '9') : U_NUMERIC(c);
    case 4: return c < 0x80 ? (((c | 32) >= 'a' && (c | 32) <= 'z') || (c >= '0' && c <= '9'))
                            : (U_ALPHA(c) || U_DECIMAL(c) || U_DIGIT(c) || U_NUMERIC(c));
    case 5: return c < 0x80 ? (((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_') : U_ID_START(c);
    default: return c < 0x80 ? (((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_' || (c >= '0' && c <= '9')) : U_ID_CONT(c);
    }
}
/* every character of s in class k (5: an identifier: the first in 5, the others in 6) */
static AV str_class(AV s, int k) {
    const unsigned char *p = (const unsigned char *)STR(s)->s; int64_t n = STR(s)->len, i = 0; int first = 1;
    if (!n) return a_bool(0);
    while (i < n) {
        uint32_t c; int w = utf8_dec(p + i, n - i, &c);
        if (!uclass(c, k == 5 ? (first ? 5 : 6) : k)) return a_bool(0);
        first = 0; i += w;
    }
    return a_bool(1);
}
static A_CC AV m_str_isdigit(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 1); }
static A_CC AV m_str_isdecimal(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 2); }
static A_CC AV m_str_isnumeric(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 3); }
static A_CC AV m_str_isalpha(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 0); }
static A_CC AV m_str_isascii(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)a; (void)kw;
    for (int64_t i = 0; i < STR(s)->len; i++) if ((unsigned char)STR(s)->s[i] >= 0x80) return a_bool(0);
    return a_bool(1);
}
static A_CC AV m_str_isspace(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; if (!STR(s)->len) return a_bool(0); for (int64_t i = 0; i < STR(s)->len; i++) if (!is_ws(STR(s)->s[i])) return a_bool(0); return a_bool(1); }

static A_CC AV m_list_append(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; a_list_append(LIST(s), a[0]); return A_NONE; }
static A_CC AV m_list_extend(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; int sp = a_ntmp; AV it = a_iter(a[0]), x; A_PUSH(it); while (a_next(it, &x)) a_list_append(LIST(s), x); a_ntmp = sp; return A_NONE; }
static A_CC AV m_list_pop(int n, AV *a, ADict *kw, AV s) {
    (void)kw; AList *l = LIST(s);
    if (!l->len) a_error("IndexError", "pop from empty list");
    int64_t k = n ? norm_index(a[0], l->len) : l->len - 1;
    AV v = l->v[k]; memmove(l->v + k, l->v + k + 1, sizeof(AV) * (size_t)(l->len - k - 1)); l->len--; a_drop(v);
    return v;
}
static A_CC AV m_list_insert(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; AList *l = LIST(s); int64_t k = a[0].i;
    if (k < 0) k += l->len; if (k < 0) k = 0; if (k > l->len) k = l->len;
    a_list_append(l, A_NONE); memmove(l->v + k + 1, l->v + k, sizeof(AV) * (size_t)(l->len - k - 1)); a_own(a[1]); l->v[k] = a[1];
    return A_NONE;
}
static A_CC AV m_list_index(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; for (int64_t i = 0; i < LIST(s)->len; i++) if (a_eq(LIST(s)->v[i], a[0])) return a_int(i); { AV r = a_repr(a[0]); a_error("ValueError", "%s is not in list", STR(r)->s); } }
static A_CC AV m_list_count(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; int64_t c = 0; for (int64_t i = 0; i < LIST(s)->len; i++) if (a_eq(LIST(s)->v[i], a[0])) c++; return a_int(c); }
static A_CC AV m_list_remove(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; AList *l = LIST(s); for (int64_t i = 0; i < l->len; i++) if (a_eq(l->v[i], a[0])) { AV g_ = l->v[i]; memmove(l->v + i, l->v + i + 1, sizeof(AV) * (size_t)(l->len - i - 1)); l->len--; a_drop(g_); return A_NONE; } a_error("ValueError", "list.remove(x): x not in list"); }
static A_CC AV m_list_reverse(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AList *l = LIST(s); for (int64_t i = 0, j = l->len - 1; i < j; i++, j--) { AV t = l->v[i]; l->v[i] = l->v[j]; l->v[j] = t; } return A_NONE; }
static A_CC AV m_list_clear(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; if (a_is(s, O_LIST)) { int64_t n_ = LIST(s)->len; LIST(s)->len = 0; a_drop_n(LIST(s)->v, n_); } else { ADict *d = DICT(s); int64_t ne_ = d->nent; d->len = d->nent = 0; for (int64_t i = 0; i < d->icap; i++) d->idx[i] = -1; for (int64_t i = 0; i < ne_; i++) { if (d->e[i].used) { a_drop(d->e[i].k); a_drop(d->e[i].v); } else if ((uint8_t)d->e[i].v.tw == A_RESERVED) a_drop(d->e[i].k); } } return A_NONE; }
static A_CC AV m_list_copy(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; if (a_is(s, O_LIST)) return a_list(LIST(s)->len, LIST(s)->v); AV r = s.o->kind == O_SET ? a_set() : a_dict(); ADict *d = DICT(s); for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set(DICT(r), d->e[i].k, d->e[i].v); return r; }

/* sort: a stable merge sort on (key, value) */
static AV sort_keyfn; static int sort_rev;
static int sort_less(AV a, AV b) { return a_compare(OP_LT, a, b); }
static void merge_sort(AV *k, AV *v, AV *tk, AV *tv, int64_t n) {
    if (n < 2) return;
    int64_t m = n / 2;
    merge_sort(k, v, tk, tv, m); merge_sort(k + m, v + m, tk, tv, n - m);
    int64_t i = 0, j = m, o = 0;
    while (i < m && j < n) {
        int take_right = sort_rev ? sort_less(k[i], k[j]) : sort_less(k[j], k[i]);
        if (take_right) { tk[o] = k[j]; tv[o++] = v[j++]; } else { tk[o] = k[i]; tv[o++] = v[i++]; }
    }
    while (i < m) { tk[o] = k[i]; tv[o++] = v[i++]; }
    while (j < n) { tk[o] = k[j]; tv[o++] = v[j++]; }
    memcpy(k, tk, sizeof(AV) * (size_t)n); memcpy(v, tv, sizeof(AV) * (size_t)n);
}
/* typed sorts: every key a Float (no NaN), every key an Int, or every key a Str: the same stable order with the
   comparison written out (no dispatch per comparison); runs of 32 by insertion, then merged bottom-up */
static inline int str_less(AV a, AV b) {
    AStr *x = STR(a), *y = STR(b); int64_t n = x->len < y->len ? x->len : y->len;
    int c = memcmp(x->s, y->s, (size_t)n);       /* UTF-8 bytes sort as their code points */
    return c < 0 || (c == 0 && x->len < y->len);
}
#define TYPED_SORT(NAME, LESS)                                                                                    \
static void NAME(AV *k, AV *v, AV *tk, AV *tv, int64_t n, int rev) {                                              \
    for (int64_t lo = 0; lo < n; lo += 32) {                                                                      \
        int64_t hi = lo + 32 < n ? lo + 32 : n;                                                                   \
        for (int64_t i = lo + 1; i < hi; i++) {                                                                   \
            AV kk = k[i], vv = v[i]; int64_t j = i;                                                               \
            while (j > lo && (rev ? LESS(k[j - 1], kk) : LESS(kk, k[j - 1]))) { k[j] = k[j - 1]; v[j] = v[j - 1]; j--; } \
            k[j] = kk; v[j] = vv;                                                                                 \
        }                                                                                                         \
    }                                                                                                             \
    for (int64_t w = 32; w < n; w *= 2) {                                                                         \
        for (int64_t lo = 0; lo < n; lo += 2 * w) {                                                               \
            int64_t m = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = m, o = lo;      \
            if (m >= hi || !(rev ? LESS(k[m - 1], k[m]) : LESS(k[m], k[m - 1]))) {   /* already in order */      \
                memcpy(tk + lo, k + lo, sizeof(AV) * (size_t)(hi - lo)); memcpy(tv + lo, v + lo, sizeof(AV) * (size_t)(hi - lo)); continue; } \
            while (i < m && j < hi) {                                                                             \
                if (rev ? LESS(k[i], k[j]) : LESS(k[j], k[i])) { tk[o] = k[j]; tv[o++] = v[j++]; }                \
                else { tk[o] = k[i]; tv[o++] = v[i++]; }                                                          \
            }                                                                                                     \
            while (i < m) { tk[o] = k[i]; tv[o++] = v[i++]; }                                                     \
            while (j < hi) { tk[o] = k[j]; tv[o++] = v[j++]; }                                                    \
        }                                                                                                         \
        AV *t = k; k = tk; tk = t; t = v; v = tv; tv = t;                                                         \
    }                                                                                                             \
}
#define F_LESS(a, b) ((a).f < (b).f)
#define I_LESS(a, b) ((a).i < (b).i)
TYPED_SORT(sort_floats, F_LESS)
TYPED_SORT(sort_ints, I_LESS)
TYPED_SORT(sort_strs, str_less)
static int typed_kind(AV *k, int64_t n) {         /* 1 floats, 2 ints, 3 strings, 0 anything else */
    if (n < 2) return 0;
    int kind = k[0].t == T_FLOAT ? 1 : k[0].t == T_INT ? 2 : a_is(k[0], O_STR) ? 3 : 0;
    for (int64_t i = 0; i < n && kind; i++) {
        if (kind == 1 && (k[i].t != T_FLOAT || k[i].f != k[i].f)) kind = 0;
        else if (kind == 2 && k[i].t != T_INT) kind = 0;
        else if (kind == 3 && !a_is(k[i], O_STR)) kind = 0;
    }
    return kind;
}
/* numbers sorted by their own value (no key): their 64 bits made to order as unsigned numbers and sorted by
   their digits (radix, 11 bits at a time, a pass left out when every number has the same digit there) - a few
   passes over the array instead of n log n comparisons. Equal numbers are the same value, so the order among them
   cannot show; -0.0 next to 0.0 could, so a list holding -0.0 keeps the merge sort. */
static int radix_numbers(AList *l, int kind, int rev) {
    int64_t n = l->len;
    if (n < 64) return 0;
    uint64_t *a = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)n * 2), *b;
    if (!a) return 0;
    b = a + n;
    int64_t (*cnt)[2048] = (int64_t (*)[2048])calloc(6 * 2048, sizeof(int64_t));   /* (threads sort too) */
    if (!cnt) { free(a); return 0; }
    int64_t *c0 = cnt[0], *c1 = cnt[1], *c2 = cnt[2], *c3 = cnt[3], *c4 = cnt[4], *c5 = cnt[5];
    const AV *src = l->v;
    for (int64_t i = 0; i < n; i++) {               /* the keys and all six digit counts in one pass */
        uint64_t u = (uint64_t)src[i].i;
        if (kind == 1) {
            if (u == 0x8000000000000000ull) { free(a); free(cnt); return 0; }     /* -0.0 */
            u = (u >> 63) ? ~u : (u | 0x8000000000000000ull);
        } else u ^= 0x8000000000000000ull;
        a[i] = u;
        c0[u & 2047]++; c1[(u >> 11) & 2047]++; c2[(u >> 22) & 2047]++;
        c3[(u >> 33) & 2047]++; c4[(u >> 44) & 2047]++; c5[u >> 55]++;
    }
    for (int d = 0; d < 6; d++) {
        int64_t *c = cnt[d];
        if (c[(a[0] >> (11 * d)) & 2047] == n) continue;            /* (all the same digit: nothing to do) */
        int64_t sum = 0;
        for (int k = 0; k < 2048; k++) { int64_t t = c[k]; c[k] = sum; sum += t; }
        for (int64_t i = 0; i < n; i++) { uint64_t u = a[i]; b[c[(u >> (11 * d)) & 2047]++] = u; }
        uint64_t *t = a; a = b; b = t;
    }
    for (int64_t i = 0; i < n; i++) {
        uint64_t u = a[rev ? n - 1 - i : i];
        if (kind == 1) { u = (u >> 63) ? (u & 0x7FFFFFFFFFFFFFFFull) : ~u; l->v[i].tw = T_FLOAT; }
        else { u ^= 0x8000000000000000ull; l->v[i].tw = T_INT; }
        l->v[i].i = (int64_t)u;
    }
    free(a < b ? a : b);
    free(cnt);
    return 1;
}
static void sort_list(AList *l, AV key, int rev) {
    int64_t n = l->len;
    if (key.t == T_NONE && n >= 64) {
        int kind = typed_kind(l->v, n);
        if ((kind == 1 || kind == 2) && radix_numbers(l, kind, rev)) return;
    }
    int sp = a_ntmp; A_PUSH(a_obj(l));
    AList *keys = new_list(n, O_LIST); A_PUSH(a_obj(keys));     /* keys survive the key calls */
    for (int64_t i = 0; i < n; i++) keys->v[i] = A_NONE;
    for (int64_t i = 0; i < n; i++) { AV a_wv_ = key.t == T_NONE ? l->v[i] : a_call(key, 1, &l->v[i], NULL); a_put(&keys->v[i], a_wv_); }
    AV *tk = (AV *)xmalloc(sizeof(AV) * (size_t)(n ? n : 1)), *tv = (AV *)xmalloc(sizeof(AV) * (size_t)(n ? n : 1));
    AV sk = sort_keyfn; int sr = sort_rev; sort_keyfn = key; sort_rev = rev;
    int kind = typed_kind(keys->v, n);
    if (kind) {
        /* the merges swap the buffers: the result ends in one of the two; it is copied back when needed */
        AV *k = keys->v, *v = l->v; int64_t passes = 0; for (int64_t w = 32; w < n; w *= 2) passes++;
        if (kind == 1) sort_floats(k, v, tk, tv, n, rev); else if (kind == 2) sort_ints(k, v, tk, tv, n, rev); else sort_strs(k, v, tk, tv, n, rev);
        if (passes & 1) { memcpy(k, tk, sizeof(AV) * (size_t)n); memcpy(v, tv, sizeof(AV) * (size_t)n); }
    } else merge_sort(keys->v, l->v, tk, tv, n);
    sort_keyfn = sk; sort_rev = sr;
    free(tk); free(tv);
    a_ntmp = sp;
}
static AV kwarg(ADict *kw, const char *name, AV dflt) { AV v; if (kw && a_dict_get(kw, a_intern(name), &v)) return v; return dflt; }
static A_CC AV m_list_sort(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; sort_list(LIST(s), kwarg(kw, "key", A_NONE), a_truthy(kwarg(kw, "reverse", a_bool(0)))); return A_NONE; }

static A_CC AV m_dict_get(int n, AV *a, ADict *kw, AV s) { (void)kw; AV v; if (a_dict_get(DICT(s), a[0], &v)) return v; return n > 1 ? a[1] : A_NONE; }
static A_CC AV m_dict_keys(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AList *l = new_list(0, O_LIST); ADict *d = DICT(s); for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_list_append(l, d->e[i].k); return a_obj(l); }
static A_CC AV m_dict_values(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AList *l = new_list(0, O_LIST); ADict *d = DICT(s); for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_list_append(l, d->e[i].v); return a_obj(l); }
static A_CC AV m_dict_items(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; AList *l = new_list(0, O_LIST); ADict *d = DICT(s); for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { AV p[2] = {d->e[i].k, d->e[i].v}; a_list_append(l, a_tuple(2, p)); } return a_obj(l); }
static A_CC AV m_dict_pop(int n, AV *a, ADict *kw, AV s) { (void)kw; AV v; if (a_dict_get(DICT(s), a[0], &v)) { a_dict_del(DICT(s), a[0]); return v; } if (n > 1) return a[1]; a_key_error(a[0]); }
static A_CC AV m_dict_setdefault(int n, AV *a, ADict *kw, AV s) { (void)kw; AV v; if (a_dict_get(DICT(s), a[0], &v)) return v; v = n > 1 ? a[1] : A_NONE; a_dict_set(DICT(s), a[0], v); return v; }
static A_CC AV m_dict_update(int n, AV *a, ADict *kw, AV s) {
    if (n) { ADict *o = DICT(a[0]); for (int64_t i = 0; i < o->nent; i++) if (o->e[i].used) a_dict_set(DICT(s), o->e[i].k, o->e[i].v); }
    if (kw) for (int64_t i = 0; i < kw->nent; i++) if (kw->e[i].used) a_dict_set(DICT(s), kw->e[i].k, kw->e[i].v);
    return A_NONE;
}
static A_CC AV m_set_add(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; a_dict_set(DICT(s), a[0], A_NONE); return A_NONE; }
static A_CC AV m_set_discard(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; a_dict_del(DICT(s), a[0]); return A_NONE; }

/* ---- more str methods (as Python's) */
static int a_dict_has(ADict *d, AV k) { AV v; return a_dict_get(d, k, &v); }
static int64_t char_index(AV s, int64_t byte) { int64_t c = 0; for (int64_t b = 0; b < byte; b++) if ((((unsigned char)STR(s)->s[b]) & 0xC0) != 0x80) c++; return c; }
static int64_t byte_rfind(AV s, AStr *x) { for (int64_t i = STR(s)->len - x->len; i >= 0; i--) if (!memcmp(STR(s)->s + i, x->s, (size_t)x->len)) return i; return -1; }
static int64_t byte_find(AV s, AStr *x) { for (int64_t i = 0; i + x->len <= STR(s)->len; i++) if (!memcmp(STR(s)->s + i, x->s, (size_t)x->len)) return i; return -1; }
static AStr *sarg(int n, AV *a, int i, const char *what) { if (n <= i || !a_is(a[i], O_STR)) a_error("TypeError", "%s takes text (Str)", what); return STR(a[i]); }
static A_CC AV m_str_index(int n, AV *a, ADict *kw, AV s) { (void)kw; int64_t b = byte_find(s, sarg(n, a, 0, "index")); if (b < 0) a_error("ValueError", "substring not found"); return a_int(char_index(s, b)); }
static A_CC AV m_str_rfind(int n, AV *a, ADict *kw, AV s) { (void)kw; int64_t b = byte_rfind(s, sarg(n, a, 0, "rfind")); return a_int(b < 0 ? -1 : char_index(s, b)); }
static A_CC AV m_str_rindex(int n, AV *a, ADict *kw, AV s) { (void)kw; int64_t b = byte_rfind(s, sarg(n, a, 0, "rindex")); if (b < 0) a_error("ValueError", "substring not found"); return a_int(char_index(s, b)); }
/* one code point upper / lower case (a mapping may be several: ß -> SS); first_only: just its first, the rest lower */
static void cp_case(SB *b, uint32_t c, int up, int title) {
    if (c < 0x80) { char ch = (char)c; if (up ? (ch >= 'a' && ch <= 'z') : (ch >= 'A' && ch <= 'Z')) ch = (char)(ch + (up ? -32 : 32)); sb_put(b, &ch, 1); return; }
    const uint32_t *m = up ? case_find(case_upper, case_upper_n, c) : case_find(case_lower, case_lower_n, c);
    if (!m) { utf8_put(b, c); return; }
    for (int j = 1; j < 4 && m[j]; j++) {
        if (title && j > 1) { cp_case(b, m[j], 0, 0); continue; }      /* ß.title(): Ss */
        utf8_put(b, m[j]);
    }
}
static int cp_upper(uint32_t c) { return c < 0x80 ? (c >= 'A' && c <= 'Z') : case_find(case_lower, case_lower_n, c) != NULL; }
static int cp_lower(uint32_t c) { return c < 0x80 ? (c >= 'a' && c <= 'z') : case_find(case_upper, case_upper_n, c) != NULL; }
static AV str_map_u(AV s, int mode) {        /* str_map for text with non-ASCII letters, as Python */
    const unsigned char *p = (const unsigned char *)STR(s)->s; int64_t n = STR(s)->len, i = 0; SB b = {0};
    int prev_cased = 0, first = 1;
    while (i < n) {
        uint32_t c; int k = utf8_dec(p + i, n - i, &c);
        int up = cp_upper(c), lo = cp_lower(c);
        if (mode == 0) { if (up) cp_case(&b, c, 0, 0); else if (lo) cp_case(&b, c, 1, 0); else sb_put(&b, (const char *)p + i, k); }
        else if (mode == 1) { if (first) cp_case(&b, c, 1, 1); else cp_case(&b, c, 0, 0); }
        else {
            if (up || lo) { if (prev_cased) cp_case(&b, c, 0, 0); else cp_case(&b, c, 1, 1); }
            else sb_put(&b, (const char *)p + i, k);
            prev_cased = up || lo || (c >= 0x80 && cased_cp(c));
        }
        first = 0; i += k;
    }
    return sb_done(&b);
}
static AV str_map(AV s, int mode) {          /* 0 swapcase, 1 capitalize, 2 title */
    for (int64_t j = 0; j < STR(s)->len; j++) if ((unsigned char)STR(s)->s[j] >= 0x80) return str_map_u(s, mode);
    AV r = a_strn(STR(s)->s, STR(s)->len); char *p = STR(r)->s; int start = 1;
    for (int64_t i = 0; i < STR(r)->len; i++) {
        char c = p[i]; int up = c >= 'A' && c <= 'Z', lo = c >= 'a' && c <= 'z';
        if (mode == 0) { if (up) p[i] = (char)(c + 32); else if (lo) p[i] = (char)(c - 32); }
        else if (mode == 1) { if (i == 0 && lo) p[i] = (char)(c - 32); else if (i > 0 && up) p[i] = (char)(c + 32); }
        else { if (up || lo) { if (start && lo) p[i] = (char)(c - 32); else if (!start && up) p[i] = (char)(c + 32); start = 0; } else if (!((unsigned char)c & 0x80)) start = 1; }
    }
    return r;
}
static A_CC AV m_str_swapcase(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_map(s, 0); }
static A_CC AV m_str_capitalize(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_map(s, 1); }
static A_CC AV m_str_title(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_map(s, 2); }
static AV str_test(AV s, int mode) {
    AStr *x = STR(s); int any = 0, cased = 0;
    if (!x->len) return a_bool(0);
    if (mode == 1 || mode == 2) {             /* isupper / islower: every cased letter, any alphabet */
        for (int64_t j = 0; j < x->len; j++) if ((unsigned char)x->s[j] >= 0x80) {
            const unsigned char *p = (const unsigned char *)x->s; int64_t i = 0;
            while (i < x->len) {
                uint32_t c; int k = utf8_dec(p + i, x->len - i, &c);
                int up = cp_upper(c), lo = cp_lower(c);
                if (mode == 1 && lo) return a_bool(0);
                if (mode == 2 && up) return a_bool(0);
                if (up || lo) cased = 1;
                i += k;
            }
            return a_bool(cased);
        }
    }
    for (int64_t i = 0; i < x->len; i++) {
        unsigned char c = (unsigned char)x->s[i]; int up = c >= 'A' && c <= 'Z', lo = c >= 'a' && c <= 'z', dg = c >= '0' && c <= '9';
        if (mode == 0 && !(up || lo || dg || c >= 0x80)) return a_bool(0);
        if (mode == 1 && lo) return a_bool(0);
        if (mode == 2 && up) return a_bool(0);
        if (mode == 3 && !(up || lo || dg || c == '_' || c >= 0x80)) return a_bool(0);
        if (mode == 3 && i == 0 && dg) return a_bool(0);
        if (up || lo) cased = 1; any = 1;
    }
    return a_bool(mode == 1 || mode == 2 ? cased : any);
}
static A_CC AV m_str_isalnum(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 4); }
static A_CC AV m_str_isupper(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_test(s, 1); }
static A_CC AV m_str_islower(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_test(s, 2); }
static A_CC AV m_str_isidentifier(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; return str_class(s, 5); }
static AV str_pad(AV s, int64_t width, const char *fill, int where) {   /* where: 0 left-justify, 1 right, 2 center */
    int64_t have = STR(s)->nchars; if (width <= have) return s;
    int64_t padn = width - have, l = where == 1 ? padn : where == 2 ? padn / 2 + (padn % 2 && width % 2 ? 1 : 0) : 0, r = padn - l;
    if (where == 2) { l = padn / 2; r = padn - l; if (padn % 2 && have % 2 == 0) { } }
    size_t fl = strlen(fill); char *o = (char *)malloc((size_t)STR(s)->len + (size_t)padn * fl + 1); size_t k = 0;
    for (int64_t i = 0; i < l; i++) { memcpy(o + k, fill, fl); k += fl; }
    memcpy(o + k, STR(s)->s, (size_t)STR(s)->len); k += (size_t)STR(s)->len;
    for (int64_t i = 0; i < r; i++) { memcpy(o + k, fill, fl); k += fl; }
    AV res = a_strn(o, (int64_t)k); free(o); return res;
}
static const char *fillc(int n, AV *a) { return n > 1 && a_is(a[1], O_STR) && STR(a[1])->len ? STR(a[1])->s : " "; }
static A_CC AV m_str_ljust(int n, AV *a, ADict *kw, AV s) { (void)kw; return str_pad(s, a[0].i, fillc(n, a), 0); }
static A_CC AV m_str_rjust(int n, AV *a, ADict *kw, AV s) { (void)kw; return str_pad(s, a[0].i, fillc(n, a), 1); }
static A_CC AV m_str_center(int n, AV *a, ADict *kw, AV s) { (void)kw; return str_pad(s, a[0].i, fillc(n, a), 2); }
static A_CC AV m_str_zfill(int n, AV *a, ADict *kw, AV s) {
    (void)n; (void)kw; AStr *x = STR(s);
    if (x->len && (x->s[0] == '-' || x->s[0] == '+')) { AV rest = str_pad(a_strn(x->s + 1, x->len - 1), a[0].i - 1, "0", 1); AV parts[2] = {a_strn(x->s, 1), rest}; return a_concat_strs(2, parts); }
    return str_pad(s, a[0].i, "0", 1);
}
static AV str_part(AV s, AStr *sep, int right) {
    int64_t b = right ? byte_rfind(s, sep) : byte_find(s, sep); AV p[3];
    if (!sep->len) a_error("ValueError", "empty separator");
    if (b < 0) { if (right) { p[0] = a_str(""); p[1] = a_str(""); p[2] = s; } else { p[0] = s; p[1] = a_str(""); p[2] = a_str(""); } }
    else { p[0] = a_strn(STR(s)->s, b); p[1] = a_strn(sep->s, sep->len); p[2] = a_strn(STR(s)->s + b + sep->len, STR(s)->len - b - sep->len); }
    return a_tuple(3, p);
}
static A_CC AV m_str_partition(int n, AV *a, ADict *kw, AV s) { (void)kw; return str_part(s, sarg(n, a, 0, "partition"), 0); }
static A_CC AV m_str_rpartition(int n, AV *a, ADict *kw, AV s) { (void)kw; return str_part(s, sarg(n, a, 0, "rpartition"), 1); }
static A_CC AV m_str_splitlines(int n, AV *a, ADict *kw, AV s) {   /* Python's line boundaries; keepends keeps them */
    int keep = a_truthy(n > 0 ? a[0] : kwarg(kw, "keepends", a_bool(0)));
    AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l); const unsigned char *p = (const unsigned char *)STR(s)->s; int64_t L = STR(s)->len, st = 0;
    for (int64_t i = 0; i < L; i++) {
        int w = 0;                                                     /* the boundary's width in bytes */
        unsigned char c = p[i];
        if (c == '\r') w = (i + 1 < L && p[i + 1] == '\n') ? 2 : 1;
        else if (c == '\n' || c == 0x0b || c == 0x0c || c == 0x1c || c == 0x1d || c == 0x1e) w = 1;
        else if (c == 0xc2 && i + 1 < L && p[i + 1] == 0x85) w = 2;
        else if (c == 0xe2 && i + 2 < L && p[i + 1] == 0x80 && (p[i + 2] == 0xa8 || p[i + 2] == 0xa9)) w = 3;
        if (!w) continue;
        a_list_append(LIST(l), a_strn((const char *)p + st, (keep ? i + w : i) - st));
        i += w - 1; st = i + 1;
    }
    if (st < L) a_list_append(LIST(l), a_strn((const char *)p + st, L - st));
    a_ntmp = sp; return l;
}
static A_CC AV m_str_rsplit(int n, AV *a, ADict *kw, AV s) {
    AV mx = n > 1 ? a[1] : kwarg(kw, "maxsplit", a_int(-1));
    if (mx.t != T_INT || mx.i < 0 || n == 0 || !a_is(a[0], O_STR)) return m_str_split(n, a, kw, s);
    AStr *sep = STR(a[0]); if (!sep->len) a_error("ValueError", "empty separator");
    AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l); int64_t end = STR(s)->len, cnt = 0;
    for (int64_t i = end - sep->len; i >= 0 && cnt < mx.i; i--) if (!memcmp(STR(s)->s + i, sep->s, (size_t)sep->len)) {
        a_list_append(LIST(l), a_strn(STR(s)->s + i + sep->len, end - i - sep->len)); end = i; cnt++; i -= sep->len - 1;
    }
    a_list_append(LIST(l), a_strn(STR(s)->s, end));
    for (int64_t i = 0, j = LIST(l)->len - 1; i < j; i++, j--) { AV t = LIST(l)->v[i]; LIST(l)->v[i] = LIST(l)->v[j]; LIST(l)->v[j] = t; }
    a_ntmp = sp; return l;
}
static A_CC AV m_str_removeprefix(int n, AV *a, ADict *kw, AV s) { (void)kw; AStr *x = sarg(n, a, 0, "removeprefix"); if (x->len <= STR(s)->len && !memcmp(STR(s)->s, x->s, (size_t)x->len)) return a_strn(STR(s)->s + x->len, STR(s)->len - x->len); return s; }
static A_CC AV m_str_removesuffix(int n, AV *a, ADict *kw, AV s) { (void)kw; AStr *x = sarg(n, a, 0, "removesuffix"); if (x->len && x->len <= STR(s)->len && !memcmp(STR(s)->s + STR(s)->len - x->len, x->s, (size_t)x->len)) return a_strn(STR(s)->s, STR(s)->len - x->len); return s; }
static A_CC AV m_str_expandtabs(int n, AV *a, ADict *kw, AV s) {
    (void)kw; int64_t t = n ? a[0].i : 8, col = 0; AStr *x = STR(s); char *o = (char *)malloc((size_t)x->len * (size_t)(t > 0 ? t : 1) + 1); size_t k = 0;
    for (int64_t i = 0; i < x->len; i++) { char c = x->s[i];
        if (c == '\t') { int64_t sp = t > 0 ? t - col % t : 0; for (int64_t j = 0; j < sp; j++) o[k++] = ' '; col += sp; }
        else { o[k++] = c; if (c == '\n' || c == '\r') col = 0; else if ((((unsigned char)c) & 0xC0) != 0x80) col++; } }
    AV r = a_strn(o, (int64_t)k); free(o); return r;
}
/* ---- more set methods */
static AV set_of(AV v) { if (a_is(v, O_SET)) return v; AV r = a_set(); int sp = a_ntmp; A_PUSH(r); AV it = a_iter(v); A_PUSH(it); AV x; while (a_next(it, &x)) a_dict_set(DICT(r), x, A_NONE); a_ntmp = sp; return r; }
static AV set_op(AV s, int n, AV *a, int op) {    /* 0 union, 1 intersection, 2 difference, 3 symmetric difference */
    AV r = a_set(); int sp = a_ntmp; A_PUSH(r); ADict *S = DICT(s);
    if (op == 0 || op == 2 || op == 3) for (int64_t i = 0; i < S->nent; i++) if (S->e[i].used) a_dict_set(DICT(r), S->e[i].k, A_NONE);
    if (op == 1) for (int64_t i = 0; i < S->nent; i++) if (S->e[i].used) {
        int all = 1; for (int j = 0; j < n; j++) { AV o = set_of(a[j]); if (!a_dict_has(DICT(o), S->e[i].k)) { all = 0; break; } }
        if (all) a_dict_set(DICT(r), S->e[i].k, A_NONE);
    }
    for (int j = 0; j < n && op != 1; j++) { AV o = set_of(a[j]); A_PUSH(o); ADict *O = DICT(o);
        for (int64_t i = 0; i < O->nent; i++) if (O->e[i].used) {
            AV k = O->e[i].k;
            if (op == 0) a_dict_set(DICT(r), k, A_NONE);
            else if (op == 2) a_dict_del(DICT(r), k);
            else { if (a_dict_has(DICT(r), k)) a_dict_del(DICT(r), k); else a_dict_set(DICT(r), k, A_NONE); }
        } }
    a_ntmp = sp; return r;
}
static A_CC AV m_set_union(int n, AV *a, ADict *kw, AV s) { (void)kw; return set_op(s, n, a, 0); }
static A_CC AV m_set_intersection(int n, AV *a, ADict *kw, AV s) { (void)kw; return set_op(s, n, a, 1); }
static A_CC AV m_set_difference(int n, AV *a, ADict *kw, AV s) { (void)kw; return set_op(s, n, a, 2); }
static A_CC AV m_set_symdiff(int n, AV *a, ADict *kw, AV s) { (void)kw; return set_op(s, n, a, 3); }
static A_CC AV m_set_update(int n, AV *a, ADict *kw, AV s) { (void)kw; for (int j = 0; j < n; j++) { AV o = set_of(a[j]); ADict *O = DICT(o); for (int64_t i = 0; i < O->nent; i++) if (O->e[i].used) a_dict_set(DICT(s), O->e[i].k, A_NONE); } return A_NONE; }
static A_CC AV m_set_issubset(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; AV o = set_of(a[0]); ADict *S = DICT(s); for (int64_t i = 0; i < S->nent; i++) if (S->e[i].used && !a_dict_has(DICT(o), S->e[i].k)) return a_bool(0); return a_bool(1); }
static A_CC AV m_set_issuperset(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; AV o = set_of(a[0]); ADict *O = DICT(o); for (int64_t i = 0; i < O->nent; i++) if (O->e[i].used && !a_dict_has(DICT(s), O->e[i].k)) return a_bool(0); return a_bool(1); }
static A_CC AV m_set_isdisjoint(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; AV o = set_of(a[0]); ADict *S = DICT(s); for (int64_t i = 0; i < S->nent; i++) if (S->e[i].used && a_dict_has(DICT(o), S->e[i].k)) return a_bool(0); return a_bool(1); }
static A_CC AV m_set_pop(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; ADict *S = DICT(s); for (int64_t i = 0; i < S->nent; i++) if (S->e[i].used) { AV k = S->e[i].k; a_dict_del(S, k); return k; } a_error("KeyError", "pop from an empty set"); }
static A_CC AV m_dict_popitem(int n, AV *a, ADict *kw, AV s) { (void)n; (void)a; (void)kw; ADict *D = DICT(s); for (int64_t i = D->nent - 1; i >= 0; i--) if (D->e[i].used) { AV p[2] = {D->e[i].k, D->e[i].v}; AV t = a_tuple(2, p); a_dict_del(D, p[0]); return t; } a_error("KeyError", "popitem(): the dictionary is empty"); }

/* "…{}…{0}…{name!r:>8}…".format(*args, **kw), Python's format strings */
static AV str_format_impl(AV fmt, int n, AV *a, ADict *kw, AV mapping) {
    AStr *f = STR(fmt); SB out = {0}; int64_t auto_i = 0; int sp = a_ntmp;
    for (int64_t i = 0; i < f->len; i++) {
        char c = f->s[i];
        if (c == '}' ) { if (i + 1 < f->len && f->s[i + 1] == '}') i++; sb_put(&out, "}", 1); continue; }
        if (c != '{') { sb_put(&out, &c, 1); continue; }
        if (i + 1 < f->len && f->s[i + 1] == '{') { sb_put(&out, "{", 1); i++; continue; }
        int64_t j = i + 1, depth = 1;
        while (j < f->len && depth) { if (f->s[j] == '{') depth++; else if (f->s[j] == '}') depth--; if (depth) j++; }
        if (j >= f->len) a_error("ValueError", "Single '{' encountered in format string");
        /* field [!conv][:spec] */
        int64_t k = i + 1, e = k; while (e < j && f->s[e] != '!' && f->s[e] != ':') e++;
        AV val; int64_t fe = k; while (fe < e && f->s[fe] != '.' && f->s[fe] != '[') fe++;
        if (fe == k) { if (auto_i >= n) a_error("IndexError", "Replacement index %lld out of range for positional args tuple", (long long)auto_i); val = a[auto_i++]; }
        else if (f->s[k] >= '0' && f->s[k] <= '9') { int64_t idx = strtoll(f->s + k, NULL, 10); if (idx >= n) a_error("IndexError", "Replacement index %lld out of range for positional args tuple", (long long)idx); val = a[idx]; }
        else {
            AV key = a_strn(f->s + k, fe - k); A_PUSH(key);
            if (mapping.t != T_NONE) val = a_getitem(mapping, key);
            else { AV v; if (!kw || !a_dict_get(kw, key, &v)) a_error("KeyError", "'%s'", STR(key)->s); val = v; }
        }
        A_PUSH(val);
        while (fe < e) {                                          /* .attr and [key] after the name */
            if (f->s[fe] == '.') { int64_t g = fe + 1; while (g < e && f->s[g] != '.' && f->s[g] != '[') g++; AV nm = a_strn(f->s + fe + 1, g - fe - 1); A_PUSH(nm); val = a_attr(val, STR(nm)->s); A_PUSH(val); fe = g; }
            else { int64_t g = fe + 1; while (g < e && f->s[g] != ']') g++; AV ky; int dig = 1; for (int64_t q = fe + 1; q < g; q++) if (f->s[q] < '0' || f->s[q] > '9') dig = 0;
                ky = dig ? a_int(strtoll(f->s + fe + 1, NULL, 10)) : a_strn(f->s + fe + 1, g - fe - 1); A_PUSH(ky); val = a_getitem(val, ky); A_PUSH(val); fe = g + 1; }
        }
        char conv = 0; int64_t ps = e;
        if (ps < j && f->s[ps] == '!') { conv = f->s[ps + 1]; ps += 2; }
        AV spec = a_str("");
        if (ps < j && f->s[ps] == ':') { AV raw = a_strn(f->s + ps + 1, j - ps - 1); A_PUSH(raw); spec = strchr(STR(raw)->s, '{') ? str_format_impl(raw, n, a, kw, mapping) : raw; }
        A_PUSH(spec);
        if (conv == 'r' || conv == 'a') val = a_repr(val); else if (conv == 's') val = a_to_str(val);
        A_PUSH(val);
        AV piece;
        if (STR(spec)->len == 0) piece = a_to_str(val);
        else if (a_is(val, O_INST)) { AV fm = a_getattr(val, "__format__"); piece = fm.t != 255 ? a_call(fm, 1, &spec, NULL) : a_format(a_to_str(val), STR(spec)->s); }
        else piece = a_format(val, STR(spec)->s);
        sb_put(&out, STR(piece)->s, STR(piece)->len);
        i = j;
    }
    a_ntmp = sp; return sb_done(&out);
}
static A_CC AV m_str_format(int n, AV *a, ADict *kw, AV s) { return str_format_impl(s, n, a, kw, A_NONE); }
static A_CC AV m_str_format_map(int n, AV *a, ADict *kw, AV s) { (void)n; (void)kw; return str_format_impl(s, 0, NULL, NULL, a[0]); }
static ABuiltinFn *mo_out;                     /* set: method_of only reports the C function (no object made) */
static AV method_of(AV o, const char *name) {
    AV none; none.tw = 255; none.i = 0;
    if (o.t != T_OBJ) return none;
    #define M(n_, f_) if (!strcmp(name, n_)) { if (mo_out) { *mo_out = f_; return A_NONE; } return a_builtin(n_, f_, o); }
    switch (o.o->kind) {
    case O_BYTES:
        M("decode", m_bytes_decode); M("hex", m_bytes_hex); M("startswith", m_bytes_startswith); M("endswith", m_bytes_endswith);
        M("find", m_bytes_find); M("count", m_bytes_count); M("index", m_bytes_index); M("split", m_bytes_split); M("join", m_bytes_join);
        M("rfind", m_bytes_rfind); M("rindex", m_bytes_rindex);
        M("replace", m_bytes_replace); M("strip", m_bytes_strip); M("lstrip", m_bytes_lstrip); M("rstrip", m_bytes_rstrip); M("upper", m_bytes_upper); M("lower", m_bytes_lower);
        M("ljust", m_bytes_ljust); M("rjust", m_bytes_rjust); M("center", m_bytes_center);
        break;
    case O_BYTEARRAY:
        M("decode", m_bytes_decode_ba); M("hex", m_bytes_hex_ba); M("startswith", m_bytes_startswith_ba); M("endswith", m_bytes_endswith_ba);
        M("find", m_bytes_find_ba); M("count", m_bytes_count_ba); M("index", m_bytes_index_ba); M("split", m_bytes_split_ba); M("join", m_bytes_join_ba);
        M("rfind", m_bytes_rfind_ba); M("rindex", m_bytes_rindex_ba);
        M("replace", m_bytes_replace_ba); M("strip", m_bytes_strip_ba); M("lstrip", m_bytes_lstrip_ba); M("rstrip", m_bytes_rstrip_ba); M("upper", m_bytes_upper_ba); M("lower", m_bytes_lower_ba);
        M("ljust", m_bytes_ljust_ba); M("rjust", m_bytes_rjust_ba);
        M("append", m_ba_append); M("extend", m_ba_extend); M("pop", m_ba_pop); M("insert", m_ba_insert); M("remove", m_ba_remove);
        M("reverse", m_ba_reverse); M("clear", m_ba_clear); M("copy", m_ba_copy);
        break;
    case O_STR:
        M("encode", m_str_encode); M("format", m_str_format); M("format_map", m_str_format_map);
        M("upper", m_str_upper); M("lower", m_str_lower); M("strip", m_str_strip); M("lstrip", m_str_lstrip);
        M("rstrip", m_str_rstrip); M("split", m_str_split); M("join", m_str_join); M("replace", m_str_replace);
        M("startswith", m_str_startswith); M("endswith", m_str_endswith); M("find", m_str_find); M("count", m_str_count);
        M("isdigit", m_str_isdigit); M("isalpha", m_str_isalpha); M("isspace", m_str_isspace);
        M("index", m_str_index); M("rfind", m_str_rfind); M("rindex", m_str_rindex); M("title", m_str_title);
        M("capitalize", m_str_capitalize); M("swapcase", m_str_swapcase); M("isalnum", m_str_isalnum);
        M("isupper", m_str_isupper); M("islower", m_str_islower); M("isidentifier", m_str_isidentifier);
        M("isnumeric", m_str_isnumeric); M("isascii", m_str_isascii); M("isdecimal", m_str_isdecimal); M("ljust", m_str_ljust); M("rjust", m_str_rjust);
        M("center", m_str_center); M("zfill", m_str_zfill); M("partition", m_str_partition); M("rpartition", m_str_rpartition);
        M("splitlines", m_str_splitlines); M("rsplit", m_str_rsplit); M("removeprefix", m_str_removeprefix);
        M("removesuffix", m_str_removesuffix); M("casefold", m_str_lower); M("expandtabs", m_str_expandtabs);
        M("translate", m_str_translate); M("maketrans", b_str_maketrans);
        break;
    case O_LIST:
        M("append", m_list_append); M("extend", m_list_extend); M("pop", m_list_pop); M("insert", m_list_insert);
        M("index", m_list_index); M("count", m_list_count); M("remove", m_list_remove); M("reverse", m_list_reverse);
        M("sort", m_list_sort); M("clear", m_list_clear); M("copy", m_list_copy);
        break;
    case O_TUPLE: M("index", m_list_index); M("count", m_list_count); break;
    case O_DICT:
        M("get", m_dict_get); M("keys", m_dict_keys); M("values", m_dict_values); M("items", m_dict_items);
        M("pop", m_dict_pop); M("setdefault", m_dict_setdefault); M("update", m_dict_update); M("clear", m_list_clear);
        M("copy", m_list_copy); M("popitem", m_dict_popitem);
        break;
    case O_GEN: M("send", m_gen_send); M("close", m_gen_close); M("throw", m_gen_throw); break;
    case O_SET: M("add", m_set_add); M("discard", m_set_discard); M("remove", m_dict_pop); M("clear", m_list_clear); M("copy", m_list_copy);
        M("union", m_set_union); M("intersection", m_set_intersection); M("difference", m_set_difference);
        M("symmetric_difference", m_set_symdiff); M("update", m_set_update); M("issubset", m_set_issubset);
        M("issuperset", m_set_issuperset); M("isdisjoint", m_set_isdisjoint); M("pop", m_set_pop); break;
    default: break;
    }
    #undef M
    return none;
}

/* =================================================================== built-in functions */
static A_CC AV b_print(int n, AV *a, ADict *kw, AV self) {
    (void)self;
    AV sep = kwarg(kw, "sep", A_NONE), end = kwarg(kw, "end", A_NONE), file = a_pymode ? kwarg(kw, "file", A_NONE) : A_NONE;
    if (file.t != T_NONE) {                                    /* print(…, file=f): f.write(text), as Python */
        SB b = {0};
        for (int i = 0; i < n; i++) { if (i) { if (a_is(sep, O_STR)) sb_put(&b, STR(sep)->s, STR(sep)->len); else sb_puts(&b, " "); } AV s = a_to_str(a[i]); sb_put(&b, STR(s)->s, STR(s)->len); }
        if (a_is(end, O_STR)) sb_put(&b, STR(end)->s, STR(end)->len); else sb_puts(&b, "\n");
        AV text = sb_done(&b); int sp = a_ntmp; A_PUSH(text); a_call(a_attr(file, "write"), 1, &text, NULL); a_ntmp = sp; return A_NONE;
    }
    for (int i = 0; i < n; i++) {
        if (i) { if (a_is(sep, O_STR)) fwrite(STR(sep)->s, 1, (size_t)STR(sep)->len, stdout); else fputc(' ', stdout); }
        AV s = a_to_str(a[i]); fwrite(STR(s)->s, 1, (size_t)STR(s)->len, stdout);
    }
    if (a_is(end, O_STR)) fwrite(STR(end)->s, 1, (size_t)STR(end)->len, stdout); else fputc('\n', stdout);
    if (a_truthy(kwarg(kw, "flush", A_NONE))) fflush(stdout);
    return A_NONE;
}
/* d[k] = d.get(k, dflt) + r: one look-up when d is a plain dict */
void a_dict_bump(AV d, AV k, AV dflt, AV r, AV getname) {
    if (a_is(d, O_DICT)) {
        ADict *dd = (ADict *)d.o;
        uint64_t h = hash_of(k);
        int64_t i = dd->len ? dict_find(dd, k, h, NULL) : -1;
        AV cur = i >= 0 ? dd->e[i].v : dflt, nv; int64_t x;
        if (cur.t == T_INT && r.t == T_INT && !__builtin_add_overflow(cur.i, r.i, &x)) nv = a_int(x);
        else { int sp = a_ntmp; A_PUSH(cur); nv = a_binop(OP_ADD, cur, r); a_ntmp = sp; }
        if (i >= 0 && cur.t == T_INT && nv.t == T_INT) dd->e[i].v = nv;   /* (an Int: no barrier needed) */   /* (no other code ran: the same entry) */
        else a_dict_set(dd, k, nv);
        return;
    }
    AV args[2] = {k, dflt};
    int sp = a_ntmp;
    AV cur = a_callattr(d, getname, 2, args, NULL); A_PUSH(cur);
    AV nv = a_binop(OP_ADD, cur, r); A_PUSH(nv);
    a_setitem(d, k, nv);
    a_ntmp = sp;
}

/* str(x) / len(x) where the names are the built-ins: the common kinds directly, the rest through the built-in */
AV a_str1(AV v, AV f) {
    if (a_is(v, O_STR)) return v;
    if (v.t == T_INT) return a_to_str(v);
    return a_call(f, 1, &v, NULL);
}
AV a_len1(AV v, AV f) {
    if (v.t == T_OBJ && (v.o->kind == O_STR || v.o->kind == O_LIST || v.o->kind == O_TUPLE || v.o->kind == O_DICT ||
                         v.o->kind == O_SET)) return a_int(a_len(v));
    return a_call(f, 1, &v, NULL);
}
static A_CC AV b_len(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_int(a_len(a[0])); }
static A_CC AV b_range(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    for (int i = 0; i < n; i++) if (!(a[i].t == T_INT || a[i].t == T_BOOL)) a_error("TypeError", "range() needs integers");
    if (n == 1) return a_range(0, a[0].i, 1);
    if (n == 2) return a_range(a[0].i, a[1].i, 1);
    return a_range(a[0].i, a[1].i, a[2].i);
}
static A_CC AV b_str(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; return n ? a_to_str(a[0]) : a_str(""); }
static A_CC AV b_repr(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_repr(a[0]); }
static A_CC AV b_int(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (!n) return a_int(0);
    AV v = a[0];
    if (v.t == T_INT) return v;
    if (a_is(v, O_INST) && n == 1) { AV f = a_getattr(v, "__int__"); if (f.t != 255) return a_call(f, 0, NULL, NULL); }
    if (v.t == T_BOOL) return a_int(v.i);
    if (v.t == T_FLOAT) { if (isnan(v.f) || isinf(v.f)) a_error("ValueError", "cannot convert float %f to integer", v.f); if (fabs(v.f) >= 9.2e18) return a_big_from_double(v.f); return a_int((int64_t)v.f); }
    if (a_is(v, O_BIG)) return v;
    if (a_is(v, O_STR)) {
        int base = n > 1 ? (int)a[1].i : 10; char *end; AV st = strip_any(v, 0, NULL, 1, 1);
        {   /* as Python: a 0b / 0o / 0x prefix that matches the base (base 0: the prefix decides), _ between digits */
            const char *q0 = STR(st)->s; size_t L = strlen(q0); char *cb = (char *)malloc(L + 2), *w = cb; const char *q = q0;
            if (*q == '+' || *q == '-') *w++ = *q++;
            char p1 = q[0] == '0' ? (char)(q[1] | 32) : 0;
            if (base == 0) base = p1 == 'x' ? 16 : p1 == 'o' ? 8 : p1 == 'b' ? 2 : 10;
            if ((p1 == 'x' && base == 16) || (p1 == 'o' && base == 8) || (p1 == 'b' && base == 2)) q += 2;
            for (; *q; q++) if (*q != '_' || (q > q0 && q[1] && q[-1] != '_')) *w++ = *q;
            *w = 0; st = a_str(cb); free(cb);
        }
        errno = 0; long long r = strtoll(STR(st)->s, &end, base);
        if (errno == ERANGE && base == 10) { AV big = a_big_parse(STR(st)->s); if (big.t != T_NONE) return big; }
        if (errno == ERANGE && base >= 2 && base <= 36) {        /* beyond 64 bits in another base: digit by digit */
            const char *q = STR(st)->s; int neg = 0;
            if (*q == '+' || *q == '-') neg = *q++ == '-';
            if (q[0] == '0' && ((base == 16 && (q[1] == 'x' || q[1] == 'X')) || (base == 8 && (q[1] == 'o' || q[1] == 'O')) || (base == 2 && (q[1] == 'b' || q[1] == 'B')))) q += 2;
            int sp = a_ntmp; AV acc = a_int(0); A_PUSH(acc);
            for (; *q; q++) {
                if (*q == '_') continue;
                int d = *q >= '0' && *q <= '9' ? *q - '0' : *q >= 'a' && *q <= 'z' ? *q - 'a' + 10 : *q >= 'A' && *q <= 'Z' ? *q - 'A' + 10 : 99;
                if (d >= base) a_error("ValueError", "invalid literal for int() with base %d: '%s'", base, STR(v)->s);
                acc = a_binop(OP_ADD, a_binop(OP_MUL, acc, a_int(base)), a_int(d)); a_tmp[sp] = acc;
            }
            a_ntmp = sp; return neg ? a_unop(OP_NEG, acc) : acc;
        }
        if (end == STR(st)->s || *end) a_error("ValueError", "invalid literal for int() with base %d: '%s'", base, STR(v)->s);
        return a_int(r);
    }
    if (a_is_tn(v)) { double d = a_tensor_float(v); if (isnan(d) || isinf(d)) a_error("ValueError", "cannot convert float %f to integer", d); return a_int((int64_t)d); }
    a_error("TypeError", "int() of %s", tname(v));
}
static A_CC AV b_float(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (!n) return a_float(0.0);
    AV v = a[0];
    if (num(v)) return a_float(fval(v));
    if (a_is(v, O_STR)) {
        AV st = strip_any(v, 0, NULL, 1, 1); char *end;
        double d = strtod(STR(st)->s, &end);
        if (end == STR(st)->s || *end) a_error("ValueError", "could not convert string to float: '%s'", STR(v)->s);
        return a_float(d);
    }
    if (a_is_tn(v)) return a_float(a_tensor_float(v));
    if (a_is(v, O_INST)) { AV f = a_getattr(v, "__float__"); if (f.t != 255) return b_float(1, (AV[]){a_call(f, 0, NULL, NULL)}, NULL, A_NONE); }
    if (a_is(v, O_QTY)) { char x[160]; a_error("UnitError", "cannot convert %s to Float; use x.magnitude", dim_desc(QTY(v)->dim, x, sizeof x)); }
    a_error("TypeError", "float() of %s", tname(v));
}
static A_CC AV b_bool(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; return a_bool(n && a_truthy(a[0])); }
static AV collect(AV it) { int sp = a_ntmp; AList *l = new_list(0, O_LIST); A_PUSH(a_obj(l)); AV i = a_iter(it), x; A_PUSH(i); while (a_next(i, &x)) a_list_append(l, x); a_ntmp = sp; return a_obj(l); }
static A_CC AV b_list(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; return n ? collect(a[0]) : a_list(0, NULL); }
static A_CC AV b_tuple(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; if (!n) return a_tuple(0, NULL); AV l = collect(a[0]); l.o->kind = O_TUPLE; return l; }
static A_CC AV b_dict(int n, AV *a, ADict *kw, AV self) {
    (void)self; AV d = a_dict();
    if (n) {
        AV ks = a_is(a[0], O_INST) ? a_getattr(a[0], "keys") : (AV){.tw = 255};
        if (a_is(a[0], O_DICT)) m_dict_update(1, a, NULL, d);
        else if (ks.t != 255) {             /* a mapping (defaultdict, Counter, ...): its keys, then each value */
            int sp = a_ntmp; A_PUSH(d); AV it = a_iter(a_call(ks, 0, NULL, NULL)), k; A_PUSH(it);
            while (a_next(it, &k)) { A_PUSH(k); a_dict_set(DICT(d), k, a_getitem(a[0], k)); a_ntmp--; }
            a_ntmp = sp;
        }
        else { int sp = a_ntmp; A_PUSH(d); AV it = a_iter(a[0]), x; A_PUSH(it); while (a_next(it, &x)) { AV kv[2]; A_PUSH(x); a_unpack(x, 2, kv); a_ntmp--; a_dict_set(DICT(d), kv[0], kv[1]); } a_ntmp = sp; }
    }
    if (kw) m_dict_update(0, NULL, kw, d);
    return d;
}
static A_CC AV b_set(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; AV s = a_set(); if (n) { int sp = a_ntmp; A_PUSH(s); AV it = a_iter(a[0]), x; A_PUSH(it); while (a_next(it, &x)) a_dict_set(DICT(s), x, A_NONE); a_ntmp = sp; } return s; }
static A_CC AV b_abs(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("abs", 1)(n, a, kw, self); (void)n; (void)kw; (void)self; if (a_is(a[0], O_INST)) { AV f = a_getattr(a[0], "__abs__"); if (f.t != 255) return a_call(f, 0, NULL, NULL); } if (a_is(a[0], O_QTY)) return a_qty(fabs(QTY(a[0])->v), QTY(a[0])->dim, NULL, 1); if (a[0].t == T_FLOAT) return a_float(fabs(a[0].f)); if (a[0].t == T_INT || a[0].t == T_BOOL) return a_int(a[0].i < 0 ? -a[0].i : a[0].i); a_error("TypeError", "abs() of %s", tname(a[0])); }
static AV minmax(int n, AV *a, ADict *kw, int mx) {
    if (n == 1 && (a[0].t == T_INT || a[0].t == T_FLOAT)) return a[0];     /* max(x) of a number is x (as apsi run) */
    AV key = kwarg(kw, "key", A_NONE), best = A_NONE, bestk = A_NONE; int have = 0;
    int sp = a_ntmp; AV src = n == 1 ? a_iter(a[0]) : A_NONE; int i = 0; AV x;
    A_PUSH(src); A_PUSH(A_NONE); A_PUSH(A_NONE); A_PUSH(A_NONE);
    for (;;) {
        if (n == 1) { if (!a_next(src, &x)) break; } else { if (i >= n) break; x = a[i++]; }
        a_tmp[sp + 3] = x;
        AV k = key.t == T_NONE ? x : a_call(key, 1, &x, NULL);
        if (!have || (mx ? a_compare(OP_GT, k, bestk) : a_compare(OP_LT, k, bestk))) { best = x; bestk = k; have = 1; a_tmp[sp + 1] = best; a_tmp[sp + 2] = bestk; }
    }
    a_ntmp = sp;
    if (!have) { AV d; if (kw && a_dict_get(kw, a_str("default"), &d)) return d; a_error("ValueError", "%s() iterable argument is empty", mx ? "max" : "min"); }
    return best;
}
static A_CC AV b_min(int n, AV *a, ADict *kw, AV self) { if ((n == 1 || kw) && a_is_tn(a[0])) return a_tensor_builtin("min", 1)(n, a, kw, self); (void)self; return minmax(n, a, kw, 0); }
static A_CC AV b_max(int n, AV *a, ADict *kw, AV self) { if ((n == 1 || kw) && a_is_tn(a[0])) return a_tensor_builtin("max", 1)(n, a, kw, self); (void)self; return minmax(n, a, kw, 1); }
static A_CC AV b_sum(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("sum", 1)(n, a, kw, self);
    (void)kw; (void)self;
    if (n && (a[0].t == T_INT || a[0].t == T_FLOAT || a[0].t == T_BOOL || a_is(a[0], O_QTY)))   /* sum of one number, as numpy */
        return n > 1 ? a_add(a[1], a[0]) : (a[0].t == T_BOOL ? a_int(a[0].i) : a[0]);
    int sp = a_ntmp; AV acc = n > 1 ? a[1] : a_int(0), it = a_iter(a[0]), x; A_PUSH(it); A_PUSH(acc);
    int comp = 0; double f = 0, c = 0;   /* floats: Neumaier's compensated sum, as Python 3.12 (sum([0.1] * 10) == 1.0) */
    while (a_next(it, &x)) {
        if ((acc.t == T_FLOAT || comp) && (x.t == T_FLOAT || x.t == T_INT || x.t == T_BOOL)) {
            if (!comp) { comp = 1; f = acc.f; c = 0; }
            double y = x.t == T_FLOAT ? x.f : (double)x.i, t = f + y;
            if (isfinite(t)) c += fabs(f) >= fabs(y) ? (f - t) + y : (y - t) + f;
            f = t; continue;
        }
        if (comp) { acc = a_float(c && isfinite(c) ? f + c : f); comp = 0; }
        acc = a_add(acc, x); a_tmp[sp + 1] = acc;
    }
    if (comp) acc = a_float(c && isfinite(c) ? f + c : f);
    a_ntmp = sp; return acc;
}
static A_CC AV b_sorted(int n, AV *a, ADict *kw, AV self) { (void)n; (void)self; AV l = collect(a[0]); sort_list(LIST(l), kwarg(kw, "key", A_NONE), a_truthy(kwarg(kw, "reverse", a_bool(0)))); return l; }
static A_CC AV b_reversed(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; AV l = (a_is(a[0], O_LIST) || a_is(a[0], O_TUPLE)) ? a[0] : collect(a[0]); AV it = new_iter(IT_REV, l); ((AIter *)it.o)->pos = LIST(l)->len - 1; return it; }
static A_CC AV b_enumerate(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; AV src = a_iter(a[0]); AV it = new_iter(IT_ENUM, a[0]); a_put(&((AIter *)it.o)->aux, src); AV st; ((AIter *)it.o)->pos = n > 1 ? a[1].i : (kw && a_dict_get(kw, a_str("start"), &st) && st.t == T_INT) ? st.i : 0; return it; }
static A_CC AV b_zip(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; AList *its = new_list(n, O_LIST); int sp = a_ntmp; A_PUSH(a_obj(its)); for (int i = 0; i < n; i++) its->v[i] = A_NONE; for (int i = 0; i < n; i++) { AV a_wv_ = a_iter(a[i]); a_put(&its->v[i], a_wv_); } a_ntmp = sp; AV it = new_iter(IT_ZIP, A_NONE); a_put(&((AIter *)it.o)->aux, a_obj(its)); return it; }
static A_CC AV b_zip(int n, AV *a, ADict *kw, AV self);
static A_CC AV b_map(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self;
    if (n > 2) { int sp = a_ntmp; AV z = b_zip(n - 1, a + 1, NULL, A_NONE); A_PUSH(z); AV it = new_iter(IT_SMAP, a[0]); a_put(&((AIter *)it.o)->aux, z); a_ntmp = sp; return it; }
    AV src = a_iter(a[1]); AV it = new_iter(IT_MAP, a[0]); a_put(&((AIter *)it.o)->aux, src); return it; }
static A_CC AV b_filter(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; AV src = a_iter(a[1]); AV it = new_iter(IT_FILTER, a[0]); a_put(&((AIter *)it.o)->aux, src); return it; }
static A_CC AV b_any(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; int sp = a_ntmp; AV it = a_iter(a[0]), x; A_PUSH(it); while (a_next(it, &x)) if (a_truthy(x)) { a_ntmp = sp; return a_bool(1); } a_ntmp = sp; return a_bool(0); }
static A_CC AV b_all(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; int sp = a_ntmp; AV it = a_iter(a[0]), x; A_PUSH(it); while (a_next(it, &x)) if (!a_truthy(x)) { a_ntmp = sp; return a_bool(0); } a_ntmp = sp; return a_bool(1); }
#define U_ROUND_ID 15                                           /* U_ROUND in apsi_tensor.c */
double apsi_round_digits(double x, int64_t nd);
static A_CC AV b_round(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n && a_is(a[0], O_INST)) {                             /* a class's own __round__ (Fraction, Decimal) */
        AV f = a_getattr(a[0], "__round__");
        if (f.t != 255) return a_call(f, n > 1 ? 1 : 0, n > 1 ? &a[1] : NULL, NULL);
    }
    if (a_is_tn(a[0])) {                                        /* elementwise, as numpy: rint(x * 10^d) / 10^d */
        int d = (n < 2 || a[1].t == T_NONE) ? 0 : (int)a[1].i;
        if (!d) return a_tensor_unary(U_ROUND_ID, a[0]);
        int sp = a_ntmp; AV m = a_float(pow(10.0, (double)d));
        AV t = a_binop(OP_MUL, a[0], m); A_PUSH(t);
        AV r = a_tensor_unary(U_ROUND_ID, t); A_PUSH(r);
        r = a_binop(OP_DIV, r, m); a_ntmp = sp; return r;
    }
    if (a[0].t == T_INT || a[0].t == T_BOOL) {
        if (n < 2 || a[1].t == T_NONE || a[1].i >= 0) return a_int(a[0].i);
        if (a[1].i < -18) return a_int(0);                     /* round(1234, -2) == 1200: tens, hundreds, ties to even */
        int64_t m = 1; for (int64_t k = 0; k < -a[1].i; k++) m *= 10;
        int64_t x = a[0].i, q = x / m, r = x % m;
        if (r < 0) { r += m; q -= 1; }
        if (2 * r > m || (2 * r == m && (q & 1))) q += 1;
        return a_int(q * m);
    }
    if (a_is(a[0], O_QTY) && QTY(a[0])->tv.t == T_NONE) {      /* a quantity: its value (in SI units) rounded, the unit kept */
        double v = QTY(a[0])->v;
        return a_qty(n < 2 || a[1].t == T_NONE ? nearbyint(v) : apsi_round_digits(v, a[1].i), QTY(a[0])->dim, NULL, 1);
    }
    double x = fval(a[0]);
    if (n < 2 || a[1].t == T_NONE) { double r = nearbyint(x); return a_int((int64_t)r); }
    return a_float(apsi_round_digits(x, a[1].i));
}
/* round(x, nd) of a float, as Python: the exact decimal value rounded half to even (also called by machine code) */
double apsi_round_digits(double x, int64_t nd) {
    if (!isfinite(x)) return x;
    if (nd < 0) { if (nd < -308) return 0.0 * x; double m = pow(10.0, (double)-nd); return nearbyint(x / m) * m; }
    if (nd > 323) return x;
    char buf[400];
    snprintf(buf, sizeof buf, "%.*f", (int)nd, x);                /* exact decimal rounding, half to even */
    return strtod(buf, NULL);
}
static A_CC AV b_isinstance(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_bool(a_isinstance(a[0], a[1])); }
static A_CC AV b_ord(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    const unsigned char *s = (const unsigned char *)STR(a[0])->s; int64_t cp;
    if (s[0] < 0x80) cp = s[0]; else if (s[0] < 0xE0) cp = ((s[0] & 31) << 6) | (s[1] & 63);
    else if (s[0] < 0xF0) cp = ((s[0] & 15) << 12) | ((s[1] & 63) << 6) | (s[2] & 63);
    else cp = ((s[0] & 7) << 18) | ((s[1] & 63) << 12) | ((s[2] & 63) << 6) | (s[3] & 63);
    return a_int(cp);
}
static A_CC AV b_chr(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    int64_t c = a[0].i; char b[5]; int k = 0;
    if (c < 0x80) b[k++] = (char)c;
    else if (c < 0x800) { b[k++] = (char)(0xC0 | (c >> 6)); b[k++] = (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { b[k++] = (char)(0xE0 | (c >> 12)); b[k++] = (char)(0x80 | ((c >> 6) & 63)); b[k++] = (char)(0x80 | (c & 63)); }
    else { b[k++] = (char)(0xF0 | (c >> 18)); b[k++] = (char)(0x80 | ((c >> 12) & 63)); b[k++] = (char)(0x80 | ((c >> 6) & 63)); b[k++] = (char)(0x80 | (c & 63)); }
    return a_strn(b, k);
}
static const AUnitName *dim_names; static int n_dim_names;
void a_dim_names(const AUnitName *names, int n) { dim_names = names; n_dim_names = n; }
static A_CC AV b_type(int n, AV *a, ADict *kw, AV self) {      /* the type's name, as apsi run shows it */
    (void)n; (void)kw; (void)self;
    if (n == 3 && a_is(a[0], O_STR) && a_is(a[2], O_DICT)) {       /* type(name, bases, dict): a new class, as Python */
        int sp = a_ntmp;
        AV c = a_class(STR(a[0])->s, a[1], 0, 0, NULL); A_PUSH(c);
        ADict *d = (ADict *)a[2].o;
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) a_dict_set(((AClass *)c.o)->attrs, d->e[i].k, d->e[i].v);
        a_class_ready(c);
        a_ntmp = sp;
        return c;
    }
    AV v = a[0];
    if (a_pymode) {                                            /* Python: the type itself (int, float, str, …) */
        const char *pn = NULL;
        switch (v.t) { case T_BOOL: pn = "bool"; break; case T_INT: pn = "int"; break; case T_FLOAT: pn = "float"; break; default: break; }
        if (v.t == T_OBJ) switch (v.o->kind) { case O_STR: pn = "str"; break; case O_BIG: pn = "int"; break; case O_LIST: pn = "list"; break; case O_TUPLE: pn = "tuple"; break;
            case O_DICT: pn = "dict"; break; case O_SET: pn = "set"; break; case O_BYTES: pn = "bytes"; break; case O_BYTEARRAY: pn = "bytearray"; break; case O_COMPLEX: pn = "complex"; break;
            case O_INST: return a_obj(((AInst *)v.o)->cls); default: break; }
        if (pn) return a_global_builtin(pn);
        if (v.t == T_NONE) return a_str("NoneType");
    }
    switch (v.t) { case T_NONE: return a_str("None"); case T_BOOL: return a_str("Bool"); case T_INT: return a_str("Int"); case T_FLOAT: return a_str("Float"); default: break; }
    switch (v.o->kind) {
    case O_STR: return a_str("Str"); case O_BYTES: return a_str("bytes"); case O_BYTEARRAY: return a_str("bytearray"); case O_DEC: return a_str("Decimal"); case O_BIG: return a_str("Int"); case O_COMPLEX: case O_CTENSOR: return a_str(a_cplx_type(v)); case O_LIST: return a_str("List"); case O_TUPLE: return a_str("Tuple"); case O_DICT: return a_str("Dict");
    case O_SET: return a_str("set"); case O_RANGE: return a_str("range"); case O_FUNC: case O_BUILTIN: case O_BOUND: case O_CLASS: return a_str("Fn");
    case O_INST: if (!strcmp(((AInst *)v.o)->cls->name->s, "record")) return a_str("Record");   /* as apsi run */
        return a_obj(((AInst *)v.o)->cls->name);
    case O_QTY: {
        const int16_t *d = QTY(v)->dim; const char *dn = NULL;
        for (int i = 0; i < n_dim_names; i++) if (same_dim(dim_names[i].dim, d)) dn = dim_names[i].name;
        SB b = {0};
        if (qt(v)) {
            AV sh = a_call(a_global_builtin("shape"), 1, &QTY(v)->tv, NULL);
            sb_puts(&b, "Tensor[");
            for (int64_t i = 0; i < LIST(sh)->len; i++) { char t[32]; snprintf(t, sizeof t, i ? "x%lld" : "%lld", (long long)LIST(sh)->v[i].i); sb_puts(&b, t); }
            sb_puts(&b, ", ");
            if (dn) sb_puts(&b, dn); else { sb_puts(&b, "["); unit_string(&b, d); sb_puts(&b, "]"); }
            sb_puts(&b, "]"); return sb_done(&b);
        }
        if (dn) { free(b.p); return a_str(dn); }
        sb_puts(&b, "Quantity["); unit_string(&b, d); sb_puts(&b, "]"); return sb_done(&b); }
    case O_TENSOR: case O_NODE: {
        AV sh = a_call(a_global_builtin("shape"), 1, &v, NULL); AV dt = a_attr(v, "dtype");
        SB b = {0}; sb_puts(&b, "Tensor[");
        for (int64_t i = 0; i < LIST(sh)->len; i++) { char t[32]; snprintf(t, sizeof t, i ? "x%lld" : "%lld", (long long)LIST(sh)->v[i].i); sb_puts(&b, t); }
        sb_puts(&b, LIST(sh)->len ? ", " : ""); sb_puts(&b, STR(dt)->s); sb_puts(&b, "]"); return sb_done(&b);
    }
    default: return a_str(tname(v));
    }
}
static A_CC AV b_input(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n) { AV s = a_to_str(a[0]); fwrite(STR(s)->s, 1, (size_t)STR(s)->len, stdout); }
    fflush(stdout);                                            /* as Python: pending output is visible before reading */
    SB b = {0}; int c;
    while ((c = fgetc(stdin)) != EOF && c != '\n') { char ch = (char)c; sb_put(&b, &ch, 1); }
    return sb_done(&b);
}
static A_CC AV b_hash(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    if (a[0].t == T_INT || a[0].t == T_BOOL) {        /* as Python: the number (mod 2^61 - 1), and -1 is -2 */
        const int64_t P = (1LL << 61) - 1; int64_t x = a[0].i, r;
        if (x == INT64_MIN) r = -(int64_t)(((uint64_t)1 << 63) % (uint64_t)P); else r = x < 0 ? -((-x) % P) : x % P;
        return a_int(r == -1 ? -2 : r);
    }
    return a_int((int64_t)(a_hash(a[0]) >> 1));
}
static A_CC AV b_divmod(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; AV p[2] = {a_binop(OP_FLOORDIV, a[0], a[1]), a_binop(OP_MOD, a[0], a[1])}; return a_tuple(2, p); }
static A_CC AV b_pow(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n == 3 && a[2].t != T_NONE) {                            /* pow(b, e, m): modular, as Python */
        if ((a[0].t == T_INT || a_is(a[0], O_BIG)) && (a[1].t == T_INT || a_is(a[1], O_BIG)) && (a[2].t == T_INT || a_is(a[2], O_BIG))
            && (a[0].t != T_INT || a[1].t != T_INT || a[2].t != T_INT)) {          /* big integers: square and multiply */
            if (a_compare(OP_LT, a[1], a_int(0))) a_error("ValueError", "pow() with a negative exponent and a modulus is not supported natively");
            int sp = a_ntmp; AV m = a[2], r = a_binop(OP_MOD, a_int(1), m), b = a_binop(OP_MOD, a[0], m), e = a[1];
            A_PUSH(r); A_PUSH(b); A_PUSH(e);
            while (a_compare(OP_GT, e, a_int(0))) {
                AV bit = a_binop(OP_MOD, e, a_int(2));
                if (bit.i) { r = a_binop(OP_MOD, a_binop(OP_MUL, r, b), m); a_tmp[sp] = r; }
                e = a_binop(OP_FLOORDIV, e, a_int(2)); a_tmp[sp + 2] = e;
                if (a_compare(OP_GT, e, a_int(0))) { b = a_binop(OP_MOD, a_binop(OP_MUL, b, b), m); a_tmp[sp + 1] = b; }
            }
            a_ntmp = sp; return r;
        }
        if (a[0].t != T_INT || a[1].t != T_INT || a[2].t != T_INT) { AV p = a_binop(OP_POW, a[0], a[1]); return a_binop(OP_MOD, p, a[2]); }
        int64_t m = a[2].i, e = a[1].i; if (m == 0) a_error("ValueError", "pow() 3rd argument cannot be 0");
        if (e < 0) a_error("ValueError", "pow() with a negative exponent and a modulus is not supported natively");
        __int128 r = 1 % (m < 0 ? -(__int128)m : m), b = ((__int128)a[0].i % m + m) % m, M = m < 0 ? -(__int128)m : m;
        while (e) { if (e & 1) r = r * b % M; b = b * b % M; e >>= 1; }
        int64_t out = (int64_t)r; if (m < 0 && out) out += m; return a_int(out);
    }
    return a_binop(OP_POW, a[0], a[1]);
}
static AV inst_math(AV x, const char *nm) {          /* sin(x) of an object that has __sin__ (a measurement ...) */
    char m[32]; snprintf(m, sizeof m, "__%s__", nm);
    AV f = a_getattr(x, m);
    if (f.t == 255) a_error("TypeError", "%s() needs a number", nm);
    return a_call(f, 0, NULL, NULL);
}
#define MATH1(nm, fn) static A_CC AV b_##nm(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; if (a_is(a[0], O_INST)) return inst_math(a[0], #nm); if (a_is_tn(a[0])) return a_tensor_builtin(#nm, 1)(n, a, kw, self); if (a_is(a[0], O_QTY)) a_error("UnitError", #nm "() needs a dimensionless number"); if (!num(a[0])) a_error("TypeError", #nm "() needs a number"); double x_ = fval(a[0]), r_ = fn(x_); if (!isfinite(r_) && isfinite(x_)) fp_note(#nm, r_); return a_float(r_); }
static A_CC AV b_sqrt(int n, AV *a, ADict *kw, AV self) { if (n && a_is(a[0], O_INST)) return inst_math(a[0], "sqrt"); if (n && a_is_tn(a[0])) return a_tensor_builtin("sqrt", 1)(n, a, kw, self);
    (void)n; (void)kw; (void)self;
    if (a_is(a[0], O_QTY)) return qty_binop(OP_POW, a[0], a_float(0.5));
    if (!num(a[0])) a_error("TypeError", "sqrt() needs a number");
    double x = fval(a[0]); return a_float(x < 0 ? NAN : sqrt(x));     /* as apsi run: nan for a negative number */
}
static double mylog1p(double x) { if (x <= -1) a_error("ValueError", "math domain error"); return log1p(x); }   /* as Python's math.log1p */
/* inf or nan from a finite number: a note once per kind, in the words apsi run uses (NumPy's names), and the value */
static void fp_note(const char *fn, double r) {
    static const char *np[][2] = {{"asin", "arcsin"}, {"acos", "arccos"}, {"atan", "arctan"}, {"log2", "log"}};
    const char *name = fn;
    for (size_t i = 0; i < sizeof np / sizeof np[0]; i++) if (!strcmp(np[i][0], fn)) name = np[i][1];
    char msg[96];
    if (isnan(r)) snprintf(msg, sizeof msg, "invalid value in %s", name);
    else if (!strncmp(name, "log", 3)) snprintf(msg, sizeof msg, "divide by zero in %s", name);
    else snprintf(msg, sizeof msg, "overflow in %s", name);
    static char seen[16][96]; static int nseen;
    for (int i = 0; i < nseen; i++) if (!strcmp(seen[i], msg)) return;
    if (nseen < 16) strcpy(seen[nseen++], msg);
    fflush(stdout);
    fprintf(stderr, "apsi: note: %s \xe2\x80\x94 the result holds inf/nan; run with --fp-check to stop at the line where it happens\n", msg);
}
MATH1(sin, sin) MATH1(cos, cos) MATH1(tan, tan) MATH1(exp, exp) MATH1(log, log)
MATH1(log10, log10) MATH1(log2, log2) MATH1(atan, atan) MATH1(asin, asin) MATH1(acos, acos) MATH1(tanh, tanh)
MATH1(sinh, sinh) MATH1(cosh, cosh)

/* ---- more mathematics */
static A_CC AV b_cbrt(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; if (a_is(a[0], O_QTY)) return qty_binop(OP_POW, a[0], a_float(1.0 / 3.0)); return a_float(cbrt(fval(a[0]))); }
MATH1(erf, erf) MATH1(erfc, erfc) MATH1(expm1, expm1) MATH1(log1p, mylog1p) MATH1(lgamma, lgamma)
static A_CC AV b_gamma(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_float(tgamma(fval(a[0]))); }
static A_CC AV b_beta(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; double x = fval(a[0]), y = fval(a[1]); return a_float(exp(lgamma(x) + lgamma(y) - lgamma(x + y))); }
static A_CC AV b_factorial(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    if (a[0].t == T_INT) { if (a[0].i < 0) a_error("ValueError", "factorial() not defined for negative values"); int64_t r = 1; int64_t i = 2; for (; i <= a[0].i; i++) if (__builtin_mul_overflow(r, i, &r)) break;
        if (i > a[0].i) return a_int(r);
        AV acc = a_int(1); int sp = a_ntmp; A_PUSH(acc);                        /* beyond 64 bits: an Int of any size */
        for (int64_t j = 2; j <= a[0].i; j++) { acc = a_binop(OP_MUL, acc, a_int(j)); a_tmp[sp] = acc; }
        a_ntmp = sp; return acc; }
    return a_float(tgamma(fval(a[0]) + 1));
}
static A_CC AV b_comb(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    if (a[0].t == T_INT && a[1].t == T_INT) {
        int64_t N = a[0].i, k = a[1].i; if (k < 0 || k > N) return a_int(0); if (k > N - k) k = N - k;
        __int128 r = 1; int64_t i = 1; for (; i <= k; i++) { if (r > ((__int128)1 << 100) / (N - k + i + 1)) break; r = r * (N - k + i) / i; }
        if (i > k && r <= INT64_MAX) return a_int((int64_t)r);
        AV acc = a_int(1); int sp = a_ntmp; A_PUSH(acc);
        for (int64_t j = 1; j <= k; j++) { acc = a_binop(OP_FLOORDIV, a_binop(OP_MUL, acc, a_int(N - k + j)), a_int(j)); a_tmp[sp] = acc; }
        a_ntmp = sp; return acc;
    }
    double N = fval(a[0]), k = fval(a[1]); return a_float(exp(lgamma(N + 1) - lgamma(k + 1) - lgamma(N - k + 1)));
}

/* ---- random numbers: NumPy's Generator (PCG64 seeded by SeedSequence), bit for bit, so a program draws the same
   numbers natively as with apsi run: random() for rand, the ziggurat for randn, Lemire's method for randint and
   the masked interval draws of shuffle for permutation */
#include "apsi_zig.h"
typedef unsigned __int128 rng_u128;
typedef struct { rng_u128 state, inc; int has32; uint32_t u32; } RngState;
static RngState rng;
static int rng_ready = 0;
#define PCG_MULT (((rng_u128)0x2360ED051FC65DA4ull << 64) | 0x4385DF649FCCF645ull)
static uint32_t ss_hashmix(uint32_t v, uint32_t *hc) { v ^= *hc; *hc *= 0x931e8875u; v *= *hc; v ^= v >> 16; return v; }
static uint32_t ss_mix(uint32_t x, uint32_t y) { uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y; r ^= r >> 16; return r; }
static void rng_seed_words(const uint32_t *ent, int n) {
    uint32_t pool[4], hc = 0x43b0d7e5u;
    for (int i = 0; i < 4; i++) pool[i] = ss_hashmix(i < n ? ent[i] : 0, &hc);
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) if (a != b) pool[b] = ss_mix(pool[b], ss_hashmix(pool[a], &hc));
    for (int a = 4; a < n; a++) for (int b = 0; b < 4; b++) pool[b] = ss_mix(pool[b], ss_hashmix(ent[a], &hc));
    uint32_t w[8], hb = 0x8b51f9ddu;
    for (int i = 0; i < 8; i++) { uint32_t d = pool[i % 4] ^ hb; hb *= 0x58f38dedu; d *= hb; d ^= d >> 16; w[i] = d; }
    uint64_t u[4]; for (int i = 0; i < 4; i++) u[i] = (uint64_t)w[2 * i] | ((uint64_t)w[2 * i + 1] << 32);
    rng_u128 st = ((rng_u128)u[0] << 64) | u[1], in = ((rng_u128)u[2] << 64) | u[3];
    rng.inc = (in << 1) | 1; rng.state = 0;
    rng.state = rng.state * PCG_MULT + rng.inc; rng.state += st; rng.state = rng.state * PCG_MULT + rng.inc;
    rng.has32 = 0; rng.u32 = 0; rng_ready = 1;
}
void a_seed(uint64_t x) {
    uint32_t e[2] = {(uint32_t)x, (uint32_t)(x >> 32)};
    rng_seed_words(e, (x >> 32) ? 2 : 1);
}
uint64_t a_rand_u64(void) {
    if (!rng_ready) a_seed(0);
    rng.state = rng.state * PCG_MULT + rng.inc;
    uint64_t x = (uint64_t)(rng.state >> 64) ^ (uint64_t)rng.state; unsigned rot = (unsigned)(rng.state >> 122);
    return (x >> rot) | (x << ((64 - rot) & 63));
}
static uint32_t rand_u32(void) {
    if (!rng_ready) a_seed(0);
    if (rng.has32) { rng.has32 = 0; return rng.u32; }
    uint64_t v = a_rand_u64(); rng.has32 = 1; rng.u32 = (uint32_t)(v >> 32); return (uint32_t)v;
}
double a_rand_f(void) { return (double)(a_rand_u64() >> 11) * (1.0 / 9007199254740992.0); }
double a_rand_n(void) {
    const double R = 3.6541528853610087963519472518, IR = 1.0 / 3.6541528853610087963519472518;
    for (;;) {
        uint64_t r = a_rand_u64(); int idx = (int)(r & 0xff); r >>= 8;
        int sign = (int)(r & 1); uint64_t rabs = (r >> 1) & 0x000fffffffffffffull;
        double x = (double)rabs * zig_wi[idx];
        if (sign) x = -x;
        if (rabs < zig_ki[idx]) return x;
        if (idx == 0) {
            for (;;) {
                double xx = -IR * log1p(-a_rand_f()), yy = -log1p(-a_rand_f());
                if (yy + yy > xx * xx) return ((rabs >> 8) & 1) ? -(R + xx) : R + xx;
            }
        } else if ((zig_fi[idx - 1] - zig_fi[idx]) * a_rand_f() + zig_fi[idx] < exp(-0.5 * x * x)) return x;
    }
}
/* an integer in [lo, hi): NumPy's Generator.integers */
int64_t a_rand_int(int64_t lo, int64_t hi) {
    uint64_t rg = (uint64_t)hi - (uint64_t)lo - 1;
    if (rg == 0) return lo;
    if (rg <= 0xffffffffull) {
        if (rg == 0xffffffffull) return (int64_t)((uint64_t)lo + rand_u32());
        uint32_t ex = (uint32_t)rg + 1; uint64_t m = (uint64_t)rand_u32() * ex; uint32_t left = (uint32_t)m;
        if (left < ex) { uint32_t th = (uint32_t)(0xffffffffu - (uint32_t)rg) % ex; while (left < th) { m = (uint64_t)rand_u32() * ex; left = (uint32_t)m; } }
        return (int64_t)((uint64_t)lo + (m >> 32));
    }
    if (rg == UINT64_MAX) return (int64_t)((uint64_t)lo + a_rand_u64());
    uint64_t ex = rg + 1; rng_u128 m = (rng_u128)a_rand_u64() * ex; uint64_t left = (uint64_t)m;
    if (left < ex) { uint64_t th = (UINT64_MAX - rg) % ex; while (left < th) { m = (rng_u128)a_rand_u64() * ex; left = (uint64_t)m; } }
    return (int64_t)((uint64_t)lo + (uint64_t)(m >> 64));
}
static uint64_t rand_interval(uint64_t mx) {            /* NumPy's random_interval, used by shuffle */
    if (mx == 0) return 0;
    uint64_t mask = mx; mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
    uint64_t v;
    if (mx <= 0xffffffffull) { while ((v = (rand_u32() & mask)) > mx) {} }
    else { while ((v = (a_rand_u64() & mask)) > mx) {} }
    return v;
}
static RngState rng_saved[16]; static int rng_saved_ready[16]; static int rng_depth = 0;
static uint64_t seed_value(AV s) {
    if (s.t == T_BOOL) return (uint64_t)s.i;
    if (s.t == T_FLOAT) s = a_int((int64_t)s.f);
    if (s.t != T_INT) return 0;
    if (s.i < 0) a_error("ValueError", "expected non-negative integer");
    return (uint64_t)s.i;
}
static void seed_push(AV s) { if (rng_depth >= 16) a_error("RuntimeError", "seeds nested too deeply"); rng_saved_ready[rng_depth] = rng_ready; rng_saved[rng_depth++] = rng; a_seed(seed_value(s)); }
static void seed_pop(void) { if (rng_depth > 0) { rng_depth--; rng = rng_saved[rng_depth]; rng_ready = rng_saved_ready[rng_depth]; } }
static A_CC AV b_seed_push(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; seed_push(n ? a[0] : a_int(0)); return A_NONE; }
static A_CC AV b_seed_pop(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; seed_pop(); return A_NONE; }
/* a generator kept apart from the global stream (a DataLoader's shuffles): its state saved and put back as bytes */
static A_CC AV b_rng_get(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)a; (void)kw; (void)self;
    if (!rng_ready) a_seed(0);
    return a_bytes((const char *)&rng, (int64_t)sizeof rng);
}
static A_CC AV b_rng_put(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n < 1 || !a_is(a[0], O_BYTES) || STR(a[0])->len != (int64_t)sizeof rng) a_error("ValueError", "not a generator state");
    memcpy(&rng, STR(a[0])->s, sizeof rng); rng_ready = 1; return A_NONE;
}
static AV with_seed(AV (A_CC *f)(int, AV *, ADict *, AV), int n, AV *a, ADict *kw, AV self) {
    AV s; if (!(kw && a_dict_get(kw, a_str("seed"), &s)) || s.t == T_NONE) return f(n, a, NULL, self);
    seed_push(s); AV r = f(n, a, NULL, self); seed_pop(); return r;
}
static A_CC AV b_seed(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; a_seed(seed_value(a[0])); return A_NONE; }
AV (*a_tensor_random)(int kind, int n, AV *shape, AV lo, AV hi) = NULL;   /* set by the tensor runtime */
static AV rand_shaped(int kind, int n, AV *a, AV lo, AV hi) {
    if (!a_tensor_random) a_error("NotImplementedError", "tensors are not linked into this program");
    return a_tensor_random(kind, n, a, lo, hi);
}
static A_CC AV b_rand0(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; if (n) return rand_shaped(0, n, a, A_NONE, A_NONE); return a_float(a_rand_f()); }
static A_CC AV b_randn0(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; if (n) return rand_shaped(1, n, a, A_NONE, A_NONE); return a_float(a_rand_n()); }
static A_CC AV b_randint0(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n > 2) return rand_shaped(2, n - 2, a + 2, a[0], a[1]);
    int64_t lo = a[0].i, hi = a[1].i; if (hi <= lo) a_error("ValueError", "low >= high");          /* NumPy's words, as apsi run */
    return a_int(a_rand_int(lo, hi));
}
static A_CC AV b_permutation0(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    int64_t m = a[0].i; AList *l = new_list(m, O_LIST);
    for (int64_t i = 0; i < m; i++) l->v[i] = a_int(i);
    for (int64_t i = m - 1; i > 0; i--) { int64_t j = (int64_t)rand_interval((uint64_t)i); AV t = l->v[i]; l->v[i] = l->v[j]; l->v[j] = t; }
    return a_obj(l);
}

static A_CC AV b_rand(int n, AV *a, ADict *kw, AV self) { return with_seed(b_rand0, n, a, kw, self); }
static A_CC AV b_randn(int n, AV *a, ADict *kw, AV self) { return with_seed(b_randn0, n, a, kw, self); }
static A_CC AV b_randint(int n, AV *a, ADict *kw, AV self) { return with_seed(b_randint0, n, a, kw, self); }
static A_CC AV b_permutation(int n, AV *a, ADict *kw, AV self) { return with_seed(b_permutation0, n, a, kw, self); }
/* ---- files */
static const AEmbed *a_emb; static int a_nemb;
void a_embed_register(const AEmbed *table, int n) { a_emb = table; a_nemb = n; }
const unsigned char *a_embedded(const char *path, int64_t *size) {
    if (!a_nemb || !path) return NULL;
    char p[1024]; size_t k = 0;
    for (const char *q = path; *q && k + 1 < sizeof p; q++) p[k++] = *q == '\\' ? '/' : *q;
    p[k] = 0;
    const char *s = p;
    while (s[0] == '.' && s[1] == '/') s += 2;
    for (int i = 0; i < a_nemb; i++) {
        size_t ln = strlen(a_emb[i].name), ls = strlen(s);
        /* the name as written in the program, or a path ending in it (the program's folder put in front) */
        if (!strcmp(s, a_emb[i].name) || (ls > ln && s[ls - ln - 1] == '/' && !strcmp(s + ls - ln, a_emb[i].name))) {
            if (size) *size = a_emb[i].size;
            return a_emb[i].data;
        }
    }
    return NULL;
}
static A_CC AV b_exists(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self; const char *p = STR(a_to_str(a[0]))->s;
    if (a_embedded(p, NULL)) return a_bool(1);
    FILE *f = fopen(a_fs_path(p, 1, NULL), "rb"); if (f) fclose(f);
    return a_bool(f != NULL);
}
static A_CC AV b_read_text(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    const char *p = STR(a_to_str(a[0]))->s;
    int64_t en = 0; const unsigned char *ed = a_embedded(p, &en);   /* (built into the program: no permission asked) */
    FILE *f = ed ? NULL : fopen(a_fs_path(p, 1, NULL), "rb");
    if (!f && !ed) a_error("FileNotFoundError", "[Errno 2] No such file or directory: '%s'", p);
    SB b = {0}; char buf[65536]; size_t k;
    if (ed) sb_put(&b, (const char *)ed, en);
    else { while ((k = fread(buf, 1, sizeof buf, f)) > 0) sb_put(&b, buf, (int64_t)k); fclose(f); }
    if (b.n >= 3 && (unsigned char)b.p[0] == 0xEF && (unsigned char)b.p[1] == 0xBB && (unsigned char)b.p[2] == 0xBF) { memmove(b.p, b.p + 3, (size_t)b.n - 2); b.n -= 3; }
    {   /* text mode, as apsi run (Python) reads files: \r\n and \r become \n */
        int64_t w = 0;
        for (int64_t r = 0; r < b.n; r++) { if (b.p[r] == '\r') { b.p[w++] = '\n'; if (r + 1 < b.n && b.p[r + 1] == '\n') r++; } else b.p[w++] = b.p[r]; }
        b.n = w;
    }
    return sb_done(&b);
}
/* __at(line, col): the place the program's own code is at (an error raised by the library about that place) */
static A_CC AV b_at(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    AFrame *at = a_frame;
    while (at && frame_internal(at) && at->prev) at = at->prev;
    if (at && !frame_internal(at) && a[0].t == T_INT && a[1].t == T_INT) at->pos = (int)((a[0].i << 12) | (a[1].i < 4095 ? a[1].i : 4095));
    return A_NONE;
}
static A_CC AV b_read_bytes(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    const char *p = STR(a_to_str(a[0]))->s;
    int64_t en = 0; const unsigned char *ed = a_embedded(p, &en);   /* (built into the program: no permission asked) */
    FILE *f = ed ? NULL : fopen(a_fs_path(p, 1, NULL), "rb");
    if (!f && !ed) a_error("FileNotFoundError", "[Errno 2] No such file or directory: '%s'", p);
    if (ed) return a_bytes((const char *)ed, en);
    SB b = {0}; char buf[65536]; size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) sb_put(&b, buf, (int64_t)k);
    fclose(f);
    AV r = a_bytes(b.p ? b.p : "", b.n); free(b.p);
    return r;
}
/* open for writing; a missing parent folder is made first (as apsi run does) */
#ifdef _WIN32
#include <direct.h>
#define A_MKDIR(x) _mkdir(x)
#else
#include <sys/stat.h>
#define A_MKDIR(x) mkdir(x, 0777)
#endif
FILE *a_fopen_w(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (f) return f;
    char buf[4096]; size_t n = strlen(path); if (n >= sizeof buf) return NULL;
    memcpy(buf, path, n + 1);
    for (size_t i = 1; i < n; i++) if (buf[i] == '/' || buf[i] == '\\') { char c = buf[i]; buf[i] = 0; A_MKDIR(buf); buf[i] = c; }
    return fopen(path, mode);
}
static A_CC AV b_write_bytes(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    const char *p = STR(a_to_str(a[0]))->s, *rp = a_fs_path(p, 2, NULL); AV d = a[1]; const char *src; int64_t len; char *tmp = NULL;
    if (a_is(d, O_BYTES) || a_is(d, O_BYTEARRAY)) { AV bb = ba_bytes(d); src = STR(bb)->s; len = STR(bb)->len; }
    else if (a_is(d, O_LIST) || a_is(d, O_TUPLE)) {
        AList *l = (AList *)d.o; len = l->len; tmp = malloc((size_t)(len ? len : 1));
        for (int64_t i = 0; i < len; i++) {
            if (l->v[i].t != T_INT || l->v[i].i < 0 || l->v[i].i > 255) { free(tmp); a_error("ValueError", "write_bytes(): item %lld of the list is not an integer 0..255", (long long)i); }
            tmp[i] = (char)l->v[i].i;
        }
        src = tmp;
    } else a_error("TypeError", "write_bytes() takes bytes, a bytearray or a list of integers 0..255, not %s (use write_text for text, or encode it: s.encode())", a_tname(d));
    FILE *f = a_fopen_w(rp, "wb");
    if (!f) { free(tmp); a_error("OSError", "cannot write '%s'", p); }
    size_t w = fwrite(src, 1, (size_t)len, f); fclose(f); free(tmp);
    if ((int64_t)w != len) a_error("OSError", "cannot write '%s': the disk may be full", p);
    return a_int(len);
}
static A_CC AV b_write_text(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self;
    const char *p = STR(a_to_str(a[0]))->s; FILE *f = a_fopen_w(a_fs_path(p, 2, NULL), "wb");
    if (!f) a_error("OSError", "cannot write '%s'", p);
    AV s = a_to_str(a[1]); fwrite(STR(s)->s, 1, (size_t)STR(s)->len, f); fclose(f);
    return A_NONE;
}

/* ---- JSON */
static const char *js_item = NULL, *js_key = NULL;    /* json_str(separators=..., sort_keys=..., ensure_ascii=...) */
static int js_sort = 0, js_ascii = 0;
static int js_key_cmp(const void *x, const void *y) { const AV *a = (const AV *)x, *b = (const AV *)y; return strcmp(STR(a[0])->s, STR(b[0])->s); }
static void json_out(SB *b, AV v, int indent, int depth) {
    char t[64];
    switch (v.t) {
    case T_NONE: sb_puts(b, "null"); return;
    case T_BOOL: sb_puts(b, v.i ? "true" : "false"); return;
    case T_INT: fmt_i64(t, v.i); sb_puts(b, t); return;
    case T_FLOAT: if (isnan(v.f)) sb_puts(b, "NaN"); else if (isinf(v.f)) sb_puts(b, v.f > 0 ? "Infinity" : "-Infinity"); else { float_repr(v.f, t, sizeof t); sb_puts(b, t); } return;
    default: break;
    }
    const char *isep = js_item ? js_item : indent ? "," : ", ", *ksep = js_key ? js_key : ": ";
    #define NL() do { if (indent) { sb_puts(b, "\n"); for (int _i = 0; _i < indent * (depth + 1); _i++) sb_puts(b, " "); } } while (0)
    #define NLEND() do { if (indent) { sb_puts(b, "\n"); for (int _i = 0; _i < indent * depth; _i++) sb_puts(b, " "); } } while (0)
    switch (v.o->kind) {
    case O_STR: {
        AStr *s = STR(v); sb_put(b, "\"", 1);
        for (int64_t i = 0; i < s->len; i++) {
            {   /* a run of characters that need no escape goes in with one copy */
                int64_t j = i;
                while (j < s->len) { unsigned char c2 = (unsigned char)s->s[j]; if (c2 < 0x20 || c2 == '"' || c2 == '\\' || (c2 >= 0x80 && js_ascii)) break; j++; }
                if (j > i) { sb_put(b, s->s + i, j - i); i = j; if (i >= s->len) break; }
            }
            unsigned char ch = (unsigned char)s->s[i];
            if (ch == '"') sb_puts(b, "\\\""); else if (ch == '\\') sb_puts(b, "\\\\"); else if (ch == '\n') sb_puts(b, "\\n");
            else if (ch == '\t') sb_puts(b, "\\t"); else if (ch == '\r') sb_puts(b, "\\r");
            else if (ch == '\b') sb_puts(b, "\\b"); else if (ch == '\f') sb_puts(b, "\\f");
            else if (ch < 0x20) { snprintf(t, sizeof t, "\\u%04x", ch); sb_puts(b, t); }
            else if (ch >= 0x80 && js_ascii) {                     /* \uXXXX, with surrogate pairs past U+FFFF */
                uint32_t cp; int k = ch >= 0xF0 ? 3 : ch >= 0xE0 ? 2 : 1;
                cp = ch & (ch >= 0xF0 ? 7 : ch >= 0xE0 ? 15 : 31);
                for (int q = 0; q < k && i + 1 < s->len; q++) cp = (cp << 6) | ((unsigned char)s->s[++i] & 63);
                if (cp >= 0x10000) { cp -= 0x10000; snprintf(t, sizeof t, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 1023)); }
                else snprintf(t, sizeof t, "\\u%04x", cp);
                sb_puts(b, t);
            }
            else sb_put(b, (char *)&ch, 1);
        }
        sb_put(b, "\"", 1); return;
    }
    case O_LIST: case O_TUPLE: {
        AList *l = LIST(v); sb_puts(b, "[");
        if (!l->len) { sb_puts(b, "]"); return; }
        for (int64_t i = 0; i < l->len; i++) { if (i) sb_puts(b, isep); NL(); json_out(b, l->v[i], indent, depth + 1); }
        NLEND(); sb_puts(b, "]"); return;
    }
    case O_DICT: {
        ADict *d = DICT(v); sb_puts(b, "{");
        if (!d->len) { sb_puts(b, "}"); return; }
        int sp = a_ntmp; int64_t m = 0;
        AV kv_small[32]; AV *kv = d->len <= 16 ? kv_small : (AV *)malloc(sizeof(AV) * 2 * (size_t)d->len);
        for (int64_t i = 0; i < d->nent; i++) if (d->e[i].used) { kv[2 * m] = a_to_str(d->e[i].k); A_PUSH(kv[2 * m]); kv[2 * m + 1] = d->e[i].v; m++; }
        if (js_sort) qsort(kv, (size_t)m, 2 * sizeof(AV), js_key_cmp);
        for (int64_t i = 0; i < m; i++) {
            if (i) sb_puts(b, isep);
            NL();
            json_out(b, kv[2 * i], indent, depth + 1); sb_puts(b, ksep); json_out(b, kv[2 * i + 1], indent, depth + 1);
        }
        if (kv != kv_small) free(kv); a_ntmp = sp;
        NLEND(); sb_puts(b, "}"); return;
    }
    default: a_error("TypeError", "cannot write a %s as JSON", tname(v));
    }
    #undef NL
    #undef NLEND
}
typedef struct { const char *p; int depth; } JP;
static void jws(JP *j) { while (*j->p == ' ' || *j->p == '\n' || *j->p == '\t' || *j->p == '\r') j->p++; }
static AV json_in_(JP *j);
static AV json_in(JP *j) {                  /* nesting is bounded: hostile input gets a RecursionError, not a crash */
    if (++j->depth > 20000) a_error("RecursionError", "maximum recursion depth exceeded while decoding JSON");
    AV v = json_in_(j); j->depth--; return v;
}
static AV json_in_(JP *j) {
    jws(j);
    char c = *j->p;
    if (c == '{') {
        j->p++; int sp = a_ntmp; AV d = a_dict(); A_PUSH(d); jws(j);
        if (*j->p == '}') { j->p++; a_ntmp = sp; return d; }
        for (;;) {
            jws(j); AV k = json_in(j); A_PUSH(k); jws(j);
            if (*j->p++ != ':') a_error("ValueError", "JSON: expected ':'");
            AV v = json_in(j); a_dict_set(DICT(d), k, v); a_ntmp--;
            jws(j);
            if (*j->p == ',') { j->p++; continue; }
            if (*j->p == '}') { j->p++; break; }
            a_error("ValueError", "JSON: expected ',' or '}'");
        }
        a_ntmp = sp; return d;
    }
    if (c == '[') {
        j->p++; int sp = a_ntmp; AV l = a_list(0, NULL); A_PUSH(l); jws(j);
        if (*j->p == ']') { j->p++; a_ntmp = sp; return l; }
        for (;;) {
            AV v = json_in(j); a_list_append(LIST(l), v); jws(j);
            if (*j->p == ',') { j->p++; continue; }
            if (*j->p == ']') { j->p++; break; }
            a_error("ValueError", "JSON: expected ',' or ']'");
        }
        a_ntmp = sp; return l;
    }
    if (c == '"') {
        j->p++; SB b = {0};
        while (*j->p && *j->p != '"') {
            if (*j->p == '\\') {
                j->p++; char e = *j->p++;
                switch (e) {
                case 'n': sb_puts(&b, "\n"); break; case 't': sb_puts(&b, "\t"); break; case 'r': sb_puts(&b, "\r"); break;
                case 'b': sb_puts(&b, "\b"); break; case 'f': sb_puts(&b, "\f"); break;
                case 'u': {
                    unsigned cp = (unsigned)strtoul((char[]){j->p[0], j->p[1], j->p[2], j->p[3], 0}, NULL, 16); j->p += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && j->p[0] == '\\' && j->p[1] == 'u') { unsigned lo = (unsigned)strtoul((char[]){j->p[2], j->p[3], j->p[4], j->p[5], 0}, NULL, 16); j->p += 6; cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); }
                    AV ch = b_chr(1, (AV[]){a_int(cp)}, NULL, A_NONE); sb_put(&b, STR(ch)->s, STR(ch)->len); break;
                }
                default: sb_put(&b, &e, 1);
                }
            } else sb_put(&b, j->p++, 1);
        }
        if (*j->p != '"') a_error("ValueError", "JSON: unterminated string");
        j->p++; return sb_done(&b);
    }
    if (!strncmp(j->p, "true", 4)) { j->p += 4; return a_bool(1); }
    if (!strncmp(j->p, "false", 5)) { j->p += 5; return a_bool(0); }
    if (!strncmp(j->p, "null", 4)) { j->p += 4; return A_NONE; }
    if (!strncmp(j->p, "NaN", 3)) { j->p += 3; return a_float(NAN); }
    if (!strncmp(j->p, "Infinity", 8)) { j->p += 8; return a_float(INFINITY); }
    if (!strncmp(j->p, "-Infinity", 9)) { j->p += 9; return a_float(-INFINITY); }
    char *end; const char *s = j->p; int isf = 0;
    for (const char *q = s; *q && strchr("+-0123456789.eE", *q); q++) if (*q == '.' || *q == 'e' || *q == 'E') isf = 1;
    if (isf) { double d = strtod(s, &end); if (end == s) a_error("ValueError", "JSON: bad value"); j->p = end; return a_float(d); }
    long long i = strtoll(s, &end, 10); if (end == s) a_error("ValueError", "JSON: bad value near '%.10s'", s); j->p = end; return a_int(i);
}
static A_CC AV b_json_str(int n, AV *a, ADict *kw, AV self) {
    (void)self; AV ind = kwarg(kw, "indent", n > 1 ? a[1] : A_NONE), sep = kwarg(kw, "separators", A_NONE);
    const char *oi = js_item, *ok = js_key; int os = js_sort, oa = js_ascii;
    if ((a_is(sep, O_TUPLE) || a_is(sep, O_LIST)) && LIST(sep)->len == 2) { js_item = STR(a_to_str(LIST(sep)->v[0]))->s; js_key = STR(a_to_str(LIST(sep)->v[1]))->s; }
    js_sort = a_truthy(kwarg(kw, "sort_keys", a_bool(0))); js_ascii = a_truthy(kwarg(kw, "ensure_ascii", a_bool(0)));
    SB b = {0}; int sp = a_ntmp; A_PUSH(sep);
    json_out(&b, a[0], ind.t == T_INT ? (int)ind.i : 0, 0);
    a_ntmp = sp; js_item = oi; js_key = ok; js_sort = os; js_ascii = oa;
    return sb_done(&b);
}
static A_CC AV b_json_parse(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; JP j = {STR(a_to_str(a[0]))->s}; AV v = json_in(&j); jws(&j); if (*j.p) a_error("ValueError", "JSON: extra data"); return v; }
static A_CC AV b_load_json(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; AV t = b_read_text(1, a, NULL, self); int sp = a_ntmp; A_PUSH(t); AV r = b_json_parse(1, &t, NULL, self); a_ntmp = sp; return r; }
static A_CC AV b_save_json(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; SB b = {0}; json_out(&b, a[1], 2, 0); AV s = sb_done(&b); AV w[2] = {a[0], s}; return b_write_text(2, w, NULL, self); }

/* ---- the system */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
static int ncpu(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
#else
#include <unistd.h>
static int ncpu(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1; }
#endif
#include <time.h>
#ifdef __APPLE__
extern int _NSGetExecutablePath(char *buf, uint32_t *bufsize);     /* <mach-o/dyld.h> */
#endif
/* the running program's own file, as an absolute path: Python's __file__ of the main module in a native program */
extern char **a_argv;
AV a_exe_path(void) {
    static char buf[4096]; static int done = 0;
    if (!done) {
        done = 1; buf[0] = 0;
#ifdef _WIN32
        DWORD k = GetModuleFileNameA(NULL, buf, sizeof buf); if (k == 0 || k >= sizeof buf) buf[0] = 0;
#elif defined(__APPLE__)
        uint32_t sz = sizeof buf; char tmp[4096];
        if (!_NSGetExecutablePath(tmp, &sz) && !realpath(tmp, buf)) snprintf(buf, sizeof buf, "%s", tmp);
#else
        ssize_t k = readlink("/proc/self/exe", buf, sizeof buf - 1); buf[k > 0 ? k : 0] = 0;
#endif
#ifdef _WIN32
        if (!buf[0] && a_argv && a_argv[0]) { if (!_fullpath(buf, a_argv[0], sizeof buf)) snprintf(buf, sizeof buf, "%s", a_argv[0]); }
#else
        if (!buf[0] && a_argv && a_argv[0]) { if (!realpath(a_argv[0], buf)) snprintf(buf, sizeof buf, "%s", a_argv[0]); }
#endif
    }
    return a_str(buf);
}
static A_CC AV b_cpu_threads(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; return a_int(ncpu()); }
static A_CC AV b_clock(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)a; (void)kw; (void)self;
    struct timespec ts; timespec_get(&ts, TIME_UTC); static const int16_t sec[7] = {0, 0, 60, 0, 0, 0, 0};
    return a_qty((double)ts.tv_sec + ts.tv_nsec * 1e-9, sec, NULL, 1.0);       /* seconds, as in apsi run */
}
/* getenv, and on Windows the process's own variables too: a value set by the program (setenv, os.environ[...]) may
   live in another C runtime's copy than the one this getenv reads */
static const char *env_get(const char *k) {
    const char *v = getenv(k);
#ifdef _WIN32
    if (!v) {
        static _Thread_local char buf[32768];
        DWORD r = GetEnvironmentVariableA(k, buf, (DWORD)sizeof buf);
        if (r > 0 && r < sizeof buf) v = buf;
    }
#endif
    return v;
}
static A_CC AV b_getenv(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; const char *v = env_get(STR(a_to_str(a[0]))->s);
    if (strncmp(STR(a_to_str(a[0]))->s, "APSI_", 5)) a_env_check(STR(a_to_str(a[0]))->s);
    return v ? a_str(v) : (n > 1 ? a[1] : A_NONE); }
static A_CC AV b_getenv_lib(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; const char *v = env_get(STR(a_to_str(a[0]))->s); return v ? a_str(v) : (n > 1 ? a[1] : A_NONE); }
static A_CC AV b_program_dir(int n, AV *a, ADict *kw, AV self) {      /* the folder of the program's source file */
    (void)n; (void)a; (void)kw; (void)self;
    const char *f = a_file; const char *cut = NULL;
    for (const char *p = f; *p; p++) if (*p == '/' || *p == '\\') cut = p;
    if (!cut) return a_str(".");
    return a_strn(f, (int64_t)(cut - f));
}
static A_CC AV b_with_unit_of(int n, AV *a, ADict *kw, AV self) {      /* val with q's unit (the unit it shows, too) */
    (void)n; (void)kw; (void)self; if (n < 2 || !a_is(a[1], O_QTY)) return a[0];
    AQty *q = (AQty *)a[1].o; AV r = a_qty_make(qval(a[0]), q->dim);
    if (a_is(r, O_QTY)) { if (((AQty *)r.o)->dtext) a_drop(a_obj(((AQty *)r.o)->dtext)); ((AQty *)r.o)->dtext = q->dtext; if (q->dtext) a_own(a_obj(q->dtext)); ((AQty *)r.o)->dscale = q->dscale; }
    return r;
}
static A_CC AV b_qty_dim(int n, AV *a, ADict *kw, AV self) {          /* val with the dimension of like (SI display) */
    (void)kw; (void)self; if (n < 2 || !a_is(a[1], O_QTY)) return a[0];
    return a_qty_make(qval(a[0]), ((AQty *)a[1].o)->dim);
}
static A_CC AV b_unit_one(int n, AV *a, ADict *kw, AV self) {          /* 1 in the SI unit of a quantity */
    (void)kw; (void)self; if (!n || !a_is(a[0], O_QTY)) return a_float(1.0);
    return a_qty_make(a_float(1.0), ((AQty *)a[0].o)->dim);
}
static A_CC AV b_slice_new(int n, AV *a, ADict *kw, AV self) {       /* slice(stop) / slice(start, stop[, step]) */
    (void)kw; (void)self;
    if (n == 1) return a_slice(A_NONE, a[0], A_NONE);
    return a_slice(n > 0 ? a[0] : A_NONE, n > 1 ? a[1] : A_NONE, n > 2 ? a[2] : A_NONE);
}
static A_CC AV b_permissions(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; return a_permissions(); }
void a_policy_drop(const char *name);
static A_CC AV b_drop_permissions(int n, AV *a, ADict *kw, AV self) {   /* give up permissions for the rest of the run */
    (void)kw; (void)self;
    static const char *known[] = {"read", "write", "net", "env", "python", "ffi", "all"};
    for (int i = 0; i < n; i++) {
        const char *nm = STR(a_to_str(a[i]))->s; int ok = 0;
        for (size_t k = 0; k < sizeof known / sizeof *known; k++) ok |= !strcmp(nm, known[k]);
        if (!ok) {
            const char *h = NULL; int bd = 1 << 30;
            for (size_t k = 0; k < sizeof known / sizeof *known; k++) consider(nm, known[k], &h, &bd);
            a_error("ValueError", "drop_permissions: unknown permission '%s' (use one of read, write, net, env, python, ffi, all)%s%s%s", nm,
                    h ? " (did you mean '" : "", h ? h : "", h ? "'?)" : "");
        }
        a_policy_drop(nm);
    }
    return a_permissions();
}
static A_CC AV b_write_out(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; for (int i = 0; i < n; i++) { AV s = a_to_str(a[i]); fwrite(STR(s)->s, 1, (size_t)STR(s)->len, stdout); } return A_NONE; }
static A_CC AV b_write_err(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; fflush(stdout); for (int i = 0; i < n; i++) { AV s = a_to_str(a[i]); fwrite(STR(s)->s, 1, (size_t)STR(s)->len, stderr); } return A_NONE; }
static A_CC AV b_flush_out(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; fflush(stdout); return A_NONE; }
static A_CC AV b_isnan(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("isnan", 1)(n, a, kw, self); (void)n; (void)kw; (void)self; return a_bool(a[0].t == T_FLOAT && isnan(a[0].f)); }
static A_CC AV b_isfinite(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("isfinite", 1)(n, a, kw, self); (void)n; (void)kw; (void)self; return a_bool(a[0].t != T_FLOAT || isfinite(a[0].f)); }
/* hex / oct / bin of an integer beyond 64 bits: chunks of digits by repeated division */
static AV big_radix(AV v, int base, const char *prefix) {
    int neg = a_compare(OP_LT, v, a_int(0)); int sp = a_ntmp;
    AV x = neg ? a_unop(OP_NEG, v) : v; A_PUSH(x);
    int per = base == 16 ? 15 : base == 8 ? 20 : 60; int64_t chunk = 1; for (int i = 0; i < per; i++) chunk *= base;
    char *digs = NULL; size_t nd = 0, cap = 0;
    while (a_compare(OP_GT, x, a_int(0))) {
        AV r = a_binop(OP_MOD, x, a_int(chunk)); int64_t q = r.i;
        x = a_binop(OP_FLOORDIV, x, a_int(chunk)); a_tmp[sp] = x;
        int last = !a_compare(OP_GT, x, a_int(0));
        for (int i = 0; i < per; i++) {
            if (last && q == 0 && i > 0) break;
            if (nd + 1 >= cap) { cap = cap ? cap * 2 : 64; digs = (char *)realloc(digs, cap); }
            digs[nd++] = "0123456789abcdef"[q % base]; q /= base;
        }
    }
    SB b = {0}; if (neg) sb_puts(&b, "-"); sb_puts(&b, prefix);
    if (!nd) sb_puts(&b, "0");
    for (size_t i = nd; i > 0; i--) sb_put(&b, &digs[i - 1], 1);
    free(digs); a_ntmp = sp; return sb_done(&b);
}
static A_CC AV b_hex(int n, AV *a, ADict *kw, AV self) {
    if (a_is(a[0], O_BIG)) return big_radix(a[0], 16, "0x"); (void)n; (void)kw; (void)self; char t[40]; long long v = a[0].i; snprintf(t, sizeof t, "%s0x%llx", v < 0 ? "-" : "", v < 0 ? -v : v); return a_str(t); }
static A_CC AV b_oct(int n, AV *a, ADict *kw, AV self) {
    if (a_is(a[0], O_BIG)) return big_radix(a[0], 8, "0o"); (void)n; (void)kw; (void)self; char t[40]; long long v = a[0].i; snprintf(t, sizeof t, "%s0o%llo", v < 0 ? "-" : "", v < 0 ? -v : v); return a_str(t); }
static A_CC AV b_bin(int n, AV *a, ADict *kw, AV self) {
    if (a_is(a[0], O_BIG)) return big_radix(a[0], 2, "0b"); (void)n; (void)kw; (void)self; AV s = a_format(a_int(a[0].i < 0 ? -a[0].i : a[0].i), "b"); SB b = {0}; sb_puts(&b, a[0].i < 0 ? "-0b" : "0b"); sb_put(&b, STR(s)->s, STR(s)->len); return sb_done(&b); }
static A_CC AV b_callable(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_bool(a[0].t == T_OBJ && (a[0].o->kind == O_FUNC || a[0].o->kind == O_BUILTIN || a[0].o->kind == O_BOUND || a[0].o->kind == O_CLASS)); }
static int exc_is_attr_error(AV e) {
    if (!a_is(e, O_INST)) return 0;
    A_EACH_CLASS(c, ((AInst *)e.o)->cls) if (!strcmp(c->name->s, "AttributeError")) return 1;
    return 0;
}
/* getattr(o, name[, default]) and hasattr: as o.name, the class's __getattr__ included (an AttributeError from it:
   the default, or false) */
static AV getattr_or_missing(AV o, const char *name) {
    AV v = a_getattr(o, name);
    if (v.t != 255 || !a_is(o, O_INST) || !strcmp(name, "__getattr__")) return v;
    AV f = inst_method(o, "__getattr__");
    if (f.t == 255) return v;
    AV k = a_str(name); AHandler h;
    if (!A_TRY(h)) { v = a_call(f, 1, &k, NULL); a_handler = h.prev; return v; }
    if (exc_is_attr_error(a_exc)) { AV miss; miss.tw = 255; miss.i = 0; return miss; }
    a_raise(a_exc);
}
static A_CC AV b_getattr(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; AV v = getattr_or_missing(a[0], STR(a_to_str(a[1]))->s); if (v.t == 255) { if (n > 2) return a[2]; a_error("AttributeError", "'%s' object has no attribute '%s'", tname(a[0]), STR(a[1])->s); } return v; }
static A_CC AV b_hasattr(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_bool(getattr_or_missing(a[0], STR(a_to_str(a[1]))->s).t != 255); }
static A_CC AV b_setattr(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; a_setattr(a[0], STR(a_to_str(a[1]))->s, a[2]); return A_NONE; }
static A_CC AV b_iter(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_iter(a[0]); }
static A_CC AV b_next(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self; AV v;
    if (n < 1) a_error("TypeError", "next expected at least 1 argument, got 0");
    if (a_is(a[0], O_INST)) {                    /* an object with __next__ (StopIteration: the default, if given) */
        AV f = a_getattr(a[0], "__next__");
        if (f.t == 255) a_error("TypeError", "'%s' object is not an iterator", tname(a[0]));
        if (n < 2) return a_call(f, 0, NULL, NULL);
        AHandler h;
        if (!A_TRY(h)) { v = a_call(f, 0, NULL, NULL); a_handler = h.prev; return v; }
        if (a_exc_matches(a_exc, a_exc_classes[14])) return a[1];            /* StopIteration: the default */
        a_raise(a_exc);
    }
    if (!(a_is(a[0], O_ITER) || a_is(a[0], O_GEN))) a_error("TypeError", "'%s' object is not an iterator", tname(a[0]));
    if (a_next(a[0], &v)) return v;
    if (n > 1) return a[1];
    a_error("StopIteration", "");
}
static A_CC AV b_set_recursion_limit(int n, AV *a, ADict *kw, AV self) { (void)n; (void)a; (void)kw; (void)self; return A_NONE; }
static A_CC AV b_identity(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; if (n == 1 && !kw && !(a[0].t == T_OBJ && a[0].o->kind == O_STR)) return a[0];
    return a_builtin("decorator", b_identity, A_NONE); }   /* @native("fast"): the decorator itself */
static A_CC AV b_cload_dyn(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_cload(STR(a_to_str(a[0]))->s); }
static A_CC AV b_si_magnitude(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return qval(a[0]); }
static A_CC AV b_to_plain(int n, AV *a, ADict *kw, AV self) {     /* a dimensionless value (or a quantity's SI magnitude) as a number */
    (void)n; (void)kw; (void)self; AV v = qval(a[0]);
    if (a_is_tn(v)) return a_float(a_tensor_float(v));
    return v;
}
static A_CC AV b_max_abs(int n, AV *a, ADict *kw, AV self) {
    (void)n; (void)kw; (void)self; AV v = qval(a[0]);
    if (a_is_tn(v)) { AV ab = a_tensor_unary(1 /* U_ABS */, v); int sp = a_ntmp; A_PUSH(ab); AV r = a_call(a_global_builtin("max"), 1, &ab, NULL); a_ntmp = sp; return r; }
    double x = v.t == T_FLOAT ? v.f : (double)v.i; return a_float(fabs(x));
}
static A_CC AV b_error(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; a_raise(n ? a_to_str(a[0]) : a_str("error")); }

static A_CC AV b_floor(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("floor", 1)(n, a, kw, self); (void)n; (void)kw; (void)self; if (a[0].t == T_INT) return a[0]; return a_int((int64_t)floor(fval(a[0]))); }
static A_CC AV b_ceil(int n, AV *a, ADict *kw, AV self) { if (n && a_is_tn(a[0])) return a_tensor_builtin("ceil", 1)(n, a, kw, self); (void)n; (void)kw; (void)self; if (a[0].t == T_INT) return a[0]; return a_int((int64_t)ceil(fval(a[0]))); }
static A_CC AV b_atan2(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_float(atan2(fval(a[0]), fval(a[1]))); }
static A_CC AV b_hypot(int n, AV *a, ADict *kw, AV self) { (void)n; (void)kw; (void)self; return a_float(hypot(fval(a[0]), fval(a[1]))); }
static A_CC AV b_exit(int n, AV *a, ADict *kw, AV self) { (void)kw; (void)self; fflush(stdout); exit(n ? (int)a[0].i : 0); }

typedef struct { const char *name; ABuiltinFn fn; } BEnt;
static const BEnt a_builtins[] = {
    {"print", b_print}, {"len", b_len}, {"range", b_range}, {"str", b_str}, {"bytes", b_bytes}, {"bytearray", b_bytearray}, {"complex", b_complex}, {"__bytes_fromhex", b_bytes_fromhex}, {"repr", b_repr}, {"int", b_int},
    {"float", b_float}, {"bool", b_bool}, {"list", b_list}, {"tuple", b_tuple}, {"dict", b_dict}, {"set", b_set},
    {"abs", b_abs}, {"min", b_min}, {"max", b_max}, {"sum", b_sum}, {"sorted", b_sorted}, {"reversed", b_reversed},
    {"enumerate", b_enumerate}, {"zip", b_zip}, {"map", b_map}, {"filter", b_filter}, {"any", b_any}, {"all", b_all},
    {"round", b_round}, {"isinstance", b_isinstance}, {"ord", b_ord}, {"chr", b_chr}, {"type", b_type},
    {"input", b_input}, {"hash", b_hash}, {"divmod", b_divmod}, {"pow", b_pow}, {"sqrt", b_sqrt}, {"sin", b_sin},
    {"cos", b_cos}, {"tan", b_tan}, {"exp", b_exp}, {"log", b_log}, {"log10", b_log10}, {"log2", b_log2},
    {"atan", b_atan}, {"asin", b_asin}, {"acos", b_acos}, {"tanh", b_tanh}, {"sinh", b_sinh}, {"cosh", b_cosh},
    {"floor", b_floor}, {"ceil", b_ceil}, {"atan2", b_atan2}, {"hypot", b_hypot}, {"exit", b_exit},
    {"cbrt", b_cbrt}, {"erf", b_erf}, {"erfc", b_erfc}, {"expm1", b_expm1}, {"log1p", b_log1p}, {"lgamma", b_lgamma},
    {"gamma", b_gamma}, {"beta", b_beta}, {"factorial", b_factorial}, {"comb", b_comb}, {"seed", b_seed},
    {"rand", b_rand}, {"randn", b_randn}, {"randint", b_randint}, {"permutation", b_permutation}, {"seed_push", b_seed_push}, {"seed_pop", b_seed_pop}, {"__rng_get", b_rng_get}, {"__rng_put", b_rng_put},
    {"exists", b_exists}, {"read_text", b_read_text}, {"write_text", b_write_text}, {"read_bytes", b_read_bytes}, {"__at", b_at}, {"write_bytes", b_write_bytes}, {"json_str", b_json_str},
    {"json_parse", b_json_parse}, {"__unit_str", b_unit_str}, {"load_json", b_load_json}, {"save_json", b_save_json},
    {"cpu_threads", b_cpu_threads}, {"clock", b_clock}, {"getenv", b_getenv}, {"__getenv", b_getenv_lib}, {"__program_dir", b_program_dir}, {"__unit_one", b_unit_one}, {"__dim_strs", b_dim_strs}, {"__unit_from_text", b_unit_from_text}, {"__with_dims", b_with_dims}, {"__with_unit_of", b_with_unit_of}, {"__qty_dim", b_qty_dim}, {"permissions", b_permissions}, {"drop_permissions", b_drop_permissions}, {"slice", b_slice_new}, {"write_out", b_write_out},
    {"write_err", b_write_err}, {"flush_out", b_flush_out}, {"isnan", b_isnan}, {"isfinite", b_isfinite},
    {"hex", b_hex}, {"oct", b_oct}, {"bin", b_bin}, {"callable", b_callable}, {"getattr", b_getattr},
    {"hasattr", b_hasattr}, {"setattr", b_setattr}, {"iter", b_iter}, {"next", b_next},
    {"set_recursion_limit", b_set_recursion_limit}, {"error", b_error},
    {"si_magnitude", b_si_magnitude}, {"to_plain", b_to_plain}, {"max_abs", b_max_abs},
    {"native", b_identity}, {"gpu", b_identity},
    {NULL, NULL}};

/* `...` in an index: one static slice object, outside the collected heap */
static ASlice ellipsis_obj;
AV a_ellipsis(void) {
    if (ellipsis_obj.h.kind != O_SLICE) { ellipsis_obj.h.kind = O_SLICE; ellipsis_obj.h.mark = 1; ellipsis_obj.lo = A_NONE; ellipsis_obj.hi = A_NONE; ellipsis_obj.step = A_NONE; }
    return a_obj(&ellipsis_obj);
}
void a_class_ready(AV cls) {                  /* class C(Base): Base's __init_subclass__(C), if it has one */
    if (!a_is(cls, O_CLASS)) return;
    AClass *c = (AClass *)cls.o; AV k = a_intern("__init_subclass__"), f;
    for (AClass **q = c->mro + 1; *q; q++) if (a_dict_get((*q)->attrs, k, &f)) {
        if (descr_kind(f) == 2) f = descr_field(f, "f");                    /* (written as a classmethod) */
        if (a_is(f, O_FUNC)) a_call(f, 1, &cls, NULL); else if (f.t != T_NONE) a_call(f, 1, &cls, NULL);
        return;
    }
}
static A_CC AV b_object_new(int n, AV *a, ADict *kw, AV self) {
    (void)kw; (void)self;
    if (n < 1 || !a_is(a[0], O_CLASS)) a_error("TypeError", "object.__new__(X): X is not a type object");
    AV o = new_inst((AClass *)a[0].o);
    if (((AClass *)a[0].o)->bkind == O_TUPLE && n >= 2) {   /* tuple.__new__(C, items): class C(tuple)'s items */
        int sp = a_ntmp; A_PUSH(o);
        AV l = a_list_of(a[1]); A_PUSH(l);
        AV t = a_tuple(LIST(l)->len, LIST(l)->v); A_PUSH(t);
        a_dict_set(((AInst *)o.o)->attrs, a_intern("\001base"), t);
        a_ntmp = sp;
    }
    return o;
}
static AV global_builtin_slow(const char *name);
AV a_global_builtin(const char *name) {       /* type(x) asks for its class by name at every call: remembered */
    static struct { const char *p; char *key; AV v; } memo[256];
    unsigned k = (unsigned)(((uintptr_t)name >> 3) * 0x9e3779b97f4a7c15ull >> 56);
    if (memo[k].p == name && !strcmp(memo[k].key, name)) return memo[k].v;
    AV v = global_builtin_slow(name);
    if ((uint8_t)v.tw != 255) {
        a_own(v);
        if (memo[k].key) { a_drop(memo[k].v); free(memo[k].key); }
        memo[k].p = name; memo[k].key = strdup(name); memo[k].v = v;
    }
    return v;
}
static AV global_builtin_slow(const char *name) {
    if (!strcmp(name, "object")) return a_object_cls;
    for (int i = 0; i < A_NEXC; i++) if (!strcmp(a_exc_names[i], name)) return a_exc_classes[i];
    if (!strcmp(name, "Error")) return a_exc_classes[31];
    if (!strcmp(name, "IOError") || !strcmp(name, "EnvironmentError")) return a_exc_classes[17];
    if (!strcmp(name, "pi")) return a_float(3.141592653589793);
    if (!strcmp(name, "Ellipsis")) return a_ellipsis();
    if (!strcmp(name, "tau")) return a_float(6.283185307179586);
    /* the storage formats are named as in apsi run (use precision reads the name); a tensor stores them as
       float32 / int64 */
    static const char *dtypes[][2] = {{"f64", "f64"}, {"fp64", "fp64"}, {"f32", "f32"}, {"fp32", "fp32"},
        {"f16", "f16"}, {"fp16", "fp16"}, {"bf16", "bf16"}, {"i64", "i64"}, {"i32", "i32"}, {"int8", "int8"},
        {"uint8", "uint8"}, {"int4", "int4"}};
    for (size_t i = 0; i < sizeof dtypes / sizeof *dtypes; i++) if (!strcmp(name, dtypes[i][0])) return a_str(dtypes[i][1]);
    static const char *ctypes_[] = {"ptr_f64", "ptr_f32", "ptr_i64", "ptr_i32", "ptr_u8", "ptr_void", "void", "cstr", "u8", "u16", "u32", "u64", "i8", "i16"};
    for (size_t i = 0; i < sizeof ctypes_ / sizeof *ctypes_; i++) if (!strcmp(name, ctypes_[i])) return a_str(ctypes_[i]);
    if (!strcmp(name, "cload")) return a_builtin("cload", b_cload_dyn, A_NONE);
    if (!strcmp(name, "e")) return a_float(2.718281828459045);
    if (!strcmp(name, "inf")) return a_float(INFINITY);
    if (!strcmp(name, "nan")) return a_float(NAN);
    for (const BEnt *b = a_builtins; b->name; b++) if (!strcmp(b->name, name)) return a_builtin(b->name, b->fn, A_NONE);
    ABuiltinFn tf = a_tensor_builtin(name, 0);
    if (tf) return a_builtin(name, tf, A_NONE);
    AV v; v.tw = 255; v.i = 0; return v;
}

static A_CC AV exc_init_code(AFunc *f, int n, AV *args, ADict *kw) {
    (void)f; (void)kw;
    AInst *s = (AInst *)args[0].o;
    AV m = n > 1 ? a_to_str(args[1]) : a_str("");
    int sp = a_ntmp; A_PUSH(m);
    a_dict_set(s->attrs, a_str("args"), a_tuple(n - 1, args + 1));
    a_dict_set(s->attrs, a_str("message"), m);
    a_dict_set(s->attrs, a_str("kind"), a_obj(exc_kind(s->cls)));
    a_ntmp = sp;
    return A_NONE;
}
int a_argc = 0; char **a_argv = NULL;
/* ---- permissions, as apsi run grants them: files by default; --allow-net / --allow-env / --allow-ffi / --allow-all
   on the command line (or given to apsi build --native) for the rest. The flags are not passed on to args(). */
int a_perm = A_PERM_FS | A_PERM_NET;      /* files and the internet, as the default profile */
static const char *perm_names[] = {"fs", "net", "env", "ffi", "python"};
static int perm_flag(const char *f) {
    static const struct { const char *name; int bits; } m[] = {
        {"--allow-read", A_PERM_FS}, {"--allow-write", A_PERM_FS}, {"--allow-net", A_PERM_NET | A_PERM_LAN}, {"--allow-env", A_PERM_ENV},
        {"--allow-ffi", A_PERM_FFI}, {"--allow-python", 0}, {"--allow-all", A_PERM_ALL | A_PERM_LAN}, {"--trust", 0}};
    for (size_t i = 0; i < sizeof m / sizeof m[0]; i++) {
        size_t k = strlen(m[i].name);
        if (!strncmp(f, m[i].name, k) && (f[k] == 0 || f[k] == '=')) return m[i].bits | 0x100;
    }
    if (!strcmp(f, "--sandbox")) return 0x200;
    return 0;
}
void a_need(int bit, const char *what) {
    if (a_perm & bit) return;
    const char *name = "fs"; for (int i = 0; i < 5; i++) if (bit == (1 << i)) name = perm_names[i];
    a_error("PermissionError", "%s needs permission '%s'; run with --allow-%s or --allow-all; or lift it for every run: apsi security unlock %s", what, name, name, name);
}
int a_policy_python(void);
AV a_permissions(void) {                                     /* sorted, as apsi run gives them */
    AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l);
    if (a_perm & A_PERM_ENV) a_list_append((AList *)l.o, a_str("env"));
    if (a_perm & A_PERM_FFI) a_list_append((AList *)l.o, a_str("ffi"));
    if (a_perm & A_PERM_FS) a_list_append((AList *)l.o, a_str("fs"));
    if (a_perm & A_PERM_NET) a_list_append((AList *)l.o, a_str("net"));
    if (a_policy_python()) a_list_append((AList *)l.o, a_str("python"));
    a_ntmp = sp; return l;
}
/* ---- deep recursion: a RuntimeError, as apsi run gives, instead of a crash when the stack runs out */
char *a_stack_lo = NULL;
static char *overflow_lo = NULL;
void a_stack_overflow(void) {
    overflow_lo = a_stack_lo; a_stack_lo = NULL;     /* the last MB is room to build and report the error */
    a_error("RecursionError", "maximum recursion depth exceeded");
}
void a_stack_rearm(char *p) {             /* the error was caught and the stack unwound: watch again */
    if (overflow_lo && p > overflow_lo + ((size_t)4 << 20)) { a_stack_lo = overflow_lo; overflow_lo = NULL; }
}
static void stack_init(void) {
    char here; size_t room = (size_t)256 << 20;               /* the main thread: 256 MB (the linker reserves it on Windows) */
#ifndef _WIN32
    struct rlimit rl;
    if (!getrlimit(RLIMIT_STACK, &rl)) {
        rlim_t want = (rlim_t)1 << 28;        /* 256 MB, as on Windows: millions of calls deep, then a RecursionError */
        if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < want) {
            rlim_t to = rl.rlim_max == RLIM_INFINITY || rl.rlim_max > want ? want : rl.rlim_max;
            if (to > rl.rlim_cur) { rl.rlim_cur = to; setrlimit(RLIMIT_STACK, &rl); getrlimit(RLIMIT_STACK, &rl); }
        }
        room = rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur > ((rlim_t)1 << 28) ? ((size_t)1 << 28) : (size_t)rl.rlim_cur;
    }
#endif
#ifdef _WIN32
    /* the reserved stack starts at the allocation base of the region `here` sits in (works with any Windows SDK,
       unlike GetCurrentThreadStackLimits, which older MinGW headers hide) */
    MEMORY_BASIC_INFORMATION mbi;
    if (VirtualQuery(&here, &mbi, sizeof mbi) && mbi.AllocationBase) {
        a_stack_lo = (char *)mbi.AllocationBase + ((size_t)1 << 20); (void)room; return;
    }
#endif
    a_stack_lo = &here - (room - ((size_t)1 << 20));
}
#ifdef _WIN32
/* a crash (access violation and the like) ends the program with a line on stderr and exit code 3: no Windows
   error box or debugger prompt that would stop a test run until someone clicks it */
static LONG WINAPI a_crash_filter(EXCEPTION_POINTERS *ep) {
    HMODULE self = GetModuleHandleA(NULL);
    void *at = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : NULL;
    fprintf(stderr, "apsi: the program crashed (Windows exception 0x%08lx at program+0x%llx); please report it with "
            "the program\n", ep && ep->ExceptionRecord ? (unsigned long)ep->ExceptionRecord->ExceptionCode : 0UL,
            (unsigned long long)((char *)at - (char *)self));
    fflush(stderr);
    _exit(3);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif
void a_gc_config(void);
extern uintptr_t apsi_native_stack_floor;
int apsi_native_off;
void a_init(int argc, char **argv) {
    a_gc_config();
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    SetUnhandledExceptionFilter(a_crash_filter);
#endif
    {   /* APSI_UNBUFFERED=1 (or PYTHONUNBUFFERED, as python -u): every print reaches a log file at once, so a run that
           is stopped or hangs still shows how far it got */
        const char *u = getenv("APSI_UNBUFFERED"); if (!u || !*u) u = getenv("PYTHONUNBUFFERED");
        if (u && *u && strcmp(u, "0")) { setvbuf(stdout, NULL, _IONBF, 0); setvbuf(stderr, NULL, _IONBF, 0); }
    }
    stack_init();
    /* machine code's recursion stops 2 MB above where the ordinary code's does: the ordinary body then runs the
       call and reports the depth */
    if (a_stack_lo) apsi_native_stack_floor = (uintptr_t)a_stack_lo + ((uintptr_t)2 << 20);
    a_policy_init();
    int keep = 1;
    for (int i = 1; i < argc; i++) {
        if (a_policy_on()) { argv[keep++] = argv[i]; continue; }   /* apsi run's policy: every argument is the program's */
        int f = strcmp(argv[i], "--") ? perm_flag(argv[i]) : 0;
        if (f & 0x200) { a_perm = 0; continue; }
        if (f & 0x100) { a_perm |= f & 0xff; continue; }
        argv[keep++] = argv[i];
    }
    argc = keep;
    a_argc = argc; a_argv = argv;
    a_exc = A_NONE;
    for (int i = 0; i < A_NEXC; i++) {
        AV base = a_exc_base[i] >= 0 ? a_exc_classes[a_exc_base[i]] : A_NONE;
        a_exc_classes[i] = a_class(a_exc_names[i], base, 0, 0, NULL);
    }
    a_tensor_init();
    a_dict_set(((AClass *)a_exc_classes[0].o)->attrs, a_str("__init__"), a_func("BaseException.__init__", exc_init_code, 0, 0));
    a_object_cls = a_class("object", A_NONE, 0, 0, NULL);
    a_dict_set(((AClass *)a_object_cls.o)->attrs, a_str("__new__"), a_builtin("__new__", b_object_new, A_NONE));
}

/* =================================================================== helpers the compiler calls */
AV a_attrk(AV o, AV key) {
    if (a_is(o, O_INST)) {
        AInst *s = (AInst *)o.o; AV v;
        if (a_dict_get(s->attrs, key, &v)) { if (!a_is(v, O_INST) || !descr_kind(v)) return v; return a_attr(o, STR(key)->s); }
        A_EACH_CLASS(c, s->cls) if (a_dict_get(c->attrs, key, &v)) { if (a_is(v, O_INST) && descr_kind(v)) return a_attr(o, STR(key)->s); return a_is(v, O_FUNC) ? a_bound(o, v) : v; }
    }
    return a_attr(o, STR(key)->s);
}
static AV method_of(AV o, const char *name);
static ABuiltinFn *mo_out;
static ABuiltinFn method_fn(AV o, const char *name) { ABuiltinFn f = NULL; mo_out = &f; method_of(o, name); mo_out = NULL; return f; }
/* o.key(args): a function found on o's class is called with o first; a list / str / dict ... method is called on o
   directly (the C function found once per call site's name); anything else as o.key, then called */
AV a_callattr_any(AV o, AV key, int n, AV *args, ADict *kw) {
    if (o.t == T_OBJ) {
        uint8_t kd = o.o->kind;
        if (kd == O_LIST || kd == O_STR || kd == O_DICT || kd == O_SET || kd == O_TUPLE || kd == O_BYTES || kd == O_BYTEARRAY) {
            static struct { AObj *key; uint8_t kind; ABuiltinFn fn; } memo[256];
            unsigned h = (unsigned)((((uintptr_t)key.o) >> 4) ^ kd) & 255;
            ABuiltinFn fn = NULL;
            if (memo[h].key == key.o && memo[h].kind == kd) fn = memo[h].fn;           /* names are program constants */
            else if ((fn = method_fn(o, STR(key)->s)) != NULL) { memo[h].key = key.o; memo[h].kind = kd; memo[h].fn = fn; }
            if (fn) return fn(n, args, kw, o);
        }
    }
    if (a_is(o, O_INST)) {
        AInst *s = (AInst *)o.o; AV v;
        if (!a_dict_get(s->attrs, key, &v)) {
            /* the class's method for this name, remembered (until some class's attributes change): the classes
               above it are not searched again at every call */
            static struct { AClass *c; AObj *k; uint64_t ep; AV f; } mc[1024];
            unsigned h = (unsigned)((((uintptr_t)s->cls >> 4) ^ ((uintptr_t)key.o >> 3) * 0x9e3779b97f4a7c15ull) >> 54);
            if (mc[h].c == s->cls && key.t == T_OBJ && mc[h].k == key.o && mc[h].ep == a_cls_epoch) v = mc[h].f;
            else {
                v.tw = 255; v.i = 0;
                A_EACH_CLASS(c, s->cls) if (a_dict_get(c->attrs, key, &v)) break;
                if (a_is(v, O_FUNC) && key.t == T_OBJ) { mc[h].c = s->cls; mc[h].k = key.o; mc[h].ep = a_cls_epoch; mc[h].f = v; }
            }
            if (a_is(v, O_FUNC)) {
                AV buf[n + 1]; buf[0] = o;
                for (int i = 0; i < n; i++) buf[i + 1] = args[i];
                return a_call(v, n + 1, buf, kw);
            }
        }
    }
    return a_call(a_attrk(o, key), n, args, kw);
}
/* an instance's field set: its fields (up to 32) looked along (a key is the same interned text), a new one added
   straight into the free room of the small dict (no rehash, no general search) */
static inline int inst_put(ADict *d, AV key, AV v) {
    if (d->nent > 32 || key.t != T_OBJ || key.o->kind != O_STR) return 0;
    AStr *ks = (AStr *)key.o;
    ADEnt *e = d->e, *end = d->e + d->nent;
    uint64_t h = ks->hash;
    for (ADEnt *q = e; q < end; q++)
        if (q->k.o == key.o && q->k.t == T_OBJ) {                    /* (the same text) */
            if (q->used) { a_put(&q->v, v); return 1; }
            if ((uint8_t)q->v.tw == A_RESERVED) { a_own(v); q->v = v; q->used = 1; d->len++; return 1; }
        }
    for (ADEnt *q = e; q < end; q++)
        if (q->hash == h && q->used && q->k.t == T_OBJ && q->k.o->kind == O_STR && ((AStr *)q->k.o)->len == ks->len &&
                !memcmp(((AStr *)q->k.o)->s, ks->s, (size_t)ks->len)) { a_put(&q->v, v); return 1; }
    if (!ks->hash || d->nent + 1 > d->cap || (d->nent + 1) * 3 > d->icap * 2) return 0;
    uint64_t mask = (uint64_t)(d->icap - 1), perturb = h, p = DPROBE_FIRST(h, mask);
    while (d->idx[p] != -1) DPROBE_NEXT(p, perturb, mask);   /* (no tombstone reuse: as a_dict_set) */
    int64_t i = d->nent++;
    ADEnt *ne = &d->e[i];
    a_own(key); a_own(v);
    ne->k = key; ne->v = v; ne->hash = h; ne->used = 1;
    d->idx[p] = (int32_t)i; d->len++;
    return 1;
}
ASetIC a_set_ic[1024];
static void set_ic_note(AInst *s, AV key) {        /* where key now is in s: the next o.key = v of this class */
    ADict *d = s->attrs;
    if (key.t != T_OBJ || d->nent > 32) return;
    for (int64_t j = 0; j < d->nent; j++)
        if (d->e[j].k.t == T_OBJ && d->e[j].k.o == key.o) {
            ASetIC *ic = &a_set_ic[(((uintptr_t)s->cls >> 4) ^ ((uintptr_t)key.o >> 4)) & 1023];
            ic->c = s->cls; ic->k = key.o; ic->i = j; return;
        }
}
void a_setattrk_x(AV o, AV key, AV v) {
    if (o.t == T_OBJ && o.o->kind == O_INST) {
        AClass *c = ((AInst *)o.o)->cls;
        if (c->has_descr < 0 && c->has_setattr < 0 && inst_put(((AInst *)o.o)->attrs, key, v)) {
            set_ic_note((AInst *)o.o, key); return;
        }
    }
    if (a_is(o, O_INST) && a_is(key, O_STR) && class_has_descr(((AInst *)o.o)->cls)) {
        AV pd = class_lookup(((AInst *)o.o)->cls, STR(key)->s);
        if (descr_kind(pd) == 1) { AV st = descr_field(pd, "fset"); if (st.t == T_NONE) a_error("AttributeError", "property '%s' has no setter", STR(key)->s); AV args[2] = {o, v}; a_call(st, 2, args, NULL); return; }
    }
    if (a_is(o, O_INST)) {
        AClass *c = ((AInst *)o.o)->cls;
        if (c->has_setattr == 0) { AV f = class_lookup(c, "__setattr__"); c->has_setattr = f.t != 255 && a_is(f, O_FUNC) ? 1 : -1; }
        if (c->has_setattr > 0) { AV f = class_lookup(c, "__setattr__"); int sp = a_ntmp; AV args[3] = {o, key, v}; a_call(f, 3, args, NULL); a_ntmp = sp; return; }
        a_dict_set(((AInst *)o.o)->attrs, key, v); return;
    }
    a_setattr(o, STR(key)->s, v);
}
void a_setattrk_at_x(AV o, AV key, AV v, int pos) {   /* a_setattrk, then the entry's index noted for the place */
    a_setattrk_x(o, key, v);
    if (o.t == T_OBJ && o.o->kind == O_INST) {
        ADict *d = ((AInst *)o.o)->attrs;
        for (int64_t i = 0; i < d->nent && i < 64; i++)
            if (d->e[i].k.t == key.t && d->e[i].k.i == key.i) { a_at_ic[A_AT_SLOT(pos)] = (int32_t)i; return; }
    }
}
AV a_call_spread(AV f, AV args, AV kw) {
    int sp = a_ntmp; A_PUSH(args); A_PUSH(kw);
    AV r = a_call(f, (int)LIST(args)->len, LIST(args)->v, kw.t == T_NONE ? NULL : DICT(kw));
    a_ntmp = sp; return r;
}
AV a_inplace_any(int op, AV a, AV b) {
    if (op == OP_ADD && a_is(a, O_LIST)) { int sp = a_ntmp; AV it = a_iter(b), x; A_PUSH(it); while (a_next(it, &x)) a_list_append(LIST(a), x); a_ntmp = sp; return a; }
    if (op == OP_OR && a_is(a, O_DICT) && a_is(b, O_DICT)) { m_dict_update(1, &b, NULL, a); return a; }
    if (op == OP_ADD && a_is(a, O_BYTEARRAY) && (a_is(b, O_BYTES) || a_is(b, O_BYTEARRAY))) { m_ba_extend(1, &b, NULL, a); return a; }  /* in place, as Python */
    if (a_is(a, O_INST)) {
        static const char *in[] = {"", "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__", "__ipow__", "__imatmul__", "__iand__", "__ior__", "__ixor__", "__ilshift__", "__irshift__"};
        if (op >= OP_ADD && op <= OP_SHR) { AV f = a_getattr(a, in[op]); if (f.t != 255) return a_call(f, 1, &b, NULL); }
    }
    switch (op) { case OP_ADD: return a_add(a, b); case OP_SUB: return a_sub(a, b); case OP_MUL: return a_mul(a, b); default: return a_binop(op, a, b); }
}
AV a_range_val(AV start, AV end, int inclusive) {
    if ((start.t == T_INT || start.t == T_BOOL) && (end.t == T_INT || end.t == T_BOOL)) return a_range(start.i, end.i + (inclusive ? 1 : 0), 1);
    if (!num(start) || !num(end)) a_error("TypeError", "a range needs numbers, not '%s' and '%s'", tname(start), tname(end));
    AList *l = new_list(0, O_LIST); AV x = start;
    while (a_lt(x, end) || (inclusive && a_eq(x, end))) { a_list_append(l, x); x = a_add(x, a_int(1)); }
    return a_obj(l);
}
void a_unpack_star(AV v, int before, int after, AV *out) {
    int sp = a_ntmp; AV l = collect(v); A_PUSH(l);
    int64_t n = LIST(l)->len;
    if (n < before + after) a_error("ValueError", "expected at least %d values to unpack, got %lld", before + after, (long long)n);
    for (int i = 0; i < before; i++) out[i] = LIST(l)->v[i];
    out[before] = a_list(n - before - after, LIST(l)->v + before);
    for (int i = 0; i < after; i++) out[before + 1 + i] = LIST(l)->v[n - after + i];
    a_ntmp = sp;
}
AV a_gundef(const char *name) { a_error("NameError", "name '%s' is not defined", name); }
AV a_lundef(const char *name) { a_error("UnboundLocalError", "cannot access local variable '%s' where it is not associated with a value", name); }
AV a_fmt_spec(AV v, AV spec) { return a_format(v, STR(a_to_str(spec))->s); }

AV a_module(const char *name, int n, const char **names, AV *vals) {
    char t[256]; snprintf(t, sizeof t, "module:%s", name);
    AV cls = a_class(t, A_NONE, 0, 0, NULL); int sp = a_ntmp; A_PUSH(cls);
    AV m = new_inst((AClass *)cls.o);
    for (int i = 0; i < n; i++) a_dict_set(((AInst *)m.o)->attrs, a_str(names[i]), vals[i]);
    a_ntmp = sp; return m;
}

void a_module_fill(AV m, int n, const char **names, AV *vals) {   /* the names bound so far (unbound: left out) */
    if (!a_is(m, O_INST)) return;
    /* the names' interned strings, made once per import statement (its names array is its own static one): an
       import inside a function runs at every call */
    static struct { const char **names; AV *keys; } mf_keys[512];
    size_t slot = (size_t)(((uintptr_t)names >> 4) * 0x9e3779b97f4a7c15ull >> 55);
    AV *keys = NULL;
    if (mf_keys[slot].names == names) keys = mf_keys[slot].keys;
    else if (n > 0) {
        keys = (AV *)xmalloc(sizeof(AV) * (size_t)n);
        for (int i = 0; i < n; i++) keys[i] = a_intern(names[i]);      /* (interned strings live as long as the program) */
        free(mf_keys[slot].keys); mf_keys[slot].names = names; mf_keys[slot].keys = keys;
    }
    for (int i = 0; i < n; i++) if ((uint8_t)vals[i].tw != 255) a_dict_set(((AInst *)m.o)->attrs, keys[i], vals[i]);
}

/* ---- match statements */
int a_match_type(AV v, const char *t) {
    if (!strcmp(t, "int")) return v.t == T_INT || v.t == T_BOOL;
    if (!strcmp(t, "float")) return v.t == T_FLOAT;
    if (!strcmp(t, "bool")) return v.t == T_BOOL;
    if (!strcmp(t, "str")) return a_is(v, O_STR);
    if (!strcmp(t, "list")) return a_is(v, O_LIST);
    if (!strcmp(t, "tuple")) return a_is(v, O_TUPLE);
    if (!strcmp(t, "dict")) return a_is(v, O_DICT);
    if (!strcmp(t, "set")) return a_is(v, O_SET);
    return 0;
}
AV a_match_field(AV v, int i) {        /* the i-th positional field: a struct's fields, or __match_args__ */
    if (!a_is(v, O_INST)) a_error("TypeError", "a positional sub-pattern needs a struct or a class");
    AClass *c = ((AInst *)v.o)->cls;
    AV ma = a_getattr(v, "__match_args__");
    if (ma.t != 255) { AV name = a_getitem(ma, a_int(i)); return a_attr(v, STR(name)->s); }
    int nf = 0; AClass *chain[16]; A_EACH_CLASS(x, c) if (nf < 16) chain[nf++] = x;
    int pos = 0;
    for (int ci = nf - 1; ci >= 0; ci--) for (int k = 0; k < chain[ci]->nfields; k++) { if (pos == i) return a_attrk(v, a_obj(chain[ci]->fields[k])); pos++; }
    a_error("TypeError", "%s has no positional field %d", c->name->s, i);
}
AV a_list_of(AV v) { if (a_is(v, O_LIST)) return v; AV l = a_list(0, NULL); int sp = a_ntmp; A_PUSH(l); AV it = a_iter(v), x; A_PUSH(it); while (a_next(it, &x)) a_list_append(LIST(l), x); a_ntmp = sp; return l; }

/* ---- C libraries: cload() and the values that cross into C */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
AV a_cload(const char *path) {          /* NULL: the C sources built into this program */
    void *h;
    if (path) { char w[600]; snprintf(w, sizeof w, "cload(\"%s\")", path); a_need(A_PERM_FFI, w); }   /* as apsi run */
#ifdef _WIN32
    h = path ? (void *)LoadLibraryA(path) : (void *)GetModuleHandleA(NULL);
#else
    h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
#endif
    if (!h) a_error("OSError", "cannot load C library '%s'", path ? path : "(this program)");
    static AV cls; static int made = 0;
    if (!made) { cls = a_class("CLibrary", A_NONE, 0, 0, NULL); a_root(&cls, 1); made = 1; }
    AV lib = a_call(cls, 0, NULL, NULL);
    int sp = a_ntmp; A_PUSH(lib);
    a_dict_set(((AInst *)lib.o)->attrs, a_str("handle"), a_int((int64_t)(intptr_t)h));
    a_dict_set(((AInst *)lib.o)->attrs, a_str("path"), a_str(path ? path : "(this program)"));
    a_ntmp = sp; return lib;
}
AV a_cload_table(const ACSym *table) {
    AV lib = a_cload(NULL);
    a_dict_set(((AInst *)lib.o)->attrs, a_str("table"), a_int((int64_t)(intptr_t)table));
    return lib;
}
void *a_csym(AV lib, const char *name) {
    AV tb = a_getattr(lib, "table");
    if (tb.t == T_INT) for (const ACSym *s = (const ACSym *)(intptr_t)tb.i; s->name; s++) if (!strcmp(s->name, name)) return s->fn;
    AV h = a_attr(lib, "handle");
    void *f;
#ifdef _WIN32
    f = (void *)GetProcAddress((HMODULE)(intptr_t)h.i, name);
#else
    f = dlsym((void *)(intptr_t)h.i, name);
#endif
    if (!f) a_error("AttributeError", "C function '%s' not found in %s", name, STR(a_attr(lib, "path"))->s);
    return f;
}
double a_c_f64(AV v) { if (v.t == T_FLOAT) return v.f; if (v.t == T_INT || v.t == T_BOOL) return (double)v.i; if (a_is(v, O_QTY)) a_error("TypeError", "a quantity goes to C as x.magnitude (choose the unit)"); return a_tensor_float(v); }
int64_t a_c_i64(AV v) { if (v.t == T_INT || v.t == T_BOOL) return v.i; if (v.t == T_FLOAT) return (int64_t)v.f; a_error("TypeError", "a C integer needs a whole number"); }
const char *a_c_str(AV v) { if (v.t == T_NONE) return NULL; return STR(a_to_str(v))->s; }

/* for apsi_cplx.c */
void a_float_repr(double x, char *out, size_t cap) { float_repr(x, out, cap); }
const char *a_tname(AV v) { return tname(v); }
static A_CC AV b_type(int n, AV *a, ADict *kw, AV self);
const char *a_type_label(AV v) {               /* Apsi's name of a value's type: Int, Str, List, a class's name */
    AV t = b_type(1, &v, NULL, A_NONE);
    if (a_is(t, O_STR)) return STR(t)->s;
    if (a_is(t, O_CLASS)) return ((AClass *)t.o)->name->s;
    return tname(v);
}
void a_slice_bounds(AV sl, int64_t n, int64_t *lo, int64_t *hi, int64_t *st) { slice_bounds((ASlice *)sl.o, n, lo, hi, st); }

/* ---- operations with their place in the source: the place is set only while the general path runs */
#define AT_BEGIN(pos) AFrame *f_ = a_frame; int o_ = f_ ? f_->pos : 0; if (f_) f_->pos = pos;
#define AT_END if (f_) f_->pos = o_;
A_CC AV a_binop_at_x(int op, AV a, AV b, int pos) { AT_BEGIN(pos) AV r = a_binop(op, a, b); AT_END return r; }
A_CC AV a_cmp_at(int op, AV a, AV b, int pos) { AT_BEGIN(pos) AV r = a_cmp_slow(op, a, b); AT_END return r; }
A_CC AV a_getitem_at_slow(AV o, AV i, int pos) { AT_BEGIN(pos) AV r = a_getitem(o, i); AT_END return r; }
A_CC AV a_getitem2_at(AV o, AV i, AV j, int pos) { AT_BEGIN(pos) AV r = a_getitem2(o, i, j); AT_END return r; }
/* an instance's own field by name: each place remembers where in the instance's dict it found the name last time
   (instances of one struct put their fields in the same order), checked before it is used */
int32_t a_at_ic[4096];
#define at_ic a_at_ic
static inline int ic_key_is(ADEnt *e, AV key) {
    AV k = e->k;
    if (k.t == key.t && k.i == key.i) return 1;
    return k.t == T_OBJ && key.t == T_OBJ && k.o->kind == O_STR && key.o->kind == O_STR && STR(k)->len == STR(key)->len &&
           !memcmp(STR(k)->s, STR(key)->s, (size_t)STR(key)->len);
}
A_CC AV a_attrk_at_x(AV o, AV key, int pos) {                   /* a_attrk; the place only for the general path */
    if (a_is(o, O_INST)) {
        AInst *s = (AInst *)o.o; AV v;
        ADict *d = s->attrs; int32_t *ic = &at_ic[A_AT_SLOT(pos)];
        int64_t i = *ic;
        if (i < d->nent && d->e[i].used && ic_key_is(&d->e[i], key)) {
            v = d->e[i].v;
            if (!a_is(v, O_INST) || !descr_kind(v)) return v;
            goto general;
        }
        if (key.t == T_OBJ && key.o->kind == O_STR && d->len) {
            uint64_t h = hash_of(key);
            i = dict_find(d, key, h, NULL);
            if (i >= 0) {
                *ic = (int32_t)i;
                v = d->e[i].v;
                if (!a_is(v, O_INST) || !descr_kind(v)) return v;
                goto general;
            }
        } else if (a_dict_get(s->attrs, key, &v)) { if (!a_is(v, O_INST) || !descr_kind(v)) return v; goto general; }
        A_EACH_CLASS(c, s->cls) if (a_dict_get(c->attrs, key, &v)) { if (a_is(v, O_INST) && descr_kind(v)) goto general; return a_is(v, O_FUNC) ? a_bound(o, v) : v; }
    } else if (a_is(o, O_CLASS) && key.t == T_OBJ && key.o->kind == O_STR && !(STR(key)->s[0] == '_' && STR(key)->s[1] == '_')) {
        /* Class.name: its own or an ancestor's, as a_getattr finds it (special __names__: the general way) */
        AV v;
        A_EACH_CLASS(c, (AClass *)o.o) if (a_dict_get(c->attrs, key, &v)) { if (a_is(v, O_INST) && descr_kind(v)) goto general; return v; }
    }
general:;
    AT_BEGIN(pos) AV r = a_attr(o, STR(key)->s); AT_END return r;
}

/* =================================================================== the run policy (as apsi run enforces it)
   `apsi run` hands the program the same policy the Python host enforces (security.py), in APSI_POLICY, one rule per
   line: "base DIR" (relative paths are read from the program's folder), "read *" / "read -" / "read DIR" (and the
   same for write, net, env), "protect ROOT" (never written), "secret ROOT" (never read through a blanket grant),
   "guard LIMIT WINDOW" (the ransomware / wiper monitor), "private" (a wildcard --allow-net may not reach private
   addresses), "audit FILE" (security events are logged there). A program run without it (a built executable started
   by hand) keeps the coarse permissions it was built with. */
#include <ctype.h>
#include <time.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#define A_SEP '\\'
#define strcasecmp _stricmp
#else
#include <limits.h>
#include <unistd.h>
#include <sys/stat.h>
#define A_SEP '/'
#endif
typedef struct { int all, n; char **v; } AScope;           /* all: anywhere; n == 0 and !all: denied */
static struct {
    int on, guard, priv, netopen, ffi, python, gl; double gw; char base[4096]; AScope read, write, net, env; char **prot, **secret, **own, **nowr, **nord, **ndeny; int nprot, nsecret, nown, nnowr, nnord, nndeny;
    char audit[4096];
} pol;
static void scope_add(AScope *s, const char *x) {
    if (!strcmp(x, "*")) { s->all = 1; return; }
    if (!strcmp(x, "-")) return;
    s->v = (char **)realloc(s->v, sizeof(char *) * (size_t)(s->n + 1)); s->v[s->n++] = strdup(x);
}
static void list_add(char ***l, int *n, const char *x) { *l = (char **)realloc(*l, sizeof(char *) * (size_t)(*n + 1)); (*l)[(*n)++] = strdup(x); }
void a_policy_init(void) {
    const char *p = getenv("APSI_POLICY");
    if (!p || !*p) return;
    pol.on = 1;
    char *all = strdup(p), *next = all;
    while (next && *next) {
        char *ln = next, *nl = strchr(ln, '\n'); next = nl ? nl + 1 : NULL; if (nl) *nl = 0;
        if (!*ln) continue;
        char *sp = strchr(ln, ' '); const char *arg = sp ? sp + 1 : ""; if (sp) *sp = 0;
        if (!strcmp(ln, "base")) snprintf(pol.base, sizeof pol.base, "%s", arg);
        else if (!strcmp(ln, "read")) scope_add(&pol.read, arg);
        else if (!strcmp(ln, "write")) scope_add(&pol.write, arg);
        else if (!strcmp(ln, "net")) scope_add(&pol.net, arg);
        else if (!strcmp(ln, "env")) scope_add(&pol.env, arg);
        else if (!strcmp(ln, "protect")) list_add(&pol.prot, &pol.nprot, arg);
        else if (!strcmp(ln, "secret")) list_add(&pol.secret, &pol.nsecret, arg);
        else if (!strcmp(ln, "guard")) { pol.guard = 1; pol.gl = atoi(arg); const char *w = strchr(arg, ' '); pol.gw = w ? atof(w + 1) : 20; }
        else if (!strcmp(ln, "private")) pol.priv = 1;
        else if (!strcmp(ln, "netopen")) pol.netopen = 1;
        else if (!strcmp(ln, "ffi")) pol.ffi = 1;
        else if (!strcmp(ln, "own")) list_add(&pol.own, &pol.nown, arg);
        else if (!strcmp(ln, "python")) pol.python = !strcmp(arg, "all") ? 2 : 1;
        else if (!strcmp(ln, "nowrite")) list_add(&pol.nowr, &pol.nnowr, arg);   /* "SOURCE\tROOT": your policy files */
        else if (!strcmp(ln, "noread")) list_add(&pol.nord, &pol.nnord, arg);
        else if (!strcmp(ln, "netdeny")) list_add(&pol.ndeny, &pol.nndeny, arg);
        else if (!strcmp(ln, "audit")) snprintf(pol.audit, sizeof pol.audit, "%s", arg);
    }
    free(all);
    a_perm = (pol.read.all || pol.read.n || pol.write.all || pol.write.n ? A_PERM_FS : 0) | (pol.net.all || pol.net.n ? A_PERM_NET : 0)
           | (pol.env.all || pol.env.n ? A_PERM_ENV : 0) | (pol.ffi ? A_PERM_FFI : 0);
}
int a_policy_on(void) { return pol.on; }
static void pol_record(const char *kind, const char *detail) {   /* security.py _record: one JSON line per event */
    if (!pol.audit[0]) return;
    FILE *f = fopen(pol.audit, "ab"); if (!f) return;
    time_t t = time(NULL); struct tm tmv;
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &tmv);
    fprintf(f, "{\"t\": \"%s\", \"event\": \"%s\", \"detail\": \"", ts, kind);
    for (const char *c = detail; *c; c++) { if (*c == '"' || *c == '\\') fputc('\\', f); if ((unsigned char)*c >= 32) fputc(*c, f); }
    fprintf(f, "\", \"pid\": %d}\n", (int)
#ifdef _WIN32
        GetCurrentProcessId()
#else
        getpid()
#endif
    );
    fclose(f);
}
static int same_prefix(const char *a, const char *b, size_t n) {
#ifdef _WIN32
    return !_strnicmp(a, b, n);
#else
    return !strncmp(a, b, n);
#endif
}
static int within(const char *full, const char *root) {           /* security._within: the folder or inside it */
    size_t n = strlen(root); while (n > 1 && (root[n - 1] == '/' || root[n - 1] == '\\')) n--;
    if (!same_prefix(full, root, n)) return 0;
    return full[n] == 0 || full[n] == '/' || full[n] == '\\';
}
/* the absolute path with . and .. taken out and links resolved as far as the path exists (os.path.realpath) */
static void real_path(const char *path, char *out, size_t cap) {
    char tmp[8192];
    int abs_ = path[0] == '/' || path[0] == '\\' || (path[0] && path[1] == ':');
    if (abs_ || !pol.base[0]) snprintf(tmp, sizeof tmp, "%s", path);
    else snprintf(tmp, sizeof tmp, "%s%c%s", pol.base, A_SEP, path);
#ifdef _WIN32
    if (!_fullpath(out, tmp, cap)) snprintf(out, cap, "%s", tmp);
    for (char *c = out; *c; c++) if (*c == '/') *c = '\\';
    {   /* short (8.3) names in the existing part made long, as os.path.realpath does (C:\Users\RUNNER~1 -> ...) */
        char head[8192], longp[8192]; snprintf(head, sizeof head, "%s", out);
        size_t n = strlen(head);
        for (;;) {
            DWORD r = GetLongPathNameA(head, longp, (DWORD)sizeof longp);
            if (r && r < sizeof longp) { char t[8192]; snprintf(t, sizeof t, "%s%s", longp, out + n); snprintf(out, cap, "%s", t); break; }
            char *sl = strrchr(head, '\\');
            if (!sl || sl <= head + 2) break;
            *sl = 0; n = (size_t)(sl - head);
        }
    }
#else
    if (tmp[0] != '/') { char cwd[4096]; if (getcwd(cwd, sizeof cwd)) { char t2[8192]; snprintf(t2, sizeof t2, "%s/%s", cwd, tmp); snprintf(tmp, sizeof tmp, "%s", t2); } }
    /* lexical clean-up first, then the longest part that exists is resolved by realpath() */
    char *parts[1024]; int np = 0; char buf[8192]; snprintf(buf, sizeof buf, "%s", tmp);
    for (char *s = buf, *e; s && np < 1024; s = e) {
        e = strchr(s, '/'); if (e) *e++ = 0;
        if (!strcmp(s, ".") || !*s) continue;
        if (!strcmp(s, "..")) { if (np) np--; continue; }
        parts[np++] = s;
    }
    char clean[8192] = ""; size_t k = 0;
    for (int i = 0; i < np; i++) k += (size_t)snprintf(clean + k, sizeof clean - k, "/%s", parts[i]);
    if (!np) snprintf(clean, sizeof clean, "/");
    char res[PATH_MAX];
    for (int cut = np; cut >= 0; cut--) {                      /* the existing prefix, then the rest as written */
        char pre[8192] = ""; size_t q = 0;
        for (int i = 0; i < cut; i++) q += (size_t)snprintf(pre + q, sizeof pre - q, "/%s", parts[i]);
        if (!cut) snprintf(pre, sizeof pre, "/");
        if (realpath(pre, res)) {
            size_t m = (size_t)snprintf(out, cap, "%s", strcmp(res, "/") ? res : "");
            for (int i = cut; i < np && m < cap; i++) m += (size_t)snprintf(out + m, cap - m, "/%s", parts[i]);
            if (!out[0]) snprintf(out, cap, "/");
            return;
        }
    }
    snprintf(out, cap, "%s", clean);
#endif
}
static void scope_text(const AScope *s, char *out, size_t cap) {
    size_t k = 0; out[0] = 0;
    for (int i = 0; i < s->n && k < cap; i++) k += (size_t)snprintf(out + k, cap - k, "%s%s", i ? ", " : "", s->v[i]);
}
/* the ransomware / wiper monitor (guard.BehaviourMonitor): existing files changed or removed, counted per window */
static struct { char **touched; int nt, ct; double *ev; int ne, ce; } mon;
static double mono_now(void) {
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}
static void destructive(const char *full, const char *what) {
    char tripped[600] = "";
    const char *nm = strrchr(full, A_SEP); nm = nm ? nm + 1 : full;
    if (!strncmp(nm, ".apsi-decoy", 11)) snprintf(tripped, sizeof tripped, "touched decoy file %s", full);
    else {
        struct stat st;
        if (!stat(full, &st)) {
            for (int i = 0; i < mon.nt; i++) if (!strcmp(mon.touched[i], full)) return;
            if (mon.nt == mon.ct) { mon.ct = mon.ct ? mon.ct * 2 : 64; mon.touched = (char **)realloc(mon.touched, sizeof(char *) * (size_t)mon.ct); }
            mon.touched[mon.nt++] = strdup(full);
            double now = mono_now();
            if (mon.ne == mon.ce) { mon.ce = mon.ce ? mon.ce * 2 : 64; mon.ev = (double *)realloc(mon.ev, sizeof(double) * (size_t)mon.ce); }
            mon.ev[mon.ne++] = now;
            int drop = 0; while (drop < mon.ne && now - mon.ev[drop] > pol.gw) drop++;
            if (drop) { memmove(mon.ev, mon.ev + drop, sizeof(double) * (size_t)(mon.ne - drop)); mon.ne -= drop; }
            if (mon.ne > pol.gl) snprintf(tripped, sizeof tripped, "%d existing files modified or deleted in %.0f s by %s (limit %d)", mon.ne, pol.gw, what, pol.gl);
        }
    }
    if (tripped[0]) {
        pol_record("guard-stop", tripped);
        a_error("PermissionError", "Apsi Guard stopped the program: %s. This looks like ransomware or a wiper. If it is intended, raise the limit with APSI_GUARD_MAX_OVERWRITES.", tripped);
    }
}
static int bad_device(const char *path) {
#ifdef _WIN32
    char p[4096]; snprintf(p, sizeof p, "%s", path); for (char *c = p; *c; c++) if (*c == '/') *c = '\\';
    if (!strncmp(p, "\\\\?\\", 4) || !strncmp(p, "\\\\.\\", 4)) return 1;
    const char *b = strrchr(p, '\\'); b = b ? b + 1 : p; char stem[16]; size_t k = 0;
    while (b[k] && b[k] != '.' && k < 15) { stem[k] = (char)toupper((unsigned char)b[k]); k++; } stem[k] = 0;
    static const char *bad[] = {"CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
                                "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) if (!strcmp(stem, bad[i])) return 2;
    if (strlen(p) > 2 && strchr(p + 2, ':')) return 3;
#else
    (void)path;
#endif
    return 0;
}
/* the path a file operation uses, after the checks apsi run makes (security.check_path); mode 1 read, 2 write, 3 both */
const char *a_fs_path(const char *path, int mode, const char *what) {
    static _Thread_local char bufs[4][8192]; static _Thread_local int turn;
    if (!pol.on) return path;
    if (!what) what = "file access";
    if (!path || !*path) a_error("PermissionError", "%s: path must be a non-empty string", what);
    int dev = bad_device(path);
    if (dev == 1) a_error("PermissionError", "%s: device and \\\\?\\ paths are not allowed", what);
    if (dev == 2) a_error("PermissionError", "%s: '%s' is a reserved device name", what, path);
    if (dev == 3) a_error("PermissionError", "%s: alternate data streams are not allowed ('%s')", what, path);
    char *full = bufs[turn]; turn = (turn + 1) & 3;
    real_path(path, full, sizeof bufs[0]);
    if (a_frame && frame_internal(a_frame))                       /* Apsi's own files (~/.apsi: hub cache, store), */
        for (int i = 0; i < pol.nown; i++) if (within(full, pol.own[i])) return full;   /* used by its library, as on the host */
    const AScope *sc[2]; int ns = 0;
    if (mode & 1) sc[ns++] = &pol.read;
    if (mode & 2) sc[ns++] = &pol.write;
    for (int i = 0; i < ns; i++) {
        if (!sc[i]->all && !sc[i]->n) {
            const char *flag = mode == 3 ? "--allow-read and --allow-write" : sc[i] == &pol.read ? "--allow-read" : "--allow-write";
            a_error("PermissionError", "%s ('%s') needs %s permission; run with %s (or a profile that allows it; or lift it for every run: apsi security unlock %s)", what, path,
                    mode == 1 ? "read" : mode == 2 ? "write" : "rw", flag, mode == 1 ? "read" : mode == 2 ? "write" : "read write");
        }
        if (!sc[i]->all) {
            int ok = 0; for (int j = 0; j < sc[i]->n && !ok; j++) ok = within(full, sc[i]->v[j]);
            if (!ok) { char t[2048]; scope_text(sc[i], t, sizeof t); a_error("PermissionError", "%s: '%s' is outside the allowed folders (%s)", what, path, t); }
        }
    }
    for (int i = 0; (mode & 1) && i < pol.nnord; i++) {        /* your policy: [protect] read / write */
        const char *tab = strchr(pol.nord[i], '\t'); if (!tab || !within(full, tab + 1)) continue;
        pol_record("denied-read", full);
        a_error("PermissionError", "%s: '%s' is closed to programs by your policy (%.*s)", what, path, (int)(tab - pol.nord[i]), pol.nord[i]);
    }
    for (int i = 0; (mode & 2) && i < pol.nnowr; i++) {
        const char *tab = strchr(pol.nowr[i], '\t'); if (!tab || !within(full, tab + 1)) continue;
        pol_record("denied-write", full);
        a_error("PermissionError", "%s: '%s' is protected by your policy (%.*s); programs can never write there", what, path, (int)(tab - pol.nowr[i]), pol.nowr[i]);
    }
    if ((mode & 2) && pol.guard) destructive(full, what);
    if (mode & 2) for (int i = 0; i < pol.nprot; i++) if (within(full, pol.prot[i])) {
        pol_record("denied-write", full);
        a_error("PermissionError", "%s: '%s' is a protected location (Apsi settings, the runtime, system folders, shell start-up files); programs can never write there unless you run apsi security unlock protected --force (Apsi's own settings stay closed even then)", what, path);
    }
    if ((mode & 1) && pol.read.all) for (int i = 0; i < pol.nsecret; i++) if (within(full, pol.secret[i])) {
        pol_record("denied-read", full);
        char dir[8192]; snprintf(dir, sizeof dir, "%s", full); char *cut = strrchr(dir, A_SEP); if (cut && cut != dir) *cut = 0;
        a_error("PermissionError", "%s: '%s' holds credentials or browser data; allow it explicitly with --allow-read=%s; or lift it for every run: apsi security unlock secrets --force", what, path, dir);
    }
    return full;
}
/* security.check_net: --allow-net=host, host:port, :port, *.domain */
void a_net_check(const char *host, int64_t port, const char *what) {
    if (!pol.on) { a_need(A_PERM_NET, what ? what : "network access"); return; }
    if (!what) what = "network access";
    if (!pol.net.all && !pol.net.n) a_error("PermissionError", "%s needs permission 'net'; run with --allow-net or --allow-net=%s; or lift it for every run: apsi security unlock net", what, host);
    for (int i = 0; i < pol.nndeny; i++) {                        /* your policy: [protect] net */
        const char *tab = strchr(pol.ndeny[i], '\t'); if (!tab) continue;
        char pat[512]; snprintf(pat, sizeof pat, "%s", tab + 1); char *c = strchr(pat, ':'); if (c) *c = 0;
        size_t lp = strlen(pat), lh = strlen(host ? host : "");
        int hit = !strcasecmp(pat, host ? host : "") || !strcmp(pat, "*")
                  || (pat[0] == '*' && pat[1] == '.' && ((lh >= lp - 1 && !strcasecmp(host + lh - (lp - 1), pat + 1)) || !strcasecmp(host, pat + 2)));
        if (hit) {
            char d[600]; snprintf(d, sizeof d, "%s:%lld", host, (long long)port); pol_record("denied-net", d);
            char lowh[512]; snprintf(lowh, sizeof lowh, "%s", host); for (char *q = lowh; *q; q++) *q = (char)tolower((unsigned char)*q);
            a_error("PermissionError", "%s: '%s' is blocked by your policy (%.*s)", what, lowh, (int)(tab - pol.ndeny[i]), pol.ndeny[i]);
        }
    }
    if (pol.net.all) return;
    char h[512]; snprintf(h, sizeof h, "%s", host ? host : ""); for (char *c = h; *c; c++) *c = (char)tolower((unsigned char)*c);
    for (int i = 0; i < pol.net.n; i++) {
        char e[512]; snprintf(e, sizeof e, "%s", pol.net.v[i]); for (char *c = e; *c; c++) *c = (char)tolower((unsigned char)*c);
        char *colon = strchr(e, ':'); const char *pp = ""; int one = colon && !strchr(colon + 1, ':');
        if (e[0] == ':') { if (port >= 0 && atoll(e + 1) == port) return; continue; }
        if (one) { *colon = 0; pp = colon + 1; }
        int port_ok = !*pp || port < 0 || atoll(pp) == port;
        if ((!strcmp(e, h) || !strcmp(e, "*")) && port_ok) return;
        if (e[0] == '*' && e[1] == '.') { size_t le = strlen(e + 1), lh = strlen(h); if (lh >= le && !strcmp(h + lh - le, e + 1) && port_ok) return; }
    }
    char d[600]; snprintf(d, sizeof d, "%s:%lld", host, (long long)port); pol_record("denied-net", d);
    char t[2048]; scope_text(&pol.net, t, sizeof t);
    if (port >= 0) a_error("PermissionError", "%s: '%s:%lld' is not in --allow-net (%s)", what, host, (long long)port, t);
    a_error("PermissionError", "%s: '%s' is not in --allow-net (%s)", what, host, t);
}
/* a server (a listening port): the default profile reaches the internet but opens no port; --allow-net does */
static _Noreturn void listen_refused(const char *what, int64_t port) {
    char alt[64] = "";
    if (port > 0) snprintf(alt, sizeof alt, " or --allow-net=:%lld", (long long)port);
    a_error("PermissionError", "%s needs --allow-net: the default reaches the internet but opens no port to others; "
            "run with --allow-net%s", what, alt);
}
void a_listen_check(const char *host, int64_t port, const char *what) {
    if (pol.on) {
        if (pol.net.all && pol.priv) listen_refused(what, port);   /* (the default profile's wildcard) */
        a_net_check(host, port, what);
        return;
    }
    a_need(A_PERM_NET, what);
    if (!(a_perm & A_PERM_LAN) && (a_perm & A_PERM_ALL) != A_PERM_ALL) listen_refused(what, port);
}
/* security.resolve_checked: an address a wildcard grant must not reach (metadata, link-local; private under strict) */
void a_net_ip_check(const char *host, const char *ip, int linklocal, int priv, const char *what) {
    if (!pol.on && (linklocal || priv) && (a_perm & A_PERM_NET) && !(a_perm & A_PERM_LAN) && (a_perm & A_PERM_ALL) != A_PERM_ALL)
        a_error("PermissionError", "%s: '%s' resolves to %s, an address of the local network; run with --allow-net to reach it",
                what ? what : "network access", host, ip);       /* (the default: the internet, not the local network) */
    if (!pol.on || (!linklocal && !priv)) return;
    int explicit_ = 0;
    if (!pol.net.all) for (int i = 0; i < pol.net.n && !explicit_; i++) {
        char e[512]; snprintf(e, sizeof e, "%s", pol.net.v[i]); char *c = strchr(e, ':'); if (c) *c = 0;
        explicit_ = !strcasecmp(e, host);
    }
    if (!what) what = "network access";
    char d[600]; snprintf(d, sizeof d, "%s -> %s", host, ip);
    if (linklocal && !explicit_ && !pol.netopen) { pol_record("denied-net", d); a_error("PermissionError", "%s: '%s' resolves to %s (link-local/metadata); this address is blocked unless the host is listed exactly in --allow-net; or lift it for every run: apsi security unlock net-guard --force", what, host, ip); }
    if (priv && !explicit_ && pol.net.all && pol.priv) { pol_record("denied-net", d); a_error("PermissionError", "%s: '%s' resolves to private address %s; list it in --allow-net to reach internal services; or lift it for every run: apsi security unlock private-net", what, host, ip); }
}
/* security.check_env */
void a_env_check(const char *name) {
    if (!pol.on) { if (!(a_perm & A_PERM_ENV)) a_error("PermissionError", "reading environment variable '%s' needs --allow-env; or lift it for every run: apsi security unlock env", name); return; }
    if (!pol.env.all && !pol.env.n) a_error("PermissionError", "reading environment variable '%s' needs --allow-env; or lift it for every run: apsi security unlock env", name);
    if (pol.env.all) return;
    for (int i = 0; i < pol.env.n; i++) if (!strcmp(pol.env.v[i], name)) return;
    char t[2048]; scope_text(&pol.env, t, sizeof t);
    a_error("PermissionError", "environment variable '%s' is not in --allow-env (%s)", name, t);
}
/* pyimport / import of a Python module with a native stand-in: interop._need_python, under apsi run's policy */
void a_py_need(const char *what, int all) {
    if (!pol.on || a_pymode) return;
    const char *flag = all ? "--allow-python=all" : "--allow-python";
    if (!pol.python) a_error("PermissionError", "%s uses Python and needs %s (or --allow-all)", what, flag);
    if (all && pol.python != 2) a_error("PermissionError", "%s would bypass Apsi's permissions; it needs %s (or the developer profile)", what, flag);
}
/* drop_permissions(): gone for the rest of the run, on every engine */
int a_policy_python(void) { return pol.on && pol.python; }
void a_policy_drop(const char *name) {
    int all = !strcmp(name, "all");
    if (!pol.on) {                                            /* a built program started by hand: its permissions, */
        pol.read.all = pol.write.all = !!(a_perm & A_PERM_FS);   /* now enforced here too */
        pol.net.all = !!(a_perm & A_PERM_NET); pol.env.all = !!(a_perm & A_PERM_ENV); pol.ffi = !!(a_perm & A_PERM_FFI);
        pol.on = 1;
    }
    if (all || !strcmp(name, "read")) { pol.read.all = 0; pol.read.n = 0; }
    if (all || !strcmp(name, "write")) { pol.write.all = 0; pol.write.n = 0; }
    if (all || !strcmp(name, "net")) { pol.net.all = 0; pol.net.n = 0; a_perm &= ~A_PERM_NET; }
    if (all || !strcmp(name, "env")) { pol.env.all = 0; pol.env.n = 0; a_perm &= ~A_PERM_ENV; }
    if (all || !strcmp(name, "python")) pol.python = 0;
    if (all || !strcmp(name, "ffi")) { pol.ffi = 0; a_perm &= ~A_PERM_FFI; }
    if (!pol.read.all && !pol.read.n && !pol.write.all && !pol.write.n) a_perm &= ~A_PERM_FS;
}
