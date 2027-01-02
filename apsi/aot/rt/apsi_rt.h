/* Apsi native runtime: the values of a compiled Apsi program, their memory (a mark-and-sweep collector that runs
 * only at safe points: function entry and loop back edges), exceptions (setjmp / longjmp), and the built-in
 * functions and methods. No Python anywhere: the program is machine code linked with this file. */
#ifndef APSI_RT_H
#define APSI_RT_H
#include <stdint.h>
#ifdef __ANXC__
#define A_LOCAL __attribute__((anx_local))   /* the runtime's own data, in the same program: ANX reads it from rip */
#else
#define A_LOCAL
#endif
#include <stddef.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
/* Windows x64 passes a 16-byte value (AV) through memory and returns it through a hidden pointer; the System V
   convention keeps it in two registers. Clang can use System V on Windows: every runtime function, builtin and
   compiled function uses it there (A_CC), calls into Windows and the C library keep the Windows convention. */
#if defined(_WIN32) && defined(__clang__) && defined(__x86_64__) && !defined(APSI_MS_ABI)
#define A_CC __attribute__((sysv_abi))
#elif defined(APSI_SIMULATE_MS_ABI) && defined(__x86_64__)
#define A_CC __attribute__((ms_abi))          /* measuring only: what the Windows convention costs, on Linux */
#else
#define A_CC
#endif

typedef enum { T_NONE = 0, T_BOOL, T_INT, T_FLOAT, T_OBJ } ATag;

struct AObj;
typedef struct AV {
    /* the tag is read as one byte (t) and written and copied as a whole word (tw): no padding bytes, so a value is
       copied with two 8-byte moves and never with overlapping partial ones (which stall the processor's
       store-to-load forwarding: several times slower loops on some CPUs) */
    union { uint8_t t; uint64_t tw; };
    union { int64_t i; double f; struct AObj *o; };
} AV;

typedef enum {
    O_STR = 1, O_LIST, O_TUPLE, O_DICT, O_SET, O_FUNC, O_CLASS, O_INST, O_BOUND, O_RANGE, O_ITER, O_CELL, O_BUILTIN,
    O_SLICE, O_QTY, O_GEN, O_TENSOR, O_NODE, O_BYTES,    /* O_BYTES: an AStr whose characters are bytes */
    O_COMPLEX, O_CTENSOR,                                    /* a complex number, a complex128 tensor (apsi_cplx.c) */
    O_BYTEARRAY,                                             /* mutable bytes: an O_BYTES buffer with spare room */
    O_DEC,                                                   /* a decimal of any precision (apsi_dec.c, use hp) */
    O_BIG                                                    /* an Int beyond 64 bits (apsi_dec.c) */
} AKind;

/* rc: how many references other objects hold to it (the stack, globals and temporaries are not counted: an object
   at 0 is freed at the next safe point unless one of those holds it). pool: its size class (0: malloc'd); slab:
   carved from a block, never free()d. gcnext: the next one in the free list of its class */
typedef struct AObj { struct AObj *gcnext; uint8_t kind, mark, pool, slab; uint32_t rc; } AObj;

typedef struct AStr { AObj h; int64_t len; int64_t nchars; uint64_t hash; int ascii; char s[]; } AStr;
typedef struct AList { AObj h; int64_t len, cap; AV *v; } AList;           /* list and tuple */
typedef struct ABArr { AObj h; AV data; int64_t cap; } ABArr;              /* bytearray: an O_BYTES of cap bytes, len in use */
typedef struct ADEnt { AV k, v; uint64_t hash; int used; } ADEnt;
typedef struct ADict { AObj h; int64_t len, nent, cap; ADEnt *e; int32_t *idx; int64_t icap; ADEnt ie[4]; int32_t iidx[8]; int32_t is_cls; struct AObj *owner; } ADict;   /* owner: the object it is made inside (its fields) */   /* idx: 4-byte slots (up to 2^31 entries) */  /* dict, set: small ones inline */
typedef struct ACell { AObj h; AV v; } ACell;
struct AFunc;
typedef AV (A_CC *AFnCode)(struct AFunc *self, int n, AV *args, ADict *kw);
typedef struct AFunc {
    AObj h; const char *name; AFnCode code;
    int ncells; ACell **cells;            /* the closure's captured variables */
    int ndef; AV *defaults;               /* defaults of the last ndef parameters */
    int nreq;                             /* positional parameters without a default (-1: unknown) */
} AFunc;
typedef struct AClass { AObj h; AStr *name; struct AClass *base; ADict *attrs; int nfields; AStr **fields; int is_struct; int has_setattr; int has_descr;
                       struct AClass **mro; struct AClass **bases; int nbases; int bkind; int dkind; uint64_t c_epoch; AV c_new, c_init, c_eq;
                       int ntmpl; AObj *tmpl[4]; int32_t tidx[8]; ADict *proto;
                       ADEnt *bp_e; int32_t *bp_idx; int64_t bp_n, bp_cap, bp_icap; } AClass;   /* bp_*: the same for 5 to 32 fields (entries and index copied) */   /* tmpl: the fields its objects get, in order (learnt from the first); proto: their dict as a new object's, copied */   /* dkind: descriptor kind + 1 (0: not known yet) */   /* bkind: O_DICT / O_LIST / O_SET for class C(dict) */   /* mro: Python's C3 order, this class first, NULL at the end */
/* each class of c's method resolution order, c first (one base: c, its base, ...; several: C3, as Python) */
#define A_EACH_CLASS(x, c) for (AClass **x##_p = (c) ? ((AClass *)(c))->mro : NULL, *x = x##_p ? *x##_p : NULL; x; x = *++x##_p)
typedef struct AInst { AObj h; AClass *cls; ADict *attrs; } AInst;
typedef struct ABound { AObj h; AV self, fn; } ABound;
typedef struct ARange { AObj h; int64_t start, stop, step; } ARange;
typedef struct ASlice { AObj h; AV lo, hi, step; } ASlice;
typedef AV (A_CC *ABuiltinFn)(int n, AV *args, ADict *kw, AV self);
typedef struct ABuiltin { AObj h; const char *name; ABuiltinFn fn; AV self; } ABuiltin;
/* a quantity with a unit: the value in SI base units, the 7 SI exponents (in 60ths), the unit it shows in */
typedef struct AQty { AObj h; double v; int16_t dim[7]; struct AStr *dtext; double dscale; AV tv; } AQty;   /* tv: a tensor value (else none: v) */
typedef struct AUnitName { int16_t dim[7]; const char *name; } AUnitName;
A_CC void a_unit_names(const AUnitName *names, int n);
A_CC void a_dim_names(const AUnitName *names, int n);
A_CC AV a_qty(double v, const int16_t *dim, const char *text, double scale);   /* a dimensionless one is a plain float */
A_CC AV a_qty_make(AV val, const int16_t *dim);
#define A_PERM_FS 1
#define A_PERM_NET 2
#define A_PERM_ENV 4
#define A_PERM_FFI 8
#define A_PERM_ALL 15
#define A_PERM_LAN 16      /* private, loopback and link-local addresses too (--allow-net asked for) */
/* apsi run's policy (APSI_POLICY), enforced as on the Python host: paths, hosts, environment names */
void a_policy_init(void);
int a_policy_on(void);
const char *a_fs_path(const char *path, int mode, const char *what);   /* mode: 1 read, 2 write, 3 both */
/* files built into the program (apsi build --native: the files the program names, such as its images): read when
   the file is not on disk beside it */
typedef struct { const char *name; const unsigned char *data; int64_t size; } AEmbed;
void a_embed_register(const AEmbed *table, int n);
const unsigned char *a_embedded(const char *path, int64_t *size);
void a_net_check(const char *host, int64_t port, const char *what);
void a_listen_check(const char *host, int64_t port, const char *what);
void a_net_ip_check(const char *host, const char *ip, int linklocal, int priv, const char *what);
void a_env_check(const char *name);
void a_py_need(const char *what, int all);
int a_idiom_gemm(int mode, AV a, AV b, AV c, AV M, AV N, AV K);
int a_idiom_gemv(int mode, int trans, AV a, AV x, AV y, AV M, AV N);
AV a_idiom_reduce(AV s, AV a, AV b, AV N);     /* None: the loop runs */
/* @gpu functions: NPTX made at build time (aot/gpu_kernels.py); kinds per parameter: i f b, or S<n> / D<n> for a
   float32 / float64 tensor of n dimensions */
typedef struct { const char *nptx; const char *kinds; } AGkVar;
typedef struct { const char *name; int nparams, nvar; const AGkVar *vars; const char *written; int ret_red, nred; const char *red_types; } AGk;
int a_gpu_kernel_run(const AGk *g, AV *a, AV ranger, AV *out);
/* a @kernel function (the program's own SPIR-V, apsi/shader): kinds per argument after the grid: 'f' Float,
   'i' Int (by value, push constants at pc_off), 'F' Buffer[Float], 'I' Buffer[Int] (lists or tensors) */
typedef struct { const char *name; const uint32_t *code; size_t nbytes; int nids; uint32_t local[3]; uint32_t pc_size;
                 int nargs; const char *kinds; const uint32_t *pc_off; const char *written; } AVkMeta;
A_CC AV a_vk_kernel(const AVkMeta *m, int n, AV *a, AV body);
/* parallel for of ordinary code as machine code (aot/native_loops.py): kinds as AGkVar (i f, D<n> / S<n>) */
typedef struct { int64_t (*fn)(int64_t *); const char *kinds; } ANLoopVar;
int a_native_loop(int nvar, const ANLoopVar *vars, int n, AV *a, AV *red);
int a_tensor_f64_view(AV v, int nd, double **p, int64_t *sh);   /* a host float64 tensor of rank nd: its data */
int a_gpu_kernels_run(const AGk *const *gs, int n, AV *a, AV rangers, AV *out);   /* rangers: (body, ranger 0, ranger 1, ...) */
extern A_LOCAL char *a_stack_lo; A_CC void a_stack_overflow(void); A_CC void a_stack_rearm(char *p);
#define A_STACK_CHECK(p) do { if ((char *)(p) < a_stack_lo) a_stack_overflow(); else if (!a_stack_lo) a_stack_rearm((char *)(p)); } while (0)
extern int a_perm; A_CC void a_need(int bit, const char *what); A_CC AV a_permissions(void);
A_CC AV a_as_unit(AV v, const int16_t *dim, const char *text, double scale);
typedef struct AIter { AObj h; int kind; AV src; int64_t pos, end, step; AV aux; } AIter;

/* ------------------------------------------------------------------ values */
#define A_NONE ((AV){.tw = T_NONE, .i = 0})
/* copy a value field by field: a whole-struct copy right after the fields were written stalls on store forwarding */
#ifdef __ANXC__                          /* an Apsi function's value slots: only it writes them (ANX keeps loads) */
#define A_FRAME_SLOTS(s) __builtin_anx_frame_slots(s)
#else
#define A_FRAME_SLOTS(s) ((void)0)
#endif
#define A_CP(d, s) do { AV a_cp_ = (s); (d).tw = a_cp_.tw; (d).i = a_cp_.i; } while (0)
static inline AV a_int(int64_t i) { AV v; v.tw = T_INT; v.i = i; return v; }
static inline AV a_float(double f) { AV v; v.tw = T_FLOAT; v.f = f; return v; }
static inline AV a_bool(int b) { AV v; v.tw = T_BOOL; v.i = b ? 1 : 0; return v; }
static inline AV a_obj(void *o) { AV v; v.tw = T_OBJ; v.o = (AObj *)o; return v; }
static inline int a_is(AV v, AKind k) { return v.t == T_OBJ && v.o->kind == k; }

/* ------------------------------------------------------------------ memory */
typedef struct AFrame { struct AFrame *prev; int n; AV *slots; const char *name; int pos; int mod; } AFrame;   /* pos: line << 12 | column; mod: the file (0: the program) */
A_CC void a_modules(const char **files, const char **sources, const unsigned char *internal, int n);
extern A_LOCAL AFrame *a_frame;
/* apsi_native debug: the program built with a hook after each statement's place (A_DBG), names of the frames'
   slots and of the globals; the debugger's prompt is a_dbg_stop's (apsi_rt.c) */
extern int a_dbg_on;
A_CC void a_dbg_stop(AFrame *fr); A_CC void a_dbg_fn(AFrame *fr, const char *const *names, int n);
A_CC void a_dbg_globals(AV *g, const char *const *names, const int *mods, int n);
#define A_DBG() do { if (a_dbg_on) a_dbg_stop(&fr); } while (0)
extern int a_unpack_from_dict;
A_CC int a_exc_matches_named(AV exc, AV cls, const char *name, int pos);
extern A_LOCAL size_t a_allocated, a_threshold, a_dev_since, a_dev_limit;
A_CC void a_gc_now(void);
/* reference counts (no collector): a_put stores a value into an object's field, list item or dict entry (the
   new value counted, the old one released); a_own counts a value put into fresh storage; a_drop releases one that
   leaves an object. An object whose count falls to 0 waits in a table for the next safe point, where it is freed
   unless a frame, a global or a temporary still holds it (its own references are released then, in turn). */
A_CC void a_zct(AObj *o);
static inline AObj *a_rc_of(AObj *o) {              /* an object's own fields' dict (x.__dict__) counts as the object */
    if (o->kind == O_DICT && ((struct ADict *)o)->owner) return ((struct ADict *)o)->owner;
    return o;
}
static inline void a_own(AV v) { if (v.t == T_OBJ && v.o) a_rc_of(v.o)->rc++; }
static inline void a_drop(AV v) { if (v.t == T_OBJ && v.o) { AObj *o = a_rc_of(v.o); if (--o->rc == 0) a_zct(o); } }
static inline void a_put(AV *slot, AV v) { a_own(v); AV old_ = *slot; *slot = v; a_drop(old_); }
static inline void a_own_n(const AV *v, int64_t n) { for (int64_t i = 0; i < n; i++) a_own(v[i]); }
static inline void a_drop_n(const AV *v, int64_t n) { for (int64_t i = 0; i < n; i++) a_drop(v[i]); }
static inline void a_fn_cell(AV f, int i, ACell *c) { ((AFunc *)f.o)->cells[i] = c; a_own(a_obj(c)); }   /* (made once) */
static inline void a_fn_default(AV f, int i, AV v) { ((AFunc *)f.o)->defaults[i] = v; a_own(v); }
static inline void a_gc_safe(void) { if (a_allocated > a_threshold || a_dev_since > a_dev_limit) a_gc_now(); }   /* the safe-point check, inline */
A_CC void a_gc_full(void);                       /* collect now (the card ran out of memory) */                      /* a safe point: collects when enough was allocated */
A_CC void a_root(AV *slots, int n);             /* module globals */
A_CC void *a_alloc(size_t size, AKind kind);

/* ------------------------------------------------------------------ exceptions */
typedef struct AHandler { jmp_buf jb; struct AHandler *prev; AFrame *frame; int ntmp, noff; } AHandler;
/* above 0 while a recursion that reached the machine-code stack floor runs in the ordinary body: functions compiled
   to machine code without @native then run their ordinary body too */
extern int apsi_native_off;
/* the runtime's own temporaries that must live across a call back into compiled code */
extern A_LOCAL AV *a_tmp; extern A_LOCAL int a_ntmp, a_tmpcap;
#define A_PUSH(v) do { AV a_pv_ = (v); if (a_ntmp >= a_tmpcap) a_overflow(); a_tmp[a_ntmp++] = a_pv_; } while (0)
A_CC void a_overflow(void);
#define A_TRY(h) ((h).prev = a_handler, (h).frame = a_frame, (h).ntmp = a_ntmp, (h).noff = apsi_native_off, a_handler = &(h), setjmp((h).jb))
extern A_LOCAL AHandler *a_handler;
extern AV a_exc;                           /* the exception being raised / handled (an instance) */
_Noreturn void a_raise(AV exc);
AV a_with_cause(AV e, AV cause);       /* raise e from cause */
_Noreturn void a_error(const char *type, const char *fmt, ...);
A_CC int a_exc_matches(AV exc, AV cls);
extern const char *a_file, *a_source;

/* ------------------------------------------------------------------ objects */
A_CC AV a_str(const char *s);
A_CC AV a_strn(const char *s, int64_t n);
A_CC AV a_bytes(const char *s, int64_t n);
A_CC AV a_cplx(double re, double im); A_CC AV a_cplx_binop(int op, AV a, AV b); A_CC AV a_cplx_neg(AV a); A_CC int a_cplx_eq(AV a, AV b);
A_CC char *a_cplx_text(AV v, int top); A_CC AV a_cplx_getitem(AV v, AV i); A_CC void a_cplx_setitem(AV v, AV i, AV x); A_CC int64_t a_cplx_len(AV v);
A_CC AV a_cplx_builtin(const char *name, int n, AV *a, struct ADict *kw); A_CC int a_cplx_wants(const char *name, int n, AV *a, struct ADict *kw);
A_CC AV a_dec_binop(int op, AV a, AV b); A_CC AV a_dec_unop(int op, AV a); A_CC int a_dec_cmp(AV a, AV b, int *ok); A_CC int a_dec_truthy(AV v);
A_CC char *a_dec_text(AV v); A_CC char *a_dec_format(AV v, const char *spec); A_CC uint64_t a_dec_hash(AV v); A_CC double a_dec_float(AV v);
A_CC int a_dec_wants(const char *name, int n, AV *a); A_CC AV a_dec_builtin(const char *name, int n, AV *a); A_CC AV a_dec_attr(AV v, const char *name);
A_CC AV a_cplx_attr(AV v, const char *name);
A_CC AV a_big_binop(int op, AV a, AV b); A_CC AV a_big_neg(AV a); A_CC char *a_big_text(AV v); A_CC char *a_big_format(AV v, const char *spec);
A_CC uint64_t a_big_hash(AV v); A_CC double a_big_float(AV v); A_CC AV a_big_parse(const char *s); A_CC AV a_big_from_double(double d); A_CC AV a_dec_from_big(AV a);
A_CC AV a_task_new(int n, AV *args, struct ADict *kw); A_CC int a_in_task(void); A_CC AV a_cplx_iter_list(AV v); A_CC const char *a_cplx_type(AV v);
A_CC void a_float_repr(double x, char *out, size_t cap); A_CC const char *a_tname(AV v); A_CC const char *a_type_label(AV v); A_CC void a_slice_bounds(AV slice, int64_t n, int64_t *lo, int64_t *hi, int64_t *st);
A_CC AV a_list(int64_t n, AV *items);
A_CC AV a_tuple(int64_t n, AV *items);
A_CC AV a_dict(void);
A_CC AV a_set(void);
A_CC AV a_range(int64_t a, int64_t b, int64_t step);
A_CC AV a_slice(AV lo, AV hi, AV step);
A_CC AV a_func(const char *name, AFnCode code, int ncells, int ndef);
A_CC ACell *a_cell(AV v);
A_CC AV a_func_fast(AV body, AFnCode code);
A_CC AV a_class(const char *name, AV base, int is_struct, int nfields, const char **fields);
A_CC AV a_builtin(const char *name, ABuiltinFn fn, AV self);
A_CC void a_dict_set(ADict *d, AV k, AV v);
A_CC int a_dict_get(ADict *d, AV k, AV *out);
A_CC int a_dict_del(ADict *d, AV k);
A_CC void a_list_append(AList *l, AV v);

/* ------------------------------------------------------------------ operations */
A_CC int a_truthy(AV v);
A_CC AV a_binop(int op, AV a, AV b);
A_CC AV a_unop(int op, AV a);
A_CC int a_compare_x(int op, AV a, AV b);
A_CC int a_eq(AV a, AV b);
A_CC uint64_t a_hash(AV v);
A_CC int a_contains(AV container, AV item);
A_CC AV a_getitem_x(AV o, AV i);
static inline AV a_getitem(AV o, AV i) {                  /* a list or tuple with a whole number: no call */
    if (o.t == T_OBJ && (o.o->kind == O_LIST || o.o->kind == O_TUPLE) && i.t == T_INT) {
        AList *l = (AList *)o.o; int64_t k = i.i < 0 ? i.i + l->len : i.i;
        if (k >= 0 && k < l->len) return l->v[k];
    }
    return a_getitem_x(o, i);
}
A_CC void a_setitem_x(AV o, AV i, AV v);
static inline void a_setitem(AV o, AV i, AV v) {          /* a list with a whole number: no call */
    if (o.t == T_OBJ && o.o->kind == O_LIST && i.t == T_INT) {
        AList *l = (AList *)o.o; int64_t k = i.i < 0 ? i.i + l->len : i.i;
        if (k >= 0 && k < l->len) { a_put(&l->v[k], v); return; }
    }
    a_setitem_x(o, i, v);
}
A_CC AV a_getitem2(AV o, AV i, AV j);          /* x[i, j]: 2-d tensors without a tuple */
A_CC void a_setitem2(AV o, AV i, AV j, AV v);
A_CC void a_delitem(AV o, AV i);
A_CC AV a_getattr(AV o, const char *name); A_CC AV a_inst_base(AV o);
A_CC void a_setattr(AV o, const char *name, AV v); A_CC void a_delattr(AV o, const char *name);
A_CC AV a_call_x(AV f, int n, AV *args, ADict *kw);
A_CC AV a_iter(AV o);
A_CC int a_next(AV it, AV *out);
A_CC int64_t a_len(AV o);
A_CC AV a_str1(AV v, AV f);
A_CC void a_dict_bump(AV d, AV k, AV dflt, AV r, AV getname);
A_CC AV a_len1(AV v, AV f);
A_CC AV a_to_str(AV v);
AV a_exe_path(void);   /* the running program's own file (absolute) */                         /* str(v) */
A_CC AV a_repr(AV v);
AV a_format(AV v, const char *spec);       /* f"{v:spec}" */
A_CC AV a_concat_strs(int n, AV *parts);
A_CC void a_unpack(AV v, int n, AV *out);
A_CC AV a_global_builtin(const char *name);     /* print, len, range, ... (NONE if unknown) */
A_CC int a_param(AFunc *f, int n, AV *args, ADict *kw, int i, const char *name, int ndefault_from, AV *out);
A_CC AV a_rest_args(int n, AV *args, int from);
A_CC ADict *a_rest_kw(ADict *kw, int nnames, const char **names);
A_CC int a_isinstance(AV v, AV cls);
A_CC AV a_super_attr(AV self, AV cls, const char *name);
A_CC void a_init(int argc, char **argv);
A_CC AV a_attr(AV o, const char *name);           /* o.name, AttributeError if missing */
A_CC AV a_attrk(AV o, AV key);
A_CC AV a_callattr_any(AV o, AV key, int n, AV *args, ADict *kw);                /* o.key with a prebuilt name string */
/* d.get(k[, default]) on a dict: here, without the method lookup and call (the commonest method of all) */
static inline AV a_callattr(AV o, AV key, int n, AV *args, ADict *kw) {
    if (!kw && (n == 1 || n == 2) && o.t == T_OBJ && o.o->kind == O_DICT) {
        const AStr *k = (const AStr *)key.o;
        if (k->len == 3 && k->s[0] == 'g' && k->s[1] == 'e' && k->s[2] == 't') {
            AV v;
            if (a_dict_get((ADict *)o.o, args[0], &v)) return v;
            return n > 1 ? args[1] : A_NONE;
        }
    }
    return a_callattr_any(o, key, n, args, kw);
}
A_CC void a_setattrk_x(AV o, AV key, AV v);
typedef struct { void *c, *k; int64_t i; } ASetIC;
extern A_LOCAL ASetIC a_set_ic[1024];
#define A_RESERVED 254                    /* the tag of a field an object's dict holds a place for, not yet set */
static inline void a_setattrk(AV o, AV key, AV v) {   /* o.key = v: the place this class keeps key in, inline */
    if (o.t == T_OBJ && o.o->kind == O_INST && key.t == T_OBJ) {
        AInst *s = (AInst *)o.o;
        ASetIC *ic = &a_set_ic[(((uintptr_t)s->cls >> 4) ^ ((uintptr_t)key.o >> 4)) & 1023];
        ADict *d = s->attrs;
        if (ic->c == (void *)s->cls && ic->k == (void *)key.o && ic->i < d->nent) {
            ADEnt *e = &d->e[ic->i];
            if (e->k.t == T_OBJ && e->k.o == key.o) {
                if (e->used) { a_put(&e->v, v); return; }
                if ((uint8_t)e->v.tw == A_RESERVED) { a_own(v); e->v = v; e->used = 1; d->len++; return; }
            }
        }
    }
    a_setattrk_x(o, key, v);
}
A_CC void a_setattrk_at_x(AV o, AV key, AV v, int pos);
extern A_LOCAL int32_t a_at_ic[4096];
/* a place (line << 12 | column) to its slot: line and column both count (the places of one line, or one column
   on many lines, do not share a slot) */
#define A_AT_SLOT(pos) ((((unsigned)(pos) >> 12) * 61u + (unsigned)(pos)) & 4095u)
static inline void a_setattrk_at(AV o, AV key, AV v, int pos) {   /* o.key = v at one place: the entry the place set
    last time (a_at_ic, shared with a_attrk_at), when o's class has no __setattr__ and no descriptors */
    if (o.t == T_OBJ && o.o->kind == O_INST) {
        AInst *s = (AInst *)o.o;
        if (s->cls->has_descr < 0 && s->cls->has_setattr < 0) {
            ADict *d = s->attrs; int64_t i = a_at_ic[A_AT_SLOT(pos)];
            if (i < d->nent) {
                ADEnt *e = &d->e[i];
                if (e->k.t == key.t && e->k.i == key.i) {
                    if (e->used) { a_put(&e->v, v); return; }
                    if ((uint8_t)e->v.tw == A_RESERVED) { a_own(v); e->v = v; e->used = 1; d->len++; return; }
                }
            }
        }
    }
    a_setattrk_at_x(o, key, v, pos);
}
A_CC AV a_call_spread(AV f, AV args, AV kw);      /* f(*args, **kw): a tuple/list and a dict (or None) */
A_CC AV a_inplace_any(int op, AV a, AV b);        /* a op= b: lists and dicts change in place */
A_CC AV a_range_val(AV start, AV end, int inclusive);
A_CC void a_unpack_star(AV v, int before, int after, AV *out);   /* a, *b, c = v */
A_CC AV a_gundef(const char *name);
A_CC AV a_fmt_spec(AV v, AV spec);
/* tensors and differentiation (apsi_tensor.c) */
A_CC void a_note_alloc(size_t bytes);
A_CC AV a_tensor_binop(int op, AV a, AV b);
A_CC AV a_tensor_neg(AV a);
A_CC AV a_tensor_binop_into(int op, AV a, AV b);
A_CC AV a_tensor_cmp(int op, AV a, AV b);
A_CC AV a_tensor_unary(int u, AV v);
A_CC AV a_tensor_where(AV c, AV a, AV b);
A_CC int a_tensor_truthy(AV v);
A_CC char *a_tensor_text(AV v, int top);
A_CC int64_t a_tensor_len(AV v);
A_CC AV a_tensor_getitem(AV v, AV i);
A_CC void a_tensor_setitem(AV v, AV i, AV x);
A_CC int a_tensor_eq(AV a, AV b);
A_CC double a_tensor_float(AV v);
A_CC AV a_tensor_attr(AV v, const char *name);
A_CC ABuiltinFn a_tensor_builtin(const char *name, int override_only);
A_CC void a_tensor_free(AObj *o);
A_CC void a_tensor_init(void);
static inline int a_is_tn(AV v) { return v.t == T_OBJ && (v.o->kind == O_TENSOR || v.o->kind == O_NODE); }
A_CC AV a_cmp_slow(int op, AV a, AV b);
A_CC AV a_gen_new(AFunc *fn, AFnCode body, int n, AV *args, ADict *kw);
A_CC AV a_coro_new(AFunc *fn, AFnCode body, int n, AV *args, ADict *kw);   /* an async fn's call */
A_CC AV a_await(AV x);
A_CC AV a_gen_step(AV g, AV send);
A_CC int a_is_coro(AV v);   /* a generator function's call */
A_CC AV a_yield_from(AV src); A_CC AV a_yield(AV v);                                                   /* yield v: the value sent back in */
A_CC int a_match_type(AV v, const char *t);
A_CC AV a_match_field(AV v, int i);
A_CC AV a_list_of(AV v);
A_CC AV a_cload(const char *path);
typedef struct ACSym { const char *name; void *fn; } ACSym;
A_CC AV a_cload_table(const ACSym *table);   /* the C sources built into this program, by name */
A_CC void *a_csym(AV lib, const char *name);
A_CC double a_c_f64(AV v); A_CC int64_t a_c_i64(AV v); A_CC const char *a_c_str(AV v);
A_CC void *a_tensor_ptr(AV v, int kind, const char *what);
/* for loops over a list or a tuple: the sequence itself and an index (no iterator object); anything else: its
   iterator (the index unused). As Python's list iterator: items appended during the loop are reached. */
static inline AV a_iter_seq(AV o, AV *pos) {
    pos->tw = T_INT; pos->i = 0;
    if (o.t == T_OBJ && (o.o->kind == O_LIST || o.o->kind == O_TUPLE)) return o;
    return a_iter(o);
}
static inline int a_next_seq(AV it, AV *pos, AV *out) {
    if (it.o->kind == O_LIST || it.o->kind == O_TUPLE) {
        AList *l = (AList *)it.o; if (pos->i >= l->len) return 0;
        *out = l->v[pos->i++]; return 1;
    }
    return a_next(it, out);
}
A_CC void a_module_fill(AV m, int n, const char **names, AV *vals); A_CC void a_class_ready(AV cls); A_CC AV a_module(const char *name, int n, const char **names, AV *vals);
A_CC uint64_t a_rand_u64(void); A_CC double a_rand_f(void); A_CC double a_rand_n(void); A_CC void a_seed(uint64_t x); A_CC int64_t a_rand_int(int64_t lo, int64_t hi); A_CC AV a_ellipsis(void); A_CC FILE *a_fopen_w(const char *path, const char *mode);
extern AV (*a_tensor_random)(int kind, int n, AV *shape, AV lo, AV hi);           /* o.name, AttributeError if missing */

enum { OP_ADD = 1, OP_SUB, OP_MUL, OP_DIV, OP_FLOORDIV, OP_MOD, OP_POW, OP_MATMUL, OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR,
       OP_NEG, OP_POS, OP_NOT, OP_INV,
       OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE, OP_IN, OP_NOTIN, OP_IS, OP_ISNOT };
static inline int a_compare(int op, AV a, AV b) {     /* x is y / x is not y: no call (builtins compare by what they wrap) */
    if ((op == OP_IS || op == OP_ISNOT) && !(a_is(a, O_BUILTIN) && a_is(b, O_BUILTIN)))
        return (a.t == b.t && (a.t == T_NONE || a.i == b.i)) == (op == OP_IS);
    return a_compare_x(op, a, b);
}

/* ------------------------------------------------------------------ fast paths the compiler inlines */
static inline AV a_add(AV a, AV b) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_add_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f + b.f); return a_binop(OP_ADD, a, b); }
static inline AV a_sub(AV a, AV b) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_sub_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f - b.f); return a_binop(OP_SUB, a, b); }
/* % and // on integers as Python has them (the result takes the divisor's sign); zero and the rest go the long way */
static inline AV a_mod(AV a, AV b) {
    if (a.t == T_INT && b.t == T_INT && b.i != 0 && b.i != -1) { int64_t r = a.i % b.i; if (r != 0 && ((r < 0) != (b.i < 0))) r += b.i; return a_int(r); }
    return a_binop(OP_MOD, a, b);
}
static inline AV a_floordiv(AV a, AV b) {
    if (a.t == T_INT && b.t == T_INT && b.i != 0 && b.i != -1) { int64_t q = a.i / b.i; if ((a.i % b.i != 0) && ((a.i < 0) != (b.i < 0))) q--; return a_int(q); }
    return a_binop(OP_FLOORDIV, a, b);
}
static inline AV a_mul(AV a, AV b) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_mul_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f * b.f); return a_binop(OP_MUL, a, b); }
/* a op b where a is a temporary nobody else holds: a tensor's buffer is reused */
static inline AV a_binop_tmp(int op, AV a, AV b) {
    if (a.t == T_OBJ && a.o->kind == O_TENSOR) return a_tensor_binop_into(op, a, b);
    switch (op) { case OP_ADD: return a_add(a, b); case OP_SUB: return a_sub(a, b); case OP_MUL: return a_mul(a, b); default: return a_binop(op, a, b); }
}
static inline int a_lt(AV a, AV b) { if (a.t == T_INT && b.t == T_INT) return a.i < b.i; if (a.t == T_FLOAT && b.t == T_FLOAT) return a.f < b.f; return a_compare(OP_LT, a, b); }
static inline int a_le(AV a, AV b) { if (a.t == T_INT && b.t == T_INT) return a.i <= b.i; if (a.t == T_FLOAT && b.t == T_FLOAT) return a.f <= b.f; return a_compare(OP_LE, a, b); }
static inline int a_gt(AV a, AV b) { if (a.t == T_INT && b.t == T_INT) return a.i > b.i; if (a.t == T_FLOAT && b.t == T_FLOAT) return a.f > b.f; return a_compare(OP_GT, a, b); }
static inline int a_ge(AV a, AV b) { if (a.t == T_INT && b.t == T_INT) return a.i >= b.i; if (a.t == T_FLOAT && b.t == T_FLOAT) return a.f >= b.f; return a_compare(OP_GE, a, b); }
static inline int a_eqf(AV a, AV b) { if (a.t == T_INT && b.t == T_INT) return a.i == b.i; return a_eq(a, b); }
static inline AV a_cmpv(int op, AV a, AV b) {
    if (a.t == T_INT && b.t == T_INT) switch (op) { case OP_LT: return a_bool(a.i < b.i); case OP_LE: return a_bool(a.i <= b.i); case OP_GT: return a_bool(a.i > b.i); case OP_GE: return a_bool(a.i >= b.i); case OP_EQ: return a_bool(a.i == b.i); case OP_NE: return a_bool(a.i != b.i); default: break; }
    if (a.t == T_FLOAT && b.t == T_FLOAT) switch (op) { case OP_LT: return a_bool(a.f < b.f); case OP_LE: return a_bool(a.f <= b.f); case OP_GT: return a_bool(a.f > b.f); case OP_GE: return a_bool(a.f >= b.f); case OP_EQ: return a_bool(a.f == b.f); case OP_NE: return a_bool(a.f != b.f); default: break; }
    if (op == OP_EQ || op == OP_NE) {                     /* text against text, and none against plain values: no call */
        int ne = op == OP_NE;
        if (a.t == T_OBJ && b.t == T_OBJ && a.o->kind == O_STR && b.o->kind == O_STR) {
            const struct AStr *x = (const struct AStr *)a.o, *y = (const struct AStr *)b.o;
            return a_bool((x == y || (x->len == y->len && !memcmp(x->s, y->s, (size_t)x->len))) != ne);
        }
        if (a.t == T_NONE || b.t == T_NONE) {
            AV o = a.t == T_NONE ? b : a;
            if (o.t == T_NONE) return a_bool(!ne);
            if (o.t != T_OBJ || o.o->kind == O_STR || o.o->kind == O_LIST || o.o->kind == O_DICT || o.o->kind == O_TUPLE) return a_bool(ne);
        }
    }
    return a_cmp_slow(op, a, b);
}
/* The same operations with the place they are written at (line << 12 | column): the fast paths are unchanged; only
   the general path records the place while it runs, so an error there is reported at the operator, the '[' or the
   attribute's name, as apsi run does (and the statement's place is back afterwards). */
A_CC AV a_binop_at_x(int op, AV a, AV b, int pos);
static inline AV a_binop_at(int op, AV a, AV b, int pos) {      /* x / y of two numbers: no call (as + - *) */
    if (op == OP_DIV) {
        if (a.t == T_FLOAT && b.t == T_FLOAT && b.f != 0.0) return a_float(a.f / b.f);
        if (a.t == T_FLOAT && b.t == T_INT && b.i != 0 && b.i > -(1LL << 53) && b.i < (1LL << 53)) return a_float(a.f / (double)b.i);
        if (a.t == T_INT && b.t == T_FLOAT && b.f != 0.0 && a.i > -(1LL << 53) && a.i < (1LL << 53)) return a_float((double)a.i / b.f);
        if (a.t == T_INT && b.t == T_INT && b.i != 0 && a.i > -(1LL << 53) && a.i < (1LL << 53) && b.i > -(1LL << 53) && b.i < (1LL << 53))
            return a_float((double)a.i / (double)b.i);   /* (exact below 2^53: correctly rounded, as Python) */
    }
    return a_binop_at_x(op, a, b, pos);
}
A_CC AV a_cmp_at(int op, AV a, AV b, int pos);
A_CC AV a_getitem_at_slow(AV o, AV i, int pos);
A_CC AV a_getitem2_at(AV o, AV i, AV j, int pos);
A_CC AV a_attrk_at_x(AV o, AV key, int pos);
extern A_LOCAL int32_t a_at_ic[4096];
static inline AV a_attrk_at(AV o, AV key, int pos) {   /* o.key at one place: the entry the place found last time, inline */
    if (o.t == T_OBJ && o.o->kind == O_INST) {
        ADict *d = ((AInst *)o.o)->attrs; int64_t i = a_at_ic[A_AT_SLOT(pos)];
        if (i < d->nent) {
            ADEnt *e = &d->e[i];
            if (e->used && e->k.t == key.t && e->k.i == key.i && !(e->v.t == T_OBJ && e->v.o->kind == O_INST && ((AInst *)e->v.o)->cls->dkind != 1)) return e->v;
        }
    }
    return a_attrk_at_x(o, key, pos);
}
/* the same with the object, the key (and the value) read through pointers, where they are used: frame slots and
   K[] (generated code); nothing of theirs is held in registers across the code around */
static inline AV a_attrk_atp(const AV *op, const AV *kp, int pos) {
    AV o = *op;
    if (o.t == T_OBJ && o.o->kind == O_INST) {
        ADict *d = ((AInst *)o.o)->attrs; int64_t i = a_at_ic[A_AT_SLOT(pos)];
        if (i < d->nent) {
            ADEnt *e = &d->e[i];
            if (e->used && e->k.i == kp->i && e->k.t == kp->t &&
                !(e->v.t == T_OBJ && e->v.o->kind == O_INST && ((AInst *)e->v.o)->cls->dkind != 1)) return e->v;
        }
    }
    return a_attrk_at_x(*op, *kp, pos);
}
static inline void a_setattrk_atp(const AV *op, const AV *kp, const AV *vp, int pos) {
    if (op->t == T_OBJ && op->o->kind == O_INST) {
        AInst *s = (AInst *)op->o;
        if ((s->cls->has_descr & s->cls->has_setattr) < 0) {   /* (both known false: -1) */
            ADict *d = s->attrs; int64_t i = a_at_ic[A_AT_SLOT(pos)];
            if (i < d->nent) {
                ADEnt *e = &d->e[i];
                if (e->k.i == kp->i && e->k.t == kp->t) {
                    if (e->used) { a_put(&e->v, *vp); return; }
                    if ((uint8_t)e->v.tw == A_RESERVED) { a_own(*vp); e->v = *vp; e->used = 1; d->len++; return; }
                }
            }
        }
    }
    a_setattrk_at_x(*op, *kp, *vp, pos);
}
/* a op= b: two Ints or two Floats here (no call), everything else in a_inplace_any */
static inline AV a_inplace(int op, AV a, AV b) {
    int64_t r;
    if (a.t == T_INT && b.t == T_INT) {
        if (op == OP_ADD && !__builtin_add_overflow(a.i, b.i, &r)) return a_int(r);
        if (op == OP_SUB && !__builtin_sub_overflow(a.i, b.i, &r)) return a_int(r);
        if (op == OP_MUL && !__builtin_mul_overflow(a.i, b.i, &r)) return a_int(r);
    } else if (a.t == T_FLOAT && b.t == T_FLOAT) {
        if (op == OP_ADD) return a_float(a.f + b.f);
        if (op == OP_SUB) return a_float(a.f - b.f);
        if (op == OP_MUL) return a_float(a.f * b.f);
    }
    return a_inplace_any(op, a, b);
}
static inline AV a_add_at(AV a, AV b, int pos) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_add_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f + b.f); return a_binop_at(OP_ADD, a, b, pos); }
static inline AV a_sub_at(AV a, AV b, int pos) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_sub_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f - b.f); return a_binop_at(OP_SUB, a, b, pos); }
static inline AV a_mul_at(AV a, AV b, int pos) { int64_t r; if (a.t == T_INT && b.t == T_INT && !__builtin_mul_overflow(a.i, b.i, &r)) return a_int(r); if (a.t == T_FLOAT && b.t == T_FLOAT) return a_float(a.f * b.f); return a_binop_at(OP_MUL, a, b, pos); }
static inline AV a_mod_at(AV a, AV b, int pos) {
    if (a.t == T_INT && b.t == T_INT && b.i != 0 && b.i != -1) { int64_t r = a.i % b.i; if (r != 0 && ((r < 0) != (b.i < 0))) r += b.i; return a_int(r); }
    return a_binop_at(OP_MOD, a, b, pos);
}
static inline AV a_floordiv_at(AV a, AV b, int pos) {
    if (a.t == T_INT && b.t == T_INT && b.i != 0 && b.i != -1) { int64_t q = a.i / b.i; if ((a.i % b.i != 0) && ((a.i < 0) != (b.i < 0))) q--; return a_int(q); }
    return a_binop_at(OP_FLOORDIV, a, b, pos);
}
static inline AV a_binop_tmp_at(int op, AV a, AV b, int pos) {
    if (a.t == T_OBJ && a.o->kind == O_TENSOR) { int o = a_frame->pos; a_frame->pos = pos; AV r = a_tensor_binop_into(op, a, b); a_frame->pos = o; return r; }
    switch (op) { case OP_ADD: return a_add_at(a, b, pos); case OP_SUB: return a_sub_at(a, b, pos); case OP_MUL: return a_mul_at(a, b, pos); default: return a_binop_at(op, a, b, pos); }
}
static inline AV a_cmpv_at(int op, AV a, AV b, int pos) {
    if ((a.t == T_INT && b.t == T_INT) || (a.t == T_FLOAT && b.t == T_FLOAT)) return a_cmpv(op, a, b);
    if ((op == OP_EQ || op == OP_NE) && ((a.t == T_OBJ && b.t == T_OBJ && a.o->kind == O_STR && b.o->kind == O_STR) || a.t == T_NONE || b.t == T_NONE)) {
        AV o = a.t == T_NONE ? b : a;
        if (o.t != T_OBJ || o.o->kind == O_STR || o.o->kind == O_LIST || o.o->kind == O_DICT || o.o->kind == O_TUPLE) return a_cmpv(op, a, b);
    }
    return a_cmp_at(op, a, b, pos);
}
static inline AV a_getitem_at(AV o, AV i, int pos) {      /* a list or tuple read with a whole number: no call */
    if (o.t == T_OBJ && (o.o->kind == O_LIST || o.o->kind == O_TUPLE) && i.t == T_INT) {
        AList *l = (AList *)o.o; int64_t k = i.i < 0 ? i.i + l->len : i.i;
        if (k >= 0 && k < l->len) return l->v[k];
    }
    return a_getitem_at_slow(o, i, pos);
}
static inline int a_test(AV v) { if (v.t == T_BOOL || v.t == T_INT) return v.i != 0; return a_truthy(v); }
static inline AV a_call(AV f, int n, AV *args, ADict *kw) {   /* f(...): a function's code called directly */
    if (f.t == T_OBJ && f.o->kind == O_FUNC) { AFunc *fn = (AFunc *)f.o; return fn->code(fn, n, args, kw); }
    return a_call_x(f, n, args, kw);
}
static inline AV a_gload(AV v, const char *name) { return (uint8_t)v.tw == 255 ? a_gundef(name) : v; }
AV a_lundef(const char *name);
static inline AV a_lload(AV v, const char *name) { return (uint8_t)v.tw == 255 ? a_lundef(name) : v; }   /* a deleted local */
static inline AV a_undef(void) { AV v; v.tw = 255; v.i = 0; return v; }
#endif
