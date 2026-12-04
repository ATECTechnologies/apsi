/* SQLite for native programs (`use db` → db.sqlite): the SQLite library the system already has, loaded when first
   used (Windows 10+: winsqlite3.dll; Linux: libsqlite3.so.0; macOS: libsqlite3.dylib; APSI_SQLITE names another),
   so nothing is linked in and nothing has to be installed. __sqlite(op, ...) returns ("error", message) on failure
   so the library raises its own DatabaseError. Included at the end of apsi_tensor.c. */
#ifndef _WIN32
#include <dlfcn.h>
#endif

typedef struct sqlite3 sqlite3; typedef struct sqlite3_stmt sqlite3_stmt;
static struct {
    int state; void *lib; char path[512];
    int (*open_v2)(const char *, sqlite3 **, int, const char *);
    int (*close_v2)(sqlite3 *);
    int (*prepare_v2)(sqlite3 *, const char *, int, sqlite3_stmt **, const char **);
    int (*step)(sqlite3_stmt *); int (*finalize)(sqlite3_stmt *);
    int (*column_count)(sqlite3_stmt *); const char *(*column_name)(sqlite3_stmt *, int);
    int (*column_type)(sqlite3_stmt *, int); long long (*column_int64)(sqlite3_stmt *, int);
    double (*column_double)(sqlite3_stmt *, int); const unsigned char *(*column_text)(sqlite3_stmt *, int);
    int (*column_bytes)(sqlite3_stmt *, int); const void *(*column_blob)(sqlite3_stmt *, int);
    int (*bind_int64)(sqlite3_stmt *, int, long long); int (*bind_double)(sqlite3_stmt *, int, double);
    int (*bind_text)(sqlite3_stmt *, int, const char *, int, void (*)(void *)); int (*bind_null)(sqlite3_stmt *, int);
    int (*bind_blob)(sqlite3_stmt *, int, const void *, int, void (*)(void *));
    int (*bind_parameter_count)(sqlite3_stmt *);
    const char *(*errmsg)(sqlite3 *); int (*changes)(sqlite3 *);
    int (*exec)(sqlite3 *, const char *, void *, void *, char **); void (*free_)(void *);
    int (*busy_timeout)(sqlite3 *, int);
    int (*reset)(sqlite3_stmt *); int (*clear_bindings)(sqlite3_stmt *);
} sq;

static void *sq_try(const char *p) {
#ifdef _WIN32
    return (void *)LoadLibraryA(p);
#else
    return dlopen(p, RTLD_NOW | RTLD_LOCAL);
#endif
}
static void *sq_sym(const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)sq.lib, name);
#else
    return dlsym(sq.lib, name);
#endif
}
static int sq_load(void) {
    if (sq.state) return sq.state > 0;
    sq.state = -1;
    const char *env = getenv("APSI_SQLITE");
#ifdef _WIN32
    const char *cands[] = {env, "winsqlite3.dll", "sqlite3.dll", NULL};
#elif defined(__APPLE__)
    const char *cands[] = {env, "libsqlite3.dylib", "/usr/lib/libsqlite3.dylib", "libsqlite3.0.dylib", NULL};
#else
    const char *cands[] = {env, "libsqlite3.so.0", "libsqlite3.so", NULL};
#endif
    for (int i = 0; i < (int)(sizeof cands / sizeof *cands); i++) {
        if (i > 0 && !cands[i]) break;
        if (!cands[i] || !*cands[i]) continue;
        if ((sq.lib = sq_try(cands[i]))) { snprintf(sq.path, sizeof sq.path, "%s", cands[i]); break; }
    }
    if (!sq.lib) return 0;
    #define SQ(f, n) *(void **)&sq.f = sq_sym("sqlite3_" n)
    SQ(open_v2, "open_v2"); SQ(close_v2, "close_v2"); SQ(prepare_v2, "prepare_v2"); SQ(step, "step"); SQ(finalize, "finalize");
    SQ(column_count, "column_count"); SQ(column_name, "column_name"); SQ(column_type, "column_type");
    SQ(column_int64, "column_int64"); SQ(column_double, "column_double"); SQ(column_text, "column_text");
    SQ(column_bytes, "column_bytes"); SQ(column_blob, "column_blob"); SQ(bind_int64, "bind_int64");
    SQ(bind_double, "bind_double"); SQ(bind_text, "bind_text"); SQ(bind_null, "bind_null"); SQ(bind_blob, "bind_blob");
    SQ(bind_parameter_count, "bind_parameter_count"); SQ(errmsg, "errmsg"); SQ(changes, "changes"); SQ(exec, "exec");
    SQ(free_, "free"); SQ(busy_timeout, "busy_timeout"); SQ(reset, "reset"); SQ(clear_bindings, "clear_bindings");
    #undef SQ
    if (!sq.open_v2 || !sq.prepare_v2 || !sq.step || !sq.finalize || !sq.column_text || !sq.bind_text || !sq.exec || !sq.errmsg) return 0;
    sq.state = 1; return 1;
}
static AV sq_err(const char *msg) { AV parts[2] = {a_str("error"), a_str(msg ? msg : "SQLite error")}; return a_tuple(2, parts); }
static sqlite3 *sq_handle(AV h) { if (h.t != T_INT || !h.i) a_error("ValueError", "this SQLite connection is closed"); return (sqlite3 *)(intptr_t)h.i; }

/* the statements Python's sqlite3 counts rows for */
static int sq_is_dml(const char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '(') s++;
    const char *kw[] = {"insert", "update", "delete", "replace"};
    for (int i = 0; i < 4; i++) { size_t n = strlen(kw[i]); int ok = 1; for (size_t j = 0; j < n; j++) { char c = s[j]; if (c >= 'A' && c <= 'Z') c = (char)(c + 32); if (c != kw[i][j]) { ok = 0; break; } } if (ok) return 1; }
    return 0;
}

/* Prepared statements kept for the next query with the same SQL on the same connection (each thread its own few):
   a server asks the same few queries again and again, and preparing (parsing and planning) cost about as much as
   running them. A statement is reset, not finalized, after use; closing any connection drops every kept statement
   (sq_gen), so a new connection at the same address never meets an old statement. */
#define SQ_KEEP 64
typedef struct { sqlite3 *db; char *sql; size_t len; uint64_t h, used, gen; sqlite3_stmt *st; int busy; } SqKept;
static _Thread_local SqKept sq_kept[SQ_KEEP];
static _Thread_local uint64_t sq_tick;
static volatile uint64_t sq_gen = 1;
static uint64_t sq_hash(const char *s, size_t n) { uint64_t h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ULL; return h; }
static void sq_drop(SqKept *k) { if (k->st) sq.finalize(k->st); free(k->sql); memset(k, 0, sizeof *k); }
static sqlite3_stmt *sq_take(sqlite3 *db, const char *sql, size_t len, uint64_t h, int *slot) {
    *slot = -1;
    for (int i = 0; i < SQ_KEEP; i++) {
        SqKept *k = &sq_kept[i];
        if (!k->st) continue;
        if (k->gen != sq_gen) { if (!k->busy) sq_drop(k); continue; }
        if (!k->busy && k->db == db && k->h == h && k->len == len && !memcmp(k->sql, sql, len)) {
            k->busy = 1; *slot = i; return k->st;           /* in use: it stays in its place, marked busy */
        }
    }
    return NULL;
}
/* a kept statement that failed: finalized and its place freed */
static void sq_fail(sqlite3_stmt *st, int slot) {
    if (slot >= 0) { SqKept *k = &sq_kept[slot]; free(k->sql); memset(k, 0, sizeof *k); }
    sq.finalize(st);
}
/* a kept statement that ran: reset for the next time, no copy and no malloc */
static void sq_back(sqlite3_stmt *st, int slot) {
    SqKept *k = &sq_kept[slot];
    if (k->gen != sq_gen || !sq.reset || sq.reset(st) != 0) { sq_fail(st, slot); return; }
    if (sq.clear_bindings) sq.clear_bindings(st);
    k->busy = 0; k->used = ++sq_tick;
}
static void sq_keep(sqlite3 *db, const char *sql, size_t len, uint64_t h, sqlite3_stmt *st) {
    if (!sq.reset || sq.reset(st) != 0) { sq.finalize(st); return; }
    if (sq.clear_bindings) sq.clear_bindings(st);
    int slot = 0;
    for (int i = 0; i < SQ_KEEP; i++) {
        if (!sq_kept[i].st) { slot = i; break; }
        if (sq_kept[i].busy) continue;
        if (sq_kept[slot].busy || sq_kept[i].used < sq_kept[slot].used) slot = i;
    }
    if (sq_kept[slot].busy) { sq.finalize(st); return; }
    SqKept *k = &sq_kept[slot];
    if (k->st) sq_drop(k);
    char *copy = (char *)malloc(len + 1);
    if (!copy) { sq.finalize(st); return; }
    memcpy(copy, sql, len + 1);
    k->db = db; k->sql = copy; k->len = len; k->h = h; k->st = st; k->used = ++sq_tick; k->gen = sq_gen;
}
static void sq_forget(void) {
    sq_gen++;
    for (int i = 0; i < SQ_KEEP; i++) if (sq_kept[i].st && !sq_kept[i].busy) sq_drop(&sq_kept[i]);
}

static AV sq_query(AV hv, AV sqlv, AV params) {
    sqlite3 *db = sq_handle(hv); const char *sql = ((AStr *)sqlv.o)->s; size_t sql_len = ((AStr *)sqlv.o)->len;
    uint64_t sql_h = sq_hash(sql, sql_len);
    int slot; sqlite3_stmt *st = sq_take(db, sql, sql_len, sql_h, &slot); const char *tail = NULL;
    if (!st) {
        if (sq.prepare_v2(db, sql, -1, &st, &tail) != 0) return sq_err(sq.errmsg(db));
        if (tail) { const char *t = tail; while (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r' || *t == ';') t++; if (*t) { sq.finalize(st); return sq_err("You can only execute one statement at a time."); } }
    }
    if (!st) { AV parts[4] = {a_list(0, NULL), a_list(0, NULL), a_int(-1), a_bool(0)}; return a_tuple(4, parts); }
    AList *pl = a_is(params, O_LIST) || a_is(params, O_TUPLE) ? (AList *)params.o : NULL;
    int np = sq.bind_parameter_count ? sq.bind_parameter_count(st) : 0;
    if (pl && pl->len != np) {
        sq_fail(st, slot); char m[160];
        snprintf(m, sizeof m, "Incorrect number of bindings supplied. The current statement uses %d, and there are %lld supplied.", np, (long long)pl->len);
        return sq_err(m);
    }
    for (int i = 0; pl && i < np; i++) {
        AV v = pl->v[i]; int rc = 0;
        if (v.t == T_NONE) rc = sq.bind_null(st, i + 1);
        else if (v.t == T_INT || v.t == T_BOOL) rc = sq.bind_int64(st, i + 1, (long long)v.i);
        else if (v.t == T_FLOAT) rc = sq.bind_double(st, i + 1, v.f);
        else if (a_is(v, O_BYTEARRAY) && sq.bind_blob) rc = sq.bind_blob(st, i + 1, ((AStr *)((ABArr *)v.o)->data.o)->s, (int)((AStr *)((ABArr *)v.o)->data.o)->len, (void (*)(void *))(intptr_t)-1);
        else if (a_is(v, O_BYTES) && sq.bind_blob) rc = sq.bind_blob(st, i + 1, ((AStr *)v.o)->s, (int)((AStr *)v.o)->len, (void (*)(void *))(intptr_t)-1);
        else if (a_is(v, O_STR)) rc = sq.bind_text(st, i + 1, ((AStr *)v.o)->s, (int)((AStr *)v.o)->len, (void (*)(void *))(intptr_t)-1);
        else { AV s = a_to_str(v); rc = sq.bind_text(st, i + 1, ((AStr *)s.o)->s, (int)((AStr *)s.o)->len, (void (*)(void *))(intptr_t)-1); }
        if (rc) { AV e = sq_err(sq.errmsg(db)); sq_fail(st, slot); return e; }
    }
    int nc = sq.column_count(st), sp = a_ntmp;
    AV cols = a_list(0, NULL); A_PUSH(cols); AV rows = a_list(0, NULL); A_PUSH(rows);
    for (int j = 0; j < nc; j++) a_list_append((AList *)cols.o, a_str(sq.column_name(st, j)));
    for (;;) {
        int rc = sq.step(st);
        if (rc == 101) break;                                   /* SQLITE_DONE */
        if (rc != 100) { AV e = sq_err(sq.errmsg(db)); sq_fail(st, slot); a_ntmp = sp; return e; }   /* not SQLITE_ROW */
        if (!nc) continue;
        AV row = a_list(0, NULL); A_PUSH(row);
        for (int j = 0; j < nc; j++) {
            int t = sq.column_type(st, j); AV v;
            if (t == 1) v = a_int(sq.column_int64(st, j));
            else if (t == 2) v = a_float(sq.column_double(st, j));
            else if (t == 5) v = A_NONE;
            else if (t == 4) { const void *s = sq.column_blob(st, j); int n = sq.column_bytes(st, j); v = a_bytes(s ? (const char *)s : "", n); }
            else { const unsigned char *s = sq.column_text(st, j); int n = sq.column_bytes(st, j); v = a_strn(s ? (const char *)s : "", n); }
            a_list_append((AList *)row.o, v);
        }
        a_list_append((AList *)rows.o, row); a_ntmp--;
    }
    int dml = sq_is_dml(sql);
    int changed = dml && sq.changes ? sq.changes(db) : -1;
    if (slot >= 0) sq_back(st, slot); else sq_keep(db, sql, sql_len, sql_h, st);
    AV parts[4] = {cols, rows, a_int(changed), a_bool(dml)};
    AV r = a_tuple(4, parts); a_ntmp = sp; return r;
}

BI(lb_sqlite) {
    (void)self; (void)kw; const char *op = lib_str(a[0], "sqlite")->s;
    if (!strcmp(op, "library")) return sq_load() ? a_str(sq.path) : A_NONE;
    if (!strcmp(op, "dicts")) {          /* (names, rows) -> one dict per row, made here rather than by dict(zip(...)) */
        if (n < 3 || !a_is(a[1], O_LIST) || !a_is(a[2], O_LIST)) return A_NONE;
        AList *names = (AList *)a[1].o, *rows = (AList *)a[2].o;
        AV out = a_list(0, NULL); A_PUSH(out);
        for (int64_t i = 0; i < rows->len; i++) {
            AV r = rows->v[i]; if (!(a_is(r, O_LIST) || a_is(r, O_TUPLE))) continue;
            AList *vals = (AList *)r.o; AV d = a_dict(); A_PUSH(d);
            for (int64_t k = 0; k < names->len && k < vals->len; k++) a_dict_set((ADict *)d.o, names->v[k], vals->v[k]);
            a_list_append((AList *)out.o, d); a_ntmp--;
        }
        return out;
    }
    if (!sq_load()) return sq_err("no SQLite library was found on this computer (Windows 10 and later have winsqlite3.dll; "
                                  "on Linux install libsqlite3; APSI_SQLITE can name the library file)");
    if (!strcmp(op, "open")) {
        sqlite3 *db = NULL; const char *path = lib_str(a[1], "sqlite")->s;
        int rc = sq.open_v2(path, &db, 0x00000002 | 0x00000004 | 0x00010000, NULL);   /* READWRITE | CREATE | FULLMUTEX */
        if (rc) { AV e = sq_err(db ? sq.errmsg(db) : "cannot open the database"); if (db) sq.close_v2(db); return e; }
        if (sq.busy_timeout) sq.busy_timeout(db, 5000);
        return a_int((int64_t)(intptr_t)db);
    }
    if (!strcmp(op, "query")) return sq_query(a[1], a[2], n > 3 ? a[3] : A_NONE);
    if (!strcmp(op, "exec")) {
        char *err = NULL; int rc = sq.exec(sq_handle(a[1]), lib_str(a[2], "sqlite")->s, NULL, NULL, &err);
        if (rc) { AV e = sq_err(err ? err : sq.errmsg(sq_handle(a[1]))); if (err && sq.free_) sq.free_(err); return e; }
        return A_NONE;
    }
    if (!strcmp(op, "close")) { if (a[1].t == T_INT && a[1].i) { sq_forget(); sq.close_v2((sqlite3 *)(intptr_t)a[1].i); } return A_NONE; }
    a_error("ValueError", "unknown sqlite operation '%s'", op);
}
