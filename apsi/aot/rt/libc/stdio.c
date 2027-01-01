/* Apsi's C library: streams (FILE), printf and scanf.
   A stream is a file descriptor with a buffer (full, line or none), or a memory stream (open_memstream). printf's
   digits come from ANX's own exact formatter (anxc/support/anx_printf.c: the same digits on every system). */
#include "sys.h"
#include <stdarg.h>
#include "../../../anxc/support/anx_printf.c"

void *malloc(size_t); void *realloc(void *, size_t); void free(void *);
void *memcpy(void *, const void *, size_t); void *memchr(const void *, int, size_t); size_t strlen(const char *);
void *memmove(void *, const void *, size_t);
char *strerror(int);
double strtod(const char *, char **); long long strtoll(const char *, char **, int);
unsigned long long strtoull(const char *, char **, int);

#define F_READ 1
#define F_WRITE 2
#define F_APPEND 4
#define F_MEM 8
#define F_EOF 16
#define F_ERR 32
#define F_OWNBUF 64

typedef struct _ANX_FILE {
    int fd, flags, mode;            /* mode: 0 none yet, 1 reading, 2 writing */
    int bufmode;                    /* 0 full, 1 line, 2 none */
    unsigned char *buf;
    size_t cap, wpos, rpos, rlen;
    int ungot;                      /* a character given back by ungetc (-1: none) */
    char **mp; size_t *msz;         /* a memory stream's caller's pointer and size */
    size_t mlen;
    volatile int lock;
    int pid;                        /* popen's child */
    struct _ANX_FILE *next;
} FILE;

static FILE f_in, f_out, f_err;
FILE *stdin = &f_in, *stdout = &f_out, *stderr = &f_err;
static FILE *files;                 /* every open stream (flushed at exit) */
static volatile int files_lock;

static long sys_write(int fd, const void *b, size_t n) { return __ret(__sc3(SYS_write, fd, b, n)); }

void __stdio_init(void) {
    f_in.fd = 0; f_in.flags = F_READ; f_in.ungot = -1;
    f_out.fd = 1; f_out.flags = F_WRITE; f_out.ungot = -1;
    f_err.fd = 2; f_err.flags = F_WRITE; f_err.ungot = -1; f_err.bufmode = 2;
    unsigned char ws[60];
    f_out.bufmode = __sc3(SYS_ioctl, 1, 0x5401, ws) == 0 ? 1 : 0;   /* TCGETS: a terminal is line-buffered */
    f_in.next = &f_out; f_out.next = &f_err; files = &f_in;
}

static int ensure_buf(FILE *f) {
    if (f->buf) return 0;
    f->cap = f->bufmode == 2 ? 1 : 65536;
    f->buf = (unsigned char *)malloc(f->cap);
    if (!f->buf) { f->flags |= F_ERR; return -1; }
    f->flags |= F_OWNBUF;
    return 0;
}

static int flush_locked(FILE *f) {
    if (f->mode == 2 && !(f->flags & F_MEM)) {
        size_t k = 0;
        while (k < f->wpos) {
            long r = sys_write(f->fd, f->buf + k, f->wpos - k);
            if (r < 0) { if (*__errno_location() == 4) continue; f->flags |= F_ERR; f->wpos = 0; return -1; }
            k += (size_t)r;
        }
        f->wpos = 0;
    } else if (f->mode == 1 && !(f->flags & F_MEM)) {
        long back = (long)(f->rlen - f->rpos);             /* (what was read ahead is given back to the file) */
        if (back) __sc3(SYS_lseek, f->fd, -back, 1);
        f->rpos = f->rlen = 0;
        f->ungot = -1;
    }
    return 0;
}
int fflush(FILE *f) {
    if (!f) { __stdio_flush_all(); return 0; }
    __lock(&f->lock);
    int r = flush_locked(f);
    if (f->mode == 1) f->mode = 0;
    __unlock(&f->lock);
    return r;
}
int fflush_unlocked(FILE *f) { return fflush(f); }
void __stdio_flush_all(void) {
    for (FILE *f = files; f; f = f->next)
        if (f->mode == 2) { __lock(&f->lock); flush_locked(f); __unlock(&f->lock); }
}

static int mem_put(FILE *f, const void *p, size_t n) {
    size_t need = f->mlen + n + 1;
    if (need > f->cap) {
        size_t c = f->cap ? f->cap : 256;
        while (c < need) c *= 2;
        unsigned char *nb = (unsigned char *)realloc(f->buf, c);
        if (!nb) { f->flags |= F_ERR; return -1; }
        f->buf = nb; f->cap = c;
    }
    memcpy(f->buf + f->mlen, p, n);
    f->mlen += n;
    f->buf[f->mlen] = 0;
    *f->mp = (char *)f->buf; *f->msz = f->mlen;
    return 0;
}

static size_t write_locked(FILE *f, const unsigned char *p, size_t n) {
    if (!(f->flags & F_WRITE)) { f->flags |= F_ERR; *__errno_location() = 9; return 0; }
    if (f->flags & F_MEM) { f->mode = 2; return mem_put(f, p, n) ? 0 : n; }
    if (f->mode == 1) flush_locked(f);
    f->mode = 2;
    if (f->bufmode == 2 || n >= 65536) {               /* unbuffered, or more than a buffer: straight out */
        if (flush_locked(f)) return 0;
        size_t k = 0;
        while (k < n) {
            long r = sys_write(f->fd, p + k, n - k);
            if (r < 0) { if (*__errno_location() == 4) continue; f->flags |= F_ERR; return k; }
            k += (size_t)r;
        }
        return n;
    }
    if (ensure_buf(f)) return 0;
    size_t k = 0;
    while (k < n) {
        size_t room = f->cap - f->wpos, m = n - k < room ? n - k : room;
        memcpy(f->buf + f->wpos, p + k, m);
        f->wpos += m; k += m;
        if (f->wpos == f->cap && flush_locked(f)) return k;
    }
    if (f->bufmode == 1 && memchr(p, '\n', n) && flush_locked(f)) return 0;
    return n;
}
size_t fwrite(const void *p, size_t sz, size_t cnt, FILE *f) {
    size_t n = sz * cnt;
    if (!n) return 0;
    __lock(&f->lock);
    size_t w = write_locked(f, (const unsigned char *)p, n);
    __unlock(&f->lock);
    return w == n ? cnt : w / sz;
}
size_t fwrite_unlocked(const void *p, size_t sz, size_t cnt, FILE *f) { return fwrite(p, sz, cnt, f); }
int fputc(int c, FILE *f) {
    unsigned char ch = (unsigned char)c;
    __lock(&f->lock);
    size_t w;
    if (f->mode == 2 && f->buf && f->wpos < f->cap && f->bufmode == 0 && !(f->flags & F_MEM)) { f->buf[f->wpos++] = ch; w = 1; }
    else w = write_locked(f, &ch, 1);
    __unlock(&f->lock);
    return w == 1 ? ch : -1;
}
int putc(int c, FILE *f) { return fputc(c, f); }
int putchar(int c) { return fputc(c, stdout); }
int putc_unlocked(int c, FILE *f) { return fputc(c, f); }
int putchar_unlocked(int c) { return fputc(c, stdout); }
int fputs(const char *s, FILE *f) { size_t n = strlen(s); return fwrite(s, 1, n, f) == n ? 0 : -1; }
int puts(const char *s) {
    __lock(&stdout->lock);
    size_t n = strlen(s);
    int ok = write_locked(stdout, (const unsigned char *)s, n) == n && write_locked(stdout, (const unsigned char *)"\n", 1) == 1;
    __unlock(&stdout->lock);
    return ok ? 0 : -1;
}

/* ---- reading */
static int fill(FILE *f) {
    if (f->flags & F_MEM) { f->flags |= F_EOF; return -1; }
    if (f->mode == 2) flush_locked(f);
    f->mode = 1;
    if (stdout->mode == 2 && stdout->bufmode == 1 && f == stdin) flush_locked(stdout);   /* (a prompt shows first) */
    if (ensure_buf(f)) return -1;
    for (;;) {
        long r = __sc3(SYS_read, f->fd, f->buf, f->cap);
        if (r == -4) continue;
        if (r < 0) { *__errno_location() = (int)-r; f->flags |= F_ERR; return -1; }
        if (r == 0) { f->flags |= F_EOF; return -1; }
        f->rpos = 0; f->rlen = (size_t)r;
        return 0;
    }
}
static int getc_locked(FILE *f) {
    if (f->ungot >= 0) { int c = f->ungot; f->ungot = -1; return c; }
    if (!(f->flags & F_READ)) { f->flags |= F_ERR; return -1; }
    if (f->mode != 1 || f->rpos >= f->rlen) { if (fill(f)) return -1; }
    return f->buf[f->rpos++];
}
int fgetc(FILE *f) { __lock(&f->lock); int c = getc_locked(f); __unlock(&f->lock); return c; }
int getc(FILE *f) { return fgetc(f); }
int getchar(void) { return fgetc(stdin); }
int getc_unlocked(FILE *f) { return fgetc(f); }
int ungetc(int c, FILE *f) {
    if (c < 0) return -1;
    __lock(&f->lock);
    if (f->mode == 1 && f->ungot < 0 && f->rpos > 0 && f->buf[f->rpos - 1] == (unsigned char)c) f->rpos--;
    else f->ungot = (unsigned char)c;
    f->flags &= ~F_EOF;
    __unlock(&f->lock);
    return (unsigned char)c;
}
size_t fread(void *p, size_t sz, size_t cnt, FILE *f) {
    size_t n = sz * cnt, k = 0;
    if (!n) return 0;
    unsigned char *d = (unsigned char *)p;
    __lock(&f->lock);
    if (f->ungot >= 0 && k < n) { d[k++] = (unsigned char)f->ungot; f->ungot = -1; }
    while (k < n) {
        if (f->mode == 1 && f->rpos < f->rlen) {
            size_t m = f->rlen - f->rpos; if (m > n - k) m = n - k;
            memcpy(d + k, f->buf + f->rpos, m);
            f->rpos += m; k += m;
            continue;
        }
        if (!(f->flags & F_READ) || (f->flags & F_MEM)) { if (f->flags & F_MEM) f->flags |= F_EOF; else f->flags |= F_ERR; break; }
        if (n - k >= 65536) {                             /* a large read: straight into the caller's memory */
            if (f->mode == 2) flush_locked(f);
            f->mode = 1;
            long r = __sc3(SYS_read, f->fd, d + k, n - k);
            if (r == -4) continue;
            if (r < 0) { *__errno_location() = (int)-r; f->flags |= F_ERR; break; }
            if (r == 0) { f->flags |= F_EOF; break; }
            k += (size_t)r;
            continue;
        }
        if (fill(f)) break;
    }
    __unlock(&f->lock);
    return k / sz;
}
size_t fread_unlocked(void *p, size_t sz, size_t cnt, FILE *f) { return fread(p, sz, cnt, f); }
char *fgets(char *s, int n, FILE *f) {
    if (n <= 0) return 0;
    __lock(&f->lock);
    int k = 0;
    while (k < n - 1) {
        int c = getc_locked(f);
        if (c < 0) break;
        s[k++] = (char)c;
        if (c == '\n') break;
    }
    __unlock(&f->lock);
    if (!k) return 0;
    s[k] = 0;
    return s;
}
long getdelim(char **lp, size_t *np, int delim, FILE *f) {
    if (!*lp || !*np) { *np = 128; *lp = (char *)realloc(*lp, *np); if (!*lp) return -1; }
    __lock(&f->lock);
    size_t k = 0;
    for (;;) {
        int c = getc_locked(f);
        if (c < 0) break;
        if (k + 2 > *np) {
            size_t nn = *np * 2; char *nl = (char *)realloc(*lp, nn);
            if (!nl) { __unlock(&f->lock); return -1; }
            *lp = nl; *np = nn;
        }
        (*lp)[k++] = (char)c;
        if (c == delim) break;
    }
    __unlock(&f->lock);
    if (!k) return -1;
    (*lp)[k] = 0;
    return (long)k;
}
long getline(char **lp, size_t *np, FILE *f) { return getdelim(lp, np, '\n', f); }

/* ---- opening and closing */
static int parse_mode(const char *m, int *flags) {
    int o, fl;
    switch (*m) {
    case 'r': o = 0; fl = F_READ; break;
    case 'w': o = 01 | 0100 | 01000; fl = F_WRITE; break;            /* O_WRONLY | O_CREAT | O_TRUNC */
    case 'a': o = 01 | 0100 | 02000; fl = F_WRITE | F_APPEND; break; /* O_APPEND */
    default: *__errno_location() = 22; return -1;
    }
    for (const char *p = m + 1; *p; p++) {
        if (*p == '+') { o = (o & ~3) | 2; fl |= F_READ | F_WRITE; }
        else if (*p == 'x') o |= 0200;                                /* O_EXCL */
        else if (*p == 'e') o |= 02000000;                            /* O_CLOEXEC */
    }
    *flags = fl;
    return o;
}
static FILE *new_file(int fd, int flags) {
    FILE *f = (FILE *)malloc(sizeof(FILE));
    if (!f) return 0;
    char *z = (char *)f; for (size_t k = 0; k < sizeof(FILE); k++) z[k] = 0;
    f->fd = fd; f->flags = flags; f->ungot = -1;
    __lock(&files_lock);
    f->next = files; files = f;
    __unlock(&files_lock);
    return f;
}
FILE *fopen(const char *path, const char *mode) {
    int fl, o = parse_mode(mode, &fl);
    if (o < 0) return 0;
    long fd = __ret(__sc4(SYS_openat, -100, path, o | 02000000, 0666));
    if (fd < 0) return 0;
    FILE *f = new_file((int)fd, fl);
    if (!f) __sc1(SYS_close, fd);
    return f;
}
FILE *fopen64(const char *path, const char *mode) { return fopen(path, mode); }
FILE *fdopen(int fd, const char *mode) {
    int fl;
    if (parse_mode(mode, &fl) < 0) return 0;
    return new_file(fd, fl);
}
FILE *open_memstream(char **mp, size_t *msz) {
    FILE *f = new_file(-1, F_WRITE | F_MEM);
    if (!f) return 0;
    f->mp = mp; f->msz = msz;
    f->buf = (unsigned char *)malloc(256); f->cap = 256;
    if (!f->buf) return 0;
    f->buf[0] = 0;
    *mp = (char *)f->buf; *msz = 0;
    return f;
}
FILE *fmemopen(void *buf, size_t n, const char *mode) {   /* reading a block of memory (what the runtime uses) */
    (void)mode;
    FILE *f = new_file(-1, F_READ | F_MEM);
    if (!f) return 0;
    f->buf = (unsigned char *)buf; f->rlen = n; f->mode = 1; f->cap = n;
    return f;
}
FILE *tmpfile(void) {
    long fd = __ret(__sc4(SYS_openat, -100, "/tmp", 020200000 | 2 | 02000000, 0600));   /* O_TMPFILE | O_RDWR */
    if (fd < 0) return 0;
    return new_file((int)fd, F_READ | F_WRITE);
}
int waitpid(int, int *, int);
int fclose(FILE *f) {
    __lock(&f->lock);
    int r = flush_locked(f);
    __unlock(&f->lock);
    __lock(&files_lock);
    for (FILE **pp = &files; *pp; pp = &(*pp)->next) if (*pp == f) { *pp = f->next; break; }
    __unlock(&files_lock);
    if (f->fd >= 0 && __sc1(SYS_close, f->fd) < 0) r = -1;
    int pid = f->pid;
    if ((f->flags & F_OWNBUF) && !(f->flags & F_MEM)) free(f->buf);
    if (f == stdin || f == stdout || f == stderr) { f->fd = -1; return r; }
    if (f->flags & F_MEM && f->mp) { *f->mp = (char *)f->buf; *f->msz = f->mlen; }   /* (the caller frees it) */
    free(f);
    if (pid > 0) { int st = 0; waitpid(pid, &st, 0); return st; }
    return r;
}
FILE *freopen(const char *path, const char *mode, FILE *f) {
    int fl, o = parse_mode(mode, &fl);
    if (o < 0) return 0;
    fflush(f);
    long fd = __ret(__sc4(SYS_openat, -100, path, o, 0666));
    if (fd < 0) return 0;
    __sc2(SYS_dup2, fd, f->fd);
    __sc1(SYS_close, fd);
    f->flags = fl; f->mode = 0; f->rpos = f->rlen = f->wpos = 0; f->ungot = -1;
    return f;
}
int fseek(FILE *f, long off, int whence) {
    __lock(&f->lock);
    if (f->flags & F_MEM) {
        long base = whence == 0 ? 0 : whence == 1 ? (long)f->rpos : (long)f->rlen;
        long p = base + off;
        int bad = p < 0 || p > (long)f->rlen;
        if (!bad) { f->rpos = (size_t)p; f->flags &= ~F_EOF; f->ungot = -1; }
        __unlock(&f->lock);
        return bad ? -1 : 0;
    }
    if (f->mode == 1 && whence == 1) off -= (long)(f->rlen - f->rpos) + (f->ungot >= 0);
    if (f->mode == 2) flush_locked(f);
    f->rpos = f->rlen = 0; f->ungot = -1; f->mode = 0;
    long r = __ret(__sc3(SYS_lseek, f->fd, off, whence));
    if (r >= 0) f->flags &= ~F_EOF;
    __unlock(&f->lock);
    return r < 0 ? -1 : 0;
}
int fseeko(FILE *f, long off, int w) { return fseek(f, off, w); }
long ftell(FILE *f) {
    __lock(&f->lock);
    if (f->flags & F_MEM) { long p = (f->flags & F_WRITE) ? (long)f->mlen : (long)f->rpos; __unlock(&f->lock); return p; }
    long p = __ret(__sc3(SYS_lseek, f->fd, 0, 1));
    if (p >= 0) {
        if (f->mode == 1) p -= (long)(f->rlen - f->rpos) + (f->ungot >= 0);
        else if (f->mode == 2) p += (long)f->wpos;
    }
    __unlock(&f->lock);
    return p;
}
long ftello(FILE *f) { return ftell(f); }
void rewind(FILE *f) { fseek(f, 0, 0); f->flags &= ~F_ERR; }
int fgetpos(FILE *f, void *pos) { long p = ftell(f); if (p < 0) return -1; *(long *)pos = p; return 0; }
int fsetpos(FILE *f, const void *pos) { return fseek(f, *(const long *)pos, 0); }
int feof(FILE *f) { return (f->flags & F_EOF) != 0; }
int ferror(FILE *f) { return (f->flags & F_ERR) != 0; }
void clearerr(FILE *f) { f->flags &= ~(F_EOF | F_ERR); }
int fileno(FILE *f) { return f->fd; }
int setvbuf(FILE *f, char *buf, int mode, size_t size) {
    flush_locked(f);
    f->bufmode = mode == 2 ? 2 : mode == 1 ? 1 : 0;
    if (buf && size && mode != 2) {
        if (f->flags & F_OWNBUF) free(f->buf);
        f->buf = (unsigned char *)buf; f->cap = size; f->flags &= ~F_OWNBUF;
    } else if (mode == 2 && (f->flags & F_OWNBUF)) { free(f->buf); f->buf = 0; f->flags &= ~F_OWNBUF; }
    return 0;
}
void setbuf(FILE *f, char *buf) { setvbuf(f, buf, buf ? 0 : 2, 8192); }
void setlinebuf(FILE *f) { setvbuf(f, 0, 1, 0); }
void flockfile(FILE *f) { __lock(&f->lock); }
void funlockfile(FILE *f) { __unlock(&f->lock); }

/* ---- printf */
int vfprintf(FILE *f, const char *fmt, va_list ap) {
    char sb[1024]; va_list aq; va_copy(aq, ap);
    int n = anx_vsnprintf(sb, sizeof sb, fmt, ap);
    if (n < 0) { va_end(aq); return -1; }
    char *b = sb;
    if (n >= (int)sizeof sb) {
        b = (char *)malloc((size_t)n + 1);
        if (!b) { va_end(aq); return -1; }
        anx_vsnprintf(b, (size_t)n + 1, fmt, aq);
    }
    va_end(aq);
    int r = fwrite(b, 1, (size_t)n, f) == (size_t)n ? n : -1;
    if (b != sb) free(b);
    return r;
}
int fprintf(FILE *f, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vfprintf(f, fmt, ap); va_end(ap); return r; }
int vprintf(const char *fmt, va_list ap) { return vfprintf(stdout, fmt, ap); }
int printf(const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vfprintf(stdout, fmt, ap); va_end(ap); return r; }
int vsnprintf(char *b, size_t n, const char *fmt, va_list ap) { return anx_vsnprintf(b, n, fmt, ap); }
int snprintf(char *b, size_t n, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = anx_vsnprintf(b, n, fmt, ap); va_end(ap); return r; }
int vsprintf(char *b, const char *fmt, va_list ap) { return anx_vsnprintf(b, (size_t)1 << 30, fmt, ap); }
int sprintf(char *b, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vsprintf(b, fmt, ap); va_end(ap); return r; }
int vasprintf(char **out, const char *fmt, va_list ap) {
    va_list aq; va_copy(aq, ap);
    int n = anx_vsnprintf(0, 0, fmt, ap);
    if (n < 0 || !(*out = (char *)malloc((size_t)n + 1))) { va_end(aq); return -1; }
    anx_vsnprintf(*out, (size_t)n + 1, fmt, aq);
    va_end(aq);
    return n;
}
int asprintf(char **out, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vasprintf(out, fmt, ap); va_end(ap); return r; }
int vdprintf(int fd, const char *fmt, va_list ap) {
    char *b; int n = vasprintf(&b, fmt, ap);
    if (n < 0) return -1;
    size_t k = 0;
    while (k < (size_t)n) { long r = sys_write(fd, b + k, (size_t)n - k); if (r <= 0) break; k += (size_t)r; }
    free(b);
    return k == (size_t)n ? n : -1;
}
int dprintf(int fd, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vdprintf(fd, fmt, ap); va_end(ap); return r; }
void perror(const char *s) {
    const char *e = strerror(*__errno_location());
    if (s && *s) fprintf(stderr, "%s: %s\n", s, e); else fprintf(stderr, "%s\n", e);
}

/* ---- scanf: over a string or a stream */
typedef struct { const char *s; FILE *f; int count; } Src;
static int sget(Src *r) {
    int c;
    if (r->f) c = getc_locked(r->f);
    else { c = (unsigned char)*r->s; if (!c) return -1; r->s++; }
    if (c >= 0) r->count++;
    return c;
}
static void sunget(Src *r, int c) {
    if (c < 0) return;
    r->count--;
    if (r->f) { if (r->f->ungot < 0) r->f->ungot = c; } else r->s--;
}
static int space(int c) { return c == ' ' || (unsigned)c - '\t' < 5; }
static int vscan(Src *r, const char *fmt, va_list ap) {
    int assigned = 0, any_input = 0;
    for (const char *p = fmt; *p; p++) {
        if (space((unsigned char)*p)) { int c; while (space(c = sget(r))) ; sunget(r, c); continue; }
        if (*p != '%' || p[1] == '%') {
            if (*p == '%') p++;
            int c = sget(r);
            if (c != (unsigned char)*p) { sunget(r, c); return c < 0 && !any_input ? -1 : assigned; }
            any_input = 1;
            continue;
        }
        p++;
        int skip = 0, width = 0, len = 0;              /* len: -2 hh, -1 h, 0, 1 l, 2 ll/L/j/z */
        if (*p == '*') { skip = 1; p++; }
        while (*p >= '0' && *p <= '9') width = width * 10 + (*p++ - '0');
        for (;;) {
            if (*p == 'h') { len = len == -1 ? -2 : -1; p++; }
            else if (*p == 'l') { len = len == 1 ? 2 : 1; p++; }
            else if (*p == 'L' || *p == 'j' || *p == 'z' || *p == 't' || *p == 'q') { len = 2; p++; }
            else break;
        }
        char conv = *p;
        if (!conv) break;
        if (conv == 'n') { if (!skip) *va_arg(ap, int *) = r->count; continue; }
        if (conv != 'c' && conv != '[') { int c; while (space(c = sget(r))) ; sunget(r, c); }
        char tok[512]; int k = 0, maxw = width ? width : (conv == 'c' ? 1 : (int)sizeof tok - 1);
        if (maxw > (int)sizeof tok - 1 && conv != 's' && conv != '[' && conv != 'c') maxw = (int)sizeof tok - 1;
        if (conv == 'c') {
            char *d = skip ? 0 : va_arg(ap, char *);
            for (int i = 0; i < maxw; i++) {
                int c = sget(r);
                if (c < 0) return assigned || any_input ? assigned : -1;
                if (d) d[i] = (char)c;
            }
            any_input = 1;
            if (!skip) assigned++;
            continue;
        }
        if (conv == 's' || conv == '[') {
            unsigned char set[256]; int neg = 0;
            for (int i = 0; i < 256; i++) set[i] = 0;
            if (conv == '[') {
                p++;
                if (*p == '^') { neg = 1; p++; }
                if (*p == ']') { set[']'] = 1; p++; }
                for (; *p && *p != ']'; p++) {
                    if (p[1] == '-' && p[2] && p[2] != ']') { for (int c = (unsigned char)*p; c <= (unsigned char)p[2]; c++) set[c] = 1; p += 2; }
                    else set[(unsigned char)*p] = 1;
                }
            }
            char *d = skip ? 0 : va_arg(ap, char *);
            int n = 0, c = 0;
            while (n < (width ? width : 0x7fffffff)) {
                c = sget(r);
                if (c < 0) break;
                int in = conv == 's' ? !space(c) : (set[c] ^ neg);
                if (!in) { sunget(r, c); break; }
                if (d) d[n] = (char)c;
                n++;
            }
            if (!n) return c < 0 && !any_input ? -1 : assigned;
            any_input = 1;
            if (d) { d[n] = 0; assigned++; }
            continue;
        }
        int isf = conv == 'f' || conv == 'e' || conv == 'g' || conv == 'E' || conv == 'G' || conv == 'a' || conv == 'F';
        int c = sget(r);
        while (c >= 0 && k < maxw) {                    /* the longest prefix that can be a number */
            int ok;
            if (isf) ok = (c >= '0' && c <= '9') || c == '.' || ((c == 'e' || c == 'E') && k) ||
                          ((c == '+' || c == '-') && (k == 0 || tok[k - 1] == 'e' || tok[k - 1] == 'E')) ||
                          c == 'x' || c == 'X' || ((c | 32) >= 'a' && (c | 32) <= 'f' && k > 1 && (tok[1] | 32) == 'x') ||
                          ((c | 32) == 'p' && k > 1) || (c | 32) == 'i' || (c | 32) == 'n' || (c | 32) == 'f' ||
                          (c | 32) == 't' || (c | 32) == 'y' || (c | 32) == 'a';
            else {
                int base = conv == 'x' || conv == 'X' || conv == 'p' ? 16 : conv == 'o' ? 8 : 10;
                if ((c == '+' || c == '-') && k == 0) ok = 1;
                else if (c >= '0' && c <= '9') ok = c - '0' < base || conv == 'i';
                else if ((c == 'x' || c == 'X') && (conv == 'i' || base == 16) && k >= 1 && tok[k - 1] == '0') ok = 1;
                else ok = ((c | 32) >= 'a' && (c | 32) <= 'f') && (base == 16 || (conv == 'i' && k >= 2 && (tok[1] | 32) == 'x'));
            }
            if (!ok) break;
            tok[k++] = (char)c;
            c = sget(r);
        }
        sunget(r, c);
        tok[k] = 0;
        if (!k) return c < 0 && !any_input ? -1 : assigned;
        any_input = 1;
        char *end;
        if (isf) {
            double v = strtod(tok, &end);
            if (end == tok) return assigned;
            if (!skip) {
                if (len >= 1) { if (len == 2) *va_arg(ap, long double *) = v; else *va_arg(ap, double *) = v; }
                else *va_arg(ap, float *) = (float)v;
                assigned++;
            }
            continue;
        }
        int base = conv == 'd' || conv == 'u' ? 10 : conv == 'o' ? 8 : conv == 'i' ? 0 : 16;
        unsigned long long u = (conv == 'd' || conv == 'i') ? (unsigned long long)strtoll(tok, &end, base) : strtoull(tok, &end, base);
        if (end == tok) return assigned;
        if (!skip) {
            if (conv == 'p') *va_arg(ap, void **) = (void *)(uintptr_t)u;
            else if (len == -2) *va_arg(ap, char *) = (char)u;
            else if (len == -1) *va_arg(ap, short *) = (short)u;
            else if (len == 0) *va_arg(ap, int *) = (int)u;
            else *va_arg(ap, long long *) = (long long)u;
            assigned++;
        }
    }
    return assigned;
}
int vsscanf(const char *s, const char *fmt, va_list ap) { Src r = {s, 0, 0}; return vscan(&r, fmt, ap); }
int sscanf(const char *s, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int n = vsscanf(s, fmt, ap); va_end(ap); return n; }
int vfscanf(FILE *f, const char *fmt, va_list ap) { __lock(&f->lock); Src r = {0, f, 0}; int n = vscan(&r, fmt, ap); __unlock(&f->lock); return n; }
int fscanf(FILE *f, const char *fmt, ...) { va_list ap; va_start(ap, fmt); int n = vfscanf(f, fmt, ap); va_end(ap); return n; }
int scanf(const char *fmt, ...) { va_list ap; va_start(ap, fmt); int n = vfscanf(stdin, fmt, ap); va_end(ap); return n; }

/* ---- popen: the shell runs the command */
int pipe2(int *, int); int fork(void); int dup2(int, int); int close(int); void _exit(int);
int execve(const char *, char *const[], char *const[]);
FILE *popen(const char *cmd, const char *mode) {
    int fds[2];
    if (pipe2(fds, 02000000) < 0) return 0;
    int reading = *mode == 'r';
    int pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return 0; }
    if (pid == 0) {
        dup2(reading ? fds[1] : fds[0], reading ? 1 : 0);
        char *argv[] = {(char *)"sh", (char *)"-c", (char *)cmd, 0};
        execve("/bin/sh", argv, environ);
        _exit(127);
    }
    close(reading ? fds[1] : fds[0]);
    FILE *f = new_file(reading ? fds[0] : fds[1], reading ? F_READ : F_WRITE);
    if (f) f->pid = pid;
    return f;
}
int pclose(FILE *f) { return fclose(f); }
int remove(const char *p) {
    long r = __sc3(SYS_unlinkat, -100, p, 0);
    if (r == -21) r = __sc3(SYS_unlinkat, -100, p, 0x200);          /* EISDIR: a directory, AT_REMOVEDIR */
    return (int)__ret(r);
}
int rename(const char *a, const char *b) { return (int)__ret(__sc4(SYS_renameat, -100, a, -100, b)); }
