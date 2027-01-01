/* Apsi's C library: files and directories, processes (fork, exec, spawn, wait), signals, sockets, limits, the
   machine's facts. Each function is its system call, with errno set as C says. */
#include "sys.h"
#include <stdarg.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <signal.h>
#include <poll.h>
#include <dirent.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/statvfs.h>

void *malloc(size_t); void free(void *); void *realloc(void *, size_t); void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t); size_t strlen(const char *); char *strchr(const char *, int); char *getenv(const char *);
char *strdup(const char *); int snprintf(char *, size_t, const char *, ...); int __cpus_online(void);
void __anx_sigreturn(void);
#define AT_FDCWD (-100)

ssize_t read(int fd, void *b, size_t n) { return __ret(__sc3(SYS_read, fd, b, n)); }
ssize_t write(int fd, const void *b, size_t n) { return __ret(__sc3(SYS_write, fd, b, n)); }
ssize_t pread(int fd, void *b, size_t n, off_t o) { return __ret(__sc4(SYS_pread64, fd, b, n, o)); }
ssize_t pwrite(int fd, const void *b, size_t n, off_t o) { return __ret(__sc4(SYS_pwrite64, fd, b, n, o)); }
ssize_t writev(int fd, const struct iovec *v, int n) { return __ret(__sc3(SYS_writev, fd, v, n)); }
int close(int fd) { long r = __sc1(SYS_close, fd); return r == -4 ? 0 : (int)__ret(r); }   /* (EINTR: closed anyway) */
off_t lseek(int fd, off_t o, int w) { return __ret(__sc3(SYS_lseek, fd, o, w)); }
int open(const char *p, int flags, ...) {
    mode_t m = 0;
    if (flags & (0100 | 020000000)) { va_list ap; va_start(ap, flags); m = va_arg(ap, mode_t); va_end(ap); }
    return (int)__ret(__sc4(SYS_openat, AT_FDCWD, p, flags, m));
}
int open64(const char *p, int flags, ...) {
    mode_t m = 0;
    if (flags & (0100 | 020000000)) { va_list ap; va_start(ap, flags); m = va_arg(ap, mode_t); va_end(ap); }
    return (int)__ret(__sc4(SYS_openat, AT_FDCWD, p, flags, m));
}
int openat(int d, const char *p, int flags, ...) {
    mode_t m = 0;
    if (flags & (0100 | 020000000)) { va_list ap; va_start(ap, flags); m = va_arg(ap, mode_t); va_end(ap); }
    return (int)__ret(__sc4(SYS_openat, d, p, flags, m));
}
int creat(const char *p, mode_t m) { return open(p, 01 | 0100 | 01000, m); }
int fcntl(int fd, int cmd, ...) { va_list ap; va_start(ap, cmd); long a = va_arg(ap, long); va_end(ap); return (int)__ret(__sc3(SYS_fcntl, fd, cmd, a)); }
int ioctl(int fd, unsigned long req, ...) { va_list ap; va_start(ap, req); long a = va_arg(ap, long); va_end(ap); return (int)__ret(__sc3(SYS_ioctl, fd, req, a)); }
int dup(int fd) { return (int)__ret(__sc1(SYS_dup, fd)); }
int dup2(int a, int b) { return (int)__ret(__sc2(SYS_dup2, a, b)); }
int dup3(int a, int b, int f) { return (int)__ret(__sc3(292, a, b, f)); }
int pipe(int fds[2]) { return (int)__ret(__sc2(SYS_pipe2, fds, 0)); }
int pipe2(int fds[2], int f) { return (int)__ret(__sc2(SYS_pipe2, fds, f)); }
int fsync(int fd) { return (int)__ret(__sc1(SYS_fsync, fd)); }
int fdatasync(int fd) { return (int)__ret(__sc1(75, fd)); }
int ftruncate(int fd, off_t n) { return (int)__ret(__sc2(SYS_ftruncate, fd, n)); }
int truncate(const char *p, off_t n) { return (int)__ret(__sc2(76, p, n)); }
int unlink(const char *p) { return (int)__ret(__sc3(SYS_unlinkat, AT_FDCWD, p, 0)); }
int rmdir(const char *p) { return (int)__ret(__sc3(SYS_unlinkat, AT_FDCWD, p, 0x200)); }
int mkdir(const char *p, mode_t m) { return (int)__ret(__sc3(SYS_mkdirat, AT_FDCWD, p, m)); }
int chdir(const char *p) { return (int)__ret(__sc1(SYS_chdir, p)); }
int fchdir(int fd) { return (int)__ret(__sc1(81, fd)); }
int chmod(const char *p, mode_t m) { return (int)__ret(__sc3(SYS_fchmodat, AT_FDCWD, p, m)); }
int fchmod(int fd, mode_t m) { return (int)__ret(__sc2(91, fd, m)); }
int chown(const char *p, uid_t u, gid_t g) { return (int)__ret(__sc5(260, AT_FDCWD, p, u, g, 0)); }
mode_t umask(mode_t m) { return (mode_t)__sc1(SYS_umask, m); }
int mkfifo(const char *p, mode_t m) { return (int)__ret(__sc4(259, AT_FDCWD, p, m | 0010000, 0)); }
int access(const char *p, int m) { return (int)__ret(__sc3(SYS_faccessat, AT_FDCWD, p, m)); }
int symlink(const char *a, const char *b) { return (int)__ret(__sc3(266, a, AT_FDCWD, b)); }
int link(const char *a, const char *b) { return (int)__ret(__sc5(265, AT_FDCWD, a, AT_FDCWD, b, 0)); }
ssize_t readlink(const char *p, char *b, size_t n) { return __ret(__sc4(SYS_readlinkat, AT_FDCWD, p, b, n)); }
int stat(const char *p, struct stat *s) { return (int)__ret(__sc4(SYS_newfstatat, AT_FDCWD, p, s, 0)); }
int lstat(const char *p, struct stat *s) { return (int)__ret(__sc4(SYS_newfstatat, AT_FDCWD, p, s, 0x100)); }
int fstat(int fd, struct stat *s) { return (int)__ret(__sc2(SYS_fstat, fd, s)); }
int fstatat(int d, const char *p, struct stat *s, int f) { return (int)__ret(__sc4(SYS_newfstatat, d, p, s, f)); }
int stat64(const char *p, struct stat *s) { return stat(p, s); }
int fstat64(int fd, struct stat *s) { return fstat(fd, s); }
char *getcwd(char *b, size_t n) {
    char tmp[4096];
    if (!b) { long r = __ret(__sc2(SYS_getcwd, tmp, sizeof tmp)); if (r < 0) return 0; return strdup(tmp); }
    long r = __ret(__sc2(SYS_getcwd, b, n));
    return r < 0 ? 0 : b;
}
int isatty(int fd) {
    unsigned char t[60];
    long r = __sc3(SYS_ioctl, fd, 0x5401, t);                   /* TCGETS */
    if (r) { *__errno_location() = 25; return 0; }
    return 1;
}
char *ttyname(int fd) {
    static char buf[256]; char p[32];
    snprintf(p, sizeof p, "/proc/self/fd/%d", fd);
    long r = __sc4(SYS_readlinkat, AT_FDCWD, p, buf, sizeof buf - 1);
    if (r < 0) return 0;
    buf[r] = 0;
    return buf;
}
int statvfs(const char *p, struct statvfs *v) {
    struct { long type, bsize; unsigned long blocks, bfree, bavail, files, ffree; int fsid[2]; long namelen, frsize, flags, spare[4]; } k;
    long r = __ret(__sc2(SYS_statfs, p, &k));
    if (r < 0) return -1;
    memset(v, 0, sizeof *v);
    v->f_bsize = (unsigned long)k.bsize; v->f_frsize = (unsigned long)(k.frsize ? k.frsize : k.bsize);
    v->f_blocks = k.blocks; v->f_bfree = k.bfree; v->f_bavail = k.bavail; v->f_files = k.files; v->f_ffree = k.ffree;
    v->f_favail = k.ffree; v->f_namemax = (unsigned long)k.namelen; v->f_flag = (unsigned long)k.flags;
    return 0;
}

/* ---- memory mappings */
void *mmap(void *a, size_t n, int prot, int flags, int fd, off_t off) {
    long r = __sc6(SYS_mmap, a, n, prot, flags, fd, off);
    if ((unsigned long)r > (unsigned long)-4096) { *__errno_location() = (int)-r; return (void *)-1; }
    return (void *)r;
}
void *mmap64(void *a, size_t n, int prot, int flags, int fd, off_t off) { return mmap(a, n, prot, flags, fd, off); }
int munmap(void *a, size_t n) { return (int)__ret(__sc2(SYS_munmap, a, n)); }
int mprotect(void *a, size_t n, int p) { return (int)__ret(__sc3(SYS_mprotect, a, n, p)); }
int madvise(void *a, size_t n, int adv) { return (int)__ret(__sc3(SYS_madvise, a, n, adv)); }
int msync(void *a, size_t n, int f) { return (int)__ret(__sc3(SYS_msync, a, n, f)); }
int mlockall(int f) { return (int)__ret(__sc1(SYS_mlockall, f)); }
int munlockall(void) { return (int)__ret(__sc0(SYS_munlockall)); }
void *mremap(void *a, size_t o, size_t n, int f, ...) {
    long r = __sc5(SYS_mremap, a, o, n, f, 0);
    if ((unsigned long)r > (unsigned long)-4096) { *__errno_location() = (int)-r; return (void *)-1; }
    return (void *)r;
}

/* ---- directories */
typedef struct __anx_DIR { int fd; long pos, len; char buf[8192]; struct dirent ent; } DIR;
DIR *opendir(const char *p) {
    long fd = __ret(__sc4(SYS_openat, AT_FDCWD, p, 0200000 | 02000000, 0));   /* O_DIRECTORY | O_CLOEXEC */
    if (fd < 0) return 0;
    DIR *d = (DIR *)malloc(sizeof(DIR));
    if (!d) { __sc1(SYS_close, fd); return 0; }
    d->fd = (int)fd; d->pos = d->len = 0;
    return d;
}
DIR *fdopendir(int fd) { DIR *d = (DIR *)malloc(sizeof(DIR)); if (!d) return 0; d->fd = fd; d->pos = d->len = 0; return d; }
struct dirent *readdir(DIR *d) {
    if (d->pos >= d->len) {
        long n = __sc3(SYS_getdents64, d->fd, d->buf, sizeof d->buf);
        if (n <= 0) { if (n < 0) *__errno_location() = (int)-n; return 0; }
        d->len = n; d->pos = 0;
    }
    const char *e = d->buf + d->pos;                            /* linux_dirent64: ino, off, reclen, type, name */
    unsigned short rl = *(const unsigned short *)(e + 16);
    d->ent.d_ino = *(const unsigned long *)e;
    d->ent.d_off = *(const long *)(e + 8);
    d->ent.d_reclen = rl;
    d->ent.d_type = (unsigned char)e[18];
    size_t nl = strlen(e + 19);
    if (nl > 255) nl = 255;
    memcpy(d->ent.d_name, e + 19, nl); d->ent.d_name[nl] = 0;
    d->pos += rl;
    return &d->ent;
}
int closedir(DIR *d) { int r = (int)__ret(__sc1(SYS_close, d->fd)); free(d); return r; }
int dirfd(DIR *d) { return d->fd; }
void rewinddir(DIR *d) { __sc3(SYS_lseek, d->fd, 0, 0); d->pos = d->len = 0; }

/* ---- processes */
pid_t getpid(void) { return (pid_t)__sc0(SYS_getpid); }
pid_t getppid(void) { return (pid_t)__sc0(SYS_getppid); }
pid_t gettid(void) { return (pid_t)__sc0(SYS_gettid); }
uid_t getuid(void) { return (uid_t)__sc0(SYS_getuid); }
uid_t geteuid(void) { return (uid_t)__sc0(SYS_geteuid); }
gid_t getgid(void) { return (gid_t)__sc0(SYS_getgid); }
gid_t getegid(void) { return (gid_t)__sc0(108); }
int setsid(void) { return (int)__ret(__sc0(112)); }
int setpgid(pid_t p, pid_t g) { return (int)__ret(__sc2(SYS_setpgid, p, g)); }
pid_t getpgrp(void) { return (pid_t)__sc0(111); }
pid_t fork(void) {
    __athread *me = __self();
    long r = __sc5(SYS_clone, 17, 0, 0, &me->tid, 0);        /* SIGCHLD; the child's descriptor: its own tid */
    (void)me;
    if (r == 0) me->tid = (int)__sc0(SYS_gettid);
    return (pid_t)__ret(r);
}
pid_t vfork(void) { return fork(); }
int execve(const char *p, char *const argv[], char *const envp[]) { return (int)__ret(__sc3(SYS_execve, p, argv, envp)); }
int execv(const char *p, char *const argv[]) { return execve(p, argv, environ); }
static int exec_path(const char *file, char *const argv[], char *const envp[]) {
    if (strchr(file, '/')) return execve(file, argv, envp);
    const char *path = getenv("PATH");
    if (!path) path = "/usr/local/bin:/bin:/usr/bin";
    size_t fl = strlen(file);
    char buf[4096];
    int err = 2;
    for (const char *p = path;; ) {
        const char *e = strchr(p, ':');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        if (n + fl + 2 < sizeof buf) {
            if (n) { memcpy(buf, p, n); buf[n] = '/'; memcpy(buf + n + 1, file, fl + 1); }
            else memcpy(buf, file, fl + 1);
            long r = __sc3(SYS_execve, buf, argv, envp);
            if (r != -2 && r != -20) err = (int)-r;          /* (not there, or not a directory: the next) */
        }
        if (!e) break;
        p = e + 1;
    }
    *__errno_location() = err;
    return -1;
}
int execvp(const char *f, char *const argv[]) { return exec_path(f, argv, environ); }
int execvpe(const char *f, char *const argv[], char *const envp[]) { return exec_path(f, argv, envp); }
int execl(const char *p, const char *a0, ...) {
    char *argv[256]; int n = 0; va_list ap; va_start(ap, a0);
    argv[n++] = (char *)a0;
    while (n < 255 && (argv[n] = va_arg(ap, char *))) n++;
    argv[n] = 0; va_end(ap);
    return execve(p, argv, environ);
}
int execlp(const char *f, const char *a0, ...) {
    char *argv[256]; int n = 0; va_list ap; va_start(ap, a0);
    argv[n++] = (char *)a0;
    while (n < 255 && (argv[n] = va_arg(ap, char *))) n++;
    argv[n] = 0; va_end(ap);
    return exec_path(f, argv, environ);
}
pid_t waitpid(pid_t p, int *st, int opt) { return (pid_t)__ret(__sc4(SYS_wait4, p, st, opt, 0)); }
pid_t wait(int *st) { return waitpid(-1, st, 0); }
int kill(pid_t p, int sig) { return (int)__ret(__sc2(SYS_kill, p, sig)); }
int raise(int sig) { return (int)__ret(__sc3(SYS_tgkill, __sc0(SYS_getpid), __sc0(SYS_gettid), sig)); }

/* posix_spawn: file actions kept in a list; the child reports a failed exec through a pipe */
typedef struct { int type, fd, newfd, oflag; mode_t mode; char *path; } Act;   /* 1 dup2, 2 close, 3 open */
int posix_spawn_file_actions_init(posix_spawn_file_actions_t *f) { memset(f, 0, sizeof *f); return 0; }
int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t *f) {
    Act *a = (Act *)f->__actions;
    for (int k = 0; k < f->__used; k++) free(a[k].path);
    free(a); memset(f, 0, sizeof *f);
    return 0;
}
static Act *act_new(posix_spawn_file_actions_t *f) {
    if (f->__used == f->__allocated) {
        int n = f->__allocated ? f->__allocated * 2 : 8;
        Act *a = (Act *)realloc(f->__actions, sizeof(Act) * (size_t)n);
        if (!a) return 0;
        f->__actions = a; f->__allocated = n;
    }
    Act *a = (Act *)f->__actions + f->__used++;
    memset(a, 0, sizeof *a);
    return a;
}
int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t *f, int fd, int nfd) { Act *a = act_new(f); if (!a) return 12; a->type = 1; a->fd = fd; a->newfd = nfd; return 0; }
int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t *f, int fd) { Act *a = act_new(f); if (!a) return 12; a->type = 2; a->fd = fd; return 0; }
int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t *f, int fd, const char *p, int of, mode_t m) {
    Act *a = act_new(f); if (!a) return 12;
    a->type = 3; a->fd = fd; a->path = strdup(p); a->oflag = of; a->mode = m;
    return 0;
}
int posix_spawnattr_init(posix_spawnattr_t *a) { memset(a, 0, sizeof *a); return 0; }
int posix_spawnattr_destroy(posix_spawnattr_t *a) { (void)a; return 0; }
int posix_spawnattr_setflags(posix_spawnattr_t *a, short f) { a->__flags = f; return 0; }
int posix_spawnattr_setsigmask(posix_spawnattr_t *a, const sigset_t *s) { a->__ss = *s; return 0; }
int posix_spawnattr_setsigdefault(posix_spawnattr_t *a, const sigset_t *s) { a->__sd = *s; return 0; }
int posix_spawnattr_setpgroup(posix_spawnattr_t *a, pid_t g) { a->__pgrp = g; return 0; }
static int spawn(pid_t *pid, const char *path, const posix_spawn_file_actions_t *fa, const posix_spawnattr_t *at,
                 char *const argv[], char *const envp[], int use_path) {
    int fds[2];
    if (__sc2(SYS_pipe2, fds, 02000000) < 0) return 24;
    long c = __sc5(SYS_clone, 17, 0, 0, 0, 0);
    if (c < 0) { __sc1(SYS_close, fds[0]); __sc1(SYS_close, fds[1]); return (int)-c; }
    if (c == 0) {
        __self()->tid = (int)__sc0(SYS_gettid);
        int err = 0;
        if (at && (at->__flags & 2)) if (__sc2(SYS_setpgid, 0, at->__pgrp) < 0) err = 1;
        if (at && (at->__flags & 4))                            /* POSIX_SPAWN_SETSIGDEF */
            for (int s = 1; s < 64; s++)
                if (at->__sd.__val[0] >> (s - 1) & 1) {
                    struct { void *h; unsigned long fl; void *r; unsigned long m; } k = {0, 0, 0, 0};
                    __sc4(SYS_rt_sigaction, s, &k, 0, 8);
                }
        if (at && (at->__flags & 8)) __sc4(SYS_rt_sigprocmask, 2, &at->__ss, 0, 8);
        else { unsigned long none = 0; __sc4(SYS_rt_sigprocmask, 2, &none, 0, 8); }
        for (int k = 0; fa && !err && k < fa->__used; k++) {
            Act *a = (Act *)fa->__actions + k;
            long r = 0;
            if (a->type == 1) r = a->fd == a->newfd ? __sc3(SYS_fcntl, a->fd, 2, 0) : __sc2(SYS_dup2, a->fd, a->newfd);
            else if (a->type == 2) { __sc1(SYS_close, a->fd); r = 0; }
            else if (a->type == 3) {
                long fd = __sc4(SYS_openat, AT_FDCWD, a->path, a->oflag, a->mode);
                if (fd < 0) r = fd;
                else if (fd != a->fd) { r = __sc2(SYS_dup2, fd, a->fd); __sc1(SYS_close, fd); }
            }
            if (r < 0) err = (int)-r;
        }
        if (!err) {
            if (use_path) { exec_path(path, argv, envp); err = *__errno_location(); }
            else err = (int)-__sc3(SYS_execve, path, argv, envp);
        }
        __sc3(SYS_write, fds[1], &err, sizeof err);
        __sc1(SYS_exit_group, 127);
    }
    __sc1(SYS_close, fds[1]);
    int err = 0;
    long n;
    do n = __sc3(SYS_read, fds[0], &err, sizeof err); while (n == -4);
    __sc1(SYS_close, fds[0]);
    if (n == (long)sizeof err) { int st; __sc4(SYS_wait4, c, &st, 0, 0); return err; }
    if (pid) *pid = (pid_t)c;
    return 0;
}
int posix_spawn(pid_t *pid, const char *p, const posix_spawn_file_actions_t *fa, const posix_spawnattr_t *at,
                char *const argv[], char *const envp[]) { return spawn(pid, p, fa, at, argv, envp, 0); }
int posix_spawnp(pid_t *pid, const char *p, const posix_spawn_file_actions_t *fa, const posix_spawnattr_t *at,
                 char *const argv[], char *const envp[]) { return spawn(pid, p, fa, at, argv, envp, 1); }

/* ---- signals (the kernel's sigaction: handler, flags, restorer, an 8-byte mask) */
typedef struct { void *h; unsigned long flags; void (*restorer)(void); unsigned long mask; } KSig;
int sigaction(int sig, const struct sigaction *a, struct sigaction *old) {
    KSig k, ko;
    if (a) {
        k.h = (void *)a->sa_handler;
        k.flags = (unsigned long)a->sa_flags | 0x04000000;        /* SA_RESTORER */
        k.restorer = __anx_sigreturn;
        k.mask = a->sa_mask.__val[0];
    }
    long r = __sc4(SYS_rt_sigaction, sig, a ? &k : 0, old ? &ko : 0, 8);
    if (r < 0) return (int)__ret(r);
    if (old) {
        memset(old, 0, sizeof *old);
        old->sa_handler = (void (*)(int))ko.h;
        old->sa_flags = (int)(ko.flags & ~0x04000000UL);
        old->sa_mask.__val[0] = ko.mask;
    }
    return 0;
}
sighandler_t signal(int sig, sighandler_t h) {
    struct sigaction a, o;
    memset(&a, 0, sizeof a);
    a.sa_handler = h;
    a.sa_flags = 0x10000000;                                    /* SA_RESTART (as glibc's signal) */
    if (sigaction(sig, &a, &o) < 0) return SIG_ERR;
    return o.sa_handler;
}
int sigemptyset(sigset_t *s) { memset(s, 0, sizeof *s); return 0; }
int sigfillset(sigset_t *s) { memset(s, 0, sizeof *s); s->__val[0] = ~0UL; return 0; }
int sigaddset(sigset_t *s, int n) { if (n < 1 || n > 64) { *__errno_location() = 22; return -1; } s->__val[0] |= 1UL << (n - 1); return 0; }
int sigdelset(sigset_t *s, int n) { if (n < 1 || n > 64) { *__errno_location() = 22; return -1; } s->__val[0] &= ~(1UL << (n - 1)); return 0; }
int sigismember(const sigset_t *s, int n) { return n >= 1 && n <= 64 && (s->__val[0] >> (n - 1) & 1); }
int sigprocmask(int how, const sigset_t *s, sigset_t *old) {
    if (old) memset(old, 0, sizeof *old);
    return (int)__ret(__sc4(SYS_rt_sigprocmask, how, s, old, 8));
}
int sigaltstack(const stack_t *s, stack_t *old) { return (int)__ret(__sc2(SYS_sigaltstack, s, old)); }
unsigned alarm(unsigned s) { return (unsigned)__sc1(37, s); }
int pause(void) { return (int)__ret(__sc0(34)); }

/* ---- sockets */
int socket(int d, int t, int p) { return (int)__ret(__sc3(SYS_socket, d, t, p)); }
int socketpair(int d, int t, int p, int fds[2]) { return (int)__ret(__sc4(53, d, t, p, fds)); }
int bind(int s, const struct sockaddr *a, socklen_t n) { return (int)__ret(__sc3(SYS_bind, s, a, n)); }
int listen(int s, int b) { return (int)__ret(__sc2(SYS_listen, s, b)); }
int accept(int s, struct sockaddr *a, socklen_t *n) { return (int)__ret(__sc3(SYS_accept, s, a, n)); }
int accept4(int s, struct sockaddr *a, socklen_t *n, int f) { return (int)__ret(__sc4(288, s, a, n, f)); }
int connect(int s, const struct sockaddr *a, socklen_t n) { return (int)__ret(__sc3(SYS_connect, s, a, n)); }
ssize_t send(int s, const void *b, size_t n, int f) { return __ret(__sc6(SYS_sendto, s, b, n, f, 0, 0)); }
ssize_t recv(int s, void *b, size_t n, int f) { return __ret(__sc6(SYS_recvfrom, s, b, n, f, 0, 0)); }
ssize_t sendto(int s, const void *b, size_t n, int f, const struct sockaddr *a, socklen_t al) { return __ret(__sc6(SYS_sendto, s, b, n, f, a, al)); }
ssize_t recvfrom(int s, void *b, size_t n, int f, struct sockaddr *a, socklen_t *al) { return __ret(__sc6(SYS_recvfrom, s, b, n, f, a, al)); }
int setsockopt(int s, int l, int o, const void *v, socklen_t n) { return (int)__ret(__sc5(SYS_setsockopt, s, l, o, v, n)); }
int getsockopt(int s, int l, int o, void *v, socklen_t *n) { return (int)__ret(__sc5(SYS_getsockopt, s, l, o, v, n)); }
int shutdown(int s, int h) { return (int)__ret(__sc2(SYS_shutdown, s, h)); }
int getsockname(int s, struct sockaddr *a, socklen_t *n) { return (int)__ret(__sc3(SYS_getsockname, s, a, n)); }
int getpeername(int s, struct sockaddr *a, socklen_t *n) { return (int)__ret(__sc3(SYS_getpeername, s, a, n)); }
int poll(struct pollfd *f, nfds_t n, int t) { return (int)__ret(__sc3(SYS_poll, f, n, t)); }
uint32_t htonl(uint32_t x) { return __builtin_bswap32(x); }
uint32_t ntohl(uint32_t x) { return __builtin_bswap32(x); }
uint16_t htons(uint16_t x) { return (uint16_t)(x << 8 | x >> 8); }
uint16_t ntohs(uint16_t x) { return (uint16_t)(x << 8 | x >> 8); }
const struct in6_addr in6addr_any = {{{0}}};
const struct in6_addr in6addr_loopback = {{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}}};

/* ---- limits, priorities, the machine */
int getrlimit(int r, struct rlimit *l) { return (int)__ret(__sc4(SYS_prlimit64, 0, r, 0, l)); }
int setrlimit(int r, const struct rlimit *l) { return (int)__ret(__sc4(SYS_prlimit64, 0, r, l, 0)); }
int getrusage(int who, struct rusage *u) { return (int)__ret(__sc2(98, who, u)); }
int getpriority(int w, unsigned id) { long r = __sc2(140, w, id); if (r < 0) return (int)__ret(r); return 20 - (int)r; }
int setpriority(int w, unsigned id, int p) { return (int)__ret(__sc3(SYS_setpriority, w, id, p)); }
int nice(int inc) { return setpriority(0, 0, getpriority(0, 0) + inc) ? -1 : getpriority(0, 0); }
int prctl(int op, ...) {
    va_list ap; va_start(ap, op);
    long a = va_arg(ap, long), b = va_arg(ap, long), c = va_arg(ap, long), d = va_arg(ap, long);
    va_end(ap);
    return (int)__ret(__sc5(SYS_prctl, op, a, b, c, d));
}
long syscall(long n, ...) {
    va_list ap; va_start(ap, n);
    long a = va_arg(ap, long), b = va_arg(ap, long), c = va_arg(ap, long), d = va_arg(ap, long), e = va_arg(ap, long), f = va_arg(ap, long);
    va_end(ap);
    return __ret(__sc6(n, a, b, c, d, e, f));
}
ssize_t getrandom(void *b, size_t n, unsigned f) { return __ret(__sc3(SYS_getrandom, b, n, f)); }
int getentropy(void *b, size_t n) {
    if (n > 256) { *__errno_location() = 5; return -1; }
    size_t k = 0;
    while (k < n) { long r = __sc3(SYS_getrandom, (char *)b + k, n - k, 0); if (r == -4) continue; if (r < 0) return (int)__ret(r); k += (size_t)r; }
    return 0;
}
int getpagesize(void) { return (int)__page_size; }
struct sysinfo_k { long uptime; unsigned long loads[3], totalram, freeram, sharedram, bufferram, totalswap, freeswap;
                   unsigned short procs, pad; unsigned long totalhigh, freehigh; unsigned int mem_unit; char f[8]; };
long sysconf(int name) {
    struct sysinfo_k si;
    switch (name) {
    case 30: return (long)__page_size;                          /* _SC_PAGESIZE */
    case 83: case 84: return __cpus_online();                   /* _SC_NPROCESSORS_CONF / ONLN */
    case 85: case 86:                                           /* _SC_PHYS_PAGES / AVPHYS_PAGES */
        if (__sc1(99, &si) < 0) return -1;
        return (long)((name == 85 ? si.totalram : si.freeram) * (si.mem_unit ? si.mem_unit : 1) / __page_size);
    case 2: return 100;                                         /* _SC_CLK_TCK */
    case 4: { struct rlimit l; if (getrlimit(7, &l)) return 1024; return (long)l.rlim_cur; }   /* _SC_OPEN_MAX */
    case 0: return 2097152;                                     /* _SC_ARG_MAX */
    case 3: return 65536;                                       /* _SC_CHILD_MAX */
    case 180: return 64;                                        /* _SC_HOST_NAME_MAX */
    case 84 + 1000: return 0;
    }
    *__errno_location() = 22;
    return -1;
}
int getloadavg(double *out, int n) {
    long fd = __sc4(SYS_openat, AT_FDCWD, "/proc/loadavg", 02000000, 0);
    if (fd < 0) return -1;
    char b[128]; long r = __sc3(SYS_read, fd, b, sizeof b - 1); __sc1(SYS_close, fd);
    if (r <= 0) return -1;
    b[r] = 0;
    double strtod(const char *, char **);
    char *p = b; int k = 0;
    for (; k < n && k < 3; k++) { char *e; out[k] = strtod(p, &e); if (e == p) break; p = e; }
    return k;
}
struct utsname_k { char sysname[65], nodename[65], release[65], version[65], machine[65], domainname[65]; };
int uname(void *u) { return (int)__ret(__sc1(SYS_uname, u)); }
int gethostname(char *b, size_t n) {
    struct utsname_k u;
    if (__sc1(SYS_uname, &u) < 0) return -1;
    size_t k = strlen(u.nodename);
    if (k >= n) { *__errno_location() = 36; return -1; }
    memcpy(b, u.nodename, k + 1);
    return 0;
}
char *getlogin(void) { return getenv("USER"); }
