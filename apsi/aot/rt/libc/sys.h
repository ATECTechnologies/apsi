/* Apsi's own C library for Linux x86-64: what programs built by ANX call, over the kernel's system calls only.
   No other library is linked (apsi/anxld/elf_static.py). Internal header of the library's files. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define SYS_read 0
#define SYS_write 1
#define SYS_open 2
#define SYS_close 3
#define SYS_stat 4
#define SYS_fstat 5
#define SYS_lstat 6
#define SYS_poll 7
#define SYS_lseek 8
#define SYS_mmap 9
#define SYS_mprotect 10
#define SYS_munmap 11
#define SYS_brk 12
#define SYS_rt_sigaction 13
#define SYS_rt_sigprocmask 14
#define SYS_ioctl 16
#define SYS_pread64 17
#define SYS_pwrite64 18
#define SYS_writev 20
#define SYS_access 21
#define SYS_pipe 22
#define SYS_sched_yield 24
#define SYS_mremap 25
#define SYS_msync 26
#define SYS_madvise 28
#define SYS_dup 32
#define SYS_dup2 33
#define SYS_nanosleep 35
#define SYS_getpid 39
#define SYS_socket 41
#define SYS_connect 42
#define SYS_accept 43
#define SYS_sendto 44
#define SYS_recvfrom 45
#define SYS_shutdown 48
#define SYS_bind 49
#define SYS_listen 50
#define SYS_getsockname 51
#define SYS_getpeername 52
#define SYS_setsockopt 54
#define SYS_getsockopt 55
#define SYS_clone 56
#define SYS_fork 57
#define SYS_execve 59
#define SYS_exit 60
#define SYS_wait4 61
#define SYS_kill 62
#define SYS_uname 63
#define SYS_fcntl 72
#define SYS_fsync 74
#define SYS_ftruncate 77
#define SYS_getcwd 79
#define SYS_chdir 80
#define SYS_rename 82
#define SYS_mkdir 83
#define SYS_rmdir 84
#define SYS_unlink 87
#define SYS_readlink 89
#define SYS_chmod 90
#define SYS_umask 95
#define SYS_getrlimit 97
#define SYS_getuid 102
#define SYS_getgid 104
#define SYS_geteuid 107
#define SYS_setpgid 109
#define SYS_getppid 110
#define SYS_sigaltstack 131
#define SYS_statfs 137
#define SYS_fstatfs 138
#define SYS_setpriority 141
#define SYS_sched_setparam 142
#define SYS_sched_getparam 143
#define SYS_sched_setscheduler 144
#define SYS_sched_getscheduler 145
#define SYS_mlockall 151
#define SYS_munlockall 152
#define SYS_prctl 157
#define SYS_arch_prctl 158
#define SYS_setrlimit 160
#define SYS_gettid 186
#define SYS_tkill 200
#define SYS_futex 202
#define SYS_sched_getaffinity 204
#define SYS_getdents64 217
#define SYS_set_tid_address 218
#define SYS_clock_gettime 228
#define SYS_clock_getres 229
#define SYS_clock_nanosleep 230
#define SYS_exit_group 231
#define SYS_tgkill 234
#define SYS_openat 257
#define SYS_mkdirat 258
#define SYS_newfstatat 262
#define SYS_unlinkat 263
#define SYS_renameat 264
#define SYS_readlinkat 267
#define SYS_fchmodat 268
#define SYS_faccessat 269
#define SYS_pipe2 293
#define SYS_prlimit64 302
#define SYS_getrandom 318
#define SYS_statx 332

static inline long __sc(long n, long a, long b, long c, long d, long e, long f) {
    return __builtin_anx_syscall(n, a, b, c, d, e, f);
}
#define __sc0(n) __sc((n), 0, 0, 0, 0, 0, 0)
#define __sc1(n, a) __sc((n), (long)(a), 0, 0, 0, 0, 0)
#define __sc2(n, a, b) __sc((n), (long)(a), (long)(b), 0, 0, 0, 0)
#define __sc3(n, a, b, c) __sc((n), (long)(a), (long)(b), (long)(c), 0, 0, 0)
#define __sc4(n, a, b, c, d) __sc((n), (long)(a), (long)(b), (long)(c), (long)(d), 0, 0)
#define __sc5(n, a, b, c, d, e) __sc((n), (long)(a), (long)(b), (long)(c), (long)(d), (long)(e), 0)
#define __sc6(n, a, b, c, d, e, f) __sc((n), (long)(a), (long)(b), (long)(c), (long)(d), (long)(e), (long)(f))

int *__errno_location(void);
/* a system call's result as C has it: -1 and errno for -4095..-1 */
static inline long __ret(long r) {
    if ((unsigned long)r > (unsigned long)-4096) { *__errno_location() = (int)-r; return -1; }
    return r;
}

/* the thread's descriptor: at the thread pointer (fs:0 holds its own address, as the x86-64 ABI says) */
typedef struct __athread {
    struct __athread *self;
    int tid;                        /* (cleared by the kernel when the thread ends: CLONE_CHILD_CLEARTID) */
    int detached;
    void *(*fn)(void *);
    void *arg;
    void *result;
    void *map;                      /* the thread's stack (a mapping; 0 for the main thread) */
    size_t map_size;
    void *tls_map;                  /* its TLS block and this descriptor (a mapping) */
    size_t tls_size;
    int errno_v;
    int done;                       /* 1 when fn returned (joiners wait on tid) */
    void *keys[128];                /* pthread_setspecific */
    struct __athread *next;
} __athread;
static inline __athread *__self(void) { return (__athread *)__builtin_anx_readfs(0); }

extern char **environ;
extern size_t __page_size;
extern unsigned long __auxv[64];    /* AT_* values */
void *__tls_new(size_t *size, __athread **desc);   /* a thread's block: TLS copy and descriptor */
void __stdio_flush_all(void);
void __lock(volatile int *l);
void __unlock(volatile int *l);
