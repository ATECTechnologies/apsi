#pragma once
#include <sys/types.h>
typedef int sig_atomic_t;
#ifdef __APPLE__
typedef unsigned int sigset_t;
#else
typedef struct { unsigned long __val[16]; } sigset_t;
#endif
#ifdef __APPLE__
typedef struct { void *ss_sp; size_t ss_size; int ss_flags; } stack_t;
#else
typedef struct { void *ss_sp; int ss_flags; size_t ss_size; } stack_t;
#endif
#ifdef __APPLE__
typedef struct { int si_signo, si_errno, si_code, si_pid; unsigned si_uid; int si_status; void *si_addr;
                 char __rest[72]; } siginfo_t;
#else
typedef struct { int si_signo, si_errno, si_code; int __pad; void *si_addr; char __rest[104]; } siginfo_t;
#endif
struct sigaction {
    union { void (*sa_handler)(int); void (*sa_sigaction)(int, siginfo_t *, void *); } __sa_handler;
#ifdef __APPLE__
    sigset_t sa_mask; int sa_flags;
#else
    sigset_t sa_mask; int sa_flags; void (*sa_restorer)(void);
#endif
};
#define sa_handler __sa_handler.sa_handler
#define sa_sigaction __sa_handler.sa_sigaction
typedef void (*sighandler_t)(int);
sighandler_t signal(int, sighandler_t); int raise(int); int kill(pid_t, int);
int sigaction(int, const struct sigaction *, struct sigaction *); int sigemptyset(sigset_t *); int sigfillset(sigset_t *);
int sigaddset(sigset_t *, int); int sigdelset(sigset_t *, int); int sigprocmask(int, const sigset_t *, sigset_t *);
int pthread_sigmask(int, const sigset_t *, sigset_t *); int sigaltstack(const stack_t *, stack_t *);
#define SIG_DFL ((sighandler_t)0)
#define SIG_IGN ((sighandler_t)1)
#define SIG_ERR ((sighandler_t)-1)
#define SIGHUP 1
#define SIGINT 2
#define SIGQUIT 3
#define SIGILL 4
#define SIGTRAP 5
#ifdef _WIN32
#define SIGABRT 22
#define SIGBREAK 21
#else
#define SIGABRT 6
#endif
#define SIGFPE 8
#define SIGKILL 9
#define SIGSEGV 11
#define SIGPIPE 13
#define SIGALRM 14
#define SIGTERM 15
#ifdef __APPLE__
#define SIGBUS 10
#define SIGUSR1 30
#define SIGUSR2 31
#define SIGCHLD 20
#define SA_ONSTACK 0x0001
#define SA_RESTART 0x0002
#define SA_SIGINFO 0x0040
#define SA_NODEFER 0x0010
#define SA_RESETHAND 0x0004
#define SIG_BLOCK 1
#define SIG_UNBLOCK 2
#define SIG_SETMASK 3
#define SIGSTKSZ 131072
#define MINSIGSTKSZ 32768
#else
#define SIGBUS 7
#define SIGUSR1 10
#define SIGUSR2 12
#define SIGCHLD 17
#define SA_ONSTACK 0x08000000
#define SA_RESTART 0x10000000
#define SA_SIGINFO 4
#define SA_NODEFER 0x40000000
#define SA_RESETHAND 0x80000000
#define SIG_BLOCK 0
#define SIG_UNBLOCK 1
#define SIG_SETMASK 2
#define SIGSTKSZ 8192
#define MINSIGSTKSZ 2048
#endif
