#pragma once
#include <signal.h>
#ifdef __APPLE__
typedef struct __anx_ucontext { int uc_onstack; unsigned uc_sigmask; stack_t uc_stack; struct __anx_ucontext *uc_link;
                                unsigned long uc_mcsize; void *uc_mcontext; char __mc[1024]; } ucontext_t;
#elif defined(__aarch64__)
typedef struct __anx_ucontext { unsigned long uc_flags; struct __anx_ucontext *uc_link; stack_t uc_stack;
                                sigset_t uc_sigmask; char __mc[4384] __attribute__((aligned(16))); } ucontext_t;
#else
typedef struct __anx_ucontext { unsigned long uc_flags; struct __anx_ucontext *uc_link; stack_t uc_stack;
                                long long gregs[23]; void *fpregs; unsigned long long __reserved1[8];
                                sigset_t uc_sigmask; char __fpregs_mem[512]; unsigned long long __ssp[4]; } ucontext_t;
#endif
int getcontext(ucontext_t *) __attribute__((returns_twice)); int setcontext(const ucontext_t *);
void makecontext(ucontext_t *, void (*)(void), int, ...); int swapcontext(ucontext_t *, const ucontext_t *) __attribute__((returns_twice));
