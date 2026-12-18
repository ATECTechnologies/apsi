#pragma once
#ifdef _WIN32
typedef struct { unsigned long long part[2]; } __attribute__((aligned(16))) _JBTYPE;
typedef _JBTYPE jmp_buf[16];
int __intrinsic_setjmp(jmp_buf, void *) __attribute__((returns_twice));
#define setjmp(b) __intrinsic_setjmp((b), 0)            /* (0: longjmp restores registers, no unwinding) */
#define _setjmp(b, f) __intrinsic_setjmp((b), 0)
#elif defined(__APPLE__) && defined(__aarch64__)
typedef int jmp_buf[48];                                  /* (arm64: _JBLEN 48) */
int setjmp(jmp_buf) __attribute__((returns_twice));
#elif defined(__APPLE__)
typedef int jmp_buf[37];
int setjmp(jmp_buf) __attribute__((returns_twice));
#elif defined(__aarch64__)
typedef struct { long long regs[22]; int mask_saved; unsigned long sigmask[16]; } __attribute__((aligned(16))) __jmp_buf_tag;
typedef __jmp_buf_tag jmp_buf[1];                         /* (glibc AArch64: 22 registers, then the signal mask) */
int _setjmp(jmp_buf) __attribute__((returns_twice));
#define setjmp(b) _setjmp(b)
#else
typedef struct { long long regs[8]; int mask_saved; unsigned long sigmask[16]; } __jmp_buf_tag;
typedef __jmp_buf_tag jmp_buf[1];
int _setjmp(jmp_buf) __attribute__((returns_twice));
#define setjmp(b) _setjmp(b)
#endif
void longjmp(jmp_buf, int) __attribute__((noreturn));
