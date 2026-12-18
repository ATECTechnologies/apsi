#pragma once
#include <sys/types.h>
#ifdef _WIN32
#define O_RDONLY 0
#define O_WRONLY 1
#define O_RDWR 2
#define O_APPEND 8
#define O_CREAT 0x100
#define O_TRUNC 0x200
#define O_EXCL 0x400
#define O_BINARY 0x8000
#define _O_BINARY 0x8000
int _open(const char *, int, ...);
#define open _open
#else
int open(const char *, int, ...); int fcntl(int, int, ...); int creat(const char *, mode_t);
#define O_RDONLY 0
#define O_WRONLY 1
#define O_RDWR 2
#define F_GETFD 1
#define F_SETFD 2
#define F_GETFL 3
#define F_SETFL 4
#define FD_CLOEXEC 1
#ifdef __APPLE__
#define O_CREAT 0x200
#define O_TRUNC 0x400
#define O_EXCL 0x800
#define O_APPEND 0x8
#define O_NONBLOCK 0x4
#define O_CLOEXEC 0x1000000
#define O_NOCTTY 0x20000
#else
#define O_CREAT 0100
#define O_EXCL 0200
#define O_NOCTTY 0400
#define O_TRUNC 01000
#define O_APPEND 02000
#define O_NONBLOCK 04000
#define O_CLOEXEC 02000000
#ifdef __aarch64__
#define O_DIRECTORY 040000                                /* (AArch64) */
#else
#define O_DIRECTORY 0200000
#endif
#endif
#endif
