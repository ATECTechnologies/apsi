#pragma once
#include <sys/types.h>
#include <time.h>
#ifdef _WIN32
struct stat { unsigned int st_dev; unsigned short st_ino, st_mode; short st_nlink, st_uid, st_gid; unsigned int st_rdev;
              long long st_size; long long st_atime, st_mtime, st_ctime; };   /* UCRT's struct _stat64 */
struct _stat64;
int _stat64(const char *, struct _stat64 *); int _fstat64(int, struct _stat64 *); int _mkdir(const char *);
int _chmod(const char *, int);
#define stat(p, b) _stat64((p), (struct _stat64 *)(b))
#define fstat(f, b) _fstat64((f), (struct _stat64 *)(b))
#define _S_IFMT 0xF000
#define _S_IFDIR 0x4000
#define _S_IFREG 0x8000
#define S_IFMT 0xF000
#define S_IFDIR 0x4000
#define S_IFREG 0x8000
#define S_ISDIR(m) (((m) & S_IFMT) == S_IFDIR)
#define S_ISREG(m) (((m) & S_IFMT) == S_IFREG)
#elif defined(__APPLE__)
struct stat { int st_dev; unsigned short st_mode; unsigned short st_nlink; unsigned long long st_ino; unsigned st_uid, st_gid;
              int st_rdev; struct timespec st_atimespec, st_mtimespec, st_ctimespec, st_birthtimespec; long long st_size;
              long long st_blocks; int st_blksize; unsigned st_flags, st_gen; int st_lspare; long long st_qspare[2]; };
#define st_atime st_atimespec.tv_sec
#define st_mtime st_mtimespec.tv_sec
#define st_ctime st_ctimespec.tv_sec
#define st_mtim st_mtimespec
#elif defined(__aarch64__)
struct stat { unsigned long st_dev, st_ino; unsigned int st_mode, st_nlink, st_uid, st_gid; unsigned long st_rdev, __pad1;
              long st_size; int st_blksize, __pad2; long st_blocks; struct timespec st_atim, st_mtim, st_ctim;
              int __unused_[2]; };                         /* (the generic layout of AArch64) */
#define st_atime st_atim.tv_sec
#define st_mtime st_mtim.tv_sec
#define st_ctime st_ctim.tv_sec
#else
struct stat { unsigned long st_dev; unsigned long st_ino; unsigned long st_nlink; unsigned int st_mode; unsigned int st_uid;
              unsigned int st_gid; int __pad0; unsigned long st_rdev; long st_size; long st_blksize; long st_blocks;
              struct timespec st_atim, st_mtim, st_ctim; long __unused_[3]; };
#define st_atime st_atim.tv_sec
#define st_mtime st_mtim.tv_sec
#define st_ctime st_ctim.tv_sec
#endif
#ifndef _WIN32
int stat(const char *, struct stat *); int lstat(const char *, struct stat *); int fstat(int, struct stat *);
int mkdir(const char *, mode_t); int chmod(const char *, mode_t); mode_t umask(mode_t); int mkfifo(const char *, mode_t);
#define S_IFMT 0170000
#define S_IFDIR 0040000
#define S_IFREG 0100000
#define S_IFLNK 0120000
#define S_IFIFO 0010000
#define S_IFCHR 0020000
#define S_IFSOCK 0140000
#define S_ISDIR(m) (((m) & S_IFMT) == S_IFDIR)
#define S_ISREG(m) (((m) & S_IFMT) == S_IFREG)
#define S_ISLNK(m) (((m) & S_IFMT) == S_IFLNK)
#define S_ISFIFO(m) (((m) & S_IFMT) == S_IFIFO)
#define S_IRWXU 0700
#define S_IRUSR 0400
#define S_IWUSR 0200
#define S_IXUSR 0100
#define S_IRWXG 070
#define S_IRGRP 040
#define S_IWGRP 020
#define S_IXGRP 010
#define S_IRWXO 07
#define S_IROTH 04
#define S_IWOTH 02
#define S_IXOTH 01
#endif
