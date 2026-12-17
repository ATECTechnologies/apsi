#pragma once
#ifdef _WIN32
int *_errno(void);
#define errno (*_errno())
#elif defined(__APPLE__)
int *__error(void);
#define errno (*__error())
#else
int *__errno_location(void);
#define errno (*__errno_location())
#endif
#define EPERM 1
#define ENOENT 2
#define ESRCH 3
#define EINTR 4
#define EIO 5
#define EBADF 9
#define ECHILD 10
#define ENOMEM 12
#define EACCES 13
#define EEXIST 17
#define ENOTDIR 20
#define EISDIR 21
#define EINVAL 22
#define ENOSPC 28
#define EPIPE 32
#define EDOM 33
#define ERANGE 34
#ifdef _WIN32
#define EAGAIN 11
#define EWOULDBLOCK 140
#define EINPROGRESS 112
#define ECONNREFUSED 107
#define ETIMEDOUT 138
#define ENOTEMPTY 41
#define ENOSYS 40
#define EADDRINUSE 100
#define ECONNRESET 108
#elif defined(__APPLE__)
#define EAGAIN 35
#define EWOULDBLOCK 35
#define EINPROGRESS 36
#define ECONNREFUSED 61
#define ETIMEDOUT 60
#define ENOTEMPTY 66
#define ENOSYS 78
#define EADDRINUSE 48
#define ECONNRESET 54
#else
#define EAGAIN 11
#define EWOULDBLOCK 11
#define EINPROGRESS 115
#define ECONNREFUSED 111
#define ETIMEDOUT 110
#define ENOTEMPTY 39
#define ENOSYS 38
#define EADDRINUSE 98
#define ECONNRESET 104
#endif
