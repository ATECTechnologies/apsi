#pragma once
#include <stddef.h>
typedef int pid_t; typedef unsigned int uid_t; typedef unsigned int gid_t; typedef long off_t;
typedef unsigned int mode_t; typedef unsigned long ino_t; typedef unsigned long dev_t; typedef unsigned long nlink_t;
typedef long blksize_t; typedef long blkcnt_t; typedef unsigned int useconds_t;
#ifdef __APPLE__
typedef int suseconds_t;                          /* (macOS: struct timeval's tv_usec is 32 bits) */
#else
typedef long suseconds_t;
#endif
typedef unsigned int id_t;
