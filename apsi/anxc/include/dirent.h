#pragma once
#include <sys/types.h>
typedef struct __anx_DIR DIR;
#ifdef _WIN32
struct dirent { char d_name[260]; unsigned char d_type; };       /* (anx_support.c, over FindFirstFileA) */
#elif defined(__APPLE__)
struct dirent { unsigned long long d_ino; unsigned long long d_seekoff; unsigned short d_reclen; unsigned short d_namlen;
                unsigned char d_type; char d_name[1024]; };
#else
struct dirent { unsigned long d_ino; long d_off; unsigned short d_reclen; unsigned char d_type; char d_name[256]; };
#endif
DIR *opendir(const char *); struct dirent *readdir(DIR *); int closedir(DIR *);
#define DT_UNKNOWN 0
#define DT_DIR 4
#define DT_REG 8
#define DT_LNK 10
