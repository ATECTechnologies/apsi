#pragma once
#include <stddef.h>
int _mkdir(const char *); int _rmdir(const char *); int _chdir(const char *); char *_getcwd(char *, int);
#define getcwd _getcwd
