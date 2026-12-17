#pragma once
#include <stddef.h>
int _isatty(int); int _access(const char *, int); int _open(const char *, int, ...); int _close(int);
int _read(int, void *, unsigned); int _write(int, const void *, unsigned); int _dup(int); int _dup2(int, int);
long long _lseeki64(int, long long, int); int _setmode(int, int); int _fileno(void *);
#define isatty _isatty
#define access _access
