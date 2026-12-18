#pragma once
#include <stddef.h>
#include <sys/types.h>
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#define F_OK 0
#define X_OK 1
#define W_OK 2
#define R_OK 4
#ifdef __APPLE__
#define _SC_NPROCESSORS_ONLN 58
#define _SC_PAGESIZE 29
#else
#define _SC_NPROCESSORS_ONLN 84
#define _SC_PAGESIZE 30
#define _SC_PHYS_PAGES 85
#define _SC_AVPHYS_PAGES 86
#endif
#define _SC_PAGE_SIZE _SC_PAGESIZE
ssize_t read(int, void *, size_t); ssize_t write(int, const void *, size_t); int close(int); off_t lseek(int, off_t, int);
int unlink(const char *); int rmdir(const char *); int chdir(const char *); char *getcwd(char *, size_t);
int access(const char *, int); long sysconf(int); pid_t getpid(void); pid_t getppid(void); pid_t fork(void);
int execv(const char *, char *const[]); int execvp(const char *, char *const[]); int execve(const char *, char *const[], char *const[]);
int pipe(int[2]); int dup(int); int dup2(int, int); unsigned int sleep(unsigned int); int usleep(useconds_t);
int isatty(int); ssize_t readlink(const char *, char *, size_t); int symlink(const char *, const char *);
int link(const char *, const char *); int fsync(int); int ftruncate(int, off_t); int truncate(const char *, off_t);
uid_t getuid(void); uid_t geteuid(void); gid_t getgid(void); int gethostname(char *, size_t); char *ttyname(int);
int setsid(void); int chown(const char *, uid_t, gid_t); long syscall(long, ...);
ssize_t pread(int, void *, size_t, off_t); ssize_t pwrite(int, const void *, size_t, off_t); int getpagesize(void);
#ifdef __APPLE__
char ***_NSGetEnviron(void);                      /* (a program's environ on macOS: <crt_externs.h>) */
#define environ (*_NSGetEnviron())
#else
extern char **environ;
#endif
int getentropy(void *, size_t);
