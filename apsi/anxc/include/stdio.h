#pragma once
#include <stddef.h>
#include <stdarg.h>
typedef struct _ANX_FILE FILE;
#ifdef _WIN32
FILE *__acrt_iob_func(unsigned);
#define stdin (__acrt_iob_func(0))
#define stdout (__acrt_iob_func(1))
#define stderr (__acrt_iob_func(2))
#elif defined(__APPLE__)
extern FILE *__stdinp, *__stdoutp, *__stderrp;
#define stdin __stdinp
#define stdout __stdoutp
#define stderr __stderrp
#else
extern FILE *stdin, *stdout, *stderr;
#endif
#define EOF (-1)
#define BUFSIZ 8192
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
int printf(const char *, ...); int fprintf(FILE *, const char *, ...); int sprintf(char *, const char *, ...);
int snprintf(char *, size_t, const char *, ...); int vsnprintf(char *, size_t, const char *, va_list);
int vfprintf(FILE *, const char *, va_list); int sscanf(const char *, const char *, ...);
int fflush(FILE *); int fputs(const char *, FILE *); int puts(const char *); int fputc(int, FILE *); int putchar(int);
int fgetc(FILE *); char *fgets(char *, int, FILE *); int getchar(void);
size_t fwrite(const void *, size_t, size_t, FILE *); size_t fread(void *, size_t, size_t, FILE *);
FILE *fopen(const char *, const char *); int fclose(FILE *); int fseek(FILE *, long, int); long ftell(FILE *);
int feof(FILE *); int ferror(FILE *); int remove(const char *); int rename(const char *, const char *);
void perror(const char *); int setvbuf(FILE *, char *, int, size_t); FILE *fdopen(int, const char *);
int fileno(FILE *); FILE *open_memstream(char **, size_t *); int fscanf(FILE *, const char *, ...);
int vsprintf(char *, const char *, va_list); int scanf(const char *, ...); int ungetc(int, FILE *); FILE *tmpfile(void);
FILE *freopen(const char *, const char *, FILE *); int fgetpos(FILE *, void *); char *tmpnam(char *); void setbuf(FILE *, char *);
int dprintf(int, const char *, ...); ssize_t getline(char **, size_t *, FILE *); FILE *popen(const char *, const char *); int pclose(FILE *); void rewind(FILE *);
#ifdef _WIN32                    /* the Universal C Runtime's values (another value is an invalid parameter there) */
#define _IOFBF 0x0000
#define _IOLBF 0x0040
#define _IONBF 0x0004
#else
#define _IOFBF 0
#define _IOLBF 1
#define _IONBF 2
#endif
