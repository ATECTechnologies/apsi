/* Apsi's C library: dynamic loading. A static program (apsi/anxld/elf_static.py) has no loader: dlopen finds
   nothing, and says why. (A program that loads another library, a GPU driver for one, is linked dynamically.) */
#include "sys.h"
#include <dlfcn.h>

static const char *why = "dynamic loading is not available in a program linked statically by ANX";
static int failed;
void *dlopen(const char *name, int flags) { (void)name; (void)flags; failed = 1; return 0; }
void *dlsym(void *h, const char *name) { (void)h; (void)name; failed = 1; return 0; }
int dlclose(void *h) { (void)h; return 0; }
char *dlerror(void) { if (!failed) return 0; failed = 0; return (char *)why; }
int dladdr(const void *a, Dl_info *info) { (void)a; (void)info; return 0; }
