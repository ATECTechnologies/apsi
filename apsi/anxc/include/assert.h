/* ANX C's own <assert.h> (no system headers are read); NDEBUG turns assert off, as the standard says */
#undef assert
#ifdef NDEBUG
#define assert(e) ((void)0)
#else
#include <stdio.h>
#include <stdlib.h>
#ifndef __ANX_ASSERT_FAIL
#define __ANX_ASSERT_FAIL
static void __anx_assert_fail(const char *expr, const char *file, int line, const char *fn) {
    fprintf(stderr, "%s:%d: %s: Assertion `%s' failed.\n", file, line, fn, expr);
    abort();
}
#endif
#define assert(e) ((e) ? (void)0 : __anx_assert_fail(#e, __FILE__, __LINE__, __func__))
#endif
