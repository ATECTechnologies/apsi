/* tail duplication of a loop header whose phi takes a value made in the header's own region around an inner
   loop (n -= k in Adler-32's outer loop, as rt/apsi_zlib.c): each copy must not keep its own n */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
static uint32_t adler32(uint32_t adler, const uint8_t *p, size_t n) {
    uint32_t a = adler & 0xFFFF, b = adler >> 16;
    while (n) {
        size_t k = n < 5552 ? n : 5552; n -= k;
        while (k--) { a += *p++; b += a; }
        a %= 65521; b %= 65521;
    }
    return (b << 16) | a;
}
int main(void) {
    static uint8_t p[100000]; unsigned s = 7;
    for (size_t i = 0; i < sizeof p; i++) { s = s * 1103515245u + 12345u; p[i] = (uint8_t)(s >> 16); }
    for (size_t n = 0; n <= sizeof p; n += 9999) printf("%zu %u\n", n, adler32(1, p, n));
    return 0;
}
