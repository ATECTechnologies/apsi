#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
typedef struct { uint16_t lit; uint16_t dist; } ZSym;
#include <stdio.h>
/* A loop whose preheader LICM made (the inner insertion loop's i + 1): that value must not leave the outer loop.
   An LZ77 match finder with lazy matching (inlined twice), as in rt/apsi_zlib.c */
static unsigned long long H = 1469598103934665603ull; static long NS;
static void emit(const ZSym *s, int ns, size_t a, size_t b, int fin) {
    for (int i = 0; i < ns; i++) { H = (H ^ s[i].lit) * 1099511628211ull; H = (H ^ s[i].dist) * 1099511628211ull; }
    NS += ns; H ^= a * 31 + b + (size_t)fin;
}
static const struct { int good, lazy, nice, chain; } z_cfg[10] = {
    {0, 0, 0, 0}, {4, 4, 8, 4}, {4, 5, 16, 8}, {4, 6, 32, 32}, {4, 4, 16, 16}, {8, 16, 32, 32},
    {8, 16, 128, 128}, {8, 32, 128, 256}, {32, 128, 258, 1024}, {32, 258, 258, 4096}};
#define Z_WIN 32768
#define Z_BLOCK 16383
static void z_match(const uint8_t *p, size_t n, size_t at, const int32_t *head_prev, int chain, int nice, int good_len,
                    int *best_len, int *best_dist) {
    int bl = *best_len, bd = 0; size_t maxl = n - at < 258 ? n - at : 258;
    if (bl >= (int)maxl) return;
    if (bl >= good_len) chain >>= 2;
    for (int32_t c = head_prev[at]; c >= 0 && at - (size_t)c <= Z_WIN && chain-- > 0; c = head_prev[c]) {
        const uint8_t *a = p + at, *b = p + c;
        if (b[bl] != a[bl] || b[0] != a[0]) continue;
        size_t l = 0; while (l < maxl && a[l] == b[l]) l++;
        if ((int)l > bl) { bl = (int)l; bd = (int)(at - (size_t)c); if (bl >= nice || l == maxl) break; }
    }
    if (bd) { *best_len = bl; *best_dist = bd; }
}
static void run(const uint8_t *p, size_t n, int level) {
    int32_t *prev = (int32_t *)malloc((n + 1) * sizeof(int32_t)), *head = (int32_t *)malloc(sizeof(int32_t) << 15);
    ZSym *syms = (ZSym *)malloc(sizeof(ZSym) * (Z_BLOCK + 2));
    for (int i = 0; i < 1 << 15; i++) head[i] = -1;
    size_t inserted = 0;
#define Z_HASH(i) ((((uint32_t)p[i] << 10) ^ ((uint32_t)p[(i) + 1] << 5) ^ p[(i) + 2]) & 0x7FFF)
#define Z_INSERT_TO(lim) while (inserted < (lim)) { if (inserted + 2 < n) { uint32_t h = Z_HASH(inserted); prev[inserted] = head[h]; head[h] = (int32_t)inserted; } else prev[inserted] = -1; inserted++; }
    int ns = 0; size_t bstart = 0, i = 0;
    int lazy = level >= 4, chain = z_cfg[level].chain, nice = z_cfg[level].nice, good = z_cfg[level].good, lazy_lim = z_cfg[level].lazy;
    while (i < n) {
        Z_INSERT_TO(i + 1);
        int len = 2, dist = 0;
        if (i + 2 < n) z_match(p, n, i, prev, chain, nice, good, &len, &dist);
        if (dist && lazy && len < lazy_lim && i + 3 < n) {
            Z_INSERT_TO(i + 2);
            int l2 = len, d2 = 0; z_match(p, n, i + 1, prev, chain, nice, good, &l2, &d2);
            if (d2 && l2 > len) { syms[ns].lit = p[i]; syms[ns].dist = 0; ns++; i++; len = l2; dist = d2; }
        }
        if (dist && len >= 3) { syms[ns].lit = (uint16_t)len; syms[ns].dist = (uint16_t)dist; ns++; i += (size_t)len; }
        else { syms[ns].lit = p[i]; syms[ns].dist = 0; ns++; i++; }
        if (ns >= Z_BLOCK) { emit(syms, ns, bstart, i, i >= n); bstart = i; ns = 0; }
    }
    emit(syms, ns, bstart, n, 1);
    free(prev); free(head); free(syms);
}

int main(void) {
    static const char *words[] = {"alpha", "beta", "gamma", "delta", "\377", "\n"};
    size_t n = 0; static uint8_t p[120000]; unsigned s = 5;
    while (n < 100000) { s = s * 1103515245u + 12345u; const char *w = words[(s >> 16) % 6]; while (*w) p[n++] = (uint8_t)*w++; }
    for (int i = 0; i < 10240; i++) p[n++] = (uint8_t)i;
    for (int l = 1; l <= 9; l++) { H = 1469598103934665603ull; NS = 0; run(p, n, l); printf("%d %ld %016llx\n", l, NS, H); }
    return 0;
}
