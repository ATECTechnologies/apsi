"""flac_decode for apsi run: a FLAC file's samples (use audio). Compiled programs: aot/rt/apsi_pcm.c, the same
numbers. Every part of the format: fixed and LPC prediction, Rice (and Rice2, escaped) residuals, wasted bits,
the three stereo decorrelations, any block size and sample rate, 4 to 32 bits, 1 to 8 channels; Vorbis comments
as tags. The frame CRC-16 is checked, so a damaged file is refused rather than played as noise."""
import numpy as np

from .errors import RuntimeErr


_CRC16 = []


def _crc16_fast(data):
    if not _CRC16:
        for i in range(256):
            c = i << 8
            for _ in range(8):
                c = ((c << 1) ^ 0x8005) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
            _CRC16.append(c)
    c = 0
    t = _CRC16
    for b in data:
        c = ((c << 8) & 0xFFFF) ^ t[(c >> 8) ^ b]
    return c


class _Bits:
    __slots__ = ("b", "pos", "n")

    def __init__(self, b, start):
        self.b, self.pos, self.n = b, start * 8, len(b) * 8

    def read(self, k):
        if k == 0:
            return 0
        if self.pos + k > self.n:
            raise RuntimeErr("flac_decode: the file ends inside a frame")
        p = self.pos
        byte = p >> 3
        end = (p + k + 7) >> 3
        v = int.from_bytes(self.b[byte:end], "big")
        v >>= (end * 8 - p - k)
        self.pos = p + k
        return v & ((1 << k) - 1)

    def signed(self, k):
        v = self.read(k)
        return v - (1 << k) if k and v >> (k - 1) else v

    def unary(self):
        b, p = self.b, self.pos
        n = 0
        while True:
            byte = p >> 3
            if byte >= len(b):
                raise RuntimeErr("flac_decode: the file ends inside a frame")
            cur = (b[byte] << (p & 7)) & 0xFF
            if cur:
                z = 8 - cur.bit_length()
                self.pos = p + z + 1
                return n + z
            step = 8 - (p & 7)
            n += step
            p += step

    def align(self):
        self.pos = (self.pos + 7) & ~7


def _residual(br, out, order, bs):
    method = br.read(2)
    if method > 1:
        raise RuntimeErr("flac_decode: an unknown residual coding")
    pbits, esc = (4, 15) if method == 0 else (5, 31)
    po = br.read(4)
    parts = 1 << po
    if (bs >> po) < order and parts > 1 or (bs % parts):
        raise RuntimeErr("flac_decode: a bad residual partition")
    i = order
    for part in range(parts):
        n = (bs >> po) - (order if part == 0 else 0)
        k = br.read(pbits)
        if k == esc:
            w = br.read(5)
            for _ in range(n):
                out[i] = br.signed(w)
                i += 1
        else:
            read, unary = br.read, br.unary
            for _ in range(n):
                u = (unary() << k) | read(k)
                out[i] = (u >> 1) ^ -(u & 1)
                i += 1


_FIXED = {0: [], 1: [1], 2: [2, -1], 3: [3, -3, 1], 4: [4, -6, 4, -1]}


def _subframe(br, bs, bps):
    if br.read(1):
        raise RuntimeErr("flac_decode: a bad subframe")
    t = br.read(6)
    wasted = 0
    if br.read(1):
        wasted = br.unary() + 1
        bps -= wasted
    s = [0] * bs
    if t == 0:
        v = br.signed(bps)
        s = [v] * bs
    elif t == 1:
        for i in range(bs):
            s[i] = br.signed(bps)
    elif 8 <= t <= 12 or t >= 32:
        order = t - 8 if t <= 12 else t - 31
        if order > bs:
            raise RuntimeErr("flac_decode: a predictor longer than its block")
        for i in range(order):
            s[i] = br.signed(bps)
        if t <= 12:
            coef, shift = _FIXED[order], 0
        else:
            prec = br.read(4) + 1
            if prec == 16:
                raise RuntimeErr("flac_decode: a bad LPC precision")
            shift = br.signed(5)
            coef = [br.signed(prec) for _ in range(order)]
            if shift < 0:
                raise RuntimeErr("flac_decode: a negative LPC shift")
        _residual(br, s, order, bs)
        if order:
            if t <= 12:                                       # fixed: integer differences, no shift
                if order == 1:
                    for i in range(1, bs):
                        s[i] += s[i - 1]
                elif order == 2:
                    for i in range(2, bs):
                        s[i] += 2 * s[i - 1] - s[i - 2]
                elif order == 3:
                    for i in range(3, bs):
                        s[i] += 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3]
                else:
                    for i in range(4, bs):
                        s[i] += 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4]
            else:
                c = coef
                for i in range(order, bs):
                    acc = 0
                    for j in range(order):
                        acc += c[j] * s[i - j - 1]
                    s[i] += acc >> shift
    else:
        raise RuntimeErr(f"flac_decode: subframe type {t} is reserved")
    if wasted:
        s = [v << wasted for v in s]
    return s


_RATES = [0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000]
_SIZES = [0, 8, 12, 0, 16, 20, 24, 32]


def flac_decode(data):
    """bytes of a FLAC file -> [Float32 tensor [frames, channels] in -1..1, sample rate, bits, tags]"""
    b = bytes(data)
    if b[:4] != b"fLaC":
        raise RuntimeErr("flac_decode: not a FLAC file (no fLaC at its start)")
    p, last = 4, False
    rate = ch = bps = total = 0
    tags = {}
    while not last:
        if p + 4 > len(b):
            raise RuntimeErr("flac_decode: the file ends inside its metadata")
        last, kind, n = bool(b[p] & 0x80), b[p] & 0x7F, int.from_bytes(b[p + 1:p + 4], "big")
        body = b[p + 4:p + 4 + n]
        if kind == 0 and n >= 34:
            v = int.from_bytes(body[10:18], "big")
            rate, ch, bps, total = v >> 44, ((v >> 41) & 7) + 1, ((v >> 36) & 31) + 1, v & ((1 << 36) - 1)
        elif kind == 4:
            q = 4 + int.from_bytes(body[0:4], "little")
            cnt = int.from_bytes(body[q:q + 4], "little")
            q += 4
            for _ in range(cnt):
                ln = int.from_bytes(body[q:q + 4], "little")
                kv = body[q + 4:q + 4 + ln].decode("utf-8", "replace")
                q += 4 + ln
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    tags[k.lower()] = v
        p += 4 + n
    if not rate:
        raise RuntimeErr("flac_decode: no STREAMINFO block")
    chans = [[] for _ in range(ch)]
    got = 0
    while p + 2 <= len(b) and (not total or got < total):
        if b[p] != 0xFF or (b[p + 1] & 0xFE) != 0xF8:
            raise RuntimeErr("flac_decode: a frame does not start where it should (damaged file)")
        start = p
        br = _Bits(b, p + 2)
        bsc, rc, ca, sc = br.read(4), br.read(4), br.read(4), br.read(3)
        br.read(1)
        first = br.read(8)                                      # the frame / sample number, UTF-8 style
        nb = 0
        while nb < 8 and first & (0x80 >> nb):
            nb += 1
        if nb == 1 or nb > 7:
            raise RuntimeErr("flac_decode: a bad frame number")
        for _ in range(max(0, nb - 1)):
            br.read(8)
        if bsc == 1:
            bs = 192
        elif 2 <= bsc <= 5:
            bs = 576 << (bsc - 2)
        elif bsc == 6:
            bs = br.read(8) + 1
        elif bsc == 7:
            bs = br.read(16) + 1
        elif bsc >= 8:
            bs = 256 << (bsc - 8)
        else:
            raise RuntimeErr("flac_decode: a reserved block size")
        if rc == 12:
            br.read(8)
        elif rc in (13, 14):
            br.read(16)
        elif rc == 15:
            raise RuntimeErr("flac_decode: a bad sample rate code")
        fbps = bps if sc == 0 else _SIZES[sc]
        if not fbps:
            raise RuntimeErr("flac_decode: a reserved sample size")
        br.read(8)                                              # (the header's CRC-8; CRC-16 covers the frame)
        nch = ca + 1 if ca < 8 else 2
        if ca > 10:
            raise RuntimeErr("flac_decode: a reserved channel assignment")
        if nch != ch:
            raise RuntimeErr("flac_decode: a frame with another channel count")
        subs = []
        for c in range(nch):
            side = (ca == 8 and c == 1) or (ca == 9 and c == 0) or (ca == 10 and c == 1)
            subs.append(_subframe(br, bs, fbps + (1 if side else 0)))
        br.align()
        end = br.pos >> 3
        if end + 2 > len(b):
            raise RuntimeErr("flac_decode: the file ends inside a frame")
        if _crc16_fast(b[start:end]) != int.from_bytes(b[end:end + 2], "big"):
            raise RuntimeErr("flac_decode: a frame's CRC does not match (damaged file)")
        if ca == 8:                                             # left, side
            subs[1] = [l - s for l, s in zip(subs[0], subs[1])]
        elif ca == 9:                                           # side, right
            subs[0] = [s + r for s, r in zip(subs[0], subs[1])]
        elif ca == 10:                                          # mid, side
            l_, r_ = [], []
            for m, s in zip(subs[0], subs[1]):
                m = (m << 1) | (s & 1)
                l_.append((m + s) >> 1)
                r_.append((m - s) >> 1)
            subs = [l_, r_]
        for c in range(ch):
            chans[c].extend(subs[c])
        got += bs
        p = end + 2
    if total and got < total:
        raise RuntimeErr(f"flac_decode: the file ends after {got} of its {total} samples (cut short)")
    if total and got > total:
        chans = [c[:total] for c in chans]
    x = np.array(chans, dtype=np.float64).T / float(1 << (bps - 1))
    return [x.astype(np.float32).reshape(-1, ch), rate, bps, tags]
