"""pcm_decode / pcm_encode for apsi run: sound samples between bytes and Float32 tensors [frames, channels]
(use audio). Compiled programs: aot/rt/apsi_pcm.c, the same numbers."""
import numpy as np

from .errors import RuntimeErr


def pcm_decode(data, bits=16, channels=1, float=False):
    """bytes of little-endian samples -> Float32 tensor [frames, channels] in -1..1 (8-bit is unsigned, as in WAV)"""
    data = bytes(data)
    bits, ch = int(bits), int(channels)
    if not 1 <= ch <= 64:
        raise RuntimeErr("pcm_decode: channels is 1 to 64")
    if (bits not in (32, 64)) if float else (bits not in (8, 16, 24, 32)):
        raise RuntimeErr(f"pcm_decode: {bits}-bit {'float' if float else 'integer'} samples are not read")
    bpf = bits // 8 * ch
    m = len(data) // bpf * ch
    b = data[:m * (bits // 8)]
    if float:
        x = np.frombuffer(b, "<f4" if bits == 32 else "<f8").astype(np.float32)
    elif bits == 8:
        x = ((np.frombuffer(b, np.uint8).astype(np.int32) - 128) / np.float32(128.0)).astype(np.float32)
    elif bits == 16:
        x = (np.frombuffer(b, "<i2") / np.float32(32768.0)).astype(np.float32)
    elif bits == 24:
        u = np.frombuffer(b, np.uint8).reshape(-1, 3).astype(np.uint32)
        v = ((u[:, 0] << 8) | (u[:, 1] << 16) | (u[:, 2] << 24)).view(np.int32) >> 8
        x = (v / np.float32(8388608.0)).astype(np.float32)
    else:
        x = (np.frombuffer(b, "<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    return x.reshape(-1, ch)


def pcm_encode(t, bits=16, float=False):
    """a tensor of samples -> bytes, little-endian: x * 2^(bits-1) rounded and clipped, so a decoded sound comes back
    byte for byte"""
    bits = int(bits)
    if (bits != 32) if float else (bits not in (8, 16, 24, 32)):
        raise RuntimeErr(f"pcm_encode: {bits}-bit {'float' if float else 'integer'} samples are not written")
    x = np.nan_to_num(np.asarray(t, dtype=np.float32).reshape(-1), nan=0.0)
    if float:
        return x.astype("<f4").tobytes()
    top = 2.0 ** (bits - 1)
    s = np.clip(np.rint(np.clip(x.astype(np.float64), -2.0, 2.0) * top), -top, top - 1).astype(np.int64)
    if bits == 8:
        return (s + 128).astype(np.uint8).tobytes()
    if bits == 16:
        return s.astype("<i2").tobytes()
    if bits == 24:
        u = s.astype(np.int32).view(np.uint32)
        return np.stack([u & 255, (u >> 8) & 255, (u >> 16) & 255], 1).astype(np.uint8).tobytes()
    return s.astype("<i4").tobytes()


# ---------------------------------------------------------------- the speakers (audio.output), as apsi_pcm.c
import ctypes as _ct
import os as _os
import sys as _sys

_dev = {}


class _Alsa:
    def __init__(self):
        L = _ct.CDLL("libasound.so.2")
        self.L = L
        L.snd_pcm_open.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_char_p, _ct.c_int, _ct.c_int]
        L.snd_pcm_set_params.argtypes = [_ct.c_void_p, _ct.c_int, _ct.c_int, _ct.c_uint, _ct.c_uint, _ct.c_int,
                                         _ct.c_uint]
        L.snd_pcm_avail_update.argtypes = [_ct.c_void_p]
        L.snd_pcm_avail_update.restype = _ct.c_long
        L.snd_pcm_writei.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_ulong]
        L.snd_pcm_writei.restype = _ct.c_long
        L.snd_pcm_recover.argtypes = [_ct.c_void_p, _ct.c_int, _ct.c_int]
        L.snd_pcm_drain.argtypes = [_ct.c_void_p]
        L.snd_pcm_close.argtypes = [_ct.c_void_p]

    def open(self, rate, ch, latency):
        h = _ct.c_void_p()
        dev = (_os.environ.get("APSI_AUDIO_DEVICE") or "default").encode()
        if self.L.snd_pcm_open(_ct.byref(h), dev, 0, 1) < 0:
            return None
        if self.L.snd_pcm_set_params(h, 2, 3, ch, rate, 1, int(latency * 1000000 // max(rate, 1))) < 0:
            self.L.snd_pcm_close(h)
            return None
        return h

    def space(self, h):
        k = self.L.snd_pcm_avail_update(h)
        if k < 0:
            self.L.snd_pcm_recover(h, int(k), 1)
            k = self.L.snd_pcm_avail_update(h)
        return max(int(k), 0)

    def write(self, h, data, ch):
        frames, done = len(data) // (ch * 2), 0
        buf = _ct.create_string_buffer(data, len(data))
        while done < frames:
            k = self.L.snd_pcm_writei(h, _ct.byref(buf, done * ch * 2), frames - done)
            if k == -11:
                break
            if k < 0:
                if self.L.snd_pcm_recover(h, int(k), 1) < 0:
                    break
                continue
            done += k
        return done

    def close(self, h):
        self.L.snd_pcm_drain(h)
        self.L.snd_pcm_close(h)


class _WaveOut:
    NBUF = 8

    class Fmt(_ct.Structure):
        _fields_ = [("tag", _ct.c_uint16), ("ch", _ct.c_uint16), ("rate", _ct.c_uint32), ("bps", _ct.c_uint32),
                    ("align", _ct.c_uint16), ("bits", _ct.c_uint16), ("extra", _ct.c_uint16)]

    class Hdr(_ct.Structure):
        pass

    Hdr._fields_ = [("data", _ct.c_void_p), ("len", _ct.c_uint32), ("rec", _ct.c_uint32), ("user", _ct.c_size_t),
                    ("flags", _ct.c_uint32), ("loops", _ct.c_uint32), ("next", _ct.c_void_p), ("res", _ct.c_size_t)]

    def __init__(self):
        self.L = _ct.WinDLL("winmm.dll")

    def open(self, rate, ch, latency):
        f = self.Fmt(1, ch, rate, rate * ch * 2, ch * 2, 16, 0)
        h = _ct.c_void_p()
        if self.L.waveOutOpen(_ct.byref(h), 0xFFFFFFFF, _ct.byref(f), None, None, 0) != 0:
            return None
        fpb = max(latency // self.NBUF, 64)
        bufs = [_ct.create_string_buffer(fpb * ch * 2) for _ in range(self.NBUF)]
        hdrs = [self.Hdr() for _ in range(self.NBUF)]
        for b, x in zip(bufs, hdrs):
            x.data = _ct.cast(b, _ct.c_void_p)
            x.flags = 1
        return {"h": h, "fpb": fpb, "bufs": bufs, "hdrs": hdrs, "next": 0}

    def space(self, d):
        return sum(d["fpb"] for x in d["hdrs"] if x.flags & 1)

    def write(self, d, data, ch):
        bpf, frames, done = ch * 2, len(data) // (ch * 2), 0
        while done < frames:
            i = d["next"]
            x = d["hdrs"][i]
            if not x.flags & 1:
                break
            if x.flags & 2:
                self.L.waveOutUnprepareHeader(d["h"], _ct.byref(x), _ct.sizeof(x))
            k = min(frames - done, d["fpb"])
            _ct.memmove(d["bufs"][i], data[done * bpf:(done + k) * bpf], k * bpf)
            x.len, x.flags = k * bpf, 0
            self.L.waveOutPrepareHeader(d["h"], _ct.byref(x), _ct.sizeof(x))
            self.L.waveOutWrite(d["h"], _ct.byref(x), _ct.sizeof(x))
            d["next"] = (i + 1) % self.NBUF
            done += k
        return done

    def close(self, d):
        self.L.waveOutReset(d["h"])
        for x in d["hdrs"]:
            if x.flags & 2:
                self.L.waveOutUnprepareHeader(d["h"], _ct.byref(x), _ct.sizeof(x))
        self.L.waveOutClose(d["h"])


_backend = []


def audio_out(op, *a):
    """audio_device("open", rate, channels, latency) -> handle (0: no device) / ("space", h) / ("write", h, bytes) /
    ("close", h)"""
    if not _backend:
        try:
            _backend.append(_WaveOut() if _sys.platform == "win32" else _Alsa() if _sys.platform.startswith("linux")
                            else None)
        except OSError:
            _backend.append(None)
    B = _backend[0]
    if op == "open":
        if B is None:
            return 0
        d = B.open(int(a[0]), int(a[1]), int(a[2]))
        if d is None:
            return 0
        k = max(_dev) + 1 if _dev else 1
        _dev[k] = (d, int(a[1]))
        return k
    if not a or a[0] not in _dev:
        return 0
    d, ch = _dev[a[0]]
    if op == "space":
        return B.space(d)
    if op == "write":
        return B.write(d, bytes(a[1]), ch)
    if op == "close":
        B.close(d)
        del _dev[a[0]]
        return 0
    raise RuntimeErr(f"audio: unknown device operation {op}")
