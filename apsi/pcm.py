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
