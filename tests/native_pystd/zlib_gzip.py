import atexit
import gzip
import zlib

words = [b"alpha", b"beta", b"gamma", b"\x00\xff", b"\n"]
data = b"".join(words[(i * 7 + i // 3) % 5] for i in range(20000)) + bytes(range(256)) * 20
for d in [b"", b"a", b"hello hello hello hello", data]:
    for lvl in (0, 1, 6, 9):
        assert zlib.decompress(zlib.compress(d, lvl)) == d
    print(len(d), zlib.decompress(zlib.compress(d, 9, -15), -15) == d, zlib.decompress(zlib.compress(d, 6, 31), 47) == d)
print(zlib.crc32(data), zlib.adler32(data), zlib.crc32(b"abc", 7), zlib.adler32(b""))
co = zlib.compressobj(9)
stream = co.compress(data[:1000]) + co.compress(data[1000:]) + co.flush()
do = zlib.decompressobj()
out = do.decompress(stream[:300]) + do.decompress(stream[300:] + b"TAIL")
print(out == data, do.eof, do.unused_data)
for bad in (b"not zlib data", zlib.compress(data)[:-10]):
    try:
        zlib.decompress(bad)
    except zlib.error as e:
        print("error:", e)
g = gzip.compress(data, mtime=0)
print(gzip.decompress(g) == data, gzip.decompress(g + g) == data + data, g[:4], g[8:10] == bytes([2, 255]))
with gzip.open("t.gz", "wt") as f:
    f.write("line one\nline two\n")
with gzip.open("t.gz", "rt") as f:
    print(f.readlines())
open("left_open.txt", "w").write("written at exit\n")
atexit.register(lambda: print(open("left_open.txt").read().strip()))
atexit.register(print, "last registered, first run")
