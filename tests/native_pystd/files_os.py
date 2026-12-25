import os
import signal
import sys

os.makedirs("w/sub/deep", exist_ok=True)
with open("w/a.txt", "w") as f:
    f.writelines(["one\n", "two\n", "three\n"])
with open("w/sub/b.txt", "w") as f:
    f.write("x")
with open("w/crlf.txt", "wb") as f:
    f.write(b"l1\r\nl2\r\n")
with open("w/a.txt") as f:
    print(f.readable(), f.writable(), f.seekable())
    print(repr(f.readline()), f.tell())
    f.seek(0)
    print(repr(f.read(3)))
    print(next(f).strip())
with open("w/crlf.txt", newline="") as f:
    print(repr(f.read()))
with open("w/crlf.txt") as f:
    print(repr(f.read()))
for d, ds, fs in os.walk("w"):
    ds.sort()
    print(d.replace(os.sep, "/"), ds, sorted(fs))
print([d.replace(os.sep, "/") for d, _, _ in os.walk("w", topdown=False)])
print(os.stat("w/a.txt").st_size, os.path.getatime("w/a.txt") > 0, os.getpid() > 0)
print(os.path.commonpath(["w/sub/deep", "w/sub/b.txt"]).replace(os.sep, "/"))
os.rmdir("w/sub/deep")
print(os.path.exists("w/sub/deep"), signal.SIGINT, signal.getsignal(signal.SIGTERM) == signal.SIG_DFL)
print(sys.stdout.isatty() in (True, False), sys.getdefaultencoding())


class Lazy:
    def __getattr__(self, name):
        if name.startswith("x"):
            return name.upper()
        raise AttributeError(name)


lz = Lazy()
print(getattr(lz, "xy"), getattr(lz, "q", "default"), hasattr(lz, "xz"), hasattr(lz, "q"))
table = str.maketrans({"a": "1", "b": None})
print("abcab".translate(table), "hello".translate(str.maketrans("lo", "01", "h")))
print(dict.fromkeys(["k", "j"], 0))
s = set[str]()
s.add("v")
print(sorted(s), list[int]([3, 4]))
raise SystemExit(3)
