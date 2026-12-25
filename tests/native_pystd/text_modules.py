import base64
import csv
import io
import textwrap
import urllib.parse
from urllib.parse import quote, urljoin, urlparse

for s in [b"", b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", bytes(range(250, 256))]:
    e = base64.b64encode(s)
    print(e, base64.b64decode(e) == s, base64.urlsafe_b64encode(s), base64.b32encode(s), base64.b16encode(s))
    assert base64.b32decode(base64.b32encode(s)) == s and base64.b16decode(base64.b16encode(s)) == s
print(base64.b64decode("Zm9v\nYmFy"), base64.encodebytes(b"x" * 60))
buf = io.StringIO()
buf.write("one\ntwo\n")
buf.writelines(["three\n"])
print(repr(buf.getvalue()), buf.tell())
buf.seek(0)
print(buf.readline(), buf.read(3), buf.readlines())
b = io.BytesIO(b"abc")
b.seek(0, 2)
b.write(b"def")
print(b.getvalue(), b.tell())
text = "The quick brown fox jumps over the lazy dog and keeps running far away from the hunters."
print(textwrap.wrap(text, 20))
print(textwrap.fill(text, 30, initial_indent="* ", subsequent_indent="  "))
print(textwrap.shorten(text, 40), textwrap.shorten("short", 40))
print(repr(textwrap.dedent("    a\n      b\n\n    c\n")), repr(textwrap.indent("x\n\ny\n", "> ")))
print(textwrap.wrap("supercalifragilisticexpialidocious word", 10))
out = io.StringIO()
w = csv.writer(out)
w.writerow(["name", "note", 3, 2.5, None])
w.writerow(["ann", 'says "hi", ok', -1, 0.1, ""])
w.writerows([["multi\nline", "x"], [""]])
print(repr(out.getvalue()))
rows = list(csv.reader(io.StringIO(out.getvalue())))
print(rows)
dw_out = io.StringIO()
dw = csv.DictWriter(dw_out, fieldnames=["a", "b"])
dw.writeheader()
dw.writerow({"a": 1, "b": "two words"})
dw.writerow({"a": 3})
print(repr(dw_out.getvalue()))
print([dict(r) for r in csv.DictReader(io.StringIO(dw_out.getvalue()))])
print(list(csv.reader(["a;b;'c;d'"], delimiter=";", quotechar="'")))
print(quote("a b/c?d=é"), urllib.parse.quote_plus("a b&c"), urllib.parse.unquote("%C3%A9%20x"), urllib.parse.unquote_plus("a+b%21"))
print(urllib.parse.urlencode({"q": "x y", "n": 3}), urllib.parse.urlencode([("k", [1, 2])], doseq=True))
u = urlparse("https://user:pw@Example.com:8443/a/b;p?x=1&y=2#frag")
print(u.scheme, u.netloc, u.path, u.params, u.query, u.fragment, u.hostname, u.port, u.username, u.password)
print(u.geturl(), urllib.parse.urlsplit("http://h/p?q#f").geturl())
print(urllib.parse.parse_qs("a=1&a=2&b=x+y&c="), urllib.parse.parse_qsl("a=1&c=", keep_blank_values=True))
for rel in ["g", "./g", "g/", "/g", "//g", "?y", "g?y", "#s", "g#s", "..", "../g", "../..", "../../g", "http://other/x"]:
    print(rel, urljoin("http://a/b/c/d;p?q", rel))
