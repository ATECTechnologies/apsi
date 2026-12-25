flag = 3 > 2
names = ["ann", "bob's"]
d = {"x": None, "y": [True, "z"], 3: (1,)}
print(flag, names, d, range(4), {5})
print(f"flag={flag} names={names} {None}", str(None), repr("q"))
a, b, name = 3, 2.71828, "ann"
print("%s and %r" % (a > 1, [name]))
print("[%5d|%-5d|%05d|%+d] [%.2f|%8.3f|%-8.1f|%e] [%x|%#x|%o|%X] [%10s|%-10s|%%]" % (a, a, a, a, b, b, b, b, 255, 255, 8, 255, name, name))
print("%(n)s has %(v)d" % {"n": name, "v": 7.9}, "%s" % name, "%d%%" % 50, "%.1f" % 2)
