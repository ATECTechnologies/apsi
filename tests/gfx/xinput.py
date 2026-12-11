import time, sys
from Xlib import X, XK, display
from Xlib.ext import xtest
d = display.Display(sys.argv[1])
root = d.screen().root
win = None
for _ in range(200):
    for w in root.query_tree().children:
        if w.get_wm_name() == "Apsi input test":
            win = w
    if win: break
    time.sleep(0.05)
time.sleep(0.5)
win.set_input_focus(X.RevertToParent, X.CurrentTime)
d.sync()
def key(name, down):
    xtest.fake_input(d, X.KeyPress if down else X.KeyRelease, d.keysym_to_keycode(XK.string_to_keysym(name)))
    d.sync(); time.sleep(0.1)
key("a", True); key("a", False)
xtest.fake_input(d, X.MotionNotify, x=100, y=50); d.sync(); time.sleep(0.1)
xtest.fake_input(d, X.ButtonPress, 1); d.sync(); time.sleep(0.1)
xtest.fake_input(d, X.ButtonRelease, 1); d.sync(); time.sleep(0.1)
key("Escape", True); key("Escape", False)
