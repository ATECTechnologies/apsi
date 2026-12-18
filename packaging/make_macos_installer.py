"""Build `ApsiSetup-<v>-macos.command`: one self-extracting installer for macOS 10.15+ (Intel and Apple silicon).

    python3 packaging/make_macos_installer.py [OUT_DIR]          (default: dist/macos)

Double-click it in Finder (the first time: right-click > Open, since it is not notarized) or run
`sh ApsiSetup-<v>-macos.command`. It installs for the current user, no administrator rights:

  ~/Library/Application Support/Apsi/<v>     Apsi itself (each version its own folder)
  ~/.local/bin/apsi, apsi-repl, apsi-run     the commands (added to PATH in ~/.zprofile and ~/.bash_profile)
  ~/Applications/Apsi.app                    opens .apsi files: double-click runs one in Terminal

It uses a Python 3.11+ already there (python.org, Homebrew, MacPorts, pyenv, uv); none is bundled. On Apple silicon
it checks Rosetta 2, which runs the x86-64 programs ANX writes (`softwareupdate --install-rosetta`).
"""
import io
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "packaging"))
from make_linux_installer import _add  # noqa: E402

HEADER = r'''#!/bin/sh
# Apsi @V@ installer for macOS 10.15+ (Intel and Apple silicon). No administrator rights needed.
#   double-click in Finder, or:  sh ApsiSetup-@V@-macos.command [--no-editors] [--no-app] [--uninstall]
set -e
V="@V@"
ROOT="${APSI_PREFIX:-$HOME/Library/Application Support/Apsi}"
BIN="${APSI_BIN:-$HOME/.local/bin}"
EDITORS=1; APP=1; UNINSTALL=0
for a in "$@"; do
  case "$a" in
    --no-editors) EDITORS=0 ;;
    --no-app) APP=0 ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help) sed -n 2,3p "$0"; exit 0 ;;
    -psn_*) ;;
    *) echo "unknown option: $a (see --help)"; exit 2 ;;
  esac
done
PREFIX="$ROOT/$V"
if [ "$UNINSTALL" = 1 ]; then
  [ -x "$PREFIX/uninstall.sh" ] && exec "$PREFIX/uninstall.sh"
  echo "Apsi $V is not installed in $ROOT"; exit 1
fi
say() { printf '\033[36m==>\033[0m %s\n' "$*"; }
pause() { [ -t 0 ] && { printf '\n%s ' "${1:-press Enter to close}"; read _; }; true; }
trap 'st=$?; [ $st -ne 0 ] && { echo; echo "Apsi was not installed (error $st)."; pause; }' EXIT

say "Apsi $V installer for macOS"
[ "$(uname -s)" = "Darwin" ] || { echo "this installer is for macOS (use ApsiSetup-$V-linux.sh on Linux)"; exit 1; }
MAJOR="$(sw_vers -productVersion | cut -d. -f1)"; MINOR="$(sw_vers -productVersion | cut -d. -f2)"
if [ "$MAJOR" -lt 10 ] || { [ "$MAJOR" = 10 ] && [ "$MINOR" -lt 15 ]; }; then
  echo "Apsi needs macOS 10.15 (Catalina) or newer; this is $(sw_vers -productVersion)."; exit 1
fi
ARCH="$(uname -m)"
case "$ARCH" in x86_64|arm64) ;; *) echo "Apsi runs on 64-bit Macs only; this one is $ARCH."; exit 1 ;; esac

PY=""
for c in python3.14 python3.13 python3.12 python3.11 python3 \
         /opt/homebrew/bin/python3 /usr/local/bin/python3 /opt/local/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
         "$HOME/.pyenv/shims/python3" "$HOME/.local/bin/python3"; do
  p="$(command -v "$c" 2>/dev/null || true)"
  if [ -n "$p" ] && "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) and sys.maxsize > 2**32 else 1)' 2>/dev/null; then
    PY="$p"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 or newer is needed (macOS's own /usr/bin/python3 is older). Install one, then run this again:"
  echo "  https://www.python.org/downloads/macos/   or:   brew install python@3.13"
  exit 1
fi
say "using $("$PY" --version 2>&1) ($PY)"

if [ "$ARCH" = arm64 ]; then
  if ! /usr/bin/arch -x86_64 /usr/bin/true 2>/dev/null; then
    say "Apple silicon: Rosetta 2 runs the x86-64 programs Apsi's compiler (ANX) writes; installing it"
    softwareupdate --install-rosetta --agree-to-license || \
      say "Rosetta 2 is not installed: apsi run --python works; for compiled programs run: softwareupdate --install-rosetta"
  fi
fi

TMP="$(mktemp -d)"
SKIP=$(awk '/^__APSI_ARCHIVE__$/ { print NR + 1; exit }' "$0")
tail -n +"$SKIP" "$0" | tar -xz -C "$TMP"
if [ -x "$PREFIX/uninstall.sh" ]; then
  say "replacing Apsi $V (other versions stay)"
  APSI_KEEP_SETTINGS=1 "$PREFIX/uninstall.sh" --quiet --keep-shared || true
fi
mkdir -p "$PREFIX" "$BIN" "$ROOT/bin"
cp -R "$TMP/apsi/." "$PREFIX/"
rm -rf "$TMP"
xattr -dr com.apple.quarantine "$PREFIX" 2>/dev/null || true
"$PY" -m compileall -q "$PREFIX/lib/apsi" >/dev/null 2>&1 || true

for cmd in apsi apsi-repl apsi-run; do
  case "$cmd" in
    apsi) body="exec \"$PY\" -P -X utf8 -m apsi \"\$@\"" ;;
    apsi-repl) body="exec \"$PY\" -P -X utf8 -m apsi repl \"\$@\"" ;;
    apsi-run) body="\"$PY\" -P -X utf8 -m apsi run \"\$@\"; s=\$?; [ -t 0 ] && { printf \"\\n[exit %s] press Enter to close \" \"\$s\"; read _; }; exit \$s" ;;
  esac
  printf '#!/bin/sh\n# Apsi %s\nPYTHONPATH="%s/lib${PYTHONPATH:+:$PYTHONPATH}"\nAPSI_INSTALL_ROOT="%s"\nAPSI_INSTALL_VERSION="%s"\nexport PYTHONPATH APSI_INSTALL_ROOT APSI_INSTALL_VERSION\n%s\n' \
    "$V" "$PREFIX" "$ROOT" "$V" "$body" > "$PREFIX/bin-$cmd"
  chmod 755 "$PREFIX/bin-$cmd"
done
ln -sf "$PREFIX/bin-apsi" "$BIN/apsi-$V"
for cmd in apsi apsi-repl apsi-run; do
  cat > "$ROOT/bin/$cmd" <<SH
#!/bin/sh
# Apsi: the version chosen with \`apsi use VERSION\` (current.txt), else the newest installed
R="$ROOT"
V="\$(cat "\$R/current.txt" 2>/dev/null)"
if [ -z "\$V" ] || [ ! -x "\$R/\$V/bin-$cmd" ]; then
  V="\$(ls "\$R" 2>/dev/null | grep -E '^[0-9]+\.[0-9]+' | while read d; do [ -x "\$R/\$d/bin-$cmd" ] && echo "\$d"; done | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)"
fi
[ -n "\$V" ] || { echo "Apsi is not installed in \$R" >&2; exit 1; }
exec "\$R/\$V/bin-$cmd" "\$@"
SH
  chmod 755 "$ROOT/bin/$cmd"
  ln -sf "$ROOT/bin/$cmd" "$BIN/$cmd"
done
echo "$V" > "$ROOT/current.txt"
say "commands: $BIN/apsi (Apsi $V now), apsi-repl, apsi-run, apsi-$V"

LINE="export PATH=\"$BIN:\$PATH\"   # Apsi"
for rc in "$HOME/.zprofile" "$HOME/.bash_profile"; do
  if ! grep -qs "# Apsi$" "$rc"; then printf '\n%s\n' "$LINE" >> "$rc"; fi
done

if [ "$APP" = 1 ] && command -v osacompile >/dev/null 2>&1; then
  APPDIR="$HOME/Applications/Apsi.app"
  mkdir -p "$HOME/Applications"
  rm -rf "$APPDIR"
  cat > "$TMP.applescript" <<OSA
on open theFiles
  repeat with f in theFiles
    set p to POSIX path of f
    tell application "Terminal"
      activate
      do script "clear; '$BIN/apsi-run' " & quoted form of p
    end tell
  end repeat
end open
on run
  tell application "Terminal"
    activate
    do script "'$BIN/apsi-repl'"
  end tell
end run
OSA
  osacompile -o "$APPDIR" "$TMP.applescript" && rm -f "$TMP.applescript"
  PL="$APPDIR/Contents/Info.plist"
  /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.atec.apsi" "$PL" 2>/dev/null || \
    /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string com.atec.apsi" "$PL"
  /usr/libexec/PlistBuddy -c "Delete :CFBundleDocumentTypes" "$PL" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Add :CFBundleDocumentTypes array" \
    -c "Add :CFBundleDocumentTypes:0 dict" \
    -c "Add :CFBundleDocumentTypes:0:CFBundleTypeName string 'Apsi program'" \
    -c "Add :CFBundleDocumentTypes:0:CFBundleTypeRole string Editor" \
    -c "Add :CFBundleDocumentTypes:0:LSHandlerRank string Owner" \
    -c "Add :CFBundleDocumentTypes:0:CFBundleTypeExtensions array" \
    -c "Add :CFBundleDocumentTypes:0:CFBundleTypeExtensions:0 string apsi" "$PL"
  if [ -f "$PREFIX/brand/apsi.icns" ]; then
    cp "$PREFIX/brand/apsi.icns" "$APPDIR/Contents/Resources/applet.icns"
  fi
  codesign --force -s - "$APPDIR" >/dev/null 2>&1 || true
  LSR=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
  [ -x "$LSR" ] && "$LSR" -f "$APPDIR" >/dev/null 2>&1 || true
  say "Apsi.app in ~/Applications: .apsi files open with it (Finder: Get Info > Open with > Apsi > Change All)"
fi

if [ "$EDITORS" = 1 ]; then
  PYTHONPATH="$PREFIX/lib" "$PY" -P -m apsi editors install --root "$PREFIX" 2>/dev/null | sed 's/^/    /' || true
fi

cat > "$PREFIX/uninstall.sh" <<UNI
#!/bin/sh
# removes Apsi $V; other versions stay
[ "\$1" = "--quiet" ] || echo "Removing Apsi $V"
PYTHONPATH="$PREFIX/lib" "$PY" -P -m apsi editors uninstall --root "$PREFIX" >/dev/null 2>&1 || true
rm -f "$BIN/apsi-$V"
rm -rf "$PREFIX"
case " \$* " in *" --keep-shared "*) exit 0 ;; esac
LEFT="\$(ls "$ROOT" 2>/dev/null | grep -E '^[0-9]+\.[0-9]+' | while read d; do [ -x "$ROOT/\$d/bin-apsi" ] && echo "\$d"; done | tail -n 1)"
if [ -z "\$LEFT" ]; then
  for cmd in apsi apsi-repl apsi-run; do rm -f "$BIN/\$cmd"; done
  rm -rf "$ROOT/bin" "$ROOT/current.txt" "$HOME/Applications/Apsi.app"
  for rc in "$HOME/.zprofile" "$HOME/.bash_profile"; do
    [ -f "\$rc" ] && sed -i '' '/# Apsi\$/d' "\$rc"
  done
  rmdir "$ROOT" 2>/dev/null || true
  [ "\$1" = "--quiet" ] || echo "Apsi removed (your settings in ~/.apsi are kept)."
else
  echo "\$LEFT" > "$ROOT/current.txt"
  [ "\$1" = "--quiet" ] || echo "Apsi $V removed; apsi now runs Apsi \$LEFT."
fi
UNI
chmod 755 "$PREFIX/uninstall.sh"

echo
PATH="$BIN:$PATH" "$BIN/apsi" version || true
say "ready. Open a new Terminal window, then try:  apsi   (REPL)   or   apsi run \"$PREFIX/examples/01_hello.apsi\""
say "remove: \"$PREFIX/uninstall.sh\""
trap - EXIT
pause
exit 0
__APSI_ARCHIVE__
'''


def icns(png_dir):
    """the Apple icon file from the brand PNGs (PNG entries: ic07 128, ic08 256, ic09 512, ic10 1024 px)"""
    import struct
    body = b""
    for tag, size in ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)):
        p = os.path.join(png_dir, f"apsi-{size}.png")
        if os.path.exists(p):
            data = open(p, "rb").read()
            body += tag + struct.pack(">I", 8 + len(data)) + data
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def build(out_dir, version=None):
    sys.path.insert(0, ROOT)
    from apsi import __version__ as v
    v = version or v
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        _add(tar, os.path.join(ROOT, "apsi"), "apsi/lib/apsi")
        _add(tar, os.path.join(ROOT, "editors"), "apsi/editors", skip=("node_modules",))
        _add(tar, os.path.join(ROOT, "docs"), "apsi/docs")
        _add(tar, os.path.join(ROOT, "examples"), "apsi/examples")
        _add(tar, os.path.join(ROOT, "assets", "brand", "png"), "apsi/brand/png")
        data = icns(os.path.join(ROOT, "assets", "brand", "png"))
        ti = tarfile.TarInfo("apsi/brand/apsi.icns")
        ti.size, ti.mode = len(data), 0o644
        tar.addfile(ti, io.BytesIO(data))
        for f in ("README.md", "CHANGELOG.md"):
            _add(tar, os.path.join(ROOT, f), f"apsi/{f}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"ApsiSetup-{v}-macos.command")
    with open(path, "wb") as fh:
        fh.write(HEADER.replace("@V@", v).encode("utf-8"))
        fh.write(buf.getvalue())
    os.chmod(path, 0o755)
    return path


if __name__ == "__main__":
    print(build(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist", "macos"))))
