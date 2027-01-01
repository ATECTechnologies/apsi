"""Apsi security model: capability permissions with path/host scoping, resource limits,
security profiles, static capability audit and installation integrity checks.

Permissions (deny by default except what the profile grants):
  read   : read files            --allow-read[=DIR,DIR]
  write  : create/modify files   --allow-write[=DIR,DIR]
  net    : outbound + listening  --allow-net[=HOST,HOST:PORT,:PORT]
  env    : environment variables --allow-env[=NAME,NAME]
  python : import Python modules --allow-python
  ffi    : load native libraries --allow-ffi

Profiles (default from ~/.apsi/config.json, override with --profile):
  sandbox   : nothing at all
  strict    : read/write only inside the program's own folder
  standard  : read/write files anywhere and reach the internet (default; private and loopback addresses
              need --allow-net=HOST)
  developer : everything (same as --allow-all)
"""
import hashlib
import json
import os
import sys
import threading

from .errors import ApsiError

ALL = None          # scope value meaning "no restriction"
PROFILES = ("sandbox", "strict", "standard", "developer")


class PermissionErr(ApsiError):
    kind = "PermissionError"


class Policy:
    def __init__(self):
        self.read = []          # [] = denied, ALL = anywhere, [dirs] = only there
        self.write = []
        self.net = []
        self.env = []
        self.python = False
        self.ffi = False
        self.block_private = False   # wildcard --allow-net may not reach private/loopback addresses
        self.unguarded = False       # True only for internal tooling, never from the command line
        self.ffi_pins = {}           # library name or path -> sha256 (from --allow-ffi=lib@sha256)
        self.no_write = []           # (root, source): never written (policy files: [protect] write)
        self.no_read = []            # (root, source): never read (policy files: [protect] read)
        self.net_deny = []           # (host pattern, source): never reached (policy files: [protect] net)
        self.guard_limit = None      # the wiper monitor's limit and window (policy files: [guard])
        self.guard_window = None

    # -- legacy set view: {"fs", "net", "python", "ffi", "env"} for older code and permissions()
    def as_set(self):
        s = set()
        if self.read != [] or self.write != []:
            s.add("fs")
        if self.net != []:
            s.add("net")
        if self.env != []:
            s.add("env")
        if self.python:
            s.add("python")
        if self.ffi:
            s.add("ffi")
        return s

    @classmethod
    def from_set(cls, perms):
        p = cls()
        perms = set(perms or ())
        if "fs" in perms:
            p.read = ALL
            p.write = ALL
        if "net" in perms:
            p.net = ALL
        if "env" in perms:
            p.env = ALL
        p.python = "all" if "python" in perms else False
        p.ffi = "ffi" in perms
        return p

    @classmethod
    def profile(cls, name, base_dir=None):
        p = cls()
        if name == "sandbox":
            return p
        if name == "strict":
            root = os.path.realpath(base_dir or os.getcwd())
            p.read = [root]
            p.write = [root]
            p.block_private = True
            return p
        if name == "developer":
            return cls.from_set({"fs", "net", "env", "python", "ffi"})
        p.read = ALL
        p.write = ALL
        p.net = ALL                  # the internet is open by default; the local network is not
        p.block_private = True
        return p

    def describe(self):
        def scope(v):
            return "anywhere" if v is ALL else ("denied" if v == [] else ", ".join(v))
        return {"read": scope(self.read), "write": scope(self.write), "net": scope(self.net),
                "env": scope(self.env), "python": self.python, "ffi": self.ffi}


# ------------------------------------------------------------------ checks
def _policy(interp):
    pol = getattr(interp, "policy", None)
    if pol is None:
        pol = Policy.from_set(getattr(interp, "permissions", {"fs"}))
        interp.policy = pol
    return pol


def _within(path, roots):
    rp = os.path.realpath(path)
    for r in roots:
        r = os.path.realpath(r)
        if rp == r or rp.startswith(r.rstrip(os.sep) + os.sep):
            return True
    return False


# ------------------------------------------------------------------ guarded locations
# Writes here are refused for every profile: a program must never be able to raise its own
# permissions (config.json), tamper with the runtime, or plant start-up code.
def protected_write_roots():
    home = os.path.expanduser("~")
    roots = [config_dir(), os.path.dirname(os.path.abspath(__file__)), sys.prefix, sys.exec_prefix,
             os.path.join(home, ".ssh"), os.path.join(home, ".gnupg"),
             os.path.join(home, ".bashrc"), os.path.join(home, ".profile"), os.path.join(home, ".zshrc"),
             os.path.join(home, ".bash_profile"), os.path.join(home, ".config", "autostart"),
             os.path.join(home, ".local", "bin")]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", os.path.join(home, "AppData", "Roaming"))
        roots += [os.path.join(appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Startup"),
                  os.environ.get("SystemRoot", r"C:\Windows"),
                  os.environ.get("ProgramFiles", r"C:\Program Files"),
                  os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")]
    else:
        roots += ["/etc", "/bin", "/sbin", "/usr", "/boot", "/lib", "/lib64", "/proc", "/sys", "/dev"]
    extra = os.environ.get("APSI_PROTECT")
    if extra:
        roots += _split(extra.replace(os.pathsep, ","))
    if "protected" in unlocked():
        roots = [config_dir()] + _split((extra or "").replace(os.pathsep, ","))    # ~/.apsi always stays closed
    return [r for r in roots if r]


# Reads here are refused unless the folder is listed explicitly (--allow-read=~/.ssh):
# a blanket "read anywhere" grant does not include credentials.
def secret_read_roots():
    home = os.path.expanduser("~")
    names = [".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".pgpass", ".git-credentials",
             os.path.join(".config", "gcloud"), os.path.join(".config", "gh"),
             os.path.join(".mozilla", "firefox"), os.path.join(".config", "google-chrome"),
             os.path.join(".config", "chromium"), os.path.join(".password-store")]
    roots = [os.path.join(home, n) for n in names]
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", os.path.join(home, "AppData", "Local"))
        appdata = os.environ.get("APPDATA", os.path.join(home, "AppData", "Roaming"))
        roots += [os.path.join(local, "Google", "Chrome", "User Data"),
                  os.path.join(local, "Microsoft", "Edge", "User Data"),
                  os.path.join(appdata, "Mozilla", "Firefox"),
                  os.path.join(appdata, "Microsoft", "Credentials"),
                  os.path.join(local, "Microsoft", "Credentials"),
                  os.path.join(appdata, "Microsoft", "Protect")]
    else:
        roots += ["/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/root"]
    roots.append(os.path.join(config_dir(), "secrets"))
    if "secrets" in unlocked():
        return [os.path.join(config_dir(), "secrets")]
    return roots


_BAD_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


def _sanity(path, what):
    if not isinstance(path, str) or not path:
        raise PermissionErr(f"{what}: path must be a non-empty string")
    if "\x00" in path:
        raise PermissionErr(f"{what}: path contains a NUL byte")
    if os.name == "nt":
        p = path.replace("/", "\\")
        if p.startswith("\\\\?\\") or p.startswith("\\\\.\\"):
            raise PermissionErr(f"{what}: device and \\\\?\\ paths are not allowed")
        stem = os.path.basename(p).split(".")[0].upper()
        if stem in _BAD_NAMES:
            raise PermissionErr(f"{what}: '{path}' is a reserved device name")
        if ":" in p[2:]:
            raise PermissionErr(f"{what}: alternate data streams are not allowed ('{path}')")


def check_path(interp, path, mode, what="file access"):
    """Resolve `path` against the running program's folder and enforce read/write scopes.

    Symlinks are resolved before the check, so a link inside an allowed folder cannot
    point outside it. Guarded locations are refused even when the scope is "anywhere"."""
    pol = _policy(interp)
    _sanity(path, what)
    base = interp.dir_stack[-1] if getattr(interp, "dir_stack", None) else os.getcwd()
    full = path if os.path.isabs(path) else os.path.join(base, path)
    scopes = [pol.read] if mode == "read" else ([pol.write] if mode == "write" else [pol.read, pol.write])
    for sc in scopes:
        if sc == []:
            flag = "--allow-read" if sc is pol.read else "--allow-write"
            if mode == "rw":
                flag = "--allow-read and --allow-write"
            raise PermissionErr(f"{what} ('{path}') needs {mode} permission; run with {flag} "
                                f"(or a profile that allows it; or lift it for every run: apsi security unlock {mode if mode != 'rw' else 'read write'})")
        if sc is not ALL and not _within(full, sc):
            raise PermissionErr(f"{what}: '{path}' is outside the allowed folders ({', '.join(sc)})")
    for root, src in (getattr(pol, "no_read", []) if mode in ("read", "rw") else []):
        if _within(full, [root]):
            _record(interp, "denied-read", full)
            raise PermissionErr(f"{what}: '{path}' is closed to programs by your policy ({src})")
    for root, src in (getattr(pol, "no_write", []) if mode in ("write", "rw") else []):
        if _within(full, [root]):
            _record(interp, "denied-write", full)
            raise PermissionErr(f"{what}: '{path}' is protected by your policy ({src}); programs can never write there")
    if mode in ("write", "rw") and interp is not None and not getattr(pol, "unguarded", False):
        from .guard import monitor_for
        monitor_for(interp).destructive(os.path.realpath(full), what)
    if mode in ("write", "rw") and not getattr(pol, "unguarded", False) and _within(full, protected_write_roots()):
        _record(interp, "denied-write", full)
        raise PermissionErr(f"{what}: '{path}' is a protected location (Apsi settings, the runtime, "
                            f"system folders, shell start-up files); programs can never write there unless you run "
                            f"apsi security unlock protected --force (Apsi's own settings stay closed even then)")
    if mode in ("read", "rw") and pol.read is ALL and _within(full, secret_read_roots()):
        _record(interp, "denied-read", full)
        raise PermissionErr(f"{what}: '{path}' holds credentials or browser data; allow it explicitly "
                            f"with --allow-read={os.path.dirname(os.path.realpath(full))}{_hint('secrets')}")
    return os.path.realpath(full)


def audit_on():
    """security events go to ~/.apsi/audit.log when asked (APSI_AUDIT_LOG, config audit_log) and always while a
    restriction is lifted, so what ran with less protection can be looked at later (apsi security log)"""
    return bool(os.environ.get("APSI_AUDIT_LOG") or load_config().get("audit_log") or unlocked())


def _hint(name):
    return f"; or lift it for every run: apsi security unlock {name}" + (" --force" if name in FORCE_ONLY else "")


def _record(interp, kind, detail):
    """Append a security event to the audit log (~/.apsi/audit.log) when logging is enabled."""
    if not audit_on():
        return
    try:
        import time
        os.makedirs(config_dir(), exist_ok=True)
        log = os.path.join(config_dir(), "audit.log")
        if os.path.exists(log) and os.path.getsize(log) > 5 * 1024 * 1024:
            os.replace(log, log + ".1")          # keep one 5 MB generation
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": kind, "detail": str(detail),
                                 "pid": os.getpid()}) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ network guard (SSRF)
def _ip_blocked(ip):
    """Cloud metadata, link-local, multicast and unspecified addresses are never reachable
    through a wildcard grant; loopback and private ranges only with an explicit host."""
    import ipaddress
    a = ipaddress.ip_address(ip)
    if getattr(a, "ipv4_mapped", None):
        a = a.ipv4_mapped
    if a.is_link_local or a.is_multicast or a.is_unspecified or a.is_reserved:
        return "link-local/metadata"
    if a.is_loopback or a.is_private:
        return "private"
    return None


def resolve_checked(interp, host, port, what="network access"):
    """Resolve `host` and refuse addresses that a wildcard --allow-net must not reach
    (defeats DNS tricks such as evil.example -> 169.254.169.254). Returns the IPs."""
    import socket
    pol = _policy(interp)
    explicit = pol.net is not ALL and any(e.lower().split(":")[0] == (host or "").lower() for e in pol.net if e)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        # not a refusal: the name does not resolve (offline, no DNS, a typo)
        raise ConnectionError(f"{what}: cannot resolve the host name '{host}' ({e}); check the name and the "
                              f"network connection") from None
    ips = sorted({i[4][0] for i in infos})
    for ip in ips:
        why = _ip_blocked(ip.split("%")[0])
        if why == "link-local/metadata" and not explicit and not getattr(pol, "net_open", False):
            _record(interp, "denied-net", f"{host} -> {ip}")
            raise PermissionErr(f"{what}: '{host}' resolves to {ip} ({why}); this address is blocked "
                                f"unless the host is listed exactly in --allow-net{_hint('net-guard')}")
        if why == "private" and not explicit and pol.net is ALL and getattr(pol, "block_private", False):
            _record(interp, "denied-net", f"{host} -> {ip}")
            raise PermissionErr(f"{what}: '{host}' resolves to private address {ip}; list it in --allow-net "
                                f"to reach internal services{_hint('private-net')}")
    return ips


def check_listen(interp, host, port=None, what="listening"):
    """A server: the default profile reaches the internet but opens no port; --allow-net (any form) does."""
    pol = _policy(interp)
    if pol.net is ALL and pol.block_private:
        alt = f" or --allow-net=:{port}" if port and int(port) > 0 else ""
        raise PermissionErr(f"{what} needs --allow-net: the default reaches the internet but opens no port to "
                            f"others; run with --allow-net{alt}{_hint('net')}")
    check_net(interp, host, port, what)


def check_net(interp, host, port=None, what="network access"):
    pol = _policy(interp)
    if pol.net == []:
        raise PermissionErr(f"{what} needs permission 'net'; run with --allow-net or --allow-net={host}{_hint('net')}")
    host = (host or "").lower()
    for pat, src in getattr(pol, "net_deny", []):
        if _host_matches(pat, host):
            _record(interp, "denied-net", f"{host}:{port}")
            raise PermissionErr(f"{what}: '{host}' is blocked by your policy ({src})")
    if pol.net is ALL:
        return
    for entry in pol.net:
        e = entry.lower()
        h, _, p = e.rpartition(":") if e.count(":") == 1 else (e, "", "")
        if e.startswith(":"):
            if port is not None and str(port) == e[1:]:
                return
            continue
        if (h or e) in (host, "*") and (not p or port is None or str(port) == p):
            return
        if (h or e).startswith("*.") and host.endswith((h or e)[1:]) and (not p or port is None or str(port) == p):
            return
    _record(interp, "denied-net", f"{host}:{port}")
    raise PermissionErr(f"{what}: '{host}{':' + str(port) if port else ''}' is not in --allow-net "
                        f"({', '.join(pol.net)})")


def _host_matches(pat, host):
    p = pat.lower().split(":")[0]
    return p == host or p == "*" or (p.startswith("*.") and (host.endswith(p[1:]) or host == p[2:]))


def check_env(interp, name):
    pol = _policy(interp)
    if pol.env == []:
        raise PermissionErr(f"reading environment variable '{name}' needs --allow-env{_hint('env')}")
    if pol.env is not ALL and name not in pol.env:
        raise PermissionErr(f"environment variable '{name}' is not in --allow-env ({', '.join(pol.env)})")


def need(interp, perm, what):
    """Coarse check used by older call sites."""
    pol = _policy(interp)
    ok = {"fs": pol.read != [] or pol.write != [], "net": pol.net != [], "env": pol.env != [],
          "python": pol.python, "ffi": pol.ffi}.get(perm, False)
    if not ok:
        if perm == "fs":
            raise PermissionErr(f"{what} is not allowed in sandbox mode")
        if perm == "python":
            raise PermissionErr(f"{what} uses Python and needs --allow-python (or --allow-all){_hint('python')}")
        flag = {"net": "--allow-net", "env": "--allow-env", "ffi": "--allow-ffi"}[perm]
        raise PermissionErr(f"{what} needs permission '{perm}'; run with {flag} or --allow-all{_hint(perm)}")


# ------------------------------------------------------------------ config & profiles
def config_dir():
    return os.environ.get("APSI_HOME") or os.path.join(os.path.expanduser("~"), ".apsi")


def load_config():
    path = os.path.join(config_dir(), "config.json")
    try:
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    os.makedirs(config_dir(), exist_ok=True)
    path = os.path.join(config_dir(), "config.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    os.replace(tmp, path)
    return path


def _split(v):
    return [x.strip() for x in str(v).split(",") if x.strip()]


POLICY_FILE = "policy.toml"


def user_policy_path():
    return os.environ.get("APSI_POLICY_FILE") or os.path.join(config_dir(), POLICY_FILE)


def _read_policy_toml(path):
    from .project import read_toml
    try:
        data = read_toml(path)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise PermissionErr(f"cannot read the policy file '{path}': {e}")
    return data if isinstance(data, dict) else {}


def _list(v, where):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return v
    raise PermissionErr(f"{where} must be a text or a list of texts")


# ------------------------------------------------------------------ unlocking restrictions (apsi security)
# Every restriction Apsi puts on programs can be lifted by the computer's owner, one by one or all at once, for a
# while or until locked again, from the command line only (`apsi security unlock ...`): never by a program, a
# project file or an environment variable. ~/.apsi stays closed in every case, so a program cannot unlock itself,
# and every change is written to ~/.apsi/security.log.
UNLOCKS = {
    "read": ("programs read files anywhere", "a program can read your documents"),
    "write": ("programs write files anywhere (still not the guarded locations)", "a program can change or delete your files"),
    "net": ("programs reach any host", "a program can send your data anywhere"),
    "env": ("programs read any environment variable", "API tokens in the environment are readable"),
    "python": ("programs import any Python module (subprocess, os, ctypes, socket)", "full access through Python"),
    "ffi": ("programs load native libraries without a pinned hash", "native code runs with your rights"),
    "secrets": ("a blanket read grant also covers ~/.ssh, ~/.aws, browser profiles and other credentials",
                "keys and passwords become readable"),
    "protected": ("the guarded locations become writable (system folders, shell start-up files, the runtime); "
                  "~/.apsi itself stays closed", "a program can plant code that runs at log-in or break the system"),
    "net-guard": ("cloud metadata and link-local addresses are reachable through a wildcard net grant",
                  "a program on a cloud machine can read its credentials (169.254.169.254)"),
    "private-net": ("a wildcard net grant reaches private and loopback addresses (also under strict)",
                    "a program can reach services inside your network"),
    "overwrite-guard": ("the wiper / ransomware monitor no longer stops a program that changes many files",
                        "a runaway or hostile program can damage many files before it is noticed"),
    "scan": ("the static threat scan before a run no longer blocks (it still reports)",
             "known-dangerous code runs"),
    "sandbox": ("what is lifted also reaches runs started with --sandbox",
                "a program you meant to run sealed gets the lifted rights"),
}
# lifted only when named with --force: `unlock all` leaves them in place
FORCE_ONLY = ("secrets", "protected", "net-guard", "overwrite-guard", "sandbox")
UNLOCK_FILE = "unlock.json"


def unlock_path():
    return os.path.join(config_dir(), UNLOCK_FILE)


def unlocked():
    """{id: until (epoch seconds) or None} of the restrictions lifted now (expired ones are dropped)"""
    import json
    import time
    try:
        with open(unlock_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    now = time.time()
    out = {}
    for k, until in (data.get("unlocked") or {}).items():
        if k in UNLOCKS and (until is None or (isinstance(until, (int, float)) and until > now)):
            out[k] = until
    return out


def _security_log(line):
    import time
    os.makedirs(config_dir(), exist_ok=True)
    with open(os.path.join(config_dir(), "security.log"), "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def unlock_names(ids, on=True, force=False):
    """the restrictions `ids` name: "all" is every one when locking, and when lifting every one but FORCE_ONLY
    (those only with force); naming a FORCE_ONLY one without force is refused"""
    if "all" in ids:
        if not on or force:
            return list(UNLOCKS)
        return [i for i in UNLOCKS if i not in FORCE_ONLY]
    bad = [i for i in ids if i not in UNLOCKS]
    if bad:
        raise PermissionErr(f"unknown restriction {', '.join(bad)}; the names are: {', '.join(UNLOCKS)}, all")
    hard = [i for i in ids if i in FORCE_ONLY]
    if on and hard and not force:
        raise PermissionErr(f"{', '.join(hard)}: lifted only on direct request: apsi security unlock "
                            f"{' '.join(hard)} --force")
    return list(dict.fromkeys(ids))


def set_unlocked(ids, on, seconds=None, force=False):
    """lift (on) or restore the restrictions ids ("all": see unlock_names); returns the new state"""
    import json
    import time
    ids = unlock_names(ids, on, force)
    cur = unlocked()
    until = time.time() + seconds if seconds else None
    for i in ids:
        if on:
            cur[i] = until
        else:
            cur.pop(i, None)
    os.makedirs(config_dir(), exist_ok=True)
    tmp = unlock_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"unlocked": cur}, fh, indent=1)
    os.replace(tmp, unlock_path())
    _security_log(("unlock " if on else "lock ") + ",".join(ids) +
                  (f" for {int(seconds)} s" if on and seconds else "") + f" (user {_who()}, pid {os.getpid()})")
    return cur


def _who():
    try:
        import getpass
        return getpass.getuser()
    except Exception:                                         # noqa: BLE001
        return "?"


def apply_unlocks(pol, sandboxed=False):
    """the lifted restrictions on a run's policy (not under --sandbox: a sandbox stays a sandbox)"""
    u = unlocked()
    if sandboxed and "sandbox" not in u:
        u = {}
    pol.unlocked = sorted(u)
    if not u:
        return pol
    for name in ("read", "write", "net", "env"):
        if name in u:
            setattr(pol, name, ALL)
    if "python" in u:
        pol.python = "all"
    if "ffi" in u:
        pol.ffi = True
        pol.ffi_pins = {}
    if "private-net" in u:
        pol.block_private = False
    if "net-guard" in u:
        pol.net_open = True
    if "overwrite-guard" in u:
        pol.guard_limit = 10 ** 9
    return pol


def apply_policy_files(pol, program_path=None, sandboxed=False):
    """Your own rules on top of the profile and the flags, the same on every engine.

    ~/.apsi/policy.toml (or APSI_POLICY_FILE) is yours: [grant] gives every program more (read, write, net, env,
    python = "safe" | "all", ffi = true) unless the run is --sandbox; [protect] closes places for good (write =
    folders never written, read = folders never read, net = hosts never reached); [guard] sets the wiper monitor
    (max_overwrites, window) and block_private_net. A project's apsi.toml [policy] can only make things stricter:
    its [protect] entries are added, its [guard] can only lower the limit or turn block_private_net on, and a
    [grant] there is refused (a downloaded project must not give itself permissions)."""
    home = os.path.expanduser("~")

    def path_of(x, base):
        x = os.path.expanduser(x)
        return os.path.realpath(x if os.path.isabs(x) else os.path.join(base, x))

    upath = user_policy_path()
    user = _read_policy_toml(upath)
    shown = upath.replace(home, "~", 1) if upath.startswith(home) else upath
    grant = user.get("grant") or {}
    if grant and not sandboxed:
        for name in ("read", "write"):
            items = _list(grant.get(name), f"{shown} [grant] {name}")
            if "*" in items:
                setattr(pol, name, ALL)
            elif items and getattr(pol, name) is not ALL:
                setattr(pol, name, list(getattr(pol, name)) + [path_of(x, home) for x in items])
        for name in ("net", "env"):
            items = _list(grant.get(name), f"{shown} [grant] {name}")
            if "*" in items:
                setattr(pol, name, ALL)
            elif items and getattr(pol, name) is not ALL:
                setattr(pol, name, list(getattr(pol, name)) + items)
        py = grant.get("python")
        if py in ("safe", "all", True) and pol.python != "all":
            pol.python = "all" if py == "all" else "safe"
        if grant.get("ffi") is True:
            pol.ffi = True
    sources = [(user, shown, home, True)]
    if program_path:
        from .project import find_project, read_toml, CONFIG
        root = find_project(os.path.dirname(os.path.abspath(program_path)))
        if root:
            try:
                proj = (read_toml(os.path.join(root, CONFIG)).get("policy") or {})
            except (OSError, ValueError):
                proj = {}
            if proj.get("grant"):
                raise PermissionErr(f"{os.path.join(root, CONFIG)}: [policy.grant] is not allowed in a project; "
                                    f"grants come from the command line or {shown}")
            sources.append((proj, "apsi.toml", root, False))
    for data, src, base, mine in sources:
        prot = data.get("protect") or {}
        pol.no_write += [(path_of(x, base), src) for x in _list(prot.get("write"), f"{src} [protect] write")]
        pol.no_read += [(path_of(x, base), src) for x in _list(prot.get("read"), f"{src} [protect] read")]
        pol.net_deny += [(x, src) for x in _list(prot.get("net"), f"{src} [protect] net")]
        g = data.get("guard") or {}
        lim, win = g.get("max_overwrites"), g.get("window")
        if lim is not None:
            if not isinstance(lim, int) or isinstance(lim, bool) or lim < 1:
                raise PermissionErr(f"{src} [guard] max_overwrites must be a whole number of at least 1")
            pol.guard_limit = lim if mine or pol.guard_limit is None else min(pol.guard_limit, lim)
            if not mine:
                from .guard import BehaviourMonitor
                pol.guard_limit = min(pol.guard_limit, BehaviourMonitor().limit)
        if win is not None:
            if not isinstance(win, (int, float)) or isinstance(win, bool) or win <= 0:
                raise PermissionErr(f"{src} [guard] window must be a number of seconds above 0")
            pol.guard_window = float(win) if mine or pol.guard_window is None else max(pol.guard_window, float(win))
        bp = g.get("block_private_net")
        if bp is True or (bp is False and mine):
            pol.block_private = bp
    return pol


def policy_from_args(args, program_path=None):
    """Build the policy for a CLI run: profile (config or --profile) + explicit flags."""
    cfg = load_config()
    base = os.path.dirname(os.path.abspath(program_path)) if program_path else os.getcwd()
    name = getattr(args, "profile", None) or cfg.get("profile", "standard")
    if name not in PROFILES:
        name = "standard"
    if getattr(args, "sandbox", False):
        name = "sandbox"
    pol = Policy.profile(name, base)
    if getattr(args, "allow_all", False):
        return _announce(apply_unlocks(apply_policy_files(Policy.profile("developer"), program_path)))

    def apply(attr, value):
        if value is None:
            return
        if value == "*":
            setattr(pol, attr, ALL)
        else:
            cur = getattr(pol, attr)
            items = [os.path.realpath(os.path.join(base, x)) if attr in ("read", "write") else x
                     for x in _split(value)]
            setattr(pol, attr, items if cur is ALL or cur == [] else cur + items)
    apply("read", getattr(args, "allow_read", None))
    apply("write", getattr(args, "allow_write", None))
    apply("net", getattr(args, "allow_net", None))
    if getattr(args, "allow_net", None) is not None and name != "strict":
        pol.block_private = False                     # (--allow-net asked: the local network too, as before)
    apply("env", getattr(args, "allow_env", None))
    ap = getattr(args, "allow_python", None)
    if ap:
        pol.python = "all" if str(ap).lower() in ("all", "unsafe") else "safe"
    af = getattr(args, "allow_ffi", None)
    if af:
        pol.ffi = True
        if af not in (True, "*"):
            for item in _split(af):
                name, _, h = item.partition("@")
                if h:
                    pol.ffi_pins[name] = h.lower()
    return _announce(apply_unlocks(apply_policy_files(pol, program_path, sandboxed=name == "sandbox"),
                                   sandboxed=name == "sandbox"))


_ANNOUNCED = []


def _announce(pol):
    """one line on stderr when restrictions are lifted, so it is never a silent state"""
    if getattr(pol, "unlocked", None) and not _ANNOUNCED and not os.environ.get("APSI_QUIET_UNLOCK"):
        _ANNOUNCED.append(1)
        print(f"apsi: security restrictions lifted: {', '.join(pol.unlocked)} (apsi security lock all to restore)",
              file=sys.stderr)
        _record(None, "run-with-lifted", f"{' '.join(sys.argv[1:])[:300]} [lifted: {', '.join(pol.unlocked)}]")
    return pol


def policy_env(args, program_path):
    """The policy of this run for Apsi's own runtime (APSI_POLICY, read by apsi_rt.c at start): the same rules
    check_path / check_net / check_env apply on the Python host, one per line."""
    pol = policy_from_args(args, program_path)
    base = os.path.dirname(os.path.abspath(program_path))
    out = [f"base {base}"]
    for name in ("read", "write", "net", "env"):
        v = getattr(pol, name)
        if v is ALL:
            out.append(f"{name} *")
        elif not v:
            out.append(f"{name} -")
        else:
            out += [f"{name} {x}" for x in v]
    out += [f"protect {os.path.realpath(r)}" for r in protected_write_roots()]
    out += [f"secret {os.path.realpath(r)}" for r in secret_read_roots()]
    out += [f"nowrite {src}\t{r}" for r, src in pol.no_write]
    out += [f"noread {src}\t{r}" for r, src in pol.no_read]
    out += [f"netdeny {src}\t{h}" for h, src in pol.net_deny]
    own = [config_dir(), os.environ.get("APSI_HUB_CACHE"), os.environ.get("APSI_CACHE")]
    out += [f"own {os.path.realpath(r)}" for r in own if r]
    if not getattr(pol, "unguarded", False):
        from .guard import BehaviourMonitor
        m = BehaviourMonitor(pol.guard_limit, pol.guard_window)
        out.append(f"guard {m.limit} {m.window:g}")
    if getattr(pol, "block_private", False):
        out.append("private")
    if getattr(pol, "net_open", False):
        out.append("netopen")
    if pol.ffi:
        out.append("ffi")
    if pol.python:
        out.append(f"python {'all' if pol.python == 'all' else 'safe'}")
    if audit_on():
        out.append(f"audit {os.path.join(config_dir(), 'audit.log')}")
    return "\n".join(x for x in out if "\n" not in x)


# ------------------------------------------------------------------ resource limits
def parse_size(text):
    t = str(text).strip().upper().replace(" ", "")
    mult = 1
    for suf, m in (("TB", 1 << 40), ("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10), ("T", 1 << 40),
                   ("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10), ("B", 1)):
        if t.endswith(suf):
            mult, t = m, t[:-len(suf)]
            break
    return int(float(t) * mult)


def parse_seconds(text):
    t = str(text).strip().lower()
    for suf, m in (("ms", 0.001), ("s", 1), ("min", 60), ("m", 60), ("h", 3600)):
        if t.endswith(suf):
            return float(t[:-len(suf)]) * m
    return float(t)


def apply_limits(max_memory=None, timeout=None):
    """--max-memory caps the address space (Linux) / job memory (Windows); --timeout kills runaway programs."""
    notes = []
    if max_memory:
        limit = parse_size(max_memory)
        if sys.platform.startswith("linux") or sys.platform == "darwin":
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard if hard != resource.RLIM_INFINITY and hard < limit
                                                    else hard))
        elif sys.platform.startswith("win"):
            if not _windows_job_limit(limit):
                notes.append("could not apply --max-memory on this Windows system")
    if timeout:
        secs = parse_seconds(timeout)

        def kill():
            sys.stderr.write(f"\napsi: time limit of {secs:g} s exceeded — program stopped\n")
            sys.stderr.flush()
            os._exit(124)
        t = threading.Timer(secs, kill)
        t.daemon = True
        t.start()
    return notes


def _windows_job_limit(limit):
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        job = k32.CreateJobObjectW(None, None)
        info = EXT()
        info.Basic.LimitFlags = 0x100          # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = limit
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return False
        return bool(k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()))
    except Exception:
        return False


# ------------------------------------------------------------------ static capability audit
CAPABILITIES = {
    "pyimport": ("python", "imports Python modules"), "pymodule": ("python", "runs Python source kept in the program"), "to_torch": ("python", "uses PyTorch"),
    "from_torch": ("python", "uses PyTorch"), "onnx_model": ("python", "runs ONNX models"),
    "hf_pipeline": ("python", "runs Hugging Face models"), "torch_load": ("python", "loads PyTorch files"),
    "cload": ("ffi", "loads native libraries"),
    "http_get": ("net", "makes HTTP requests"), "http_post_json": ("net", "makes HTTP requests"),
    "run": ("net", "may start a network server (app.run)"),
    "getenv": ("env", "reads environment variables"),
    "write_text": ("write", "writes files"), "save_json": ("write", "writes files"),
    "save_csv": ("write", "writes files"), "save_tensor": ("write", "writes files"),
    "open_tensor": ("write", "creates memory-mapped files"), "save_safetensors": ("write", "writes model files"),
    "disk_cache": ("write", "writes a disk cache"), "cache": ("write", "may write a disk cache"),
    "save_params": ("write", "writes files"), "read_text": ("read", "reads files"),
    "write_bytes": ("write", "writes files"), "save_npy": ("write", "writes files"),
    "read_bytes": ("read", "reads files"), "load_npy": ("read", "reads files"),
    "load_json": ("read", "reads files"), "load_csv": ("read", "reads files"),
    "load_tensor": ("read", "reads files"), "from_csv": ("read", "reads files"),
    "from_npy": ("read", "reads files"), "from_files": ("read", "lists files"),
    "load_safetensors": ("read", "reads model files"),
    "save_model": ("write", "writes model files"), "save_checkpoint": ("write", "writes model files"),
    "load_checkpoint": ("read", "reads model files"), "save_gguf": ("write", "writes model files"),
    "load_model": ("read", "reads model files"), "load_gguf": ("read", "reads model files"),
    "model_info": ("read", "reads model files"), "gguf_info": ("read", "reads model files"),
    "read_dicom": ("read", "reads medical images"), "read_dicom_series": ("read", "reads medical images"),
    "load_runs": ("read", "reads experiment logs"), "experiment": ("write", "writes experiment logs"), "load_params": ("read", "reads files"),
    "static": ("read", "serves files (app.static)"), "exists": ("read", "checks for files"),
}


def audit(prog):
    """Return [(line, name, permission, description)] for every capability a program uses."""
    from . import ast as A
    found = []

    def walk(n):
        if isinstance(n, list):
            for x in n:
                walk(x)
            return
        if isinstance(n, tuple):
            for x in n:
                walk(x)
            return
        if not isinstance(n, A.AST):
            return
        if isinstance(n, A.Call):
            f = n.func
            name = f.id if isinstance(f, A.Name) else (f.name if isinstance(f, A.Attr) else None)
            if name in CAPABILITIES:
                perm, desc = CAPABILITIES[name]
                found.append((n.line, name, perm, desc))
        if isinstance(n, A.Use) and n.path in ("python", "ffi", "net"):
            found.append((n.line, f"use {n.path}", n.path, f"imports the {n.path} module"))
        for fld in n._fields:
            walk(getattr(n, fld))
    walk(prog.body)
    return found


# ------------------------------------------------------------------ the exact flags a program needs (apsi audit)
_NET_URL_FNS = {"http_get", "http_post_json", "websocket_connect", "fetch", "download"}
_DB_URL_FNS = {"postgres", "mysql", "mongo", "redis"}
_PY_MODULE_FNS = {"pyimport", "pyfrom", "import_", "get", "call"}


def _const_env(prog):
    """Top-level names bound once to a constant (let NAME = "text" / 8080 / "a" + "b")."""
    from . import ast as A
    env = {}
    for st in prog.body:
        if isinstance(st, A.Let) and len(st.targets) == 1 and isinstance(st.targets[0], str) and not st.mutable:
            v = _const(st.value, env)
            if v is not None:
                env[st.targets[0]] = v
    return env


def _const(e, env):
    """The value of a constant expression (a literal, a constant name, + of texts, an f-string of constants), or
    None when it is only known when the program runs."""
    from . import ast as A
    if isinstance(e, A.Str):
        return e.value
    if isinstance(e, A.Num) and e.unit is None:
        return e.value
    if isinstance(e, A.Name):
        return env.get(e.id)
    if isinstance(e, A.Binary) and e.op == "+":
        a, b = _const(e.left, env), _const(e.right, env)
        if isinstance(a, str) and isinstance(b, str):
            return a + b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            return a + b
        return None
    if isinstance(e, A.FStr):
        out = []
        for p in e.parts:
            if isinstance(p, str):
                out.append(p)
                continue
            if p[1] is not None or len(p) > 2:
                return None
            v = _const(p[0], env)
            if v is None:
                return None
            out.append(str(v))
        return "".join(out)
    return None


def python_need(module):
    """The permission a Python module needs: None (it only computes, or it is Apsi's own), "python" or "all"."""
    from .interop import PURE_MODULES
    from .guard import ESCAPE_MODULES, SAFE_SUBMODULES
    module = str(module)
    if module in PURE_MODULES or module == "asyncio":
        return None
    root = module.split(".")[0]
    if (root in ESCAPE_MODULES or root.startswith("_")) and module not in SAFE_SUBMODULES:
        return "all"
    return "python"


def audit_report(prog, apsi_modules=()):
    """What a program uses and the exact flags it needs beyond the standard profile (which already allows reading
    and writing files). Returns (uses, flags, unknown): uses [(line, what, need, description)], flags the command
    line options, unknown [(line, text)] for values known only when the program runs (with the flag that covers
    them, already included in flags)."""
    from . import ast as A
    from urllib.parse import urlparse
    env = _const_env(prog)
    uses, unknown, notes = [], [], []
    py = [None]                           # None, "python" or "all"
    net, envs, ffi = [], [], [False]
    py_alias, env_alias, loads_env = set(), set(), [False]

    def need_py(level):
        if level == "all" or (level == "python" and py[0] is None):
            py[0] = level

    def add_net(host, line, what):
        if host is None:
            unknown.append((line, f"{what}: the host is only known when the program runs; --allow-net covers it"))
            net.append("*")
        elif host not in net:
            net.append(host)

    def call_name(f):
        if isinstance(f, A.Name):
            return f.id, None
        if isinstance(f, A.Attr):
            return f.name, (f.obj.id if isinstance(f.obj, A.Name) else None)
        return None, None

    def walk(n):
        if isinstance(n, (list, tuple)):
            for x in n:
                walk(x)
            return
        if not isinstance(n, A.AST):
            return
        line = n.line
        if isinstance(n, A.Use):
            py_stmt = bool(getattr(n, "py", None))
            root = n.path.split(".")[0]
            if n.path == "python":
                py_alias.add(n.alias or "python")
            elif n.path == "env" and not py_stmt:
                env_alias.add(n.alias or "env")
            elif py_stmt or (n.names is not None and root not in apsi_modules):
                from .interpreter import _py_exists        # Python's import M: a Python module when there is one
                lvl = python_need(n.path) if (root not in apsi_modules or py_stmt) and _py_exists(root) else None
                if lvl:
                    need_py(lvl)
                    uses.append((line, f"import {n.path}", "python=all" if lvl == "all" else "python",
                                 "imports a Python module" + (" that reaches the computer" if lvl == "all" else "")))
        elif isinstance(n, A.Call):
            name, owner = call_name(n.func)
            args = n.args
            a0 = _const(args[0], env) if args else None
            kw = {k: v for k, v in n.kwargs if k}
            if name in ("pyimport", "pyfrom") and owner is None or (owner in py_alias and name in _PY_MODULE_FNS):
                if args and a0 is not None:
                    lvl = python_need(a0)
                    if lvl:
                        need_py(lvl)
                        uses.append((line, f'{name}("{a0}")', "python=all" if lvl == "all" else "python",
                                     "imports a Python module" + (" that reaches the computer" if lvl == "all" else "")))
                elif args:
                    need_py("all")
                    unknown.append((line, f"{name}(…): the module's name is only known when the program runs; "
                                          f"--allow-python=all covers it"))
            elif owner in py_alias and name == "eval":
                need_py("all")
                uses.append((line, "python.eval", "python=all", "runs Python code"))
            elif (name == "pymodule" and owner is None) or (owner in py_alias and name == "pymodule"):
                need_py("python")
                uses.append((line, "pymodule", "python", "runs Python source kept in the program"))
            elif name in ("to_torch", "from_torch", "onnx_model", "hf_pipeline", "torch_load"):
                need_py("python")
                uses.append((line, name, "python", CAPABILITIES[name][1] if name in CAPABILITIES else "uses Python"))
            elif name == "cload" and (owner is None or owner == "ffi"):
                ffi[0] = True
                uses.append((line, "cload", "ffi", "loads native code"))
            elif name in _NET_URL_FNS:
                url = a0 if args else _const(kw.get("url"), env) if "url" in kw else None
                host = urlparse(url).hostname if isinstance(url, str) else None
                add_net(host, line, f"line {line}: {name}(…)")
                uses.append((line, name, f"net={host or '?'}", "network access"))
            elif name in _DB_URL_FNS and owner is not None:
                url = a0 if args else (_const(kw["url"], env) if "url" in kw else None)
                host = urlparse(url).hostname if isinstance(url, str) else None
                add_net(host, line, f"line {line}: {owner}.{name}(…)")
                uses.append((line, f"{owner}.{name}", f"net={host or '?'}", "connects to a database"))
            elif name in ("run", "serve") and owner is not None:
                host = _const(kw["host"], env) if "host" in kw else (a0 if args and isinstance(a0, str) else "127.0.0.1")
                if host is None:
                    add_net(None, line, f"line {line}: {owner}.{name}(…)")
                else:
                    add_net(str(host), line, "")
                uses.append((line, f"{owner}.{name}", f"net={host or '?'}", "listens for connections"))
            elif name == "getenv" and owner is None:
                if a0 is not None:
                    if not str(a0).startswith("APSI_") and a0 not in envs:
                        envs.append(str(a0))
                    uses.append((line, f'getenv("{a0}")', f"env={a0}", "reads an environment variable"))
                else:
                    envs.append("*")
                    unknown.append((line, "getenv(…): the variable's name is only known when the program runs; "
                                          "--allow-env covers it"))
            elif owner in env_alias and name == "load":
                loads_env[0] = True
            elif owner in env_alias and name in ("get", "secret", "int", "float", "bool", "require"):
                if a0 is not None:
                    uses.append((line, f'{owner}.{name}("{a0}")', f"env={a0}", "reads a setting"))
                    notes.append((line, str(a0)))
            elif name in CAPABILITIES and CAPABILITIES[name][0] in ("read", "write"):
                uses.append((line, name, CAPABILITIES[name][0], CAPABILITIES[name][1] +
                             " (allowed by the standard profile)"))
        for fld in n._fields:
            walk(getattr(n, fld))

    walk(prog.body)
    for line, var in notes:                   # env.get: from the .env file when the program loads one
        if loads_env[0]:
            unknown.append((line, f"{var}: read from the .env file when it is there; if not, add "
                                  f"--allow-env={var}"))
        elif var not in envs:
            envs.append(var)
    flags = []
    if py[0]:
        flags.append("--allow-python=all" if py[0] == "all" else "--allow-python")
    if net:
        flags.append("--allow-net" if "*" in net else "--allow-net=" + ",".join(net))
    if envs:
        flags.append("--allow-env" if "*" in envs else "--allow-env=" + ",".join(envs))
    if ffi[0]:
        flags.append("--allow-ffi")
    return sorted(uses), flags, sorted(unknown)


# ------------------------------------------------------------------ installation integrity
def package_dir():
    return os.path.dirname(os.path.abspath(__file__))


def compute_manifest():
    """SHA-256 of every .py file of the runtime, subpackages included (key: path relative to the package)."""
    out = {}
    root = package_dir()
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        rel = os.path.relpath(base, root)
        for name in sorted(files):
            if name.endswith(".py"):
                key = name if rel == "." else rel.replace(os.sep, "/") + "/" + name
                with open(os.path.join(base, name), "rb") as fh:
                    out[key] = hashlib.sha256(fh.read()).hexdigest()
    return out


def write_manifest():
    from . import __version__
    path = os.path.join(package_dir(), "MANIFEST.json")
    data = {"version": __version__, "files": compute_manifest()}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    return path


def verify_installation():
    """Compare every source file of the installed runtime with the release manifest."""
    path = os.path.join(package_dir(), "MANIFEST.json")
    if not os.path.exists(path):
        return None, ["no MANIFEST.json (development checkout)"]
    with open(path, encoding="utf-8") as fh:
        expected = json.load(fh)["files"]
    actual = compute_manifest()
    problems = []
    for name, digest in expected.items():
        if name not in actual:
            problems.append(f"missing: {name}")
        elif actual[name] != digest:
            problems.append(f"modified: {name}")
    for name in actual:
        if name not in expected:
            problems.append(f"unexpected file: {name}")
    return not problems, problems
