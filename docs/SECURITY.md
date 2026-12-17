# Apsi Security Policy

Version 2.2 · 2 December 2026 · applies to Apsi 3.07.2 and later 3.x releases, and to 2.6.6

This file has two parts. **Part A** is the vulnerability-disclosure policy: what to report, how to report it, what
ATEC does with a report, and the rules for good-faith research. **Part B** is the security model: the protections
built into Apsi and what each one stops. The Apsi License 2.2 (`LICENSE`) governs use of the software; this policy
does not change it.

The policy follows ISO/IEC 29147:2018 (vulnerability disclosure) and ISO/IEC 30111:2019 (vulnerability handling),
the ENISA guidance on coordinated vulnerability disclosure, RFC 9116 (`security.txt`), and CVSS v4.0 for severity.

---

# Part A — Vulnerability disclosure policy

## A1. Supported versions

| Version | Security fixes |
|---|---|
| 3.07.2 and later 3.x | Yes. Fixes ship as the next 3.x release. |
| 2.6.6 and later 2.6.x | Yes. Fixes ship as the next 2.6.x patch release. |
| 2.6.0 – 2.6.5 | No. Update to the latest 2.6.x; the update keeps programs and settings. |
| 2.5.x and earlier | No. |

Only releases from the official sources (the repository at https://github.com/ATECTechnologies/apsi and
https://apsi.dev) are covered. A Modified Version (Apsi License, section 2) is the responsibility of whoever
distributes it; if the same flaw is in official Apsi, report it here too.

## A2. Scope

**In scope**

- the `apsi` interpreter, checker and command-line tools, including `apsi run`, `apsi build`, `apsi build --native`,
  `apsi serve`, `apsi scan`, `apsi pkg`, `apsi convert`, `apsi toolchain` and the installer;
- the native compiler and C runtime (`apsi/aot`), including the GPU backend;
- the standard library and the bundled libraries in `apsi/aot/lib`;
- the protections in Part B: permissions, guarded locations, network guard, Apsi Guard, behaviour monitor, Python and
  native-code control, resource limits, package and cache signatures, installer integrity;
- the editor extensions (`editors/`) and the playground (`playground/`).

Typical findings: sandbox or permission bypass; reading or writing outside granted paths; code execution from a
crafted `.apsi` file, package, model file, cache or project file; memory-safety bugs in the native runtime (buffer
overflow, use-after-free, GC corruption); signature or integrity bypass; SSRF or redirect bypass in the network
guard; detection bypass in Apsi Guard that defeats a protection Apsi claims to give; supply-chain weaknesses in how
Apsi downloads toolchains or packages.

**Out of scope** (report them as ordinary issues, or not at all)

- programs that do something harmful *after the user granted the permission they need* (for example a program run
  with `--allow-all`); permissions are the boundary, not a promise about granted code;
- denial of service that only needs a program You chose to run to use the CPU, memory or time You allowed it;
- findings in third-party software (C compilers, CUDA drivers, NumPy, Python, browsers) that do not depend on how
  Apsi uses it — report those to their maintainers (section A10);
- vulnerabilities in Modified Versions only;
- missing hardening with no demonstrated impact, scanner output without a proof of concept, social engineering of
  ATEC staff or users, and physical attacks;
- the hosting providers of the official website and repository (GitHub's own security programme covers GitHub).

## A3. How to report

Do **not** open a public issue, discussion or pull request for a vulnerability.

Use one of these private channels:

1. **GitHub private vulnerability reporting** — the "Report a vulnerability" button in the repository's Security tab,
   when it is enabled;
2. **the report form on https://apsi.dev**, category **Security vulnerability**;
3. **the contact listed in https://apsi.dev/.well-known/security.txt** (RFC 9116). That file also lists the current
   encryption key, if any, and the address of this policy.

Reports in English or Thai are welcome.

## A4. What to include

- the Apsi version (`apsi --version`), operating system, CPU/GPU, and how Apsi was installed;
- the affected component (Part B layer, command or file) and the type of flaw;
- step-by-step reproduction with a minimal proof of concept (an `.apsi` file, package or input file);
- the impact You observed: what an attacker gains, and which permissions or settings it needs;
- a CVSS v4.0 vector if You have one (optional — ATEC will score it anyway);
- whether the issue is already public or known to others, and any disclosure date You have in mind;
- how You want to be credited, or that You prefer to stay anonymous.

Keep proofs of concept harmless: show the impact (for example writing a marker file outside the sandbox) instead of
causing damage.

## A5. What happens after You report

| Step | Target time |
|---|---|
| Acknowledgement with a tracking ID | within 3 business days |
| Initial assessment (valid or not, severity, affected versions) | within 10 business days |
| Status updates | at least every 14 days until closed |
| Fix released — Critical (CVSS 9.0–10.0) | within 14 days of confirmation |
| Fix released — High (7.0–8.9) | within 30 days |
| Fix released — Medium (4.0–6.9) | within 60 days |
| Fix released — Low (0.1–3.9) | in the next planned release, at most 90 days |

Times are targets, not guarantees. If a fix needs longer, ATEC tells You why and proposes a new date. Business days
are Monday to Friday, excluding public holidays in Thailand.

If ATEC decides a report is not a vulnerability, or is out of scope, it explains why. You may disagree and send more
information; the report is reviewed again.

## A6. Coordinated disclosure

- The default embargo is **90 days** from the report, or until the fix is released, whichever is earlier.
- If the fix is released, ATEC publishes the advisory and You may publish Your own write-up after that.
- If the vulnerability is being **actively exploited**, or details are already public, ATEC may release a fix and
  advisory at once and will tell You beforehand when it can.
- If ATEC misses the 90 days without agreeing a new date with You, You may disclose after giving ATEC 7 days' notice.
- Please do not publish exploit code that works against unpatched users before the fix has been available for a
  reasonable time (normally 14 days).

## A7. Advisories and CVEs

Each confirmed vulnerability in a supported version gets a published security advisory in the repository's
Security tab and a line in `CHANGELOG.md`, with:

- the advisory ID and, where it qualifies, a CVE identifier (requested through GitHub as CVE Numbering Authority);
- a summary, the affected component and the CWE type;
- the CVSS v4.0 score and vector;
- affected versions and the fixed version;
- how to update, and any workaround for users who cannot update yet;
- the timeline (reported, confirmed, fixed, published);
- credit to the reporter, unless they asked to stay anonymous.

## A8. Rules for good-faith research (safe harbour)

ATEC will not take legal action against, or ask authorities to act against, research that follows these rules, and
considers such research authorised for the purpose of the Apsi License and ATEC's own systems:

1. test against **Your own installation and Your own copies** of Apsi. Do not test against systems, accounts or data
   that belong to other people;
2. for the official website or services, only test what is needed to show a flaw, stop as soon as You have shown
   it, and do not use automated scanning that could disrupt the service;
3. do not access, change, keep or share data that is not Yours. If You reach someone else's data by accident, stop,
   do not keep a copy, and tell ATEC in Your report;
4. no denial of service, spam, social engineering, physical attacks, or malware that spreads;
5. keep the details confidential until disclosure under section A6;
6. do not ask for payment as a condition of disclosing (ATEC has no paid bug bounty at present).

This safe harbour is ATEC's promise only. It cannot authorise access to systems owned by others, and it cannot
change the criminal law. In Thailand, access to a computer system without permission is an offence under the
Computer-Related Crime Act B.E. 2550 (as amended B.E. 2560), section 5, whatever the motive; other countries have
similar laws. If in doubt whether something is allowed, ask through a channel in section A3 first. If a third party
takes legal action against You for research that followed these rules, ATEC will, on request, state that the
research was authorised by this policy.

## A9. Your personal data

ATEC uses the name, contact details and report content You send only to handle the report, to stay in contact with
You, and to credit You if You ask. It keeps them for as long as the report is open and for up to 3 years after the
advisory is published, to handle follow-up reports, and then deletes them. ATEC shares them only with people who
need them to fix the issue, and with a third-party maintainer under section A10 only with Your consent. ATEC
protects them with appropriate security measures and, if they are involved in a personal-data breach, notifies as
the Personal Data Protection Act B.E. 2562 (section 37) requires. You may ask ATEC to access, correct or delete
them through the channels in section A3.

## A10. Issues in other people's software

If a report concerns a third-party component (for example a C compiler, the CUDA driver, Python or NumPy):

- if Apsi's use of it creates the vulnerability, it is in scope and handled here;
- otherwise ATEC will, with Your consent, forward it to the maintainer, or help You reach them, and coordinate any
  Apsi change (such as a version pin or a workaround) with their fix and their disclosure date.

## A11. Legal reporting duties

Where a law requires ATEC to notify an authority — for example the reporting of actively exploited vulnerabilities
and severe incidents under Article 14 of the EU Cyber Resilience Act (Regulation (EU) 2024/2847) from 11 September
2026, through the ENISA single reporting platform (early warning within 24 hours, notification within 72 hours, and
a final report after a fix is available), or a personal-data breach under the PDPA — ATEC will do so, and may share
the technical details of a report with that authority. ATEC tells the reporter when it does, unless the law forbids
it. Coordinated disclosure under section A6 continues alongside.

## A12. Recognition

Reporters of valid vulnerabilities are credited, by the name or handle they choose, in the advisory, in
`CHANGELOG.md`, and in a hall-of-thanks list on the official site, unless they prefer to stay anonymous.

## A13. Changes to this policy

ATEC may update this policy. The version and date at the top say which version applies; a report is handled under
the version in force when it was received, or a later version if that is better for the reporter. Earlier versions
remain in the repository history.

---

# Part B — Security model

Apsi assumes any program might be hostile, including one you downloaded, one an AI wrote,
or a dependency of either. The defences are layered. Each layer still holds if another one
is turned off.

| Layer | What it stops | Where |
|---|---|---|
| 1. Capability permissions | file, network, environment, Python and native-code access that was not granted | every built-in function |
| 2. Guarded locations | changes to Apsi's own settings, the runtime, system folders, shell start-up files; reads of credentials | `check_path` |
| 3. Network guard | SSRF to cloud metadata and link-local addresses, DNS tricks, redirect hops to non-allowed hosts, oversized responses | `http_get`, `http_post_json` |
| 4. Apsi Guard static scan | malware patterns, checked before `apsi run` / `apsi serve` and on demand with `apsi scan` | `apsi/guard.py` |
| 5. Behaviour monitor | ransomware and wipers: mass overwrite or delete of existing files, decoy files | runtime |
| 6. Python / native-code control | sandbox escape through `subprocess`, `os`, `ctypes`, ...; native libraries planted in temp or Downloads; library swapping | `pyimport`, `cload` |
| 7. Resource limits | memory exhaustion and runaway programs | `--max-memory`, `--timeout` |
| 8. Integrity | a modified runtime or installer | `apsi verify`, installer SHA-256 check |

## 0. Encrypting data: `crypto.encrypt` / `crypto.decrypt`

```apsi
use crypto
let key = crypto.new_key()                          # keep it secret (an environment variable, a vault)
let token = crypto.encrypt("card on file: 4111…", key, aad="user-42")
print(crypto.decrypt(token, key, aad="user-42"))    # the text again
```

- **Algorithm:** ChaCha20-Poly1305 (RFC 8439), the authenticated cipher of TLS 1.3 and WireGuard.
  - A token cannot be read without the key.
  - A changed token does not open.
  - A token opened with a different `aad` does not open either. `aad` binds the data to, for example, the user it
    belongs to, so a token copied to another user's row is refused.
- **Nonces:** every token has its own 12-byte random nonce, so encrypting the same text twice gives two different
  tokens.
- **Data types:** `encrypt` takes Str or bytes, and `decrypt` gives back the same kind.
- **Keys:**
  - `crypto.new_key()` makes a random 256-bit key.
  - `crypto.key_from_password(password, salt)` derives one with scrypt (memory-hard, n = 2^15). Keep a random salt
    (`crypto.random_token()`) next to the data.
- **Errors:** a wrong key, a changed token and a changed `aad` give one error that does not say which of the three
  it was.
- **Token format:** `apsi1.` followed by Base64url of nonce, ciphertext and 16-byte tag.
  - `apsi run --python` and the own runtime make and open the same tokens.
  - The Python code is checked against the RFC's test vector and the `cryptography` package.
  - The own runtime's C code is checked against the Python code: each opens the other's tokens
    (`tests/test_crypto_aead.py`).

## 0b. Post-quantum cryptography: `use pqc`

Keys that a quantum computer will not break, from the NIST standards, in Apsi's own C code (the same in compiled
programs and `apsi run --python`):

```
use pqc
let (public, secret) = pqc.keypair(3)                 # give `public` to senders, keep `secret`
let token = pqc.seal(public, "card 4111 ...", aad="user 7")
pqc.open(secret, token, aad="user 7")                 # "card 4111 ..."

let (pk, sk) = pqc.sign_keypair(3)
let sig = pqc.sign(sk, "pay 10 to bob", context="bank")
pqc.verify(pk, "pay 10 to bob", sig, context="bank")  # true

let (ek, dk) = pqc.kem_keypair(5)                     # ML-KEM alone
let (shared, ct) = pqc.encapsulate(ek)
pqc.decapsulate(dk, ct) == shared                     # true
```

**Levels.** 1, 3 or 5 (or 128, 192, 256 bits of security): ML-KEM-512 / 768 / 1024 and ML-DSA-44 / 65 / 87.
These are the standards' parameter sets; other sizes do not exist for these algorithms. Below 128 bits is
breakable and refused; above 256 bits there is no standardized parameter set, and Apsi refuses the request with a
message rather than inventing one.

**`seal` is layered.**
- The key exchange runs X25519 and ML-KEM together, and the message keys come from both. They stay secret while
  either one holds: X25519 against a quantum computer would fall, and ML-KEM against a future flaw.
- The data is encrypted with Ascon-AEAD128 (NIST SP 800-232, a permutation design) inside ChaCha20-Poly1305 (an ARX
  design). Opening needs both, and both are bound to the header and to `aad`.
- Every token has fresh keys. Any changed byte, a different key or a different `aad` is refused with one and the same
  message.

**Signatures** are hedged: fresh randomness each time, with the FIPS 204 fallback to deterministic signing.
`context` (up to 255 bytes) binds a signature to its use.

**What was checked.** Every function was tested against the standards' known-answer vectors, and the layered
format was tested for tampering (`tests/test_pqc.py`):

| Algorithm | Checked against | Result |
|---|---|---|
| ML-KEM | NIST ACVP: key generation, encapsulation, decapsulation, both key checks | 240 / 240 |
| ML-DSA | NIST ACVP: key generation 75, signing 270, verification 135 (pure, internal and external-mu interfaces) | 480 / 480 |
| X25519 | RFC 7748, and 200 random exchanges against `cryptography` | all |
| Ascon-AEAD128 | the Ascon team's KAT | 1089 / 1089 |
| ChaCha20-Poly1305 | `cryptography` | all |

Pre-hash ML-DSA (HashML-DSA) is not implemented.

**Design.**
- Secret-dependent work has no branches and no secret-indexed memory, and the implicit rejection is a masked copy.
  This is checked by reading the code; no timing analysis tool has been run.
- Keys, nonces and shared secrets are wiped after use.

Speed on this machine (2-core VM, one core, microseconds per operation, best of 3):

| Parameter set | key pair | encapsulate / sign | decapsulate / verify |
|---|---|---|---|
| ML-KEM-512 | 49.5 | 55.1 | 72.3 |
| ML-KEM-768 | 75.6 | 84.6 | 109.1 |
| ML-KEM-1024 | 113.8 | 123.7 | 150.6 |
| ML-DSA-44 | 129.4 | 484.8 | 140.6 |
| ML-DSA-65 | 241.0 | 914.3 | 229.8 |
| ML-DSA-87 | 369.5 | 1015.3 | 376.9 |

These are portable C. There is no AVX2 version yet, and the code has not been compared with other implementations
on this machine.

## 1. Permissions and profiles

```
apsi run app.apsi                              # profile from `apsi config` (default: standard)
apsi run app.apsi --sandbox                    # nothing allowed: pure computation
apsi run app.apsi --profile strict             # files only inside the program's folder
apsi run app.apsi --allow-read=data --allow-write=out
apsi run app.apsi --allow-net=api.example.com:443,*.example.org
apsi run app.apsi --allow-env=HOME,API_TOKEN
apsi run app.apsi --allow-python               # numpy/torch/... but NOT subprocess, os, ctypes, socket
apsi run app.apsi --allow-python=all           # every Python module (full access: trusted code only)
apsi run app.apsi --allow-ffi=vecmath.so@<sha256>   # native library pinned by hash
apsi config --profile strict                   # change the default for this computer
apsi audit app.apsi                            # which capabilities a program uses + the minimal flags
```

| Profile | read | write | net | env | python | ffi |
|---|---|---|---|---|---|---|
| sandbox | – | – | – | – | – | – |
| strict | program folder | program folder | – (private IPs blocked even with `--allow-net`) | – | – | – |
| standard | anywhere* | anywhere* | – | – | – | – |
| developer | anywhere* | anywhere* | any† | any | all | any |

\* Except the guarded locations below. † Cloud metadata and link-local addresses stay blocked.

### Your own rules: `~/.apsi/policy.toml`

`apsi policy init` writes a policy file to edit; `apsi policy show app.apsi` prints the rules a run of that program
gets. The rules are the same on Apsi's own runtime and on the Python host.

```toml
[grant]            # what every program may do without flags (not under --sandbox)
read = ["~/data"]
net = ["api.example.com"]
env = ["HOME"]

[protect]          # closed for good, whatever a flag or a profile grants
write = ["~/Documents", "~/Pictures"]
read = ["~/private"]
net = ["*.ads.example"]

[guard]
max_overwrites = 50
block_private_net = true
```

Relative paths are from your home folder. `APSI_POLICY_FILE` names another file. A project's `apsi.toml` may have a
`[policy]` table too, but it can only make a run stricter: its `[policy.protect]` entries are added (paths from the
project's folder), its `[policy.guard]` can only lower `max_overwrites` or turn `block_private_net` on, and a
`[policy.grant]` there is refused, so a downloaded project cannot give itself permissions.

A program can also give up what it no longer needs, for the rest of the run, on both engines:

```
let cfg = load_json("config.json")
drop_permissions("read", "env")       # "read", "write", "net", "env", "python", "ffi" or "all"
print(permissions())                  # what is left
```

### Lifting restrictions: `apsi security`

The owner of the computer can lift any of Apsi's restrictions for every run, one at a time, several, or all, for a
while or until they are locked again. Only this command does it: a program, a project's apsi.toml or an environment
variable cannot.

```
apsi security list                      # every restriction, whether it is lifted, and what lifting it risks
apsi security unlock secrets            # one (asks first; --yes for scripts)
apsi security unlock net env --for 2h   # several, for two hours
apsi security unlock all                # everything except the five below marked [--force]
apsi security unlock protected --force  # a [--force] one: only by name, with --force
apsi security status                    # what is lifted now, and for how long
apsi security lock net                  # put one back
apsi security lock all                  # back to normal
apsi security log                       # the last changes, and what ran while something was lifted
```

| name | what lifting it does |
|---|---|
| read, write, net, env | programs read / write files, reach hosts, read variables anywhere |
| python | programs import any Python module |
| ffi | native libraries load without a pinned hash |
| secrets | a blanket read grant also covers ~/.ssh, ~/.aws, browser profiles and other credentials |
| protected | system folders, shell start-up files and the runtime become writable |
| net-guard | cloud metadata and link-local addresses become reachable through a wildcard net grant |
| private-net | a wildcard net grant reaches private and loopback addresses, also under strict |
| overwrite-guard | the ransomware / wiper monitor no longer stops a program |
| scan | the threat scan before a run reports but no longer blocks |
| sandbox | what is lifted also reaches runs started with `--sandbox` |

`secrets`, `protected`, `net-guard`, `overwrite-guard` and `sandbox` are lifted only on direct request: named one by
one with `--force` (`apsi security unlock secrets --force`, or `unlock all --force` for every one). `unlock all`
without `--force` leaves them in place.

The default profile (`standard`) reads and writes files anywhere and reaches the internet; private, loopback and
link-local addresses are reached only when the host is named (`--allow-net=localhost:5432`) or `private-net` is
lifted. `strict` and `--sandbox` keep the network closed.

What stays the same whatever is lifted: `--sandbox` runs stay sandboxed (unless `sandbox` is lifted with `--force`); `~/.apsi` (Apsi's settings, this state
and its log) stays closed to programs, so a program cannot unlock itself; every run that has something lifted says so
in one line on stderr; every change is appended to `~/.apsi/security.log` with the time, user and process. The state
is kept in `~/.apsi/unlock.json`; lifts with `--for` end by themselves. Both engines (the interpreter and compiled
programs) follow it. Every refusal names the `apsi security unlock` name that would lift it. While anything is lifted, refusals and
every run are recorded in `~/.apsi/audit.log` (otherwise only when `APSI_AUDIT_LOG` or `audit_log` asks for it).

Uncaught errors of the common kinds (missing file, refused connection, division by zero, endless recursion, full
disk, too many open files ...) end with a `hint:` line saying what usually causes them; both engines print the
same words.

## 2. Guarded locations

- **Never writable, under any profile:** `~/.apsi` (so a program cannot raise its own
  permissions), the Apsi runtime and Python installation, system folders (`/etc`, `/usr`,
  `C:\Windows`, `Program Files`), shell start-up files (`.bashrc`, `.profile`, `.zshrc`),
  `~/.local/bin`, the Windows Startup folder and XDG autostart. You can add more folders
  with `APSI_PROTECT=dir1;dir2`.
- **Credentials need an explicit grant:** a blanket `--allow-read` does not cover `~/.ssh`,
  `~/.aws`, `~/.azure`, `~/.kube`, `~/.docker`, `~/.gnupg`, `.netrc`, `.git-credentials`,
  browser profiles (Chrome, Edge, Firefox), Windows Credential Manager folders or
  `/etc/shadow`. Grant one with `--allow-read=~/.ssh`.
- Paths are resolved with `realpath` before every check, so a symlink inside an allowed
  folder cannot point outside it. NUL bytes, `\\?\` device paths, reserved names
  (`CON`, `NUL`, `COM1`, ...) and NTFS alternate data streams (`file.txt:hidden`) are refused.

## 3. Network guard

- Only `http://` and `https://`, and no credentials inside URLs.
- The host is resolved, and every address is checked. Cloud metadata (`169.254.169.254`),
  link-local, multicast and reserved addresses are blocked unless the host is listed exactly
  in `--allow-net`. The strict profile also blocks private and loopback addresses for
  wildcard grants.
- Every redirect hop is checked against the same policy, with at most 5 redirects.
- Responses are capped at 64 MB (`APSI_HTTP_MAX_BYTES`).

## 4. Apsi Guard: static threat scan

`apsi run` and `apsi serve` scan a program before running it:

- **critical** findings always block the run.
- **high** findings block under the sandbox and strict profiles and print a warning
  otherwise.
- `--trust` skips the scan for one run. `APSI_SCAN=off`, or `scan_on_run: "off"` in
  `~/.apsi/config.json`, turns it off.

```
apsi scan downloads/project            # .apsi, .py, .dll/.so/.exe, scripts; exit 1 at "high" or worse
apsi scan . --fail-on critical         # use in CI
apsi scan . --av                       # also Microsoft Defender (MpCmdRun) or ClamAV
apsi scan . --json                     # machine-readable report
```

| Rule | Severity | Detects |
|---|---|---|
| trojan-source | critical | bidirectional override characters (CVE-2021-42574) |
| invisible-char / homoglyph | high | zero-width characters; identifiers using look-alike Cyrillic, Greek or Armenian letters (normal Greek physics names such as `ω`, `π`, `θ` are fine) |
| exfiltration | critical | credential locations read in a program that also uses the network |
| credential-access | high | SSH keys, cloud credentials, browser `Login Data`/`Cookies`, wallets, Telegram/Discord tokens |
| persistence | high | Startup folder, `CurrentVersion\Run`, crontab, systemd, LaunchAgents, `.bashrc`, `LD_PRELOAD` |
| sandbox-escape / dynamic-import | high | `pyimport("subprocess")` and other system modules; computed module names |
| system-library | high | `cload("kernel32")`, `ntdll`, `advapi32`, `libc`, ... |
| download-execute | high | download + write + native or Python execution |
| ransomware-pattern | critical | a loop that walks files, reads them, encrypts them and writes them back |
| suspicious-endpoint | critical–low | mining pools (`stratum+tcp`), xmrig, Discord/Telegram webhooks, paste sites, `.onion`, metadata endpoints, raw IP addresses |
| shell-command | high | `powershell -enc`, `curl … \| sh`, `certutil -urlcache`, `vssadmin delete shadows`, ... |
| obfuscation | medium | long base64/hex blobs, high-entropy strings |
| python-* | critical–medium | in `.py` companions: `exec(base64…)`, injection APIs, `shell=True`, `pickle.loads` |
| disguised-binary, injection-imports | critical / high | executables renamed to documents; PE files importing `WriteProcessMemory` + `CreateRemoteThread` |
| blocklisted | critical | SHA-256 listed in `~/.apsi/blocklist.txt` (one hash per line) |
| yara:* | high | your YARA rules in `~/.apsi/rules/*.yar` (needs `apsi pkg install yara-python`) |
| eicar | critical | the standard antivirus test file, used to check the scanner works |

## 5. Behaviour monitor: ransomware shield

The monitor counts writes that modify existing files. If a program changes more than
**150** (`guard_max_overwrites`, `APSI_GUARD_MAX_OVERWRITES`) within **20 s** (`guard_window_s`),
Apsi stops it. Touching any file whose name starts with `.apsi-decoy` stops a program
immediately: put decoy files in folders you care about. Files a program creates itself do
not count.

## 6. Python and native code

- `--allow-python` allows ordinary libraries. Modules that reach the operating system
  directly (`subprocess`, `os`, `sys`, `ctypes`, `socket`, `shutil`, `importlib`, `pickle`,
  `multiprocessing`, `winreg`, ...) need `--allow-python=all`. Harmless helpers
  (`importlib.util`, `ctypes.util`, `os.path`) are allowed.
- Installed Apsi runs Python isolated (`-I`), so a stray `json.py` in your project folder
  cannot hijack the runtime.
- `cload` refuses libraries in world-writable folders, in the temporary folder, and (unless
  pinned) in Downloads. Pins come from `--allow-ffi=name@sha256` or from `ffi_pins` in the
  config. A pinned library with a different hash is refused.
- **`@native` and `@gpu` code needs no permission and gains none.** The native compiler only accepts computation:
  numbers, tensors passed in, other Apsi functions and `print`. It cannot open files, use the network, run
  programs or call Python or C libraries, so machine code produced from a program can do nothing the program could
  not already do. Index, overflow and division checks are on by default (`@native("fast")` removes them for code
  you trust; out-of-range accesses are then undefined, as in C).

## 7. Packages

`apsi pkg install` installs **binary wheels only** by default, so no package build scripts
run on your machine. Use `--allow-source` to change that. Package indexes must use HTTPS,
and package names containing shell metacharacters are refused. `apsi pkg lock` writes exact
versions with SHA-256 hashes, and `apsi pkg install -r apsi.lock` then requires them.
`apsi pkg audit` runs `pip check` and `pip-audit`.

## 8. Integrity and the installer

- `apsi verify` compares every runtime file with `MANIFEST.json`.
- The setup wizard re-hashes **every payload file** against `payload-files.json`, whose own
  hash is pinned in `payload.json`, before it copies anything. Extra files, such as a
  planted DLL, are refused as well.
- The wizard runs Electron with context isolation, a sandboxed renderer and no Node.js in
  the UI. It uses a strict CSP, denies all browser permissions and blocks every non-local
  request. Each IPC call is checked against its sender, and installer options are rebuilt
  from a whitelist. The uninstall target comes from the detected installation, never from
  the UI.
- The packaged binary has its Electron fuses flipped: no `ELECTRON_RUN_AS_NODE`, no
  `NODE_OPTIONS`, no `--inspect`, and app code loads only from the integrity-checked asar.
- The install folder is validated: system folders, drive roots, symlinks and non-empty
  non-Apsi folders are refused. Synced folders such as OneDrive get a warning.
- `~/.apsi/config.json` is written with mode 600, and blocked actions are logged to
  `~/.apsi/audit.log` (rotated at 5 MB).
- Code signing: set `CSC_LINK` and `CSC_KEY_PASSWORD` before `npm run dist:win`, and
  electron-builder signs with SHA-256 and an RFC 3161 timestamp.

## 9. Executables and caches

- **`apsi build`** fixes a program's permissions when it is built (`apsi build app.apsi --allow-read`); the
  executable runs with exactly those (`apsi build` lists them), and an `apsi.toml` next to where it runs cannot
  add any. A program with check errors is never built. Apsi Guard scans the program every time it starts, as
  with `apsi run`.
- An executable unpacks its program files only below `~/.apsi/apps/NAME-ID`; archive entries that would land
  outside that folder are ignored.
- **The compile cache** (`~/.apsi/cache/compiled`) holds parsed programs as pickles. Every entry is signed with the
  per-user key `~/.apsi/cache.key` (HMAC-SHA256) and verified before it is read; an entry that was modified or copied
  from another computer is deleted without being unpickled. `APSI_NO_CACHE=1` turns the cache off,
  `apsi compile --clear` empties it.
- **The machine-code cache** (`~/.apsi/cache/native`) holds object code produced by the native compiler. Every entry is
  signed with the same per-user key and verified before it is loaded; a modified or foreign entry is deleted and the
  code is compiled again. The key includes the IR, the CPU model and features, and the LLVM and Apsi versions.
  `APSI_NO_CACHE=1` turns it off; `apsi native clear-cache` empties it.
- **The PyTorch backend** (`fit(…, backend="torch")`, `torch_module`, `check_torch`) runs PyTorch, which is Python
  code outside Apsi's sandbox, so it needs the `python` permission like `pyimport`; `backend="auto"` stays on NumPy
  without it.

To report a weakness in any of these layers, follow Part A.
