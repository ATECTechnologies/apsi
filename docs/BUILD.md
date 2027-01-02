# Building Apsi 3.12.2 from source

## Requirements

| | Windows 11 or later | Linux |
|---|---|---|
| Python 3.11+ | `winget install Python.Python.3.12` | `sudo apt install python3 python3-venv` |
| Node.js 20+ (installer only) | `winget install OpenJS.NodeJS.LTS` | `sudo apt install nodejs npm` (or nodejs.org) |
| NSIS + zip (classic .exe/.deb/zip only) | – | `sudo apt install nsis zip` |

## One command

```powershell
# Windows (PowerShell, in the source folder)
powershell -ExecutionPolicy Bypass -File setup.ps1                  # .venv + Apsi + tests + malware scan of examples
powershell -ExecutionPolicy Bypass -File setup.ps1 -Installer       # + installer\release\ApsiSetup-3.12.2-x64.exe
powershell -ExecutionPolicy Bypass -File setup.ps1 -Libs ai,gpu     # + libraries
```

```bash
# Linux
./setup.sh                    # .venv + Apsi + tests + malware scan of examples
./setup.sh --installer        # + installer/release/*.AppImage
./setup.sh --release          # + dist/: wheel, .deb, Windows zip, NSIS exe, SHA256SUMS
./setup.sh --libs ai,gpu      # + libraries
```

Linux release files that need **no internet and no Node.js** (any Linux, also WSL):

```bash
python3 packaging/make_linux_installer.py dist/linux   # dist/linux/ApsiSetup-3.12.2-linux.sh (self-extracting installer)
python3 packaging/make_wheel.py dist/linux              # dist/linux/apsi-3.12.2-py3-none-any.whl (standard library only)
SKIP_WINDOWS=1 SKIP_ELECTRON=1 sh packaging/build_all.sh   # dist/apsi_3.12.2_all.deb + wheel
```

The AppImage wizard and the portable `tar.gz` with its own Python download Electron and Python, so they need
internet: `bash packaging/build_linux_release.sh` builds all Linux files into `dist/linux/`.

### One click on Windows

`packaging\windows\BUILD_APSI_WINDOWS_RELEASE.bat` (copy it anywhere, for example to Downloads, and double-click it)
downloads the newest source of the release branch, installs Node.js with winget when it is missing, runs
`setup.ps1 -Installer`, and then checks what it built: `apsi version`, `apsi run` and a native program built with
the bundled C toolchain must print the same, and `tools/check_release.py` must pass. The installer, the VS Code
extension and `SHA256SUMS.txt` end up in `apsi-3.12.2-release\` next to the batch file; `BUILD_LOG.txt` there has
every step.

### What every release file must contain

`python tools/check_release.py FILES…` is run on every release file and payload. It fails when a file has GPU kernels
of another source, another version, something that must never ship (`.env`), or when any file native programs need
is missing: the C runtime (`apsi/aot/rt`), the prelude and the standard library written in Apsi (`apsi/aot/lib`).

## Libraries (`apsi pkg`)

| Bundle | Installs |
|---|---|
| `gpu` | cupy-cuda12x (NVIDIA, compute 7.5+: GTX 1660 and newer) |
| `onnx` / `onnx-gpu` | onnxruntime / onnxruntime-gpu |
| `torch-auto` | PyTorch, the build that fits the machine (by NVIDIA driver version; ROCm on AMD/Linux; else CPU) |
| `torch` | PyTorch, CPU build |
| `torch-cuda` · `torch-cu128` · `torch-cu124` · `torch-cu118` | PyTorch with CUDA 12.6 (default) · 12.8 (RTX 50) · 12.4 · 11.8 — one build at a time; an installed build is kept, another one is replaced |
| `transformers` | transformers, tokenizers, safetensors, huggingface_hub |
| `sci` · `data` · `plot` · `crypto` | scipy · pandas + pyarrow · matplotlib · cryptography |
| `audit` | pip-audit |
| groups | `ai` = onnx torch-auto transformers · `ai-gpu` = gpu onnx-gpu torch-cuda transformers · `science` = sci data plot · `all` |

```
apsi pkg list                       # what is available and installed
apsi pkg install ai                 # binary wheels only, over HTTPS
apsi pkg install some-package       # any PyPI package
apsi pkg lock                       # apsi.lock with exact versions + sha256
apsi pkg install -r apsi.lock       # reproducible install, hashes enforced
apsi pkg audit                      # conflicts + known vulnerabilities
apsi pkg remove torch
```

## Step by step (what the scripts do)

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e .
python -c "from apsi.security import write_manifest; write_manifest()"
apsi test tests/apsi examples --allow-all && python -m unittest discover -s tests

cd installer
python ../packaging/build_payload.py --platform windows --out payload   # or --platform linux
npm ci && npm test && npm run build:ui
npx electron-builder --win portable --x64       # Windows → release/ApsiSetup-3.12.2-x64.exe
npx electron-builder --linux AppImage           # Linux   → release/*.AppImage
npm run dev                                     # UI preview in a browser (mock system)
```

The payload contains a relocatable CPython 3.12 (python-build-standalone), numpy, Apsi, the
examples, the docs, the VS Code extension and the brand icons. The build downloads the
runtime once into `packaging/.cache/`.

## Signing (recommended for public releases)

```powershell
$env:CSC_LINK = "C:\keys\apsi-codesign.pfx"; $env:CSC_KEY_PASSWORD = "…"
npm run dist:win
```

## Unattended install (IT deployment)

```
ApsiSetup-3.12.2-x64.exe --silent [--dir PATH] [--profile sandbox|strict|standard|developer]
                         [--no-examples] [--no-docs] [--no-editors] [--no-path] [--no-fileAssociation]
                         [--no-startMenu] [--desktop-shortcut] [--with-gpu] [--with-onnx] [--with-torch]
                         [--with-transformers]
ApsiSetup-3.12.2-x64.exe --silent --uninstall
```

## Installers for your own programs: `apsi bundle`

```
apsi bundle app.apsi --format deb --version 1.2.0 --add assets    # dist/app_1.2.0_amd64.deb (dpkg -i / apt install ./...)
apsi bundle app.apsi --format tar                                 # dist/app-1.0.0-linux-x86_64.tar.gz
apsi bundle app.apsi --format zip --target x86_64-pc-windows-gnu  # dist/app-1.0.0-windows-x86_64.zip with app.exe
apsi bundle app.apsi --format app --target x86_64-apple-darwin    # dist/app-1.0.0-macos.zip with App.app
apsi bundle app.apsi --format sh                                  # dist/app-1.0.0.sh: one script carrying the program
```

`apsi_native bundle --format setup` makes an installer program: `NAME-VERSION-setup.exe` for a Windows program
(`setup.exe [--dir PATH] [--silent]` puts the files in `%LOCALAPPDATA%\Programs\NAME` with `uninstall.bat`;
checked under Wine), or `NAME-VERSION-setup` for Linux (`~/.local/opt/NAME`, `uninstall.sh`). It is an Apsi
program built for that system with the files in a zip after it. `--format dmg` puts `Name.app` in a read-only disc
image of the kind hdiutil calls UDTO (ISO 9660 with Joliet names, as a `.cdr`), which macOS opens as a disk image;
it was checked here by reading it back, not yet on a Mac. MSI, signed DMG, APK and iOS packages are not made.

`apsi_native bundle` and `apsi_native iso` make the same files with no Python (apsi/selfhost/pack.apsi): the
.tar.gz, .zip and .deb hold the same entries and bytes once unpacked as the Python tool's (the deflate streams
differ: Apsi's own compressor), and the ISO image is byte-identical. `apsi_native bundle --format app` needs a
macOS program passed with `--exe` (apsi_native builds Linux and Windows programs). A `.sh` package runs with
`sh app-1.0.0.sh ARGS` (unpacked once into `~/.cache/apsi-sh/`), or `sh app-1.0.0.sh --install DIR`; it needs
sh, tail, tar and gzip on the machine.

The program is built with `apsi build --native` (one file, no Python inside) and packed by Apsi itself: no
dpkg, WiX or Xcode needed. A hello-world package is 1.4 MB here (the program 5.2 MB unpacked). A .deb installs the
program in /usr/lib/NAME with a `NAME` command in /usr/bin. MSI, DMG, signed macOS apps, APK and iOS packages need
each platform's own tools and signing keys and are not made by this command.

## Disc images: `apsi iso`

```
apsi iso build/ -o myos.iso --boot boot/boot.img --label MYOS    # bootable (El Torito, no emulation)
apsi iso build/ -o data.iso                                      # a data disc
apsi iso --list myos.iso                                          # what is on it
```

An ISO 9660 image with Joliet names (long and mixed-case) and an optional El Torito boot entry, written by Apsi
itself. Checked here by reading both name trees back and with `file` ("ISO 9660 CD-ROM filesystem data, bootable");
not yet booted in a virtual machine here (no QEMU on this VM). Writing the image to a USB stick is the system's
step (Rufus or balenaEtcher, or `dd` on Linux and macOS): it needs the administrator and the right device, so Apsi
prints the command and never chooses a disk. An emulator inside Apsi is not made yet.

