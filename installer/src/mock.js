// Fake system API so the UI can be previewed in a browser without Electron.
export function mockSetup() {
  const sys = {
    platform: "win32", arch: "x64", version: "3.12.2",
    payload: { version: "3.12.2", components: { runtime: 97e6, examples: 120e3, docs: 160e3, editors: 520e3 } },
    osName: "Windows 11 (build 22631)", osOk: true, cpu: "Intel(R) Core(TM) i7-12700H", cpuOk: true, cpuWhy: "Intel Core i7",
    threads: 20, ramGB: 32, gpus: [{ name: "NVIDIA GeForce RTX 3060 Laptop GPU", compute_capability: 8.6, meets_target: true, why: "NVIDIA, compute capability 7.5 or newer" }],
    gpuOk: true, admin: false, editors: [{ id: "vscode", name: "Visual Studio Code", kind: "extension", found: true }, { id: "cursor", name: "Cursor", kind: "extension", found: true }, { id: "sublime", name: "Sublime Text", kind: "package", found: false }],
    existing: null, installed: { root: null, versions: [] }, defaultDir: "C:\\Users\\you\\AppData\\Local\\Programs\\Apsi", diskFree: 412e9, requiredBytes: 98e6,
    doctor: { simd: ["AVX2", "FMA3", "AVX512F"] },
  };
  let progress = () => {};
  let logger = () => {};
  return {
    detect: async () => { await new Promise((r) => setTimeout(r, 600)); return sys; },
    defaults: async (s) => ({
      mode: "install", dir: s.defaultDir, allUsers: false,
      components: { runtime: true, examples: true, docs: true, editors: true, addToPath: true, fileAssociation: true, startMenu: true, desktopShortcut: false, gpuPower: true },
      packages: { gpu: false, onnx: false, torch: false, transformers: false },
      security: { profile: "standard", verify: true, scanOnRun: true, auditLog: true, guardLimit: 150 },
    }),
    startMode: async () => "normal",
    platform: async () => "win32",
    pickDir: async (d) => d,
    validateDir: async (d) => {
      const problems = [];
      const warnings = [];
      if (!d.trim()) problems.push("Choose a folder.");
      if (/^[A-Za-z]:\\?$/.test(d)) problems.push("Do not install into the root of a drive.");
      if (/\\Windows(\\|$)/i.test(d)) problems.push("System folders such as C:\\Windows cannot be used.");
      if (/Program Files/i.test(d)) warnings.push("Program Files needs administrator rights; the per-user default is recommended.");
      if (/onedrive/i.test(d)) warnings.push("Synced folders (OneDrive, Dropbox) slow Apsi down and may lock files.");
      return { ok: !problems.length, problems, warnings, dir: d };
    },
    install: async () => {
      const steps = [["integrity", "Verifying installer integrity"], ["prepare", "Preparing"], ["runtime", "Copying the Apsi runtime"],
        ["content", "Copying examples and documentation"], ["launchers", "Creating the apsi command"], ["path", "Adding Apsi to PATH"],
        ["assoc", "Registering .apsi files"], ["gpu", "Setting up the GPU helper (approve the administrator prompt if Windows shows one)"],
        ["shortcuts", "Creating shortcuts"], ["editors", "Adding Apsi to your code editors"], ["packages", "Installing optional packages"],
        ["security", "Applying security settings"], ["uninstaller", "Registering the uninstaller"], ["verify", "Verifying the installation"]];
      const stopAt = Number(new URLSearchParams(location.search).get("stop") || 101);
      for (let i = 0; i <= 100; i += 2) {
        await new Promise((r) => setTimeout(r, 60));
        const [step, label] = steps[Math.min(steps.length - 1, Math.floor(i / (101 / steps.length)))];
        progress({ step: i === 100 ? "done" : step, percent: i, label });
        if (i % 10 === 0) logger(`${label} …`);
        if (i >= stopAt) await new Promise(() => {});
      }
      return { ok: true, dir: sys.defaultDir, log: [] };
    },
    uninstall: async () => ({ ok: true }),
    open: async () => true,
    link: async () => true,
    onProgress: (cb) => { progress = cb; return () => {}; },
    onLog: (cb) => { logger = cb; return () => {}; },
    minimize: () => {},
    close: () => {},
  };
}
