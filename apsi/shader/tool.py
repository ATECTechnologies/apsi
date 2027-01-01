"""`apsi shader FILE`: a program's GPU functions (@kernel, @vertex, @fragment) as each platform's shader language,
checked and measured without a GPU.

  apsi shader scene.apsi                     # every stage: its kind, resources and instruction counts
  apsi shader scene.apsi --lang hlsl         # the text for Direct3D (also glsl, msl, wgsl, spirv-asm)
  apsi shader scene.apsi --check             # SPIR-V through spirv-val, GLSL through glslangValidator when installed
  apsi shader scene.apsi --stage shade --json

The instruction counts are a static profile of the SPIR-V (the same for every GPU): arithmetic, transcendental
(sin, exp, pow ... run on the slow units), texture samples, memory loads and stores, branches. They show what a
change costs before it runs; the time on a given card is the card's."""
import json
import os
import shutil
import struct
import subprocess
import tempfile

ARITH = {"OpFAdd", "OpFSub", "OpFMul", "OpFDiv", "OpFMod", "OpFRem", "OpFNegate", "OpIAdd", "OpISub", "OpIMul",
         "OpSDiv", "OpUDiv", "OpSMod", "OpUMod", "OpSRem", "OpSNegate", "OpDot", "OpVectorTimesScalar",
         "OpMatrixTimesVector", "OpMatrixTimesMatrix", "OpVectorTimesMatrix", "OpMatrixTimesScalar",
         "OpFOrdLessThan", "OpFOrdGreaterThan", "OpFOrdLessThanEqual", "OpFOrdGreaterThanEqual", "OpFOrdEqual",
         "OpFOrdNotEqual", "OpSLessThan", "OpSGreaterThan", "OpSLessThanEqual", "OpSGreaterThanEqual", "OpIEqual",
         "OpINotEqual", "OpSelect", "OpBitwiseAnd", "OpBitwiseOr", "OpBitwiseXor", "OpShiftLeftLogical",
         "OpShiftRightLogical", "OpShiftRightArithmetic", "OpConvertFToS", "OpConvertSToF", "OpConvertFToU",
         "OpConvertUToF", "OpLogicalAnd", "OpLogicalOr", "OpLogicalNot"}
TEXTURE = {"OpImageSampleImplicitLod", "OpImageSampleExplicitLod", "OpImageSampleDrefImplicitLod",
           "OpImageSampleDrefExplicitLod", "OpImageFetch", "OpImageRead", "OpImageWrite", "OpImageGather"}
MEMORY = {"OpLoad", "OpStore", "OpAccessChain", "OpInBoundsAccessChain", "OpCopyMemory"}
BRANCH = {"OpBranch", "OpBranchConditional", "OpSwitch", "OpLoopMerge", "OpSelectionMerge", "OpKill",
          "OpReturn", "OpReturnValue"}
# GLSL.std.450 extended instructions that run on the transcendental units (the rest: arithmetic)
SLOW_EXT = {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}   # sin ... sqrt, pow ...

_OPS = None


def _opnames():
    """SPIR-V opcode -> name (the core grammar's numbers, the ones the writer uses)"""
    global _OPS
    if _OPS is None:
        from .spirv import OP
        _OPS = {v: "Op" + k for k, v in OP.items()}
    return _OPS


def profile(words):
    names = _opnames()
    counts = {"arithmetic": 0, "transcendental": 0, "texture": 0, "memory": 0, "branch": 0, "total": 0}
    i = 5
    while i < len(words):
        w = words[i]
        n, op = w >> 16, w & 0xFFFF
        if n == 0:
            break
        name = names.get(op, "")
        if name == "OpExtInst" and i + 4 < len(words):
            counts["transcendental" if words[i + 4] in SLOW_EXT else "arithmetic"] += 1
            counts["total"] += 1
        elif name in ARITH:
            counts["arithmetic"] += 1
            counts["total"] += 1
        elif name in TEXTURE:
            counts["texture"] += 1
            counts["total"] += 1
        elif name in MEMORY:
            counts["memory"] += 1
            counts["total"] += 1
        elif name in BRANCH:
            counts["branch"] += 1
            counts["total"] += 1
        i += n
    counts["bytes"] = len(words) * 4
    return counts


def stages_of(src):
    from .. import ast as A
    from .lang import parse_program
    out = []
    for s in parse_program(src).body:
        if isinstance(s, A.FnDef):
            for d in s.decorators or []:
                dn = d.func.id if isinstance(d, A.Call) and isinstance(d.func, A.Name) else \
                    d.id if isinstance(d, A.Name) else None
                if dn in ("kernel", "vertex", "fragment", "gpu"):
                    out.append(s.name)
                    break
    return out


def _check_spirv(blob):
    tool = shutil.which("spirv-val")
    if not tool:
        return "spirv-val is not installed"
    with tempfile.NamedTemporaryFile(suffix=".spv", delete=False) as fh:
        fh.write(blob)
    try:
        r = subprocess.run([tool, "--target-env", "vulkan1.1", fh.name], capture_output=True, text=True)
        return "ok" if r.returncode == 0 else (r.stderr or r.stdout).strip()[:2000]
    finally:
        os.remove(fh.name)


def _check_glsl(text, kind):
    tool = shutil.which("glslangValidator")
    if not tool:
        return "glslangValidator is not installed"
    ext = {"kernel": ".comp", "vertex": ".vert", "fragment": ".frag"}[kind]
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False, mode="w") as fh:
        fh.write(text)
    try:
        r = subprocess.run([tool, "-V", fh.name, "-o", os.devnull], capture_output=True, text=True)
        return "ok" if r.returncode == 0 else (r.stdout + r.stderr).strip()[:2000]
    finally:
        os.remove(fh.name)


def inspect(path, stage=None, lang=None, check=False):
    from . import compile_spirv, compile_glsl, compile_text
    src = open(path, encoding="utf-8-sig").read()
    names = [stage] if stage else stages_of(src)
    out = []
    for name in names:
        blob, st = compile_spirv(src, name)
        words = list(struct.unpack(f"<{len(blob) // 4}I", blob))
        rec = {"stage": name, "kind": st.kind, "profile": profile(words)}
        res = []
        for r in getattr(st, "resources", None) or []:
            res.append(str(r))
        if res:
            rec["resources"] = res
        if check:
            rec["spirv"] = _check_spirv(blob)
            rec["glsl"] = _check_glsl(compile_glsl(src, name)[0], st.kind)
        if lang:
            if lang == "glsl":
                rec["text"] = compile_glsl(src, name)[0]
            elif lang == "spirv-asm":
                dis = shutil.which("spirv-dis")
                if dis:
                    with tempfile.NamedTemporaryFile(suffix=".spv", delete=False) as fh:
                        fh.write(blob)
                    rec["text"] = subprocess.run([dis, fh.name], capture_output=True, text=True).stdout
                    os.remove(fh.name)
                else:
                    rec["text"] = "(spirv-dis is not installed)"
            else:
                rec["text"] = compile_text(src, name, lang)[0]
        out.append(rec)
    return out


def cmd_shader(args):
    recs = inspect(args.file, args.stage, args.lang, args.check)
    if args.json:
        print(json.dumps(recs, indent=1))
        return 0 if all(r.get("spirv", "ok") in ("ok", "spirv-val is not installed") for r in recs) else 1
    bad = 0
    for r in recs:
        p = r["profile"]
        print(f"{r['stage']} ({r['kind']}): {p['total']} instructions - arithmetic {p['arithmetic']}, "
              f"transcendental {p['transcendental']}, texture {p['texture']}, memory {p['memory']}, "
              f"branch {p['branch']}; {p['bytes']} bytes of SPIR-V")
        for k in ("spirv", "glsl"):
            if k in r:
                print(f"  {k}: {r[k]}")
                bad += r[k] not in ("ok",) and "not installed" not in r[k]
        if "text" in r:
            print(r["text"])
    if not recs:
        print(f"{args.file}: no @kernel, @vertex or @fragment function")
    return 1 if bad else 0


def register(sub):
    p = sub.add_parser("shader", help="a program's GPU functions as HLSL / Metal / WGSL / GLSL / SPIR-V, checked, "
                                      "with instruction counts")
    p.add_argument("file")
    p.add_argument("--stage", help="one GPU function (default: all)")
    p.add_argument("--lang", choices=["glsl", "hlsl", "msl", "wgsl", "spirv-asm"])
    p.add_argument("--check", action="store_true", help="validate with spirv-val / glslangValidator when installed")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_shader)
    return p
