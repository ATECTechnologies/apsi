"""The few routines of Apsi's own C library for Windows that C cannot say, as x86-64 machine code in a COFF object:
setjmp / longjmp in Windows' calling convention (rbx rbp rdi rsi r12-r15, xmm6-xmm15, MXCSR and the x87 control
word are kept across a call there). Written byte by byte here; no assembler or C library of anyone else's.

jmp_buf (apsi/anxc/include/setjmp.h: 16 x 16 bytes) as laid out here:
  [0] rbx  [8] rsp after the return  [16] rbp  [24] rsi  [32] rdi  [40] r12  [48] r13  [56] r14  [64] r15
  [72] the return address  [80] MXCSR  [84] x87 control word  [96 + 16 k] xmm6+k (k = 0 .. 9)
No unwinding (Windows' own longjmp may unwind through SEH frames; Apsi's code has none to run)."""
import struct


def _code():
    b = bytearray()
    syms = {}

    def sym(*names):
        for n in names:
            syms[n] = len(b)

    def e(*xs):
        b.extend(xs)

    def xmm_store(k, off, load):                          # movdqu [rcx+off], xmm(6+k)  /  movdqu xmm(6+k), [rcx+off]
        r = 6 + k
        op = 0x6F if load else 0x7F
        if r < 8:
            e(0xF3, 0x0F, op, 0x41 | (r << 3), off)       # (disp8: off < 128)
        else:
            e(0xF3, 0x44, 0x0F, op, 0x81 | ((r - 8) << 3), *struct.pack("<i", off))

    sym("__intrinsic_setjmp", "_setjmp", "setjmp", "_setjmpex")      # rcx: the buffer (rdx: a frame, unused)
    e(0x48, 0x89, 0x19)                                   # mov [rcx], rbx
    e(0x48, 0x8D, 0x44, 0x24, 0x08)                       # lea rax, [rsp+8]
    e(0x48, 0x89, 0x41, 0x08)                             # mov [rcx+8], rax
    e(0x48, 0x89, 0x69, 0x10)                             # mov [rcx+16], rbp
    e(0x48, 0x89, 0x71, 0x18)                             # mov [rcx+24], rsi
    e(0x48, 0x89, 0x79, 0x20)                             # mov [rcx+32], rdi
    e(0x4C, 0x89, 0x61, 0x28)                             # mov [rcx+40], r12
    e(0x4C, 0x89, 0x69, 0x30)                             # mov [rcx+48], r13
    e(0x4C, 0x89, 0x71, 0x38)                             # mov [rcx+56], r14
    e(0x4C, 0x89, 0x79, 0x40)                             # mov [rcx+64], r15
    e(0x48, 0x8B, 0x04, 0x24)                             # mov rax, [rsp]
    e(0x48, 0x89, 0x41, 0x48)                             # mov [rcx+72], rax
    e(0x0F, 0xAE, 0x59, 0x50)                             # stmxcsr [rcx+80]
    e(0xD9, 0x79, 0x54)                                   # fnstcw [rcx+84]
    for k in range(10):
        xmm_store(k, 96 + 16 * k, False)
    e(0x31, 0xC0)                                         # xor eax, eax
    e(0xC3)                                               # ret

    while len(b) % 16:
        e(0xCC)
    sym("longjmp")                                        # rcx: the buffer, edx: the value (0 becomes 1)
    e(0x89, 0xD0)                                         # mov eax, edx
    e(0x85, 0xC0)                                         # test eax, eax
    e(0x75, 0x05)                                         # jnz +5
    e(0xB8, 0x01, 0x00, 0x00, 0x00)                       # mov eax, 1
    e(0x48, 0x8B, 0x19)                                   # mov rbx, [rcx]
    e(0x48, 0x8B, 0x69, 0x10)                             # mov rbp, [rcx+16]
    e(0x48, 0x8B, 0x71, 0x18)                             # mov rsi, [rcx+24]
    e(0x48, 0x8B, 0x79, 0x20)                             # mov rdi, [rcx+32]
    e(0x4C, 0x8B, 0x61, 0x28)                             # mov r12, [rcx+40]
    e(0x4C, 0x8B, 0x69, 0x30)                             # mov r13, [rcx+48]
    e(0x4C, 0x8B, 0x71, 0x38)                             # mov r14, [rcx+56]
    e(0x4C, 0x8B, 0x79, 0x40)                             # mov r15, [rcx+64]
    e(0x0F, 0xAE, 0x51, 0x50)                             # ldmxcsr [rcx+80]
    e(0xD9, 0x69, 0x54)                                   # fldcw [rcx+84]
    for k in range(10):
        xmm_store(k, 96 + 16 * k, True)
    e(0x48, 0x8B, 0x61, 0x08)                             # mov rsp, [rcx+8]
    e(0xFF, 0x61, 0x48)                                   # jmp [rcx+72]
    return bytes(b), syms


def object_bytes():
    """a COFF object (AMD64) with one .text section and the routines' global symbols"""
    code, syms = _code()
    names = sorted(syms, key=lambda n: syms[n])
    strtab = bytearray(b"\0\0\0\0")
    symtab = bytearray()
    for n in names:
        raw = n.encode()
        if len(raw) <= 8:
            nm = raw.ljust(8, b"\0")
        else:
            nm = b"\0\0\0\0" + struct.pack("<I", len(strtab))
            strtab += raw + b"\0"
        symtab += nm + struct.pack("<IhHBB", syms[n], 1, 0x20, 2, 0)   # value, section 1, a function, external
    struct.pack_into("<I", strtab, 0, len(strtab))
    hdr_size, sec_size = 20, 40
    code_off = hdr_size + sec_size
    sym_off = code_off + len(code)
    out = bytearray(struct.pack("<HHIIIHH", 0x8664, 1, 0, sym_off, len(names), 0, 0))
    out += b".text\0\0\0" + struct.pack("<IIIIIIHHI", 0, 0, len(code), code_off, 0, 0, 0, 0,
                                        0x60500020)      # CODE | ALIGN_16 | EXECUTE | READ
    out += code + symtab + strtab
    return bytes(out)
