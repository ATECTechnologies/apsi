"""The few routines of Apsi's own C library that C cannot say, as x86-64 machine code in an ELF object (Linux):
the program's entry (_start), setjmp / longjmp, the contexts of generators (getcontext / setcontext /
swapcontext and the end of a makecontext function), a new thread (__anx_clone) and the return from a signal
handler (__anx_sigreturn). Written byte by byte here; no assembler of anyone else's.

Layouts (apsi/anxc/include): jmp_buf regs[8] = rbx rbp r12 r13 r14 r15 rsp rip; ucontext_t gregs (from byte 40)
[0..8] = rbx rbp r12 r13 r14 r15 rsp rip rdi. A context switch saves what the ABI keeps across a call and no
signal mask (no system call: a generator switch costs a few nanoseconds)."""
import struct

R_PLT32 = 4


def _code():
    b = bytearray()
    syms, relocs = {}, []

    def sym(name):
        syms[name] = len(b)

    def e(*xs):
        b.extend(xs)

    def call(name):                                       # call rel32 to another object's function
        e(0xE8)
        relocs.append((len(b), name))
        e(0, 0, 0, 0)

    sym("_start")                                         # rsp: argc, argv..., 0, envp..., 0, auxv
    e(0x31, 0xED)                                         # xor ebp, ebp
    e(0x48, 0x89, 0xE7)                                   # mov rdi, rsp
    e(0x48, 0x83, 0xE4, 0xF0)                             # and rsp, -16
    call("__apsi_start")
    e(0xF4)                                               # hlt

    b.extend(b"\x90" * (-len(b) % 16))
    sym("_setjmp")
    sym("setjmp")
    e(0x48, 0x89, 0x1F)                                   # mov [rdi], rbx
    e(0x48, 0x89, 0x6F, 0x08)                             # mov [rdi+8], rbp
    e(0x4C, 0x89, 0x67, 0x10)                             # mov [rdi+16], r12
    e(0x4C, 0x89, 0x6F, 0x18)                             # mov [rdi+24], r13
    e(0x4C, 0x89, 0x77, 0x20)                             # mov [rdi+32], r14
    e(0x4C, 0x89, 0x7F, 0x28)                             # mov [rdi+40], r15
    e(0x48, 0x8D, 0x54, 0x24, 0x08)                       # lea rdx, [rsp+8]
    e(0x48, 0x89, 0x57, 0x30)                             # mov [rdi+48], rdx
    e(0x48, 0x8B, 0x14, 0x24)                             # mov rdx, [rsp]
    e(0x48, 0x89, 0x57, 0x38)                             # mov [rdi+56], rdx
    e(0x31, 0xC0)                                         # xor eax, eax
    e(0xC3)

    b.extend(b"\x90" * (-len(b) % 16))
    sym("longjmp")
    sym("_longjmp")
    e(0x89, 0xF0)                                         # mov eax, esi
    e(0x85, 0xC0)                                         # test eax, eax
    e(0x75, 0x05)                                         # jnz +5
    e(0xB8, 1, 0, 0, 0)                                   # mov eax, 1 (longjmp(b, 0) returns 1)
    e(0x48, 0x8B, 0x1F)                                   # mov rbx, [rdi]
    e(0x48, 0x8B, 0x6F, 0x08)                             # mov rbp, [rdi+8]
    e(0x4C, 0x8B, 0x67, 0x10)                             # mov r12, [rdi+16]
    e(0x4C, 0x8B, 0x6F, 0x18)                             # mov r13, [rdi+24]
    e(0x4C, 0x8B, 0x77, 0x20)                             # mov r14, [rdi+32]
    e(0x4C, 0x8B, 0x7F, 0x28)                             # mov r15, [rdi+40]
    e(0x48, 0x8B, 0x67, 0x30)                             # mov rsp, [rdi+48]
    e(0xFF, 0x67, 0x38)                                   # jmp [rdi+56]

    def save_ctx():                                       # rdi: the context written
        e(0x48, 0x89, 0x5F, 0x28)                         # mov [rdi+40], rbx
        e(0x48, 0x89, 0x6F, 0x30)                         # mov [rdi+48], rbp
        e(0x4C, 0x89, 0x67, 0x38)                         # mov [rdi+56], r12
        e(0x4C, 0x89, 0x6F, 0x40)                         # mov [rdi+64], r13
        e(0x4C, 0x89, 0x77, 0x48)                         # mov [rdi+72], r14
        e(0x4C, 0x89, 0x7F, 0x50)                         # mov [rdi+80], r15
        e(0x48, 0x8D, 0x54, 0x24, 0x08)                   # lea rdx, [rsp+8]
        e(0x48, 0x89, 0x57, 0x58)                         # mov [rdi+88], rdx
        e(0x48, 0x8B, 0x14, 0x24)                         # mov rdx, [rsp]
        e(0x48, 0x89, 0x57, 0x60)                         # mov [rdi+96], rdx

    def load_ctx():                                       # rdi: the context read; never returns
        e(0x48, 0x8B, 0x5F, 0x28)                         # mov rbx, [rdi+40]
        e(0x48, 0x8B, 0x6F, 0x30)                         # mov rbp, [rdi+48]
        e(0x4C, 0x8B, 0x67, 0x38)                         # mov r12, [rdi+56]
        e(0x4C, 0x8B, 0x6F, 0x40)                         # mov r13, [rdi+64]
        e(0x4C, 0x8B, 0x77, 0x48)                         # mov r14, [rdi+72]
        e(0x4C, 0x8B, 0x7F, 0x50)                         # mov r15, [rdi+80]
        e(0x48, 0x8B, 0x67, 0x58)                         # mov rsp, [rdi+88]
        e(0x48, 0x8B, 0x4F, 0x60)                         # mov rcx, [rdi+96]
        e(0x48, 0x8B, 0x7F, 0x68)                         # mov rdi, [rdi+104] (a new context's argument)
        e(0x31, 0xC0)                                     # xor eax, eax
        e(0xFF, 0xE1)                                     # jmp rcx

    b.extend(b"\x90" * (-len(b) % 16))
    sym("getcontext")
    save_ctx()
    e(0x31, 0xC0)                                         # xor eax, eax
    e(0xC3)

    b.extend(b"\x90" * (-len(b) % 16))
    sym("setcontext")
    load_ctx()

    b.extend(b"\x90" * (-len(b) % 16))
    sym("swapcontext")
    save_ctx()
    e(0x48, 0x89, 0xF7)                                   # mov rdi, rsi
    load_ctx()

    b.extend(b"\x90" * (-len(b) % 16))
    sym("__anx_ctx_end")                                  # a makecontext function returned; rbx: uc_link
    e(0x48, 0x89, 0xDF)                                   # mov rdi, rbx
    e(0x48, 0x85, 0xFF)                                   # test rdi, rdi
    e(0x74, 0x05)                                         # jz +5
    e(0xE8)                                               # call setcontext (never returns)
    rel = syms["setcontext"] - (len(b) + 4)
    b.extend(struct.pack("<i", rel))
    e(0x31, 0xFF)                                         # xor edi, edi
    call("exit")
    e(0xF4)

    b.extend(b"\x90" * (-len(b) % 16))
    sym("__anx_clone")                  # (flags, stack, ptid, ctid, tls, fn, arg on the stack): the child runs fn(arg)
    e(0x49, 0x89, 0xCA)                                   # mov r10, rcx
    e(0x4C, 0x8B, 0x5C, 0x24, 0x08)                       # mov r11, [rsp+8]
    e(0x48, 0x83, 0xEE, 0x10)                             # sub rsi, 16
    e(0x4C, 0x89, 0x0E)                                   # mov [rsi], r9
    e(0x4C, 0x89, 0x5E, 0x08)                             # mov [rsi+8], r11
    e(0xB8, 56, 0, 0, 0)                                  # mov eax, SYS_clone
    e(0x0F, 0x05)                                         # syscall
    e(0x48, 0x85, 0xC0)                                   # test rax, rax
    e(0x74, 0x01)                                         # jz child
    e(0xC3)                                               # ret (the parent: the thread's id, or -errno)
    e(0x31, 0xED)                                         # child: xor ebp, ebp
    e(0x58)                                               # pop rax (fn)
    e(0x5F)                                               # pop rdi (arg)
    e(0xFF, 0xD0)                                         # call rax
    e(0x89, 0xC7)                                         # mov edi, eax
    e(0xB8, 60, 0, 0, 0)                                  # mov eax, SYS_exit (this thread only)
    e(0x0F, 0x05)
    e(0xF4)

    b.extend(b"\x90" * (-len(b) % 16))
    sym("__anx_sigreturn")
    e(0xB8, 15, 0, 0, 0)                                  # mov eax, SYS_rt_sigreturn
    e(0x0F, 0x05)
    e(0xF4)
    return bytes(b), syms, relocs


def object_bytes():
    """the routines as an ELF64 relocatable object"""
    text, syms, relocs = _code()
    undef = sorted({n for _, n in relocs})
    strtab = bytearray(b"\0")
    names = {}
    for n in list(syms) + undef:
        names[n] = len(strtab)
        strtab.extend(n.encode() + b"\0")
    symtab = bytearray(24)                                # (the null symbol)
    index = {}
    for n, off in syms.items():
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", names[n], (1 << 4) | 2, 0, 1, off, 0)   # GLOBAL FUNC, section 1
    for n in undef:
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", names[n], (1 << 4) | 0, 0, 0, 0, 0)
    rela = bytearray()
    for off, n in relocs:
        rela += struct.pack("<QQq", off, (index[n] << 32) | R_PLT32, -4)
    shstr = b"\0.text\0.symtab\0.strtab\0.rela.text\0.shstrtab\0"
    body = bytearray(64)
    def put(data, align=16):
        while len(body) % align:
            body.append(0)
        o = len(body)
        body.extend(data)
        return o
    o_text = put(text)
    o_sym = put(symtab, 8)
    o_str = put(strtab, 1)
    o_rela = put(rela, 8)
    o_shs = put(shstr, 1)
    while len(body) % 8:
        body.append(0)
    shoff = len(body)
    sh = bytearray(64)
    sh += struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, o_text, len(text), 0, 0, 16, 0)            # .text AX
    sh += struct.pack("<IIQQQQIIQQ", 7, 2, 0, 0, o_sym, len(symtab), 3, 1, 8, 24)           # .symtab
    sh += struct.pack("<IIQQQQIIQQ", 15, 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)           # .strtab
    sh += struct.pack("<IIQQQQIIQQ", 23, 4, 0x40, 0, o_rela, len(rela), 2, 1, 8, 24)        # .rela.text
    sh += struct.pack("<IIQQQQIIQQ", 34, 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)            # .shstrtab
    body.extend(sh)
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    struct.pack_into("<16sHHIQQQIHHHHHH", body, 0, e_ident, 1, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 6, 5)
    return bytes(body)
