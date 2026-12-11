#pragma once
#ifdef _WIN32
typedef char *va_list;
#else
typedef struct { unsigned int gp_offset, fp_offset; void *overflow_arg_area, *reg_save_area; } __va_elem;
typedef __va_elem va_list[1];
#endif
#define va_start(ap, last) __builtin_va_start(ap, last)
#define va_end(ap) __builtin_va_end(ap)
#define va_arg(ap, t) __builtin_va_arg(ap, t)
#define va_copy(d, s) __builtin_va_copy(d, s)
#define __gnuc_va_list va_list
