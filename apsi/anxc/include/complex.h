#pragma once
#define complex _Complex
#define _Complex_I (__builtin_complex_i())
#define I _Complex_I
#define creal(z) __builtin_creal(z)
#define cimag(z) __builtin_cimag(z)
#define conj(z) __builtin_conj(z)
#define crealf(z) __builtin_crealf(z)
#define cimagf(z) __builtin_cimagf(z)
#define conjf(z) __builtin_conjf(z)
double cabs(double _Complex); double carg(double _Complex); double _Complex csqrt(double _Complex);
double _Complex cexp(double _Complex); double _Complex clog(double _Complex); double _Complex cpow(double _Complex, double _Complex);
double _Complex csin(double _Complex); double _Complex ccos(double _Complex); double _Complex ctan(double _Complex);
float cabsf(float _Complex); float _Complex csqrtf(float _Complex);
