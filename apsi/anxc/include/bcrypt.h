#pragma once
#include <windows.h>
#define BCRYPT_USE_SYSTEM_PREFERRED_RNG 0x00000002
LONG BCryptGenRandom(PVOID, unsigned char *, ULONG, ULONG);
