/* ANX C: the part of the Windows API (x64) that Apsi's runtime uses - types with Windows' own layouts, constants,
   and the functions of kernel32, user32, advapi32. Structure sizes are checked against the Windows SDK's layouts
   (tests/test_anxc_win.py). */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define WINAPI
#define APIENTRY
#define CALLBACK
#define WINBASEAPI
#define DECLSPEC_IMPORT
#define CONST const
#define VOID void
#define FALSE 0
#define TRUE 1
#define MAX_PATH 260
#define INFINITE 0xFFFFFFFF

typedef int BOOL;
typedef unsigned char BYTE, BOOLEAN, UCHAR;
typedef unsigned short WORD, USHORT, WCHAR, ATOM;
typedef unsigned long DWORD, ULONG;
typedef long LONG, HRESULT, NTSTATUS;
typedef int INT;
typedef unsigned int UINT;
typedef short SHORT;
typedef char CHAR;
typedef float FLOAT;
typedef long long LONGLONG, LONG64, INT64, LONG_PTR, INT_PTR, SSIZE_T;
typedef unsigned long long ULONGLONG, DWORD64, ULONG64, UINT64, ULONG_PTR, UINT_PTR, DWORD_PTR, SIZE_T;
typedef void *PVOID, *LPVOID, *HANDLE, *HMODULE, *HINSTANCE, *HWND, *HICON, *HCURSOR, *HBRUSH, *HMENU, *HDC, *HKEY,
    *FARPROC, *HGLOBAL, *HLOCAL;
typedef const void *LPCVOID;
typedef char *LPSTR, *PSTR;
typedef const char *LPCSTR, *PCSTR;
typedef WCHAR *LPWSTR, *PWSTR;
typedef const WCHAR *LPCWSTR, *PCWSTR;
typedef DWORD *LPDWORD, *PDWORD;
typedef BOOL *LPBOOL;
typedef BYTE *LPBYTE, *PBYTE, *PUCHAR;
typedef ULONG_PTR *PULONG_PTR; typedef SIZE_T *PSIZE_T;
typedef LONG *PLONG;
typedef ULONG *PULONG;
typedef LONG_PTR LRESULT, LPARAM;
typedef UINT_PTR WPARAM;
typedef HANDLE *PHANDLE, *LPHANDLE;
typedef DWORD (*LPTHREAD_START_ROUTINE)(LPVOID);
typedef LONG (*PTOP_LEVEL_EXCEPTION_FILTER)(struct _EXCEPTION_POINTERS *);
typedef PTOP_LEVEL_EXCEPTION_FILTER LPTOP_LEVEL_EXCEPTION_FILTER;
typedef void (*LPFIBER_START_ROUTINE)(LPVOID);
typedef LRESULT (*WNDPROC)(HWND, UINT, WPARAM, LPARAM);

typedef union _LARGE_INTEGER { struct { DWORD LowPart; LONG HighPart; }; struct { DWORD LowPart; LONG HighPart; } u;
                               LONGLONG QuadPart; } LARGE_INTEGER, *PLARGE_INTEGER;
typedef union _ULARGE_INTEGER { struct { DWORD LowPart; DWORD HighPart; }; struct { DWORD LowPart; DWORD HighPart; } u;
                                ULONGLONG QuadPart; } ULARGE_INTEGER, *PULARGE_INTEGER;
typedef struct _FILETIME { DWORD dwLowDateTime, dwHighDateTime; } FILETIME, *LPFILETIME, *PFILETIME;
typedef struct _SECURITY_ATTRIBUTES { DWORD nLength; LPVOID lpSecurityDescriptor; BOOL bInheritHandle; }
    SECURITY_ATTRIBUTES, *LPSECURITY_ATTRIBUTES, *PSECURITY_ATTRIBUTES;
typedef struct _RTL_CRITICAL_SECTION { void *DebugInfo; LONG LockCount; LONG RecursionCount; HANDLE OwningThread;
                                       HANDLE LockSemaphore; ULONG_PTR SpinCount; }
    CRITICAL_SECTION, *LPCRITICAL_SECTION, *PCRITICAL_SECTION;
typedef struct _RTL_SRWLOCK { PVOID Ptr; } SRWLOCK, *PSRWLOCK;
typedef struct _RTL_CONDITION_VARIABLE { PVOID Ptr; } CONDITION_VARIABLE, *PCONDITION_VARIABLE;
#define SRWLOCK_INIT {0}
#define CONDITION_VARIABLE_INIT {0}
typedef struct _SYSTEM_INFO {
    union { DWORD dwOemId; struct { WORD wProcessorArchitecture, wReserved; }; };
    DWORD dwPageSize; LPVOID lpMinimumApplicationAddress, lpMaximumApplicationAddress; DWORD_PTR dwActiveProcessorMask;
    DWORD dwNumberOfProcessors, dwProcessorType, dwAllocationGranularity; WORD wProcessorLevel, wProcessorRevision;
} SYSTEM_INFO, *LPSYSTEM_INFO;
typedef struct _MEMORYSTATUSEX { DWORD dwLength, dwMemoryLoad; ULONGLONG ullTotalPhys, ullAvailPhys, ullTotalPageFile,
                                  ullAvailPageFile, ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual; }
    MEMORYSTATUSEX, *LPMEMORYSTATUSEX;
typedef struct _MEMORY_BASIC_INFORMATION { PVOID BaseAddress, AllocationBase; DWORD AllocationProtect; WORD PartitionId;
                                           SIZE_T RegionSize; DWORD State, Protect, Type; }
    MEMORY_BASIC_INFORMATION, *PMEMORY_BASIC_INFORMATION;
typedef enum _LOGICAL_PROCESSOR_RELATIONSHIP { RelationProcessorCore = 0, RelationNumaNode, RelationCache,
                                               RelationProcessorPackage, RelationGroup, RelationAll = 0xffff }
    LOGICAL_PROCESSOR_RELATIONSHIP;
typedef enum _PROCESSOR_CACHE_TYPE { CacheUnified, CacheInstruction, CacheData, CacheTrace } PROCESSOR_CACHE_TYPE;
typedef struct _CACHE_DESCRIPTOR { BYTE Level, Associativity; WORD LineSize; DWORD Size; PROCESSOR_CACHE_TYPE Type; }
    CACHE_DESCRIPTOR;
typedef struct _SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
    ULONG_PTR ProcessorMask; LOGICAL_PROCESSOR_RELATIONSHIP Relationship;
    union { struct { BYTE Flags; } ProcessorCore; struct { DWORD NodeNumber; } NumaNode; CACHE_DESCRIPTOR Cache;
            ULONGLONG Reserved[2]; };
} SYSTEM_LOGICAL_PROCESSOR_INFORMATION, *PSYSTEM_LOGICAL_PROCESSOR_INFORMATION;
typedef struct _PROCESS_INFORMATION { HANDLE hProcess, hThread; DWORD dwProcessId, dwThreadId; }
    PROCESS_INFORMATION, *LPPROCESS_INFORMATION;
typedef struct _STARTUPINFOA { DWORD cb; LPSTR lpReserved, lpDesktop, lpTitle; DWORD dwX, dwY, dwXSize, dwYSize,
                               dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags; WORD wShowWindow, cbReserved2;
                               LPBYTE lpReserved2; HANDLE hStdInput, hStdOutput, hStdError; }
    STARTUPINFOA, *LPSTARTUPINFOA;
typedef struct _EXCEPTION_RECORD { DWORD ExceptionCode, ExceptionFlags; struct _EXCEPTION_RECORD *ExceptionRecord;
                                   PVOID ExceptionAddress; DWORD NumberParameters;
                                   ULONG_PTR ExceptionInformation[15]; } EXCEPTION_RECORD, *PEXCEPTION_RECORD;
typedef struct _EXCEPTION_POINTERS { PEXCEPTION_RECORD ExceptionRecord; void *ContextRecord; }
    EXCEPTION_POINTERS, *PEXCEPTION_POINTERS, *LPEXCEPTION_POINTERS;
typedef struct _PROCESS_MEMORY_COUNTERS { DWORD cb, PageFaultCount; SIZE_T PeakWorkingSetSize, WorkingSetSize,
                                          QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage, QuotaPeakNonPagedPoolUsage,
                                          QuotaNonPagedPoolUsage, PagefileUsage, PeakPagefileUsage; }
    PROCESS_MEMORY_COUNTERS, *PPROCESS_MEMORY_COUNTERS;
typedef struct tagRECT { LONG left, top, right, bottom; } RECT, *LPRECT, *PRECT;
typedef struct tagPOINT { LONG x, y; } POINT, *LPPOINT;
typedef struct tagMSG { HWND hwnd; UINT message; WPARAM wParam; LPARAM lParam; DWORD time; POINT pt; DWORD lPrivate; }
    MSG, *LPMSG, *PMSG;
typedef struct tagWNDCLASSEXW { UINT cbSize, style; WNDPROC lpfnWndProc; int cbClsExtra, cbWndExtra; HINSTANCE hInstance;
                                HICON hIcon; HCURSOR hCursor; HBRUSH hbrBackground; LPCWSTR lpszMenuName, lpszClassName;
                                HICON hIconSm; } WNDCLASSEXW, *LPWNDCLASSEXW;

#define INVALID_HANDLE_VALUE ((HANDLE)(LONG_PTR)-1)
#define ERROR_SUCCESS 0L
#define ERROR_FILE_NOT_FOUND 2L
#define ERROR_ACCESS_DENIED 5L
#define ERROR_INSUFFICIENT_BUFFER 122L
#define ERROR_ALREADY_EXISTS 183L
#define WAIT_OBJECT_0 0
#define WAIT_TIMEOUT 258L
#define STD_INPUT_HANDLE ((DWORD)-10)
#define STD_OUTPUT_HANDLE ((DWORD)-11)
#define STD_ERROR_HANDLE ((DWORD)-12)
#define GENERIC_READ 0x80000000
#define GENERIC_WRITE 0x40000000
#define FILE_SHARE_READ 1
#define FILE_SHARE_WRITE 2
#define FILE_SHARE_DELETE 4
#define CREATE_NEW 1
#define CREATE_ALWAYS 2
#define OPEN_EXISTING 3
#define OPEN_ALWAYS 4
#define FILE_ATTRIBUTE_NORMAL 0x80
#define PAGE_READONLY 2
#define PAGE_WRITECOPY 8
#define PAGE_READWRITE 4
#define FILE_MAP_WRITE 2
#define FILE_MAP_READ 4
#define FILE_MAP_COPY 1
#define MOVEFILE_REPLACE_EXISTING 1
#define MOVEFILE_WRITE_THROUGH 8
#define HANDLE_FLAG_INHERIT 1
#define STARTF_USESTDHANDLES 0x100
#define CREATE_NO_WINDOW 0x08000000
#define CREATE_SUSPENDED 4
#define THREAD_PRIORITY_BELOW_NORMAL (-1)
#define THREAD_PRIORITY_NORMAL 0
#define SEM_FAILCRITICALERRORS 1
#define SEM_NOGPFAULTERRORBOX 2
#define SEM_NOOPENFILEERRORBOX 0x8000
#define EXCEPTION_EXECUTE_HANDLER 1
#define EXCEPTION_CONTINUE_SEARCH 0
#define EXCEPTION_STACK_OVERFLOW 0xC00000FDL
#define EXCEPTION_ACCESS_VIOLATION 0xC0000005L
#define LOAD_WITH_ALTERED_SEARCH_PATH 8
#define CP_ACP 0
#define CP_UTF8 65001
#define MEM_COMMIT 0x1000
#define MEM_RESERVE 0x2000
#define MEM_RELEASE 0x8000
#define PAGE_EXECUTE_READWRITE 0x40
#define FIBER_FLAG_FLOAT_SWITCH 1
#define HKEY_CURRENT_USER ((HKEY)(ULONG_PTR)0x80000001)
#define HKEY_LOCAL_MACHINE ((HKEY)(ULONG_PTR)0x80000002)
#define RRF_RT_REG_SZ 2
#define RRF_RT_REG_DWORD 0x18
#define LOWORD(l) ((WORD)(((DWORD_PTR)(l)) & 0xffff))
#define HIWORD(l) ((WORD)((((DWORD_PTR)(l)) >> 16) & 0xffff))
#define MAKEWORD(a, b) ((WORD)(((BYTE)(a)) | ((WORD)((BYTE)(b))) << 8))
#define GET_WHEEL_DELTA_WPARAM(w) ((short)HIWORD(w))
#define GET_X_LPARAM(lp) ((int)(short)LOWORD(lp))
#define GET_Y_LPARAM(lp) ((int)(short)HIWORD(lp))

/* kernel32 */
DWORD GetLastError(void); void SetLastError(DWORD); BOOL CloseHandle(HANDLE); void Sleep(DWORD);
HANDLE GetStdHandle(DWORD); HANDLE GetCurrentProcess(void); HANDLE GetCurrentThread(void);
DWORD GetCurrentProcessId(void); DWORD GetCurrentThreadId(void);
HMODULE GetModuleHandleA(LPCSTR); HMODULE GetModuleHandleW(LPCWSTR); FARPROC GetProcAddress(HMODULE, LPCSTR);
HMODULE LoadLibraryA(LPCSTR); HMODULE LoadLibraryW(LPCWSTR); HMODULE LoadLibraryExA(LPCSTR, HANDLE, DWORD); BOOL FreeLibrary(HMODULE);
DWORD GetModuleFileNameA(HMODULE, LPSTR, DWORD);
DWORD GetLongPathNameA(LPCSTR, LPSTR, DWORD); DWORD GetShortPathNameA(LPCSTR, LPSTR, DWORD);
HANDLE CreateFileA(LPCSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
HANDLE CreateFileW(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
BOOL ReadFile(HANDLE, LPVOID, DWORD, LPDWORD, void *); BOOL WriteFile(HANDLE, LPCVOID, DWORD, LPDWORD, void *);
HANDLE CreateFileMappingA(HANDLE, LPSECURITY_ATTRIBUTES, DWORD, DWORD, DWORD, LPCSTR);
LPVOID MapViewOfFile(HANDLE, DWORD, DWORD, DWORD, SIZE_T); BOOL UnmapViewOfFile(LPCVOID); BOOL FlushViewOfFile(LPCVOID, SIZE_T);
BOOL MoveFileExA(LPCSTR, LPCSTR, DWORD); BOOL DeleteFileA(LPCSTR);
BOOL GetDiskFreeSpaceExA(LPCSTR, PULARGE_INTEGER, PULARGE_INTEGER, PULARGE_INTEGER);
BOOL CreatePipe(PHANDLE, PHANDLE, LPSECURITY_ATTRIBUTES, DWORD); BOOL SetHandleInformation(HANDLE, DWORD, DWORD);
BOOL CreateProcessA(LPCSTR, LPSTR, LPSECURITY_ATTRIBUTES, LPSECURITY_ATTRIBUTES, BOOL, DWORD, LPVOID, LPCSTR,
                    LPSTARTUPINFOA, LPPROCESS_INFORMATION);
BOOL GetExitCodeProcess(HANDLE, LPDWORD); BOOL TerminateProcess(HANDLE, UINT); DWORD WaitForSingleObject(HANDLE, DWORD);
HANDLE CreateThread(LPSECURITY_ATTRIBUTES, SIZE_T, LPTHREAD_START_ROUTINE, LPVOID, DWORD, LPDWORD);
BOOL SetThreadPriority(HANDLE, int); int GetThreadPriority(HANDLE); DWORD ResumeThread(HANDLE);
BOOL SetWaitableTimer(HANDLE, const LARGE_INTEGER *, LONG, void *, void *, BOOL);
void InitializeCriticalSection(LPCRITICAL_SECTION); void DeleteCriticalSection(LPCRITICAL_SECTION);
void EnterCriticalSection(LPCRITICAL_SECTION); void LeaveCriticalSection(LPCRITICAL_SECTION);
void InitializeSRWLock(PSRWLOCK); void AcquireSRWLockExclusive(PSRWLOCK); void ReleaseSRWLockExclusive(PSRWLOCK);
void AcquireSRWLockShared(PSRWLOCK); void ReleaseSRWLockShared(PSRWLOCK);
void InitializeConditionVariable(PCONDITION_VARIABLE); void WakeConditionVariable(PCONDITION_VARIABLE);
void WakeAllConditionVariable(PCONDITION_VARIABLE);
BOOL SleepConditionVariableCS(PCONDITION_VARIABLE, PCRITICAL_SECTION, DWORD);
BOOL SleepConditionVariableSRW(PCONDITION_VARIABLE, PSRWLOCK, DWORD, ULONG);
BOOL QueryPerformanceCounter(LARGE_INTEGER *); BOOL QueryPerformanceFrequency(LARGE_INTEGER *);
void GetSystemTimePreciseAsFileTime(LPFILETIME); void GetSystemTimeAsFileTime(LPFILETIME); ULONGLONG GetTickCount64(void);
DWORD GetTickCount(void); void ExitProcess(UINT) __attribute__((noreturn)); HANDLE OpenProcess(DWORD, BOOL, DWORD);
BOOL GetFileSizeEx(HANDLE, PLARGE_INTEGER);
void GetSystemInfo(LPSYSTEM_INFO); BOOL GlobalMemoryStatusEx(LPMEMORYSTATUSEX);
BOOL GetLogicalProcessorInformation(PSYSTEM_LOGICAL_PROCESSOR_INFORMATION, PDWORD);
SIZE_T VirtualQuery(LPCVOID, PMEMORY_BASIC_INFORMATION, SIZE_T);
LPVOID VirtualAlloc(LPVOID, SIZE_T, DWORD, DWORD); BOOL VirtualFree(LPVOID, SIZE_T, DWORD);
void GetCurrentThreadStackLimits(PULONG_PTR, PULONG_PTR);
UINT SetErrorMode(UINT); LPTOP_LEVEL_EXCEPTION_FILTER SetUnhandledExceptionFilter(LPTOP_LEVEL_EXCEPTION_FILTER);
LPVOID ConvertThreadToFiber(LPVOID); LPVOID CreateFiber(SIZE_T, LPFIBER_START_ROUTINE, LPVOID);
LPVOID CreateFiberEx(SIZE_T, SIZE_T, DWORD, LPFIBER_START_ROUTINE, LPVOID); void DeleteFiber(LPVOID);
void SwitchToFiber(LPVOID); BOOL IsThreadAFiber(void); BOOL ConvertFiberToThread(void);
PVOID __anx_current_fiber(void);
#define GetCurrentFiber() __anx_current_fiber()
int MultiByteToWideChar(UINT, DWORD, LPCSTR, int, LPWSTR, int);
int WideCharToMultiByte(UINT, DWORD, LPCWSTR, int, LPSTR, int, LPCSTR, LPBOOL);
DWORD GetEnvironmentVariableA(LPCSTR, LPSTR, DWORD); BOOL SetEnvironmentVariableA(LPCSTR, LPCSTR);
DWORD TlsAlloc(void); LPVOID TlsGetValue(DWORD); BOOL TlsSetValue(DWORD, LPVOID);
BOOL K32GetProcessMemoryInfo(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
#define GetProcessMemoryInfo K32GetProcessMemoryInfo
BOOL SetConsoleOutputCP(UINT); BOOL GetConsoleMode(HANDLE, LPDWORD); BOOL SetConsoleMode(HANDLE, DWORD);

/* advapi32 */
LONG RegGetValueA(HKEY, LPCSTR, LPCSTR, DWORD, LPDWORD, PVOID, LPDWORD);

/* user32 */
#define CS_OWNDC 0x20
#define CS_HREDRAW 2
#define CS_VREDRAW 1
#define CW_USEDEFAULT ((int)0x80000000)
#define WS_OVERLAPPEDWINDOW 0x00CF0000L
#define WS_VISIBLE 0x10000000L
#define SW_SHOW 5
#define PM_REMOVE 1
#define GWLP_USERDATA (-21)
#define IDC_ARROW ((LPCSTR)(ULONG_PTR)32512)
#define WM_DESTROY 0x0002
#define WM_SIZE 0x0005
#define WM_CLOSE 0x0010
#define WM_QUIT 0x0012
#define WM_KEYDOWN 0x0100
#define WM_KEYUP 0x0101
#define WM_CHAR 0x0102
#define WM_SYSKEYDOWN 0x0104
#define WM_SYSKEYUP 0x0105
#define WM_MOUSEMOVE 0x0200
#define WM_LBUTTONDOWN 0x0201
#define WM_LBUTTONUP 0x0202
#define WM_RBUTTONDOWN 0x0204
#define WM_RBUTTONUP 0x0205
#define WM_MBUTTONDOWN 0x0207
#define WM_MBUTTONUP 0x0208
#define WM_MOUSEWHEEL 0x020A
ATOM RegisterClassExW(const WNDCLASSEXW *);
HWND CreateWindowExW(DWORD, LPCWSTR, LPCWSTR, DWORD, int, int, int, int, HWND, HMENU, HINSTANCE, LPVOID);
BOOL DestroyWindow(HWND); BOOL ShowWindow(HWND, int); BOOL SetWindowTextW(HWND, LPCWSTR);
LRESULT DefWindowProcW(HWND, UINT, WPARAM, LPARAM); BOOL PeekMessageW(LPMSG, HWND, UINT, UINT, UINT);
BOOL TranslateMessage(const MSG *); LRESULT DispatchMessageW(const MSG *); BOOL AdjustWindowRect(LPRECT, DWORD, BOOL);
LONG_PTR GetWindowLongPtrW(HWND, int); LONG_PTR SetWindowLongPtrW(HWND, int, LONG_PTR);
HCURSOR LoadCursorA(HINSTANCE, LPCSTR);
#define LoadCursor LoadCursorA
BOOL GetClientRect(HWND, LPRECT);
#define RegisterClassEx RegisterClassExW
#define CreateWindowEx CreateWindowExW
#define CreateProcess CreateProcessA
