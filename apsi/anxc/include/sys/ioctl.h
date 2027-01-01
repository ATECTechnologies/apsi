#ifndef _SYS_IOCTL_H
#define _SYS_IOCTL_H
int ioctl(int fd, unsigned long request, ...);
#define TIOCGWINSZ 0x5413
#define FIONREAD 0x541B
#define FIONBIO 0x5421
struct winsize { unsigned short ws_row, ws_col, ws_xpixel, ws_ypixel; };
#endif
