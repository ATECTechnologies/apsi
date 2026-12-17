/* ANX C: Windows sockets (ws2_32), with Windows' own layouts */
#pragma once
#include <windows.h>
typedef UINT_PTR SOCKET;
typedef int socklen_t;
typedef unsigned short u_short, ADDRESS_FAMILY;
typedef unsigned long u_long;
typedef unsigned char u_char;
#define INVALID_SOCKET ((SOCKET)~0)
#define SOCKET_ERROR (-1)
#define AF_UNSPEC 0
#define AF_INET 2
#define AF_INET6 23
#define PF_INET AF_INET
#define SOCK_STREAM 1
#define SOCK_DGRAM 2
#define SOCK_RAW 3
#define IPPROTO_IP 0
#define IPPROTO_TCP 6
#define IPPROTO_UDP 17
#define IPPROTO_IPV6 41
#define SOL_SOCKET 0xffff
#define SO_REUSEADDR 0x0004
#define SO_KEEPALIVE 0x0008
#define SO_BROADCAST 0x0020
#define SO_SNDBUF 0x1001
#define SO_RCVBUF 0x1002
#define SO_SNDTIMEO 0x1005
#define SO_RCVTIMEO 0x1006
#define SO_ERROR 0x1007
#define SO_EXCLUSIVEADDRUSE ((int)(~SO_REUSEADDR))
#define TCP_NODELAY 1
#define IPV6_V6ONLY 27
#define SD_RECEIVE 0
#define SD_SEND 1
#define SD_BOTH 2
#define SOMAXCONN 0x7fffffff
#define MSG_PEEK 2
#define FIONBIO ((long)0x8004667E)
#define WSAEWOULDBLOCK 10035L
#define WSAEINPROGRESS 10036L
#define WSAECONNRESET 10054L
#define WSAETIMEDOUT 10060L
#define WSAECONNREFUSED 10061L
#define INADDR_ANY ((u_long)0)
#define INADDR_LOOPBACK 0x7f000001
#define POLLRDNORM 0x0100
#define POLLRDBAND 0x0200
#define POLLIN (POLLRDNORM | POLLRDBAND)
#define POLLPRI 0x0400
#define POLLWRNORM 0x0010
#define POLLOUT POLLWRNORM
#define POLLERR 0x0001
#define POLLHUP 0x0002
#define POLLNVAL 0x0004
struct in_addr { union { struct { u_char s_b1, s_b2, s_b3, s_b4; } S_un_b; struct { u_short s_w1, s_w2; } S_un_w;
                         u_long S_addr; } S_un; };
#define s_addr S_un.S_addr
struct sockaddr { ADDRESS_FAMILY sa_family; char sa_data[14]; };
struct sockaddr_in { ADDRESS_FAMILY sin_family; u_short sin_port; struct in_addr sin_addr; char sin_zero[8]; };
struct sockaddr_storage { ADDRESS_FAMILY ss_family; char __ss_pad1[6]; long long __ss_align; char __ss_pad2[112]; };
typedef struct sockaddr SOCKADDR;
typedef struct pollfd { SOCKET fd; short events, revents; } WSAPOLLFD, *LPWSAPOLLFD;
struct timeval { long tv_sec, tv_usec; };
typedef struct WSAData { WORD wVersion, wHighVersion; unsigned short iMaxSockets, iMaxUdpDg; char *lpVendorInfo;
                         char szDescription[257]; char szSystemStatus[129]; } WSADATA, *LPWSADATA;
int WSAStartup(WORD, LPWSADATA); int WSACleanup(void); int WSAGetLastError(void); int WSAPoll(LPWSAPOLLFD, ULONG, int);
SOCKET socket(int, int, int); int bind(SOCKET, const struct sockaddr *, int); int listen(SOCKET, int);
SOCKET accept(SOCKET, struct sockaddr *, int *); int connect(SOCKET, const struct sockaddr *, int);
int send(SOCKET, const char *, int, int); int recv(SOCKET, char *, int, int);
int sendto(SOCKET, const char *, int, int, const struct sockaddr *, int); int recvfrom(SOCKET, char *, int, int, struct sockaddr *, int *);
int setsockopt(SOCKET, int, int, const char *, int); int getsockopt(SOCKET, int, int, char *, int *);
int getsockname(SOCKET, struct sockaddr *, int *); int getpeername(SOCKET, struct sockaddr *, int *);
int shutdown(SOCKET, int); int closesocket(SOCKET); int ioctlsocket(SOCKET, long, u_long *);
u_short htons(u_short); u_short ntohs(u_short); u_long htonl(u_long); u_long ntohl(u_long);
