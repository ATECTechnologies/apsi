#pragma once
#include <winsock2.h>
struct in6_addr { union { u_char Byte[16]; u_short Word[8]; } u; };
#define s6_addr u.Byte
struct sockaddr_in6 { ADDRESS_FAMILY sin6_family; u_short sin6_port; u_long sin6_flowinfo; struct in6_addr sin6_addr;
                      u_long sin6_scope_id; };
typedef struct addrinfo { int ai_flags, ai_family, ai_socktype, ai_protocol; size_t ai_addrlen; char *ai_canonname;
                          struct sockaddr *ai_addr; struct addrinfo *ai_next; } ADDRINFOA, *PADDRINFOA;
#define AI_PASSIVE 1
#define AI_CANONNAME 2
#define AI_NUMERICHOST 4
#define AI_NUMERICSERV 8
#define NI_NUMERICHOST 2
#define NI_NUMERICSERV 8
#define NI_MAXHOST 1025
#define NI_MAXSERV 32
#define INET_ADDRSTRLEN 22
#define INET6_ADDRSTRLEN 65
int getaddrinfo(const char *, const char *, const struct addrinfo *, struct addrinfo **); void freeaddrinfo(struct addrinfo *);
int getnameinfo(const struct sockaddr *, socklen_t, char *, DWORD, char *, DWORD, int);
const char *inet_ntop(int, const void *, char *, size_t); int inet_pton(int, const char *, void *);
