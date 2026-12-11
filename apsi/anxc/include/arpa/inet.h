#pragma once
#include <netinet/in.h>
int inet_pton(int, const char *, void *); const char *inet_ntop(int, const void *, char *, socklen_t);
in_addr_t inet_addr(const char *); char *inet_ntoa(struct in_addr);
#define INET_ADDRSTRLEN 16
#define INET6_ADDRSTRLEN 46
