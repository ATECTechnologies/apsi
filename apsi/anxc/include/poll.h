#pragma once
struct pollfd { int fd; short events, revents; };
typedef unsigned long nfds_t;
int poll(struct pollfd *, nfds_t, int);
#define POLLIN 1
#define POLLPRI 2
#define POLLOUT 4
#define POLLERR 8
#define POLLHUP 16
#define POLLNVAL 32
