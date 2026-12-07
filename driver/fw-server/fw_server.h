#ifndef FW_SERVER_H
#define FW_SERVER_H

#include "fw_ioreg.h"

/* Firmware server release version, independent of the kext version. */
#define FW_SERVER_VERSION "1.4.2"

/* Service already-open listeners on a booted core. The caller owns the listeners. */
int fw_server_run(fw_core_t *core, int server_fd, int mon_fd, fw_ioreg_pub_t *ioreg_pub);

#endif
