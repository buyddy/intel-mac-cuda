/*
 * Status client entry points for tinygpu-fw-server (`--status` / `status`).
 */
#ifndef FW_STATUS_H
#define FW_STATUS_H

/* Run status / power query or set against tinygpu-fw-server socket. */
int fw_status_main(int argc, char **argv);

/* Return 1 if a tinygpu-fw-server answers on sock_path (or sock_path.mon), 0 otherwise. */
int fw_status_probe_socket(const char *sock_path);

#endif /* FW_STATUS_H */
