/*
 * Status client entry points for tinygpu-fw-server (`--status` / `status`).
 */
#ifndef FW_STATUS_H
#define FW_STATUS_H

#include <stddef.h>
#include <stdint.h>

/* `status`: display-only query against a tinygpu-fw-server socket. */
int fw_status_main(int argc, char **argv);

/* `set`: change the power mode and/or power limit of a running tinygpu-fw-server. */
int fw_set_main(int argc, char **argv);

/* Parse a power limit in watts ("300", "300W", "287.5") into milliwatts. Returns 0 on success. */
int fw_parse_watts(const char *s, uint32_t *mw_out);

/* A card attached to TinyGPUCompat, as the platform enumerates it. */
typedef struct {
  uint64_t    id;    /* IORegistry entry ID (the value --device-id takes) */
  const char *path;
} fw_hw_card_t;

/* `--list-cards`: print cardN, GPU, socket, ID and path for running workers and attached cards. */
int fw_status_list_cards(const char *base_sock, const fw_hw_card_t *hw, size_t n_hw);

/* Return 1 if a tinygpu-fw-server answers on sock_path (or sock_path.mon), 0 otherwise. */
int fw_status_probe_socket(const char *sock_path);

#endif /* FW_STATUS_H */
