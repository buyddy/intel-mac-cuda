/*
 * Optional IORegistry telemetry publisher for tinygpu-fw-server.
 *
 * Pure C11 interface (no OS-specific headers). Collects live GPU identity,
 * VRAM, power/thermal/clock telemetry, and client-connected status from
 * fw_core_t and hands it to the platform publisher (macOS IOKit on
 * tinygpu-fw-server; no-op stub on tinygpu-fw-server-stub / non-macOS).
 */
#ifndef FW_IOREG_H
#define FW_IOREG_H

#include "fw_core.h"

#include <stdint.h>

typedef struct {
  char     chip_name[16];
  char     gpu_name[48];
  char     fw_ver[32];
  uint32_t chip_id;
  uint32_t sm_ver;
  uint64_t vram_total_bytes;
  uint64_t vram_used_bytes;
  uint64_t vram_free_bytes;
  uint64_t bar_vis_total_bytes;
  uint64_t bar_vis_free_bytes;
  uint64_t dma_pinned_bytes;
  uint32_t dma_slots_in_use;
  uint32_t dma_slots_total;
  uint32_t boot_count;
  uint32_t reset_count;
  uint32_t session_seq;
  int      client_connected;
  int      shutting_down;
  int      have_power_mode;
  uint32_t power_mode;
  uint32_t power_readback_mode;
  uint32_t power_flags;
  char     power_mode_text[96];
  fw_rm_sensors_resp_t sensors;
} fw_ioreg_snapshot_t;

typedef struct fw_ioreg_pub fw_ioreg_pub_t;

/* Collect a telemetry snapshot from booted fw_core_t state (returns 0 on success). */
int fw_ioreg_collect(fw_core_t *core, int client_connected, uint32_t session_seq,
                     int shutting_down, fw_ioreg_snapshot_t *out);

/* Open the ioreg publisher; returns NULL if disabled or unavailable (non-fatal). */
fw_ioreg_pub_t *fw_ioreg_pub_open(const fw_plat_t *plat, int enabled);

/* Publish snapshot to IORegistry; harmlessly disables itself if kext lacks support. */
void fw_ioreg_pub_update(fw_ioreg_pub_t *pub, const fw_ioreg_snapshot_t *snap);

/* Close the publisher (triggers kext cleanup of published keys) and free state. */
void fw_ioreg_pub_close(fw_ioreg_pub_t *pub);

/* Return 1 if publishing is currently active, 0 otherwise. */
int fw_ioreg_pub_active(const fw_ioreg_pub_t *pub);

#endif /* FW_IOREG_H */
