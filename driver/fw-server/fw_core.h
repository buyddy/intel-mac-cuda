/*
 * Portable firmware core for tinygpu-fw-server.
 *
 * Pure C11 with zero OS-specific headers. Bridges fw_plat_t to libtinynv's
 * tinynv_pci_t and owns the GPU boot, golden-context initialization,
 * WPR2 carveout check, sensors, idle stat_q polling, and clean unload.
 */
#ifndef FW_CORE_H
#define FW_CORE_H

#include "fw_plat.h"
#include "fw_proto.h"
#include "gpu.h"

typedef struct {
  fw_plat_t   *plat;
  tinynv_pci_t pci;
  tinynv_gpu_t gpu;
  int          opened;
  int          booted;
  int          sensors_logged;
  uint64_t     wpr2_lo;
  uint64_t     wpr2_hi;
  uint32_t     max_gpcs;
  uint32_t     max_tpc_per_gpc;
  uint32_t     max_sm_per_tpc;
  uint32_t     max_warps_per_sm;
  uint32_t     sm_version;
  uint32_t     reset_count;
  uint32_t     boot_count;
  uint32_t     max_clients;
  uint32_t     active_sessions;
  uint32_t     session_slots;
  uint64_t     client_vram_limit;
  uint64_t     client_dma_limit;      /* pinned host memory per session when max_clients > 1; 0 = 512 MiB */
  int          recovery_pending;
  int          power_mode;            /* FW_RM_POWER_MODE_DEFAULT / LIMIT / LOCK */
  int          power_explicit;        /* 1 if --power was explicitly configured at startup */
  uint32_t     power_ctrl_input;      /* last RATED_TDP_GET_CONTROL input for GLOBAL client */
  uint32_t     power_status_output;   /* last RATED_TDP_GET_STATUS arbitrated output */
  uint32_t     power_status_vpstate;  /* last RATED_TDP_GET_STATUS outputVPstate */
  int          power_readback_valid;  /* bit 0: GET_CONTROL valid, bit 1: GET_STATUS valid */
  uint32_t     power_limit_mw;        /* requested board power limit in mW, 0 = firmware default */
  uint32_t     power_limit_default_mw; /* board limits read from firmware at boot, 0 = unknown */
  uint32_t     power_limit_min_mw;
  uint32_t     power_limit_max_mw;
} fw_core_t;

/* Boot GPU, GSP-RM, golden context, WPR2 check, bar_vis pool, and sensors over an opened plat. */
int fw_core_boot(fw_core_t *core, fw_plat_t *plat);

/* Periodic idle tick: restore PCI decode if needed, drain stat_q, log sensors once. */
void fw_core_idle_tick(fw_core_t *core);

/* Recover from a wedged GPU/MMU state via cold reset + GSP-RM reboot. */
int fw_core_recover(fw_core_t *core);

/* Submit a GPFIFO entry + GPPut update (if ring in BAR1) + local BAR1 fence + BAR0 doorbell. */
void fw_core_channel_kick(fw_core_t *core, uint64_t fifo_paddr, uint64_t ring_off, uint64_t gpput_off,
                          uint32_t gpput, uint32_t slot, uint64_t entry, int write_entry, uint32_t token);

/* Unload GSP-RM cleanly (verify WPR2 == 0), quiesce bus mastering, and free resources. */
int fw_core_shutdown(fw_core_t *core);

/* Extract the exportable POSIX shm/memfd descriptor from a tinynv_dma_t, or -1. */
int fw_core_dma_export_fd(const tinynv_dma_t *dma);
/* Pin another process's shared host buffer (fd, size bytes) for this card: 0, or a FW_RM_ERR_* code. Freed through
 * the device's dma_free like any other DMA buffer, which leaves the memory as it is. */
int fw_core_dma_import(fw_core_t *core, int fd, size_t size, tinynv_dma_t *out);

/* Query DMA pool stats from platform ops. */
void fw_core_dma_stats(fw_core_t *core, size_t *total_slots, size_t *in_use_slots, size_t *pinned_bytes);

/* Map an NV_STATUS code returned by GSP-RM to a TNRM FW_RM_ERR_* constant. */
int fw_rm_status_to_tnrm(uint32_t rm_st);

/* Map between FW_RM_POWER_MODE_* and RATED_TDP action / human name. */
const char *fw_power_mode_name(int mode);
int fw_rated_tdp_action_to_mode(uint32_t action);

/* Format human-readable power mode status text into buf (always NUL-terminated). */
void fw_core_power_mode_text(const fw_core_t *core, char *buf, size_t cap);

/* Apply rated-TDP power mode (FW_RM_POWER_MODE_*); succeeds when SET_CONTROL succeeds. */
int fw_core_power_set(fw_core_t *core, int mode, uint32_t *ctrl_input_out, uint32_t *status_output_out);

/* Set the board power limit in milliwatts (0 restores the firmware default). */
int fw_core_power_limit_set(fw_core_t *core, uint32_t mw);

/* Apply configured/persisted startup power mode and power limit after GSP boot (logs if unconfirmed). */
int fw_core_apply_startup_power(fw_core_t *core);

/* Read back RATED_TDP GET_CONTROL / GET_STATUS without modifying the setting. */
int fw_core_power_readback(fw_core_t *core, uint32_t *ctrl_input_out, uint32_t *status_output_out);

/* Populate TNRM query responses from core + RUSD sensor state (shared by session & monitor socket). */
int fw_core_fill_hello(const fw_core_t *core, uint32_t session_seq, fw_rm_hello_resp_t *hr);
int fw_core_fill_mem_info(fw_core_t *core, fw_rm_mem_info_resp_t *mi);
int fw_core_fill_gsp_info(fw_core_t *core, fw_rm_gsp_info_resp_t *gi);
int fw_core_fill_sensors(fw_core_t *core, fw_rm_sensors_resp_t *sr);
int fw_core_fill_power_get(fw_core_t *core, fw_rm_power_get_resp_t *pg);
int fw_core_fill_power_limits(fw_core_t *core, fw_rm_power_limits_resp_t *pl);

#endif /* FW_CORE_H */
