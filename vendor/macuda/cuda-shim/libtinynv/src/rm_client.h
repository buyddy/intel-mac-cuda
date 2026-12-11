/*
 * RM client backend for tinygpu-fw-server ("TNRM" v1/v2).
 *
 * Used by tinynv.c and exec.c to connect to tinygpu-fw-server (/tmp/tinygpu-fw.sock).
 */
#ifndef TINYNV_RM_CLIENT_H
#define TINYNV_RM_CLIENT_H

#include "rm_proto.h"
#include "mmu.h"

#include <stddef.h>
#include <stdint.h>

typedef struct tinynv_rm_client {
  int fd;
  int has_hello;
  int chan_open;
  int broken;
  fw_rm_hello_resp_t info;
  fw_rm_mem_info_resp_t mem_info;
  fw_rm_chan_open_resp_t chan;
  fw_rm_poll_faults_resp_t last_fault;
  tinynv_queue_t compute_q;
  tinynv_queue_t copy_q;
} tinynv_rm_client_t;

/* Open/close RM session with tinygpu-fw-server. */
int tinynv_rm_client_open(const char *sock_path, tinynv_rm_client_t **out);
int tinynv_rm_client_open_monitor(const char *sock_path, tinynv_rm_client_t **out);
void tinynv_rm_client_close(tinynv_rm_client_t *c, int send_bye);

/* Open/close compute + copy channel group. */
int tinynv_rm_channel_open(tinynv_rm_client_t *c, uint32_t entries, uint32_t flags);
int tinynv_rm_channel_close(tinynv_rm_client_t *c);

/* Allocate/free VRAM or shared sysmem mapped into the session's GPU VA space. */
int tinynv_rm_vram_alloc(tinynv_rm_client_t *c, uint64_t size, uint64_t align,
                         int contig, int cpu_vis, int uncached, int zero, int map_va,
                         tinynv_vmap_t *out);
void tinynv_rm_vram_free(tinynv_rm_client_t *c, tinynv_vmap_t *m);

int tinynv_rm_sysmem_alloc(tinynv_rm_client_t *c, uint64_t size, int uncached, int zero, int map_va,
                           tinynv_vmap_t *out);
void tinynv_rm_sysmem_free(tinynv_rm_client_t *c, tinynv_vmap_t *m);
/* Share a sysmem buffer with another card: the owner's server hands its fd out again (export), and the other card's
 * server pins it and maps it into that session (import, freed with tinynv_rm_sysmem_free). The caller closes fd. */
int tinynv_rm_sysmem_export(tinynv_rm_client_t *c, const tinynv_vmap_t *m, int *fd_out);
int tinynv_rm_sysmem_import(tinynv_rm_client_t *c, int fd, uint64_t size, int uncached, tinynv_vmap_t *out);

/* Virtual memory management (FW_RM_CAP_VMM): an address range reserved with nothing behind it, and physical memory
 * from tinynv_rm_vram_alloc / tinynv_rm_sysmem_alloc with map_va = 0 mapped into it and out again. The server refuses
 * to free a handle or a reservation while anything of it is mapped. mem_unmap returns once the MMU invalidate is done;
 * the caller makes sure no work still uses the range. */
int tinynv_rm_has_vmm(const tinynv_rm_client_t *c);
int tinynv_rm_va_reserve(tinynv_rm_client_t *c, uint64_t size, uint64_t align, uint64_t *va_out, uint64_t *size_out);
int tinynv_rm_va_free(tinynv_rm_client_t *c, uint64_t va);
int tinynv_rm_mem_map(tinynv_rm_client_t *c, uint64_t va, uint64_t size, const tinynv_vmap_t *m, uint64_t offset,
                      int uncached);
int tinynv_rm_mem_unmap(tinynv_rm_client_t *c, uint64_t va, uint64_t size);
/* Free a handle made for mem_map. Unlike tinynv_rm_free_buffer it reports the server's answer: refused (nonzero, the
 * handle untouched and still valid) while any of it is mapped. A lost connection counts as freed (the server cleaned up). */
int tinynv_rm_vmm_free(tinynv_rm_client_t *c, tinynv_vmap_t *m);

/* Unified buffer allocation matching tinynv_mm_alloc_buffer semantics. */
int tinynv_rm_alloc_buffer(tinynv_rm_client_t *c, uint64_t size, int host, int cpu_access,
                           int uncached, int force_devmem, int zero, tinynv_vmap_t *out);
void tinynv_rm_free_buffer(tinynv_rm_client_t *c, tinynv_vmap_t *m);

/* Write to a CPU-visible VRAM allocation and submit a posted GPFIFO kick. */
int tinynv_rm_vram_write(tinynv_rm_client_t *c, uint64_t handle, uint64_t off, const void *src, size_t len);
int tinynv_rm_submit_kick(tinynv_rm_client_t *c, uint32_t q_sel, uint32_t gpput, uint32_t slot, uint64_t entry);

/* Queries. */
int tinynv_rm_mem_info(tinynv_rm_client_t *c, fw_rm_mem_info_resp_t *out);
int tinynv_rm_poll_faults(tinynv_rm_client_t *c, fw_rm_poll_faults_resp_t *out);
int tinynv_rm_sensors_read(tinynv_rm_client_t *c, fw_rm_sensors_resp_t *out);
int tinynv_rm_gsp_info(tinynv_rm_client_t *c, fw_rm_gsp_info_resp_t *out);

#endif /* TINYNV_RM_CLIENT_H */
