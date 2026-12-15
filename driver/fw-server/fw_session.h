/*
 * Per-client RM session lifecycle, isolated GPU page tables, and resource cleanup.
 *
 * Pure C11 with zero OS-specific headers.
 */
#ifndef FW_SESSION_H
#define FW_SESSION_H

#include "fw_core.h"
#include "fw_proto.h"
#include "tlsf.h"

#include <stddef.h>
#include <stdint.h>

#define FW_MAX_CLIENTS FW_RM_MAX_CLIENTS
#define FW_DEFAULT_CLIENTS 4u

typedef struct {
  uint64_t      handle;
  tinynv_vmap_t vmap;
  uint64_t      bar1_off;
  int           cpu_vis;
  int           imported;   /* RM_CMD_SYSMEM_IMPORT: another card's buffer, not counted in sysmem_used */
} fw_res_alloc_t;

/* RM_CMD_VA_RESERVE: an address range with nothing behind it until RM_CMD_MEM_MAP puts memory there. */
typedef struct {
  uint64_t va;
  uint64_t size;
  uint32_t nmaps;   /* live mappings inside it: VA_FREE waits for none */
} fw_va_resv_t;

/* RM_CMD_MEM_MAP: part of a VRAM or sysmem handle at an address of a reservation. */
typedef struct {
  uint64_t va;
  uint64_t size;
  uint64_t handle;
  int      sysmem;
} fw_mem_map_t;

typedef struct {
  uint32_t      channel;
  uint32_t      object;
  uint32_t      token;
  uint32_t      entries;
  uint64_t      ring_va;
  uint64_t      ring_off;
  uint64_t      gpput_off;
  uint64_t      ramfc_paddr;
  uint64_t      mthdbuf_paddr;
  uint64_t      notifier_paddr;
  tinynv_vmap_t grctx[3];
  int           ngrctx;
} fw_chan_q_t;

typedef struct {
  fw_core_t      *core;
  uint32_t        session_seq;
  unsigned        slot;
  uint16_t        proto_ver;
  int             active;
  int             hello_done;
  int             bye_done;
  int             rm_wedged;
  uint64_t        next_res_handle;

  tinynv_tlsf_t  *va;
  uint64_t        root_pd;
  uint64_t       *pt_pages;
  size_t          npt_pages;
  size_t          cap_pt_pages;

  fw_res_alloc_t *vram_allocs;
  size_t          nvram_allocs;
  size_t          cap_vram_allocs;
  fw_res_alloc_t *sysmem_allocs;
  size_t          nsysmem_allocs;
  size_t          cap_sysmem_allocs;
  fw_va_resv_t   *va_resvs;         /* RM_CMD_VA_RESERVE ranges */
  size_t          nva_resvs;
  size_t          cap_va_resvs;
  fw_mem_map_t   *mem_maps;         /* RM_CMD_MEM_MAP mappings */
  size_t          nmem_maps;
  size_t          cap_mem_maps;
  uint64_t        vram_limit;      /* zero means global allocator capacity */
  uint64_t        bar_limit;
  uint64_t        vram_used;
  uint64_t        bar_used;
  uint64_t        sysmem_used;
  int             recv_fd;          /* fd that came with the current request (SCM_RIGHTS), or -1; the caller closes it */

  int             chan_open;
  uint32_t        chan_handle;
  uint32_t        boost_secs;
  int             boost_active;
  int             boost_err_logged;
  uint64_t        last_boost_ns;
  uint32_t        rm_client;
  uint32_t        rm_device;
  uint32_t        rm_subdevice;
  uint32_t        rm_virtmem;
  uint32_t        rm_vaspace;
  uint32_t        rm_group;
  uint32_t        rm_ctxshare;
  uint32_t        rm_copy_ctxshare;
  uint32_t        rm_debugger;
  tinynv_vmap_t   fifo_mem;
  fw_chan_q_t     comp_q;
  fw_chan_q_t     copy_q;
} fw_session_t;

/* Initialize a per-client session (allocates isolated VA TLSF + root_pd). */
int fw_session_begin(fw_core_t *core, uint32_t session_seq, fw_session_t *s);

/* Handle one TNRM request; fills resp, optional payload (up to resp_buf_cap), and optional send_fd_out. */
int fw_session_handle_req(fw_session_t *s, const fw_rm_req_t *req, const void *req_payload,
                          fw_rm_resp_t *resp, void *resp_payload, size_t resp_buf_cap, int *send_fd_out);

/* Clean up the session. Device recovery waits until all sessions have closed. */
int fw_session_cleanup(fw_session_t *s);

#endif /* FW_SESSION_H */
