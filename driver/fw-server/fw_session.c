/*
 * Per-client RM session lifecycle, isolated GPU page tables, and death cleanup.
 */
#include "fw_session.h"
#include "internal.h"
#include "nv_regs.h"
#include "nv_structs.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FW_NOTIFIER_BYTES     0x1000ull
#define FW_QUIESCE_MS         2500.0
#define FW_DEFAULT_BOOST_SECS 3u
#define FW_BAR_CHANNEL_RESERVE (4ull << 20)
#define FW_DMA_POOL_SLOTS      512u
#define FW_DMA_RESERVED_SLOTS  16u /* leave room for the server's own firmware DMA */
#define FW_DMA_MIN_BYTES       0x4000u
#define FW_CLIENT_DMA_BYTES   (1024ull << 20) /* default; --client-dma-mib sets it (CUDA mapped/registered host memory) */
static uint64_t session_dma_limit(const fw_session_t *s) {
  return s->core->client_dma_limit ? s->core->client_dma_limit : FW_CLIENT_DMA_BYTES;
}
#define FW_BOOST_REFRESH_NS   1000000000ULL /* refresh finite boost at most once per 1 s */
#define FW_BOOST_FAST_NS       500000000ULL /* 0.5 s throttle when TINYNV_BOOST_SECS=1 */

#ifndef TINYNV_PERF_BOOST_CMD_CLEAR
#define TINYNV_PERF_BOOST_CMD_CLEAR 0u
#endif
#ifndef TINYNV_PERF_BOOST_DURATION_MAX
#define TINYNV_PERF_BOOST_DURATION_MAX 3600u
#endif

static uint64_t session_now_ns(const fw_session_t *s) {
  if (s && s->core && s->core->plat && s->core->plat->ops && s->core->plat->ops->now_ns) {
    return s->core->plat->ops->now_ns();
  }
  return 0;
}

static uint32_t parse_boost_secs(const fw_plat_t *plat) {
  const char *e = getenv("TINYNV_BOOST_SECS");
  if (!e || !*e) return FW_DEFAULT_BOOST_SECS;
  char *end = NULL;
  errno = 0;
  unsigned long val = strtoul(e, &end, 10);
  if (errno != 0 || end == e || *end != '\0' || e[0] == '-') {
    fw_plat_log(plat, FW_LOG_WARN, "invalid TINYNV_BOOST_SECS='%s'; using default %u s",
                e, FW_DEFAULT_BOOST_SECS);
    return FW_DEFAULT_BOOST_SECS;
  }
  if (val == 0) return 0;
  if (val >= TINYNV_PERF_BOOST_DURATION_MAX) return TINYNV_PERF_BOOST_DURATION_MAX - 1u;
  return (uint32_t)val;
}

static int session_apply_boost(fw_session_t *s, uint32_t cmd, uint32_t duration, uint32_t *rm_st_out) {
  tinynv_perf_boost_t boost;
  memset(&boost, 0, sizeof(boost));
  boost.duration = duration;
  boost.flags = (TINYNV_PERF_BOOST_CUDA_YES << 4) |
                (TINYNV_PERF_BOOST_CUDA_PRIORITY_HIGH << 6) |
                cmd;
  uint32_t rm_st = 0;
  int rc = tinynv_gsp_rm_control_as(&s->core->gpu, s->rm_client, s->rm_subdevice,
                                    TINYNV_CTRL_CMD_PERF_BOOST, &boost, sizeof(boost), &rm_st);
  if (rm_st_out) *rm_st_out = rm_st;
  return rc;
}

static int session_refresh_boost(fw_session_t *s, int initial) {
  if (!s || s->boost_secs == 0 || !s->rm_client || !s->rm_subdevice || s->rm_wedged) return 0;

  uint64_t now_ns = session_now_ns(s);
  uint64_t interval_ns = (s->boost_secs <= 1u) ? FW_BOOST_FAST_NS : FW_BOOST_REFRESH_NS;
  if (!initial && s->boost_active && now_ns >= s->last_boost_ns &&
      (now_ns - s->last_boost_ns) < interval_ns) {
    return 0;
  }

  uint32_t rm_st = 0;
  if (session_apply_boost(s, TINYNV_PERF_BOOST_CMD_BOOST_TO_MAX, s->boost_secs, &rm_st)) {
    if (initial) return FW_RM_ERR_IO;
    if (!s->boost_err_logged) {
      fw_plat_log(s->core->plat, FW_LOG_WARN, "PERF_BOOST refresh RPC failed on subdevice %#x", s->rm_subdevice);
      s->boost_err_logged = 1;
    }
    return 0;
  }
  if (rm_st != 0 && !s->boost_err_logged) {
    fw_plat_log(s->core->plat, FW_LOG_WARN,
                "PERF_BOOST(duration=%u) returned rm_status=%#x on subdevice %#x",
                s->boost_secs, rm_st, s->rm_subdevice);
    s->boost_err_logged = 1;
  }

  s->boost_active = 1;
  s->last_boost_ns = now_ns;
  return 0;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return a ? ((v + a - 1u) / a) * a : v;
}

static void session_on_pt_alloc(void *ctx, uint64_t root, uint64_t pt_paddr) {
  fw_session_t *s = (fw_session_t *)ctx;
  if (!s || root != s->root_pd) return;
  if (s->npt_pages == s->cap_pt_pages) {
    size_t ncap = s->cap_pt_pages ? s->cap_pt_pages * 2 : 64;
    uint64_t *np = realloc(s->pt_pages, ncap * sizeof(*np));
    if (!np) return;
    s->pt_pages = np;
    s->cap_pt_pages = ncap;
  }
  s->pt_pages[s->npt_pages++] = pt_paddr;
}

static int append_res(fw_res_alloc_t **arr, size_t *n, size_t *cap, const fw_res_alloc_t *item) {
  if (*n == *cap) {
    size_t ncap = *cap ? (*cap * 2) : 32;
    fw_res_alloc_t *na = realloc(*arr, ncap * sizeof(*na));
    if (!na) return -ENOMEM;
    *arr = na;
    *cap = ncap;
  }
  (*arr)[(*n)++] = *item;
  return 0;
}

static ssize_t find_res(const fw_res_alloc_t *arr, size_t n, uint64_t handle) {
  for (size_t i = 0; i < n; i++) {
    if (arr[i].handle == handle) return (ssize_t)i;
  }
  return -1;
}

static void free_session_mapping(fw_session_t *s, tinynv_vmap_t *map) {
  tinynv_mm_t *mm = &s->core->gpu.mm;
  if (mm->wedged || s->rm_wedged) {
    /* Keep the physical backing quarantined until device recovery. */
    free(map->ranges);
    memset(map, 0, sizeof(*map));
    return;
  }
  tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, map);
}

/* Map host pages another card's server allocated (already pinned for this card by fw_core_dma_import) into the
 * session's address space. On failure the import is released. */
static int map_imported(tinynv_mm_t *mm, uint64_t root, tinynv_tlsf_t *va_alloc, tinynv_dma_t *dma, int uncached,
                        tinynv_vmap_t *out) {
  memset(out, 0, sizeof(*out));
  out->dma = *dma;
  out->in_sysmem = 1;
  out->size = (uint64_t)dma->npages * TINYNV_MAP_PAGE;
  out->nranges = (int)dma->npages;
  if (!dma->npages || !(out->ranges = calloc(dma->npages, sizeof(*out->ranges)))) {
    mm->dev->pci->dma_free(mm->dev->pci, &out->dma);
    memset(out, 0, sizeof(*out));
    return tinynv_fail("out of memory for imported sysmem ranges");
  }
  for (size_t i = 0; i < dma->npages; i++)
    out->ranges[i] = (tinynv_paddr_range_t){.paddr = dma->pages[i], .size = TINYNV_MAP_PAGE};
  uint64_t va = tinynv_mm_alloc_va_from(mm, va_alloc, out->size, TINYNV_MAP_PAGE);
  if (va == TINYNV_BAD_ADDR) {
    free(out->ranges);
    mm->dev->pci->dma_free(mm->dev->pci, &out->dma);
    memset(out, 0, sizeof(*out));
    return -1;
  }
  out->va = va;
  uint32_t pte_flags = TINYNV_PTE_SYSMEM | (uncached ? TINYNV_PTE_UNCACHED : 0);
  if (tinynv_mm_map_range(mm, root, va, out->size, out->ranges, out->nranges, pte_flags)) {
    tinynv_va_ledger_free(va, out->size);
    tinynv_tlsf_release(va_alloc, va);
    free(out->ranges);
    mm->dev->pci->dma_free(mm->dev->pci, &out->dma);
    memset(out, 0, sizeof(*out));
    return -1;
  }
  return 0;
}

/* ---- virtual memory management (FW_RM_CAP_VMM) ----
 *
 * A reservation is a range of the session's own address space (its TLSF): nothing else of this session or any other is
 * ever placed in it, so the only entries its page tables can hold are this session's MEM_MAP mappings, which the
 * session tracks. That is what lets MEM_MAP clear a range it failed to finish mapping without touching anyone's memory.
 * The limits bound what one client can make the server hold in its own heap. */
#define FW_VMM_MAX_RESVS 65536u
#define FW_VMM_MAX_MAPS  (1u << 20)

static int grow_array(void **arr, size_t *cap, size_t n, size_t elem) {
  if (n < *cap) return 0;
  size_t ncap = *cap ? *cap * 2 : 32;
  void *na = realloc(*arr, ncap * elem);
  if (!na) return -ENOMEM;
  *arr = na;
  *cap = ncap;
  return 0;
}

/* The reservation that holds all of [va, va + size), or -1. */
static ssize_t find_resv(const fw_session_t *s, uint64_t va, uint64_t size) {
  for (size_t i = 0; i < s->nva_resvs; i++) {
    const fw_va_resv_t *r = &s->va_resvs[i];
    if (va >= r->va && va - r->va < r->size && size <= r->size - (va - r->va)) return (ssize_t)i;
  }
  return -1;
}

static int handle_is_mapped(const fw_session_t *s, uint64_t handle, int sysmem) {
  for (size_t i = 0; i < s->nmem_maps; i++)
    if (s->mem_maps[i].handle == handle && s->mem_maps[i].sysmem == sysmem) return 1;
  return 0;
}

/* The physical pieces of a handle that [off, off + size) covers, cut to exactly that span. */
static int slice_ranges(const tinynv_vmap_t *m, uint64_t off, uint64_t size, tinynv_paddr_range_t **out, int *nout) {
  *out = NULL;
  *nout = 0;
  tinynv_paddr_range_t *r = calloc((size_t)(m->nranges ? m->nranges : 1), sizeof(*r));
  if (!r) return -ENOMEM;
  uint64_t pos = 0, end = off + size;
  int n = 0;
  for (int i = 0; i < m->nranges && pos < end; i++) {
    uint64_t lo = pos, hi = pos + m->ranges[i].size;
    pos = hi;
    if (hi <= off) continue;
    uint64_t a = lo > off ? lo : off, b = hi < end ? hi : end;
    r[n++] = (tinynv_paddr_range_t){.paddr = m->ranges[i].paddr + (a - lo), .size = b - a};
  }
  *out = r;
  *nout = n;
  return 0;
}

/* Clear a mapping's entries and wait for the MMU to drop them. A failure means the card may still reach the memory, so
 * the MMU is marked wedged (as tinynv_mm_vmap_free_as does): nothing is handed out again until recovery. */
static int unmap_mem_map(fw_session_t *s, uint64_t va, uint64_t size) {
  tinynv_mm_t *mm = &s->core->gpu.mm;
  if (mm->wedged || s->rm_wedged) return -1;
  if (tinynv_mm_unmap_range(mm, s->root_pd, va, size)) {
    mm->wedged = 1;
    return -1;
  }
  return 0;
}

static void free_one_queue_mem(fw_session_t *s, fw_chan_q_t *q) {
  tinynv_mm_t *mm = &s->core->gpu.mm;
  for (int i = 0; i < q->ngrctx; i++) {
    free_session_mapping(s, &q->grctx[i]);
  }
  if (!mm->wedged && !s->rm_wedged) {
    if (q->ramfc_paddr) tinynv_mm_pfree(mm, q->ramfc_paddr);
    if (q->mthdbuf_paddr) tinynv_mm_pfree(mm, q->mthdbuf_paddr);
    if (q->notifier_paddr) tinynv_mm_pfree(mm, q->notifier_paddr);
  }
  memset(q, 0, sizeof(*q));
}

static void free_rm_object_checked(fw_session_t *s, uint32_t parent, uint32_t obj, const char *name) {
  if (!obj || s->rm_wedged) return;
  uint32_t rm_st = 0;
  if (tinynv_gsp_rm_free(&s->core->gpu, s->rm_client, parent, obj, &rm_st)) {
    fw_plat_log(s->core->plat, FW_LOG_ERR, "RM FREE RPC failed for %s (%#x)", name, obj);
    s->rm_wedged = 1;
  } else if (rm_st != 0) {
    fw_plat_log(s->core->plat, FW_LOG_WARN, "RM FREE %s (%#x) returned status %#x", name, obj, rm_st);
    if (fw_rm_status_to_tnrm(rm_st) != FW_RM_ERR_NOENT) s->rm_wedged = 1;
  }
}

static void wait_queue_idle(fw_session_t *s, const fw_chan_q_t *q, const char *name) {
  if (!q->channel || !s->fifo_mem.nranges) return;
  tinynv_gpu_t *g = &s->core->gpu;
  uint64_t base = s->fifo_mem.ranges[0].paddr;
  uint64_t gpget_off = q->ring_off + (uint64_t)q->entries * 8u + TINYNV_GPFIFO_GPGET_OFF;
  uint64_t t0 = s->core->plat->ops->now_ns();
  for (;;) {
    uint32_t put = nv_rd32(&g->dev.vram, base + q->gpput_off);
    uint32_t get = nv_rd32(&g->dev.vram, base + gpget_off);
    if (get == put) return;
    double elapsed_ms = (double)(s->core->plat->ops->now_ns() - t0) / 1e6;
    if (elapsed_ms >= FW_QUIESCE_MS) {
      fw_plat_log(s->core->plat, FW_LOG_WARN,
                  "%s channel %#x quiesce timed out (GPGet=%u GPPut=%u after %.0f ms)",
                  name, q->channel, get, put, elapsed_ms);
      return;
    }
    (void)tinynv_gsp_poll(g);
    s->core->plat->ops->sleep_us(1000);
  }
}

static int channel_close_internal(fw_session_t *s, int running) {
  tinynv_gpu_t *g = &s->core->gpu;

  if (running && s->rm_group) {
    tinynv_gpfifo_schedule_t sched = {.bEnable = 0, .bSkipSubmit = 0};
    uint32_t rm_st = 0;
    if (tinynv_gsp_rm_control_as(g, s->rm_client, s->rm_group, TINYNV_CTRL_CMD_GPFIFO_SCHEDULE,
                                 &sched, sizeof(sched), &rm_st)) {
      fw_plat_log(s->core->plat, FW_LOG_WARN, "GPFIFO_SCHEDULE(disable) RPC failed on group %#x", s->rm_group);
      s->rm_wedged = 1;
    }
    wait_queue_idle(s, &s->comp_q, "compute");
    wait_queue_idle(s, &s->copy_q, "copy");
  }

  /* Bottom-up RM object free (children before parents). */
  if (s->rm_client) {
    free_rm_object_checked(s, s->rm_device, s->rm_debugger, "debugger");
    s->rm_debugger = 0;

    free_rm_object_checked(s, s->comp_q.channel, s->comp_q.object, "compute_obj");
    s->comp_q.object = 0;
    free_rm_object_checked(s, s->copy_q.channel, s->copy_q.object, "copy_obj");
    s->copy_q.object = 0;

    free_rm_object_checked(s, s->rm_group, s->comp_q.channel, "compute_chan");
    s->comp_q.channel = 0;
    free_rm_object_checked(s, s->rm_group, s->copy_q.channel, "copy_chan");
    s->copy_q.channel = 0;

    free_rm_object_checked(s, s->rm_group, s->rm_copy_ctxshare, "copy_ctxshare");
    s->rm_copy_ctxshare = 0;
    free_rm_object_checked(s, s->rm_group, s->rm_ctxshare, "ctxshare");
    s->rm_ctxshare = 0;

    free_rm_object_checked(s, s->rm_device, s->rm_group, "channel_group");
    s->rm_group = 0;

    if (s->rm_vaspace) {
      if (!s->rm_wedged &&
          tinynv_gsp_unset_page_directory(g, s->rm_client, s->rm_device, s->rm_vaspace)) {
        fw_plat_log(s->core->plat, FW_LOG_WARN, "UNSET_PAGE_DIRECTORY RPC failed for vaspace %#x", s->rm_vaspace);
        s->rm_wedged = 1;
      }
      free_rm_object_checked(s, s->rm_device, s->rm_vaspace, "vaspace");
      s->rm_vaspace = 0;
    }

    free_rm_object_checked(s, s->rm_device, s->rm_virtmem, "virtmem");
    s->rm_virtmem = 0;
    if (s->boost_active && s->rm_subdevice && !s->rm_wedged) {
      uint32_t rm_st = 0;
      if (session_apply_boost(s, TINYNV_PERF_BOOST_CMD_CLEAR, 0u, &rm_st)) {
        fw_plat_log(s->core->plat, FW_LOG_WARN, "PERF_BOOST(CLEAR) RPC failed on subdevice %#x", s->rm_subdevice);
        s->rm_wedged = 1;
      } else if (rm_st != 0) {
        fw_plat_log(s->core->plat, FW_LOG_WARN, "PERF_BOOST(CLEAR) returned rm_status=%#x", rm_st);
      }
      s->boost_active = 0;
    }
    free_rm_object_checked(s, s->rm_device, s->rm_subdevice, "subdevice");
    s->rm_subdevice = 0;
    free_rm_object_checked(s, s->rm_client, s->rm_device, "device");
    s->rm_device = 0;
    free_rm_object_checked(s, 0, s->rm_client, "client");
    s->rm_client = 0;
  }

  /* Unmap and free channel backing VRAM (grctx in pa, fifo_mem/ramfc/mthdbuf/notifier in bar_vis). */
  free_one_queue_mem(s, &s->comp_q);
  free_one_queue_mem(s, &s->copy_q);
  free_session_mapping(s, &s->fifo_mem);

  s->chan_open = 0;
  s->chan_handle = 0;
  return g->mm.wedged || s->rm_wedged ? FW_RM_ERR_IO : 0;
}

static int map_rm_status(uint32_t rm_st) {
  return fw_rm_status_to_tnrm(rm_st);
}

static int map_err_to_tnrm(int rc) {
  if (rc == 0) return FW_RM_OK;
  if (rc < 0 && rc >= FW_RM_ERR_STATE) return rc;
  switch (rc) {
  case -EINVAL:    return FW_RM_ERR_INVALID;
  case -ENOMEM:    return FW_RM_ERR_NOMEM;
  case -ENOENT:    return FW_RM_ERR_NOENT;
  case -EBUSY:     return FW_RM_ERR_BUSY;
  case -EACCES:    return FW_RM_ERR_ACCESS;
  case -ENOTSUP:
  case -ENOSYS:    return FW_RM_ERR_UNSUPPORTED;
  case -ENOBUFS:   return FW_RM_ERR_NOBUFS;
  case -ENODATA:   return FW_RM_ERR_NODATA;
  case -EOVERFLOW: return FW_RM_ERR_OVERFLOW;
  case -ETIMEDOUT: return FW_RM_ERR_TIMEOUT;
  case -EPROTO:    return FW_RM_ERR_PROTO;
  default:         return FW_RM_ERR_IO;
  }
}

static uint32_t map_event_kind(uint32_t err_fn) {
  if (err_fn == 0) return FW_RM_EVENT_NONE;
  if (err_fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED) return FW_RM_EVENT_MMU_FAULT;
  if (err_fn == TINYNV_MSG_EVENT_OS_ERROR_LOG) return FW_RM_EVENT_ERROR_LOG;
  return FW_RM_EVENT_OTHER;
}

static uint32_t map_fault_type(uint32_t t) {
  switch (t) {
  case TINYNV_PFAULT_TYPE_PDE:                  return FW_RM_FAULT_TYPE_PDE;
  case TINYNV_PFAULT_TYPE_PDE_SIZE:             return FW_RM_FAULT_TYPE_PDE_SIZE;
  case TINYNV_PFAULT_TYPE_PTE:                  return FW_RM_FAULT_TYPE_PTE;
  case TINYNV_PFAULT_TYPE_VA_LIMIT_VIOLATION:   return FW_RM_FAULT_TYPE_VA_LIMIT_VIOLATION;
  case TINYNV_PFAULT_TYPE_UNBOUND_INST_BLOCK:   return FW_RM_FAULT_TYPE_UNBOUND_INST_BLOCK;
  case TINYNV_PFAULT_TYPE_PRIV_VIOLATION:       return FW_RM_FAULT_TYPE_PRIV_VIOLATION;
  case TINYNV_PFAULT_TYPE_RO_VIOLATION:         return FW_RM_FAULT_TYPE_RO_VIOLATION;
  case TINYNV_PFAULT_TYPE_WO_VIOLATION:         return FW_RM_FAULT_TYPE_WO_VIOLATION;
  case TINYNV_PFAULT_TYPE_PITCH_MASK_VIOLATION: return FW_RM_FAULT_TYPE_PITCH_MASK_VIOLATION;
  case TINYNV_PFAULT_TYPE_WORK_CREATION:        return FW_RM_FAULT_TYPE_WORK_CREATION;
  case TINYNV_PFAULT_TYPE_UNSUPPORTED_APERTURE: return FW_RM_FAULT_TYPE_UNSUPPORTED_APERTURE;
  case TINYNV_PFAULT_TYPE_CC_VIOLATION:         return FW_RM_FAULT_TYPE_CC_VIOLATION;
  case TINYNV_PFAULT_TYPE_UNSUPPORTED_KIND:     return FW_RM_FAULT_TYPE_UNSUPPORTED_KIND;
  case TINYNV_PFAULT_TYPE_REGION_VIOLATION:     return FW_RM_FAULT_TYPE_REGION_VIOLATION;
  case TINYNV_PFAULT_TYPE_POISONED:             return FW_RM_FAULT_TYPE_POISONED;
  case TINYNV_PFAULT_TYPE_ATOMIC_VIOLATION:     return FW_RM_FAULT_TYPE_ATOMIC_VIOLATION;
  default:                                      return FW_RM_FAULT_TYPE_UNKNOWN;
  }
}

static uint32_t map_fault_access(uint32_t a) {
  switch (a) {
  case TINYNV_PFAULT_ACCESS_READ:          return FW_RM_FAULT_ACCESS_READ;
  case TINYNV_PFAULT_ACCESS_WRITE:         return FW_RM_FAULT_ACCESS_WRITE;
  case TINYNV_PFAULT_ACCESS_ATOMIC:        return FW_RM_FAULT_ACCESS_ATOMIC;
  case TINYNV_PFAULT_ACCESS_PREFETCH:      return FW_RM_FAULT_ACCESS_PREFETCH;
  case TINYNV_PFAULT_ACCESS_ATOMIC_WEAK:   return FW_RM_FAULT_ACCESS_ATOMIC_WEAK;
  case TINYNV_PFAULT_ACCESS_PHYS_READ:     return FW_RM_FAULT_ACCESS_PHYS_READ;
  case TINYNV_PFAULT_ACCESS_PHYS_WRITE:    return FW_RM_FAULT_ACCESS_PHYS_WRITE;
  case TINYNV_PFAULT_ACCESS_PHYS_ATOMIC:   return FW_RM_FAULT_ACCESS_PHYS_ATOMIC;
  case TINYNV_PFAULT_ACCESS_PHYS_PREFETCH: return FW_RM_FAULT_ACCESS_PHYS_PREFETCH;
  default:                                 return FW_RM_FAULT_ACCESS_UNKNOWN;
  }
}

static int open_one_queue(fw_session_t *s, fw_chan_q_t *q, uint64_t offset, uint32_t entries,
                          int compute, uint32_t ctxshare) {
  tinynv_gpu_t *g = &s->core->gpu;
  uint32_t cl = s->rm_client;

  uint64_t notifier_paddr = tinynv_mm_palloc(&g->mm, FW_NOTIFIER_BYTES, 0x1000, 1, TINYNV_REGION_BAR_VIS);
  if (notifier_paddr == TINYNV_BAD_ADDR) return FW_RM_ERR_NOMEM;
  if (notifier_paddr > 0xffffffffull) {
    tinynv_mm_pfree(&g->mm, notifier_paddr);
    return FW_RM_ERR_OVERFLOW;
  }
  q->notifier_paddr = notifier_paddr;
  q->entries = entries;
  q->ring_off = offset;
  q->ring_va = s->fifo_mem.va + offset;
  q->gpput_off = offset + (uint64_t)entries * 8u + TINYNV_GPFIFO_GPPUT_OFF;

  tinynv_gpfifo_alloc_t p;
  memset(&p, 0, sizeof(p));
  p.gpFifoOffset = q->ring_va;
  p.gpFifoEntries = entries;
  p.flags |= (1u << 27); /* NVOS04_FLAGS_CHANNEL_PBDMA_ACQUIRE_TIMEOUT = TRUE */
  p.hObjectError = (uint32_t)notifier_paddr;
  p.hObjectBuffer = (uint32_t)s->fifo_mem.ranges[0].paddr;
  p.hUserdMemory[0] = (uint32_t)s->fifo_mem.ranges[0].paddr;
  p.userdOffset[0] = (uint64_t)entries * 8u + offset;
  p.hContextShare = ctxshare;

  if (tinynv_gsp_fill_channel_state_phys(g, cl, &p, &q->ramfc_paddr, &q->mthdbuf_paddr)) return FW_RM_ERR_NOMEM;

  uint32_t rm_st = 0;
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_group, 0, g->dev.class_gpfifo, &p, sizeof(p), &q->channel, &rm_st)) {
    return FW_RM_ERR_IO;
  }
  if (rm_st != 0) {
    tinynv_fail("channel alloc rejected (rm_status=%#x)", rm_st);
    return map_rm_status(rm_st);
  }

  if (compute) {
    if (tinynv_gsp_rm_alloc_as(g, cl, q->channel, 0, g->dev.class_compute, NULL, 0, &q->object, &rm_st)) {
      return FW_RM_ERR_IO;
    }
    if (rm_st != 0) {
      tinynv_fail("compute object alloc rejected (rm_status=%#x)", rm_st);
      return map_rm_status(rm_st);
    }
    const uint64_t sizes[3] = {g->gsp.gr_size, g->gsp.patch_size, g->gsp.patch_size};
    for (int i = 0; i < 3; i++) {
      if (tinynv_mm_valloc_as(&g->mm, s->root_pd, s->va, sizes[i], 0x1000, 1, 0, 0, 1, 1, &q->grctx[i])) {
        return FW_RM_ERR_NOMEM;
      }
      q->ngrctx = i + 1;
    }
    if (tinynv_gsp_promote_ctx_as(g, cl, s->rm_subdevice, q->channel, q->grctx, sizes, 3, 1)) return FW_RM_ERR_IO;
    if (tinynv_gsp_promote_ctx_as(g, cl, s->rm_subdevice, q->channel, q->grctx, sizes, 3, 0)) return FW_RM_ERR_IO;

    tinynv_debugger_alloc_t dbg;
    memset(&dbg, 0, sizeof(dbg));
    dbg.hAppClient = cl;
    dbg.hClass3dObject = q->object;
    if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_device, 0, TINYNV_CLASS_DEBUGGER, &dbg, sizeof(dbg),
                               &s->rm_debugger, &rm_st)) {
      return FW_RM_ERR_IO;
    }
    if (rm_st != 0) {
      tinynv_fail("debugger alloc rejected (rm_status=%#x)", rm_st);
      return map_rm_status(rm_st);
    }
  } else {
    if (tinynv_gsp_rm_alloc_as(g, cl, q->channel, 0, g->dev.class_dma_copy, NULL, 0, &q->object, &rm_st)) {
      return FW_RM_ERR_IO;
    }
    if (rm_st != 0) {
      tinynv_fail("copy object alloc rejected (rm_status=%#x)", rm_st);
      return map_rm_status(rm_st);
    }
  }

  tinynv_work_submit_token_t tok;
  memset(&tok, 0, sizeof(tok));
  tok.workSubmitToken = 0xffffffffu;
  if (tinynv_gsp_rm_control_as(g, cl, q->channel, TINYNV_CTRL_CMD_GET_WORK_SUBMIT_TOKEN,
                               &tok, sizeof(tok), &rm_st)) {
    return FW_RM_ERR_IO;
  }
  if (tok.workSubmitToken == 0xffffffffu) {
    tinynv_fail("work submit token unavailable (rm_status=%#x)", rm_st);
    return rm_st ? map_rm_status(rm_st) : FW_RM_ERR_IO;
  }
  q->token = (tok.workSubmitToken & 0xfffu) | (g->gsp.channel_runlist << 16) | (1u << 30);
  return FW_RM_OK;
}

static int handle_channel_open(fw_session_t *s, uint32_t entries, uint32_t flags, uint64_t timeslice_us,
                               fw_rm_chan_open_resp_t *out) {
  if (s->chan_open) return FW_RM_ERR_BUSY;
  if (!entries) entries = 0x10000u;
  if (entries < 32u || entries > 0x10000u || (entries & (entries - 1u)) != 0u) return FW_RM_ERR_INVALID;

  tinynv_gpu_t *g = &s->core->gpu;
  uint32_t cl = s->core->max_clients > 1
      ? 0xc1000100u + (s->slot << 8)
      : 0xc1000000u + ((s->session_seq & 0xffffu) << 8);
  s->rm_client = cl;

  uint32_t rm_st = 0;
  int rc = FW_RM_ERR_IO;

  tinynv_nv0000_alloc_t root;
  memset(&root, 0, sizeof(root));
  if (tinynv_gsp_rm_alloc_as(g, cl, 0, 0, TINYNV_CLASS_ROOT, &root, sizeof(root), &s->rm_client, &rm_st)) {
    s->rm_client = 0;
    goto fail;
  }
  if (rm_st != 0) {
    s->rm_client = 0;
    tinynv_fail("root client alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  tinynv_nv0080_alloc_t dev;
  memset(&dev, 0, sizeof(dev));
  dev.hClientShare = cl;
  if (tinynv_gsp_rm_alloc_as(g, cl, cl, 0, TINYNV_CLASS_DEVICE, &dev, sizeof(dev), &s->rm_device, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("device alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  tinynv_nv2080_alloc_t sub;
  memset(&sub, 0, sizeof(sub));
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_device, 0, TINYNV_CLASS_SUBDEVICE, &sub, sizeof(sub),
                             &s->rm_subdevice, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("subdevice alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  tinynv_memory_virtual_alloc_t vm;
  memset(&vm, 0, sizeof(vm));
  vm.limit = 0x1ffffffffffffull;
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_device, 0, TINYNV_CLASS_MEMORY_VIRTUAL, &vm, sizeof(vm),
                             &s->rm_virtmem, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("virtmem alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  s->boost_secs = parse_boost_secs(s->core->plat);
  s->last_boost_ns = 0;
  s->boost_active = 0;
  s->boost_err_logged = 0;
  if (s->boost_secs > 0) {
    if (session_refresh_boost(s, 1)) {
      goto fail;
    }
    fw_plat_log(s->core->plat, FW_LOG_INFO, "session %u perf boost enabled (duration=%u s, refreshed on submit)",
                s->session_seq, s->boost_secs);
  } else {
    fw_plat_log(s->core->plat, FW_LOG_INFO, "session %u perf boost disabled (TINYNV_BOOST_SECS=0)",
                s->session_seq);
  }

  tinynv_vaspace_alloc_t va;
  memset(&va, 0, sizeof(va));
  va.vaBase = 0x1000;
  va.vaSize = 0x1fffffb000000ull;
  va.flags = TINYNV_VASPACE_FLAGS_ENABLE_PAGE_FAULTING | TINYNV_VASPACE_FLAGS_IS_EXTERNALLY_OWNED;
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_device, 0, TINYNV_CLASS_VASPACE, &va, sizeof(va),
                             &s->rm_vaspace, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("vaspace alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  if (tinynv_gsp_set_page_directory(g, cl, s->rm_device, s->rm_vaspace, s->root_pd)) goto fail;

  tinynv_channel_group_alloc_t grp;
  memset(&grp, 0, sizeof(grp));
  grp.engineType = TINYNV_ENGINE_TYPE_GRAPHICS;
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_device, 0, TINYNV_CLASS_CHANNEL_GROUP, &grp, sizeof(grp),
                             &s->rm_group, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("channel group alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  if (timeslice_us > 0) {
    tinynv_timeslice_t ts = {.timesliceUs = timeslice_us};
    if (tinynv_gsp_rm_control_as(g, cl, s->rm_group, TINYNV_CTRL_CMD_SET_TIMESLICE, &ts, sizeof(ts), &rm_st)) {
      goto fail;
    }
  }

  tinynv_ctxshare_alloc_t share;
  memset(&share, 0, sizeof(share));
  share.hVASpace = s->rm_vaspace;
  share.flags = TINYNV_CTXSHARE_FLAGS_SUBCONTEXT_ASYNC;
  if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_group, 0, TINYNV_CLASS_CONTEXT_SHARE, &share, sizeof(share),
                             &s->rm_ctxshare, &rm_st)) {
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("ctxshare alloc rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  if (flags & FW_RM_CHAN_SPLIT_CTXSHARE) {
    if (tinynv_gsp_rm_alloc_as(g, cl, s->rm_group, 0, TINYNV_CLASS_CONTEXT_SHARE, &share, sizeof(share),
                               &s->rm_copy_ctxshare, &rm_st)) {
      goto fail;
    }
    if (rm_st != 0) {
      tinynv_fail("copy ctxshare alloc rejected (rm_status=%#x)", rm_st);
      rc = map_rm_status(rm_st);
      goto fail;
    }
  }

  uint64_t stride = align_up_u64((uint64_t)entries * 8u + 0x1000u, 0x100000ull);
  uint64_t fifo_size = 2u * stride;
  if (tinynv_mm_valloc_as(&g->mm, s->root_pd, s->va, fifo_size, 0x1000, 1, 1, 0, 1, 1, &s->fifo_mem)) {
    rc = FW_RM_ERR_NOMEM;
    goto fail;
  }

  rc = open_one_queue(s, &s->comp_q, 0, entries, 1, s->rm_ctxshare);
  if (rc) goto fail;

  rc = open_one_queue(s, &s->copy_q, stride, entries, 0,
                      s->rm_copy_ctxshare ? s->rm_copy_ctxshare : s->rm_ctxshare);
  if (rc) goto fail;

  tinynv_gpfifo_schedule_t sched = {.bEnable = 1, .bSkipSubmit = 0};
  if (tinynv_gsp_rm_control_as(g, cl, s->rm_group, TINYNV_CTRL_CMD_GPFIFO_SCHEDULE, &sched, sizeof(sched), &rm_st)) {
    rc = FW_RM_ERR_IO;
    goto fail;
  }
  if (rm_st != 0) {
    tinynv_fail("channel schedule enable rejected (rm_status=%#x)", rm_st);
    rc = map_rm_status(rm_st);
    goto fail;
  }

  s->chan_open = 1;
  s->chan_handle = (uint32_t)(s->next_res_handle++);
  memset(out, 0, sizeof(*out));
  out->chan_handle = s->chan_handle;
  out->gpfifo_in_sysmem = 0;
  return 0;

fail:
  (void)channel_close_internal(s, 0);
  return rc;
}

int fw_session_begin(fw_core_t *core, uint32_t session_seq, fw_session_t *s) {
  if (!core || !core->booted || !s) return -EINVAL;
  if (core->recovery_pending || core->gpu.mm.wedged) return -EIO;
  unsigned limit = core->max_clients ? core->max_clients : 1u;
  if (limit > FW_MAX_CLIENTS || core->active_sessions >= limit) return -EBUSY;
  unsigned slot = 0;
  while (core->session_slots & (1u << slot)) slot++;
  memset(s, 0, sizeof(*s));
  s->core = core;
  s->session_seq = session_seq;
  s->slot = slot;
  s->recv_fd = -1;
  s->next_res_handle = 1;
  s->vram_limit = core->client_vram_limit;
  if (core->max_clients > 1) {
    uint64_t per_client = core->gpu.mm.bar_vis.size / core->max_clients;
    if (per_client > FW_BAR_CHANNEL_RESERVE) s->bar_limit = per_client - FW_BAR_CHANNEL_RESERVE;
  }

  s->va = tinynv_tlsf_new(TINYNV_GPU_VA_SIZE, TINYNV_GPU_VA_BASE);
  if (!s->va) return -ENOMEM;

  s->root_pd = tinynv_mm_palloc(&core->gpu.mm, 0x1000, 0x1000, 1, TINYNV_REGION_PTABLE);
  if (s->root_pd == TINYNV_BAD_ADDR) {
    tinynv_tlsf_free_all(s->va);
    s->va = NULL;
    return -ENOMEM;
  }

  s->active = 1;
  core->active_sessions++;
  core->session_slots |= 1u << slot;
  return 0;
}

int fw_session_cleanup(fw_session_t *s) {
  if (!s || !s->active) return 0;
  fw_core_t *core = s->core;
  tinynv_gpu_t *g = &core->gpu;

  /* 1. Drain any pending GSP notifications and log dying-client fault details first. */
  if (core->active_sessions == 1) {
    if (tinynv_gsp_poll(g) && s->chan_open) {
      tinynv_gsp_fault_query(g, s->rm_client, s->rm_debugger, s->comp_q.channel);
    }
    tinynv_gsp_clear_err_state(g);
  }

  g->mm.on_pt_alloc = session_on_pt_alloc;
  g->mm.on_pt_alloc_ctx = s;

  /* 2-4. Disable scheduling, quiesce, free RM objects bottom-up, unmap channel VRAM. */
  if (s->chan_open || s->rm_client) {
    (void)channel_close_internal(s, s->chan_open);
  }

  /* 5a. VMM mappings come out first: the memory behind them is freed with its handles below. A failed unmap wedges the
   * MMU, and then free_session_mapping quarantines every handle instead of freeing it. The reservations' address
   * ranges go with the TLSF in step 6. */
  for (size_t i = 0; i < s->nmem_maps; i++) {
    if (unmap_mem_map(s, s->mem_maps[i].va, s->mem_maps[i].size)) break;
  }
  for (size_t i = 0; i < s->nva_resvs; i++) {
    tinynv_va_ledger_free(s->va_resvs[i].va, s->va_resvs[i].size);
  }

  /* 5. Unmap & free all remaining client VRAM and sysmem allocations. */
  for (size_t i = 0; i < s->nvram_allocs; i++) {
    free_session_mapping(s, &s->vram_allocs[i].vmap);
  }
  for (size_t i = 0; i < s->nsysmem_allocs; i++) {
    free_session_mapping(s, &s->sysmem_allocs[i].vmap);
  }

  g->mm.on_pt_alloc = NULL;
  g->mm.on_pt_alloc_ctx = NULL;

  /* 6. Reclaim intermediate page tables and root_pd only if MMU invalidate did not wedge. */
  if (!g->mm.wedged && !s->rm_wedged) {
    for (size_t i = 0; i < s->npt_pages; i++) {
      tinynv_mm_pfree(&g->mm, s->pt_pages[i]);
    }
    if (s->root_pd) tinynv_mm_pfree(&g->mm, s->root_pd);
  }
  s->root_pd = 0;

  tinynv_tlsf_free_all(s->va);
  s->va = NULL;
  free(s->pt_pages);
  free(s->vram_allocs);
  free(s->sysmem_allocs);
  free(s->va_resvs);
  free(s->mem_maps);
  s->pt_pages = NULL;
  s->vram_allocs = NULL;
  s->sysmem_allocs = NULL;
  s->va_resvs = NULL;
  s->mem_maps = NULL;
  s->nva_resvs = s->cap_va_resvs = 0;
  s->nmem_maps = s->cap_mem_maps = 0;
  s->npt_pages = s->cap_pt_pages = 0;
  s->nvram_allocs = s->cap_vram_allocs = 0;
  s->nsysmem_allocs = s->cap_sysmem_allocs = 0;
  s->active = 0;
  core->active_sessions--;
  core->session_slots &= ~(1u << s->slot);

  /* 7. Pre-next-client health check; recover only if GSP/MMU wedged irrecoverably. */
  uint32_t boot0 = tinynv_rd32(&g->dev, NV_PMC_BOOT_0);
  uint32_t wpr2 = tinynv_rd32(&g->dev, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
  if (boot0 == 0xffffffffu || wpr2 == 0 || g->mm.wedged || s->rm_wedged) {
    fw_plat_log(core->plat, FW_LOG_ERR,
                "post-session health check failed (boot0=%#x wpr2=%#x mm_wedged=%d rm_wedged=%d)",
                boot0, wpr2, g->mm.wedged, s->rm_wedged);
    core->recovery_pending = 1;
  }
  if (core->recovery_pending && (core->active_sessions || fw_core_recover(core))) return FW_RM_ERR_IO;
  return 0;
}

static int set_err(fw_rm_resp_t *resp, int err_neg, const char *msg, void *resp_payload, size_t resp_cap) {
  resp->status = err_neg;
  resp->payload_len = 0;
  if (msg && msg[0] && resp_payload && resp_cap > 0) {
    size_t len = strlen(msg);
    if (len >= resp_cap) len = resp_cap - 1;
    memcpy(resp_payload, msg, len);
    ((char *)resp_payload)[len] = '\0';
    resp->payload_len = (uint32_t)len;
  }
  return 0;
}

static int handle_request(fw_session_t *s, const fw_rm_req_t *req, const void *req_payload,
                          fw_rm_resp_t *resp, void *resp_payload, size_t resp_buf_cap, int *send_fd_out) {
  memset(resp, 0, sizeof(*resp));
  if (send_fd_out) *send_fd_out = -1;

  if (!s || !s->active || !req) return FW_RM_ERR_INVALID;
  if (req->magic != FW_RM_MAGIC ||
      req->version < FW_RM_PROTO_MIN_VER || req->version > FW_RM_PROTO_VER ||
      (s->hello_done && req->version != s->proto_ver)) {
    return set_err(resp, FW_RM_ERR_PROTO, "bad TNRM magic or version", resp_payload, resp_buf_cap);
  }
  if (!s->hello_done && req->cmd != RM_CMD_HELLO && req->cmd != RM_CMD_BYE) {
    return set_err(resp, FW_RM_ERR_INVALID, "expected RM_CMD_HELLO first", resp_payload, resp_buf_cap);
  }

  tinynv_gpu_t *g = &s->core->gpu;
  tinynv_dev_t *d = &g->dev;
  tinynv_mm_t *mm = &g->mm;

  switch (req->cmd) {
  case RM_CMD_HELLO: {
    if (req->a0 < FW_RM_PROTO_MIN_VER || req->a0 > FW_RM_PROTO_VER || req->a0 != req->version) {
      return set_err(resp, FW_RM_ERR_PROTO, "unsupported client protocol version", resp_payload, resp_buf_cap);
    }
    if (resp_buf_cap < sizeof(fw_rm_hello_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    fw_rm_hello_resp_t hr;
    int rc = fw_core_fill_hello(s->core, s->session_seq, &hr);
    if (rc != FW_RM_OK) return set_err(resp, rc, "GPU not ready", resp_payload, resp_buf_cap);
    memcpy(resp_payload, &hr, sizeof(hr));
    resp->payload_len = sizeof(hr);
    s->proto_ver = (uint16_t)req->a0;
    resp->r0 = s->proto_ver;
    resp->r1 = hr.caps_mask;
    s->hello_done = 1;
    return 0;
  }

  case RM_CMD_BYE: {
    int crc = fw_session_cleanup(s);
    s->bye_done = 1;
    if (crc) return set_err(resp, map_err_to_tnrm(crc), "cleanup failed", resp_payload, resp_buf_cap);
    return 0;
  }

  case RM_CMD_VRAM_ALLOC: {
    if (resp_buf_cap < sizeof(fw_rm_vram_alloc_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    uint64_t size = req->a0;
    uint64_t align = req->a1 ? req->a1 : TINYNV_MAP_PAGE;
    uint32_t flags = (uint32_t)req->a2;
    int contig = (flags & FW_RM_VRAM_CONTIG) != 0;
    int cpu_vis = (flags & FW_RM_VRAM_CPU_VIS) != 0;
    int uncached = (flags & FW_RM_VRAM_UNCACHED) != 0;
    int zero = (flags & FW_RM_VRAM_ZERO) != 0;
    int map_va = (flags & FW_RM_VRAM_MAP_VA) != 0;
    if (!size || size > UINT64_MAX - (TINYNV_MAP_PAGE - 1)) {
      return set_err(resp, FW_RM_ERR_INVALID, "invalid VRAM size", resp_payload, resp_buf_cap);
    }
    uint64_t bytes = align_up_u64(size, TINYNV_MAP_PAGE);
    if ((cpu_vis && s->core->max_clients > 1 && bytes > s->bar_limit - s->bar_used) ||
        (!cpu_vis && s->vram_limit && bytes > s->vram_limit - s->vram_used)) {
      return set_err(resp, FW_RM_ERR_NOMEM, "session VRAM quota exceeded", resp_payload, resp_buf_cap);
    }

    fw_res_alloc_t rec;
    memset(&rec, 0, sizeof(rec));
    if (tinynv_mm_valloc_as(mm, s->root_pd, s->va, size, align, contig, cpu_vis, uncached, zero, map_va, &rec.vmap)) {
      return set_err(resp, mm->wedged ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    rec.handle = s->next_res_handle++;
    rec.cpu_vis = cpu_vis;
    rec.bar1_off = (cpu_vis && rec.vmap.nranges == 1) ? rec.vmap.ranges[0].paddr : TINYNV_BAD_ADDR;
    if (append_res(&s->vram_allocs, &s->nvram_allocs, &s->cap_vram_allocs, &rec)) {
      tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &rec.vmap);
      return set_err(resp, FW_RM_ERR_NOMEM, "out of memory tracking VRAM allocation", resp_payload, resp_buf_cap);
    }
    if (cpu_vis) s->bar_used += rec.vmap.size;
    else s->vram_used += rec.vmap.size;
    fw_rm_vram_alloc_resp_t vr = {
        .handle = rec.handle,
        .gpu_va = rec.vmap.va,
        .actual_size = rec.vmap.size,
        .bar1_off = rec.bar1_off,
    };
    memcpy(resp_payload, &vr, sizeof(vr));
    resp->payload_len = sizeof(vr);
    resp->r0 = rec.handle;
    resp->r1 = rec.vmap.va;
    return 0;
  }

  case RM_CMD_VRAM_FREE: {
    ssize_t idx = find_res(s->vram_allocs, s->nvram_allocs, req->a0);
    if (idx < 0) return set_err(resp, FW_RM_ERR_NOENT, "unknown VRAM handle", resp_payload, resp_buf_cap);
    if (handle_is_mapped(s, req->a0, 0))
      return set_err(resp, FW_RM_ERR_BUSY, "VRAM handle is still mapped (RM_CMD_MEM_UNMAP it first)", resp_payload,
                     resp_buf_cap);
    fw_res_alloc_t *r = &s->vram_allocs[idx];
    if (r->cpu_vis) s->bar_used -= r->vmap.size;
    else s->vram_used -= r->vmap.size;
    tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &s->vram_allocs[idx].vmap);
    s->vram_allocs[idx] = s->vram_allocs[--s->nvram_allocs];
    if (mm->wedged) return set_err(resp, FW_RM_ERR_IO, tinynv_last_error(), resp_payload, resp_buf_cap);
    return 0;
  }

  case RM_CMD_SYSMEM_ALLOC: {
    if (resp_buf_cap < sizeof(fw_rm_sysmem_alloc_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    uint64_t size = req->a0;
    uint32_t flags = (uint32_t)req->a1;
    int map_va = (flags & FW_RM_SYSMEM_MAP_GPU) != 0;
    int uncached = (flags & FW_RM_SYSMEM_UNCACHED) != 0;
    int zero = (flags & FW_RM_SYSMEM_ZERO) != 0;
    if (!size || size > UINT64_MAX - (TINYNV_MAP_PAGE - 1u)) {
      return set_err(resp, FW_RM_ERR_INVALID, "invalid DMA size", resp_payload, resp_buf_cap);
    }
    uint64_t bytes = align_up_u64(size, TINYNV_MAP_PAGE);
    if (bytes < FW_DMA_MIN_BYTES) bytes = FW_DMA_MIN_BYTES;
    if (s->core->max_clients > 1 &&
        (s->nsysmem_allocs >= (FW_DMA_POOL_SLOTS - FW_DMA_RESERVED_SLOTS) / s->core->max_clients ||
         bytes > session_dma_limit(s) - s->sysmem_used)) {
      return set_err(resp, FW_RM_ERR_NOMEM, "session DMA quota exceeded", resp_payload, resp_buf_cap);
    }

    fw_res_alloc_t rec;
    memset(&rec, 0, sizeof(rec));
    if (tinynv_mm_map_sysmem_as(mm, s->root_pd, s->va, size, uncached, zero, map_va, &rec.vmap)) {
      return set_err(resp, mm->wedged ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    if (s->core->max_clients > 1 && rec.vmap.size > session_dma_limit(s) - s->sysmem_used) {
      tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &rec.vmap);
      return set_err(resp, FW_RM_ERR_NOMEM, "session DMA quota exceeded", resp_payload, resp_buf_cap);
    }
    int fd = fw_core_dma_export_fd(&rec.vmap.dma);
    if (fd < 0) {
      tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &rec.vmap);
      return set_err(resp, FW_RM_ERR_UNSUPPORTED, "DMA buffer has no exportable fd", resp_payload, resp_buf_cap);
    }
    rec.handle = s->next_res_handle++;
    if (append_res(&s->sysmem_allocs, &s->nsysmem_allocs, &s->cap_sysmem_allocs, &rec)) {
      tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &rec.vmap);
      return set_err(resp, FW_RM_ERR_NOMEM, "out of memory tracking sysmem allocation", resp_payload, resp_buf_cap);
    }
    s->sysmem_used += rec.vmap.size;
    fw_rm_sysmem_alloc_resp_t sr = {
        .handle = rec.handle,
        .gpu_va = rec.vmap.va,
        .actual_size = rec.vmap.size,
    };
    memcpy(resp_payload, &sr, sizeof(sr));
    resp->payload_len = sizeof(sr);
    resp->r0 = rec.handle;
    resp->r1 = rec.vmap.va;
    if (send_fd_out) *send_fd_out = fd;
    return 0;
  }

  case RM_CMD_SYSMEM_IMPORT: {
    if (resp_buf_cap < sizeof(fw_rm_sysmem_alloc_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    if (s->recv_fd < 0) return set_err(resp, FW_RM_ERR_INVALID, "SYSMEM_IMPORT needs the buffer's fd", resp_payload, resp_buf_cap);
    uint64_t size = req->a0;
    int uncached = ((uint32_t)req->a1 & FW_RM_SYSMEM_UNCACHED) != 0;
    if (!size || (size & (TINYNV_MAP_PAGE - 1u)) || size > (1ull << 40)) {
      return set_err(resp, FW_RM_ERR_INVALID, "invalid import size", resp_payload, resp_buf_cap);
    }
    /* an import pins no new memory, but it takes a slot of the kext's like an allocation does */
    if (s->core->max_clients > 1 &&
        s->nsysmem_allocs >= (FW_DMA_POOL_SLOTS - FW_DMA_RESERVED_SLOTS) / s->core->max_clients) {
      return set_err(resp, FW_RM_ERR_NOMEM, "session DMA quota exceeded", resp_payload, resp_buf_cap);
    }
    tinynv_dma_t dma;
    int rc = fw_core_dma_import(s->core, s->recv_fd, (size_t)size, &dma);
    if (rc != FW_RM_OK) return set_err(resp, rc, tinynv_last_error(), resp_payload, resp_buf_cap);
    fw_res_alloc_t rec;
    memset(&rec, 0, sizeof(rec));
    rec.imported = 1;
    if (map_imported(mm, s->root_pd, s->va, &dma, uncached, &rec.vmap)) {
      return set_err(resp, mm->wedged ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    rec.handle = s->next_res_handle++;
    if (append_res(&s->sysmem_allocs, &s->nsysmem_allocs, &s->cap_sysmem_allocs, &rec)) {
      tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &rec.vmap);
      return set_err(resp, FW_RM_ERR_NOMEM, "out of memory tracking sysmem import", resp_payload, resp_buf_cap);
    }
    fw_rm_sysmem_alloc_resp_t sr = {
        .handle = rec.handle,
        .gpu_va = rec.vmap.va,
        .actual_size = rec.vmap.size,
    };
    memcpy(resp_payload, &sr, sizeof(sr));
    resp->payload_len = sizeof(sr);
    resp->r0 = rec.handle;
    resp->r1 = rec.vmap.va;
    return 0;
  }

  case RM_CMD_SYSMEM_EXPORT: {
    ssize_t idx = find_res(s->sysmem_allocs, s->nsysmem_allocs, req->a0);
    if (idx < 0) return set_err(resp, FW_RM_ERR_NOENT, "unknown sysmem handle", resp_payload, resp_buf_cap);
    if (s->sysmem_allocs[idx].imported) {
      return set_err(resp, FW_RM_ERR_INVALID, "an imported buffer is exported by its own card", resp_payload, resp_buf_cap);
    }
    int fd = fw_core_dma_export_fd(&s->sysmem_allocs[idx].vmap.dma);
    if (fd < 0) return set_err(resp, FW_RM_ERR_UNSUPPORTED, "DMA buffer has no exportable fd", resp_payload, resp_buf_cap);
    resp->r0 = s->sysmem_allocs[idx].vmap.size;
    if (send_fd_out) *send_fd_out = fd;
    return 0;
  }

  case RM_CMD_SYSMEM_FREE: {
    ssize_t idx = find_res(s->sysmem_allocs, s->nsysmem_allocs, req->a0);
    if (idx < 0) return set_err(resp, FW_RM_ERR_NOENT, "unknown sysmem handle", resp_payload, resp_buf_cap);
    if (handle_is_mapped(s, req->a0, 1))
      return set_err(resp, FW_RM_ERR_BUSY, "sysmem handle is still mapped (RM_CMD_MEM_UNMAP it first)", resp_payload,
                     resp_buf_cap);
    if (!s->sysmem_allocs[idx].imported) s->sysmem_used -= s->sysmem_allocs[idx].vmap.size;
    tinynv_mm_vmap_free_as(mm, s->root_pd, s->va, &s->sysmem_allocs[idx].vmap);
    s->sysmem_allocs[idx] = s->sysmem_allocs[--s->nsysmem_allocs];
    if (mm->wedged) return set_err(resp, FW_RM_ERR_IO, tinynv_last_error(), resp_payload, resp_buf_cap);
    return 0;
  }

  case RM_CMD_VA_RESERVE: {
    uint64_t size = req->a0;
    uint64_t align = req->a1 ? req->a1 : (2ull << 20);
    if (!size || size > TINYNV_GPU_VA_SIZE || req->a2 || align < TINYNV_MAP_PAGE || (align & (align - 1u)) ||
        align > TINYNV_GPU_VA_SIZE) {
      return set_err(resp, FW_RM_ERR_INVALID, "invalid VA reservation (size, or alignment not a power of two >= 4 KiB)",
                     resp_payload, resp_buf_cap);
    }
    if (s->nva_resvs >= FW_VMM_MAX_RESVS) {
      return set_err(resp, FW_RM_ERR_NOMEM, "too many VA reservations", resp_payload, resp_buf_cap);
    }
    uint64_t bytes = align_up_u64(size, TINYNV_MAP_PAGE);
    if (grow_array((void **)&s->va_resvs, &s->cap_va_resvs, s->nva_resvs, sizeof(*s->va_resvs))) {
      return set_err(resp, FW_RM_ERR_NOMEM, "out of memory tracking VA reservation", resp_payload, resp_buf_cap);
    }
    uint64_t va = tinynv_mm_alloc_va_from(mm, s->va, bytes, align);
    if (va == TINYNV_BAD_ADDR) {
      return set_err(resp, mm->wedged ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    s->va_resvs[s->nva_resvs++] = (fw_va_resv_t){.va = va, .size = bytes};
    resp->r0 = va;
    resp->r1 = bytes;
    return 0;
  }

  case RM_CMD_VA_FREE: {
    ssize_t idx = -1;
    for (size_t i = 0; i < s->nva_resvs; i++) {
      if (s->va_resvs[i].va == req->a0) idx = (ssize_t)i;
    }
    if (idx < 0) return set_err(resp, FW_RM_ERR_NOENT, "unknown VA reservation", resp_payload, resp_buf_cap);
    if (s->va_resvs[idx].nmaps) {
      return set_err(resp, FW_RM_ERR_BUSY, "VA reservation still has mappings (RM_CMD_MEM_UNMAP them first)",
                     resp_payload, resp_buf_cap);
    }
    tinynv_va_ledger_free(s->va_resvs[idx].va, s->va_resvs[idx].size);
    tinynv_tlsf_release(s->va, s->va_resvs[idx].va);
    s->va_resvs[idx] = s->va_resvs[--s->nva_resvs];
    return 0;
  }

  case RM_CMD_MEM_MAP: {
    fw_rm_mem_map_req_t m;
    if (req->payload_len != sizeof(m) || !req_payload) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_MAP needs a fw_rm_mem_map_req_t payload", resp_payload, resp_buf_cap);
    }
    memcpy(&m, req_payload, sizeof(m));
    if ((m.flags & ~(FW_RM_MEM_MAP_SYSMEM | FW_RM_MEM_MAP_UNCACHED)) || m._pad) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_MAP: unknown flags", resp_payload, resp_buf_cap);
    }
    if (!m.size || ((m.va | m.size | m.offset) & (TINYNV_MAP_PAGE - 1u))) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_MAP: va, size and offset must be nonzero multiples of 4 KiB",
                     resp_payload, resp_buf_cap);
    }
    if (m.va + m.size < m.va || m.offset + m.size < m.offset) {
      return set_err(resp, FW_RM_ERR_OVERFLOW, "MEM_MAP: range wraps", resp_payload, resp_buf_cap);
    }
    ssize_t ri = find_resv(s, m.va, m.size);
    if (ri < 0) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_MAP: the range is not inside one VA reservation", resp_payload,
                     resp_buf_cap);
    }
    int sysmem = (m.flags & FW_RM_MEM_MAP_SYSMEM) != 0;
    const fw_res_alloc_t *arr = sysmem ? s->sysmem_allocs : s->vram_allocs;
    ssize_t hi = find_res(arr, sysmem ? s->nsysmem_allocs : s->nvram_allocs, m.handle);
    if (hi < 0) {
      return set_err(resp, FW_RM_ERR_NOENT, sysmem ? "unknown sysmem handle" : "unknown VRAM handle", resp_payload,
                     resp_buf_cap);
    }
    const fw_res_alloc_t *h = &arr[hi];
    if (h->vmap.va || h->imported) {
      return set_err(resp, FW_RM_ERR_INVALID,
                     "MEM_MAP: the handle has an address of its own (allocate it without MAP_VA / MAP_GPU)",
                     resp_payload, resp_buf_cap);
    }
    if (m.offset > h->vmap.size || m.size > h->vmap.size - m.offset) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_MAP: past the end of the handle", resp_payload, resp_buf_cap);
    }
    for (size_t i = 0; i < s->nmem_maps; i++) {
      const fw_mem_map_t *o = &s->mem_maps[i];
      if (m.va < o->va + o->size && o->va < m.va + m.size) {
        return set_err(resp, FW_RM_ERR_BUSY, "MEM_MAP: part of the range is already mapped", resp_payload, resp_buf_cap);
      }
    }
    if (s->nmem_maps >= FW_VMM_MAX_MAPS ||
        grow_array((void **)&s->mem_maps, &s->cap_mem_maps, s->nmem_maps, sizeof(*s->mem_maps))) {
      return set_err(resp, FW_RM_ERR_NOMEM, "too many mappings", resp_payload, resp_buf_cap);
    }
    tinynv_paddr_range_t *sub = NULL;
    int nsub = 0;
    if (slice_ranges(&h->vmap, m.offset, m.size, &sub, &nsub)) {
      return set_err(resp, FW_RM_ERR_NOMEM, "out of memory slicing the handle", resp_payload, resp_buf_cap);
    }
    uint32_t pte = (sysmem ? TINYNV_PTE_SYSMEM : 0) | ((m.flags & FW_RM_MEM_MAP_UNCACHED) ? TINYNV_PTE_UNCACHED : 0);
    int rc = tinynv_mm_map_range(mm, s->root_pd, m.va, m.size, sub, nsub, pte);
    free(sub);
    if (rc) {
      /* nothing else was mapped there (checked above), so whatever got written is ours to clear */
      char why[256];
      snprintf(why, sizeof(why), "%s", tinynv_last_error());
      (void)unmap_mem_map(s, m.va, m.size);
      return set_err(resp, mm->wedged ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM, why, resp_payload, resp_buf_cap);
    }
    /* map_range's own invalidate does not wait; a remap can replace a table entry the MMU walked before, so wait here
     * (not on any launch path) and the first kernel after this sees the new entries */
    if (tinynv_mm_invalidate(mm, s->root_pd)) {
      mm->wedged = 1;
      return set_err(resp, FW_RM_ERR_IO, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    s->mem_maps[s->nmem_maps++] = (fw_mem_map_t){.va = m.va, .size = m.size, .handle = m.handle, .sysmem = sysmem};
    s->va_resvs[ri].nmaps++;
    return 0;
  }

  case RM_CMD_MEM_UNMAP: {
    uint64_t va = req->a0, size = req->a1;
    if (!size || ((va | size) & (TINYNV_MAP_PAGE - 1u)) || va + size < va) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_UNMAP: va and size must be nonzero multiples of 4 KiB",
                     resp_payload, resp_buf_cap);
    }
    ssize_t ri = find_resv(s, va, size);
    if (ri < 0) {
      return set_err(resp, FW_RM_ERR_INVALID, "MEM_UNMAP: the range is not inside one VA reservation", resp_payload,
                     resp_buf_cap);
    }
    size_t inside = 0;
    for (size_t i = 0; i < s->nmem_maps; i++) {
      const fw_mem_map_t *o = &s->mem_maps[i];
      if (!(va < o->va + o->size && o->va < va + size)) continue;
      if (o->va < va || o->va + o->size > va + size) {
        return set_err(resp, FW_RM_ERR_INVALID, "MEM_UNMAP: the range cuts a mapping in two", resp_payload,
                       resp_buf_cap);
      }
      inside++;
    }
    if (!inside) return set_err(resp, FW_RM_ERR_NOENT, "MEM_UNMAP: nothing is mapped there", resp_payload, resp_buf_cap);
    for (size_t i = s->nmem_maps; i-- > 0;) {
      const fw_mem_map_t *o = &s->mem_maps[i];
      if (!(o->va >= va && o->va + o->size <= va + size)) continue;
      if (unmap_mem_map(s, o->va, o->size)) {
        return set_err(resp, FW_RM_ERR_IO, tinynv_last_error(), resp_payload, resp_buf_cap);
      }
      s->mem_maps[i] = s->mem_maps[--s->nmem_maps];
      s->va_resvs[ri].nmaps--;
    }
    return 0;
  }

  case RM_CMD_MEM_INFO: {
    if (resp_buf_cap < sizeof(fw_rm_mem_info_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    fw_rm_mem_info_resp_t mi;
    int rc = fw_core_fill_mem_info(s->core, &mi);
    if (rc != FW_RM_OK) return set_err(resp, rc, "GPU not ready", resp_payload, resp_buf_cap);
    if (s->vram_limit) {
      if (mi.pa_total > s->vram_limit) mi.pa_total = s->vram_limit;
      if (mi.pa_free > s->vram_limit - s->vram_used) mi.pa_free = s->vram_limit - s->vram_used;
    }
    if (s->core->max_clients > 1) {
      if (mi.bar_vis_total > s->bar_limit) mi.bar_vis_total = s->bar_limit;
      if (mi.bar_vis_free > s->bar_limit - s->bar_used) mi.bar_vis_free = s->bar_limit - s->bar_used;
    }
    memcpy(resp_payload, &mi, sizeof(mi));
    resp->payload_len = sizeof(mi);
    resp->r0 = mi.pa_free;
    resp->r1 = mi.pa_total;
    return 0;
  }

  case RM_CMD_CHANNEL_OPEN: {
    if (resp_buf_cap < sizeof(fw_rm_chan_open_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    fw_rm_chan_open_resp_t co;
    int rc = handle_channel_open(s, (uint32_t)req->a0, (uint32_t)req->a1, req->a2, &co);
    if (rc) return set_err(resp, map_err_to_tnrm(rc), tinynv_last_error(), resp_payload, resp_buf_cap);
    memcpy(resp_payload, &co, sizeof(co));
    resp->payload_len = sizeof(co);
    resp->r0 = co.chan_handle;
    return 0;
  }

  case RM_CMD_CHANNEL_CLOSE: {
    if (!s->chan_open) return set_err(resp, FW_RM_ERR_NOENT, "no channel open", resp_payload, resp_buf_cap);
    if (req->a0 && req->a0 != s->chan_handle) {
      return set_err(resp, FW_RM_ERR_NOENT, "unknown channel handle", resp_payload, resp_buf_cap);
    }
    int rc = channel_close_internal(s, 1);
    if (rc) return set_err(resp, map_err_to_tnrm(rc), "channel close error", resp_payload, resp_buf_cap);
    return 0;
  }

  case RM_CMD_SUBMIT_KICK: {
    if (!s->chan_open || !s->fifo_mem.nranges) {
      return set_err(resp, FW_RM_ERR_NOENT, "no channel open", resp_payload, resp_buf_cap);
    }
    const fw_chan_q_t *q = (req->a0 == 0) ? &s->comp_q : (req->a0 == 1 ? &s->copy_q : NULL);
    if (!q) return set_err(resp, FW_RM_ERR_INVALID, "invalid queue selector", resp_payload, resp_buf_cap);
    uint32_t gpput = (uint32_t)(req->a1 & 0xffffffffu);
    uint32_t slot = (uint32_t)(req->a1 >> 32);
    if (slot >= q->entries || gpput >= q->entries) {
      return set_err(resp, FW_RM_ERR_INVALID, "slot/gpput out of bounds", resp_payload, resp_buf_cap);
    }
    (void)session_refresh_boost(s, 0);
    fw_core_channel_kick(s->core, s->fifo_mem.ranges[0].paddr, q->ring_off, q->gpput_off,
                         gpput, slot, req->a2, req->a2 != 0, q->token);
    return 0;
  }

  case RM_CMD_POLL_FAULTS: {
    if (resp_buf_cap < sizeof(fw_rm_poll_faults_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    int bad = tinynv_gsp_poll(g);
    int multiple = s->core->max_clients > 1;
    if (bad && multiple) {
      /* The RM event is device-wide. Query this channel before attributing it to the caller. */
      g->gsp.fault_reported = g->gsp.fault_have = g->gsp.fault_sm_have = 0;
      g->gsp.fault_va = g->gsp.fault_sm_esr = 0;
    }
    if (bad && s->chan_open) {
      tinynv_gsp_fault_query(g, s->rm_client, s->rm_debugger, s->comp_q.channel);
    }
    fw_rm_poll_faults_resp_t pf;
    memset(&pf, 0, sizeof(pf));
    if (multiple && !g->gsp.fault_have && !g->gsp.fault_sm_have && !mm->wedged) {
      memcpy(resp_payload, &pf, sizeof(pf));
      resp->payload_len = sizeof(pf);
      return 0;
    }
    pf.err_state = (uint32_t)(g->gsp.err_state ? 1 : 0);
    pf.fault_have = (uint32_t)(g->gsp.fault_have ? 1 : 0);
    pf.fault_type = pf.fault_have ? map_fault_type(g->gsp.fault_type) : FW_RM_FAULT_TYPE_UNKNOWN;
    pf.fault_access = pf.fault_have ? map_fault_access(g->gsp.fault_access) : FW_RM_FAULT_ACCESS_UNKNOWN;
    pf.sm_have = (uint32_t)(g->gsp.fault_sm_have ? 1 : 0);
    pf.sm_esr = g->gsp.fault_sm_esr;
    pf.event_kind = map_event_kind(g->gsp.err_fn);
    pf.fault_va = g->gsp.fault_va;
    memcpy(resp_payload, &pf, sizeof(pf));
    resp->payload_len = sizeof(pf);
    resp->r0 = pf.err_state;
    return 0;
  }

  case RM_CMD_SENSORS_READ: {
    if (resp_buf_cap < sizeof(fw_rm_sensors_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    fw_rm_sensors_resp_t sr;
    int rc = fw_core_fill_sensors(s->core, &sr);
    if (rc != FW_RM_OK) {
      return set_err(resp, rc, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    memcpy(resp_payload, &sr, sizeof(sr));
    resp->payload_len = sizeof(sr);
    return 0;
  }

  case RM_CMD_POWER_GET: {
    if (req->a0 == FW_RM_POWER_GET_LIMITS) {
      fw_rm_power_limits_resp_t pl;
      int rc = fw_core_fill_power_limits(s->core, &pl);
      if (rc != FW_RM_OK) return set_err(resp, rc, "GPU not ready", resp_payload, resp_buf_cap);
      if (resp_buf_cap < sizeof(pl)) {
        return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
      }
      memcpy(resp_payload, &pl, sizeof(pl));
      resp->payload_len = sizeof(pl);
      resp->r0 = pl.requested_mw;
      resp->r1 = pl.enforced_mw;
      return 0;
    }
    fw_rm_power_get_resp_t pg;
    int rc = fw_core_fill_power_get(s->core, &pg);
    if (rc != FW_RM_OK) {
      return set_err(resp, rc, "GPU not ready", resp_payload, resp_buf_cap);
    }
    resp->r0 = pg.mode;
    resp->r1 = pg.readback_mode;
    if (s->proto_ver >= 2u || req->a0 == FW_RM_POWER_GET_EXT) {
      if (resp_buf_cap < sizeof(pg)) {
        return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
      }
      memcpy(resp_payload, &pg, sizeof(pg));
      resp->payload_len = sizeof(pg);
    } else {
      if (resp_buf_cap < sizeof(pg.sensors)) {
        return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
      }
      memcpy(resp_payload, &pg.sensors, sizeof(pg.sensors));
      resp->payload_len = sizeof(pg.sensors);
    }
    return 0;
  }

  case RM_CMD_POWER_SET: {
    if (req->a2 == FW_RM_POWER_SET_LIMIT) {
      if (req->a0 != 0 || req->a1 > UINT32_MAX) {
        return set_err(resp, FW_RM_ERR_INVALID, "invalid power limit request", resp_payload, resp_buf_cap);
      }
      int rc = fw_core_power_limit_set(s->core, (uint32_t)req->a1);
      if (rc != FW_RM_OK) {
        return set_err(resp, rc, tinynv_last_error(), resp_payload, resp_buf_cap);
      }
      resp->r0 = s->core->power_limit_mw;
      resp->r1 = s->core->power_limit_default_mw;
      return 0;
    }
    if (req->a2 != FW_RM_POWER_SET_MODE) {
      return set_err(resp, FW_RM_ERR_INVALID, "unknown power_set selector", resp_payload, resp_buf_cap);
    }
    if (req->a1 != 0) {
      return set_err(resp, FW_RM_ERR_INVALID, "a mode change takes no power limit", resp_payload, resp_buf_cap);
    }
    if (req->a0 > FW_RM_POWER_MODE_LOCK) {
      return set_err(resp, FW_RM_ERR_INVALID, "invalid power mode", resp_payload, resp_buf_cap);
    }
    uint32_t ctrl_in = 0, st_out = 0;
    int rc = fw_core_power_set(s->core, (int)req->a0, &ctrl_in, &st_out);
    if (rc != FW_RM_OK) {
      return set_err(resp, rc, tinynv_last_error(), resp_payload, resp_buf_cap);
    }
    resp->r0 = (uint64_t)fw_rated_tdp_action_to_mode(ctrl_in);
    resp->r1 = (uint64_t)fw_rated_tdp_action_to_mode(st_out);
    return 0;
  }

  case RM_CMD_GSP_INFO: {
    if (resp_buf_cap < sizeof(fw_rm_gsp_info_resp_t)) {
      return set_err(resp, FW_RM_ERR_NOBUFS, "response buffer too small", resp_payload, resp_buf_cap);
    }
    fw_rm_gsp_info_resp_t gi;
    int rc = fw_core_fill_gsp_info(s->core, &gi);
    if (rc != FW_RM_OK) return set_err(resp, rc, "GPU not ready", resp_payload, resp_buf_cap);
    memcpy(resp_payload, &gi, sizeof(gi));
    resp->payload_len = sizeof(gi);
    resp->r0 = gi.free_heap;
    resp->r1 = gi.wpr2_hi;
    return 0;
  }

  case RM_CMD_VRAM_WRITE: {
    ssize_t idx = find_res(s->vram_allocs, s->nvram_allocs, req->a0);
    if (idx < 0) return set_err(resp, FW_RM_ERR_NOENT, "unknown VRAM handle", resp_payload, resp_buf_cap);
    const fw_res_alloc_t *r = &s->vram_allocs[idx];
    if (!r->cpu_vis || r->bar1_off == TINYNV_BAD_ADDR) {
      return set_err(resp, FW_RM_ERR_ACCESS, "VRAM allocation is not CPU-visible", resp_payload, resp_buf_cap);
    }
    uint64_t off = req->a1;
    uint64_t len = req->a2;
    if (len != req->payload_len || off > r->vmap.size || len > r->vmap.size - off) {
      return set_err(resp, FW_RM_ERR_INVALID, "write out of bounds", resp_payload, resp_buf_cap);
    }
    if (len > 0 && req_payload) {
      nv_wr_block(&d->vram, r->bar1_off + off, req_payload, (size_t)len);
    }
    return 0;
  }

  default:
    return set_err(resp, FW_RM_ERR_UNSUPPORTED, "unknown RM command", resp_payload, resp_buf_cap);
  }
}

int fw_session_handle_req(fw_session_t *s, const fw_rm_req_t *req, const void *req_payload,
                          fw_rm_resp_t *resp, void *resp_payload, size_t resp_buf_cap, int *send_fd_out) {
  if (!s || !s->active) {
    return handle_request(s, req, req_payload, resp, resp_payload, resp_buf_cap, send_fd_out);
  }
  fw_core_t *core = s->core;
  core->gpu.mm.on_pt_alloc = session_on_pt_alloc;
  core->gpu.mm.on_pt_alloc_ctx = s;
  int rc = handle_request(s, req, req_payload, resp, resp_payload, resp_buf_cap, send_fd_out);
  core->gpu.mm.on_pt_alloc = NULL;
  core->gpu.mm.on_pt_alloc_ctx = NULL;
  if (core->gpu.mm.wedged || (s->active && s->rm_wedged)) core->recovery_pending = 1;
  return rc;
}
