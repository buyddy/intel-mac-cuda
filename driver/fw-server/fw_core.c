/*
 * Portable firmware core implementation for tinygpu-fw-server.
 *
 * Reuses libtinynv's existing boot/RM/MMU/unload modules behind fw_plat_t.
 */
#include "fw_core.h"
#include "fw_ioreg.h"
#include "internal.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include "submit.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  fw_plat_t    *plat;
  fw_plat_bar_t bars[TINYNV_MAX_BARS];
  int           bar_mapped[TINYNV_MAX_BARS];
} pci_plat_ctx_t;

static int ensure_bar(pci_plat_ctx_t *ctx, int bar) {
  if (bar < 0 || bar >= TINYNV_MAX_BARS) return tinynv_fail("fw-core: bar %d out of range", bar);
  if (ctx->bar_mapped[bar]) return 0;
  int rc = ctx->plat->ops->bar_map(ctx->plat, bar, &ctx->bars[bar]);
  if (rc) return tinynv_fail("fw-core: bar_map(%d) failed (%s)", bar, strerror(-rc));
  ctx->bar_mapped[bar] = 1;
  return 0;
}

static uint32_t pci_plat_cfg_read(tinynv_pci_t *p, uint32_t off, uint32_t size) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  return ctx->plat->ops->cfg_read(ctx->plat, off, size);
}

static void pci_plat_cfg_write(tinynv_pci_t *p, uint32_t off, uint32_t size, uint32_t val) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  ctx->plat->ops->cfg_write(ctx->plat, off, size, val);
}

static int pci_plat_bar_info(tinynv_pci_t *p, int bar, uint64_t *base, uint64_t *size) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  if (ensure_bar(ctx, bar)) return -1;
  const fw_plat_bar_t *b = &ctx->bars[bar];
  if (base) *base = b->bus_addr ? b->bus_addr : (uint64_t)(uintptr_t)b->ptr;
  if (size) *size = b->size;
  return 0;
}

static int pci_plat_bar_map(tinynv_pci_t *p, int bar, uint64_t off, uint64_t size, tinynv_mmio_t *out) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  if (ensure_bar(ctx, bar)) return -1;
  const fw_plat_bar_t *b = &ctx->bars[bar];
  if (!b->ptr) return tinynv_fail("fw-core: bar %d has no direct CPU mapping", bar);
  if (!size) size = b->size - off;
  if (off > b->size || size > b->size - off) {
    return tinynv_fail("fw-core: window [%#llx,%#llx) outside bar %d (%#llx bytes)",
                       (unsigned long long)off, (unsigned long long)(off + size), bar, (unsigned long long)b->size);
  }
  *out = (tinynv_mmio_t){
      .ptr = b->ptr,              /* BAR base: accesses are at m->off + off (see tinynv_pci.h) */
      .ctx = ctx,
      .bar = bar,
      .off = off,
      .size = size,
  };
  return 0;
}

static void pci_plat_bar_unmap(tinynv_pci_t *p, tinynv_mmio_t *m) {
  (void)p;
  if (m) memset(m, 0, sizeof(*m));
}

static int pci_plat_dma_alloc(tinynv_pci_t *p, size_t size, tinynv_dma_t *out) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  fw_plat_dma_t *pd = calloc(1, sizeof(*pd));
  if (!pd) return tinynv_fail("fw-core: out of memory for DMA descriptor");

  int rc = ctx->plat->ops->dma_alloc(ctx->plat, size, pd);
  if (rc) {
    free(pd);
    return tinynv_fail("fw-core: dma_alloc(%zu) failed (%s)", size, strerror(-rc));
  }
  *out = (tinynv_dma_t){
      .va = pd->va,
      .size = pd->size,
      .pages = pd->pages,
      .npages = pd->npages,
      .ctx = pd,
  };
  tinynv_dma_bind_host(out);
  return 0;
}

static void pci_plat_dma_free(tinynv_pci_t *p, tinynv_dma_t *dma) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  if (!dma) return;
  fw_plat_dma_t *pd = (fw_plat_dma_t *)dma->ctx;
  if (pd) {
    ctx->plat->ops->dma_free(ctx->plat, pd);
    free(pd);
  }
  memset(dma, 0, sizeof(*dma));
}

static int pci_plat_reset(tinynv_pci_t *p) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  int rc = ctx->plat->ops->reset_flr(ctx->plat);
  return rc ? tinynv_fail("fw-core: reset_flr failed (%s)", strerror(-rc)) : 0;
}

static void pci_plat_quiesce(tinynv_pci_t *p) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  ctx->plat->ops->quiesce_bus_master(ctx->plat);
}

static void pci_plat_close(tinynv_pci_t *p) {
  pci_plat_ctx_t *ctx = (pci_plat_ctx_t *)p->ctx;
  if (!ctx) return;
  for (int i = 0; i < TINYNV_MAX_BARS; i++) {
    if (ctx->bar_mapped[i]) {
      ctx->plat->ops->bar_unmap(ctx->plat, &ctx->bars[i]);
      ctx->bar_mapped[i] = 0;
    }
  }
  free(ctx);
  p->ctx = NULL;
}

static int fw_core_pci_init(fw_core_t *core, fw_plat_t *plat) {
  if (!plat || !plat->ops || !plat->ctx) return tinynv_fail("fw-core: platform backend is not open");
  pci_plat_ctx_t *ctx = calloc(1, sizeof(*ctx));
  if (!ctx) return tinynv_fail("fw-core: out of memory for pci adapter");
  ctx->plat = plat;

  core->plat = plat;
  core->pci = (tinynv_pci_t){
      .ctx = ctx,
      .name = "plat",
      .live = 1,
      .cfg_read = pci_plat_cfg_read,
      .cfg_write = pci_plat_cfg_write,
      .bar_info = pci_plat_bar_info,
      .bar_map = pci_plat_bar_map,
      .bar_unmap = pci_plat_bar_unmap,
      .dma_alloc = pci_plat_dma_alloc,
      .dma_free = pci_plat_dma_free,
      .reset = pci_plat_reset,
      .quiesce = pci_plat_quiesce,
      .close = pci_plat_close,
  };
  return 0;
}

int fw_core_dma_import(fw_core_t *core, int fd, size_t size, tinynv_dma_t *out) {
  if (!core || !core->plat || !core->plat->ops || !out) return FW_RM_ERR_INVALID;
  if (!core->plat->ops->dma_import) return FW_RM_ERR_UNSUPPORTED;
  fw_plat_dma_t *pd = calloc(1, sizeof(*pd));
  if (!pd) return FW_RM_ERR_NOMEM;
  int rc = core->plat->ops->dma_import(core->plat, fd, size, pd);
  if (rc) {
    free(pd);
    tinynv_fail("fw-core: dma_import(%zu) failed (%s)", size, strerror(-rc));
    return rc == -EINVAL ? FW_RM_ERR_INVALID : rc == -EIO ? FW_RM_ERR_IO : FW_RM_ERR_NOMEM;
  }
  *out = (tinynv_dma_t){
      .va = pd->va,
      .size = pd->size,
      .pages = pd->pages,
      .npages = pd->npages,
      .ctx = pd,
  };
  tinynv_dma_bind_host(out);
  return FW_RM_OK;
}

int fw_core_dma_export_fd(const tinynv_dma_t *dma) {
  if (!dma || !dma->ctx) return -1;
  const fw_plat_dma_t *pd = (const fw_plat_dma_t *)dma->ctx;
  return pd->export_fd;
}

void fw_core_dma_stats(fw_core_t *core, size_t *total_slots, size_t *in_use_slots, size_t *pinned_bytes) {
  size_t tot = 0, used = 0, bytes = 0;
  if (core && core->plat && core->plat->ops && core->plat->ops->dma_stats) {
    core->plat->ops->dma_stats(core->plat, &tot, &used, &bytes);
  }
  if (total_slots) *total_slots = tot;
  if (in_use_slots) *in_use_slots = used;
  if (pinned_bytes) *pinned_bytes = bytes;
}

static int fw_core_boot_rest(fw_core_t *core, fw_plat_t *plat);

static void reset_core_preserving_state(fw_core_t *core) {
  uint32_t saved_resets = core->reset_count;
  uint32_t saved_boots = core->boot_count;
  uint32_t saved_max_clients = core->max_clients;
  uint64_t saved_client_vram_limit = core->client_vram_limit;
  uint64_t saved_client_dma_limit = core->client_dma_limit;
  int saved_power_mode = core->power_mode;
  int saved_power_explicit = core->power_explicit;
  uint32_t saved_power_limit = core->power_limit_mw;
  memset(core, 0, sizeof(*core));
  core->reset_count = saved_resets;
  core->boot_count = saved_boots;
  core->max_clients = saved_max_clients;
  core->client_vram_limit = saved_client_vram_limit;
  core->client_dma_limit = saved_client_dma_limit;
  core->power_mode = saved_power_mode;
  core->power_explicit = saved_power_explicit;
  core->power_limit_mw = saved_power_limit;
}

static void power_limits_query(fw_core_t *core);

/* Direct platform backend: the fw-server owns the device and platform DMA pool. */
int fw_core_boot(fw_core_t *core, fw_plat_t *plat) {
  reset_core_preserving_state(core);
  if (fw_core_pci_init(core, plat)) return -1;
  return fw_core_boot_rest(core, plat);
}

static int fw_core_boot_rest(fw_core_t *core, fw_plat_t *plat) {
  fw_plat_log(plat, FW_LOG_INFO, "probing GPU and booting GSP-RM firmware...");
  if (tinynv_gpu_open(&core->gpu, &core->pci)) goto fail;
  core->opened = 1;

  if (tinynv_gpu_boot_firmware(&core->gpu)) goto fail;
  if (tinynv_gsp_init_objects(&core->gpu)) goto fail;
  if (tinynv_gsp_init_channel(&core->gpu)) goto fail;
  if (tinynv_gsp_init_gr_context(&core->gpu)) goto fail;

  /* Verify WPR2 firmware carveout matches our memory manager bounds. */
  {
    uint32_t lo = tinynv_rd32(&core->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    uint32_t hi = tinynv_rd32(&core->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    uint64_t wlo = (uint64_t)(lo >> 4) << 12;
    uint64_t whi = hi ? (((uint64_t)(hi >> 4) << 12) + 0x1000ull) : 0;
    core->wpr2_lo = wlo;
    core->wpr2_hi = whi;

    char line[256];
    int rc = tinynv_mm_check_fw_carveout(&core->gpu.mm, wlo, whi, line, sizeof(line));
    fw_plat_log(plat, rc ? FW_LOG_ERR : FW_LOG_INFO,
                "carveout: held back %llu MiB of %llu MiB (estimate %llu MiB); %s",
                (unsigned long long)(TINYNV_FW_RESERVE_TOP >> 20),
                (unsigned long long)(core->gpu.dev.vram_size >> 20),
                (unsigned long long)(TINYNV_FW_CARVEOUT_ESTIMATE >> 20),
                rc ? tinynv_last_error() : line);
    if (rc) {
      const char *e = getenv("TINYNV_FW_RESERVE_CHECK");
      if (!(e && *e == '0')) goto fail;
      fw_plat_log(plat, FW_LOG_WARN, "continuing despite carveout mismatch (TINYNV_FW_RESERVE_CHECK=0)");
    }
  }

  /* Reserve TLSF-backed CPU-visible BAR1 pool for per-client channels and CPU_VIS allocations. */
  {
    uint64_t vis_sz = 64ull << 20;
    if (!core->gpu.dev.large_bar && core->gpu.dev.vram.size > 0 && vis_sz > core->gpu.dev.vram.size / 4)
      vis_sz = (core->gpu.dev.vram.size / 4) & ~0xfffull;
    if (tinynv_mm_reserve_bar_vis(&core->gpu.mm, vis_sz)) goto fail;
    if (core->gpu.mm.bar_vis.alloc) {
      fw_plat_log(plat, FW_LOG_INFO, "bar_vis TLSF reserved: %llu MiB at %#llx",
                  (unsigned long long)(core->gpu.mm.bar_vis.size >> 20),
                  (unsigned long long)core->gpu.mm.bar_vis.base);
    }
  }

  /* Cache static die geometry once at boot for RM_CMD_HELLO. */
  {
    tinynv_gr_static_info_t *info = calloc(1, sizeof(*info));
    if (info) {
      uint32_t rm_st = 0;
      if (tinynv_gsp_rm_control_as(&core->gpu, TINYNV_RM_PRIV_ROOT, core->gpu.gsp.subdevice,
                                   TINYNV_CTRL_CMD_STATIC_KGR_GET_INFO, info, sizeof(*info), &rm_st) == 0 &&
          rm_st == 0) {
        const tinynv_gr_info_t *il = info->engineInfo[0].infoList;
        core->max_gpcs = il[TINYNV_GR_INFO_NUM_GPCS].data;
        core->max_tpc_per_gpc = il[TINYNV_GR_INFO_NUM_TPC_PER_GPC].data;
        core->max_sm_per_tpc = il[TINYNV_GR_INFO_NUM_SM_PER_TPC].data;
        core->max_warps_per_sm = il[TINYNV_GR_INFO_MAX_WARPS_PER_SM].data;
        core->sm_version = il[TINYNV_GR_INFO_SM_VERSION].data;
      }
      free(info);
    }
  }

  /* Arm GSP-RM sensors (non-fatal if unsupported). */
  if (tinynv_gsp_sensors_init(&core->gpu,
                              TINYNV_RUSD_POLL_THERMAL | TINYNV_RUSD_POLL_POWER |
                              TINYNV_RUSD_POLL_CLOCK | TINYNV_RUSD_POLL_PERF,
                              1000)) {
    fw_plat_log(plat, FW_LOG_WARN, "sensors unavailable (%s); continuing", tinynv_last_error());
  } else {
    fw_plat_log(plat, FW_LOG_INFO, "sensors armed (RUSD polling at 1000 ms)");
  }

  /* Read the board power limit range before any limit is applied. */
  power_limits_query(core);

  /* Apply configured or persisted power mode after GSP boot (and on recovery reboots). */
  if (fw_core_apply_startup_power(core)) {
    goto fail;
  }

  core->booted = 1;
  core->boot_count++;
  fw_plat_log(plat, FW_LOG_INFO, "%s ready: GSP-RM up, WPR2=[%#llx, %#llx)",
              core->gpu.dev.chip_name, (unsigned long long)core->wpr2_lo, (unsigned long long)core->wpr2_hi);
  return 0;

fail:
  fw_plat_log(plat, FW_LOG_ERR, "GPU boot failed: %s", tinynv_last_error());
  return -1;
}

void fw_core_idle_tick(fw_core_t *core) {
  if (!core || !core->booted) return;
  tinynv_dev_restore_decode(&core->gpu.dev);
  if (tinynv_gsp_poll(&core->gpu)) {
    fw_plat_log(core->plat, FW_LOG_WARN, "GSP reported error/fault while idle (err_fn=%u)", core->gpu.gsp.err_fn);
  }
  if (core->gpu.gsp.rusd_armed && !core->sensors_logged) {
    tinynv_rusd_t rusd;
    if (tinynv_gsp_sensors_read(&core->gpu, &rusd) == 0 &&
        (rusd.temperatures[0].ts || rusd.avgPowerUsage.ts || rusd.clkPublicDomainInfos.ts)) {
      core->sensors_logged = 1;
      fw_plat_log(core->plat, FW_LOG_INFO,
                  "sensors live: gpu_temp=%.1f C, power=%.1f W, gpc_clk=%u MHz, pstate=P%u",
                  rusd.temperatures[0].ts ? (double)rusd.temperatures[0].temperature / 256.0 : 0.0,
                  rusd.avgPowerUsage.ts ? (double)rusd.avgPowerUsage.averageGpuPower / 1000.0 : 0.0,
                  rusd.clkPublicDomainInfos.ts ? rusd.clkPublicDomainInfos.targetClkMHz[0] : 0u,
                  rusd.perfCurrentPstate.ts ? rusd.perfCurrentPstate.currentPstate : 0u);
    }
  }
}

void fw_core_channel_kick(fw_core_t *core, uint64_t fifo_paddr, uint64_t ring_off, uint64_t gpput_off,
                          uint32_t gpput, uint32_t slot, uint64_t entry, int write_entry, uint32_t token) {
  if (!core || !core->booted) return;
  tinynv_dev_t *d = &core->gpu.dev;
  if (write_entry) {
    nv_wr_block(&d->vram, fifo_paddr + ring_off + (uint64_t)slot * 8u, &entry, sizeof(entry));
  }
  nv_wr32(&d->vram, fifo_paddr + gpput_off, gpput);
  (void)nv_rd32(&d->vram, fifo_paddr + gpput_off);
  tinynv_wr32(d, TINYNV_DOORBELL, token);
}

static int fw_core_shutdown_impl(fw_core_t *core, int reset_power);

int fw_core_recover(fw_core_t *core) {
  if (!core || !core->plat || core->active_sessions) return -1;
  fw_plat_t *plat = core->plat;
  int saved_power_mode = core->power_mode;
  int saved_power_explicit = core->power_explicit;

  fw_plat_log(plat, FW_LOG_WARN, "initiating GPU recovery (cold reset + GSP-RM reboot)...");
  if (core->opened && core->gpu.gsp.up &&
      tinynv_rd32(&core->gpu.dev, NV_PMC_BOOT_0) == 0xffffffffu) {
    fw_plat_log(plat, FW_LOG_WARN, "GPU off bus (BOOT_0=0xffffffff); skipping firmware unload before reset");
    core->gpu.gsp.up = 0;
  }
  (void)fw_core_shutdown_impl(core, 0);
  if (plat->ops->reset_flr) (void)plat->ops->reset_flr(plat);
  core->reset_count++;
  core->power_mode = saved_power_mode;
  core->power_explicit = saved_power_explicit;
  return fw_core_boot(core, plat);
}

static void free_vmap_host_metadata(tinynv_gpu_t *g, tinynv_vmap_t *m) {
  if (m->in_sysmem && m->dma.va) g->dev.pci->dma_free(g->dev.pci, &m->dma);
  free(m->ranges);
  memset(m, 0, sizeof(*m));
}

static int fw_core_shutdown_impl(fw_core_t *core, int reset_power) {
  int rc = 0;
  if (!core) return 0;

  if (core->opened) {
    tinynv_gpu_t *g = &core->gpu;
    if (g->gsp.up) {
      if (reset_power && core->power_mode != FW_RM_POWER_MODE_DEFAULT && !g->mm.wedged) {
        int prc = fw_core_power_set(core, FW_RM_POWER_MODE_DEFAULT, NULL, NULL);
        if (prc != FW_RM_OK) {
          fw_plat_log(core->plat, FW_LOG_WARN, "power reset to default on shutdown failed (tnrm=%d)", prc);
          core->power_mode = FW_RM_POWER_MODE_DEFAULT;
        }
      }
      if (reset_power && core->power_limit_mw && !g->mm.wedged) {
        int lrc = fw_core_power_limit_set(core, 0);
        if (lrc != FW_RM_OK) {
          fw_plat_log(core->plat, FW_LOG_WARN, "power limit reset to default on shutdown failed (tnrm=%d: %s)",
                      lrc, tinynv_last_error());
          core->power_limit_mw = 0;
        }
      }
      if (tinynv_gpu_unload(g)) {
        fw_plat_log(core->plat, FW_LOG_ERR, "clean unload failed: %s", tinynv_last_error());
        rc = -1;
      } else {
        uint32_t wpr2 = tinynv_rd32(&g->dev, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
        fw_plat_log(core->plat, wpr2 == 0 ? FW_LOG_INFO : FW_LOG_ERR,
                    "unload verified: NV_PFB_PRI_MMU_WPR2_ADDR_HI=0x%x", wpr2);
        if (wpr2 != 0) rc = -1;
      }
    }

    tinynv_dev_quiesce(&g->dev);
    tinynv_gsp_fini(g);
    tinynv_flcn_fini(g);

    free_vmap_host_metadata(g, &g->gsp.rusd_mem);
    free_vmap_host_metadata(g, &g->gsp.gpfifo);
    free_vmap_host_metadata(g, &g->gsp.ramfc);
    if (g->gsp.mthdbuf.size) tinynv_free_boot_mem(&g->mm, &g->gsp.mthdbuf);
    for (int i = 0; i < g->gsp.ngrctx; i++) free_vmap_host_metadata(g, &g->gsp.grctx[i]);

    tinynv_tlsf_free_all(g->mm.boot.alloc);
    tinynv_tlsf_free_all(g->mm.ptable.alloc);
    tinynv_tlsf_free_all(g->mm.bar_vis.alloc);
    tinynv_tlsf_free_all(g->mm.pa.alloc);
    tinynv_tlsf_free_all(g->mm.va);
    core->opened = 0;
    core->booted = 0;
  }

  if (core->pci.close) core->pci.close(&core->pci);
  return rc;
}

int fw_core_shutdown(fw_core_t *core) {
  return fw_core_shutdown_impl(core, 1);
}

int fw_rm_status_to_tnrm(uint32_t rm_st) {
  switch (rm_st) {
  case 0x00: return FW_RM_OK;
  case 0x03: return FW_RM_ERR_BUSY;
  case 0x1a: /* NV_ERR_INVALID_CLASS */
  case 0x1b: /* NV_ERR_INVALID_CLIENT */
  case 0x1c: /* NV_ERR_INVALID_COMMAND */
  case 0x1e: /* NV_ERR_INVALID_DATA */
  case 0x1f: /* NV_ERR_INVALID_ARGUMENT */
  case 0x22: /* NV_ERR_INVALID_OBJECT */
  case 0x25: /* NV_ERR_INVALID_PARAM_STRUCT */
  case 0x27: /* NV_ERR_INVALID_PARAMETER */
    return FW_RM_ERR_INVALID;
  case 0x37: /* NV_ERR_OBJECT_NOT_FOUND */
    return FW_RM_ERR_NOENT;
  case 0x40: /* NV_ERR_INSUFFICIENT_PERMISSIONS */
  case 0x52: /* NV_ERR_INVALID_ACCESS_TYPE */
    return FW_RM_ERR_ACCESS;
  case 0x51: /* NV_ERR_INSUFFICIENT_RESOURCES */
  case 0x59: /* NV_ERR_NO_MEMORY */
    return FW_RM_ERR_NOMEM;
  case 0x56: /* NV_ERR_NOT_SUPPORTED */
    return FW_RM_ERR_UNSUPPORTED;
  case 0x34: /* NV_ERR_NOT_READY */
  case 0x57: /* NV_ERR_INVALID_STATE */
    return FW_RM_ERR_STATE;
  case 0x65: /* NV_ERR_TIMEOUT */
  case 0x66: /* NV_ERR_TIMEOUT_RETRY */
    return FW_RM_ERR_TIMEOUT;
  default:
    return FW_RM_ERR_IO;
  }
}

const char *fw_power_mode_name(int mode) {
  switch (mode) {
  case FW_RM_POWER_MODE_DEFAULT: return "default";
  case FW_RM_POWER_MODE_LIMIT:   return "limit";
  case FW_RM_POWER_MODE_LOCK:    return "lock";
  default:                       return "unknown";
  }
}

int fw_rated_tdp_action_to_mode(uint32_t action) {
  switch (action) {
  case TINYNV_RATED_TDP_ACTION_FORCE_LIMIT: return FW_RM_POWER_MODE_LIMIT;
  case TINYNV_RATED_TDP_ACTION_FORCE_LOCK:  return FW_RM_POWER_MODE_LOCK;
  default:                                  return FW_RM_POWER_MODE_DEFAULT;
  }
}

static int mode_to_rated_tdp_action(int mode, uint32_t *action_out) {
  switch (mode) {
  case FW_RM_POWER_MODE_DEFAULT: *action_out = TINYNV_RATED_TDP_ACTION_DEFAULT;     return 0;
  case FW_RM_POWER_MODE_LIMIT:   *action_out = TINYNV_RATED_TDP_ACTION_FORCE_LIMIT; return 0;
  case FW_RM_POWER_MODE_LOCK:    *action_out = TINYNV_RATED_TDP_ACTION_FORCE_LOCK;  return 0;
  default: return -1;
  }
}

int fw_core_power_readback(fw_core_t *core, uint32_t *ctrl_input_out, uint32_t *status_output_out) {
  if (!core || !core->opened || !core->gpu.gsp.up) return FW_RM_ERR_STATE;
  tinynv_gpu_t *g = &core->gpu;

  uint32_t rb_input = 0;
  uint32_t rb_output = 0;
  uint32_t rb_vpstate = 0;
  int rb_valid = 0;

  tinynv_rated_tdp_control_t get_ctrl;
  memset(&get_ctrl, 0, sizeof(get_ctrl));
  get_ctrl.client = TINYNV_RATED_TDP_CLIENT_GLOBAL;
  uint32_t get_rm = 0;
  if (tinynv_gsp_rm_control_as(g, TINYNV_RM_PRIV_ROOT, g->gsp.subdevice,
                               TINYNV_CTRL_CMD_PERF_RATED_TDP_GET_CONTROL,
                               &get_ctrl, sizeof(get_ctrl), &get_rm) == 0 &&
      get_rm == 0) {
    rb_input = get_ctrl.input;
    rb_valid |= 1;
  } else if (get_rm != 0) {
    fw_plat_log(core->plat, FW_LOG_WARN, "RATED_TDP_GET_CONTROL returned rm_status=%#x", get_rm);
  }

  tinynv_rated_tdp_status_t st_params;
  memset(&st_params, 0, sizeof(st_params));
  uint32_t st_rm = 0;
  if (tinynv_gsp_rm_control_as(g, TINYNV_RM_PRIV_ROOT, g->gsp.subdevice,
                               TINYNV_CTRL_CMD_PERF_RATED_TDP_GET_STATUS,
                               &st_params, sizeof(st_params), &st_rm) == 0 &&
      st_rm == 0) {
    rb_output = st_params.output;
    rb_vpstate = st_params.outputVPstate;
    rb_valid |= 2;
  } else if (st_rm != 0) {
    /* 570.144 GSP-RM returns NV_ERR_NOT_SUPPORTED (0x56) for GET_STATUS; keep quiet unless unexpected. */
    fw_plat_log(core->plat, st_rm == 0x56u ? FW_LOG_DBG : FW_LOG_WARN,
                "RATED_TDP_GET_STATUS returned rm_status=%#x", st_rm);
  }

  core->power_ctrl_input = rb_input;
  core->power_status_output = rb_output;
  core->power_status_vpstate = rb_vpstate;
  core->power_readback_valid = rb_valid;
  if (ctrl_input_out) *ctrl_input_out = rb_input;
  if (status_output_out) *status_output_out = rb_output;
  return (rb_valid & 1) ? FW_RM_OK : (get_rm ? fw_rm_status_to_tnrm(get_rm) : FW_RM_ERR_IO);
}

static uint32_t core_power_readback_mode(const fw_core_t *core) {
  if (core->power_readback_valid & 1) {
    return (uint32_t)fw_rated_tdp_action_to_mode(core->power_ctrl_input);
  }
  if (core->power_readback_valid & 2) {
    return (uint32_t)fw_rated_tdp_action_to_mode(core->power_status_output);
  }
  return (uint32_t)core->power_mode;
}

static uint32_t core_power_flags(const fw_core_t *core, uint32_t rb_mode) {
  uint32_t flags = 0;
  if (core->power_readback_valid & 1) flags |= FW_RM_POWER_FLAG_READBACK_VALID;
  if (core->power_readback_valid & 2) flags |= FW_RM_POWER_FLAG_STATUS_VALID;
  if (core->power_mode == FW_RM_POWER_MODE_DEFAULT) {
    if (!(core->power_readback_valid & 1) || rb_mode == FW_RM_POWER_MODE_DEFAULT) {
      flags |= FW_RM_POWER_FLAG_CONFIRMED;
    }
  } else if ((core->power_readback_valid & 1) && rb_mode == (uint32_t)core->power_mode) {
    flags |= FW_RM_POWER_FLAG_CONFIRMED;
  }
  return flags;
}

void fw_core_power_mode_text(const fw_core_t *core, char *buf, size_t cap) {
  if (!buf || cap == 0) return;
  if (!core) {
    snprintf(buf, cap, "unknown");
    return;
  }
  uint32_t rb_mode = core_power_readback_mode(core);
  uint32_t flags = core_power_flags(core, rb_mode);
  const char *req_name = fw_power_mode_name(core->power_mode);
  if (flags & FW_RM_POWER_FLAG_CONFIRMED) {
    snprintf(buf, cap, "%s", req_name);
  } else if (flags & FW_RM_POWER_FLAG_READBACK_VALID) {
    snprintf(buf, cap, "%s (requested; firmware read-back reports %s)",
             req_name, fw_power_mode_name((int)rb_mode));
  } else {
    snprintf(buf, cap, "%s (requested; firmware read-back unavailable)", req_name);
  }
}

int fw_core_power_set(fw_core_t *core, int mode, uint32_t *ctrl_input_out, uint32_t *status_output_out) {
  if (!core || !core->opened || !core->gpu.gsp.up) {
    (void)tinynv_fail("GPU firmware is not active");
    return FW_RM_ERR_STATE;
  }

  uint32_t action = 0;
  if (mode_to_rated_tdp_action(mode, &action) != 0) {
    (void)tinynv_fail("invalid power mode %d", mode);
    return FW_RM_ERR_INVALID;
  }

  tinynv_gpu_t *g = &core->gpu;
  tinynv_rated_tdp_control_t ctrl;
  memset(&ctrl, 0, sizeof(ctrl));
  ctrl.client = TINYNV_RATED_TDP_CLIENT_GLOBAL;
  ctrl.input = action;
  ctrl.vPstateType = TINYNV_RATED_TDP_VPSTATE_RATED_TDP;

  uint32_t rm_st = 0;
  if (tinynv_gsp_rm_control_as(g, TINYNV_RM_PRIV_ROOT, g->gsp.subdevice,
                               TINYNV_CTRL_CMD_PERF_RATED_TDP_SET_CONTROL,
                               &ctrl, sizeof(ctrl), &rm_st)) {
    return FW_RM_ERR_IO;
  }
  if (rm_st != 0) {
    (void)tinynv_fail("RATED_TDP_SET_CONTROL(%s, action=%u) failed (rm_status=%#x)",
                      fw_power_mode_name(mode), action, rm_st);
    return fw_rm_status_to_tnrm(rm_st);
  }

  /* SET_CONTROL succeeded; remember requested mode even when firmware GET_CONTROL reports DEFAULT. */
  uint32_t rb_input = action, rb_output = action;
  (void)fw_core_power_readback(core, &rb_input, &rb_output);

  core->power_mode = mode;
  if (ctrl_input_out) *ctrl_input_out = (core->power_readback_valid & 1) ? core->power_ctrl_input : action;
  if (status_output_out) *status_output_out = (core->power_readback_valid & 2) ? core->power_status_output : action;

  char mode_text[sizeof(((fw_rm_power_get_resp_t *)0)->mode_text)];
  fw_core_power_mode_text(core, mode_text, sizeof(mode_text));
  uint32_t flags = core_power_flags(core, core_power_readback_mode(core));
  int confirmed = (flags & FW_RM_POWER_FLAG_CONFIRMED) != 0;
  fw_plat_log(core->plat, confirmed ? FW_LOG_INFO : FW_LOG_WARN,
              "power mode=%s (%s; action=%u, get_ctrl=%u, status_out=%u, vpstate=%u, rb_valid=%#x)",
              mode_text, confirmed ? "confirmed" : "unconfirmed",
              action, core->power_ctrl_input,
              core->power_status_output, core->power_status_vpstate, core->power_readback_valid);
  return FW_RM_OK;
}

static int apply_startup_mode(fw_core_t *core);

int fw_core_apply_startup_power(fw_core_t *core) {
  if (!core) return -1;
  if (apply_startup_mode(core)) return -1;
  if (core->power_limit_mw) {
    uint32_t want = core->power_limit_mw;
    int lrc = fw_core_power_limit_set(core, want);
    if (lrc != FW_RM_OK) {
      /* Not fatal: the card keeps its default limit and status reports no requested limit. */
      fw_plat_log(core->plat, FW_LOG_ERR, "startup power limit %.1f W rejected (tnrm=%d: %s); keeping the default",
                  want / 1000.0, lrc, tinynv_last_error());
      core->power_limit_mw = 0;
    }
  }
  return 0;
}

static int apply_startup_mode(fw_core_t *core) {
  if (core->power_mode == FW_RM_POWER_MODE_DEFAULT && !core->power_explicit) return 0;

  int prc = fw_core_power_set(core, core->power_mode, NULL, NULL);
  if (prc != FW_RM_OK) {
    fw_plat_log(core->plat, FW_LOG_ERR, "initial power mode %s failed (tnrm=%d: %s)",
                fw_power_mode_name(core->power_mode), prc, tinynv_last_error());
    return -1;
  }

  char mode_text[sizeof(((fw_rm_power_get_resp_t *)0)->mode_text)];
  fw_core_power_mode_text(core, mode_text, sizeof(mode_text));
  uint32_t flags = core_power_flags(core, core_power_readback_mode(core));
  if (!(flags & FW_RM_POWER_FLAG_CONFIRMED)) {
    fw_plat_log(core->plat, FW_LOG_WARN,
                "startup power mode=%s (unconfirmed by firmware read-back; continuing)",
                mode_text);
  }
  return 0;
}

/*
 * Board power limit (the value `nvidia-smi -pl` sets).
 *
 * These PMGR controls are not in NVIDIA's public headers. The command IDs and parameter layouts were captured from
 * `nvidia-smi -q -d POWER` and `nvidia-smi -pl 250|300|350` on Linux with an RTX 3090 (GA102):
 *   - FW_PMGR_CTRL_POLICY_INFO returns a policy table; the board policy carries {min, default, max} in mW
 *     (100000 / 350000 / 385000 on that card, at byte offset 0x228 of 8620).
 *   - FW_PMGR_CTRL_SET_LIMIT takes {FW_PMGR_LIMIT_INPUT, limit_mw, 0}; only limit_mw changed between captures.
 * The enforced limit is read back from the RUSD shared page (powerLimitGpu.enforcedmW), as nvidia-smi does.
 */
#define FW_PMGR_CTRL_POLICY_INFO  0x2080a618u
#define FW_PMGR_POLICY_INFO_SIZE  8620u
#define FW_PMGR_CTRL_SET_LIMIT    0x2080e61eu
#define FW_PMGR_LIMIT_INPUT       0x0000fe01u
#define FW_PMGR_LIMIT_FLOOR_MW    10000u   /* plausibility bounds for locating {min, default, max} */
#define FW_PMGR_LIMIT_CEIL_MW     1500000u

typedef struct {
  uint32_t input;     /* FW_PMGR_LIMIT_INPUT, as sent by nvidia-smi */
  uint32_t limit_mw;
  uint32_t reserved;  /* 0 */
} fw_pmgr_set_limit_t;
_Static_assert(sizeof(fw_pmgr_set_limit_t) == 12, "fw_pmgr_set_limit_t size");

/* Locate the board policy's {min, default, max} triple. Accept it only when exactly one plausible triple exists. */
static void power_limits_query(fw_core_t *core) {
  core->power_limit_default_mw = core->power_limit_min_mw = core->power_limit_max_mw = 0;
  uint32_t *info = calloc(1, FW_PMGR_POLICY_INFO_SIZE);
  if (!info) return;
  uint32_t rm_st = 0;
  if (tinynv_gsp_rm_control_as(&core->gpu, TINYNV_RM_PRIV_ROOT, core->gpu.gsp.subdevice, FW_PMGR_CTRL_POLICY_INFO,
                               info, FW_PMGR_POLICY_INFO_SIZE, &rm_st) || rm_st != 0) {
    fw_plat_log(core->plat, FW_LOG_WARN, "power limit range unavailable (policy info rm_status=%#x)", rm_st);
    free(info);
    return;
  }
  size_t words = FW_PMGR_POLICY_INFO_SIZE / 4u, found = 0, at = 0;
  for (size_t i = 0; i + 2 < words; i++) {
    uint32_t lo = info[i], def = info[i + 1], hi = info[i + 2];
    if (lo >= FW_PMGR_LIMIT_FLOOR_MW && lo < def && def <= hi && hi <= FW_PMGR_LIMIT_CEIL_MW) {
      if (!found++) at = i;
    }
  }
  if (found == 1) {
    core->power_limit_min_mw = info[at];
    core->power_limit_default_mw = info[at + 1];
    core->power_limit_max_mw = info[at + 2];
    fw_plat_log(core->plat, FW_LOG_INFO, "power limit range: %.1f-%.1f W, default %.1f W (policy info +%#zx)",
                core->power_limit_min_mw / 1000.0, core->power_limit_max_mw / 1000.0,
                core->power_limit_default_mw / 1000.0, at * 4u);
  } else {
    fw_plat_log(core->plat, FW_LOG_WARN, "power limit range not identified (%zu candidates in policy info)", found);
  }
  free(info);
}

int fw_core_power_limit_set(fw_core_t *core, uint32_t mw) {
  if (!core || !core->opened || !core->gpu.gsp.up) {
    (void)tinynv_fail("GPU firmware is not active");
    return FW_RM_ERR_STATE;
  }
  uint32_t target = mw ? mw : core->power_limit_default_mw;
  if (!target) {
    if (!core->power_limit_mw) return FW_RM_OK; /* nothing was changed, so the default is in effect */
    (void)tinynv_fail("board default power limit unknown; restart the server to restore it");
    return FW_RM_ERR_UNSUPPORTED;
  }
  if (core->power_limit_min_mw && core->power_limit_max_mw &&
      (target < core->power_limit_min_mw || target > core->power_limit_max_mw)) {
    (void)tinynv_fail("power limit %.1f W is outside the supported range %.1f-%.1f W", target / 1000.0,
                      core->power_limit_min_mw / 1000.0, core->power_limit_max_mw / 1000.0);
    return FW_RM_ERR_INVALID;
  }

  fw_pmgr_set_limit_t p = {.input = FW_PMGR_LIMIT_INPUT, .limit_mw = target, .reserved = 0};
  uint32_t rm_st = 0;
  if (tinynv_gsp_rm_control_as(&core->gpu, TINYNV_RM_PRIV_ROOT, core->gpu.gsp.subdevice, FW_PMGR_CTRL_SET_LIMIT,
                               &p, sizeof(p), &rm_st)) {
    return FW_RM_ERR_IO;
  }
  if (rm_st != 0) {
    (void)tinynv_fail("firmware rejected power limit %.1f W (rm_status=%#x)", target / 1000.0, rm_st);
    return fw_rm_status_to_tnrm(rm_st);
  }
  core->power_limit_mw = mw;
  fw_plat_log(core->plat, FW_LOG_INFO, "power limit set to %.1f W%s", target / 1000.0,
              mw ? "" : " (default)");
  return FW_RM_OK;
}

static uint32_t map_throttle_mask(uint32_t rm_mask) {
  uint32_t out = 0;
  if (rm_mask & (1u << 0)) out |= FW_RM_THROTTLE_IDLE;
  if (rm_mask & (1u << 1)) out |= FW_RM_THROTTLE_APP_CLOCK;
  if (rm_mask & (1u << 2)) out |= FW_RM_THROTTLE_POWER_CAP;
  if (rm_mask & (1u << 3)) out |= FW_RM_THROTTLE_HW_SLOWDOWN;
  if (rm_mask & (1u << 4)) out |= FW_RM_THROTTLE_SYNC_BOOST;
  if (rm_mask & (1u << 5)) out |= FW_RM_THROTTLE_THERMAL_SW;
  if (rm_mask & (1u << 6)) out |= FW_RM_THROTTLE_THERMAL_HW;
  if (rm_mask & (1u << 7)) out |= FW_RM_THROTTLE_POWER_BRAKE;
  if (rm_mask & (1u << 8)) out |= FW_RM_THROTTLE_DISPLAY_CLOCK;
  return out;
}

int fw_core_fill_hello(const fw_core_t *core, uint32_t session_seq, fw_rm_hello_resp_t *hr) {
  if (!core || !core->booted || !hr) return FW_RM_ERR_STATE;
  const tinynv_dev_t *d = &core->gpu.dev;
  const tinynv_mm_t *mm = &core->gpu.mm;
  memset(hr, 0, sizeof(*hr));
  hr->chip_id = d->chip_id;
  hr->arch = d->architecture;
  hr->impl = d->implementation;
  hr->sm_ver = core->sm_version;
  hr->vram_total = d->vram_size;
  hr->vram_managed = mm->pa.base + mm->pa.size;
  hr->bar1_size = d->vram.size;
  hr->classes[0] = 0; /* reserved: gpfifo RM class is server-internal */
  hr->classes[1] = d->class_compute;
  hr->classes[2] = d->class_dma_copy;
  hr->die_geom[0] = core->max_gpcs;
  hr->die_geom[1] = core->max_tpc_per_gpc;
  hr->die_geom[2] = core->max_sm_per_tpc;
  hr->die_geom[3] = core->max_warps_per_sm;
  hr->mmu_ver = (uint32_t)d->mmu_ver;
  hr->session_seq = session_seq;
  hr->caps_mask = FW_RM_CAP_SYSMEM_CMD | FW_RM_CAP_SYSMEM_GPFIFO | FW_RM_CAP_POWER_TEXT | FW_RM_CAP_POWER_LIMIT |
                  FW_RM_CAP_VMM;
  if (core->max_clients > 1) hr->caps_mask |= FW_RM_CAP_MULTI_CLIENT;
  if (core->plat && core->plat->ops && core->plat->ops->dma_import) hr->caps_mask |= FW_RM_CAP_SYSMEM_IMPORT;
  snprintf(hr->fw_ver, sizeof(hr->fw_ver), "%s", TINYNV_FW_VER);
  snprintf(hr->chip_name, sizeof(hr->chip_name), "%s", d->chip_name);
  return FW_RM_OK;
}

int fw_core_fill_mem_info(fw_core_t *core, fw_rm_mem_info_resp_t *mi) {
  if (!core || !core->booted || !mi) return FW_RM_ERR_STATE;
  const tinynv_mm_t *mm = &core->gpu.mm;
  memset(mi, 0, sizeof(*mi));
  mi->pa_total = mm->pa.size;
  mi->pa_free = mm->pa.alloc ? (mm->pa.size - tinynv_tlsf_used(mm->pa.alloc)) : 0;
  mi->bar_vis_total = mm->bar_vis.alloc ? mm->bar_vis.size : 0;
  mi->bar_vis_free = mm->bar_vis.alloc ? (mm->bar_vis.size - tinynv_tlsf_used(mm->bar_vis.alloc)) : 0;
  mi->ptable_total = mm->ptable.alloc ? mm->ptable.size : 0;
  mi->ptable_free = mm->ptable.alloc ? (mm->ptable.size - tinynv_tlsf_used(mm->ptable.alloc)) : 0;
  size_t tot = 0, used = 0, bytes = 0;
  fw_core_dma_stats(core, &tot, &used, &bytes);
  mi->dma_slots_total = (uint32_t)tot;
  mi->dma_slots_in_use = (uint32_t)used;
  mi->dma_pinned_bytes = (uint64_t)bytes;
  mi->reset_count = core->reset_count;
  mi->boot_count = core->boot_count;
  return FW_RM_OK;
}

int fw_core_fill_gsp_info(fw_core_t *core, fw_rm_gsp_info_resp_t *gi) {
  if (!core || !core->booted || !gi) return FW_RM_ERR_STATE;
  uint64_t fheap = 0;
  if (tinynv_gsp_free_heap(&core->gpu, &fheap)) fheap = 0;
  memset(gi, 0, sizeof(*gi));
  gi->free_heap = fheap;
  gi->wpr2_lo = core->wpr2_lo;
  gi->wpr2_hi = core->wpr2_hi;
  gi->vram_size = core->gpu.dev.vram_size;
  gi->managed_end = core->gpu.mm.pa.base + core->gpu.mm.pa.size;
  gi->reset_count = core->reset_count;
  gi->boot_count = core->boot_count;
  size_t tot = 0, used = 0;
  fw_core_dma_stats(core, &tot, &used, NULL);
  gi->dma_slots_total = (uint32_t)tot;
  gi->dma_slots_in_use = (uint32_t)used;
  return FW_RM_OK;
}

int fw_core_fill_sensors(fw_core_t *core, fw_rm_sensors_resp_t *sr) {
  if (!core || !core->booted || !sr) return FW_RM_ERR_NODATA;
  tinynv_rusd_t rusd;
  if (tinynv_gsp_sensors_read(&core->gpu, &rusd)) return FW_RM_ERR_NODATA;
  memset(sr, 0, sizeof(*sr));
  if (rusd.temperatures[0].ts && rusd.temperatures[0].ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_GPU_TEMP;
    sr->gpu_temp_mc = (int32_t)(((int64_t)rusd.temperatures[0].temperature * 1000) / 256);
  }
  if (rusd.temperatures[1].ts && rusd.temperatures[1].ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_MEM_TEMP;
    sr->mem_temp_mc = (int32_t)(((int64_t)rusd.temperatures[1].temperature * 1000) / 256);
  }
  if (rusd.avgPowerUsage.ts && rusd.avgPowerUsage.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_POWER;
    sr->gpu_power_mw = rusd.avgPowerUsage.averageGpuPower;
    sr->mem_power_mw = rusd.avgPowerUsage.averageMemoryPower;
  }
  if (rusd.powerLimitGpu.ts && rusd.powerLimitGpu.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_POWER_LIMIT;
    sr->power_limit_mw = rusd.powerLimitGpu.enforcedmW;
  }
  if (rusd.clkPublicDomainInfos.ts && rusd.clkPublicDomainInfos.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_CLOCKS;
    sr->graphics_mhz = rusd.clkPublicDomainInfos.targetClkMHz[0];
    sr->memory_mhz = rusd.clkPublicDomainInfos.targetClkMHz[1];
    sr->video_mhz = rusd.clkPublicDomainInfos.targetClkMHz[2];
    sr->sm_mhz = rusd.clkPublicDomainInfos.targetClkMHz[3];
  }
  if (rusd.perfDevUtil.ts && rusd.perfDevUtil.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_UTIL;
    sr->gpu_busy_pct = rusd.perfDevUtil.gpuPercentBusy;
    sr->mem_busy_pct = rusd.perfDevUtil.memoryPercentBusy;
  }
  if (rusd.perfCurrentPstate.ts && rusd.perfCurrentPstate.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_PSTATE;
    sr->pstate = rusd.perfCurrentPstate.currentPstate;
  }
  if (rusd.clkThrottleReason.ts && rusd.clkThrottleReason.ts != TINYNV_RUSD_TS_WRITING) {
    sr->valid_mask |= FW_RM_SENS_THROTTLE;
    sr->throttle_mask = map_throttle_mask(rusd.clkThrottleReason.reasonMask);
  }
  return FW_RM_OK;
}

int fw_core_fill_power_get(fw_core_t *core, fw_rm_power_get_resp_t *pg) {
  if (!core || !core->booted || !pg) return FW_RM_ERR_STATE;
  memset(pg, 0, sizeof(*pg));
  int src = fw_core_fill_sensors(core, &pg->sensors);
  if (src != FW_RM_OK && src != FW_RM_ERR_NODATA) return src;
  pg->mode = (uint32_t)core->power_mode;
  pg->readback_mode = core_power_readback_mode(core);
  pg->flags = core_power_flags(core, pg->readback_mode);
  fw_core_power_mode_text(core, pg->mode_text, sizeof(pg->mode_text));
  return FW_RM_OK;
}

int fw_core_fill_power_limits(fw_core_t *core, fw_rm_power_limits_resp_t *pl) {
  if (!core || !core->booted || !pl) return FW_RM_ERR_STATE;
  memset(pl, 0, sizeof(*pl));
  pl->requested_mw = core->power_limit_mw;
  pl->default_mw = core->power_limit_default_mw;
  pl->min_mw = core->power_limit_min_mw;
  pl->max_mw = core->power_limit_max_mw;
  if (pl->min_mw && pl->max_mw) pl->flags |= FW_RM_POWER_LIMIT_FLAG_RANGE_VALID;
  fw_rm_sensors_resp_t sr;
  if (fw_core_fill_sensors(core, &sr) == FW_RM_OK && (sr.valid_mask & FW_RM_SENS_POWER_LIMIT)) {
    pl->enforced_mw = sr.power_limit_mw;
    pl->flags |= FW_RM_POWER_LIMIT_FLAG_ENFORCED_VALID;
  }
  return FW_RM_OK;
}

int fw_ioreg_collect(fw_core_t *core, int client_connected, uint32_t session_seq,
                     int shutting_down, fw_ioreg_snapshot_t *out) {
  if (!core || !out) return -1;
  memset(out, 0, sizeof(*out));

  fw_rm_hello_resp_t hr;
  if (fw_core_fill_hello(core, session_seq, &hr) != FW_RM_OK) return -1;

  snprintf(out->chip_name, sizeof(out->chip_name), "%s", hr.chip_name);
  if (hr.sm_ver == 0xa04u) {
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%s (sm_120)", hr.chip_name);
  } else if (hr.sm_ver >= 0x100u) {
    uint32_t maj = (hr.sm_ver >> 8) & 0xffu;
    uint32_t lo = hr.sm_ver & 0xffu;
    uint32_t min = lo > 0xfu ? (lo >> 4) : lo;
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%s (sm_%u%u)", hr.chip_name, maj, min);
  } else if (hr.sm_ver != 0) {
    uint32_t maj = (hr.sm_ver >> 4) & 0xfu;
    uint32_t min = hr.sm_ver & 0xfu;
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%s (sm_%u%u)", hr.chip_name, maj, min);
  } else {
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", hr.chip_name);
  }
  snprintf(out->fw_ver, sizeof(out->fw_ver), "%s", hr.fw_ver);
  out->chip_id = hr.chip_id;
  out->sm_ver = hr.sm_ver;
  out->session_seq = session_seq;
  out->client_connected = client_connected ? 1 : 0;
  out->shutting_down = shutting_down ? 1 : 0;

  fw_rm_mem_info_resp_t mi;
  if (fw_core_fill_mem_info(core, &mi) == FW_RM_OK) {
    out->vram_total_bytes = mi.pa_total;
    out->vram_free_bytes = mi.pa_free;
    out->vram_used_bytes = mi.pa_total >= mi.pa_free ? mi.pa_total - mi.pa_free : 0;
    out->bar_vis_total_bytes = mi.bar_vis_total;
    out->bar_vis_free_bytes = mi.bar_vis_free;
    out->dma_pinned_bytes = mi.dma_pinned_bytes;
    out->dma_slots_in_use = mi.dma_slots_in_use;
    out->dma_slots_total = mi.dma_slots_total;
    out->boot_count = mi.boot_count;
    out->reset_count = mi.reset_count;
  }

  fw_rm_power_get_resp_t pg;
  if (fw_core_fill_power_get(core, &pg) == FW_RM_OK) {
    out->have_power_mode = 1;
    out->power_mode = pg.mode;
    out->power_readback_mode = pg.readback_mode;
    out->power_flags = pg.flags;
    snprintf(out->power_mode_text, sizeof(out->power_mode_text), "%s", pg.mode_text);
    out->sensors = pg.sensors;
  } else {
    (void)fw_core_fill_sensors(core, &out->sensors);
  }
  return 0;
}
