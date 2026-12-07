/*
 * macOS IOKit platform backend for tinygpu-fw-server.
 *
 * Wraps TinyGPUCompat.kext (IOServiceOpen, selectors 0..3, IOConnectMapMemory64,
 * kIOMessageServiceIsTerminated) and manages a server-side DMA shm pool so
 * kSelPrepareDMA handles are recycled across allocations and client sessions
 * rather than exhausting TinyGPUCompat's kMaxDMA = 512 limit.
 */
#include "fw_plat.h"
#include "fw_lock.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOMessage.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
  IOKIT_SEL_READ_CFG    = 0,
  IOKIT_SEL_WRITE_CFG   = 1,
  IOKIT_SEL_RESET       = 2,
  IOKIT_SEL_PREPARE_DMA = 3,
};

extern int tinynv_mmio_strict; /* libtinynv/src/err.c */

#define IOKIT_MAX_DMA      512
#define IOKIT_DMA_MIN_SIZE 0x4000u
#define IOKIT_PAGE_SIZE    0x1000u
#define PCI_COMMAND        0x04u
#define PCI_COMMAND_MASTER 0x4u

typedef struct {
  void     *va;
  size_t    size;
  uint64_t *pages;
  size_t    npages;
  int       shm_fd;
  int       in_use;       /* for an imported slot: how many mappings hold it */
  int       imported;     /* another process's memory, pinned here for this card: never reused, never cleared */
  uint32_t  obj_id;       /* an imported slot's VM object, to find it again when the same buffer comes back */
  void     *map_base;     /* an imported slot's whole mapping: the kext's scratch area, then the buffer */
  size_t    map_len;
  char      shm_name[32];
} iokit_dma_slot_t;

typedef struct {
  io_connect_t          conn;
  int                   claim_fd;
  IONotificationPortRef notif_port;
  io_object_t           notif;
  void                (*on_gone)(void *ctx);
  void                 *gone_ctx;
  iokit_dma_slot_t      dma_pool[IOKIT_MAX_DMA];
  size_t                dma_count;
  size_t                dma_pinned_bytes;
} iokit_state_t;

static void iokit_log_msg(int level, const char *fmt, va_list ap) {
  const char *tag = "info";
  if (level == FW_LOG_ERR) tag = "error";
  else if (level == FW_LOG_WARN) tag = "warn";
  else if (level == FW_LOG_DBG) tag = "debug";
  fprintf(stderr, "fw-server[%s]: ", tag);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
}

static void on_service_interest(void *refcon, io_service_t svc, uint32_t msg, void *arg) {
  (void)svc;
  (void)arg;
  iokit_state_t *st = (iokit_state_t *)refcon;
  if (msg == kIOMessageServiceIsTerminated && st && st->on_gone) {
    st->on_gone(st->gone_ctx);
  }
}

static uint32_t iokit_cfg_read(fw_plat_t *p, uint32_t off, uint32_t size) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL) return 0xffffffffu;
  if ((size != 1 && size != 2 && size != 4) || off >= 0x1000u || off + size > 0x1000u) return 0xffffffffu;
  uint64_t in[2] = {off, size};
  uint64_t out[2] = {0, 0};
  uint32_t out_cnt = 2;
  if (IOConnectCallMethod(st->conn, IOKIT_SEL_READ_CFG, in, 2, NULL, 0, out, &out_cnt, NULL, NULL) != KERN_SUCCESS)
    return 0xffffffffu;
  return (uint32_t)out[0];
}

static void iokit_cfg_write(fw_plat_t *p, uint32_t off, uint32_t size, uint32_t val) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL) return;
  if ((size != 1 && size != 2 && size != 4) || off >= 0x1000u || off + size > 0x1000u) return;
  uint64_t in[3] = {off, size, val};
  IOConnectCallMethod(st->conn, IOKIT_SEL_WRITE_CFG, in, 3, NULL, 0, NULL, NULL, NULL, NULL);
}

static int iokit_open(fw_plat_t *p, const char *target, void (*on_gone)(void *ctx), void *gone_ctx) {
  uint64_t id = target ? strtoull(target, NULL, 16) : 0;
  if (!target) {
    fw_iokit_card_t *cards = NULL;
    size_t count = 0;
    if (fw_iokit_list_cards(&cards, &count) == 0 && count) id = cards[0].id;
    free(cards);
  }
  io_service_t svc = id ? IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(id)) : IO_OBJECT_NULL;
  if (!svc || !IOObjectConformsTo(svc, "TinyGPUCompat")) {
    if (svc) IOObjectRelease(svc);
    fw_plat_log(p, FW_LOG_ERR, "TinyGPUCompat card %016" PRIx64 " not found", id);
    return -ENODEV;
  }

  char lock_path[64];
  snprintf(lock_path, sizeof(lock_path), "/tmp/tinygpu-card-%016" PRIx64 ".lock", id);
  int claim = fw_lock(lock_path);
  if (claim < 0) {
    int error = errno;
    fw_plat_log(p, FW_LOG_ERR, "cannot claim card %016" PRIx64 ": %s (%s)", id, strerror(error), lock_path);
    IOObjectRelease(svc);
    return -error;
  }
  iokit_state_t *st = calloc(1, sizeof(*st));
  if (!st) {
    close(claim);
    IOObjectRelease(svc);
    return -ENOMEM;
  }
  st->claim_fd = claim;
  st->conn = IO_OBJECT_NULL;
  st->on_gone = on_gone;
  st->gone_ctx = gone_ctx;

  if (on_gone) {
    st->notif_port = IONotificationPortCreate(kIOMainPortDefault);
    if (st->notif_port) {
      IONotificationPortSetDispatchQueue(st->notif_port, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0));
      IOServiceAddInterestNotification(st->notif_port, svc, kIOGeneralInterest, on_service_interest, st, &st->notif);
    }
  }

  kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &st->conn);
  IOObjectRelease(svc);
  if (kr != KERN_SUCCESS || st->conn == IO_OBJECT_NULL) {
    fw_plat_log(p, FW_LOG_ERR, "IOServiceOpen for card %016" PRIx64 " failed: 0x%x", id, kr);
    if (st->notif) IOObjectRelease(st->notif);
    if (st->notif_port) IONotificationPortDestroy(st->notif_port);
    close(st->claim_fd);
    free(st);
    return -EIO;
  }

  /* strict MMIO (TINYNV_MMIO_STRICT=1): single 32-bit accesses, read-back and fence after each write, and an
     explicitly uncached BAR mapping. Read by libtinynv's inline accessors, see tinynv_pci.h. */
  {
    const char *e = getenv("TINYNV_MMIO_STRICT");
    tinynv_mmio_strict = (e && *e == '1') ? 1 : 0;
  }
  p->ctx = st;
  p->device_id = id;
  return 0;
}

static void iokit_close(fw_plat_t *p) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st) return;

  if (st->notif) {
    IOObjectRelease(st->notif);
    st->notif = IO_OBJECT_NULL;
  }
  if (st->notif_port) {
    IONotificationPortDestroy(st->notif_port);
    st->notif_port = NULL;
  }

  for (size_t i = 0; i < st->dma_count; i++) {
    iokit_dma_slot_t *s = &st->dma_pool[i];
    if (s->imported) { if (s->map_base) munmap(s->map_base, s->map_len); }
    else if (s->va && s->va != MAP_FAILED) munmap(s->va, s->size);
    if (s->shm_fd >= 0) close(s->shm_fd);
    if (s->shm_name[0]) shm_unlink(s->shm_name);
    free(s->pages);
  }

  if (st->conn != IO_OBJECT_NULL) {
    IOServiceClose(st->conn);
    st->conn = IO_OBJECT_NULL;
  }
  close(st->claim_fd);
  free(st);
  p->ctx = NULL;
}

static uint64_t read_bar_bus_addr(fw_plat_t *p, int bar) {
  uint32_t lo = iokit_cfg_read(p, 0x10u + 4u * (uint32_t)bar, 4);
  if (lo == 0xffffffffu || (lo & 0x1u)) return 0; /* invalid or I/O BAR */
  uint64_t phys = (uint64_t)(lo & ~0xfu);
  if ((lo & 0x6u) == 0x4u && bar + 1 < 6) {
    uint32_t hi = iokit_cfg_read(p, 0x10u + 4u * (uint32_t)(bar + 1), 4);
    if (hi != 0xffffffffu) phys |= ((uint64_t)hi << 32);
  }
  return phys;
}

static int iokit_bar_map(fw_plat_t *p, int bar, fw_plat_bar_t *out) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL || !out) return -EINVAL;
  if (bar < 0 || bar >= 6) return -EINVAL;

  mach_vm_address_t addr = 0;
  mach_vm_size_t size = 0;
  kern_return_t kr = IOConnectMapMemory64(st->conn, (uint32_t)bar, mach_task_self(), &addr, &size,
                                            kIOMapAnywhere | (tinynv_mmio_strict ? kIOMapInhibitCache : 0));
  if (kr != KERN_SUCCESS || !addr || !size) {
    fw_plat_log(p, FW_LOG_ERR, "IOConnectMapMemory64(BAR%d) failed: 0x%x", bar, kr);
    return -EIO;
  }

  *out = (fw_plat_bar_t){
      .ptr = (volatile uint32_t *)(uintptr_t)addr,
      .bus_addr = read_bar_bus_addr(p, bar),
      .size = (uint64_t)size,
      .priv = (void *)(intptr_t)bar,
  };
  return 0;
}

static void iokit_bar_unmap(fw_plat_t *p, fw_plat_bar_t *b) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!b) return;
  if (st && st->conn != IO_OBJECT_NULL && b->ptr) {
    uint32_t bar = (uint32_t)(intptr_t)b->priv;
    IOConnectUnmapMemory64(st->conn, bar, mach_task_self(), (mach_vm_address_t)(uintptr_t)b->ptr);
  }
  memset(b, 0, sizeof(*b));
}

static int iokit_bar_export_fd(fw_plat_t *p, int bar, uint64_t off, uint64_t size, int *fd_out, uint64_t *map_off) {
  (void)p;
  (void)bar;
  (void)off;
  (void)size;
  (void)fd_out;
  (void)map_off;
  return -ENOTSUP;
}

/*
 * Pick a free pooled slot for `want` bytes. Prefer exact size, then best-fit
 * within a 2x cap (or 64 KB for small allocs) so tiny allocations never consume
 * multi-megabyte slots; fall back to any larger free slot only when at kMaxDMA.
 */
static ssize_t pick_dma_pool_slot(const iokit_state_t *st, size_t want) {
  ssize_t best = -1, fallback = -1;
  size_t max_reuse = want < 0x10000u ? 0x10000u : want * 2u;
  for (size_t i = 0; i < st->dma_count; i++) {
    const iokit_dma_slot_t *s = &st->dma_pool[i];
    if (s->imported || s->in_use || s->size < want) continue;
    if (s->size == want) return (ssize_t)i;
    if (s->size <= max_reuse && (best < 0 || s->size < st->dma_pool[best].size)) best = (ssize_t)i;
    if (fallback < 0 || s->size < st->dma_pool[fallback].size) fallback = (ssize_t)i;
  }
  if (best >= 0) return best;
  if (st->dma_count >= IOKIT_MAX_DMA) return fallback;
  return -1;
}

static int alloc_new_dma_slot(fw_plat_t *p, iokit_state_t *st, size_t want, iokit_dma_slot_t **slot_out) {
  if (st->dma_count >= IOKIT_MAX_DMA) {
    fw_plat_log(p, FW_LOG_ERR, "DMA pool exhausted (%d/%d kext slots, %zu MiB pinned)",
                IOKIT_MAX_DMA, IOKIT_MAX_DMA, st->dma_pinned_bytes >> 20);
    return -ENOMEM;
  }

  size_t idx = st->dma_count;
  int fd = -1;
  void *va = MAP_FAILED;
  uint64_t *pages = NULL;
  char shm_name[32];

  snprintf(shm_name, sizeof(shm_name), "/tgfw_%u_%zu", (unsigned)getpid(), idx);
  shm_unlink(shm_name);
  if ((fd = shm_open(shm_name, O_CREAT | O_RDWR, 0600)) < 0) {
    fw_plat_log(p, FW_LOG_ERR, "shm_open(%s) failed: %s", shm_name, strerror(errno));
    goto fail;
  }
  if (ftruncate(fd, (off_t)want) < 0) {
    fw_plat_log(p, FW_LOG_ERR, "ftruncate(%s, %zu) failed: %s", shm_name, want, strerror(errno));
    goto fail;
  }
  if ((va = mmap(NULL, want, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) {
    fw_plat_log(p, FW_LOG_ERR, "mmap(%s, %zu) failed: %s", shm_name, want, strerror(errno));
    goto fail;
  }

  /* Wire buffer in TinyGPUCompat; the kext writes [iova, len, ..., 0, 0] at the start of va. */
  uint64_t in[2] = {(uint64_t)(uintptr_t)va, (uint64_t)want};
  uint64_t nsegs = 0;
  uint32_t out_cnt = 1;
  kern_return_t kr = IOConnectCallScalarMethod(st->conn, IOKIT_SEL_PREPARE_DMA, in, 2, &nsegs, &out_cnt);
  if (kr != KERN_SUCCESS) {
    fw_plat_log(p, FW_LOG_ERR, "prepareDMA(%zu bytes) failed: 0x%x (slots=%zu)", want, kr, idx);
    goto fail;
  }

  size_t npages = want / IOKIT_PAGE_SIZE;
  pages = calloc(npages, sizeof(uint64_t));
  if (!pages) goto fail;

  const uint64_t *seg = (const uint64_t *)va;
  size_t n = 0;
  for (size_t i = 0; seg[2 * i + 1] && n < npages; i++) {
    for (uint64_t o = 0; o < seg[2 * i + 1] && n < npages; o += IOKIT_PAGE_SIZE) {
      pages[n++] = seg[2 * i] + o;
    }
  }
  if (n != npages) {
    fw_plat_log(p, FW_LOG_ERR, "prepareDMA(%zu bytes) returned %zu of %zu pages", want, n, npages);
    goto fail;
  }

  /* Clear the kext's inline segment table before exposing the buffer. */
  memset(va, 0, want);

  iokit_dma_slot_t *s = &st->dma_pool[idx];
  *s = (iokit_dma_slot_t){
      .va = va,
      .size = want,
      .pages = pages,
      .npages = npages,
      .shm_fd = fd,
      .in_use = 0,
  };
  snprintf(s->shm_name, sizeof(s->shm_name), "%s", shm_name);
  st->dma_count++;
  st->dma_pinned_bytes += want;
  *slot_out = s;
  return 0;

fail:
  free(pages);
  if (va != MAP_FAILED) munmap(va, want);
  if (fd >= 0) close(fd);
  shm_unlink(shm_name);
  return -ENOMEM;
}

static int iokit_dma_alloc(fw_plat_t *p, size_t size, fw_plat_dma_t *out) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL || !out || size == 0) return -EINVAL;

  size_t want = (size + IOKIT_PAGE_SIZE - 1u) & ~(size_t)(IOKIT_PAGE_SIZE - 1u);
  if (want < IOKIT_DMA_MIN_SIZE) want = IOKIT_DMA_MIN_SIZE;

  iokit_dma_slot_t *slot = NULL;
  ssize_t idx = pick_dma_pool_slot(st, want);
  if (idx >= 0) {
    slot = &st->dma_pool[idx];
    memset(slot->va, 0, want);
  } else {
    int rc = alloc_new_dma_slot(p, st, want, &slot);
    if (rc) return rc;
  }

  slot->in_use = 1;
  *out = (fw_plat_dma_t){
      .va = slot->va,
      .size = want,
      .pages = slot->pages,
      .npages = want / IOKIT_PAGE_SIZE,
      .export_fd = slot->shm_fd,
      .priv = slot,
  };
  return 0;
}

/* The VM object behind a mapping in this process: the same shared buffer mapped twice gives the same id. */
static int region_object_id(void *va, uint32_t *obj) {
  mach_vm_address_t a = (mach_vm_address_t)(uintptr_t)va;
  mach_vm_size_t sz = 0;
  vm_region_top_info_data_t info;
  mach_msg_type_number_t cnt = VM_REGION_TOP_INFO_COUNT;
  mach_port_t obj_name = MACH_PORT_NULL;
  kern_return_t kr = mach_vm_region(mach_task_self(), &a, &sz, VM_REGION_TOP_INFO, (vm_region_info_t)&info, &cnt,
                                    &obj_name);
  if (kr != KERN_SUCCESS || a != (mach_vm_address_t)(uintptr_t)va || !info.obj_id) return -1;
  *obj = info.obj_id;
  return 0;
}

/* Pin a buffer another card's server allocated, so this card can reach it. The kext only pins and maps; it cannot
 * unpin, and each pin takes one of its 512 slots. So an imported buffer stays pinned until the server exits, and the
 * slot is found again by its VM object when the same buffer is imported again (the owner's pool reuses its buffers,
 * so the set of buffers that can come here is bounded by that pool).
 *
 * The kext writes its page list over the start of whatever it pins. The buffer is someone else's and may be in use,
 * so it is never what the kext writes into: a private scratch area is mapped directly in front of it, the two are
 * pinned as one range, the list lands in the scratch area, and the scratch pages are dropped from the page list. The
 * scratch holds one 16-byte entry per page of the whole range (the worst case, one segment per page) up to the
 * kext's own cap of 16383 entries. */
static int iokit_dma_import(fw_plat_t *p, int fd, size_t size, fw_plat_dma_t *out) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL || !out || fd < 0 || size == 0) return -EINVAL;
  if (size & (IOKIT_PAGE_SIZE - 1u)) return -EINVAL;

  struct stat sb;
  if (fstat(fd, &sb) < 0 || sb.st_size < 0 || (uint64_t)sb.st_size < size) {
    fw_plat_log(p, FW_LOG_ERR, "import: the buffer is smaller than the %zu bytes asked for", size);
    return -EINVAL;
  }
  size_t npages = size / IOKIT_PAGE_SIZE;
  size_t spages = (npages + 1u + 254u) / 255u; /* s pages hold 256*s - 1 entries; s + npages are needed */
  if (spages > 64u) spages = 64u;              /* 64 pages hold the kext's 16384 entries */
  size_t scratch = spages * IOKIT_PAGE_SIZE, total = scratch + size;

  uint8_t *base = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (base == MAP_FAILED) {
    fw_plat_log(p, FW_LOG_ERR, "import: reserving %zu bytes failed: %s", total, strerror(errno));
    return -ENOMEM;
  }
  void *va = mmap(base + scratch, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
  uint32_t obj = 0;
  if (va != base + scratch || region_object_id(va, &obj)) {
    munmap(base, total);
    fw_plat_log(p, FW_LOG_ERR, "import: mapping the buffer failed: %s", va == MAP_FAILED ? strerror(errno) : "no VM object");
    return -ENOMEM;
  }

  iokit_dma_slot_t *slot = NULL;
  for (size_t i = 0; i < st->dma_count; i++) {
    iokit_dma_slot_t *s = &st->dma_pool[i];
    if (s->imported && s->obj_id == obj && s->size == size) { slot = s; break; }
  }
  if (slot) {
    munmap(base, total); /* already pinned through the slot's own mapping */
  } else {
    if (st->dma_count >= IOKIT_MAX_DMA) {
      munmap(base, total);
      fw_plat_log(p, FW_LOG_ERR, "import: DMA pool exhausted (%d kext slots)", IOKIT_MAX_DMA);
      return -ENOMEM;
    }
    uint64_t *pages = calloc(npages, sizeof(uint64_t));
    if (!pages) {
      munmap(base, total);
      return -ENOMEM;
    }
    uint64_t in[2] = {(uint64_t)(uintptr_t)base, (uint64_t)total};
    uint64_t nsegs = 0;
    uint32_t out_cnt = 1;
    kern_return_t kr = IOConnectCallScalarMethod(st->conn, IOKIT_SEL_PREPARE_DMA, in, 2, &nsegs, &out_cnt);
    if (kr != KERN_SUCCESS) {
      free(pages);
      munmap(base, total);
      fw_plat_log(p, FW_LOG_ERR, "import: prepareDMA(%zu bytes) failed: 0x%x", total, kr);
      return -ENOMEM;
    }
    /* the list, in the scratch area; its first spages pages are the scratch's own */
    const uint64_t *seg = (const uint64_t *)base;
    size_t skip = spages, n = 0, maxent = scratch / 16u;
    for (size_t i = 0; i < maxent && seg[2 * i + 1] && n < npages; i++)
      for (uint64_t o = 0; o < seg[2 * i + 1] && n < npages; o += IOKIT_PAGE_SIZE) {
        if (skip) { skip--; continue; }
        pages[n++] = seg[2 * i] + o;
      }
    /* the kext holds this pin from here on: the slot is recorded even if the list came out short, so it is never
     * pinned a second time, and its mapping stays for as long as the pin does */
    slot = &st->dma_pool[st->dma_count++];
    *slot = (iokit_dma_slot_t){.va = va, .size = size, .pages = pages, .npages = npages, .shm_fd = -1,
                               .imported = 1, .obj_id = obj, .map_base = base, .map_len = total};
    if (n != npages) {
      fw_plat_log(p, FW_LOG_ERR, "import: prepareDMA(%zu bytes) returned %zu of %zu pages", size, n, npages);
      slot->obj_id = 0; /* unusable: never matched again */
      return -EIO;
    }
  }

  slot->in_use++;
  *out = (fw_plat_dma_t){
      .va = slot->va,
      .size = slot->size,
      .pages = slot->pages,
      .npages = slot->npages,
      .export_fd = -1,
      .priv = slot,
  };
  return 0;
}

static void iokit_dma_free(fw_plat_t *p, fw_plat_dma_t *d) {
  (void)p;
  if (!d) return;
  iokit_dma_slot_t *slot = (iokit_dma_slot_t *)d->priv;
  if (slot && slot->imported) {
    /* the owner's memory: left as it is, and left pinned (the kext cannot unpin), for the next import of it */
    if (slot->in_use > 0) slot->in_use--;
  } else if (slot) {
    if (slot->va && d->size <= slot->size) memset(slot->va, 0, d->size);
    slot->in_use = 0;
  }
  memset(d, 0, sizeof(*d));
}

static void iokit_dma_stats(fw_plat_t *p, size_t *total_slots, size_t *in_use_slots, size_t *pinned_bytes) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  size_t total = 0, in_use = 0, bytes = 0;
  if (st) {
    total = st->dma_count;
    bytes = st->dma_pinned_bytes;
    for (size_t i = 0; i < st->dma_count; i++) {
      if (st->dma_pool[i].in_use) in_use++;
    }
    /* imported slots are pinned twice, not new memory: they count as slots but not as pinned bytes */
  }
  if (total_slots) *total_slots = total;
  if (in_use_slots) *in_use_slots = in_use;
  if (pinned_bytes) *pinned_bytes = bytes;
}

static int iokit_reset_flr(fw_plat_t *p) {
  iokit_state_t *st = (iokit_state_t *)p->ctx;
  if (!st || st->conn == IO_OBJECT_NULL) return -EINVAL;
  kern_return_t kr = IOConnectCallMethod(st->conn, IOKIT_SEL_RESET, NULL, 0, NULL, 0, NULL, NULL, NULL, NULL);
  return kr == KERN_SUCCESS ? 0 : -EIO;
}

static void iokit_quiesce_bus_master(fw_plat_t *p) {
  uint32_t cmd = iokit_cfg_read(p, PCI_COMMAND, 2);
  if (cmd == 0xffffffffu) return;
  iokit_cfg_write(p, PCI_COMMAND, 2, cmd & ~PCI_COMMAND_MASTER);
  (void)iokit_cfg_read(p, PCI_COMMAND, 2);
}

static uint64_t iokit_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void iokit_sleep_us(uint64_t us) {
  struct timespec ts = {
      .tv_sec = (time_t)(us / 1000000ULL),
      .tv_nsec = (long)((us % 1000000ULL) * 1000ULL),
  };
  nanosleep(&ts, NULL);
}

static const fw_plat_ops_t g_iokit_ops = {
    .open = iokit_open,
    .close = iokit_close,
    .cfg_read = iokit_cfg_read,
    .cfg_write = iokit_cfg_write,
    .bar_map = iokit_bar_map,
    .bar_unmap = iokit_bar_unmap,
    .bar_export_fd = iokit_bar_export_fd,
    .dma_alloc = iokit_dma_alloc,
    .dma_free = iokit_dma_free,
    .dma_import = iokit_dma_import,
    .dma_stats = iokit_dma_stats,
    .reset_flr = iokit_reset_flr,
    .quiesce_bus_master = iokit_quiesce_bus_master,
    .now_ns = iokit_now_ns,
    .sleep_us = iokit_sleep_us,
    .log_msg = iokit_log_msg,
};

const fw_plat_ops_t *fw_plat_iokit_ops(void) {
  return &g_iokit_ops;
}

static int card_path_cmp(const void *a, const void *b) {
  return strcmp(((const fw_iokit_card_t *)a)->path, ((const fw_iokit_card_t *)b)->path);
}

int fw_iokit_list_cards(fw_iokit_card_t **cards, size_t *count) {
  *cards = NULL;
  *count = 0;
  CFMutableDictionaryRef match = IOServiceMatching("TinyGPUCompat");
  if (!match) return -1;
  io_iterator_t iter = IO_OBJECT_NULL;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) return -1;

  int rc = 0;
  io_service_t svc;
  while ((svc = IOIteratorNext(iter))) {
    fw_iokit_card_t card = {0};
    kern_return_t id_rc = IORegistryEntryGetRegistryEntryID(svc, &card.id);
    io_string_t path;
    kern_return_t path_rc = IORegistryEntryGetPath(svc, kIOServicePlane, path);
    IOObjectRelease(svc);
    if (id_rc != KERN_SUCCESS || path_rc != KERN_SUCCESS) {
      rc = -1;
      break;
    }
    snprintf(card.path, sizeof(card.path), "%s", path);
    fw_iokit_card_t *list = realloc(*cards, (*count + 1) * sizeof(card));
    if (!list) {
      rc = -1;
      break;
    }
    *cards = list;
    list[(*count)++] = card;
  }
  IOObjectRelease(iter);
  if (rc) {
    free(*cards);
    *cards = NULL;
    *count = 0;
  } else if (*count > 1) {
    qsort(*cards, *count, sizeof(**cards), card_path_cmp);
  }
  return rc;
}
