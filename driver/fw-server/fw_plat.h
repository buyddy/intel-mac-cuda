/*
 * Portable platform abstraction for tinygpu-fw-server's firmware core.
 *
 * fw_core compiles as pure C11 with zero OS-specific headers (no IOKit,
 * CoreFoundation, or Mach) and reaches PCI config space, BAR MMIO, host DMA
 * buffers, reset, time, and logging exclusively through fw_plat_ops_t.
 */
#ifndef FW_PLAT_H
#define FW_PLAT_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

enum {
  FW_LOG_ERR  = 0,
  FW_LOG_WARN = 1,
  FW_LOG_INFO = 2,
  FW_LOG_DBG  = 3,
};

typedef struct fw_plat fw_plat_t;

typedef struct {
  volatile uint32_t *ptr; /* non-NULL when directly CPU-mapped in server VA */
  uint64_t bus_addr;      /* PCI BAR physical base (from config space, or 0) */
  uint64_t size;
  void *priv;
} fw_plat_bar_t;

typedef struct {
  void     *va;           /* server virtual address (mmap'd) */
  size_t    size;         /* actual wired size (page/granule rounded) */
  uint64_t *pages;        /* array of npages 4 KB IOVAs / physical pages */
  size_t    npages;
  int       export_fd;    /* POSIX shm/memfd passable via SCM_RIGHTS (or -1) */
  void     *priv;
} fw_plat_dma_t;

typedef struct {
  /* Discovery & lifecycle */
  int  (*open)(fw_plat_t *p, const char *target, void (*on_gone)(void *ctx), void *gone_ctx);
  void (*close)(fw_plat_t *p);

  /* PCI configuration space (size = 1, 2, or 4) */
  uint32_t (*cfg_read)(fw_plat_t *p, uint32_t off, uint32_t size);
  void     (*cfg_write)(fw_plat_t *p, uint32_t off, uint32_t size, uint32_t val);

  /* BAR mapping & optional client export (returns -ENOTSUP if unsupported) */
  int  (*bar_map)(fw_plat_t *p, int bar, fw_plat_bar_t *out);
  void (*bar_unmap)(fw_plat_t *p, fw_plat_bar_t *b);
  int  (*bar_export_fd)(fw_plat_t *p, int bar, uint64_t off, uint64_t size, int *fd_out, uint64_t *map_off);

  /* Host DMA memory (bidirectional IOVA, 4 KB page list, optional SCM_RIGHTS fd) */
  int  (*dma_alloc)(fw_plat_t *p, size_t size, fw_plat_dma_t *out);
  void (*dma_free)(fw_plat_t *p, fw_plat_dma_t *d);
  void (*dma_stats)(fw_plat_t *p, size_t *total_slots, size_t *in_use_slots, size_t *pinned_bytes);
  /* Optional: pin host memory another process shares by fd (size bytes from offset 0) for this device. The
   * result is freed with dma_free, which never clears it: the memory is its owner's. */
  int  (*dma_import)(fw_plat_t *p, int fd, size_t size, fw_plat_dma_t *out);

  /* Reset & bus control */
  int  (*reset_flr)(fw_plat_t *p);
  void (*quiesce_bus_master)(fw_plat_t *p);

  /* Time & logging */
  uint64_t (*now_ns)(void);
  void     (*sleep_us)(uint64_t us);
  void     (*log_msg)(int level, const char *fmt, va_list ap);
} fw_plat_ops_t;

struct fw_plat {
  const fw_plat_ops_t *ops;
  void *ctx;
  uint64_t device_id; /* IORegistry identity of the open device on macOS */
};

static inline void fw_plat_log(const fw_plat_t *p, int level, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));

static inline void fw_plat_log(const fw_plat_t *p, int level, const char *fmt, ...) {
  if (!p || !p->ops || !p->ops->log_msg) return;
  va_list ap;
  va_start(ap, fmt);
  p->ops->log_msg(level, fmt, ap);
  va_end(ap);
}

#ifdef __APPLE__
const fw_plat_ops_t *fw_plat_iokit_ops(void);
typedef struct {
  uint64_t id;
  char path[512];
} fw_iokit_card_t;

int fw_iokit_list_cards(fw_iokit_card_t **cards, size_t *count);
#endif

const fw_plat_ops_t *fw_plat_sysfs_ops(void);
const fw_plat_ops_t *fw_plat_stub_ops(void);

#endif /* FW_PLAT_H */
