/*
 * rmtrace: log the NVIDIA RM controls a Linux process sends through the stock driver.
 *
 * Purpose: capture the control IDs and parameter bytes that `nvidia-smi -pl <watts>` uses,
 * so tinygpu-fw-server can send the same controls to GSP-RM.
 *
 * Linux only. Build and run on a Linux host with the NVIDIA driver loaded (open or proprietary
 * kernel module; a driver close to GSP firmware 570.144 is best):
 *
 *   cc -O2 -fPIC -shared -o rmtrace.so rmtrace.c -ldl -lpthread
 *   sudo env LD_PRELOAD=$PWD/rmtrace.so RMTRACE_OUT=/tmp/pl300.log nvidia-smi -pl 300
 *
 * Environment:
 *   RMTRACE_OUT    log file (default: stderr)
 *   RMTRACE_MAX    max parameter bytes dumped per control (default 1024)
 *   RMTRACE_FILTER only dump controls whose command ID contains this hex substring, e.g. "2080e6"
 *
 * Each RM control is logged twice: "->" with the parameters sent, "<-" with the RM status and
 * the parameters returned. Every control is listed; RMTRACE_FILTER only limits the hex dumps.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#define NV_IOCTL_MAGIC        'F'
#define NV_ESC_RM_CONTROL     0x2A
#define NV_ESC_IOCTL_XFER_CMD 0xD3 /* NV_IOCTL_BASE (200) + 11 */

typedef struct {          /* NVOS54_PARAMETERS */
  uint32_t hClient;
  uint32_t hObject;
  uint32_t cmd;
  uint32_t flags;
  uint64_t params;        /* NvP64 */
  uint32_t paramsSize;
  uint32_t status;
} nvos54_t;

typedef struct {          /* nv_ioctl_xfer_t */
  uint32_t cmd;
  uint32_t size;
  uint64_t ptr;
} nv_xfer_t;

static int (*real_ioctl)(int, unsigned long, ...);
static pthread_mutex_t lk = PTHREAD_MUTEX_INITIALIZER;
static FILE *out;
static size_t max_dump = 1024;
static const char *filter;
static unsigned long seq;

static void init(void) {
  if (real_ioctl) return;
  real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
  const char *p = getenv("RMTRACE_OUT");
  out = p ? fopen(p, "a") : NULL;
  if (!out) out = stderr;
  setvbuf(out, NULL, _IOLBF, 0);
  if ((p = getenv("RMTRACE_MAX"))) max_dump = strtoul(p, NULL, 0);
  filter = getenv("RMTRACE_FILTER");
}

static void dump(const void *buf, size_t n) {
  const uint8_t *b = buf;
  if (n > max_dump) n = max_dump;
  for (size_t i = 0; i < n; i += 16) {
    fprintf(out, "    %04zx:", i);
    for (size_t j = i; j < i + 16 && j < n; j += 4) {
      uint32_t w = 0;
      memcpy(&w, b + j, (n - j) >= 4 ? 4 : n - j);
      fprintf(out, " %08x", w);
    }
    fputc('\n', out);
  }
}

static int want_dump(uint32_t cmd) {
  if (!filter) return 1;
  char hex[16];
  snprintf(hex, sizeof(hex), "%08x", cmd);
  return strstr(hex, filter) != NULL;
}

static void log_ctrl(const char *dir, unsigned long id, const nvos54_t *p) {
  pthread_mutex_lock(&lk);
  fprintf(out, "#%lu %s cmd=%#010x hClient=%#x hObject=%#x flags=%#x size=%u",
          id, dir, p->cmd, p->hClient, p->hObject, p->flags, p->paramsSize);
  if (dir[0] == '<') fprintf(out, " status=%#x", p->status);
  fputc('\n', out);
  if (p->params && p->paramsSize && want_dump(p->cmd)) dump((const void *)(uintptr_t)p->params, p->paramsSize);
  pthread_mutex_unlock(&lk);
}

int ioctl(int fd, unsigned long req, ...) {
  va_list ap;
  va_start(ap, req);
  void *arg = va_arg(ap, void *);
  va_end(ap);
  init();

  nvos54_t *ctl = NULL;
  if (_IOC_TYPE(req) == NV_IOCTL_MAGIC && arg) {
    if (_IOC_NR(req) == NV_ESC_RM_CONTROL && _IOC_SIZE(req) >= sizeof(nvos54_t)) {
      ctl = arg;
    } else if (_IOC_NR(req) == NV_ESC_IOCTL_XFER_CMD) {
      nv_xfer_t *x = arg;
      if (x->cmd == NV_ESC_RM_CONTROL && x->size >= sizeof(nvos54_t) && x->ptr) ctl = (nvos54_t *)(uintptr_t)x->ptr;
    }
  }
  if (!ctl) return real_ioctl(fd, req, arg);

  pthread_mutex_lock(&lk);
  unsigned long id = ++seq;
  pthread_mutex_unlock(&lk);
  log_ctrl("->", id, ctl);
  int rc = real_ioctl(fd, req, arg);
  log_ctrl("<-", id, ctl);
  return rc;
}
