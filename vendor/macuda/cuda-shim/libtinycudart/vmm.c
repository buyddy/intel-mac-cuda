// Virtual memory management for the driver API (see include/tinycudart_vmm.h): the bookkeeping CUDA's cuMem* calls
// promise, on top of libtinynv's tinynv_vmm_* (one firmware-server RPC each). Elastic KV caches and expert caches use
// it: PolyStrata maps its attention caches as a conversation grows and cuts its expert cache to make room, QEngine
// moves resident expert groups between the card and the host at the same address.
//
// One process-wide lock orders the bookkeeping and the RPCs it guards (each RPC takes its card's lock inside it; no
// card lock is ever held while this one is taken).
#include "tinycudart_vmm.h"
#include "tinynv.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern tinynv_device_t tinycudart_device_on(int ord);
extern int tinycudart_current_device(void);
extern void tinycudart_devrange_add_on(uint64_t va, uint64_t size, int dev);
extern void tinycudart_devrange_del_on(uint64_t va, int dev);
extern void tinycudart_capture_note(const char *what);

#define GRAN (2ull << 20)

typedef struct {
  int ord;
  void *nv;        // tinynv_vmm_create's handle
  uint64_t size;
  int released;    // cuMemRelease came: freed with its last mapping
  int nmaps;
} vmm_handle_t;

typedef struct { uint64_t va, size; int ord; } resv_t;
typedef struct { uint64_t va, size; vmm_handle_t *h; } map_t;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static resv_t *g_resv;
static size_t g_nresv, g_cresv;
static map_t *g_map;
static size_t g_nmap, g_cmap;

static int grow(void **a, size_t *cap, size_t n, size_t el) {
  if (n < *cap) return 0;
  size_t c = *cap ? *cap * 2 : 64;
  void *p = realloc(*a, c * el);
  if (!p) return -1;
  *a = p;
  *cap = c;
  return 0;
}

static int aligned(uint64_t v) { return (v & (GRAN - 1)) == 0; }

// (under g_lock) the reservation holding all of [va, va + size), or NULL
static resv_t *resv_holding(uint64_t va, uint64_t size) {
  for (size_t i = 0; i < g_nresv; i++) {
    resv_t *r = &g_resv[i];
    if (va >= r->va && va - r->va < r->size && size <= r->size - (va - r->va)) return r;
  }
  return NULL;
}

int tinycudart_vmm_supported(int ord) {
  static int off = -1;
  if (off < 0) {
    const char *e = getenv("TINYCUDART_VMM");
    off = e && *e == '0';
  }
  if (off) return 0;
  tinynv_device_t d = tinycudart_device_on(ord);
  int ok = d && tinynv_vmm_supported(d);
  static int told;
  if (!told) {
    told = 1;
    TINYNV_INFO("[tinycudart] virtual memory management (cuMem*): %s\n",
            ok ? "on (TINYCUDART_VMM=0 turns it off)"
               : "off: this tinygpu-fw-server has none (FW_RM_CAP_VMM, 1.5.0 or later)");
  }
  return ok;
}

size_t tinycudart_vmm_granularity(void) { return (size_t)GRAN; }

int tinycudart_vmm_reserve(uint64_t *va, size_t size, size_t align) {
  if (!va || !size || !aligned(size) || (align & (align - 1))) return TINYCUDART_VMM_INVALID;
  *va = 0;
  int ord = tinycudart_current_device();
  if (!tinycudart_vmm_supported(ord)) return TINYCUDART_VMM_UNSUPPORTED;
  tinycudart_capture_note("cuMemAddressReserve");
  pthread_mutex_lock(&g_lock);
  if (grow((void **)&g_resv, &g_cresv, g_nresv, sizeof(*g_resv))) {
    pthread_mutex_unlock(&g_lock);
    return TINYCUDART_VMM_NOMEM;
  }
  tinynv_devptr_t v = 0;
  tinynv_status_t s = tinynv_vmm_reserve(tinycudart_device_on(ord), size, align > GRAN ? align : GRAN, &v);
  if (s != TINYNV_OK) {
    pthread_mutex_unlock(&g_lock);
    return s == TINYNV_ERR_UNSUPPORTED ? TINYCUDART_VMM_UNSUPPORTED : TINYCUDART_VMM_NOMEM;
  }
  g_resv[g_nresv++] = (resv_t){(uint64_t)v, (uint64_t)size, ord};
  pthread_mutex_unlock(&g_lock);
  tinycudart_devrange_add_on((uint64_t)v, (uint64_t)size, ord);
  *va = (uint64_t)v;
  return TINYCUDART_VMM_OK;
}

int tinycudart_vmm_free(uint64_t va, size_t size) {
  pthread_mutex_lock(&g_lock);
  size_t i = 0;
  while (i < g_nresv && g_resv[i].va != va) i++;
  if (i == g_nresv || g_resv[i].size != size) {
    pthread_mutex_unlock(&g_lock);
    return TINYCUDART_VMM_INVALID;
  }
  for (size_t k = 0; k < g_nmap; k++) {
    if (g_map[k].va >= va && g_map[k].va - va < size) {   // still mapped inside: CUDA leaves this undefined; refused
      pthread_mutex_unlock(&g_lock);
      return TINYCUDART_VMM_INVALID;
    }
  }
  int ord = g_resv[i].ord;
  tinynv_status_t s = tinynv_vmm_unreserve(tinycudart_device_on(ord), (tinynv_devptr_t)va);
  if (s == TINYNV_OK) g_resv[i] = g_resv[--g_nresv];
  pthread_mutex_unlock(&g_lock);
  if (s != TINYNV_OK) return TINYCUDART_VMM_FAILED;
  tinycudart_devrange_del_on(va, ord);
  return TINYCUDART_VMM_OK;
}

int tinycudart_vmm_create(void **handle, size_t size, int host, int ord) {
  if (!handle || !size || !aligned(size)) return TINYCUDART_VMM_INVALID;
  *handle = NULL;
  if (!tinycudart_vmm_supported(ord)) return TINYCUDART_VMM_UNSUPPORTED;
  vmm_handle_t *h = calloc(1, sizeof(*h));
  if (!h) return TINYCUDART_VMM_NOMEM;
  if (tinynv_vmm_create(tinycudart_device_on(ord), size, host, &h->nv) != TINYNV_OK) {
    free(h);
    return TINYCUDART_VMM_NOMEM;
  }
  h->ord = ord;
  h->size = size;
  *handle = h;
  return TINYCUDART_VMM_OK;
}

static int destroy(vmm_handle_t *h) {
  if (tinynv_vmm_destroy(tinycudart_device_on(h->ord), h->nv) != TINYNV_OK) return TINYCUDART_VMM_FAILED;
  free(h);
  return TINYCUDART_VMM_OK;
}

int tinycudart_vmm_release(void *handle) {
  vmm_handle_t *h = handle;
  if (!h) return TINYCUDART_VMM_INVALID;
  pthread_mutex_lock(&g_lock);
  if (h->released) {
    pthread_mutex_unlock(&g_lock);
    return TINYCUDART_VMM_INVALID;
  }
  h->released = 1;
  int later = h->nmaps > 0;   // still mapped: freed by the unmap that takes its last mapping
  pthread_mutex_unlock(&g_lock);
  return later ? TINYCUDART_VMM_OK : destroy(h);
}

int tinycudart_vmm_map(uint64_t va, size_t size, size_t offset, void *handle) {
  vmm_handle_t *h = handle;
  if (!h || !size || !aligned(va) || !aligned(size) || !aligned(offset) || offset > h->size || size > h->size - offset)
    return TINYCUDART_VMM_INVALID;
  tinycudart_capture_note("cuMemMap");
  pthread_mutex_lock(&g_lock);
  int rc = TINYCUDART_VMM_OK;
  resv_t *r = resv_holding(va, size);
  if (!r || r->ord != h->ord || h->released) rc = TINYCUDART_VMM_INVALID;
  for (size_t k = 0; rc == TINYCUDART_VMM_OK && k < g_nmap; k++)
    if (va < g_map[k].va + g_map[k].size && g_map[k].va < va + size) rc = TINYCUDART_VMM_INVALID;
  if (rc == TINYCUDART_VMM_OK && grow((void **)&g_map, &g_cmap, g_nmap, sizeof(*g_map))) rc = TINYCUDART_VMM_NOMEM;
  if (rc == TINYCUDART_VMM_OK &&
      tinynv_vmm_map(tinycudart_device_on(h->ord), (tinynv_devptr_t)va, size, h->nv, offset) != TINYNV_OK)
    rc = TINYCUDART_VMM_FAILED;
  if (rc == TINYCUDART_VMM_OK) {
    g_map[g_nmap++] = (map_t){va, size, h};
    h->nmaps++;
  }
  pthread_mutex_unlock(&g_lock);
  return rc;
}

int tinycudart_vmm_unmap(uint64_t va, size_t size) {
  if (!size || !aligned(va) || !aligned(size)) return TINYCUDART_VMM_INVALID;
  tinycudart_capture_note("cuMemUnmap");
  pthread_mutex_lock(&g_lock);
  resv_t *r = resv_holding(va, size);
  size_t inside = 0;
  int rc = r ? TINYCUDART_VMM_OK : TINYCUDART_VMM_INVALID;
  for (size_t k = 0; rc == TINYCUDART_VMM_OK && k < g_nmap; k++) {
    const map_t *m = &g_map[k];
    if (!(va < m->va + m->size && m->va < va + size)) continue;
    if (m->va < va || m->va + m->size > va + size) rc = TINYCUDART_VMM_INVALID;   // would cut a mapping in two
    inside++;
  }
  if (rc == TINYCUDART_VMM_OK && !inside) rc = TINYCUDART_VMM_INVALID;
  if (rc == TINYCUDART_VMM_OK && tinynv_vmm_unmap(tinycudart_device_on(r->ord), (tinynv_devptr_t)va, size) != TINYNV_OK)
    rc = TINYCUDART_VMM_FAILED;
  vmm_handle_t **gone = NULL;
  size_t ngone = 0;
  if (rc == TINYCUDART_VMM_OK) {
    gone = calloc(inside, sizeof(*gone));
    for (size_t k = g_nmap; k-- > 0;) {
      map_t m = g_map[k];
      if (!(m.va >= va && m.va + m.size <= va + size)) continue;
      g_map[k] = g_map[--g_nmap];
      if (--m.h->nmaps == 0 && m.h->released && gone) gone[ngone++] = m.h;
    }
  }
  pthread_mutex_unlock(&g_lock);
  for (size_t k = 0; k < ngone; k++)
    if (destroy(gone[k]) != TINYCUDART_VMM_OK && rc == TINYCUDART_VMM_OK) rc = TINYCUDART_VMM_FAILED;
  free(gone);
  return rc;
}

int tinycudart_vmm_access(uint64_t va, size_t size) {
  if (!size) return TINYCUDART_VMM_INVALID;
  pthread_mutex_lock(&g_lock);
  int ok = resv_holding(va, size) != NULL;
  pthread_mutex_unlock(&g_lock);
  return ok ? TINYCUDART_VMM_OK : TINYCUDART_VMM_INVALID;
}
