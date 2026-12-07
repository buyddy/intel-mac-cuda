// Pinned host memory pool for libtinycudart.
//
// Why a pool: over TinyGPU the dext keeps every DMA mapping until the socket closes and allows at most 128 per session,
// and each mapping is described in at most 32 physical segments. libtinynv therefore cannot release a host mapping
// mid-session (tinynv_host_free only drops the page list). A runtime that mapped and unmapped per cudaMallocHost /
// cudaFreeHost would exhaust the session after 128 *lifetime* allocations even with a handful live. So: take a few
// large slabs from the driver (64 MB each, the size tinygrad found fits the segment cap), carve them with a first-fit
// free list, coalesce on free, and never hand a slab back. Driver mappings are bounded by the number of slabs.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tinynv.h"
#include "hostpool.h"

#define SLAB_BYTES (64u << 20)
#define MAP_SLAB_BYTES (16u << 20)  // mapped slabs stay pinned in the firmware server for its life: smaller ones waste less
#define MIN_SLAB   (4u << 20)   // if the driver refuses 64 MB (segment cap), halve down to this before giving up
#define GRAN       4096u        // page granularity: DMA pages are 4 KB, and cudaMallocHost promises >= 256 B alignment
#define MAX_SLABS  96           // hard ceiling on driver mappings this pool will ever hold (the dext allows 128/session)

typedef struct block { size_t off, size; int used; struct block *next; } block_t;
// raw/base: this process's view; dev: the GPU address of base (mapped slabs only); handle: what frees it
typedef struct { unsigned char *raw, *base; size_t size; block_t *blocks; uint64_t dev; void *handle; } slab_t;
// Two pools. The plain one (cudaMallocHost, cudaHostAlloc without cudaHostAllocMapped) behaves as before. The mapped one
// (cudaHostAllocMapped) is carved from memory the card can address: cudaHostGetDevicePointer answers from it.
typedef struct { slab_t slabs[MAX_SLABS]; int nslabs; int mapped; } pool_t;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pool_t g_plain = {.mapped = 0}, g_mapd = {.mapped = 1};
static tinynv_device_t g_dev;
static size_t g_in_use, g_lifetime_allocs, g_mapped;

static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
// cudart.c's table of the card's address ranges: a mapped slab's GPU address is one, so a copy aimed at it is a device copy
extern void tinycudart_devrange_add(uint64_t va, uint64_t size);

// Uncached on the card unless TINYCUDART_MAPPED_CACHED=1: a flag polled across the bus must not sit in the L2.
int tinycudart_mapped_uncached(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("TINYCUDART_MAPPED_CACHED"); v = !(e && *e == '1'); }
  return v;
}

// ask the driver for a mapping of at least `want` bytes; a refusal for size (the segment cap) is retried smaller
static slab_t *new_slab(pool_t *pl, size_t want) {
  if (pl->nslabs >= MAX_SLABS) return NULL;
  const size_t def = pl->mapped ? MAP_SLAB_BYTES : SLAB_BYTES;
  size_t size = want > def ? round_up(want, GRAN) : def;
  void *raw = NULL, *handle = NULL;
  tinynv_devptr_t dev = 0;
  for (;;) {
    tinynv_status_t s = pl->mapped ? tinynv_host_alloc_mapped(g_dev, size, tinycudart_mapped_uncached(), &raw, &dev, &handle)
                                   : tinynv_host_alloc(g_dev, size + GRAN, &raw);
    if (s == TINYNV_OK) break;
    if (pl->mapped) {
      fprintf(stderr, "[tinycudart] mapped host memory: %zu MB refused by the driver (%s)\n", size >> 20, tinynv_last_error());
      return NULL;
    }
    if (s != TINYNV_ERR_INVALID || size <= MIN_SLAB || want > size / 2) return NULL;
    size /= 2;
  }
  slab_t *sl = &pl->slabs[pl->nslabs++];
  sl->raw = raw;
  sl->base = pl->mapped ? (unsigned char *)raw : (unsigned char *)round_up((uintptr_t)raw, GRAN);   // mapped: page aligned
  sl->size = size;
  sl->dev = (uint64_t)dev;
  sl->handle = handle;
  sl->blocks = calloc(1, sizeof(block_t));
  sl->blocks->size = size;
  g_mapped += size;
  if (pl->mapped) tinycudart_devrange_add(sl->dev, size);
  return sl;
}

static void *carve(slab_t *sl, size_t size) {
  for (block_t *b = sl->blocks; b; b = b->next) {
    if (b->used || b->size < size) continue;
    if (b->size > size) { // split: the remainder stays free after us
      block_t *rest = calloc(1, sizeof(block_t));
      rest->off = b->off + size; rest->size = b->size - size; rest->next = b->next;
      b->size = size; b->next = rest;
    }
    b->used = 1;
    return sl->base + b->off;
  }
  return NULL;
}

int tinycudart_hostpool_init(tinynv_device_t dev) { g_dev = dev; return 0; }

static int pool_alloc(pool_t *pl, size_t n, void **out) {
  if (!n) n = 1;
  size_t size = round_up(n, GRAN);
  pthread_mutex_lock(&g_lock);
  void *p = NULL;
  for (int i = 0; i < pl->nslabs && !p; i++) p = carve(&pl->slabs[i], size);
  if (!p) { slab_t *sl = new_slab(pl, size); if (sl) p = carve(sl, size); }
  if (p) { g_in_use += size; g_lifetime_allocs++; if (pl->mapped) memset(p, 0, size); }
  pthread_mutex_unlock(&g_lock);
  *out = p;
  return p ? 0 : -1;
}

int tinycudart_host_alloc(size_t n, void **out) { return pool_alloc(&g_plain, n, out); }
int tinycudart_host_alloc_mapped(size_t n, void **out) { return pool_alloc(&g_mapd, n, out); }

static slab_t *slab_of(const void *p, pool_t **pool_out) {   // caller holds g_lock
  pool_t *pools[2] = {&g_plain, &g_mapd};
  for (int k = 0; k < 2; k++)
    for (int i = 0; i < pools[k]->nslabs; i++) {
      slab_t *sl = &pools[k]->slabs[i];
      if ((const unsigned char *)p >= sl->base && (const unsigned char *)p < sl->base + sl->size) {
        if (pool_out) *pool_out = pools[k];
        return sl;
      }
    }
  return NULL;
}

int tinycudart_host_free(void *p) {
  if (!p) return 0;
  int rc = -1;
  pthread_mutex_lock(&g_lock);
  slab_t *sl = slab_of(p, NULL);
  if (sl) {
    size_t off = (size_t)((unsigned char *)p - sl->base);
    for (block_t *prev = NULL, *b = sl->blocks; b; prev = b, b = b->next) {
      if (b->off != off || !b->used) continue;
      b->used = 0; g_in_use -= b->size; rc = 0;
      if (b->next && !b->next->used) { block_t *n = b->next; b->size += n->size; b->next = n->next; free(n); }
      if (prev && !prev->used) { prev->size += b->size; prev->next = b->next; free(b); }
      break;
    }
  }
  pthread_mutex_unlock(&g_lock);
  return rc;
}

int tinycudart_host_owns(const void *p) {
  pthread_mutex_lock(&g_lock);
  int owns = slab_of(p, NULL) != NULL;
  pthread_mutex_unlock(&g_lock);
  return owns;
}

// The GPU address of p, when p lies in a mapped slab: 0 on success, -1 if p is not mapped pool memory.
int tinycudart_hostpool_devptr(const void *p, uint64_t *dev) {
  pthread_mutex_lock(&g_lock);
  pool_t *pl = NULL;
  slab_t *sl = slab_of(p, &pl);
  int rc = -1;
  if (sl && pl->mapped) { *dev = sl->dev + (uint64_t)((const unsigned char *)p - sl->base); rc = 0; }
  pthread_mutex_unlock(&g_lock);
  return rc;
}

// Is the GPU address d inside a mapped slab (then it is host memory the card reaches, not a cudaMalloc range)?
int tinycudart_hostpool_owns_dev(uint64_t d) {
  pthread_mutex_lock(&g_lock);
  int owns = 0;
  for (int i = 0; i < g_mapd.nslabs && !owns; i++) owns = d >= g_mapd.slabs[i].dev && d < g_mapd.slabs[i].dev + g_mapd.slabs[i].size;
  pthread_mutex_unlock(&g_lock);
  return owns;
}

void tinycudart_hostpool_stats(tinycudart_hostpool_stats_t *s) {
  pthread_mutex_lock(&g_lock);
  s->slabs = (size_t)(g_plain.nslabs + g_mapd.nslabs); s->bytes_mapped = g_mapped; s->bytes_in_use = g_in_use; s->lifetime_allocs = g_lifetime_allocs;
  pthread_mutex_unlock(&g_lock);
}
