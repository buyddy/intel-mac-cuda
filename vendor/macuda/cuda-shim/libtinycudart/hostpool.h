// Pinned host memory pool: a bounded number of driver mappings, carved for cudaMallocHost/cudaHostAlloc/cudaFreeHost.
#ifndef TINYCUDART_HOSTPOOL_H
#define TINYCUDART_HOSTPOOL_H
#include <stddef.h>
#include <stdint.h>
#include "tinynv.h"
typedef struct { size_t slabs, bytes_mapped, bytes_in_use, lifetime_allocs; } tinycudart_hostpool_stats_t;
int  tinycudart_hostpool_init(tinynv_device_t dev);
int  tinycudart_host_alloc(size_t n, void **out);   // 0 on success; -1 = pinned memory unavailable (caller falls back)
int  tinycudart_host_alloc_mapped(size_t n, void **out);   // the same, from memory the card can address (-1: none)
int  tinycudart_host_free(void *p);                 // 0 on success; -1 = not a pool pointer
int  tinycudart_host_owns(const void *p);           // 1 if p lies in pinned memory this pool handed out
int  tinycudart_hostpool_devptr(const void *p, uint64_t *dev);   // 0: p is mapped pool memory, *dev its GPU address
int  tinycudart_hostpool_owns_dev(uint64_t dev);                 // 1 if dev is the GPU address of mapped pool memory
int  tinycudart_mapped_uncached(void);
void tinycudart_hostpool_stats(tinycudart_hostpool_stats_t *s);
#endif
