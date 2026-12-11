// vmm_card.c - virtual memory management (tinycudart_vmm_*, the shim's cuMem*) on the card: a probe, never run by
// make test. Needs a firmware server with FW_RM_CAP_VMM (tinygpu-fw-server 1.5.0+); without one it prints SKIP and
// exits 2. Every row moves data through the card's copy engines and reads it back on the host, so a wrong page table
// entry shows up as wrong bytes. Nothing here touches an unmapped address: a row that would need the card to fault is
// not run, so a failure cannot wedge the card.
//
//   TINYNV_FW_SERVER=1 build/<shim>/vmm_card
//
// Rows (each prints PASS or FAIL; the exit code is the number of FAILs; the last line is RESULT):
//   MAP       8 MiB of VRAM mapped into a 64 MiB reservation: written from the host, read back
//   ALIAS     the second half of the same handle mapped at a second address: it reads what the first address wrote
//   HOST      4 MiB of host memory mapped into the reservation: a card-to-card copy into it, read back
//   FILL      cudaMemset through the first address, read through the alias
//   GROW      the engine's pattern: 2 MiB chunks mapped one by one at the end of a range, each written and read
//   SHRINK    half the chunks unmapped and released; the rest still read right; then mapped again with new memory
//   DEFER     a handle released while mapped stays readable, and is freed when its mapping goes
//   CLEANUP   everything unmapped, released and unreserved; free VRAM back to where it started (within 2 MiB)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <cuda_runtime_api.h>
#include "tinycudart_vmm.h"

#define MiB (1ull << 20)
static int g_fails;

static void row(const char *name, int ok, const char *what) {
  printf("%-8s %s  %s\n", name, ok ? "PASS" : "FAIL", what);
  fflush(stdout);
  if (!ok) g_fails++;
}

static size_t free_now(const char *when) {
  size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  printf("  free VRAM %.1f MiB %s\n", f / (double)MiB, when);
  return f;
}

static void fill_pattern(uint32_t *p, size_t bytes, uint32_t seed) {
  for (size_t i = 0; i < bytes / 4; i++) p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}

static int check_pattern(const uint32_t *p, size_t bytes, uint32_t seed, size_t first_word) {
  for (size_t i = 0; i < bytes / 4; i++)
    if (p[i] != ((uint32_t)((i + first_word) * 2654435761u) ^ seed)) {
      fprintf(stderr, "  word %zu: %#x, want %#x\n", i, p[i], (uint32_t)((i + first_word) * 2654435761u) ^ seed);
      return 0;
    }
  return 1;
}

static int d2h_check(uint64_t dev, size_t bytes, uint32_t seed, size_t first_word, uint32_t *buf) {
  memset(buf, 0xA5, bytes);
  if (cudaMemcpy(buf, (void *)(uintptr_t)dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  return check_pattern(buf, bytes, seed, first_word);
}

int main(void) {
  int dev = 0;
  if (cudaSetDevice(0) != cudaSuccess || cudaGetDevice(&dev) != cudaSuccess) {
    printf("SKIP: no CUDA device\n");
    return 2;
  }
  if (!tinycudart_vmm_supported(dev)) {
    printf("SKIP: no virtual memory management (needs tinygpu-fw-server 1.5.0+, TINYNV_FW_SERVER=1)\n");
    return 2;
  }
  struct cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) printf("card: %s\n", prop.name);
  const size_t G = tinycudart_vmm_granularity();
  uint32_t *buf = malloc(8 * MiB), *src = malloc(8 * MiB);
  if (!buf || !src) return 1;
  {  // warm-up: the same kinds of copy and fill on an ordinary buffer, so the shim's own buffers exist before the baseline
    void *w = NULL;
    if (cudaMalloc(&w, 4 * MiB) == cudaSuccess) {
      cudaMemcpy(w, src, 4 * MiB, cudaMemcpyHostToDevice);
      cudaMemcpy((char *)w + 2 * MiB, w, 2 * MiB, cudaMemcpyDeviceToDevice);
      cudaMemset(w, 0, 4 * MiB);
      cudaMemcpy(buf, w, 4 * MiB, cudaMemcpyDeviceToHost);
      cudaDeviceSynchronize();
      cudaFree(w);
    }
  }
  size_t total = 0;
  const size_t free0 = free_now("at the start (after the warm-up)");

  uint64_t va = 0;
  row("RESERVE", tinycudart_vmm_reserve(&va, 64 * MiB, 0) == TINYCUDART_VMM_OK && va && va % G == 0,
      "64 MiB reserved");

  void *a = NULL, *h = NULL;
  int ok = tinycudart_vmm_create(&a, 8 * MiB, 0, dev) == TINYCUDART_VMM_OK &&
           tinycudart_vmm_map(va, 8 * MiB, 0, a) == TINYCUDART_VMM_OK && tinycudart_vmm_access(va, 8 * MiB) == 0;
  fill_pattern(src, 8 * MiB, 0x1234);
  ok = ok && cudaMemcpy((void *)(uintptr_t)va, src, 8 * MiB, cudaMemcpyHostToDevice) == cudaSuccess &&
       d2h_check(va, 8 * MiB, 0x1234, 0, buf);
  row("MAP", ok, "8 MiB of VRAM at the start of the reservation: host -> card -> host");

  ok = tinycudart_vmm_map(va + 32 * MiB, 4 * MiB, 4 * MiB, a) == TINYCUDART_VMM_OK &&
       d2h_check(va + 32 * MiB, 4 * MiB, 0x1234, (4 * MiB) / 4, buf);
  row("ALIAS", ok, "the handle's second half at +32 MiB reads what +4 MiB holds");

  ok = tinycudart_vmm_create(&h, 4 * MiB, 1, dev) == TINYCUDART_VMM_OK &&
       tinycudart_vmm_map(va + 8 * MiB, 4 * MiB, 0, h) == TINYCUDART_VMM_OK &&
       cudaMemcpy((void *)(uintptr_t)(va + 8 * MiB), (void *)(uintptr_t)va, 4 * MiB, cudaMemcpyDeviceToDevice) ==
           cudaSuccess &&
       cudaDeviceSynchronize() == cudaSuccess && d2h_check(va + 8 * MiB, 4 * MiB, 0x1234, 0, buf);
  row("HOST", ok, "4 MiB of host memory at +8 MiB: card copy from VRAM into it, read back");

  ok = cudaMemset((void *)(uintptr_t)(va + 4 * MiB), 0x5A, 4 * MiB) == cudaSuccess &&
       cudaDeviceSynchronize() == cudaSuccess &&
       cudaMemcpy(buf, (void *)(uintptr_t)(va + 32 * MiB), 4 * MiB, cudaMemcpyDeviceToHost) == cudaSuccess;
  for (size_t i = 0; ok && i < 4 * MiB; i++) ok = ((uint8_t *)buf)[i] == 0x5A;
  free_now("with 8 MiB of VRAM mapped (expect -8)");
  row("FILL", ok, "memset through +4 MiB, read through the alias at +32 MiB");

  // the engine's pattern (PolyStrata's VmmRange): a range of 2 MiB chunks mapped one at a time
  enum { N = 12 };
  uint64_t gva = 0;
  void *ch[N] = {0};
  ok = tinycudart_vmm_reserve(&gva, N * G, 0) == TINYCUDART_VMM_OK;
  for (int i = 0; ok && i < N; i++) {
    ok = tinycudart_vmm_create(&ch[i], G, 0, dev) == TINYCUDART_VMM_OK &&
         tinycudart_vmm_map(gva + i * G, G, 0, ch[i]) == TINYCUDART_VMM_OK;
    fill_pattern(src, G, 0x9000u + (uint32_t)i);
    ok = ok && cudaMemcpy((void *)(uintptr_t)(gva + i * G), src, G, cudaMemcpyHostToDevice) == cudaSuccess;
  }
  for (int i = 0; ok && i < N; i++) ok = d2h_check(gva + i * G, G, 0x9000u + (uint32_t)i, 0, buf);
  free_now("with 12 chunks more (expect -32)");
  row("GROW", ok, "12 chunks of 2 MiB mapped one by one, each holds its own pattern");

  for (int i = N / 2; ok && i < N; i++) {
    ok = tinycudart_vmm_unmap(gva + i * G, G) == TINYCUDART_VMM_OK && tinycudart_vmm_release(ch[i]) == TINYCUDART_VMM_OK;
    ch[i] = NULL;
  }
  for (int i = 0; ok && i < N / 2; i++) ok = d2h_check(gva + i * G, G, 0x9000u + (uint32_t)i, 0, buf);
  for (int i = N / 2; ok && i < N; i++) {
    ok = tinycudart_vmm_create(&ch[i], G, 0, dev) == TINYCUDART_VMM_OK &&
         tinycudart_vmm_map(gva + i * G, G, 0, ch[i]) == TINYCUDART_VMM_OK;
    fill_pattern(src, G, 0xA000u + (uint32_t)i);
    ok = ok && cudaMemcpy((void *)(uintptr_t)(gva + i * G), src, G, cudaMemcpyHostToDevice) == cudaSuccess &&
         d2h_check(gva + i * G, G, 0xA000u + (uint32_t)i, 0, buf);
  }
  free_now("after the shrink and regrow (expect -32)");
  row("SHRINK", ok, "the top 6 chunks given back, the rest intact, then mapped again with new memory");

  ok = tinycudart_vmm_release(ch[0]) == TINYCUDART_VMM_OK && d2h_check(gva, G, 0x9000u, 0, buf) &&
       tinycudart_vmm_unmap(gva, G) == TINYCUDART_VMM_OK;
  ch[0] = NULL;
  free_now("after the deferred release (expect -30)");
  row("DEFER", ok, "released while mapped: still readable, freed with its mapping");

  ok = 1;
  for (int i = 1; i < N; i++)
    if (ch[i]) ok &= tinycudart_vmm_unmap(gva + i * G, G) == TINYCUDART_VMM_OK && tinycudart_vmm_release(ch[i]) == TINYCUDART_VMM_OK;
  ok &= tinycudart_vmm_free(gva, N * G) == TINYCUDART_VMM_OK;
  ok &= tinycudart_vmm_unmap(va, 12 * MiB) == TINYCUDART_VMM_OK && tinycudart_vmm_unmap(va + 32 * MiB, 4 * MiB) == TINYCUDART_VMM_OK;
  ok &= tinycudart_vmm_release(a) == TINYCUDART_VMM_OK && tinycudart_vmm_release(h) == TINYCUDART_VMM_OK;
  ok &= tinycudart_vmm_free(va, 64 * MiB) == TINYCUDART_VMM_OK;
  size_t free1 = 0;
  cudaMemGetInfo(&free1, &total);
  ok &= free1 + 2 * MiB >= free0;
  printf("  free VRAM %.1f MiB before, %.1f MiB after\n", free0 / (double)MiB, free1 / (double)MiB);
  row("CLEANUP", ok, "everything unmapped, released, unreserved; the VRAM came back");

  free(buf);
  free(src);
  printf("RESULT: %s (%d failed)\n", g_fails ? "FAIL" : "PASS", g_fails);
  return g_fails;
}
