// mapped_sync_card.c - a kernel's writes to mapped host memory are there when a synchronise returns: a probe on the
// card, never run by make test.
//
//   TINYNV_FW_SERVER=1 build/<shim>/mapped_sync_card
//
// The pattern is PolyStrata's DFlash2 drafter's: the host writes a mapped buffer, launches work that reads it and
// writes another mapped buffer, synchronises, and reads the result straight from host memory. Each round starts from
// an idle card (cudaDeviceSynchronize), so its launches are still in the chain when the synchronise comes. A shim that
// only hands the chain over there returns before the kernel ran, and the host reads the round before's value.
//
// The "kernel" is the shim's own device-to-device copy (it runs as a kernel on the compute queue and joins the launch
// chain), behind a 64 MiB card-to-card copy that keeps the card busy for a while first.
//
// Rows (each prints PASS or FAIL; the exit code is the number of FAILs; the last line is RESULT):
//   SYNC      cudaStreamSynchronize, then read: every round's value
//   QUERY     cudaStreamQuery polled until it says done, then read: every round's value
//   EVENT     cudaEventRecord + cudaEventSynchronize, then read (a control: events wait on the timeline)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#define MiB (1ull << 20)
#define ROUNDS 500
#define WORDS 64
static int g_fails;

static void row(const char *name, int ok, const char *what) {
  printf("%-8s %s  %s\n", name, ok ? "PASS" : "FAIL", what);
  fflush(stdout);
  if (!ok) g_fails++;
}

enum { BY_SYNC, BY_QUERY, BY_EVENT };

// Rounds whose result was not the round's own value.
static int rounds(int how, cudaStream_t s, cudaEvent_t ev, volatile uint32_t *h_in, volatile uint32_t *h_out,
                  uint32_t *d_in, uint32_t *d_out, void *big_a, void *big_b, int *stale) {
  int wrong = 0;
  *stale = 0;
  for (uint32_t r = 1; r <= ROUNDS; r++) {
    const uint32_t v = (uint32_t)how << 24 | r;
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;   // idle: this round's launches start a new chain
    for (int i = 0; i < WORDS; i++) h_in[i] = v + (uint32_t)i;
    if (cudaMemcpyAsync(big_b, big_a, 64 * MiB, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(d_out, d_in, WORDS * 4, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
    if (how == BY_SYNC) {
      if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
    } else if (how == BY_QUERY) {
      cudaError_t q;
      while ((q = cudaStreamQuery(s)) == cudaErrorNotReady) {}
      if (q != cudaSuccess) return -1;
    } else {
      if (cudaEventRecord(ev, s) != cudaSuccess || cudaEventSynchronize(ev) != cudaSuccess) return -1;
    }
    int ok = 1;
    for (int i = 0; i < WORDS; i++)
      if (h_out[i] != v + (uint32_t)i) ok = 0;
    if (!ok) {
      wrong++;
      if (h_out[0] == v - 1) (*stale)++;   // the round before's value: the copy had not run yet
    }
  }
  return wrong;
}

int main(void) {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    printf("SKIP  no CUDA device\n");
    return 2;
  }
  uint32_t *h_in = NULL, *h_out = NULL, *d_in = NULL, *d_out = NULL;
  void *big_a = NULL, *big_b = NULL;
  if (cudaHostAlloc((void **)&h_in, WORDS * 4, cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc((void **)&h_out, WORDS * 4, cudaHostAllocMapped) != cudaSuccess ||
      cudaHostGetDevicePointer((void **)&d_in, h_in, 0) != cudaSuccess ||
      cudaHostGetDevicePointer((void **)&d_out, h_out, 0) != cudaSuccess) {
    printf("SKIP  no mapped host memory on this shim\n");
    return 2;
  }
  if (cudaMalloc(&big_a, 64 * MiB) != cudaSuccess || cudaMalloc(&big_b, 64 * MiB) != cudaSuccess ||
      cudaMemset(big_a, 0x5a, 64 * MiB) != cudaSuccess) {
    printf("FAIL  could not set up 128 MiB of VRAM\n");
    return 1;
  }
  memset(h_out, 0, WORDS * 4);
  cudaStream_t s;
  cudaEvent_t ev;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
    printf("FAIL  stream or event\n");
    return 1;
  }
  static const char *name[] = {"SYNC", "QUERY", "EVENT"};
  static const char *what[] = {"cudaStreamSynchronize, then the host reads the mapped result",
                               "cudaStreamQuery until done, then the host reads the mapped result",
                               "cudaEventSynchronize, then the host reads the mapped result (control)"};
  for (int how = BY_SYNC; how <= BY_EVENT; how++) {
    int stale = 0;
    const int wrong = rounds(how, s, ev, h_in, h_out, d_in, d_out, big_a, big_b, &stale);
    char buf[200];
    if (wrong < 0) snprintf(buf, sizeof buf, "%s: a CUDA call failed (%s)", what[how],
                            cudaGetErrorString(cudaGetLastError()));
    else snprintf(buf, sizeof buf, "%s: %d of %d rounds wrong (%d read the round before's value)", what[how], wrong,
                  ROUNDS, stale);
    row(name[how], wrong == 0, buf);
  }
  cudaEventDestroy(ev);
  cudaStreamDestroy(s);
  cudaFree(big_a);
  cudaFree(big_b);
  cudaFreeHost(h_in);
  cudaFreeHost(h_out);
  printf("RESULT %s (%d FAIL)\n", g_fails ? "FAIL" : "PASS", g_fails);
  return g_fails;
}
