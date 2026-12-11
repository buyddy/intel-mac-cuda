// libtinycudart, part 3: the CUDA-graph subset ggml-cuda uses. A capture is a recording of what one stream was asked to
// do between cudaStreamBeginCapture and cudaStreamEndCapture - launches with their marshalled parameters, asynchronous
// copies and fills - and an executable graph is a copy of that recording; launching it replays the recording on the
// stream it is launched on. Events recorded or waited on the capturing stream are ordering marks between nodes that
// this single-queue driver already honours by order, so they record nothing. Anything that would need the capturing
// stream to finish (a synchronise) is refused the way CUDA refuses it, and the capture is marked invalid.
//
// Why replay at all, when a replayed launch still costs the driver the same as a fresh one: the caller's own per-launch
// work is gone (ggml's dispatch above the runtime layer, ~0.4 us a launch after the -O2 build), and - the reason this
// exists - a recording is a token's worth of launches known in advance, which is what the driver needs to keep a
// token's descriptors resident and hand the engine one chain instead of thirteen (the resident-chain replay, next).
// ggml decides the capture boundary and re-captures when a graph's node properties change, so a recording is only
// ever replayed for a token whose kernels and parameters are the ones recorded - the same contract CUDA graphs have.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <cuda_runtime_api.h>
#include "tinynv.h"
#undef cudaStreamBeginCapture
#undef cudaStreamEndCapture
#undef cudaStreamIsCapturing
#undef cudaGraphLaunch
#undef cudaMemcpyAsync
#undef cudaMemsetAsync
#undef cudaMemcpy2DAsync

extern tinynv_stream_t tinycudart_default_stream(void);
extern void tinycudart_set_error(int e);
extern void tinycudart_count_launch(const char *name);
extern void tinycudart_time_launch(const char *name, double ns);
extern double tinycudart_now_ns(void);
extern int tinycudart_trace(void);

typedef struct {
  int kind;   // 0 a launch, 1 a copy, 2 a fill, 3 a strided copy
  tinynv_kernel_t k;
  const char *name;   // the registered name, which lives as long as the process
  unsigned g[3], b[3], smem;
  size_t plen;
  unsigned char *params;   // the marshalled constant-bank bytes, exactly what tinynv_launch was going to be handed
  void *dst;
  const void *src;
  size_t n;
  int mkind, value;
  size_t dpitch, spitch, width, height;   // kind 3: a strided copy, which stable-diffusion.cpp issues inside a capture
} gnode_t;

struct CUgraph_st { gnode_t *nodes; size_t n, cap; };
struct CUgraphExec_st {
  gnode_t *nodes; size_t n; unsigned long launched; tinynv_graph_t drv; int drv_refused;
  tinynv_stream_t drv_on;   // the stream the resident token was recorded on: its card holds the token
  size_t fl, ll;      // the first and the last launch; nodes before fl run ahead of a resident token, nodes after ll behind it
  int eligible;       // everything between them can be part of one chain (see shape())
  size_t zero_need;   // the largest zero-fill between them, served as a copy from g_zero
  uint64_t rec_bytes; // what its recording should take of the driver's arena (an upper estimate, see shape())
  unsigned long retry_at;   // a refusal for want of room is retried at this launch count (0: refused for good)
};

// MORE THAN ONE STREAM (2026-12-07). CUDA lets a capture spread: a stream that waits on an event recorded on a
// capturing stream joins the capture, and its work becomes nodes of the same graph. QEngine forks its prefetch and
// side kernels that way in every decode step, so a recording of the origin stream alone would replay without them.
// Here every stream already runs on one in-order queue, in the order the host issues the work, and that is the order
// the eager run uses. So a joined stream's work goes into the same recording in issue order, and a replay on any
// stream runs all of it in that order: exactly what the eager step did. The events that carry the capture are
// remembered (evs) until the capture ends; every joined stream leaves it then.
//
// SEVERAL AT ONCE (2026-12-07): a program driving two cards captures on both, one thread each (QEngine's tensor-parallel
// ranks record their decode steps together). Each capture has a slot; a stream belongs to at most one, as origin or
// joined. The recorders below are called right after tinycudart_capturing_nv said yes on the same thread, and use the
// capture it matched (t_hit).
#define CAP_STREAMS 32
#define CAP_EVENTS 256
#define CAP_SLOTS 8
typedef struct {
  int active, invalid;
  tinynv_stream_t nvs;
  struct CUgraph_st *g;
  tinynv_stream_t joined[CAP_STREAMS];
  int njoined;
  const void *evs[CAP_EVENTS];
  int nevs;
  pthread_t owner;
} capture_t;
static capture_t caps[CAP_SLOTS];
static pthread_mutex_t cap_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int cap_count;   // active captures: zero on the hot path costs one load
static _Thread_local capture_t *t_hit;
static unsigned long g_captures, g_graph_launches, g_nodes_replayed, g_nodes_recorded, g_resident_replays, g_resident_records;
static unsigned long g_rerecords, g_refused_msgs;   // tokens recorded again after an eviction; refusals reported

static tinynv_stream_t nvs_of(cudaStream_t s) { return (uintptr_t)s > 2 ? (tinynv_stream_t)s : tinycudart_default_stream(); }
static cudaError_t E(cudaError_t e) { tinycudart_set_error(e); return e; }

// (under cap_lock) the capture a stream is in, origin or joined
static capture_t *cap_of(tinynv_stream_t s) {
  for (int k = 0; k < CAP_SLOTS; k++) {
    capture_t *c = &caps[k];
    if (!c->active) continue;
    if (s == c->nvs) return c;
    for (int i = 0; i < c->njoined; i++) if (c->joined[i] == s) return c;
  }
  return NULL;
}
// Is this (driver) stream being captured, as the origin or joined? Called on the launch and copy paths first.
int tinycudart_capturing_nv(tinynv_stream_t s) {
  if (!atomic_load_explicit(&cap_count, memory_order_acquire)) return 0;
  pthread_mutex_lock(&cap_lock);
  capture_t *c = cap_of(s);
  pthread_mutex_unlock(&cap_lock);
  if (c) t_hit = c;
  return c != NULL;
}
static int cap_event_index(const capture_t *c, const void *e) {
  for (int i = 0; i < c->nevs; i++) if (c->evs[i] == e) return i;
  return -1;
}
// cudaEventRecord(e, s): 1 when s is captured, which makes e carry the capture to whoever waits on it (nothing is
// recorded: the queue's order is the dependency). Recorded again outside the capture, e stops carrying it; 0.
int tinycudart_capture_event_record(const void *e, tinynv_stream_t s) {
  if (!atomic_load_explicit(&cap_count, memory_order_acquire) || !e) return 0;
  pthread_mutex_lock(&cap_lock);
  capture_t *c = cap_of(s);
  for (int k = 0; k < CAP_SLOTS; k++) {   // an event carries one capture at most: the latest record decides
    capture_t *o = &caps[k];
    if (!o->active || o == c) continue;
    int i = cap_event_index(o, e);
    if (i >= 0) o->evs[i] = o->evs[--o->nevs];
  }
  if (c && cap_event_index(c, e) < 0) {
    if (c->nevs == CAP_EVENTS) { c->invalid = 1; fprintf(stderr, "[tinycudart] graphs: more than %d events carry one capture\n", CAP_EVENTS); }
    else c->evs[c->nevs++] = e;
  }
  pthread_mutex_unlock(&cap_lock);
  return c != NULL;
}
// cudaStreamWaitEvent(s, e): 1 when s is captured or joins the capture now (e was recorded on a captured stream);
// 0 for an ordinary wait.
int tinycudart_capture_wait(tinynv_stream_t s, const void *e) {
  if (!atomic_load_explicit(&cap_count, memory_order_acquire)) return 0;
  pthread_mutex_lock(&cap_lock);
  int rc = 0;
  if (cap_of(s)) rc = 1;
  else if (e) {
    for (int k = 0; k < CAP_SLOTS && !rc; k++) {
      capture_t *c = &caps[k];
      if (!c->active || cap_event_index(c, e) < 0) continue;
      rc = 1;
      if (c->njoined == CAP_STREAMS) {
        c->invalid = 1;
        fprintf(stderr, "[tinycudart] graphs: more than %d streams joined one capture\n", CAP_STREAMS);
      } else c->joined[c->njoined++] = s;
    }
  }
  pthread_mutex_unlock(&cap_lock);
  return rc;
}
// Is a capture this thread began still open? (the diagnostics below count what happens beside it)
static int my_capture_open(void) {
  if (!atomic_load_explicit(&cap_count, memory_order_acquire)) return 0;
  pthread_t me = pthread_self();
  pthread_mutex_lock(&cap_lock);
  int any = 0;
  for (int k = 0; k < CAP_SLOTS && !any; k++) any = caps[k].active && pthread_equal(caps[k].owner, me);
  pthread_mutex_unlock(&cap_lock);
  return any;
}
// For the tests: how many nodes a captured graph holds.
size_t tinycudart_graph_nodes(cudaGraph_t graph) { return graph ? ((struct CUgraph_st *)graph)->n : 0; }
// Work issued on a DIFFERENT stream while a capture is active: it runs now and is never replayed, which is the same
// silent hole the unrecorded strided copy was. Counted by name so it cannot hide.
void tinycudart_capture_offstream(const char *what, tinynv_stream_t s) {
  extern void tinycudart_capture_note(const char *);
  if (my_capture_open() && !tinycudart_capturing_nv(s)) tinycudart_capture_note(what);
}

static gnode_t *node_new(void) {
  struct CUgraph_st *g = t_hit ? t_hit->g : NULL;
  if (!g) return NULL;
  if (g->n == g->cap) {
    size_t c = g->cap ? g->cap * 2 : 512;
    gnode_t *p = realloc(g->nodes, c * sizeof(*p));
    if (!p) return NULL;
    g->nodes = p;
    g->cap = c;
  }
  gnode_t *nd = &g->nodes[g->n++];
  memset(nd, 0, sizeof(*nd));
  g_nodes_recorded++;
  return nd;
}

cudaError_t tinycudart_capture_launch(tinynv_kernel_t k, const char *name, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                      unsigned by, unsigned bz, unsigned smem, const void *params, size_t plen) {
  gnode_t *nd = node_new();
  if (!nd) { if (t_hit) t_hit->invalid = 1; return E(cudaErrorMemoryAllocation); }
  nd->kind = 0; nd->k = k; nd->name = name;
  nd->g[0] = gx; nd->g[1] = gy; nd->g[2] = gz; nd->b[0] = bx; nd->b[1] = by; nd->b[2] = bz; nd->smem = smem;
  nd->plen = plen;
  if (plen) {
    nd->params = malloc(plen);
    if (!nd->params) { t_hit->invalid = 1; return E(cudaErrorMemoryAllocation); }
    memcpy(nd->params, params, plen);
  }
  return E(cudaSuccess);
}
cudaError_t tinycudart_capture_memcpy(void *dst, const void *src, size_t n, int kind) {
  gnode_t *nd = node_new();
  if (!nd) { if (t_hit) t_hit->invalid = 1; return E(cudaErrorMemoryAllocation); }
  nd->kind = 1; nd->dst = dst; nd->src = src; nd->n = n; nd->mkind = kind;
  return E(cudaSuccess);
}
// The strided copy, recorded rather than run. Not recording it is what rendered a blank image on 2026-09-19: sixteen
// of these ran once during the capture and never again, so every replayed step was missing them.
cudaError_t tinycudart_capture_memcpy2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                                        size_t height, int kind) {
  gnode_t *nd = node_new();
  if (!nd) { if (t_hit) t_hit->invalid = 1; return E(cudaErrorMemoryAllocation); }
  nd->kind = 3; nd->dst = dst; nd->src = src; nd->mkind = kind;
  nd->dpitch = dpitch; nd->spitch = spitch; nd->width = width; nd->height = height;
  return E(cudaSuccess);
}
cudaError_t tinycudart_capture_memset(void *p, int v, size_t n) {
  gnode_t *nd = node_new();
  if (!nd) { if (t_hit) t_hit->invalid = 1; return E(cudaErrorMemoryAllocation); }
  nd->kind = 2; nd->dst = p; nd->value = v; nd->n = n;
  return E(cudaSuccess);
}
// Something happened on the captured stream that this subset does not record. Counted by name and reported, because
// the failure it causes is silent: the call runs once, during the capture, and never again on a replay - so the
// replayed token is missing work and the result is wrong with nothing in the log to say why.
#define CAPTURE_UNRECORDED 12
static struct { const char *what; unsigned long n; } g_unrec[CAPTURE_UNRECORDED];
void tinycudart_capture_note(const char *what) {
  if (!my_capture_open()) return;
  static pthread_mutex_t note_lock = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&note_lock);
  for (int i = 0; i < CAPTURE_UNRECORDED; i++) {
    if (!g_unrec[i].what) { g_unrec[i].what = what; g_unrec[i].n = 1; break; }
    if (g_unrec[i].what == what) { g_unrec[i].n++; break; }
  }
  pthread_mutex_unlock(&note_lock);
}
// A synchronise on the capturing stream cannot be honoured: refused, and the capture is spoiled.
cudaError_t tinycudart_capture_refuse(void) { if (t_hit) t_hit->invalid = 1; return E(cudaErrorStreamCaptureUnsupported); }

static void free_nodes(gnode_t *nodes, size_t n) {
  for (size_t i = 0; i < n; i++) free(nodes[i].params);
  free(nodes);
}
static gnode_t *clone_nodes(const gnode_t *src, size_t n) {
  gnode_t *out = calloc(n ? n : 1, sizeof(*out));
  if (!out) return NULL;
  for (size_t i = 0; i < n; i++) {
    out[i] = src[i];
    if (src[i].plen) {
      out[i].params = malloc(src[i].plen);
      if (!out[i].params) { free_nodes(out, i); return NULL; }
      memcpy(out[i].params, src[i].params, src[i].plen);
    }
  }
  return out;
}

cudaError_t cudaStreamBeginCapture(cudaStream_t s, enum cudaStreamCaptureMode mode) {
  (void)mode;   // relaxed or not: the origin's work and that of the streams that join it (tinycudart_capture_wait)
  tinynv_stream_t nvs = nvs_of(s);
  struct CUgraph_st *g = calloc(1, sizeof(*g));
  if (!g) return E(cudaErrorMemoryAllocation);
  pthread_mutex_lock(&cap_lock);
  capture_t *c = NULL;
  if (!cap_of(nvs)) for (int k = 0; k < CAP_SLOTS && !c; k++) if (!caps[k].active) c = &caps[k];
  if (!c) { pthread_mutex_unlock(&cap_lock); free(g); return E(cudaErrorStreamCaptureUnsupported); }
  memset(c, 0, sizeof(*c));
  c->g = g;
  c->nvs = nvs;
  c->owner = pthread_self();
  c->active = 1;
  atomic_fetch_add(&cap_count, 1);
  g_captures++;
  pthread_mutex_unlock(&cap_lock);
  if (tinycudart_trace()) fprintf(stderr, "[trace] graph capture begins on stream %p\n", (void *)s);
  return E(cudaSuccess);
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t *pGraph) {
  tinynv_stream_t nvs = nvs_of(s);
  pthread_mutex_lock(&cap_lock);
  capture_t *c = NULL;
  for (int k = 0; k < CAP_SLOTS && !c; k++) if (caps[k].active && caps[k].nvs == nvs) c = &caps[k];
  if (!c) { pthread_mutex_unlock(&cap_lock); return E(cudaErrorStreamCaptureUnmatched); }
  struct CUgraph_st *g = c->g;
  int joined = c->njoined, invalid = c->invalid;
  c->active = 0;   // every joined stream leaves the capture with its origin
  c->g = NULL;
  c->njoined = c->nevs = 0;
  atomic_fetch_sub(&cap_count, 1);
  pthread_mutex_unlock(&cap_lock);
  if (t_hit == c) t_hit = NULL;
  if (invalid) { free_nodes(g->nodes, g->n); free(g); if (pGraph) *pGraph = NULL; return E(cudaErrorStreamCaptureInvalidated); }
  // Which part of the caller this capture is, named by its kernels: a wrong replay is localised to a stage this way
  // (on 2026-09-19 the question was whether stable-diffusion.cpp was graphing its diffusion steps or its decoder).
  { size_t launches = 0, copies = 0, fills = 0, strided = 0;
    for (size_t i = 0; i < g->n; i++)
      switch (g->nodes[i].kind) { case 0: launches++; break; case 1: copies++; break; case 2: fills++; break; default: strided++; }
    TINYNV_INFO("[tinycudart] graphs: capture %lu holds %zu launches, %zu copies, %zu fills, %zu strided copies (%d other stream%s joined); first:",
            g_captures, launches, copies, fills, strided, joined, joined == 1 ? "" : "s");
    size_t shown = 0;
    for (size_t i = 0; i < g->n && shown < 3; i++) if (g->nodes[i].kind == 0) { TINYNV_INFO(" %s", g->nodes[i].name); shown++; }
    TINYNV_INFO(" ... last:");
    for (size_t i = g->n, shown2 = 0; i-- > 0 && shown2 < 3; ) if (g->nodes[i].kind == 0) { TINYNV_INFO(" %s", g->nodes[i].name); shown2++; }
    TINYNV_INFO("\n");
    // TINYCUDART_GRAPH_NODES=1: every node that is not a launch, with its place among the launches - what decides
    // whether the driver can keep the token resident (copies and fills must all come first)
    static int dump = -1;
    if (dump < 0) { const char *v = getenv("TINYCUDART_GRAPH_NODES"); dump = v && *v == '1'; }
    if (dump) {
      static const char *kinds[] = {"launch", "copy", "fill", "strided copy"};
      static const char *dirs[] = {"h2h", "h2d", "d2h", "d2d", "default"};
      size_t nl = 0;
      for (size_t i = 0; i < g->n; i++) {
        const gnode_t *nd = &g->nodes[i];
        if (nd->kind == 0) { nl++; continue; }
        fprintf(stderr, "[tinycudart]   node %zu after %zu launches (last %s): %s %s %zu bytes dst %p src %p\n", i, nl,
                nl ? g->nodes[i - 1].kind == 0 ? g->nodes[i - 1].name : "(not a launch)" : "-", kinds[nd->kind],
                nd->kind == 1 && nd->mkind >= 0 && nd->mkind <= 4 ? dirs[nd->mkind] : "", nd->kind == 3 ? nd->width * nd->height : nd->n,
                nd->dst, nd->src);
      }
    } }
  if (pGraph) *pGraph = (cudaGraph_t)g;
  return E(cudaSuccess);
}
cudaError_t cudaStreamIsCapturing(cudaStream_t s, enum cudaStreamCaptureStatus *status) {
  if (status) *status = tinycudart_capturing_nv(nvs_of(s)) ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return E(cudaSuccess);
}
// WHERE THE COPIES ARE (2026-12-07). The driver keeps a token resident as one chain of launches; copies and fills go on
// the copy queue, so a recording used to need all of them before the first launch. QEngine's decode step has three
// small uploads first, a 4 KB zero-fill of a workspace among its launches, and the 4-byte read-back of the token last.
// So: the copies before the first launch run ahead of the token as before, those after the last launch run behind it
// (on this one in-order queue they still follow its work), and between them a device-to-device copy or a zero-fill is
// allowed, both served by the lent copy kernel (a zero-fill copies from g_zero), which is a launch and joins the chain.
// Anything else between the launches (an upload, a fill with another byte, a strided copy) keeps the token unrecorded.
static void shape(struct CUgraphExec_st *e) {
  e->fl = e->ll = 0;
  e->zero_need = 0;
  int any = 0;
  for (size_t i = 0; i < e->n; i++) if (e->nodes[i].kind == 0) { if (!any) e->fl = i; e->ll = i; any = 1; }
  e->eligible = any;
  // a copy between the launches has to be a kernel to join the chain: not with TINYCUDART_D2D_KERNEL=0 (cudart_api.c)
  const char *d2dk = getenv("TINYCUDART_D2D_KERNEL");
  const int chain_copies = !(d2dk && *d2dk == '0');
  for (size_t i = e->fl; any && i <= e->ll; i++) {
    const gnode_t *nd = &e->nodes[i];
    if (nd->kind == 0) continue;
    if (!chain_copies) { e->eligible = 0; break; }
    if (nd->kind == 2 && nd->value == 0) { if (nd->n > e->zero_need) e->zero_need = nd->n; continue; }
    if (nd->kind == 1 && nd->mkind == cudaMemcpyDeviceToDevice) continue;
    e->eligible = 0;
  }
  // The recording's size, from above: per launch a 512-byte descriptor and its constant bank (the parameters after the
  // kernel's parameter base, at most 0x200 on the cards supported; 896 bytes at least, 256-aligned). A copy or a fill
  // between the launches is a launch of the copy kernel.
  e->rec_bytes = 0;
  for (size_t i = e->fl; any && i <= e->ll; i++) {
    size_t cb = 0x200 + (e->nodes[i].kind == 0 ? e->nodes[i].plen : 64);
    if (cb < 896) cb = 896;
    e->rec_bytes += 512 + ((cb + 255) & ~(size_t)255);
  }
}
// One per card: a token copies its zeroes from memory on its own card.
static void *g_zero[TINYNV_MAX_DEVICES];
static size_t g_zero_n[TINYNV_MAX_DEVICES];
static int ord_of(tinynv_stream_t s) { int i = tinynv_device_index(tinynv_stream_device(s)); return i < 0 ? 0 : i; }
// The zeroes a zero-fill inside a resident token copies from; grown outside any recording, kept for the process.
// A buffer that is outgrown is NOT freed: every token recorded while it was current copies from its address for as long
// as that token is replayed. Freeing it hung QEngine's drafted decode (2026-12-07): a later graph needed a larger fill,
// the old buffer went back to the allocator and was handed out again, and the earlier tokens "zeroed" a workspace of
// counters with someone else's data - the next replay of one of them waited on those counters for ever. The first
// buffer is 64 KB so that growing (and the few KB it strands) is rare.
static int zero_ready(size_t n, int ord) {
  if (n <= g_zero_n[ord]) return 1;
  const size_t want = n < 65536 ? 65536 : n;
  void *p = NULL;
  int prev = 0;
  cudaGetDevice(&prev);
  if (prev != ord) cudaSetDevice(ord);   // on the token's card, whichever card this thread has current
  int ok = cudaMalloc(&p, want) == cudaSuccess && cudaMemset(p, 0, want) == cudaSuccess;
  if (!ok) { if (p) cudaFree(p); (void)cudaGetLastError(); }
  if (prev != ord) cudaSetDevice(prev);
  if (!ok) return 0;
  g_zero[ord] = p;   // (the previous one stays allocated: see above)
  g_zero_n[ord] = want;
  return 1;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pExec, cudaGraph_t graph, unsigned long long flags) {
  (void)flags;
  struct CUgraph_st *g = (struct CUgraph_st *)graph;
  if (!g || !pExec) return E(cudaErrorInvalidValue);
  struct CUgraphExec_st *e = calloc(1, sizeof(*e));
  if (!e) return E(cudaErrorMemoryAllocation);
  e->nodes = clone_nodes(g->nodes, g->n);
  if (!e->nodes) { free(e); return E(cudaErrorMemoryAllocation); }
  e->n = g->n;
  shape(e);
  *pExec = (cudaGraphExec_t)e;
  return E(cudaSuccess);
}
static void drop_resident(struct CUgraphExec_st *e) {
  if (e->drv) { tinynv_graph_free(e->drv_on, e->drv); e->drv = NULL; }
  e->drv_refused = 0;
}
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo *info) {
  struct CUgraphExec_st *e = (struct CUgraphExec_st *)exec;
  struct CUgraph_st *g = (struct CUgraph_st *)graph;
  if (!e || !g) return E(cudaErrorInvalidValue);
  drop_resident(e);   // the new recording is a different token
  gnode_t *fresh = clone_nodes(g->nodes, g->n);
  if (!fresh) return E(cudaErrorMemoryAllocation);
  free_nodes(e->nodes, e->n);
  e->nodes = fresh;
  e->n = g->n;
  shape(e);
  if (info) { memset(info, 0, sizeof(*info)); info->result = cudaGraphExecUpdateSuccess; }
  return E(cudaSuccess);
}
// One replay of the recording. With the driver keeping the token resident (TINYNV_GRAPH_RESIDENT), the first replay
// records it there - the copies ahead run, the launches are recorded rather than run, sealing runs the whole token as
// one chain, and the copies behind run - and every replay after that is the copies ahead, one batch, the copies
// behind (shape() says which recordings qualify). One that does not is replayed launch by launch, as is one the
// driver declines.
static cudaError_t replay_launch(gnode_t *nd, tinynv_stream_t nvs, size_t i) {
  tinycudart_count_launch(nd->name);
  double t0 = tinycudart_now_ns();
  tinynv_status_t st = tinynv_launch(nvs, nd->k, nd->g[0], nd->g[1], nd->g[2], nd->b[0], nd->b[1], nd->b[2], nd->smem, nd->params, nd->plen);
  tinycudart_time_launch(nd->name, tinycudart_now_ns() - t0);
  if (st != TINYNV_OK) {
    fprintf(stderr, "[tinycudart] graph launch: node %zu (%s) failed: %s (%s)\n", i, nd->name, tinynv_status_str(st), tinynv_last_error());
    return E(cudaErrorUnknown);
  }
  return cudaSuccess;
}
// A node that is not a launch, run in place. Inside a token being recorded, a zero-fill is a copy from g_zero.
static cudaError_t run_other(const gnode_t *nd, cudaStream_t s, tinynv_stream_t nvs, int as_chain) {
  if (nd->kind == 1) return cudaMemcpyAsync(nd->dst, nd->src, nd->n, (enum cudaMemcpyKind)nd->mkind, s);
  if (nd->kind == 3) return cudaMemcpy2DAsync(nd->dst, nd->dpitch, nd->src, nd->spitch, nd->width, nd->height, (enum cudaMemcpyKind)nd->mkind, s);
  if (as_chain) return nd->n ? cudaMemcpyAsync(nd->dst, g_zero[ord_of(nvs)], nd->n, cudaMemcpyDeviceToDevice, s) : cudaSuccess;
  return cudaMemsetAsync(nd->dst, nd->value, nd->n, s);
}
static cudaError_t run_range(struct CUgraphExec_st *e, size_t a, size_t b, cudaStream_t s, tinynv_stream_t nvs, int as_chain) {
  for (size_t i = a; i < b; i++) {
    gnode_t *nd = &e->nodes[i];
    cudaError_t r = nd->kind == 0 ? replay_launch(nd, nvs, i) : run_other(nd, s, nvs, as_chain);
    if (r != cudaSuccess) return r;
  }
  return cudaSuccess;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s) {
  struct CUgraphExec_st *e = (struct CUgraphExec_st *)exec;
  if (!e) return E(cudaErrorInvalidValue);
  tinynv_stream_t nvs = nvs_of(s);
  cudaError_t r;
  // its recording's range went to another token (the driver's arena was full): record it again on this replay
  if (e->drv && tinynv_graph_evicted(e->drv)) { drop_resident(e); g_rerecords++; }
  // a refusal for want of room is not for good: the token tries again later, when other tokens may have let go
  if (e->drv_refused && e->retry_at && e->launched >= e->retry_at) { e->drv_refused = 0; e->retry_at = 0; }
  if (e->drv) {   // a resident token: the copies ahead of it, the token as one batch, the copies behind it
    if ((r = run_range(e, 0, e->fl, s, nvs, 0)) != cudaSuccess) return r;
    tinynv_status_t st = tinynv_graph_launch(nvs, e->drv);
    if (st != TINYNV_OK) {
      fprintf(stderr, "[tinycudart] the resident token could not be replayed (%s)\n", tinynv_last_error());
      return E(cudaErrorUnknown);
    }
    if ((r = run_range(e, e->ll + 1, e->n, s, nvs, 0)) != cudaSuccess) return r;
    e->launched++; g_graph_launches++; g_nodes_replayed += e->n; g_resident_replays++;
    return E(cudaSuccess);
  }
  if (!e->drv_refused && (!e->eligible || !zero_ready(e->zero_need, ord_of(nvs)))) e->drv_refused = 1;
  if (e->drv_refused) {   // launch by launch, every node in its place
    if ((r = run_range(e, 0, e->n, s, nvs, 0)) != cudaSuccess) return r;
  } else {
    if ((r = run_range(e, 0, e->fl, s, nvs, 0)) != cudaSuccess) return r;
    tinynv_status_t st = tinynv_graph_begin_hint(nvs, e->rec_bytes);
    if (st != TINYNV_OK) {
      e->drv_refused = 1;
      if (st != TINYNV_ERR_UNSUPPORTED) e->retry_at = e->launched + 256;
      if (st != TINYNV_ERR_UNSUPPORTED && g_refused_msgs++ < 20)
        fprintf(stderr, "[tinycudart] the token will not be kept resident for now (%s); replaying launch by launch%s\n", tinynv_last_error(),
                g_refused_msgs == 20 ? " (further refusals not reported)" : "");
      if ((r = run_range(e, e->fl, e->n, s, nvs, 0)) != cudaSuccess) return r;
    } else {
      if ((r = run_range(e, e->fl, e->ll + 1, s, nvs, 1)) != cudaSuccess) return r;   // recorded, not run
      st = tinynv_graph_end(nvs, &e->drv);
      if (st != TINYNV_OK || !e->drv) {
        // the recorded launches did not run: run them now, and never record this one again
        e->drv = NULL; e->drv_refused = 1; e->retry_at = e->launched + 256;
        fprintf(stderr, "[tinycudart] the token could not be kept resident (%s); replaying launch by launch\n", tinynv_last_error());
        if ((r = run_range(e, e->fl, e->ll + 1, s, nvs, 0)) != cudaSuccess) return r;
      } else { e->drv_on = nvs; g_resident_records++; }
      if ((r = run_range(e, e->ll + 1, e->n, s, nvs, 0)) != cudaSuccess) return r;
    }
  }
  e->launched++;
  g_graph_launches++;
  g_nodes_replayed += e->n;
  return E(cudaSuccess);
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  struct CUgraph_st *g = (struct CUgraph_st *)graph;
  if (g) { free_nodes(g->nodes, g->n); free(g); }
  return E(cudaSuccess);
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
  struct CUgraphExec_st *e = (struct CUgraphExec_st *)exec;
  if (e) { drop_resident(e); free_nodes(e->nodes, e->n); free(e); }
  return E(cudaSuccess);
}
// At exit, whenever a capture happened: how much of the run was replayed rather than issued by the caller.
void tinycudart_graph_stats(void) {
  if (!g_captures) return;
  for (int i = 0; i < CAPTURE_UNRECORDED && g_unrec[i].what; i++)
    fprintf(stderr, "[tinycudart] graphs: %lu call%s to %s happened DURING a capture and were not recorded - a replay is missing that work\n",
            g_unrec[i].n, g_unrec[i].n == 1 ? "" : "s", g_unrec[i].what);
  TINYNV_INFO("[tinycudart] graphs: %lu captures recorded %lu nodes; %lu graph launches replayed %lu nodes (%.1f a launch); "
                  "%lu tokens kept resident by the driver, %lu replays as one batch\n",
          g_captures, g_nodes_recorded, g_graph_launches, g_nodes_replayed,
          g_graph_launches ? (double)g_nodes_replayed / (double)g_graph_launches : 0.0, g_resident_records, g_resident_replays);
  if (g_rerecords || g_refused_msgs)
    TINYNV_INFO("[tinycudart] graphs: %lu tokens recorded again after the driver evicted them; %lu refusals\n", g_rerecords, g_refused_msgs);
}
