// libtinycudart — the CUDA runtime ABI subset that clang-compiled ggml-cuda host code calls, backed by libtinynv (tinynv.h).
// Implements the classic launch ABI (cudaConfigureCall/SetupArgument/Launch) clang emits when it can't detect the CUDA version.
#include <stdio.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <sys/un.h>
#include <sys/mman.h>
#include "tinynv.h"
#include "hostpool.h"
typedef int cudaError_t;
enum { cudaSuccess=0, cudaErrorInvalidValue=1, cudaErrorMemoryAllocation=2, cudaErrorNoDevice=100, cudaErrorInvalidDevice=101, cudaErrorInvalidDeviceFunction=98, cudaErrorNotSupported=801, cudaErrorUnknown=999,
       cudaErrorHostMemoryAlreadyRegistered=712, cudaErrorHostMemoryNotRegistered=713 };
enum { cudaHostAllocMapped=0x02, cudaHostRegisterMapped=0x02 };   // driver_types.h
enum { cudaMemcpyHostToHost=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2, cudaMemcpyDeviceToDevice=3, cudaMemcpyDefault=4 };
typedef struct { unsigned x,y,z; } dim3;
typedef void* cudaStream_t;
extern int tinycudart_extract_cubin(const void*, const void**, size_t*);
extern int tinycudart_cubin_kernels(const void*, size_t, char***);
extern char* tinycudart_demangle(const char*); // demangle.cpp, LLVM's demangler
// Host stubs are mangled by clang on macOS, device code by nvcc on Linux, and they disagree in two places: clang marks a
// `static` kernel with the internal-linkage L (_ZL...), nvcc does not; and int64_t is `long long` (x) on macOS but `long`
// (l) on Linux, likewise uint64_t (y vs m). The parameters are the same size on both sides, so the launch layout is
// identical; only the names differ. Names are therefore matched by their DEMANGLED text with "long long" collapsed to
// "long", which covers both differences at once without guessing at positions in the mangled string.
static char* canon(const char* mangled){
  char* d=tinycudart_demangle(mangled); if (!d) return NULL;
  // nvcc wraps a TU's static device functions in a namespace named _INTERNAL_<hash>_<file>_<hash>_<n>; clang does not.
  // A function-pointer template argument therefore reads `&_INTERNAL_...::f(...)` on one side and `&f(...)` on the other.
  char* out=malloc(strlen(d)+1); char* o=out; const char* p=d;
  while (*p){
    if (!strncmp(p,"_INTERNAL_",10)){ const char* q=p; while (*q && (isalnum((unsigned char)*q)||*q=='_')) q++; if (q[0]==':'&&q[1]==':'){ p=q+2; continue; } }
    if (!strncmp(p,"long long",9)){ memcpy(o,"long",4); o+=4; p+=9; continue; } // int64_t is long long on macOS, long on Linux
    if (isdigit((unsigned char)*p)){ // an integer literal (a template value argument): 128ll on macOS is 128l on Linux, 3ull is 3ul
      while (isdigit((unsigned char)*p)) *o++=*p++;
      if (p[0]=='u') *o++=*p++;
      if (p[0]=='l'&&p[1]=='l'&&!isalnum((unsigned char)p[2])&&p[2]!='_'){ *o++='l'; p+=2; }
      continue;
    }
    *o++=*p++;
  }
  *o=0; free(d); return out;
}

// SEVERAL CARDS IN ONE PROCESS (2026-12-07). One context per CUDA ordinal: the card's driver handle and its default
// stream, opened the first time that ordinal is used. The current device is per thread, as CUDA's is; a thread that
// never chose one follows the process default, which is whatever was selected before the first context opened (so a
// program that picks its card once, from any thread, before using it behaves exactly as when there was only one).
typedef struct { tinynv_device_t dev; tinynv_stream_t stream; atomic_int init; int nodev; } ctx_t;
static ctx_t g_ctx[TINYNV_MAX_DEVICES];
static _Thread_local int t_ordinal = -1;
static atomic_int g_any_init;
static ctx_t *cur(void);
int tinycudart_current_device(void);
#define g_dev (cur()->dev)
#define g_default_stream (cur()->stream)
static int stats_on(void); static void stats_dump(void);
static int g_init_prof = -1;
static int init_prof_on(void){ if (g_init_prof<0){ const char* v=getenv("TINYCUDART_INIT_PROFILE"); g_init_prof=(v&&*v=='1'); } return g_init_prof; }
static double g_prof_ensure_ns, g_prof_extract_ns, g_prof_modload_ns, g_prof_knames_ns, g_prof_canon_fat_ns, g_prof_regfunc_ns, g_prof_regfunc_canon_ns, g_prof_props_ns, g_prof_t0;
double tinycudart_now_ns(void);
// host-stub address -> kernel. ggml registers ~8000 kernels and launches thousands per token, so this is an open-addressing
// hash on the stub address rather than a linear table; it grows by doubling.
typedef struct { const void* hostfun; tinynv_kernel_t k; const char* name; } func_t;
static func_t* g_funcs; static size_t g_fcap, g_nfuncs;
static size_t fslot(const void* p, size_t cap){ uintptr_t x=(uintptr_t)p; x^=x>>17; x*=0x9E3779B97F4A7C15ull; x^=x>>29; return (size_t)x & (cap-1); }
static func_t* flookup(const void* p){ if (!g_fcap) return NULL; for (size_t i=fslot(p,g_fcap);;i=(i+1)&(g_fcap-1)){ if (!g_funcs[i].hostfun) return NULL; if (g_funcs[i].hostfun==p) return &g_funcs[i]; } }
static void finsert(const void* p, tinynv_kernel_t k, const char* name){
  if ((g_nfuncs+1)*2 > g_fcap){ size_t ncap=g_fcap?g_fcap*2:16384; func_t* nf=calloc(ncap,sizeof(func_t));
    for (size_t i=0;i<g_fcap;i++) if (g_funcs[i].hostfun){ size_t j=fslot(g_funcs[i].hostfun,ncap); while (nf[j].hostfun) j=(j+1)&(ncap-1); nf[j]=g_funcs[i]; }
    free(g_funcs); g_funcs=nf; g_fcap=ncap; }
  func_t* f=flookup(p); if (f){ f->k=k; return; }
  size_t i=fslot(p,g_fcap); while (g_funcs[i].hostfun) i=(i+1)&(g_fcap-1); g_funcs[i].hostfun=p; g_funcs[i].k=k; g_funcs[i].name=name; g_nfuncs++;
}
// classic-ABI launch state and the last error: per thread, as in CUDA (one thread per card launches concurrently)
static _Thread_local dim3 g_grid, g_block; static _Thread_local size_t g_shmem; static _Thread_local tinynv_stream_t g_stream;
static _Thread_local unsigned char g_params[4096]; static _Thread_local size_t g_params_len;
static _Thread_local cudaError_t g_lasterr = cudaSuccess;

typedef struct {
  char socket[sizeof(((struct sockaddr_un *)0)->sun_path)];
  tinynv_device_props_t props;
  size_t free_mem;
} runtime_card_t;

static pthread_once_t g_catalog_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_device_lock = PTHREAD_MUTEX_INITIALIZER;
static runtime_card_t *g_cards;
static int g_card_count, g_managed;
static atomic_int g_ordinal;   // the process default device

// TINYCUDART_DEVICES=/sock/a,/sock/b: the CUDA devices, in order, instead of the server's manifest. The same socket may
// appear twice: each entry is a session of its own, so one card serves as two devices - how a multi-card program is
// exercised with one card. TINYCUDART_DEVICE_MIB caps the memory each reports (sessions on one card share its VRAM).
static int devices_from_env(void) {
  const char *list = getenv("TINYCUDART_DEVICES");
  if (!list || !*list) return 0;
  g_managed = 1;
  const char *cap = getenv("TINYCUDART_DEVICE_MIB");
  const size_t cap_bytes = cap && *cap ? (size_t)strtoull(cap, NULL, 10) << 20 : 0;
  char buf[2048];
  snprintf(buf, sizeof buf, "%s", list);
  for (char *save = NULL, *t = strtok_r(buf, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
    runtime_card_t card;
    memset(&card, 0, sizeof card);
    if (g_card_count >= TINYNV_MAX_DEVICES || strlen(t) >= sizeof card.socket) break;
    if (tinynv_probe_socket(t, &card.props, &card.free_mem) != TINYNV_OK || !card.props.cc_major) {
      fprintf(stderr, "[tinycudart] TINYCUDART_DEVICES: cannot read CUDA%d on %s: %s\n", g_card_count, t, tinynv_last_error());
      break;
    }
    if (cap_bytes && card.props.total_mem > cap_bytes) card.props.total_mem = cap_bytes;
    if (card.free_mem > card.props.total_mem) card.free_mem = card.props.total_mem;
    snprintf(card.socket, sizeof card.socket, "%s", t);
    runtime_card_t *l = realloc(g_cards, (size_t)(g_card_count + 1) * sizeof(card));
    if (!l) break;
    g_cards = l;
    g_cards[g_card_count++] = card;
  }
  fprintf(stderr, "[tinycudart] %d CUDA device%s from TINYCUDART_DEVICES%s\n", g_card_count, g_card_count == 1 ? "" : "s",
          cap_bytes ? " (memory capped by TINYCUDART_DEVICE_MIB)" : "");
  return 1;
}

static void discover_cards(void) {
  if (devices_from_env()) return;
  const char *sock = getenv("TINYNV_SOCKET");
  if (!sock || !*sock) sock = getenv("TINYNV_FW_SOCK");
  const char *server = getenv("TINYNV_FW_SERVER");
  const char *mode = getenv("TINYNV_FW_MODE");
  if ((server && !strcmp(server, "0")) || (mode && !strcmp(mode, "local"))) return;
  if (!sock || !*sock) {
    if ((!server || !*server) && (!mode || strcmp(mode, "server"))) return;
    sock = "/tmp/tinygpu-fw.sock";
  }
  char manifest[sizeof(g_cards->socket) + sizeof(".devices")];
  if (snprintf(manifest, sizeof manifest, "%s.devices", sock) >= (int)sizeof manifest) return;
  FILE *file = fopen(manifest, "r");
  if (!file && errno == ENOENT) return;
  g_managed = 1;
  if (!file) {
    fprintf(stderr, "[tinycudart] cannot read %s: %s\n", manifest, strerror(errno));
    return;
  }

  char line[sizeof(g_cards->socket)];
  uint64_t vram_limit;
  char end;
  int ok = fgets(line, sizeof line, file) &&
           sscanf(line, "TINYNV_DEVICES_V1 %" SCNu64 "%c", &vram_limit, &end) == 2 && end == '\n';
  while (ok && fgets(line, sizeof line, file)) {
    size_t len = strlen(line);
    if (len < 2 || line[0] != '/' || line[len - 1] != '\n' || g_card_count == 255) {
      ok = 0;
      break;
    }
    line[len - 1] = '\0';
    if (!g_card_count && strcmp(line, sock)) {
      ok = 0;
      break;
    }
    for (int i = 0; i < g_card_count; i++) {
      if (!strcmp(g_cards[i].socket, line)) ok = 0;
    }
    if (!ok) break;

    runtime_card_t card;
    if (tinynv_probe_socket(line, &card.props, &card.free_mem) != TINYNV_OK || !card.props.cc_major) {
      fprintf(stderr, "[tinycudart] cannot read CUDA%d on %s: %s\n", g_card_count, line, tinynv_last_error());
      ok = 0;
      break;
    }
    if (vram_limit && card.props.total_mem > vram_limit) card.props.total_mem = vram_limit;
    if (card.free_mem > card.props.total_mem) card.free_mem = card.props.total_mem;
    memcpy(card.socket, line, len);
    runtime_card_t *list = realloc(g_cards, (size_t)(g_card_count + 1) * sizeof(card));
    if (!list) {
      ok = 0;
      break;
    }
    g_cards = list;
    g_cards[g_card_count++] = card;
  }
  if (!ok || ferror(file) || !g_card_count) {
    fprintf(stderr, "[tinycudart] incomplete CUDA device list in %s\n", manifest);
    free(g_cards);
    g_cards = NULL;
    g_card_count = 0;
  }
  fclose(file);
}

/* One compute context per CUDA ordinal. Discovery and host-side module registration leave every context unattached
 * until the application uses that ordinal. */
static void register_lent_kernels(tinynv_device_t dev) {
  // Lend the driver a copy kernel for downloads (libtinycudart/copy1d.cu): a download served by a kernel on the compute
  // engine has no copy-engine handoff at the token boundary. Registration alone changes nothing; the driver takes the
  // path only under TINYNV_DOWNLOAD_VIA_COMPUTE=1 and names it at start-up. A refusal is loud and leaves the copy engine.
  // (A module belongs to no card, so one load serves every card; each card is lent the kernel itself.)
  static tinynv_kernel_t k1, k2; static int loaded;
  if (!loaded) {
    loaded = 1;
    { extern unsigned char copy1d_cubin[]; extern unsigned int copy1d_cubin_len; tinynv_module_t mod=NULL;
      if (tinynv_module_load(dev,copy1d_cubin,copy1d_cubin_len,&mod)!=TINYNV_OK || tinynv_get_kernel(mod,"tinycudart_copy1d",&k1)!=TINYNV_OK) k1=NULL; }
    // And the keep-alive kernel (libtinycudart/keepalive.cu): one warp polling a host flag, launched by the driver after a
    // synchronisation under TINYNV_KEEPALIVE=1 so the compute engine stays scheduled across a token boundary.
    { extern unsigned char keepalive_cubin[]; extern unsigned int keepalive_cubin_len; tinynv_module_t mod=NULL;
      if (tinynv_module_load(dev,keepalive_cubin,keepalive_cubin_len,&mod)!=TINYNV_OK || tinynv_get_kernel(mod,"tinynv_keepalive",&k2)!=TINYNV_OK) k2=NULL; }
  }
  if (!k1 || tinynv_set_download_kernel(dev,k1,256,16)!=TINYNV_OK)
    fprintf(stderr,"[tinycudart] the download kernel was not registered (%s): downloads stay on the copy engine\n", tinynv_last_error());
  if (!k2 || tinynv_set_keepalive_kernel(dev,k2)!=TINYNV_OK)
    fprintf(stderr,"[tinycudart] the keep-alive kernel was not registered (%s): TINYNV_KEEPALIVE would do nothing\n", tinynv_last_error());
}

static ctx_t *ensure_ctx(int ord){
  if (ord < 0 || ord >= TINYNV_MAX_DEVICES) ord = 0;
  ctx_t *c = &g_ctx[ord];
  if (atomic_load_explicit(&c->init, memory_order_acquire)) return c;
  pthread_once(&g_catalog_once, discover_cards);
  pthread_mutex_lock(&g_device_lock);
  if (c->init) {
    pthread_mutex_unlock(&g_device_lock);
    return c;
  }
  double t0=init_prof_on()?tinycudart_now_ns():0;
  const char *sock = g_managed && ord < g_card_count ? g_cards[ord].socket : NULL;
  if ((g_managed && !sock) || tinynv_device_open(ord, sock, &c->dev)!=TINYNV_OK ||
      tinynv_stream_create(c->dev,&c->stream)!=TINYNV_OK){
    if (sock) fprintf(stderr,"[tinycudart] cannot attach CUDA%d on %s: %s\n", ord, sock, tinynv_last_error());
    else if (!g_managed) fprintf(stderr,"[tinycudart] driver init failed: %s -- reporting no CUDA devices\n", tinynv_last_error());
    c->nodev=1;
    c->dev=NULL;
    atomic_store_explicit(&c->init, 1, memory_order_release);
    pthread_mutex_unlock(&g_device_lock);
    return c;
  }
  register_lent_kernels(c->dev);
  if (!atomic_load(&g_any_init)) {
    TINYNV_INFO("[tinycudart] libtinynv build %s\n", tinynv_build_id());  // a stale binary announces itself (B's 4892427); TINYNV_DEBUG=1
    atexit(stats_dump);   // always: the flushed-sync count below prints whenever it is non-zero; the rest only with TINYCUDART_STATS=1
  }
  if (ord > 0 || g_managed) TINYNV_INFO("[tinycudart] CUDA%d attached%s%s\n", ord, sock ? " on " : "", sock ? sock : "");
  if (t0) g_prof_ensure_ns += tinycudart_now_ns() - t0;
  atomic_store(&g_any_init, 1);
  atomic_store_explicit(&c->init, 1, memory_order_release);
  pthread_mutex_unlock(&g_device_lock);
  return c;
}
static ctx_t *cur(void){ return ensure_ctx(tinycudart_current_device()); }
static void ensure_init(void){ (void)cur(); }
// accessors for the sibling libraries (libtinycublas)
tinynv_device_t tinycudart_device(void){ ensure_init(); return g_dev; }
tinynv_stream_t tinycudart_default_stream(void){ ensure_init(); return g_default_stream; }
tinynv_kernel_t tinycudart_kernel_for(const void* hostfun){ func_t* f=flookup(hostfun); return f?f->k:NULL; }
const char* tinycudart_kernel_name(const void* hostfun){ func_t* f=flookup(hostfun); return f?f->name:"(never registered)"; }
int  tinycudart_peek_error(void){ return g_lasterr; }
void tinycudart_set_error(int e){ g_lasterr=e; }

// Each fatbin gets its own handle (the ABI treats the returned void** as opaque), so functions register against the
// module they came from and the module is unloaded exactly once.
typedef struct { tinynv_module_t mod; int kernels, resolved, renamed, matched; int nnames; char **names, **canon; int nobj; char **objs, **objcanon; } fatbin_handle_t;
static int g_modules, g_kernels_total, g_resolved_total, g_renamed_total, g_matched_total;
static fatbin_handle_t** g_handles; static int g_nhandles, g_hcap;
// every driver failure is reported with the driver's own words, since ggml only ever sees "CUDA error"
static cudaError_t drv(const char* what, tinynv_status_t st){ if (st!=TINYNV_OK) fprintf(stderr,"[tinycudart] %s failed: %s (%s)\n", what, tinynv_status_str(st), tinynv_last_error()); return st==TINYNV_OK?cudaSuccess:cudaErrorUnknown; }
// TINYCUDART_TRACE=1: one line per launch / copy / fill / sync, with the kernel name and sizes -- the CUDA-API-level view of a run,
// which is where a wrong result is first localised to a kernel. TINYCUDART_STATS=1: at exit, launches per kernel and bytes moved.
static int g_trace=-1, g_stats=-1;
int tinycudart_trace(void){ if (g_trace<0){ const char* v=getenv("TINYCUDART_TRACE"); g_trace=(v&&*v=='1'); } return g_trace; }
static int stats_on(void){ if (g_stats<0){ const char* v=getenv("TINYCUDART_STATS"); g_stats=(v&&*v=='1'); } return g_stats; }
typedef struct { const char* name; unsigned long launches; double ns; } kstat_t;
static unsigned long g_syncs;   // stream/device/event waits and synchronous copies: each one breaks the launch chain
static kstat_t* g_kstats; static size_t g_nkstats, g_kcap; static unsigned long g_launches, g_copies; static unsigned long long g_bytes_h2d, g_bytes_d2h, g_bytes_d2d, g_bytes_set;
// The caller's own time between one launch returning and the next arriving (ggml-cuda's dispatch and llama.cpp above it),
// against the time inside tinynv_launch. Paired only when the previous CUDA call was also a launch, so a wait or a copy
// between them is not counted as the caller thinking. The stats' own name loops run outside both brackets.
double tinycudart_now_ns(void);
static double g_last_ret, g_between_ns; static int g_last_was_launch; static unsigned long g_between_n;
// The host's turnaround after a wait: from a synchronisation returning (the logits read back, on a decode) to the next
// launch, whatever copies happen between - sampling, the next graph's build and scheduling, the input uploads. This is
// the host's share of the token boundary the kernel profile measures on the engine's clock.
static double g_sync_ret, g_turn_ns, g_turn_max; static int g_after_sync; static unsigned long g_turn_n;
void tinycudart_count_launch(const char* name){ g_launches++; if (!stats_on()) return;
  { double now=tinycudart_now_ns(); if (g_last_was_launch && g_last_ret>0) { g_between_ns+=now-g_last_ret; g_between_n++; }
    // the first four are the load, the prompt and the warm-up, whose turnarounds are not a token's
    if (g_after_sync) { static unsigned long seen; double d=now-g_sync_ret; g_after_sync=0;
      if (seen++ >= 4) { g_turn_ns+=d; g_turn_n++; if (d>g_turn_max) g_turn_max=d; } } }
  for (size_t i=0;i<g_nkstats;i++) if (g_kstats[i].name==name){ g_kstats[i].launches++; return; }
  if (g_nkstats==g_kcap){ g_kcap=g_kcap?g_kcap*2:256; g_kstats=realloc(g_kstats,g_kcap*sizeof(*g_kstats)); }
  g_kstats[g_nkstats].name=name; g_kstats[g_nkstats].launches=1; g_nkstats++; }
// Wall time around tinynv_launch, per kernel. Under TINYNV_SYNC=1 TINYNV_CHAIN_DEPTH=1 every launch is waited on before
// the call returns, so this is the kernel's execution time plus a fixed round trip; in the default async mode it is only the
// submission cost. The dump says which mode it was.
void tinycudart_time_launch(const char* name, double ns){ if (!stats_on()) return;
  for (size_t i=0;i<g_nkstats;i++) if (g_kstats[i].name==name){ g_kstats[i].ns+=ns; break; }
  g_last_ret=tinycudart_now_ns(); g_last_was_launch=1; }
void tinycudart_count_sync(void){ g_syncs++; g_last_was_launch=0; }
static unsigned long g_syncs_flushed;   // answered without waiting: the driver said nothing outstanding needed it (inline uploads only)
void tinycudart_count_sync_flushed(void){ g_syncs_flushed++; }
static double g_api_ns[8]; static unsigned long g_api_n[8];
void tinycudart_time_api(int kind, double ns){ g_last_was_launch=0; if (!stats_on()||kind<0||kind>7) return; g_api_ns[kind]+=ns; g_api_n[kind]++;
  // the FIRST synchronisation after the last launch (the logits read back, on a decode) starts the turnaround; the input
  // copies that follow before the next launch are part of it, not a new start
  if ((kind==1||kind==3||kind==6) && !g_after_sync) { g_sync_ret=tinycudart_now_ns(); g_after_sync=1; } }
double tinycudart_now_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e9+ts.tv_nsec; }
void tinycudart_count_copy(int kind, unsigned long long n){ g_copies++; g_last_was_launch=0; if (kind==1) g_bytes_h2d+=n; else if (kind==2) g_bytes_d2h+=n; else if (kind==3) g_bytes_d2d+=n; else g_bytes_set+=n; }
static int cmp_kstat(const void* a, const void* b){ double x=((const kstat_t*)a)->ns, y=((const kstat_t*)b)->ns; if (x!=y) return x<y?1:-1;
  unsigned long lx=((const kstat_t*)a)->launches, ly=((const kstat_t*)b)->launches; return lx<ly?1:lx>ly?-1:0; }
static void stats_dump(void){
  { extern void tinycudart_graph_stats(void); tinycudart_graph_stats(); }
  if (g_syncs_flushed) fprintf(stderr,"[tinycudart] %lu synchronizations were answered without a wait - the driver said nothing outstanding needed one (inline uploads only), so they flushed and returned\n", g_syncs_flushed);
  if (!stats_on()) return;
  fprintf(stderr,"[tinycudart] stats: %lu launches, %lu copies/fills: h2d %.1f MB, d2h %.1f MB, d2d %.1f MB, memset %.1f MB\n", g_launches, g_copies,
          g_bytes_h2d/1048576.0, g_bytes_d2h/1048576.0, g_bytes_d2d/1048576.0, g_bytes_set/1048576.0);
  const char* sync=getenv("TINYNV_SYNC"); const char* depth=getenv("TINYNV_CHAIN_DEPTH");
  double total=0; for (size_t i=0;i<g_nkstats;i++) total+=g_kstats[i].ns;
  fprintf(stderr,"[tinycudart] stats: %lu synchronizations (waits + synchronous copies); launch wall time %.1f ms total, %s\n", g_syncs, total/1e6,
          (sync&&*sync=='1'&&depth&&*depth=='1') ? "sync + depth 1: this is execution time per kernel plus one round trip each"
                                                  : "async: this is submission cost only, NOT execution time");
  { static const char* kinds[8]={"memcpyAsync","memcpy","memsetAsync","streamSynchronize","eventRecord","streamWaitEvent","eventSynchronize","?"};
    for (int i=0;i<8;i++) if (g_api_n[i]) fprintf(stderr,"[tinycudart]   api %-18s %8lu calls  %9.1f ms  %7.1f us/call\n", kinds[i], g_api_n[i], g_api_ns[i]/1e6, g_api_ns[i]/1e3/g_api_n[i]); }
  if (g_between_n) fprintf(stderr,"[tinycudart] stats: between consecutive launches the caller spent %.2f us a launch (%lu pairs: ggml-cuda's dispatch and "
                           "llama.cpp above it); inside tinynv_launch %.2f us a launch - the host's cost per launch is their sum\n",
                           g_between_ns/1e3/g_between_n, g_between_n, g_launches?total/1e3/g_launches:0.0);
  if (g_turn_n) fprintf(stderr,"[tinycudart] stats: after a synchronisation returned, the host took %.1f us to issue the next launch (%lu times after the first four, worst %.1f us): "
                       "sampling, the next graph's build and scheduling, input uploads - the host's share of the token boundary\n",
                       g_turn_ns/1e3/g_turn_n, g_turn_n, g_turn_max/1e3);
  qsort(g_kstats,g_nkstats,sizeof(*g_kstats),cmp_kstat);
  for (size_t i=0;i<g_nkstats && i<40;i++) fprintf(stderr,"[tinycudart]   %8lu  %9.1f ms  %7.1f us/launch  %s\n", g_kstats[i].launches, g_kstats[i].ns/1e6,
          g_kstats[i].launches ? g_kstats[i].ns/1e3/g_kstats[i].launches : 0.0, g_kstats[i].name);
  if (g_nkstats>40) fprintf(stderr,"[tinycudart]   ... and %zu more kernels\n", g_nkstats-40);
}
static int quiet(void){ static int q=-1; if (q<0){ const char* v=getenv("TINYCUDART_VERBOSE"); q=!(v&&*v=='1'); } return q; }

void** __cudaRegisterFatBinary(void* fatCubin){
  fatbin_handle_t* h=calloc(1,sizeof(*h));
  const void* cubin; size_t len;
  int prof=init_prof_on();
  double t0=prof?tinycudart_now_ns():0;
  if (t0 && !g_prof_t0) g_prof_t0=t0;
  if (tinycudart_extract_cubin(fatCubin,&cubin,&len)!=0){ fprintf(stderr,"[tinycudart] no cubin in fatbin\n"); return (void**)h; }
  double t1=prof?tinycudart_now_ns():0;
  if (tinynv_module_load(tinynv_runtime_device(),cubin,len,&h->mod)!=TINYNV_OK){ fprintf(stderr,"[tinycudart] module_load failed (%zu byte cubin): %s\n",len,tinynv_last_error()); h->mod=NULL; }
  else { g_modules++; if (!quiet()) fprintf(stderr,"[tinycudart] loaded module: cubin %zu bytes\n", len); }
  double t2=prof?tinycudart_now_ns():0;
  h->nnames=tinycudart_cubin_kernels(cubin,len,&h->names); if (h->nnames<0) h->nnames=0;
  double t3=prof?tinycudart_now_ns():0;
  h->canon=calloc((size_t)h->nnames,sizeof(char*)); for (int i=0;i<h->nnames;i++) h->canon[i]=canon(h->names[i]);
  double t4=prof?tinycudart_now_ns():0;
  if (prof){ g_prof_extract_ns+=t1-t0; g_prof_modload_ns+=t2-t1; g_prof_knames_ns+=t3-t2; g_prof_canon_fat_ns+=t4-t3; }
  if (g_nhandles==g_hcap){ g_hcap=g_hcap?g_hcap*2:256; g_handles=realloc(g_handles,(size_t)g_hcap*sizeof(*g_handles)); }
  g_handles[g_nhandles++]=h;
  return (void**)h;
}
void __cudaRegisterFatBinaryEnd(void** hh){
  fatbin_handle_t* h=(fatbin_handle_t*)hh; if (!h) return;
  // (totals are accumulated per registration: clang only calls this when it detected a CUDA >= 10.1 SDK, which it did not)
  if (!quiet() || h->resolved<h->kernels)
    fprintf(stderr,"[tinycudart] module %d: %d kernels registered, %d resolved (%d via internal-linkage rename)%s\n",
            g_modules, h->kernels, h->resolved, h->renamed, h->resolved<h->kernels ? " -- unresolved ones fail at launch, not here" : "");
}
void __cudaUnregisterFatBinary(void** hh){ fatbin_handle_t* h=(fatbin_handle_t*)hh; if (!h) return; if (h->mod) tinynv_module_unload(h->mod); h->mod=NULL; free(h); }
void __cudaRegisterFunction(void** hh,const char* hostFun,char* devFun,const char* name,int tl,void* a,void* b,void* c,void* d,int* e){
  (void)devFun;(void)tl;(void)a;(void)b;(void)c;(void)d;(void)e;
  int prof=init_prof_on();
  double t0=prof?tinycudart_now_ns():0;
  fatbin_handle_t* h=(fatbin_handle_t*)hh; tinynv_kernel_t k=NULL; int renamed=0;
  if (h && h->mod){
    if (tinynv_get_kernel(h->mod,name,&k)!=TINYNV_OK){
      // clang mangles a `static __global__` kernel with the Itanium internal-linkage marker (_ZL...); nvcc's device
      // compiler gives the same kernel external linkage in the cubin and mangles it without the marker (_Z...).
      // ggml declares nearly every kernel static, so this is the common case, not the exception.
      if (name[0]=='_'&&name[1]=='Z'&&name[2]=='L'){ char alt[1024]; snprintf(alt,sizeof alt,"_Z%s",name+3); if (tinynv_get_kernel(h->mod,alt,&k)==TINYNV_OK) renamed=1; else k=NULL; }
      else k=NULL;
      if (!k){ // the platform seam: compare demangled text with 64-bit spellings collapsed, then look up nvcc's exact name
        double tc0=prof?tinycudart_now_ns():0;
        char* c=canon(name);
        if (c){ for (int i=0;i<h->nnames;i++) if (h->canon[i] && !strcmp(h->canon[i],c)){ if (tinynv_get_kernel(h->mod,h->names[i],&k)==TINYNV_OK) renamed=2; else k=NULL; break; } free(c); }
        if (prof) g_prof_regfunc_canon_ns += tinycudart_now_ns() - tc0;
      }
    }
  }
  if (h){ h->kernels++; if (k){ h->resolved++; h->renamed+=(renamed==1); h->matched+=(renamed==2); } }
  g_kernels_total++; if (k){ g_resolved_total++; g_renamed_total+=(renamed==1); g_matched_total+=(renamed==2); }
  if (!k && !quiet()) fprintf(stderr,"[tinycudart] kernel '%s' not in its module (fails only if launched)\n",name);
  finsert(hostFun,k,strdup(name));
  if (prof) g_prof_regfunc_ns += tinycudart_now_ns() - t0;
}
typedef struct { const void* hostVar; tinynv_module_t mod; const char* devName; size_t size; } var_t;
static var_t* g_vars; static size_t g_nvars, g_vcap;
void __cudaRegisterVar(void**h,char*hv,char*dv,const char*n,int ext,size_t s,int c,int g){
  (void)dv;(void)ext;(void)c;(void)g;
  fatbin_handle_t* fh=(fatbin_handle_t*)h;
  if (!fh || !fh->mod || !hv || !n) return;
  if (g_nvars==g_vcap){ size_t ncap=g_vcap?g_vcap*2:256; var_t* nv=realloc(g_vars,ncap*sizeof(var_t)); if(!nv) return; g_vars=nv; g_vcap=ncap; }
  // The device name as nvcc spelled it. A variable in an anonymous namespace is the case that needs this: clang registers
  // _ZN12_GLOBAL__N_1...E while nvcc's cubin holds _ZN<k>_INTERNAL_<hash>_..._GLOBAL__N_...E, the same split canon()
  // bridges for kernels (QEngine's per-unit watchdog variable, qe_wd_dev). Exact names are taken as they are.
  if (fh->nobj == 0 && !fh->objs) { int k = tinynv_module_globals(fh->mod, &fh->objs); fh->nobj = k > 0 ? k : -1;
    if (k > 0) { fh->objcanon = calloc((size_t)k, sizeof(char*)); for (int i = 0; fh->objcanon && i < k; i++) fh->objcanon[i] = canon(fh->objs[i]); } }
  const char* dev = n;
  int exact = 0;
  for (int i = 0; i < fh->nobj; i++) if (!strcmp(fh->objs[i], n)) { exact = 1; break; }
  if (!exact && fh->objcanon) { char* cn = canon(n); if (cn) { for (int i = 0; i < fh->nobj; i++) if (fh->objcanon[i] && !strcmp(fh->objcanon[i], cn)) { dev = fh->objs[i]; break; } free(cn); } }
  g_vars[g_nvars].hostVar=hv; g_vars[g_nvars].mod=fh->mod; g_vars[g_nvars].devName=strdup(dev); g_vars[g_nvars].size=s; g_nvars++;
}
int tinycudart_lookup_var(const void* hostVar, tinynv_module_t* mod_out, const char** name_out, size_t* size_out){
  for (size_t i=0;i<g_nvars;i++){
    if (g_vars[i].hostVar==hostVar){ if(mod_out)*mod_out=g_vars[i].mod; if(name_out)*name_out=g_vars[i].devName; if(size_out)*size_out=g_vars[i].size; return 0; }
  }
  return -1;
}

cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t sh, cudaStream_t stream){
  ensure_init();
  if (!g_dev) return g_lasterr=cudaErrorNoDevice;
  g_grid=grid; g_block=block; g_shmem=sh; g_stream=((uintptr_t)stream>2)?(tinynv_stream_t)stream:g_default_stream; /* NULL, cudaStreamLegacy (1), cudaStreamPerThread (2) -> default */ g_params_len=0;
  memset(g_params,0,sizeof(g_params)); return cudaSuccess;
}
cudaError_t cudaSetupArgument(const void* arg, size_t size, size_t offset){
  if (offset+size<=sizeof(g_params)){ memcpy(g_params+offset,arg,size); if (offset+size>g_params_len) g_params_len=offset+size; }
  return cudaSuccess;
}
cudaError_t cudaLaunch(const void* func){
  if (!g_stream) return g_lasterr=cudaErrorNoDevice;
  func_t* f=flookup(func); tinynv_kernel_t k=f?f->k:NULL;
  if (!k){ const char* nm=f?f->name:"(never registered)";
    fprintf(stderr,"[tinycudart] cudaLaunch: kernel '%s' (%p) was registered but not found in its module\n",nm,func); return g_lasterr=cudaErrorUnknown; }
  if (tinycudart_trace()) fprintf(stderr,"[trace] launch %s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu params=%zu\n", f->name, g_grid.x,g_grid.y,g_grid.z, g_block.x,g_block.y,g_block.z, g_shmem, g_params_len);
  { extern void tinycudart_check_launch_ptrs(const char *, const unsigned char *, size_t); tinycudart_check_launch_ptrs(f->name, g_params, g_params_len); }
  { extern int tinycudart_capturing_nv(tinynv_stream_t); extern cudaError_t tinycudart_capture_launch(tinynv_kernel_t, const char*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, const void*, size_t);
    if (tinycudart_capturing_nv(g_stream)) return g_lasterr=tinycudart_capture_launch(k, f->name, g_grid.x,g_grid.y,g_grid.z, g_block.x,g_block.y,g_block.z, (unsigned)g_shmem, g_params, g_params_len);
    extern void tinycudart_capture_offstream(const char *, tinynv_stream_t); tinycudart_capture_offstream("a classic-ABI launch on another stream", g_stream); }
  tinycudart_count_launch(f->name);
  double t0=stats_on()?tinycudart_now_ns():0;
  tinynv_status_t s=tinynv_launch(g_stream,k, g_grid.x,g_grid.y,g_grid.z, g_block.x,g_block.y,g_block.z,
                                  (unsigned)g_shmem, g_params, g_params_len);
  if (stats_on()) tinycudart_time_launch(f->name, tinycudart_now_ns()-t0);
  if (s!=TINYNV_OK){ char what[1200]; snprintf(what,sizeof what,"cudaLaunch(%s grid=%u,%u,%u block=%u,%u,%u smem=%zu params=%zu)",f->name,g_grid.x,g_grid.y,g_grid.z,g_block.x,g_block.y,g_block.z,g_shmem,g_params_len); drv(what,s); }
  return g_lasterr = (s==TINYNV_OK? cudaSuccess : cudaErrorUnknown);
}

// --- which addresses are this process's video memory, and which are its own host memory ---
// cudaMalloc's ranges, so a copy and cudaPointerGetAttributes can tell a device address from a host one. Without it every
// pointer outside the pinned pool was called "device", a pageable host buffer included: a host-to-device copy aimed at one
// handed the copy engine a host address as a GPU address, and gsp-rm reported an mmu fault (PolyStrata on Intel macOS).
#include <mach/mach.h>
#include <mach/mach_vm.h>
// Each range carries the ordinal of the card it is on. Two cards' sessions have address spaces of their own, so the
// same address can be a buffer on each: where it matters (a free, which card a pointer is on) the current card's
// range wins, and otherwise the only card that has one.
typedef struct { uint64_t va, size; int dev; } devrange_t;
static devrange_t *g_devr; static size_t g_ndevr, g_devr_cap;
static pthread_mutex_t g_devr_lock = PTHREAD_MUTEX_INITIALIZER;
int tinycudart_host_mapped(const void *p);
static void devrange_add(uint64_t va, uint64_t size) {
  // the window reservation keeps host memory off the card's addresses; one that is host memory too means it did not
  // (a mapping made before the driver loaded): copies and pointer checks there can pick the wrong side
  if (tinycudart_host_mapped((const void *)(uintptr_t)va)) {
    static int told;
    if (told++ < 8)
      fprintf(stderr, "[tinycudart] WARNING: device range %#llx+%#llx is also host memory in this process: a copy or "
                      "pointer check there can take one for the other\n", (unsigned long long)va, (unsigned long long)size);
  }
  pthread_mutex_lock(&g_devr_lock);
  if (g_ndevr == g_devr_cap) {
    size_t c = g_devr_cap ? g_devr_cap * 2 : 256;
    devrange_t *n = realloc(g_devr, c * sizeof(*n));
    if (!n) { pthread_mutex_unlock(&g_devr_lock); return; }
    g_devr = n; g_devr_cap = c;
  }
  g_devr[g_ndevr++] = (devrange_t){va, size, tinycudart_current_device()};
  pthread_mutex_unlock(&g_devr_lock);
}
static void devrange_del_on(uint64_t va, int dev) {
  pthread_mutex_lock(&g_devr_lock);
  for (size_t i = 0; i < g_ndevr; i++) if (g_devr[i].va == va && g_devr[i].dev == dev) { g_devr[i] = g_devr[--g_ndevr]; break; }
  pthread_mutex_unlock(&g_devr_lock);
}
static void devrange_del(uint64_t va) { devrange_del_on(va, tinycudart_current_device()); }
// The card a device address is on: the current card if it has a range holding p, else the first card that does; -1
// for an address no cudaMalloc (or mapped host block) of this process covers.
int tinycudart_device_of(const void *p) {
  uint64_t v = (uint64_t)(uintptr_t)p;
  int me = tinycudart_current_device(), found = -1;
  pthread_mutex_lock(&g_devr_lock);
  for (size_t i = 0; i < g_ndevr; i++)
    if (v >= g_devr[i].va && v < g_devr[i].va + g_devr[i].size) { if (g_devr[i].dev == me) { found = me; break; } if (found < 0) found = g_devr[i].dev; }
  pthread_mutex_unlock(&g_devr_lock);
  return found;
}
// A context by ordinal, for the sibling files (a copy or a free on the card that owns the memory).
tinynv_device_t tinycudart_device_on(int ord) { ctx_t *c = ensure_ctx(ord); return c->dev; }
tinynv_stream_t tinycudart_default_stream_on(int ord) { ctx_t *c = ensure_ctx(ord); return c->stream; }
int tinycudart_device_owns(const void *p) {
  uint64_t v = (uint64_t)(uintptr_t)p;
  pthread_mutex_lock(&g_devr_lock);
  int owns = 0;
  for (size_t i = 0; i < g_ndevr && !owns; i++) owns = v >= g_devr[i].va && v < g_devr[i].va + g_devr[i].size;
  pthread_mutex_unlock(&g_devr_lock);
  return owns;
}
// How many bytes from p to the end of the cudaMalloc range holding it (0: no range holds p).
size_t tinycudart_device_room(const void *p) {
  uint64_t v = (uint64_t)(uintptr_t)p;
  size_t room = 0;
  pthread_mutex_lock(&g_devr_lock);
  for (size_t i = 0; i < g_ndevr; i++)
    if (v >= g_devr[i].va && v < g_devr[i].va + g_devr[i].size) { room = (size_t)(g_devr[i].va + g_devr[i].size - v); break; }
  pthread_mutex_unlock(&g_devr_lock);
  return room;
}
// A live mapping in this process's own address space: host memory, whatever allocated it (malloc, mmap, a file).
// A mapping without access is not: the card's address window is reserved that way (tinynv_reserve_gpu_window), and
// counting it would call every device address in it host memory.
int tinycudart_host_mapped(const void *p) {
  mach_vm_address_t a = (mach_vm_address_t)(uintptr_t)p;
  mach_vm_size_t sz = 0;
  vm_region_basic_info_data_64_t info;
  mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t obj = MACH_PORT_NULL;
  kern_return_t kr = mach_vm_region(mach_task_self(), &a, &sz, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj);
  if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
  return kr == KERN_SUCCESS && a <= (mach_vm_address_t)(uintptr_t)p && info.protection != VM_PROT_NONE;
}
cudaError_t cudaMalloc(void** p, size_t sz){ { extern void tinycudart_capture_note(const char*); tinycudart_capture_note("cudaMalloc"); } ensure_init(); if (!g_dev) { *p=NULL; return g_lasterr=cudaErrorNoDevice; } tinynv_devptr_t d=0; tinynv_status_t s=tinynv_malloc(g_dev,sz,&d); *p=(void*)d;
  if (s==TINYNV_OK && d) devrange_add((uint64_t)d, sz ? sz : 1);
  if (tinycudart_trace()) fprintf(stderr,"[trace] malloc %zu -> %#llx\n", sz, (unsigned long long)d);
  return g_lasterr=drv("cudaMalloc",s); }
cudaError_t cudaFree(void* p){ { extern void tinycudart_capture_note(const char*); tinycudart_capture_note("cudaFree"); } if (tinycudart_trace()) fprintf(stderr,"[trace] free %#llx\n",(unsigned long long)(tinynv_devptr_t)p);
  ensure_init();
  if (!g_dev) return g_lasterr=cudaErrorNoDevice;
  if (!p) return g_lasterr=cudaSuccess;
  // On the card that owns it, which need not be the current one (a free after switching away from its card)
  int owner = tinycudart_device_of(p);
  if (owner < 0) owner = tinycudart_current_device();
  ctx_t *oc = ensure_ctx(owner);
  if (!oc->dev) return g_lasterr=cudaErrorNoDevice;
  tinynv_status_t fs=tinynv_free(oc->dev,(tinynv_devptr_t)p);
  if (fs==TINYNV_OK) devrange_del_on((uint64_t)(uintptr_t)p, owner);
  return g_lasterr=(fs==TINYNV_OK?cudaSuccess:cudaErrorUnknown); }
cudaError_t cudaMemcpy(void* dst,const void* src,size_t n,int kind){ { extern void tinycudart_capture_note(const char*); tinycudart_capture_note("cudaMemcpy (synchronous)"); } tinycudart_count_sync();
  if (tinycudart_trace()) fprintf(stderr,"[trace] memcpy kind=%d %zu bytes (sync)\n", kind, n);
  tinycudart_count_copy(kind, n);
  if (kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToHost || kind==cudaMemcpyDeviceToDevice) {
    ensure_init();
    if (!g_dev) return g_lasterr=cudaErrorNoDevice;
  }
  tinynv_status_t s=TINYNV_ERR_INVALID;
  if (kind==cudaMemcpyHostToDevice) s=tinynv_memcpy_htod(g_default_stream,(tinynv_devptr_t)dst,src,n);
  else if (kind==cudaMemcpyDeviceToHost) s=tinynv_memcpy_dtoh(g_default_stream,dst,(tinynv_devptr_t)src,n);
  else if (kind==cudaMemcpyDeviceToDevice) s=tinynv_memcpy_dtod(g_default_stream,(tinynv_devptr_t)dst,(tinynv_devptr_t)src,n);
  else { memcpy(dst,src,n); s=TINYNV_OK; }
  if (s==TINYNV_OK && g_default_stream && kind!=cudaMemcpyHostToHost) tinynv_stream_sync(g_default_stream);
  return g_lasterr=(s==TINYNV_OK?cudaSuccess:cudaErrorUnknown);
}
cudaError_t cudaDeviceSynchronize(void){ ensure_init(); if (!g_dev) return g_lasterr=cudaErrorNoDevice; { extern void tinycudart_capture_note(const char*); tinycudart_capture_note("cudaDeviceSynchronize"); } tinycudart_count_sync(); return g_lasterr=(tinynv_stream_sync(g_default_stream)==TINYNV_OK?cudaSuccess:cudaErrorUnknown); }
cudaError_t cudaGetLastError(void){ cudaError_t e=g_lasterr; g_lasterr=cudaSuccess; return e; }
const char* cudaGetErrorString(cudaError_t e){
  switch(e){ case cudaSuccess: return "no error"; case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorNoDevice: return "no CUDA device available"; case cudaErrorInvalidDevice: return "invalid CUDA ordinal"; case cudaErrorNotSupported: return "operation not supported";
    case cudaErrorInvalidDeviceFunction: return "invalid device function (kernel not registered or not found in its module)"; default: return "tinycudart error"; }
}
cudaError_t cudaSetDevice(int d){
  pthread_once(&g_catalog_once, discover_cards);
  int count = g_managed ? g_card_count : 1;
  if (d < 0 || d >= count || d >= TINYNV_MAX_DEVICES) return g_lasterr = cudaErrorInvalidDevice;
  t_ordinal = d;
  // Before any card is attached the choice is also the process default, which threads that never choose follow.
  pthread_mutex_lock(&g_device_lock);
  if (!atomic_load(&g_any_init)) atomic_store(&g_ordinal, d);
  pthread_mutex_unlock(&g_device_lock);
  return cudaSuccess;
}

int tinycudart_current_device(void) {
  int o = t_ordinal;
  return o >= 0 ? o : atomic_load_explicit(&g_ordinal, memory_order_relaxed);
}

cudaError_t cudaGetDevice(int *d){
  if (!d) return cudaErrorInvalidValue;
  *d = tinycudart_current_device();
  return cudaSuccess;
}

static int device_count(void) {
  pthread_once(&g_catalog_once, discover_cards);
  if (g_managed) return g_card_count;
  return ensure_ctx(0)->nodev ? 0 : 1;   // no manifest: the one card the environment names (or the null device)
}

tinynv_status_t tinycudart_query_device(int ordinal, tinynv_device_props_t *p, size_t *free_mem) {
  int count = device_count();
  if (ordinal < 0 || ordinal >= count) return TINYNV_ERR_NODEV;
  if (g_managed) {
    *p = g_cards[ordinal].props;
    if (free_mem) {
      // Live, not the figure discovery read once: a caller sizing a cache after its own allocations (cudaMemGetInfo)
      // planned against the whole card and failed its next cudaMalloc by exactly what it had already taken.
      tinynv_device_props_t live;
      size_t now = 0;
      if (tinynv_probe_socket(g_cards[ordinal].socket, &live, &now) == TINYNV_OK) {
        if (now > p->total_mem) now = p->total_mem;
        g_cards[ordinal].free_mem = now;
      }
      *free_mem = g_cards[ordinal].free_mem;
    }
    return TINYNV_OK;
  }
  tinynv_status_t rc = tinynv_device_props(g_dev, p);
  if (rc == TINYNV_OK && free_mem) *free_mem = p->total_mem;
  return rc;
}

cudaError_t cudaGetDeviceCount(int *n){
  if (!n) return cudaErrorInvalidValue;
  *n = device_count();
  if (!g_managed && *n) {
    tinynv_device_props_t p;
    double tp0=init_prof_on()?tinycudart_now_ns():0;
    if (tinynv_device_props(g_dev, &p) != TINYNV_OK) {
      static int told;
      if (!told++) fprintf(stderr, "[tinycudart] no usable CUDA device: %s\n", tinynv_last_error());
      *n = 0;
    }
    if (tp0) g_prof_props_ns += tinycudart_now_ns() - tp0;
  }
  static int summarized; // registration runs before main; this is the first runtime call ggml makes afterwards
  if (!summarized++) {
    TINYNV_INFO("[tinycudart] %d modules loaded, %d kernels registered, %d resolved (%d exact, %d by internal-linkage rename, %d by demangled match), %d absent from their module\n",
            g_modules, g_kernels_total, g_resolved_total, g_resolved_total-g_renamed_total-g_matched_total, g_renamed_total, g_matched_total, g_kernels_total-g_resolved_total);
    if (init_prof_on()) {
      double tot_ms = g_prof_t0 ? (tinycudart_now_ns() - g_prof_t0) / 1e6 : 0.0;
      fprintf(stderr, "[tinycudart] init profile: total_to_device_count=%.1f ms (ensure_init=%.1f, extract=%.1f, modload=%.1f, knames=%.1f, canon_fat=%.1f, regfunc=%.1f [canon_fallback=%.1f], device_props/boot=%.1f)\n",
              tot_ms, g_prof_ensure_ns/1e6, g_prof_extract_ns/1e6, g_prof_modload_ns/1e6, g_prof_knames_ns/1e6,
              g_prof_canon_fat_ns/1e6, g_prof_regfunc_ns/1e6, g_prof_regfunc_canon_ns/1e6, g_prof_props_ns/1e6);
    }
  }
  return cudaSuccess;
}

// --- pinned host memory: served from the pool (hostpool.c) so driver mappings stay bounded; see hostpool.c for why ---
// cudaHostAllocMapped (or TINYCUDART_HOST_MAP_ALL=1 for every pinned allocation) comes from memory the card addresses:
// the firmware server's DMA pages, shared with this process and mapped into the card's address space. The GPU address
// differs from the host one (no unified addressing of host memory here, as under Windows WDDM), so callers must ask
// cudaHostGetDevicePointer, and cudaDevAttrCanUseHostPointerForRegisteredMem answers 0 to say so.
static int host_map_all(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("TINYCUDART_HOST_MAP_ALL"); v = e && *e == '1'; }
  return v;
}
static int host_register_on(void) {   // TINYCUDART_HOST_REGISTER=0: cudaHostRegister refuses as it used to
  static int v = -1;
  if (v < 0) { const char *e = getenv("TINYCUDART_HOST_REGISTER"); v = !(e && *e == '0'); }
  return v;
}
void tinycudart_devrange_add(uint64_t va, uint64_t size) { devrange_add(va, size); }
void tinycudart_devrange_del(uint64_t va) { devrange_del(va); }
void tinycudart_devrange_add_on(uint64_t va, uint64_t size, int dev) {
  pthread_mutex_lock(&g_devr_lock);
  if (g_ndevr == g_devr_cap) {
    size_t c = g_devr_cap ? g_devr_cap * 2 : 256;
    devrange_t *n = realloc(g_devr, c * sizeof(*n));
    if (!n) { pthread_mutex_unlock(&g_devr_lock); return; }
    g_devr = n; g_devr_cap = c;
  }
  g_devr[g_ndevr++] = (devrange_t){va, size, dev};
  pthread_mutex_unlock(&g_devr_lock);
}
void tinycudart_devrange_del_on(uint64_t va, int dev) { devrange_del_on(va, dev); }
static cudaError_t host_alloc_kind(void **p, size_t n, int mapped) {
  ensure_init(); if(!g_dev) return g_lasterr=cudaErrorNoDevice; if(!p) return g_lasterr=cudaErrorInvalidValue;
  int rc = mapped ? tinycudart_host_alloc_mapped(n,p) : tinycudart_host_alloc(n,p);
  if (tinycudart_trace()) fprintf(stderr,"[trace] host alloc %zu%s -> %p\n", n, mapped ? " mapped" : "", *p);
  return g_lasterr=(rc==0?cudaSuccess:cudaErrorMemoryAllocation);   // ggml falls back to a CPU buffer on failure
}
cudaError_t cudaMallocHost(void** p, size_t n){ return host_alloc_kind(p, n, host_map_all()); }
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned flags){ return host_alloc_kind(p, n, (flags & cudaHostAllocMapped) || host_map_all()); }
cudaError_t cudaFreeHost(void* p){ ensure_init(); return g_lasterr=(tinycudart_host_free(p)==0?cudaSuccess:cudaErrorInvalidValue); }

// cudaHostRegister: the range's pages are replaced in place by pages the card can address. The card cannot be given
// this process's own pages (the kext pins memory for the firmware server's task, not ours), so the bytes are copied into
// a block of mapped memory and that block is mapped over the caller's range (mach_vm_remap, shared): the caller's pointer
// keeps working, its reads and writes land in the pages the card sees. Whole 4 KB pages: a range that does not start or
// end on one takes its neighbours' bytes along, which is harmless while nothing else registers them (an overlapping
// registration is refused, as CUDA refuses one). cudaHostUnregister puts ordinary private pages back, with the contents.
// dev[c] / handle[c]: the block's GPU address on card c and what frees that mapping; `home` is the card it was
// allocated on, and another card maps it the first time a pointer into it is asked for there.
typedef struct { unsigned char *base; size_t len; const void *user; size_t n; uint64_t dev[TINYNV_MAX_DEVICES];
                 void *handle[TINYNV_MAX_DEVICES]; void *alias; int mapped; unsigned mask; int home; } hostreg_t;
static hostreg_t *g_reg; static size_t g_nreg, g_reg_cap;
static pthread_mutex_t g_reg_lock = PTHREAD_MUTEX_INITIALIZER;
static int range_readable(mach_vm_address_t a, mach_vm_address_t end) {
  while (a < end) {
    mach_vm_address_t r = a; mach_vm_size_t sz = 0;
    vm_region_basic_info_data_64_t info; mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64; mach_port_t obj = MACH_PORT_NULL;
    kern_return_t kr = mach_vm_region(mach_task_self(), &r, &sz, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj);
    if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
    if (kr != KERN_SUCCESS || r > a || !(info.protection & VM_PROT_READ)) return 0;
    a = r + sz;
  }
  return 1;
}
// (caller holds g_reg_lock) the registration mapped into card `ord` too, if it is not yet
static int hostreg_map_on(hostreg_t *r, int ord) {
  if (r->mask & (1u << ord)) return 0;
  ctx_t *oc = ensure_ctx(ord), *hc = ensure_ctx(r->home);
  tinynv_devptr_t dev = 0; void *handle = NULL;
  if (!oc->dev || !hc->dev || tinynv_host_map_on(hc->dev, r->handle[r->home], oc->dev, &dev, &handle) != TINYNV_OK) {
    static int told;
    if (told++ < 4) fprintf(stderr, "[tinycudart] registered host memory of CUDA%d (%zu MB) could not be mapped into CUDA%d as well: %s\n",
                            r->home, r->len >> 20, ord, tinynv_last_error());
    return -1;
  }
  r->dev[ord] = (uint64_t)dev; r->handle[ord] = handle; r->mask |= 1u << ord;
  tinycudart_devrange_add_on((uint64_t)dev, r->len, ord);
  return 0;
}
int tinycudart_hostreg_devptr(const void *p, uint64_t *dev) {
  const unsigned char *c = p;
  const int ord = tinycudart_current_device();
  int rc = -1;
  pthread_mutex_lock(&g_reg_lock);
  for (size_t i = 0; i < g_nreg; i++)
    if (g_reg[i].mapped && c >= g_reg[i].base && c < g_reg[i].base + g_reg[i].len) {
      if (hostreg_map_on(&g_reg[i], ord) == 0) { *dev = g_reg[i].dev[ord] + (uint64_t)(c - g_reg[i].base); rc = 0; }
      break;
    }
  pthread_mutex_unlock(&g_reg_lock);
  return rc;
}
int tinycudart_host_devptr(const void *p, uint64_t *dev) {   // either kind of mapped host memory
  return tinycudart_hostpool_devptr(p, dev) == 0 || tinycudart_hostreg_devptr(p, dev) == 0 ? 0 : -1;
}
// Without cudaHostRegisterMapped (and without TINYCUDART_HOST_MAP_ALL=1) a registration only promises faster copies, and
// copies here are staged whatever the memory: it is recorded and succeeds without pinning anything. That keeps a large
// copy-only pool (QEngine's prefix archive, many GB) from taking the firmware server's per-job pinned-memory quota.
cudaError_t cudaHostRegister(void* p, size_t n, unsigned flags){
  const int want_map = (flags & cudaHostRegisterMapped) || host_map_all();
  ensure_init(); if(!g_dev) return g_lasterr=cudaErrorNoDevice;
  if (!host_register_on()) return g_lasterr=cudaErrorNotSupported;   // ggml falls back to unpinned
  if (!p || !n) return g_lasterr=cudaErrorInvalidValue;
  const uintptr_t pg = 4096, b = (uintptr_t)p & ~(pg - 1), e = ((uintptr_t)p + n + pg - 1) & ~(pg - 1);
  unsigned char *base = (unsigned char *)b; const size_t len = e - b;
  pthread_mutex_lock(&g_reg_lock);
  for (size_t i = 0; i < g_nreg; i++)
    if (base < g_reg[i].base + g_reg[i].len && g_reg[i].base < base + len) { pthread_mutex_unlock(&g_reg_lock); return g_lasterr=cudaErrorHostMemoryAlreadyRegistered; }
  if (!range_readable(b, e)) { pthread_mutex_unlock(&g_reg_lock); return g_lasterr=cudaErrorInvalidValue; }
  if (g_nreg == g_reg_cap) {
    size_t c = g_reg_cap ? g_reg_cap * 2 : 64;
    hostreg_t *nr = realloc(g_reg, c * sizeof(*nr));
    if (!nr) { pthread_mutex_unlock(&g_reg_lock); return g_lasterr=cudaErrorMemoryAllocation; }
    g_reg = nr; g_reg_cap = c;
  }
  if (!want_map) {
    g_reg[g_nreg++] = (hostreg_t){.base = base, .len = len, .user = p, .n = n};
    pthread_mutex_unlock(&g_reg_lock);
    if (tinycudart_trace()) fprintf(stderr,"[trace] host register %p+%zu (copies only, not mapped)\n", p, n);
    return g_lasterr=cudaSuccess;
  }
  void *h = NULL, *handle = NULL; tinynv_devptr_t dev = 0;
  if (tinynv_host_alloc_mapped(g_dev, len, tinycudart_mapped_uncached(), &h, &dev, &handle) != TINYNV_OK) {
    pthread_mutex_unlock(&g_reg_lock);
    fprintf(stderr, "[tinycudart] cudaHostRegister of %.2f GB: the driver has no mapped memory for it (%s)\n", len / 1e9, tinynv_last_error());
    return g_lasterr=cudaErrorMemoryAllocation;
  }
  memcpy(h, base, len);
  mach_vm_address_t tgt = (mach_vm_address_t)b; vm_prot_t cprot = 0, max = 0;
  kern_return_t kr = mach_vm_remap(mach_task_self(), &tgt, len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
                                   (mach_vm_address_t)(uintptr_t)h, FALSE, &cprot, &max, VM_INHERIT_SHARE);
  if (kr != KERN_SUCCESS || tgt != (mach_vm_address_t)b) {
    pthread_mutex_unlock(&g_reg_lock);
    fprintf(stderr, "[tinycudart] cudaHostRegister: remapping %zu bytes at %p failed (kr=%d)\n", len, (void *)base, kr);
    tinynv_host_free_mapped(g_dev, handle);
    return g_lasterr=cudaErrorInvalidValue;
  }
  { const int home = tinycudart_current_device();
    hostreg_t r = {.base = base, .len = len, .user = p, .n = n, .alias = h, .mapped = 1, .mask = 1u << home, .home = home};
    r.dev[home] = (uint64_t)dev; r.handle[home] = handle;
    g_reg[g_nreg++] = r; }
  pthread_mutex_unlock(&g_reg_lock);
  devrange_add((uint64_t)dev, len);
  if (tinycudart_trace()) fprintf(stderr,"[trace] host register %p+%zu -> dev %#llx\n", p, n, (unsigned long long)dev);
  return g_lasterr=cudaSuccess;
}
cudaError_t cudaHostUnregister(void* p){
  ensure_init(); if(!g_dev) return g_lasterr=cudaErrorNoDevice;
  if (!host_register_on()) return g_lasterr=cudaSuccess;
  pthread_mutex_lock(&g_reg_lock);
  size_t i = 0;
  while (i < g_nreg && g_reg[i].user != p) i++;
  if (i == g_nreg) { pthread_mutex_unlock(&g_reg_lock); return g_lasterr=cudaErrorHostMemoryNotRegistered; }
  hostreg_t r = g_reg[i];
  g_reg[i] = g_reg[--g_nreg];
  pthread_mutex_unlock(&g_reg_lock);
  if (!r.mapped) return g_lasterr=cudaSuccess;   // nothing was pinned
  // the card may still be reading or writing the pages: let it finish before they change under it
  cudaError_t se = cudaDeviceSynchronize();
  // private pages back at the same address, with the contents (still reachable through the alias)
  void *m = mmap(r.base, r.len, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);
  if (m == MAP_FAILED) {
    fprintf(stderr, "[tinycudart] cudaHostUnregister: restoring %zu bytes at %p failed: %s\n", r.len, (void *)r.base, strerror(errno));
    return g_lasterr=cudaErrorUnknown;   // the mapping stays registered-in-fact; nothing is freed under it
  }
  memcpy(r.base, r.alias, r.len);
  // every card's mapping, the home card's last (the others are views of its pages)
  for (int c = 0; c < TINYNV_MAX_DEVICES; c++) {
    if (c == r.home || !(r.mask & (1u << c))) continue;
    devrange_del_on(r.dev[c], c);
    tinynv_host_free_mapped(ensure_ctx(c)->dev, r.handle[c]);
  }
  devrange_del_on(r.dev[r.home], r.home);
  tinynv_host_free_mapped(ensure_ctx(r.home)->dev, r.handle[r.home]);
  return g_lasterr=(se==cudaSuccess?cudaSuccess:se);
}
cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned flags){
  (void)flags; ensure_init();
  if (!d || !h) return g_lasterr=cudaErrorInvalidValue;
  uint64_t dev = 0;
  if (tinycudart_host_devptr(h, &dev) != 0) {
    static int told;
    if (told++ < 4) fprintf(stderr, "[tinycudart] cudaHostGetDevicePointer(%p): not mapped host memory (cudaHostAllocMapped, "
                                    "cudaHostRegister; TINYCUDART_HOST_MAP_ALL=1 maps every pinned allocation)\n", h);
    *d = NULL;
    return g_lasterr=cudaErrorInvalidValue;
  }
  *d = (void *)(uintptr_t)dev;
  return g_lasterr=cudaSuccess;
}
