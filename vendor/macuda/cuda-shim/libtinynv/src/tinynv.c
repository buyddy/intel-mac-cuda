// The driver interface libtinycudart calls (cuda-shim/include/tinynv.h).
//
// Two devices live behind this interface. A real one, opened through a PCI backend, which boots the card on first use and
// runs everything on it; and a null one, host memory and reported launches, which exists so the whole shim above can be
// exercised on any machine with no GPU. The null device names itself in tinynv_device_props and reports compute
// capability 0, and naming a device that cannot be opened is an error rather than a quiet fall back to it - a shim that
// thinks it has a GPU and does not gets right-looking answers out of whatever was in host memory.
//
// Every call here is synchronous on a real device: a batch is submitted and waited on before the call returns. That
// throws away the point of a command queue and it is where this starts, because the first question about a driver that
// has never run a kernel is whether the kernel ran.
#include "tinynv.h"
#include "cubin.h"
#include "exec.h"
#include "qmd.h"
#include "internal.h"
#include "mmu.h"
#include "nv_regs.h"
#include "fw_layout.h"
#include "rm_client.h"
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/time.h>
#include <stdatomic.h>
#include <string.h>

// What a device pointer refers to on a real GPU. A virtual address on its own cannot be freed - the allocation behind it
// has a physical side and a mapping - so the allocations are kept. There are few of them and they are large: ggml asks
// for a handful of pools and suballocates inside them, so a linear scan here is not the cost it looks like.
typedef struct { uint64_t va; tinynv_vmap_t map; } tinynv_alloc_t;

struct tinynv_device {
  tinynv_pci_t pci;
  int has_pci;      // false: the null device, host memory and reported launches
  int announced;

  // the gpu itself, brought up the first time something needs it rather than at init: opening the device should not
  // boot a card, and a shim that only asks what device is present should not pay for one
  int booted;
  // Set when a boot got past the pci open and then failed. `booted` stays set so the card is still put down on the way
  // out, but nothing else may proceed: before this, the second call after a failed init_hw returned 0 and the shim went
  // on to describe (name from the pci id, cc 0) and allocate against a card whose firmware never came up (2026-09-17).
  int boot_failed;
  char boot_error[256];
  // Set only once tinynv_exec_init has returned. put_the_card_down runs from atexit and the signal handler however far
  // the boot got, and a boot that failed in init_hw (gsp never posted INIT_DONE) never initialised the exec - idling a
  // zeroed exec spins forever in flush, which is what forced a physical replug after every failed boot on the 3060.
  int exec_ready;
  // Set once the card has been put down. Nothing may touch it after that, and the calls that would are not errors: a
  // cudart shim unregisters its fat binaries from its own atexit handler, and the order two atexit handlers run in is
  // not something either of them chooses. So freeing after teardown does the host-side half and stops.
  int torn_down;
  // A caller's kernel for serving downloads from the compute engine, and how to size its grid. See
  // tinynv_set_download_kernel.
  tinynv_kernel_t download_kernel;
  unsigned download_block, download_bpt;
  int download_via_compute;
  // A caller's keep-alive kernel, launched after every synchronisation under TINYNV_KEEPALIVE=1 (exec.c owns the knob).
  tinynv_kernel_t keepalive_kernel;
  tinynv_rm_client_t *rm;
  int sensors_off;
  tinynv_gpu_t gpu;
  tinynv_exec_t exec;

  tinynv_alloc_t *allocs;
  int nallocs, cap_allocs;

  // SEVERAL CARDS IN ONE PROCESS (2026-12-07). Each card is a slot of g_devs with its own firmware-server session, its
  // own queues and its own lock: two host threads driving two cards never wait on each other. `index` is the slot,
  // which the runtime keeps equal to the CUDA ordinal. `ready` is set once a boot has finished, so the calls on the hot
  // path can see the card is up without taking the process-wide boot lock.
  int index;
  int opened;
  pthread_mutex_t lock;
  _Atomic int ready;
};

struct tinynv_module {
  tinynv_device_t dev;
  void *image;      // our copy: the caller's fatbin may not outlive the module
  size_t len;
  tinynv_cubin_t cubin;
  // The cubin's code and constants in device memory. One upload for the whole module: the layout is a property of the
  // cubin, not of a kernel, so every kernel in it shares these bytes and differs only in where its own code sits.
  // ONE UPLOAD PER CARD. The module itself (its parsed cubin, its kernels) belongs to no card; each card it is launched
  // on gets its own copy of the image the first time, with its own __device__ data, as CUDA gives every device its own.
  tinynv_exec_module_t loaded[TINYNV_MAX_DEVICES];
  int is_loaded[TINYNV_MAX_DEVICES];
  // THE NULL DEVICE'S "DEVICE MEMORY" FOR THIS MODULE: its laid-out image in host memory, built on the first global
  // lookup. The null device's malloc hands out host memory too, so a global's address here is a host pointer a
  // caller's copies can read and write - consistent with every other pointer the null device gives out.
  uint8_t *host_image;
  size_t host_len;
  // A MODULE WITHOUT KERNELS has no image to place its globals in; each global it is asked for gets a buffer of its own.
  struct { char *name; tinynv_devptr_t va; size_t size; tinynv_device_t dev; } *orphan;
  int norphan;
};

struct tinynv_kernel {
  tinynv_module_t mod;
  const tinynv_kernel_desc_t *desc;
  tinynv_image_t layout;   // where this kernel's code and its constant banks sit inside the module's image
  int has_layout;
};

struct tinynv_stream { tinynv_device_t dev; uint64_t submitted; };
struct tinynv_event { tinynv_device_t dev; uint64_t value; };

static struct tinynv_device g_devs[TINYNV_MAX_DEVICES];
#define g_dev g_devs[0]   // slot 0: the card tinynv_init / tinynv_init_socket open, as before
static int g_inited;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static void announce(tinynv_device_t d) {
  if (d->has_pci || d->announced) return;
  d->announced = 1;
  fprintf(stderr, "tinynv: no gpu opened, running as a null device: memory is host memory and launches are reported, not executed\n");
}

// Bring the GPU up. Every stage the recorded boot covers, in the order it covers them, and then the execution context:
// the semaphore, the command buffers and the staging memory that everything below needs.
//
// Called from whichever entry point first needs the card rather than from init, and it holds the same lock, so two
// threads racing to be first get one boot between them.
// Put the card down when the process ends, however it ends.
//
// This is not tidiness. A process that exits with the GPU still bus mastering leaves it writing into mappings the kernel
// is about to reclaim; macOS latches that on the device as a fault flag that no reset clears, only re-enumerating the
// device does, and that means someone walking over to the box with a cable. It cost a session on 2026-09-14. The shim
// above this line is a library inside somebody else's program - llama.cpp - and cannot be relied on to call a teardown,
// so the teardown registers itself the moment there is a card to put down.
static volatile sig_atomic_t g_broken_sig = 0;

static void put_one_card_down(struct tinynv_device *d) {
  if (!d->booted) return;
  d->booted = 0;
  atomic_store(&d->ready, 0);
  d->torn_down = 1;
#ifdef __linux__
  if (!d->rm && d->gpu.mm.leaked_n)
    fprintf(stderr, "libtinynv: %llu bytes in %llu mappings were leaked rather than reused, because the mmu never "
                    "acknowledged their invalidate. The card was not asked for memory again after that.\n",
            (unsigned long long)d->gpu.mm.leaked_bytes, (unsigned long long)d->gpu.mm.leaked_n);
#endif
  if (d->exec_ready) {
    if (!g_broken_sig) tinynv_exec_idle(&d->exec);
    d->exec.torn_down = 1;
    tinynv_exec_fini(&d->exec);
    d->exec_ready = 0;
  }
  if (d->rm) {
    tinynv_rm_client_close(d->rm, !g_broken_sig);
    d->rm = NULL;
  }
#ifdef __linux__
  else {
    tinynv_gpu_close(&d->gpu);      // unload (Ampere), then the mastering clear, then the frees - see gpu.c
  }
#endif
}

// Every card this process opened, however many.
static void put_the_card_down(void) {
  for (int i = 0; i < TINYNV_MAX_DEVICES; i++) put_one_card_down(&g_devs[i]);
}

// The same teardown, for the ways out that are not an exit.
//
// atexit is not enough, and the gap is not theoretical: ggml's CUDA_CHECK calls ggml_abort, which calls abort(), which
// raises SIGABRT and never runs an atexit handler. So every failed check inside llama.cpp - the ordinary way a bug
// announces itself - left the GPU bus mastering into mappings about to be reclaimed, which macOS latches as a fault
// flag that only re-enumerating the device clears: one person and one cable, per failure. Found by session A the first
// time a real op suite hit a real bug.
//
// This chains rather than replaces. The card is quiesced, the previous handler is put back, and the signal is raised
// again, so llama.cpp still aborts exactly as it would and still writes its core. A library that swallowed an abort to
// tidy up after itself would be worse than one that left the card dirty.
//
// SIGBUS is in the list for a reason that is specific and was demonstrated rather than imagined: llama.cpp maps the
// model file rather than reading it, and on this machine the models sit on an external drive. A drive that disappears
// mid-run does not give the reader an error - reads from a mapping whose file is gone raise SIGBUS - and that signal
// killed the process without ever reaching the handler that puts the card down. So the one event most likely to end a
// run badly was also the one event this handler did not cover, which is the worst possible place for a gap. It came up
// on 2026-09-14 when the drive went away for a minute with the card attached and idle - deliberately, as it happens,
// which is the point rather than a mitigation: a drive somebody can unplug is a drive that can go away during a run.
static struct sigaction g_prev[5];
static const int g_caught[5] = {SIGABRT, SIGSEGV, SIGBUS, SIGINT, SIGTERM};

// Every host address this driver has written to, most recent first, and what wrote it.
//
// There is exactly one way tensor bytes can reach a caller's memory from here: the memcpy at the end of a download.
// Session A's crash is tensor floats sitting inside another library's hash table, and I have spent three rounds
// reasoning about how they got there and been wrong each time. So instead of another hypothesis, the crash is made to
// say it: if the faulting address falls inside one of these spans, this driver wrote it and the argument is over. If it
// falls inside none of them, this driver did not, and that is worth just as much.
//
// Deliberately not a debug build or a knob. It costs two stores per download on a path that already idles the engine
// and copies megabytes, and the thing it is for happens once in four runs on a good day.
// EVERY host span, not the last sixteen.
//
// Sixteen was two to four tests' worth, and A's corrupted address - the bucket array of a static hash table at
// 0x116d07710 - sat 12.9 MB above the nearest of them. That settled that the last sixteen downloads did not write it
// and nothing else, because the array is allocated at the map's first insert and reallocated at each rehash, which is
// early. An absence only means something if the list is complete.
//
// Fixed and large rather than grown, because this is appended to from whatever thread is copying and a realloc racing
// a reader is a second bug to debug inside the first. 64K entries is 1.5 MB and a few thousand is what a full
// op-verify run produces.
#define WROTE_N 65536
static struct { const void *dst; size_t n; const char *what; } g_wrote[WROTE_N];
static _Atomic unsigned g_wrote_at;

// And the buffers this driver writes into for the life of the device, recorded once rather than per write. The
// descriptor shadows are plain malloc and the stage and mirror are host memory the engine also touches, so an address
// landing in one of those is this driver's doing just as much as a download is - and recording them per write would
// put a store on the launch path.
#define REGION_N 8
static struct { const void *base; size_t n; const char *what; } g_regions[REGION_N];
static _Atomic unsigned g_regions_at;

void tinynv_note_host_region(const void *base, size_t n, const char *what) {
  if (!base || !n) return;
  unsigned i = atomic_fetch_add(&g_regions_at, 1);
  if (i < REGION_N) { g_regions[i].base = base; g_regions[i].n = n; g_regions[i].what = what; }
}

void tinynv_note_host_write(const void *dst, size_t n, const char *what) {
  unsigned i = atomic_fetch_add(&g_wrote_at, 1);
  if (i < WROTE_N) { g_wrote[i].dst = dst; g_wrote[i].n = n; g_wrote[i].what = what; }
}

// Not static, and not because anything else calls it: it is only ever reached from a crash on a live card, which makes
// a bug in it cost a whole run to find. test_witness calls it directly and then asks the file the same question A will
// ask - is this address inside any of these - so the instrument is known to work before the crash it is for.
void tinynv_dump_host_writes(int sig) {
  unsigned at = atomic_load(&g_wrote_at), nreg = atomic_load(&g_regions_at);
  if (!at && !nreg) return;
  // To a file, because the whole list is thousands of lines and the useful question - is this one address inside any
  // of them - is asked with grep afterwards rather than read off a terminal during a crash.
  const char *dir = getenv("TMPDIR");
  char path[512];
  snprintf(path, sizeof(path), "%stinynv-writes-%d.txt", dir && *dir ? dir : "/tmp/", (int)getpid());
  FILE *f = fopen(path, "w");
  fprintf(stderr, "tinynv: signal %d. every host span this driver wrote is in %s (%u writes, %u standing regions)\n",
          sig, f ? path : "(could not be written)", at, nreg);
  if (!f) return;
  fprintf(f, "# every host address libtinynv wrote, oldest first. signal %d, pid %d.\n", sig, (int)getpid());
  fprintf(f, "# an address inside one of these was written by this driver. inside none of them, it was not.\n");
  for (unsigned i = 0; i < nreg && i < REGION_N; i++)
    fprintf(f, "region %p %p %zu %s\n", g_regions[i].base,
            (const void *)((const char *)g_regions[i].base + g_regions[i].n), g_regions[i].n, g_regions[i].what);
  if (at > WROTE_N) fprintf(f, "# TRUNCATED: %u writes happened, %u recorded\n", at, WROTE_N);
  for (unsigned i = 0; i < at && i < WROTE_N; i++)
    fprintf(f, "write %p %p %zu %s\n", g_wrote[i].dst,
            (const void *)((const char *)g_wrote[i].dst + g_wrote[i].n), g_wrote[i].n, g_wrote[i].what);
  fclose(f);
}

static void quiesce_and_continue(int sig) {
  // Clear bus mastering BEFORE the teardown when the teardown cannot be trusted to reach it. A card left mastering
  // into memory this process is about to lose is what latches a DART fault, and a latched DART fault costs a physical
  // replug - one person and one cable. It used to be reached only through put_the_card_down, at the END of a teardown
  // that BEGINS by waiting on a ring; on 2026-09-15 a refused boot made that wait fault, the quiesce never ran, the
  // process was SIGKILLed with the card still mastering, and the card came back with a new DART error.
  //
  // BUT NOT UNCONDITIONALLY, and the first version of this fix was wrong in a way worth keeping written down. The
  // timeline semaphore is HOST memory the engine writes across the bus (exec.c:1565, in its own words). Clear bus
  // mastering first on a healthy device and the engine can never report completion, so tinynv_exec_idle waits out its
  // whole 30-second timeout - every Ctrl-C on a working run turned into a half-minute hang. Trading an unkillable
  // spin for a thirty-second one is not a fix.
  //
  // So: quiesce first when the orderly wait either CANNOT work (no exec - a boot that never finished) or cannot be
  // TRUSTED (the process is already broken, which is what SEGV, BUS and ABRT mean). On SIGINT and SIGTERM with a live
  // device, the orderly teardown is still right, and letting submitted work finish is the whole reason it exists.
  int broken = (sig == SIGSEGV || sig == SIGBUS || sig == SIGABRT);
  if (broken) g_broken_sig = 1;
#ifdef __linux__
  for (int i = 0; i < TINYNV_MAX_DEVICES; i++)
    if (g_devs[i].booted && !g_devs[i].rm && (broken || !g_devs[i].exec_ready)) tinynv_dev_quiesce(&g_devs[i].gpu.dev);
#endif
  if (sig == SIGSEGV || sig == SIGBUS || sig == SIGABRT) tinynv_dump_host_writes(sig);
  put_the_card_down();
  // Said HERE, after the teardown returned and before the re-raise, because that ordering is the evidence: a death
  // that prints this line died of the re-raised signal with the handler complete, not of a wedged handler or a
  // default disposition that was never replaced. D's witness condition 3 (2026-09-25) keys on it.
  fprintf(stderr, "libtinynv: signal %d: the card is down; restoring the default disposition and re-raising\n", sig);
  for (size_t i = 0; i < sizeof(g_caught) / sizeof(*g_caught); i++)
    if (g_caught[i] == sig) { sigaction(sig, &g_prev[i], NULL); break; }
  raise(sig);
}

static void catch_the_ways_out(void) {
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = quiesce_and_continue;
  sigemptyset(&sa.sa_mask);
  for (size_t i = 0; i < sizeof(g_caught) / sizeof(*g_caught); i++) sigaction(g_caught[i], &sa, &g_prev[i]);
}

// Once per process, however many cards boot: one atexit handler and one set of signal handlers put all of them down.
static void arm_teardown(void) {
  static int armed;
  if (armed) return;
  armed = 1;
  atexit(put_the_card_down);
  catch_the_ways_out();
}

static double tinynv_wall_ms(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static int device_boot(tinynv_device_t d) {
  if (d->boot_failed) return tinynv_fail("the gpu did not finish booting and this process will not try again: %s", d->boot_error);
  if (d->booted) return 0;
  if (d->torn_down) return tinynv_fail("the gpu has been put down for good; this process cannot use it again");
  if (!d->has_pci) return tinynv_fail("no gpu: this is the null device");

  if (d->rm) {
    const char *prof_e = getenv("TINYCUDART_INIT_PROFILE");
    int prof = prof_e && *prof_e == '1';
    double tb0 = prof ? tinynv_wall_ms() : 0.0;
    d->booted = 1;
    arm_teardown();
#define BOOT_STAGE_RM(call) do { if (call) { d->boot_failed = 1; snprintf(d->boot_error, sizeof d->boot_error, "%s", tinynv_last_error()); \
    fprintf(stderr, "libtinynv: fw-server session stage failed: %s\n", d->boot_error); return tinynv_fail("%s", d->boot_error); } } while (0)
    const char *split_e = getenv("TINYNV_SPLIT_CTXSHARE");
    uint32_t chan_flags = (split_e && *split_e && *split_e != '0') ? FW_RM_CHAN_SPLIT_CTXSHARE : 0u;
    BOOT_STAGE_RM(tinynv_rm_channel_open(d->rm, 0x10000u, chan_flags));
    double tb1 = prof ? tinynv_wall_ms() : 0.0;
    BOOT_STAGE_RM(tinynv_exec_init_rm(d->rm, &d->exec));
    double tb2 = prof ? tinynv_wall_ms() : 0.0;
    if (prof) {
      fprintf(stderr, "[tinynv] rm device_boot profile: channel_open=%.1f ms, exec_init_rm=%.1f ms\n",
              tb1 - tb0, tb2 - tb1);
    }
    d->exec_ready = 1;
#undef BOOT_STAGE_RM
    { const char *e = getenv("TINYNV_DOWNLOAD_VIA_COMPUTE");
      d->download_via_compute = e && *e && *e != '0';
      if (d->download_via_compute)
        TINYNV_INFO("libtinynv: downloads are served by a caller's kernel on the compute engine (was asked for)%s\n",
                d->download_kernel ? "" : " - but NO KERNEL HAS BEEN REGISTERED, so the copy engine still serves them"); }
    { const char *e = getenv("TINYNV_SENSORS");
      if (e && *e == '0') {
        d->sensors_off = 1;
        TINYNV_INFO("libtinynv: sensors are off (was asked for); tinynv-smi will have nothing to read\n");
      } else {
        TINYNV_INFO("libtinynv: sensors are on (tinygpu-fw-server, %s)\n", e ? "was asked for" : "the default");
      } }
    TINYNV_INFO("libtinynv: CUDA%d connected to tinygpu-fw-server (%s, session %u, zero cold-boot)\n",
            d->index, d->rm->info.chip_name, d->rm->info.session_seq);
    atomic_store_explicit(&d->ready, 1, memory_order_release);
    return 0;
  }

#ifdef __linux__
  if (tinynv_gpu_open(&d->gpu, &d->pci)) return -1;
  d->booted = 1; // from here the card is live and must be put down even if a later stage fails
  arm_teardown();
// Said out loud as well as recorded: tinynv_fail STORES its message and returns -1 without printing, so a failure
// inside a boot stage used to leave this function with nothing on the terminal at all - and the first symptom was a
// memcpy to NULL several thousand lines of log later, in a function that was only ever the victim.
#define BOOT_STAGE(call) do { if (call) { d->boot_failed = 1; snprintf(d->boot_error, sizeof d->boot_error, "%s", tinynv_last_error()); \
    fprintf(stderr, "libtinynv: boot stage failed: %s\n", d->boot_error); return tinynv_fail("%s", d->boot_error); } } while (0)
  BOOT_STAGE(tinynv_gpu_boot_firmware(&d->gpu));
  BOOT_STAGE(tinynv_gsp_init_objects(&d->gpu) || tinynv_gsp_init_channel(&d->gpu) || tinynv_gsp_init_gr_context(&d->gpu) ||
             tinynv_gsp_open_client(&d->gpu) || tinynv_gsp_init_queues(&d->gpu));
  // Does the memory manager stop below what the firmware owns? The firmware has placed its write-protected region by
  // now, so the two registers describe the firmware THIS open booted and not a resident one from an earlier run
  // (dev.c resets that on arrival, before anything else). The reservation is arithmetic on the sizes we handed over
  // (fw_layout.h); this is the chip's own word on where they landed, and the open is refused if the two disagree -
  // the alternative is an allocator that hands out the firmware's heap the first time a model fills the card, which
  // fails as a garbled RPC hours later with nothing pointing here. Placed outside the recorded boot on purpose:
  // test_dev drives the gpu and gsp stages directly and ends after the queues, so these two reads never meet the
  // replay, which would count them as divergences. TINYNV_FW_RESERVE_CHECK=0 downgrades a refusal to the line, for a
  // diagnostic session that wants to see the numbers and carry on; nothing above the manager's top is safe that run.
  {
    uint32_t lo = tinynv_rd32(&d->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    uint32_t hi = tinynv_rd32(&d->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    // VAL is bits 31:4 and the alignment is 12; HI names the region's last 4 KB page, so its exclusive limit is one
    // page past it. A hidden region reads zero in both.
    uint64_t wlo = (uint64_t)(lo >> 4) << 12, whi = hi ? (((uint64_t)(hi >> 4) << 12) + 0x1000) : 0;
    char line[256];
    int rc = tinynv_mm_check_fw_carveout(&d->gpu.mm, wlo, whi, line, sizeof line);
    fprintf(stderr, "libtinynv: firmware carveout: held back %llu MB of %llu MB (the sizes handed to the firmware sum "
                    "to %llu MB); %s\n",
            (unsigned long long)(TINYNV_FW_RESERVE_TOP >> 20), (unsigned long long)(d->gpu.dev.vram_size >> 20),
            (unsigned long long)(TINYNV_FW_CARVEOUT_ESTIMATE >> 20), rc ? tinynv_last_error() : line);
    if (rc) {
      const char *e = getenv("TINYNV_FW_RESERVE_CHECK");
      if (!(e && *e == '0')) BOOT_STAGE(1);
      fprintf(stderr, "libtinynv: carrying on anyway (TINYNV_FW_RESERVE_CHECK=0 was asked for): nothing above the "
                      "manager's top is safe to touch this run\n");
    }
  }
  BOOT_STAGE(tinynv_exec_init(&d->gpu, &d->exec));
  d->exec_ready = 1; // from here, and not before, there is a ring for the teardown to idle
#undef BOOT_STAGE

  // Sensors, unless refused. Arming costs one 464-byte host buffer, one object and two controls, all once; after that
  // the firmware refreshes the block on its own timer and reading it is a load. Nothing here touches the submission
  // path, which is why this is on by default where the publishing below is not.
  {
    // On by default since 2026-09-15. It was off for a day because test-backend-ops crashed on two of three runs at
    // 911e68e - the first build where the publish path actually ran - and 450/450 with it off, which read as this
    // feature corrupting ggml's heap. It was not. Session A found the writer: llama.cpp's own CPU backend strides a
    // per-thread rope cache by std::hardware_destructive_interference_size (256 here) from C++ while ggml-cpu.c pads
    // the work buffer by its own CACHE_LINE_SIZE of 64, so the last threads' caches run off the end of the allocation.
    // Every garbage value any of us saw was a unit vector, cos2+sin2 = 1.000 over six samples, and it reproduces with
    // no card and no driver at all. Upstream fixed it in 2f53959, one day after our checkout.
    //
    // What the sensors did was move the heap, which changed whether that stray write landed on something live. That is
    // worth naming rather than filing as exoneration: an innocent change can convert a latent bug into a crash, the
    // correlation is real, and "it correlates with our feature" is not the same claim as "our feature does it". A day
    // of suspicion went to the wrong place because I could not tell those apart from the outside.
    //
    // TINYNV_SENSORS=0 turns it off. It gates the publishing below as well as the arming here - it did not, once, and
    // that bug made a run with sensors "off" look like evidence the publish path was innocent when it was still running.
    { const char *e = getenv("TINYNV_DOWNLOAD_VIA_COMPUTE");
      d->download_via_compute = e && *e && *e != '0';
      // Named at start-up like every other mode, including when it is asked for and no kernel has been lent - which
      // is a run where the knob is on and nothing happens, and would otherwise look exactly like a knob that did not
      // help. That distinction has cost this project three card runs today.
      if (d->download_via_compute)
        TINYNV_INFO("libtinynv: downloads are served by a caller's kernel on the compute engine (was asked for)%s\n",
                d->download_kernel ? "" : " - but NO KERNEL HAS BEEN REGISTERED, so the copy engine still serves them"); }

    const char *e = getenv("TINYNV_SENSORS");
    if (!e || *e != '0') {
      if (tinynv_gsp_sensors_init(&d->gpu, TINYNV_RUSD_POLL_THERMAL | TINYNV_RUSD_POLL_POWER |
                                           TINYNV_RUSD_POLL_CLOCK | TINYNV_RUSD_POLL_PERF, 1000))
        // Not fatal. A card that will not report its temperature is still a card that runs models, and refusing to
        // start over a thermometer would be the wrong trade.
        TINYNV_INFO("libtinynv: sensors are not available on this card (%s); everything else is unaffected\n",
                tinynv_last_error());
      else
        // Naming what decided it, the way every other mode line does. A run started with no environment at all has to
        // be tellable from one whose harness is still exporting things - which is exactly the distinction that made a
        // knob-that-did-not-gate look like evidence about the feature it did not gate.
        TINYNV_INFO("libtinynv: sensors are on (%s); tinynv-smi reads them without touching the card\n",
                e ? "was asked for" : "the default");
    } else {
      TINYNV_INFO("libtinynv: sensors are off (was asked for); tinynv-smi will have nothing to read\n");
    }
  }
  atomic_store_explicit(&d->ready, 1, memory_order_release);
  return 0;
#else
  return tinynv_fail("no tinygpu-fw-server session (in-process boot removed)");
#endif
}

static int booted(tinynv_device_t d) {
  if (atomic_load_explicit(&d->ready, memory_order_acquire)) return 0;   // up, and not put down since
  pthread_mutex_lock(&g_lock);
  int rc = device_boot(d);
  pthread_mutex_unlock(&g_lock);
  return rc;
}

static tinynv_alloc_t *find_alloc(tinynv_device_t d, uint64_t va) {
  for (int i = 0; i < d->nallocs; i++) if (d->allocs[i].va == va) return &d->allocs[i];
  return NULL;
}

tinynv_device_t tinynv_runtime_device(void) { return &g_dev; }

// Every slot's lock is valid from the start (a zeroed pthread mutex is not one on macOS), so a handle to a slot that
// was never opened - the runtime registers modules against slot 0 before choosing a card - is still safe to lock.
__attribute__((constructor)) static void init_slot_locks(void) {
  for (int i = 0; i < TINYNV_MAX_DEVICES; i++) { pthread_mutex_init(&g_devs[i].lock, NULL); g_devs[i].index = i; }
}

// Open one slot: a real device when one can be opened - tinygpu-fw-server over its TNRM socket on macOS
// (TINYNV_FW_SERVER / TINYNV_SOCKET / TINYNV_FW_SOCK), or sysfs on Linux (TINYNV_PCI) - and the null device when none
// is named. Under g_lock. A slot whose open failed stays the null device, as slot 0 always did.
static tinynv_status_t open_slot(struct tinynv_device *d, int index, const char *socket_path) {
  tinynv_reserve_gpu_window();   // (normally done at load: before any device memory exists)
  memset(d, 0, sizeof(*d));
  pthread_mutex_init(&d->lock, NULL);
  d->index = index;
  d->opened = 1;
  const char *sock = socket_path ? socket_path : getenv("TINYNV_SOCKET");
  if (sock && !*sock) sock = NULL;
  const char *fw_sock_env = getenv("TINYNV_FW_SOCK");
  if (fw_sock_env && !*fw_sock_env) fw_sock_env = NULL;
  const char *fw_server = getenv("TINYNV_FW_SERVER");
  const char *fw_mode = getenv("TINYNV_FW_MODE");
#ifdef __linux__
  const char *bdf = getenv("TINYNV_PCI");
  if (bdf && !*bdf) bdf = NULL;
#endif

  int refuse_local = (fw_mode && strcmp(fw_mode, "local") == 0) ||
                     (fw_server && *fw_server && strcmp(fw_server, "0") == 0);
  if (refuse_local
#ifdef __linux__
      && !bdf
#endif
     )
    return tinynv_fail("in-process/broker mode was removed; use tinygpu-fw-server (TINYNV_FW_SERVER=1 / TINYNV_SOCKET)"),
           TINYNV_ERR_NODEV;

  int want_fw_server = (sock != NULL) || (fw_sock_env != NULL) ||
                       (fw_server && *fw_server && strcmp(fw_server, "0") != 0) ||
                       (fw_mode && strcmp(fw_mode, "server") == 0);
  if (want_fw_server) {
    const char *fw_sock = sock ? sock : (fw_sock_env ? fw_sock_env : FW_RM_DEFAULT_SOCK);
    const char *prof_e = getenv("TINYCUDART_INIT_PROFILE");
    double ti0 = (prof_e && *prof_e == '1') ? tinynv_wall_ms() : 0.0;
    if (!tinynv_rm_client_open(fw_sock, &d->rm)) d->has_pci = 1;
    if (ti0 > 0.0) {
      fprintf(stderr, "[tinynv] rm_client_open profile: %.1f ms\n", tinynv_wall_ms() - ti0);
    }
    if (!d->has_pci)
      return tinynv_fail("tinygpu-fw-server unavailable on %s: %s", fw_sock, tinynv_last_error()), TINYNV_ERR_NODEV;
    return TINYNV_OK;
  }

#ifdef __linux__
  if (bdf && !tinynv_pci_open_sysfs(bdf, &d->pci)) d->has_pci = 1;
  if (!d->has_pci && bdf)
    return tinynv_fail("a gpu was named but could not be opened: %s", tinynv_last_error()), TINYNV_ERR_NODEV;
#endif
  return TINYNV_OK;
}

tinynv_status_t tinynv_init(void) { return tinynv_init_socket(NULL); }

tinynv_status_t tinynv_init_socket(const char *socket_path) {
  pthread_mutex_lock(&g_lock);
  if (g_inited) { pthread_mutex_unlock(&g_lock); return TINYNV_OK; }
  tinynv_status_t rc = g_dev.opened ? TINYNV_OK : open_slot(&g_dev, 0, socket_path);
  g_inited = 1;
  pthread_mutex_unlock(&g_lock);
  return rc;
}

tinynv_status_t tinynv_device_open(int ordinal, const char *socket_path, tinynv_device_t *out) {
  if (ordinal < 0 || ordinal >= TINYNV_MAX_DEVICES || !out)
    return tinynv_fail("device_open: slot %d is outside 0..%d", ordinal, TINYNV_MAX_DEVICES - 1), TINYNV_ERR_INVALID;
  struct tinynv_device *d = &g_devs[ordinal];
  pthread_mutex_lock(&g_lock);
  tinynv_status_t rc = TINYNV_OK;
  if (!d->opened) {
    rc = open_slot(d, ordinal, socket_path);
    if (rc != TINYNV_OK) d->opened = 0;   // may be tried again
  }
  if (ordinal == 0) g_inited = 1;
  pthread_mutex_unlock(&g_lock);
  if (rc == TINYNV_OK) *out = d;
  return rc;
}

int tinynv_device_index(tinynv_device_t d) { return d ? d->index : -1; }
tinynv_device_t tinynv_stream_device(tinynv_stream_t s) { return s ? s->dev : NULL; }
tinynv_device_t tinynv_event_device(tinynv_event_t e) { return e ? e->dev : NULL; }

// The slots opened so far, counted up to the highest (at least one: slot 0, real or null).
int tinynv_device_count(void) {
  int n = 1;
  for (int i = 1; i < TINYNV_MAX_DEVICES; i++) if (g_devs[i].opened) n = i + 1;
  return n;
}

tinynv_status_t tinynv_device_get(tinynv_device_t *out, int ordinal) {
  if (ordinal < 0 || ordinal >= TINYNV_MAX_DEVICES) return TINYNV_ERR_NODEV;
  if (ordinal == 0) {
    if (!g_inited && tinynv_init() != TINYNV_OK) return TINYNV_ERR_DRIVER;
  } else if (!g_devs[ordinal].opened) {
    return TINYNV_ERR_NODEV;
  }
  *out = &g_devs[ordinal];
  return TINYNV_OK;
}

static void default_props(tinynv_device_props_t *p) {
  memset(p, 0, sizeof(*p));
  p->warp_size = 32;
  p->max_threads_per_block = 1024;
  p->max_shared_per_block = 48 * 1024;   // what a kernel gets without asking for more, as real cuda reports it
  // The opt-in ceiling, measured on this architecture rather than quoted from a table. A caller deriving its own
  // maximum from this gets the number the driver will actually refuse above, which is the point of reporting it.
  p->max_shared_per_sm = TINYNV_SMEM_MAX_PER_BLOCK;

}

static void rm_props(const tinynv_rm_client_t *rm, tinynv_device_props_t *p) {
  unsigned sm = rm->info.sm_ver, lo = sm & 0xff;
  if (sm == 0xa04) { p->cc_major = 12; p->cc_minor = 0; }
  else { p->cc_major = (int)((sm >> 8) & 0xff); p->cc_minor = (int)(lo > 0xf ? lo >> 4 : lo); }
  snprintf(p->name, sizeof(p->name), "%s (sm_%d%d)", rm->info.chip_name, p->cc_major, p->cc_minor);
  p->total_mem = rm->mem_info.pa_total;
  p->sm_count = (int)(rm->info.die_geom[0] * rm->info.die_geom[1] * rm->info.die_geom[2]);
}

tinynv_status_t tinynv_probe_socket(const char *socket_path, tinynv_device_props_t *p, size_t *free_mem) {
  tinynv_rm_client_t *monitor = NULL;
  if (tinynv_rm_client_open_monitor(socket_path, &monitor)) return TINYNV_ERR_NODEV;
  default_props(p);
  rm_props(monitor, p);
  if (free_mem) *free_mem = monitor->mem_info.pa_free;
  tinynv_rm_client_close(monitor, 1);
  return TINYNV_OK;
}

tinynv_status_t tinynv_device_props(tinynv_device_t d, tinynv_device_props_t *p) {
  if (!d || !p) return TINYNV_ERR_INVALID;
  default_props(p);
  if (!d->has_pci) {
    snprintf(p->name, sizeof(p->name), "tinynv-null (no gpu)");
    return TINYNV_OK;   // cc_major stays 0, which marks a device that cannot run anything
  }
  // Answering this properly means booting, because every number below comes from the card. A caller that only wanted to
  // know what is present pays for a boot it was going to pay for anyway.
  if (booted(d)) return TINYNV_ERR_DRIVER;

  if (d->rm) {
    rm_props(d->rm, p);
    return TINYNV_OK;
  }

#ifdef __linux__
  const tinynv_gsp_t *gsp = &d->gpu.gsp;
  // The same rule the oracle uses, special case and all: 0xa04 is sm_120 and does not follow from its own bits.
  unsigned sm = gsp->sm_version, lo = sm & 0xff;
  if (sm == 0xa04) { p->cc_major = 12; p->cc_minor = 0; }
  else { p->cc_major = (int)((sm >> 8) & 0xff); p->cc_minor = (int)(lo > 0xf ? lo >> 4 : lo); }

  snprintf(p->name, sizeof(p->name), "%s (sm_%d%d)", d->gpu.dev.chip_name, p->cc_major, p->cc_minor);
  // What the manager can actually hand out, not the size of the chip's memory: the firmware's reservation at the top
  // and the boot and page-table regions at the bottom are nobody's to allocate. Reporting the chip's figure (as this
  // did until 2026-09-19) overstated the budget by ~322 MB, which is exactly the kind of number a caller sizing a
  // model's residency plans against. Free space is still reported as this total (cudart_api.c); that is the next lie
  // to remove, and it needs a live-bytes counter this manager does not keep yet.
  p->total_mem = d->gpu.mm.pa.size;
  // The most cores the die could have, not the number this part has enabled: the count of enabled ones is a separate
  // query this driver does not make yet. A caller sizing a grid by it will overshoot, which costs occupancy and not
  // correctness - but it is an upper bound and says so here rather than pretending to be measured.
  p->sm_count = (int)(gsp->max_gpcs * gsp->max_tpc_per_gpc * gsp->max_sm_per_tpc);
  return TINYNV_OK;
#else
  return TINYNV_ERR_DRIVER;
#endif
}

tinynv_status_t tinynv_module_load(tinynv_device_t d, const void *cubin, size_t len, tinynv_module_t *out) {
  if (!cubin || !len) return TINYNV_ERR_INVALID;
  tinynv_module_t m = calloc(1, sizeof(*m));
  m->dev = d;
  m->image = malloc(len);
  memcpy(m->image, cubin, m->len = len);
  if (tinynv_cubin_parse(m->image, m->len, &m->cubin)) {
    free(m->image);
    free(m);
    return TINYNV_ERR_INVALID;
  }
  *out = m;
  return TINYNV_OK;
}

// WHETHER A MODULE'S CODE MAY BE FREED NOW: 0 when nothing can still be executing it - never uploaded, the device torn
// down, or the device DRAINED - and nonzero when the drain FAILED, so a kernel from it may still be queued or running.
// A pointer only so a card-free test can stand in a drain that fails or succeeds (test/test_module_unload.c, tinynvd's
// selftest): the null device never uploads a module, so the real drain is not reachable without a card. Nothing else
// assigns it.
static int module_drained(tinynv_module_t m) {
  for (int i = 0; i < TINYNV_MAX_DEVICES; i++) {
    struct tinynv_device *d = &g_devs[i];
    if (!m->is_loaded[i] || d->torn_down || !d->booted) continue;
    pthread_mutex_lock(&d->lock);
    int rc = tinynv_exec_idle(&d->exec);
    pthread_mutex_unlock(&d->lock);
    if (rc) return rc;
  }
  return 0;
}
int (*tinynv_module_unload_drain)(tinynv_module_t) = module_drained;

// REFUSED, AND KEPT, WHEN THE DEVICE DID NOT DRAIN (G's review, finding 1; A). This used to ignore tinynv_exec_idle's
// result, free the module's code and return OK: an unload racing a hung or slow kernel freed memory the GPU could still
// be executing, and the daemon then dropped every handle under it. Now the module, its code and its kernels stay exactly
// as they were, the refusal says why, and a later unload - once the device has drained - frees it.
tinynv_status_t tinynv_module_unload(tinynv_module_t m) {
  if (!m) return TINYNV_ERR_INVALID;
  if (tinynv_module_unload_drain(m)) {
    char why[256];
    const char *said = tinynv_last_error();
    snprintf(why, sizeof why, "%s", strcmp(said, "no error") ? said : "the drain recorded no reason");
    tinynv_fail("module unload REFUSED: the device did not drain (%s), so a kernel from this module may still be "
                "running; the module, its code and its kernels stay loaded - unload it again once the device is idle", why);
    return TINYNV_ERR_DRIVER;
  }
  for (int i = 0; i < TINYNV_MAX_DEVICES; i++) {
    struct tinynv_device *d = &g_devs[i];
    if (!m->is_loaded[i] || d->torn_down) continue;
    if (d->rm) tinynv_exec_unload_rm(d->rm, &m->loaded[i]);
#ifdef __linux__
    else tinynv_exec_unload(&d->gpu.mm, &m->loaded[i]);
#endif
  }
  for (int i = 0; i < m->norphan; i++) {
    if (!m->orphan[i].dev->torn_down) tinynv_free(m->orphan[i].dev, m->orphan[i].va);
    free(m->orphan[i].name);
  }
  free(m->orphan);
  tinynv_cubin_free(&m->cubin);
  free(m->image);
  free(m->host_image);
  free(m);
  return TINYNV_OK;
}

// A global of a module with no kernels: no kernel in the module can read it, so all it needs is device memory of its
// size holding its initial bytes, which cudaMemcpyToSymbol and cudaGetSymbolAddress can then use. One per name.
int tinynv_module_globals(tinynv_module_t m, char ***names) {
  if (!m || !names) return -1;
  return tinynv_cubin_objects(&m->cubin, names);
}

static tinynv_status_t orphan_global(tinynv_device_t dev, tinynv_module_t m, const char *name, tinynv_devptr_t *addr,
                                     size_t *size) {
  for (int i = 0; i < m->norphan; i++)
    if (m->orphan[i].dev == dev && !strcmp(m->orphan[i].name, name)) { *addr = m->orphan[i].va; *size = m->orphan[i].size; return TINYNV_OK; }
  const uint8_t *src = NULL;
  uint64_t sz = 0;
  if (tinynv_cubin_global_init(&m->cubin, name, &src, &sz)) return TINYNV_ERR_INVALID;
  void *grown = realloc(m->orphan, (size_t)(m->norphan + 1) * sizeof(*m->orphan));
  if (!grown) return TINYNV_ERR_OOM;
  m->orphan = grown;
  tinynv_devptr_t va = 0;
  tinynv_status_t s = tinynv_malloc(dev, sz ? (size_t)sz : 1, &va);
  if (s != TINYNV_OK) return s;
  uint8_t *init = calloc(1, sz ? (size_t)sz : 1);
  if (!init) { tinynv_free(dev, va); return TINYNV_ERR_OOM; }
  if (src) memcpy(init, src, (size_t)sz);
  int bad = 0;
  if (dev->has_pci) {   // (tinynv_malloc booted the device)
    pthread_mutex_lock(&dev->lock);
    bad = tinynv_exec_upload(&dev->exec, (uint64_t)va, init, sz ? (size_t)sz : 1);
    pthread_mutex_unlock(&dev->lock);
  }
  else memcpy((void *)(uintptr_t)va, init, sz ? (size_t)sz : 1);
  free(init);
  if (bad) { tinynv_free(dev, va); return TINYNV_ERR_DRIVER; }
  m->orphan[m->norphan].name = strdup(name);
  m->orphan[m->norphan].va = va;
  m->orphan[m->norphan].size = (size_t)sz;
  m->orphan[m->norphan].dev = dev;
  m->norphan++;
  *addr = va;
  *size = (size_t)sz;
  return TINYNV_OK;
}

// A module's data object by name: its device address and its size, both from the module itself - the size is the
// symbol's own, never guessed. On a card the module's image goes across first if no launch has taken it yet, exactly
// as the first launch would (one upload per module), so the address is where the bytes really are.
tinynv_status_t tinynv_get_global(tinynv_module_t m, const char *name, tinynv_devptr_t *addr, size_t *size) {
  if (!m) return TINYNV_ERR_INVALID;
  return tinynv_get_global_on(m->dev, m, name, addr, size);
}

tinynv_status_t tinynv_get_global_on(tinynv_device_t d, tinynv_module_t m, const char *name, tinynv_devptr_t *addr,
                                     size_t *size) {
  if (!d || !m || !name || !addr || !size) return TINYNV_ERR_INVALID;
  uint64_t off = 0, sz = 0;
  if (!m->cubin.nkernels) return orphan_global(d, m, name, addr, size);
  if (tinynv_cubin_global(&m->cubin, name, &off, &sz)) return TINYNV_ERR_INVALID;
  if (d->has_pci) {
    if (booted(d)) return TINYNV_ERR_DRIVER;
    const int di = d->index;
    pthread_mutex_lock(&d->lock);
    if (!m->is_loaded[di]) {
      if (tinynv_exec_load(&d->exec, &m->cubin, m->cubin.kernels[0].name, &m->loaded[di])) {
        pthread_mutex_unlock(&d->lock);
        return TINYNV_ERR_DRIVER;
      }
      m->is_loaded[di] = 1;
    }
    uint64_t base = m->loaded[di].mem.va, len = m->loaded[di].layout.len;
    pthread_mutex_unlock(&d->lock);
    if (off + sz > len)
      return tinynv_fail("global '%s' at %llu+%llu falls outside the %llu byte image", name, (unsigned long long)off,
                         (unsigned long long)sz, (unsigned long long)len), TINYNV_ERR_DRIVER;
    *addr = base + off;
    *size = (size_t)sz;
    return TINYNV_OK;
  }
  if (!m->host_image) {
    tinynv_image_t im;
    if (tinynv_cubin_image(&m->cubin, m->cubin.kernels[0].name, 1, &im)) return TINYNV_ERR_INVALID;
    m->host_image = im.bytes; m->host_len = im.len;
    im.bytes = NULL;
    tinynv_image_free(&im);
  }
  if (off + sz > m->host_len)
    return tinynv_fail("global '%s' at %llu+%llu falls outside the %zu byte image", name, (unsigned long long)off,
                       (unsigned long long)sz, m->host_len), TINYNV_ERR_DRIVER;
  *addr = (tinynv_devptr_t)(uintptr_t)(m->host_image + off);
  *size = (size_t)sz;
  return TINYNV_OK;
}

tinynv_status_t tinynv_get_kernel(tinynv_module_t m, const char *name, tinynv_kernel_t *out) {
  if (!m || !name) return TINYNV_ERR_INVALID;
  const tinynv_kernel_desc_t *d = tinynv_cubin_kernel(&m->cubin, name);
  if (!d) return TINYNV_ERR_INVALID;
  tinynv_kernel_t k = calloc(1, sizeof(*k));
  k->mod = m;
  k->desc = d;
  *out = k;
  return TINYNV_OK;
}

tinynv_status_t tinynv_kernel_info(tinynv_kernel_t k, tinynv_kernel_info_t *i) {
  if (!k) return TINYNV_ERR_INVALID;
  memset(i, 0, sizeof(*i));
  const tinynv_kernel_desc_t *d = k->desc;
  // the parameter base is the cubin's own: 0x160 on sm_8x, 0x210 on sm_90, 0x380 on sm_12x
  i->param_base = (int)d->param_base;
  i->regs = (int)d->regs;
  i->static_smem = (int)d->static_smem;
  i->max_threads = (int)tinynv_kernel_thread_limit(d);
  // The image-sourced cuFuncGetAttribute values (include/tinynv.h says which are driver-checked). PTX_VERSION is
  // reported only when the image carries it; otherwise its bit stays clear and the caller refuses it by name.
  const tinynv_cubin_t *cb = &k->mod->cubin;
  i->const_size_bytes = (int)cb->const3_size;
  i->local_size_bytes = (int)d->min_stack;
  i->cache_mode_ca = 0;
  i->cluster_size_must_be_set = d->explicit_cluster ? 1 : 0;
  for (int c = 0; c < 3; c++) i->required_cluster[c] = (int)d->cluster_dim[c];
  i->attr_reported = (1u << 2) | (1u << 3) | (1u << 7) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13);
  if (cb->ptx_version >= 0) { i->ptx_version = cb->ptx_version; i->attr_reported |= 1u << 5; }
  // 0 must keep meaning "not reported" (a daemon built before the field): a kernel no block size can hold is refused
  // here by name instead. Only a register count over 256 does that, which no cubin a real toolchain emits carries.
  if (!i->max_threads)
    return tinynv_fail("kernel %s declares %u registers per thread, more than any block can hold", d->name, d->regs),
           TINYNV_ERR_INVALID;
  int n = d->nparams;
  if (n > (int)(sizeof(i->params) / sizeof(i->params[0]))) return tinynv_fail("kernel %s has %d parameters, the interface carries %zu",
                                                                              d->name, n, sizeof(i->params) / sizeof(i->params[0])),
                                                                   TINYNV_ERR_INVALID;
  i->num_params = n;
  for (int j = 0; j < n; j++) {
    i->params[j].offset = (int)d->params[j].offset;
    i->params[j].size = (int)d->params[j].size;
  }
  return TINYNV_OK;
}

// *** memory. the null device answers with host memory so the whole shim path can be exercised without a gpu.

tinynv_status_t tinynv_malloc(tinynv_device_t d, size_t n, tinynv_devptr_t *out) {
  announce(d);
  if (d->has_pci) {
    if (booted(d)) return TINYNV_ERR_DRIVER;
    pthread_mutex_lock(&d->lock);
    if (d->nallocs == d->cap_allocs) {
      int cap = d->cap_allocs ? d->cap_allocs * 2 : 16;
      tinynv_alloc_t *a = realloc(d->allocs, (size_t)cap * sizeof(*a));
      if (!a) { pthread_mutex_unlock(&d->lock); return TINYNV_ERR_OOM; }
      d->allocs = a;
      d->cap_allocs = cap;
    }
    tinynv_alloc_t *a = &d->allocs[d->nallocs];
    // Video memory, not host memory, and not visible from here: this is where a model's weights go. The allocator hands
    // back a virtual address whose alignment the page tables guarantee, which is far more than the 256 promised above.
    char tg[56];
    snprintf(tg, sizeof(tg), "cudaMalloc %zu bytes", n);
    tinynv_va_tag_set(tg);
    // SLACK PAST THE END. The address allocator packs buffers with nothing mapped between them, and a kernel that reads one
    // element past the end of its buffer then touches a page that is not there. Real CUDA never shows that: it hands out
    // buffers from heaps of 2 MB pages, so a read just past the end lands in the allocation's own padding. Caught by the
    // VA ledger: the fault address was exactly the end of a 1,042,944-byte cudaMalloc, the next buffer starting one page
    // later. TINYNV_ALLOC_SLACK_KB sets the pad (default 64, 0 = off).
    static long slack_kb = -1;
    if (slack_kb < 0) { const char *se = getenv("TINYNV_ALLOC_SLACK_KB"); slack_kb = se && *se ? atol(se) : 64; if (slack_kb < 0) slack_kb = 0; }
    uint64_t alloc_sz = (n ? n : 1) + (size_t)slack_kb * 1024;
#ifdef __linux__
    int mrc = d->rm ? tinynv_rm_alloc_buffer(d->rm, alloc_sz, 0, 0, 0, 1, 0, &a->map)
                    : tinynv_mm_alloc_buffer(&d->gpu.mm, alloc_sz, 0, 0, 0, 1, 0, &a->map);
#else
    int mrc = d->rm ? tinynv_rm_alloc_buffer(d->rm, alloc_sz, 0, 0, 0, 1, 0, &a->map) : -1;
#endif
    tinynv_va_tag_set(NULL);
    if (mrc) {
      pthread_mutex_unlock(&d->lock);
      return TINYNV_ERR_OOM;
    }
    a->va = a->map.va;
    d->nallocs++;
    *out = (tinynv_devptr_t)a->va;
    pthread_mutex_unlock(&d->lock);
    return TINYNV_OK;
  }
  // Aligned, and it is a guarantee rather than a convenience. Callers above this line lay tensors out from a buffer's
  // base assuming device pointers are aligned, and lose the difference to padding when they are not: ggml's allocator
  // assumes at least 128 and real CUDA promises 256. Plain malloc gives 16 on macOS, which passed one run on the luck of
  // the heap and failed the next with "needed 128, available 112". Found by session A running llama.cpp's op suite.
  void *p = NULL;
  if (posix_memalign(&p, TINYNV_DEVPTR_ALIGN, n ? n : 1)) p = NULL;
  *out = (tinynv_devptr_t)(uintptr_t)p;
  return p ? TINYNV_OK : TINYNV_ERR_OOM;
}

static uint32_t tnrm_fault_type_to_pfault(uint32_t t) {
  switch (t) {
  case FW_RM_FAULT_TYPE_PDE:                  return 0x0u;
  case FW_RM_FAULT_TYPE_PDE_SIZE:             return 0x1u;
  case FW_RM_FAULT_TYPE_PTE:                  return 0x2u;
  case FW_RM_FAULT_TYPE_VA_LIMIT_VIOLATION:   return 0x3u;
  case FW_RM_FAULT_TYPE_UNBOUND_INST_BLOCK:   return 0x4u;
  case FW_RM_FAULT_TYPE_PRIV_VIOLATION:       return 0x5u;
  case FW_RM_FAULT_TYPE_RO_VIOLATION:         return 0x6u;
  case FW_RM_FAULT_TYPE_WO_VIOLATION:         return 0x7u;
  case FW_RM_FAULT_TYPE_PITCH_MASK_VIOLATION: return 0x8u;
  case FW_RM_FAULT_TYPE_WORK_CREATION:        return 0x9u;
  case FW_RM_FAULT_TYPE_UNSUPPORTED_APERTURE: return 0xau;
  case FW_RM_FAULT_TYPE_CC_VIOLATION:         return 0xbu;
  case FW_RM_FAULT_TYPE_UNSUPPORTED_KIND:     return 0xcu;
  case FW_RM_FAULT_TYPE_REGION_VIOLATION:     return 0xdu;
  case FW_RM_FAULT_TYPE_POISONED:             return 0xeu;
  case FW_RM_FAULT_TYPE_ATOMIC_VIOLATION:     return 0xfu;
  default:                                    return 0xffffffffu;
  }
}

static uint32_t tnrm_fault_access_to_pfault(uint32_t a) {
  switch (a) {
  case FW_RM_FAULT_ACCESS_READ:          return 0x0u;
  case FW_RM_FAULT_ACCESS_WRITE:         return 0x1u;
  case FW_RM_FAULT_ACCESS_ATOMIC:        return 0x2u;
  case FW_RM_FAULT_ACCESS_PREFETCH:      return 0x3u;
  case FW_RM_FAULT_ACCESS_ATOMIC_WEAK:   return 0x4u;
  case FW_RM_FAULT_ACCESS_PHYS_READ:     return 0x8u;
  case FW_RM_FAULT_ACCESS_PHYS_WRITE:    return 0x9u;
  case FW_RM_FAULT_ACCESS_PHYS_ATOMIC:   return 0xau;
  case FW_RM_FAULT_ACCESS_PHYS_PREFETCH: return 0xbu;
  default:                               return 0xffffffffu;
  }
}

int tinynv_device_last_fault(tinynv_device_t d, uint64_t *va, uint32_t *type, uint32_t *access, uint32_t *sm_esr) {
  if (!d || !d->has_pci || !d->booted) return 0;
  if (d->rm) {
    const fw_rm_poll_faults_resp_t *pf = &d->rm->last_fault;
    if (pf->fault_have) {
      if (va) *va = pf->fault_va;
      if (type) *type = tnrm_fault_type_to_pfault(pf->fault_type);
      if (access) *access = tnrm_fault_access_to_pfault(pf->fault_access);
      return 1;
    }
    if (pf->sm_have) {
      if (sm_esr) *sm_esr = pf->sm_esr;
      return 2;
    }
    return 0;
  }
#ifdef __linux__
  const tinynv_gsp_t *gsp = &d->gpu.gsp;
  if (gsp->fault_have) {
    if (va) *va = gsp->fault_va;
    if (type) *type = gsp->fault_type;
    if (access) *access = gsp->fault_access;
    return 1;
  }
  if (gsp->fault_sm_have) {
    if (sm_esr) *sm_esr = gsp->fault_sm_esr;
    return 2;
  }
#endif
  return 0;
}

tinynv_status_t tinynv_free(tinynv_device_t d, tinynv_devptr_t p) {
  if (d->has_pci) {
    // freeing after the card is down is not an error; there is simply nothing left to give back
    if (d->torn_down) return TINYNV_OK;
    pthread_mutex_lock(&d->lock);
    // Work is submitted without waiting now, so a buffer being freed may still be under a kernel that has not run. CUDA
    // makes cudaFree synchronising for exactly this reason; unmapping memory an engine is reading is not something to
    // leave to the caller's discipline.
    if (d->booted && tinynv_exec_idle(&d->exec)) { pthread_mutex_unlock(&d->lock); return TINYNV_ERR_DRIVER; }
    tinynv_alloc_t *a = find_alloc(d, (uint64_t)p);
    if (!a) {
      pthread_mutex_unlock(&d->lock);
      // A pointer into the middle of an allocation, or one already freed. Saying so beats freeing something else.
      return tinynv_fail("free: %#llx is not the base of any allocation", (unsigned long long)p), TINYNV_ERR_INVALID;
    }
    if (d->rm) tinynv_rm_free_buffer(d->rm, &a->map);
#ifdef __linux__
    else tinynv_vmap_free(&d->gpu.mm, &a->map);
#endif
    *a = d->allocs[--d->nallocs];
    pthread_mutex_unlock(&d->lock);
    return TINYNV_OK;
  }
  free((void *)(uintptr_t)p);
  return TINYNV_OK;
}

// Every copy on a real device goes through the copy engine, and host memory reaches it by being staged: the pages a
// caller hands us are its own, and the GPU can only read memory that has been mapped for it.
#define ON_GPU(s) ((s) && (s)->dev->has_pci)
#define NEED_GPU(s) do { if (booted((s)->dev)) return TINYNV_ERR_DRIVER; } while (0)

// Everything that touches the device holds the same lock, and that includes the calls that move memory.
//
// They did not, which was survivable only because ggml drives this from one thread: they share the scratch arena, the
// timeline and the command buffers with launches and allocations, so two threads would have handed the same command
// buffer to the engine twice. Nothing nests - the public entry points take this and the internals never do - so a plain
// mutex is enough.
// One lock per card since 2026-12-07: everything above is per card (its queues, its staging buffers, its session), and
// two cards driven from two threads must not wait on each other. The boot still takes the process-wide g_lock.
#define WITH_DLOCK(dev, expr) ({ pthread_mutex_lock(&(dev)->lock); int rc_ = (expr); pthread_mutex_unlock(&(dev)->lock); rc_; })

tinynv_status_t tinynv_memcpy_htod(tinynv_stream_t s, tinynv_devptr_t dst, const void *src, size_t n) {
  if (ON_GPU(s)) {
    NEED_GPU(s);
    return WITH_DLOCK(s->dev, tinynv_exec_upload(&s->dev->exec, (uint64_t)dst, src, n)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
  }
  memcpy((void *)(uintptr_t)dst, src, n);
  return TINYNV_OK;
}

// One chunk at a time through the staging buffer, exactly as the copy-engine path does - same buffer, same size, same
// wait-then-memcpy - with a kernel launch where the copy-engine batch used to be.
static tinynv_status_t download_by_kernel(tinynv_stream_t s, void *dst, uint64_t src_va, size_t n) {
  tinynv_device_t d = s->dev;
  tinynv_kernel_info_t info;
  if (tinynv_kernel_info(d->download_kernel, &info) != TINYNV_OK) return TINYNV_ERR_DRIVER;
  const size_t stage = tinynv_exec_stage_bytes();
  uint8_t *p = dst;
  for (size_t off = 0; off < n; off += stage) {
    uint64_t chunk = n - off < stage ? n - off : stage;
    uint8_t params[64];
    memset(params, 0, sizeof(params));
    uint64_t a = tinynv_exec_stage_va(&d->exec), b = src_va + off;
    // Placed at the offsets the CUBIN declares, not at 0/8/16. The registration already refused anything that is not
    // three 8-byte parameters, so the only thing left to get wrong is where they sit, and the kernel says where.
    memcpy(params + info.params[0].offset, &a, 8);
    memcpy(params + info.params[1].offset, &b, 8);
    memcpy(params + info.params[2].offset, &chunk, 8);
    uint64_t per_block = (uint64_t)d->download_block * d->download_bpt;
    uint64_t blocks = (chunk + per_block - 1) / per_block;
    if (blocks > 0xffffffffull) return tinynv_fail("a %llu byte download needs %llu blocks", (unsigned long long)chunk,
                                                   (unsigned long long)blocks), TINYNV_ERR_INVALID;
    // The kernel WRITES into the staging buffer, so anything still reading it has to be done first - an upload's
    // copy can now outlive the call that issued it.
    if (WITH_DLOCK(d, tinynv_exec_stage_claim(&d->exec))) return TINYNV_ERR_DRIVER;
    // The driver's own launch, not the caller's: marked so the profile does not stamp it as the token's last kernel.
    tinynv_exec_set_internal(&d->exec, 1);
    tinynv_status_t rc = tinynv_launch(s, d->download_kernel, (unsigned)blocks, 1, 1, d->download_block, 1, 1, 0,
                                       params, (size_t)info.params[2].offset + 8);
    tinynv_exec_set_internal(&d->exec, 0);
    if (rc != TINYNV_OK) return rc;
    if (WITH_DLOCK(d, tinynv_exec_idle(&d->exec))) return TINYNV_ERR_DRIVER;
    tinynv_note_host_write(p + off, (size_t)chunk, "download by kernel: stage -> caller");
    memcpy(p + off, tinynv_exec_stage_host(&d->exec), (size_t)chunk);
  }
  return TINYNV_OK;
}

tinynv_status_t tinynv_set_download_kernel(tinynv_device_t d, tinynv_kernel_t k, unsigned block_threads,
                                           unsigned bytes_per_thread) {
  if (!d || !k) return TINYNV_ERR_INVALID;
  // Held against the cubin's own declaration, not against a convention we agreed in a message. A kernel whose
  // parameters are not what this path will write is refused HERE, where the error names the kernel, rather than at
  // the first download, where it would be a wrong copy with nothing pointing at the registration.
  tinynv_kernel_info_t info;
  if (tinynv_kernel_info(k, &info) != TINYNV_OK) return TINYNV_ERR_INVALID;
  if (info.num_params != 3)
    return tinynv_fail("a download kernel takes exactly three parameters - destination, source, byte count - and this "
                       "one declares %d", info.num_params), TINYNV_ERR_INVALID;
  for (int i = 0; i < 3; i++)
    if (info.params[i].size != 8)
      return tinynv_fail("a download kernel's parameter %d is %d bytes; all three must be 8", i, info.params[i].size),
             TINYNV_ERR_INVALID;
  if (!block_threads || !bytes_per_thread)
    return tinynv_fail("a download kernel needs a non-zero block size and bytes per thread; got %u and %u",
                       block_threads, bytes_per_thread), TINYNV_ERR_INVALID;
  d->download_kernel = k;
  d->download_block = block_threads;
  d->download_bpt = bytes_per_thread;
  return TINYNV_OK;
}

tinynv_status_t tinynv_set_keepalive_kernel(tinynv_device_t d, tinynv_kernel_t k) {
  if (!d || !k) return TINYNV_ERR_INVALID;
  tinynv_kernel_info_t info;
  if (tinynv_kernel_info(k, &info) != TINYNV_OK) return TINYNV_ERR_INVALID;
  if (info.num_params != 2 || info.params[0].size != 8 || info.params[1].size != 8)
    return tinynv_fail("a keep-alive kernel takes exactly two 8-byte parameters - the flag's address and a cycle budget - "
                       "and this one declares %d", info.num_params), TINYNV_ERR_INVALID;
  d->keepalive_kernel = k;
  if (d->exec.keepalive)
    TINYNV_INFO("libtinynv: keep-alive on (was asked for): after every synchronisation a lent kernel keeps the compute "
                    "engine scheduled until the next chain is handed over, %u us at most\n", d->exec.keepalive_us);
  return TINYNV_OK;
}

// The keep-alive launch: the driver's own work, after the engine has been idled by a synchronisation. Outside the lock,
// because tinynv_launch takes it. Any failure is reported once and the knob is dropped rather than retried per token.
static void keepalive_launch(tinynv_stream_t s) {
  tinynv_device_t d = s->dev;
  // Only after a token's worth of the caller's kernels: the small read-backs inside a token synchronise too (the shim
  // syncs the stream after every synchronous host copy), and those must not each start a spin the next wait pays for.
  if (d->exec.launches_since_ka < TINYNV_KEEPALIVE_MIN_LAUNCHES) return;
  tinynv_kernel_info_t info;
  uint64_t flag_va = 0;
  if (tinynv_kernel_info(d->keepalive_kernel, &info) != TINYNV_OK || WITH_DLOCK(d, tinynv_exec_keepalive_arm(&d->exec, &flag_va))) {
    fprintf(stderr, "libtinynv: the keep-alive could not be armed (%s); it is off from here\n", tinynv_last_error());
    d->exec.keepalive = 0;
    return;
  }
  uint8_t params[64];
  memset(params, 0, sizeof(params));
  uint64_t cycles = (uint64_t)d->exec.keepalive_us * 3000ull;   // ~3 cycles a nanosecond at the boost clock: a ceiling
  memcpy(params + info.params[0].offset, &flag_va, 8);
  memcpy(params + info.params[1].offset, &cycles, 8);
  tinynv_exec_set_internal(&d->exec, 1);
  tinynv_status_t rc = tinynv_launch(s, d->keepalive_kernel, 1, 1, 1, 32, 1, 1, 0, params, (size_t)info.params[1].offset + 8);
  if (rc == TINYNV_OK && WITH_DLOCK(d, tinynv_exec_flush(&d->exec))) rc = TINYNV_ERR_DRIVER;
  d->exec.ka_value = d->exec.timeline;   // the keep-alive was the last thing submitted; waits up to here ignore it
  tinynv_exec_set_internal(&d->exec, 0);
  if (rc != TINYNV_OK) {
    fprintf(stderr, "libtinynv: the keep-alive launch failed (%s); it is off from here\n", tinynv_last_error());
    WITH_DLOCK(d, (tinynv_exec_keepalive_release(&d->exec, 1), 0));
    d->exec.keepalive = 0;
  }
}

// ---- the card's address window, reserved in this process (tinynv.h TINYNV_GPU_VA_BASE) ----
// Every free gap of the window gets a mapping with no access and no memory behind it (16 TiB of address space costs
// nothing), so mmap / malloc never place host memory at an address the card also uses. Mappings already in the window
// stay (made before this ran, e.g. by a host that loaded the library late): their bytes are named in a warning, since a
// pointer into them can still be taken for a device one. tinycudart_host_mapped treats the reservation as unmapped.
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
static uint64_t g_win_reserved, g_win_taken;
static void reserve_gpu_window_once(void) {
  if (getenv("TINYNV_GPU_WINDOW_RESERVE") && !strcmp(getenv("TINYNV_GPU_WINDOW_RESERVE"), "0")) return;  // off (diagnosis)
  const uint64_t lo = TINYNV_GPU_VA_BASE, hi = TINYNV_GPU_VA_BASE + TINYNV_GPU_VA_SIZE;
  uint64_t a = lo;
  for (int guard = 0; a < hi && guard < 100000; guard++) {
    mach_vm_address_t r = a;
    mach_vm_size_t sz = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    kern_return_t kr = mach_vm_region(mach_task_self(), &r, &sz, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &cnt, &obj);
    if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
    const uint64_t gap_end = kr == KERN_SUCCESS && r < hi ? (uint64_t)r : hi;  // the next mapping at or above a
    if (gap_end > a) {
      mach_vm_address_t x = a;
      kern_return_t k = mach_vm_map(mach_task_self(), &x, gap_end - a, 0, VM_FLAGS_FIXED, MACH_PORT_NULL, 0, FALSE,
                                    VM_PROT_NONE, VM_PROT_NONE, VM_INHERIT_NONE);
      if (k == KERN_SUCCESS) g_win_reserved += gap_end - a;
      else if (k == KERN_NO_SPACE) continue;  // another thread mapped into the gap meanwhile: look again from a
      else { fprintf(stderr, "[tinynv] WARNING: reserving the card's address window at %#llx (%.1f GB) failed (kr=%d)\n",
                     (unsigned long long)a, (gap_end - a) / 1e9, k); }
    }
    if (kr != KERN_SUCCESS || r >= hi) break;
    const uint64_t end = (uint64_t)r + sz;
    g_win_taken += (end < hi ? end : hi) - (uint64_t)r;   // a mapping that was there first
    a = end;
  }
  if (g_win_taken)
    fprintf(stderr, "[tinynv] WARNING: %.2f GB of host memory was mapped inside the card's address window [%#llx, %#llx) "
            "before the driver loaded: a pointer into it can be taken for a device address\n", g_win_taken / 1e9,
            (unsigned long long)lo, (unsigned long long)hi);
  TINYNV_INFO("[tinynv] card address window [%#llx, %#llx) reserved in host memory (%.1f TiB, no memory behind it)\n",
              (unsigned long long)lo, (unsigned long long)hi, g_win_reserved / 1099511627776.0);
}
#else
static void reserve_gpu_window_once(void) {}  // (Linux: the host maps top-down from 128 TB, far above the window)
#endif
static pthread_once_t g_win_once = PTHREAD_ONCE_INIT;
void tinynv_reserve_gpu_window(void) { pthread_once(&g_win_once, reserve_gpu_window_once); }
__attribute__((constructor)) static void reserve_gpu_window_at_load(void) { tinynv_reserve_gpu_window(); }

int tinynv_debug(void) {
  static int on = -1;
  if (on < 0) { const char *e = getenv("TINYNV_DEBUG"); on = e && *e && *e != '0'; }
  return on;
}
tinynv_status_t tinynv_graph_begin_hint(tinynv_stream_t s, uint64_t bytes) {
  if (!ON_GPU(s)) return TINYNV_ERR_UNSUPPORTED;
  NEED_GPU(s);
  int rc = WITH_DLOCK(s->dev, tinynv_exec_graph_begin(&s->dev->exec, bytes));
  return rc == 1 ? TINYNV_ERR_UNSUPPORTED : rc ? TINYNV_ERR_DRIVER : TINYNV_OK;
}
tinynv_status_t tinynv_graph_begin(tinynv_stream_t s) { return tinynv_graph_begin_hint(s, 0); }
int tinynv_graph_evicted(tinynv_graph_t g) { return tinynv_exec_graph_evicted((const tinynv_graph_rec_t *)g); }
tinynv_status_t tinynv_graph_end(tinynv_stream_t s, tinynv_graph_t *out) {
  if (out) *out = NULL;
  if (!ON_GPU(s) || !out) return TINYNV_ERR_UNSUPPORTED;
  tinynv_graph_rec_t *r = NULL;
  int rc = WITH_DLOCK(s->dev, tinynv_exec_graph_end(&s->dev->exec, &r));
  *out = (tinynv_graph_t)r;
  return rc ? TINYNV_ERR_DRIVER : TINYNV_OK;
}
tinynv_status_t tinynv_graph_launch(tinynv_stream_t s, tinynv_graph_t g) {
  if (!ON_GPU(s) || !g) return TINYNV_ERR_INVALID;
  NEED_GPU(s);
  s->submitted++;
  return WITH_DLOCK(s->dev, tinynv_exec_graph_launch(&s->dev->exec, (tinynv_graph_rec_t *)g)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
}
void tinynv_graph_free(tinynv_stream_t s, tinynv_graph_t g) {
  if (!g || !s) return;
  s->dev->exec.torn_down = s->dev->torn_down;
  WITH_DLOCK(s->dev, (tinynv_exec_graph_free(&s->dev->exec, (tinynv_graph_rec_t *)g), 0));
}

tinynv_status_t tinynv_memcpy_dtoh(tinynv_stream_t s, void *dst, tinynv_devptr_t src, size_t n) {
  if (ON_GPU(s)) {
    NEED_GPU(s);
    // Served by the caller's kernel on the COMPUTE engine when asked for, so the copy engine is not in the picture at
    // a token boundary and the handoff that follows is compute after compute - a queue, not a switch.
    //
    // The unknown Session A named and neither of us should assume away: an SM writing host memory over Thunderbolt
    // may well be slower per byte than the copy engine's bursts, so this can trade a ~500-1,100 us handoff for a
    // slower transfer. The raw columns say which in one run - tail->copy-start should collapse, and copy-start to
    // copy-end becomes a real interval because this path's release does wait for its kernel.
    tinynv_status_t rc = (s->dev->download_via_compute && s->dev->download_kernel && n)
                             ? download_by_kernel(s, dst, (uint64_t)src, n)
                             : WITH_DLOCK(s->dev, tinynv_exec_download(&s->dev->exec, dst, (uint64_t)src, n)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
    // A download waits for itself, so the engine is idle here - on a decode this is the token boundary, and the stream
    // synchronisation the caller issues next is answered without a wait. TINYNV_KEEPALIVE: keep the engine scheduled.
    // Only a download the size of the logits: the ~24 small read-backs a token are not the boundary, and a keep-alive
    // after each of them cost the decode 20% (measured 15:28, 2,287 launches for 96 tokens, 2,192 released by a wait).
    if (rc == TINYNV_OK && s->dev->exec.keepalive && s->dev->keepalive_kernel && !s->dev->torn_down &&
        n >= (size_t)s->dev->exec.keepalive_min_kb * 1024u)
      keepalive_launch(s);
    return rc;
  }
  memcpy(dst, (const void *)(uintptr_t)src, n);
  return TINYNV_OK;
}

// A device-to-device copy served by the lent copy kernel on the COMPUTE queue instead of the copy engine.
//
// Why it matters, measured 2026-09-19 on Nemotron Nano 9B (a Mamba hybrid): its token is 611 launches with 81 of
// these copies interleaved among them, and every copy that goes to the copy queue makes batch_begin hand over the
// launch chain first - so the chain averages 8 launches instead of 128, the token pays ~74 chain seams, and those
// seams are 3.7 ms of a 10 ms token. Expressed as a kernel the copy simply joins the chain: it is ordered after the
// launches before it because the chain orders them, the engine never switches queues, and nothing is handed over.
// The bytes still move at the same rate; what goes away is the seam.
static tinynv_status_t dtod_by_kernel(tinynv_stream_t s, tinynv_devptr_t dst, tinynv_devptr_t src, size_t n) {
  tinynv_device_t d = s->dev;
  tinynv_kernel_info_t info;
  if (tinynv_kernel_info(d->download_kernel, &info) != TINYNV_OK) return TINYNV_ERR_DRIVER;
  uint8_t params[64];
  memset(params, 0, sizeof(params));
  uint64_t a = (uint64_t)dst, b = (uint64_t)src, c = (uint64_t)n;
  memcpy(params + info.params[0].offset, &a, 8);
  memcpy(params + info.params[1].offset, &b, 8);
  memcpy(params + info.params[2].offset, &c, 8);
  uint64_t per_block = (uint64_t)d->download_block * d->download_bpt;
  uint64_t blocks = (n + per_block - 1) / per_block;
  if (!blocks || blocks > 0xffffffffull)
    return tinynv_fail("a %zu byte device-to-device copy needs %llu blocks", n, (unsigned long long)blocks), TINYNV_ERR_INVALID;
  // Deliberately NOT marked internal: this is the caller's work, it belongs in the caller's chain, and marking it
  // internal would take it out of the very chain this exists to keep together.
  return tinynv_launch(s, d->download_kernel, (unsigned)blocks, 1, 1, d->download_block, 1, 1, 0,
                       params, (size_t)info.params[2].offset + 8);
}

tinynv_status_t tinynv_memcpy_dtod(tinynv_stream_t s, tinynv_devptr_t dst, tinynv_devptr_t src, size_t n) {
  if (ON_GPU(s)) {
    NEED_GPU(s);
    // The engine copies forward, so overlapping ranges are not the memmove the null device gives. CUDA does not promise
    // it either, but a caller that relied on the null device's behaviour would find out on hardware and not before.
    if (dst != src && dst < src + n && src < dst + n)
      return tinynv_fail("device to device copy of %zu bytes overlaps: the copy engine has no defined order for that", n),
             TINYNV_ERR_INVALID;
    if (s->dev->exec.dtod_via_compute && s->dev->download_kernel && n) return dtod_by_kernel(s, dst, src, n);
    return WITH_DLOCK(s->dev, tinynv_exec_copy(&s->dev->exec, (uint64_t)dst, (uint64_t)src, n)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
  }
  memmove((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n);
  return TINYNV_OK;
}

tinynv_status_t tinynv_memset(tinynv_stream_t s, tinynv_devptr_t dst, int v, size_t n) {
  if (ON_GPU(s)) {
    NEED_GPU(s);
    // The copy engine has a fill, and this does not use it yet: a pattern is written into the staging buffer once and
    // copied across in chunks. Correct, and one transfer per chunk more than it needs to be.
    tinynv_exec_t *ex = &s->dev->exec;
    if (!v) return WITH_DLOCK(s->dev, tinynv_exec_zero(ex, (uint64_t)dst, n)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
    // held across the whole fill: the staging buffer holds the pattern, so another caller copying through it between
    // chunks would write its own bytes into the rest of this one
    pthread_mutex_lock(&s->dev->lock);
    size_t chunk = ex->stage[0].size < n ? (size_t)ex->stage[0].size : n;
    // An upload may still have a copy reading this buffer: uploads no longer drain the device between chunks.
    if (tinynv_exec_stage_claim(ex)) { pthread_mutex_unlock(&s->dev->lock); return TINYNV_ERR_DRIVER; }
    memset(ex->stage[0].dma.va, v, chunk);
    int bad = 0;
    for (size_t off = 0; off < n && !bad; off += chunk) {
      size_t m = n - off < chunk ? n - off : chunk;
      bad = tinynv_exec_copy(ex, (uint64_t)dst + off, ex->stage[0].va, m);
    }
    pthread_mutex_unlock(&s->dev->lock);
    return bad ? TINYNV_ERR_DRIVER : TINYNV_OK;
  }
  memset((void *)(uintptr_t)dst, v, n);
  return TINYNV_OK;
}

tinynv_status_t tinynv_host_alloc(tinynv_device_t d, size_t n, void **out) {
  announce(d);
  // TODO(M3.5): dma memory, which the dext describes in at most 32 segments. above that this returns INVALID by contract.
  // aligned for the same reason device memory is: a caller that stages through this then copies has the same layout
  // assumptions on both sides
  void *p = NULL;
  if (posix_memalign(&p, TINYNV_DEVPTR_ALIGN, n ? n : 1)) p = NULL;
  return (*out = p) ? TINYNV_OK : TINYNV_ERR_OOM;
}

tinynv_status_t tinynv_host_free(tinynv_device_t d, void *p) {
  free(p);
  return TINYNV_OK;
}

tinynv_status_t tinynv_host_alloc_mapped(tinynv_device_t d, size_t n, int uncached, void **host, tinynv_devptr_t *dev,
                                         void **handle) {
  announce(d);
  if (!host || !dev || !handle) return TINYNV_ERR_INVALID;
  *host = NULL; *dev = 0; *handle = NULL;
  if (!d->has_pci) {   // the null device: host memory is all there is, and the "GPU address" is the same pointer
    void *p = NULL;
    if (posix_memalign(&p, 4096, n ? n : 1)) return TINYNV_ERR_OOM;
    memset(p, 0, n ? n : 1);
    *host = p; *dev = (tinynv_devptr_t)(uintptr_t)p; *handle = p;
    return TINYNV_OK;
  }
  if (booted(d)) return TINYNV_ERR_DRIVER;
  if (!d->rm) return tinynv_fail("host_alloc_mapped: needs the firmware server (TINYNV_FW_SERVER=1)"), TINYNV_ERR_INVALID;
  tinynv_vmap_t *m = calloc(1, sizeof(*m));
  if (!m) return TINYNV_ERR_OOM;
  pthread_mutex_lock(&d->lock);
  int rc = tinynv_rm_sysmem_alloc(d->rm, n ? n : 1, uncached, 1, 1, m);
  pthread_mutex_unlock(&d->lock);
  if (rc || !m->dma.va || !m->va) {
    if (!rc) tinynv_rm_free_buffer(d->rm, m);
    free(m);
    return TINYNV_ERR_OOM;
  }
  *host = m->dma.va; *dev = (tinynv_devptr_t)m->va; *handle = m;
  return TINYNV_OK;
}

tinynv_status_t tinynv_host_free_mapped(tinynv_device_t d, void *handle) {
  if (!handle) return TINYNV_OK;
  if (!d->has_pci) { free(handle); return TINYNV_OK; }
  tinynv_vmap_t *m = handle;
  pthread_mutex_lock(&d->lock);
  // a kernel still reading or writing these pages must finish before they go back (cudaFreeHost synchronises too)
  if (d->booted && !d->torn_down && tinynv_exec_idle(&d->exec)) { pthread_mutex_unlock(&d->lock); return TINYNV_ERR_DRIVER; }
  tinynv_rm_free_buffer(d->torn_down ? NULL : d->rm, m);
  pthread_mutex_unlock(&d->lock);
  free(m);
  return TINYNV_OK;
}

tinynv_status_t tinynv_host_map_on(tinynv_device_t owner, void *handle, tinynv_device_t other, tinynv_devptr_t *dev,
                                   void **other_handle) {
  if (!owner || !other || !handle || !dev || !other_handle) return TINYNV_ERR_INVALID;
  *dev = 0; *other_handle = NULL;
  if (!owner->has_pci) {   // the null device's mapped memory is host memory: its "GPU address" is the pointer itself
    *dev = (tinynv_devptr_t)(uintptr_t)handle;
    return TINYNV_OK;
  }
  tinynv_vmap_t *m = handle;
  if (owner == other) { *dev = (tinynv_devptr_t)m->va; return TINYNV_OK; }
  if (!other->has_pci) return TINYNV_ERR_INVALID;
  if (booted(owner) || booted(other)) return TINYNV_ERR_DRIVER;
  if (!owner->rm || !other->rm) return tinynv_fail("host_map_on: needs the firmware server (TINYNV_FW_SERVER=1)"), TINYNV_ERR_INVALID;
  // the owner's server hands out the buffer's fd again, and the other card's server pins the same pages and maps them
  // into that session. Uncached on the other card: what crosses between cards is flags and exchange buffers, which a
  // copy in that card's L2 would serve stale.
  int fd = -1;
  pthread_mutex_lock(&owner->lock);
  int rc = tinynv_rm_sysmem_export(owner->rm, m, &fd);
  pthread_mutex_unlock(&owner->lock);
  if (rc) return TINYNV_ERR_UNSUPPORTED;
  tinynv_vmap_t *om = calloc(1, sizeof(*om));
  if (!om) { close(fd); return TINYNV_ERR_OOM; }
  pthread_mutex_lock(&other->lock);
  rc = tinynv_rm_sysmem_import(other->rm, fd, m->size, 1, om);
  pthread_mutex_unlock(&other->lock);
  close(fd);
  if (rc || !om->va) { free(om); return TINYNV_ERR_OOM; }
  *dev = (tinynv_devptr_t)om->va; *other_handle = om;
  return TINYNV_OK;
}

// *** virtual memory management (a firmware server with FW_RM_CAP_VMM)
//
// A handle is the tinynv_vmap_t of an allocation made without an address (in_sysmem says which kind); the server keeps
// the physical pages and the page tables, so everything here is one RPC under the card's lock.

int tinynv_vmm_supported(tinynv_device_t d) {
  if (!d) return 0;
  announce(d);
  if (!d->has_pci || booted(d) || !d->rm) return 0;
  return tinynv_rm_has_vmm(d->rm);
}

tinynv_status_t tinynv_vmm_reserve(tinynv_device_t d, size_t size, size_t align, tinynv_devptr_t *va) {
  if (!va || !size) return TINYNV_ERR_INVALID;
  *va = 0;
  if (!tinynv_vmm_supported(d)) return TINYNV_ERR_UNSUPPORTED;
  uint64_t v = 0;
  pthread_mutex_lock(&d->lock);
  int rc = tinynv_rm_va_reserve(d->rm, size, align, &v, NULL);
  pthread_mutex_unlock(&d->lock);
  if (rc || !v) return TINYNV_ERR_OOM;
  *va = (tinynv_devptr_t)v;
  return TINYNV_OK;
}

tinynv_status_t tinynv_vmm_unreserve(tinynv_device_t d, tinynv_devptr_t va) {
  if (!d || !d->has_pci || !d->rm) return TINYNV_ERR_INVALID;
  if (d->torn_down) return TINYNV_OK;   // (the session and its address space are gone already)
  pthread_mutex_lock(&d->lock);
  int rc = tinynv_rm_va_free(d->rm, (uint64_t)va);
  pthread_mutex_unlock(&d->lock);
  return rc ? TINYNV_ERR_INVALID : TINYNV_OK;
}

tinynv_status_t tinynv_vmm_create(tinynv_device_t d, size_t size, int host, void **handle) {
  if (!handle || !size) return TINYNV_ERR_INVALID;
  *handle = NULL;
  if (!tinynv_vmm_supported(d)) return TINYNV_ERR_UNSUPPORTED;
  tinynv_vmap_t *m = calloc(1, sizeof(*m));
  if (!m) return TINYNV_ERR_OOM;
  pthread_mutex_lock(&d->lock);
  // video memory in 2 MiB pieces where it can (PALLOC_RANGES), so a 2 MiB-aligned mapping of it is one entry a piece
  int rc = host ? tinynv_rm_sysmem_alloc(d->rm, size, 0, 0, 0, m)
                : tinynv_rm_vram_alloc(d->rm, size, 2ull << 20, 0, 0, 0, 0, 0, m);
  pthread_mutex_unlock(&d->lock);
  if (rc || !m->rm_handle) {
    free(m);
    return TINYNV_ERR_OOM;
  }
  *handle = m;
  return TINYNV_OK;
}

tinynv_status_t tinynv_vmm_destroy(tinynv_device_t d, void *handle) {
  if (!handle) return TINYNV_OK;
  if (!d || !d->has_pci || !d->rm) return TINYNV_ERR_INVALID;
  tinynv_vmap_t *m = handle;
  int rc = 0;
  pthread_mutex_lock(&d->lock);
  // refused while any of it is mapped: then nothing is freed and the handle stays valid
  if (!d->torn_down) rc = tinynv_rm_vmm_free(d->rm, m);
  pthread_mutex_unlock(&d->lock);
  if (rc) return TINYNV_ERR_INVALID;
  free(m);
  return TINYNV_OK;
}

tinynv_status_t tinynv_vmm_map(tinynv_device_t d, tinynv_devptr_t va, size_t size, void *handle, size_t offset) {
  if (!handle || !size) return TINYNV_ERR_INVALID;
  if (!tinynv_vmm_supported(d)) return TINYNV_ERR_UNSUPPORTED;
  pthread_mutex_lock(&d->lock);
  int rc = tinynv_rm_mem_map(d->rm, (uint64_t)va, size, handle, offset, 0);
  pthread_mutex_unlock(&d->lock);
  return rc ? TINYNV_ERR_INVALID : TINYNV_OK;
}

tinynv_status_t tinynv_vmm_unmap(tinynv_device_t d, tinynv_devptr_t va, size_t size) {
  if (!size) return TINYNV_ERR_INVALID;
  if (!d || !d->has_pci || !d->rm) return TINYNV_ERR_INVALID;
  if (d->torn_down) return TINYNV_OK;
  pthread_mutex_lock(&d->lock);
  // work already queued may still read or write the range: it finishes before the entries go (cudaFree's rule)
  if (d->booted && tinynv_exec_idle(&d->exec)) {
    pthread_mutex_unlock(&d->lock);
    return TINYNV_ERR_DRIVER;
  }
  int rc = tinynv_rm_mem_unmap(d->rm, (uint64_t)va, size);
  pthread_mutex_unlock(&d->lock);
  return rc ? TINYNV_ERR_INVALID : TINYNV_OK;
}

// *** streams, events, launch

tinynv_status_t tinynv_stream_create(tinynv_device_t d, tinynv_stream_t *out) {
  if (!d) return TINYNV_ERR_NODEV;
  tinynv_stream_t s = calloc(1, sizeof(*s));
  if (!s) return TINYNV_ERR_OOM;
  s->dev = d;
  *out = s;
  return TINYNV_OK;
}
tinynv_status_t tinynv_stream_destroy(tinynv_stream_t s) { free(s); return TINYNV_OK; }
// Every batch this driver submits is waited on before the call that made it returns, so by the time anything can ask,
// the work is done. Waiting on the timeline anyway costs one read and keeps this honest if that ever stops being true.
#ifdef __linux__
// Celsius from the card's fixed point: signed, eight fractional bits, so 256ths of a degree.
static double rusd_celsius(int32_t t) { return (double)t / 256.0; }

// A reading counts as present when its timestamp is not the "never written" zero. See tinynv_gsp_sensors_read, which
// leaves a field zeroed when the firmware was mid-write every time it looked - so a caller cannot tell those two apart,
// and should not: both mean do not trust this number.
#define SENSOR_OK(f) ((f).ts != 0)
#endif

int tinynv_device_gsp_free_heap(tinynv_device_t d, uint64_t *out) {
  if (!d || !out) return -1;
  if (!d->has_pci) return -1;
  if (booted(d)) return -1;
  if (d->rm) {
    fw_rm_gsp_info_resp_t gi;
    if (WITH_DLOCK(d, tinynv_rm_gsp_info(d->rm, &gi))) return -1;
    *out = gi.free_heap;
    return 0;
  }
#ifdef __linux__
  return WITH_DLOCK(d, tinynv_gsp_free_heap(&d->gpu, out));
#else
  return -1;
#endif
}

// Where the firmware's write-protected region ACTUALLY sits, read off the chip rather than computed from what we
// asked for. Diagnostic; see test/test_hw_wpr.c for why that difference is the whole point.
int tinynv_device_wpr2_range(tinynv_device_t d, uint64_t *base, uint64_t *limit, uint64_t *vram, uint64_t *managed_end) {
  if (!d || !base || !limit || !vram || !managed_end) return -1;
  if (!d->has_pci) return -1;
  if (booted(d)) return -1;
  if (d->rm) {
    fw_rm_gsp_info_resp_t gi;
    if (WITH_DLOCK(d, tinynv_rm_gsp_info(d->rm, &gi))) return -1;
    *base = gi.wpr2_lo;
    *limit = gi.wpr2_hi ? (gi.wpr2_hi - 0x1000ull) : 0;
    *vram = gi.vram_size;
    *managed_end = gi.managed_end;
    return 0;
  }
#ifdef __linux__
  // VAL is bits 31:4 of each register and the alignment is 12, so the address is the field shifted up by 12.
  uint32_t lo = tinynv_rd32(&d->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
  uint32_t hi = tinynv_rd32(&d->gpu.dev, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
  *base = (uint64_t)(lo >> 4) << 12;
  *limit = (uint64_t)(hi >> 4) << 12;
  *vram = d->gpu.dev.vram_size;
  *managed_end = d->gpu.mm.pa.base + d->gpu.mm.pa.size;
  return 0;
#else
  return -1;
#endif
}

tinynv_status_t tinynv_sensors(tinynv_device_t d, tinynv_sensors_t *out) {
  if (!d || !out) return TINYNV_ERR_INVALID;
  memset(out, 0, sizeof(*out));
  if (!d->has_pci) return TINYNV_ERR_NODEV;
  if (booted(d)) return TINYNV_ERR_DRIVER;

  if (d->rm) {
    fw_rm_sensors_resp_t sr;
    if (WITH_DLOCK(d, tinynv_rm_sensors_read(d->rm, &sr))) return TINYNV_ERR_DRIVER;
    if ((out->gpu_temp_ok = (sr.valid_mask & FW_RM_SENS_GPU_TEMP) != 0))
      out->gpu_temp_c = (double)sr.gpu_temp_mc / 1000.0;
    if ((out->mem_temp_ok = (sr.valid_mask & FW_RM_SENS_MEM_TEMP) != 0))
      out->mem_temp_c = (double)sr.mem_temp_mc / 1000.0;
    if ((out->power_ok = (sr.valid_mask & FW_RM_SENS_POWER) != 0)) {
      out->gpu_power_mw = sr.gpu_power_mw;
      out->mem_power_mw = sr.mem_power_mw;
    }
    if ((out->limit_ok = (sr.valid_mask & FW_RM_SENS_POWER_LIMIT) != 0))
      out->power_limit_mw = sr.power_limit_mw;
    if ((out->clock_ok = (sr.valid_mask & FW_RM_SENS_CLOCKS) != 0)) {
      out->graphics_mhz = sr.graphics_mhz;
      out->memory_mhz = sr.memory_mhz;
      out->video_mhz = sr.video_mhz;
      out->sm_mhz = sr.sm_mhz;
    }
    if ((out->util_ok = (sr.valid_mask & FW_RM_SENS_UTIL) != 0)) {
      out->gpu_busy_pct = sr.gpu_busy_pct;
      out->mem_busy_pct = sr.mem_busy_pct;
    }
    if ((out->pstate_ok = (sr.valid_mask & FW_RM_SENS_PSTATE) != 0))
      out->pstate = sr.pstate;
    if ((out->throttle_ok = (sr.valid_mask & FW_RM_SENS_THROTTLE) != 0))
      out->throttle = sr.throttle_mask;
    return TINYNV_OK;
  }

#ifdef __linux__
  tinynv_rusd_t r;
  if (WITH_DLOCK(d, tinynv_gsp_sensors_read(&d->gpu, &r))) return TINYNV_ERR_DRIVER;

  if ((out->gpu_temp_ok = SENSOR_OK(r.temperatures[0]))) out->gpu_temp_c = rusd_celsius(r.temperatures[0].temperature);
  if ((out->mem_temp_ok = SENSOR_OK(r.temperatures[1]))) out->mem_temp_c = rusd_celsius(r.temperatures[1].temperature);
  if ((out->power_ok = SENSOR_OK(r.avgPowerUsage))) {
    out->gpu_power_mw = r.avgPowerUsage.averageGpuPower;
    out->mem_power_mw = r.avgPowerUsage.averageMemoryPower;
  }
  if ((out->limit_ok = SENSOR_OK(r.powerLimitGpu))) out->power_limit_mw = r.powerLimitGpu.enforcedmW;
  if ((out->clock_ok = SENSOR_OK(r.clkPublicDomainInfos))) {
    out->graphics_mhz = r.clkPublicDomainInfos.targetClkMHz[0];
    out->memory_mhz = r.clkPublicDomainInfos.targetClkMHz[1];
    out->video_mhz = r.clkPublicDomainInfos.targetClkMHz[2];
    out->sm_mhz = r.clkPublicDomainInfos.targetClkMHz[3];
  }
  if ((out->util_ok = SENSOR_OK(r.perfDevUtil))) {
    out->gpu_busy_pct = r.perfDevUtil.gpuPercentBusy;
    out->mem_busy_pct = r.perfDevUtil.memoryPercentBusy;
  }
  if ((out->pstate_ok = SENSOR_OK(r.perfCurrentPstate))) out->pstate = r.perfCurrentPstate.currentPstate;
  if ((out->throttle_ok = SENSOR_OK(r.clkThrottleReason))) out->throttle = r.clkThrottleReason.reasonMask;
  return TINYNV_OK;
#else
  return TINYNV_ERR_DRIVER;
#endif
}

int tinynv_throttle_str(unsigned mask, const char **out, int max) {
  // Bit order and meanings from RUSD_CLK_THROTTLE_REASON_* in the pinned tree. Worth having as words rather than a
  // number, because "why is it slow" is the question these readings exist to answer, and a bitmask does not answer it.
  static const char *const names[] = {
    "idle", "application clock setting", "power cap", "hardware slowdown", "sync boost",
    "thermal (software)", "thermal (hardware)", "power brake", "display clock setting",
  };
  int n = 0;
  for (unsigned i = 0; i < sizeof(names) / sizeof(*names) && n < max; i++)
    if (mask & (1u << i)) out[n++] = names[i];
  return n;
}

// Publishing, and why it exists at all.
//
// The broker accepts ONE client at a time - listen(fd, 1), one connection served to completion - so a separate tool
// cannot open the card while a model is running, which is exactly when you want to know the temperature. Worse, it
// would sit in the backlog holding the only slot. So the process that holds the card writes what it sees, and the tool
// reads that. Plain text, because then it is useful with cat and needs no tool at all.
//
// Written by rename, which is atomic, so a reader never sees half a file. Driven from the synchronisation points the
// host is already waiting at, rate limited, so the cost on a decode is one clock read per sync - about 25 ns against a
// sync that costs tens of microseconds. TINYNV_SENSOR_FILE moves it; TINYNV_SENSOR_FILE= (empty) turns it off.
// Whether the firmware ever agreed to keep the block fresh. Cheap, and asked before anything else, because this runs
// from every synchronisation and a card that refused sensors should pay nothing at all for them.
static int tinynv_device_sensors_armed(tinynv_device_t d) {
  if (d->rm) return d->booted && !d->sensors_off;
#ifdef __linux__
  return d->has_pci && d->booted && d->gpu.gsp.rusd_armed;
#else
  return 0;
#endif
}

static void publish_sensors(tinynv_device_t d) {
  // Every static here is reached from whatever thread happened to synchronise, and llama.cpp has several. The rate
  // limit was a plain double read and written without synchronisation, which is a data race and therefore undefined
  // behaviour, not merely a sloppy timer - and this path is under suspicion for corrupting another library's memory, so
  // guessing that a race here is harmless is exactly the move not to make. One thread publishes at a time and the
  // winner is decided by an atomic exchange rather than by luck.
  static _Atomic double last;
  static _Atomic int busy;
  static int off = -1;
  if (off < 0) { const char *e = getenv("TINYNV_SENSOR_FILE"); off = (e && !*e); }
  if (off) return;
  // TINYNV_SENSORS=0 has to turn this off too, and it did not.
  //
  // This is the whole explanation for the one result that looked anomalous in A's data: at 911e68e, op-verify crashed
  // once in three WITH TINYNV_SENSORS=0, which made no sense if the knob disabled the feature. It did not. It gated
  // ARMING, while this function ran from every synchronisation regardless, did its clock read and its statics, called
  // in, and only then found nothing armed. So the knob named a thing it did not control, and anybody switching it off
  // to test a hypothesis - which is exactly what it was for - was testing the wrong thing.
  if (!d || !tinynv_device_sensors_armed(d)) return;
  struct timeval tv;
  gettimeofday(&tv, NULL);
  double now = (double)tv.tv_sec + tv.tv_usec / 1e6;   // wall clock: a reader in another process compares it
  if (now - atomic_load(&last) < 0.25) return;
  int expected = 0;
  if (!atomic_compare_exchange_strong(&busy, &expected, 1)) return;   // somebody else is already writing it
  atomic_store(&last, now);

  tinynv_sensors_t s;
  if (tinynv_sensors(d, &s) != TINYNV_OK) { atomic_store(&busy, 0); return; }

  const char *path = getenv("TINYNV_SENSOR_FILE");
  char fixed[512], tmp[540];
  if (!path || !*path) {
    const char *dir = getenv("TMPDIR");
    snprintf(fixed, sizeof(fixed), "%stinynv-sensors", dir && *dir ? dir : "/tmp/");
    path = fixed;
  }
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *f = fopen(tmp, "w");
  if (!f) { atomic_store(&busy, 0); return; }
  fprintf(f, "time %.3f\npid %d\n", now, (int)getpid());
  if (s.gpu_temp_ok) fprintf(f, "gpu_temp_c %.1f\n", s.gpu_temp_c);
  if (s.mem_temp_ok) fprintf(f, "mem_temp_c %.1f\n", s.mem_temp_c);
  if (s.power_ok) fprintf(f, "gpu_power_w %.1f\nmem_power_w %.1f\n", s.gpu_power_mw / 1000.0, s.mem_power_mw / 1000.0);
  if (s.limit_ok) fprintf(f, "power_limit_w %.1f\n", s.power_limit_mw / 1000.0);
  if (s.clock_ok) fprintf(f, "graphics_mhz %u\nmemory_mhz %u\nsm_mhz %u\n", s.graphics_mhz, s.memory_mhz, s.sm_mhz);
  if (s.util_ok) fprintf(f, "gpu_busy_pct %u\nmem_busy_pct %u\n", s.gpu_busy_pct, s.mem_busy_pct);
  if (s.pstate_ok) fprintf(f, "pstate %u\n", s.pstate);
  if (s.throttle_ok) {
    const char *why[9];
    int n = tinynv_throttle_str(s.throttle, why, 9);
    fprintf(f, "throttle %s", n ? "" : "none");
    for (int i = 0; i < n; i++) fprintf(f, "%s%s", i ? ", " : "", why[i]);
    fprintf(f, "\n");
  }
  fclose(f);
  if (rename(tmp, path)) unlink(tmp);
  atomic_store(&busy, 0);
}

// See tinynv.h. Zero means a caller that wants its own host buffer back need only flush; non-zero means something
// outstanding has to finish first.
int tinynv_stream_needs_wait(tinynv_stream_t s) {
  if (!ON_GPU(s)) return 0;
  if (booted(s->dev)) return 1;   // cannot answer, so answer the safe way
  return WITH_DLOCK(s->dev, tinynv_exec_needs_wait(&s->dev->exec));
}

tinynv_status_t tinynv_stream_flush(tinynv_stream_t s) {
  if (!ON_GPU(s)) return TINYNV_OK;
  NEED_GPU(s);
  // Published from here as well as from the waiting sync, since 2026-09-19: a decode's synchronisations are answered
  // without a wait (the shim flushes and returns when nothing outstanding needs the engine - 15,431 of 15,431 in a
  // tg256 run), so with the publisher only on the waiting path every reading of clocks, power and busy this driver
  // had ever produced was from an idle moment between steps. Antonio's ear caught it: the fans never spin up under a
  // model. The rate limit inside publish_sensors (four a second) bounds the cost to one read of the firmware's own
  // utilisation block; it is not a control call.
  publish_sensors(s->dev);
  return WITH_DLOCK(s->dev, tinynv_exec_flush(&s->dev->exec)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
}

tinynv_status_t tinynv_stream_sync(tinynv_stream_t s) {
  if (!ON_GPU(s)) return TINYNV_OK;
  NEED_GPU(s);
  publish_sensors(s->dev);
  // exec_idle, not a bare wait on the timeline: launches may be built and not yet handed over, and those carry timeline
  // values nothing has been told to release. Waiting on one without flushing first waits out the whole timeout.
  if (WITH_DLOCK(s->dev, tinynv_exec_idle(&s->dev->exec))) return TINYNV_ERR_DRIVER;
  // The engine is idle now and the host is about to go away and think. TINYNV_KEEPALIVE: keep it scheduled meanwhile.
  if (s->dev->exec.keepalive && s->dev->keepalive_kernel && !s->dev->torn_down) keepalive_launch(s);
  return TINYNV_OK;
}

tinynv_status_t tinynv_event_create(tinynv_device_t d, tinynv_event_t *out) {
  if (!d) return TINYNV_ERR_NODEV;
  tinynv_event_t e = calloc(1, sizeof(*e));
  if (!e) return TINYNV_ERR_OOM;
  e->dev = d;
  *out = e;
  return TINYNV_OK;
}
static int event_flush(void) {
  static int on = -1;
  if (on < 0) { const char *v = getenv("TINYNV_EVENT_FLUSH"); on = v && *v == '1'; }
  return on;
}
// Hand over the chain a lazily recorded event's value is still in, so a wait or a poll for it can be answered. Under
// the event's card lock. A value above the timeline is one nothing has asked the engine for yet.
static int event_due(tinynv_event_t e) {
  tinynv_exec_t *ex = &e->dev->exec;
  return e->value > ex->timeline && ex->nchain ? tinynv_exec_flush(ex) : 0;
}
tinynv_status_t tinynv_event_record(tinynv_event_t e, tinynv_stream_t s) {
  if (!e || !s) return TINYNV_ERR_INVALID;
  // The value the engine will have released once everything submitted so far is done. On the null device there is no
  // engine and the submission count is all there is to remember.
  //
  // Recording has to hand over any chain still being built first. An event names a point in the stream, and a launch
  // that has been built but not submitted is already behind that point as far as the caller is concerned - but its
  // timeline value will not be released until something hands it over, so an event recorded without flushing names a
  // value that may never arrive.
  //
  // LAZILY, SINCE 2026-12-07: the chain's value without handing the chain over. Each launch reserves its timeline value
  // as it joins the chain and the chain's tail releases the last one, so ex->reserved is the value a flush here would
  // have produced - the same number, only not yet on the ring. Flushing cut QEngine's decode chains into ~245 pieces a
  // token at ~15 us each. The value is handed over by the next flush, whatever causes it, and the two calls below that
  // wait on or poll an event flush first if it has not been (event_due). A cudaStreamWaitEvent needs neither: the
  // queue orders it. With no chain pending, nothing changes. TINYNV_EVENT_FLUSH=1 restores the flush here.
  if (s->dev->has_pci && s->dev->booted) {
    tinynv_exec_t *ex = &s->dev->exec;
    pthread_mutex_lock(&s->dev->lock);
    int rc = 0;
    if (ex->sync || event_flush()) { rc = tinynv_exec_flush(ex); e->value = ex->timeline; }
    else e->value = ex->nchain ? ex->reserved : ex->timeline;
    pthread_mutex_unlock(&s->dev->lock);
    if (rc) return TINYNV_ERR_DRIVER;
  } else {
    e->value = s->submitted;
  }
  return TINYNV_OK;
}
tinynv_status_t tinynv_event_sync(tinynv_event_t e) {
  if (!e || !e->dev->has_pci || !e->dev->booted) return TINYNV_OK;
  return WITH_DLOCK(e->dev, event_due(e) || tinynv_exec_wait(&e->dev->exec, e->value, 30.0)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
}
// Whether tinynv_event_sync would return at once, without waiting. The answer is tinynv_exec_reached - the predicate the
// wait itself exits on - so "complete" cannot be said of work the engine has not retired. A caching allocator polls
// this to decide when a block freed on one stream may be reused, and a wrong 1 hands out memory a kernel still writes.
tinynv_status_t tinynv_event_query(tinynv_event_t e, int *complete) {
  if (!e || !complete) return TINYNV_ERR_INVALID;
  if (!e->dev->has_pci || !e->dev->booted || !e->value) { *complete = 1; return TINYNV_OK; }
  int r = WITH_DLOCK(e->dev, event_due(e) ? -1 : tinynv_exec_reached(&e->dev->exec, e->value));
  if (r < 0) return TINYNV_ERR_DRIVER;
  *complete = r;
  return TINYNV_OK;
}
tinynv_status_t tinynv_event_destroy(tinynv_event_t e) {
  if (!e) return TINYNV_ERR_INVALID;
  free(e);                 // an event is a remembered timeline value: there is nothing on the device to release
  return TINYNV_OK;
}
tinynv_status_t tinynv_event_elapsed(float *ms, tinynv_event_t start, tinynv_event_t end) {
  if (!ms || !start || !end) return TINYNV_ERR_INVALID;
  return tinynv_fail("event elapsed time is not recorded by this driver: an event is a timeline value, and no timestamp "
                     "is taken at the point it names, so there is nothing true to subtract"),
         TINYNV_ERR_INVALID;
}
tinynv_status_t tinynv_mem_info(tinynv_device_t d, uint64_t *free_bytes, uint64_t *total_bytes) {
  if (!d || !free_bytes || !total_bytes) return TINYNV_ERR_INVALID;
  if (!d->has_pci)
    return tinynv_fail("the null device has no memory allocator to report free memory from"), TINYNV_ERR_NODEV;
  if (booted(d)) return TINYNV_ERR_DRIVER;
  if (d->rm) {
    fw_rm_mem_info_resp_t mi;
    if (WITH_DLOCK(d, tinynv_rm_mem_info(d->rm, &mi))) return TINYNV_ERR_DRIVER;
    *total_bytes = mi.pa_total;
    *free_bytes = mi.pa_free;
    return TINYNV_OK;
  }
#ifdef __linux__
  pthread_mutex_lock(&d->lock);
  uint64_t total = tinynv_tlsf_size(d->gpu.mm.pa.alloc), used = tinynv_tlsf_used(d->gpu.mm.pa.alloc);
  pthread_mutex_unlock(&d->lock);
  *total_bytes = total;
  *free_bytes = used < total ? total - used : 0;
  return TINYNV_OK;
#else
  return TINYNV_ERR_DRIVER;
#endif
}
// Wait until the work an event was recorded after has finished.
//
// ggml's scheduler calls this on every llama.cpp run, not only across several GPUs: token embeddings live on the CPU
// backend, so every graph has cross-backend copies with an event recorded on one side and waited on the other. Refusing
// here aborts the run before it starts, which is why this is a real wait rather than the error it used to be.
//
// THE QUEUE ALREADY ORDERS IT, SO THE HOST DOES NOT WAIT (2026-12-07). This used to spin here until the engine reached
// the event's value, on the grounds that the queue was in order and every batch was waited on anyway. Asynchronous
// submission made that a full drain: the engine ran dry and idled while the host queued what came next. QEngine records
// and waits about 240 events a decode token across its streams, which held it near 10 ms a token against 5 on Linux.
//
// The semaphore acquire this comment once said a second queue would need is now in every batch (exec.c,
// batch_begin): a compute batch acquires the compute work before it, and a switch between the compute and copy
// queues acquires the other queue's last value. Every stream is submitted to those two queues in call order. So work
// submitted after this call already runs after everything submitted before it, including an event's work still in the
// chain being built (tinynv_event_record no longer hands it over). cudaStreamWaitEvent never blocks the host in CUDA.
//
// The host still waits in synchronous mode, for an event of another device or from before a timeline rebase, and
// under TINYNV_HOST_EVENT_WAIT=1, which restores the old drain for comparison; each hands the event's chain over first.
static int host_event_wait(void) {
  static int on = -1;
  if (on < 0) { const char *v = getenv("TINYNV_HOST_EVENT_WAIT"); on = v && *v == '1'; }
  return on;
}
tinynv_status_t tinynv_stream_wait_event(tinynv_stream_t s, tinynv_event_t e) {
  if (!ON_GPU(s) || !e) return TINYNV_OK;
  NEED_GPU(s);
  if (e->dev == s->dev && !host_event_wait()) {
    pthread_mutex_lock(&s->dev->lock);
    // reserved, not timeline: a lazily recorded value may still be in the chain being built, ahead of all that follows
    int ordered = !s->dev->exec.sync && e->value <= s->dev->exec.reserved;
    pthread_mutex_unlock(&s->dev->lock);
    if (ordered) return TINYNV_OK;
  }
  // An event of ANOTHER card is a value on that card's timeline, so it is that card's engine the host waits for (this
  // waited on the stream's own card, which only ever had one). The host blocks until it is reached: no card here can
  // wait on another card's semaphore, and the work queued on this stream after the call then follows it.
  tinynv_device_t ed = e->dev;
  if (!ed->has_pci || !ed->booted) return TINYNV_OK;
  return WITH_DLOCK(ed, event_due(e) || tinynv_exec_wait(&ed->exec, e->value, 30.0)) ? TINYNV_ERR_DRIVER : TINYNV_OK;
}

tinynv_status_t tinynv_launch(tinynv_stream_t s, tinynv_kernel_t k, unsigned gx, unsigned gy, unsigned gz,
                              unsigned bx, unsigned by, unsigned bz, unsigned dyn_smem, const void *params, size_t params_len) {
  if (!k || !s) return TINYNV_ERR_INVALID;
  const tinynv_kernel_desc_t *d = k->desc;
  if (params_len > d->param_size)
    return tinynv_fail("launch %s: %zu bytes of parameters, the cubin declares %u", d->name, params_len, d->param_size), TINYNV_ERR_INVALID;
  // the cubin's own __launch_bounds__ when it declares one, else the hardware ceiling: a 256-bound kernel run at 512
  // faults - AND capped by the kernel's registers, which the hardware does not refuse but never schedules
  // (tinynv_kernel_thread_limit, NVIDIA's occupancy rule). The refusal says which of the two set the limit.
  unsigned threads = bx * by * bz, bound = tinynv_kernel_thread_limit(d);
  if (threads > bound) {
    unsigned declared = d->max_threads ? d->max_threads : 1024;
    // THE REASON COMES BEFORE THE NAME. A CUTLASS kernel's mangled name runs past 1800 characters and the error
    // buffer does not, so a message that led with the name lost everything after it - including why.
    if (bound < declared)
      return tinynv_fail("launch refused: %u threads per block, but %u registers per thread allow at most %u (NVIDIA's "
                         "occupancy rule; %s %u) - kernel %s", threads, d->regs, bound,
                         d->max_threads ? "its __launch_bounds__ says" : "it declares no bound, the ceiling is", declared,
                         d->name),
             TINYNV_ERR_LAUNCH;
    return tinynv_fail("launch refused: %u threads per block, the kernel allows %u - kernel %s", threads, bound, d->name),
           TINYNV_ERR_LAUNCH;
  }
  s->submitted++;
  if (s->dev->has_pci) {
    if (!s->dev->booted) NEED_GPU(s);   // the boot check takes the lock; once booted, a flag says so
    tinynv_device_t dev = s->dev;
    const int di = dev->index;
    pthread_mutex_lock(&dev->lock);
    // The module's image goes across once per card, on the first launch out of it there rather than at load: a ggml
    // cubin is megabytes of code and a run touches a fraction of it, so loading a module should not be a transfer.
    if (!k->mod->is_loaded[di]) {
      if (tinynv_exec_load(&dev->exec, &k->mod->cubin, d->name, &k->mod->loaded[di])) {
        pthread_mutex_unlock(&dev->lock);
        return TINYNV_ERR_DRIVER;
      }
      k->mod->is_loaded[di] = 1;
    }
    // and this kernel's own offsets into it, which the first kernel already has from the upload. The same for every
    // card, worked out once: two cards' threads may arrive together, under different card locks, so it has its own.
    if (!__atomic_load_n(&k->has_layout, __ATOMIC_ACQUIRE)) {
      static pthread_mutex_t layout_lock = PTHREAD_MUTEX_INITIALIZER;
      pthread_mutex_lock(&layout_lock);
      int bad = !k->has_layout && tinynv_cubin_image(&k->mod->cubin, d->name, 0, &k->layout);
      if (!bad) __atomic_store_n(&k->has_layout, 1, __ATOMIC_RELEASE);
      pthread_mutex_unlock(&layout_lock);
      if (bad) {
        pthread_mutex_unlock(&dev->lock);
        return TINYNV_ERR_DRIVER;
      }
    }
    tinynv_exec_module_t m = k->mod->loaded[di];
    m.layout = k->layout;
    uint32_t grid[3] = {gx, gy, gz}, block[3] = {bx, by, bz};
    int rc = tinynv_exec_run(&dev->exec, &m, d, grid, block, dyn_smem, params, params_len);
    pthread_mutex_unlock(&dev->lock);
    return rc ? TINYNV_ERR_LAUNCH : TINYNV_OK;
  }

  announce(s->dev);
  fprintf(stderr, "tinynv: would launch %s sm_%u grid=(%u,%u,%u) block=(%u,%u,%u) smem=%u regs=%u, %zu bytes of parameters at c[0][%#x]\n",
          d->name, k->mod->cubin.sm_arch, gx, gy, gz, bx, by, bz, dyn_smem, d->regs, params_len, d->param_base);
  return TINYNV_OK;
}

const char *tinynv_status_str(tinynv_status_t s) {
  switch (s) {
    case TINYNV_OK: return "ok";
    case TINYNV_ERR_NODEV: return "no such device";
    case TINYNV_ERR_OOM: return "out of memory";
    case TINYNV_ERR_LAUNCH: return "bad launch";
    case TINYNV_ERR_INVALID: return "invalid argument";
    case TINYNV_ERR_DRIVER: return "the driver could not do it: tinynv_last_error() says what went wrong";
    case TINYNV_ERR_UNSUPPORTED: return "not supported here";
  }
  return "unknown";
}
