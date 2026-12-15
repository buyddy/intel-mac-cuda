/*
 * Wire protocol for tinygpu-fw-server ("TNRM" v1/v2).
 *
 * Single source of truth for the TNRM wire protocol, shared between
 * tinygpu-fw-server, client probes, status tools, and libtinynv's rm_client.
 * Firmware-version-independent: no raw RM handles, RM status codes, GSP RPC
 * function numbers, or firmware-pinned struct blobs cross this boundary.
 */
#ifndef FW_PROTO_H
#define FW_PROTO_H

#include <stdint.h>

#define FW_RM_MAGIC         0x4D524E54u /* "TNRM" little-endian */
#define FW_RM_PROTO_MIN_VER 1u
#define FW_RM_PROTO_VER_1   1u
#define FW_RM_PROTO_VER     2u
#define FW_RM_DEFAULT_SOCK  "/tmp/tinygpu-fw.sock"
#define FW_RM_MAX_PAYLOAD   (16u << 20)

/* Request flags */
#define FW_RM_FLAG_POSTED  (1u << 0)

/* RM_CMD_HELLO capability bits */
#define FW_RM_CAP_SYSMEM_CMD      (1ull << 0)
#define FW_RM_CAP_SYSMEM_GPFIFO   (1ull << 1)
#define FW_RM_CAP_SYSMEM_USERD    (1ull << 2)
#define FW_RM_CAP_DIRECT_DOORBELL (1ull << 3)
#define FW_RM_CAP_POWER_TEXT      (1ull << 4) /* RM_CMD_POWER_GET returns fw_rm_power_get_resp_t */
#define FW_RM_CAP_MULTI_CLIENT    (1ull << 5) /* concurrent compute sessions are enabled */
#define FW_RM_CAP_POWER_LIMIT     (1ull << 6) /* RM_CMD_POWER_SET/GET accept the watt-limit selectors */
#define FW_RM_CAP_SYSMEM_IMPORT   (1ull << 7) /* RM_CMD_SYSMEM_EXPORT / RM_CMD_SYSMEM_IMPORT share host buffers between cards */
#define FW_RM_CAP_VMM             (1ull << 8) /* RM_CMD_VA_RESERVE / VA_FREE / MEM_MAP / MEM_UNMAP (CUDA's cuMem* model) */

/* Only the monitor socket advertises this optional request. No change to the HELLO layout. */
#define FW_RM_CAP_CLIENTS         (1ull << 9)
#define FW_RM_MAX_CLIENTS         8u

typedef struct {
  uint32_t pid;
  uint32_t reserved;
  uint64_t vram_bytes; /* physical client allocations, including BAR-visible VRAM */
} fw_rm_client_info_t;
_Static_assert(sizeof(fw_rm_client_info_t) == 16, "fw_rm_client_info_t size");

/* RM_CMD_VRAM_ALLOC flags */
#define FW_RM_VRAM_CONTIG   (1ull << 0)
#define FW_RM_VRAM_CPU_VIS  (1ull << 1)
#define FW_RM_VRAM_UNCACHED (1ull << 2)
#define FW_RM_VRAM_ZERO     (1ull << 3)
#define FW_RM_VRAM_MAP_VA   (1ull << 4)

/* RM_CMD_SYSMEM_ALLOC flags */
#define FW_RM_SYSMEM_MAP_GPU  (1ull << 0)
#define FW_RM_SYSMEM_UNCACHED (1ull << 1)
#define FW_RM_SYSMEM_ZERO     (1ull << 2)

/* RM_CMD_CHANNEL_OPEN flags */
#define FW_RM_CHAN_SPLIT_CTXSHARE (1ull << 0)
#define FW_RM_CHAN_CE_GROUP       (1ull << 1)

/* OS- and firmware-independent TNRM wire error codes (fw_rm_resp_t.status). */
enum {
  FW_RM_OK              =  0,
  FW_RM_ERR_PROTO       = -1,   /* bad magic, unsupported protocol version, framing error */
  FW_RM_ERR_INVALID     = -2,   /* invalid argument or unexpected call order */
  FW_RM_ERR_NOMEM       = -3,   /* out of VRAM, GPU VA, sysmem, page tables, or DMA slots */
  FW_RM_ERR_NOENT       = -4,   /* unknown resource handle or no open channel */
  FW_RM_ERR_BUSY        = -5,   /* resource already active or session busy */
  FW_RM_ERR_ACCESS      = -6,   /* permission/capability violation */
  FW_RM_ERR_IO          = -7,   /* device/driver failure or wedged MMU/RM state */
  FW_RM_ERR_UNSUPPORTED = -8,   /* unknown command or unsupported operation/feature */
  FW_RM_ERR_NOBUFS      = -9,   /* response payload exceeds caller buffer */
  FW_RM_ERR_NODATA      = -10,  /* requested telemetry/sensor data unavailable */
  FW_RM_ERR_OVERFLOW    = -11,  /* address or size exceeds hardware/ABI limits */
  FW_RM_ERR_TIMEOUT     = -12,  /* timed out waiting for device/driver */
  FW_RM_ERR_STATE       = -13,  /* invalid driver/resource state */
};

enum {
  RM_CMD_HELLO         = 0x01,
  RM_CMD_BYE           = 0x02,
  RM_CMD_VRAM_ALLOC    = 0x10,
  RM_CMD_VRAM_FREE     = 0x11,
  RM_CMD_SYSMEM_ALLOC  = 0x12,
  RM_CMD_SYSMEM_FREE   = 0x13,
  RM_CMD_MEM_INFO      = 0x14,
  /* Map host memory another card's server allocated (its RM_CMD_SYSMEM_ALLOC fd, sent with SCM_RIGHTS on this
   * request) into this session's GPU address space. a0 = size, a1 = FW_RM_SYSMEM_UNCACHED or 0. The reply is a
   * fw_rm_sysmem_alloc_resp_t; no fd comes back. RM_CMD_SYSMEM_FREE releases it. The buffer's bytes are never
   * touched, so it may be in use on its own card meanwhile. */
  RM_CMD_SYSMEM_IMPORT = 0x15,
  /* Send the fd of one of this session's RM_CMD_SYSMEM_ALLOC buffers again (a0 = handle), for an import on another
   * card. The reply carries the fd with SCM_RIGHTS and r0 = the buffer's size. */
  RM_CMD_SYSMEM_EXPORT = 0x16,
  /* Virtual memory management (FW_RM_CAP_VMM): physical memory and the addresses it is seen at are separate, as in
   * CUDA's cuMemCreate / cuMemAddressReserve / cuMemMap. The physical side is an RM_CMD_VRAM_ALLOC without
   * FW_RM_VRAM_MAP_VA or an RM_CMD_SYSMEM_ALLOC without FW_RM_SYSMEM_MAP_GPU; such a handle has no address until it
   * is mapped here, and its FREE is refused (FW_RM_ERR_BUSY) while any of it is mapped.
   *
   * VA_RESERVE: a0 = size, a1 = alignment (0: 2 MiB), a2 = 0. r0 = the address. Nothing is mapped in it yet.
   * VA_FREE:    a0 = an address VA_RESERVE returned. Refused (FW_RM_ERR_BUSY) while anything is mapped in it.
   * MEM_MAP:    payload fw_rm_mem_map_req_t: [offset, offset + size) of a handle at [va, va + size), inside one
   *             reservation and over nothing mapped. Returns once the MMU has dropped what it had cached there.
   * MEM_UNMAP:  a0 = va, a1 = size: whole MEM_MAP mappings of one reservation, every one inside the range. Returns
   *             once the MMU invalidate has completed; the caller makes sure no work still uses the range. */
  RM_CMD_VA_RESERVE    = 0x17,
  RM_CMD_VA_FREE       = 0x18,
  RM_CMD_MEM_MAP       = 0x19,
  RM_CMD_MEM_UNMAP     = 0x1a,
  RM_CMD_CHANNEL_OPEN  = 0x20,
  RM_CMD_CHANNEL_CLOSE = 0x21,
  RM_CMD_SUBMIT_KICK   = 0x30,
  RM_CMD_POLL_FAULTS   = 0x40,
  RM_CMD_SENSORS_READ  = 0x41,
  RM_CMD_GSP_INFO      = 0x42, /* optional GSP-backend diagnostic info */
  RM_CMD_POWER_GET     = 0x43, /* query power/thermal/clocks and active power mode */
  RM_CMD_POWER_SET     = 0x44, /* set power mode or watt limit (a2 = FW_RM_POWER_SET_*) */
  RM_CMD_CLIENTS       = 0x45, /* monitor only: zero or more fw_rm_client_info_t for this user */
  RM_CMD_VRAM_WRITE    = 0x50,
};

/* RM_CMD_POWER_SET modes (a2 = FW_RM_POWER_SET_MODE, a0 = mode, a1 = 0). */
enum {
  FW_RM_POWER_MODE_DEFAULT = 0,
  FW_RM_POWER_MODE_LIMIT   = 1,
  FW_RM_POWER_MODE_LOCK    = 2,
};

/* RM_CMD_POWER_GET request a0 selector (for v1 clients; v2+ always returns fw_rm_power_get_resp_t). */
#define FW_RM_POWER_GET_LEGACY 0u
#define FW_RM_POWER_GET_EXT    1u
#define FW_RM_POWER_GET_LIMITS 2u /* returns fw_rm_power_limits_resp_t (servers with FW_RM_CAP_POWER_LIMIT) */

/* RM_CMD_POWER_SET a2 selector. Responses: MODE r0/r1 = read-back modes; LIMIT r0 = requested mW
 * (0 = default), r1 = default mW. */
#define FW_RM_POWER_SET_MODE  0u /* a0 = FW_RM_POWER_MODE_*, a1 = 0 */
#define FW_RM_POWER_SET_LIMIT 1u /* a0 = 0, a1 = board power limit in milliwatts, 0 restores the default */

/* fw_rm_power_limits_resp_t.flags bits */
#define FW_RM_POWER_LIMIT_FLAG_RANGE_VALID   (1u << 0) /* min_mw / default_mw / max_mw were read from firmware */
#define FW_RM_POWER_LIMIT_FLAG_ENFORCED_VALID (1u << 1) /* enforced_mw is a live firmware reading */

/* fw_rm_power_get_resp_t.flags bits */
#define FW_RM_POWER_FLAG_READBACK_VALID (1u << 0) /* firmware GET_CONTROL read-back succeeded */
#define FW_RM_POWER_FLAG_CONFIRMED      (1u << 1) /* firmware read-back confirms requested mode */
#define FW_RM_POWER_FLAG_STATUS_VALID   (1u << 2) /* firmware GET_STATUS output is valid */

/* Abstract asynchronous event kinds reported by RM_CMD_POLL_FAULTS. */
enum {
  FW_RM_EVENT_NONE      = 0,
  FW_RM_EVENT_MMU_FAULT = 1,
  FW_RM_EVENT_ERROR_LOG = 2,
  FW_RM_EVENT_OTHER     = 3,
};

/* Abstract MMU fault types (mapped server-side from hardware/firmware codes). */
enum {
  FW_RM_FAULT_TYPE_UNKNOWN              = 0,
  FW_RM_FAULT_TYPE_PDE                  = 1,
  FW_RM_FAULT_TYPE_PDE_SIZE             = 2,
  FW_RM_FAULT_TYPE_PTE                  = 3,
  FW_RM_FAULT_TYPE_VA_LIMIT_VIOLATION   = 4,
  FW_RM_FAULT_TYPE_UNBOUND_INST_BLOCK   = 5,
  FW_RM_FAULT_TYPE_PRIV_VIOLATION       = 6,
  FW_RM_FAULT_TYPE_RO_VIOLATION         = 7,
  FW_RM_FAULT_TYPE_WO_VIOLATION         = 8,
  FW_RM_FAULT_TYPE_PITCH_MASK_VIOLATION = 9,
  FW_RM_FAULT_TYPE_WORK_CREATION        = 10,
  FW_RM_FAULT_TYPE_UNSUPPORTED_APERTURE = 11,
  FW_RM_FAULT_TYPE_CC_VIOLATION         = 12,
  FW_RM_FAULT_TYPE_UNSUPPORTED_KIND     = 13,
  FW_RM_FAULT_TYPE_REGION_VIOLATION     = 14,
  FW_RM_FAULT_TYPE_POISONED             = 15,
  FW_RM_FAULT_TYPE_ATOMIC_VIOLATION     = 16,
};

/* Abstract MMU fault access kinds. */
enum {
  FW_RM_FAULT_ACCESS_UNKNOWN       = 0,
  FW_RM_FAULT_ACCESS_READ          = 1,
  FW_RM_FAULT_ACCESS_WRITE         = 2,
  FW_RM_FAULT_ACCESS_ATOMIC        = 3,
  FW_RM_FAULT_ACCESS_PREFETCH      = 4,
  FW_RM_FAULT_ACCESS_ATOMIC_WEAK   = 5,
  FW_RM_FAULT_ACCESS_PHYS_READ     = 6,
  FW_RM_FAULT_ACCESS_PHYS_WRITE    = 7,
  FW_RM_FAULT_ACCESS_PHYS_ATOMIC   = 8,
  FW_RM_FAULT_ACCESS_PHYS_PREFETCH = 9,
};

/* RM_CMD_SENSORS_READ valid_mask bits */
#define FW_RM_SENS_GPU_TEMP    (1u << 0)
#define FW_RM_SENS_MEM_TEMP    (1u << 1)
#define FW_RM_SENS_POWER       (1u << 2)
#define FW_RM_SENS_POWER_LIMIT (1u << 3)
#define FW_RM_SENS_CLOCKS      (1u << 4)
#define FW_RM_SENS_UTIL        (1u << 5)
#define FW_RM_SENS_PSTATE      (1u << 6)
#define FW_RM_SENS_THROTTLE    (1u << 7)

/* Abstract clock throttle reasons (mapped server-side from firmware/hardware bits). */
#define FW_RM_THROTTLE_IDLE          (1u << 0)
#define FW_RM_THROTTLE_APP_CLOCK     (1u << 1)
#define FW_RM_THROTTLE_POWER_CAP     (1u << 2)
#define FW_RM_THROTTLE_HW_SLOWDOWN   (1u << 3)
#define FW_RM_THROTTLE_SYNC_BOOST    (1u << 4)
#define FW_RM_THROTTLE_THERMAL_SW    (1u << 5)
#define FW_RM_THROTTLE_THERMAL_HW    (1u << 6)
#define FW_RM_THROTTLE_POWER_BRAKE   (1u << 7)
#define FW_RM_THROTTLE_DISPLAY_CLOCK (1u << 8)

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t cmd;
  uint32_t flags;
  uint32_t payload_len;
  uint64_t a0;
  uint64_t a1;
  uint64_t a2;
} fw_rm_req_t;
_Static_assert(sizeof(fw_rm_req_t) == 40, "fw_rm_req_t must be 40 bytes");

typedef struct {
  int32_t  status;
  uint32_t payload_len;
  uint64_t r0;
  uint64_t r1;
} fw_rm_resp_t;
_Static_assert(sizeof(fw_rm_resp_t) == 24, "fw_rm_resp_t must be 24 bytes");

typedef struct {
  uint32_t chip_id;
  uint32_t arch;
  uint32_t impl;
  uint32_t sm_ver;
  uint64_t vram_total;
  uint64_t vram_managed;
  uint64_t bar1_size;
  uint32_t classes[3];   /* [0]=reserved(0), [1]=compute, [2]=dma_copy hw classes */
  uint32_t mmu_ver;
  uint32_t die_geom[4];  /* max_gpcs, max_tpc_per_gpc, max_sm_per_tpc, max_warps_per_sm */
  uint32_t session_seq;
  uint32_t _pad;
  uint64_t caps_mask;
  char     fw_ver[32];   /* informational backend/firmware label only; do not parse */
  char     chip_name[16];
} fw_rm_hello_resp_t;
_Static_assert(sizeof(fw_rm_hello_resp_t) == 136, "fw_rm_hello_resp_t size");

typedef struct {
  uint64_t handle;
  uint64_t gpu_va;
  uint64_t actual_size;
  uint64_t bar1_off;
} fw_rm_vram_alloc_resp_t;
_Static_assert(sizeof(fw_rm_vram_alloc_resp_t) == 32, "fw_rm_vram_alloc_resp_t size");

typedef struct {
  uint64_t handle;
  uint64_t gpu_va;
  uint64_t actual_size;
} fw_rm_sysmem_alloc_resp_t;
_Static_assert(sizeof(fw_rm_sysmem_alloc_resp_t) == 24, "fw_rm_sysmem_alloc_resp_t size");

/* RM_CMD_MEM_MAP flags */
#define FW_RM_MEM_MAP_SYSMEM   (1u << 0) /* handle is an RM_CMD_SYSMEM_ALLOC handle, else an RM_CMD_VRAM_ALLOC one */
#define FW_RM_MEM_MAP_UNCACHED (1u << 1) /* the card does not keep the pages in its L2 */

/* RM_CMD_MEM_MAP request payload (va, size and offset are multiples of 4 KiB) */
typedef struct {
  uint64_t va;
  uint64_t size;
  uint64_t handle;
  uint64_t offset;
  uint32_t flags;  /* FW_RM_MEM_MAP_* */
  uint32_t _pad;   /* 0 */
} fw_rm_mem_map_req_t;
_Static_assert(sizeof(fw_rm_mem_map_req_t) == 40, "fw_rm_mem_map_req_t size");

typedef struct {
  uint64_t pa_free;
  uint64_t pa_total;
  uint64_t bar_vis_free;
  uint64_t bar_vis_total;
  uint64_t ptable_free;
  uint64_t ptable_total;
  uint32_t dma_slots_total;
  uint32_t dma_slots_in_use;
  uint64_t dma_pinned_bytes;
  uint32_t reset_count;
  uint32_t boot_count;
} fw_rm_mem_info_resp_t;
_Static_assert(sizeof(fw_rm_mem_info_resp_t) == 72, "fw_rm_mem_info_resp_t size");

typedef struct {
  uint32_t chan_handle;      /* opaque server-assigned channel-group handle */
  uint32_t _reserved0;       /* 0 */
  uint32_t _reserved1;       /* 0 */
  uint32_t comp_token;       /* doorbell token when FW_RM_CAP_DIRECT_DOORBELL, else 0 */
  uint32_t copy_token;       /* doorbell token when FW_RM_CAP_DIRECT_DOORBELL, else 0 */
  uint32_t gpfifo_in_sysmem;
  uint64_t comp_ring_va;
  uint64_t copy_ring_va;
  uint64_t comp_gpput_off;
  uint64_t copy_gpput_off;
  uint64_t fifo_size;
} fw_rm_chan_open_resp_t;
_Static_assert(sizeof(fw_rm_chan_open_resp_t) == 64, "fw_rm_chan_open_resp_t size");

typedef struct {
  uint32_t err_state;
  uint32_t fault_have;
  uint32_t fault_type;   /* FW_RM_FAULT_TYPE_* */
  uint32_t fault_access; /* FW_RM_FAULT_ACCESS_* */
  uint32_t sm_have;
  uint32_t sm_esr;
  uint32_t event_kind;   /* FW_RM_EVENT_* */
  uint32_t _pad;
  uint64_t fault_va;
} fw_rm_poll_faults_resp_t;
_Static_assert(sizeof(fw_rm_poll_faults_resp_t) == 40, "fw_rm_poll_faults_resp_t size");

typedef struct {
  uint32_t valid_mask;      /* FW_RM_SENS_* bitmask */
  int32_t  gpu_temp_mc;     /* millidegrees Celsius */
  int32_t  mem_temp_mc;     /* millidegrees Celsius */
  uint32_t gpu_power_mw;    /* milliwatts */
  uint32_t mem_power_mw;    /* milliwatts */
  uint32_t power_limit_mw;  /* enforced power limit in milliwatts */
  uint32_t graphics_mhz;
  uint32_t memory_mhz;
  uint32_t video_mhz;
  uint32_t sm_mhz;
  uint32_t gpu_busy_pct;
  uint32_t mem_busy_pct;
  uint32_t pstate;
  uint32_t throttle_mask;   /* FW_RM_THROTTLE_* bitmask */
} fw_rm_sensors_resp_t;
_Static_assert(sizeof(fw_rm_sensors_resp_t) == 56, "fw_rm_sensors_resp_t size");

typedef struct {
  fw_rm_sensors_resp_t sensors;   /* numeric sensor telemetry (56 bytes) */
  uint32_t mode;                  /* FW_RM_POWER_MODE_* (server-configured/requested mode) */
  uint32_t readback_mode;         /* FW_RM_POWER_MODE_* (firmware read-back mode) */
  uint32_t flags;                 /* FW_RM_POWER_FLAG_* */
  uint32_t _pad;                  /* 0 */
  char     mode_text[96];         /* NUL-terminated human-readable mode status */
} fw_rm_power_get_resp_t;
_Static_assert(sizeof(fw_rm_power_get_resp_t) == 168, "fw_rm_power_get_resp_t size");

typedef struct {
  uint32_t requested_mw;  /* limit requested through the server, 0 = firmware default */
  uint32_t enforced_mw;   /* limit the firmware currently enforces (FW_RM_POWER_LIMIT_FLAG_ENFORCED_VALID) */
  uint32_t default_mw;    /* board default limit */
  uint32_t min_mw;        /* lowest accepted limit */
  uint32_t max_mw;        /* highest accepted limit */
  uint32_t flags;         /* FW_RM_POWER_LIMIT_FLAG_* */
} fw_rm_power_limits_resp_t;
_Static_assert(sizeof(fw_rm_power_limits_resp_t) == 24, "fw_rm_power_limits_resp_t size");

typedef struct {
  uint64_t free_heap;
  uint64_t wpr2_lo;
  uint64_t wpr2_hi;
  uint64_t vram_size;
  uint64_t managed_end;
  uint32_t reset_count;
  uint32_t boot_count;
  uint32_t dma_slots_total;
  uint32_t dma_slots_in_use;
} fw_rm_gsp_info_resp_t;
_Static_assert(sizeof(fw_rm_gsp_info_resp_t) == 56, "fw_rm_gsp_info_resp_t size");

#endif /* FW_PROTO_H */
