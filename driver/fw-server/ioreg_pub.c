/*
 * macOS IORegistry property publisher for tinygpu-fw-server.
 *
 * Opens a TinyGPUCompat user client and publishes TinyGPU-* properties plus an
 * Apple-style PerformanceStatistics dictionary via IOConnectSetCFProperties.
 * If TinyGPUCompat is absent or an older kext (< 1.3.0) returns
 * kIOReturnUnsupported, logs once and disables publishing without interrupting
 * GPU serving.
 */
#include "fw_ioreg.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOReturn.h>
#include <stdlib.h>
#include <string.h>

struct fw_ioreg_pub {
  const fw_plat_t *plat;
  io_connect_t     conn;
  int              active;
  int              logged_error;
};

static void dict_set_str(CFMutableDictionaryRef dict, const char *key, const char *val) {
  if (!dict || !key || !val) return;
  CFStringRef k = CFStringCreateWithCString(kCFAllocatorDefault, key, kCFStringEncodingUTF8);
  CFStringRef v = CFStringCreateWithCString(kCFAllocatorDefault, val, kCFStringEncodingUTF8);
  if (k && v) CFDictionarySetValue(dict, k, v);
  if (k) CFRelease(k);
  if (v) CFRelease(v);
}

static void dict_set_i64(CFMutableDictionaryRef dict, const char *key, int64_t val) {
  if (!dict || !key) return;
  CFStringRef k = CFStringCreateWithCString(kCFAllocatorDefault, key, kCFStringEncodingUTF8);
  CFNumberRef v = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &val);
  if (k && v) CFDictionarySetValue(dict, k, v);
  if (k) CFRelease(k);
  if (v) CFRelease(v);
}

static void dict_set_bool(CFMutableDictionaryRef dict, const char *key, int val) {
  if (!dict || !key) return;
  CFStringRef k = CFStringCreateWithCString(kCFAllocatorDefault, key, kCFStringEncodingUTF8);
  if (k) {
    CFDictionarySetValue(dict, k, val ? kCFBooleanTrue : kCFBooleanFalse);
    CFRelease(k);
  }
}

static int64_t round_mc_to_c(int32_t mc) {
  return mc >= 0 ? ((int64_t)mc + 500) / 1000 : ((int64_t)mc - 500) / 1000;
}

static CFMutableDictionaryRef build_perf_stats_dict(const fw_ioreg_snapshot_t *snap) {
  CFMutableDictionaryRef perf = CFDictionaryCreateMutable(
      kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
  if (!perf) return NULL;

  dict_set_i64(perf, "VRAM,totalMB", (int64_t)(snap->vram_total_bytes >> 20));
  dict_set_i64(perf, "VRAM,usedMB", (int64_t)(snap->vram_used_bytes >> 20));
  dict_set_i64(perf, "VRAM,freeMB", (int64_t)(snap->vram_free_bytes >> 20));
  dict_set_i64(perf, "vramUsedBytes", (int64_t)snap->vram_used_bytes);
  dict_set_i64(perf, "vramFreeBytes", (int64_t)snap->vram_free_bytes);
  dict_set_i64(perf, "Alloc system memory", (int64_t)snap->dma_pinned_bytes);

  const fw_rm_sensors_resp_t *sr = &snap->sensors;
  if (sr->valid_mask & FW_RM_SENS_UTIL) {
    dict_set_i64(perf, "Device Utilization %", (int64_t)sr->gpu_busy_pct);
    dict_set_i64(perf, "Memory Utilization %", (int64_t)sr->mem_busy_pct);
  }
  if (sr->valid_mask & FW_RM_SENS_GPU_TEMP) {
    dict_set_i64(perf, "Temperature(C)", round_mc_to_c(sr->gpu_temp_mc));
  }
  if (sr->valid_mask & FW_RM_SENS_POWER) {
    dict_set_i64(perf, "Total Power(W)", ((int64_t)sr->gpu_power_mw + 500) / 1000);
  }
  if (sr->valid_mask & FW_RM_SENS_CLOCKS) {
    dict_set_i64(perf, "Core Clock(MHz)", (int64_t)sr->graphics_mhz);
    dict_set_i64(perf, "Memory Clock(MHz)", (int64_t)sr->memory_mhz);
  }
  return perf;
}

static CFMutableDictionaryRef build_ioreg_dict(const fw_ioreg_snapshot_t *snap) {
  CFMutableDictionaryRef dict = CFDictionaryCreateMutable(
      kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
  if (!dict) return NULL;

  const char *state = snap->shutting_down ? "stopping" : (snap->client_connected ? "active" : "idle");
  dict_set_str(dict, "TinyGPU-Chip", snap->chip_name);
  dict_set_str(dict, "TinyGPU-GPUName", snap->gpu_name);
  dict_set_i64(dict, "TinyGPU-ChipID", (int64_t)snap->chip_id);
  dict_set_str(dict, "TinyGPU-FirmwareVersion", snap->fw_ver);
  dict_set_str(dict, "TinyGPU-State", state);
  dict_set_bool(dict, "TinyGPU-ClientConnected", snap->client_connected);
  dict_set_i64(dict, "TinyGPU-SessionSeq", (int64_t)snap->session_seq);
  dict_set_i64(dict, "TinyGPU-BootCount", (int64_t)snap->boot_count);
  dict_set_i64(dict, "TinyGPU-ResetCount", (int64_t)snap->reset_count);

  dict_set_i64(dict, "TinyGPU-VRAMTotalBytes", (int64_t)snap->vram_total_bytes);
  dict_set_i64(dict, "TinyGPU-VRAMUsedBytes", (int64_t)snap->vram_used_bytes);
  dict_set_i64(dict, "TinyGPU-VRAMFreeBytes", (int64_t)snap->vram_free_bytes);
  dict_set_i64(dict, "TinyGPU-VRAMTotalMiB", (int64_t)(snap->vram_total_bytes >> 20));
  dict_set_i64(dict, "TinyGPU-VRAMUsedMiB", (int64_t)(snap->vram_used_bytes >> 20));
  dict_set_i64(dict, "TinyGPU-VRAMFreeMiB", (int64_t)(snap->vram_free_bytes >> 20));

  if (snap->have_power_mode) {
    dict_set_str(dict, "TinyGPU-PowerMode", snap->power_mode_text);
    dict_set_i64(dict, "TinyGPU-PowerModeID", (int64_t)snap->power_mode);
    dict_set_i64(dict, "TinyGPU-PowerModeReadbackID", (int64_t)snap->power_readback_mode);
    dict_set_i64(dict, "TinyGPU-PowerModeFlags", (int64_t)snap->power_flags);
  }

  const fw_rm_sensors_resp_t *sr = &snap->sensors;
  if (sr->valid_mask & FW_RM_SENS_GPU_TEMP) {
    dict_set_i64(dict, "TinyGPU-GPUTempMilliC", (int64_t)sr->gpu_temp_mc);
    dict_set_i64(dict, "TinyGPU-GPUTempC", round_mc_to_c(sr->gpu_temp_mc));
  }
  if (sr->valid_mask & FW_RM_SENS_MEM_TEMP) {
    dict_set_i64(dict, "TinyGPU-MemTempMilliC", (int64_t)sr->mem_temp_mc);
  }
  if (sr->valid_mask & FW_RM_SENS_POWER) {
    dict_set_i64(dict, "TinyGPU-PowerMilliWatts", (int64_t)sr->gpu_power_mw);
    dict_set_i64(dict, "TinyGPU-MemPowerMilliWatts", (int64_t)sr->mem_power_mw);
  }
  if (sr->valid_mask & FW_RM_SENS_POWER_LIMIT) {
    dict_set_i64(dict, "TinyGPU-PowerLimitMilliWatts", (int64_t)sr->power_limit_mw);
  }
  if (sr->valid_mask & FW_RM_SENS_CLOCKS) {
    dict_set_i64(dict, "TinyGPU-GraphicsClockMHz", (int64_t)sr->graphics_mhz);
    dict_set_i64(dict, "TinyGPU-MemoryClockMHz", (int64_t)sr->memory_mhz);
    dict_set_i64(dict, "TinyGPU-SMClockMHz", (int64_t)sr->sm_mhz);
    dict_set_i64(dict, "TinyGPU-VideoClockMHz", (int64_t)sr->video_mhz);
  }
  if (sr->valid_mask & FW_RM_SENS_UTIL) {
    dict_set_i64(dict, "TinyGPU-GPUUtilPct", (int64_t)sr->gpu_busy_pct);
    dict_set_i64(dict, "TinyGPU-MemUtilPct", (int64_t)sr->mem_busy_pct);
  }
  if (sr->valid_mask & FW_RM_SENS_PSTATE) {
    dict_set_i64(dict, "TinyGPU-PState", (int64_t)sr->pstate);
  }
  if (sr->valid_mask & FW_RM_SENS_THROTTLE) {
    dict_set_i64(dict, "TinyGPU-ThrottleMask", (int64_t)sr->throttle_mask);
  }

  CFMutableDictionaryRef perf = build_perf_stats_dict(snap);
  if (perf) {
    CFStringRef pk = CFSTR("PerformanceStatistics");
    CFDictionarySetValue(dict, pk, perf);
    CFRelease(perf);
  }
  return dict;
}

fw_ioreg_pub_t *fw_ioreg_pub_open(const fw_plat_t *plat, int enabled) {
  if (!enabled) return NULL;

  if (!plat->device_id) return NULL;
  io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(plat->device_id));
  if (svc == IO_OBJECT_NULL) {
    fw_plat_log(plat, FW_LOG_INFO, "ioreg publishing disabled: TinyGPUCompat service not found");
    return NULL;
  }

  io_connect_t conn = IO_OBJECT_NULL;
  kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
  IOObjectRelease(svc);
  if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
    fw_plat_log(plat, FW_LOG_WARN, "ioreg publishing disabled: IOServiceOpen(TinyGPUCompat) failed (0x%x)", kr);
    return NULL;
  }

  fw_ioreg_pub_t *pub = calloc(1, sizeof(*pub));
  if (!pub) {
    IOServiceClose(conn);
    return NULL;
  }
  pub->plat = plat;
  pub->conn = conn;
  pub->active = 1;
  return pub;
}

void fw_ioreg_pub_update(fw_ioreg_pub_t *pub, const fw_ioreg_snapshot_t *snap) {
  if (!pub || !pub->active || pub->conn == IO_OBJECT_NULL || !snap) return;

  CFMutableDictionaryRef dict = build_ioreg_dict(snap);
  if (!dict) return;

  kern_return_t kr = IOConnectSetCFProperties(pub->conn, dict);
  CFRelease(dict);

  if (kr != KERN_SUCCESS) {
    if (!pub->logged_error) {
      pub->logged_error = 1;
      if (kr == kIOReturnUnsupported) {
        fw_plat_log(pub->plat, FW_LOG_INFO,
                    "ioreg publishing unsupported by installed TinyGPUCompat kext (requires 1.3.0+); continuing");
      } else if (kr == kIOReturnBusy) {
        fw_plat_log(pub->plat, FW_LOG_WARN,
                    "ioreg publishing busy (another publisher is active on TinyGPUCompat); disabling");
      } else {
        fw_plat_log(pub->plat, FW_LOG_WARN,
                    "ioreg publishing failed (kr=0x%x); disabling and continuing", kr);
      }
    }
    pub->active = 0;
    IOServiceClose(pub->conn);
    pub->conn = IO_OBJECT_NULL;
  }
}

void fw_ioreg_pub_close(fw_ioreg_pub_t *pub) {
  if (!pub) return;
  if (pub->conn != IO_OBJECT_NULL) {
    IOServiceClose(pub->conn);
    pub->conn = IO_OBJECT_NULL;
  }
  pub->active = 0;
  free(pub);
}

int fw_ioreg_pub_active(const fw_ioreg_pub_t *pub) {
  return pub ? pub->active : 0;
}
