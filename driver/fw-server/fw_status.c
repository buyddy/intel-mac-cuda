/*
 * Status client for tinygpu-fw-server (`status` / `--status`).
 *
 * Connects to /tmp/tinygpu-fw.sock, queries RM_CMD_HELLO, RM_CMD_MEM_INFO,
 * RM_CMD_GSP_INFO, and RM_CMD_SENSORS_READ, sends RM_CMD_BYE, and prints
 * VRAM usage, DMA pool state, temperature, power, and clocks.
 */
#include "fw_proto.h"
#include "fw_status.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static int send_all(int fd, const void *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    ssize_t w = send(fd, (const uint8_t *)buf + off, len - off, flags);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return -1;
    }
    off += (size_t)w;
  }
  return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t r = recv(fd, (uint8_t *)buf + off, len - off, 0);
    if (r == 0) return -1;
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    off += (size_t)r;
  }
  return 0;
}

static int drain_exact(int fd, size_t len) {
  uint8_t tmp[512];
  while (len > 0) {
    size_t chunk = len < sizeof(tmp) ? len : sizeof(tmp);
    if (recv_all(fd, tmp, chunk) < 0) return -1;
    len -= chunk;
  }
  return 0;
}

static uint16_t g_proto_ver = FW_RM_PROTO_VER;
static const char *g_prog = "tinygpu-fw-server";

static int rm_rpc_ver_ex(int fd, uint16_t ver, uint16_t cmd, uint64_t a0, uint64_t a1, uint64_t a2,
                         fw_rm_resp_t *resp_out, void *payload, size_t cap) {
  fw_rm_req_t req = {
      .magic = FW_RM_MAGIC,
      .version = ver,
      .cmd = cmd,
      .a0 = a0,
      .a1 = a1,
      .a2 = a2,
  };
  if (send_all(fd, &req, sizeof(req)) < 0) return -1;

  fw_rm_resp_t resp;
  if (recv_all(fd, &resp, sizeof(resp)) < 0) return -1;
  if (resp.payload_len > 0) {
    size_t take = (payload && cap > 0) ? (resp.payload_len <= cap ? resp.payload_len : cap) : 0;
    if (take > 0 && recv_all(fd, payload, take) < 0) return -1;
    if (resp.payload_len > take && drain_exact(fd, resp.payload_len - take) < 0) return -1;
  }
  if (resp_out) *resp_out = resp;
  return resp.status == 0 ? 0 : -1;
}

static int rm_rpc_ex(int fd, uint16_t cmd, uint64_t a0, uint64_t a1, uint64_t a2,
                     fw_rm_resp_t *resp_out, void *payload, size_t cap) {
  return rm_rpc_ver_ex(fd, g_proto_ver, cmd, a0, a1, a2, resp_out, payload, cap);
}

static int rm_rpc(int fd, uint16_t cmd, uint64_t a0, fw_rm_resp_t *resp_out, void *payload, size_t cap) {
  return rm_rpc_ex(fd, cmd, a0, 0, 0, resp_out, payload, cap);
}

static double to_mib(uint64_t bytes) {
  return (double)bytes / (1024.0 * 1024.0);
}

static const char *power_mode_str(uint64_t mode) {
  switch (mode) {
  case FW_RM_POWER_MODE_DEFAULT: return "default";
  case FW_RM_POWER_MODE_LIMIT:   return "limit";
  case FW_RM_POWER_MODE_LOCK:    return "lock";
  default:                       return "unknown";
  }
}

static void format_power_mode_text(uint32_t mode, uint32_t rb_mode, int rb_valid, int *confirmed_out,
                                   char *buf, size_t cap) {
  int confirmed = 0;
  if (mode == FW_RM_POWER_MODE_DEFAULT) {
    confirmed = !rb_valid || (rb_mode == FW_RM_POWER_MODE_DEFAULT);
  } else {
    confirmed = rb_valid && (rb_mode == mode);
  }
  if (confirmed_out) *confirmed_out = confirmed;
  if (confirmed) {
    snprintf(buf, cap, "%s", power_mode_str(mode));
  } else if (rb_valid) {
    snprintf(buf, cap, "%s (requested; firmware read-back reports %s)",
             power_mode_str(mode), power_mode_str(rb_mode));
  } else {
    snprintf(buf, cap, "%s (requested; firmware read-back unavailable)", power_mode_str(mode));
  }
}

static int parse_power_arg(const char *arg, uint64_t *mode_out, uint64_t *mw_out) {
  *mw_out = 0;
  if (strcmp(arg, "default") == 0) { *mode_out = FW_RM_POWER_MODE_DEFAULT; return 0; }
  if (strcmp(arg, "limit") == 0)   { *mode_out = FW_RM_POWER_MODE_LIMIT;   return 0; }
  if (strcmp(arg, "lock") == 0)    { *mode_out = FW_RM_POWER_MODE_LOCK;    return 0; }

  char *end = NULL;
  unsigned long val = strtoul(arg, &end, 10);
  if (end != arg && val > 0) {
    if (*end == '\0' || strcmp(end, "W") == 0 || strcmp(end, "w") == 0) {
      *mode_out = FW_RM_POWER_MODE_LIMIT;
      *mw_out = (uint64_t)val * 1000ull;
      return 0;
    }
    if (strcmp(end, "mW") == 0 || strcmp(end, "mw") == 0) {
      *mode_out = FW_RM_POWER_MODE_LIMIT;
      *mw_out = (uint64_t)val;
      return 0;
    }
  }
  return -1;
}

static int connect_unix_sock(const char *path) {
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  if (strlen(path) >= sizeof(addr.sun_path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  addr.sun_family = AF_UNIX;
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
#ifdef SO_NOSIGPIPE
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
    int saved = errno;
    close(fd);
    errno = saved;
    return -1;
  }
  return fd;
}

static int try_hello_on(const char *path, fw_rm_hello_resp_t *hr_out, uint16_t *ver_out, int *connect_err_out) {
  if (connect_err_out) *connect_err_out = 0;
  for (uint16_t ver = FW_RM_PROTO_VER; ver >= FW_RM_PROTO_MIN_VER; ver--) {
    int fd = connect_unix_sock(path);
    if (fd < 0) {
      if (connect_err_out) *connect_err_out = errno;
      return -1;
    }
    fw_rm_resp_t resp;
    memset(&resp, 0, sizeof(resp));
    memset(hr_out, 0, sizeof(*hr_out));
    if (rm_rpc_ver_ex(fd, ver, RM_CMD_HELLO, ver, 0, 0, &resp, hr_out, sizeof(*hr_out)) == 0 &&
        resp.payload_len == sizeof(*hr_out)) {
      if (ver_out) *ver_out = ver;
      return fd;
    }
    close(fd);
    if (resp.status != FW_RM_ERR_PROTO) break;
  }
  return -2;
}

static int open_hello_session(const char *sock_path, int read_only, fw_rm_hello_resp_t *hr_out) {
  if (read_only) {
    char mon_path[256];
    if (snprintf(mon_path, sizeof(mon_path), "%s.mon", sock_path) < (int)sizeof(mon_path)) {
      int fd = try_hello_on(mon_path, hr_out, &g_proto_ver, NULL);
      if (fd >= 0) return fd;
    }
  }
  int conn_err = 0;
  int fd = try_hello_on(sock_path, hr_out, &g_proto_ver, &conn_err);
  if (fd >= 0) return fd;
  if (fd == -1) {
    fprintf(stderr, "%s: cannot connect to %s (%s)\n", g_prog, sock_path, strerror(conn_err));
    return -1;
  }

  fprintf(stderr, "%s: server busy or rejected HELLO on %s\n", g_prog, sock_path);
  return -2;
}

int fw_status_probe_socket(const char *sock_path) {
  if (!sock_path || !*sock_path) return 0;
  fw_rm_hello_resp_t hr;
  uint16_t ver = 0;
  fw_rm_resp_t resp;

  /* Prefer the read-only monitor socket so probing does not open/close a compute RM session. */
  char mon_path[256];
  if (snprintf(mon_path, sizeof(mon_path), "%s.mon", sock_path) < (int)sizeof(mon_path)) {
    int mfd = try_hello_on(mon_path, &hr, &ver, NULL);
    if (mfd >= 0) {
      (void)rm_rpc_ver_ex(mfd, ver, RM_CMD_BYE, 0, 0, 0, &resp, NULL, 0);
      close(mfd);
      return 1;
    }
  }

  int fd = try_hello_on(sock_path, &hr, &ver, NULL);
  if (fd >= 0) {
    (void)rm_rpc_ver_ex(fd, ver, RM_CMD_BYE, 0, 0, 0, &resp, NULL, 0);
    close(fd);
    return 1;
  }
  /* -2 means connect() succeeded: another server is actively listening on sock_path. */
  return fd == -2 ? 1 : 0;
}

static void print_usage(FILE *fp, const char *prog) {
  fprintf(fp, "usage: %s status [--sock PATH] [--json] [--power default|limit|lock | --power-get]\n", prog);
}

int fw_status_main(int argc, char **argv) {
  g_proto_ver = FW_RM_PROTO_VER;
  if (argc > 0 && argv[0] && argv[0][0]) {
    const char *slash = strrchr(argv[0], '/');
    g_prog = slash ? slash + 1 : argv[0];
  } else {
    g_prog = "tinygpu-fw-server";
  }

  const char *env_sock = getenv("TINYNV_FW_SOCK");
  const char *sock_path = (env_sock && *env_sock) ? env_sock : FW_RM_DEFAULT_SOCK;
  int json_out = 0;
  int do_power_set = 0;
  int do_power_get = 0;
  uint64_t req_power_mode = FW_RM_POWER_MODE_DEFAULT;
  uint64_t req_power_mw = 0;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      print_usage(stdout, argv[0]);
      return 0;
    } else if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
      sock_path = argv[++i];
    } else if (strcmp(argv[i], "--json") == 0) {
      json_out = 1;
    } else if (strcmp(argv[i], "--power-get") == 0) {
      do_power_get = 1;
    } else if (strcmp(argv[i], "--power") == 0 && i + 1 < argc) {
      if (parse_power_arg(argv[++i], &req_power_mode, &req_power_mw) != 0) {
        fprintf(stderr, "%s: invalid --power argument '%s'\n", g_prog, argv[i]);
        print_usage(stderr, argv[0]);
        return 2;
      }
      do_power_set = 1;
    } else if (strncmp(argv[i], "--power=", 8) == 0) {
      if (parse_power_arg(argv[i] + 8, &req_power_mode, &req_power_mw) != 0) {
        fprintf(stderr, "%s: invalid --power argument '%s'\n", g_prog, argv[i] + 8);
        print_usage(stderr, argv[0]);
        return 2;
      }
      do_power_set = 1;
    } else if (argv[i][0] != '-') {
      sock_path = argv[i];
    } else {
      print_usage(stderr, argv[0]);
      return 2;
    }
  }

  signal(SIGPIPE, SIG_IGN);

  fw_rm_hello_resp_t hr;
  int fd = open_hello_session(sock_path, !do_power_set, &hr);
  if (fd < 0) return fd == -2 ? 2 : 1;

  fw_rm_resp_t resp;
  if (do_power_set) {
    char err_msg[256];
    memset(err_msg, 0, sizeof(err_msg));
    if (rm_rpc_ex(fd, RM_CMD_POWER_SET, req_power_mode, req_power_mw, 0, &resp, err_msg, sizeof(err_msg) - 1) < 0) {
      size_t elen = resp.payload_len < sizeof(err_msg) ? resp.payload_len : sizeof(err_msg) - 1;
      err_msg[elen] = '\0';
      fprintf(stderr, "%s: POWER_SET failed (status=%d%s%s)\n",
              g_prog, resp.status, elen ? ": " : "", elen ? err_msg : "");
      (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
      close(fd);
      return 1;
    }

    char mode_text[96];
    uint32_t mode_id = (uint32_t)req_power_mode;
    uint32_t rb_mode = (uint32_t)resp.r0;
    int confirmed = 0;
    fw_rm_power_get_resp_t pg;
    fw_rm_resp_t pg_resp;
    memset(&pg, 0, sizeof(pg));
    if (g_proto_ver >= 2u &&
        rm_rpc(fd, RM_CMD_POWER_GET, 0, &pg_resp, &pg, sizeof(pg)) == 0 &&
        pg_resp.payload_len == sizeof(pg)) {
      pg.mode_text[sizeof(pg.mode_text) - 1] = '\0';
      snprintf(mode_text, sizeof(mode_text), "%s", pg.mode_text);
      mode_id = pg.mode;
      rb_mode = pg.readback_mode;
      confirmed = (pg.flags & FW_RM_POWER_FLAG_CONFIRMED) != 0;
    } else {
      format_power_mode_text(mode_id, rb_mode, 1, &confirmed, mode_text, sizeof(mode_text));
    }

    (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
    close(fd);
    if (json_out) {
      printf("{\"power_mode\":\"%s\",\"power_mode_id\":%u,\"requested_mode\":\"%s\","
             "\"readback_mode\":\"%s\",\"confirmed\":%s}\n",
             mode_text, mode_id, power_mode_str(mode_id), power_mode_str(rb_mode),
             confirmed ? "true" : "false");
    } else {
      printf("Power:    mode=%s\n", mode_text);
    }
    return 0;
  }

  fw_rm_mem_info_resp_t mi;
  memset(&mi, 0, sizeof(mi));
  fw_rm_gsp_info_resp_t gi;
  memset(&gi, 0, sizeof(gi));
  int have_gsp = 0;

  if (!do_power_get) {
    if (rm_rpc(fd, RM_CMD_MEM_INFO, 0, &resp, &mi, sizeof(mi)) < 0 ||
        resp.payload_len != sizeof(mi)) {
      fprintf(stderr, "%s: RM_CMD_MEM_INFO failed\n", g_prog);
      (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
      close(fd);
      return 1;
    }
    have_gsp = (rm_rpc(fd, RM_CMD_GSP_INFO, 0, &resp, &gi, sizeof(gi)) == 0 &&
                resp.payload_len == sizeof(gi));
  }

  fw_rm_sensors_resp_t sr;
  memset(&sr, 0, sizeof(sr));
  fw_rm_power_get_resp_t pg;
  memset(&pg, 0, sizeof(pg));
  fw_rm_resp_t pwr_resp;
  memset(&pwr_resp, 0, sizeof(pwr_resp));
  int have_power_mode = 0;
  int have_sensors = 0;
  char mode_text[96] = {0};
  uint32_t mode_id = 0;
  uint32_t rb_mode = 0;
  int power_confirmed = 0;

  if (g_proto_ver >= 2u) {
    if (rm_rpc(fd, RM_CMD_POWER_GET, 0, &pwr_resp, &pg, sizeof(pg)) == 0 &&
        pwr_resp.payload_len == sizeof(pg)) {
      sr = pg.sensors;
      have_power_mode = 1;
      have_sensors = (sr.valid_mask != 0);
      pg.mode_text[sizeof(pg.mode_text) - 1] = '\0';
      snprintf(mode_text, sizeof(mode_text), "%s", pg.mode_text);
      mode_id = pg.mode;
      rb_mode = pg.readback_mode;
      power_confirmed = (pg.flags & FW_RM_POWER_FLAG_CONFIRMED) != 0;
    }
  } else {
    if (rm_rpc(fd, RM_CMD_POWER_GET, 0, &pwr_resp, &sr, sizeof(sr)) == 0 &&
        pwr_resp.payload_len == sizeof(sr)) {
      have_power_mode = 1;
      have_sensors = (sr.valid_mask != 0);
      mode_id = (uint32_t)pwr_resp.r0;
      rb_mode = (uint32_t)pwr_resp.r1;
      format_power_mode_text(mode_id, rb_mode, 1, &power_confirmed, mode_text, sizeof(mode_text));
    }
  }
  if (!have_power_mode && pwr_resp.status == FW_RM_ERR_UNSUPPORTED) {
    have_sensors = (rm_rpc(fd, RM_CMD_SENSORS_READ, 0, &resp, &sr, sizeof(sr)) == 0 &&
                    resp.payload_len == sizeof(sr));
  }

  (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
  close(fd);

  uint64_t pa_used = mi.pa_total >= mi.pa_free ? mi.pa_total - mi.pa_free : 0;
  uint64_t vis_used = mi.bar_vis_total >= mi.bar_vis_free ? mi.bar_vis_total - mi.bar_vis_free : 0;
  uint64_t pt_used = mi.ptable_total >= mi.ptable_free ? mi.ptable_total - mi.ptable_free : 0;

  int gpu_temp_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_GPU_TEMP) != 0;
  int mem_temp_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_MEM_TEMP) != 0;
  int power_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_POWER) != 0;
  int limit_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_POWER_LIMIT) != 0;
  int clk_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_CLOCKS) != 0;
  int pstate_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_PSTATE) != 0;
  int util_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_UTIL) != 0;
  int throt_ok = have_sensors && (sr.valid_mask & FW_RM_SENS_THROTTLE) != 0;

  double gpu_temp_c = gpu_temp_ok ? (double)sr.gpu_temp_mc / 1000.0 : 0.0;
  double mem_temp_c = mem_temp_ok ? (double)sr.mem_temp_mc / 1000.0 : 0.0;
  double gpu_power_w = power_ok ? (double)sr.gpu_power_mw / 1000.0 : 0.0;
  double power_lim_w = limit_ok ? (double)sr.power_limit_mw / 1000.0 : 0.0;

  if (json_out) {
    if (do_power_get) {
      printf("{\"chip\":\"%s\"", hr.chip_name);
    } else {
      printf("{\"chip\":\"%s\",\"chip_id\":\"0x%x\",\"fw\":\"%s\",\"boots\":%u,\"resets\":%u,"
             "\"vram_used_mib\":%.1f,\"vram_free_mib\":%.1f,\"vram_total_mib\":%.1f,"
             "\"bar_vis_free_mib\":%.1f,\"bar_vis_total_mib\":%.1f,"
             "\"dma_slots_in_use\":%u,\"dma_slots_total\":%u,\"dma_pinned_mib\":%.1f",
             hr.chip_name, hr.chip_id, hr.fw_ver, mi.boot_count, mi.reset_count,
             to_mib(pa_used), to_mib(mi.pa_free), to_mib(mi.pa_total),
             to_mib(mi.bar_vis_free), to_mib(mi.bar_vis_total),
             mi.dma_slots_in_use, mi.dma_slots_total, to_mib(mi.dma_pinned_bytes));
      if (have_gsp) printf(",\"gsp_free_heap_mib\":%.1f", to_mib(gi.free_heap));
    }
    if (have_power_mode) {
      printf(",\"power_mode\":\"%s\",\"power_mode_id\":%u,\"power_readback\":\"%s\",\"power_confirmed\":%s",
             mode_text, mode_id, power_mode_str(rb_mode), power_confirmed ? "true" : "false");
    }
    if (gpu_temp_ok) printf(",\"gpu_temp_c\":%.1f", gpu_temp_c);
    if (mem_temp_ok) printf(",\"mem_temp_c\":%.1f", mem_temp_c);
    if (power_ok) printf(",\"gpu_power_w\":%.1f", gpu_power_w);
    if (limit_ok) printf(",\"power_limit_w\":%.1f", power_lim_w);
    if (clk_ok) {
      printf(",\"graphics_mhz\":%u,\"memory_mhz\":%u,\"sm_mhz\":%u",
             sr.graphics_mhz, sr.memory_mhz, sr.sm_mhz);
    }
    if (pstate_ok) printf(",\"pstate\":%u", sr.pstate);
    if (util_ok) {
      printf(",\"gpu_busy_pct\":%u,\"mem_busy_pct\":%u",
             sr.gpu_busy_pct, sr.mem_busy_pct);
    }
    if (throt_ok) printf(",\"throttle_mask\":%u", sr.throttle_mask);
    printf("}\n");
    return 0;
  }

  if (!do_power_get) {
    printf("GPU:      %s (id=%#x, fw=%s, boots=%u, resets=%u)\n",
           hr.chip_name, hr.chip_id, hr.fw_ver, mi.boot_count, mi.reset_count);
    printf("VRAM:     %.1f / %.1f MiB used (%.1f MiB free)\n",
           to_mib(pa_used), to_mib(mi.pa_total), to_mib(mi.pa_free));
    printf("BAR1 vis: %.1f / %.1f MiB used | ptable: %.1f / %.1f MiB used | DMA pool: %u/%u slots (%.1f MiB)\n",
           to_mib(vis_used), to_mib(mi.bar_vis_total),
           to_mib(pt_used), to_mib(mi.ptable_total),
           mi.dma_slots_in_use, mi.dma_slots_total, to_mib(mi.dma_pinned_bytes));
    if (have_gsp) {
      printf("GSP-RM:   WPR2=[%#llx, %#llx) | free_heap=%.1f MiB\n",
             (unsigned long long)gi.wpr2_lo, (unsigned long long)gi.wpr2_hi, to_mib(gi.free_heap));
    }
  }
  if (!have_sensors) {
    if (have_power_mode) printf("Power:    n/a (mode=%s)\n", mode_text);
    printf("Sensors:  unavailable\n");
  } else {
    printf("Temp:     ");
    if (gpu_temp_ok) printf("gpu %.1f C", gpu_temp_c);
    else printf("gpu n/a");
    if (mem_temp_ok) printf(", mem %.1f C", mem_temp_c);
    printf("\n");

    printf("Power:    ");
    if (power_ok) printf("%.1f W", gpu_power_w);
    else printf("n/a");
    if (limit_ok) printf(" / %.1f W limit", power_lim_w);
    if (have_power_mode) printf(" (mode=%s)", mode_text);
    printf("\n");

    printf("Clocks:   ");
    if (clk_ok) {
      printf("graphics %u MHz, memory %u MHz, sm %u MHz",
             sr.graphics_mhz, sr.memory_mhz, sr.sm_mhz);
    } else {
      printf("n/a");
    }
    if (pstate_ok) printf(" (P%u)", sr.pstate);
    if (util_ok) printf(" | util gpu %u%%, mem %u%%",
                        sr.gpu_busy_pct, sr.mem_busy_pct);
    if (throt_ok && sr.throttle_mask) printf(" | throttle=%#x", sr.throttle_mask);
    printf("\n");
  }
  return 0;
}
