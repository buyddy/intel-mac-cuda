/*
 * Status and settings client for tinygpu-fw-server.
 *
 * `status` (display only) queries RM_CMD_HELLO, RM_CMD_MEM_INFO, RM_CMD_GSP_INFO and RM_CMD_POWER_GET over the
 * read-only monitor socket when available, and prints VRAM usage, DMA pool state, temperature, power, the power
 * limit and clocks.
 *
 * `set` changes the power mode and/or the board power limit through RM_CMD_POWER_SET on the main socket.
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

static int parse_power_mode_arg(const char *arg, uint64_t *mode_out) {
  if (strcmp(arg, "default") == 0) { *mode_out = FW_RM_POWER_MODE_DEFAULT; return 0; }
  if (strcmp(arg, "limit") == 0)   { *mode_out = FW_RM_POWER_MODE_LIMIT;   return 0; }
  if (strcmp(arg, "lock") == 0)    { *mode_out = FW_RM_POWER_MODE_LOCK;    return 0; }
  return -1;
}

int fw_parse_watts(const char *s, uint32_t *mw_out) {
  if (!s || *s < '0' || *s > '9') return -1;
  size_t n = strspn(s, "0123456789.");
  if (s[n] && strcmp(s + n, "W") != 0 && strcmp(s + n, "w") != 0) return -1;
  char *end = NULL;
  errno = 0;
  double w = strtod(s, &end);
  if (errno || end != s + n || !(w >= 1.0 && w <= 2000.0)) return -1;
  *mw_out = (uint32_t)(w * 1000.0 + 0.5);
  return 0;
}

static double to_w(uint32_t mw) {
  return (double)mw / 1000.0;
}

/* Fetch board power limits; returns 0 when the server supports them. */
static int query_power_limits(int fd, const fw_rm_hello_resp_t *hr, fw_rm_power_limits_resp_t *pl) {
  memset(pl, 0, sizeof(*pl));
  if (!(hr->caps_mask & FW_RM_CAP_POWER_LIMIT)) return -1;
  fw_rm_resp_t resp;
  if (rm_rpc(fd, RM_CMD_POWER_GET, FW_RM_POWER_GET_LIMITS, &resp, pl, sizeof(*pl)) < 0 ||
      resp.payload_len != sizeof(*pl)) {
    return -1;
  }
  return 0;
}

static void print_limit_line(const fw_rm_power_limits_resp_t *pl) {
  printf("Limit:    ");
  if (pl->requested_mw) printf("%.1f W (set)", to_w(pl->requested_mw));
  else if (pl->default_mw) printf("%.1f W (default)", to_w(pl->default_mw));
  else printf("default");
  if (pl->requested_mw && pl->default_mw) printf(", default %.1f W", to_w(pl->default_mw));
  if (pl->flags & FW_RM_POWER_LIMIT_FLAG_RANGE_VALID) {
    printf(", range %.1f-%.1f W", to_w(pl->min_mw), to_w(pl->max_mw));
  }
  printf("\n");
}

static void print_limit_json(const fw_rm_power_limits_resp_t *pl) {
  if (pl->requested_mw) printf(",\"power_limit_set_w\":%.1f", to_w(pl->requested_mw));
  else printf(",\"power_limit_set_w\":null");
  if (pl->default_mw) printf(",\"power_limit_default_w\":%.1f", to_w(pl->default_mw));
  if (pl->flags & FW_RM_POWER_LIMIT_FLAG_RANGE_VALID) {
    printf(",\"power_limit_min_w\":%.1f,\"power_limit_max_w\":%.1f", to_w(pl->min_mw), to_w(pl->max_mw));
  }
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
  fprintf(fp,
          "usage: %s status [cardN] [--json] [--power-get] [--sock PATH]\n"
          "       without cardN, shows every card (card0 is CUDA0)\n",
          prog);
}

static void print_set_usage(FILE *fp, const char *prog) {
  fprintf(fp,
          "usage: %s set [cardN] [--power default|limit|lock] [--power-limit WATTS|default] [--json] [--sock PATH]\n"
          "       --power-limit sets the board power limit in watts (like nvidia-smi -pl); default restores it\n"
          "       without cardN, applies to every card (card0 is CUDA0)\n",
          prog);
}

static char g_prog_base[64];

static void set_prog_name(char **argv, int argc) {
  if (argc > 0 && argv[0] && argv[0][0]) {
    const char *slash = strrchr(argv[0], '/');
    g_prog = slash ? slash + 1 : argv[0];
  } else {
    g_prog = "tinygpu-fw-server";
  }
  snprintf(g_prog_base, sizeof(g_prog_base), "%s", g_prog);
  g_prog = g_prog_base;
}

#define FW_MAX_CARDS 16

typedef struct {
  char sock[128];
  char label[16];   /* "cardN"; N is the CUDA ordinal */
} fw_card_t;

static char g_prog_card[96];

/* Parse "cardN"; returns N, or -1 when s is not a card name. */
static int parse_card_arg(const char *s) {
  if (strncmp(s, "card", 4) != 0 || s[4] < '0' || s[4] > '9') return -1;
  char *end = NULL;
  long n = strtol(s + 4, &end, 10);
  if (*end || n < 0 || n >= FW_MAX_CARDS) return -1;
  return (int)n;
}

/* Worker sockets from the launcher's <base>.devices manifest (one socket per line, in CUDA order). */
static size_t read_manifest(const char *base, fw_card_t *cards, size_t cap) {
  char path[256];
  size_t n = 0;
  snprintf(path, sizeof(path), "%s.devices", base);
  FILE *f = fopen(path, "r");
  if (f) {
    char line[256];
    if (fgets(line, sizeof(line), f) && strncmp(line, "TINYNV_DEVICES_V1", 17) == 0) {
      while (n < cap && fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;
        snprintf(cards[n].sock, sizeof(cards[n].sock), "%s", line);
        snprintf(cards[n].label, sizeof(cards[n].label), "card%zu", n);
        n++;
      }
    }
    fclose(f);
  }
  return n;
}

/* Cards served under base: the launcher manifest, or base alone when no launcher manifest exists. */
static size_t list_cards(const char *base, fw_card_t *cards, size_t cap) {
  size_t n = read_manifest(base, cards, cap);
  if (n == 0) {
    snprintf(cards[0].sock, sizeof(cards[0].sock), "%s", base);
    snprintf(cards[0].label, sizeof(cards[0].label), "card0");
    n = 1;
  }
  return n;
}

/* Fill targets with one card (card >= 0) or every card. Returns the count, or 0 after printing an error. */
static size_t resolve_targets(const char *base, int card, fw_card_t *targets, size_t *total_out) {
  fw_card_t all[FW_MAX_CARDS];
  size_t total = list_cards(base, all, FW_MAX_CARDS);
  *total_out = total;
  if (card < 0) {
    memcpy(targets, all, total * sizeof(all[0]));
    return total;
  }
  if ((size_t)card >= total) {
    fprintf(stderr, "%s: card%d not found (%zu card%s running: card0", g_prog, card, total, total == 1 ? "" : "s");
    if (total > 1) fprintf(stderr, "-card%zu", total - 1);
    fprintf(stderr, ")\n");
    return 0;
  }
  targets[0] = all[card];
  return 1;
}

/* GPU name of the worker on sock: monitor socket first, then the main socket. Empty when it does not answer. */
static void query_chip(const char *sock, char *chip, size_t cap) {
  chip[0] = '\0';
  fw_rm_hello_resp_t hr;
  uint16_t ver = 0;
  char mon[160];
  int fd = -1;
  if (snprintf(mon, sizeof(mon), "%s.mon", sock) < (int)sizeof(mon)) fd = try_hello_on(mon, &hr, &ver, NULL);
  if (fd < 0) fd = try_hello_on(sock, &hr, &ver, NULL);
  if (fd < 0) return;
  hr.chip_name[sizeof(hr.chip_name) - 1] = '\0';
  snprintf(chip, cap, "%s", hr.chip_name[0] ? hr.chip_name : "?");
  fw_rm_resp_t resp;
  (void)rm_rpc_ver_ex(fd, ver, RM_CMD_BYE, 0, 0, 0, &resp, NULL, 0);
  close(fd);
}

int fw_status_list_cards(const char *base_sock, const fw_hw_card_t *hw, size_t n_hw) {
  signal(SIGPIPE, SIG_IGN);
  fw_card_t workers[FW_MAX_CARDS];
  size_t n_workers = read_manifest(base_sock, workers, FW_MAX_CARDS);
  int have_manifest = n_workers > 0;
  if (!have_manifest && fw_status_probe_socket(base_sock)) {  /* a server started without --launch */
    snprintf(workers[0].sock, sizeof(workers[0].sock), "%s", base_sock);
    n_workers = 1;
  }
  size_t rows = n_workers > n_hw ? n_workers : n_hw;
  if (rows == 0) {
    printf("No cards attached to TinyGPUCompat.\n");
    return 0;
  }

  char chips[FW_MAX_CARDS][32];
  int sock_w = (int)strlen("SOCKET");
  for (size_t i = 0; i < rows; i++) {
    chips[i][0] = '\0';
    if (i < n_workers) {
      query_chip(workers[i].sock, chips[i], sizeof(chips[i]));
      if ((int)strlen(workers[i].sock) > sock_w) sock_w = (int)strlen(workers[i].sock);
    } else if ((int)strlen("not running") > sock_w) {
      sock_w = (int)strlen("not running");
    }
  }

  printf("%-6s  %-8s  %-*s  %-16s  %s\n", "CARD", "GPU", sock_w, "SOCKET", "ID", "PATH");
  for (size_t i = 0; i < rows && i < FW_MAX_CARDS; i++) {
    char label[16], id[20];
    snprintf(label, sizeof(label), "card%zu", i);
    const char *chip = i >= n_workers ? "-" : (chips[i][0] ? chips[i] : "no reply");
    const char *sock = i < n_workers ? workers[i].sock : "not running";
    if (i < n_hw) snprintf(id, sizeof(id), "%016llx", (unsigned long long)hw[i].id);
    else snprintf(id, sizeof(id), "-");
    printf("%-6s  %-8s  %-*s  %-16s  %s\n", label, chip, sock_w, sock, id, i < n_hw && hw[i].path ? hw[i].path : "-");
  }
  if (have_manifest && n_workers != n_hw) {
    fprintf(stderr, "note: %zu card%s attached but %zu worker%s running; restart the service to renumber cards\n",
            n_hw, n_hw == 1 ? "" : "s", n_workers, n_workers == 1 ? "" : "s");
  }
  return 0;
}

/* Prefix messages with the card name when more than one card is involved. */
static void begin_card(const fw_card_t *c, int named) {
  if (named) {
    snprintf(g_prog_card, sizeof(g_prog_card), "%s %s", g_prog_base, c->label);
    g_prog = g_prog_card;
  } else {
    g_prog = g_prog_base;
  }
}

static int send_power_set(int fd, uint64_t a0, uint64_t a1, uint64_t a2, const char *what) {
  fw_rm_resp_t resp;
  char err_msg[256];
  memset(err_msg, 0, sizeof(err_msg));
  if (rm_rpc_ex(fd, RM_CMD_POWER_SET, a0, a1, a2, &resp, err_msg, sizeof(err_msg) - 1) == 0) return 0;
  size_t elen = resp.payload_len < sizeof(err_msg) ? resp.payload_len : sizeof(err_msg) - 1;
  err_msg[elen] = '\0';
  fprintf(stderr, "%s: setting %s failed (status=%d%s%s)\n", g_prog, what, resp.status, elen ? ": " : "",
          elen ? err_msg : "");
  return -1;
}

static int set_one(const fw_card_t *c, int json_out, int do_mode, uint64_t mode, int do_limit,
                   uint32_t limit_mw) {
  fw_rm_hello_resp_t hr;
  g_proto_ver = FW_RM_PROTO_VER;
  int fd = open_hello_session(c->sock, 0, &hr);
  if (fd < 0) return fd == -2 ? 2 : 1;

  fw_rm_resp_t resp;
  int rc = 0;
  if (do_limit && !(hr.caps_mask & FW_RM_CAP_POWER_LIMIT)) {
    fprintf(stderr, "%s: the running server does not support power limits; install the updated server\n", g_prog);
    rc = 1;
  }
  if (!rc && do_mode && send_power_set(fd, mode, 0, FW_RM_POWER_SET_MODE, "power mode") < 0) rc = 1;
  if (!rc && do_limit && send_power_set(fd, 0, limit_mw, FW_RM_POWER_SET_LIMIT, "power limit") < 0) rc = 1;
  if (rc) {
    (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
    close(fd);
    return rc;
  }

  fw_rm_power_get_resp_t pg;
  memset(&pg, 0, sizeof(pg));
  int have_pg = g_proto_ver >= 2u && rm_rpc(fd, RM_CMD_POWER_GET, 0, &resp, &pg, sizeof(pg)) == 0 &&
                resp.payload_len == sizeof(pg);
  pg.mode_text[sizeof(pg.mode_text) - 1] = '\0';
  fw_rm_power_limits_resp_t pl;
  int have_pl = query_power_limits(fd, &hr, &pl) == 0;
  (void)rm_rpc(fd, RM_CMD_BYE, 0, &resp, NULL, 0);
  close(fd);

  if (json_out) {
    printf("{\"card\":\"%s\",\"chip\":\"%s\"", c->label, hr.chip_name);
    if (have_pg) {
      printf(",\"power_mode\":\"%s\",\"power_mode_id\":%u,\"power_confirmed\":%s", pg.mode_text, pg.mode,
             (pg.flags & FW_RM_POWER_FLAG_CONFIRMED) ? "true" : "false");
    }
    if (have_pl) print_limit_json(&pl);
    printf("}\n");
  } else {
    if (have_pg) printf("Power:    mode=%s\n", pg.mode_text);
    if (have_pl) print_limit_line(&pl);
  }
  return 0;
}

int fw_set_main(int argc, char **argv) {
  g_proto_ver = FW_RM_PROTO_VER;
  set_prog_name(argv, argc);

  const char *env_sock = getenv("TINYNV_FW_SOCK");
  const char *sock_path = (env_sock && *env_sock) ? env_sock : FW_RM_DEFAULT_SOCK;
  int json_out = 0;
  int do_mode = 0, do_limit = 0;
  int card = -1;
  uint64_t mode = FW_RM_POWER_MODE_DEFAULT;
  uint32_t limit_mw = 0;

  for (int i = 1; i < argc; i++) {
    const char *val = NULL;
    if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      print_set_usage(stdout, argv[0]);
      return 0;
    } else if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
      sock_path = argv[++i];
    } else if (strcmp(argv[i], "--json") == 0) {
      json_out = 1;
    } else if ((strcmp(argv[i], "--power") == 0 && i + 1 < argc && (val = argv[++i])) ||
               (strncmp(argv[i], "--power=", 8) == 0 && (val = argv[i] + 8))) {
      if (parse_power_mode_arg(val, &mode) != 0) {
        fprintf(stderr, "%s: invalid --power mode '%s' (expected default|limit|lock)\n", g_prog, val);
        return 2;
      }
      do_mode = 1;
    } else if ((strcmp(argv[i], "--power-limit") == 0 && i + 1 < argc && (val = argv[++i])) ||
               (strncmp(argv[i], "--power-limit=", 14) == 0 && (val = argv[i] + 14))) {
      if (strcmp(val, "default") == 0) {
        limit_mw = 0;
      } else if (fw_parse_watts(val, &limit_mw) != 0) {
        fprintf(stderr, "%s: invalid --power-limit '%s' (expected watts, e.g. 300, or default)\n", g_prog, val);
        return 2;
      }
      do_limit = 1;
    } else if (parse_card_arg(argv[i]) >= 0 && card < 0) {
      card = parse_card_arg(argv[i]);
    } else {
      if (argv[i][0] != '-') fprintf(stderr, "%s: unknown card '%s' (expected card0, card1, ...)\n", g_prog, argv[i]);
      print_set_usage(stderr, argv[0]);
      return 2;
    }
  }
  if (!do_mode && !do_limit) {
    print_set_usage(stderr, argv[0]);
    return 2;
  }

  signal(SIGPIPE, SIG_IGN);
  fw_card_t targets[FW_MAX_CARDS];
  size_t total = 0;
  size_t count = resolve_targets(sock_path, card, targets, &total);
  if (count == 0) return 2;
  int named = total > 1 || card >= 0;
  int rc = 0;
  for (size_t i = 0; i < count; i++) {
    begin_card(&targets[i], named);
    if (!json_out && named && i > 0) printf("\n");
    if (!json_out && named) printf("Card:     %s (%s)\n", targets[i].label, targets[i].sock);
    int r = set_one(&targets[i], json_out, do_mode, mode, do_limit, limit_mw);
    if (r > rc) rc = r;
  }
  return rc;
}

static int status_one(const fw_card_t *c, int json_out, int do_power_get) {
  fw_rm_hello_resp_t hr;
  g_proto_ver = FW_RM_PROTO_VER;
  int fd = open_hello_session(c->sock, 1, &hr);
  if (fd < 0) return fd == -2 ? 2 : 1;

  fw_rm_resp_t resp;
  fw_rm_mem_info_resp_t mi;
  memset(&mi, 0, sizeof(mi));
  fw_rm_gsp_info_resp_t gi;
  memset(&gi, 0, sizeof(gi));
  int have_gsp = 0;
  fw_rm_client_info_t clients[FW_RM_MAX_CLIENTS];
  int nclients = -1;
  if (json_out && !do_power_get && (hr.caps_mask & FW_RM_CAP_CLIENTS) &&
      rm_rpc(fd, RM_CMD_CLIENTS, 0, &resp, clients, sizeof(clients)) == 0 &&
      resp.payload_len <= sizeof(clients) && resp.payload_len % sizeof(clients[0]) == 0) {
    nclients = (int)(resp.payload_len / sizeof(clients[0]));
  }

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
  fw_rm_power_limits_resp_t pl;
  int have_limits = query_power_limits(fd, &hr, &pl) == 0;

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
    printf("{\"card\":\"%s\",", c->label);
    if (do_power_get) {
      printf("\"chip\":\"%s\"", hr.chip_name);
    } else {
      printf("\"chip\":\"%s\",\"chip_id\":\"0x%x\",\"fw\":\"%s\",\"boots\":%u,\"resets\":%u,"
             "\"vram_used_mib\":%.1f,\"vram_free_mib\":%.1f,\"vram_total_mib\":%.1f,"
             "\"bar_vis_free_mib\":%.1f,\"bar_vis_total_mib\":%.1f,"
             "\"dma_slots_in_use\":%u,\"dma_slots_total\":%u,\"dma_pinned_mib\":%.1f",
             hr.chip_name, hr.chip_id, hr.fw_ver, mi.boot_count, mi.reset_count,
             to_mib(pa_used), to_mib(mi.pa_free), to_mib(mi.pa_total),
             to_mib(mi.bar_vis_free), to_mib(mi.bar_vis_total),
             mi.dma_slots_in_use, mi.dma_slots_total, to_mib(mi.dma_pinned_bytes));
      printf(",\"physical_mib\":%.1f,\"bar1_mib\":%.1f", to_mib(hr.vram_total), to_mib(hr.bar1_size));
      if (nclients >= 0) {
        printf(",\"clients\":[");
        for (int i = 0; i < nclients; ++i) {
          printf("%s{\"pid\":%u,\"vram_bytes\":%llu}", i ? "," : "", clients[i].pid,
                 (unsigned long long)clients[i].vram_bytes);
        }
        printf("]");
      }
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
    if (have_limits) print_limit_json(&pl);
    if (clk_ok) {
      printf(",\"graphics_mhz\":%u,\"memory_mhz\":%u,\"sm_mhz\":%u,\"video_mhz\":%u",
             sr.graphics_mhz, sr.memory_mhz, sr.sm_mhz, sr.video_mhz);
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
    if (have_limits) print_limit_line(&pl);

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

int fw_status_main(int argc, char **argv) {
  g_proto_ver = FW_RM_PROTO_VER;
  set_prog_name(argv, argc);

  const char *env_sock = getenv("TINYNV_FW_SOCK");
  const char *sock_path = (env_sock && *env_sock) ? env_sock : FW_RM_DEFAULT_SOCK;
  int json_out = 0;
  int do_power_get = 0;
  int card = -1;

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
    } else if (strcmp(argv[i], "--power") == 0 || strncmp(argv[i], "--power=", 8) == 0 ||
               strcmp(argv[i], "--power-limit") == 0 || strncmp(argv[i], "--power-limit=", 14) == 0) {
      const char *opt = argv[i];
      const char *val = strchr(opt, '=') ? strchr(opt, '=') + 1 : (i + 1 < argc ? argv[i + 1] : "VALUE");
      int is_limit = strncmp(opt, "--power-limit", 13) == 0;
      const char *card_hint = "";
      for (int j = 1; j < argc; j++) {
        if (parse_card_arg(argv[j]) >= 0) card_hint = argv[j];
      }
      fprintf(stderr, "%s: status only displays information; use '%s set %s%s%s %s'\n", g_prog, g_prog,
              card_hint, *card_hint ? " " : "", is_limit ? "--power-limit" : "--power", val);
      return 2;
    } else if (parse_card_arg(argv[i]) >= 0 && card < 0) {
      card = parse_card_arg(argv[i]);
    } else if (argv[i][0] == '/') {
      sock_path = argv[i];  /* legacy positional socket path */
    } else {
      if (argv[i][0] != '-') fprintf(stderr, "%s: unknown card '%s' (expected card0, card1, ...)\n", g_prog, argv[i]);
      print_usage(stderr, argv[0]);
      return 2;
    }
  }

  signal(SIGPIPE, SIG_IGN);
  fw_card_t targets[FW_MAX_CARDS];
  size_t total = 0;
  size_t count = resolve_targets(sock_path, card, targets, &total);
  if (count == 0) return 2;
  int named = total > 1 || card >= 0;
  int rc = 0;
  for (size_t i = 0; i < count; i++) {
    begin_card(&targets[i], named);
    if (!json_out && named && i > 0) printf("\n");
    if (!json_out && named) printf("Card:     %s (%s)\n", targets[i].label, targets[i].sock);
    int r = status_one(&targets[i], json_out, do_power_get);
    if (r > rc) rc = r;
  }
  return rc;
}
