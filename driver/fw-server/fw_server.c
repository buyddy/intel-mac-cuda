/*
 * tinygpu-fw-server: firmware-owning GPU compat server.
 *
 * Opens TinyGPUCompat once, boots GSP-RM + golden context + sensors, binds
 * /tmp/tinygpu-fw.sock, multiplexes TNRM sessions on one firmware owner, and
 * cleans up on RM_CMD_BYE or abrupt client death (SIGKILL)
 * without resetting the card, and cleanly unloads GSP-RM (WPR2 == 0) on
 * SIGINT/SIGTERM.
 */
#include "fw_core.h"
#include "fw_ioreg.h"
#include "fw_lock.h"
#include "fw_plat.h"
#include "fw_proto.h"
#include "fw_server.h"
#include "fw_session.h"
#include "fw_status.h"
#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop_sig = 0;
static int g_supervised;

static volatile pid_t g_stop_pid = 0; /* sender of the stop signal, when the kernel says so (diagnostics) */

static void on_stop_signal(int sig, siginfo_t *si, void *ctx) {
  (void)ctx;
  g_stop_pid = si ? si->si_pid : 0;
  g_stop_sig = sig;
}

static void on_hardware_gone(void *ctx) {
  (void)ctx;
  static const char msg[] = "fw-server: GPU hardware terminated, exiting\n";
  (void)write(STDERR_FILENO, msg, sizeof(msg) - 1);
  _exit(0);
}

static void install_signals(void) {
  signal(SIGPIPE, SIG_IGN);

  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = on_stop_signal;
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);
  /* Do not set SA_RESTART so poll()/accept()/recv() wake immediately on signal. */
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
}

static int create_listen_socket(const char *sock_path) {
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  if (strlen(sock_path) >= sizeof(addr.sun_path)) {
    fprintf(stderr, "fw-server: socket path too long: %s\n", sock_path);
    return -1;
  }

  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    perror("fw-server: socket");
    return -1;
  }

  addr.sun_family = AF_UNIX;
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
  struct stat st;
  if (lstat(sock_path, &st) == 0) {
    if (!S_ISSOCK(st.st_mode) || unlink(sock_path)) {
      fprintf(stderr, "fw-server: cannot replace socket path %s\n", sock_path);
      close(fd);
      return -1;
    }
  }

  if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
    perror("fw-server: bind");
    close(fd);
    return -1;
  }
  if (listen(fd, FW_MAX_CLIENTS) < 0) {
    perror("fw-server: listen");
    close(fd);
    unlink(sock_path);
    return -1;
  }
  return fd;
}

/* Socket framing is incremental. A client with a partial request or reply
 * cannot block unrelated sessions or the read-only monitor. */
#define FW_MONITOR_CLIENTS 4u
#define FW_REPLY_PAYLOAD 4096u

typedef struct {
  int fd;
  int monitor;
  int hello_done;
  uint16_t proto_ver;
  fw_session_t session;
  fw_rm_req_t req;
  size_t header_read;
  uint8_t *payload;
  size_t payload_read;
  uint8_t reply[sizeof(fw_rm_resp_t) + FW_REPLY_PAYLOAD];
  size_t reply_size;
  size_t reply_sent;
  int send_fd;
  int recv_fd;          /* an fd that came with the request being read (RM_CMD_SYSMEM_IMPORT), or -1 */
  int close_after_reply;
} fw_conn_t;

/* Reads into buf; an fd passed alongside (SCM_RIGHTS) lands in *fd_in, replacing (and closing) any earlier one, and
 * a message carrying more than one is refused. */
static int receive_part(int fd, void *buf, size_t len, size_t *off, int *fd_in) {
  while (*off < len && !g_stop_sig) {
    struct iovec iov = {.iov_base = (uint8_t *)buf + *off, .iov_len = len - *off};
    union {
      struct cmsghdr align;
      char bytes[CMSG_SPACE(2 * sizeof(int))];
    } control;
    struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = control.bytes,
                         .msg_controllen = sizeof(control.bytes)};
    ssize_t n = recvmsg(fd, &msg, 0);
    if (n >= 0) {
      int bad = (msg.msg_flags & MSG_CTRUNC) != 0;
      for (struct cmsghdr *h = CMSG_FIRSTHDR(&msg); h; h = CMSG_NXTHDR(&msg, h)) {
        if (h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS) continue;
        size_t nfd = (h->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        int fds[2] = {-1, -1};
        memcpy(fds, CMSG_DATA(h), (nfd < 2 ? nfd : 2) * sizeof(int));
        if (nfd == 1 && !bad) {
          if (*fd_in >= 0) close(*fd_in);
          *fd_in = fds[0];
        } else {
          for (size_t k = 0; k < nfd && k < 2; k++) close(fds[k]);
          bad = 1;
        }
      }
      if (bad) return -1;
    }
    if (n > 0) *off += (size_t)n;
    else if (n < 0 && errno == EINTR) continue;
    else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
    else return -1;
  }
  return g_stop_sig ? -1 : 1;
}

static int receive_request(fw_conn_t *c) {
  int rc = receive_part(c->fd, &c->req, sizeof(c->req), &c->header_read, &c->recv_fd);
  if (rc <= 0) return rc;
  if (c->req.payload_len == 0) return 1;
  if (c->req.payload_len > (c->monitor ? FW_REPLY_PAYLOAD : FW_RM_MAX_PAYLOAD)) return -1;
  if (!c->payload) {
    c->payload = malloc(c->req.payload_len);
    if (!c->payload) return -1;
  }
  return receive_part(c->fd, c->payload, c->req.payload_len, &c->payload_read, &c->recv_fd);
}

static int flush_reply(fw_conn_t *c) {
  while (c->reply_sent < c->reply_size && !g_stop_sig) {
    struct iovec iov = {
      .iov_base = c->reply + c->reply_sent,
      .iov_len = c->reply_size - c->reply_sent,
    };
    struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1};
    union {
      struct cmsghdr align;
      char bytes[CMSG_SPACE(sizeof(int))];
    } control = {0};
    if (c->send_fd >= 0 && c->reply_sent == 0) {
      msg.msg_control = control.bytes;
      msg.msg_controllen = sizeof(control.bytes);
      struct cmsghdr *hdr = CMSG_FIRSTHDR(&msg);
      hdr->cmsg_level = SOL_SOCKET;
      hdr->cmsg_type = SCM_RIGHTS;
      hdr->cmsg_len = CMSG_LEN(sizeof(int));
      memcpy(CMSG_DATA(hdr), &c->send_fd, sizeof(c->send_fd));
    }
    ssize_t n = sendmsg(c->fd, &msg, 0);
    if (n > 0) c->reply_sent += (size_t)n;
    else if (n < 0 && errno == EINTR) continue;
    else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
    else return -1;
  }
  c->reply_size = c->reply_sent = 0;
  c->send_fd = -1;
  return c->close_after_reply || g_stop_sig ? -1 : 0;
}

static void mon_set_err(fw_rm_resp_t *resp, int err_neg, const char *msg, void *buf, size_t cap) {
  resp->status = err_neg;
  resp->payload_len = 0;
  if (msg && msg[0] && buf && cap > 0) {
    size_t len = strlen(msg);
    if (len >= cap) len = cap - 1;
    memcpy(buf, msg, len);
    ((char *)buf)[len] = '\0';
    resp->payload_len = (uint32_t)len;
  }
}

#ifdef LOCAL_PEERPID
/* The event loop owns the sessions. Take a snapshot between requests without
 * querying the GPU or accepting a client-supplied PID. */
static int client_snapshot(int monitor_fd, const fw_conn_t *clients, unsigned count,
                           void *buf, uint32_t *bytes) {
  uid_t uid;
  gid_t gid;
  if (getpeereid(monitor_fd, &uid, &gid) != 0) return FW_RM_ERR_ACCESS;
  _Static_assert(FW_MAX_CLIENTS * sizeof(fw_rm_client_info_t) <= FW_REPLY_PAYLOAD, "client reply size");
  for (unsigned i = 0; i < count; ++i) {
    const fw_conn_t *c = &clients[i];
    if (c->fd < 0 || !c->session.hello_done || c->session.bye_done) continue;
    uid_t owner;
    if (getpeereid(c->fd, &owner, &gid) != 0) return FW_RM_ERR_NODATA;
    if (owner != uid) continue;
    pid_t pid;
    socklen_t len = sizeof(pid);
    if (getsockopt(c->fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &len) ||
        len != sizeof(pid) || pid <= 0) return FW_RM_ERR_NODATA;
    fw_rm_client_info_t info = {
      .pid = (uint32_t)pid,
      .vram_bytes = c->session.vram_used + c->session.bar_used,
    };
    memcpy((uint8_t *)buf + *bytes, &info, sizeof(info));
    *bytes += sizeof(info);
  }
  return FW_RM_OK;
}
#endif

static fw_rm_resp_t monitor_request(fw_core_t *core, fw_conn_t *c, const fw_conn_t *clients,
                                   void *resp_buf) {
  fw_rm_req_t req = c->req;
  fw_rm_resp_t resp = {0};
  if (req.magic != FW_RM_MAGIC ||
      req.version < FW_RM_PROTO_MIN_VER || req.version > FW_RM_PROTO_VER ||
      (c->hello_done && req.version != c->proto_ver)) {
    mon_set_err(&resp, FW_RM_ERR_PROTO, "bad TNRM magic or version", resp_buf, FW_REPLY_PAYLOAD);
  } else if (!c->hello_done && req.cmd != RM_CMD_HELLO && req.cmd != RM_CMD_BYE) {
    mon_set_err(&resp, FW_RM_ERR_INVALID, "expected RM_CMD_HELLO first", resp_buf, FW_REPLY_PAYLOAD);
  } else {
    switch (req.cmd) {
    case RM_CMD_HELLO:
      if (req.a0 < FW_RM_PROTO_MIN_VER || req.a0 > FW_RM_PROTO_VER || req.a0 != req.version) {
        mon_set_err(&resp, FW_RM_ERR_PROTO, "unsupported client protocol version", resp_buf, FW_REPLY_PAYLOAD);
      } else {
        fw_rm_hello_resp_t hr;
        int rc = fw_core_fill_hello(core, 0, &hr);
        if (rc != FW_RM_OK) {
          mon_set_err(&resp, rc, "GPU not ready", resp_buf, FW_REPLY_PAYLOAD);
        } else {
#ifdef LOCAL_PEERPID
          hr.caps_mask |= FW_RM_CAP_CLIENTS;
#endif
          memcpy(resp_buf, &hr, sizeof(hr));
          resp.payload_len = sizeof(hr);
          c->proto_ver = (uint16_t)req.a0;
          resp.r0 = c->proto_ver;
          resp.r1 = hr.caps_mask;
          c->hello_done = 1;
        }
      }
      break;
    case RM_CMD_BYE:
      resp.status = FW_RM_OK;
      break;
#ifdef LOCAL_PEERPID
    case RM_CMD_CLIENTS:
      resp.status = client_snapshot(c->fd, clients, core->max_clients, resp_buf, &resp.payload_len);
      if (resp.status != FW_RM_OK) resp.payload_len = 0;
      break;
#endif
    case RM_CMD_MEM_INFO: {
      fw_rm_mem_info_resp_t mi;
      int rc = fw_core_fill_mem_info(core, &mi);
      if (rc != FW_RM_OK) mon_set_err(&resp, rc, "GPU not ready", resp_buf, FW_REPLY_PAYLOAD);
      else {
        memcpy(resp_buf, &mi, sizeof(mi));
        resp.payload_len = sizeof(mi);
        resp.r0 = mi.pa_free;
        resp.r1 = mi.pa_total;
      }
      break;
    }
    case RM_CMD_GSP_INFO: {
      fw_rm_gsp_info_resp_t gi;
      int rc = fw_core_fill_gsp_info(core, &gi);
      if (rc != FW_RM_OK) mon_set_err(&resp, rc, "GPU not ready", resp_buf, FW_REPLY_PAYLOAD);
      else {
        memcpy(resp_buf, &gi, sizeof(gi));
        resp.payload_len = sizeof(gi);
        resp.r0 = gi.free_heap;
        resp.r1 = gi.wpr2_hi;
      }
      break;
    }
    case RM_CMD_SENSORS_READ: {
      fw_rm_sensors_resp_t sr;
      int rc = fw_core_fill_sensors(core, &sr);
      if (rc != FW_RM_OK) mon_set_err(&resp, rc, tinynv_last_error(), resp_buf, FW_REPLY_PAYLOAD);
      else {
        memcpy(resp_buf, &sr, sizeof(sr));
        resp.payload_len = sizeof(sr);
      }
      break;
    }
    case RM_CMD_POWER_GET: {
      if (req.a0 == FW_RM_POWER_GET_LIMITS) {
        fw_rm_power_limits_resp_t pl;
        int rc = fw_core_fill_power_limits(core, &pl);
        if (rc != FW_RM_OK) {
          mon_set_err(&resp, rc, "GPU not ready", resp_buf, FW_REPLY_PAYLOAD);
        } else {
          memcpy(resp_buf, &pl, sizeof(pl));
          resp.payload_len = sizeof(pl);
          resp.r0 = pl.requested_mw;
          resp.r1 = pl.enforced_mw;
        }
        break;
      }
      fw_rm_power_get_resp_t pg;
      int rc = fw_core_fill_power_get(core, &pg);
      if (rc != FW_RM_OK) {
        mon_set_err(&resp, rc, "GPU not ready", resp_buf, FW_REPLY_PAYLOAD);
      } else {
        resp.r0 = pg.mode;
        resp.r1 = pg.readback_mode;
        if (c->proto_ver >= 2u || req.a0 == FW_RM_POWER_GET_EXT) {
          memcpy(resp_buf, &pg, sizeof(pg));
          resp.payload_len = sizeof(pg);
        } else {
          memcpy(resp_buf, &pg.sensors, sizeof(pg.sensors));
          resp.payload_len = sizeof(pg.sensors);
        }
      }
      break;
    }
    default:
      mon_set_err(&resp, FW_RM_ERR_ACCESS, "read-only monitor socket", resp_buf, FW_REPLY_PAYLOAD);
      break;
    }
  }
  return resp;
}

static int service_connection(fw_core_t *core, fw_conn_t *c, const fw_conn_t *clients) {
  if (c->reply_size) return flush_reply(c);
  int rc = receive_request(c);
  if (rc <= 0) return rc;
  fw_rm_resp_t resp;
  void *resp_buf = c->reply + sizeof(resp);
  int posted = 0;
  if (c->monitor) {
    resp = monitor_request(core, c, clients, resp_buf);
    c->close_after_reply = (c->req.cmd == RM_CMD_BYE);
  } else {
    c->session.recv_fd = c->recv_fd;
    fw_session_handle_req(&c->session, &c->req, c->payload,
                          &resp, resp_buf, FW_REPLY_PAYLOAD, &c->send_fd);
    c->session.recv_fd = -1;
    posted = (c->req.cmd == RM_CMD_SUBMIT_KICK && (c->req.flags & FW_RM_FLAG_POSTED));
    c->close_after_reply = c->session.bye_done;
  }
  free(c->payload);
  c->payload = NULL;
  c->header_read = c->payload_read = 0;
  if (c->recv_fd >= 0) close(c->recv_fd); /* whatever the request did with it, it was only lent */
  c->recv_fd = -1;
  if (posted) return 0;
  memcpy(c->reply, &resp, sizeof(resp));
  c->reply_size = sizeof(resp) + resp.payload_len;
  return flush_reply(c);
}

static void disconnect(fw_conn_t *c) {
  close(c->fd);
  if (c->recv_fd >= 0) close(c->recv_fd);
  c->recv_fd = -1;
  free(c->payload);
  if (!c->monitor) {
    fw_session_t *s = &c->session;
    int rc = fw_session_cleanup(s);
    fprintf(stderr, "fw-server: session %u closed (%s, cleanup=%s, resets=%u)\n",
            s->session_seq, s->bye_done ? "bye" : "disconnect/killed",
            rc == 0 ? "ok" : "error", s->core->reset_count);
  }
  c->fd = -1;
}

static int accept_connection(fw_core_t *core, int listener, fw_conn_t *conns,
                             unsigned limit, uint32_t *session_seq) {
  int fd = accept(listener, NULL, NULL);
  if (fd < 0) return 0;

  unsigned i = 0;
  while (i < limit && conns[i].fd >= 0) i++;
  if (i == limit) {
    if (session_seq) fprintf(stderr, "fw-server: rejected concurrent client (GPU in use)\n");
    close(fd);
    return 0;
  }

  if (fcntl(fd, F_SETFL, O_NONBLOCK) < 0) {
    close(fd);
    return 0;
  }
  fw_conn_t *c = &conns[i];
  memset(c, 0, sizeof(*c));
  c->fd = fd;
  c->send_fd = -1;
  c->recv_fd = -1;
  c->monitor = (session_seq == NULL);
  if (c->monitor) return 0;

  int bufsize = 1 << 20;
  setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
  setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));
  if (fw_session_begin(core, ++*session_seq, &c->session)) {
    fprintf(stderr, "fw-server: failed to initialize session %u\n", *session_seq);
    close(fd);
    c->fd = -1;
    return 0;
  }
  fprintf(stderr, "fw-server: session %u connected\n", *session_seq);
  return 1;
}

#define FW_IOREG_PERIOD_NS 2000000000ULL

static void publish_ioreg_now(fw_core_t *core, fw_ioreg_pub_t *pub, int client_connected,
                              uint32_t session_seq, int shutting_down,
                              const fw_plat_t *plat, uint64_t *last_pub_ns) {
  if (!fw_ioreg_pub_active(pub)) return;
  fw_ioreg_snapshot_t snap;
  if (fw_ioreg_collect(core, client_connected, session_seq, shutting_down, &snap) == 0) {
    fw_ioreg_pub_update(pub, &snap);
  }
  if (last_pub_ns && plat && plat->ops && plat->ops->now_ns) {
    *last_pub_ns = plat->ops->now_ns();
  }
}

static void maybe_publish_ioreg(fw_core_t *core, fw_ioreg_pub_t *pub, int client_connected,
                                uint32_t session_seq, const fw_plat_t *plat, uint64_t *last_pub_ns) {
  if (!fw_ioreg_pub_active(pub) || !plat || !plat->ops || !plat->ops->now_ns || !last_pub_ns) return;
  uint64_t now = plat->ops->now_ns();
  if (now - *last_pub_ns >= FW_IOREG_PERIOD_NS) {
    publish_ioreg_now(core, pub, client_connected, session_seq, 0, plat, last_pub_ns);
  }
}

int fw_server_run(fw_core_t *core, int server_fd, int mon_fd, fw_ioreg_pub_t *ioreg_pub) {
  install_signals();
  fw_plat_t *plat = core->plat;
  int rc = 0;
  uint64_t last_pub_ns = 0;
  publish_ioreg_now(core, ioreg_pub, 0, 0, 0, plat, &last_pub_ns);
  uint32_t session_seq = 0;
  fw_conn_t conns[FW_MAX_CLIENTS + FW_MONITOR_CLIENTS];
  unsigned conn_count = core->max_clients + FW_MONITOR_CLIENTS;
  for (unsigned i = 0; i < conn_count; i++) conns[i].fd = -1;

  while (!g_stop_sig && core->booted) {
    struct pollfd pfds[2 + FW_MAX_CLIENTS + FW_MONITOR_CLIENTS] = {
        {.fd = server_fd, .events = POLLIN},
        {.fd = mon_fd, .events = POLLIN},
    };
    for (unsigned i = 0; i < conn_count; i++) {
      pfds[i + 2] = (struct pollfd){
        .fd = conns[i].fd,
        .events = conns[i].fd >= 0 && conns[i].reply_size ? POLLOUT : POLLIN,
      };
    }
    int r = poll(pfds, conn_count + 2, 1000);
    if (g_stop_sig) break;
    if (g_supervised && getppid() == 1) {
      fprintf(stderr, "fw-server: launcher exited, unloading firmware\n");
      break;
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      perror("fw-server: poll");
      rc = 1;
      break;
    }

    unsigned before = core->active_sessions;
    for (unsigned i = 0; i < conn_count && !core->recovery_pending && core->booted; i++) {
      if (!pfds[i + 2].revents) continue;
      if (service_connection(core, &conns[i], conns) < 0 ||
          (pfds[i + 2].revents & (POLLERR | POLLHUP | POLLNVAL))) {
        disconnect(&conns[i]);
      }
    }
    if (core->recovery_pending) {
      for (unsigned i = 0; i < conn_count; i++) {
        if (conns[i].fd >= 0) disconnect(&conns[i]);
      }
      if (core->booted && core->recovery_pending && fw_core_recover(core)) {
        rc = 1;
        break;
      }
    }
    if (!core->booted) {
      rc = 1;
      break;
    }

    int connected = 0;
    if (pfds[0].revents & POLLIN) {
      connected = accept_connection(core, server_fd, conns, core->max_clients, &session_seq);
    }
    if (pfds[1].revents & POLLIN) {
      (void)accept_connection(core, mon_fd, conns + core->max_clients, FW_MONITOR_CLIENTS, NULL);
    }
    if (r == 0) fw_core_idle_tick(core);
    if (connected || before != core->active_sessions) {
      publish_ioreg_now(core, ioreg_pub, core->active_sessions != 0, session_seq, 0, plat, &last_pub_ns);
    } else {
      maybe_publish_ioreg(core, ioreg_pub, core->active_sessions != 0, session_seq, plat, &last_pub_ns);
    }
  }

  if (g_stop_sig) {
    fprintf(stderr, "fw-server: received signal %d from pid %d, unloading firmware...\n",
            (int)g_stop_sig, (int)g_stop_pid);
  }
  publish_ioreg_now(core, ioreg_pub, 0, session_seq, 1, plat, &last_pub_ns);
  for (unsigned i = 0; i < conn_count; i++) {
    if (conns[i].fd >= 0) disconnect(&conns[i]);
  }
  return rc;
}

/*
 * --boot-test: boot GSP-RM once, unload it cleanly (WPR2 must read zero afterwards), print one result line and exit.
 * It never binds a socket and never stays running, so it is the card check to use before and after a real-card run.
 */
static int boot_core(fw_core_t *core, fw_plat_t *plat) {
  return fw_core_boot(core, plat);
}

static int forced_absent(void) {
  const char *force = getenv("TINYGPU_FORCE_ABSENT");
  return force && strcmp(force, "1") == 0;
}

static int check_card_present(uint64_t id) {
  if (forced_absent()) return 0;
#if defined(__APPLE__) && !defined(FW_USE_STUB_PLAT)
  fw_iokit_card_t *cards = NULL;
  size_t count = 0;
  if (fw_iokit_list_cards(&cards, &count)) return -1;
  int found = !id && count != 0;
  for (size_t i = 0; i < count; i++) found |= (cards[i].id == id);
  free(cards);
  return found;
#else
  return 1;
#endif
}

#if defined(__APPLE__) && !defined(FW_USE_STUB_PLAT)
extern char **environ;

typedef struct {
  pid_t pid;
  char socket[sizeof(((struct sockaddr_un *)0)->sun_path)];
} fw_worker_t;

static int spawn_worker(char **args, fw_worker_t *worker) {
  int pipe_fds[2];
  if (pipe(pipe_fds)) return -1;
  for (int i = 0; i < 2; i++) {
    if (fcntl(pipe_fds[i], F_SETFD, FD_CLOEXEC) == -1) {
      close(pipe_fds[0]);
      close(pipe_fds[1]);
      return -1;
    }
  }
  const int child_ready_fd = 3;  /* --ready-fd passed below */
  posix_spawn_file_actions_t actions;
  int rc = posix_spawn_file_actions_init(&actions);
  if (!rc) {
    rc = posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], child_ready_fd);
    if (!rc) rc = posix_spawnp(&worker->pid, args[0], &actions, NULL, args, environ);
    posix_spawn_file_actions_destroy(&actions);
  }
  close(pipe_fds[1]);
  if (rc) {
    close(pipe_fds[0]);
    errno = rc;
    return -1;
  }

  struct pollfd ready = {.fd = pipe_fds[0], .events = POLLIN};
  char byte;
  rc = g_stop_sig ? -1 : poll(&ready, 1, 120000);
  int ok = rc > 0 && read(ready.fd, &byte, 1) == 1 && byte == 'R';
  close(ready.fd);
  if (!ok) errno = rc == 0 ? ETIMEDOUT : (g_stop_sig ? EINTR : EIO);
  return ok ? 0 : -1;
}

static int publish_devices(const char *path, const fw_worker_t *workers, size_t count, uint64_t client_vram_limit) {
  char tmp[256];
  snprintf(tmp, sizeof(tmp), "%s.XXXXXX", path);
  int fd = mkstemp(tmp);
  if (fd < 0) return -1;
  FILE *out = fdopen(fd, "w");
  int failed = !out;
  if (out) {
    if (fprintf(out, "TINYNV_DEVICES_V1 %" PRIu64 "\n", client_vram_limit) < 0) failed = 1;
    for (size_t i = 0; i < count; i++) {
      if (fprintf(out, "%s\n", workers[i].socket) < 0) failed = 1;
    }
    if (fchmod(fd, 0644)) failed = 1;
    if (fclose(out)) failed = 1;
  } else {
    close(fd);
  }
  if (!failed && rename(tmp, path) == 0) return 0;
  unlink(tmp);
  return -1;
}

static int launch_workers(int argc, char **argv, const char *sock, int list_only, uint64_t client_vram_limit) {
  fw_iokit_card_t *cards = NULL;
  size_t count = 0;
  if (!forced_absent() && fw_iokit_list_cards(&cards, &count)) {
    fprintf(stderr, "fw-server: IOKit card enumeration failed\n");
    return 1;
  }
  if (list_only) {
    fw_hw_card_t *hw = count ? calloc(count, sizeof(*hw)) : NULL;
    if (count && !hw) {
      free(cards);
      return 1;
    }
    for (size_t i = 0; i < count; i++) hw[i] = (fw_hw_card_t){.id = cards[i].id, .path = cards[i].path};
    int rc = fw_status_list_cards(sock, hw, count);
    free(hw);
    free(cards);
    return rc;
  }
  if (!count) {
    free(cards);
    printf("tinygpu-fw-server: no NVIDIA card with TinyGPUCompat attached; nothing to do\n");
    return 0;
  }

  if (sock[0] != '/' || strchr(sock, '\n') || strlen(sock) >= sizeof(((fw_worker_t *)0)->socket)) {
    fprintf(stderr, "fw-server: --launch requires a valid absolute socket path\n");
    free(cards);
    return 2;
  }
  char manifest[128], lock_path[144];
  snprintf(manifest, sizeof(manifest), "%s.devices", sock);
  snprintf(lock_path, sizeof(lock_path), "%s.lock", manifest);
  int lock = fw_lock(lock_path);
  if (lock < 0) {
    fprintf(stderr, "fw-server: cannot claim %s: %s\n", lock_path, strerror(errno));
    free(cards);
    return 1;
  }

  unlink(manifest);  /* Discard discovery left behind by a killed launcher. */

  fw_worker_t *workers = calloc(count, sizeof(*workers));
  char **args = calloc((size_t)argc + 7, sizeof(*args));
  int failed = !workers || !args;
  if (failed) goto done;

  int n = 0;
  args[n++] = argv[0];
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--launch") && strcmp(argv[i], "--if-present")) args[n++] = argv[i];
  }
  char id[17];
  args[n++] = "--device-id";
  args[n++] = id;
  args[n++] = "--ready-fd";
  args[n++] = "3";
  args[n++] = "--sock";

  for (size_t i = 0; i < count; i++) {
    int len = i == 0 ? snprintf(workers[i].socket, sizeof(workers[i].socket), "%s", sock)
                     : snprintf(workers[i].socket, sizeof(workers[i].socket), "%s.%zu", sock, i);
    if (len < 0 || (size_t)len + 4 >= sizeof(workers[i].socket)) {
      fprintf(stderr, "fw-server: socket path too long for card %zu\n", i);
      failed = 1;
      break;
    }
    snprintf(id, sizeof(id), "%016" PRIx64, cards[i].id);
    args[n] = workers[i].socket;
    if (g_stop_sig) break;
    if (spawn_worker(args, &workers[i])) {
      if (!g_stop_sig) fprintf(stderr, "fw-server: card %s failed to start: %s\n", id, strerror(errno));
      failed = !g_stop_sig;
      break;
    }
    fprintf(stderr, "fw-server: CUDA%zu card %s on %s\n", i, id, workers[i].socket);
  }

  if (!failed && !g_stop_sig) {
    if (publish_devices(manifest, workers, count, client_vram_limit)) {
      fprintf(stderr, "fw-server: cannot publish %s: %s\n", manifest, strerror(errno));
      failed = 1;
    } else {
      while (!g_stop_sig) {
        pid_t exited = waitpid(-1, NULL, WNOHANG);
        if (exited != 0) {
          for (size_t i = 0; i < count; i++) {
            if (workers[i].pid == exited) workers[i].pid = 0;
          }
          if (exited < 0 && errno == EINTR) continue;
          if (!g_stop_sig) fprintf(stderr, "fw-server: a card worker exited; stopping the launcher\n");
          failed = !g_stop_sig;
          break;
        }
        poll(NULL, 0, 200);
      }
    }
  }

done:
  unlink(manifest);
  if (workers) {
    for (size_t i = 0; i < count; i++) {
      if (workers[i].pid > 0) kill(workers[i].pid, SIGTERM);
    }
    for (size_t i = 0; i < count; i++) {
      if (workers[i].pid <= 0) continue;
      int status;
      pid_t reaped;
      do { reaped = waitpid(workers[i].pid, &status, 0); } while (reaped < 0 && errno == EINTR);
      if (reaped < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) failed = 1;
    }
  }
  close(lock);
  free(args);
  free(workers);
  free(cards);
  return failed ? 1 : 0;
}
#endif

static int parse_power_mode(const char *s, int *mode_out) {
  if (!strcmp(s, "default")) { *mode_out = FW_RM_POWER_MODE_DEFAULT; return 0; }
  if (!strcmp(s, "limit"))   { *mode_out = FW_RM_POWER_MODE_LIMIT;   return 0; }
  if (!strcmp(s, "lock"))    { *mode_out = FW_RM_POWER_MODE_LOCK;    return 0; }
  return -1;
}

static int run_boot_test(fw_plat_t *plat, int power_mode, int power_explicit, uint32_t power_limit_mw) {
  fw_core_t core;
  memset(&core, 0, sizeof(core));
  core.power_mode = power_mode;
  core.power_explicit = power_explicit;
  core.power_limit_mw = power_limit_mw;
  int boot_rc = boot_core(&core, plat);
  int shut_rc = fw_core_shutdown(&core);
  plat->ops->close(plat);
  printf("boot-test: boot=%s unload=%s (WPR2 %s)\n", boot_rc ? "FAIL" : "OK", shut_rc ? "FAIL" : "OK",
         shut_rc ? "not verified zero" : "zero");
  fflush(stdout);
  return (boot_rc || shut_rc) ? 1 : 0;
}

static const fw_plat_ops_t *default_plat_ops(void) {
#if defined(FW_USE_STUB_PLAT)
  return fw_plat_stub_ops();
#elif defined(__APPLE__)
  return fw_plat_iokit_ops();
#elif defined(__linux__)
  return fw_plat_sysfs_ops();
#else
  return fw_plat_stub_ops();
#endif
}

static int parse_bool_flag(const char *s, int *out) {
  if (!strcmp(s, "1") || !strcmp(s, "on") || !strcmp(s, "true") || !strcmp(s, "yes")) {
    *out = 1;
    return 0;
  }
  if (!strcmp(s, "0") || !strcmp(s, "off") || !strcmp(s, "false") || !strcmp(s, "no")) {
    *out = 0;
    return 0;
  }
  return -1;
}

static int parse_limit(const char *s, uint64_t max, uint64_t *out) {
  if (*s < '0' || *s > '9') return -1;
  char *end;
  errno = 0;
  unsigned long long value = strtoull(s, &end, 10);
  if (errno || *end || value == 0 || value > max) return -1;
  *out = value;
  return 0;
}

static void print_usage(FILE *fp, const char *prog) {
  fprintf(fp,
          "usage: %s --version\n"
          "       %s [--if-present] [--wait-existing] [--boot-test] [--max-clients N] [--client-vram-mib N]\n"
          "          [--client-dma-mib N]\n"
          "          [--power default|limit|lock] [--power-limit WATTS] [--[no-]publish-ioreg]\n"
          "          [--sock PATH | SOCK_PATH] [--launch | --list-cards | --device-id HEX]\n"
          "          --max-clients allows 1-%u concurrent jobs per card (default %u)\n"
          "          --client-dma-mib caps the pinned host memory one job may hold in MiB (default 1024)\n"
          "       %s status [cardN] [--json] [--power-get] [--sock PATH]\n"
          "       %s set [cardN] [--power default|limit|lock] [--power-limit WATTS|default] [--json] [--sock PATH]\n"
          "          cardN is the CUDA ordinal (card0 = CUDA0); without it, status and set cover every card\n",
          prog, prog, FW_MAX_CLIENTS, FW_DEFAULT_CLIENTS, prog, prog);
}

int main(int argc, char **argv) {
  if (argc >= 2 && (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "version") == 0)) {
    printf("tinygpu-fw-server %s (%s)\n", FW_SERVER_VERSION, tinynv_build_id());
    return 0;
  }
  if (argc >= 2 && strcmp(argv[1], "set") == 0) {
    argv[1] = argv[0];
    return fw_set_main(argc - 1, argv + 1);
  }
  int is_status = 0;
  if (argc >= 2 && strcmp(argv[1], "status") == 0) {
    is_status = 1;
  } else {
    for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--status") == 0) {
        is_status = 1;
        break;
      }
    }
  }
  if (is_status) {
    char **sub_argv = calloc((size_t)argc + 1u, sizeof(char *));
    if (!sub_argv) return 1;
    int sub_argc = 0;
    sub_argv[sub_argc++] = argv[0];
    for (int i = 1; i < argc; i++) {
      if (i == 1 && strcmp(argv[i], "status") == 0) continue;
      if (strcmp(argv[i], "--status") == 0) continue;
      sub_argv[sub_argc++] = argv[i];
    }
    int rc = fw_status_main(sub_argc, sub_argv);
    free(sub_argv);
    return rc;
  }

  int if_present = 0;
  int launch = 0;
  int list_cards = 0;
  int ready_fd = -1;
  uint64_t device_id = 0;
  const char *target = NULL;
  int wait_existing = 0;
  int boot_test = 0;
  int power_mode = FW_RM_POWER_MODE_DEFAULT;
  int power_explicit = 0;
  uint32_t power_limit_mw = 0;
  int publish_ioreg = 1;
  uint64_t max_clients = FW_DEFAULT_CLIENTS;
  uint64_t client_vram_mib = 0;
  uint64_t client_dma_mib = 0;
  const char *sock_path = FW_RM_DEFAULT_SOCK;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
      print_usage(stdout, argv[0]);
      return 0;
    } else if (!strcmp(argv[i], "--launch")) {
      launch = 1;
    } else if (!strcmp(argv[i], "--list-cards")) {
      list_cards = 1;
    } else if (!strcmp(argv[i], "--device-id") && i + 1 < argc) {
      target = argv[++i];
      char *end;
      errno = 0;
      device_id = strtoull(target, &end, 16);
      if (errno || !device_id || *end || !strchr("0123456789abcdefABCDEF", *target)) {
        fprintf(stderr, "fw-server: --device-id expects a nonzero hexadecimal IORegistry ID\n");
        return 2;
      }
    } else if (!strcmp(argv[i], "--ready-fd") && i + 1 < argc && !strcmp(argv[i+1], "3")) {
      ++i;
      ready_fd = 3;
    } else if (!strcmp(argv[i], "--if-present")) {
      if_present = 1;
    } else if (!strcmp(argv[i], "--wait-existing")) {
      wait_existing = 1;
    } else if (!strcmp(argv[i], "--boot-test")) {
      boot_test = 1;
    } else if (!strcmp(argv[i], "--max-clients") || !strncmp(argv[i], "--max-clients=", 14)) {
      const char *value = argv[i][13] == '=' ? argv[i] + 14 : argv[++i];
      if (!value || parse_limit(value, FW_MAX_CLIENTS, &max_clients)) {
        fprintf(stderr, "fw-server: --max-clients expects 1-%u\n", FW_MAX_CLIENTS);
        return 2;
      }
    } else if (!strcmp(argv[i], "--client-vram-mib") || !strncmp(argv[i], "--client-vram-mib=", 18)) {
      const char *value = argv[i][17] == '=' ? argv[i] + 18 : argv[++i];
      if (!value || parse_limit(value, UINT64_MAX >> 20, &client_vram_mib)) {
        fprintf(stderr, "fw-server: --client-vram-mib expects a positive number of MiB\n");
        return 2;
      }
    } else if (!strcmp(argv[i], "--client-dma-mib") || !strncmp(argv[i], "--client-dma-mib=", 17)) {
      const char *value = argv[i][16] == '=' ? argv[i] + 17 : argv[++i];
      if (!value || parse_limit(value, UINT64_MAX >> 20, &client_dma_mib)) {
        fprintf(stderr, "fw-server: --client-dma-mib expects a positive number of MiB\n");
        return 2;
      }
    } else if (!strcmp(argv[i], "--publish-ioreg")) {
      publish_ioreg = 1;
    } else if (!strcmp(argv[i], "--no-publish-ioreg")) {
      publish_ioreg = 0;
    } else if (!strncmp(argv[i], "--publish-ioreg=", 16)) {
      if (parse_bool_flag(argv[i] + 16, &publish_ioreg) != 0) {
        fprintf(stderr, "fw-server: invalid --publish-ioreg value '%s' (expected 0|1|on|off|true|false)\n",
                argv[i] + 16);
        return 2;
      }
    } else if (!strcmp(argv[i], "--power") && i + 1 < argc) {
      if (parse_power_mode(argv[++i], &power_mode) != 0) {
        fprintf(stderr, "fw-server: invalid --power mode '%s' (expected default|limit|lock)\n", argv[i]);
        return 2;
      }
      power_explicit = 1;
    } else if (!strncmp(argv[i], "--power=", 8)) {
      if (parse_power_mode(argv[i] + 8, &power_mode) != 0) {
        fprintf(stderr, "fw-server: invalid --power mode '%s' (expected default|limit|lock)\n", argv[i] + 8);
        return 2;
      }
      power_explicit = 1;
    } else if (!strcmp(argv[i], "--power-limit") || !strncmp(argv[i], "--power-limit=", 14)) {
      const char *value = argv[i][13] == '=' ? argv[i] + 14 : (i + 1 < argc ? argv[++i] : NULL);
      if (!value || fw_parse_watts(value, &power_limit_mw)) {
        fprintf(stderr, "fw-server: --power-limit expects watts, e.g. 300\n");
        return 2;
      }
    } else if (!strcmp(argv[i], "--sock") && i + 1 < argc) {
      sock_path = argv[++i];
    } else if (argv[i][0] != '-') {
      sock_path = argv[i];
    } else {
      print_usage(stderr, argv[0]);
      return 2;
    }
  }

  setvbuf(stdout, NULL, _IOLBF, 0);
  setvbuf(stderr, NULL, _IOLBF, 0);
  install_signals();

  if (launch || list_cards) {
#if defined(__APPLE__) && !defined(FW_USE_STUB_PLAT)
    if ((launch && list_cards) || target || boot_test || ready_fd >= 0) {
      print_usage(stderr, argv[0]);
      return 2;
    }
    return launch_workers(argc, argv, sock_path, list_cards, client_vram_mib << 20);
#else
    fprintf(stderr, "fw-server: card enumeration and launcher require the macOS IOKit backend\n");
    return 2;
#endif
  }

  /* Must run before opening or mapping any IOKit/GPU resource. */
  if (if_present) {
    int present = check_card_present(device_id);
    if (present < 0) {
      fprintf(stderr, "fw-server: IOKit card enumeration failed\n");
      return 1;
    }
    if (!present) {
      printf("tinygpu-fw-server: no matching NVIDIA card with TinyGPUCompat attached; nothing to do\n");
      return 0;
    }
  }

  g_supervised = ready_fd >= 0;
  if (!boot_test) {
    char lock_path[128];
    if (strlen(sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
      fprintf(stderr, "fw-server: socket path too long: %s\n", sock_path);
      return 2;
    }
    snprintf(lock_path, sizeof(lock_path), "%s.lock", sock_path);
    int waited = 0;
    while (!g_stop_sig) {
      if (g_supervised && getppid() == 1) return 0;
      int lock = fw_lock(lock_path);
      int error = errno;
      /* The probe also detects servers installed before socket locks were added. */
      if (lock >= 0 && !fw_status_probe_socket(sock_path)) break;
      if (lock >= 0) close(lock);
      int busy = lock >= 0 || error == EWOULDBLOCK;
      if (!wait_existing || !busy) {
        fprintf(stderr, "fw-server: cannot claim socket %s: %s\n", sock_path,
                busy ? "already in use" : strerror(error));
        return 1;
      }
      if (!waited) {
        fprintf(stderr, "fw-server: another tinygpu-fw-server holds %s; waiting...\n", sock_path);
        waited = 1;
      }
      for (int i = 0; i < 5 && !g_stop_sig; i++) sleep(1);
    }
    if (g_stop_sig) return 0;
    /* The socket lock fd stays open through shutdown and closes when this process exits. */
    if (ready_fd < 0) {
      char manifest[128], manifest_lock[144];
      snprintf(manifest, sizeof(manifest), "%s.devices", sock_path);
      snprintf(manifest_lock, sizeof(manifest_lock), "%s.lock", manifest);
      int lock = fw_lock(manifest_lock);
      if (lock >= 0) {
        unlink(manifest);
        close(lock);
      }
    }
  }

  fw_plat_t plat = {.ops = default_plat_ops(), .ctx = NULL};
  if (plat.ops->open(&plat, target, on_hardware_gone, NULL)) {
    fprintf(stderr, "fw-server: failed to open platform backend\n");
    return 1;
  }
  if (boot_test) return run_boot_test(&plat, power_mode, power_explicit, power_limit_mw);

  fw_core_t core;
  memset(&core, 0, sizeof(core));
  core.power_mode = power_mode;
  core.power_explicit = power_explicit;
  core.power_limit_mw = power_limit_mw;
  core.max_clients = (uint32_t)max_clients;
  core.client_vram_limit = client_vram_mib << 20;
  core.client_dma_limit = client_dma_mib << 20;
  int boot_rc = boot_core(&core, &plat);
  if (boot_rc || g_stop_sig) {
    if (g_stop_sig) fprintf(stderr, "fw-server: interrupted by signal %d during startup\n", (int)g_stop_sig);
    int shut_rc = fw_core_shutdown(&core);
    plat.ops->close(&plat);
    return (boot_rc || shut_rc) ? 1 : 0;
  }

  int server_fd = create_listen_socket(sock_path);
  if (server_fd < 0) {
    fw_core_shutdown(&core);
    plat.ops->close(&plat);
    return 1;
  }

  char mon_sock_path[256];
  int mon_fd = -1;
  mon_sock_path[0] = '\0';
  if (strlen(sock_path) + 4 < sizeof(((struct sockaddr_un *)0)->sun_path)) {
    snprintf(mon_sock_path, sizeof(mon_sock_path), "%s.mon", sock_path);
    mon_fd = create_listen_socket(mon_sock_path);
    if (mon_fd < 0) {
      fprintf(stderr, "fw-server: warning: monitor socket %s unavailable\n", mon_sock_path);
      mon_sock_path[0] = '\0';
    }
  }

  char pwr_text[sizeof(((fw_rm_power_get_resp_t *)0)->mode_text)];
  fw_core_power_mode_text(&core, pwr_text, sizeof(pwr_text));

  fw_ioreg_pub_t *ioreg_pub = fw_ioreg_pub_open(&plat, publish_ioreg);

  char limit_text[32] = "default";
  if (core.power_limit_mw) snprintf(limit_text, sizeof(limit_text), "%.1f W", core.power_limit_mw / 1000.0);

  fprintf(stderr, "fw-server %s: listening on %s (GSP-RM booted, idle, power=%s, limit=%s, ioreg=%s, max-clients=%u)\n",
          FW_SERVER_VERSION, sock_path, pwr_text, limit_text, fw_ioreg_pub_active(ioreg_pub) ? "on" : "off",
          core.max_clients);

  int ready = 1;
  if (ready_fd >= 0) {
    ready = mon_fd >= 0 && write(ready_fd, "R", 1) == 1;
    close(ready_fd);
  }
  int serve_rc = ready ? fw_server_run(&core, server_fd, mon_fd, ioreg_pub) : 1;
  close(server_fd);
  unlink(sock_path);
  if (mon_fd >= 0) {
    close(mon_fd);
    if (mon_sock_path[0]) unlink(mon_sock_path);
  }

  int shut_rc = fw_core_shutdown(&core);
  fw_ioreg_pub_close(ioreg_pub);
  plat.ops->close(&plat);
  fprintf(stderr, "fw-server: shutdown %s\n", shut_rc == 0 ? "clean" : "failed");
  return serve_rc || shut_rc ? 1 : 0;
}
