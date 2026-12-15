/*
 * Test the macOS monitor RPC with private Unix sockets and synthetic allocations.
 * No driver, device, firmware files, or running service are needed.
 */
#include <sys/types.h>
#include <unistd.h>

/* Only the designated test descriptor simulates a peer with a different UID. */
static int other_user_fd = -1;
static int test_getpeereid(int fd, uid_t *uid, gid_t *gid) {
  int rc = getpeereid(fd, uid, gid);
  if (rc == 0 && fd == other_user_fd) *uid ^= 1u;
  return rc;
}

#define getpeereid test_getpeereid
#define main unused_server_main
#include "../driver/fw-server/fw_server.c"
#undef main
#undef getpeereid
#include <assert.h>
#include <sys/wait.h>

/* Drive the production status client over a separate private monitor socket.
 * Use the real handshake and client snapshot. Stub the hardware-only RPCs. */
static void check_status(const char *root, fw_core_t *core, const fw_conn_t *clients,
                         int advertise) {
  char base[80], path[96];
  snprintf(base, sizeof(base), "%s/status", root);
  snprintf(path, sizeof(path), "%s.mon", base);
  int listener = create_listen_socket(path);
  assert(listener >= 0);
  int output[2];
  assert(pipe(output) == 0);
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    close(listener);
    close(output[0]);
    assert(dup2(output[1], STDOUT_FILENO) >= 0);
    close(output[1]);
    char *argv[] = {"status", "--json", "--sock", base, NULL};
    int rc = fw_status_main(4, argv);
    fflush(stdout);
    _exit(rc);
  }
  close(output[1]);
  fw_conn_t mon = {.fd = accept(listener, NULL, NULL), .monitor = 1, .recv_fd = -1, .send_fd = -1};
  assert(mon.fd >= 0);
  close(listener);
  unlink(path);
  int requested = 0;
  for (;;) {
    assert(receive_request(&mon) == 1 && mon.req.payload_len == 0);
    void *buf = mon.reply + sizeof(fw_rm_resp_t);
    fw_rm_resp_t resp = {.status = FW_RM_ERR_NODATA};
    switch (mon.req.cmd) {
      case RM_CMD_HELLO:
      case RM_CMD_CLIENTS:
      case RM_CMD_MEM_INFO:
      case RM_CMD_BYE:
        resp = monitor_request(core, &mon, clients, buf);
        assert(resp.status == FW_RM_OK);
        if (mon.req.cmd == RM_CMD_CLIENTS) ++requested;
        if (mon.req.cmd == RM_CMD_HELLO && !advertise) {
          fw_rm_hello_resp_t hello;
          memcpy(&hello, buf, sizeof(hello));
          hello.caps_mask &= ~FW_RM_CAP_CLIENTS;
          resp.r1 = hello.caps_mask;
          memcpy(buf, &hello, sizeof(hello));
        }
        break;
      case RM_CMD_POWER_GET:
        if (mon.req.a0 != FW_RM_POWER_GET_LIMITS) {
          fw_rm_power_get_resp_t pg = {.sensors = {.valid_mask = FW_RM_SENS_CLOCKS, .video_mhz = 725}};
          memcpy(buf, &pg, sizeof(pg));
          resp.status = FW_RM_OK;
          resp.payload_len = sizeof(pg);
        }
        break;
      case RM_CMD_GSP_INFO:
        break;
      default:
        assert(0 && "unexpected status command");
    }
    memcpy(mon.reply, &resp, sizeof(resp));
    mon.reply_size = sizeof(resp) + resp.payload_len;
    assert(flush_reply(&mon) == 0);
    if (mon.req.cmd == RM_CMD_BYE) break;
    mon.header_read = 0;
  }
  close(mon.fd);
  int status;
  assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  char json[4096] = {0};
  assert(read(output[0], json, sizeof(json) - 1) > 0);
  close(output[0]);
  assert(requested == advertise);
  assert(strstr(json, "\"video_mhz\":725"));
  assert(strstr(json, "\"physical_mib\":12288.0"));
  if (advertise) {
    char match[128];
    snprintf(match, sizeof(match), "\"clients\":[{\"pid\":%u,\"vram_bytes\":4294971392}]", (unsigned)getpid());
    assert(strstr(json, match));
  } else {
    assert(!strstr(json, "\"clients\""));
  }
}

int main(void) {
  char root[] = "/tmp/tg-smi.XXXXXX";
  assert(mkdtemp(root));
  char path[sizeof(root) + 16];
  snprintf(path, sizeof(path), "%s/test.sock", root);
  int listener = create_listen_socket(path);
  assert(listener >= 0);
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  strlcpy(addr.sun_path, path, sizeof(addr.sun_path));
  int peer = socket(AF_UNIX, SOCK_STREAM, 0);
  assert(peer >= 0 && connect(peer, (struct sockaddr *)&addr, sizeof(addr)) == 0);
  int fd = accept(listener, NULL, NULL);
  assert(fd >= 0);
  close(listener);
  unlink(path);

  fw_core_t core = {.booted = 1, .max_clients = 4};
  fw_conn_t clients[4] = {
    {.fd = fd, .session = {.hello_done = 1, .vram_used = 4ull << 30, .bar_used = 4096}},
    {.fd = -1, .session = {.hello_done = 1}},
    {.fd = fd, .session = {.hello_done = 1, .bye_done = 1}},
    {.fd = fd},
  };
  fw_conn_t mon = {.fd = fd, .monitor = 1, .req = {
    .magic = FW_RM_MAGIC, .version = FW_RM_PROTO_VER, .cmd = RM_CMD_CLIENTS,
  }};
  unsigned char buf[FW_REPLY_PAYLOAD];
  fw_rm_resp_t resp = monitor_request(&core, &mon, clients, buf);
  assert(resp.status == FW_RM_ERR_INVALID);  /* HELLO first */
  mon.req.cmd = RM_CMD_HELLO;
  mon.req.a0 = FW_RM_PROTO_VER;
  resp = monitor_request(&core, &mon, clients, buf);
  assert(resp.status == FW_RM_OK && (resp.r1 & FW_RM_CAP_CLIENTS));

  mon.req.cmd = RM_CMD_CLIENTS;
  mon.req.a0 = 0;
  resp = monitor_request(&core, &mon, clients, buf);
  fw_rm_client_info_t info;
  assert(resp.status == FW_RM_OK && resp.payload_len == sizeof(info));
  memcpy(&info, buf, sizeof(info));
  assert(info.pid == (uint32_t)getpid() && info.vram_bytes == (4ull << 30) + 4096);

  /* A different UID must be skipped even with a valid, active session. */
  other_user_fd = dup(fd);
  assert(other_user_fd >= 0);
  clients[1].fd = other_user_fd;
  clients[1].session.vram_used = 1024;
  resp = monitor_request(&core, &mon, clients, buf);
  assert(resp.status == FW_RM_OK && resp.payload_len == sizeof(info));
  memcpy(&info, buf, sizeof(info));
  assert(info.vram_bytes == (4ull << 30) + 4096);

  /* A failed credential lookup invalidates the entire partial snapshot. */
  close(other_user_fd);
  other_user_fd = -1;
  resp = monitor_request(&core, &mon, clients, buf);
  assert(resp.status == FW_RM_ERR_NODATA && resp.payload_len == 0);
  clients[1].fd = -1;

  alarm(10);
  core.gpu.dev.vram_size = 12ull << 30;
  check_status(root, &core, clients, 1);
  check_status(root, &core, clients, 0);
  alarm(0);
  rmdir(root);

  clients[0].fd = -1;
  resp = monitor_request(&core, &mon, clients, buf);
  assert(resp.status == FW_RM_OK && resp.payload_len == 0);
  close(fd);
  close(peer);
  puts("Monitor session accounting passed.");
  return 0;
}
