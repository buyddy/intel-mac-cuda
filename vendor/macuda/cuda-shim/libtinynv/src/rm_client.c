/*
 * RM client backend for tinygpu-fw-server ("TNRM" v1).
 */
#include "rm_client.h"
#include "internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

static uint64_t round_up_u64(uint64_t v, uint64_t a) {
  return a ? ((v + a - 1u) / a) * a : v;
}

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
  uint8_t tmp[1024];
  size_t left = len;
  while (left > 0) {
    size_t chunk = left < sizeof(tmp) ? left : sizeof(tmp);
    if (recv_all(fd, tmp, chunk) < 0) return -1;
    left -= chunk;
  }
  return 0;
}

/* Sends the request header with fd attached (SCM_RIGHTS), then whatever of it the first sendmsg did not take. */
static int send_with_fd(int sock, const void *buf, size_t len, int fd) {
  struct iovec iov = {.iov_base = (void *)buf, .iov_len = len};
  union {
    struct cmsghdr align;
    char bytes[CMSG_SPACE(sizeof(int))];
  } control;
  memset(&control, 0, sizeof(control));
  struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = control.bytes,
                       .msg_controllen = sizeof(control.bytes)};
  struct cmsghdr *h = CMSG_FIRSTHDR(&msg);
  h->cmsg_level = SOL_SOCKET;
  h->cmsg_type = SCM_RIGHTS;
  h->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(h), &fd, sizeof(fd));
  ssize_t w;
  do {
    w = sendmsg(sock, &msg, 0);
  } while (w < 0 && errno == EINTR);
  if (w <= 0) return -1;
  return (size_t)w < len ? send_all(sock, (const uint8_t *)buf + w, len - (size_t)w) : 0;
}

static int rm_rpc_fd(tinynv_rm_client_t *c, int send_fd, uint16_t cmd, uint32_t flags, uint64_t a0, uint64_t a1,
                     uint64_t a2, const void *req_payload, uint32_t req_len,
                     fw_rm_resp_t *resp_out, void *resp_payload, size_t resp_cap, int *recv_fd_out);

static int rm_rpc(tinynv_rm_client_t *c, uint16_t cmd, uint32_t flags, uint64_t a0, uint64_t a1, uint64_t a2,
                  const void *req_payload, uint32_t req_len,
                  fw_rm_resp_t *resp_out, void *resp_payload, size_t resp_cap, int *recv_fd_out) {
  return rm_rpc_fd(c, -1, cmd, flags, a0, a1, a2, req_payload, req_len, resp_out, resp_payload, resp_cap, recv_fd_out);
}

static int rm_rpc_fd(tinynv_rm_client_t *c, int send_fd, uint16_t cmd, uint32_t flags, uint64_t a0, uint64_t a1,
                     uint64_t a2, const void *req_payload, uint32_t req_len,
                     fw_rm_resp_t *resp_out, void *resp_payload, size_t resp_cap, int *recv_fd_out) {
  if (!c || c->fd < 0) return tinynv_fail("rm_client: socket is not open");
  if (c->broken) return tinynv_fail("rm_client: connection to tinygpu-fw-server was lost");

  fw_rm_req_t req = {
      .magic = FW_RM_MAGIC,
      .version = FW_RM_PROTO_VER,
      .cmd = cmd,
      .flags = flags,
      .payload_len = req_len,
      .a0 = a0,
      .a1 = a1,
      .a2 = a2,
  };
  if ((send_fd >= 0 ? send_with_fd(c->fd, &req, sizeof(req), send_fd) : send_all(c->fd, &req, sizeof(req))) < 0 ||
      (req_len > 0 && req_payload && send_all(c->fd, req_payload, req_len) < 0)) {
    c->broken = 1;
    return tinynv_fail("rm_client: send failed for cmd %#x (%s)", cmd, strerror(errno));
  }

  if (cmd == RM_CMD_SUBMIT_KICK && (flags & FW_RM_FLAG_POSTED)) {
    return 0;
  }

  fw_rm_resp_t resp;
  memset(&resp, 0, sizeof(resp));
  uint8_t inline_buf[4096];
  int use_caller_buf = (resp_payload && resp_cap >= sizeof(inline_buf));

  struct iovec iov[2];
  iov[0].iov_base = &resp;
  iov[0].iov_len = sizeof(resp);
  iov[1].iov_base = use_caller_buf ? resp_payload : inline_buf;
  iov[1].iov_len = use_caller_buf ? resp_cap : sizeof(inline_buf);

  char cmsgbuf[CMSG_SPACE(sizeof(int))];
  struct msghdr msg;
  memset(&msg, 0, sizeof(msg));
  msg.msg_iov = iov;
  msg.msg_iovlen = 2;
  msg.msg_control = cmsgbuf;
  msg.msg_controllen = sizeof(cmsgbuf);

  ssize_t n;
  for (;;) {
    n = recvmsg(c->fd, &msg, 0);
    if (n < 0 && errno == EINTR) continue;
    break;
  }
  if (n <= 0) {
    c->broken = 1;
    return tinynv_fail("rm_client: server closed connection during cmd %#x (GPU busy or server exited)", cmd);
  }

  int got_fd = -1;
  for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
    if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS && cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
      memcpy(&got_fd, CMSG_DATA(cm), sizeof(int));
    }
  }

  size_t got = (size_t)n;
  if (got < sizeof(resp)) {
    if (recv_all(c->fd, (uint8_t *)&resp + got, sizeof(resp) - got) < 0) {
      if (got_fd >= 0) close(got_fd);
      c->broken = 1;
      return tinynv_fail("rm_client: short response header for cmd %#x", cmd);
    }
    got = sizeof(resp);
  }

  size_t payload_already = got - sizeof(resp);
  uint32_t plen = resp.payload_len;

  if (plen > payload_already) {
    size_t rem = plen - payload_already;
    if (plen <= iov[1].iov_len) {
      if (recv_all(c->fd, (uint8_t *)iov[1].iov_base + payload_already, rem) < 0) {
        if (got_fd >= 0) close(got_fd);
        c->broken = 1;
        return tinynv_fail("rm_client: truncated payload for cmd %#x", cmd);
      }
    } else {
      /* Drain oversized payload safely so stream stays aligned, then fail cleanly. */
      if (drain_exact(c->fd, rem) < 0) {
        if (got_fd >= 0) close(got_fd);
        c->broken = 1;
        return tinynv_fail("rm_client: failed draining oversized payload (%u bytes) for cmd %#x", plen, cmd);
      }
      if (got_fd >= 0) close(got_fd);
      return tinynv_fail("rm_client: response payload (%u bytes) exceeds buffer (%zu bytes) for cmd %#x",
                         plen, iov[1].iov_len, cmd);
    }
  }

  if (resp_out) *resp_out = resp;

  if (resp.status != 0) {
    if (got_fd >= 0) close(got_fd);
    char errmsg[256] = "unknown error";
    if (plen > 0) {
      size_t copy_n = plen < sizeof(errmsg) - 1 ? plen : sizeof(errmsg) - 1;
      memcpy(errmsg, iov[1].iov_base, copy_n);
      errmsg[copy_n] = '\0';
    }
    return tinynv_fail("rm_client: cmd %#x failed (status=%d): %s", cmd, resp.status, errmsg);
  }

  if (plen > 0 && !use_caller_buf) {
    if (resp_payload && resp_cap > 0) {
      if (plen > resp_cap) {
        if (got_fd >= 0) close(got_fd);
        return tinynv_fail("rm_client: cmd %#x payload (%u bytes) larger than caller buffer (%zu bytes)",
                           cmd, plen, resp_cap);
      }
      memcpy(resp_payload, inline_buf, plen);
    }
  }

  if (recv_fd_out) *recv_fd_out = got_fd;
  else if (got_fd >= 0) close(got_fd);
  return 0;
}

static int rm_client_open(const char *sock_path, tinynv_rm_client_t **out, int monitor) {
  if (!sock_path || !*sock_path || !out) return tinynv_fail("rm_client: invalid open arguments");
  *out = NULL;

  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  if (strlen(sock_path) >= sizeof(addr.sun_path)) {
    return tinynv_fail("rm_client: socket path too long: %s", sock_path);
  }
  addr.sun_family = AF_UNIX;
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);

  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return tinynv_fail("rm_client: socket: %s", strerror(errno));

  if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
    int e = errno;
    close(fd);
    return tinynv_fail("rm_client: no server on %s: %s", sock_path, strerror(e));
  }

#ifdef SO_NOSIGPIPE
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  if (monitor) {
    struct timeval timeout = {.tv_sec = 2};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  }
  int buf = 4 << 20;
  setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
  setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));

  tinynv_rm_client_t *c = calloc(1, sizeof(*c));
  if (!c) {
    close(fd);
    return tinynv_fail("rm_client: out of memory");
  }
  c->fd = fd;

  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_HELLO, 0, FW_RM_PROTO_VER, 0, 0, NULL, 0, &resp, &c->info, sizeof(c->info), NULL) ||
      resp.payload_len != sizeof(c->info)) {
    tinynv_rm_client_close(c, 0);
    return -1;
  }
  c->has_hello = 1;

  if (tinynv_rm_mem_info(c, &c->mem_info)) {
    tinynv_rm_client_close(c, 1);
    return -1;
  }

  *out = c;
  return 0;
}

int tinynv_rm_client_open(const char *sock_path, tinynv_rm_client_t **out) {
  return rm_client_open(sock_path, out, 0);
}

int tinynv_rm_client_open_monitor(const char *sock_path, tinynv_rm_client_t **out) {
  char monitor[sizeof(((struct sockaddr_un *)0)->sun_path)];
  if (!sock_path || snprintf(monitor, sizeof(monitor), "%s.mon", sock_path) >= (int)sizeof(monitor))
    return tinynv_fail("rm_client: invalid monitor path");
  return rm_client_open(monitor, out, 1);
}

void tinynv_rm_client_close(tinynv_rm_client_t *c, int send_bye) {
  if (!c) return;
  if (c->fd >= 0) {
    if (send_bye && c->has_hello && !c->broken) {
      fw_rm_resp_t resp;
      (void)rm_rpc(c, RM_CMD_BYE, 0, 0, 0, 0, NULL, 0, &resp, NULL, 0, NULL);
    }
    close(c->fd);
    c->fd = -1;
  }
  free(c);
}

int tinynv_rm_channel_open(tinynv_rm_client_t *c, uint32_t entries, uint32_t flags) {
  if (!c) return tinynv_fail("rm_client: NULL client");
  if (c->chan_open) return 0;
  if (!entries) entries = 0x10000u;

  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_CHANNEL_OPEN, 0, entries, flags, 0, NULL, 0, &resp, &c->chan, sizeof(c->chan), NULL) ||
      resp.payload_len != sizeof(c->chan)) {
    return -1;
  }

  memset(&c->compute_q, 0, sizeof(c->compute_q));
  c->compute_q.token = c->chan.comp_token;
  c->compute_q.entries = entries;
  c->compute_q.ring_va = c->chan.comp_ring_va;
  c->compute_q.gpput_off = c->chan.comp_gpput_off;

  memset(&c->copy_q, 0, sizeof(c->copy_q));
  c->copy_q.token = c->chan.copy_token;
  c->copy_q.entries = entries;
  c->copy_q.ring_va = c->chan.copy_ring_va;
  c->copy_q.gpput_off = c->chan.copy_gpput_off;

  c->chan_open = 1;
  return 0;
}

int tinynv_rm_channel_close(tinynv_rm_client_t *c) {
  if (!c || !c->chan_open) return 0;
  fw_rm_resp_t resp;
  int rc = rm_rpc(c, RM_CMD_CHANNEL_CLOSE, 0, c->chan.chan_handle, 0, 0, NULL, 0, &resp, NULL, 0, NULL);
  c->chan_open = 0;
  memset(&c->chan, 0, sizeof(c->chan));
  memset(&c->compute_q, 0, sizeof(c->compute_q));
  memset(&c->copy_q, 0, sizeof(c->copy_q));
  return rc;
}

int tinynv_rm_vram_alloc(tinynv_rm_client_t *c, uint64_t size, uint64_t align,
                         int contig, int cpu_vis, int uncached, int zero, int map_va,
                         tinynv_vmap_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid vram alloc arguments");
  memset(out, 0, sizeof(*out));
  if (!size) size = TINYNV_MAP_PAGE;

  uint64_t flags = 0;
  if (contig) flags |= FW_RM_VRAM_CONTIG;
  if (cpu_vis) flags |= FW_RM_VRAM_CPU_VIS;
  if (uncached) flags |= FW_RM_VRAM_UNCACHED;
  if (zero) flags |= FW_RM_VRAM_ZERO;
  if (map_va) flags |= FW_RM_VRAM_MAP_VA;

  fw_rm_resp_t resp;
  fw_rm_vram_alloc_resp_t vr;
  if (rm_rpc(c, RM_CMD_VRAM_ALLOC, 0, size, align, flags, NULL, 0, &resp, &vr, sizeof(vr), NULL) ||
      resp.payload_len != sizeof(vr)) {
    return -1;
  }

  out->va = vr.gpu_va;
  out->size = vr.actual_size;
  out->in_sysmem = 0;
  out->rm_handle = vr.handle;
  return 0;
}

void tinynv_rm_vram_free(tinynv_rm_client_t *c, tinynv_vmap_t *m) {
  if (!m) return;
  if (c && c->fd >= 0 && !c->broken && m->rm_handle) {
    fw_rm_resp_t resp;
    (void)rm_rpc(c, RM_CMD_VRAM_FREE, 0, m->rm_handle, 0, 0, NULL, 0, &resp, NULL, 0, NULL);
  }
  memset(m, 0, sizeof(*m));
}

int tinynv_rm_sysmem_alloc(tinynv_rm_client_t *c, uint64_t size, int uncached, int zero, int map_va,
                           tinynv_vmap_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid sysmem alloc arguments");
  memset(out, 0, sizeof(*out));
  size = round_up_u64(size ? size : TINYNV_MAP_PAGE, TINYNV_MAP_PAGE);

  uint64_t flags = 0;
  if (map_va) flags |= FW_RM_SYSMEM_MAP_GPU;
  if (uncached) flags |= FW_RM_SYSMEM_UNCACHED;
  if (zero) flags |= FW_RM_SYSMEM_ZERO;

  fw_rm_resp_t resp;
  fw_rm_sysmem_alloc_resp_t sr;
  int shm_fd = -1;
  if (rm_rpc(c, RM_CMD_SYSMEM_ALLOC, 0, size, flags, 0, NULL, 0, &resp, &sr, sizeof(sr), &shm_fd) ||
      resp.payload_len != sizeof(sr)) {
    if (shm_fd >= 0) close(shm_fd);
    return -1;
  }
  if (shm_fd < 0) {
    fw_rm_resp_t fresp;
    (void)rm_rpc(c, RM_CMD_SYSMEM_FREE, 0, sr.handle, 0, 0, NULL, 0, &fresp, NULL, 0, NULL);
    return tinynv_fail("rm_client: SYSMEM_ALLOC returned no shm_fd");
  }

  void *va = mmap(NULL, (size_t)sr.actual_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
  int mmap_err = errno;
  close(shm_fd);
  if (va == MAP_FAILED) {
    fw_rm_resp_t fresp;
    (void)rm_rpc(c, RM_CMD_SYSMEM_FREE, 0, sr.handle, 0, 0, NULL, 0, &fresp, NULL, 0, NULL);
    return tinynv_fail("rm_client: mmap(%llu bytes) failed: %s",
                       (unsigned long long)sr.actual_size, strerror(mmap_err));
  }

  out->va = sr.gpu_va;
  out->size = sr.actual_size;
  out->in_sysmem = 1;
  out->rm_handle = sr.handle;
  out->dma.va = va;
  out->dma.size = (size_t)sr.actual_size;
  tinynv_dma_bind_host(&out->dma);
  return 0;
}

int tinynv_rm_sysmem_export(tinynv_rm_client_t *c, const tinynv_vmap_t *m, int *fd_out) {
  if (!c || !m || !m->rm_handle || !fd_out) return tinynv_fail("rm_client: invalid sysmem export arguments");
  *fd_out = -1;
  if (!(c->info.caps_mask & FW_RM_CAP_SYSMEM_IMPORT))
    return tinynv_fail("rm_client: this tinygpu-fw-server cannot share host memory between cards (no SYSMEM_EXPORT); "
                       "install a newer one");
  fw_rm_resp_t resp;
  int fd = -1;
  if (rm_rpc(c, RM_CMD_SYSMEM_EXPORT, 0, m->rm_handle, 0, 0, NULL, 0, &resp, NULL, 0, &fd)) {
    if (fd >= 0) close(fd);
    return -1;
  }
  if (fd < 0) return tinynv_fail("rm_client: SYSMEM_EXPORT returned no fd");
  *fd_out = fd;
  return 0;
}

int tinynv_rm_sysmem_import(tinynv_rm_client_t *c, int fd, uint64_t size, int uncached, tinynv_vmap_t *out) {
  if (!c || !out || fd < 0 || !size) return tinynv_fail("rm_client: invalid sysmem import arguments");
  memset(out, 0, sizeof(*out));
  if (!(c->info.caps_mask & FW_RM_CAP_SYSMEM_IMPORT))
    return tinynv_fail("rm_client: this tinygpu-fw-server cannot share host memory between cards (no SYSMEM_IMPORT); "
                       "install a newer one");
  fw_rm_resp_t resp;
  fw_rm_sysmem_alloc_resp_t sr;
  if (rm_rpc_fd(c, fd, RM_CMD_SYSMEM_IMPORT, 0, round_up_u64(size, TINYNV_MAP_PAGE),
                uncached ? FW_RM_SYSMEM_UNCACHED : 0, 0, NULL, 0, &resp, &sr, sizeof(sr), NULL) ||
      resp.payload_len != sizeof(sr))
    return -1;
  out->va = sr.gpu_va;
  out->size = sr.actual_size;
  out->in_sysmem = 1;
  out->rm_handle = sr.handle; /* no host mapping of its own: the host side is the owner card's */
  return 0;
}

void tinynv_rm_sysmem_free(tinynv_rm_client_t *c, tinynv_vmap_t *m) {
  if (!m) return;
  if (m->dma.va && m->dma.va != MAP_FAILED && m->dma.size > 0) {
    munmap(m->dma.va, m->dma.size);
  }
  if (c && c->fd >= 0 && !c->broken && m->rm_handle) {
    fw_rm_resp_t resp;
    (void)rm_rpc(c, RM_CMD_SYSMEM_FREE, 0, m->rm_handle, 0, 0, NULL, 0, &resp, NULL, 0, NULL);
  }
  memset(m, 0, sizeof(*m));
}

int tinynv_rm_has_vmm(const tinynv_rm_client_t *c) {
  return c && c->has_hello && (c->info.caps_mask & FW_RM_CAP_VMM) != 0;
}

static int need_vmm(const tinynv_rm_client_t *c) {
  if (!c) return tinynv_fail("rm_client: NULL client");
  if (!tinynv_rm_has_vmm(c))
    return tinynv_fail("rm_client: this tinygpu-fw-server has no virtual memory management (no FW_RM_CAP_VMM); "
                       "install a newer one");
  return 0;
}

int tinynv_rm_va_reserve(tinynv_rm_client_t *c, uint64_t size, uint64_t align, uint64_t *va_out, uint64_t *size_out) {
  if (need_vmm(c)) return -1;
  if (!va_out || !size) return tinynv_fail("rm_client: invalid VA reservation arguments");
  *va_out = 0;
  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_VA_RESERVE, 0, size, align, 0, NULL, 0, &resp, NULL, 0, NULL)) return -1;
  *va_out = resp.r0;
  if (size_out) *size_out = resp.r1;
  return 0;
}

int tinynv_rm_va_free(tinynv_rm_client_t *c, uint64_t va) {
  if (need_vmm(c)) return -1;
  fw_rm_resp_t resp;
  return rm_rpc(c, RM_CMD_VA_FREE, 0, va, 0, 0, NULL, 0, &resp, NULL, 0, NULL);
}

int tinynv_rm_mem_map(tinynv_rm_client_t *c, uint64_t va, uint64_t size, const tinynv_vmap_t *m, uint64_t offset,
                      int uncached) {
  if (need_vmm(c)) return -1;
  if (!m || !m->rm_handle || m->va) return tinynv_fail("rm_client: mem_map needs a handle allocated without an address");
  fw_rm_mem_map_req_t req = {
      .va = va,
      .size = size,
      .handle = m->rm_handle,
      .offset = offset,
      .flags = (m->in_sysmem ? FW_RM_MEM_MAP_SYSMEM : 0u) | (uncached ? FW_RM_MEM_MAP_UNCACHED : 0u),
  };
  fw_rm_resp_t resp;
  return rm_rpc(c, RM_CMD_MEM_MAP, 0, 0, 0, 0, &req, (uint32_t)sizeof(req), &resp, NULL, 0, NULL);
}

int tinynv_rm_mem_unmap(tinynv_rm_client_t *c, uint64_t va, uint64_t size) {
  if (need_vmm(c)) return -1;
  fw_rm_resp_t resp;
  return rm_rpc(c, RM_CMD_MEM_UNMAP, 0, va, size, 0, NULL, 0, &resp, NULL, 0, NULL);
}

int tinynv_rm_vmm_free(tinynv_rm_client_t *c, tinynv_vmap_t *m) {
  if (!c || !m) return tinynv_fail("rm_client: invalid vmm free arguments");
  if (c->fd >= 0 && !c->broken && m->rm_handle) {
    fw_rm_resp_t resp;
    if (rm_rpc(c, m->in_sysmem ? RM_CMD_SYSMEM_FREE : RM_CMD_VRAM_FREE, 0, m->rm_handle, 0, 0, NULL, 0, &resp, NULL, 0,
               NULL) &&
        !c->broken)
      return -1;
  }
  if (m->in_sysmem && m->dma.va && m->dma.va != MAP_FAILED && m->dma.size > 0) munmap(m->dma.va, m->dma.size);
  memset(m, 0, sizeof(*m));
  return 0;
}

int tinynv_rm_alloc_buffer(tinynv_rm_client_t *c, uint64_t size, int host, int cpu_access,
                           int uncached, int force_devmem, int zero, tinynv_vmap_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid alloc_buffer arguments");
  int small_window = c->info.bar1_size < c->info.vram_total;
  if (!host && !force_devmem && (small_window ? cpu_access : (uncached && cpu_access))) host = 1;

  if (host) {
    return tinynv_rm_sysmem_alloc(c, size, uncached, zero, 1, out);
  }

  /* Match pt.c:622 2 MiB rounding for large VRAM buffers so page tables stay compact. */
  uint64_t ralign = size >= (8ull << 20) ? (2ull << 20) : TINYNV_MAP_PAGE;
  uint64_t rsize = round_up_u64(size ? size : TINYNV_MAP_PAGE, ralign);
  return tinynv_rm_vram_alloc(c, rsize, TINYNV_MAP_PAGE, cpu_access, cpu_access, uncached, zero, 1, out);
}

void tinynv_rm_free_buffer(tinynv_rm_client_t *c, tinynv_vmap_t *m) {
  if (!m) return;
  if (m->in_sysmem) tinynv_rm_sysmem_free(c, m);
  else tinynv_rm_vram_free(c, m);
}

int tinynv_rm_vram_write(tinynv_rm_client_t *c, uint64_t handle, uint64_t off, const void *src, size_t len) {
  if (!c) return tinynv_fail("rm_client: NULL client");
  if (!len) return 0;
  if (!handle) return tinynv_fail("rm_client: vram_write on zero handle");

  const uint8_t *p = (const uint8_t *)src;
  size_t done = 0;
  while (done < len) {
    size_t chunk = len - done;
    if (chunk > FW_RM_MAX_PAYLOAD) chunk = FW_RM_MAX_PAYLOAD;
    fw_rm_resp_t resp;
    if (rm_rpc(c, RM_CMD_VRAM_WRITE, 0, handle, off + done, chunk, p + done, (uint32_t)chunk,
               &resp, NULL, 0, NULL)) {
      return -1;
    }
    done += chunk;
  }
  return 0;
}

int tinynv_rm_submit_kick(tinynv_rm_client_t *c, uint32_t q_sel, uint32_t gpput, uint32_t slot, uint64_t entry) {
  if (!c) return tinynv_fail("rm_client: NULL client");
  uint64_t packed = ((uint64_t)slot << 32) | (uint64_t)gpput;
  return rm_rpc(c, RM_CMD_SUBMIT_KICK, FW_RM_FLAG_POSTED, q_sel, packed, entry, NULL, 0, NULL, NULL, 0, NULL);
}

int tinynv_rm_mem_info(tinynv_rm_client_t *c, fw_rm_mem_info_resp_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid mem_info arguments");
  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_MEM_INFO, 0, 0, 0, 0, NULL, 0, &resp, out, sizeof(*out), NULL) ||
      resp.payload_len != sizeof(*out)) {
    return -1;
  }
  c->mem_info = *out;
  return 0;
}

int tinynv_rm_poll_faults(tinynv_rm_client_t *c, fw_rm_poll_faults_resp_t *out) {
  if (!c) return tinynv_fail("rm_client: NULL client");
  fw_rm_resp_t resp;
  fw_rm_poll_faults_resp_t pf;
  if (rm_rpc(c, RM_CMD_POLL_FAULTS, 0, 0, 0, 0, NULL, 0, &resp, &pf, sizeof(pf), NULL) ||
      resp.payload_len != sizeof(pf)) {
    return -1;
  }
  c->last_fault = pf;
  if (out) *out = pf;
  if (pf.err_state) {
    if (pf.fault_have) {
      fprintf(stderr, "tinynv: remote MMU fault at %#llx (type=%u access=%u)\n",
              (unsigned long long)pf.fault_va, pf.fault_type, pf.fault_access);
    } else if (pf.sm_have) {
      fprintf(stderr, "tinynv: remote SM error esr=%#x\n", pf.sm_esr);
    } else if (pf.event_kind) {
      const char *ename = pf.event_kind == FW_RM_EVENT_MMU_FAULT ? "mmu fault"
                        : pf.event_kind == FW_RM_EVENT_ERROR_LOG ? "error log" : "event";
      fprintf(stderr, "tinynv: remote driver reported %s (kind=%u)\n", ename, pf.event_kind);
    } else {
      fprintf(stderr, "tinynv: remote driver reported error state\n");
    }
  }
  return 0;
}

int tinynv_rm_sensors_read(tinynv_rm_client_t *c, fw_rm_sensors_resp_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid sensors_read arguments");
  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_SENSORS_READ, 0, 0, 0, 0, NULL, 0, &resp, out, sizeof(*out), NULL) ||
      resp.payload_len != sizeof(*out)) {
    return -1;
  }
  return 0;
}

int tinynv_rm_gsp_info(tinynv_rm_client_t *c, fw_rm_gsp_info_resp_t *out) {
  if (!c || !out) return tinynv_fail("rm_client: invalid gsp_info arguments");
  fw_rm_resp_t resp;
  if (rm_rpc(c, RM_CMD_GSP_INFO, 0, 0, 0, 0, NULL, 0, &resp, out, sizeof(*out), NULL) ||
      resp.payload_len != sizeof(*out)) {
    return -1;
  }
  return 0;
}
