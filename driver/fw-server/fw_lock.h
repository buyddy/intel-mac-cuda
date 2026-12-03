#ifndef FW_LOCK_H
#define FW_LOCK_H

#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

/* Keep the inode in place so a waiting process and a new opener lock the same file. */
static inline int fw_lock(const char *path) {
  int fd = open(path, O_RDONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0644);
  if (fd < 0) return -1;
  struct stat st;
  int error = 0;
  if (fstat(fd, &st)) error = errno;
  else if (!S_ISREG(st.st_mode)) error = EINVAL;
  else if (flock(fd, LOCK_EX | LOCK_NB)) error = errno;
  if (error) {
    close(fd);
    errno = error;
    return -1;
  }
  return fd;
}

#endif
