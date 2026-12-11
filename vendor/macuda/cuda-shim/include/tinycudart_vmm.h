/* Virtual memory management (CUDA's cuMem* model) for an engine's compat layer to expose as the driver API:
 * cuMemAddressReserve / cuMemAddressFree, cuMemCreate / cuMemRelease, cuMemMap / cuMemUnmap, cuMemSetAccess,
 * cuMemGetAllocationGranularity and CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED.
 *
 * Needs a firmware server with FW_RM_CAP_VMM (tinygpu-fw-server 1.5.0 or later). tinycudart_vmm_supported() is 0
 * without one, on the null device, and with TINYCUDART_VMM=0 in the environment (the switch back to an engine's
 * path without VMM). Sizes, offsets and addresses are multiples of tinycudart_vmm_granularity() (2 MiB).
 *
 * As CUDA promises: a handle released while mapped is freed when its last mapping goes; a reservation counts as
 * device memory to every pointer check (cudaMemcpyDefault, cudaPointerGetAttributes) whether mapped or not; an
 * unmap waits for work already queued on the card. Memory comes on the current card. Not zeroed. */
#ifndef TINYCUDART_VMM_H
#define TINYCUDART_VMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  TINYCUDART_VMM_OK = 0,
  TINYCUDART_VMM_INVALID,      /* bad arguments, or a range / handle the calls before did not make */
  TINYCUDART_VMM_NOMEM,        /* no video memory, host memory or address space for it */
  TINYCUDART_VMM_UNSUPPORTED,  /* no VMM on this card (see above) */
  TINYCUDART_VMM_FAILED,       /* the card or its server failed */
};

int tinycudart_vmm_supported(int ord);
size_t tinycudart_vmm_granularity(void);
int tinycudart_vmm_reserve(uint64_t *va, size_t size, size_t align);
int tinycudart_vmm_free(uint64_t va, size_t size);
int tinycudart_vmm_create(void **handle, size_t size, int host, int ord);
int tinycudart_vmm_release(void *handle);
int tinycudart_vmm_map(uint64_t va, size_t size, size_t offset, void *handle);
int tinycudart_vmm_unmap(uint64_t va, size_t size);
int tinycudart_vmm_access(uint64_t va, size_t size);   /* cuMemSetAccess: the range is inside a reservation */

#ifdef __cplusplus
}
#endif

#endif /* TINYCUDART_VMM_H */
