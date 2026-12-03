// compat_newer.c - entry points that llama.cpp newer than macuda's pinned tree (ad6c668) references, so its ggml-cuda
// links against the shim. Added for the Intel-Mac port (llama.cpp b1b770d90, 2026-11-13).
//
//  - cudaRuntimeGetVersion: reports the CUDA headers this shim builds against (13.0).
//  - cudaGraphGetNodes / cudaGraphNodeGetType / cudaGraphKernelNodeGetAttribute: ggml only calls these to detect
//    thread-block clusters on Hopper-class and newer GPUs (USE_CUDA_GRAPH_CLUSTER_CHECK). The shim's captured graphs
//    never use clusters, so "no nodes to inspect" is the truthful answer; Ampere/Ada never reach this code.
//  - cublasLt*: used only by ggml's FP8 matmul path (FP8 tensor cores, sm_89+). Not implemented: Create reports
//    NOT_SUPPORTED so ggml never builds an FP8 plan; everything else is unreachable without a handle.
#include <stddef.h>
#include <cuda_runtime_api.h>
#include <cublasLt.h>

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
  if (!runtimeVersion) return cudaErrorInvalidValue;
  *runtimeVersion = CUDART_VERSION;
  return cudaSuccess;
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
  (void)graph; (void)nodes;
  if (!numNodes) return cudaErrorInvalidValue;
  *numNodes = 0;
  return cudaSuccess;
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *pType) {
  (void)node; (void)pType;
  return cudaErrorNotSupported;
}

cudaError_t cudaGraphKernelNodeGetAttribute(cudaGraphNode_t hNode, cudaLaunchAttributeID attr, cudaLaunchAttributeValue *value_out) {
  (void)hNode; (void)attr; (void)value_out;
  return cudaErrorNotSupported;
}

#define LT_UNSUPPORTED return CUBLAS_STATUS_NOT_SUPPORTED
cublasStatus_t cublasLtCreate(cublasLtHandle_t *h) { if (h) *h = NULL; LT_UNSUPPORTED; }
cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) { (void)h; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void *alpha, const void *A, cublasLtMatrixLayout_t Ad,
                              const void *B, cublasLtMatrixLayout_t Bd, const void *beta, const void *C, cublasLtMatrixLayout_t Cd,
                              void *D, cublasLtMatrixLayout_t Dd, const cublasLtMatmulAlgo_t *algo, void *ws, size_t wsz, cudaStream_t s) {
  (void)h; (void)d; (void)alpha; (void)A; (void)Ad; (void)B; (void)Bd; (void)beta; (void)C; (void)Cd; (void)D; (void)Dd;
  (void)algo; (void)ws; (void)wsz; (void)s; LT_UNSUPPORTED;
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
                                              cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D, cublasLtMatmulPreference_t p,
                                              int n, cublasLtMatmulHeuristicResult_t r[], int *ret) {
  (void)h; (void)d; (void)A; (void)B; (void)C; (void)D; (void)p; (void)n; (void)r; if (ret) *ret = 0; LT_UNSUPPORTED;
}
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *d, cublasComputeType_t c, cudaDataType_t s) { (void)c; (void)s; if (d) *d = NULL; LT_UNSUPPORTED; }
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { (void)d; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void *b, size_t n) { (void)d; (void)a; (void)b; (void)n; LT_UNSUPPORTED; }
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *p) { if (p) *p = NULL; LT_UNSUPPORTED; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { (void)p; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t a, const void *b, size_t n) { (void)p; (void)a; (void)b; (void)n; LT_UNSUPPORTED; }
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *l, cudaDataType t, uint64_t r, uint64_t c, int64_t ld) { (void)t; (void)r; (void)c; (void)ld; if (l) *l = NULL; LT_UNSUPPORTED; }
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { (void)l; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a, const void *b, size_t n) { (void)l; (void)a; (void)b; (void)n; LT_UNSUPPORTED; }
