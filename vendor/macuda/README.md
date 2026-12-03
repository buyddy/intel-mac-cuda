# Intel macuda compatibility layer

This directory contains the CUDA shims, TNRM client, and libtinynv sources used
by intel-mac-cuda. The source snapshot is from the Intel `x86_64-port` branch
at commit `da751a3147a6d30b78fff34f32d21ae72d07998a`, derived from
[Davinchy's macuda](https://github.com/Davinchy/macuda).
[LICENSE](LICENSE), [NOTICE](NOTICE), and [LICENSE.tinygrad](LICENSE.tinygrad)
retain the upstream copyright and license notices.

The project uses [one TNRM protocol header](../../driver/fw-server/fw_proto.h)
for both the server and the client. The build scripts copy it into their
staging directories before compiling the CUDA libraries.

Builds obtain the NVIDIA driver and toolkit headers, CUDA compiler, and
downstream source checkouts separately. The driver installer handles GPU
firmware. See the [llama.cpp and whisper.cpp build guide](../../docs/build-llama-cpp.md).

## Ampere GEMM kernels

`cuda-shim/libtinycublas/gemm.sm_86.cubin` was rebuilt from the adjacent
`gemm.cu` with CUDA 13.0.3 to include the FP16 and BF16 variants used by the
cuBLAS shim. To reproduce it from that directory, run:

```sh
nvcc -O3 -arch=sm_86 -cubin gemm.cu -o gemm.sm_86.cubin
```

The SHA-256 of the rebuilt file is
`855dc1937f3118e0e03dd1768e21dc618360c7a15bedb5e20fab9df2827a0bad`.
