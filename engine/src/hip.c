/* hip.c -- the GPU backend: HIP runtime loaded with dlopen at run time.
 * No ROCm headers are needed to build: the few HIP C API functions used are
 * declared here. The kernels are in build/ie_kernels.hsaco (kernels/ie_kernels.c).
 * Not tested here (no AMD GPU in the build machine). */
#ifndef _WIN32
#include <dlfcn.h>
#include <pthread.h>
#endif
#include <math.h>
#include <string.h>
#include <time.h>

#include "../core/ie_core.h"
#include "backend.h"
#include "common.h"
uint32_t spec_verify_max(void); /* src/gen.c */

#include "hip_core.inc"
#include "hip_load.inc"
#include "hip_ops.inc"
#include "hip_inkling_fuse.inc"
#include "hip_dspark.inc"
#include "hip_open.inc"
