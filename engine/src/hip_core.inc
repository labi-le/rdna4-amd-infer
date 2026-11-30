typedef int hipError_t; /* 0 = hipSuccess */
typedef void *hipModule_t, *hipFunction_t, *hipStream_t, *hipEvent_t;
enum { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };

#define KV_SLACK 256u /* rows of the KV cache mapped beyond the last position (a kernel may read a tile past it) */
/* hipMemAllocationProp and hipMemAccessDesc of the virtual memory API (hip_runtime_api.h) */
typedef struct {
  int type, handle_type, loc_type, loc_id;
  void *win32;
  unsigned char compression, rdma;
  unsigned short usage;
} hipMemAllocProp;
typedef struct {
  int loc_type, loc_id, flags;
} hipMemAccDesc;
static struct {
  void *lib;
  hipError_t (*Init)(unsigned);
  /* virtual memory (optional: NULL if the runtime has none) */
  hipError_t (*MemAddressReserve)(void **, size_t, size_t, void *, unsigned long long);
  hipError_t (*MemAddressFree)(void *, size_t);
  hipError_t (*MemCreate)(void **, size_t, const hipMemAllocProp *, unsigned long long);
  hipError_t (*MemRelease)(void *);
  hipError_t (*MemMap)(void *, size_t, size_t, void *, unsigned long long);
  hipError_t (*MemUnmap)(void *, size_t);
  hipError_t (*MemSetAccess)(void *, size_t, const hipMemAccDesc *, size_t);
  hipError_t (*MemGetAllocationGranularity)(size_t *, const hipMemAllocProp *, int);
  hipError_t (*SetDevice)(int);
  hipError_t (*GetDeviceCount)(int *);
  hipError_t (*Malloc)(void **, size_t);
  hipError_t (*MemGetInfo)(size_t *, size_t *);
  hipError_t (*Free)(void *);
  hipError_t (*Memcpy)(void *, const void *, size_t, int);
  hipError_t (*MemcpyAsync)(void *, const void *, size_t, int, hipStream_t);
  hipError_t (*HostMalloc)(void **, size_t, unsigned);
  hipError_t (*HostFree)(void *);
  hipError_t (*Memset)(void *, int, size_t);
  hipError_t (*MemsetAsync)(void *, int, size_t, hipStream_t);
  hipError_t (*ModuleLoad)(hipModule_t *, const char *);
  hipError_t (*ModuleLoadData)(hipModule_t *, const void *);
  hipError_t (*ModuleUnload)(hipModule_t);
  hipError_t (*ModuleGetFunction)(hipFunction_t *, hipModule_t, const char *);
  hipError_t (*ModuleLaunchKernel)(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                   unsigned, hipStream_t, void **, void **);
  hipError_t (*DeviceSynchronize)(void);
  hipError_t (*EventCreate)(hipEvent_t *);
  hipError_t (*EventCreateWithFlags)(hipEvent_t *, unsigned);
  hipError_t (*EventRecord)(hipEvent_t, hipStream_t);
  hipError_t (*EventQuery)(hipEvent_t);
  hipError_t (*MemGetAddressRange)(void **, size_t *, void *); /* optional: IE_KCAP only */
  hipError_t (*EventSynchronize)(hipEvent_t);
  hipError_t (*EventElapsedTime)(float *, hipEvent_t, hipEvent_t);
  hipError_t (*EventDestroy)(hipEvent_t);
  const char *(*GetErrorString)(hipError_t);
  hipError_t (*StreamCreate)(hipStream_t *);
  hipError_t (*StreamBeginCapture)(hipStream_t, int);
  hipError_t (*StreamEndCapture)(hipStream_t, void **);
  hipError_t (*GraphInstantiate)(void **, void *, void *, void *, size_t);
  hipError_t (*GraphLaunch)(void *, hipStream_t);
  hipError_t (*GraphDestroy)(void *);
  hipError_t (*GraphExecDestroy)(void *);
  hipError_t (*StreamSynchronize)(hipStream_t);
  hipError_t (*StreamWaitEvent)(hipStream_t, hipEvent_t, unsigned);
  hipError_t (*StreamCreateWithFlags)(hipStream_t *, unsigned);
  hipError_t (*StreamDestroy)(hipStream_t);
  hipError_t (*ModuleLaunchCooperativeKernel)(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned,
                                              unsigned, unsigned, hipStream_t, void **);
  hipError_t (*DeviceGetAttribute)(int *, int, int);
  hipError_t (*ModuleOccupancy)(int *, hipFunction_t, int, size_t);
} H;
static hipStream_t cur_stream; /* the stream of all launches (NULL: the default stream) */
static void *vis_borrow_base;
static size_t vis_borrow_size;
static int vis_borrow_used;

#define HIP(call)                                                                                            \
  do {                                                                                                       \
    hipError_t e_ = (call);                                                                                  \
    if (e_ != 0) ie_die("HIP error %d (%s) in %s", e_, H.GetErrorString ? H.GetErrorString(e_) : "?", #call); \
  } while (0)

#ifdef _WIN32
/* IE_VRAM_TRACE=1: after each allocation of 16 MiB or more (device, and pinned host arrays), this process's GPU memory
 * as Windows sees it (DXGI QueryVideoMemoryInfo of adapter 0: local = in VRAM, non-local = in system memory, and the
 * local budget), as tools/vram_budget.py prints it. */
typedef struct {
  unsigned long a;
  unsigned short b, c;
  unsigned char d[8];
} ie_guid;
typedef struct {
  unsigned long long budget, usage, avail, cur;
} ie_vmi;
typedef long(__stdcall *ie_mkfac)(const ie_guid *, void **);
typedef long(__stdcall *ie_enum1)(void *, unsigned, void **);
typedef long(__stdcall *ie_qi)(void *, const ie_guid *, void **);
typedef long(__stdcall *ie_qvmi)(void *, unsigned, int, ie_vmi *);
static void *vt_ad3;
static int vt_on = -1;
static void vram_trace(const char *what, size_t bytes) {
  if (vt_on < 0) {
    const char *e = getenv("IE_VRAM_TRACE");
    vt_on = e && e[0] == '1';
  }
  if (!vt_on || (bytes && bytes < ((size_t)16 << 20))) return; /* bytes 0: a point in time (gpu_run) */
  if (!vt_ad3) {
    static const ie_guid f1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    static const ie_guid a3 = {0x645967a4, 0x1392, 0x4310, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
    void *dx = dlopen("dxgi.dll", RTLD_NOW), *fac = NULL, *ad = NULL;
    ie_mkfac mk = dx ? (ie_mkfac)dlsym(dx, "CreateDXGIFactory1") : NULL;
    if (!mk || mk(&f1, &fac) || ((ie_enum1)(*(void ***)fac)[12])(fac, 0, &ad) || ((ie_qi)(*(void ***)ad)[0])(ad, &a3, &vt_ad3)) {
      vt_on = 0;
      return;
    }
  }
  ie_vmi lo = {0}, nl = {0};
  const ie_qvmi q = (ie_qvmi)(*(void ***)vt_ad3)[14];
  q(vt_ad3, 0, 0, &lo), q(vt_ad3, 0, 1, &nl);
  fprintf(stderr, "vram: %-6s %8.1f MiB -> VRAM %.2f GiB, system %.2f GiB, budget %.2f GiB\n", what, bytes / 1048576.0,
          lo.usage / 1073741824.0, nl.usage / 1073741824.0, lo.budget / 1073741824.0);
}
static int dxgi_local_mem(uint64_t *budget_out, uint64_t *usage_out) {
  if (!vt_ad3) {
    static const ie_guid f1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    static const ie_guid a3 = {0x645967a4, 0x1392, 0x4310, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
    void *dx = dlopen("dxgi.dll", RTLD_NOW), *fac = NULL, *ad = NULL;
    ie_mkfac mk = dx ? (ie_mkfac)dlsym(dx, "CreateDXGIFactory1") : NULL;
    if (!mk || mk(&f1, &fac) || ((ie_enum1)(*(void ***)fac)[12])(fac, 0, &ad) || ((ie_qi)(*(void ***)ad)[0])(ad, &a3, &vt_ad3))
      return 0;
  }
  ie_vmi lo = {0};
  const ie_qvmi q = (ie_qvmi)(*(void ***)vt_ad3)[14];
  if (q(vt_ad3, 0, 0, &lo) != 0 || lo.budget == 0ULL) return 0;
  if (budget_out) *budget_out = (uint64_t)lo.budget;
  if (usage_out) *usage_out = (uint64_t)lo.usage;
  return 1;
}
#else
static void vram_trace(const char *what, size_t bytes) { (void)what, (void)bytes; }
static int dxgi_local_mem(uint64_t *budget_out, uint64_t *usage_out) {
  if (!H.MemGetInfo) return 0;
  size_t fr = 0, tot = 0;
  if (H.MemGetInfo(&fr, &tot) != 0 || tot == 0u) return 0;
  if (budget_out) *budget_out = (uint64_t)tot;
  if (usage_out) *usage_out = tot >= fr ? (uint64_t)(tot - fr) : 0ULL;
  return 1;
}
#endif

/* The live device allocations (hipMalloc, hipMemCreate), printed after loading: Windows lowers the VRAM budget of a
 * process with more than about 100 of them (slab_take). */
static uint32_t n_dalloc;
static hipError_t (*real_malloc)(void **, size_t), (*real_free)(void *);
static hipError_t (*real_mcreate)(void **, size_t, const hipMemAllocProp *, unsigned long long), (*real_mrelease)(void *);
static hipError_t count_malloc(void **p, size_t n) {
  const hipError_t e = real_malloc(p, n);
  if (e == 0) n_dalloc++, vram_trace("device", n);
  return e;
}
static hipError_t count_free(void *p) {
  if (p) n_dalloc--;
  return real_free(p);
}
static hipError_t count_mcreate(void **h, size_t n, const hipMemAllocProp *pr, unsigned long long f) {
  const hipError_t e = real_mcreate(h, n, pr, f);
  if (e == 0) n_dalloc++;
  return e;
}
static hipError_t count_mrelease(void *h) {
  n_dalloc--;
  return real_mrelease(h);
}
static void hip_load(void) {
  if (H.lib) return;
#ifdef _WIN32
  const char *names[] = {"amdhip64_7.dll", "amdhip64.dll", "amdhip64_6.dll"};
#else
  const char *names[] = {"libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7", "/opt/rocm/lib/libamdhip64.so"};
#endif
  for (unsigned i = 0; i < sizeof names / sizeof names[0] && !H.lib; i++) H.lib = dlopen(names[i], RTLD_NOW);
  if (!H.lib)
#ifdef _WIN32
    ie_die("GPU backend: cannot load amdhip64_7.dll (the ROCm HIP runtime). Put the ROCm wheel "
           "bin directory on PATH.");
#else
    ie_die("GPU backend: cannot load libamdhip64.so (the ROCm HIP runtime). Install ROCm or set "
           "LD_LIBRARY_PATH=/opt/rocm/lib. (%s)", dlerror());
#endif
#define SYM(f, n)                                              \
  do {                                                         \
    *(void **)&H.f = dlsym(H.lib, n);                          \
    if (!H.f) ie_die("GPU backend: %s not found in libamdhip64", n); \
  } while (0)
  SYM(Init, "hipInit");
  SYM(SetDevice, "hipSetDevice");
  SYM(GetDeviceCount, "hipGetDeviceCount");
  SYM(Malloc, "hipMalloc");
  SYM(MemGetInfo, "hipMemGetInfo");
  SYM(Free, "hipFree");
  SYM(HostFree, "hipHostFree");
  SYM(Memcpy, "hipMemcpy");
  SYM(Memset, "hipMemset");
  SYM(MemsetAsync, "hipMemsetAsync");
  SYM(ModuleLoad, "hipModuleLoad");
  SYM(ModuleLoadData, "hipModuleLoadData");
  SYM(ModuleUnload, "hipModuleUnload");
  SYM(ModuleGetFunction, "hipModuleGetFunction");
  SYM(ModuleLaunchKernel, "hipModuleLaunchKernel");
  SYM(DeviceSynchronize, "hipDeviceSynchronize");
  SYM(EventCreate, "hipEventCreate");
  SYM(EventRecord, "hipEventRecord");
  SYM(EventSynchronize, "hipEventSynchronize");
  SYM(EventElapsedTime, "hipEventElapsedTime");
  SYM(EventDestroy, "hipEventDestroy");
  SYM(GetErrorString, "hipGetErrorString");
  SYM(StreamCreate, "hipStreamCreate");
  SYM(StreamBeginCapture, "hipStreamBeginCapture");
  SYM(StreamEndCapture, "hipStreamEndCapture");
  SYM(GraphInstantiate, "hipGraphInstantiate");
  SYM(GraphLaunch, "hipGraphLaunch");
  SYM(StreamSynchronize, "hipStreamSynchronize");
  SYM(StreamWaitEvent, "hipStreamWaitEvent");
  SYM(StreamCreateWithFlags, "hipStreamCreateWithFlags");
  SYM(ModuleLaunchCooperativeKernel, "hipModuleLaunchCooperativeKernel");
  SYM(DeviceGetAttribute, "hipDeviceGetAttribute");
  SYM(ModuleOccupancy, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor");
  SYM(MemcpyAsync, "hipMemcpyAsync");
  SYM(HostMalloc, "hipHostMalloc");
#undef SYM
  *(void **)&H.EventCreateWithFlags = dlsym(H.lib, "hipEventCreateWithFlags");
  *(void **)&H.EventQuery = dlsym(H.lib, "hipEventQuery");
  *(void **)&H.MemGetAddressRange = dlsym(H.lib, "hipMemGetAddressRange");
  *(void **)&H.MemAddressReserve = dlsym(H.lib, "hipMemAddressReserve");
  *(void **)&H.MemAddressFree = dlsym(H.lib, "hipMemAddressFree");
  *(void **)&H.MemCreate = dlsym(H.lib, "hipMemCreate");
  *(void **)&H.MemRelease = dlsym(H.lib, "hipMemRelease");
  *(void **)&H.MemMap = dlsym(H.lib, "hipMemMap");
  *(void **)&H.MemUnmap = dlsym(H.lib, "hipMemUnmap");
  *(void **)&H.MemSetAccess = dlsym(H.lib, "hipMemSetAccess");
  *(void **)&H.MemGetAllocationGranularity = dlsym(H.lib, "hipMemGetAllocationGranularity");
  *(void **)&H.StreamDestroy = dlsym(H.lib, "hipStreamDestroy");
  *(void **)&H.GraphDestroy = dlsym(H.lib, "hipGraphDestroy");
  *(void **)&H.GraphExecDestroy = dlsym(H.lib, "hipGraphExecDestroy");
  real_malloc = H.Malloc, H.Malloc = count_malloc, real_free = H.Free, H.Free = count_free;
  if (H.MemCreate && H.MemRelease) real_mcreate = H.MemCreate, H.MemCreate = count_mcreate, real_mrelease = H.MemRelease, H.MemRelease = count_mrelease;
}

#define IE_HIP_EVENT_DISABLE_TIMING 0x02u
static hipError_t ie_event_create_notiming(hipEvent_t *ev) {
  static int nt = -1;
  if (nt < 0) nt = !(getenv("IE_EVENT_NOTIMING") && getenv("IE_EVENT_NOTIMING")[0] == '0');
  if (nt && H.EventCreateWithFlags) return H.EventCreateWithFlags(ev, IE_HIP_EVENT_DISABLE_TIMING);
  return H.EventCreate(ev);
}

/* Kernels of ie_kernels.hsaco. */
enum { K_EMBED_Q4, K_EMBED_F32, K_RMSNORM, K_QUANT, K_GEMV_Q4, K_GEMV_Q8, K_GEMV_F32, K_BIAS, K_ADD, K_SWIGLU, K_ROPE, K_KV,
       K_ATTN, K_ARGMAX, K_ROPE_KV, K_ATTN_SPLIT, K_EMBED_Q8, K_QKN_ROPE_KV, K_GDN, K_GEMV_Q8_T, K_GEMV_Q8_TR, K_GEMM_Q8, K_RING_STORE, K_ATTN_PF, K_GEMM_H, K_GNORM, K_GDN1, K_RMSNORM_T, K_ATTN_PFG, K_GDN_PREP, K_GDN_WY, K_GDN_SEQ, K_GEMM_Q8R, K_GEMV_Q4K, K_GEMV_Q4K_TR, K_GEMM_Q4KR, K_GEMV_F32_T, K_GEMV_Q4K_TR8, K_GEMV_Q6K, K_GEMV_Q6K_TR, K_GEMV_Q6K_TR8, K_GEMM_Q6KR, K_GEMV_F32_TW, K_GEMV_Q4K_TS2, K_GEMV_Q6K_TS2, K_ATTN_SPLIT_T, K_TOPK_PART, K_TOPK_MERGE, K_ATTN_KV, K_ATTN_FA, K_ATTN_FA_Q8, K_ATTN_FA2, K_GEMM_F32_S, K_GEMM_Q4KR_SB, K_REQUANT_SB, K_Q8_F16, K_GEMM_Q4K_H, K_GEMM_Q4K_H256, K_COPY_ROWS, K_DF_CONV, K_DF_QKV, K_DF_ATTN, K_GEMV_Q5K, K_GEMV_IQ4XS, K_GEXP, K_MOE_ROUTE, K_MOE_SUM, K_QKN_ROPE_KV2, K_ATTN_SW, K_ATTN_GQ, K_GEXP_T, K_MOE_SORT, K_ATTN_FA_SW, K_GEMM_KX, K_GEMV_RAW_Q2K, K_GEMV_RAW_IQ2XXS, K_GEMV_RAW_IQ2XS, K_GEMV_RAW_IQ3XXS, K_GEMV_RAW_IQ1S, K_GEMV_RAW_IQ2S, K_GEMV_RAW_IQ1M, K_GEMV_RAW_IQ3S,
       K_GEMV_RAW_Q2K_TR, K_GEMV_RAW_IQ2XXS_TR, K_GEMV_RAW_IQ2XS_TR, K_GEMV_RAW_IQ3XXS_TR, K_GEMV_RAW_IQ1S_TR, K_GEMV_RAW_IQ2S_TR, K_GEMV_RAW_IQ1M_TR, K_GEMV_RAW_IQ3S_TR,
       K_GEMV_IQ4XS_TR, K_GDN_REPLAY,
       K_GEMV_IQ4XS_TR8,
       K_GEMV_RAW_Q2K_TR4, K_GEMV_RAW_IQ2XXS_TR4, K_GEMV_RAW_IQ2XS_TR4, K_GEMV_RAW_IQ3XXS_TR4, K_GEMV_RAW_IQ1S_TR4, K_GEMV_RAW_IQ2S_TR4, K_GEMV_RAW_IQ1M_TR4, K_GEMV_RAW_IQ3S_TR4,
       K_GEMV_RAW_Q2K_TR8, K_GEMV_RAW_IQ2XXS_TR8, K_GEMV_RAW_IQ2XS_TR8, K_GEMV_RAW_IQ3XXS_TR8, K_GEMV_RAW_IQ1S_TR8, K_GEMV_RAW_IQ2S_TR8, K_GEMV_RAW_IQ1M_TR8, K_GEMV_RAW_IQ3S_TR8,
       K_GEMM_RAW_Q2K, K_GEMM_RAW_IQ2XXS, K_GEMM_RAW_IQ2XS, K_GEMM_RAW_IQ3XXS, K_GEMM_RAW_IQ1S, K_GEMM_RAW_IQ2S, K_GEMM_RAW_IQ1M, K_GEMM_RAW_IQ3S,
       K_GEMM_RAWI_Q2K, K_GEMM_RAWI_IQ2XXS, K_GEMM_RAWI_IQ2XS, K_GEMM_RAWI_IQ3XXS, K_GEMM_RAWI_IQ1S, K_GEMM_RAWI_IQ2S, K_GEMM_RAWI_IQ1M, K_GEMM_RAWI_IQ3S, K_ATTN_LONG, K_ATTN_PL, K_TOPK_MAX, K_TOPK_SEL, K_GEMV_RAW_TR8_M, K_RMSNORM_F, K_GDN1P, K_GEMV_Q8_TS, K_ATTN_LONG_E, K_ATTN_SPLIT_TP, K_DF_ATTN_G, K_GEMV_Q4K_TS16, K_GEMV_Q4K_TS4, K_GEMV_Q6K_TS16, K_GEMV_Q6K_TS4, K_COPY_LIST, K_QKN_ROPE_KV_ROT, K_ATTN_UNROT, K_VRES, K_GATE, K_GEMV_RAW_TR4_M, K_GEMV_RAW_SWIGLU, K_GEMV_RAW_SWIGLU_TR4, K_GEMV_RAW_SWIGLU_TR8,
       K_GEMV_IQ4XS_TR16,
       K_GEMM_RAW32_Q2K, K_GEMM_RAW32_IQ2XXS, K_GEMM_RAW32_IQ2XS, K_GEMM_RAW32_IQ3XXS, K_GEMM_RAW32_IQ1S, K_GEMM_RAW32_IQ2S, K_GEMM_RAW32_IQ1M, K_GEMM_RAW32_IQ3S,
       K_GEMM_RQ_SWIGLU,
       K_GEMM_RQ_T16_Q2K, K_GEMM_RQ_T16_IQ2XXS, K_GEMM_RQ_T16_IQ2XS, K_GEMM_RQ_T16_IQ3XXS, K_GEMM_RQ_T16_IQ1S, K_GEMM_RQ_T16_IQ2S, K_GEMM_RQ_T16_IQ1M, K_GEMM_RQ_T16_IQ3S,
       K_GEMM_RQ_T16_M, K_GEMM_RQ_T16_SWIGLU,
       K_GDN_PREP_RING, K_GDN_WY_WMMA, K_GDN_SEQ_WMMA_GNORM,
       K_RMSNORM_MT, K_MTP_PRENORM_Q8,
       K_GEMV_RAW_Q2K_TR16, K_GEMV_RAW_IQ2XXS_TR16, K_GEMV_RAW_IQ2XS_TR16, K_GEMV_RAW_IQ3XXS_TR16, K_GEMV_RAW_IQ1S_TR16, K_GEMV_RAW_IQ2S_TR16, K_GEMV_RAW_IQ1M_TR16, K_GEMV_RAW_IQ3S_TR16,
       K_GEMV_RAW_TR16_M, K_GEMV_RAW_SWIGLU_TR16, K_ATTN_LONG_MP, K_Q_SCALE_F16, K_GEMV_Q4K_SWIGLU,
       K_GEMV_IQ4NL, K_GEMV_IQ4NL_TR, K_GEXP_RAW, K_GEXP_RAW_T, K_GEMM_RQ_EXP_IQ3XXS, K_ADD_T, K_KV_T,
       K_VCLIP, K_ATTN_RES, K_LOOP_GATE, K_SCONV, K_SCONV_RING, K_REL_ATTN, K_REL_ATTN_PF, K_SITU, K_LOGIT_CAP,
       K_SALUKI_LORA_B, K_SALUKI_IQ2XXS_TR8, K_SALUKI_ATTN_LONG_MP, K_SALUKI_IQ1S_Q8_TR8, K_SALUKI_GDN1P,
       K_SALUKI_IQ2S_TR8, K_SALUKI_IQ1S_TR8, K_SALUKI_IQ1S_DOWN_TR8, K_SALUKI_LORA_B_T32, K_SALUKI_IQ2XXS_TR9,
       K_SALUKI_LORA_A_T4, K_SALUKI_LORA_A_T1, K_SALUKI_LORA_A_V4,
       K_SALUKI_Q2K_TR8_R4, K_SALUKI_IQ2XS_TR9, K_SALUKI_IQ1M_TR8_R4,
       K_SALUKI_IQ3S_TR8_R4, K_SALUKI_IQ3S_TR8_R2, K_SALUKI_IQ3XXS_TR9,
       K_SALUKI_ATTN_LONG_MP_TR, K_SALUKI_GDN1P_TR,
       K_SALUKI_RQ128_Q2K, K_SALUKI_RQ128_IQ2XXS, K_SALUKI_RQ128_IQ2XS, K_SALUKI_RQ128_IQ3XXS,
       K_SALUKI_RQ128_IQ1S, K_SALUKI_RQ128_IQ2S, K_SALUKI_RQ128_IQ1M, K_SALUKI_RQ128_IQ3S,
       K_SALUKI_RQ64_Q2K, K_SALUKI_RQ64_IQ2XXS, K_SALUKI_RQ64_IQ2XS, K_SALUKI_RQ64_IQ3XXS,
       K_SALUKI_RQ64_IQ1S, K_SALUKI_RQ64_IQ2S, K_SALUKI_RQ64_IQ1M, K_SALUKI_RQ64_IQ3S,
       K_SALUKI_ATTN_PL, K_SALUKI_SWIGLU_V4, K_SALUKI_GDN_SEQ_WMMA_GNORM,
       K_SALUKI_RQ128_IQ2XXS_SB, K_SALUKI_RQ128_Q2K_PIPE,
       K_SALUKI_IQ2XXS_TR9_PIPE1,
       K_SALUKI_ATTN_LONG_MP_PIPE1, K_SALUKI_ATTN_LONG_MP_TR_NOSPILL,
       K_SALUKI_RQ128_IQ2S_PIPE, K_SALUKI_RQ128_IQ3S_PIPE, K_SALUKI_RQ128_IQ2XS_PIPE,
       K_SALUKI_RQ128_IQ1M_PIPE, K_SALUKI_RQ128_IQ3XXS_PIPE,
       K_SALUKI_IQ2S_TR8_PIPE1, K_SALUKI_IQ2XS_TR9_PIPE1, K_SALUKI_IQ3XXS_TR9_PIPE1,
       K_SALUKI_IQ1S_TR8_PIPE1, K_SALUKI_Q2K_TR8_R4_PIPE1, K_SALUKI_IQ1M_TR8_R4_PIPE1,
       K_SALUKI_IQ3S_TR8_R2_PIPE1,
       K_SALUKI_RQ128_IQ2XXS_R10, K_SALUKI_RQ128_Q2K_R10, K_SALUKI_RQ128_IQ1S_R10,
       K_SALUKI_ATTN_PL_R10, K_SALUKI_ATTN_LONG_MP_R10, K_SALUKI_ATTN_LONG_MP_TR_R10,
       K_SALUKI_IQ2XXS_R4_LDS, K_SALUKI_IQ2XXS_TR9_R10, K_SALUKI_IQ1S_TR9_R10,
       K_SALUKI_Q2K_R4_LDS, K_SALUKI_IQ2S_R4_LDS, K_SALUKI_IQ2XS_R4_LDS,
       K_SALUKI_IQ1M_TR9_R10, K_SALUKI_IQ3S_R4_LDS,
       K_SALUKI_RQ128_IQ2XXS_R11, K_SALUKI_RQ128_IQ2S_R11, K_SALUKI_GEMM_Q8R_R11,
       K_SALUKI_QKN_ROPE_KV_R11, K_SALUKI_ATTN_LONG_MP_R11, K_SALUKI_GDN_WY_WMMA_R11,
       K_SALUKI_GEMV_RAW_TR8_M_R11, K_SALUKI_Q2K_TR9_R11, K_SALUKI_LORA_B_R11,
       K_SALUKI_TOPK_R11, K_SALUKI_END,
       K_INK_REL_ATTN_PF = K_SALUKI_END, K_INK_REL_ATTN_DEC,
       K_INK_GEXP_RAW_IQ3XXS, K_INK_GEMM_RQ_EXP_IQ3XXS,
       K_INK_GEXP_IQ4NL, K_INK_GEMM_IQ4NL_EXP,
       K_INK_GEMM_Q8_SMALL, K_INK_GEMM_Q8_NB2, K_INK_GEMV_Q8_NB2, K_INK_GEMV_Q8_SMALL,
       K_INK_ATTN_RES, K_INK_RMSNORM_MT,
       K_INK_MOE_SORT, K_INK_SITU, K_INK_MOE_SUM,
       K_INK_LOOP_GATE, K_INK_SCONV, K_INK_VCLIP,
       K_INK_GEMM_RQ_EXP_IQ3XXS_R2, K_INK_GEXP_IQ3XXS_SITU_R2,
       K_INK_GEMV_Q8_MED_R2, K_INK_GEMV_Q8_MULTI2_R2, K_INK_GEMM_Q8_MED_R2,
       K_INK_LC_PRENORM_Q8_R2, K_INK_LC_WFG_GATE_R2,
       K_INK_KV_SCONV_VCLIP_STORE_R2, K_INK_KV_RING_STORE_R2, K_INK_KV_SCONV_VCLIP_STORE_CTX_R2,
       K_INK_SCONV_ADD_R2, K_INK_MOE_SUM_SCONV_ADD_R2, K_INK_GATE_Q8_R2,
       K_INK_GEMM_F32_ROUTER_R2, K_INK_ROUTER_ROUTE_DEC_R2,
       K_INK_GEMM_IQ4NL_EXP_R2,
       K_INK_EMBED_Q8_CTX_R2, K_INK_EMBED_Q8_BATCH_R2,
       K_INK_VCLIP_CTX_R2, K_INK_SCONV_CTX_R2, K_INK_SCONV_ADD_CTX_R2,
       K_INK_MOE_SUM_SCONV_ADD_CTX_R2, K_INK_KV_STORE_CTX_R2,
       K_INK_REL_ATTN_DEC_CTX_R2,
       K_INK_GEMM_RQ_EXP_IQ3XXS_R3, K_INK_GEXP_IQ3XXS_SITU_R3,
       K_INK_GEXP_RAW_IQ3XXS_R3, K_INK_GEXP_IQ4NL_R3,
       K_INK_GEMM_F32_ROUTER_R3, K_INK_REL_ATTN_PF_R3,
       K_INK_REL_ATTN_VER_R4, K_INK_SCONV_HIST_R4, K_INK_SCONV_COMMIT_R4,
       K_INK_GEXP_RAW_IQ3XXS_VER_R4, K_INK_GEXP_IQ4NL_VER_R4, K_INK_GEMV_F32_ROUTER_VER_R4,
       K_DS_DFLARE_MIX_R4, K_DS_BLOCK_INIT_R4, K_DS_ATTN_R4,
       K_DS_CONCAT_Q8_R4, K_DS_RNN_STEP_R4, K_DS_ADD_Q8_R4,
       K_DS_BLOCK_INIT_ZSYNC_R5, K_DS_CONCAT_Q8_ZSYNC_R5, K_DS_RNN_STEP_ZSYNC_R5,
       K_DS_ADD_Q8_ZSYNC_R5, K_DS_GEMV_P_Q4_ZSYNC_R5, K_DS_CAP_ARGMAX_ZSYNC_R5,
       K_DS_GEMV_Q8_ZSYNC_R5, K_DS_GEMV_Q4K_ZSYNC_R5, K_DS_GEMV_Q6K_ZSYNC_R5,
       K_INK_GEMV_Q8_SMALL_VER_R5,
       K_INK_ATTN_RES_4OUT_R6, K_INK_LC_PRENORM_Q8_4X_R6, K_INK_LC_DOWN_4X_R6, K_INK_LC_WFG_GATE_NORM_R6,
       K_INK_MOE_SORT_COMPACT_R6, K_INK_GEXP_RAW_IQ3XXS_COMPACT_R6, K_INK_GEXP_IQ4NL_COMPACT_R6,
       K_INK_GEXP_RAW_IQ3XXS_SLOT_R6, K_INK_GEXP_IQ4NL_SLOT_R6,
       K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6, K_INK_REL_ATTN_VER_QTILE_R6,
       K_INK_ROUTER_ROUTE_EXACT_T1_R7, K_INK_ROUTER_ROUTE_SORT_VER_R7,
       K_INK_KV_SCONV_VCLIP_STORE_R7, K_INK_SCONV_POST_R7,
       K_INK_MOE_SUM_SCONV_ADD_R7, K_INK_EXP_DOWN_TAIL_T1_R7, K_INK_EXP_DOWN_TAIL_VER_R7,
       K_INK_QKV_QCLIP_R7, K_INK_REL_CLIP_SINK_GATE_R7,
       K_INK_GEXP_IQ3XXS_SITU_COMPACT_R7, K_INK_ATTN_RES_NORM_Q8_R7, K_INK_WO_SCONV_POST_R7,
       K_INK_GEMV_Q4K_HEAD_VER_R7,
       K_INK_REL_ATTN_VER_SWA_QTILE_R7, K_INK_REL_ATTN_VER_GLOB_WMMA_R7,
       K_INK_REL_ATTN_PF_R7, K_INK_REL_ATTN_PF_SPLIT_R7,
       K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_R7, K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_R7,
       K_INK_GEXP_IQ4NL_BW_T1_R7, K_INK_GEXP_IQ4NL_BW_COMPACT_R7, K_INK_GEMV_Q8_BW_R7,
       K_INK_Q4K_HEAD_CAP_TOPK_R7,
       K_INK_DS_BASE_Q4K_IDMAP_R7, K_INK_DS_GEMV_P_Q4_IDMAP_ZSYNC_R7, K_INK_DS_CAP_SAMPLE_IDMAP_ZSYNC_R7,
       K_INK_ARGMAX_BATCHED_R7, K_INK_TOPK_BATCHED_R7,
       K_DS_CAP_SAMPLE_ZSYNC_R7, K_DS_ATTN_LONG_R7,
       K_INK_MOE_PF_WORKLIST_R7, K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7,
       K_INK_GEMM_IQ4NL_EXP_R7,
       K_INK_GEMM_Q8_MED_R7, K_INK_GEMM_Q8_SMALL_R7, K_INK_GEMM_Q8_64X64_R7, K_INK_ROUTER_ROUTE_PF_R7,
       K_INK_KV_SCONV_VCLIP_STORE_PF_R8, K_INK_SCONV_POST_PF_R8,
       K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8,
       K_INK_MOE_SORT_ADAP_R8, K_INK_GEXP_IQ3XXS_SITU_NJ1_R8, K_INK_GEXP_IQ3XXS_SITU_NJM_R8,
       K_INK_GEXP_IQ4NL_NJ1_R8, K_INK_GEXP_IQ4NL_NJM_R8,
       K_INK_REL_ATTN_VER_TREE_R8, K_INK_SUBSPAN_GLUE_R8,
       K_INK_QKV_QCLIP_T8_R9, K_INK_REL_CLIP_SINK_GATE_T8_R9,
       K_INK_WO_SCONV_POST_T1_R9, K_INK_WO_SCONV_POST_T8_R9,
       K_INK_GEMM_IQ4NL_EXP_R9, K_INK_GEMM_Q8_MED_R9, K_INK_GEMM_Q8_64X64_R9,
       K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9,
       K_INK_REPACK_IQ3XXS_FLUTE_R10, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10,
       K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10, K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10,
       K_INK_GEXP_IQ3XXS_T1_NT_R10, K_INK_GEXP_IQ4NL_TAIL_T1_NT_R10, K_INK_GEXP_IQ4NL_T1_NT_R10,
       K_INK_Q4K_HEAD_VER_NT_R10, K_INK_GEMV_Q8_HT_R10,
       K_INK_GEXP_IQ3XXS_SITU_WSPLIT_T1_R10, K_INK_GEXP_IQ3XXS_SITU_WSPLIT_VER_R10,
       K_INK_REL_ATTN_DEC_GATE_Q8_R10, K_INK_REL_ATTN_VER_GATE_Q8_R10, K_INK_REL_ATTN_VER_GLOB_WMMA_GATE_Q8_R10,
       K_INK_GEMM_IQ4NL_EXPMAJ_R10, K_INK_GEMM_IQ4NL_SCATTER_R10,
       K_INK_REL_ATTN_PF_FAR_R10, K_INK_REL_ATTN_PF_NEAR_MERGE_R10, K_INK_REL_ATTN_PF_SB_R10,
       K_INK_GEMM_Q8_FP8_MED_R10, K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10, K_INK_GEMM_F32_ROUTER_BF16_R10,
       K_INK_GEMM_Q8_MED_SWIZ_R10, K_INK_GEMM_Q8_64X64_SWIZ_R10,
       K_INK_LC_WFG_GATE_NORM_R11, K_INK_LC_PIPE_ATTN_R11, K_INK_LC_PIPE_MLP_R11,
       K_INK_QKV_SCONV_KV_R11, K_INK_WO_SCONV_POST_T8_R11, K_INK_REL_ATTN_DEC_GLOB_R11,
       K_INK_MONOMOE_T1_R11, K_INK_REL_ATTN_VER_SWA_WMMA_R11, K_INK_REL_ATTN_VER_SWA_QT2_R11,
       K_INK_KV_STORE_GLOB_Q4_R14, K_INK_REL_ATTN_DEC_GLOB_Q4_R14, K_INK_REL_ATTN_VER_GLOB_Q4_R14,
       K_INK_REL_ATTN_PF_GLOB_Q4_R14, K_INK_DS_ROPE_FILL_R14, K_INK_MOE_WL_FILTER_R14,
       K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15, K_INK_REL_ATTN_DEC_GLOB_Q4_FAST_R15, K_INK_KV_SYNTH_FILL_R15,
       K_INK_REL_ATTN_PF_SPLIT_GLOB_Q4_R15, K_INK_REL_ATTN_PF_FAR_GLOB_Q4_R15, K_INK_REL_ATTN_PF_NEAR_GLOB_Q4_R15,
       K_INK_REL_ATTN_PF_GLOB_Q4_FAST_R15,
       K_INK_C1_SCONV_VCLIP_GLOB_Q4_STORE_R16, K_INK_REL_ATTN_VER_GLOB_Q4_TREE_R16, K_INK_KV_STORE_GLOB_Q4_ROT_PF_R16,
       K_DS_ADD_Q8_BATCH_R12, K_DS_RNN_FUSED_ZSYNC_R12,
       K_DS_QKV_ROPE_Q4K_R12, K_DS_ATTN_WMMA_Q8_R12, K_DS_PROJ_RES_NORM_Q8_Q4K_R12,
       K_INK_KV_SCONV_VCLIP_STORE_TREE_R12, K_INK_SCONV_POST_TREE_R12,
       K_INK_EXP_DOWN_TAIL_VER_TREE_R12, K_INK_REL_ATTN_VER_GLOB_WMMA_TREE_R12,
       K_INK_LC_PIPE_ATTN_EXACT_R16, K_INK_LC_PIPE_MLP_EXACT_R16,
       K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16, K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16, K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16,
       K_INK_REPACK_IQ4NL_WAVE_R13, K_INK_GEXP_IQ4NL_WAVE_TAIL_T1_R13, K_INK_GEXP_IQ4NL_WAVE_VER_R13,
       K_INK_GEXP_IQ4NL_WAVE_T1_R13, K_INK_GEXP_IQ4NL_WAVE_COMPACT_R13, K_INK_GEMM_IQ4NL_WAVE_EXPMAJ_R13,
       K_INK_REPACK_Q4K_WAVE_R13, K_INK_Q4K_HEAD_WAVE_R13, K_INK_Q4K_HEAD_WAVE_CAP_TOPK_R13, K_INK_DS_BASE_Q4K_WAVE_IDMAP_R13,
       K_INK_REPACK_Q8_WAVE_R13, K_INK_GEMV_Q8_WAVE_HT_R13,
       K_INK_GEMM_Q8_MULTI3_R13, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13, K_INK_GEMM_Q8_MED_SK_R13,
       K_INK_KV_SCONV_VCLIP_STORE_PF_R13, K_INK_SCONV_POST_PF_R13, K_INK_ATTN_RES_NORM_Q8_PF_R13,
       K_INK_GEMM_F32_ROUTER_BF16_R13, K_INK_GEMM_F32_ROUTER_EXACT_R13,
       K_INK_REL_ATTN_PF_FAR_POLY_R13, K_INK_REL_ATTN_PF_SB_POLY_R13,
       K_INK_DCACHE_UNSHUF_Q4_R16, K_INK_DCACHE_UNSHUF_F16_R16, K_INK_KV_COPY_LIST_R16,
       K_INK_DS_QKV_ROPE_Q4K_R17, K_INK_FLUTE_SITU_VER_T8_R17, K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17,
       K_INK_REL_ATTN_PF_SWA_FAST_R17, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17, K_INK_GEMM_IQ4NL_WAVE_M64_R17,
       K_INK_QKV_SCONV_KV_GLOB_Q4_R18,
       K_N };
static const char *kname[K_N] = {"ie_embed_q4", "ie_embed_f32", "ie_rmsnorm", "ie_quant_q8", "ie_gemv_q4q8", "ie_gemv_q8q8",
                                 "ie_gemv_f32", "ie_bias",      "ie_add",     "ie_swiglu",   "ie_rope",
                                 "ie_kv_store", "ie_attn",      "ie_argmax",   "ie_rope_kv", "ie_attn_split",
                                 "ie_embed_q8", "ie_qkn_rope_kv", "ie_gdn", "ie_gemv_q8q8_t", "ie_gemv_q8q8_tr", "ie_gemm_q8", "ie_ring_store", "ie_attn_pf", "ie_gemm_h", "ie_gnorm", "ie_gdn1", "ie_rmsnorm_t", "ie_attn_pfg", "ie_gdn_prep", "ie_gdn_wy", "ie_gdn_seq", "ie_gemm_q8r", "ie_gemv_q4kq8", "ie_gemv_q4kq8_tr", "ie_gemm_q4kr", "ie_gemv_f32_t", "ie_gemv_q4kq8_tr8", "ie_gemv_q6kq8", "ie_gemv_q6kq8_tr", "ie_gemv_q6kq8_tr8", "ie_gemm_q6kr", "ie_gemv_f32_tw", "ie_gemv_q4kq8_ts2", "ie_gemv_q6kq8_ts2", "ie_attn_split_t", "ie_topk_part", "ie_topk_merge", "ie_attn_kv", "ie_attn_fa", "ie_attn_fa_q8", "ie_attn_fa2", "ie_gemm_f32_s", "ie_gemm_q4kr_sb", "ie_requant_sb", "ie_q8_f16", "ie_gemm_q4k_h", "ie_gemm_q4k_h256", "ie_copy_rows", "ie_df_conv", "ie_df_qkv", "ie_df_attn", "ie_gemv_q5kq8", "ie_gemv_iq4xsq8", "ie_gexp", "ie_moe_route", "ie_moe_sum", "ie_qkn_rope_kv2", "ie_attn_sw", "ie_attn_gq", "ie_gexp_t", "ie_moe_sort", "ie_attn_fa_sw", "ie_gemm_kx", "ie_gemv_raw_q2k", "ie_gemv_raw_iq2xxs", "ie_gemv_raw_iq2xs", "ie_gemv_raw_iq3xxs", "ie_gemv_raw_iq1s", "ie_gemv_raw_iq2s", "ie_gemv_raw_iq1m", "ie_gemv_raw_iq3s",
               "ie_gemv_raw_q2k_tr", "ie_gemv_raw_iq2xxs_tr", "ie_gemv_raw_iq2xs_tr", "ie_gemv_raw_iq3xxs_tr", "ie_gemv_raw_iq1s_tr", "ie_gemv_raw_iq2s_tr", "ie_gemv_raw_iq1m_tr", "ie_gemv_raw_iq3s_tr",
               "ie_gemv_iq4xsq8_tr", "ie_gdn_replay",
               "ie_gemv_iq4xsq8_tr8",
               "ie_gemv_raw_q2k_tr4", "ie_gemv_raw_iq2xxs_tr4", "ie_gemv_raw_iq2xs_tr4", "ie_gemv_raw_iq3xxs_tr4", "ie_gemv_raw_iq1s_tr4", "ie_gemv_raw_iq2s_tr4", "ie_gemv_raw_iq1m_tr4", "ie_gemv_raw_iq3s_tr4",
               "ie_gemv_raw_q2k_tr8", "ie_gemv_raw_iq2xxs_tr8", "ie_gemv_raw_iq2xs_tr8", "ie_gemv_raw_iq3xxs_tr8", "ie_gemv_raw_iq1s_tr8", "ie_gemv_raw_iq2s_tr8", "ie_gemv_raw_iq1m_tr8", "ie_gemv_raw_iq3s_tr8",
               "ie_gemm_rq_q2k", "ie_gemm_rq_iq2xxs", "ie_gemm_rq_iq2xs", "ie_gemm_rq_iq3xxs", "ie_gemm_rq_iq1s", "ie_gemm_rq_iq2s", "ie_gemm_rq_iq1m", "ie_gemm_rq_iq3s",
               "ie_gemm_ri_q2k", "ie_gemm_ri_iq2xxs", "ie_gemm_ri_iq2xs", "ie_gemm_ri_iq3xxs", "ie_gemm_ri_iq1s", "ie_gemm_ri_iq2s", "ie_gemm_ri_iq1m", "ie_gemm_ri_iq3s", "ie_attn_long", "ie_attn_pl", "ie_topk_max", "ie_topk_sel", "ie_gemv_raw_tr8_m", "ie_rmsnorm_f", "ie_gdn1p", "ie_gemv_q8q8_ts", "ie_attn_long_e", "ie_attn_split_tp", "ie_df_attn_g", "ie_gemv_q4kq8_ts16", "ie_gemv_q4kq8_ts4", "ie_gemv_q6kq8_ts16", "ie_gemv_q6kq8_ts4", "ie_copy_list", "ie_qkn_rope_kv_rot", "ie_attn_unrot", "ie_vres", "ie_gate", "ie_gemv_raw_tr4_m", "ie_gemv_raw_swiglu", "ie_gemv_raw_swiglu_tr4", "ie_gemv_raw_swiglu_tr8",
               "ie_gemv_iq4xsq8_tr16",
               "ie_gemm_rq32_q2k", "ie_gemm_rq32_iq2xxs", "ie_gemm_rq32_iq2xs", "ie_gemm_rq32_iq3xxs", "ie_gemm_rq32_iq1s", "ie_gemm_rq32_iq2s", "ie_gemm_rq32_iq1m", "ie_gemm_rq32_iq3s",
               "ie_gemm_rq_swiglu",
               "ie_gemm_rq_t16_q2k", "ie_gemm_rq_t16_iq2xxs", "ie_gemm_rq_t16_iq2xs", "ie_gemm_rq_t16_iq3xxs", "ie_gemm_rq_t16_iq1s", "ie_gemm_rq_t16_iq2s", "ie_gemm_rq_t16_iq1m", "ie_gemm_rq_t16_iq3s",
               "ie_gemm_rq_t16_m", "ie_gemm_rq_t16_swiglu",
               "ie_gdn_prep_ring", "ie_gdn_wy_wmma", "ie_gdn_seq_wmma_gnorm",
               "ie_rmsnorm_mt", "ie_mtp_prenorm_q8",
               "ie_gemv_raw_q2k_tr16", "ie_gemv_raw_iq2xxs_tr16", "ie_gemv_raw_iq2xs_tr16", "ie_gemv_raw_iq3xxs_tr16", "ie_gemv_raw_iq1s_tr16", "ie_gemv_raw_iq2s_tr16", "ie_gemv_raw_iq1m_tr16", "ie_gemv_raw_iq3s_tr16",
               "ie_gemv_raw_tr16_m", "ie_gemv_raw_swiglu_tr16", "ie_attn_long_mp", "ie_q_scale_f16", "ie_gemv_q4k_swiglu",
               "ie_gemv_iq4nlq8", "ie_gemv_iq4nlq8_tr", "ie_gexp_raw", "ie_gexp_raw_t", "ie_gemm_rq_exp_iq3xxs",
               "ie_add_t", "ie_kv_store_t", "ie_vclip", "ie_attn_res", "ie_loop_gate", "ie_sconv",
               "ie_sconv_ring_store", "ie_rel_attn", "ie_rel_attn_pf", "ie_situ", "ie_logit_cap",
               "ie_saluki_lora_b", "ie_saluki_iq2xxs_tr8_r4", "ie_saluki_attn_long_mp", "ie_saluki_iq1s_q8_tr8", "ie_saluki_gdn1p",
               "ie_saluki_iq2s_tr8", "ie_saluki_iq1s_tr8", "ie_saluki_iq1s_down_tr8", "ie_saluki_lora_b_t32", "ie_saluki_iq2xxs_tr9",
               "ie_saluki_lora_a_t4", "ie_saluki_lora_a_t1", "ie_saluki_lora_a_v4",
               "ie_saluki_q2k_tr8_r4", "ie_saluki_iq2xs_tr9", "ie_saluki_iq1m_tr8_r4",
               "ie_saluki_iq3s_tr8_r4", "ie_saluki_iq3s_tr8_r2", "ie_saluki_iq3xxs_tr9",
               "ie_saluki_attn_long_mp_tr", "ie_saluki_gdn1p_tr",
               "ie_saluki_gemm_rq128_q2k", "ie_saluki_gemm_rq128_iq2xxs", "ie_saluki_gemm_rq128_iq2xs", "ie_saluki_gemm_rq128_iq3xxs",
               "ie_saluki_gemm_rq128_iq1s", "ie_saluki_gemm_rq128_iq2s", "ie_saluki_gemm_rq128_iq1m", "ie_saluki_gemm_rq128_iq3s",
               "ie_saluki_gemm_rq64_q2k", "ie_saluki_gemm_rq64_iq2xxs", "ie_saluki_gemm_rq64_iq2xs", "ie_saluki_gemm_rq64_iq3xxs",
               "ie_saluki_gemm_rq64_iq1s", "ie_saluki_gemm_rq64_iq2s", "ie_saluki_gemm_rq64_iq1m", "ie_saluki_gemm_rq64_iq3s",
               "ie_saluki_attn_pl", "ie_saluki_swiglu_v4", "ie_saluki_gdn_seq_wmma_gnorm",
               "ie_saluki_gemm_rq128_iq2xxs_sb", "ie_saluki_gemm_rq128_q2k_pipe",
               "ie_saluki_iq2xxs_tr9_pipe1",
               "ie_saluki_attn_long_mp_pipe1", "ie_saluki_attn_long_mp_tr_nospill",
               "ie_saluki_gemm_rq128_iq2s_pipe", "ie_saluki_gemm_rq128_iq3s_pipe", "ie_saluki_gemm_rq128_iq2xs_pipe",
               "ie_saluki_gemm_rq128_iq1m_pipe", "ie_saluki_gemm_rq128_iq3xxs_pipe",
               "ie_saluki_iq2s_tr8_pipe1", "ie_saluki_iq2xs_tr9_pipe1", "ie_saluki_iq3xxs_tr9_pipe1",
               "ie_saluki_iq1s_tr8_pipe1", "ie_saluki_q2k_tr8_r4_pipe1", "ie_saluki_iq1m_tr8_r4_pipe1",
               "ie_saluki_iq3s_tr8_r2_pipe1",
               "ie_saluki_gemm_rq128_iq2xxs_r10", "ie_saluki_gemm_rq128_q2k_r10", "ie_saluki_gemm_rq128_iq1s_r10",
               "ie_saluki_attn_pl_r10", "ie_saluki_attn_long_mp_r10", "ie_saluki_attn_long_mp_tr_r10",
               "ie_saluki_iq2xxs_r4_lds", "ie_saluki_iq2xxs_tr9_r10", "ie_saluki_iq1s_tr9_r10",
               "ie_saluki_q2k_r4_lds", "ie_saluki_iq2s_r4_lds", "ie_saluki_iq2xs_r4_lds",
               "ie_saluki_iq1m_tr9_r10", "ie_saluki_iq3s_r4_lds",
               "ie_saluki_gemm_rq128_iq2xxs_r11", "ie_saluki_gemm_rq128_iq2s_r11", "ie_saluki_gemm_q8r_r11",
               "ie_saluki_qkn_rope_kv_r11", "ie_saluki_attn_long_mp_r11", "ie_saluki_gdn_wy_wmma_r11",
               "ie_saluki_gemv_raw_tr8_m_r11", "ie_saluki_q2k_tr9_r11", "ie_saluki_lora_b_r11",
               "ie_saluki_topk_r11",
               "ie_inkling_rel_attn_pf_r1", "ie_inkling_rel_attn_dec_r1",
               "ie_inkling_gexp_raw_iq3xxs_r1", "ie_inkling_gemm_rq_exp_iq3xxs_r1",
               "ie_inkling_gexp_iq4nl_r1", "ie_inkling_gemm_iq4nl_exp_r1",
               "ie_inkling_gemm_q8_small_r1", "ie_inkling_gemm_q8_nb2_r1",
               "ie_inkling_gemv_q8_nb2_r1", "ie_inkling_gemv_q8_small_r1",
               "ie_inkling_attn_res_r1", "ie_inkling_rmsnorm_mt_r1",
               "ie_inkling_moe_sort_r1", "ie_inkling_situ_r1", "ie_inkling_moe_sum_r1",
               "ie_inkling_loop_gate_r1", "ie_inkling_sconv_r1", "ie_inkling_vclip_r1",
               "ie_inkling_gemm_rq_exp_iq3xxs_r2", "ie_inkling_gexp_iq3xxs_situ_r2",
               "ie_inkling_gemv_q8_med_r2", "ie_inkling_gemv_q8_multi2_r2", "ie_inkling_gemm_q8_med_r2",
               "ie_inkling_lc_prenorm_q8_r2", "ie_inkling_lc_wfg_gate_r2",
               "ie_inkling_kv_sconv_vclip_store_r2", "ie_inkling_kv_ring_store_r2", "ie_inkling_kv_sconv_vclip_store_ctx_r2",
               "ie_inkling_sconv_add_r2", "ie_inkling_moe_sum_sconv_add_r2", "ie_inkling_gate_q8_r2",
               "ie_inkling_gemm_f32_router_r2", "ie_inkling_router_route_dec_r2",
               "ie_inkling_gemm_iq4nl_exp_r2",
               "ie_inkling_embed_q8_ctx_r2", "ie_inkling_embed_q8_batch_r2",
               "ie_inkling_vclip_ctx_r2", "ie_inkling_sconv_ctx_r2", "ie_inkling_sconv_add_ctx_r2",
               "ie_inkling_moe_sum_sconv_add_ctx_r2", "ie_inkling_kv_store_ctx_r2",
               "ie_inkling_rel_attn_dec_ctx_r2",
               "ie_inkling_gemm_rq_exp_iq3xxs_r3", "ie_inkling_gexp_iq3xxs_situ_r3",
               "ie_inkling_gexp_raw_iq3xxs_r3", "ie_inkling_gexp_iq4nl_r3",
               "ie_inkling_gemm_f32_router_r3", "ie_inkling_rel_attn_pf_r3",
               "ie_inkling_rel_attn_ver_r4", "ie_inkling_sconv_hist_r4", "ie_inkling_sconv_commit_r4",
               "ie_inkling_gexp_raw_iq3xxs_ver_r4", "ie_inkling_gexp_iq4nl_ver_r4", "ie_inkling_gemv_f32_router_ver_r4",
               "ie_dspark_dflare_mix_r4", "ie_dspark_block_init_r4", "ie_dspark_attn_r4",
               "ie_dspark_concat_q8_r4", "ie_dspark_rnn_step_r4", "ie_dspark_add_q8_r4",
               "ie_dspark_block_init_zsync_r5", "ie_dspark_concat_q8_zsync_r5", "ie_dspark_rnn_step_zsync_r5",
               "ie_dspark_add_q8_zsync_r5", "ie_dspark_gemv_p_q4_zsync_r5", "ie_dspark_cap_argmax_zsync_r5",
               "ie_dspark_gemv_q8_zsync_r5", "ie_dspark_gemv_q4k_zsync_r5", "ie_dspark_gemv_q6k_zsync_r5",
               "ie_inkling_gemv_q8_small_ver_r5",
               "ie_inkling_attn_res_4out_r6", "ie_inkling_lc_prenorm_q8_4x_r6",
               "ie_inkling_lc_down_4x_r6", "ie_inkling_lc_wfg_gate_norm_r6",
               "ie_inkling_moe_sort_compact_r6", "ie_inkling_gexp_raw_iq3xxs_compact_r6",
               "ie_inkling_gexp_iq4nl_compact_r6", "ie_inkling_gexp_raw_iq3xxs_slot_r6",
               "ie_inkling_gexp_iq4nl_slot_r6", "ie_inkling_gemm_rq_exp_iq3xxs_situ_r6",
               "ie_inkling_rel_attn_ver_qtile_r6",
               "ie_inkling_router_route_exact_t1_r7", "ie_inkling_router_route_sort_ver_r7",
               "ie_inkling_kv_sconv_vclip_store_r7", "ie_inkling_sconv_post_r7",
               "ie_inkling_moe_sum_sconv_add_r7", "ie_inkling_exp_down_tail_t1_r7", "ie_inkling_exp_down_tail_ver_r7",
               "ie_inkling_qkv_qclip_r7", "ie_inkling_rel_clip_sink_gate_r7",
               "ie_inkling_gexp_iq3xxs_situ_compact_r7", "ie_inkling_attn_res_norm_q8_r7", "ie_inkling_wo_sconv_post_r7",
               "ie_inkling_gemv_q4k_head_ver_r7",
               "ie_inkling_rel_attn_ver_swa_qtile_r7", "ie_inkling_rel_attn_ver_glob_wmma_r7",
               "ie_inkling_rel_attn_pf_r7", "ie_inkling_rel_attn_pf_split_r7",
               "ie_inkling_gexp_iq3xxs_flute_situ_t1_r7", "ie_inkling_gexp_iq3xxs_flute_situ_compact_r7",
               "ie_inkling_gexp_iq4nl_bw_t1_r7", "ie_inkling_gexp_iq4nl_bw_compact_r7", "ie_inkling_gemv_q8_bw_r7",
               "ie_inkling_q4k_head_cap_topk_r7",
               "ie_inkling_ds_base_q4k_idmap_r7", "ie_inkling_ds_gemv_p_q4_idmap_zsync_r7", "ie_inkling_ds_cap_sample_idmap_zsync_r7",
               "ie_inkling_argmax_batched_r7", "ie_inkling_topk_batched_r7",
               "ie_inkling_ds_cap_sample_zsync_r7", "ie_inkling_ds_attn_long_r7",
               "ie_inkling_moe_pf_worklist_r7", "ie_inkling_gemm_rq_exp_iq3xxs_situ_r7",
               "ie_inkling_gemm_iq4nl_exp_r7",
               "ie_inkling_gemm_q8_med_r7", "ie_inkling_gemm_q8_small_r7", "ie_inkling_gemm_q8_64x64_r7",
               "ie_inkling_router_route_pf_r7",
               "ie_inkling_kv_sconv_vclip_store_pf_r8", "ie_inkling_sconv_post_pf_r8",
               "ie_inkling_ds_gemv_p_cap_sample_zsync_r8",
               "ie_inkling_moe_sort_adap_r8", "ie_inkling_gexp_iq3xxs_situ_nj1_r8", "ie_inkling_gexp_iq3xxs_situ_njm_r8",
               "ie_inkling_gexp_iq4nl_nj1_r8", "ie_inkling_gexp_iq4nl_njm_r8",
               "ie_inkling_rel_attn_ver_tree_r8", "ie_inkling_subspan_glue_r8",
               "ie_inkling_qkv_qclip_t8_r9", "ie_inkling_rel_clip_sink_gate_t8_r9",
               "ie_inkling_wo_sconv_post_t1_r9", "ie_inkling_wo_sconv_post_t8_r9",
               "ie_inkling_gemm_iq4nl_exp_r9", "ie_inkling_gemm_q8_med_r9", "ie_inkling_gemm_q8_64x64_r9",
               "ie_inkling_gemm_rq_exp_iq3xxs_situ_r9",
               "ie_inkling_repack_iq3xxs_flute_r10", "ie_inkling_gemm_rq_exp_iq3xxs_flute_situ_r10",
               "ie_inkling_gexp_iq3xxs_flute_situ_t1_nt_r10", "ie_inkling_gexp_iq3xxs_flute_situ_compact_nt_r10",
               "ie_inkling_gexp_iq3xxs_t1_nt_r10", "ie_inkling_gexp_iq4nl_tail_t1_nt_r10", "ie_inkling_gexp_iq4nl_t1_nt_r10",
               "ie_inkling_q4k_head_ver_nt_r10", "ie_inkling_gemv_q8_ht_r10",
               "ie_inkling_gexp_iq3xxs_situ_wsplit_t1_r10", "ie_inkling_gexp_iq3xxs_situ_wsplit_ver_r10",
               "ie_inkling_rel_attn_dec_gate_q8_r10", "ie_inkling_rel_attn_ver_gate_q8_r10", "ie_inkling_rel_attn_ver_glob_wmma_gate_q8_r10",
               "ie_inkling_gemm_iq4nl_expmaj_r10", "ie_inkling_gemm_iq4nl_scatter_r10",
               "ie_inkling_rel_attn_pf_far_r10", "ie_inkling_rel_attn_pf_near_merge_r10", "ie_inkling_rel_attn_pf_sb_r10",
               "ie_inkling_gemm_q8_fp8_med_r10", "ie_inkling_gemm_iq4nl_fp8_expmaj_r10", "ie_inkling_gemm_f32_router_bf16_r10",
               "ie_inkling_gemm_q8_med_swiz_r10", "ie_inkling_gemm_q8_64x64_swiz_r10",
               "ie_inkling_lc_wfg_gate_norm_r11", "ie_inkling_lc_pipe_attn_r11", "ie_inkling_lc_pipe_mlp_r11",
               "ie_inkling_qkv_sconv_kv_r11", "ie_inkling_wo_sconv_post_t8_r11", "ie_inkling_rel_attn_dec_glob_r11",
               "ie_inkling_monomoe_t1_r11", "ie_inkling_rel_attn_ver_swa_wmma_r11", "ie_inkling_rel_attn_ver_swa_qt2_r11",
               "ie_inkling_kv_store_glob_q4_r14", "ie_inkling_rel_attn_dec_glob_q4_r14", "ie_inkling_rel_attn_ver_glob_q4_r14",
               "ie_inkling_rel_attn_pf_glob_q4_r14", "ie_inkling_ds_rope_fill_r14", "ie_inkling_moe_wl_filter_r14",
               "ie_inkling_rel_attn_ver_glob_q4_wmma_r15", "ie_inkling_rel_attn_dec_glob_q4_fast_r15", "ie_inkling_kv_synth_fill_r15",
               "ie_inkling_rel_attn_pf_split_glob_q4_r15", "ie_inkling_rel_attn_pf_far_glob_q4_r15", "ie_inkling_rel_attn_pf_near_glob_q4_r15",
               "ie_inkling_rel_attn_pf_glob_q4_fast_r15",
               "ie_inkling_c1_sconv_vclip_glob_q4_store_r16", "ie_inkling_rel_attn_ver_glob_q4_tree_r16", "ie_inkling_kv_store_glob_q4_rot_pf_r16",
               "ie_inkling_ds_add_q8_batch_r12", "ie_inkling_ds_rnn_fused_zsync_r12",
               "ie_inkling_ds_qkv_rope_q4k_r12", "ie_inkling_ds_attn_wmma_q8_r12", "ie_inkling_ds_proj_res_norm_q8_q4k_r12",
               "ie_inkling_kv_sconv_vclip_store_tree_r12", "ie_inkling_sconv_post_tree_r12",
               "ie_inkling_exp_down_tail_ver_tree_r12", "ie_inkling_rel_attn_ver_glob_wmma_tree_r12",
               "ie_inkling_lc_pipe_attn_exact_r16", "ie_inkling_lc_pipe_mlp_exact_r16",
               "ie_inkling_rel_attn_ver_swa_wmma_exact_r16", "ie_inkling_rel_attn_ver_swa_qt2_exact_r16", "ie_inkling_rel_attn_ver_swa_qtile_exact_r16",
               "ie_inkling_repack_iq4nl_wave_r13", "ie_inkling_gexp_iq4nl_wave_tail_t1_r13", "ie_inkling_gexp_iq4nl_wave_ver_r13",
               "ie_inkling_gexp_iq4nl_wave_t1_r13", "ie_inkling_gexp_iq4nl_wave_compact_r13", "ie_inkling_gemm_iq4nl_wave_expmaj_r13",
               "ie_inkling_repack_q4k_wave_r13", "ie_inkling_q4k_head_wave_r13", "ie_inkling_q4k_head_wave_cap_topk_r13", "ie_inkling_ds_base_q4k_wave_idmap_r13",
               "ie_inkling_repack_q8_wave_r13", "ie_inkling_gemv_q8_wave_ht_r13",
               "ie_inkling_gemm_q8_multi3_r13", "ie_inkling_gemm_rq_exp_iq3xxs_flute_l0lut_r13", "ie_inkling_gemm_q8_med_sk_r13",
               "ie_inkling_kv_sconv_vclip_store_pf_r13", "ie_inkling_sconv_post_pf_r13", "ie_inkling_attn_res_norm_q8_pf_r13",
               "ie_inkling_gemm_f32_router_bf16_r13", "ie_inkling_gemm_f32_router_exact_r13",
               "ie_inkling_rel_attn_pf_far_poly_r13", "ie_inkling_rel_attn_pf_sb_poly_r13",
               "ie_inkling_dcache_unshuf_q4_r16", "ie_inkling_dcache_unshuf_f16_r16", "ie_inkling_kv_copy_list_r16",
               "ie_inkling_ds_qkv_rope_q4k_r17", "ie_inkling_flute_situ_ver_t8_r17", "ie_inkling_rel_attn_ver_glob_q4_wmma_fast_r17",
               "ie_inkling_rel_attn_pf_swa_fast_r17", "ie_inkling_gemm_rq_exp_iq3xxs_flute_m64_r17", "ie_inkling_gemm_iq4nl_wave_m64_r17",
               "ie_inkling_qkv_sconv_kv_glob_q4_r18"};
static const uint8_t ink_bit[K_N - K_INK_REL_ATTN_PF] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 33, 34, 34, 34, 34, 34, 35,
    36, 37, 38, 39, 40, 41,
    42, 43, 43, 44, 45, 46,
    47, 47, 47, 47, 47, 47,
    48, 48, 48, 48, 48, 48, 48, 48, 48, 49,
    50, 51, 52, 53, 54, 54, 54, 55, 55, 57, 58,
    59, 60, 61, 62, 63, 63, 63, 64, 65, 66, 67, 68, 76, 77, 78, 79, 80,
    81, 81, 82, 82, 83, 84, 88, 88, 88, 92, 93, 94, 95,
    69, 70, 71, 72, 73, 73, 74, 75, 75, 85, 86, 86, 86, 86, 86, 89, 90,
    96, 97, 98, 98, 99, 100, 101, 102,
    103, 104,
    105, 105, 105, 106, 106, 107, 108,
    109, 109, 110, 110, 110,
    112, 113, 114, 114, 115,
    116, 116, 117, 118, 118,
    111, 122, 122, 121, 124, 126, 123, 125, 125,
    153, 153, 153, 153, 154, 91,
    155, 156, 157, 158, 159, 159, 162, 163, 164, 165,
    128, 128, 129, 129, 129, 131, 131, 131, 131,
    142, 142, 143, 143, 143,
    144, 144, 144, 144, 144, 144,
    145, 145, 145, 145,
    146, 146,
    148, 149, 150,
    151, 151, 151, 151, 151,
    152, 152,
    160, 160, 161,
    166, 167, 168, 169, 170, 171, 172};
_Static_assert(sizeof(ink_bit) == (size_t)(K_N - K_INK_REL_ATTN_PF), "ink_bit table length mismatch");
/* ie_gdn: conv input ring slots and state slots per linear layer */
/* ie_gdn: conv input ring slots (as in ie_kernels.c); the state slots per
 * linear layer are gpu_backend.ns: at least the tokens of a verify run */
enum { GDN_RING = 32, GDN_RECF = 260 }; /* GDN_RECF: floats of one head's record of a token (ie_kernels.c) */
/* The argmax kernel: workgroups, and its device scratch (partial results and
 * the counter of finished workgroups). */
enum { ARGMAX_GROUPS = 128 };

/* Device copies of the weights of one op. */
typedef struct {
  void *w0, *w1; /* Q4/Q8: words, scales; f32 matrix: floats; vec: floats */
  void *bias;    /* GEMV: the fused bias (o->v), or NULL */
  void *nw;      /* GEMV: the weight of the fused RMSNorm (o->nv), or NULL */
} dop;

/* Device arrays packed into a few large allocations (slab_take, next to sdev_put). */
typedef struct {
  void **a;     /* the allocations */
  char **cur;   /* per allocation: its free part (NULL: an array of its own) */
  size_t *left;
  uint32_t n, cap;
} slab_list;
static void *slab_take(slab_list *s, size_t bytes);

#define IE_HIP_LAUNCH_PARAM_BUFFER_POINTER ((void *)(uintptr_t)0x01)
#define IE_HIP_LAUNCH_PARAM_BUFFER_SIZE    ((void *)(uintptr_t)0x02)
#define IE_HIP_LAUNCH_PARAM_END            ((void *)(uintptr_t)0x03)

enum { KMETA_MAX_ARGS = 64, KMETA_MAX_BYTES = 512 };

typedef struct {
  uint16_t total_bytes;
  uint16_t off[KMETA_MAX_ARGS];
  uint8_t sz[KMETA_MAX_ARGS];
  uint8_t n_args;
  uint8_t ok;
} k_arg_meta;

enum { INK_MOE_C_MAXL = 64, INK_MOE_C_MAXE = 256 };

typedef struct {
  int active;
  u32 n_exp, n_slots;
  size_t egu_eb, ed0_eb, ed1_eb, tot_eb;
  void *egu_host, *ed0_host, *ed1_host;
  void *slab_dev;
  void *egu_dev, *ed0_dev, *ed1_dev;
  int16_t slot_of[INK_MOE_C_MAXE];
  int16_t exp_of[INK_MOE_C_MAXE];
  uint32_t tick_of[INK_MOE_C_MAXE];
  uint32_t score[INK_MOE_C_MAXE];
  uint32_t tick, step_ctr;
  uint64_t pf_freq[INK_MOE_C_MAXE];
  u32 *pf_offs_pin;
  hipEvent_t pf_offs_ev;
  hipEvent_t w0_ready;       /* R57: cross-layer prefetched Wave 0 [0..half) ready on moe_c_cs */
  hipEvent_t pf_done_ev;     /* R57: compute stream finished reading C->slab_dev */
  int pf_offs_pending, pf_dirty;
  int w0_prefetched, pf_done_valid;
  uint8_t prot[INK_MOE_C_MAXE]; /* R58: 1 if slot is in SLRU protected segment */
  uint8_t hot_pin[INK_MOE_C_MAXE]; /* R77: IE_H38_PIN_HOT preferred non-eviction experts */
} ink_moe_cache_layer;

typedef struct {
  backend base;
  const model *m;
  const graph *g;
  hipModule_t mod;
  hipModule_t saluki_mod;
  hipModule_t inkling_mod;
  hipFunction_t k[K_N];
  k_arg_meta kmeta[K_N];
  int use_packed_args; /* R39 (H13): IE_HIP_PACKED_ARGS (opt-in default 0; 1: packed extra buffer) */
  char *arena; /* device */
  u32 *am_part, *am_count; /* argmax scratch (device) */
  int skip_argmax;         /* this run's argmax tokens are not wanted (the top K is taken instead): the model's argmax is not launched */
  u32 *at_count;           /* ie_attn_split: finished workgroups per head (device); ie_attn_split_t: per token too */
  float *at_part;          /* ie_attn_split_t: the partial results, at_pstride floats per token (ie_attn_long: at_lstride) */
  float *tk_buf;           /* top K: candidates (TK_ROWS x TK_NG x TK_MAX values, then indices), results */
  float *tk_pin;           /* top K: pinned host readback buffer (TK_ROWS * TK_MAX * 2 floats = 8 KiB) */
  size_t at_part_floats;   /* allocated capacity of at_part in floats */
  u32 at_pstride, at_tmax;
  u32 at_lstride, at_ltmax; /* ie_attn_long: floats of partial results per token, tokens per launch (at_part is shared) */
  int at_lpack;             /* IE_ATTN_LONG_PACK (default 1; 0: off): a launch's tokens at the stride of its own positions */
  int kvrot;                /* IE_KV_ROT=1: q, k and v rotated (ie_qkn_rope_kv_rot), the attention output back (ie_attn_unrot) */
  /* IE_KV_GROW (default; 0: off): the K and V cache of every attention layer is its own array of addresses with
   * physical memory mapped only for the positions in use (hipMemAddressReserve / hipMemCreate / hipMemMap; kv_grow 1),
   * instead of one allocation of n_ctx positions for all layers. At 131072 positions the cache is 4.6 GiB: a context that
   * is not full does not pay for it, and WDDM, when the VRAM budget is over, puts a whole allocation in shared memory (one
   * half of the cache read over PCIe at the speed of PCIe), which separate and smaller allocations avoid. Growing by
   * allocating a bigger array and copying does not work: the freed arrays stay allocated (about 2.2 GiB extra at 105K
   * positions, tools/kv_grow_test.py). kv_grow 2: separate arrays of the full size (no virtual memory in the runtime).
   * Not with the megakernel (it addresses one array) or ring layers (flint). */
  int kv_grow;
  void **kcl, **vcl;       /* the K and V array of each attention layer */
  u32 kv_cap, kv_step;     /* positions that may be used now (mapped, plus kv_slack), growth in steps of kv_step */
  size_t kv_chunk, kv_va, kv_mapped; /* mapping unit, bytes of addresses per array, bytes mapped per array */
  void **kv_h;             /* the physical chunks: [array 2 * layer + v][chunk] */
  size_t kv_nchunk;
  u32 *gm_count;           /* GEMV with a fused RMSNorm: finished workgroups (device) */
  u32 *ink_moe_rcount;     /* R7 Fusion B2: per-32-row-block completion counters ((dim+31)/32 u32s) */
  u32 *ink_qhead_cnt;      /* R7 Fusion D1: per-Q-head completion counters (n_head u32s) */
  u32 *ink_sconv_rcnt;     /* R8 Prefill sconv ring-commit completion counters (16 u32s) */
  u32 slot;                /* ie_gdn: the state slot that holds the current state */
  float *dfk, *dfv;        /* DFlash: the drafter KV cache [layer][df_ring][n_kv * hd] (f32), row = position % df_ring */
  u32 df_ring;
  float *sc_hist;          /* inkling2 verify sconv history: [vmax][sc_hist_stride] floats */
  u32 sc_hist_stride, sc_ver_pos, sc_ver_T;
  int sc_defer;
  struct {
    int ready, qkind;
    uint16_t *kc[8], *vc[8];
    u32 kv_cap[8];
    u32 kv_win[8];           /* effective sliding window per layer (0: full; IE_DS_GLOB_WIN overrides global layers) */
    /* IE_DS_KV_GROW (default; 0: off): the K and V arrays of the global (unwindowed) layers are reserved addresses for
     * kv_cap positions with physical memory mapped only for the positions in use, like the main KV cache (kv_ensure).
     * The kernels still see one contiguous array and the same ring index (p % kv_cap). Windowed layers stay hipMalloc. */
    int kv_grow;
    uint8_t kv_vm[8];             /* layer il uses reserved addresses */
    u32 kv_rows, kv_step;    /* positions backed by memory now (all kv_vm layers), growth step */
    size_t kv_chunk, kv_va, kv_mapped, kv_nchunk, kv_rowb; /* mapping unit, bytes reserved / mapped per array, bytes per row */
    void **kv_h;             /* physical chunks: [2 * layer + v][chunk] */
    float *rcos, *rsin;
    double *rope_inv_freq;   /* IE_DS_ROPE_OTF=1: 512 B FP64 inv_freq for on-the-fly cos/sin fill */
    u32 rope_cap;            /* row capacity of dynamic rcos/rsin when rope_otf != 0 */
    int rope_otf;            /* 1: fill rcos/rsin on-the-fly via K_INK_DS_ROPE_FILL_R14 */
    float *fuse_w, *mask_embed, *out_norm, *tok_norm, *mk_dflare_norm, *mk_rnn_bias, *mk_hidden_bias;
    void *mk_rnn_w0, *mk_rnn_w1, *mk_ho_w0, *mk_ho_w1, *mk_w1_w0, *mk_w1_w1, *head_w0, *head_w1;
    u32 head_rows;
    u32 base_stride;
    int head_kind;           /* MAT_Q8, or MAT_Q4K / MAT_Q6K when output.weight is one (IE_TENSOR_OVERLAY, a requantized file) */
    void *p_w0, *p_w1;       /* IE_DS_SPLIT: P = head x mk_hidden_out, [head_rows, markov_rank] Q4_0/Q8_0 (NULL: unsplit) */
    int p_kind;              /* MAT_Q4 (29 MB, default) or MAT_Q8 (55 MB, IE_DS_SPLIT=q8) */
    float *base, *zero;      /* IE_DS_SPLIT: head x q8(hidden_i + bias) of a step's drafts [block][head_rows]; dim zeros */
    uint8_t *hq;             /* IE_DS_SPLIT: q8(hidden_i + bias) [block][xq_str] */
    void *zbuf;              /* R5/R7 zero-sync control + draft_ids/probs + qnode + partials (32 KiB) */
    void *zpin;              /* R7 pinned host readback buffer for probabilistic zsync (8 KiB) */
    /* R30/R70: 0-VRAM 60K+4K (and H27 2-tier 28K+4K -> 60K+4K) FR-Spec / MicroSpec certified id_map shortlist */
    u32 *id_map_dev;         /* device u32[65536] */
    u32 *id_core_host;       /* host u32[n_core_t0], ascending */
    u32 *id_core_t1_host;    /* H27 Tier 1 (61440) core IDs in host RAM for <20 us escalation */
    u32 *id_dyn_pin;         /* pinned host u32[4096] for async tail H2D */
    uint8_t *core_bm, *core_t0_bm, *core_t1_bm, *dyn_bm;
    u32 n_core, n_core_t0, n_core_t1, n_dyn, n_act;
    int sl_bypass, sl_tier, id_dyn_pinned;
    float sl_miss_ema;
    /* R33/R69: Multi-stream (mode 1/2) & same-stream Saguaro (mode 3) ds_ctx overlap behind target output head */
    hipStream_t ctx_stream;
    hipEvent_t ev_feat_ready, ev_ctx_done, ev_head_ready;
    int ctx_pending, ov_mode;
    u32 ctx_pos, ctx_T;
    float *frnn_prev;        /* R38 (H42): 9.2 KiB copy of frnn at pos-1 for post-token-1 GEN_CK_PROMPT snap */
    u32 frnn_prev_pos;       /* position (= n_prompt - 1) whose frnn is stored in frnn_prev */
    int frnn_prev_valid;
    float *dflare_norm[8], *attn_norm[8], *ffn_norm[8], *q_norm[8], *k_norm[8], *k_ctx_norm[8];
    void *wq0[8], *wq1[8], *wk0[8], *wk1[8], *wv0[8], *wv1[8], *wkc0[8], *wkc1[8], *wvc0[8], *wvc1[8];
    void *wo0[8], *wo1[8], *wgu0[8], *wgu1[8], *wd0[8], *wd1[8];
    uint8_t *ctx_q8, *xq, *aq, *gq, *cat_q8, *lat_q8, *h_q8;
    float *ctx_kv, *frnn, *h, *xn, *q, *k, *v, *att, *gu, *hidden, *state, *raw768, *delta, *logits;
    u32 *argmax;
    u32 ctx_q8_str, ctx_kv_str, h_str, xq_str, q_str, kv_str, aq_str, gu_str, gq_str;
  } ds;
  u32 ns;                  /* ie_gdn: state slots per linear layer (4, or 8 for more than 3 drafts; 1 with the records) */
  u32 vmax;                /* the most tokens of a verify run (8 or 16; 1 when there is no verify run) */
  float *rec;              /* ie_gdn records: [layer][vmax - 1 tokens][nv heads][GDN_RECF floats] of a verify run (NULL: a state slot per token) */
  float *rec_buf[2];       /* double-buffered record arrays so lazy replay reads the last run's records while writing the next */
  int rec_idx;
  float *lazy_rec;         /* pending GDN replay records from gpu_accept / gpu_accept_tree (NULL when none) */
  u32 lazy_mask;           /* pending node bitmask for lazy GDN replay (0 when none) */
  uint64_t lazy_rls;       /* per-layer float stride of lazy_rec */
  size_t rec_bytes;        /* its size in bytes */
  u32 rec_n;               /* the records of the last verify run (tokens 1 .. rec_n) not yet applied by gpu_accept */
  int attn_split;          /* use ie_attn_split (hd <= IE_ATT_MAX_HD, and not IE_ATTN=old) */
  int attn_gq;             /* flint: ie_attn_gq for decode (IE_ATTN_SW=1: ie_attn_sw) */
  uint32_t gq_ch;          /* its chunk: 256 positions (IE_ATTN_GQ_CH: 1 .. 256, for tests) */
  uint32_t gq_min;         /* from this position count on (IE_ATTN_GQ_MIN) */
  uint32_t gq_s;           /* at most this many splits per kv head (IE_ATTN_GQ_S, default 32) */
  int gq_ch_fixed;         /* IE_ATTN_GQ_CH set: that chunk always */
  int flint;               /* the model is flint (its megakernel builds) */
  u32 *ms_offs, *ms_list, *ms_packs, *ms_npacks; /* flint/inkling MoE sort + R6 compact packs */
  u32 *ms_packs1, *ms_npacks1, *ms_packsM, *ms_npacksM; /* R8 adaptive nj==1 vs nj==2..4 packs */
  int ink_moe_all_slot;                          /* 1 if every OP_GEMV_EXP supports R6 slot kernels */
  int ink_iq3_flute;                             /* R42 (H34+H01): 1 iff all 24 physical IQ3_XXS egu buffers are FLUTE SoA */
  int attn_kv;             /* use ie_attn_kv for decode and verify (the K/V of a split read once; not IE_ATTN=split) */
  int has_long;            /* the code object has ie_attn_long */
  int has_split_tp;        /* the code object has ie_attn_split_tp (ie_attn_split_t with early loads) */
  int has_long_e;          /* and ie_attn_long_e (the same with the V loads first) */
  int has_long_mp;         /* and ie_attn_long_mp (single-KV-pass multi-pair-group Q8 long attention) */
  int kv_only;             /* sec == 4: run only the MTP KV-write prefix (skipping wq + q-heads + post-KV ops) */
  int has_topk_fast;       /* the code object has ie_topk_max and ie_topk_sel */
  int has_pl;              /* the code object has ie_attn_pl (prompt-chunk attention at long positions) */
  int has_gdn1p;           /* the code object has ie_gdn1p (linear attention of a verify run, state-free work ahead of the loop) */
  int has_q8ts;            /* the code object has ie_gemv_q8q8_ts (few-row Q8 GEMV over more workgroups) */
  int has_dfg;             /* the code object has ie_df_attn_g (DFlash attention, the reads shared per KV head) */
  int has_ts16;            /* the code object has ie_gemv_q4kq8_ts16 / _ts4 and ie_gemv_q6kq8_ts16 / _ts4 */
  int has_cl;              /* the code object has ie_copy_list (and the tree kernels: a tree verify can run) */
  /* a tree verify (tree_table): the node table and the nodes' RoPE rows (device), the copy list and its scratch */
  unsigned char *tr_dev;
  float *tr_rope;
  unsigned long long *cl_dev;
  unsigned char *cl_scr;
  size_t cl_scr_bytes;
  unsigned char *tr_pin;         /* pinned host ring for async tr_tab H2D uploads */
  unsigned long long *cl_pin;    /* pinned host ring for async copy_list H2D uploads */
  unsigned long long *cl_host;   /* persistent host entry scratch for gpu_accept_tree */
  u32 tr_ring, cl_ring;
  int tr_on;               /* the ops of this run are a tree's */
  u32 tr_pos;              /* its position */
  unsigned char tr_tab[384];
  uint64_t ink_tree_mask;  /* R32: bit (t*8+j)==1 iff node j is an ancestor of (or equal to) node t */
  u32 ink_tree_dep_pack;   /* R32: 4-bit logical tree depth per node t in [0..7] */
  u32 ink_tree_par_pack;   /* R68: 4-bit topological parent per node t in [0..7] (linear = 0x65432100u) */
  u32 ink_tree_split;      /* R32: first node t>=2 with par[t]==0 (T if linear chain) */
  int ink_tree_nonlin;     /* R68: 1 if any node t>=1 has par[t] != t-1 */
  int has_tr8m;            /* the code object has ie_gemv_raw_tr8_m (several raw GEMVs of one input in one launch) */
  int has_tr4m;            /* the code object has ie_gemv_raw_tr4_m (2 to 4 tokens, several raw GEMVs in one launch) */
  int has_raw_swiglu;      /* the code object has ie_gemv_raw_swiglu[|_tr4|_tr8] (fused gate + up + SwiGLU + Q8) */
  int has_iq4tr8;          /* the code object has ie_gemv_iq4xsq8_tr8 (IQ4_XS, 5 to 8 tokens, 2 rows per wave) */
  int has_iq4tr16;         /* the code object has ie_gemv_iq4xsq8_tr16 (IQ4_XS, up to 16 tokens, 2 rows per wave) */
  int has_rq32;            /* the code object has ie_gemm_rq32_* (128x32 short-prefill raw WMMA) */
  int has_rq_swiglu;       /* the code object has ie_gemm_rq_swiglu (fused dual-matrix prefill SwiGLU) */
  int has_rqt16;           /* the code object has ie_gemm_rq_t16_* (single-pass matrix-core verify, T <= 16) */
  int has_rqt16_m;         /* the code object has ie_gemm_rq_t16_m (multi-projection single-pass verify) */
  int has_rqt16_swiglu;    /* the code object has ie_gemm_rq_t16_swiglu (fused gate + up + SwiGLU, T <= 16) */
  int has_gdn_wmma;        /* the code object has ie_gdn_prep_ring / ie_gdn_wy_wmma / ie_gdn_seq_wmma_gnorm */
  int has_norm_mt;         /* the code object has ie_rmsnorm_mt (multi-WG RMSNorm + Q8) */
  int has_mtp_prenorm;     /* the code object has ie_mtp_prenorm_q8 (fused MTP embed + enorm + hnorm + Q8) */
  int has_tr16;            /* the code object has ie_gemv_raw_*_tr16 (coalesced 10..16 token raw GEMV) */
  int has_tr16m;           /* the code object has ie_gemv_raw_tr16_m (multi-matrix 10..16 token raw GEMV) */
  int has_swiglu_tr16;     /* the code object has ie_gemv_raw_swiglu_tr16 (fused gate+up+SwiGLU+Q8, 10..16 tokens) */
  int has_q_scale_f16;     /* the code object has ie_q_scale_f16 (scaled fp16 Q prepass for 4-WG/WGP ie_attn_pl) */
  int has_q4k_swiglu;      /* the code object has ie_gemv_q4k_swiglu (fused MAT_Q4K gate+up+SwiGLU+Q8, T <= 16) */
  int attn_long;           /* use ie_attn_long for the tokens at positions >= long_min (hd 256; IE_ATTN_LONG=0: never) */
  u32 long_min;            /* IE_ATTN_LONG_MIN: the first position that ie_attn_long computes */
  u32 *at_gcount;          /* ie_attn_long: finished splits per group, [token][head][group] (device, zero) */
  u32 at_gmax;             /* its groups per head: ceil(ceil(n_ctx / 128) / 8) */
  /* IE_ATTN=check: after each ie_attn_split, also run ie_attn into chk and
   * compare the two outputs on the host (max |a - b| / max |a|). */
  int attn_check;
  float *chk, *chk_a, *chk_b;
  double chk_worst;
  uint32_t chk_n;
  /* host time spent issuing the launches of a step (not waiting), and how many launches that was */
  double host_ms;
  uint32_t host_n;
  uint64_t host_launches;
  void *xh;         /* ie_gemm_q4k_h: the fp16 activations of a chunk (T x the largest Q4_K K) */
  size_t xh_bytes;
  void *rq;         /* ie_requant_sb output (prompt chunks): T x the largest Q4_K input row */
  size_t rq_bytes;
  void *kc, *vc;    /* KV cache: kvb bytes per element (2: fp16, the kernels have ie_kv_f16; 4: f32; 1: q8_0, see kvq8) */
  u32 kvb;
  u32 kvq8;         /* the q8_0 KV cache (IE_KV_Q8=1; the kernels have ie_kv_q8, see KVROWP in ie_kernels.c) */
  u32 kvq4;         /* the 4-bit KV cache (IE_KV_Q4=1; the kernels have ie_kv_q4) */
  size_t kvrowb;    /* bytes of one row (position) of the KV cache of a layer: n_kv heads of hd values */
  float *rcos, *rsin;
  float *ring, *st; /* qwen35 linear attention state (see cpu.c) */
  float *sc_ring;   /* inkling2 sconv 4-tap ring buffer (m->sc_tot * 4 floats) */
  size_t sc_ring_bytes;
  float *sc_ring_keep; /* the ring as a small prompt chunk found it (ink_sp_keep_ring), allocated at the first one */
  int sc_ring_kept;    /* 1: the current gpu_run copied the ring to sc_ring_keep */
  u32 *ink_ctx_dev;         /* inkling2 HIP Graph T=1 decode device ctx: [0]=tok, [1]=pos */
  u32 *ink_ctx_host;        /* pinned host mirror of ink_ctx_dev */
  u32 *ink_toks_dev;        /* inkling2 prefill batched embed token ids on device */
  u32 *ink_toks_pin;        /* 16 * 512 * 4 = 32 KiB pinned ring for K_INK_EMBED_Q8_BATCH_R2 H2D */
  hipEvent_t ink_toks_ev[16]; /* per-slot H2D completion fence preventing ring overwrite on >16 queued chunks */
  u32 ink_toks_ring;
  u32 ink_toks_cap;
  u32 ink_toks_slot;        /* R50 (H09): per-slot pinned ring capacity (>= 512, matches g->T up to 1024) */
  u32 *am_pin;              /* pinned host buffer: 256 B for T=1 argmax, verify argmax, and DSpark zbuf D2H, then the
                             * word AM_PIN_SP for the persistent kernels' poison flag */
  u32 *ink_lc_count;        /* inkling2 R6 wfg_gate_norm per-(ctrl, t_tile) atomic counters */
  hipStream_t main_stream;  /* dedicated hipStreamNonBlocking default compute stream on Linux ROCm */
  hipStream_t ink_gstream;  /* dedicated non-blocking stream for inkling2 HIP Graph capture/replay */
  void *ink_pgraph[8];      /* R35 piecewise hipGraphExec_t[0..ink_n_pieces-1] for inkling2 T=1 decode */
  hipEvent_t ink_pev[8];    /* R35 WDDM HostQueue retirement markers between pieces */
  u32 ink_n_pieces;
  uint64_t ink_graph_key;   /* (swa_nsplit << 48) | (glob_nsplit << 32) | (mhash & 0xffffffffULL) */
  uint64_t ink_mask;        /* active IE_INKLING_KERNEL_MASK (bits 0..63) */
  uint64_t ink_mask2;       /* active IE_INKLING_KERNEL_MASK2 / upper hex128 (bits 64..127) */
  uint64_t ink_mask3;       /* active IE_INKLING_KERNEL_MASK3 / upper hex192 (bits 128..191) */
  int ink_glob_kv_mode;     /* 0=f16 (default), 2=q4 (72 B/hd global-only; SWA stays f16) */
  u32 ink_glob_kv_rot;      /* 0=none, 1=K FWHT-128, 3=K+V FWHT-128 */
  size_t kv_glob_rowb;      /* per-position byte stride of full-length global layers (2048 f16, 576 q4) */
  int moe_c_on;             /* H38: 1 when outer-layer host-backed VRAM SLRU cache is active */
  u32 moe_c_slots;          /* VRAM slots per cached outer layer */
  u32 moe_c_nlayers;        /* number of cached outer layers */
  ink_moe_cache_layer *moe_c;
  u32 *moe_rt_pin;          /* 2 KiB pinned host buffer for rt D2H/remap/H2D */
  void *moe_rt_dev;         /* 2 KiB device buffer for remapped rt */
  hipStream_t moe_c_cs;     /* R57/R58: hipStreamNonBlocking DMA stream for H38 overlap */
  hipStream_t moe_c_exec_s; /* R57/R58: created blocking compute stream (avoids NULL-stream host-block) */
  hipEvent_t moe_c_ready[2];/* R57: ping-pong half p DMA finished on moe_c_cs */
  hipEvent_t moe_c_done[2]; /* R57: ping-pong half p compute finished on compute stream */
  hipEvent_t moe_c_egu_ev;  /* R58: Mode A/B egu DMA done before ed0/ed1 starts on moe_c_cs */
  hipEvent_t moe_c_ed_ev;   /* R58: Mode A/B ed0/ed1 DMA done on moe_c_cs before IQ4NL */
  hipEvent_t moe_c_rt_ev;   /* R89: non-timing event for 32B/256B rt_orig D2H sync (avoids StreamSynchronize) */
  uint64_t moe_c_hits, moe_c_misses, moe_c_dma_bytes, moe_c_waves, moe_c_subbatches;
  int ink_graph_cap;        /* 1 while capturing T=1 decode graph -> emit *_ctx kernels */
  int in_step;              /* 1 while inside gpu_step() T=1 decode run_ops */
  int in_verify;            /* 1 while inside gpu_run() T=2..16 verify run_ops (R40 H19) */
  u32 ink_swa_nsplit, ink_glob_nsplit;
  /* R34: Low-VGPR (<=64) WDDM-guarded sub-span persistent glue dispatcher (bit 90) */
  void *ink_sp_dev;         /* 64 * 16 * 80 B = 80 KiB device task ring */
  void *ink_sp_pin;         /* 64 * 16 * 80 B = 80 KiB pinned host task ring */
  hipEvent_t ink_sp_ev[64];
  u32 *ink_sp_sync;         /* 16 B device sync control block (zero-init once; sync[2]=poison_flag) */
  u32 ink_sp_ring;
  void *stage_pin;          /* reusable pinned H2D staging buffer for ext_rows / gpu_set_rope */
  size_t stage_pin_cap;
  hipEvent_t stage_ev;
  int stage_pending;
  int ink_sp_poisoned, ink_sp_used;
  hipEvent_t ink_sp_flag_ev; /* behind a run's read of sync[2] into am_pin[AM_PIN_SP] (ink_sp_queue_flag) */
  int ink_sp_flag_q;         /* 1: that read is queued; 2: queued with ink_sp_flag_ev behind it */
  int ink_h17_probed, ink_h16_probed;
  float *snap_ring[IE_SNAP_MAX], *snap_st[IE_SNAP_MAX]; /* the prompt cache snapshots (gpu_snap), allocated at the first save: in host memory
                                     * (pageable; 2 x 160 MB less VRAM at 128K), IE_SNAP_HOST=0: in VRAM */
  char *snap_h[IE_SNAP_MAX];
  char *snap_kv[IE_SNAP_MAX];  /* sliding-window KV rings (inkling2/flint), host RAM under snap_host(), else VRAM */
  char *snap_sc[IE_SNAP_MAX];  /* inkling2 sconv ring snapshots */
  char *snap_dskv[IE_SNAP_MAX]; /* dspark sliding-window KV rings + frnn, host RAM under snap_host(), else VRAM */
  int live_snap, live_hbuf;    /* snapshot index matching the live GPU state / hbuf row 0 (-1 when dirty) */
  uint32_t live_snap_pos;      /* position at which live_snap was saved/restored (guards SWA ring wrap) */
  int q16_ready_op;            /* op index of next OP_ATTN whose scaled fp16 Q16 was pre-emitted into b->xh (-1: none) */
  char *snap_pin;              /* 2 x SNAP_PIN_CH pinned staging buffer for pipelined host<->device snap_copy */
  hipEvent_t snap_ev[2];
  hipStream_t snap_cs;
#ifdef _WIN32
  CRITICAL_SECTION snap_async_cs;
  CONDITION_VARIABLE snap_async_cv;
  HANDLE snap_async_th;
#else
  pthread_mutex_t snap_async_cs;
  pthread_cond_t snap_async_cv;
  pthread_t snap_async_th;
#endif
  int snap_async_init, snap_async_stop;
  volatile int snap_async_busy;
  int snap_async_k;
  u32 snap_async_pos, snap_async_slack;
  size_t snap_async_nr, snap_async_ds;
  /* the chunked linear attention of prompt chunks (ie_gdn_prep/wy/seq):
   * scratch for T tokens, or NULL (graph T <= 16 or no linear layers) */
  float *cq_qk, *cq_v, *cq_bg, *cq_u, *cq_w, *cq_m, *cq_g;
  void *tok0, *tok1; /* token_embd */
  dop *d;
  /* host -> device map of uploaded arrays */
  const void **hk;
  void **hv;
  uint32_t nh, caph;
  slab_list us; /* the blocks those arrays are in (slab_take) */
  hipEvent_t e0, e1;
  /* IE_PROFILE=1: one event after each op; the time between two events is
   * the GPU time of that op (with the gap before it). */
  int prof;
  hipEvent_t *pev;
  double *pms;
  uint32_t psteps;
  void *route_stats; /* IE_ROUTE_STATS=1 diagnostic collector (NULL when off) */
  /* IE_HOST_STREAM=1 (opt-in): the host layers' arrays stay in pinned memory and are copied by
   * DMA into hs_ns VRAM slots during each pass (hs_before / hs_after); streamed layer s always runs from slot
   * s % hs_ns, so the ops' weight pointers are fixed. */
  int hs_on;
  u32 hs_n, hs_ns;
  int32_t *hs_op;            /* op -> streamed layer whose weights it reads, or -1 */
  u32 *hs_last;              /* the last op of each streamed layer */
  struct hs_arr { const void *src; size_t bytes, off; } *hs_a; /* the arrays of all streamed layers, by layer */
  u32 *hs_a0;                /* streamed layer s: arrays hs_a[hs_a0[s] .. hs_a0[s + 1]) */
  char *hs_slot[16];
  hipStream_t hs_cs;         /* the copy stream (non-blocking) */
  hipEvent_t *hs_done;       /* streamed layer s is in its slot */
  hipEvent_t hs_free[16];    /* the slot's last user has run */
  int hs_pending;            /* the streamed layer being run (its slot is freed after its last op) */
  /* Wave 14 (R72 H36a/H36b/H37): wave-repacked weight state (all opt-in OFF by default). */
  int ink_iq4_wave, ink_q4k_wave, ink_q8_wave;
  void *ink_q4k_w0, *ink_q4k_w1;
  void **ink_q8p_op;         /* per-op contiguous packed Q8_0 buffer (NULL unless IE_INKLING_Q8_REPACK=1) */
  void **ink_q8p_allocs;     /* unique device allocations to free at gpu_close */
  u32 ink_q8p_nalloc;
  /* Wave 15 (R78-R80): async/pipelined disk-cache KV I/O, GPU unshuffle staging, and fast ephemeral stash. */
  hipEvent_t kv_h2d_ev[64];
  uint8_t kv_h2d_ev_valid[64];
  int kv_h2d_piped, kv_async_active;
  void *dc_stage_dev;
  size_t dc_stage_bytes;
  void *ephem_pin;
  size_t ephem_pin_cap;
  u32 ephem_pos_saved;
} gpu_backend;

/* gpu_backend.am_pin: the index of the word that receives sync[2], behind the 256 B of argmax readback */
#define AM_PIN_SP 64u

/* The copy of streamed layer s into its slot, on the copy stream, after the slot's previous user ran. */
static void hs_copy(gpu_backend *b, u32 s, int wait) {
  const u32 sl = s % b->hs_ns;
  if (wait) HIP(H.StreamWaitEvent(b->hs_cs, b->hs_free[sl], 0));
  for (u32 k = b->hs_a0[s]; k < b->hs_a0[s + 1]; k++)
    HIP(H.MemcpyAsync(b->hs_slot[sl] + b->hs_a[k].off, b->hs_a[k].src, b->hs_a[k].bytes, hipMemcpyHostToDevice, b->hs_cs));
  HIP(H.EventRecord(b->hs_done[s], b->hs_cs));
}
/* Streamed layer s has run: free its slot and fill it with the next layer that uses it (cyclically, so the copies
 * of the next pass's first layers overlap the end of this one). */
static void hs_after(gpu_backend *b, u32 s) {
  HIP(H.EventRecord(b->hs_free[s % b->hs_ns], cur_stream));
  hs_copy(b, (s + b->hs_ns) % b->hs_n, 1);
}
/* Before op i: finish the previous streamed layer if op i is past it; wait for op i's layer to be in its slot. */
static void hs_before(gpu_backend *b, u32 i) {
  if (b->hs_pending >= 0 && i > b->hs_last[b->hs_pending]) {
    hs_after(b, (u32)b->hs_pending);
    b->hs_pending = -1;
  }
  const int s = b->hs_op[i];
  if (s >= 0 && s != b->hs_pending) {
    HIP(H.StreamWaitEvent(cur_stream, b->hs_done[s], 0));
    b->hs_pending = s;
  }
}

/* flint: ie_attn_gq (the q heads of a kv head together) for a token at
 * position pos when pos + 1 >= gq_min, else ie_attn_sw; the whole step the
 * same (the megakernel build). Default 1: ie_attn_gq at every position
 * (UD-Q4_K_XL, ctx 4096: 5.79 against 5.85 ms per token). */
#ifndef IE_GQ_MIN
#define IE_GQ_MIN 1u
#endif
/* flint chunks: ie_gemm_kx (WMMA) for Q4_K / Q5_K / IQ4_XS when T >= IE_GEMM_MIN
 * (default 17) and nb % 4 == 0; else ie_gexp_t (the arithmetic of decode).
 * IE_GEMM_KX=0: always ie_gexp_t. */
static int gx_wmma(const gpu_backend *b, u32 T, u32 nb, u32 kind) {
  (void)b;
  static int on = -1, gmin = -1;
  if (on < 0) on = getenv("IE_GEMM_KX") ? atoi(getenv("IE_GEMM_KX")) : 1; /* debug: a kind number = only that kind */
  if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
  return on && (on == 1 || (u32)on == kind) && (int)T >= gmin && nb % 4u == 0u &&
         (kind == (u32)MAT_Q4 || kind == (u32)MAT_Q4K || kind == (u32)MAT_Q5K || kind == (u32)MAT_IQ4XS || kind == (u32)MAT_IQ4NL);
}
#define IE_MS_MAXP 8192u /* the pairs (token, choice) of a chunk: kernels/ie_kernels.c MS_MAXP */
static int gq_use(const gpu_backend *b, uint32_t pos) { return b->attn_gq && pos + 1u >= b->gq_min; }

static void *upload(gpu_backend *b, const void *host, size_t bytes) {
  for (uint32_t i = 0; i < b->nh; i++)
    if (b->hk[i] == host) return b->hv[i]; /* tied output: one copy */
  void *dev = slab_take(&b->us, bytes);
  HIP(H.Memcpy(dev, host, bytes, hipMemcpyHostToDevice));
  if (b->nh == b->caph) {
    b->caph = b->caph ? 2 * b->caph : 64;
    b->hk = realloc(b->hk, b->caph * sizeof(void *));
    b->hv = realloc(b->hv, b->caph * sizeof(void *));
  }
  b->hk[b->nh] = host;
  b->hv[b->nh++] = dev;
  return dev;
}

static void upload_mat(gpu_backend *b, const mat *w, void **w0, void **w1) {
  if (w->d0) { /* streamed at load */
    *w0 = w->d0, *w1 = w->d1;
    return;
  }
  const size_t ne = w->n_exp > 1 ? w->n_exp : 1; /* experts: n_exp matrices one after the other */
  if (w->kind == MAT_RAWQ) { /* raw GGUF blocks: qs only */
    *w0 = NULL;
    *w1 = w->d1 ? w->d1 : upload(b, w->qs, (size_t)ie_rawq_bytes(w) * ne);
    return;
  }
  if (w->kind != MAT_F32) {
    *w0 = upload(b, w->qw, (size_t)mat_qw_words(w->kind, w->rows, w->cols) * 4 * ne);
    *w1 = upload(b, w->qs, (size_t)mat_qs_n(w->kind, w->rows, w->cols) * 2 * ne);
  } else {
    *w0 = upload(b, w->f, (size_t)w->rows * w->cols * 4 * ne);
    *w1 = NULL;
  }
}

static uint32_t gpu_step(backend *bk, uint32_t tok, uint32_t pos, float *logits, double *ms);
static void gpu_run(backend *bk, int sec, const uint32_t *toks, uint32_t T, uint32_t pos, int last_only, uint32_t *out,
                    float *prob);
static void ds_split_setup(gpu_backend *b);
static void ds_shortlist_setup(gpu_backend *b, const char *hsaco);
static void ds_ctx_drain(gpu_backend *b);

/* ie-lab (backend.h): weights changed in place. A streamed matrix lives in w->d0 (words, or floats) and w->d1
 * (scales); Q4_0, Q8_0 and F32 store row r at r * (words or floats per row), so rows r0 .. of a fused matrix are
 * one contiguous range of each array. Pinned host arrays (w->host) are written directly. */
static void patch_bytes(void *dst, int host, const void *src, size_t n) {
  if (host) memcpy(dst, src, n);
  else HIP(H.Memcpy(dst, src, n, hipMemcpyHostToDevice));
}
int gpu_patch_mat(backend *bk, const mat *w, uint32_t r0, const mat *part) {
  (void)bk;
  if (!w->d0 || part->kind != w->kind || part->cols != w->cols || r0 + part->rows > w->rows || w->n_exp > 1) return 0;
  HIP(H.DeviceSynchronize());
  if (w->kind == MAT_F32) {
    patch_bytes((float *)w->d0 + (size_t)r0 * w->cols, w->host, part->f, (size_t)part->rows * w->cols * 4);
    return 1;
  }
  if (w->kind != MAT_Q8 && w->kind != MAT_Q4) return 0;
  const size_t words = w->kind == MAT_Q8 ? 8 : 4; /* u32 per 32-weight block */
  patch_bytes((uint32_t *)w->d0 + (size_t)r0 * w->nb * words, w->host, part->qw, (size_t)part->rows * w->nb * words * 4);
  patch_bytes((uint16_t *)w->d1 + (size_t)r0 * w->nb, w->host, part->qs, (size_t)part->rows * w->nb * 2);
  return 1;
}
int gpu_patch_vec(backend *bk, const vec *v) {
  gpu_backend *b = (gpu_backend *)bk;
  const graph *g = b->g;
  const size_t n = (size_t)v->n * 4;
  int done = 0;
  HIP(H.DeviceSynchronize());
#define PUT(p) do { if (p) { HIP(H.Memcpy((p), v->f, n, hipMemcpyHostToDevice)); done++; } } while (0)
  for (uint32_t i = 0; i < g->n_ops; i++) {
    const op *o = &g->ops[i];
    if (o->v == v) PUT(o->w ? b->d[i].bias : b->d[i].w0);
    if (o->nv == v) PUT(b->d[i].nw);
    if (o->kind == OP_ATTN && o->sk == v) PUT(b->d[i].w1);
    if (o->kind == OP_GDN) {
      const layer *L = &b->m->l[o->layer];
      if (&L->conv == v) PUT(b->d[i].w0);
      if (&L->dt_bias == v) PUT(b->d[i].w1);
      if (&L->ssm_a == v) PUT(b->d[i].bias);
      if (&L->ssm_norm == v) PUT(b->d[i].nw);
    }
  }
#undef PUT
  return done;
}
static void gpu_accept(backend *bk, uint32_t k);
static int gpu_tree_ok(backend *bk, uint32_t pos, uint32_t T);
static void tree_begin(gpu_backend *b, u32 pos, u32 T);
static void gpu_accept_tree(backend *bk, const uint8_t *path, uint32_t k);
static void gpu_snap(backend *bk, int save, int k, int hbuf, uint32_t pos);
static u32 ink_moe_slot_max(const gpu_backend *b) {
  if (!b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && !b->k[K_INK_GEXP_IQ4NL_SLOT_R6]) return 0u;
  static int env_v = -2;
  if (env_v == -2) {
    const char *e = getenv("IE_INK_MOE_SLOT_MAX");
    env_v = (e && *e) ? atoi(e) : -1;
  }
  if (env_v >= 0) return (u32)env_v;
  return b->k[K_INK_MOE_SORT_COMPACT_R6] ? 2u : 16u;
}
static u32 ink_qtile_min(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_QTILE_MIN");
    v = (e && *e) ? atoi(e) : 2048;
  }
  return v > 0 ? (u32)v : 0u;
}
static int ink_iq3_repack_want(void) {
  const char *e = getenv("IE_INKLING_IQ3_REPACK");
  if (e && *e) return atoi(e) != 0;
  return 1; /* R42 (H34+H01): promoted default (IE_INKLING_IQ3_REPACK=0 opts out to AoS) */
}
static int ink_fp8_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *g = getenv("IE_INKLING_FP8_WMMA");
    if (g && g[0] == '0') v = 0;
    else {
      const char *e = getenv("IE_INK_FP8_MODE");
      v = (e && *e) ? atoi(e) : 3; /* bit0: q8_fp8_med_r10, bit1: iq4nl_fp8_expmaj_r10 */
    }
  }
  return v;
}
static int ink_ver_slice8(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_VER_SLICE8");
    v = (e && *e) ? (atoi(e) != 0) : 0; /* R53 (H21b): opt-in during screen; flip to 1 on promotion */
  }
  return v;
}
static int ink_h15_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H15_MODE");
    v = (e && *e) ? atoi(e) : 7; /* bit0: T1, bit1: ver_glob_wmma, bit2: ver_swa/short */
  }
  return v;
}
static int ink_h09_256k_chunk1024(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H09_256K_CHUNK1024");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R56 (H09-256K): promoted default (IE_H09_256K_CHUNK1024=0 or IE_CHUNK_LONG_512=1 opts out) */
  }
  return v;
}
static int ink_h38_async_pf(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H38_ASYNC_PF");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R57 (H38-ASYNC-PF): promoted default (IE_H38_ASYNC_PF=0 opts out) */
  }
  return v;
}
static int ink_h38_ed_overlap(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H38_ED_OVERLAP");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R58 (H38-DEC-OV): default ON; set IE_H38_ED_OVERLAP=0 to disable */
  }
  return v;
}
static int ink_h38_slru_pct(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H38_SLRU_PCT");
    v = (e && *e) ? atoi(e) : 0; /* R58: 0 = decaying LFU; 1..95 = 2-segment SLRU protected % */
    if (v < 0) v = 0;
    if (v > 95) v = 95;
  }
  return v;
}
static int ink_h38_draft_prot(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H38_DRAFT_PROT");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R58: 0 = only token 0 gets full score/protected promotion */
  }
  return v;
}
static u32 ink_pf_split_min_pos(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_PF_SPLIT_MIN_POS");
    v = (e && *e) ? atoi(e) : 8192;
    if (v < 0) v = 0;
  }
  return (u32)v;
}
static u32 ink_pf_far_min_pos(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_PF_FAR_MIN_POS");
    v = (e && *e) ? atoi(e) : 4096;
    if (v < 0) v = 0;
  }
  return (u32)v;
}
static int ink_q4_wmma_t1(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_Q4_WMMA_T1");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R59 promoted default: WMMA Q4 single-pass at T=1 (+43% at 256K) */
  }
  return v;
}
static u32 ink_q4_dec_maxsp(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_Q4_DEC_MAXSP");
    v = (e && *e) ? atoi(e) : 16; /* R59 measured sweet spot: 16 splits x 8 kv_heads = 128 WGs (2 WGs/CU) */
    if (v < 1) v = 1;
    if (v > 128) v = 128;
  }
  return (u32)v;
}
static u32 ink_q4_ver_maxsp(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_Q4_VER_MAXSP");
    v = (e && *e) ? atoi(e) : 16; /* R59 measured sweet spot: 16 splits x 8 kv_heads = 128 WGs (2 WGs/CU) */
    if (v < 1) v = 1;
    if (v > 128) v = 128;
  }
  return (u32)v;
}
static int ink_h21_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H21_MODE");
    if (!e || !*e) v = 1;
    else if (strcmp(e, "wmma") == 0) v = 1;
    else if (strcmp(e, "qt2") == 0) v = 2;
    else if (strcmp(e, "qtile") == 0) v = 3;
    else v = atoi(e); /* 1=SWA_WMMA (T<=8), 2=SWA_QT2 (T<=16), 3=SWA_QTILE_EXACT (T<=16) */
  }
  return v;
}
static int ink_exact_rescue(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_EXACT_RESCUE");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* Wave 14 opt-in OFF */
  }
  return v;
}
static int ink_h17_exact(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H17_EXACT");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R72 promoted default ON (=0 opts out) */
  }
  return v;
}
static int ink_h21_exact(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H21_EXACT");
    const char *m = getenv("IE_INK_H21_MODE");
    const int str_mode = m && (strcmp(m, "wmma") == 0 || strcmp(m, "qt2") == 0 || strcmp(m, "qtile") == 0);
    v = ((e && *e && atoi(e) != 0) || ink_exact_rescue() || str_mode) ? 1 : 0; /* Wave 14 opt-in OFF */
  }
  return v;
}
static int ink_h21_fuse_gate(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H21_FUSE_GATE");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* 1=fuse gate+q8 when eligible, 0=standalone OP_REL_ATTN */
  }
  return v;
}
static int ink_iq4_repack_want(void) {
  const char *e = getenv("IE_INKLING_IQ4_REPACK");
  return (e && *e) ? (atoi(e) != 0) : 1; /* R74 H36a promoted default ON (=0 opts out) */
}
static int ink_q4k_repack_want(void) {
  const char *e = getenv("IE_INKLING_Q4K_REPACK");
  return (e && *e) ? (atoi(e) != 0) : 1; /* R74 H36b promoted default ON (=0 opts out) */
}
static int ink_q8_repack_want(void) {
  const char *e = getenv("IE_INKLING_Q8_REPACK");
  return (e && *e) ? (atoi(e) != 0) : 1; /* R76 H37 promoted default ON (=0 opts out) */
}
static int ink_q8_multi3_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_Q8_MULTI3");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R74 H07 opt-in OFF */
  }
  return v;
}
static int ink_flute_l0lut_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_FLUTE_L0LUT");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R74 H10 opt-in OFF */
  }
  return v;
}
static int ink_q8_streamk_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_Q8_STREAMK");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R75 H11 opt-in OFF */
  }
  return v;
}
static int ink_pf_polish_r13_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_PF_POLISH_R13");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R75 H12 opt-in OFF */
  }
  return v;
}
static int ink_router_r13_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_ROUTER_R13");
    if (!e || !*e) v = 2; /* R75 exact router promoted default ON (=0 opts out) */
    else if (strcmp(e, "0") == 0) v = 0;
    else if (strcmp(e, "bf16") == 0 || strcmp(e, "1") == 0) v = 1;
    else if (strcmp(e, "exact") == 0 || strcmp(e, "2") == 0) v = 2;
    else v = 2;
  }
  return v;
}
static int ink_attn_poly_r13_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_ATTN_POLY_R13");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* H05b poly attention opt-in OFF */
  }
  return v;
}
static int ink_slab_color_want(void) {
  const char *e = getenv("IE_INK_SLAB_COLOR");
  return (e && *e && atoi(e) != 0) ? 1 : 0; /* R76 H39 slab coloring opt-in OFF */
}
static u32 ink_h38_pin_hot_req(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_H38_PIN_HOT");
    v = (e && *e && atoi(e) > 0) ? atoi(e) : 0; /* R77 H38 hot-pin opt-in OFF */
  }
  return (u32)v;
}
static int ink_dcache_unshuf_want(void) {
  const char *e1 = getenv("IE_DCACHE_UNSHUF"), *e2 = getenv("IE_DISK_LZ4");
  return ((e1 && *e1 && atoi(e1) != 0) || (e2 && *e2 && atoi(e2) != 0)) ? 1 : 0; /* R78 H43 opt-in OFF */
}
static int ink_ephem_fast_want(void) {
  const char *e = getenv("IE_EPHEM_FAST");
  return (e && *e) ? (atoi(e) != 0) : 1; /* R79 H44b promoted default ON (=0 opts out) */
}
static int ink_r17_ds_qkv_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_DS_QKV");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R73 R17 bit 166 promoted default ON (=0 opts out) */
  }
  return v;
}
static int ink_r17_flute_ver_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_FLUTE_VER");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R17 bit 167 promoted default ON (=0 opts out) */
  }
  return v;
}
static int ink_r17_q4_ver_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_Q4_VER");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R17 bit 168 opt-in OFF */
  }
  return v;
}
static int ink_r17_swa_pf_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_SWA_PF");
    v = (e && *e && atoi(e) != 0) ? 1 : 0; /* R17 bit 169 opt-in OFF */
  }
  return v;
}
static int ink_r17_flute_pf64_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_FLUTE_PF64");
    v = (e && *e) ? atoi(e) : 1; /* R75 R17 bit 170 worklist promoted default ON (=0 opts out) */
    if (v < 0 || v > 2) v = 0;
  }
  return v;
}
static int ink_r17_iq4_pf64_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_R17_IQ4_PF64");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R74 R17 bit 171 promoted default ON (=0 opts out) */
  }
  return v;
}
static int ink_h20_q4_want(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H20_Q4");
    v = (e && *e) ? (atoi(e) != 0) : 1; /* R89 H20 Q4-global-KV bit 172 default ON (=0 opts out) */
  }
  return v;
}
static int g_weights_loaded = 0;
static u32 ink_h17_ng(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H17_NG");
    v = (e && *e) ? atoi(e) : 64;
    if (v < 1) v = 1;
    if (v > 64) v = 64;
  }
  return (u32)v;
}
static u32 ink_h16_ng(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H16_NG");
    v = (e && *e) ? atoi(e) : 64;
    if (v < 1) v = 1;
    if (v > 64) v = 64;
  }
  return (u32)v;
}
static u32 ink_h18_ng(u32 dim) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INK_H18_NG");
    v = (e && *e) ? atoi(e) : 0;
  }
  return v > 0 ? (u32)v : ((dim + 15u) / 16u);
}
uint32_t gpu_chunk_clamp(uint32_t chunk, const model *m, uint32_t n_ctx) {
  if (chunk <= 512u || !m || m->arch != ARCH_INKLING2) return chunk;
  if (n_ctx >= 131072u && !getenv("IE_CHUNK_FORCE")) {
    const char *cl512 = getenv("IE_CHUNK_LONG_512");
    int allow_1024 = 0;
    if (ink_h09_256k_chunk1024() && !(cl512 && cl512[0] == '1')) {
      const char *gkve = getenv("IE_INK_GLOB_KV");
      const int is_q4_glob = gkve && (strcmp(gkve, "q4") == 0 || strcmp(gkve, "q4k") == 0 ||
                                      strcmp(gkve, "q4krot") == 0 || strcmp(gkve, "q4rot") == 0);
      const char *mcse = getenv("IE_MOE_CACHE_SLOTS");
      const int is_auto = mcse && (strcmp(mcse, "auto") == 0 || strcmp(mcse, "AUTO") == 0);
      const int req_slots = (mcse && *mcse && !is_auto) ? atoi(mcse) : 0;
      if (is_q4_glob && (is_auto || (req_slots > 0 && req_slots <= 64))) {
        uint64_t dxgi_b = 0ULL, dxgi_u = 0ULL;
        const int dxgi_ok = dxgi_local_mem(&dxgi_b, &dxgi_u) && dxgi_b > 0ULL;
        /* Only add static resident weights when called pre-load (ie-run: !g_weights_loaded); ie-serve already loaded them. */
        const uint64_t static_est = (dxgi_ok && !g_weights_loaded) ? ((m->ds ? 6400ULL : 5900ULL) << 20) : 0ULL;
        const uint64_t kv_est = 16ULL * (uint64_t)n_ctx * 576ULL + (260ULL << 20);
        const uint64_t arena_misc = (300ULL << 20);
        const uint64_t slots_est = is_auto ? 32ULL : (uint64_t)req_slots;
        const uint64_t h38_est = slots_est * 42300000ULL; /* 12 outer layers * 3.362 MiB/slot = 40.34 MiB/slot */
        const uint64_t min_res = (640ULL << 20);
        if (!dxgi_ok || dxgi_u + static_est + kv_est + arena_misc + h38_est + min_res <= dxgi_b) {
          allow_1024 = 1;
          fprintf(stderr, "gpu: keeping --chunk %u at n_ctx %u (q4 global KV + H38 active, proj reserve >= 640 MiB)\n",
                  chunk, n_ctx);
        }
      }
    }
    if (!allow_1024) {
      fprintf(stderr, "gpu: --chunk %u clamped to 512 (n_ctx %u >= 131072; set IE_CHUNK_FORCE=1 to override)\n", chunk, n_ctx);
      return 512u;
    }
  }
  if (!H.MemGetInfo) hip_load();
  size_t fr = 0, tot = 0;
  if (!H.MemGetInfo || H.MemGetInfo(&fr, &tot) != 0) return chunk;
  const double free_mb = (double)fr / 1048576.0;
  const char *me = getenv("IE_CHUNK_VRAM_MIN_MB");
  const double min_mb = (me && *me) ? atof(me) : 2048.0;
  uint32_t out = chunk;
  while (out > 512u) {
    const double extra_mb = (double)(out - 512u) * 0.28;
    if (free_mb >= min_mb + extra_mb) break;
    out = out > 768u ? 768u : 512u;
  }
  if (out != chunk)
    fprintf(stderr, "gpu: --chunk %u clamped to %u (free VRAM %.0f MB, min %.0f MB)\n", chunk, out, free_mb, min_mb);
  return out;
}
static size_t gpu_snap_io(backend *bk, int k, int out, void *buf, uint32_t pos);
static void gpu_kv_io(backend *bk, int out, uint32_t p0, uint32_t n, void *buf);
static void gpu_kv_io_async(backend *bk, int out, uint32_t p0, uint32_t n, void *buf, int layer_pipe);
static void gpu_kv_io_sync(backend *bk);
static int gpu_kv_io_unshuf(backend *bk, uint32_t p0, uint32_t n, const void *buf, uint32_t fmt, int async_pipe);
static int gpu_kv_ephem_copy(backend *bk, int save, uint32_t pos);
static void gpu_synth_kv_seed(backend *bk, uint32_t synth_pos);
static void snap_async_join(gpu_backend *b);
static void snap_async_shutdown(gpu_backend *b);
static void gpu_kv_trim(backend *bk, uint32_t keep_pos);
static void *gpu_host_alloc(backend *bk, size_t n);
static void gpu_host_free(backend *bk, void *p);
static inline size_t kv_layer_rowb(const gpu_backend *b, uint32_t kvi) {
  return (b->g->kv_len[kvi] >= b->g->n_ctx) ? b->kv_glob_rowb : b->kvrowb;
}
static void kv_ensure(gpu_backend *b, u32 need);
static void ds_kv_ensure(gpu_backend *b, u32 need);
/* IE_KV_TRACE (crash hunting): 1 logs the KV arrays' address ranges at load; 2 also every change of their mapped size */
static int kv_trace_on(void) {
  static int v = -1;
  if (v < 0) { const char *e = getenv("IE_KV_TRACE"); v = e ? atoi(e) : 0; }
  return v;
}

/* Diagnostic MoE expert routing & LRU cache simulator (IE_ROUTE_STATS=1, off by default). */
enum { RS_NCAP = 5, RS_MAXL = 64, RS_MAXE = 256 };
static const u32 rs_caps[RS_NCAP] = {32u, 48u, 64u, 80u, 96u};
typedef struct {
  u32 n_layers, n_exp, n_used, n_outer, n_core;
  uint8_t is_outer[RS_MAXL];
  u32 visits[RS_MAXL];
  uint64_t exp_bytes[RS_MAXL];
  u32 lru_warm[RS_MAXL][RS_NCAP][128];
  u32 lru_warm_n[RS_MAXL][RS_NCAP];
  u32 lru_cold[RS_MAXL][RS_NCAP][128];
  u32 lru_cold_n[RS_MAXL][RS_NCAP];
  uint64_t freq_pf[RS_MAXL][RS_MAXE];
  uint64_t freq_gen[RS_MAXL][RS_MAXE];
  /* group: 0=outer, 1=core; ph: 0=decode(T=1), 1=verify(2<=T<=16), 2=prefill(T>=17) */
  uint64_t calls[2][3];
  uint64_t tokens[2][3];
  uint64_t uniq_sum[2][3];
  u32 uniq_max[2][3];
  uint64_t warm_refs[2][3][RS_NCAP];
  uint64_t warm_hits[2][3][RS_NCAP];
  uint64_t warm_miss_bytes[2][3][RS_NCAP];
  uint64_t warm_overflow[2][3][RS_NCAP];
  uint64_t cold_refs[2][3][RS_NCAP];
  uint64_t cold_hits[2][3][RS_NCAP];
  uint64_t cold_miss_bytes[2][3][RS_NCAP];
  uint8_t *hbuf;
  size_t hcap;
} route_stats_t;

static void rs_lru_touch(u32 *arr, u32 *pn, u32 cap, u32 e) {
  u32 n = *pn;
  u32 pos = n;
  for (u32 j = 0; j < n; j++) {
    if (arr[j] == e) { pos = j; break; }
  }
  if (pos < n) {
    if (pos > 0u) {
      memmove(arr + 1, arr, (size_t)pos * sizeof(u32));
      arr[0] = e;
    }
  } else {
    u32 keep = n < cap ? n : (cap - 1u);
    if (keep > 0u) memmove(arr + 1, arr, (size_t)keep * sizeof(u32));
    arr[0] = e;
    if (n < cap) *pn = n + 1u;
  }
}

static uint64_t rs_mat_one_exp_bytes(const mat *w) {
  if (!w || !w->rows) return 0u;
  if (w->kind == MAT_RAWQ) return ie_rawq_bytes(w);
  if (w->kind == MAT_Q8) return (uint64_t)w->rows * (uint64_t)w->nb * 34u;
  if (w->kind == MAT_Q4 || w->kind == MAT_IQ4NL) return (uint64_t)w->rows * (uint64_t)w->nb * 18u;
  if (w->kind == MAT_F32) return (uint64_t)w->rows * (uint64_t)w->cols * 4u;
  return 0u;
}

static void route_stats_init(gpu_backend *b) {
  const char *e = getenv("IE_ROUTE_STATS");
  if (!e || !*e || atoi(e) == 0) return;
  const model *m = b->m;
  const graph *g = b->g;
  if (!m->n_exp || m->n_exp > RS_MAXE || !m->n_layer || m->n_layer > RS_MAXL) return;
  route_stats_t *rs = calloc(1, sizeof *rs);
  if (!rs) ie_die("out of memory (route_stats)");
  rs->n_layers = m->n_layer;
  rs->n_exp = m->n_exp;
  rs->n_used = m->n_used;
  for (uint32_t i = 0; i < g->n_main; i++) {
    const op *o = &g->ops[i];
    if (o->kind == OP_MOE_ROUTE && o->layer >= 0 && (u32)o->layer < rs->n_layers)
      rs->visits[(u32)o->layer]++;
  }
  uint64_t outer_eb = 0;
  for (u32 l = 0; l < rs->n_layers; l++) {
    const layer *L = &m->l[l];
    uint64_t eb = 0;
    if (L->egu.rows) eb += rs_mat_one_exp_bytes(&L->egu);
    else eb += rs_mat_one_exp_bytes(&L->eg) + rs_mat_one_exp_bytes(&L->eu);
    eb += rs_mat_one_exp_bytes(&L->ed);
    rs->exp_bytes[l] = eb;
    if (rs->visits[l] == 1u) {
      rs->is_outer[l] = 1u;
      rs->n_outer++;
      if (!outer_eb) outer_eb = eb;
    } else if (rs->visits[l] > 1u) {
      rs->n_core++;
    }
  }
  rs->hcap = (size_t)g->T * ((size_t)2u * m->n_used * 4u + 256u);
  rs->hbuf = malloc(rs->hcap);
  if (!rs->hbuf) ie_die("out of memory (route_stats hbuf)");
  b->route_stats = rs;
  fprintf(stderr, "gpu: IE_ROUTE_STATS=1 enabled (%u layers: %u outer, %u core, %u experts, %.3f MiB/outer-expert)\n",
          rs->n_layers, rs->n_outer, rs->n_core, rs->n_exp, (double)outer_eb / (1024.0 * 1024.0));
}

static void route_stats_record(gpu_backend *b, const op *o_rt, const void *rt_dev, u32 ost, u32 T) {
  route_stats_t *rs = (route_stats_t *)b->route_stats;
  if (!rs || !o_rt || o_rt->layer < 0 || (u32)o_rt->layer >= rs->n_layers || !T) return;
  const u32 l = (u32)o_rt->layer;
  const u32 K = o_rt->nh;
  if (!K || K > 32u) return;
  const size_t bytes = (size_t)T * (size_t)(ost ? ost : (2u * K * 4u));
  if (bytes > rs->hcap) {
    rs->hbuf = realloc(rs->hbuf, bytes);
    if (!rs->hbuf) ie_die("out of memory (route_stats hbuf grow)");
    rs->hcap = bytes;
  }
  HIP(H.Memcpy(rs->hbuf, rt_dev, bytes, hipMemcpyDeviceToHost));
  const int grp = rs->is_outer[l] ? 0 : 1;
  const int ph = (T == 1u) ? 0 : (T <= 16u ? 1 : 2);
  uint8_t seen[RS_MAXE];
  memset(seen, 0, rs->n_exp);
  u32 uniq[RS_MAXE];
  u32 n_uniq = 0u;
  const u32 stride = ost ? ost : (2u * K * 4u);
  for (u32 t = 0; t < T; t++) {
    const u32 *ids = (const u32 *)(rs->hbuf + (size_t)t * stride);
    for (u32 k = 0; k < K; k++) {
      const u32 id = ids[k];
      if (id >= rs->n_exp) continue;
      if (ph == 2) rs->freq_pf[l][id]++;
      else rs->freq_gen[l][id]++;
      if (!seen[id]) {
        seen[id] = 1u;
        uniq[n_uniq++] = id;
      }
    }
  }
  rs->calls[grp][ph]++;
  rs->tokens[grp][ph] += T;
  rs->uniq_sum[grp][ph] += n_uniq;
  if (n_uniq > rs->uniq_max[grp][ph]) rs->uniq_max[grp][ph] = n_uniq;
  for (u32 ci = 0; ci < RS_NCAP; ci++) {
    const u32 cap = rs_caps[ci];
    if (ph <= 1) {
      u32 whits = 0u, chits = 0u;
      const u32 wn = rs->lru_warm_n[l][ci], cn = rs->lru_cold_n[l][ci];
      for (u32 ui = 0; ui < n_uniq; ui++) {
        const u32 e = uniq[ui];
        for (u32 j = 0; j < wn; j++) if (rs->lru_warm[l][ci][j] == e) { whits++; break; }
        for (u32 j = 0; j < cn; j++) if (rs->lru_cold[l][ci][j] == e) { chits++; break; }
      }
      const u32 wmiss = n_uniq - whits, cmiss = n_uniq - chits;
      rs->warm_refs[grp][ph][ci] += n_uniq;
      rs->warm_hits[grp][ph][ci] += whits;
      rs->warm_miss_bytes[grp][ph][ci] += (uint64_t)wmiss * rs->exp_bytes[l];
      if (n_uniq > cap) rs->warm_overflow[grp][ph][ci]++;
      rs->cold_refs[grp][ph][ci] += n_uniq;
      rs->cold_hits[grp][ph][ci] += chits;
      rs->cold_miss_bytes[grp][ph][ci] += (uint64_t)cmiss * rs->exp_bytes[l];
    }
    for (u32 t = 0; t < T; t++) {
      const u32 *ids = (const u32 *)(rs->hbuf + (size_t)t * stride);
      for (u32 k = 0; k < K; k++) {
        const u32 id = ids[k];
        if (id >= rs->n_exp) continue;
        rs_lru_touch(rs->lru_warm[l][ci], &rs->lru_warm_n[l][ci], cap, id);
        if (ph <= 1) rs_lru_touch(rs->lru_cold[l][ci], &rs->lru_cold_n[l][ci], cap, id);
      }
    }
  }
}

static int rs_cmp_u64_desc(const void *a, const void *b) {
  const uint64_t va = *(const uint64_t *)a, vb = *(const uint64_t *)b;
  return (vb > va) ? 1 : ((vb < va) ? -1 : 0);
}

static void route_stats_finish(gpu_backend *b) {
  route_stats_t *rs = (route_stats_t *)b->route_stats;
  if (!rs) return;
  const u32 nl_out = rs->n_outer ? rs->n_outer : 1u;
  uint64_t outer_eb = 0;
  for (u32 l = 0; l < rs->n_layers; l++) if (rs->is_outer[l]) { outer_eb = rs->exp_bytes[l]; break; }
  const uint64_t gen_calls_out = rs->calls[0][0] + rs->calls[0][1];
  const uint64_t gen_steps_out = gen_calls_out / nl_out;
  const uint64_t ver_steps_out = rs->calls[0][1] / nl_out;
  const uint64_t dec_steps_out = rs->calls[0][0] / nl_out;
  const double avg_u_ver = rs->calls[0][1] ? (double)rs->uniq_sum[0][1] / (double)rs->calls[0][1] : 0.0;
  const double avg_u_dec = rs->calls[0][0] ? (double)rs->uniq_sum[0][0] / (double)rs->calls[0][0] : 0.0;
  const double avg_u_core_ver = rs->calls[1][1] ? (double)rs->uniq_sum[1][1] / (double)rs->calls[1][1] : 0.0;
  fprintf(stderr,
          "route_stats: outer=%u layers (%.3f MiB/exp, total %.2f GiB), core=%u layers; "
          "steps(outer): dec=%llu (avg_u=%.2f max=%u), ver=%llu (avg_u=%.2f max=%u, core_avg_u=%.2f), pf_visits=%llu\n",
          rs->n_outer, (double)outer_eb / 1048576.0,
          (double)rs->n_outer * (double)rs->n_exp * (double)outer_eb / (1024.0 * 1024.0 * 1024.0),
          rs->n_core, (unsigned long long)dec_steps_out, avg_u_dec, rs->uniq_max[0][0],
          (unsigned long long)ver_steps_out, avg_u_ver, rs->uniq_max[0][1], avg_u_core_ver,
          (unsigned long long)rs->calls[0][2]);
  /* Static oracle top-S coverage over outer generation tokens */
  double static_cov[RS_NCAP] = {0};
  uint64_t tot_gen_act_out = 0;
  uint64_t top_sum[RS_NCAP] = {0};
  for (u32 l = 0; l < rs->n_layers; l++) {
    if (!rs->is_outer[l]) continue;
    uint64_t tmp[RS_MAXE];
    memcpy(tmp, rs->freq_gen[l], (size_t)rs->n_exp * sizeof(uint64_t));
    qsort(tmp, rs->n_exp, sizeof(uint64_t), rs_cmp_u64_desc);
    for (u32 e = 0; e < rs->n_exp; e++) tot_gen_act_out += tmp[e];
    for (u32 ci = 0; ci < RS_NCAP; ci++) {
      u32 cap = rs_caps[ci] < rs->n_exp ? rs_caps[ci] : rs->n_exp;
      for (u32 e = 0; e < cap; e++) top_sum[ci] += tmp[e];
    }
  }
  for (u32 ci = 0; ci < RS_NCAP; ci++)
    static_cov[ci] = tot_gen_act_out ? 100.0 * (double)top_sum[ci] / (double)tot_gen_act_out : 0.0;

  fprintf(stderr, "route_stats_json: {\"n_outer\":%u,\"n_core\":%u,\"n_exp\":%u,\"exp_mib\":%.4f,"
          "\"dec_steps\":%llu,\"ver_steps\":%llu,\"pf_outer_visits\":%llu,"
          "\"outer_dec_avg_u\":%.3f,\"outer_dec_max_u\":%u,\"outer_ver_avg_u\":%.3f,\"outer_ver_max_u\":%u,"
          "\"core_ver_avg_u\":%.3f,\"core_ver_max_u\":%u,\"slots\":[",
          rs->n_outer, rs->n_core, rs->n_exp, (double)outer_eb / 1048576.0,
          (unsigned long long)dec_steps_out, (unsigned long long)ver_steps_out,
          (unsigned long long)rs->calls[0][2], avg_u_dec, rs->uniq_max[0][0],
          avg_u_ver, rs->uniq_max[0][1], avg_u_core_ver, rs->uniq_max[1][1]);
  for (u32 ci = 0; ci < RS_NCAP; ci++) {
    const u32 cap = rs_caps[ci];
    const double freed_gib = (double)rs->n_outer * (double)(rs->n_exp > cap ? rs->n_exp - cap : 0u) * (double)outer_eb / (1024.0 * 1024.0 * 1024.0);
    const uint64_t wr_all = rs->warm_refs[0][0][ci] + rs->warm_refs[0][1][ci];
    const uint64_t wh_all = rs->warm_hits[0][0][ci] + rs->warm_hits[0][1][ci];
    const uint64_t wmb_all = rs->warm_miss_bytes[0][0][ci] + rs->warm_miss_bytes[0][1][ci];
    const uint64_t cr_all = rs->cold_refs[0][0][ci] + rs->cold_refs[0][1][ci];
    const uint64_t ch_all = rs->cold_hits[0][0][ci] + rs->cold_hits[0][1][ci];
    const double whit_all = wr_all ? 100.0 * (double)wh_all / (double)wr_all : 0.0;
    const double chit_all = cr_all ? 100.0 * (double)ch_all / (double)cr_all : 0.0;
    const double whit_ver = rs->warm_refs[0][1][ci] ? 100.0 * (double)rs->warm_hits[0][1][ci] / (double)rs->warm_refs[0][1][ci] : 0.0;
    const double whit_dec = rs->warm_refs[0][0][ci] ? 100.0 * (double)rs->warm_hits[0][0][ci] / (double)rs->warm_refs[0][0][ci] : 0.0;
    const double miss_mib_step_all = gen_steps_out ? (double)wmb_all / (1048576.0 * (double)gen_steps_out) : 0.0;
    const double miss_mib_step_ver = ver_steps_out ? (double)rs->warm_miss_bytes[0][1][ci] / (1048576.0 * (double)ver_steps_out) : 0.0;
    const double miss_mib_step_dec = dec_steps_out ? (double)rs->warm_miss_bytes[0][0][ci] / (1048576.0 * (double)dec_steps_out) : 0.0;
    const uint64_t ovf_ver = rs->warm_overflow[0][1][ci];
    fprintf(stderr, "%s{\"slots\":%u,\"freed_gib\":%.3f,\"warm_hit_pct\":%.2f,\"cold_hit_pct\":%.2f,"
            "\"ver_warm_hit_pct\":%.2f,\"dec_warm_hit_pct\":%.2f,\"static_cov_pct\":%.2f,"
            "\"miss_mib_step\":%.2f,\"ver_miss_mib_step\":%.2f,\"dec_miss_mib_step\":%.2f,\"ver_overflow_visits\":%llu}",
            ci ? "," : "", cap, freed_gib, whit_all, chit_all, whit_ver, whit_dec, static_cov[ci],
            miss_mib_step_all, miss_mib_step_ver, miss_mib_step_dec, (unsigned long long)ovf_ver);
  }
  fprintf(stderr, "]}\n");
  for (u32 ci = 0; ci < RS_NCAP; ci++) {
    const u32 cap = rs_caps[ci];
    const double freed_gib = (double)rs->n_outer * (double)(rs->n_exp > cap ? rs->n_exp - cap : 0u) * (double)outer_eb / (1024.0 * 1024.0 * 1024.0);
    const uint64_t wr_all = rs->warm_refs[0][0][ci] + rs->warm_refs[0][1][ci];
    const uint64_t wh_all = rs->warm_hits[0][0][ci] + rs->warm_hits[0][1][ci];
    const uint64_t wmb_all = rs->warm_miss_bytes[0][0][ci] + rs->warm_miss_bytes[0][1][ci];
    const double whit_all = wr_all ? 100.0 * (double)wh_all / (double)wr_all : 0.0;
    const double whit_ver = rs->warm_refs[0][1][ci] ? 100.0 * (double)rs->warm_hits[0][1][ci] / (double)rs->warm_refs[0][1][ci] : 0.0;
    const double whit_dec = rs->warm_refs[0][0][ci] ? 100.0 * (double)rs->warm_hits[0][0][ci] / (double)rs->warm_refs[0][0][ci] : 0.0;
    const double miss_mib_step_all = gen_steps_out ? (double)wmb_all / (1048576.0 * (double)gen_steps_out) : 0.0;
    const double miss_mib_step_ver = ver_steps_out ? (double)rs->warm_miss_bytes[0][1][ci] / (1048576.0 * (double)ver_steps_out) : 0.0;
    fprintf(stderr, "route_stats: slots=%2u freed=%.2f GiB | warm_LRU=%.2f%% (ver=%.2f%% dec=%.2f%%) static_top=%.2f%% | miss=%.1f MiB/step (ver=%.1f) ovf=%llu\n",
            cap, freed_gib, whit_all, whit_ver, whit_dec, static_cov[ci], miss_mib_step_all, miss_mib_step_ver,
            (unsigned long long)rs->warm_overflow[0][1][ci]);
  }
  free(rs->hbuf);
  free(rs);
  b->route_stats = NULL;
}
static int kv_all_full(const graph *g, const model *m) {
  for (uint32_t i = 0; i < m->n_kvl; i++)
    if (g->kv_len[i] != g->n_ctx) return 0;
  return 1;
}
static void gpu_read_rows(backend *bk, int id, uint32_t r0, uint32_t n, float *dst);
static int gpu_topk(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *val, uint32_t *idx);
static int topk_fits(uint32_t n, uint32_t nv, uint32_t K);
static int ink_moe_adap_mode(void) {
  static int m = -1;
  if (m < 0) m = getenv("IE_INK_MOE_ADAP_MODE") ? atoi(getenv("IE_INK_MOE_ADAP_MODE")) : 0;
  return m;
}
static void topk_prefetch(gpu_backend *b, uint32_t n);
static void topk_prefetch_clear(void);
static void ink_fused_q4k_head_run(gpu_backend *b, uint32_t r0, uint32_t T, uint32_t pos, int fold, int do_ss_ctx, uint32_t *out);
static void gpu_copy_rows(backend *bk, int dst, uint32_t d0, int src, uint32_t r0, uint32_t n);
static void gpu_close(backend *bk);
static double op_wbytes(const op *o);
static double ds_now_ms(void);

/* IE_TRACE=FILE records actual dispatches and their logical op spans. The
 * optional IE_TRACE_GPU=1 sidecar records HIP event times on the launch stream. */
static FILE *tr_f;
static FILE *tr_gpu;
static const char *tr_phase = "-";
typedef struct { int first, last, layer; double bytes; } tr_ops;
static tr_ops tr_op = {-1, -1, -1, 0}, tr_mk_op;
static uint32_t tr_call, tr_n, tr_pos, tr_T;
enum { TR_EVENT_CAP = 4096, TR_HIP_NOT_READY = 600 };
typedef struct { hipEvent_t begin, end; uint32_t launch; } tr_event;
static tr_event *tr_events;
static unsigned tr_head, tr_pending, tr_dropped, tr_invalid, tr_reported;
static uint32_t tr_stride = 1;

static void tr_drain(void) {
  while (tr_pending) {
    tr_event *e = &tr_events[tr_head];
    const hipError_t status = H.EventQuery(e->end);
    if (status == TR_HIP_NOT_READY) break;
    HIP(status);
    float ms;
    HIP(H.EventElapsedTime(&ms, e->begin, e->end));
    if (isfinite(ms) && ms >= 0) fprintf(tr_gpu, "%u,%.3f\n", e->launch, ms * 1000.0);
    else tr_invalid++;
    tr_head = (tr_head + 1u) % TR_EVENT_CAP;
    tr_pending--;
  }
}

static tr_event *tr_begin(void) {
  if (!tr_gpu) return NULL;
  if (tr_stride > 1u) {
    /* Hash the ordinal so repeated graph ops do not alias a fixed stride. */
    uint32_t sample = tr_n * 0x9e3779b9u;
    sample = (sample ^ (sample >> 16)) * 0x85ebca6bu;
    if ((sample ^ (sample >> 13)) % tr_stride) return NULL;
  }
  if (tr_pending == TR_EVENT_CAP) tr_drain();
  if (tr_pending == TR_EVENT_CAP) { tr_dropped++; return NULL; }
  const unsigned i = (tr_head + tr_pending) % TR_EVENT_CAP;
  tr_event *e = &tr_events[i];
  if (!e->begin) {
    HIP(H.EventCreate(&e->begin));
    HIP(H.EventCreate(&e->end));
  }
  e->launch = tr_n;
  HIP(H.EventRecord(e->begin, cur_stream));
  return e;
}

static void tr_launch(const char *name, unsigned groups, unsigned T, tr_ops *ops, unsigned commands, tr_event *e) {
  if (!tr_f) return;
  if (e) {
    HIP(H.EventRecord(e->end, cur_stream));
    tr_pending++;
  }
  fprintf(tr_f, "%u,%u,%u,%u,%s,%d,%d,%s,%u,%u,%.0f,%d,%u\n", tr_call, tr_pos, tr_T, tr_n++, tr_phase,
          ops->first, ops->layer, name, groups, T, ops->bytes, ops->last, commands);
  ops->bytes = 0; /* logical weight bytes appear once per op or fused span */
}

static void tr_span(const graph *g, unsigned i, unsigned n) {
  if (!tr_f) return;
  tr_op = (tr_ops){(int)i, (int)(i + n - 1u), g->ops[i].layer, 0};
  for (unsigned j = 0; j < n; j++) tr_op.bytes += op_wbytes(&g->ops[i + j]);
}

static void tr_mk_add(unsigned count) {
  if (!tr_f) return;
  if (count == 1u) tr_mk_op = tr_op;
  else {
    tr_mk_op.last = tr_op.last;
    if (tr_mk_op.layer != tr_op.layer) tr_mk_op.layer = -1;
    tr_mk_op.bytes += tr_op.bytes;
  }
  tr_op.bytes = 0;
}

void gpu_trace_flush(void) {
  if (tr_f) fflush(tr_f);
  if (tr_gpu) {
    tr_drain();
    fflush(tr_gpu);
    if (tr_reported != tr_dropped + tr_invalid) {
      tr_reported = tr_dropped + tr_invalid;
      fprintf(stderr, "GPU trace: %u samples skipped (queue full), %u invalid HIP durations\n", tr_dropped, tr_invalid);
    }
  }
}
/* Start a run of the trace: phase, first position, tokens. */
static void tr_run(const char *phase, uint32_t pos, uint32_t T) {
  tr_phase = phase; /* IE_KCAP_PHASE reads it without a trace */
  if (!tr_f) return;
  if (tr_gpu) tr_drain();
  tr_phase = phase, tr_pos = pos, tr_T = T, tr_call++;
  tr_op = (tr_ops){-1, -1, -1, 0};
}

/* IE_SLAB_MB=N (default 0: one allocation per array): arrays packed into blocks of N MiB (the block with the least room
 * that fits; an array over half a block gets its own; new blocks zeroed at once). Saluki then has about 60 device
 * allocations instead of about 1000, but no more VRAM: Windows cuts this process's budget (15.06 -> about 9.5 GiB)
 * when its VRAM use passes what the desktop leaves free (about 10.2 GiB with 4.4 GiB used by other programs; IE_VRAM_TRACE=1
 * shows it), whatever the number of allocations, and then evicts whole allocations, which with large blocks moves more
 * to shared memory (7.3-7.7 GiB left in VRAM against 8.4-9.6 with one per array). slab_list: above. */
static size_t slab_bytes(void) {
  static size_t s = (size_t)-1;
  if (s == (size_t)-1) {
    const char *e = getenv("IE_SLAB_MB");
    s = (size_t)(e && atoi(e) > 0 ? atoi(e) : 0) << 20;
  }
  return s;
}
static void slab_keep(slab_list *s, void *p, char *cur, size_t left) {
  if (s->n == s->cap) {
    s->cap = s->cap ? 2 * s->cap : 64;
    s->a = realloc(s->a, s->cap * sizeof(void *));
    s->cur = realloc(s->cur, s->cap * sizeof(char *));
    s->left = realloc(s->left, s->cap * sizeof(size_t));
    if (!s->a || !s->cur || !s->left) ie_die("out of memory");
  }
  s->a[s->n] = p, s->cur[s->n] = cur, s->left[s->n++] = left;
}
static void *slab_take(slab_list *s, size_t bytes) {
  const size_t padded = bytes + 128u; /* >= 128 zeroed slack bytes so 128-byte coalesced raw-block loads never cross bounds */
  const size_t sb = slab_bytes(), need = (padded + 4095u) & ~(size_t)4095u;
  void *p;
  if (!sb || need > sb / 2u) {
    HIP(H.Malloc(&p, padded));
    HIP(H.Memset(p, 0, padded));
    slab_keep(s, p, NULL, 0);
    return p;
  }
  uint32_t best = s->n;
  for (uint32_t i = 0; i < s->n; i++)
    if (s->cur[i] && s->left[i] >= need && (best == s->n || s->left[i] < s->left[best])) best = i;
  if (best == s->n) {
    HIP(H.Malloc(&p, sb));
    HIP(H.Memset(p, 0, sb));
    slab_keep(s, p, (char *)p, sb);
  }
  p = s->cur[best], s->cur[best] += need, s->left[best] -= need;
  return p;
}
static void slab_free(slab_list *s) {
  for (uint32_t i = 0; i < s->n; i++)
    if (s->a[i]) H.Free(s->a[i]);
  free(s->a), free(s->cur), free(s->left);
  memset(s, 0, sizeof *s);
}

/* Streaming load: the device arrays of the streamed matrices (freed at close). */
static slab_list sdev;
static slab_list sdev_hot; /* R76 H39 (IE_INK_SLAB_COLOR=1): contiguous MALL-pinned core blk.6..17 slab */
static uint32_t n_sdev; /* arrays */
static size_t sdev_bytes;
static void *shost[4096]; /* the arrays of mat.host matrices: pinned host memory */
static uint32_t n_shost;
static size_t shost_bytes;
static void *sdev_put(void *host, size_t bytes, int in_host) {
  void *dev;
  if (in_host && n_shost < 4096u) {
    HIP(H.HostMalloc(&dev, bytes + 128u, 0));
    memcpy(dev, host, bytes);
    memset((char *)dev + bytes, 0, 128u);
    shost[n_shost++] = dev, shost_bytes += bytes;
    vram_trace("pinned", bytes);
    free(host);
    return dev;
  }
  if (ink_slab_color_want()) {
    const size_t padded = bytes + 128u;
    HIP(H.Malloc(&dev, padded));
    HIP(H.Memset(dev, 0, padded));
    slab_keep(&sdev, dev, NULL, 0);
  } else {
    dev = slab_take(&sdev, bytes);
  }
  HIP(H.Memcpy(dev, host, bytes, hipMemcpyHostToDevice));
  n_sdev++, sdev_bytes += bytes;
  free(host);
  return dev;
}
static void gpu_sink(mat *w) {
  if (!w->rows || w->d0) return;
  g_weights_loaded = 1;
  const size_t ne = w->n_exp > 1 ? w->n_exp : 1; /* experts: n_exp matrices one after the other */
  if (w->kind == MAT_RAWQ) { /* raw GGUF blocks: qs only */
    if (!w->qs) return;
    w->d1 = sdev_put(w->qs, (size_t)ie_rawq_bytes(w) * ne, w->host), w->qs = NULL;
    return;
  }
  if (w->kind == MAT_F32) {
    if (!w->f) return;
    w->d0 = sdev_put(w->f, (size_t)w->rows * w->cols * 4 * ne, w->host), w->f = NULL;
  } else {
    if (!w->qw) return;
    w->d0 = sdev_put(w->qw, (size_t)mat_qw_words(w->kind, w->rows, w->cols) * 4 * ne, w->host), w->qw = NULL;
    w->d1 = sdev_put(w->qs, (size_t)mat_qs_n(w->kind, w->rows, w->cols) * 2 * ne, w->host), w->qs = NULL;
  }
}
void gpu_stream_init(void) {
  hip_load();
  HIP(H.Init(0));
  HIP(H.SetDevice(0));
  ie_mat_sink = gpu_sink;
}

/* The megakernel (IE_MK=1, kernels/ie_mk.c): while mk.rec is set, the
 * launches of the kernels of the current build (mk.set: decode or MTP) go
 * to a command list (256 bytes each: {id, groups x, groups y, join}, then
 * the arguments packed as a launch packs them); mk_flush copies the list to
 * the device (asynchronously, from a ring of pinned host buffers) and runs
 * it as one cooperative launch of mk.np[set] workgroups. A launch of
 * another kernel flushes the list first, so the order is always the order
 * of the launches. */
#include "ie_mk_gen.h"
#include "../prof/sm_profiler.h"
enum { MK_CMD = 256, MK_CAP = 4096, MK_ARGEND = 232, MK_RING = 4 };
static struct {
  int on, rec, set;
  hipModule_t mod[MK_NSETS];
  hipFunction_t f[MK_NSETS];
  u32 np[MK_NSETS];
  int id[K_N];       /* kernel -> MK_ id, or -1 */
  unsigned char *cmd; /* host list: mk.ring[mk.slot] */
  unsigned char *ring[MK_RING]; /* pinned */
  hipEvent_t ev[MK_RING];       /* the copy of a ring buffer is done */
  int slot, mtp, light, free;
  int off[MK_NSETS]; /* a run of this kind had a kernel the build does not have */
  int nocoop[MK_NSETS]; /* Windows: cooperative launch is unavailable (719); a plain launch of np workgroups + the bounded barrier */
  void *dring[MK_RING]; /* device lists (one per ring buffer: a launch reads its own) */
  u32 *ws;           /* device: barrier counter, abort flag */
  volatile u32 *hflag; /* pinned: the abort flag after the last launch */
  u32 n, base, pf, pfall, join;
  uint64_t joined;
  uint64_t launches, cmds;
  /* IE_MK_PROF=1: per command the clock at its end; per kernel the sum */
  unsigned long *dprof, *hprof;
  int kof[MK_CAP];
  double pus[K_N];
  uint32_t pcnt[K_N], psteps;
  /* IE_MK_TRACE=FILE: the timeline of one launch (IE_MK_TRACE_AT: which,
   * default 10) per workgroup, to FILE (Chrome trace, prof/sm_profiler.h) */
  smp_buffer_t trace;
  const char *trace_file;
  uint64_t trace_at;
} mk;

/* The prefetch of the barrier after command i: the first bytes (up to
 * mk.pf, IE_MK_PF MB, default 16) of the weights of the next GEMV command j;
 * all the barriers before j share the claim cursor of j. */
/* The GEMV kernels whose weights can be streamed ahead: the repacked ones and
 * the raw-block ones (the latter are 64% of a 27B IQ2 decode). */
static int mk_is_gemv(int k) {
  return k == K_GEMV_Q4K || k == K_GEMV_Q6K || k == K_GEMV_Q8 || (k >= K_GEMV_RAW_Q2K && k <= K_GEMV_RAW_IQ3S);
}
/* Bytes of the first weight array of a GEMV command (exact for the raw kinds:
 * rows * (nb/8) * block bytes, which the type in the command selects). */
static uint64_t mk_wbytes(int k, const unsigned char *c) {
  u32 rows, nb, type = 0;
  if (k >= K_GEMV_RAW_Q2K && k <= K_GEMV_RAW_IQ3S) {
    memcpy(&rows, c + 40, 4), memcpy(&nb, c + 44, 4), memcpy(&type, c + 48, 4);
    return (uint64_t)rows * (nb / 8u) * (uint64_t)ie_rawq_bs(type);
  }
  memcpy(&rows, c + 48, 4), memcpy(&nb, c + 52, 4);
  return (uint64_t)rows * nb * (k == K_GEMV_Q8 ? 32u : 16u);
}
/* Weights are immutable, so the next GEMV's stream can be started while this
 * phase waits (Hazy's weight prefetch, Cohere's "stream before the dependency
 * is satisfied"). The size is now exact for every kind it targets, and the
 * 64 KB margin keeps the touch inside the matrix; IE_MK_PF stays off by
 * default because s_prefetch_data past an allocation faulted once on a small
 * model. */
static void mk_prefetch(void) {
  if (!mk.pf) return;
  for (u32 i = 0; i + 1u < mk.n; i++) {
    const int ki = mk.kof[i];
    if (mk.pfall == 0 && (ki == K_GEMV_Q4K || ki == K_GEMV_Q6K || ki == K_GEMV_Q8)) continue; /* memory busy */
    u32 j = i + 1u;
    for (; j < mk.n && !mk_is_gemv(mk.kof[j]); j++) {
    }
    if (j >= mk.n) continue;
    unsigned char *cj = mk.cmd + (size_t)j * MK_CMD;
    uint64_t bytes = mk_wbytes(mk.kof[j], cj);
    bytes = bytes > 65536u ? bytes - 65536u : 0u; /* stay inside the matrix */
    if (bytes > mk.pf) bytes = mk.pf;
    if (!bytes) continue;
    uint64_t qw;
    memcpy(&qw, cj + 16, 8); /* the first weight pointer of the command */
    unsigned char *d = mk.cmd + (size_t)i * MK_CMD;
    const u32 w[4] = {(u32)qw, (u32)(qw >> 32), (u32)bytes, j};
    memcpy(d + 232, w, sizeof w);
  }
}

/* A strided data range: n pieces of len bytes, piece t at base + t stride
 * (n = 1: one interval). */
typedef struct { uint64_t base, len, stride, n; } mk_sr;
typedef struct { mk_sr r, w, b, s; } mk_rng; /* activations read, result written, bias, residual */
static mk_sr mk_sr1(uint64_t base, uint64_t len, uint64_t stride, uint64_t n) {
  mk_sr x = {base, base ? len : 0u, stride, n ? n : 1u};
  return x;
}
static int mk_ivl(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) { return a0 < b1 && b0 < a1; }
/* 1: the ranges may overlap. Exact for one interval each and for two ranges
 * with one stride whose pieces fit in it; else the hull intervals. */
static int mk_ovl(const mk_sr *x, const mk_sr *y) {
  if (!x->len || !y->len) return 0;
  const uint64_t x1 = x->base + (x->n - 1u) * x->stride + x->len, y1 = y->base + (y->n - 1u) * y->stride + y->len;
  if (!mk_ivl(x->base, x1, y->base, y1)) return 0;
  if (x->n > 1u && x->stride == y->stride && x->len <= x->stride && y->len <= y->stride) {
    const uint64_t S = x->stride, d = (y->base >= x->base ? y->base - x->base : x->base - y->base) % S;
    const uint64_t lo = y->base >= x->base ? x->len : y->len, hi = y->base >= x->base ? y->len : x->len;
    /* the later piece starts d after the earlier one, in every frame */
    return !(lo <= d && d + hi <= S);
  }
  return 1;
}
/* The data ranges of a GEMV command (MAT_Q4K / Q6K / Q8 or F32, one token
 * or several). 0: not a GEMV of these, or with the fused RMSNorm (its counter). */
static int mk_gemv_rng(u32 i, mk_rng *g) {
  const int k = mk.kof[i];
  const unsigned char *c = mk.cmd + (size_t)i * MK_CMD + 16;
  uint64_t p[8];
  u32 rows, n2, t[4];
  memset(g, 0, sizeof *g);
  if (k == K_GEMV_Q4K || k == K_GEMV_Q6K || k == K_GEMV_Q8 || k == K_GEMV_Q5K || k == K_GEMV_IQ4XS ||
      k == K_INK_GEMV_Q8_NB2 || k == K_INK_GEMV_Q8_SMALL || k == K_INK_GEMV_Q8_MED_R2) {
    /* qw qs xq y rows nb bias res nw ... */
    memcpy(p, c, 32), memcpy(&rows, c + 32, 4), memcpy(&n2, c + 36, 4), memcpy(p + 4, c + 40, 24);
    if (p[6]) return 0;
    g->r = mk_sr1(p[2], (uint64_t)n2 * 40u, 0, 1), g->w = mk_sr1(p[3], (uint64_t)rows * 4u, 0, 1);
    g->s = mk_sr1(p[5], (uint64_t)rows * 4u, 0, 1);
  } else if (k == K_GEMV_F32) {
    /* w x y rows cols bias res nw ... */
    memcpy(p, c, 24), memcpy(&rows, c + 24, 4), memcpy(&n2, c + 28, 4), memcpy(p + 4, c + 32, 24);
    if (p[6]) return 0;
    g->r = mk_sr1(p[1], (uint64_t)n2 * 4u, 0, 1), g->w = mk_sr1(p[2], (uint64_t)rows * 4u, 0, 1);
    g->s = mk_sr1(p[5], (uint64_t)rows * 4u, 0, 1);
  } else if (k >= K_GEMV_RAW_Q2K_TR && k <= K_GEMV_RAW_IQ3S_TR) {
    /* q xq y rows nb T bias res nw ny nq eps count xs ys rs: T tokens; xs,
     * ys and rs in bytes */
    u32 rows2, nb2, T2, xs2, ys2, rs2;
    memcpy(p, c, 24), memcpy(&rows2, c + 24, 4), memcpy(&nb2, c + 28, 4), memcpy(&T2, c + 32, 4), memcpy(p + 3, c + 40, 24);
    memcpy(&xs2, c + 96, 4), memcpy(&ys2, c + 100, 4), memcpy(&rs2, c + 104, 4);
    if (p[5]) return 0; /* nw unused by the TR kernels, but keep the guard */
    g->r = mk_sr1(p[1], (uint64_t)nb2 * 40u, xs2, T2), g->w = mk_sr1(p[2], (uint64_t)rows2 * 4u, ys2, T2);
    g->s = mk_sr1(p[4], (uint64_t)rows2 * 4u, rs2, T2);
    g->b = mk_sr1(p[3], (uint64_t)rows2 * 4u, 0, 1);
    return 1;
  } else if (k >= K_GEMV_RAW_Q2K && k <= K_GEMV_RAW_IQ3S) {
    /* q xq y rows nb type bias res nw ny nq eps count xs ys rs.
     * Same shape of ranges as the repacked GEMVs, one pointer slot later:
     * p[0] = the raw blocks, p[1] = xq, p[2] = y, then bias, res, nw.
     * Telling mk_join about them is what lets the independent raw GEMVs of a
     * layer (q, k, v / gate, up with mixed ggml types) share one phase
     * instead of meeting at a grid barrier each. */
    memcpy(p, c, 24), memcpy(&rows, c + 24, 4), memcpy(&n2, c + 28, 4), memcpy(p + 3, c + 40, 24);
    if (p[5]) return 0; /* the fused RMSNorm: its counter orders the phase */
    g->r = mk_sr1(p[1], (uint64_t)n2 * 40u, 0, 1), g->w = mk_sr1(p[2], (uint64_t)rows * 4u, 0, 1);
    g->s = mk_sr1(p[4], (uint64_t)rows * 4u, 0, 1);
    g->b = mk_sr1(p[3], (uint64_t)rows * 4u, 0, 1);
    return 1;
  } else if (k == K_GEMV_Q4K_TR || k == K_GEMV_Q6K_TR || k == K_GEMV_Q8_TR || k == K_GEMV_Q8_TS) {
    /* qw qs xq y rows nb bias res T xs ys rs: T tokens; xs in bytes, ys and rs in floats */
    memcpy(p, c, 32), memcpy(&rows, c + 32, 4), memcpy(&n2, c + 36, 4), memcpy(p + 4, c + 40, 16), memcpy(t, c + 56, 16);
    g->r = mk_sr1(p[2], (uint64_t)n2 * 40u, t[1], t[0]), g->w = mk_sr1(p[3], (uint64_t)rows * 4u, t[2] * 4ull, t[0]);
    g->s = mk_sr1(p[5], (uint64_t)rows * 4u, t[3] * 4ull, t[0]);
  } else if (k == K_GEXP) {
    /* qw qs xq y rows nb route qwn qsn astr bstr kind; grid y: the K slots (xq: astr apart, or one input; y: bstr apart) */
    u32 gy, as, bs;
    memcpy(p, c, 32), memcpy(&rows, c + 32, 4), memcpy(&n2, c + 36, 4), memcpy(&as, c + 56, 4), memcpy(&bs, c + 60, 4);
    memcpy(&gy, c - 8, 4);
    g->r = mk_sr1(p[2], (uint64_t)n2 * 40u, as, as ? gy : 1u), g->w = mk_sr1(p[3], (uint64_t)rows * 4u, bs, gy);
    return 1; /* no bias, no residual; the route is read (a GEMV phase does not write it) */
  } else if (k == K_GEMV_F32_T) {
    /* w x y rows cols bias res xs ys rs (bytes); grid y: the tokens */
    u32 gy;
    memcpy(p, c, 24), memcpy(&rows, c + 24, 4), memcpy(&n2, c + 28, 4), memcpy(p + 4, c + 32, 16), memcpy(t, c + 48, 12);
    memcpy(&gy, c - 8, 4);
    g->r = mk_sr1(p[1], (uint64_t)n2 * 4u, t[0], gy), g->w = mk_sr1(p[2], (uint64_t)rows * 4u, t[1], gy);
    g->s = mk_sr1(p[5], (uint64_t)rows * 4u, t[2], gy);
  } else if (k == K_INK_GEMV_F32_ROUTER_VER_R4) {
    /* w x y rows cols bias res xs ys rs T (bytes) */
    memcpy(p, c, 24), memcpy(&rows, c + 24, 4), memcpy(&n2, c + 28, 4), memcpy(p + 4, c + 32, 16), memcpy(t, c + 48, 16);
    g->r = mk_sr1(p[1], (uint64_t)n2 * 4u, t[0], t[3]), g->w = mk_sr1(p[2], (uint64_t)rows * 4u, t[1], t[3]);
    g->s = mk_sr1(p[5], (uint64_t)rows * 4u, t[2], t[3]);
  } else
    return 0;
  g->b = mk_sr1(p[4], (uint64_t)rows * 4u, 0, 1);
  return 1;
}
/* Command i joins the phase of the commands ph .. i - 1 (no barrier before
 * it: IE_MK_JOIN, default on) when all are GEMVs and no range i writes is
 * read or written by the phase and no range i reads is written by it. */
static void mk_join(void) {
  u32 ph = 0;
  for (u32 i = 1; i < mk.n; i++) {
    unsigned char *c = mk.cmd + (size_t)i * MK_CMD;
    mk_rng gi, gj;
    int ok = mk.join && mk_gemv_rng(i, &gi);
    for (u32 j = ph; ok && j < i; j++) {
      if (!mk_gemv_rng(j, &gj)) ok = 0;
      else if (mk_ovl(&gi.w, &gj.r) || mk_ovl(&gi.w, &gj.w) || mk_ovl(&gi.w, &gj.b) || mk_ovl(&gi.w, &gj.s) ||
               mk_ovl(&gj.w, &gi.r) || mk_ovl(&gj.w, &gi.b) || mk_ovl(&gj.w, &gi.s))
        ok = 0;
    }
    static int jd = -1;
    if (jd < 0) jd = getenv("IE_MK_JDEBUG") != NULL;
    if (jd && mk.launches == 2) {
      mk_rng gx;
      fprintf(stderr, "join %u %s: %s (gemv %d, phase from %u)\n", i, kname[mk.kof[i]], ok ? "joined" : "barrier", mk_gemv_rng(i, &gx), ph);
    }
    u32 f;
    memcpy(&f, c + 12, 4);
    f = (f & ~1u) | (ok ? 1u : 0u);
    memcpy(c + 12, &f, 4);
    if (!ok) ph = i;
    else mk.joined++;
  }
}

static void mk_flush(void) {
  if (!mk.n) return;
  mk_join();
  mk_prefetch();
  const u32 np = mk.np[mk.set];
  void *dc = mk.dring[mk.slot];
  HIP(H.MemcpyAsync(dc, mk.cmd, (size_t)mk.n * MK_CMD, hipMemcpyHostToDevice, cur_stream));
  uint64_t *tp = mk.trace && mk.launches == mk.trace_at ? smp_device_ptr(mk.trace) : NULL;
  void *a[] = {&dc, &mk.n, &mk.ws, &mk.base, &mk.dprof, &tp};
  tr_event *event = tr_begin();
  if (mk.nocoop[mk.set]) HIP(H.ModuleLaunchKernel(mk.f[mk.set], np, 1, 1, 256, 1, 1, 0, cur_stream, a, NULL));
  else HIP(H.ModuleLaunchCooperativeKernel(mk.f[mk.set], np, 1, 1, 256, 1, 1, 0, cur_stream, a));
  tr_launch("ie_mk", np, 1, &tr_mk_op, mk.n, event);
  HIP(H.EventRecord(mk.ev[mk.slot], cur_stream)); /* the copy and the launch are done */
  HIP(H.MemcpyAsync((void *)mk.hflag, mk.ws + 1, 4, hipMemcpyDeviceToHost, cur_stream));
  u32 nbar = 0;
  for (u32 i = 1; i < mk.n; i++) {
    u32 f;
    memcpy(&f, mk.cmd + (size_t)i * MK_CMD + 12, 4);
    nbar += (f & 1u) == 0u;
  }
  mk.base += np * nbar;
  mk.launches++, mk.cmds += mk.n;
  if (tp) {
    smp_print_stats(mk.trace, stderr);
    smp_export(mk.trace, mk.trace_file);
    smp_destroy(mk.trace), mk.trace = NULL;
  }
  if (mk.dprof) { /* the first command: from its predecessor's end is not known; skip it */
    HIP(H.Memcpy(mk.hprof, mk.dprof, (size_t)mk.n * 8u, hipMemcpyDeviceToHost));
    for (u32 i = 1; i + 1u < mk.n; i++) mk.pus[mk.kof[i]] += (mk.hprof[i] - mk.hprof[i - 1]) * 0.01, mk.pcnt[mk.kof[i]]++;
    mk.psteps++;
  }
  mk.n = 0;
  /* the next list goes to the next ring buffers, once their last launch is done */
  mk.slot = (mk.slot + 1) % MK_RING;
  HIP(H.EventSynchronize(mk.ev[mk.slot]));
  mk.cmd = mk.ring[mk.slot];
}
/* After a run (its results read with a blocking copy: every launch is done):
 * stop if a grid barrier of the megakernel timed out. */
static void mk_check(u32 pos) {
  if (mk.launches && *mk.hflag) ie_die("megakernel: a grid barrier timed out (run at position %u)", pos);
}
/* The MTP build of the megakernel has the multi-token GEMVs with 4 rows per
 * wave (ie_gemv_q4kq8_tr, ie_gemv_q6kq8_tr; bitwise equal to the others):
 * the 8-row ones (ts2, tr8) need about 192 VGPRs alone, and with them the
 * megakernel spills (IE_MK_LIGHT=0: keep them, launched apart). */
/* the builds (the sets of tools/mk_gen.py, in order), next to the kernels */
static const char *const mk_file[MK_NSETS] = {"ie_mk.hsaco", "ie_mk_mtp.hsaco", "ie_mk_flint.hsaco", "ie_mk_flintl.hsaco",
                                              "ie_mk_inkling.hsaco", "ie_mk_inkling_ver.hsaco"};
static const char *const mk_setname[MK_NSETS] = {"decode", "verify", "flint decode", "flint decode (long)",
                                                 "inkling decode", "inkling verify"};
/* the builds a model uses: flint its two, inkling2 its two, the others decode and MTP (the others are not loaded: off) */
static int mk_need(const model *m, int st) {
  if (m->arch == ARCH_FLINT) return st == MKSET_FLINT || st == MKSET_FLINTL;
  if (m->arch == ARCH_INKLING2) return st == MKSET_INKLING || st == MKSET_INKLING_VER;
  return st == MKSET_DECODE || st == MKSET_MTP;
}
static int mk_light(void) { return mk.rec && (mk.set == MKSET_MTP || mk.set == MKSET_INKLING_VER) && mk.light; }
/* 1 when kernel k is allowed in the current run: either megakernel recording is off, or k is in the active build. */
static int mk_ok_k(int k) { return !mk.rec || (mk.id[k] >= 0 && mk_in_set[mk.set][mk.id[k]]); }
/* 1: the launch went to the list */
static int mk_put(int k, unsigned gx, unsigned gy, unsigned lds_bytes, void **args) {
  if (!mk.rec) return 0;
  if (lds_bytes || mk.id[k] < 0 || !mk_in_set[mk.set][mk.id[k]]) {
    /* a kernel the build does not have: the runs of this kind go back to
     * launches (a list cut at every such kernel is slower than launches) */
    if (!mk.off[mk.set])
      fprintf(stderr, "gpu: megakernel off for %s runs (%s is not in it)\n", mk_setname[mk.set],
              kname[k]);
    mk.off[mk.set] = 1;
    mk_flush();
    return 0;
  }
  if (mk.n == MK_CAP) mk_flush();
  const int id = mk.id[k];
  mk.kof[mk.n] = k;
  unsigned char *c = mk.cmd + (size_t)mk.n * MK_CMD;
  memset(c, 0, MK_CMD);
  /* bit 1: the waves need not meet between workgroup bodies (no LDS, no
   * workgroup barrier): the GEMVs without the fused norm, the multi-token
   * GEMVs, the element-wise kernels */
  const int fk = k == K_GEMV_Q4K || k == K_GEMV_Q6K || k == K_GEMV_Q8 || k == K_GEMV_Q4 || k == K_GEMV_Q5K || k == K_GEMV_IQ4XS ||
                 k == K_INK_GEMV_Q8_NB2 || (k >= K_GEMV_RAW_Q2K && k <= K_GEMV_RAW_IQ3S_TR);
  const int fr = (fk && !*(void **)args[8]) || k == K_GEMV_Q4K_TR || k == K_GEMV_Q6K_TR || k == K_GEMV_Q8_TR ||
                 k == K_GEMV_Q8_TS || k == K_GEMV_Q8_T || k == K_SWIGLU || k == K_EMBED_Q8 || k == K_EMBED_Q4 || k == K_EMBED_F32 ||
                 k == K_ROPE_KV || k == K_QUANT || k == K_GEXP || k == K_MOE_SUM || k == K_MOE_ROUTE ||
                 k == K_ADD || k == K_ADD_T || k == K_COPY_ROWS || k == K_KV || k == K_KV_T || k == K_GATE || k == K_LOGIT_CAP ||
                 k == K_SCONV_RING || k == K_INK_VCLIP || k == K_INK_SCONV || k == K_INK_LOOP_GATE || k == K_INK_SITU ||
                 k == K_INK_MOE_SUM || k == K_INK_SCONV_ADD_R2 || k == K_INK_SCONV_HIST_R4 || k == K_INK_GATE_Q8_R2 ||
                 k == K_INK_EMBED_Q8_BATCH_R2 || k == K_INK_GEXP_IQ4NL || k == K_INK_GEXP_IQ4NL_R3 ||
                 k == K_INK_GEXP_IQ4NL_VER_R4 || k == K_INK_GEXP_RAW_IQ3XXS || k == K_INK_GEXP_RAW_IQ3XXS_R3 ||
                 k == K_INK_GEXP_RAW_IQ3XXS_VER_R4;
  const u32 h[4] = {(u32)id, gx, gy, fr && mk.free ? 2u : 0u};
  memcpy(c, h, sizeof h);
  size_t off = 16;
  for (int i = 0; i < mk_nargs[id]; i++) {
    const size_t sz = mk_argsz[id][i];
    off = (off + sz - 1) / sz * sz;
    if (off + sz > MK_ARGEND) ie_die("megakernel: the arguments of %s do not fit", kname[k]);
    memcpy(c + off, args[i], sz);
    off += sz;
  }
  mk.n++;
  return 1;
}

/* The device arrays of a matrix and their bytes (as gpu_sink made them): 1 or 2. */
static u32 mat_arrays(const mat *w, const void **p, size_t *n) {
  const size_t ne = w->n_exp > 1 ? w->n_exp : 1;
  if (w->kind == MAT_RAWQ) return p[0] = w->d1, n[0] = (size_t)ie_rawq_bytes(w) * ne, 1u;
  if (w->kind == MAT_F32) return p[0] = w->d0, n[0] = (size_t)w->rows * w->cols * 4 * ne, 1u;
  p[0] = w->d0, n[0] = (size_t)mat_qw_words(w->kind, w->rows, w->cols) * 4 * ne;
  p[1] = w->d1, n[1] = (size_t)mat_qs_n(w->kind, w->rows, w->cols) * 2 * ne;
  return 2u;
}

/* IE_HOST_STREAM: the layers whose matrices are in pinned host memory (IE_HOST_LAYERS / IE_HOST_SET) are copied by
 * DMA into IE_HOST_SLOTS (default 3, lowered to a divisor of the layer count) VRAM slots while the model runs,
 * instead of being read over PCIe by every GEMV (about 55 against 27 GB/s on PCIe 5.0, and the copies overlap the
 * other layers' work where copies and kernels overlap). Unset: the GEMVs read pinned memory directly. */
static void hs_setup(gpu_backend *b, const graph *g) {
  b->hs_on = 0, b->hs_pending = -1;
  if (b->m->arch == ARCH_INKLING2) return; /* 48 visits reuse 24 physical layers */
  const char *e = getenv("IE_HOST_STREAM");
  if (!(e && e[0] == '1')) return; /* opt-in: on this Windows runtime host->device copies do not overlap kernels
                                    * (tools/copy_overlap_probe.py: 19.3 + 21.0 ms alone, 40.4 together), so the
                                    * streamed layers measured slower than direct reads (Ripple-H, 16 layers: 158
                                    * against 88 ms/token) */
  /* the streamed layers: those with a pinned matrix, in op order */
  int32_t lay_s[4096];
  for (u32 l = 0; l < 4096u; l++) lay_s[l] = -1;
  u32 n = 0, na = 0, cap = 0;
  struct hs_arr *a = NULL;
  u32 *a0 = NULL;
  const mat **seen = NULL;
  u32 nseen = 0;
  b->hs_op = malloc(g->n_ops * sizeof(int32_t));
  for (u32 i = 0; i < g->n_ops; i++) b->hs_op[i] = -1;
  for (u32 i = 0; i < g->n_main; i++) {
    const op *o = &g->ops[i];
    if (!o->w || !o->w->host || o->layer < 0 || o->layer >= 4096) continue;
    if (lay_s[o->layer] < 0) {
      lay_s[o->layer] = (int32_t)n++;
      a0 = realloc(a0, (n + 1) * sizeof(u32));
      a0[n - 1] = na, a0[n] = na;
      b->hs_last = realloc(b->hs_last, n * sizeof(u32));
    }
    const u32 s = (u32)lay_s[o->layer];
    if (s + 1u != n) ie_die("IE_HOST_STREAM: the ops of a host layer are not contiguous (layer %d)", o->layer);
    b->hs_op[i] = (int32_t)s, b->hs_last[s] = i;
    int dup = 0;
    for (u32 k = 0; k < nseen; k++) dup |= seen[k] == o->w;
    if (dup) continue;
    seen = realloc(seen, (nseen + 1) * sizeof(*seen)), seen[nseen++] = o->w;
    const void *p[2];
    size_t nb[2];
    const u32 c = mat_arrays(o->w, p, nb);
    for (u32 k = 0; k < c; k++) {
      if (na == cap) a = realloc(a, (cap = cap ? 2 * cap : 64) * sizeof(*a));
      const size_t off = na > a0[s] ? (a[na - 1].off + a[na - 1].bytes + 255u) & ~(size_t)255u : 0u;
      a[na++] = (struct hs_arr){p[k], nb[k], off};
    }
    a0[n] = na;
  }
  free(seen);
  if (!n) {
    free(b->hs_op), b->hs_op = NULL, free(a), free(a0);
    return;
  }
  const char *se = getenv("IE_HOST_SLOTS");
  u32 ns = se && atoi(se) > 0 ? (u32)atoi(se) : 3u;
  if (ns > 16u) ns = 16u;
  if (ns > n) ns = n;
  while (n % ns) ns--; /* the slots cycle over passes: layer s and s + n use the same slot */
  size_t sb = 0;
  for (u32 s = 0; s < n; s++) {
    const struct hs_arr *l = &a[a0[s + 1] - 1];
    if (l->off + l->bytes > sb) sb = l->off + l->bytes;
  }
  for (u32 k = 0; k < ns; k++) {
    HIP(H.Malloc((void **)&b->hs_slot[k], sb));
    HIP(ie_event_create_notiming(&b->hs_free[k]));
  }
  b->hs_done = malloc(n * sizeof(hipEvent_t));
  for (u32 s = 0; s < n; s++) HIP(ie_event_create_notiming(&b->hs_done[s]));
  HIP(H.StreamCreateWithFlags(&b->hs_cs, 1u)); /* hipStreamNonBlocking: no implicit sync with the default stream */
  /* every op reading a streamed array now reads its slot copy */
  for (u32 i = 0; i < g->n_main; i++) {
    const int s = b->hs_op[i];
    if (s < 0) continue;
    char *base = b->hs_slot[(u32)s % ns];
    for (u32 k = a0[s]; k < a0[s + 1]; k++) {
      if (b->d[i].w0 == a[k].src) b->d[i].w0 = base + a[k].off;
      if (b->d[i].w1 == a[k].src) b->d[i].w1 = base + a[k].off;
    }
  }
  b->hs_n = n, b->hs_ns = ns, b->hs_a = a, b->hs_a0 = a0, b->hs_on = 1;
  /* The launches go to a created (blocking) stream: hipStreamWaitEvent on the NULL stream holds the host until the
   * event completes (Windows, measured: a wait for an 18 ms copy took 25 ms of host time), which would starve the GPU
   * at every streamed layer; on a created stream it returns at once. A blocking stream keeps its implicit order with
   * the NULL stream, so the synchronous reads of results stay after the work. */
  {
    hipStream_t cs;
    HIP(H.StreamCreate(&cs));
    cur_stream = cs;
  }
  for (u32 s = 0; s < ns; s++) hs_copy(b, s, 0); /* the first pass's first layers */
  size_t tot = 0;
  for (u32 k = 0; k < na; k++) tot += a[k].bytes;
  fprintf(stderr, "gpu: %u host layers (%.2f GB) streamed by DMA through %u VRAM slots of %.1f MB (IE_HOST_STREAM=1; unset: read over PCIe)\n",
          n, tot / 1e9, ns, sb / 1e6);
}

/* H38: Outer-layer host-backed VRAM SLRU expert cache (IE_MOE_CACHE_SLOTS=N|auto, bit 91).
 * Keeps all 12 looped core layers (blk.6..17) and all 24 dense layers 100% VRAM-resident,
 * while backing the 12 outer layers' MoE weights (egu IQ3_XXS FLUTE + ed IQ4_NL) in pinned
 * host RAM with N_slots VRAM slots per outer layer. */
static size_t ink_moe_slab_bytes(size_t egu_eb, size_t ed0_eb, size_t ed1_eb, u32 n_slots,
                                 size_t *off_ed0, size_t *off_ed1) {
  const size_t s0 = ((size_t)n_slots * egu_eb + 255u) & ~(size_t)255u;
  const size_t s1 = ((size_t)n_slots * ed0_eb + 255u) & ~(size_t)255u;
  const size_t s2 = ((size_t)n_slots * ed1_eb + 255u) & ~(size_t)255u;
  if (off_ed0) *off_ed0 = s0;
  if (off_ed1) *off_ed1 = s0 + s1;
  return s0 + s1 + s2;
}

static void ink_moe_cache_setup(gpu_backend *b) {
  b->moe_c_on = 0;
  const model *m = b->m;
  const graph *g = b->g;
  if (m->arch != ARCH_INKLING2) return;
  const char *e = getenv("IE_MOE_CACHE_SLOTS");
  if (!e || !*e || strcmp(e, "0") == 0) return;
  if (m->n_exp == 0u || m->n_exp > INK_MOE_C_MAXE || m->n_layer == 0u || m->n_layer > INK_MOE_C_MAXL)
    ie_die("IE_MOE_CACHE_SLOTS: unsupported model shape (layers=%u, n_exp=%u)", m->n_layer, m->n_exp);
  if (!b->k[K_INK_MOE_WL_FILTER_R14] || !b->k[K_INK_MOE_SORT_COMPACT_R6] ||
      !b->ms_offs || !b->ms_list || !b->ms_packs || !b->ms_npacks)
    ie_die("IE_MOE_CACHE_SLOTS: requires ie_inkling_moe_wl_filter_r14 (bit 91) and compact MoE sort");

  u32 n_outer = 0u;
  size_t sample_egu = 0u, sample_ed0 = 0u, sample_ed1 = 0u;
  for (u32 ip = 0u; ip < m->n_layer; ip++) {
    if (ip >= m->loop_start && ip < m->loop_end) continue;
    const layer *L = &m->l[ip];
    if (L->egu.kind != MAT_RAWQ || L->egu.sub != 18u || !L->egu.host || !L->egu.d1 ||
        L->ed.kind != MAT_IQ4NL || !L->ed.host || !L->ed.d0 || !L->ed.d1 ||
        L->egu.n_exp != m->n_exp || L->ed.n_exp != m->n_exp)
      ie_die("IE_MOE_CACHE_SLOTS: outer layer %u weights are not host-pinned IQ3_XXS/IQ4_NL", ip);
    sample_egu = (size_t)ie_rawq_bytes(&L->egu);
    sample_ed0 = (size_t)mat_qw_words(L->ed.kind, L->ed.rows, L->ed.cols) * 4u;
    sample_ed1 = (size_t)mat_qs_n(L->ed.kind, L->ed.rows, L->ed.cols) * 2u;
    n_outer++;
  }
  if (!n_outer) return;

  u32 n_slots = 0u;
  const int is_auto = (strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0);
  if (is_auto) {
    uint64_t dxgi_b = 0ULL, dxgi_u = 0ULL;
    uint64_t future_kv = 0ULL;
    if (b->kv_grow == 1) {
      u32 n_full = 0u;
      for (u32 kvi = 0u; kvi < m->n_kvl; kvi++)
        if (g->kv_len[kvi] >= g->n_ctx) n_full++;
      const size_t full_need = (size_t)g->n_ctx * b->kv_glob_rowb;
      const size_t rem = full_need > b->kv_mapped ? (full_need - b->kv_mapped) : 0u;
      future_kv += (uint64_t)n_full * 2ULL * (uint64_t)rem;
    }
    if (b->ds.ready && b->ds.kv_grow) {
      u32 n_dsvm = 0u;
      for (u32 il = 0u; il < m->ds->n_layer; il++)
        if (b->ds.kv_vm[il]) n_dsvm++;
      const size_t ds_rem = b->ds.kv_va > b->ds.kv_mapped ? (b->ds.kv_va - b->ds.kv_mapped) : 0u;
      future_kv += (uint64_t)n_dsvm * 2ULL * (uint64_t)ds_rem;
    }
    if (dxgi_local_mem(&dxgi_b, &dxgi_u) && dxgi_b > 0ULL) {
      /* WDDM reports an inflated pre-allocation budget (~15.0 GiB on 16 GiB cards) while VRAM < 9 GiB,
       * then clamps to ~12.8 GiB once allocations cross 9.5 GiB. Cap effective budget to 80% of physical VRAM. */
      uint64_t eff_b = dxgi_b;
      size_t mfr = 0, mtot = 0;
      if (H.MemGetInfo && H.MemGetInfo(&mfr, &mtot) == 0 && mtot > 0u) {
        const uint64_t cap80 = ((uint64_t)mtot * 80ULL) / 100ULL;
        if (eff_b > cap80) eff_b = cap80;
      }
      const uint64_t reserve_target = (uint64_t)768u << 20; /* 768 MiB target (>= 640 MiB gate + WDDM margin) */
      const u32 cands[] = {96u, 80u, 64u, 56u, 48u, 40u, 32u};
      n_slots = 32u;
      for (unsigned ci = 0u; ci < sizeof(cands) / sizeof(cands[0]); ci++) {
        const u32 ns = cands[ci] < m->n_exp ? cands[ci] : m->n_exp;
        const uint64_t slab_tot = (uint64_t)n_outer *
            (uint64_t)ink_moe_slab_bytes(sample_egu, sample_ed0, sample_ed1, ns, NULL, NULL);
        if (dxgi_u + future_kv + slab_tot + ((uint64_t)16u << 20) + reserve_target <= eff_b) {
          n_slots = ns;
          break;
        }
      }
      const uint64_t slab_sel = (uint64_t)n_outer *
          (uint64_t)ink_moe_slab_bytes(sample_egu, sample_ed0, sample_ed1, n_slots, NULL, NULL);
      const double proj_res_mib =
          ((double)eff_b - (double)(dxgi_u + future_kv + slab_sel)) / (1024.0 * 1024.0);
      fprintf(stderr, "gpu: H38 auto slots=%u (DXGI budget=%.2f GiB, eff=%.2f GiB, cur=%.2f GiB, future_kv=%.1f MiB, proj_reserve=%.0f MiB)\n",
              n_slots, dxgi_b / 1073741824.0, eff_b / 1073741824.0, dxgi_u / 1073741824.0, future_kv / 1048576.0, proj_res_mib);
    } else {
      n_slots = 64u;
      fprintf(stderr, "gpu: H38 auto slots=%u (DXGI query unavailable; default 64)\n", n_slots);
    }
  } else {
    const int req = atoi(e);
    if (req <= 0) return;
    n_slots = (u32)req;
  }
  const u32 min_slots = m->n_used > 16u ? m->n_used : 16u;
  if (n_slots < min_slots) n_slots = min_slots;
  if (n_slots > m->n_exp) n_slots = m->n_exp;

  b->moe_c = calloc(m->n_layer, sizeof(*b->moe_c));
  if (!b->moe_c) ie_die("out of memory (moe_c)");
  HIP(H.HostMalloc((void **)&b->moe_rt_pin, 16384u, 0));
  HIP(H.Malloc(&b->moe_rt_dev, 16384u));

  size_t total_vram = 0u, total_full = 0u;
  for (u32 ip = 0u; ip < m->n_layer; ip++) {
    if (ip >= m->loop_start && ip < m->loop_end) continue;
    const layer *L = &m->l[ip];
    ink_moe_cache_layer *C = &b->moe_c[ip];
    C->active = 1;
    C->n_exp = m->n_exp;
    C->n_slots = n_slots;
    C->egu_eb = (size_t)ie_rawq_bytes(&L->egu);
    C->ed0_eb = (size_t)mat_qw_words(L->ed.kind, L->ed.rows, L->ed.cols) * 4u;
    C->ed1_eb = (size_t)mat_qs_n(L->ed.kind, L->ed.rows, L->ed.cols) * 2u;
    C->tot_eb = C->egu_eb + C->ed0_eb + C->ed1_eb;
    C->egu_host = L->egu.d1;
    C->ed0_host = L->ed.d0;
    C->ed1_host = L->ed.d1;
    size_t off_ed0 = 0u, off_ed1 = 0u;
    const size_t sb = ink_moe_slab_bytes(C->egu_eb, C->ed0_eb, C->ed1_eb, n_slots, &off_ed0, &off_ed1);
    HIP(H.Malloc(&C->slab_dev, sb));
    C->egu_dev = C->slab_dev;
    C->ed0_dev = (char *)C->slab_dev + off_ed0;
    C->ed1_dev = (char *)C->slab_dev + off_ed1;
    HIP(H.HostMalloc((void **)&C->pf_offs_pin, (size_t)(m->n_exp + 1u) * sizeof(u32), 0));
    HIP(ie_event_create_notiming(&C->pf_offs_ev));
    HIP(ie_event_create_notiming(&C->w0_ready));
    HIP(ie_event_create_notiming(&C->pf_done_ev));
    for (u32 ex = 0u; ex < INK_MOE_C_MAXE; ex++) {
      C->slot_of[ex] = -1;
      C->exp_of[ex] = -1;
      C->prot[ex] = 0u;
    }
    total_vram += sb;
    total_full += (size_t)m->n_exp * C->tot_eb;
  }
  HIP(H.StreamCreateWithFlags ? H.StreamCreateWithFlags(&b->moe_c_cs, 1u) : H.StreamCreate(&b->moe_c_cs));
  HIP(H.StreamCreate(&b->moe_c_exec_s));
  HIP(ie_event_create_notiming(&b->moe_c_ready[0]));
  HIP(ie_event_create_notiming(&b->moe_c_ready[1]));
  HIP(ie_event_create_notiming(&b->moe_c_done[0]));
  HIP(ie_event_create_notiming(&b->moe_c_done[1]));
  HIP(ie_event_create_notiming(&b->moe_c_egu_ev));
  HIP(ie_event_create_notiming(&b->moe_c_ed_ev));
  HIP(ie_event_create_notiming(&b->moe_c_rt_ev));
  b->moe_c_on = 1;
  b->moe_c_slots = n_slots;
  b->moe_c_nlayers = n_outer;
  fprintf(stderr, "gpu: H38 outer-expert VRAM SLRU cache enabled (%u layers, %u/%u slots = %.1f MiB VRAM, %.1f MiB freed, mode=%s)\n",
          n_outer, n_slots, m->n_exp, total_vram / 1048576.0,
          (total_full > total_vram ? (double)(total_full - total_vram) : 0.0) / 1048576.0,
          is_auto ? "auto" : e);
}

static void ink_moe_cache_prepop(gpu_backend *b) {
  if (!b->moe_c_on || !b->moe_c) return;
  for (u32 ip = 0u; ip < b->m->n_layer; ip++) {
    ink_moe_cache_layer *C = &b->moe_c[ip];
    if (!C->active) continue;
    const u32 ns = C->n_slots;
    HIP(H.MemcpyAsync(C->egu_dev, C->egu_host, (size_t)ns * C->egu_eb, hipMemcpyHostToDevice, cur_stream));
    HIP(H.MemcpyAsync(C->ed0_dev, C->ed0_host, (size_t)ns * C->ed0_eb, hipMemcpyHostToDevice, cur_stream));
    HIP(H.MemcpyAsync(C->ed1_dev, C->ed1_host, (size_t)ns * C->ed1_eb, hipMemcpyHostToDevice, cur_stream));
    for (u32 ex = 0u; ex < C->n_exp; ex++) C->slot_of[ex] = -1;
    for (u32 s = 0u; s < ns; s++) {
      C->slot_of[s] = (int16_t)s;
      C->exp_of[s] = (int16_t)s;
      C->tick_of[s] = 0u;
    }
  }
  HIP(H.DeviceSynchronize());
}
