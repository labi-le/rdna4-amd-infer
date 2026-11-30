/* ==== BEGIN disk cache storage (dc_*): the files, their list, reading and writing ==== */
/* ---- the disk prompt cache (gen.h: gen_disk_open) ----
 * Files in the directory, named SIG-T-HASH.iec (SIG and HASH 16 hex digits). Every file is a multiple of 4096 bytes long
 * and its sections start at multiples of 4096 (for reads and writes that bypass the system cache):
 *   a 64-byte header (dc_head: its hits field counts the loads of the checkpoint, its flags field the stored form);
 *   v4 (opt-in IE_DISK_LZ4=1) also stores dc_v4_ext in bytes 64..4095 of the same 4096-byte header page;
 *   the tokens (always uncompressed at offset 4096); for a checkpoint the snapshot; the K/V rows.
 *   T = k, a block of K/V rows: the d->block tokens of positions i * block .. (i + 1) * block - 1, then their rows
 *     (backend.kv_io). Rows depend on every token before them, so HASH chains the hashes of the blocks before it; the
 *     checkpoints of a conversation share its blocks.
 *   T = e, a checkpoint after the first pos tokens: the pos tokens, the snapshot (backend.snap_io; with flag 1 its state
 *     as int16 with one f32 scale per 128 values), then the rows of the positions after its last whole block (pos % block
 *     of them).
 * Both DCACHE_VERSION 3 (raw) and DCACHE_VERSION 4 (byte-shuffled adaptive LZ4) share the same d->sig so existing v3
 * directories load seamlessly under either setting. All Wave 15 features (IE_DISK_LZ4, IE_RAM_CACHE_GB, IE_EPHEM_FAST,
 * IE_KV_H2D_PIPE, IE_DISK_IORING) default to 0 (OFF). */
#ifdef _WIN32
#include <malloc.h>
#endif
#define DC_QUEUE_MAX      4000000000ull /* the most bytes queued for writing: past it the engine thread writes too */
#define DCACHE_VERSION    3u
#define DCACHE_VERSION_V4 4u
#define DC_ALIGN          4096u
#define DC_F_STATE16      1u            /* flags: snapshot f32 state stored as int16 + scale per 128 values */
#define DC_F_LZ4_SHUF     2u            /* flags (v4): byte-shuffled adaptive LZ4 stripes (dc_v4_ext at offset 64) */
#define DC_F_Q4_SPLIT     4u            /* flags (v4): 72-B Q4_0 per-slice [nib_64 | scl_lo_4 | scl_hi_4] */
#define DC_F_VALID_MASK   (DC_F_STATE16 | DC_F_LZ4_SHUF | DC_F_Q4_SPLIT)
#define DC_V4_MAGIC       0x34564344u   /* "DCV4" */
#define DC_V4_RAW_BIT     0x80000000u
#define DC_V4_MAX_STRIPES 992u
typedef struct {
  uint32_t magic, version;
  uint64_t sig, hash;
  uint32_t pos, kind, has_h, block;
  uint64_t rowb, snapb; /* snapb: the bytes of the snapshot as backend.snap_io gives it (f32) */
  uint32_t hits, flags;
} dc_head;
_Static_assert(sizeof(dc_head) == 64, "dc_head is 64 bytes");
typedef struct {
  uint32_t ext_magic;      /* DC_V4_MAGIC ("DCV4") */
  uint32_t stripe_sz;      /* uncompressed bytes per snap stripe */
  uint32_t rows_stripe_sz; /* uncompressed bytes per rows stripe when rows_fmt == 2 */
  uint32_t n_snap_stripes; /* stripes in snap section ('e' only) */
  uint32_t n_rows_stripes; /* stripes in rows section ('k' or 'e' tail) */
  uint32_t rows_fmt;       /* 0 = f16 per-slice [lo|hi], 1 = Q4_0 per-slice [nib|scl_lo|scl_hi], 2 = raw/plain LZ4 */
  uint32_t snap_shuf;      /* 0 = plain LZ4 snap, 1 = f16 lo/hi 2-substripe shuffle snap */
  uint32_t reserved;
  uint64_t comp_snap_len;  /* exact compressed snap payload bytes */
  uint64_t comp_rows_len;  /* exact compressed rows payload bytes */
  uint32_t stripe_clen[DC_V4_MAX_STRIPES]; /* bit 31 = RAW; bits 0..30 = stored byte length */
} dc_v4_ext;
_Static_assert(sizeof(dc_head) + sizeof(dc_v4_ext) <= DC_ALIGN, "dc_v4_ext fits in 4 KiB header page");

#ifdef _WIN32
/* Dynamic Windows 11 IoRing ABI (kernelbase.dll, zero compile-time SDK header dependency). */
typedef struct {
  uint32_t Required;
  uint32_t Advisory;
} dc_ioring_cflags;
typedef struct {
  uint32_t Kind;
  union {
    HANDLE Handle;
    uint32_t Index;
  } Handle;
} dc_ioring_href;
typedef struct {
  uint32_t Kind;
  union {
    void *Address;
    struct {
      uint32_t Index;
      uint32_t Offset;
    } IndexAndOffset;
  } Buffer;
} dc_ioring_bref;
typedef struct {
  uintptr_t UserData;
  int32_t ResultCode;
  uintptr_t Information;
} dc_ioring_cqe;
#ifdef _WIN64
_Static_assert(sizeof(dc_ioring_cflags) == 8, "dc_ioring_cflags is 8 bytes");
_Static_assert(sizeof(dc_ioring_href) == 16, "dc_ioring_href is 16 bytes");
_Static_assert(sizeof(dc_ioring_bref) == 16, "dc_ioring_bref is 16 bytes");
_Static_assert(sizeof(dc_ioring_cqe) == 24, "dc_ioring_cqe is 24 bytes");
#endif
typedef HRESULT(WINAPI *dc_ioring_create_fn)(uint32_t ver, dc_ioring_cflags flags, uint32_t sq, uint32_t cq, void **h);
typedef HRESULT(WINAPI *dc_ioring_read_fn)(void *h, dc_ioring_href file, dc_ioring_bref buf, uint32_t len, uint64_t off,
                                           uintptr_t udata, uint32_t sqe_flags);
typedef HRESULT(WINAPI *dc_ioring_submit_fn)(void *h, uint32_t wait_ops, uint32_t ms, uint32_t *submitted);
typedef HRESULT(WINAPI *dc_ioring_pop_fn)(void *h, dc_ioring_cqe *cqe);
typedef HRESULT(WINAPI *dc_ioring_close_fn)(void *h);
#endif

typedef struct { /* a host buffer: the bytes [0, len) are used */
  char *p;
  size_t cap, len;
  uint8_t pinned; /* allocated by backend.host_alloc */
} dc_mem;
typedef struct {
  char type; /* 'e', 'k', or 'x' (another sig's file) */
  uint8_t pending, busy; /* busy: being read now */
  uint64_t hash, bytes;
  int64_t used;  /* last write or use: microseconds since 1970 (from the file time at the start) */
  int64_t rused; /* the same for the RAM tier */
  char *name;    /* 'x' only */
  uint32_t pos, kind, has_h, hits, flags, *tok; /* 'e' only */
  uint64_t *blk_hash; /* R79 (H44): precomputed block chain hashes for O(1) prefix filter ('e' only) */
  uint32_t blk_nb;
  dc_mem img;    /* the RAM tier: the whole file, or p NULL */
} dc_file;
typedef struct dc_job { /* a file to write: its whole image */
  struct dc_job *next;
  char type;
  uint64_t hash, qb; /* qb: the bytes counted in qbytes */
  dc_mem img;
  uint32_t pos;
  uint8_t pack; /* the image holds an f32 snapshot: convert it to int16 first */
  uint8_t lz4;  /* R78 (H43): compress into DCACHE_VERSION 4 byte-shuffled LZ4 */
} dc_job;
typedef struct { /* where the sections of a file are */
  size_t tok_off, snap_off, rows_off, total, tok_len, snap_len, rows_len;
} dc_lay;
typedef struct dcache {
  char dir[1024];
  uint64_t sig, limit, bytes; /* bytes: the files written */
  size_t rowb, snapb, f32b, snap16b;
  dc_file *f;
  uint32_t n, cap;
  int32_t *k_ht;      /* R79 (H44): O(1) open-addressed (type, hash) -> file index table */
  uint32_t k_ht_cap;
  int k_ht_dirty;
  backend *b;
  dc_mem *pool; /* free pinned buffers */
  uint32_t pool_n, pool_cap;
  uint64_t pinned, pinned_limit;                 /* pinned bytes held (free or not) and the most */
  uint64_t queue_limit;                         /* backpressure on staged disk writes */
  uint64_t ram_bytes, ram_pinned, ram_limit;     /* the RAM tier */
  uint64_t ram_reserve;                          /* R79 (H44): OS available RAM headroom guard */
  uint8_t ram_l2_on;                             /* R79 (H44): 1 when IE_RAM_CACHE_GB > 0 */
  uint8_t lz4_on;                                /* R78 (H43): 1 when IE_DISK_LZ4=1 */
  uint8_t ioring_req;                            /* R81 (H46): 1 when IE_DISK_IORING=1 */
  /* R78 slice geometry matching gpu_kv_io() for per-slice shuffle/unshuffle. */
  uint32_t n_glob_slices, n_ds_slices;
  size_t glob_slice_rowb, ds_slice_rowb;
  uint8_t slices_valid, is_q4_glob;
  uint32_t seq, max_nb; /* max_nb: the most blocks before a checkpoint, + 1 */
  uint32_t block, min; /* positions per block (IE_DISK_BLOCK, default 1024); checkpoints at fewer tokens are not
                       * written (IE_DISK_MIN, default 1024: that prefill is under a second) */
  uint32_t state16, direct, ahead; /* IE_DISK_STATE16, IE_DISK_DIRECT (default 1), blocks read ahead (IE_DISK_AHEAD) */
  size_t chunk; /* bytes per read (IE_DISK_CHUNK_MB) */
  void (*lock)(int on); /* NULL: one thread */
  dc_job *qh, *qt;
  uint64_t qbytes;
  uint32_t inflight;  /* jobs taken from the queue and not finished */
  uint32_t w_n;       /* checkpoints written since the queue was last empty (the log line) */
  uint64_t w_bytes;
  double w_t0;
  struct { uint64_t hash; uint32_t hits; } touch_q[16];
  uint32_t touch_n;
#ifdef _WIN32
  HANDLE ev_pool[64];
  uint32_t ev_pool_n;
  HMODULE io_dll;
  int io_dll_owned;
  void *ioring;
  uint32_t ioring_inflight;
  dc_ioring_create_fn io_create;
  dc_ioring_read_fn io_read;
  dc_ioring_submit_fn io_submit;
  dc_ioring_pop_fn io_pop;
  dc_ioring_close_fn io_close;
#endif
} dcache;

static int dc_lz4_on(void) {
  const char *e = getenv("IE_DISK_LZ4");
  return e && e[0] == '1';
}
static int dc_h2d_pipe_on(void) {
  const char *e = getenv("IE_KV_H2D_PIPE");
  return !(e && e[0] == '0'); /* R80 promoted default ON (=0 opts out) */
}
static int dc_ioring_on(void) {
  const char *e = getenv("IE_DISK_IORING");
  return !(e && e[0] == '0'); /* R81 promoted default ON (=0 opts out) */
}
static double dc_ram_cache_gb(void) {
  const char *e = getenv("IE_RAM_CACHE_GB");
  return e && *e ? atof(e) : 0.0;
}
static uint64_t dc_os_avail_ram_bytes(void) {
#ifdef _WIN32
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof ms;
  if (GlobalMemoryStatusEx(&ms)) return (uint64_t)ms.ullAvailPhys;
  return 0ull;
#else
  FILE *fp = fopen("/proc/meminfo", "r");
  if (!fp) return 0ull;
  char line[256];
  uint64_t avail_kb = 0ull;
  while (fgets(line, sizeof line, fp)) {
    unsigned long long v = 0ull;
    if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
      avail_kb = (uint64_t)v;
      break;
    }
  }
  fclose(fp);
  return avail_kb * 1024ull;
#endif
}

static void dc_lk(const dcache *d, int on) {
  if (d->lock) d->lock(on);
}
static size_t dc_up(size_t n) { return (n + DC_ALIGN - 1) & ~(size_t)(DC_ALIGN - 1); }
static void *dc_amalloc(size_t n) {
#ifdef _WIN32
  return _aligned_malloc(n ? n : 1, DC_ALIGN);
#else
  void *p = NULL;
  return posix_memalign(&p, DC_ALIGN, n ? n : 1) ? NULL : p;
#endif
}
static void dc_afree(void *p) {
#ifdef _WIN32
  _aligned_free(p);
#else
  free(p);
#endif
}
static void dc_mem_free(const dcache *d, dc_mem *m) {
  if (m->p) m->pinned ? d->b->host_free(d->b, m->p) : dc_afree(m->p);
  memset(m, 0, sizeof *m);
}
static void dc_free(dcache *d) {
  if (!d) return;
  for (uint32_t i = 0; i < d->n; i++)
    free(d->f[i].tok), free(d->f[i].blk_hash), free(d->f[i].name), dc_mem_free(d, &d->f[i].img);
  for (dc_job *j = d->qh, *nx; j; j = nx) nx = j->next, dc_mem_free(d, &j->img), free(j);
  for (uint32_t i = 0; i < d->pool_n; i++) dc_mem_free(d, &d->pool[i]);
#ifdef _WIN32
  for (uint32_t i = 0; i < d->ev_pool_n; i++)
    if (d->ev_pool[i]) CloseHandle(d->ev_pool[i]);
  if (d->ioring && d->io_close) d->io_close(d->ioring);
  if (d->io_dll_owned && d->io_dll) FreeLibrary(d->io_dll);
#endif
  free(d->k_ht), free(d->pool), free(d->f), free(d);
}
static uint64_t fnv64(uint64_t h, const void *p, size_t n) {
  const unsigned char *s = p;
  for (size_t i = 0; i < n; i++) h = (h ^ s[i]) * 0x100000001b3ull;
  return h;
}
static int64_t dc_now(dcache *d) { return (int64_t)time(NULL) * 1000000 + d->seq++ % 1000000u; }
/* the chain hashes of the first nb blocks of t */
static void dc_chain(const dcache *d, const uint32_t *t, uint32_t nb, uint64_t *h) {
  for (uint32_t i = 0; i < nb; i++) h[i] = fnv64(i ? h[i - 1] : d->sig, t + (size_t)i * d->block, (size_t)d->block * 4);
}
static uint64_t dc_ehash(const dcache *d, const uint32_t *t, uint32_t pos) {
  return fnv64(fnv64(d->sig ^ 0x65ull, &pos, 4), t, (size_t)pos * 4);
}
static void dc_path(const dcache *d, char *out, size_t cap, char type, uint64_t hash, const char *name) {
  if (type == 'x') snprintf(out, cap, "%s/%s", d->dir, name ? name : "");
  else snprintf(out, cap, "%s/%016" PRIx64 "-%c-%016" PRIx64 ".iec", d->dir, d->sig, type, hash);
}
static inline uint64_t dc_ht_mix(char type, uint64_t hash) {
  uint64_t k = hash ^ ((uint64_t)(unsigned char)type * 0x9e3779b97f4a7c15ull);
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  return k ^ (k >> 33);
}
static void dc_ht_rebuild(dcache *d) {
  uint32_t cap = 512u;
  while (cap < d->n * 2u + 16u) cap <<= 1u;
  if (cap != d->k_ht_cap || !d->k_ht) {
    int32_t *nt = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!nt) {
      d->k_ht_dirty = 1;
      return;
    }
    free(d->k_ht);
    d->k_ht = nt;
    d->k_ht_cap = cap;
  }
  memset(d->k_ht, 0xFF, (size_t)d->k_ht_cap * sizeof(int32_t));
  const uint32_t mask = d->k_ht_cap - 1u;
  for (uint32_t i = 0; i < d->n; i++) {
    if (d->f[i].type != 'e' && d->f[i].type != 'k') continue;
    uint32_t s = (uint32_t)(dc_ht_mix(d->f[i].type, d->f[i].hash) & mask);
    while (d->k_ht[s] >= 0) s = (s + 1u) & mask;
    d->k_ht[s] = (int32_t)i;
  }
  d->k_ht_dirty = 0;
}
static void dc_ht_insert(dcache *d, uint32_t idx) {
  if (idx >= d->n) return;
  if (d->f[idx].type != 'e' && d->f[idx].type != 'k') return;
  if (d->k_ht_dirty || !d->k_ht || (d->n + 1u) * 2u > d->k_ht_cap) {
    dc_ht_rebuild(d);
    return;
  }
  const uint32_t mask = d->k_ht_cap - 1u;
  uint32_t s = (uint32_t)(dc_ht_mix(d->f[idx].type, d->f[idx].hash) & mask);
  while (d->k_ht[s] >= 0) s = (s + 1u) & mask;
  d->k_ht[s] = (int32_t)idx;
}
static int dc_find(const dcache *d, char type, uint64_t hash) {
  if ((type == 'e' || type == 'k') && d->k_ht && d->k_ht_cap && !d->k_ht_dirty) {
    const uint32_t mask = d->k_ht_cap - 1u;
    uint32_t s = (uint32_t)(dc_ht_mix(type, hash) & mask);
    for (;;) {
      const int32_t idx = d->k_ht[s];
      if (idx < 0) return -1;
      if ((uint32_t)idx < d->n && d->f[idx].type == type && d->f[idx].hash == hash) return (int)idx;
      s = (s + 1u) & mask;
    }
  }
  for (uint32_t i = 0; i < d->n; i++)
    if (d->f[i].type == type && d->f[i].hash == hash) return (int)i;
  return -1;
}
static dc_file *dc_add(dcache *d) {
  if (d->n == d->cap) {
    d->cap = d->cap ? d->cap * 2 : 256;
    d->f = realloc(d->f, (size_t)d->cap * sizeof *d->f);
    if (!d->f) ie_die("disk cache: out of memory");
  }
  dc_file *f = &d->f[d->n++];
  memset(f, 0, sizeof *f);
  return f;
}
static void *dc_alloc(size_t n) {
  void *p = malloc(n ? n : 1);
  if (!p) ie_die("disk cache: out of memory (%zu bytes)", n);
  return p;
}

/* ---- Wave 15 R78 (H43): Zero-dependency C11 LZ4 block codec + byte-shuffle/unshuffle ---- */
static inline uint32_t dc_rd32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4u);
  return v;
}
static inline uint16_t dc_rd16(const uint8_t *p) {
  uint16_t v;
  memcpy(&v, p, 2u);
  return v;
}
static inline void dc_wr16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2u); }
/* Standard LZ4 block compressor. Returns compressed size > 0 if <= dst_cap, else 0 (store RAW). */
static size_t dc_lz4_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
  if (!src || !dst || src_len == 0u || dst_cap == 0u) return 0u;
  uint32_t ht[4096];
  memset(ht, 0, sizeof ht);
  const uint8_t *ip = src;
  const uint8_t *anchor = src;
  const uint8_t *const iend = src + src_len;
  const uint8_t *const mflimit = src_len >= 12u ? (iend - 12u) : src;
  const uint8_t *const matchlimit = src_len >= 5u ? (iend - 5u) : src;
  uint8_t *op = dst;
  uint8_t *const oend = dst + dst_cap;

  if (src_len >= 13u) {
    ht[((dc_rd32(ip) * 2654435761u) >> 20) & 4095u] = 1u;
    ip++;
    while (ip < mflimit) {
      const uint32_t v = dc_rd32(ip);
      const uint32_t h = ((v * 2654435761u) >> 20) & 4095u;
      const uint32_t ref_p1 = ht[h];
      ht[h] = (uint32_t)(ip - src) + 1u;
      if (ref_p1 == 0u) {
        ip++;
        continue;
      }
      const uint8_t *ref = src + (ref_p1 - 1u);
      const size_t dist = (size_t)(ip - ref);
      if (dist == 0u || dist > 65535u || dc_rd32(ref) != v) {
        ip++;
        continue;
      }
      /* Extend match up to matchlimit. */
      size_t ml = 4u;
      while (ip + ml < matchlimit && ref[ml] == ip[ml]) ml++;
      const size_t ll = (size_t)(ip - anchor);
      const size_t ml_ext = ml - 4u;
      const size_t ll_extra = ll >= 15u ? ((ll - 15u) / 255u + 1u) : 0u;
      const size_t ml_extra = ml_ext >= 15u ? ((ml_ext - 15u) / 255u + 1u) : 0u;
      const size_t need = 1u + ll_extra + ll + 2u + ml_extra;
      if (need > (size_t)(oend - op)) return 0u;
      uint8_t *const tok = op++;
      uint8_t tk = (uint8_t)((ll >= 15u ? 15u : ll) << 4);
      tk |= (uint8_t)(ml_ext >= 15u ? 15u : ml_ext);
      *tok = tk;
      if (ll >= 15u) {
        size_t rem = ll - 15u;
        while (rem >= 255u) { *op++ = 255u; rem -= 255u; }
        *op++ = (uint8_t)rem;
      }
      if (ll) { memcpy(op, anchor, ll); op += ll; }
      dc_wr16(op, (uint16_t)dist);
      op += 2u;
      if (ml_ext >= 15u) {
        size_t rem = ml_ext - 15u;
        while (rem >= 255u) { *op++ = 255u; rem -= 255u; }
        *op++ = (uint8_t)rem;
      }
      ip += ml;
      anchor = ip;
      if (ip < mflimit) ht[((dc_rd32(ip - 2u) * 2654435761u) >> 20) & 4095u] = (uint32_t)((ip - 2u) - src) + 1u;
    }
  }
  /* Emit final literal run (no offset/match). */
  const size_t last_ll = (size_t)(iend - anchor);
  const size_t last_extra = last_ll >= 15u ? ((last_ll - 15u) / 255u + 1u) : 0u;
  if (1u + last_extra + last_ll > (size_t)(oend - op)) return 0u;
  *op++ = (uint8_t)((last_ll >= 15u ? 15u : last_ll) << 4);
  if (last_ll >= 15u) {
    size_t rem = last_ll - 15u;
    while (rem >= 255u) { *op++ = 255u; rem -= 255u; }
    *op++ = (uint8_t)rem;
  }
  if (last_ll) { memcpy(op, anchor, last_ll); op += last_ll; }
  return (size_t)(op - dst);
}
/* Bounds-checked LZ4 block decompressor. Returns 0 on exact match of dst_len, -1 on corrupt input. */
static int dc_lz4_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
  if (dst_len == 0u) return src_len == 0u ? 0 : -1;
  if (!src || !dst || src_len == 0u) return -1;
  const uint8_t *ip = src;
  const uint8_t *const iend = src + src_len;
  uint8_t *op = dst;
  uint8_t *const oend = dst + dst_len;
  for (;;) {
    if (ip >= iend) return -1;
    const uint8_t tok = *ip++;
    size_t ll = (size_t)(tok >> 4);
    if (ll == 15u) {
      uint8_t b = 255u;
      while (b == 255u) {
        if (ip >= iend) return -1;
        b = *ip++;
        if (ll > (size_t)(oend - op)) return -1;
        ll += b;
      }
    }
    if (ll > (size_t)(iend - ip) || ll > (size_t)(oend - op)) return -1;
    if (ll) { memcpy(op, ip, ll); ip += ll; op += ll; }
    if (ip == iend) break;
    if ((size_t)(iend - ip) < 2u) return -1;
    const size_t off = (size_t)dc_rd16(ip);
    ip += 2u;
    if (off == 0u || off > (size_t)(op - dst)) return -1;
    size_t ml = (size_t)(tok & 15u) + 4u;
    if ((tok & 15u) == 15u) {
      uint8_t b = 255u;
      while (b == 255u) {
        if (ip >= iend) return -1;
        b = *ip++;
        if (ml > (size_t)(oend - op)) return -1;
        ml += b;
      }
    }
    if (ml > (size_t)(oend - op)) return -1;
    const uint8_t *match = op - off;
    if (off >= ml) {
      memcpy(op, match, ml);
      op += ml;
    } else {
      for (size_t k = 0; k < ml; k++) op[k] = match[k];
      op += ml;
    }
  }
  return (op == oend && ip == iend) ? 0 : -1;
}
static void dc_shuf_f16(const uint8_t *src, uint8_t *lo, uint8_t *hi, size_t n_elems) {
  for (size_t i = 0; i < n_elems; i++) {
    lo[i] = src[2u * i];
    hi[i] = src[2u * i + 1u];
  }
}
static void dc_unshuf_f16(const uint8_t *lo, const uint8_t *hi, uint8_t *dst, size_t n_elems) {
  size_t i = 0u;
#ifdef __AVX2__
  for (; i + 32u <= n_elems; i += 32u) {
    const __m256i vlo = _mm256_loadu_si256((const __m256i *)(lo + i));
    const __m256i vhi = _mm256_loadu_si256((const __m256i *)(hi + i));
    const __m256i u0 = _mm256_unpacklo_epi8(vlo, vhi);
    const __m256i u1 = _mm256_unpackhi_epi8(vlo, vhi);
    const __m256i o0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    const __m256i o1 = _mm256_permute2x128_si256(u0, u1, 0x31);
    _mm256_storeu_si256((__m256i *)(dst + 2u * i), o0);
    _mm256_storeu_si256((__m256i *)(dst + 2u * i + 32u), o1);
  }
#endif
  for (; i + 8u <= n_elems; i += 8u) {
    dst[2u * i + 0u] = lo[i + 0u]; dst[2u * i + 1u] = hi[i + 0u];
    dst[2u * i + 2u] = lo[i + 1u]; dst[2u * i + 3u] = hi[i + 1u];
    dst[2u * i + 4u] = lo[i + 2u]; dst[2u * i + 5u] = hi[i + 2u];
    dst[2u * i + 6u] = lo[i + 3u]; dst[2u * i + 7u] = hi[i + 3u];
    dst[2u * i + 8u] = lo[i + 4u]; dst[2u * i + 9u] = hi[i + 4u];
    dst[2u * i + 10u] = lo[i + 5u]; dst[2u * i + 11u] = hi[i + 5u];
    dst[2u * i + 12u] = lo[i + 6u]; dst[2u * i + 13u] = hi[i + 6u];
    dst[2u * i + 14u] = lo[i + 7u]; dst[2u * i + 15u] = hi[i + 7u];
  }
  for (; i < n_elems; i++) {
    dst[2u * i] = lo[i];
    dst[2u * i + 1u] = hi[i];
  }
}
static void dc_shuf_q4(const uint8_t *src, uint8_t *nib, uint8_t *scl_lo, uint8_t *scl_hi, size_t n_rec) {
  for (size_t r = 0; r < n_rec; r++) {
    const uint8_t *rec = src + r * 72u;
    memcpy(nib + r * 64u, rec, 64u);
    uint8_t *sl = scl_lo + r * 4u, *sh = scl_hi + r * 4u;
    for (size_t k = 0; k < 4u; k++) {
      sl[k] = rec[64u + 2u * k];
      sh[k] = rec[64u + 2u * k + 1u];
    }
  }
}
static void dc_unshuf_q4(const uint8_t *nib, const uint8_t *scl_lo, const uint8_t *scl_hi, uint8_t *dst, size_t n_rec) {
  for (size_t r = 0; r < n_rec; r++) {
    uint8_t *rec = dst + r * 72u;
    memcpy(rec, nib + r * 64u, 64u);
    const uint8_t *sl = scl_lo + r * 4u, *sh = scl_hi + r * 4u;
    for (size_t k = 0; k < 4u; k++) {
      rec[64u + 2u * k] = sl[k];
      rec[64u + 2u * k + 1u] = sh[k];
    }
  }
}
static void dc_v4_emit_stripe(const uint8_t *in, size_t in_len, uint8_t *out, size_t *cursor, dc_v4_ext *ext, uint32_t *st_idx) {
  const size_t cap = (in_len * 94u) / 100u; /* adaptive 94% raw skip */
  const size_t cl = cap > 0u ? dc_lz4_compress(in, in_len, out + *cursor, cap) : 0u;
  if (cl > 0u && cl <= cap) {
    ext->stripe_clen[(*st_idx)++] = (uint32_t)cl;
    *cursor += cl;
  } else {
    memcpy(out + *cursor, in, in_len);
    ext->stripe_clen[(*st_idx)++] = DC_V4_RAW_BIT | (uint32_t)in_len;
    *cursor += in_len;
  }
}
static int dc_v4_read_stripe(const uint8_t *src, uint32_t clen_word, uint8_t *dst, size_t ulen, size_t *src_off) {
  const uint32_t slen = clen_word & ~DC_V4_RAW_BIT;
  if (clen_word & DC_V4_RAW_BIT) {
    if ((size_t)slen != ulen) return -1;
    memcpy(dst, src + *src_off, ulen);
  } else {
    if (dc_lz4_decompress(src + *src_off, (size_t)slen, dst, ulen) != 0) return -1;
  }
  *src_off += (size_t)slen;
  return 0;
}

/* ---- host buffers: a pool of pinned ones (allocating them is slow), plain aligned memory past the pinned limit ---- */
/* give buffer m back (the lock is held) */
static void dc_put_l(dcache *d, dc_mem m) {
  if (!m.p) return;
  if (!m.pinned) {
    dc_afree(m.p);
    return;
  }
  if (d->pool_n == d->pool_cap) {
    d->pool_cap = d->pool_cap ? d->pool_cap * 2 : 32;
    d->pool = realloc(d->pool, (size_t)d->pool_cap * sizeof *d->pool);
    if (!d->pool) ie_die("disk cache: out of memory");
  }
  m.len = 0;
  d->pool[d->pool_n++] = m;
}
static void dc_put(dcache *d, dc_mem m) {
  if (!m.p) return;
  dc_lk(d, 1);
  dc_put_l(d, m);
  dc_lk(d, 0);
}
/* the capacity of a buffer for n bytes: a multiple of 8 MB, 1 MB or 64 KB by size */
static size_t dc_cap(size_t n) {
  const size_t s = n >= (64u << 20) ? (8u << 20) : n >= (1u << 20) ? (1u << 20) : 65536u;
  return (n + s - 1) / s * s;
}
/* IE_DISK_STREAM=1: opt-in plain-RAM e + pre-warmed pinned k pool + overlapped k-before-e streaming (default 0: measured 173 vs 153 ms at warm NVMe ceiling) */
static int dc_stream_on(void) {
  static int on = -1;
  if (on < 0) on = (getenv("IE_DISK_STREAM") && getenv("IE_DISK_STREAM")[0] == '1');
  return on;
}
/* plain 4K-aligned host buffer (no hipHostMalloc GART pinning; still valid for FILE_FLAG_NO_BUFFERING) */
static dc_mem dc_get_plain(size_t n) {
  dc_mem m = {0};
  m.cap = dc_up(n);
  m.p = dc_amalloc(m.cap);
  if (!m.p) ie_die("disk cache: out of memory (%zu bytes)", n);
  m.len = n;
  return m;
}
/* a buffer of n bytes, aligned to 4096; pinned while the pinned total stays under its limit (engine thread only: the
 * driver is called here) */
static dc_mem dc_get(dcache *d, size_t n) {
  dc_mem m = {0}, victim[16];
  uint32_t nv = 0;
  int reserved = 0;
  const size_t cap = dc_cap(n);
  dc_lk(d, 1);
  int best = -1;
  for (uint32_t i = 0; i < d->pool_n; i++)
    if (d->pool[i].cap >= n && d->pool[i].cap <= cap + cap / 4 && (best < 0 || d->pool[i].cap < d->pool[best].cap)) best = (int)i;
  if (best >= 0) m = d->pool[best], d->pool[best] = d->pool[--d->pool_n];
  else if (d->b->host_alloc) {
    while (d->pinned + cap > d->pinned_limit && d->pool_n && nv < 16u) {
      victim[nv] = d->pool[--d->pool_n], d->pinned -= victim[nv++].cap;
    }
    if (d->pinned + cap <= d->pinned_limit) d->pinned += cap, reserved = 1;
  }
  dc_lk(d, 0);
  for (uint32_t i = 0; i < nv; i++) dc_mem_free(d, &victim[i]);
  if (!m.p && reserved) {
    m.p = d->b->host_alloc(d->b, cap);
    if (m.p) m.cap = cap, m.pinned = 1;
    else {
      dc_lk(d, 1);
      d->pinned -= cap;
      dc_lk(d, 0);
    }
  }
  if (!m.p) {
    m.cap = dc_up(n);
    m.p = dc_amalloc(m.cap);
    if (!m.p) ie_die("disk cache: out of memory (%zu bytes)", n);
  }
  m.len = n;
  return m;
}
/* the same bytes in plain memory (the pinned buffer goes back to the pool) */
static void dc_unpin(dcache *d, dc_mem *m) {
  if (!m->pinned) return;
  dc_mem o = *m;
  m->p = dc_amalloc(o.cap);
  if (!m->p) {
    *m = o;
    return;
  }
  memcpy(m->p, o.p, o.len);
  m->pinned = 0;
  dc_put(d, o);
}

/* ---- the RAM tier (the lock is held) ---- */
/* keep image m of file f if there is room (evicting the least recently used images that are not being read); 1 and m is
 * the tier's now */
static int dc_ram_adopt_l(dcache *d, dc_file *f, dc_mem *m) {
  if (!m->p || f->img.p || m->cap > d->ram_limit) return 0;
  if (m->pinned && d->ram_pinned + m->cap > d->pinned_limit / 2u) return 0; /* the rest of the pinned buffers are for copies */
  if (d->ram_l2_on && d->ram_reserve > 0ull) {
    const uint64_t avail = dc_os_avail_ram_bytes();
    if (avail > 0ull && avail < d->ram_reserve + m->cap) {
      /* OS RAM is near reserve: evict LRU L2 entries before keeping new memory, or decline if none. */
      uint64_t freed = 0ull;
      while (avail + freed < d->ram_reserve + m->cap) {
        dc_file *v = NULL;
        for (uint32_t i = 0; i < d->n; i++)
          if (d->f[i].img.p && !d->f[i].busy && !d->f[i].pending && &d->f[i] != f && (!v || d->f[i].rused < v->rused)) v = &d->f[i];
        if (!v) return 0;
        freed += v->img.cap;
        d->ram_bytes -= v->img.cap, d->ram_pinned -= v->img.pinned ? v->img.cap : 0;
        dc_put_l(d, v->img);
        memset(&v->img, 0, sizeof v->img);
      }
    }
  }
  while (d->ram_bytes + m->cap > d->ram_limit) {
    dc_file *v = NULL;
    for (uint32_t i = 0; i < d->n; i++)
      if (d->f[i].img.p && !d->f[i].busy && !d->f[i].pending && &d->f[i] != f && (!v || d->f[i].rused < v->rused)) v = &d->f[i];
    if (!v) return 0;
    d->ram_bytes -= v->img.cap, d->ram_pinned -= v->img.pinned ? v->img.cap : 0;
    dc_put_l(d, v->img);
    memset(&v->img, 0, sizeof v->img);
  }
  f->img = *m, f->rused = f->used;
  d->ram_bytes += m->cap, d->ram_pinned += m->pinned ? m->cap : 0;
  memset(m, 0, sizeof *m);
  return 1;
}
static void dc_remove(dcache *d, uint32_t i) {
  if (d->dir[0]) {
    char path[1200];
    dc_path(d, path, sizeof path, d->f[i].type, d->f[i].hash, d->f[i].name);
    remove(path);
  }
  d->bytes -= d->f[i].bytes;
  if (d->f[i].img.p) {
    d->ram_bytes -= d->f[i].img.cap, d->ram_pinned -= d->f[i].img.pinned ? d->f[i].img.cap : 0;
    dc_put_l(d, d->f[i].img);
  }
  free(d->f[i].tok), free(d->f[i].blk_hash), free(d->f[i].name);
  d->f[i] = d->f[--d->n];
  d->k_ht_dirty = 1;
}

/* ---- the layout of a file, the int16 form of a snapshot, and v4 LZ4-shuf ---- */
static void dc_layout(const dcache *d, char type, uint32_t pos, uint32_t flags, dc_lay *L) {
  memset(L, 0, sizeof *L);
  L->tok_off = DC_ALIGN;
  if (type == 'k') L->tok_len = (size_t)d->block * 4, L->rows_len = (size_t)d->block * d->rowb;
  else
    L->tok_len = (size_t)pos * 4, L->snap_len = flags & DC_F_STATE16 ? d->snap16b : d->snapb,
    L->rows_len = (size_t)(pos % d->block) * d->rowb;
  L->snap_off = L->tok_off + dc_up(L->tok_len);
  L->rows_off = L->snap_off + dc_up(L->snap_len);
  L->total = L->rows_off + dc_up(L->rows_len);
}
/* Validate a DCACHE_VERSION 4 header + dc_v4_ext against exact file byte length. */
static int dc_v4_validate(const dcache *d, char type, uint32_t pos, const dc_head *h, const dc_v4_ext *ext,
                          size_t file_bytes, size_t *rows_off_out) {
  if (h->version != DCACHE_VERSION_V4 || !(h->flags & DC_F_LZ4_SHUF) || (h->flags & ~DC_F_VALID_MASK)) return 0;
  if (ext->ext_magic != DC_V4_MAGIC || ext->rows_fmt > 2u || ext->snap_shuf > 1u) return 0;
  if (ext->n_snap_stripes > DC_V4_MAX_STRIPES || ext->n_rows_stripes > DC_V4_MAX_STRIPES ||
      ext->n_snap_stripes + ext->n_rows_stripes > DC_V4_MAX_STRIPES)
    return 0;
  dc_lay Lu;
  dc_layout(d, type, pos, h->flags & DC_F_STATE16, &Lu);
  if (Lu.snap_len == 0u) {
    if (ext->n_snap_stripes != 0u || ext->comp_snap_len != 0ull) return 0;
  } else {
    if (ext->stripe_sz < 2u || (ext->snap_shuf && ((ext->stripe_sz & 1u) || (Lu.snap_len & 1u)))) return 0;
    const size_t nc = (Lu.snap_len + ext->stripe_sz - 1u) / ext->stripe_sz;
    const size_t exp_s = ext->snap_shuf ? (2u * nc) : nc;
    if (exp_s != (size_t)ext->n_snap_stripes) return 0;
  }
  uint64_t sum_s = 0ull;
  for (uint32_t i = 0; i < ext->n_snap_stripes; i++) sum_s += (uint64_t)(ext->stripe_clen[i] & ~DC_V4_RAW_BIT);
  if (sum_s != ext->comp_snap_len) return 0;
  const size_t rows_off = Lu.snap_off + dc_up((size_t)ext->comp_snap_len);
  if (Lu.rows_len == 0u) {
    if (ext->n_rows_stripes != 0u || ext->comp_rows_len != 0ull) return 0;
  } else if (ext->rows_fmt == 0u || ext->rows_fmt == 1u) {
    if (!d->slices_valid) return 0;
    if (ext->rows_fmt == 1u && !d->is_q4_glob) return 0;
    if ((size_t)ext->n_rows_stripes != (size_t)(d->n_glob_slices + d->n_ds_slices) * 2u) return 0;
  } else {
    if (ext->rows_stripe_sz == 0u) return 0;
    const size_t exp_r = (Lu.rows_len + ext->rows_stripe_sz - 1u) / ext->rows_stripe_sz;
    if (exp_r != (size_t)ext->n_rows_stripes) return 0;
  }
  uint64_t sum_r = 0ull;
  for (uint32_t i = 0; i < ext->n_rows_stripes; i++)
    sum_r += (uint64_t)(ext->stripe_clen[ext->n_snap_stripes + i] & ~DC_V4_RAW_BIT);
  if (sum_r != ext->comp_rows_len) return 0;
  const size_t total_v4 = rows_off + dc_up((size_t)ext->comp_rows_len);
  if (total_v4 != file_bytes) return 0;
  if (rows_off_out) *rows_off_out = rows_off;
  return 1;
}
/* Pack a staged job's uncompressed v3 image into DCACHE_VERSION 4 byte-shuffled adaptive LZ4 (background thread). */
static void dc_v4_pack_job(const dcache *d, dc_job *j) {
  dc_head h;
  memcpy(&h, j->img.p, sizeof h);
  dc_lay Lu;
  dc_layout(d, j->type, j->pos, h.flags & DC_F_STATE16, &Lu);
  if (j->img.len < Lu.total) return;
  uint8_t *out = (uint8_t *)dc_alloc(Lu.total);
  memcpy(out + Lu.tok_off, j->img.p + Lu.tok_off, Lu.tok_len);
  memset(out + Lu.tok_off + Lu.tok_len, 0, Lu.snap_off - Lu.tok_off - Lu.tok_len);
  dc_v4_ext ext;
  memset(&ext, 0, sizeof ext);
  ext.ext_magic = DC_V4_MAGIC;
  uint32_t st_idx = 0u;
  size_t cursor = Lu.snap_off;
  size_t shuf_cap = 0u;
  uint8_t *shuf = NULL;

  /* 1. Snapshot section ('e' only). */
  if (Lu.snap_len > 0u) {
    uint32_t ssz = 2u << 20;
    while (((Lu.snap_len + ssz - 1u) / ssz) * 2u > 600u && ssz < (1u << 28)) ssz <<= 1u;
    ext.stripe_sz = ssz;
    ext.snap_shuf = ((Lu.snap_len & 1u) == 0u && !(h.flags & DC_F_STATE16)) ? 1u : 0u;
    if (ext.snap_shuf && ssz > shuf_cap) { free(shuf); shuf = (uint8_t *)dc_alloc(ssz); shuf_cap = ssz; }
    const uint8_t *ssrc = (const uint8_t *)(j->img.p + Lu.snap_off);
    const size_t snap_start = cursor;
    for (size_t off = 0; off < Lu.snap_len; off += ssz) {
      const size_t clen = Lu.snap_len - off < ssz ? (Lu.snap_len - off) : ssz;
      if (ext.snap_shuf) {
        const size_t half = clen / 2u;
        dc_shuf_f16(ssrc + off, shuf, shuf + half, half);
        dc_v4_emit_stripe(shuf, half, out, &cursor, &ext, &st_idx);
        dc_v4_emit_stripe(shuf + half, half, out, &cursor, &ext, &st_idx);
      } else {
        dc_v4_emit_stripe(ssrc + off, clen, out, &cursor, &ext, &st_idx);
      }
    }
    ext.n_snap_stripes = st_idx;
    ext.comp_snap_len = (uint64_t)(cursor - snap_start);
  }
  const size_t rows_off_v4 = Lu.snap_off + dc_up((size_t)ext.comp_snap_len);
  if (rows_off_v4 > cursor) memset(out + cursor, 0, rows_off_v4 - cursor);
  cursor = rows_off_v4;

  /* 2. Rows section ('k' or 'e' tail). */
  if (Lu.rows_len > 0u) {
    const uint32_t n_rows = j->type == 'k' ? d->block : (j->pos % d->block);
    const uint32_t tot_sl = d->n_glob_slices + d->n_ds_slices;
    if (d->slices_valid && n_rows > 0u && st_idx + tot_sl * 2u <= DC_V4_MAX_STRIPES) {
      if (d->is_q4_glob) {
        ext.rows_fmt = 1u;
        h.flags |= DC_F_Q4_SPLIT;
      } else if ((d->glob_slice_rowb & 1u) == 0u && (d->ds_slice_rowb & 1u) == 0u) {
        ext.rows_fmt = 0u;
      } else {
        ext.rows_fmt = 2u;
      }
    } else {
      ext.rows_fmt = 2u;
    }
    const uint8_t *rsrc = (const uint8_t *)(j->img.p + Lu.rows_off);
    const size_t rows_start = cursor;
    if (ext.rows_fmt == 0u || ext.rows_fmt == 1u) {
      const size_t glen = (size_t)n_rows * d->glob_slice_rowb;
      const size_t dlen = (size_t)n_rows * d->ds_slice_rowb;
      const size_t need = glen > dlen ? glen : dlen;
      if (need > shuf_cap) { free(shuf); shuf = (uint8_t *)dc_alloc(need); shuf_cap = need; }
      for (uint32_t s = 0; s < d->n_glob_slices; s++, rsrc += glen) {
        if (ext.rows_fmt == 1u) {
          const size_t n_rec = glen / 72u;
          dc_shuf_q4(rsrc, shuf, shuf + n_rec * 64u, shuf + n_rec * 68u, n_rec);
          dc_v4_emit_stripe(shuf, n_rec * 64u, out, &cursor, &ext, &st_idx);
          dc_v4_emit_stripe(shuf + n_rec * 64u, n_rec * 8u, out, &cursor, &ext, &st_idx);
        } else {
          const size_t half = glen / 2u;
          dc_shuf_f16(rsrc, shuf, shuf + half, half);
          dc_v4_emit_stripe(shuf, half, out, &cursor, &ext, &st_idx);
          dc_v4_emit_stripe(shuf + half, half, out, &cursor, &ext, &st_idx);
        }
      }
      for (uint32_t s = 0; s < d->n_ds_slices; s++, rsrc += dlen) {
        const size_t half = dlen / 2u;
        dc_shuf_f16(rsrc, shuf, shuf + half, half);
        dc_v4_emit_stripe(shuf, half, out, &cursor, &ext, &st_idx);
        dc_v4_emit_stripe(shuf + half, half, out, &cursor, &ext, &st_idx);
      }
    } else {
      uint32_t rsz = 1u << 20;
      while (st_idx + (Lu.rows_len + rsz - 1u) / rsz > DC_V4_MAX_STRIPES && rsz < (1u << 28)) rsz <<= 1u;
      ext.rows_stripe_sz = rsz;
      for (size_t off = 0; off < Lu.rows_len; off += rsz) {
        const size_t clen = Lu.rows_len - off < rsz ? (Lu.rows_len - off) : rsz;
        dc_v4_emit_stripe(rsrc + off, clen, out, &cursor, &ext, &st_idx);
      }
    }
    ext.n_rows_stripes = st_idx - ext.n_snap_stripes;
    ext.comp_rows_len = (uint64_t)(cursor - rows_start);
  }
  const size_t total_v4 = rows_off_v4 + dc_up((size_t)ext.comp_rows_len);
  if (total_v4 > cursor) memset(out + cursor, 0, total_v4 - cursor);
  h.version = DCACHE_VERSION_V4;
  h.flags |= DC_F_LZ4_SHUF;
  memset(out, 0, DC_ALIGN);
  memcpy(out, &h, sizeof h);
  memcpy(out + sizeof h, &ext, sizeof ext);
  memcpy(j->img.p, out, total_v4);
  j->img.len = total_v4;
  free(shuf), free(out);
}
typedef struct {
  const uint8_t *src;
  uint8_t *dst;
  uint32_t clen_word;
  size_t ulen;
} dc_v4_sjob;

typedef struct {
  const dc_v4_sjob *jobs;
  uint32_t i0, i1;
  int err;
} dc_v4_sworker;

static int dc_v4_exec_stripe(const dc_v4_sjob *j) {
  const uint32_t slen = j->clen_word & ~DC_V4_RAW_BIT;
  if (j->clen_word & DC_V4_RAW_BIT) {
    if ((size_t)slen != j->ulen) return -1;
    memcpy(j->dst, j->src, j->ulen);
    return 0;
  }
  return dc_lz4_decompress(j->src, (size_t)slen, j->dst, j->ulen);
}

#ifdef _WIN32
static DWORD WINAPI dc_v4_sworker_fn(LPVOID arg) {
  dc_v4_sworker *w = (dc_v4_sworker *)arg;
  for (uint32_t i = w->i0; i < w->i1; i++) {
    if (dc_v4_exec_stripe(&w->jobs[i]) != 0) { w->err = -1; break; }
  }
  return 0;
}
#else
static void *dc_v4_sworker_fn(void *arg) {
  dc_v4_sworker *w = (dc_v4_sworker *)arg;
  for (uint32_t i = w->i0; i < w->i1; i++) {
    if (dc_v4_exec_stripe(&w->jobs[i]) != 0) { w->err = -1; break; }
  }
  return NULL;
}
#endif

static int dc_v4_run_stripes(const dc_v4_sjob *jobs, uint32_t n_jobs) {
  if (n_jobs == 0u) return 0;
#ifdef _WIN32
  if (n_jobs >= 4u) {
    uint32_t nt = n_jobs < 4u ? n_jobs : 4u;
    dc_v4_sworker ws[4];
    HANDLE hs[3];
    uint32_t nh = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
      ws[t].jobs = jobs;
      ws[t].i0 = (n_jobs * t) / nt;
      ws[t].i1 = (n_jobs * (t + 1u)) / nt;
      ws[t].err = 0;
    }
    for (uint32_t t = 1u; t < nt; t++) {
      HANDLE h = CreateThread(NULL, 0, dc_v4_sworker_fn, &ws[t], 0, NULL);
      if (h) hs[nh++] = h;
      else {
        for (uint32_t i = ws[t].i0; i < ws[t].i1; i++)
          if (dc_v4_exec_stripe(&jobs[i]) != 0) { ws[t].err = -1; break; }
      }
    }
    for (uint32_t i = ws[0].i0; i < ws[0].i1; i++)
      if (dc_v4_exec_stripe(&jobs[i]) != 0) { ws[0].err = -1; break; }
    if (nh) {
      WaitForMultipleObjects(nh, hs, TRUE, INFINITE);
      for (uint32_t t = 0u; t < nh; t++) CloseHandle(hs[t]);
    }
    for (uint32_t t = 0u; t < nt; t++)
      if (ws[t].err) return -1;
    return 0;
  }
#else
  if (n_jobs >= 4u) {
    uint32_t nt = n_jobs < 4u ? n_jobs : 4u;
    dc_v4_sworker ws[4];
    pthread_t hs[3];
    uint8_t ok[4] = {0};
    for (uint32_t t = 0u; t < nt; t++) {
      ws[t].jobs = jobs;
      ws[t].i0 = (n_jobs * t) / nt;
      ws[t].i1 = (n_jobs * (t + 1u)) / nt;
      ws[t].err = 0;
    }
    for (uint32_t t = 1u; t < nt; t++) {
      if (pthread_create(&hs[t - 1u], NULL, dc_v4_sworker_fn, &ws[t]) == 0) ok[t] = 1u;
      else {
        for (uint32_t i = ws[t].i0; i < ws[t].i1; i++)
          if (dc_v4_exec_stripe(&jobs[i]) != 0) { ws[t].err = -1; break; }
      }
    }
    for (uint32_t i = ws[0].i0; i < ws[0].i1; i++)
      if (dc_v4_exec_stripe(&jobs[i]) != 0) { ws[0].err = -1; break; }
    for (uint32_t t = 1u; t < nt; t++)
      if (ok[t]) pthread_join(hs[t - 1u], NULL);
    for (uint32_t t = 0u; t < nt; t++)
      if (ws[t].err) return -1;
    return 0;
  }
#endif
  for (uint32_t i = 0u; i < n_jobs; i++)
    if (dc_v4_exec_stripe(&jobs[i]) != 0) return -1;
  return 0;
}

typedef struct {
  const uint8_t *src_lo, *src_hi;
  uint8_t *dst;
  uint32_t clen_lo, clen_hi;
  size_t half;
} dc_v4_shuf_job;

typedef struct {
  const dc_v4_shuf_job *jobs;
  uint32_t i0, i1;
  size_t stripe_sz;
  int err;
} dc_v4_shuf_worker;

static int dc_v4_exec_shuf_range(const dc_v4_shuf_job *jobs, uint32_t i0, uint32_t i1, size_t stripe_sz) {
  uint8_t *tmp = (uint8_t *)dc_alloc(stripe_sz);
  int err = 0;
  for (uint32_t i = i0; i < i1 && !err; i++) {
    const dc_v4_sjob j0 = {jobs[i].src_lo, tmp, jobs[i].clen_lo, jobs[i].half};
    const dc_v4_sjob j1 = {jobs[i].src_hi, tmp + jobs[i].half, jobs[i].clen_hi, jobs[i].half};
    if (dc_v4_exec_stripe(&j0) != 0 || dc_v4_exec_stripe(&j1) != 0) {
      err = -1;
      break;
    }
    dc_unshuf_f16(tmp, tmp + jobs[i].half, jobs[i].dst, jobs[i].half);
  }
  free(tmp);
  return err;
}

#ifdef _WIN32
static DWORD WINAPI dc_v4_shuf_worker_fn(LPVOID arg) {
  dc_v4_shuf_worker *w = (dc_v4_shuf_worker *)arg;
  w->err = dc_v4_exec_shuf_range(w->jobs, w->i0, w->i1, w->stripe_sz);
  return 0;
}
#else
static void *dc_v4_shuf_worker_fn(void *arg) {
  dc_v4_shuf_worker *w = (dc_v4_shuf_worker *)arg;
  w->err = dc_v4_exec_shuf_range(w->jobs, w->i0, w->i1, w->stripe_sz);
  return NULL;
}
#endif

/* Decompress v4 snap section into dst (Lu.snap_len bytes), unshuffling f16 bytes when snap_shuf == 1. */
static int dc_v4_unpack_snap(const dc_v4_ext *ext, const char *src, size_t snap_len, char *dst) {
  if (snap_len == 0u) return 0;
  const uint8_t *sp = (const uint8_t *)src;
  uint8_t *dp = (uint8_t *)dst;
  size_t soff = 0u;
  uint32_t si = 0u;
  if (ext->snap_shuf) {
    dc_v4_shuf_job sjobs[DC_V4_MAX_STRIPES / 2u];
    uint32_t nj = 0u;
    for (size_t off = 0; off < snap_len; off += ext->stripe_sz) {
      const size_t clen = snap_len - off < ext->stripe_sz ? (snap_len - off) : ext->stripe_sz;
      const size_t half = clen / 2u;
      if (si + 2u > ext->n_snap_stripes || nj >= DC_V4_MAX_STRIPES / 2u) return -1;
      const uint32_t w0 = ext->stripe_clen[si], w1 = ext->stripe_clen[si + 1u];
      const size_t s0 = (size_t)(w0 & ~DC_V4_RAW_BIT), s1 = (size_t)(w1 & ~DC_V4_RAW_BIT);
      sjobs[nj++] = (dc_v4_shuf_job){sp + soff, sp + soff + s0, dp + off, w0, w1, half};
      soff += s0 + s1;
      si += 2u;
    }
    if (soff != (size_t)ext->comp_snap_len) return -1;
#ifdef _WIN32
    if (nj >= 2u) {
      uint32_t nt = nj < 4u ? nj : 4u;
      dc_v4_shuf_worker ws[4];
      HANDLE hs[3];
      uint32_t nh = 0u;
      for (uint32_t t = 0u; t < nt; t++) {
        ws[t].jobs = sjobs;
        ws[t].i0 = (nj * t) / nt;
        ws[t].i1 = (nj * (t + 1u)) / nt;
        ws[t].stripe_sz = ext->stripe_sz;
        ws[t].err = 0;
      }
      for (uint32_t t = 1u; t < nt; t++) {
        HANDLE h = CreateThread(NULL, 0, dc_v4_shuf_worker_fn, &ws[t], 0, NULL);
        if (h) hs[nh++] = h;
        else ws[t].err = dc_v4_exec_shuf_range(sjobs, ws[t].i0, ws[t].i1, ext->stripe_sz);
      }
      ws[0].err = dc_v4_exec_shuf_range(sjobs, ws[0].i0, ws[0].i1, ext->stripe_sz);
      if (nh) {
        WaitForMultipleObjects(nh, hs, TRUE, INFINITE);
        for (uint32_t t = 0u; t < nh; t++) CloseHandle(hs[t]);
      }
      for (uint32_t t = 0u; t < nt; t++)
        if (ws[t].err) return -1;
      return 0;
    }
#else
    if (nj >= 2u) {
      uint32_t nt = nj < 4u ? nj : 4u;
      dc_v4_shuf_worker ws[4];
      pthread_t hs[3];
      uint8_t ok[4] = {0};
      for (uint32_t t = 0u; t < nt; t++) {
        ws[t].jobs = sjobs;
        ws[t].i0 = (nj * t) / nt;
        ws[t].i1 = (nj * (t + 1u)) / nt;
        ws[t].stripe_sz = ext->stripe_sz;
        ws[t].err = 0;
      }
      for (uint32_t t = 1u; t < nt; t++) {
        if (pthread_create(&hs[t - 1u], NULL, dc_v4_shuf_worker_fn, &ws[t]) == 0) ok[t] = 1u;
        else ws[t].err = dc_v4_exec_shuf_range(sjobs, ws[t].i0, ws[t].i1, ext->stripe_sz);
      }
      ws[0].err = dc_v4_exec_shuf_range(sjobs, ws[0].i0, ws[0].i1, ext->stripe_sz);
      for (uint32_t t = 1u; t < nt; t++)
        if (ok[t]) pthread_join(hs[t - 1u], NULL);
      for (uint32_t t = 0u; t < nt; t++)
        if (ws[t].err) return -1;
      return 0;
    }
#endif
    return dc_v4_exec_shuf_range(sjobs, 0u, nj, ext->stripe_sz);
  }
  dc_v4_sjob jobs[DC_V4_MAX_STRIPES];
  uint32_t nj = 0u;
  for (size_t off = 0; off < snap_len; off += ext->stripe_sz) {
    const size_t clen = snap_len - off < ext->stripe_sz ? (snap_len - off) : ext->stripe_sz;
    if (si >= ext->n_snap_stripes || nj >= DC_V4_MAX_STRIPES) return -1;
    const uint32_t w = ext->stripe_clen[si++];
    jobs[nj++] = (dc_v4_sjob){sp + soff, dp + off, w, clen};
    soff += (size_t)(w & ~DC_V4_RAW_BIT);
  }
  if (soff != (size_t)ext->comp_snap_len) return -1;
  return dc_v4_run_stripes(jobs, nj);
}
/* Decompress v4 rows section into dst_shuf (n_rows * d->rowb bytes, per-slice shuffled if rows_fmt <= 1). */
static int dc_v4_unpack_rows(const dcache *d, const dc_v4_ext *ext, const char *src, uint32_t n_rows, char *dst_shuf,
                             int *is_shuffled) {
  const size_t rows_len = (size_t)n_rows * d->rowb;
  if (rows_len == 0u) {
    *is_shuffled = 0;
    return 0;
  }
  const uint8_t *sp = (const uint8_t *)src;
  uint8_t *dp = (uint8_t *)dst_shuf;
  size_t soff = 0u;
  uint32_t si = ext->n_snap_stripes;
  const uint32_t send = ext->n_snap_stripes + ext->n_rows_stripes;
  dc_v4_sjob jobs[DC_V4_MAX_STRIPES];
  uint32_t nj = 0u;
  if (ext->rows_fmt == 0u || ext->rows_fmt == 1u) {
    const size_t glen = (size_t)n_rows * d->glob_slice_rowb;
    const size_t dlen = (size_t)n_rows * d->ds_slice_rowb;
    for (uint32_t s = 0; s < d->n_glob_slices; s++, dp += glen) {
      if (si + 2u > send || nj + 2u > DC_V4_MAX_STRIPES) return -1;
      const uint32_t w0 = ext->stripe_clen[si], w1 = ext->stripe_clen[si + 1u];
      const size_t s0 = (size_t)(w0 & ~DC_V4_RAW_BIT), s1 = (size_t)(w1 & ~DC_V4_RAW_BIT);
      if (ext->rows_fmt == 1u) {
        const size_t n_rec = glen / 72u;
        jobs[nj++] = (dc_v4_sjob){sp + soff, dp, w0, n_rec * 64u};
        jobs[nj++] = (dc_v4_sjob){sp + soff + s0, dp + n_rec * 64u, w1, n_rec * 8u};
      } else {
        const size_t half = glen / 2u;
        jobs[nj++] = (dc_v4_sjob){sp + soff, dp, w0, half};
        jobs[nj++] = (dc_v4_sjob){sp + soff + s0, dp + half, w1, half};
      }
      soff += s0 + s1;
      si += 2u;
    }
    for (uint32_t s = 0; s < d->n_ds_slices; s++, dp += dlen) {
      if (si + 2u > send || nj + 2u > DC_V4_MAX_STRIPES) return -1;
      const uint32_t w0 = ext->stripe_clen[si], w1 = ext->stripe_clen[si + 1u];
      const size_t s0 = (size_t)(w0 & ~DC_V4_RAW_BIT), s1 = (size_t)(w1 & ~DC_V4_RAW_BIT);
      const size_t half = dlen / 2u;
      jobs[nj++] = (dc_v4_sjob){sp + soff, dp, w0, half};
      jobs[nj++] = (dc_v4_sjob){sp + soff + s0, dp + half, w1, half};
      soff += s0 + s1;
      si += 2u;
    }
    *is_shuffled = 1;
  } else {
    for (size_t off = 0; off < rows_len; off += ext->rows_stripe_sz) {
      const size_t clen = rows_len - off < ext->rows_stripe_sz ? (rows_len - off) : ext->rows_stripe_sz;
      if (si >= send || nj >= DC_V4_MAX_STRIPES) return -1;
      const uint32_t w = ext->stripe_clen[si++];
      jobs[nj++] = (dc_v4_sjob){sp + soff, dp + off, w, clen};
      soff += (size_t)(w & ~DC_V4_RAW_BIT);
    }
    *is_shuffled = 0;
  }
  if (si != send || soff != (size_t)ext->comp_rows_len) return -1;
  return dc_v4_run_stripes(jobs, nj);
}
/* CPU fallback unshuffle for v4 rows (exact inverse of dc_v4_pack_job; used when b->kv_io_unshuf is NULL or returns 0). */
static void dc_v4_cpu_unshuf_rows(const dcache *d, uint32_t rows_fmt, const char *src_shuf, char *dst_raw, uint32_t n_rows) {
  const uint8_t *sp = (const uint8_t *)src_shuf;
  uint8_t *dp = (uint8_t *)dst_raw;
  const size_t glen = (size_t)n_rows * d->glob_slice_rowb;
  const size_t dlen = (size_t)n_rows * d->ds_slice_rowb;
  for (uint32_t s = 0; s < d->n_glob_slices; s++, sp += glen, dp += glen) {
    if (rows_fmt == 1u) {
      const size_t n_rec = glen / 72u;
      dc_unshuf_q4(sp, sp + n_rec * 64u, sp + n_rec * 68u, dp, n_rec);
    } else {
      const size_t half = glen / 2u;
      dc_unshuf_f16(sp, sp + half, dp, half);
    }
  }
  for (uint32_t s = 0; s < d->n_ds_slices; s++, sp += dlen, dp += dlen) {
    const size_t half = dlen / 2u;
    dc_unshuf_f16(sp, sp + half, dp, half);
  }
}

/* the f32 state of the snapshot in img (laid out for f32) as int16 with a scale (absmax / 32767) per 128 values, in place;
 * the rest of the snapshot and the rows move down, img.len shrinks to the layout with flag 1 */
static void dc_pack16(const dcache *d, dc_job *j) {
  dc_lay L32, L16;
  dc_layout(d, 'e', j->pos, 0, &L32), dc_layout(d, 'e', j->pos, DC_F_STATE16, &L16);
  char *s = j->img.p + L32.snap_off;
  const size_t n = d->f32b / 4, ns = n / 128;
  float *x = (float *)s, *sc = dc_alloc(ns * 4);
  int16_t *q = (int16_t *)s; /* q[128 b ..] is written over x[64 b ..] of a block already read */
  for (size_t b = 0; b < ns; b++) {
    float t[128], amax = 0.0f;
    memcpy(t, x + b * 128, sizeof t);
    for (int i = 0; i < 128; i++) amax = fmaxf(amax, fabsf(t[i]));
    const float scale = amax > 0.0f && isfinite(amax) ? amax / 32767.0f : 0.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int i = 0; i < 128; i++) {
      float v = roundf(t[i] * inv);
      v = v > 32767.0f ? 32767.0f : v < -32767.0f ? -32767.0f : v == v ? v : 0.0f;
      q[b * 128 + (size_t)i] = (int16_t)v;
    }
    sc[b] = scale;
  }
  memcpy(s + n * 2, sc, ns * 4);
  free(sc);
  memmove(s + n * 2 + ns * 4, s + d->f32b, d->snapb - d->f32b);
  char *img = j->img.p;
  memset(img + L16.snap_off + n * 2 + ns * 4 + (d->snapb - d->f32b), 0,
         L16.rows_off - (L16.snap_off + n * 2 + ns * 4 + (d->snapb - d->f32b)));
  if (L32.rows_len) memmove(img + L16.rows_off, img + L32.rows_off, L32.rows_len);
  memset(img + L16.rows_off + L16.rows_len, 0, L16.total - L16.rows_off - L16.rows_len);
  j->img.len = L16.total;
}
/* the snapshot stored with flag 1 (src) back to the f32 form (dst, d->snapb bytes) */
static void dc_unpack16(const dcache *d, const char *src, char *dst) {
  const size_t n = d->f32b / 4, ns = n / 128;
  const int16_t *q = (const int16_t *)src;
  const float *sc = (const float *)(src + n * 2);
  float *x = (float *)dst;
  for (size_t b = 0; b < ns; b++)
    for (size_t i = 0; i < 128; i++) x[b * 128 + i] = (float)q[b * 128 + i] * sc[b];
  memcpy(dst + d->f32b, src + n * 2 + ns * 4, d->snapb - d->f32b);
}

/* ---- reading and writing files ---- */
typedef struct { /* reads of one file into a buffer, several chunks in flight */
  int ok;
#ifdef _WIN32
  HANDLE h;
  OVERLAPPED *ov;
  size_t len, chunk, io_bytes;
  uint32_t nch, issued, io_rem;
  uint8_t used_ioring, io_err, pooled_ev;
#else
  pthread_t th;
  char *path_copy, *dst;
  size_t len, chunk;
  int async, ioring_req;
#endif
} dc_rd;
#ifdef _WIN32
static void dc_ioring_init(dcache *d) {
  HMODULE dll = GetModuleHandleA("kernelbase.dll");
  int owned = 0;
  if (!dll) {
    dll = LoadLibraryA("kernelbase.dll");
    owned = dll != NULL;
  }
  if (!dll) return;
  FARPROC p_cr = GetProcAddress(dll, "CreateIoRing");
  FARPROC p_rd = GetProcAddress(dll, "BuildIoRingReadFile");
  FARPROC p_sb = GetProcAddress(dll, "SubmitIoRing");
  FARPROC p_pp = GetProcAddress(dll, "PopIoRingCompletion");
  FARPROC p_cl = GetProcAddress(dll, "CloseIoRing");
  if (!p_cr || !p_rd || !p_sb || !p_pp || !p_cl) {
    if (owned) FreeLibrary(dll);
    return;
  }
  memcpy(&d->io_create, &p_cr, sizeof p_cr);
  memcpy(&d->io_read, &p_rd, sizeof p_rd);
  memcpy(&d->io_submit, &p_sb, sizeof p_sb);
  memcpy(&d->io_pop, &p_pp, sizeof p_pp);
  memcpy(&d->io_close, &p_cl, sizeof p_cl);
  dc_ioring_cflags fl = {0u, 0u};
  void *ring = NULL;
  HRESULT hr = d->io_create(300u, fl, 256u, 512u, &ring); /* IORING_VERSION_3 */
  if (hr < 0 || !ring) hr = d->io_create(1u, fl, 256u, 512u, &ring); /* IORING_VERSION_1 fallback */
  if (hr < 0 || !ring) {
    if (owned) FreeLibrary(dll);
    return;
  }
  d->io_dll = dll;
  d->io_dll_owned = owned;
  d->ioring = ring;
}
static HANDLE dc_ev_get(dcache *d) {
  if (d->ev_pool_n > 0u) {
    HANDLE h = d->ev_pool[--d->ev_pool_n];
    ResetEvent(h);
    return h;
  }
  return CreateEventA(NULL, TRUE, FALSE, NULL);
}
static void dc_ev_put(dcache *d, HANDLE h) {
  if (!h) return;
  if (d->ev_pool_n < 64u) d->ev_pool[d->ev_pool_n++] = h;
  else CloseHandle(h);
}
static void dc_rd_start(dcache *d, dc_rd *r, const char *path, char *dst, size_t len) {
  memset(r, 0, sizeof *r);
  const DWORD sh = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  r->h = CreateFileA(path, GENERIC_READ, sh, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | (d->direct ? FILE_FLAG_NO_BUFFERING : 0), NULL);
  if (r->h == INVALID_HANDLE_VALUE && d->direct)
    r->h = CreateFileA(path, GENERIC_READ, sh, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
  if (r->h == INVALID_HANDLE_VALUE) {
    r->h = NULL;
    return;
  }
  r->len = len, r->chunk = d->chunk, r->nch = (uint32_t)((len + d->chunk - 1) / d->chunk), r->ok = 1;
  if (d->ioring && r->nch > 0u && d->ioring_inflight + r->nch <= 240u) {
    dc_ioring_href href;
    memset(&href, 0, sizeof href);
    href.Kind = 0u; /* IORING_REF_RAW */
    href.Handle.Handle = r->h;
    uint32_t qd = 0u;
    for (; qd < r->nch; qd++) {
      const size_t off = (size_t)qd * r->chunk;
      const size_t c = len - off < r->chunk ? (len - off) : r->chunk;
      dc_ioring_bref bref;
      memset(&bref, 0, sizeof bref);
      bref.Kind = 0u; /* IORING_REF_RAW */
      bref.Buffer.Address = dst + off;
      if (d->io_read(d->ioring, href, bref, (uint32_t)c, (uint64_t)off, (uintptr_t)r, 0u) < 0) break;
    }
    if (qd > 0u) {
      uint32_t sub = 0u;
      const HRESULT shr = d->io_submit(d->ioring, 0u, 0u, &sub);
      r->used_ioring = 1u;
      r->issued = qd;
      if (shr < 0) {
        r->io_err = 1u;
        r->io_rem = sub <= qd ? sub : 0u;
      } else {
        r->io_rem = qd;
        if (qd < r->nch) r->io_err = 1u;
      }
      d->ioring_inflight += r->io_rem;
      return;
    }
  }
  r->pooled_ev = d->ioring_req;
  r->ov = calloc(r->nch ? r->nch : 1, sizeof *r->ov);
  if (!r->ov) ie_die("disk cache: out of memory");
  for (; r->issued < r->nch; r->issued++) {
    OVERLAPPED *o = &r->ov[r->issued];
    const size_t off = (size_t)r->issued * r->chunk, c = len - off < r->chunk ? len - off : r->chunk;
    o->hEvent = r->pooled_ev ? dc_ev_get(d) : CreateEventA(NULL, TRUE, FALSE, NULL);
    o->Offset = (DWORD)(off & 0xffffffffu), o->OffsetHigh = (DWORD)((uint64_t)off >> 32);
    if (!o->hEvent || (!ReadFile(r->h, dst + off, (DWORD)c, NULL, o) && GetLastError() != ERROR_IO_PENDING)) {
      r->ok = 0;
      break;
    }
  }
}
/* wait for all the chunks, close the file: 1 if every byte arrived */
static int dc_rd_wait(dcache *d, dc_rd *r) {
  if (!r->h) return 0;
  if (r->used_ioring) {
    while (r->io_rem > 0u) {
      dc_ioring_cqe cqe;
      if (d->io_pop(d->ioring, &cqe) == S_OK) {
        if (d->ioring_inflight > 0u) d->ioring_inflight--;
        dc_rd *o = (dc_rd *)cqe.UserData;
        if (o) {
          if (cqe.ResultCode < 0) o->io_err = 1u;
          else o->io_bytes += (size_t)cqe.Information;
          if (o->io_rem > 0u) o->io_rem--;
        }
      } else {
        if (d->io_submit(d->ioring, 1u, INFINITE, NULL) < 0) {
          d->ioring_inflight = d->ioring_inflight > r->io_rem ? (d->ioring_inflight - r->io_rem) : 0u;
          r->io_err = 1u;
          break;
        }
      }
    }
    r->ok = !r->io_err && r->issued == r->nch && r->io_bytes == r->len;
    CloseHandle(r->h);
    r->h = NULL;
    return r->ok;
  }
  for (uint32_t i = 0; i < r->nch; i++) {
    if (i < r->issued) {
      DWORD got = 0;
      const size_t off = (size_t)i * r->chunk, c = r->len - off < r->chunk ? r->len - off : r->chunk;
      if (!GetOverlappedResult(r->h, &r->ov[i], &got, TRUE) || got != c) r->ok = 0;
    }
    if (r->ov[i].hEvent) {
      if (r->pooled_ev) dc_ev_put(d, r->ov[i].hEvent);
      else CloseHandle(r->ov[i].hEvent);
    }
  }
  r->ok = r->ok && r->issued == r->nch;
  free(r->ov), CloseHandle(r->h);
  r->h = NULL;
  return r->ok;
}
#else
static int dc_rd_sync(int ioring_req, size_t chunk, const char *path, char *dst, size_t len) {
  if (ioring_req) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    size_t got = 0u;
    int ok = 1;
    while (got < len) {
      const size_t want = len - got < chunk ? (len - got) : chunk;
      const ssize_t n = pread(fd, dst + got, want, (off_t)got);
      if (n <= 0) { ok = 0; break; }
      got += (size_t)n;
    }
    close(fd);
    return ok && got == len;
  }
  FILE *fp = fopen(path, "rb");
  int ok = fp && fread(dst, 1, len, fp) == len;
  if (fp) fclose(fp);
  return ok;
}
static void *dc_rd_worker(void *arg) {
  dc_rd *r = (dc_rd *)arg;
  r->ok = dc_rd_sync(r->ioring_req, r->chunk, r->path_copy, r->dst, r->len);
  return NULL;
}
static void dc_rd_start(dcache *d, dc_rd *r, const char *path, char *dst, size_t len) {
  memset(r, 0, sizeof *r);
  if (d->ioring_req && len >= 65536u) {
    r->path_copy = strdup(path);
    if (r->path_copy) {
      r->dst = dst;
      r->len = len;
      r->chunk = d->chunk;
      r->ioring_req = d->ioring_req;
      if (pthread_create(&r->th, NULL, dc_rd_worker, r) == 0) {
        r->async = 1;
        return;
      }
      free(r->path_copy);
      r->path_copy = NULL;
    }
  }
  r->ok = dc_rd_sync(d->ioring_req, d->chunk, path, dst, len);
}
static int dc_rd_wait(dcache *d, dc_rd *r) {
  (void)d;
  if (r->async) {
    pthread_join(r->th, NULL);
    free(r->path_copy);
    r->path_copy = NULL;
    r->async = 0;
  }
  return r->ok;
}
#endif
/* write len bytes (a multiple of 4096) of src to path */
static int dc_write(const dcache *d, const char *path, const char *src, size_t len) {
#ifdef _WIN32
  HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | (d->direct ? FILE_FLAG_NO_BUFFERING : 0), NULL);
  if (h == INVALID_HANDLE_VALUE) return 0;
  LARGE_INTEGER li;
  li.QuadPart = (LONGLONG)len; /* the size first: the file system allocates once */
  int ok = SetFilePointerEx(h, li, NULL, FILE_BEGIN) && SetEndOfFile(h);
  li.QuadPart = 0;
  ok = ok && SetFilePointerEx(h, li, NULL, FILE_BEGIN);
  for (size_t o = 0; ok && o < len;) {
    const DWORD c = (DWORD)(len - o < (8u << 20) ? len - o : (8u << 20));
    DWORD w = 0;
    ok = WriteFile(h, src + o, c, &w, NULL) && w == c;
    o += c;
  }
  return CloseHandle(h) && ok;
#else
  (void)d;
  FILE *fp = fopen(path, "wb");
  int ok = fp && fwrite(src, 1, len, fp) == len;
  if (fp) ok = (fclose(fp) == 0) && ok;
  return ok;
#endif
}
/* count a load in the file's header */
static void dc_hit_write(const char *path, uint32_t hits) {
  FILE *fp = fopen(path, "r+b");
  if (!fp) return;
  if (fseek(fp, (long)offsetof(dc_head, hits), SEEK_SET) == 0) fwrite(&hits, 4, 1, fp);
  fclose(fp);
}

/* delete the blocks no checkpoint needs, then, while over the limit, the least useful file (another sig's, then a
 * checkpoint not loaded since it was written and not at a split or a mark, then the others; least recently used first)
 * and its blocks if no other needs them. Pending and busy files stay. (Locked.) */
static void dc_trim(dcache *d) {
  while (d->bytes > d->limit) {
    if (d->k_ht_dirty) dc_ht_rebuild(d);
    uint8_t *need = calloc(d->n ? d->n : 1, 1);
    uint64_t *ch = dc_alloc((size_t)d->max_nb * 8);
    if (!need) ie_die("disk cache: out of memory");
    for (uint32_t i = 0; i < d->n; i++) {
      if (d->f[i].type != 'e') continue;
      const uint32_t nb = d->f[i].pos / d->block;
      if (nb > 0u && d->f[i].blk_hash && d->f[i].blk_nb == nb) {
        for (uint32_t k = 0; k < nb; k++) {
          const int j = dc_find(d, 'k', d->f[i].blk_hash[k]);
          if (j >= 0) need[j] = 1;
        }
      } else {
        dc_chain(d, d->f[i].tok, nb, ch);
        for (uint32_t k = 0; k < nb; k++) {
          const int j = dc_find(d, 'k', ch[k]);
          if (j >= 0) need[j] = 1;
        }
      }
    }
    for (uint32_t i = d->n; i-- > 0;) /* from the end: dc_remove moves the last file (one already seen) to i */
      if (d->f[i].type == 'k' && !need[i] && !d->f[i].pending && !d->f[i].busy) dc_remove(d, i);
    free(need), free(ch);
    if (d->bytes <= d->limit) break;
    int v = -1, vr = 3;
    for (uint32_t i = 0; i < d->n; i++) {
      const dc_file *f = &d->f[i];
      if (f->type == 'k' || f->pending || f->busy) continue;
      const int rank = f->type == 'x' ? 0 : f->kind == GEN_CK_PREFIX ? 3 : f->hits || ck_rank(f->kind) == 2 ? 2 : 1;
      if (v < 0 || rank < vr || (rank == vr && f->used < d->f[v].used)) v = (int)i, vr = rank;
    }
    if (v < 0) break;
    dc_remove(d, (uint32_t)v);
  }
  if (d->k_ht_dirty) dc_ht_rebuild(d);
}

static double dc_env(const char *name, double def) {
  const char *e = getenv(name);
  return e && *e ? atof(e) : def;
}
int gen_disk_open(gen_ctx *c, const char *dir, const char *sig, double limit_gb, void (*lock)(int on)) {
  backend *b = c->b;
  if (!b->snap || !b->snap_io || !b->kv_io || !b->kv_rowb || c->g->df_feat >= 0 || c->g->n_ctx > (1u << 27))
    return 0;
  const double ram_l2_gb = dc_ram_cache_gb();
  const int ram_only = (!dir || !dir[0]);
  if (ram_only && ram_l2_gb <= 0.0) return 0;
  const size_t snapb = b->snap_io(b, 0, 1, NULL, 0);
  if (snapb == SIZE_MAX) return 0;
  dcache *d = calloc(1, sizeof *d);
  if (!d) ie_die("disk cache: out of memory");
  const char *eb = getenv("IE_DISK_BLOCK"), *em = getenv("IE_DISK_MIN");
  d->block = eb && atoi(eb) >= 16 ? (uint32_t)atoi(eb) : 1024u, d->min = em && atoi(em) > 0 ? (uint32_t)atoi(em) : 1024u;
  DIR *dd = NULL;
  if (!ram_only) {
    snprintf(d->dir, sizeof d->dir, "%s", dir);
    dc_mkdir(dir);
    dd = opendir(dir);
    if (!dd) {
      fprintf(stderr, "disk cache: cannot open the directory %s: off\n", dir);
      free(d);
      return 0;
    }
  }
  d->b = b, d->rowb = b->kv_rowb, d->snapb = snapb, d->max_nb = c->g->n_ctx / d->block + 1u, d->lock = lock;
  d->f32b = b->snap_f32b <= snapb && b->snap_f32b % 512u == 0 ? b->snap_f32b : 0;
  if (d->f32b) d->snap16b = snapb - d->f32b + d->f32b / 2u + d->f32b / 128u;
  d->state16 = d->f32b && dc_env("IE_DISK_STATE16", 0) == 1.0;
  d->lz4_on = (uint8_t)dc_lz4_on();
  d->ioring_req = (uint8_t)dc_ioring_on();
  /* Compute exact KV slice layout matching gpu_kv_io() for v4 per-slice shuffle/unshuffle. */
  {
    uint32_t ng = 0u;
    for (uint32_t i = 0; i < c->m->n_kvl; i++)
      if (c->g->kv_len[i] >= c->g->n_ctx) ng++;
    d->n_glob_slices = 2u * ng;
    d->is_q4_glob = (uint8_t)(b->kv_fmt_tag != 0u && c->m->arch == ARCH_INKLING2 && c->m->hd == 128u);
    d->glob_slice_rowb = d->is_q4_glob ? ((size_t)c->m->n_kv * 72u) : ((size_t)c->m->n_kv * c->m->hd * 2u);
    const size_t main_b = (size_t)d->n_glob_slices * d->glob_slice_rowb;
    if (d->n_glob_slices > 0u && main_b == d->rowb) {
      d->n_ds_slices = 0u;
      d->ds_slice_rowb = 0u;
      d->slices_valid = 1u;
    } else if (d->n_glob_slices > 0u && main_b < d->rowb && c->m->ds && c->m->ds->n_layer > 0u &&
               c->m->ds->n_kv > 0u && c->m->ds->hd > 0u) {
      const size_t drb = (size_t)c->m->ds->n_kv * c->m->ds->hd * 2u;
      const size_t rem = d->rowb - main_b;
      if (drb > 0u && (rem % (2u * drb)) == 0u && rem <= (size_t)c->m->ds->n_layer * 2u * drb) {
        d->ds_slice_rowb = drb;
        d->n_ds_slices = (uint32_t)(rem / drb);
        d->slices_valid = 1u;
      }
    }
  }
  if (ram_l2_gb > 0.0) {
    uint64_t req = (uint64_t)(ram_l2_gb * 1e9);
    const uint64_t reserve = 8ull << 30;
    const uint64_t avail = dc_os_avail_ram_bytes();
    if (avail > 0ull) {
      const uint64_t safe = avail > reserve ? ((avail - reserve) / 2ull) : 0ull;
      if (req > safe) req = safe;
    }
    d->ram_l2_on = 1u;
    d->ram_reserve = reserve;
    d->ram_limit = req;
  } else {
    d->ram_limit = (uint64_t)(dc_env("IE_DISK_RAM_GB", 8.0) * 1e9);
  }
  d->pinned_limit = (uint64_t)(dc_env("IE_DISK_PINNED_GB", 4.0) * 1e9);
  d->queue_limit = (uint64_t)(fmax(0.125, fmin(4.0, dc_env("IE_DISK_QUEUE_GB", 4.0))) * DC_QUEUE_MAX / 4.0);
  d->direct = dc_env("IE_DISK_DIRECT", 1.0) != 0.0;
  const double def_chunk_mb = d->ioring_req ? 16.0 : 8.0;
  const double def_ahead = d->ioring_req ? 8.0 : 4.0;
  const double cmb = dc_env("IE_DISK_CHUNK_MB", def_chunk_mb);
  const double ah = dc_env("IE_DISK_AHEAD", def_ahead);
  d->chunk = (size_t)(cmb >= 1.0 ? cmb : def_chunk_mb) << 20;
  d->ahead = (uint32_t)(ah >= 1.0 ? ah : def_ahead);
  d->limit = limit_gb > 0 ? (uint64_t)(limit_gb * 1e9) : UINT64_MAX; /* 0: no limit */
  const uint64_t shape[5] = {DCACHE_VERSION, d->block, d->rowb, d->snapb, c->m->n_kvl};
  d->sig = fnv64(fnv64(0xcbf29ce484222325ull, sig, strlen(sig)), shape, sizeof shape);
  if (b->kv_fmt_tag) {
    const uint64_t tag = (uint64_t)b->kv_fmt_tag;
    d->sig = fnv64(d->sig, &tag, sizeof tag);
  }
#ifdef _WIN32
  if (d->ioring_req) dc_ioring_init(d);
#endif
  uint64_t other = 0;
  dc_lay Lk;
  dc_layout(d, 'k', 0, 0, &Lk);
  if (dd) {
    struct dirent *de;
    while ((de = readdir(dd))) {
      const char *nm = de->d_name;
      const size_t ln = strlen(nm);
      char path[1200];
      snprintf(path, sizeof path, "%s/%s", dir, nm);
      if (ln > 8 && !strcmp(nm + ln - 8, ".iec.tmp")) { /* a write the server did not finish */
        remove(path);
        continue;
      }
      if (ln < 4 || strcmp(nm + ln - 4, ".iec")) continue;
      struct stat sb;
      if (stat(path, &sb)) continue;
      uint64_t fs, fh;
      char ft = 0;
      dc_file *f = dc_add(d);
      f->bytes = (uint64_t)sb.st_size, f->used = (int64_t)sb.st_mtime * 1000000;
      d->bytes += f->bytes;
      if (ln == 39 && sscanf(nm, "%16" SCNx64 "-%c-%16" SCNx64 ".iec", &fs, &ft, &fh) == 3 && fs == d->sig &&
          (ft == 'e' || ft == 'k')) {
        f->type = ft, f->hash = fh;
        if (ft == 'k') {
          if (f->bytes == Lk.total) continue; /* valid v3 raw block (0 fopen overhead) */
          FILE *fp = fopen(path, "rb");
          dc_head h;
          dc_v4_ext ext;
          int ok = fp && fread(&h, sizeof h, 1, fp) == 1 && fread(&ext, sizeof ext, 1, fp) == 1 &&
                   h.magic == 0x4B435049u && h.version == DCACHE_VERSION_V4 && h.sig == d->sig && h.hash == fh &&
                   h.rowb == d->rowb && h.snapb == d->snapb && h.block == d->block &&
                   dc_v4_validate(d, 'k', h.pos, &h, &ext, (size_t)f->bytes, NULL);
          if (fp) fclose(fp);
          if (!ok) dc_remove(d, d->n - 1); /* damaged */
          continue;
        }
        /* a checkpoint: its header and tokens (matched against each prompt); accepts both v3 and v4 */
        FILE *fp = fopen(path, "rb");
        dc_head h;
        int ok = fp && fread(&h, sizeof h, 1, fp) == 1 && h.magic == 0x45435049u &&
                 (h.version == DCACHE_VERSION || h.version == DCACHE_VERSION_V4) && h.sig == d->sig &&
                 h.hash == fh && h.rowb == d->rowb && h.snapb == d->snapb && h.block == d->block && h.pos && h.pos <= c->g->n_ctx &&
                 (!(h.flags & DC_F_STATE16) || d->snap16b);
        if (ok) {
          dc_lay L;
          dc_layout(d, 'e', h.pos, h.flags & DC_F_STATE16, &L);
          if (h.version == DCACHE_VERSION) {
            ok = !(h.flags & ~DC_F_STATE16) && L.total == f->bytes;
          } else {
            dc_v4_ext ext;
            ok = fread(&ext, sizeof ext, 1, fp) == 1 && dc_v4_validate(d, 'e', h.pos, &h, &ext, (size_t)f->bytes, NULL);
          }
          if (ok) {
            f->tok = malloc((size_t)h.pos * 4);
            ok = f->tok && fseek(fp, (long)L.tok_off, SEEK_SET) == 0 && fread(f->tok, 4, h.pos, fp) == h.pos &&
                 dc_ehash(d, f->tok, h.pos) == fh;
            f->pos = h.pos, f->kind = h.kind, f->has_h = h.has_h, f->hits = h.hits, f->flags = h.flags;
            if (ok) {
              const uint32_t fnb = h.pos / d->block;
              if (fnb > 0u) {
                f->blk_hash = dc_alloc((size_t)fnb * 8u);
                dc_chain(d, f->tok, fnb, f->blk_hash);
                f->blk_nb = fnb;
              }
            }
          }
        }
        if (fp) fclose(fp);
        if (!ok) dc_remove(d, d->n - 1); /* damaged */
        continue;
      }
      f->type = 'x', f->name = dc_alloc(ln + 1), other += f->bytes;
      memcpy(f->name, nm, ln + 1);
    }
    closedir(dd);
  }
  dc_ht_rebuild(d);
  uint32_t ne = 0, nk = 0;
  for (uint32_t i = 0; i < d->n; i++) ne += d->f[i].type == 'e', nk += d->f[i].type == 'k';
  fprintf(stderr, "disk cache: %s: %u checkpoints and %u blocks of %u positions (%.1f GB; %.1f GB of other models), limit %.0f GB; RAM tier %.1f GB%s, pinned %.1f GB, %s reads%s%s\n",
          ram_only ? "(ram-only)" : dir, ne, nk, d->block, (d->bytes - other) / 1e9, other / 1e9, d->limit / 1e9,
          d->ram_limit / 1e9, d->ram_l2_on ? " (L2-guarded)" : "", d->pinned_limit / 1e9,
          d->direct ? "unbuffered" : "buffered", d->state16 ? ", state as int16" : "",
          d->lz4_on ? ", v4-lz4" : "");
  c->dc = d;
  dc_trim(d);
  if ((d->ioring_req || dc_stream_on()) && b->host_alloc && Lk.total > 0) {
    const size_t kcap = dc_cap(Lk.total);
    const size_t pool_budget = d->ioring_req ? ((size_t)64u << 20) : ((size_t)4u * kcap);
    size_t pre_bytes = 0u;
    uint32_t pre_max = d->ioring_req ? 16u : (d->ahead + 1u > 4u ? 4u : d->ahead + 1u);
    for (uint32_t p = 0; p < pre_max && pre_bytes + kcap <= pool_budget && d->pinned + kcap <= d->pinned_limit; p++) {
      dc_mem pm = {0};
      pm.p = b->host_alloc(b, kcap);
      if (!pm.p) break;
      pm.cap = kcap, pm.pinned = 1;
      d->pinned += kcap;
      pre_bytes += kcap;
      dc_put_l(d, pm);
    }
  }
  return 1;
}

static void dc_queue(dc_job **head, dc_job **tail, char type, uint64_t hash, dc_mem m, uint32_t pos, int pack, int lz4) {
  dc_job *j = calloc(1, sizeof *j);
  if (!j) ie_die("disk cache: out of memory");
  j->type = type, j->hash = hash, j->img = m, j->pos = pos, j->pack = (uint8_t)pack, j->lz4 = (uint8_t)lz4, j->qb = m.len;
  if (*tail) (*tail)->next = j;
  else *head = j;
  *tail = j;
}
/* the header page, the tokens and the zero padding of a file image (the snapshot and rows are written by the caller) */
static void dc_fill(char *img, const dc_head *h, const uint32_t *toks, const dc_lay *L) {
  memset(img, 0, L->tok_off);
  memcpy(img, h, sizeof *h);
  memcpy(img + L->tok_off, toks, L->tok_len);
  memset(img + L->tok_off + L->tok_len, 0, L->snap_off - L->tok_off - L->tok_len);
  memset(img + L->snap_off + L->snap_len, 0, L->rows_off - L->snap_off - L->snap_len);
  memset(img + L->rows_off + L->rows_len, 0, L->total - L->rows_off - L->rows_len);
}
/* queue checkpoint i (its tokens are kv_toks[0 .. pos)): the blocks not on disk, then the checkpoint; the bytes queued.
 * The rows come from the GPU straight into the (pinned) file images. */
static uint64_t dc_stage(gen_ctx *c, uint32_t i) {
  dcache *d = c->dc;
  backend *b = c->b;
  const uint32_t pos = c->ck[i].pos, nb = pos / d->block, tail = pos - nb * d->block;
  const uint32_t *t = c->kv_toks;
  const uint64_t eh = dc_ehash(d, t, pos);
  uint64_t *ch = dc_alloc((size_t)(nb + 1) * 8);
  uint8_t *miss = calloc(nb + 1, 1);
  if (!miss) ie_die("disk cache: out of memory");
  dc_chain(d, t, nb, ch);
  dc_lk(d, 1);
  if (d->k_ht_dirty) dc_ht_rebuild(d);
  const int have = dc_find(d, 'e', eh);
  if (have >= 0) { /* the same tokens are there: it counts as used */
    if (d->dir[0] && !d->f[have].pending) {
      char path[1200];
      dc_path(d, path, sizeof path, 'e', eh, NULL);
      dc_touch(path);
    }
    d->f[have].used = d->f[have].rused = dc_now(d);
    dc_lk(d, 0);
    free(ch), free(miss);
    return 0;
  }
  for (uint32_t k = 0; k < nb; k++)
    if (dc_find(d, 'k', ch[k]) < 0) {
      dc_file *f = dc_add(d);
      f->type = 'k', f->hash = ch[k], f->pending = 1, f->used = dc_now(d), miss[k] = 1;
      dc_ht_insert(d, d->n - 1u);
    }
  const uint32_t flags = d->state16 ? DC_F_STATE16 : 0;
  dc_file *f = dc_add(d);
  f->type = 'e', f->hash = eh, f->pending = 1, f->used = dc_now(d);
  f->pos = pos, f->kind = (uint32_t)c->ck[i].kind, f->has_h = c->ck[i].h, f->flags = flags, f->tok = dc_alloc((size_t)pos * 4);
  memcpy(f->tok, t, (size_t)pos * 4);
  if (nb > 0u) {
    f->blk_hash = dc_alloc((size_t)nb * 8u);
    memcpy(f->blk_hash, ch, (size_t)nb * 8u);
    f->blk_nb = nb;
  }
  dc_ht_insert(d, d->n - 1u);
  dc_lk(d, 0);
  /* the copies (the GPU's rows, the snapshot), outside the lock */
  dc_job *qh = NULL, *qt = NULL;
  uint64_t staged = 0;
  dc_lay Lk, Le;
  dc_layout(d, 'k', 0, 0, &Lk), dc_layout(d, 'e', pos, 0, &Le);
  const int stage_async = dc_h2d_pipe_on() && b->kv_io_async != NULL && b->kv_io_sync != NULL;
  int any_stage_async = 0;
  for (uint32_t k = 0; k < nb; k++) {
    if (!miss[k]) continue;
    dc_mem m = dc_get(d, Lk.total);
    const dc_head h = {0x4B435049u, DCACHE_VERSION, d->sig, ch[k], (k + 1) * d->block, 0, 0, d->block, d->rowb, d->snapb, 0, 0};
    dc_fill(m.p, &h, t + (size_t)k * d->block, &Lk);
    if (stage_async && m.pinned) {
      b->kv_io_async(b, 1, k * d->block, d->block, m.p + Lk.rows_off, 0);
      any_stage_async = 1;
    } else {
      b->kv_io(b, 1, k * d->block, d->block, m.p + Lk.rows_off);
    }
    dc_queue(&qh, &qt, 'k', ch[k], m, h.pos, 0, d->lz4_on);
    staged += m.len;
  }
  dc_mem m = dc_get(d, Le.total);
  const dc_head h = {0x45435049u, DCACHE_VERSION, d->sig, eh, pos, (uint32_t)c->ck[i].kind, c->ck[i].h, d->block, d->rowb, d->snapb, 0, flags};
  dc_fill(m.p, &h, t, &Le);
  if (stage_async && m.pinned && tail > 0u) {
    b->kv_io_async(b, 1, nb * d->block, tail, m.p + Le.rows_off, 0);
    any_stage_async = 1;
  } else if (tail > 0u) {
    b->kv_io(b, 1, nb * d->block, tail, m.p + Le.rows_off);
  }
  b->snap_io(b, c->ck[i].slot, 1, m.p + Le.snap_off, pos);
  if (any_stage_async) b->kv_io_sync(b);
  dc_queue(&qh, &qt, 'e', eh, m, pos, flags != 0, d->lz4_on);
  staged += m.len;
  free(ch), free(miss);
  dc_lk(d, 1);
  if (d->qt) d->qt->next = qh;
  else d->qh = qh;
  d->qt = qt, d->qbytes += staged;
  dc_lk(d, 0);
  return staged;
}

/* write the first queued file: 1, or 0 if the queue is empty (the disk thread, or the engine thread when it waits) */
static int dc_write_one(dcache *d) {
  {
    dc_lk(d, 1);
    dc_job *j = d->qh;
    if (j) {
      d->qh = j->next, d->inflight++;
      if (!d->qh) d->qt = NULL;
      if (!d->w_n && !d->w_bytes) d->w_t0 = now_ms();
    }
    dc_lk(d, 0);
    if (!j) return 0;
    if (j->pack) dc_pack16(d, j);
    if (j->lz4) dc_v4_pack_job(d, j);
    dc_head jh;
    memcpy(&jh, j->img.p, sizeof jh);
    int ok = 1;
    char path[1200], tmp[1210];
    path[0] = '\0';
    if (d->dir[0]) {
      dc_path(d, path, sizeof path, j->type, j->hash, NULL);
      snprintf(tmp, sizeof tmp, "%s.tmp", path);
      ok = dc_write(d, tmp, j->img.p, j->img.len);
      if (!ok || rename(tmp, path)) remove(tmp), ok = 0;
    }
    const uint64_t sz = j->img.len;
    if (ok && j->img.pinned && d->ram_limit) { /* the tier keeps plain memory once it holds its share of the pinned buffers */
      dc_lk(d, 1);
      const int full = d->ram_pinned + j->img.cap > d->pinned_limit / 2u;
      dc_lk(d, 0);
      if (full) dc_unpin(d, &j->img);
    }
    dc_lk(d, 1);
    const int i = dc_find(d, j->type, j->hash);
    if (i >= 0 && ok) {
      dc_file *f = &d->f[i];
      f->pending = 0, f->bytes = sz, d->bytes += d->dir[0] ? sz : 0ull, f->used = dc_now(d);
      if (j->type == 'e') f->hits = 0, f->flags = jh.flags;
      const int adopted = dc_ram_adopt_l(d, f, &j->img);
      if (!d->dir[0] && !adopted) dc_remove(d, (uint32_t)i); /* RAM-only mode: drop metadata if not adopted */
    } else if (i >= 0) {
      dc_remove(d, (uint32_t)i);
    }
    d->qbytes -= j->qb, d->w_n += ok && j->type == 'e', d->w_bytes += ok ? sz : 0, d->inflight--;
    if (!ok) fprintf(stderr, "disk cache: cannot write %s\n", path);
    if (!d->qh && !d->inflight) {
      dc_trim(d);
      if (d->w_n)
        fprintf(stderr, "disk cache: %u checkpoints written (%.0f MB) in %.0f ms; %.1f of %.0f GB used, %.1f GB in RAM\n", d->w_n,
                d->w_bytes / 1e6, now_ms() - d->w_t0, d->bytes / 1e9, d->limit / 1e9, d->ram_bytes / 1e9);
      d->w_n = 0, d->w_bytes = 0;
    }
    dc_put_l(d, j->img);
    if (d->k_ht_dirty) dc_ht_rebuild(d);
    dc_lk(d, 0);
    free(j);
  }
  return 1;
}
void gen_disk_write(gen_ctx *c) {
  if (!c->dc) return;
  dcache *d = c->dc;
  while (dc_write_one(d)) {}
  if (d->dir[0]) {
    struct { uint64_t hash; uint32_t hits; } tq[16];
    uint32_t tn = 0;
    dc_lk(d, 1);
    tn = d->touch_n;
    if (tn) {
      memcpy(tq, d->touch_q, tn * sizeof tq[0]);
      d->touch_n = 0;
    }
    dc_lk(d, 0);
    for (uint32_t i = 0; i < tn; i++) {
      char path[1200];
      dc_path(d, path, sizeof path, 'e', tq[i].hash, NULL);
      dc_hit_write(path, tq[i].hits);
      dc_touch(path);
    }
  }
}
/* Wave 15 R83 (H50): warm unwarmed .iec blocks from disk into Host-RAM Radix L2 up to max_bytes. */
int dc_prewarm_step(gen_ctx *c, size_t max_bytes) {
  if (!c || !c->dc) return 0;
  dcache *d = c->dc;
  if (d->ram_limit == 0ull || !d->dir[0]) return 0;
  if (max_bytes == 0u) max_bytes = 16u << 20;
  {
    const uint64_t reserve = d->ram_reserve ? d->ram_reserve : (8ull << 30);
    const uint64_t avail = dc_os_avail_ram_bytes();
    if (avail > 0ull && avail <= reserve) return 0;
  }
  size_t warmed_bytes = 0u;
  int did_work = 0;
  while (warmed_bytes < max_bytes) {
    char t_type = 0;
    uint64_t t_hash = 0ull, t_bytes = 0ull;
    dc_lk(d, 1);
    if (d->k_ht_dirty) dc_ht_rebuild(d);
    if (d->ram_bytes < d->ram_limit) {
      const uint64_t room = d->ram_limit - d->ram_bytes;
      /* Pick the most-recently-used 'e' checkpoint that still has unwarmed 'k' or 'e' files. */
      int pick = -1;
      int64_t best_used = INT64_MIN;
      for (uint32_t i = 0; i < d->n; i++) {
        const dc_file *ef = &d->f[i];
        if (ef->type != 'e' || ef->pending || ef->busy || (pick >= 0 && ef->used <= best_used)) continue;
        int cand = -1;
        if (ef->blk_hash && ef->blk_nb > 0u) {
          for (uint32_t k = 0; k < ef->blk_nb; k++) {
            const int kj = dc_find(d, 'k', ef->blk_hash[k]);
            if (kj >= 0 && !d->f[kj].img.p && !d->f[kj].pending && !d->f[kj].busy && d->f[kj].bytes <= room) {
              cand = kj;
              break;
            }
          }
        }
        if (cand < 0 && !ef->img.p && ef->bytes <= room) cand = (int)i;
        if (cand >= 0) {
          pick = cand;
          best_used = ef->used;
        }
      }
      if (pick >= 0) {
        d->f[pick].busy = 1;
        t_type = d->f[pick].type;
        t_hash = d->f[pick].hash;
        t_bytes = d->f[pick].bytes;
      }
    }
    dc_lk(d, 0);
    if (!t_type || t_bytes == 0ull) break;
    char path[1200];
    dc_path(d, path, sizeof path, t_type, t_hash, NULL);
    dc_mem m = dc_get_plain((size_t)t_bytes);
    FILE *fp = fopen(path, "rb");
    const int ok = fp && fread(m.p, 1, (size_t)t_bytes, fp) == (size_t)t_bytes;
    if (fp) fclose(fp);
    int adopted = 0;
    dc_lk(d, 1);
    const int j = dc_find(d, t_type, t_hash);
    if (j >= 0) {
      d->f[j].busy = 0;
      if (ok && !d->f[j].img.p) adopted = dc_ram_adopt_l(d, &d->f[j], &m);
    }
    dc_put_l(d, m);
    dc_lk(d, 0);
    if (!ok || !adopted) break;
    warmed_bytes += (size_t)t_bytes;
    did_work = 1;
  }
  return did_work;
}
static void dc_nap(void) {
#ifdef _WIN32
  Sleep(1);
#else
  const struct timespec ts = {0, 1000000};
  nanosleep(&ts, NULL);
#endif
}

/* the checkpoint on disk to continue a prompt from: the furthest one past S, at most at lim, whose tokens the prompt
 * starts with and whose blocks are all there (with need_h, one that holds the MTP h input): 1 and its hash, position,
 * kind and has_h; 0 if none */
/* checkpoint i (whose tokens the prompt starts with) and the blocks before it: 1 all written, 0 one is still queued or
 * being written, -1 one is missing (locked) */
static int dc_state_l(const dcache *d, uint32_t i, const uint64_t *ch) {
  const uint32_t nb = d->f[i].pos / d->block;
  int ready = !d->f[i].pending;
  for (uint32_t k = 0; k < nb; k++) {
    const int j = dc_find(d, 'k', ch[k]);
    if (j < 0) return -1;
    ready &= !d->f[j].pending;
  }
  return ready;
}
/* the furthest written checkpoint past S, at most at lim, whose tokens the prompt starts with; *later: a further one
 * still being written, or -1 (locked) */
static int dc_scan_l(const dcache *d, const uint32_t *prompt, uint32_t lim, uint32_t S, int need_h, const uint64_t *ch, int *later) {
  int best = -1;
  *later = -1;
  const uint32_t pnb = lim / d->block;
  for (uint32_t i = 0; i < d->n; i++) {
    const dc_file *f = &d->f[i];
    const uint32_t bp = best >= 0 ? d->f[best].pos : 0, lp = *later >= 0 ? d->f[*later].pos : 0;
    if (f->type != 'e' || f->pos <= S || f->pos > lim || (need_h && !f->has_h) || f->pos <= (bp > lp ? bp : lp)) continue;
    /* R79 (H44): O(1) 8-byte block-chain radix prefilter before full token memcmp. */
    const uint32_t fnb = f->pos / d->block;
    if (fnb > 0u && fnb <= pnb && f->blk_hash && f->blk_nb == fnb && f->blk_hash[fnb - 1u] != ch[fnb - 1u]) continue;
    if (memcmp(f->tok, prompt, (size_t)f->pos * 4)) continue;
    const int s = dc_state_l(d, i, ch);
    if (s > 0) best = (int)i;
    else if (!s) *later = (int)i;
  }
  return best;
}

/* Find an observed change within the system prompt, using the token IDs
 * already indexed for reusable prefixes and earlier prompt ends. A shorter all-matching checkpoint
 * alone tells us nothing about where the next token changes. (Locked.) */
static uint32_t dc_prefix_divergence_l(const dcache *d, const uint32_t *prompt, uint32_t sys_end, uint32_t start) {
  const uint32_t min = ck_prefix_min(d->min);
  uint32_t best = start >= min ? start : min - 1;
  const uint32_t floor = best;
  for (uint32_t i = 0; i < d->n; i++) {
    const dc_file *f = &d->f[i];
    if (f->type != 'e' || (f->kind != GEN_CK_PREFIX && f->kind != GEN_CK_PROMPT)) continue;
    uint32_t hi = f->pos < sys_end ? f->pos : sys_end;
    uint32_t lo = best + 1;
    if (lo >= hi || memcmp(f->tok, prompt, (size_t)lo * sizeof *prompt) ||
        !memcmp(f->tok + lo, prompt + lo, (size_t)(hi - lo) * sizeof *prompt)) continue;
    while (hi - lo > 1) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (memcmp(f->tok + lo, prompt + lo, (size_t)(mid - lo) * sizeof *prompt)) hi = mid;
      else lo = mid;
    }
    best = lo;
  }
  return best > floor ? best : 0;
}

/* the checkpoint on disk to continue a prompt from: the furthest one past S, at most at lim, whose tokens the prompt
 * starts with and whose blocks are all there (with need_h, one that holds the MTP h input): 1 and its hash, position,
 * kind and has_h; 0 if none. When the furthest is still being written (a quick return to the conversation the last
 * request left), the engine thread writes the queue too until its files are on disk. */
static int dc_best_ch(dcache *d, const uint32_t *prompt, uint32_t lim, uint32_t S, int need_h, uint64_t *eh, uint32_t *pos,
                      uint32_t *kind, uint32_t *has_h, uint32_t sys_end, uint32_t *learned, uint64_t **ch_out) {
  uint64_t *ch = dc_alloc((size_t)d->max_nb * 8);
  const uint32_t pnb = lim / d->block;
  if (pnb > 0u) dc_chain(d, prompt, pnb, ch);
  int best = -1, later = -1;
  uint64_t lh = 0;
  uint32_t lpos = 0;
  for (int round = 0; round < 2; round++) {
    dc_lk(d, 1);
    if (d->k_ht_dirty) dc_ht_rebuild(d);
    best = dc_scan_l(d, prompt, lim, S, need_h, ch, &later);
    if (!round && sys_end) {
      uint32_t matched = best >= 0 ? d->f[best].pos : S;
      if (later >= 0 && d->f[later].pos > matched) matched = d->f[later].pos;
      *learned = dc_prefix_divergence_l(d, prompt, sys_end, matched);
    }
    if (best >= 0) *eh = d->f[best].hash, *pos = d->f[best].pos, *kind = d->f[best].kind, *has_h = d->f[best].has_h;
    if (later >= 0) lh = d->f[later].hash, lpos = d->f[later].pos;
    dc_lk(d, 0);
    if (later < 0 || round) break;
    const double t0 = now_ms();
    for (int s = 0; !s && now_ms() - t0 < 60000.0;) {
      dc_lk(d, 1);
      const int i = dc_find(d, 'e', lh);
      s = i < 0 ? -1 : dc_state_l(d, (uint32_t)i, ch);
      dc_lk(d, 0);
      if (!s && !dc_write_one(d)) dc_nap(); /* the queue is empty: the disk thread is writing the last of them */
    }
    fprintf(stderr, "disk cache: waited %.0f ms for the files of the checkpoint at %u\n", now_ms() - t0, lpos);
  }
  if (best >= 0 && ch_out) *ch_out = ch;
  else free(ch);
  return best >= 0;
}
static int __attribute__((unused)) dc_best(dcache *d, const uint32_t *prompt, uint32_t lim, uint32_t S, int need_h, uint64_t *eh,
                                           uint32_t *pos, uint32_t *kind, uint32_t *has_h, uint32_t sys_end, uint32_t *learned) {
  return dc_best_ch(d, prompt, lim, S, need_h, eh, pos, kind, has_h, sys_end, learned, NULL);
}
static void dc_drop(dcache *d, uint64_t eh) {
  dc_lk(d, 1);
  const int i = dc_find(d, 'e', eh);
  if (i >= 0 && !d->f[i].pending) dc_remove(d, (uint32_t)i);
  if (d->k_ht_dirty) dc_ht_rebuild(d);
  dc_lk(d, 0);
}

/* ---- reading a checkpoint: its file and its blocks, each into one buffer, a few reads ahead of the copies to the GPU ---- */
typedef struct { /* a file to read */
  char type;
  uint64_t hash;
  size_t bytes;
  uint8_t ram, issued, waited, ok; /* ram: the image is in the RAM tier (m is borrowed) */
  dc_mem m;
  dc_rd rd;
} dc_item;
static void dc_issue(dcache *d, dc_item *it) {
  if (it->issued) return;
  it->issued = 1;
  if (it->ram) return;
  if (!d->dir[0]) { it->rd.ok = 0; return; }
  char path[1200];
  dc_path(d, path, sizeof path, it->type, it->hash, NULL);
  const int plain_e = (it->type == 'e') && d->b->snap_in_ram && dc_stream_on();
  it->m = plain_e ? dc_get_plain(it->bytes) : dc_get(d, it->bytes);
  dc_rd_start(d, &it->rd, path, it->m.p, it->bytes);
}
static int dc_item_wait(dcache *d, dc_item *it) {
  if (it->ram) return 1;
  if (!it->waited) it->waited = 1, it->ok = dc_rd_wait(d, &it->rd);
  return it->ok;
}
/* done with the image: the RAM tier takes it (adopt) or it goes back to the pool (a failed read first waits) */
static void dc_item_release(dcache *d, dc_item *it, int adopt) {
  if (it->ram || !it->issued || !it->m.p) return;
  dc_item_wait(d, it);
  if (adopt && it->ok) {
    dc_lk(d, 1);
    const int j = dc_find(d, it->type, it->hash);
    if (j >= 0) dc_ram_adopt_l(d, &d->f[j], &it->m);
    dc_lk(d, 0);
  }
  dc_put(d, it->m);
  memset(&it->m, 0, sizeof it->m);
}
/* the header of a file image is that of the file wanted (accepts both v3 raw and v4 LZ4-shuf) */
static int dc_head_ok(const dcache *d, const dc_mem *m, char type, uint64_t hash) {
  if (m->len < DC_ALIGN) return 0;
  const dc_head *h = (const dc_head *)m->p;
  if (h->magic != (type == 'e' ? 0x45435049u : 0x4B435049u) || h->sig != d->sig || h->hash != hash ||
      h->rowb != d->rowb || h->snapb != d->snapb || h->block != d->block)
    return 0;
  if ((h->flags & DC_F_STATE16) && !d->snap16b) return 0;
  if (h->version == DCACHE_VERSION) return !(h->flags & ~DC_F_STATE16);
  if (h->version == DCACHE_VERSION_V4) return (h->flags & DC_F_LZ4_SHUF) && !(h->flags & ~DC_F_VALID_MASK);
  return 0;
}
/* Push n_rows of a validated v3 or v4 image into GPU KV cache at p0.
 * When use_async != 0, returns any staging buffer in *out_tmp (kept alive by caller until kv_io_sync)
 * and sets *out_holds_item = 1 if src image t->m itself is being read asynchronously by GPU DMA. */
static int dc_push_rows(dcache *d, backend *b, const dc_mem *img, char type, uint32_t pos_hdr, uint32_t p0, uint32_t n_rows,
                        size_t raw_rows_off, int use_async, int layer_pipe, dc_mem *out_tmp, int *out_holds_item,
                        int *any_async) {
  memset(out_tmp, 0, sizeof *out_tmp);
  *out_holds_item = 0;
  if (n_rows == 0u) return 1;
  dc_head h;
  memcpy(&h, img->p, sizeof h);
  if (h.version == DCACHE_VERSION_V4) {
    dc_v4_ext ext;
    memcpy(&ext, img->p + sizeof h, sizeof ext);
    size_t rows_off_v4 = 0u;
    if (!dc_v4_validate(d, type, pos_hdr, &h, &ext, img->len, &rows_off_v4)) return 0;
    const size_t rows_len = (size_t)n_rows * d->rowb;
    dc_mem shuf = dc_get(d, rows_len);
    int is_shuf = 0;
    if (dc_v4_unpack_rows(d, &ext, img->p + rows_off_v4, n_rows, shuf.p, &is_shuf) != 0) {
      dc_put(d, shuf);
      return 0;
    }
    if (is_shuf && b->kv_io_unshuf && ext.rows_fmt <= 1u &&
        b->kv_io_unshuf(b, p0, n_rows, shuf.p, ext.rows_fmt, use_async ? 1 : 0)) {
      if (use_async) { *out_tmp = shuf; *any_async = 1; }
      else dc_put(d, shuf);
      return 1;
    }
    dc_mem send_m = shuf;
    if (is_shuf) {
      dc_mem raw = dc_get(d, rows_len);
      dc_v4_cpu_unshuf_rows(d, ext.rows_fmt, shuf.p, raw.p, n_rows);
      dc_put(d, shuf);
      send_m = raw;
    }
    if (use_async && b->kv_io_async) {
      b->kv_io_async(b, 0, p0, n_rows, send_m.p, layer_pipe);
      *out_tmp = send_m;
      *any_async = 1;
    } else {
      b->kv_io(b, 0, p0, n_rows, send_m.p);
      dc_put(d, send_m);
    }
    return 1;
  }
  /* Legacy DCACHE_VERSION 3 raw path. */
  if (use_async && b->kv_io_async) {
    b->kv_io_async(b, 0, p0, n_rows, img->p + raw_rows_off, layer_pipe);
    *out_holds_item = 1;
    *any_async = 1;
  } else {
    b->kv_io(b, 0, p0, n_rows, img->p + raw_rows_off);
  }
  return 1;
}
/* read checkpoint eh (at pos) into snapshot slot and the KV rows before it: 0, or -1 (nothing changed) or -2 (the KV
 * rows were partly overwritten) if a file is missing or damaged */
static int dc_load_ch(gen_ctx *c, uint64_t eh, uint32_t pos, const uint32_t *prompt, int slot, const uint64_t *ch_in) {
  dcache *d = c->dc;
  backend *b = c->b;
  const double t0 = now_ms();
  const uint32_t nb = pos / d->block, tail = pos - nb * d->block;
  uint64_t *ch_own = ch_in ? NULL : dc_alloc((size_t)(nb + 1) * 8);
  const uint64_t *ch = ch_in ? ch_in : ch_own;
  dc_item *it = calloc(nb + 1, sizeof *it);
  if (!it) ie_die("disk cache: out of memory");
  if (ch_own) dc_chain(d, prompt, nb, ch_own);
  int r = 0;
  uint32_t nbusy = 0, from_ram = 0;
  uint64_t read_bytes = 0;
  dc_lk(d, 1); /* in use now: the last to be deleted, and not deleted while they are read */
  if (d->k_ht_dirty) dc_ht_rebuild(d);
  const int64_t now = dc_now(d);
  for (uint32_t x = 0; x <= nb && !r; x++) {
    dc_item *t = &it[x];
    t->type = x ? 'k' : 'e', t->hash = x ? ch[x - 1] : eh;
    const int j = dc_find(d, t->type, t->hash);
    if (j < 0 || d->f[j].pending) {
      r = -1;
      break;
    }
    dc_file *f = &d->f[j];
    f->busy = 1, f->used = f->rused = now, t->bytes = f->bytes, nbusy = x + 1;
    if (f->img.p) t->ram = 1, t->m = f->img, from_ram++;
    else read_bytes += f->bytes;
  }
  dc_lk(d, 0);
  dc_lay Lk, Le = {0};
  dc_layout(d, 'k', 0, 0, &Lk);
  dc_head hd = {0};
  uint32_t hits = 0;
  const int use_async = dc_h2d_pipe_on() && b->kv_io_async != NULL && b->kv_io_sync != NULL;
#define DC_HOLD_MAX 6u
  dc_item *hold_it[DC_HOLD_MAX];
  int hold_adopt[DC_HOLD_MAX];
  dc_mem hold_tmp[DC_HOLD_MAX];
  uint32_t hold_n = 0u;
  int any_async = 0;
#define DC_HOLD_DRAIN()                                                             \
  do {                                                                              \
    if (any_async && b->kv_io_sync) {                                               \
      b->kv_io_sync(b);                                                             \
      any_async = 0;                                                                \
    }                                                                               \
    for (uint32_t hi_ = 0u; hi_ < hold_n; hi_++) {                                  \
      if (hold_tmp[hi_].p) dc_put(d, hold_tmp[hi_]);                                \
      if (hold_it[hi_]) dc_item_release(d, hold_it[hi_], hold_adopt[hi_]);          \
    }                                                                               \
    hold_n = 0u;                                                                    \
  } while (0)
  if (!r) {
    const int stream = dc_stream_on();
    if ((stream || use_async) && pos) b->kv_io(b, 0, pos, 0, NULL); /* pre-map VMM once before overlapped reads/H2D */
    if (stream) {
      /* Issue k[0..ahead-1] and e in parallel; stream k blocks to GPU WHILE large e finishes reading from NVMe! */
      for (uint32_t x = 1; x <= nb && x <= d->ahead; x++) dc_issue(d, &it[x]);
      dc_issue(d, &it[0]);
      for (uint32_t k = 0; k < nb && !r; k++) {
        dc_item *t = &it[1 + k];
        dc_issue(d, t);
        int ok = dc_item_wait(d, t) && dc_head_ok(d, &t->m, 'k', ch[k]) &&
                 t->m.len >= Lk.tok_off + Lk.tok_len &&
                 !memcmp(t->m.p + Lk.tok_off, prompt + (size_t)k * d->block, (size_t)d->block * 4);
        if (ok) {
          dc_head hk;
          memcpy(&hk, t->m.p, sizeof hk);
          if (hk.version == DCACHE_VERSION && t->m.len != Lk.total) ok = 0;
          if (ok) {
            if (hold_n == DC_HOLD_MAX) DC_HOLD_DRAIN();
            dc_mem tmp_m = {0};
            int holds_it = 0;
            ok = dc_push_rows(d, b, &t->m, 'k', hk.pos, k * d->block, d->block, Lk.rows_off, use_async, 0, &tmp_m,
                              &holds_it, &any_async);
            if (ok && (tmp_m.p || (holds_it && !t->ram))) {
              hold_tmp[hold_n] = tmp_m;
              hold_it[hold_n] = (holds_it && !t->ram) ? t : NULL;
              hold_adopt[hold_n] = ok;
              hold_n++;
              if (!holds_it) dc_item_release(d, t, ok);
            } else {
              if (tmp_m.p) dc_put(d, tmp_m);
              dc_item_release(d, t, ok);
            }
          } else {
            dc_item_release(d, t, 0);
          }
        } else {
          dc_item_release(d, t, 0);
        }
        if (!ok) r = k ? -2 : -1;
        if (k + 1 + d->ahead <= nb) dc_issue(d, &it[k + 1 + d->ahead]);
      }
      if (!r) {
        dc_item *e = &it[0];
        if (!dc_item_wait(d, e) || !dc_head_ok(d, &e->m, 'e', eh)) r = nb ? -2 : -1;
        else {
          memcpy(&hd, e->m.p, sizeof hd);
          dc_layout(d, 'e', pos, hd.flags & DC_F_STATE16, &Le);
          if (hd.pos != pos) r = nb ? -2 : -1;
          else if (hd.version == DCACHE_VERSION && e->m.len != Le.total) r = nb ? -2 : -1;
          else if (hd.version == DCACHE_VERSION_V4) {
            dc_v4_ext ee;
            memcpy(&ee, e->m.p + sizeof hd, sizeof ee);
            if (!dc_v4_validate(d, 'e', pos, &hd, &ee, e->m.len, NULL)) r = nb ? -2 : -1;
          }
        }
      }
    } else {
      for (uint32_t x = 0; x <= nb && x <= d->ahead; x++) dc_issue(d, &it[x]); /* the checkpoint, then the first blocks */
      dc_item *e = &it[0];
      if (!dc_item_wait(d, e) || !dc_head_ok(d, &e->m, 'e', eh)) r = -1;
      else {
        memcpy(&hd, e->m.p, sizeof hd);
        dc_layout(d, 'e', pos, hd.flags & DC_F_STATE16, &Le);
        if (hd.pos != pos) r = -1;
        else if (hd.version == DCACHE_VERSION && e->m.len != Le.total) r = -1;
        else if (hd.version == DCACHE_VERSION_V4) {
          dc_v4_ext ee;
          memcpy(&ee, e->m.p + sizeof hd, sizeof ee);
          if (!dc_v4_validate(d, 'e', pos, &hd, &ee, e->m.len, NULL)) r = -1;
        }
      }
      for (uint32_t k = 0; k < nb && !r; k++) {
        dc_item *t = &it[1 + k];
        dc_issue(d, t);
        int ok = dc_item_wait(d, t) && dc_head_ok(d, &t->m, 'k', ch[k]) &&
                 t->m.len >= Lk.tok_off + Lk.tok_len &&
                 !memcmp(t->m.p + Lk.tok_off, prompt + (size_t)k * d->block, (size_t)d->block * 4);
        if (ok) {
          dc_head hk;
          memcpy(&hk, t->m.p, sizeof hk);
          if (hk.version == DCACHE_VERSION && t->m.len != Lk.total) ok = 0;
          if (ok) {
            if (hold_n == DC_HOLD_MAX) DC_HOLD_DRAIN();
            dc_mem tmp_m = {0};
            int holds_it = 0;
            ok = dc_push_rows(d, b, &t->m, 'k', hk.pos, k * d->block, d->block, Lk.rows_off, use_async, 0, &tmp_m,
                              &holds_it, &any_async);
            if (ok && (tmp_m.p || (holds_it && !t->ram))) {
              hold_tmp[hold_n] = tmp_m;
              hold_it[hold_n] = (holds_it && !t->ram) ? t : NULL;
              hold_adopt[hold_n] = ok;
              hold_n++;
              if (!holds_it) dc_item_release(d, t, ok);
            } else {
              if (tmp_m.p) dc_put(d, tmp_m);
              dc_item_release(d, t, ok);
            }
          } else {
            dc_item_release(d, t, 0);
          }
        } else {
          dc_item_release(d, t, 0);
        }
        if (!ok) r = k ? -2 : -1;
        if (k + 1 + d->ahead <= nb) dc_issue(d, &it[k + 1 + d->ahead]);
      }
    }
  }
  if (!r) {
    const dc_item *e = &it[0];
    if (tail > 0) {
      if (hd.version == DCACHE_VERSION_V4) {
        if (hold_n == DC_HOLD_MAX) DC_HOLD_DRAIN();
        dc_mem tmp_m = {0};
        int holds_it = 0;
        if (!dc_push_rows(d, b, &e->m, 'e', pos, nb * d->block, tail, Le.rows_off, use_async, 1, &tmp_m, &holds_it,
                          &any_async)) {
          r = nb ? -2 : -1;
        } else if (tmp_m.p) {
          hold_tmp[hold_n] = tmp_m;
          hold_it[hold_n] = NULL;
          hold_adopt[hold_n] = 1;
          hold_n++;
        }
      } else if (!e->m.pinned && dc_stream_on() && d->b->host_alloc && Le.rows_len <= Lk.total) {
        dc_mem tm = dc_get(d, Lk.total); /* hits pre-warmed k-block pinned pool (0 hipHostMalloc!) */
        memcpy(tm.p, e->m.p + Le.rows_off, Le.rows_len);
        if (use_async) {
          if (hold_n == DC_HOLD_MAX) DC_HOLD_DRAIN();
          b->kv_io_async(b, 0, nb * d->block, tail, tm.p, 1);
          any_async = 1;
          hold_tmp[hold_n] = tm;
          hold_it[hold_n] = NULL;
          hold_adopt[hold_n] = 1;
          hold_n++;
        } else {
          b->kv_io(b, 0, nb * d->block, tail, tm.p);
          dc_put(d, tm);
        }
      } else if (use_async) {
        b->kv_io_async(b, 0, nb * d->block, tail, e->m.p + Le.rows_off, 1);
        any_async = 1;
      } else {
        b->kv_io(b, 0, nb * d->block, tail, e->m.p + Le.rows_off);
      }
    }
    if (!r && hd.version == DCACHE_VERSION_V4) {
      dc_v4_ext ee;
      memcpy(&ee, e->m.p + sizeof hd, sizeof ee);
      if (Le.snap_len > 0u) {
        dc_mem snp = d->b->snap_in_ram ? dc_get_plain(Le.snap_len) : dc_get(d, Le.snap_len);
        if (dc_v4_unpack_snap(&ee, e->m.p + Le.snap_off, Le.snap_len, snp.p) != 0) {
          r = nb ? -2 : -1;
        } else if (hd.flags & DC_F_STATE16) {
          dc_mem tmp = d->b->snap_in_ram ? dc_get_plain(d->snapb) : dc_get(d, d->snapb);
          dc_unpack16(d, snp.p, tmp.p);
          b->snap_io(b, slot, 0, tmp.p, pos);
          dc_put(d, tmp);
        } else {
          b->snap_io(b, slot, 0, snp.p, pos);
        }
        dc_put(d, snp);
      } else {
        b->snap_io(b, slot, 0, e->m.p + Le.snap_off, pos);
      }
    } else if (!r) {
      if (hd.flags & DC_F_STATE16) {
        dc_mem tmp = d->b->snap_in_ram && dc_stream_on() ? dc_get_plain(d->snapb) : dc_get(d, d->snapb);
        dc_unpack16(d, e->m.p + Le.snap_off, tmp.p);
        b->snap_io(b, slot, 0, tmp.p, pos);
        dc_put(d, tmp);
      } else {
        b->snap_io(b, slot, 0, e->m.p + Le.snap_off, pos);
      }
    }
  }
  DC_HOLD_DRAIN(); /* ensure every async DMA completes before releasing any host buffer */
#undef DC_HOLD_DRAIN
#undef DC_HOLD_MAX
  for (uint32_t x = 0; x <= nb; x++) dc_item_release(d, &it[x], !r); /* reads still in flight are waited for */
  dc_lk(d, 1);
  for (uint32_t x = 0; x < nbusy; x++) {
    const int j = dc_find(d, it[x].type, it[x].hash);
    if (j >= 0) d->f[j].busy = 0;
  }
  if (!r) {
    const int j = dc_find(d, 'e', eh);
    if (j >= 0) hits = ++d->f[j].hits;
  }
  dc_lk(d, 0);
  if (!r) {
    if (d->dir[0]) {
      if (d->lock && c->disk_kick) {
        dc_lk(d, 1);
        if (d->touch_n < 16u) {
          d->touch_q[d->touch_n].hash = eh;
          d->touch_q[d->touch_n].hits = hits;
          d->touch_n++;
        }
        dc_lk(d, 0);
        c->disk_kick();
      } else {
        char path[1200];
        dc_path(d, path, sizeof path, 'e', eh, NULL);
        dc_hit_write(path, hits);
        dc_touch(path);
      }
    }
    fprintf(stderr, "disk cache: %u of %u files from RAM, %.0f MB from the disk, %.0f ms\n", from_ram, nb + 1, read_bytes / 1e6, now_ms() - t0);
  }
  free(ch_own), free(it);
  return r;
}
static int __attribute__((unused)) dc_load(gen_ctx *c, uint64_t eh, uint32_t pos, const uint32_t *prompt, int slot) {
  return dc_load_ch(c, eh, pos, prompt, slot, NULL);
}
/* ==== END disk cache storage ==== */

/* ---- the disk cache policy: which checkpoints go to disk, and when ----
 * Not after every request: a checkpoint is written (staged: copied to host memory for the disk thread) when
 *   (a) a request leaves the cached conversation: the checkpoints past the tokens it shares are about to be dropped,
 *   (b) nothing has come for a while (ie-serve: IE_DISK_IDLE_S), or
 *   (c) a full cache drops it to reuse its slot.
 * Most of a long conversation's follow-up requests then write nothing: their ends supersede each other in memory.
 * Admitted for a file: the places where prompts differ (SPLIT, MARK: what later prompts resume from), the latest
 * PROMPT and ANSWER ends (the same conversation continues from them), and the deepest periodic checkpoint below the
 * first of those (what a prompt that differs earlier than the marks resumes from). The other periodic ones are
 * the write-volume of the uniform grid and are rarely the nearest resume point, so they stay in memory only. */
static const char *const DP_KIND[] = {"prompt end", "answer end", "split", "periodic", "disk", "mark", "prefix"};
/* IE_DISK_ADMIT=all: every checkpoint of IE_DISK_MIN tokens or more (as when each request was written) */
static int dp_all(void) {
  const char *e = getenv("IE_DISK_ADMIT");
  return e && !strcmp(e, "all");
}
/* does checkpoint i get a file? */
static int dp_admit(const gen_ctx *c, uint32_t i) {
  const dcache *d = c->dc;
  const uint32_t pos = c->ck[i].pos;
  if (!d || pos > c->kv_n) return 0;
  if (c->ck[i].kind == GEN_CK_PREFIX) return pos >= ck_prefix_min(d->min);
  if (pos < d->min) return 0;
  if (dp_all() || c->ck[i].kind != GEN_CK_EVERY) return 1;
  uint32_t place = UINT32_MAX, head = UINT32_MAX, deep = 0; /* the first SPLIT/MARK, the first head, the deepest periodic below */
  for (uint32_t j = 0; j < c->n_ck; j++) {
    const int k = c->ck[j].kind;
    if (ck_rank(k) >= 2) place = c->ck[j].pos < place ? c->ck[j].pos : place;
    else if (k == GEN_CK_PROMPT || k == GEN_CK_ANSWER) head = c->ck[j].pos < head ? c->ck[j].pos : head;
  }
  if (place == UINT32_MAX) place = head;
  for (uint32_t j = 0; j < c->n_ck; j++)
    if (c->ck[j].kind == GEN_CK_EVERY && c->ck[j].pos < place && c->ck[j].pos > deep) deep = c->ck[j].pos;
  return pos == deep;
}
/* queue checkpoint i; the bytes (0: it was on disk already) */
static uint64_t dp_stage1(gen_ctx *c, uint32_t i) {
  dcache *d = c->dc;
  dc_lk(d, 1);
  const uint64_t q = d->qbytes;
  dc_lk(d, 0);
  if (q > d->queue_limit) gen_disk_write(c); /* the writer is behind: help */
  c->ck[i].disk = 1;
  return dc_stage(c, i);
}

/* Copy newly computed prefixes after generation. They are already usable in
 * memory during this request, so staging to host memory can wait past TTFT. */
static void dp_save_prefixes(gen_ctx *c, const char *client, const uint32_t *mk, const int *kind,
                             uint32_t n, uint32_t learned) {
  if (!c->dc || !client) return;
  for (uint32_t j = 0; j < n; j++) {
    if (kind[j] != GEN_CK_PREFIX) continue;
    const int i = ck_at(c, mk[j]);
    if (i < 0 || c->ck[i].disk || !dp_admit(c, (uint32_t)i) || !dp_stage1(c, (uint32_t)i)) continue;
    fprintf(stderr, "disk cache: queued %s%s prefix checkpoint at %u tokens\n", mk[j] == learned ? "learned " : "", client, mk[j]);
    if (c->disk_kick) c->disk_kick();
    else gen_disk_write(c);
  }
}
/* queue the admitted checkpoints past position lo that are not queued yet, in order of position (a conversation's blocks
 * are copied once); why: the line in the log */
static uint32_t dp_flush(gen_ctx *c, const char *why, uint32_t lo) {
  dcache *d = c->dc;
  if (!d) return 0;
  const double t0 = now_ms();
  uint64_t staged = 0;
  uint32_t n = 0;
  for (;;) {
    int i = -1;
    for (uint32_t j = 0; j < c->n_ck; j++)
      if (!c->ck[j].disk && c->ck[j].pos > lo && dp_admit(c, j) && (i < 0 || c->ck[j].pos < c->ck[i].pos)) i = (int)j;
    if (i < 0) break;
    const uint64_t s = dp_stage1(c, (uint32_t)i);
    staged += s, n += s > 0;
  }
  if (!n) return 0;
  fprintf(stderr, "disk cache: %s: %u checkpoints copied for writing (%.0f MB) in %.0f ms\n", why, n, staged / 1e6, now_ms() - t0);
  if (!d->lock) gen_disk_write(c); /* one thread: write them now */
  else if (c->disk_kick) c->disk_kick(); /* the disk thread starts now, while this request runs */
  return n;
}
uint32_t gen_disk_save(gen_ctx *c) { return dp_flush(c, "after the request", 0); }
uint32_t gen_disk_idle(gen_ctx *c) { return dp_flush(c, "idle", 0); }
uint32_t gen_disk_pending(const gen_ctx *c) {
  uint32_t n = 0;
  for (uint32_t j = 0; c->dc && j < c->n_ck; j++) n += !c->ck[j].disk && dp_admit(c, j);
  return n;
}
/* ck_slot is about to reuse the slot of checkpoint i */
static void dp_evict(gen_ctx *c, uint32_t i) {
  dcache *d = c->dc;
  if (!d || c->ck[i].disk || !dp_admit(c, i)) return;
  const double t0 = now_ms();
  const uint32_t pos = c->ck[i].pos;
  const char *kn = DP_KIND[c->ck[i].kind];
  const uint64_t s = dp_stage1(c, i);
  if (!s) return;
  fprintf(stderr, "disk cache: evict: 1 checkpoint (%s at %u) copied for writing (%.0f MB) in %.0f ms\n", kn, pos, s / 1e6,
          now_ms() - t0);
  if (!d->lock) gen_disk_write(c);
  else if (c->disk_kick) c->disk_kick();
}
/* the request continues the cached conversation when a PROMPT or ANSWER end is inside the tokens it shares (an edited
 * or regenerated last message, the earlier reasoning stripped from the history: the checkpoints past L belong to the
 * branch that was dropped); otherwise it is another conversation and the cached one is written first */
static int dp_continues(const gen_ctx *c, uint32_t L) {
  for (uint32_t j = 0; j < c->n_ck; j++)
    if ((c->ck[j].kind == GEN_CK_PROMPT || c->ck[j].kind == GEN_CK_ANSWER) && c->ck[j].pos && c->ck[j].pos <= L) return 1;
  return 0;
}

/* The distances of the places where system prompts first differed (SPLIT checkpoints): sys_end minus the position,
 * the last 16 in policy-splits.txt in the disk cache directory, so a fresh system prompt gets checkpoints there. */
#define DP_FILE "policy-splits.txt"
static void dp_learn_load(gen_ctx *c) {
  if (c->pol_loaded || !c->dc || !c->dc->dir[0]) return;
  c->pol_loaded = 1;
  char path[1100];
  snprintf(path, sizeof path, "%s/" DP_FILE, c->dc->dir);
  FILE *fp = fopen(path, "r");
  if (!fp) return;
  unsigned v;
  while (fscanf(fp, "%u", &v) == 1) {
    if (!v || v > 16384u) continue;
    if (c->pol_n == 16) memmove(c->pol_dist, c->pol_dist + 1, 15 * sizeof c->pol_dist[0]), c->pol_n--;
    c->pol_dist[c->pol_n++] = v;
  }
  fclose(fp);
}
static void dp_learn_add(gen_ctx *c, uint32_t dist) {
  if (!c->dc || !dist || dist > 16384u) return;
  uint32_t w = 0;
  for (uint32_t i = 0; i < c->pol_n; i++) /* about the same distance: the newer one replaces it */
    if (!near_pos(c->pol_dist[i], dist, 32u)) c->pol_dist[w++] = c->pol_dist[i];
  if (w == 16) memmove(c->pol_dist, c->pol_dist + 1, 15 * sizeof c->pol_dist[0]), w--;
  c->pol_dist[w++] = dist, c->pol_n = w;
  if (!c->dc->dir[0]) return;
  char path[1100];
  snprintf(path, sizeof path, "%s/" DP_FILE, c->dc->dir);
  FILE *fp = fopen(path, "w");
  if (!fp) return;
  for (uint32_t i = 0; i < c->pol_n; i++) fprintf(fp, "%u\n", c->pol_dist[i]);
  fclose(fp);
}
/* the positions of this prompt where a later one is likely to differ and that are not checkpoints yet: the system
 * message's end minus the distances (the fixed list, then the 3 latest learned; snapped to line starts), and the start of
 * the last user message. At most 16 in xm. */
static uint32_t dp_places(const gen_ctx *c, const gen_params *p, const uint32_t *prompt, uint32_t n_prompt, uint32_t *xm) {
  uint32_t dist[16], nd = ck_mark_dists(dist), n = 0;
  if (!nd) return 0;
  const uint32_t mn = c->dc ? c->dc->min : 1024u;
  for (uint32_t i = c->pol_n; i-- > 0 && nd < 11u;) {
    uint32_t k = 0;
    while (k < nd && dist[k] != c->pol_dist[i]) k++;
    if (k == nd) dist[nd++] = c->pol_dist[i];
  }
  if (p->sys_end && p->sys_end < n_prompt)
    for (uint32_t i = 0; i < nd; i++) {
      if (dist[i] >= p->sys_end) continue;
      const uint32_t a = line_start(c, prompt, p->sys_end - dist[i]);
      if (a >= mn && a < p->sys_end && n < 15u) xm[n++] = a;
    }
  if (p->last_user >= mn && p->last_user < n_prompt) xm[n++] = p->last_user;
  for (uint32_t i = 1; i < n; i++) { /* in order of position */
    const uint32_t v = xm[i];
    uint32_t j = i;
    for (; j > 0 && xm[j - 1] > v; j--) xm[j] = xm[j - 1];
    xm[j] = v;
  }
  return n;
}
