
static void gpu_set_rope(backend *bk, uint32_t pos0, uint32_t n, const float *cos_tab, const float *sin_tab);

static const char *kmeta_loaded_name(const model *m, int k) {
  if (m->hd == 128u) {
    if (k == K_ATTN_LONG) return "ie_attn_long128";
    if (k == K_ATTN_LONG_E) return "ie_attn_long128_e";
  }
  return kname[k];
}

typedef struct {
  const uint8_t *p, *end;
  int err;
} mp_rdr;

static inline uint16_t rd_le16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd_le32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t rd_le64(const uint8_t *p) { return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32); }
static inline uint16_t rd_be16(const uint8_t *p) { return ((uint16_t)p[0] << 8) | (uint16_t)p[1]; }
static inline uint32_t rd_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static inline uint64_t rd_be64(const uint8_t *p) { return ((uint64_t)rd_be32(p) << 32) | (uint64_t)rd_be32(p + 4); }

static int mp_take(mp_rdr *r, size_t n, const uint8_t **out) {
  if (r->err || (size_t)(r->end - r->p) < n) {
    r->err = 1;
    return 0;
  }
  if (out) *out = r->p;
  r->p += n;
  return 1;
}

static int mp_read_u64(mp_rdr *r, uint64_t *val) {
  const uint8_t *b;
  if (!mp_take(r, 1u, &b)) return 0;
  const uint8_t tag = *b;
  if (tag <= 0x7fu) { *val = tag; return 1; }
  if (tag == 0xccu) { if (!mp_take(r, 1u, &b)) return 0; *val = b[0]; return 1; }
  if (tag == 0xcdu) { if (!mp_take(r, 2u, &b)) return 0; *val = rd_be16(b); return 1; }
  if (tag == 0xceu) { if (!mp_take(r, 4u, &b)) return 0; *val = rd_be32(b); return 1; }
  if (tag == 0xcfu) { if (!mp_take(r, 8u, &b)) return 0; *val = rd_be64(b); return 1; }
  r->p--; /* not an unsigned int */
  return 0;
}

static int mp_read_str(mp_rdr *r, const char **s, uint32_t *len) {
  const uint8_t *b;
  if (!mp_take(r, 1u, &b)) return 0;
  const uint8_t tag = *b;
  uint32_t n = 0u;
  if (tag >= 0xa0u && tag <= 0xbfu) n = (uint32_t)(tag & 0x1fu);
  else if (tag == 0xd9u) { if (!mp_take(r, 1u, &b)) return 0; n = b[0]; }
  else if (tag == 0xdau) { if (!mp_take(r, 2u, &b)) return 0; n = rd_be16(b); }
  else if (tag == 0xdbu) { if (!mp_take(r, 4u, &b)) return 0; n = rd_be32(b); }
  else { r->p--; return 0; }
  const uint8_t *sp;
  if (!mp_take(r, n, &sp)) return 0;
  *s = (const char *)sp;
  *len = n;
  return 1;
}

static int mp_read_map_hdr(mp_rdr *r, uint32_t *cnt) {
  const uint8_t *b;
  if (!mp_take(r, 1u, &b)) return 0;
  const uint8_t tag = *b;
  if (tag >= 0x80u && tag <= 0x8fu) { *cnt = (uint32_t)(tag & 0x0fu); return 1; }
  if (tag == 0xdeu) { if (!mp_take(r, 2u, &b)) return 0; *cnt = rd_be16(b); return 1; }
  if (tag == 0xdfu) { if (!mp_take(r, 4u, &b)) return 0; *cnt = rd_be32(b); return 1; }
  r->p--;
  return 0;
}

static int mp_read_arr_hdr(mp_rdr *r, uint32_t *cnt) {
  const uint8_t *b;
  if (!mp_take(r, 1u, &b)) return 0;
  const uint8_t tag = *b;
  if (tag >= 0x90u && tag <= 0x9fu) { *cnt = (uint32_t)(tag & 0x0fu); return 1; }
  if (tag == 0xdcu) { if (!mp_take(r, 2u, &b)) return 0; *cnt = rd_be16(b); return 1; }
  if (tag == 0xddu) { if (!mp_take(r, 4u, &b)) return 0; *cnt = rd_be32(b); return 1; }
  r->p--;
  return 0;
}

static void mp_skip(mp_rdr *r, int depth) {
  if (r->err || depth > 32) { r->err = 1; return; }
  const uint8_t *b;
  if (!mp_take(r, 1u, &b)) return;
  const uint8_t tag = *b;
  if (tag <= 0x7fu || tag >= 0xe0u || tag == 0xc0u || tag == 0xc2u || tag == 0xc3u) return;
  if (tag >= 0xa0u && tag <= 0xbfu) { mp_take(r, (size_t)(tag & 0x1fu), NULL); return; }
  if (tag >= 0x90u && tag <= 0x9fu) {
    for (uint32_t i = 0u, n = tag & 0x0fu; i < n && !r->err; i++) mp_skip(r, depth + 1);
    return;
  }
  if (tag >= 0x80u && tag <= 0x8fu) {
    for (uint32_t i = 0u, n = tag & 0x0fu; i < n && !r->err; i++) { mp_skip(r, depth + 1); mp_skip(r, depth + 1); }
    return;
  }
  switch (tag) {
    case 0xc4u: case 0xd9u: if (mp_take(r, 1u, &b)) mp_take(r, b[0], NULL); return;
    case 0xc5u: case 0xdau: if (mp_take(r, 2u, &b)) mp_take(r, rd_be16(b), NULL); return;
    case 0xc6u: case 0xdbu: if (mp_take(r, 4u, &b)) mp_take(r, rd_be32(b), NULL); return;
    case 0xc7u: if (mp_take(r, 1u, &b)) mp_take(r, (size_t)b[0] + 1u, NULL); return;
    case 0xc8u: if (mp_take(r, 2u, &b)) mp_take(r, (size_t)rd_be16(b) + 1u, NULL); return;
    case 0xc9u: if (mp_take(r, 4u, &b)) mp_take(r, (size_t)rd_be32(b) + 1u, NULL); return;
    case 0xcau: case 0xceu: case 0xd2u: mp_take(r, 4u, NULL); return;
    case 0xcbu: case 0xcfu: case 0xd3u: mp_take(r, 8u, NULL); return;
    case 0xccu: case 0xd0u: mp_take(r, 1u, NULL); return;
    case 0xcdu: case 0xd1u: case 0xd4u: mp_take(r, 2u, NULL); return;
    case 0xd5u: mp_take(r, 3u, NULL); return;
    case 0xd6u: mp_take(r, 5u, NULL); return;
    case 0xd7u: mp_take(r, 9u, NULL); return;
    case 0xd8u: mp_take(r, 17u, NULL); return;
    case 0xdcu: if (mp_take(r, 2u, &b)) for (uint32_t i = 0u, n = rd_be16(b); i < n && !r->err; i++) mp_skip(r, depth + 1); return;
    case 0xddu: if (mp_take(r, 4u, &b)) for (uint32_t i = 0u, n = rd_be32(b); i < n && !r->err; i++) mp_skip(r, depth + 1); return;
    case 0xdeu: if (mp_take(r, 2u, &b)) for (uint32_t i = 0u, n = rd_be16(b); i < n && !r->err; i++) { mp_skip(r, depth + 1); mp_skip(r, depth + 1); } return;
    case 0xdfu: if (mp_take(r, 4u, &b)) for (uint32_t i = 0u, n = rd_be32(b); i < n && !r->err; i++) { mp_skip(r, depth + 1); mp_skip(r, depth + 1); } return;
    default: r->err = 1; return;
  }
}

static int mp_streq(const char *s, uint32_t len, const char *lit) {
  const size_t n = strlen(lit);
  return len == n && memcmp(s, lit, n) == 0;
}

static void hsaco_parse_amdhsa_msgpack(gpu_backend *b, const uint8_t *desc, size_t dlen, int k_first, int k_last) {
  mp_rdr r = {desc, desc + dlen, 0};
  uint32_t top_n = 0u;
  if (!mp_read_map_hdr(&r, &top_n)) return;
  for (uint32_t ti = 0u; ti < top_n && !r.err; ti++) {
    const char *tk = NULL;
    uint32_t tkl = 0u;
    if (!mp_read_str(&r, &tk, &tkl)) { mp_skip(&r, 0); mp_skip(&r, 0); continue; }
    if (!mp_streq(tk, tkl, "amdhsa.kernels")) { mp_skip(&r, 0); continue; }
    uint32_t nk = 0u;
    if (!mp_read_arr_hdr(&r, &nk)) { mp_skip(&r, 0); continue; }
    for (uint32_t ki = 0u; ki < nk && !r.err; ki++) {
      uint32_t km_n = 0u;
      if (!mp_read_map_hdr(&r, &km_n)) { mp_skip(&r, 0); continue; }
      const char *nm = NULL;
      uint32_t nml = 0u;
      uint64_t kseg = 0u;
      int has_kseg = 0, has_args = 0, has_hidden = 0, bad = 0;
      uint32_t prev_end = 0u;
      k_arg_meta tmp;
      memset(&tmp, 0, sizeof tmp);
      for (uint32_t fi = 0u; fi < km_n && !r.err; fi++) {
        const char *fk = NULL;
        uint32_t fkl = 0u;
        if (!mp_read_str(&r, &fk, &fkl)) { mp_skip(&r, 0); mp_skip(&r, 0); continue; }
        if (mp_streq(fk, fkl, ".name")) {
          if (!mp_read_str(&r, &nm, &nml)) mp_skip(&r, 0);
        } else if (mp_streq(fk, fkl, ".kernarg_segment_size")) {
          if (mp_read_u64(&r, &kseg)) has_kseg = 1;
          else mp_skip(&r, 0);
        } else if (mp_streq(fk, fkl, ".args")) {
          uint32_t na = 0u;
          if (!mp_read_arr_hdr(&r, &na)) { mp_skip(&r, 0); continue; }
          has_args = 1;
          for (uint32_t ai = 0u; ai < na && !r.err; ai++) {
            uint32_t am_n = 0u;
            if (!mp_read_map_hdr(&r, &am_n)) { mp_skip(&r, 0); bad = 1; continue; }
            uint64_t aoff = 0u, asz = 0u;
            int has_off = 0, has_sz = 0, is_hidden = 0;
            for (uint32_t aj = 0u; aj < am_n && !r.err; aj++) {
              const char *ak = NULL;
              uint32_t akl = 0u;
              if (!mp_read_str(&r, &ak, &akl)) { mp_skip(&r, 0); mp_skip(&r, 0); continue; }
              if (mp_streq(ak, akl, ".offset")) {
                if (mp_read_u64(&r, &aoff)) has_off = 1; else mp_skip(&r, 0);
              } else if (mp_streq(ak, akl, ".size")) {
                if (mp_read_u64(&r, &asz)) has_sz = 1; else mp_skip(&r, 0);
              } else if (mp_streq(ak, akl, ".value_kind")) {
                const char *vk = NULL;
                uint32_t vkl = 0u;
                if (mp_read_str(&r, &vk, &vkl)) {
                  if (vkl >= 7u && memcmp(vk, "hidden_", 7u) == 0) is_hidden = 1;
                } else mp_skip(&r, 0);
              } else {
                mp_skip(&r, 0);
              }
            }
            if (is_hidden) { has_hidden = 1; continue; }
            if (has_hidden) { bad = 1; continue; } /* explicit arg after hidden arg */
            if (!has_off || !has_sz || tmp.n_args >= KMETA_MAX_ARGS || asz < 1u || asz > 8u ||
                aoff < prev_end || aoff + asz > KMETA_MAX_BYTES) {
              bad = 1;
              continue;
            }
            tmp.off[tmp.n_args] = (uint16_t)aoff;
            tmp.sz[tmp.n_args] = (uint8_t)asz;
            tmp.n_args++;
            prev_end = (uint32_t)(aoff + asz);
          }
        } else {
          mp_skip(&r, 0);
        }
      }
      if (!nm || !nml || !has_args || !has_kseg) continue;
      for (int k = k_first; k < k_last; k++) {
        if (!b->k[k]) continue;
        const char *ln = kmeta_loaded_name(b->m, k);
        if (!mp_streq(nm, nml, ln)) continue;
        const int sz_ok = !has_hidden && ((uint64_t)prev_end == kseg);
        if (!bad && sz_ok && prev_end <= KMETA_MAX_BYTES) {
          tmp.total_bytes = (uint16_t)prev_end;
          tmp.ok = 1u;
          b->kmeta[k] = tmp;
        } else {
          fprintf(stderr, "gpu: kmeta self-check rejected %s (bad=%d prev=%u kseg=%llu hidden=%d)\n",
                  ln, bad, prev_end, (unsigned long long)kseg, has_hidden);
        }
      }
    }
  }
}

static void hsaco_parse_kmeta_mem(gpu_backend *b, const uint8_t *buf, size_t fsize, int k_first, int k_last) {
  if (!buf || fsize < 64u) return;
  if (memcmp(buf, "\x7f""ELF", 4u) != 0 || buf[4] != 2u || buf[5] != 1u) return;
  const uint64_t shoff = rd_le64(buf + 40u);
  const uint16_t shentsz = rd_le16(buf + 58u);
  const uint16_t shnum = rd_le16(buf + 60u);
  if (shentsz < 64u || shoff > fsize || (uint64_t)shnum * shentsz > fsize - shoff) return;
  for (uint16_t s = 0u; s < shnum; s++) {
    const uint8_t *sh = buf + shoff + (size_t)s * shentsz;
    if (rd_le32(sh + 4u) != 7u) continue; /* SHT_NOTE */
    const uint64_t noff = rd_le64(sh + 24u), nsz = rd_le64(sh + 32u);
    if (noff > fsize || nsz > fsize - noff) continue;
    size_t pos = 0u;
    while (pos + 12u <= nsz) {
      const uint8_t *np = buf + noff + pos;
      const uint32_t namesz = rd_le32(np), descsz = rd_le32(np + 4u), ntype = rd_le32(np + 8u);
      const size_t npad = ((size_t)namesz + 3u) & ~(size_t)3u;
      const size_t dpad = ((size_t)descsz + 3u) & ~(size_t)3u;
      if (12u + npad > nsz - pos || dpad > nsz - pos - 12u - npad) break;
      if (ntype == 32u && namesz >= 6u && memcmp(np + 12u, "AMDGPU", 6u) == 0) {
        hsaco_parse_amdhsa_msgpack(b, np + 12u + npad, descsz, k_first, k_last);
      }
      pos += 12u + npad + dpad;
    }
  }
}

static void hsaco_parse_kmeta_file(gpu_backend *b, const char *path, int k_first, int k_last) {
  FILE *f = fopen(path, "rb");
  if (!f) return;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
  const long sz = ftell(f);
  if (sz <= 64 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return; }
  uint8_t *buf = malloc((size_t)sz);
  if (!buf) { fclose(f); return; }
  const size_t got = fread(buf, 1u, (size_t)sz, f);
  fclose(f);
  if (got == (size_t)sz) hsaco_parse_kmeta_mem(b, buf, got, k_first, k_last);
  free(buf);
}

backend *gpu_open(const model *m, const graph *g, const char *hsaco) {
  hip_load();
  HIP(H.Init(0));
  int n = 0;
  HIP(H.GetDeviceCount(&n));
  if (n < 1) ie_die("GPU backend: no HIP device");
  HIP(H.SetDevice(0));

  /* IE_KV_Q8=1: the q8_0 KV cache, whose kernels are in NAME_q8.hsaco next to NAME.hsaco (build-win.sh); IE_KV_Q4=1: the
   * 4-bit KV cache, NAME_q4.hsaco */
  const char *kqe = getenv("IE_KV_Q8"), *kq4e = getenv("IE_KV_Q4");
  char *q8path = NULL;
  if (kqe && kqe[0] == '1' && kq4e && kq4e[0] == '1') ie_die("IE_KV_Q8=1 and IE_KV_Q4=1: one KV cache format");
  if ((kqe && kqe[0] == '1') || (kq4e && kq4e[0] == '1')) {
    const char *sfx = kqe && kqe[0] == '1' ? "_q8.hsaco" : "_q4.hsaco", *vn = kqe && kqe[0] == '1' ? "IE_KV_Q8=1" : "IE_KV_Q4=1";
    const size_t hl = strlen(hsaco);
    if (hl < 6 || strcmp(hsaco + hl - 6, ".hsaco")) ie_die("%s: %s is not a .hsaco file", vn, hsaco);
    if (hl >= 9 && !strcmp(hsaco + hl - 9, sfx)) q8path = strdup(hsaco);
    else {
      q8path = malloc(hl + 4);
      memcpy(q8path, hsaco, hl - 6);
      strcpy(q8path + hl - 6, sfx);
    }
    hsaco = q8path;
  }
  FILE *f = fopen(hsaco, "rb");
  if (!f) ie_die("GPU backend: cannot open %s (build it with make)", hsaco);
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *img = malloc((size_t)sz);
  if (fread(img, 1, (size_t)sz, f) != (size_t)sz) ie_die("cannot read %s", hsaco);
  fclose(f);

  gpu_backend *b = calloc(1, sizeof *b);
  b->base.step = gpu_step;
  b->base.run = gpu_run;
  b->base.copy_rows = gpu_copy_rows;
  b->base.accept = gpu_accept;
  b->base.tree_ok = gpu_tree_ok;
  b->base.accept_tree = gpu_accept_tree;
  b->base.snap = gpu_snap;
  b->base.snap_io = gpu_snap_io;
  b->base.kv_io = gpu_kv_io;
  b->base.kv_io_async = gpu_kv_io_async;
  b->base.kv_io_sync = gpu_kv_io_sync;
  b->base.kv_io_unshuf = gpu_kv_io_unshuf;
  b->base.kv_ephem_copy = gpu_kv_ephem_copy;
  b->base.kv_trim = gpu_kv_trim;
  b->base.snap_f32b = (size_t)m->n_rec * m->n_vh * m->sd * m->sd * 4;
  b->base.host_alloc = gpu_host_alloc;
  b->base.host_free = gpu_host_free;
  b->base.read_rows = gpu_read_rows;
  b->base.topk = gpu_topk;
  b->base.set_rope = gpu_set_rope;
  b->base.synth_kv_seed = gpu_synth_kv_seed;
  b->base.close = gpu_close;
  b->m = m;
  b->g = g;
  b->live_snap = -1;
  b->live_hbuf = -1;
  b->q16_ready_op = -1;
  b->ds.frnn_prev_valid = 0;
  HIP(H.ModuleLoadData(&b->mod, img));
#ifndef _WIN32
  {
    const char *mse = getenv("IE_MAIN_STREAM");
    if (!(mse && mse[0] == '0') && H.StreamCreateWithFlags) {
      if (H.StreamCreateWithFlags(&b->main_stream, 1u) == 0 && b->main_stream)
        cur_stream = b->main_stream;
    }
  }
#endif
  for (int i = 0; i < K_SALUKI_LORA_B; i++) {
    if (i == K_ATTN_LONG) { /* optional: a code object without it keeps the older attention kernels; heads of 128: ie_attn_long128 */
      b->has_long = H.ModuleGetFunction(&b->k[i], b->mod, m->hd == 128u ? "ie_attn_long128" : kname[i]) == 0;
      continue;
    }
    if (i == K_TOPK_MAX || i == K_TOPK_SEL) { /* optional: a code object without them keeps ie_topk_part + ie_topk_merge */
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      if (i == K_TOPK_MAX) b->has_topk_fast = ok;
      else b->has_topk_fast &= ok;
      continue;
    }
    if (i == K_ATTN_PL) { /* optional too (not in the f32 KV build): prompt chunks keep ie_attn_fa2 */
      b->has_pl = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_IQ4XS_TR8) { /* optional: without it IQ4_XS keeps ie_gemv_iq4xsq8_tr */
      b->has_iq4tr8 = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_Q8_TS) { /* optional: without it small Q8 GEMVs keep ie_gemv_q8q8_t */
      b->has_q8ts = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GEMV_Q4K_TS16 && i <= K_GEMV_Q6K_TS4) { /* optional: without them 9 to 16 tokens keep the _tr kernels */
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_ts16 = i == K_GEMV_Q4K_TS16 ? ok : b->has_ts16 && ok;
      continue;
    }
    if (i == K_COPY_LIST) { /* optional: without it no tree verify */
      b->has_cl = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_DF_ATTN_G) { /* optional: without it DFlash keeps ie_df_attn */
      b->has_dfg = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_ATTN_SPLIT_TP) { /* optional: without it verifies use ie_attn_split_t */
      b->has_split_tp = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_ATTN_LONG_E) { /* optional: without it every launch uses ie_attn_long */
      b->has_long_e = H.ModuleGetFunction(&b->k[i], b->mod, m->hd == 128u ? "ie_attn_long128_e" : kname[i]) == 0;
      continue;
    }
    if (i == K_ATTN_LONG_MP) { /* optional: single-KV-pass multi-pair-group Q8 long attention */
      b->has_long_mp = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_RAW_TR8_M) { /* optional: without it every raw GEMV has its own launch */
      b->has_tr8m = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_RAW_TR4_M) { /* optional: without it 2 to 4 tokens launch each raw GEMV apart */
      b->has_tr4m = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GEMV_RAW_SWIGLU && i <= K_GEMV_RAW_SWIGLU_TR8) { /* optional: fused raw gate + up + SwiGLU + Q8 */
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_raw_swiglu = i == K_GEMV_RAW_SWIGLU ? ok : b->has_raw_swiglu && ok;
      continue;
    }
    if (i == K_GDN1P) { /* optional: without it ie_gdn1 */
      b->has_gdn1p = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_QKN_ROPE_KV_ROT || i == K_ATTN_UNROT) { /* optional: IE_KV_ROT=1 needs both */
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->kvrot = i == K_QKN_ROPE_KV_ROT ? ok : b->kvrot && ok;
      continue;
    }
    if (i == K_GEMV_IQ4XS_TR16) {
      b->has_iq4tr16 = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GEMM_RAW32_Q2K && i <= K_GEMM_RAW32_IQ3S) {
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_rq32 = i == K_GEMM_RAW32_Q2K ? ok : b->has_rq32 && ok;
      continue;
    }
    if (i == K_GEMM_RQ_SWIGLU) {
      b->has_rq_swiglu = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GEMM_RQ_T16_Q2K && i <= K_GEMM_RQ_T16_IQ3S) {
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_rqt16 = i == K_GEMM_RQ_T16_Q2K ? ok : b->has_rqt16 && ok;
      continue;
    }
    if (i == K_GEMM_RQ_T16_M) {
      b->has_rqt16_m = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMM_RQ_T16_SWIGLU) {
      b->has_rqt16_swiglu = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GDN_PREP_RING && i <= K_GDN_SEQ_WMMA_GNORM) {
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_gdn_wmma = i == K_GDN_PREP_RING ? ok : b->has_gdn_wmma && ok;
      continue;
    }
    if (i == K_RMSNORM_MT) {
      b->has_norm_mt = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_MTP_PRENORM_Q8) {
      b->has_mtp_prenorm = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i >= K_GEMV_RAW_Q2K_TR16 && i <= K_GEMV_RAW_IQ3S_TR16) {
      const int ok = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      b->has_tr16 = i == K_GEMV_RAW_Q2K_TR16 ? ok : b->has_tr16 && ok;
      continue;
    }
    if (i == K_GEMV_RAW_TR16_M) {
      b->has_tr16m = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_RAW_SWIGLU_TR16) {
      b->has_swiglu_tr16 = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_Q_SCALE_F16) {
      b->has_q_scale_f16 = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    if (i == K_GEMV_Q4K_SWIGLU) {
      b->has_q4k_swiglu = H.ModuleGetFunction(&b->k[i], b->mod, kname[i]) == 0;
      continue;
    }
    HIP(H.ModuleGetFunction(&b->k[i], b->mod, kname[i]));
  }
  hsaco_parse_kmeta_mem(b, (const uint8_t *)img, (size_t)sz, 0, K_SALUKI_LORA_B);
  free(img);
  const char *saluki_path = getenv("IE_SALUKI_KERNELS");
  const char *saluki_mask = getenv("IE_SALUKI_KERNEL_MASK");
  const char *saluki_mask_hi = getenv("IE_SALUKI_KERNEL_MASK_HI");
  const u32 saluki_base_bits = (u32)(K_SALUKI_RQ128_Q2K - K_SALUKI_LORA_B);          /* bits 0..20 */
  const u32 saluki_ext_bits = (u32)(K_SALUKI_END - K_SALUKI_ATTN_PL);                 /* bits 23..30 (R8), 31..42 (R9), 43..56 (R10), 57..66 (R11) */
  const u32 saluki_total_bits = saluki_base_bits + 2u + saluki_ext_bits;             /* 67 bits (0..66) */
  const uint64_t saluki_all_lo = saluki_total_bits >= 64u ? ~0ULL : ((1ULL << (saluki_total_bits & 63u)) - 1ULL);
  const uint64_t saluki_all_hi = saluki_total_bits <= 64u ? 0ULL :
                                 (saluki_total_bits >= 128u ? ~0ULL : ((1ULL << ((saluki_total_bits - 64u) & 63u)) - 1ULL));
  const uint64_t saluki_r8 = (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ2S_PIPE - K_SALUKI_ATTN_PL))) - 1ULL; /* 2147483647 */
  const uint64_t saluki_r9_win3 = saluki_r8                                          /* 283467841535 (R8 + 3 promoted R9 winners) */
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ2S_PIPE - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ3S_PIPE - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_IQ3XXS_TR9_PIPE1 - K_SALUKI_ATTN_PL)));
  const uint64_t saluki_r10_win8 = saluki_r9_win3                                    /* 39943341881688063 = 0x8de841ffffffff (R9-win3 + 8 promoted R10 winners) */
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ2XXS_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ1S_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_ATTN_PL_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_ATTN_LONG_MP_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_ATTN_LONG_MP_TR_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_IQ2XXS_TR9_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_IQ1S_TR9_R10 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_IQ1M_TR9_R10 - K_SALUKI_ATTN_PL)));
  const uint64_t saluki_r11_win8_lo = saluki_r10_win8                                /* 0x7e8de841ffffffff (R10-win8 + R11 bits 57..62) */
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ2XXS_R11 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_RQ128_IQ2S_R11 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_GEMM_Q8R_R11 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_QKN_ROPE_KV_R11 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_ATTN_LONG_MP_R11 - K_SALUKI_ATTN_PL)))
    | (1ULL << (saluki_base_bits + 2u + (u32)(K_SALUKI_GDN_WY_WMMA_R11 - K_SALUKI_ATTN_PL)));
  const uint64_t saluki_r11_win8_hi =                                                /* 0x6 (R11 bits 65, 66 -> combined 0x67e8de841ffffffff) */
      (1ULL << ((saluki_base_bits + 2u + (u32)(K_SALUKI_LORA_B_R11 - K_SALUKI_ATTN_PL)) - 64u))
    | (1ULL << ((saluki_base_bits + 2u + (u32)(K_SALUKI_TOPK_R11 - K_SALUKI_ATTN_PL)) - 64u));
  const uint64_t saluki_default_lo = saluki_r11_win8_lo;                             /* 64 adapted kernels (R11-win8) */
  const uint64_t saluki_default_hi = saluki_r11_win8_hi;
  uint64_t mask_lo = saluki_default_lo, mask_hi = saluki_default_hi;
  int saluki_mask_hex128 = 0;
  if (saluki_mask) {
    const char *p = saluki_mask;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
      p += 2;
      mask_lo = 0ULL;
      mask_hi = 0ULL;
      u32 hex_digits = 0u;
      for (; *p; p++) {
        uint64_t nib;
        if (*p >= '0' && *p <= '9') nib = (uint64_t)(*p - '0');
        else if (*p >= 'a' && *p <= 'f') nib = (uint64_t)(*p - 'a' + 10);
        else if (*p >= 'A' && *p <= 'F') nib = (uint64_t)(*p - 'A' + 10);
        else break;
        mask_hi = (mask_hi << 4) | (mask_lo >> 60);
        mask_lo = (mask_lo << 4) | nib;
        hex_digits++;
      }
      saluki_mask_hex128 = (hex_digits > 16u);
    } else {
      mask_lo = (uint64_t)strtoull(saluki_mask, NULL, 0);
      mask_hi = 0ULL;
    }
  }
  if (!saluki_mask_hex128 && saluki_mask_hi && *saluki_mask_hi) {
    mask_hi = (uint64_t)strtoull(saluki_mask_hi, NULL, 0);
  }
  if (saluki_path && *saluki_path && strcmp(saluki_path, "0") &&
      ((mask_lo & saluki_all_lo) | (mask_hi & saluki_all_hi))) {
    if (H.ModuleLoad(&b->saluki_mod, saluki_path) == 0) {
      for (int i = K_SALUKI_LORA_B; i < K_SALUKI_END; i++) {
        u32 b_idx;
        if (i < K_SALUKI_RQ128_Q2K) b_idx = (u32)(i - K_SALUKI_LORA_B);
        else if (i < K_SALUKI_RQ64_Q2K) b_idx = saluki_base_bits;                    /* bit 21 = 2097152: all 8 rq128 */
        else if (i < K_SALUKI_ATTN_PL) b_idx = saluki_base_bits + 1u;                /* bit 22 = 4194304: all 8 rq64 */
        else b_idx = saluki_base_bits + 2u + (u32)(i - K_SALUKI_ATTN_PL);            /* bits 23..30: R8; 31..42: R9; 43..56: R10; 57..66: R11 */
        const int bit_on = (b_idx < 64u) ? ((mask_lo & (1ULL << (b_idx & 63u))) != 0ULL)
                         : (b_idx < 128u) ? ((mask_hi & (1ULL << ((b_idx - 64u) & 63u))) != 0ULL)
                                          : 0;
        hipFunction_t fn;
        if (bit_on &&
            H.ModuleGetFunction(&fn, b->saluki_mod, kname[i]) == 0) {
          b->k[i] = fn;
          fprintf(stderr, "gpu: enabled %s\n", kname[i]);
        }
      }
      hsaco_parse_kmeta_file(b, saluki_path, K_SALUKI_LORA_B, K_SALUKI_END);
    } else {
      fprintf(stderr, "gpu: could not load optional kernels %s; using base module\n", saluki_path);
      b->saluki_mod = NULL;
    }
  }
  /* Auto-load architecture-agnostic 1-launch ie_saluki_topk_r11 when Saluki module wasn't explicitly set (IE_TOPK_R11=0: off). */
  if (!b->k[K_SALUKI_TOPK_R11] && !(saluki_path && *saluki_path) && !(saluki_mask && !mask_lo && !mask_hi) &&
      !(getenv("IE_TOPK_R11") && getenv("IE_TOPK_R11")[0] == '0')) {
    char tk_auto[1024];
    const char *tk_path = NULL;
    const char *sl1 = strrchr(hsaco, '/'), *sl2 = strrchr(hsaco, '\\');
    const char *sl = sl1 && sl2 ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
    if (sl) {
      const size_t dlen = (size_t)(sl - hsaco) + 1u;
      if (dlen + sizeof("ie_saluki_kernels.hsaco") < sizeof(tk_auto)) {
        memcpy(tk_auto, hsaco, dlen);
        strcpy(tk_auto + dlen, "ie_saluki_kernels.hsaco");
        tk_path = tk_auto;
      }
    } else {
      tk_path = "ie_saluki_kernels.hsaco";
    }
    if (tk_path && !b->saluki_mod && H.ModuleLoad(&b->saluki_mod, tk_path) != 0) b->saluki_mod = NULL;
    if (b->saluki_mod) {
      hipFunction_t fn;
      if (H.ModuleGetFunction(&fn, b->saluki_mod, kname[K_SALUKI_TOPK_R11]) == 0) {
        b->k[K_SALUKI_TOPK_R11] = fn;
        fprintf(stderr, "gpu: enabled %s\n", kname[K_SALUKI_TOPK_R11]);
        if (tk_path) hsaco_parse_kmeta_file(b, tk_path, K_SALUKI_TOPK_R11, K_SALUKI_TOPK_R11 + 1);
      }
    }
  }
  int req_glob_kv_mode = 0, req_ds_rope_otf = 0;
  u32 req_glob_kv_rot = 0u;
  if (m->arch == ARCH_INKLING2) {
    const char *gkve = getenv("IE_INK_GLOB_KV");
    if (gkve && *gkve && strcmp(gkve, "f16") != 0 && strcmp(gkve, "0") != 0) {
      if (strcmp(gkve, "q4") == 0) {
        req_glob_kv_mode = 2;
        req_glob_kv_rot = 0u;
      } else if (strcmp(gkve, "q4k") == 0 || strcmp(gkve, "q4krot") == 0) {
        req_glob_kv_mode = 2;
        req_glob_kv_rot = 1u;
      } else if (strcmp(gkve, "q4rot") == 0) {
        req_glob_kv_mode = 2;
        req_glob_kv_rot = 3u;
      } else {
        ie_die("IE_INK_GLOB_KV: unsupported mode '%s' (expected f16, q4, q4k, q4rot)", gkve);
      }
    }
    if (g->ds_feat >= 0 && m->ds) {
      const char *droe = getenv("IE_DS_ROPE_OTF");
      if (droe && *droe) req_ds_rope_otf = (droe[0] != '0');
      else req_ds_rope_otf = (g->n_ctx >= 131072u) ? 1 : 0;
    }
  }
  {
    const char *ink_env = getenv("IE_INKLING_KERNELS");
    uint64_t ink_mask = 0ULL, ink_mask2 = 0ULL, ink_mask3 = 0ULL;
    ie_ink_parse_mask(&ink_mask, &ink_mask2, &ink_mask3);
    if (m->arch == ARCH_INKLING2) {
      if (req_glob_kv_mode == 2) {
        ink_mask3 |= (1ULL << (153u - 128u));
        const char *wve = getenv("IE_INK_Q4_WMMA_VER");
        if (!(wve && wve[0] == '0')) ink_mask3 |= (1ULL << (155u - 128u)); /* R59 promoted default */
        const char *pse = getenv("IE_INK_Q4_PF_SPLIT");
        if (!(pse && pse[0] == '0')) ink_mask3 |= (1ULL << (158u - 128u)); /* R60 promoted default */
        const char *pfe = getenv("IE_INK_Q4_PF_FAST");
        if (!(pfe && pfe[0] == '0')) ink_mask3 |= (1ULL << (162u - 128u)); /* R61 promoted default */
        const char *c1e = getenv("IE_INK_Q4_C1");
        if (!(c1e && c1e[0] == '0')) ink_mask3 |= (1ULL << (163u - 128u)); /* R65 promoted default */
        if (ink_h20_q4_want()) ink_mask3 |= (1ULL << (172u - 128u)); /* R89 H20 Q4-global-KV default ON */
        const char *tre = getenv("IE_INK_Q4_TREE");
        if (tre && tre[0] == '1') ink_mask3 |= (1ULL << (164u - 128u)) | (1ULL << (131u - 128u)); /* R68 opt-in */
      }
      {
        const char *te = getenv("IE_DS_TREE");
        if (te && atoi(te) > 0) {
          ink_mask3 |= (1ULL << (131u - 128u));
          if (req_glob_kv_mode == 2) ink_mask3 |= (1ULL << (164u - 128u));
        }
      }
      if (req_ds_rope_otf) ink_mask3 |= (1ULL << (154u - 128u));
      const char *mcse = getenv("IE_MOE_CACHE_SLOTS");
      if (mcse && *mcse && (strcmp(mcse, "auto") == 0 || strcmp(mcse, "AUTO") == 0 || atoi(mcse) > 0))
        ink_mask2 |= (1ULL << (91u - 64u));
      /* Wave 14 + Wave 15 kernel bits: each follows its own switch (ink_*_want() and ink_h*_exact() hold the defaults). */
      if (ink_h17_exact()) ink_mask3 |= (1ULL << (142u - 128u));
      if (ink_h21_exact()) ink_mask3 |= (1ULL << (143u - 128u));
      if (ink_iq4_repack_want()) ink_mask3 |= (1ULL << (144u - 128u));
      if (ink_q4k_repack_want()) ink_mask3 |= (1ULL << (145u - 128u));
      if (ink_q8_repack_want()) ink_mask3 |= (1ULL << (146u - 128u));
      if (ink_q8_multi3_want()) ink_mask3 |= (1ULL << (148u - 128u));
      if (ink_flute_l0lut_want()) ink_mask3 |= (1ULL << (149u - 128u));
      if (ink_q8_streamk_want()) ink_mask3 |= (1ULL << (150u - 128u));
      if (ink_pf_polish_r13_want() || ink_router_r13_mode() > 0) ink_mask3 |= (1ULL << (151u - 128u));
      if (ink_attn_poly_r13_want()) ink_mask3 |= (1ULL << (152u - 128u));
      if (ink_dcache_unshuf_want()) ink_mask3 |= (1ULL << (160u - 128u));
      if (ink_ephem_fast_want()) ink_mask3 |= (1ULL << (161u - 128u));
      /* Round 17 256K kernels (bits 166..171): 166, 170 and 171 are on unless their switch is 0; 167..169 are opt-in. */
      if (ink_r17_ds_qkv_want()) ink_mask3 |= (1ULL << (166u - 128u));
      if (ink_r17_flute_ver_want()) ink_mask3 |= (1ULL << (167u - 128u));
      if (ink_r17_q4_ver_want() && req_glob_kv_mode == 2) ink_mask3 |= (1ULL << (168u - 128u));
      if (ink_r17_swa_pf_want()) ink_mask3 |= (1ULL << (169u - 128u));
      if (ink_r17_flute_pf64_mode() > 0) ink_mask3 |= (1ULL << (170u - 128u));
      if (ink_r17_iq4_pf64_want()) ink_mask3 |= (1ULL << (171u - 128u));
    }
    {
      const char *ge = getenv("IE_INKLING_GRAPH"), *pe = getenv("IE_INKLING_PWGRAPH");
      if (m->arch == ARCH_INKLING2 && ink_mask != 0ULL &&
          ((ge && atoi(ge) > 0) || (pe && pe[0] == '1')))
        ink_mask |= (1ULL << 26) | (1ULL << 33) | (1ULL << 34) | (1ULL << 35);
    }
    b->ink_mask = ink_mask;
    b->ink_mask2 = ink_mask2;
    b->ink_mask3 = ink_mask3;
    char ink_auto[1024];
    const char *ink_path = NULL;
    if (ink_env && *ink_env) {
      if (strcmp(ink_env, "0") != 0) ink_path = ink_env;
    } else if (m->arch == ARCH_INKLING2) {
      const char *sl1 = strrchr(hsaco, '/'), *sl2 = strrchr(hsaco, '\\');
      const char *sl = sl1 && sl2 ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
      if (sl) {
        const size_t dlen = (size_t)(sl - hsaco) + 1u;
        if (dlen + sizeof("ie_inkling_kernels.hsaco") < sizeof(ink_auto)) {
          memcpy(ink_auto, hsaco, dlen);
          strcpy(ink_auto + dlen, "ie_inkling_kernels.hsaco");
          ink_path = ink_auto;
        }
      } else {
        ink_path = "ie_inkling_kernels.hsaco";
      }
    }
    if (ink_path && (ink_mask | ink_mask2 | ink_mask3)) {
      if (H.ModuleLoad(&b->inkling_mod, ink_path) == 0) {
        for (int i = K_INK_REL_ATTN_PF; i < K_N; i++) {
          const u32 bi = (u32)ink_bit[i - K_INK_REL_ATTN_PF];
          const int bit_on = (bi < 64u)  ? (((ink_mask  >> bi) & 1ULL) != 0ULL)
                           : (bi < 128u) ? (((ink_mask2 >> (bi - 64u)) & 1ULL) != 0ULL)
                           : (bi < 192u) ? (((ink_mask3 >> (bi - 128u)) & 1ULL) != 0ULL) : 0;
          hipFunction_t fn;
          if (bit_on && H.ModuleGetFunction(&fn, b->inkling_mod, kname[i]) == 0) {
            b->k[i] = fn;
          }
        }
        if (ink_mask3)
          fprintf(stderr, "gpu: loaded %s (mask 0x%llx) mask2 0x%llx mask3 0x%llx\n", ink_path,
                  (unsigned long long)ink_mask, (unsigned long long)ink_mask2, (unsigned long long)ink_mask3);
        else if (ink_mask2)
          fprintf(stderr, "gpu: loaded %s (mask 0x%llx) mask2 0x%llx\n", ink_path,
                  (unsigned long long)ink_mask, (unsigned long long)ink_mask2);
        else
          fprintf(stderr, "gpu: loaded %s (mask 0x%llx)\n", ink_path, (unsigned long long)ink_mask);
        hsaco_parse_kmeta_file(b, ink_path, K_INK_REL_ATTN_PF, K_N);
      } else {
        b->inkling_mod = NULL;
      }
    }
    b->use_packed_args = (getenv("IE_HIP_PACKED_ARGS") && getenv("IE_HIP_PACKED_ARGS")[0] == '1');
    {
      u32 ok_cnt = 0u, loaded_cnt = 0u;
      for (int i = 0; i < K_N; i++) {
        if (!b->k[i]) continue;
        loaded_cnt++;
        if (b->kmeta[i].ok) ok_cnt++;
      }
      const char *pde = getenv("IE_HIP_PACKED_ARGS_DEBUG");
      if ((pde && pde[0] == '1') || (b->use_packed_args && ok_cnt < loaded_cnt)) {
        fprintf(stderr, "gpu: packed launch args %s (%u/%u loaded kernels verified)\n",
                b->use_packed_args ? "enabled" : "disabled", ok_cnt, loaded_cnt);
        for (int i = 0; i < K_N; i++)
          if (b->k[i] && !b->kmeta[i].ok)
            fprintf(stderr, "gpu: kmeta missing/unverified for %s -> legacy void** fallback\n", kmeta_loaded_name(b->m, i));
      }
    }
    if (m->arch == ARCH_INKLING2) {
      HIP(H.Malloc((void **)&b->ink_ctx_dev, 16u));
      HIP(H.HostMalloc((void **)&b->ink_ctx_host, 64u, 0));
      b->ink_ctx_host[0] = 0u;
      b->ink_ctx_host[1] = 0u;
      b->ink_ctx_host[2] = 0u;
      HIP(H.Malloc((void **)&b->ink_sp_sync, 16u));
      HIP(H.Memset(b->ink_sp_sync, 0, 16u));
      if (b->k[K_INK_SUBSPAN_GLUE_R8]) {
        const size_t sp_bytes = 64u * 16u * 80u;
        HIP(H.Malloc(&b->ink_sp_dev, sp_bytes));
        if (H.HostMalloc(&b->ink_sp_pin, sp_bytes, 0) != 0) b->ink_sp_pin = NULL;
        for (u32 k = 0; k < 64u; k++) HIP(ie_event_create_notiming(&b->ink_sp_ev[k]));
      }
      b->ink_toks_cap = g->T ? g->T : 16u;
      b->ink_toks_slot = g->T > 512u ? g->T : 512u;
      HIP(H.Malloc((void **)&b->ink_toks_dev, (size_t)b->ink_toks_cap * 4u));
      if (H.HostMalloc((void **)&b->ink_toks_pin, (size_t)16u * b->ink_toks_slot * 4u, 0) != 0) b->ink_toks_pin = NULL;
      if (b->ink_toks_pin) {
        for (u32 k = 0; k < 16u; k++) HIP(ie_event_create_notiming(&b->ink_toks_ev[k]));
      }
      const u32 lc_tiles = (g->T + 63u) / 64u;
      const size_t lc_cb = (size_t)(4u * (lc_tiles ? lc_tiles : 1u)) * 4u;
      HIP(H.Malloc((void **)&b->ink_lc_count, lc_cb));
      HIP(H.Memset(b->ink_lc_count, 0, lc_cb));
    }
  }
  {
    hipFunction_t f;
    b->kvq8 = H.ModuleGetFunction(&f, b->mod, "ie_kv_q8") == 0;
    b->kvq4 = H.ModuleGetFunction(&f, b->mod, "ie_kv_q4") == 0;
    b->kvb = b->kvq8 || b->kvq4 ? 1u : H.ModuleGetFunction(&f, b->mod, "ie_kv_f16") == 0 ? 2u : 4u;
    if (kqe && kqe[0] == '1' && !b->kvq8) ie_die("IE_KV_Q8=1: %s has no q8 KV kernels", hsaco);
    if (kq4e && kq4e[0] == '1' && !b->kvq4) ie_die("IE_KV_Q4=1: %s has no 4-bit KV kernels", hsaco);
    b->kvrowb = b->kvq4   ? (size_t)m->n_kv * (m->hd / 2u + m->hd / 8u)
                : b->kvq8 ? (size_t)m->n_kv * (m->hd + m->hd / 16u)
                          : (size_t)m->n_kv * m->hd * b->kvb;
    b->kv_glob_rowb = b->kvrowb;
    if (req_glob_kv_mode == 2) {
      if (b->kvq8 || b->kvq4 || b->kvb != 2u)
        ie_die("IE_INK_GLOB_KV=q4*: requires f16 base KV module (IE_KV_Q8=0, IE_KV_Q4=0)");
      if (m->hd != 128u || m->n_kv == 0u || m->n_head != m->n_kv * 3u)
        ie_die("IE_INK_GLOB_KV=q4*: requires hd=128 and GQA 3:1 (hd=%u n_head=%u n_kv=%u)", m->hd, m->n_head, m->n_kv);
      if (!b->k[K_INK_KV_STORE_GLOB_Q4_R14] || !b->k[K_INK_REL_ATTN_DEC_GLOB_Q4_R14] ||
          !b->k[K_INK_REL_ATTN_VER_GLOB_Q4_R14] || !b->k[K_INK_REL_ATTN_PF_GLOB_Q4_R14])
        ie_die("IE_INK_GLOB_KV=q4*: required ie_inkling_*_glob_q4_r14 kernels missing from ie_inkling_kernels.hsaco");
      b->ink_glob_kv_mode = 2;
      b->ink_glob_kv_rot = req_glob_kv_rot;
      b->kv_glob_rowb = (size_t)m->n_kv * 72u;
      b->base.kv_fmt_tag = (2u << 4) | b->ink_glob_kv_rot;
      fprintf(stderr, "gpu: inkling2 global-only KV cache Q4_0 (rot=%u, %zu B/pos/layer vs %zu B f16; SWA stays f16)\n",
              b->ink_glob_kv_rot, b->kv_glob_rowb, b->kvrowb);
    }
    /* the disk prompt cache's rows (kv_io): the layers whose cache holds every position; a sliding window layer's ring
     * goes with the snapshot instead (gpu_snap_io) */
    u32 n_full_kv = 0;
    for (u32 i = 0; i < m->n_kvl; i++) n_full_kv += g->kv_len[i] >= g->n_ctx;
    b->base.kv_rowb = b->kv_glob_rowb * 2u * n_full_kv;
    const char *mk_env = getenv("IE_MK");
    const char *mki_env = m->arch == ARCH_INKLING2 ? getenv("IE_MK_INKLING") : NULL;
    const int mk_req = mki_env ? (mki_env[0] == '1') : (mk_env && mk_env[0] == '1');
    if (b->kvq4) { /* hd / 2 bytes of nibbles and hd / 32 pairs of fp16 (d, m) per head: value = fmaf(q, d, m) */
      if ((m->arch != ARCH_QWEN35 && m->arch != ARCH_INKLING2 && !m->qk_norm) || m->hd % 32u || m->hd > 256u) /* qwen35, qwen3, inkling2 */
        ie_die("IE_KV_Q4=1: the 4-bit KV cache is for the qwen35 and qwen3 architectures with head size a multiple of 32 up to 256 (this model: arch %d, head size %u)",
               (int)m->arch, (unsigned)m->hd);
      if (mk_req) ie_die("IE_KV_Q4=1 does not work with the megakernel (IE_MK=1 / IE_MK_INKLING=1): its attention reads an fp16 cache");
      fprintf(stderr, "gpu: KV cache 4 bit (%zu bytes per position and layer, q8_0: %zu, fp16: %zu)\n", b->kvrowb,
              (size_t)m->n_kv * (m->hd + m->hd / 16u), (size_t)m->n_kv * m->hd * 2u);
    }
    if (b->kvq8) {
      /* q8 rows: hd int8 values + hd / 32 fp16 scales per head; the converted kernels are the qwen35 ones */
      if ((m->arch != ARCH_QWEN35 && m->arch != ARCH_INKLING2 && !m->qk_norm) || m->hd % 32u || m->hd > 256u) /* qwen35, qwen3, inkling2 */
        ie_die("IE_KV_Q8=1: the q8 KV cache is for the qwen35 and qwen3 architectures with head size a multiple of 32 up to 256 (this model: arch %d, head size %u)",
               (int)m->arch, (unsigned)m->hd);
      if (mk_req) ie_die("IE_KV_Q8=1 does not work with the megakernel (IE_MK=1 / IE_MK_INKLING=1): its attention reads an fp16 cache");
      fprintf(stderr, "gpu: KV cache q8_0 (%zu bytes per position and layer, fp16: %zu)\n", b->kvrowb,
              (size_t)m->n_kv * m->hd * 2u);
    }
    { /* IE_KV_ROT=1: the rotated KV cache (Walsh-Hadamard per head; off by default) */
      const char *re = getenv("IE_KV_ROT");
      const int want = re && re[0] == '1';
      if (want && !b->kvrot) ie_die("IE_KV_ROT=1: %s has no ie_qkn_rope_kv_rot / ie_attn_unrot", hsaco);
      if (want && (m->arch != ARCH_QWEN35 || m->hd < 32u || m->hd > 256u || (m->hd & (m->hd - 1u))))
        ie_die("IE_KV_ROT=1: for the qwen35 architecture with a power-of-two head size 32 .. 256 (head size %u)", (unsigned)m->hd);
      if (want && mk_req) ie_die("IE_KV_ROT=1 does not work with the megakernel (IE_MK=1 / IE_MK_INKLING=1)");
      b->kvrot = want;
      if (want) fprintf(stderr, "gpu: KV cache rotated (Walsh-Hadamard, %u values per head)\n", (unsigned)m->hd);
    }
    if (mk_req && m->arch == ARCH_INKLING2 && b->kvb != 2u)
      ie_die("IE_MK / IE_MK_INKLING requires an f16 KV module (kvb=%u)", b->kvb);
  }
  free(q8path);
  /* The megakernel (IE_MK=1; off by default: separate launches are faster
   * on gfx1201, research/raw-gemv-experiments.md): decode steps (ie_mk.hsaco) and
   * verify runs (ie_mk_mtp.hsaco) through it; the files next to the kernels. IE_MK_NP,
   * IE_MK_NP_MTP: the workgroups, default 128: two per CU, the most that are
   * resident with 192 VGPRs and 14 KB of LDS (the hardware places a
   * workgroup in one CU: the occupancy query, per WGP, says 4) */
  /* IE_MK=1 (or IE_MK_INKLING=1 for Inkling-2; IE_MK_INKLING=0 forces off): on. Never enabled for non-f16/rotated KV. */
  const char *mke = getenv("IE_MK");
  const char *mkie = m->arch == ARCH_INKLING2 ? getenv("IE_MK_INKLING") : NULL;
  int mkon = mkie ? (mkie[0] == '1') : (mke && mke[0] == '1');
  if (b->kvq8 || b->kvq4 || b->kvb != 2u || b->kvrot) mkon = 0;
  if (mkon) {
    const char *sl = strrchr(hsaco, '/'), *sb = strrchr(hsaco, '\\');
    if (!sl || (sb && sb > sl)) sl = sb;
    const size_t dl = sl ? (size_t)(sl - hsaco + 1) : 0;
    for (int st = 0; st < MK_NSETS && mkon; st++) {
      if (!mk_need(m, st)) continue;
      char *path = malloc(dl + 32);
      memcpy(path, hsaco, dl);
      strcpy(path + dl, mk_file[st]);
      FILE *mf = fopen(path, "rb");
      if (!mf) fprintf(stderr, "gpu: megakernel off (no %s)\n", path), mkon = 0;
      else fclose(mf);
      free(path);
    }
  }
  if (mkon) {
    const char *sl = strrchr(hsaco, '/'), *sb = strrchr(hsaco, '\\');
    if (!sl || (sb && sb > sl)) sl = sb;
    const size_t dl = sl ? (size_t)(sl - hsaco + 1) : 0;
    for (int st = 0; st < MK_NSETS; st++) {
      if (!mk_need(m, st)) {
        mk.off[st] = 1;
        continue;
      }
      char *path = malloc(dl + 32);
      memcpy(path, hsaco, dl);
      strcpy(path + dl, mk_file[st]);
      FILE *mf = fopen(path, "rb");
      if (!mf) ie_die("IE_MK: cannot open %s (make %s)", path, path);
      fseek(mf, 0, SEEK_END);
      const long ms = ftell(mf);
      fseek(mf, 0, SEEK_SET);
      char *mi = malloc((size_t)ms);
      if (fread(mi, 1, (size_t)ms, mf) != (size_t)ms) ie_die("cannot read %s", path);
      fclose(mf);
      HIP(H.ModuleLoadData(&mk.mod[st], mi));
      free(mi), free(path);
      HIP(H.ModuleGetFunction(&mk.f[st], mk.mod[st], "ie_mk"));
    }
    const char *skip = getenv("IE_MK_SKIP"); /* debug: kernels launched as usual (comma list) */
    for (int i = 0; i < K_N; i++) {
      mk.id[i] = -1;
      for (int j = 0; j < MK_N; j++)
        if (!strcmp(kname[i], mk_names[j])) mk.id[i] = j;
      if (skip) {
        const char *q = strstr(skip, kname[i]);
        const size_t kl = strlen(kname[i]);
        if (q && (q[kl] == ',' || q[kl] == 0) && (q == skip || q[-1] == ',')) mk.id[i] = -1;
      }
    }
    mk.np[MKSET_DECODE] = getenv("IE_MK_NP") ? (u32)atoi(getenv("IE_MK_NP")) : 128u;
    mk.np[MKSET_MTP] = getenv("IE_MK_NP_MTP") ? (u32)atoi(getenv("IE_MK_NP_MTP")) : 128u;
    mk.np[MKSET_FLINT] = mk.np[MKSET_FLINTL] = mk.np[MKSET_DECODE];
    mk.np[MKSET_INKLING] = getenv("IE_MK_NP") ? (u32)atoi(getenv("IE_MK_NP")) : 96u;
    mk.np[MKSET_INKLING_VER] = getenv("IE_MK_NP_MTP") ? (u32)atoi(getenv("IE_MK_NP_MTP")) : mk.np[MKSET_INKLING];
    /* IE_MK_MTP: 3 (default) verify runs only, 1 verify runs and drafts, 2 drafts only, 0 neither
     * (measured, MTP code 7 drafts: launches 94.2, 3: 99.2, 1: 98.4 tokens/s; a draft has
     * few launches, and a cooperative launch costs more than an ordinary one) */
    mk.mtp = getenv("IE_MK_MTP") ? atoi(getenv("IE_MK_MTP")) : 3;
    mk.light = !getenv("IE_MK_LIGHT") || atoi(getenv("IE_MK_LIGHT")) != 0;
    mk.free = !getenv("IE_MK_FREE") || atoi(getenv("IE_MK_FREE")) != 0; /* 0: the waves meet before every body */
    mk.pfall = getenv("IE_MK_PFALL") != NULL;
    mk.join = !getenv("IE_MK_JOIN") || atoi(getenv("IE_MK_JOIN")) != 0;
    /* IE_MK_PF (MB): in the barriers after small kernels the waiting workgroups prefetch the next GEMV's weights;
     * default 0 for Inkling-2 (off), 16 for others. */
    const u32 pf_def = m->arch == ARCH_INKLING2 ? 0u : 16u;
    mk.pf = (getenv("IE_MK_PF") ? (u32)atoi(getenv("IE_MK_PF")) : pf_def) << 20;
    for (int r = 0; r < MK_RING; r++) {
      HIP(H.HostMalloc((void **)&mk.ring[r], (size_t)MK_CAP * MK_CMD, 0));
      HIP(ie_event_create_notiming(&mk.ev[r]));
    }
    mk.cmd = mk.ring[0];
    HIP(H.HostMalloc((void **)&mk.hflag, 64, 0));
    *mk.hflag = 0;
    for (int r = 0; r < MK_RING; r++) HIP(H.Malloc(&mk.dring[r], (size_t)MK_CAP * MK_CMD));
    HIP(H.Malloc((void **)&mk.ws, 64));
    HIP(H.Memset(mk.ws, 0, 64));
    if (getenv("IE_MK_PROF")) {
      HIP(H.Malloc((void **)&mk.dprof, (size_t)MK_CAP * 8u));
      mk.hprof = malloc((size_t)MK_CAP * 8u);
    }
    /* Prepare a 2-noop command list (1 real mk_grid_sync_pf barrier) to prove all np workgroups are truly co-resident. */
    memset(mk.ring[0], 0, 2u * MK_CMD);
    const u32 noop_h[4] = {0u, 1u, 0u, 0u}; /* tot = gx * gy = 0 skips body; i=0 -> i=1 runs 1 grid barrier */
    memcpy(mk.ring[0], noop_h, sizeof noop_h);
    memcpy(mk.ring[0] + MK_CMD, noop_h, sizeof noop_h);
    HIP(H.Memcpy(mk.dring[0], mk.ring[0], 2u * MK_CMD, hipMemcpyHostToDevice));
    int coop_attr = -1; /* hipDeviceAttributeCooperativeLaunch: 0 = the platform cannot do it */
    if (H.DeviceGetAttribute) H.DeviceGetAttribute(&coop_attr, 10, 0);
    for (int st = 0; st < MK_NSETS; st++) {
      if (!mk_need(m, st)) continue;
      const int is_ink = st == MKSET_INKLING || st == MKSET_INKLING_VER;
      const char *npe = (st == MKSET_MTP || st == MKSET_INKLING_VER)
                            ? (getenv("IE_MK_NP_MTP") ? getenv("IE_MK_NP_MTP") : getenv("IE_MK_NP"))
                            : getenv("IE_MK_NP");
#ifdef _WIN32
      if (!npe && is_ink && mk.np[st] > 96u) mk.np[st] = 96u; /* WDDM safety cap: never exceed 96 blocks */
#endif
      if (coop_attr == 0) { /* Windows/WDDM: occupancy cap + real 2-noop 1-barrier co-residency probe */
        int cu = 0, occ = 0;
        if (!npe && H.DeviceGetAttribute && H.DeviceGetAttribute(&cu, 63, 0) == 0 && cu > 0 && H.ModuleOccupancy &&
            H.ModuleOccupancy(&occ, mk.f[st], 256, 0) == 0 && occ > 0) {
          const u32 fit = (u32)(is_ink ? (occ >= 2 ? occ - 1 : 1) : (occ >= 3 ? occ - 1 : occ)) * (u32)cu;
          if (fit < mk.np[st]) mk.np[st] = fit;
        }
        int ok = 0;
        for (;;) {
          HIP(H.Memset(mk.ws, 0, 64));
          u32 n2 = 2u, b0 = 0u;
          void *nul = NULL;
          void *a0[] = {&mk.dring[0], &n2, &mk.ws, &b0, &nul, &nul};
          hipError_t pe = H.ModuleLaunchKernel(mk.f[st], mk.np[st], 1, 1, 256, 1, 1, 0, cur_stream, a0, NULL);
          if (pe == 0) {
            HIP(H.DeviceSynchronize());
            u32 wsh[2] = {0u, 0u};
            HIP(H.Memcpy(wsh, mk.ws, 8u, hipMemcpyDeviceToHost));
            if (wsh[1] == 0u) { ok = 1; break; }
            fprintf(stderr, "gpu: %s barrier probe timed out at np=%u; stepping down\n", mk_setname[st], mk.np[st]);
          } else {
            fprintf(stderr, "gpu: %s plain launch refused at np=%u (%d)\n", mk_setname[st], mk.np[st], pe);
          }
          if (mk.np[st] > 96u) mk.np[st] = 96u;
          else if (mk.np[st] > 64u) mk.np[st] = 64u;
          else if (mk.np[st] > 32u) mk.np[st] = 32u;
          else break;
        }
        HIP(H.Memset(mk.ws, 0, 64));
        if (ok) {
          mk.nocoop[st] = 1;
          fprintf(stderr, "gpu: %s runs: no cooperative launch on this platform (attribute 0); plain launch of %u "
                          "workgroups (occupancy %d x %d CUs, barrier probe ok)\n", mk_setname[st], mk.np[st], occ, cu);
          continue;
        }
        fprintf(stderr, "gpu: megakernel off for %s runs (co-residency probe failed)\n", mk_setname[st]);
        mk.off[st] = 1;
        continue;
      }
      for (;;) {
        HIP(H.Memset(mk.ws, 0, 64));
        u32 n2 = 2u, b0 = 0u;
        void *nul = NULL;
        void *a0[] = {&mk.dring[0], &n2, &mk.ws, &b0, &nul, &nul};
        hipError_t ce = H.ModuleLaunchCooperativeKernel(mk.f[st], mk.np[st], 1, 1, 256, 1, 1, 0, cur_stream, a0);
        if (getenv("IE_MK_DEBUG")) fprintf(stderr, "mk probe %s np=%u -> %d (%s)\n", mk_setname[st], mk.np[st], ce, H.GetErrorString ? H.GetErrorString(ce) : "?");
        if (ce == 0) {
          HIP(H.DeviceSynchronize());
          u32 wsh[2] = {0u, 0u};
          HIP(H.Memcpy(wsh, mk.ws, 8u, hipMemcpyDeviceToHost));
          if (wsh[1] == 0u) break;
        }
        if (mk.np[st] <= 32u) {
          int cu = 0, occ = 0;
          u32 np0 = mk.np[st];
          if (H.DeviceGetAttribute &&
              H.DeviceGetAttribute(&cu, 63 /* hipDeviceAttributeMultiprocessorCount */, 0) == 0 && cu > 0 &&
              H.ModuleOccupancy && H.ModuleOccupancy(&occ, mk.f[st], 256, 0) == 0 && occ > 0 &&
              (u32)occ * (u32)cu < mk.np[st])
            mk.np[st] = (u32)occ * (u32)cu;
          HIP(H.Memset(mk.ws, 0, 64));
          hipError_t pe = H.ModuleLaunchKernel(mk.f[st], mk.np[st], 1, 1, 256, 1, 1, 0, cur_stream, a0, NULL);
          if (pe == 0) {
            HIP(H.DeviceSynchronize());
            u32 wsh[2] = {0u, 0u};
            HIP(H.Memcpy(wsh, mk.ws, 8u, hipMemcpyDeviceToHost));
            if (wsh[1] == 0u) {
              mk.nocoop[st] = 1;
              fprintf(stderr, "gpu: %s runs: cooperative launch is unavailable; a plain launch of %u workgroups "
                              "(occupancy %d x %d CUs, base %u; barrier probe ok)\n",
                      mk_setname[st], mk.np[st], occ, cu, np0);
              break;
            }
          }
          fprintf(stderr, "gpu: megakernel off for %s runs (no cooperative launch: %d)\n", mk_setname[st], pe);
          mk.off[st] = 1;
          break;
        }
        mk.np[st] /= 2u;
      }
      HIP(H.Memset(mk.ws, 0, 64));
    }
    mk.base = 0u;
    HIP(H.DeviceSynchronize());
    if ((mk.trace_file = getenv("IE_MK_TRACE")) && mk.trace_file[0]) {
      u32 nmax = 0;
      for (int st = 0; st < MK_NSETS; st++) nmax = mk.np[st] > nmax ? mk.np[st] : nmax;
      mk.trace_at = getenv("IE_MK_TRACE_AT") ? (uint64_t)atoll(getenv("IE_MK_TRACE_AT")) : 10u;
      if ((mk.trace = smp_create(nmax, 1, 16384, 1))) {
        for (int j = 0; j < MK_N && j < 30; j++) smp_register_event(mk.trace, (uint32_t)j, mk_names[j] + 3);
        if (MK_N > 30) smp_register_event(mk.trace, 30, "other");
        smp_register_event(mk.trace, 31, "grid barrier");
      }
    }
    mk.on = 1;
    static const char *const mkm[4] = {"off", "verify runs and drafts", "drafts", "verify runs"};
    if (m->arch == ARCH_INKLING2)
      fprintf(stderr, "gpu: megakernel on (inkling decode: %u workgroups; inkling verify: %s, %u workgroups)\n",
              mk.np[MKSET_INKLING], mk.mtp >= 0 && mk.mtp <= 3 ? mkm[mk.mtp] : "?", mk.np[MKSET_INKLING_VER]);
    else
      fprintf(stderr, "gpu: megakernel on (decode: %u workgroups; MTP: %s, %u workgroups)\n",
              mk.np[MKSET_DECODE], mk.mtp >= 0 && mk.mtp <= 3 ? mkm[mk.mtp] : "?", mk.np[MKSET_MTP]);
  }

  HIP(H.Malloc((void **)&b->arena, g->arena));
  HIP(H.Memset(b->arena, 0, g->arena));
  if (m->arch == ARCH_INKLING2) {
    vis_borrow_base = b->arena;
    vis_borrow_size = g->arena;
    vis_borrow_used = 0;
  }
  HIP(H.Malloc((void **)&b->am_part, 16u * ARGMAX_GROUPS * 12u));
  if (H.HostMalloc((void **)&b->am_pin, (AM_PIN_SP + 4u) * 4u, 0) != 0) b->am_pin = NULL;
  if ((m->arch == ARCH_FLINT || m->arch == ARCH_INKLING2) && m->n_exp) {
    HIP(H.Malloc((void **)&b->ms_offs, (m->n_exp + 1u) * 4u));
    HIP(H.Malloc((void **)&b->ms_list, IE_MS_MAXP * 4u));
    HIP(H.Malloc((void **)&b->ms_packs, 512u * 4u));
    HIP(H.Malloc((void **)&b->ms_npacks, 4u));
    HIP(H.Malloc((void **)&b->ms_packs1, 512u * 4u));
    HIP(H.Malloc((void **)&b->ms_npacks1, 4u));
    HIP(H.Malloc((void **)&b->ms_packsM, 512u * 4u));
    HIP(H.Malloc((void **)&b->ms_npacksM, 4u));
  }
  b->ink_moe_all_slot = (m->arch == ARCH_INKLING2 && m->n_exp > 0u);
  if (b->ink_moe_all_slot) {
    for (u32 i = 0; i < g->n_ops; i++) {
      if (g->ops[i].kind != OP_GEMV_EXP) continue;
      const mat *w = g->ops[i].w;
      const int ok_iq3 = w && w->kind == MAT_RAWQ && w->sub == 18u && w->rows > 0u && w->nb >= 8u && (w->nb & 7u) == 0u;
      const int ok_iq4 = w && w->kind == MAT_IQ4NL && w->rows > 0u && w->nb > 0u;
      if (!ok_iq3 && !ok_iq4) { b->ink_moe_all_slot = 0; break; }
    }
  }
  /* a verify run of up to 8 tokens (7 MTP drafts) needs 8 states; with the
   * prompt lookup (src/gen.c, up to 15 drafts) 16 */
  b->ns = g->T > 4u && (g->mtp_h >= 0 || g->df_feat >= 0 || g->ds_feat >= 0) ? (g->T >= 16u && spec_verify_max() > 8u ? 16u : 8u) : 4u;
  HIP(H.Malloc((void **)&b->am_count, 16u * 4u));
  HIP(H.Memset(b->am_count, 0, 16u * 4u)); /* the kernel sets it back to 0 */
  HIP(H.Malloc((void **)&b->gm_count, 4u));
  HIP(H.Memset(b->gm_count, 0, 4u)); /* the kernel sets it back to 0 */
  {
    const size_t rcnt_b = (size_t)((m->dim + 31u) / 32u ? (m->dim + 31u) / 32u : 1u) * 4u;
    const size_t qh_n = (size_t)(m->n_head + 2u * m->n_kv);
    const size_t qh_b = (qh_n ? qh_n : 1u) * 4u;
    HIP(H.Malloc((void **)&b->ink_moe_rcount, rcnt_b));
    HIP(H.Memset(b->ink_moe_rcount, 0, rcnt_b));
    HIP(H.Malloc((void **)&b->ink_qhead_cnt, qh_b));
    HIP(H.Memset(b->ink_qhead_cnt, 0, qh_b));
    HIP(H.Malloc((void **)&b->ink_sconv_rcnt, 16u * 4u));
    HIP(H.Memset(b->ink_sconv_rcnt, 0, 16u * 4u));
  }
  b->at_tmax = 16u; /* ie_attn_split_t: up to 16 tokens (speculative verify) */
  HIP(H.Malloc((void **)&b->at_count, m->n_head * 4u * b->at_tmax));
  HIP(H.Memset(b->at_count, 0, m->n_head * 4u * b->at_tmax)); /* the kernel sets it back to 0 */
  const char *ae = getenv("IE_ATTN");
  /* ie_attn_long (kernels/ie_kernels.c) takes the positions from long_min on; the older split kernels then only cover the
   * positions below it, so their part area (at_pstride per token) is small and the LDS limit of their merge weights
   * (IE_ATT_MAX_SPLIT) never applies. ie_attn_long keeps its partial results (at_lstride per token) in the same area.
   * model.c sizes OP_ATTN's scores buffer, the part area of one token, the same way (ie_att_part_floats). */
  b->long_min = ie_att_long_min();
  const int lw = b->has_long && !mk.on && m->arch != ARCH_INKLING2 && ie_att_long_ok(m);
  const uint32_t old_ctx = lw && b->long_min < g->n_ctx ? b->long_min : g->n_ctx;
  b->at_pstride = m->n_head * ie_att_max_split(old_ctx) * (m->hd + 2u);
  b->at_lstride = lw ? m->n_head * ie_atl_parts(g->n_ctx) * IE_ATL_PSZ : 0u;
  b->at_ltmax = 0u;
  b->at_part = NULL; /* allocated below, once the number of verify tokens is known */
  b->attn_split = m->arch != ARCH_INKLING2 && m->hd <= IE_ATT_MAX_HD && ie_att_max_split(old_ctx) <= IE_ATT_MAX_SPLIT && !(ae && !strcmp(ae, "old"));
  { /* the scores buffer of OP_ATTN (model.c) holds the part area of one token */
    size_t sc = (size_t)-1;
    for (uint32_t i = 0; i < g->n_ops; i++)
      if (g->ops[i].kind == OP_ATTN && g->bufs[g->ops[i].c].stride == 0u && g->bufs[g->ops[i].c].size < sc) sc = g->bufs[g->ops[i].c].size;
    const size_t need = (size_t)(b->at_pstride > b->at_lstride ? b->at_pstride : b->at_lstride) * 4u;
    if (b->attn_split && sc < need) { /* sized for ie_attn_long, which this build does not run */
      b->attn_split = 0;
      fprintf(stderr, "gpu: split attention off: the scores buffer (%zu bytes) is too small for %u positions without ie_attn_long\n", sc, g->n_ctx);
    }
  }
  b->attn_check = b->attn_split && ae && !strcmp(ae, "check");
  b->attn_gq = !(getenv("IE_ATTN_SW") && atoi(getenv("IE_ATTN_SW")));
  b->flint = m->arch == ARCH_FLINT;
  b->gq_min = getenv("IE_ATTN_GQ_MIN") ? (uint32_t)atoi(getenv("IE_ATTN_GQ_MIN")) : IE_GQ_MIN;
  b->gq_ch = getenv("IE_ATTN_GQ_CH") ? (uint32_t)atoi(getenv("IE_ATTN_GQ_CH")) : 256u;
  b->gq_ch_fixed = getenv("IE_ATTN_GQ_CH") != NULL;
  if (b->gq_ch < 1u) ie_die("IE_ATTN_GQ_CH: >= 1");
  b->gq_s = getenv("IE_ATTN_GQ_S") ? (uint32_t)atoi(getenv("IE_ATTN_GQ_S")) : 32u;
  if (b->gq_s < 1u) ie_die("IE_ATTN_GQ_S: >= 1");
  b->attn_kv = b->attn_split && !(ae && (!strcmp(ae, "split") || !strcmp(ae, "check"))) && ie_att_ch(0) % 8u == 0u &&
               IE_ATT_MAX_SPLIT <= 4096u && m->hd % 4u == 0u; /* ie_attn_kv: the merge weights in its LDS buffer, float4 loads */
  {
    const uint32_t nsl = (g->n_ctx + IE_ATL_CH - 1u) / IE_ATL_CH, ngl = (nsl + IE_ATL_G - 1u) / IE_ATL_G; /* splits and groups of ie_attn_long */
    b->attn_long = lw && b->attn_kv && b->at_lstride >= 4u;
    b->at_gmax = ngl + 1u;
    if (b->attn_long) {
      const size_t gn = (size_t)b->at_tmax * m->n_head * b->at_gmax;
      HIP(H.Malloc((void **)&b->at_gcount, gn * 4u));
      HIP(H.Memset(b->at_gcount, 0, gn * 4u)); /* the kernel sets each counter back to 0 */
    }
  }
  if (b->attn_check) {
    HIP(H.Malloc((void **)&b->chk, m->n_head * m->hd * 4u));
    b->chk_a = ie_alloc(m->n_head * m->hd * 4u);
    b->chk_b = ie_alloc(m->n_head * m->hd * 4u);
  }
  if (g->T > 1u) { /* ie_requant_sb's buffer */
    size_t mx = 0;
    const int ri = getenv("IE_RAW_GEMM_I256") != NULL && getenv("IE_RAW_GEMM_I256")[0] > '0'; /* also the raw GEMM's requantized tokens */
    for (uint32_t i = 0; i < g->n_ops; i++)
      if ((g->ops[i].kind == OP_GEMV_Q4K || (ri && g->ops[i].kind == OP_GEMV_RAW)) && (size_t)g->bufs[g->ops[i].a].stride > mx)
        mx = g->bufs[g->ops[i].a].stride;
    if (mx) {
      b->rq_bytes = mx * g->T;
      HIP(H.Malloc(&b->rq, b->rq_bytes));
    }
    size_t mk = 0; /* the largest Q4_K K (fp16 bytes per token), or scaled fp16 Q for ie_attn_pl */
    for (uint32_t i = 0; i < g->n_ops; i++)
      if (g->ops[i].kind == OP_GEMV_Q4K && (size_t)g->ops[i].w->nb * 64u > mk) mk = (size_t)g->ops[i].w->nb * 64u;
    if (b->has_pl && m->hd == 256u && (size_t)m->n_head * 512u > mk) mk = (size_t)m->n_head * 512u;
    if (mk) {
      b->xh_bytes = mk * g->T;
      HIP(H.Malloc(&b->xh, b->xh_bytes));
    }
  }
  const size_t kv = (size_t)g->kv_total * b->kvrowb + 4;
  int has_full_kv = 0;
  for (uint32_t i = 0; i < m->n_kvl; i++)
    if (g->kv_len[i] == g->n_ctx) has_full_kv = 1;
  b->kv_grow = (!mk.on || m->arch == ARCH_INKLING2) && m->arch != ARCH_FLINT && (kv_all_full(g, m) || (m->arch == ARCH_INKLING2 && has_full_kv)) &&
               !(getenv("IE_KV_GROW") && getenv("IE_KV_GROW")[0] == '0');
  if (b->ink_glob_kv_mode && !b->kv_grow) ie_die("IE_INK_GLOB_KV requires IE_KV_GROW!=0");
  if (b->kv_grow) {
    const uint32_t na = m->n_kvl ? m->n_kvl : 1u;
    b->kv_step = getenv("IE_KV_GROW_STEP") && atoi(getenv("IE_KV_GROW_STEP")) > 0 ? (u32)atoi(getenv("IE_KV_GROW_STEP")) : 4096u;
    b->kcl = calloc(na, sizeof(void *)), b->vcl = calloc(na, sizeof(void *));
    if (!b->kcl || !b->vcl) ie_die("out of memory");
    /* a kernel may read a few rows past the last position (a tile of 32 keys): kv_slack rows are mapped beyond it;
     * R14 global Q4 kernels strictly bounds-check kp < pend <= n_ctx, so slack=0 / pad=0 avoids 64 MiB VMM rounding waste. */
    const size_t kv_slack = b->ink_glob_kv_mode ? 0u : (size_t)KV_SLACK;
    const size_t kv_pad = b->ink_glob_kv_mode ? 0u : 4u;
    const size_t va_rows = (size_t)g->n_ctx + kv_slack;
    b->kv_grow = 2; /* separate arrays unless VMM works (for mixed archs like inkling2, SWA stays compact in b->us) */
    if (H.MemAddressReserve && H.MemCreate && H.MemMap && H.MemSetAccess && H.MemUnmap && H.MemRelease && H.MemAddressFree &&
        H.MemGetAllocationGranularity && !(getenv("IE_KV_VMM") && getenv("IE_KV_VMM")[0] == '0')) {
      hipMemAllocProp prop = {1 /* pinned */, 0, 1 /* device */, 0, NULL, 0, 0, 0};
      size_t gran = 0;
      const size_t def_chunk_mb = (b->ink_glob_kv_mode && g->n_ctx >= 262144u) ? 8u : 4u;
      const size_t want = (getenv("IE_KV_CHUNK_MB") && atoi(getenv("IE_KV_CHUNK_MB")) > 0 ? (size_t)atoi(getenv("IE_KV_CHUNK_MB")) : def_chunk_mb) << 20;
      if (H.MemGetAllocationGranularity(&gran, &prop, 0) == 0 && gran) {
        b->kv_chunk = (want + gran - 1) / gran * gran;
        b->kv_va = (va_rows * b->kv_glob_rowb + kv_pad + b->kv_chunk - 1) / b->kv_chunk * b->kv_chunk;
        int ok = 1;
        for (uint32_t i = 0; i < na * 2u && ok; i++) {
          if (g->kv_len[i >> 1] < g->n_ctx) continue;
          void **slot = i & 1u ? &b->vcl[i >> 1] : &b->kcl[i >> 1];
          ok = H.MemAddressReserve(slot, b->kv_va, 0, NULL, 0) == 0;
        }
        if (ok) {
          b->kv_grow = 1;
          b->kv_nchunk = b->kv_va / b->kv_chunk;
          b->kv_h = calloc((size_t)na * 2u * b->kv_nchunk, sizeof(void *));
          if (!b->kv_h) ie_die("out of memory");
        } else { /* give back what was reserved */
          for (uint32_t i = 0; i < na; i++) {
            if (g->kv_len[i] < g->n_ctx) continue;
            if (b->kcl[i]) H.MemAddressFree(b->kcl[i], b->kv_va), b->kcl[i] = NULL;
            if (b->vcl[i]) H.MemAddressFree(b->vcl[i], b->kv_va), b->vcl[i] = NULL;
          }
        }
      }
    }
    for (uint32_t i = 0; i < na; i++) {
      if (b->kv_grow == 1 && g->kv_len[i] == g->n_ctx) continue;
      const size_t rows = g->kv_len[i] < g->n_ctx ? (size_t)g->kv_len[i] : va_rows;
      const size_t lrb = kv_layer_rowb(b, i);
      b->kcl[i] = slab_take(&b->us, rows * lrb + 4);
      b->vcl[i] = slab_take(&b->us, rows * lrb + 4);
    }
    b->kv_cap = 0;
    kv_ensure(b, 1u);
    if (kv_trace_on())
      for (uint32_t i = 0; i < na; i++) {
        const int vm = b->kv_grow == 1 && g->kv_len[i] == g->n_ctx;
        fprintf(stderr, "kvtrace: main L%u K %p V %p %s %zu B (kv_len %u)\n", i, b->kcl[i], b->vcl[i], vm ? "vm" : "slab",
                vm ? b->kv_va : (size_t)g->kv_len[i] * kv_layer_rowb(b, i) + 4u, g->kv_len[i]);
      }
  } else {
    HIP(H.Malloc((void **)&b->kc, kv));
    HIP(H.Malloc((void **)&b->vc, kv));
  }
  const char *gre = getenv("IE_GDN_RECORDS");
  /* 16 linear attention states (verify runs of up to 16 tokens) only if IE_GDN_RECORDS=0 and they
   * fit with 512 MB to spare; with IE_GDN_RECORDS (default), only 1 state + 15 compact records are allocated */
  if (b->ns == 16u && ((gre && gre[0] == '0') || !m->n_rec || m->sd != 128u)) {
    size_t fr = 0, tot = 0;
    const size_t s16 = (size_t)m->n_rec * 16u * m->n_vh * m->sd * m->sd * 4;
    if (H.MemGetInfo(&fr, &tot) == 0 && fr < s16 + ((size_t)512 << 20)) {
      b->ns = 8u;
      fprintf(stderr, "gpu: %.0f MB free: 8 linear attention states (verify runs of up to 8 tokens)\n", fr / 1e6);
    }
  }
  b->base.verify_max = b->ns > 4u ? b->ns : 1u;
  /* the part area (T > 1): at_tmax tokens of the older kernels' partial results (small when ie_attn_long takes the long
   * positions) or, if more, at_ltmax tokens of ie_attn_long's: the verify run (one launch; a longer chunk of up to 16
   * tokens goes in several, a token's result does not depend on the others) */
  if (b->attn_long) {
    b->at_ltmax = b->base.verify_max < b->at_tmax ? b->base.verify_max : b->at_tmax;
    /* a long context: the area holds at_ltmax tokens at the context's full length, halved while it passes 256 MB (131072
     * positions: 29 MB per token, 8 tokens). A launch packs its tokens at the stride its own positions need (at_lpack), so
     * shorter contexts fit more of them: 85K positions 12 tokens, 131072 8. Each token launched apart re-reads the whole
     * KV cache of the layer: at 85K a 6-token verify in launches of 4 + 2 took 60.6 ms, in one 40.3. */
    while (b->at_ltmax > 4u && (size_t)b->at_lstride * 4u * b->at_ltmax > ((size_t)256 << 20)) b->at_ltmax /= 2u;
    const char *lt = getenv("IE_ATTN_LONG_T");
    if (lt && atoi(lt) >= 1) b->at_ltmax = (uint32_t)atoi(lt) < b->at_tmax ? (uint32_t)atoi(lt) : b->at_tmax;
    b->at_lpack = !(getenv("IE_ATTN_LONG_PACK") && getenv("IE_ATTN_LONG_PACK")[0] == '0');
  }
  if (g->T > 1u && (b->attn_split || m->arch == ARCH_INKLING2)) {
    const int is_ink = (m->arch == ARCH_INKLING2);
    const size_t po = (!is_ink && b->attn_split) ? (size_t)b->at_pstride * b->at_tmax : 0u;
    const size_t pl = (!is_ink && b->attn_split) ? (size_t)b->at_lstride * b->at_ltmax : 0u;
    const u32 ivmax = b->base.verify_max > 1u ? b->base.verify_max : 1u;
    const u32 islots = (ivmax > 1u) ? (ivmax > 16u ? ivmax : 16u) : (g->T >= 17u ? 16u : 8u); /* 12.19 MiB verify+PF_SPLIT+H04 */
    const size_t pi = is_ink ? (size_t)islots * m->n_head * 64u * 132u : 0u;
    size_t pf = po > pl ? po : pl;
    if (pi > pf) pf = pi;
    if (pf) {
      HIP(H.Malloc((void **)&b->at_part, pf * 4u));
      b->at_part_floats = pf;
    }
  }
  /* IE_GDN_RECORDS=0: a state slot per verify token (ie_gdn1 writes them all). Default: one slot, and a
   * record of each later token of the verify run, which gpu_accept replays on the slot (ie_gdn_replay) */
  b->vmax = b->base.verify_max;
  size_t recbytes = 0;
  if (m->n_rec && b->vmax > 1u && !(gre && gre[0] == '0') && m->sd == 128u) {
    b->ns = 1u;
    recbytes = (size_t)m->n_rec * (b->vmax - 1u) * m->n_vh * GDN_RECF * 4;
    HIP(H.Malloc((void **)&b->rec_buf[0], recbytes + 4));
    HIP(H.Malloc((void **)&b->rec_buf[1], recbytes + 4));
    b->rec_idx = 0;
    b->rec = b->rec_buf[0];
    b->rec_bytes = recbytes;
  }
  const size_t rbytes = (size_t)m->n_rec * GDN_RING * m->conv_dim * 4 + 4,
               sbytes = (size_t)m->n_rec * b->ns * m->n_vh * m->sd * m->sd * 4 + 4;
  HIP(H.Malloc((void **)&b->ring, rbytes));
  if (g->df_feat >= 0) { /* a ring of window + 32 positions per layer (the block: up to 16) */
    b->df_ring = m->df->window + 32u < g->n_ctx + 16u ? m->df->window + 32u : g->n_ctx + 16u;
    const size_t dkv = (size_t)m->df->n_layer * b->df_ring * m->df->n_kv * m->df->hd * 4u;
    HIP(H.Malloc((void **)&b->dfk, dkv));
    HIP(H.Malloc((void **)&b->dfv, dkv));
    fprintf(stderr, "gpu: dflash KV cache %.1f MB\n", 2.0 * dkv / 1e6);
  }
  HIP(H.Malloc((void **)&b->st, sbytes));
  if (m->sc_tot) {
    b->sc_ring_bytes = (size_t)m->sc_tot * 4u * 4u;
    HIP(H.Malloc((void **)&b->sc_ring, b->sc_ring_bytes + 4u));
    HIP(H.Memset(b->sc_ring, 0, b->sc_ring_bytes + 4u));
    if (b->vmax > 1u) {
      b->sc_hist_stride = (m->sc_tot + 3u) & ~3u;
      HIP(H.Malloc((void **)&b->sc_hist, (size_t)b->sc_hist_stride * b->vmax * 4u));
    }
  }
  if (m->n_rec && g->T > 16u && !(getenv("IE_GDN_CHUNK") && getenv("IE_GDN_CHUNK")[0] == '0')) {
    const size_t T = g->T, nb = (T + 31u) / 32u, nv = m->n_vh;
    HIP(H.Malloc((void **)&b->cq_qk, T * m->n_kh * 256u * 4u));
    HIP(H.Malloc((void **)&b->cq_v, T * nv * 128u * 4u));
    HIP(H.Malloc((void **)&b->cq_bg, T * nv * 2u * 4u));
    HIP(H.Malloc((void **)&b->cq_u, T * nv * 128u * 4u));
    HIP(H.Malloc((void **)&b->cq_w, T * nv * 128u * 4u));
    HIP(H.Malloc((void **)&b->cq_m, nb * nv * 32u * 32u * 4u));
    HIP(H.Malloc((void **)&b->cq_g, T * nv * 4u));
  }
  const size_t rt = (size_t)g->n_ctx * (m->n_rot / 2) * 4;
  b->rcos = rt ? upload(b, g->rope_cos, rt) : NULL;
  b->rsin = rt ? upload(b, g->rope_sin, rt) : NULL;
  upload_mat(b, &m->tok, &b->tok0, &b->tok1);

  if (g->ds_feat >= 0 && m->ds) {
    const dspark *d = m->ds;
    if (!b->k[K_DS_DFLARE_MIX_R4] || !b->k[K_DS_BLOCK_INIT_R4] || !b->k[K_DS_ATTN_R4] ||
        !b->k[K_DS_CONCAT_Q8_R4] || !b->k[K_DS_RNN_STEP_R4] || !b->k[K_DS_ADD_Q8_R4])
      ie_die("dspark: required ie_dspark_* kernels missing from ie_inkling_kernels.hsaco");
    if (b->kvq8 || b->kvq4 || b->kvb != 2u) ie_die("dspark: requires f16 KV module (IE_KV_Q8=0, IE_KV_Q4=0)");
    if (d->n_layer > 8u) ie_die("dspark: %u layers, the K/V tables hold 8", d->n_layer);
    const u32 dim = d->dim, qd = d->n_head * d->hd, kvd = d->n_kv * d->hd, r = d->markov_rank, B = d->block;
    size_t dkv_bytes = 0, dkv_full = 0;
    const u32 full_cap = g->n_ctx + 16u;
    b->ds.kv_rowb = (size_t)kvd * 2u;
    b->ds.kv_grow = H.MemAddressReserve && H.MemCreate && H.MemMap && H.MemSetAccess && H.MemUnmap && H.MemRelease &&
                    H.MemAddressFree && H.MemGetAllocationGranularity &&
                    !(getenv("IE_DS_KV_GROW") && getenv("IE_DS_KV_GROW")[0] == '0');
    if (b->ds.kv_grow) {
      hipMemAllocProp prop = {1 /* pinned */, 0, 1 /* device */, 0, NULL, 0, 0, 0};
      size_t gran = 0;
      const size_t want = (getenv("IE_KV_CHUNK_MB") && atoi(getenv("IE_KV_CHUNK_MB")) > 0 ? (size_t)atoi(getenv("IE_KV_CHUNK_MB")) : 4u) << 20;
      if (H.MemGetAllocationGranularity(&gran, &prop, 0) == 0 && gran) {
        b->ds.kv_chunk = (want + gran - 1) / gran * gran;
        b->ds.kv_va = ((size_t)full_cap * b->ds.kv_rowb + b->ds.kv_chunk - 1) / b->ds.kv_chunk * b->ds.kv_chunk;
        b->ds.kv_nchunk = b->ds.kv_va / b->ds.kv_chunk;
        b->ds.kv_step = getenv("IE_KV_GROW_STEP") && atoi(getenv("IE_KV_GROW_STEP")) > 0 ? (u32)atoi(getenv("IE_KV_GROW_STEP")) : 4096u;
      } else
        b->ds.kv_grow = 0;
    }
    u32 ds_glob_win = 0u;
    if (m->arch == ARCH_INKLING2) {
      const char *gwe = getenv("IE_DS_GLOB_WIN");
      if (gwe && *gwe) {
        if (strcmp(gwe, "auto16k") == 0 || strcmp(gwe, "AUTO16K") == 0) {
          const u32 pad = g->T > 64u ? g->T : 64u;
          ds_glob_win = (16384u > pad) ? (16384u - pad) : 8192u;
        } else {
          long gv = strtol(gwe, NULL, 10);
          if (gv > 0) ds_glob_win = (u32)gv;
        }
      }
    }
    for (u32 il = 0; il < d->n_layer; il++) {
      u32 win = d->l[il].win;
      if (!win && ds_glob_win > 0u) win = ds_glob_win;
      b->ds.kv_win[il] = win;
      u32 cap = full_cap;
      if (win) {
        const u32 pad = g->T > 64u ? g->T : 64u;
        const uint64_t need = (uint64_t)win + (uint64_t)pad;
        uint64_t rw = 1ull;
        while (rw < (uint64_t)cap && rw < need) rw <<= 1u;
        if (rw < (uint64_t)cap) cap = (u32)rw;
      }
      b->ds.kv_cap[il] = cap;
      const size_t lbytes = (size_t)cap * kvd * 2u;
      if (b->ds.kv_grow && cap == full_cap && H.MemAddressReserve((void **)&b->ds.kc[il], b->ds.kv_va, 0, NULL, 0) == 0) {
        if (H.MemAddressReserve((void **)&b->ds.vc[il], b->ds.kv_va, 0, NULL, 0) == 0) {
          b->ds.kv_vm[il] = 1;
          dkv_full += 2u * lbytes;
          continue;
        }
        H.MemAddressFree(b->ds.kc[il], b->ds.kv_va), b->ds.kc[il] = NULL;
      }
      HIP(H.Malloc((void **)&b->ds.kc[il], lbytes));
      HIP(H.Malloc((void **)&b->ds.vc[il], lbytes));
      dkv_bytes += 2u * lbytes;
    }
    int n_vm = 0;
    for (u32 il = 0; il < d->n_layer; il++) n_vm += b->ds.kv_vm[il];
    if (!n_vm) b->ds.kv_grow = 0;
    if (b->ds.kv_grow) {
      b->ds.kv_h = calloc((size_t)16u * b->ds.kv_nchunk, sizeof(void *));
      if (!b->ds.kv_h) ie_die("out of memory");
      ds_kv_ensure(b, 1u); /* the first step now, with the GPU idle */
    }
    if (kv_trace_on())
      for (u32 il = 0; il < d->n_layer; il++)
        fprintf(stderr, "kvtrace: ds L%u K %p V %p %s %zu B (cap %u, win %u)\n", il, (void *)b->ds.kc[il], (void *)b->ds.vc[il],
                b->ds.kv_vm[il] ? "vm" : "malloc", b->ds.kv_vm[il] ? b->ds.kv_va : (size_t)b->ds.kv_cap[il] * kvd * 2u,
                b->ds.kv_cap[il], b->ds.kv_win[il]);
    const u32 rn = g->n_ctx + 32u, h2 = d->hd / 2u;
    if (req_ds_rope_otf && b->k[K_INK_DS_ROPE_FILL_R14]) {
      double *hinv = ie_alloc((size_t)h2 * sizeof(double));
      for (u32 j = 0; j < h2; j++) hinv[j] = pow((double)d->rope_base, -2.0 * (double)j / (double)d->hd);
      b->ds.rope_inv_freq = upload(b, hinv, (size_t)h2 * sizeof(double));
      free(hinv);
      u32 rcap = g->T > B ? g->T : B;
      if (rcap < 32u) rcap = 32u;
      b->ds.rope_cap = rcap;
      b->ds.rcos = slab_take(&b->us, (size_t)rcap * h2 * 4u);
      b->ds.rsin = slab_take(&b->us, (size_t)rcap * h2 * 4u);
      b->ds.rope_otf = 1;
      fprintf(stderr, "gpu: dspark RoPE on-the-fly (cap=%u, %.2f MiB vs %.1f MiB static)\n",
              rcap, 2.0 * (double)rcap * h2 * 4.0 / 1048576.0, 2.0 * (double)rn * h2 * 4.0 / 1048576.0);
    } else {
      double *hinv = ie_alloc((size_t)h2 * sizeof(double));
      for (u32 j = 0; j < h2; j++) hinv[j] = pow((double)d->rope_base, -2.0 * (double)j / (double)d->hd);
      float *hcos = ie_alloc((size_t)rn * h2 * 4u), *hsin = ie_alloc((size_t)rn * h2 * 4u);
      for (u32 p = 0; p < rn; p++)
        for (u32 j = 0; j < h2; j++) {
          double th = (double)p * hinv[j];
          hcos[(size_t)p * h2 + j] = (float)cos(th);
          hsin[(size_t)p * h2 + j] = (float)sin(th);
        }
      free(hinv);
      b->ds.rcos = upload(b, hcos, (size_t)rn * h2 * 4u);
      b->ds.rsin = upload(b, hsin, (size_t)rn * h2 * 4u);
      free(hcos), free(hsin);
    }
    b->ds.fuse_w = upload(b, d->fuse_weight.f, d->fuse_weight.n * 4u);
    b->ds.mask_embed = upload(b, d->mask_embed.f, d->mask_embed.n * 4u);
    b->ds.out_norm = upload(b, d->out_norm.f, d->out_norm.n * 4u);
    b->ds.tok_norm = m->tok_norm.n ? upload(b, m->tok_norm.f, m->tok_norm.n * 4u) : NULL;
    b->ds.mk_dflare_norm = upload(b, d->mk_dflare_norm.f, d->mk_dflare_norm.n * 4u);
    b->ds.mk_rnn_bias = upload(b, d->mk_rnn_bias.f, d->mk_rnn_bias.n * 4u);
    b->ds.mk_hidden_bias = upload(b, d->mk_hidden_bias.f, d->mk_hidden_bias.n * 4u);
    upload_mat(b, &d->mk_rnn_proj, &b->ds.mk_rnn_w0, &b->ds.mk_rnn_w1);
    upload_mat(b, &d->mk_hidden_out, &b->ds.mk_ho_w0, &b->ds.mk_ho_w1);
    upload_mat(b, &d->mk_w1, &b->ds.mk_w1_w0, &b->ds.mk_w1_w1);
    const mat *hmat = m->ds_head.rows ? &m->ds_head : &m->out;
    upload_mat(b, hmat, &b->ds.head_w0, &b->ds.head_w1);
    b->ds.head_rows = hmat->rows;
    b->ds.head_kind = hmat->kind;
    if (hmat->kind != MAT_Q8 && hmat->kind != MAT_Q4K && hmat->kind != MAT_Q6K)
      ie_die("dspark: the output matrix must be Q8_0, Q4_K or Q6_K (kind %d)", hmat->kind);
    for (u32 il = 0; il < d->n_layer; il++) {
      const ds_layer *L = &d->l[il];
      b->ds.dflare_norm[il] = upload(b, L->dflare_norm.f, L->dflare_norm.n * 4u);
      b->ds.attn_norm[il] = upload(b, L->attn_norm.f, L->attn_norm.n * 4u);
      b->ds.ffn_norm[il] = upload(b, L->ffn_norm.f, L->ffn_norm.n * 4u);
      b->ds.q_norm[il] = upload(b, L->q_norm.f, L->q_norm.n * 4u);
      b->ds.k_norm[il] = upload(b, L->k_norm.f, L->k_norm.n * 4u);
      b->ds.k_ctx_norm[il] = upload(b, L->k_ctx_norm.f, L->k_ctx_norm.n * 4u);
      upload_mat(b, &L->wq, &b->ds.wq0[il], &b->ds.wq1[il]);
      upload_mat(b, &L->wk, &b->ds.wk0[il], &b->ds.wk1[il]);
      upload_mat(b, &L->wv, &b->ds.wv0[il], &b->ds.wv1[il]);
      upload_mat(b, &L->wk_ctx, &b->ds.wkc0[il], &b->ds.wkc1[il]);
      upload_mat(b, &L->wv_ctx, &b->ds.wvc0[il], &b->ds.wvc1[il]);
      upload_mat(b, &L->wo, &b->ds.wo0[il], &b->ds.wo1[il]);
      upload_mat(b, &L->wgu, &b->ds.wgu0[il], &b->ds.wgu1[il]);
      upload_mat(b, &L->wdown, &b->ds.wd0[il], &b->ds.wd1[il]);
    }
    b->ds.ctx_q8_str = ((u32)q8_bytes(dim / 32u) + 255u) & ~255u;
    b->ds.ctx_kv_str = (2u * kvd * 4u + 255u) & ~255u;
    b->ds.h_str = dim * 4u;
    b->ds.xq_str = b->ds.ctx_q8_str;
    b->ds.q_str = (qd * 4u + 255u) & ~255u;
    b->ds.kv_str = (kvd * 4u + 255u) & ~255u;
    b->ds.aq_str = ((u32)q8_bytes(qd / 32u) + 255u) & ~255u;
    b->ds.gu_str = (2u * d->ffn * 4u + 255u) & ~255u;
    b->ds.gq_str = ((u32)q8_bytes(d->ffn / 32u) + 255u) & ~255u;
    HIP(H.Malloc((void **)&b->ds.ctx_q8, (size_t)g->T * b->ds.ctx_q8_str));
    HIP(H.Malloc((void **)&b->ds.ctx_kv, (size_t)g->T * b->ds.ctx_kv_str));
    HIP(H.Malloc((void **)&b->ds.frnn, (size_t)dim * 4u));
    HIP(H.Malloc((void **)&b->ds.frnn_prev, (size_t)dim * 4u));
    b->ds.frnn_prev_pos = 0u;
    b->ds.frnn_prev_valid = 0;
    HIP(H.Malloc((void **)&b->ds.h, (size_t)B * b->ds.h_str));
    HIP(H.Malloc((void **)&b->ds.xn, (size_t)B * b->ds.h_str));
    HIP(H.Malloc((void **)&b->ds.xq, (size_t)B * b->ds.xq_str));
    HIP(H.Malloc((void **)&b->ds.q, (size_t)B * b->ds.q_str));
    HIP(H.Malloc((void **)&b->ds.k, (size_t)B * b->ds.kv_str));
    HIP(H.Malloc((void **)&b->ds.v, (size_t)B * b->ds.kv_str));
    HIP(H.Malloc((void **)&b->ds.att, (size_t)B * b->ds.q_str));
    HIP(H.Malloc((void **)&b->ds.aq, (size_t)B * b->ds.aq_str));
    HIP(H.Malloc((void **)&b->ds.gu, (size_t)B * b->ds.gu_str));
    HIP(H.Malloc((void **)&b->ds.gq, (size_t)B * b->ds.gq_str));
    HIP(H.Malloc((void **)&b->ds.hidden, (size_t)B * b->ds.h_str));
    HIP(H.Malloc((void **)&b->ds.state, (size_t)r * 4u));
    HIP(H.Malloc((void **)&b->ds.cat_q8, ((size_t)q8_bytes((2u * r + 2u * dim) / 32u) + 255u) & ~255u));
    HIP(H.Malloc((void **)&b->ds.raw768, (size_t)3u * r * 4u));
    HIP(H.Malloc((void **)&b->ds.lat_q8, ((size_t)q8_bytes(r / 32u) + 255u) & ~255u));
    HIP(H.Malloc((void **)&b->ds.delta, (size_t)dim * 4u));
    HIP(H.Malloc((void **)&b->ds.h_q8, b->ds.xq_str));
    HIP(H.Malloc((void **)&b->ds.logits, (size_t)b->ds.head_rows * 4u));
    HIP(H.Malloc((void **)&b->ds.argmax, 8u));
    HIP(H.Malloc(&b->ds.zbuf, 32768u));
    HIP(H.Memset(b->ds.zbuf, 0, 32768u));
    if (H.HostMalloc(&b->ds.zpin, 8192u, 0) != 0) b->ds.zpin = NULL;
    b->ds.qkind = d->l[0].wq.kind;
    b->ds.ready = 1;
    /* Disk prompt cache: include DSpark's full-length global KV layers in kv_rowb (rings go in gpu_snap_io). */
    for (u32 il = 0; il < d->n_layer; il++)
      if (b->ds.kv_cap[il] >= g->n_ctx + 16u) b->base.kv_rowb += 2u * b->ds.kv_rowb;
    if (b->ds.kv_grow)
      fprintf(stderr, "gpu: dspark KV cache %.1f MB mapped now of %.1f MB at the cap (global layers mapped as the context grows: "
              "%u of %u positions, chunks of %zu MiB, steps of %u; IE_DS_KV_GROW=0: one array)\n",
              (dkv_bytes + (size_t)n_vm * 2u * b->ds.kv_mapped) / 1e6, (dkv_bytes + dkv_full) / 1e6, b->ds.kv_rows, full_cap,
              b->ds.kv_chunk >> 20, b->ds.kv_step);
    fprintf(stderr, "gpu: dspark KV cache %.1f MB (caps %u/%u/%u), head %u rows %s, dense %s\n",
            (dkv_bytes + dkv_full) / 1e6, b->ds.kv_cap[0], d->n_layer > 1 ? b->ds.kv_cap[1] : 0u,
            d->n_layer > 2 ? b->ds.kv_cap[2] : 0u, b->ds.head_rows,
            b->ds.head_kind == MAT_Q4K ? "Q4_K" : b->ds.head_kind == MAT_Q6K ? "Q6_K" : "Q8_0",
            b->ds.qkind == MAT_Q4K ? "Q4_K" : "Q8_0");
    if (ds_glob_win > 0u)
      fprintf(stderr, "gpu: dspark global window override IE_DS_GLOB_WIN=%u (wins %u/%u/%u, caps %u/%u/%u, l1_slack %u)\n",
              ds_glob_win, b->ds.kv_win[0], d->n_layer > 1 ? b->ds.kv_win[1] : 0u,
              d->n_layer > 2 ? b->ds.kv_win[2] : 0u, b->ds.kv_cap[0],
              d->n_layer > 1 ? b->ds.kv_cap[1] : 0u, d->n_layer > 2 ? b->ds.kv_cap[2] : 0u,
              d->n_layer > 1 && b->ds.kv_cap[1] >= b->ds.kv_win[1] ? (b->ds.kv_cap[1] - b->ds.kv_win[1]) : 0u);
    const char *sp_env = getenv("IE_DS_SPLIT");
    if (sp_env && sp_env[0] && sp_env[0] != '0') ds_split_setup(b);
    ds_shortlist_setup(b, hsaco);
    const char *ov_env = getenv("IE_DS_OV_MODE");
    if (!ov_env) ov_env = getenv("IE_DS_OVERLAP");
#ifdef _WIN32
    const int ov_req = ov_env ? atoi(ov_env) : 0;
#else
    const int ov_req = ov_env ? atoi(ov_env) : 3;
#endif
    if (ov_req == 3) {
      HIP(ie_event_create_notiming(&b->ds.ev_head_ready));
      b->ds.ov_mode = 3;
      fprintf(stderr, "gpu: dspark same-stream Saguaro ds_ctx overlap enabled (mode 3)\n");
    } else if ((ov_req == 1 || ov_req == 2) && H.StreamCreateWithFlags) {
      if (H.StreamCreateWithFlags(&b->ds.ctx_stream, 1u) == 0 && b->ds.ctx_stream) {
        HIP(ie_event_create_notiming(&b->ds.ev_feat_ready));
        HIP(ie_event_create_notiming(&b->ds.ev_ctx_done));
        b->ds.ov_mode = ov_req;
        fprintf(stderr, "gpu: dspark multi-stream ds_ctx overlap enabled (mode %d)\n", ov_req);
      }
    }
  }

  b->d = calloc(g->n_ops, sizeof(dop));
  for (uint32_t i = 0; i < g->n_ops; i++) {
    const op *o = &g->ops[i];
    if (o->w) upload_mat(b, o->w, &b->d[i].w0, &b->d[i].w1);
    if (o->v && o->w) b->d[i].bias = upload(b, o->v->f, o->v->n * 4); /* GEMV bias */
    else if (o->v) b->d[i].w0 = upload(b, o->v->f, o->v->n * 4);
    if (o->nv) b->d[i].nw = upload(b, o->nv->f, o->nv->n * 4);
    if (o->kind == OP_ATTN && o->sk) b->d[i].w1 = upload(b, o->sk->f, o->sk->n * 4); /* flint: the sinks */
    if (o->kind == OP_GDN) { /* conv weights, dt bias, A, norm weight */
      const layer *L = &m->l[o->layer];
      b->d[i].w0 = upload(b, L->conv.f, L->conv.n * 4);
      b->d[i].w1 = upload(b, L->dt_bias.f, L->dt_bias.n * 4);
      b->d[i].bias = upload(b, L->ssm_a.f, L->ssm_a.n * 4);
      b->d[i].nw = upload(b, L->ssm_norm.f, L->ssm_norm.n * 4);
    }
  }
  g_weights_loaded = 1;
  /* R76 H39 (IE_INK_SLAB_COLOR=1, opt-in OFF): pack resident blk.6..17 weights contiguously into sdev_hot (0 net VRAM). */
  if (m->arch == ARCH_INKLING2 && ink_slab_color_want() && m->loop_end > m->loop_start) {
    struct hot_ent { void *old_p, *new_p; size_t bytes, off; uint32_t sdev_idx; };
    struct hot_ent *he = NULL;
    u32 nhe = 0u, caphe = 0u;
    size_t tot_hot = 0u;
    for (u32 i = 0u; i < g->n_ops; i++) {
      const op *o = &g->ops[i];
      if (!o->w || o->w->host || o->layer < (int)m->loop_start || o->layer >= (int)m->loop_end) continue;
      const mat *w = o->w;
      const size_t ne = w->n_exp > 1u ? w->n_exp : 1u;
      void *ptrs[2] = {NULL, NULL};
      size_t bsz[2] = {0u, 0u};
      u32 np = 0u;
      if (w->kind == MAT_RAWQ) {
        ptrs[0] = b->d[i].w1; bsz[0] = (size_t)ie_rawq_bytes(w) * ne; np = 1u;
      } else if (w->kind == MAT_F32) {
        ptrs[0] = b->d[i].w0; bsz[0] = (size_t)w->rows * w->cols * 4u * ne; np = 1u;
      } else {
        ptrs[0] = b->d[i].w0; bsz[0] = (size_t)mat_qw_words(w->kind, w->rows, w->cols) * 4u * ne;
        ptrs[1] = b->d[i].w1; bsz[1] = (size_t)mat_qs_n(w->kind, w->rows, w->cols) * 2u * ne;
        np = 2u;
      }
      for (u32 k = 0u; k < np; k++) {
        void *op_p = ptrs[k];
        if (!op_p || !bsz[k]) continue;
        int dup = 0;
        for (u32 j = 0u; j < nhe; j++) if (he[j].old_p == op_p) { dup = 1; break; }
        if (dup) continue;
        uint32_t si = sdev.n;
        for (uint32_t j = 0u; j < sdev.n; j++)
          if (sdev.a[j] == op_p && sdev.cur[j] == NULL) { si = j; break; }
        if (si == sdev.n) continue; /* only relocate owned individual sdev allocations */
        int ext_use = (op_p == b->tok0 || op_p == b->tok1 || op_p == m->out.d0 || op_p == m->out.d1 ||
                       (b->ds.ready && (op_p == b->ds.head_w0 || op_p == b->ds.head_w1)));
        for (u32 j = 0u; !ext_use && j < g->n_ops; j++) {
          const op *oj = &g->ops[j];
          if (oj->layer >= (int)m->loop_start && oj->layer < (int)m->loop_end) continue;
          if (b->d[j].w0 == op_p || b->d[j].w1 == op_p) ext_use = 1;
        }
        if (ext_use) continue;
        if (nhe == caphe) {
          caphe = caphe ? caphe * 2u : 128u;
          he = realloc(he, (size_t)caphe * sizeof(*he));
          if (!he) ie_die("out of memory (slab_color)");
        }
        const size_t step = (bsz[k] + 128u + 4095u) & ~(size_t)4095u;
        he[nhe++] = (struct hot_ent){op_p, NULL, bsz[k], tot_hot, si};
        tot_hot += step;
      }
    }
    if (nhe > 0u && tot_hot > 0u) {
      void *hot_base = NULL;
      if (H.Malloc(&hot_base, tot_hot) == 0 && hot_base) {
        HIP(H.Memset(hot_base, 0, tot_hot));
        slab_keep(&sdev_hot, hot_base, NULL, 0);
        for (u32 j = 0u; j < nhe; j++) {
          he[j].new_p = (char *)hot_base + he[j].off;
          HIP(H.MemcpyAsync(he[j].new_p, he[j].old_p, he[j].bytes, hipMemcpyDeviceToDevice, cur_stream));
        }
        HIP(H.DeviceSynchronize());
        for (u32 i = 0u; i < g->n_ops; i++) {
          for (u32 j = 0u; j < nhe; j++) {
            if (b->d[i].w0 == he[j].old_p) b->d[i].w0 = he[j].new_p;
            if (b->d[i].w1 == he[j].old_p) b->d[i].w1 = he[j].new_p;
          }
        }
        for (u32 j = 0u; j < nhe; j++) {
          H.Free(he[j].old_p);
          sdev.a[he[j].sdev_idx] = NULL;
        }
        fprintf(stderr, "gpu: R76 slab coloring packed %u blk.%u..%u weight arrays into contiguous %.1f MiB sdev_hot slab\n",
                nhe, m->loop_start, m->loop_end - 1u, (double)tot_hot / 1048576.0);
      }
    }
    free(he);
  }
  hs_setup(b, g);
  ink_moe_cache_setup(b);
  b->ink_iq3_flute = 0;
  if (m->arch == ARCH_INKLING2 && !mk.on && ink_iq3_repack_want() &&
      b->k[K_INK_REPACK_IQ3XXS_FLUTE_R10] &&
      (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_R7]) &&
      (b->k[K_INK_FLUTE_SITU_VER_T8_R17] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_R7]) &&
      b->k[K_INK_MOE_SORT_COMPACT_R6] &&
      (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10]) &&
      b->k[K_INK_MOE_PF_WORKLIST_R7] &&
      !getenv("IE_GEMM_RQ_EXP_NO") && !getenv("IE_GEMV_NOBATCH") &&
      (!getenv("IE_DUMP_GPU_OPS") || getenv("IE_DUMP_GPU_OPS")[0] == '0') &&
      g->T <= 1024u && m->n_exp > 0u && m->n_exp <= 256u) {
    int ok_all = 1;
    u32 n_iq3_ops = 0u;
    for (u32 i = 0; i < g->n_ops; i++) {
      const op *o0 = &g->ops[i];
      if (o0->kind != OP_GEMV_EXP || !o0->w || o0->w->kind != MAT_RAWQ || o0->w->sub != 18u) continue;
      n_iq3_ops++;
      if (!b->d[i].w1 || o0->w->rows == 0u || (o0->w->rows & 63u) != 0u ||
          o0->w->nb < 8u || (o0->w->nb & 7u) != 0u || o0->w->n_exp == 0u || i + 1u >= g->n_ops) {
        ok_all = 0;
        break;
      }
      const op *o1 = &g->ops[i + 1u];
      if (o1->kind != OP_SITU || o1->a != o0->b || o1->aoff != 0u || o0->boff != 0u ||
          o1->nh != o0->nh || o1->b >= 0 || o1->qo < 0 || o1->n == 0u || (o1->n & 31u) != 0u ||
          o0->w->rows != 2u * o1->n) {
        ok_all = 0;
        break;
      }
    }
    if (ok_all && n_iq3_ops > 0u) {
      void *uniq_ptr[64];
      u32 uniq_rows[64], uniq_nb[64], uniq_qb[64], uniq_ne[64];
      uint8_t uniq_host[64];
      u32 n_uniq = 0u;
      int any_host = 0;
      size_t max_qb = 0u;
      for (u32 ip = 0; ip < m->n_layer; ip++) {
        const mat *w = &m->l[ip].egu;
        if (w->kind != MAT_RAWQ || w->sub != 18u || w->n_exp == 0u) continue;
        void *dev = NULL;
        for (u32 i = 0; i < g->n_ops && !dev; i++)
          if (g->ops[i].w == w && b->d[i].w1) dev = b->d[i].w1;
        if (!dev) dev = w->d1;
        if (!dev) { ok_all = 0; break; }
        int seen = 0;
        for (u32 k = 0; k < n_uniq; k++)
          if (uniq_ptr[k] == dev) { seen = 1; break; }
        if (seen) continue;
        if (n_uniq >= 64u) { ok_all = 0; break; }
        const u32 qb = (u32)ie_rawq_bytes(w);
        uniq_ptr[n_uniq] = dev;
        uniq_rows[n_uniq] = w->rows;
        uniq_nb[n_uniq] = w->nb;
        uniq_qb[n_uniq] = qb;
        uniq_ne[n_uniq] = w->n_exp;
        uniq_host[n_uniq] = (uint8_t)(w->host ? 1u : 0u);
        if (w->host) any_host = 1;
        if ((size_t)qb > max_qb) max_qb = (size_t)qb;
        n_uniq++;
      }
      if (ok_all && n_uniq > 0u && max_qb > 0u) {
        const u32 batch_e = 16u;
        void *scratch = NULL, *dev_in = NULL;
        HIP(H.Malloc(&scratch, (size_t)batch_e * max_qb));
        if (any_host) HIP(H.Malloc(&dev_in, (size_t)batch_e * max_qb));
        for (u32 u = 0; u < n_uniq; u++) {
          u32 rows = uniq_rows[u], nb = uniq_nb[u], qb = uniq_qb[u], ne = uniq_ne[u];
          const u32 gx = ((rows >> 2u) + 7u) / 8u;
          for (u32 e0 = 0; e0 < ne; e0 += batch_e) {
            u32 nb_e = ne - e0 < batch_e ? (ne - e0) : batch_e;
            void *src_p = (char *)uniq_ptr[u] + (size_t)e0 * qb;
            if (uniq_host[u]) {
              HIP(H.MemcpyAsync(dev_in, src_p, (size_t)nb_e * qb, hipMemcpyHostToDevice, cur_stream));
              void *ra[] = {&dev_in, &scratch, &rows, &nb, &qb, &nb_e};
              HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_IQ3XXS_FLUTE_R10], gx, nb_e, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
              HIP(H.MemcpyAsync(src_p, scratch, (size_t)nb_e * qb, hipMemcpyDeviceToHost, cur_stream));
            } else {
              void *ra[] = {&src_p, &scratch, &rows, &nb, &qb, &nb_e};
              HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_IQ3XXS_FLUTE_R10], gx, nb_e, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
              HIP(H.MemcpyAsync(src_p, scratch, (size_t)nb_e * qb, hipMemcpyDeviceToDevice, cur_stream));
            }
          }
        }
        HIP(H.DeviceSynchronize());
        HIP(H.Free(scratch));
        if (dev_in) HIP(H.Free(dev_in));
        b->ink_iq3_flute = 1;
        fprintf(stderr, "gpu: FLUTE IQ3_XXS repacked %u physical layers (0.0 MiB persistent VRAM%s)\n",
                n_uniq, any_host ? ", incl. host-pinned layers" : "");
      }
    }
  }
  /* R72 H36a (IE_INKLING_IQ4_REPACK=1, bit 144, opt-in OFF): wave-strided IQ4_NL MoE down repack (0 persistent VRAM). */
  b->ink_iq4_wave = 0;
  if (m->arch == ARCH_INKLING2 && !mk.on && ink_iq4_repack_want() &&
      b->k[K_INK_REPACK_IQ4NL_WAVE_R13] &&
      b->k[K_INK_GEXP_IQ4NL_WAVE_TAIL_T1_R13] && b->k[K_INK_GEXP_IQ4NL_WAVE_VER_R13] &&
      b->k[K_INK_GEXP_IQ4NL_WAVE_T1_R13] && b->k[K_INK_GEXP_IQ4NL_WAVE_COMPACT_R13] &&
      (b->k[K_INK_GEMM_IQ4NL_WAVE_M64_R17] || b->k[K_INK_GEMM_IQ4NL_WAVE_EXPMAJ_R13]) && b->k[K_INK_MOE_SORT_COMPACT_R6] &&
      !getenv("IE_GEMM_KX_NOE") && !getenv("IE_GEMV_NOBATCH") &&
      (!getenv("IE_DUMP_GPU_OPS") || getenv("IE_DUMP_GPU_OPS")[0] == '0') &&
      g->T <= 1024u && m->n_exp > 0u && m->n_exp <= 256u) {
    int ok_all = 1;
    u32 n_iq4_ops = 0u;
    for (u32 i = 0u; i < g->n_ops; i++) {
      const op *o0 = &g->ops[i];
      if (o0->kind != OP_GEMV_EXP || !o0->w || o0->w->kind != MAT_IQ4NL) continue;
      n_iq4_ops++;
      if (!b->d[i].w0 || !b->d[i].w1 ||
          o0->w->rows == 0u || (o0->w->rows & 3u) != 0u ||
          o0->w->nb == 0u || (o0->w->nb & 3u) != 0u || o0->w->n_exp == 0u) {
        ok_all = 0;
        break;
      }
    }
    if (ok_all && n_iq4_ops > 0u) {
      void *uw0[64], *uw1[64];
      u32 urows[64], unb[64], uqwn[64], uqsn[64], une[64];
      uint8_t uhost[64];
      u32 n_uniq = 0u;
      int any_host = 0;
      size_t max_qwb = 0u, max_qsb = 0u;
      for (u32 ip = 0u; ip < m->n_layer; ip++) {
        const mat *w = &m->l[ip].ed;
        if (w->kind != MAT_IQ4NL || w->n_exp == 0u) continue;
        void *d0 = NULL, *d1 = NULL;
        for (u32 i = 0u; i < g->n_ops && !d0; i++)
          if (g->ops[i].w == w && b->d[i].w0 && b->d[i].w1) { d0 = b->d[i].w0; d1 = b->d[i].w1; }
        if (!d0) { d0 = w->d0; d1 = w->d1; }
        if (!d0 || !d1) { ok_all = 0; break; }
        int seen = 0;
        for (u32 k = 0u; k < n_uniq; k++)
          if (uw0[k] == d0) { seen = 1; break; }
        if (seen) continue;
        if (n_uniq >= 64u) { ok_all = 0; break; }
        const u32 qwn = (u32)mat_qw_words(w->kind, w->rows, w->cols);
        const u32 qsn = (u32)mat_qs_n(w->kind, w->rows, w->cols);
        uw0[n_uniq] = d0; uw1[n_uniq] = d1;
        urows[n_uniq] = w->rows; unb[n_uniq] = w->nb;
        uqwn[n_uniq] = qwn; uqsn[n_uniq] = qsn; une[n_uniq] = w->n_exp;
        uhost[n_uniq] = (uint8_t)(w->host ? 1u : 0u);
        if (w->host) any_host = 1;
        if ((size_t)qwn * 4u > max_qwb) max_qwb = (size_t)qwn * 4u;
        if ((size_t)qsn * 2u > max_qsb) max_qsb = (size_t)qsn * 2u;
        n_uniq++;
      }
      if (ok_all && n_uniq > 0u && max_qwb > 0u && max_qsb > 0u) {
        const u32 batch_e = 16u;
        void *scr_qw = NULL, *scr_qs = NULL, *dev_qw = NULL, *dev_qs = NULL;
        HIP(H.Malloc(&scr_qw, (size_t)batch_e * max_qwb));
        HIP(H.Malloc(&scr_qs, (size_t)batch_e * max_qsb));
        if (any_host) {
          HIP(H.Malloc(&dev_qw, (size_t)batch_e * max_qwb));
          HIP(H.Malloc(&dev_qs, (size_t)batch_e * max_qsb));
        }
        for (u32 u = 0u; u < n_uniq; u++) {
          u32 rows = urows[u], nb = unb[u], qwn = uqwn[u], qsn = uqsn[u], ne = une[u];
          const u32 gx = ((rows >> 2u) + 7u) / 8u;
          for (u32 e0 = 0u; e0 < ne; e0 += batch_e) {
            u32 nb_e = ne - e0 < batch_e ? (ne - e0) : batch_e;
            void *sp0 = (char *)uw0[u] + (size_t)e0 * qwn * 4u;
            void *sp1 = (char *)uw1[u] + (size_t)e0 * qsn * 2u;
            if (uhost[u]) {
              HIP(H.MemcpyAsync(dev_qw, sp0, (size_t)nb_e * qwn * 4u, hipMemcpyHostToDevice, cur_stream));
              HIP(H.MemcpyAsync(dev_qs, sp1, (size_t)nb_e * qsn * 2u, hipMemcpyHostToDevice, cur_stream));
              void *ra[] = {&dev_qw, &dev_qs, &scr_qw, &scr_qs, &rows, &nb, &qwn, &qsn, &nb_e};
              HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_IQ4NL_WAVE_R13], gx, nb_e, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
              HIP(H.MemcpyAsync(sp0, scr_qw, (size_t)nb_e * qwn * 4u, hipMemcpyDeviceToHost, cur_stream));
              HIP(H.MemcpyAsync(sp1, scr_qs, (size_t)nb_e * qsn * 2u, hipMemcpyDeviceToHost, cur_stream));
            } else {
              void *ra[] = {&sp0, &sp1, &scr_qw, &scr_qs, &rows, &nb, &qwn, &qsn, &nb_e};
              HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_IQ4NL_WAVE_R13], gx, nb_e, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
              HIP(H.MemcpyAsync(sp0, scr_qw, (size_t)nb_e * qwn * 4u, hipMemcpyDeviceToDevice, cur_stream));
              HIP(H.MemcpyAsync(sp1, scr_qs, (size_t)nb_e * qsn * 2u, hipMemcpyDeviceToDevice, cur_stream));
            }
          }
        }
        HIP(H.DeviceSynchronize());
        HIP(H.Free(scr_qw));
        HIP(H.Free(scr_qs));
        if (dev_qw) HIP(H.Free(dev_qw));
        if (dev_qs) HIP(H.Free(dev_qs));
        b->ink_iq4_wave = 1;
        fprintf(stderr, "gpu: R72 H36a IQ4_NL wave-repacked %u physical layers (0.0 MiB persistent VRAM%s)\n",
                n_uniq, any_host ? ", incl. host-pinned layers" : "");
      }
    }
  }
  /* R72 H36b (IE_INKLING_Q4K_REPACK=1, bit 145, opt-in OFF): chunked wave-strided Q4_K output head repack (0 persistent VRAM). */
  b->ink_q4k_wave = 0;
  b->ink_q4k_w0 = NULL;
  b->ink_q4k_w1 = NULL;
  if (m->arch == ARCH_INKLING2 && !mk.on && ink_q4k_repack_want() &&
      b->k[K_INK_REPACK_Q4K_WAVE_R13] && b->k[K_INK_Q4K_HEAD_WAVE_R13] &&
      b->k[K_INK_Q4K_HEAD_WAVE_CAP_TOPK_R13] && b->k[K_INK_DS_BASE_Q4K_WAVE_IDMAP_R13] &&
      m->out.kind == MAT_Q4K && !m->out.host && m->out.rows > 0u &&
      (m->out.rows & 3u) == 0u && m->out.nb >= 8u && (m->out.nb & 7u) == 0u &&
      (!getenv("IE_DUMP_GPU_OPS") || getenv("IE_DUMP_GPU_OPS")[0] == '0') && !getenv("IE_GEMV_NOBATCH")) {
    void *out_w0 = (g->i_head < g->n_ops && g->ops[g->i_head].w == &m->out) ? b->d[g->i_head].w0 : m->out.d0;
    void *out_w1 = (g->i_head < g->n_ops && g->ops[g->i_head].w == &m->out) ? b->d[g->i_head].w1 : m->out.d1;
    if (out_w0 && out_w1) {
      u32 total_rows = m->out.rows, nb = m->out.nb;
      const u32 nsb = nb >> 3u;
      const u32 chunk_r = (total_rows < 16384u) ? total_rows : 16384u;
      void *tmp_qw = NULL, *tmp_qs = NULL;
      HIP(H.Malloc(&tmp_qw, (size_t)chunk_r * nb * 16u));
      HIP(H.Malloc(&tmp_qs, (size_t)chunk_r * (nb + nsb * 2u) * 2u));
      for (u32 row0 = 0u; row0 < total_rows; row0 += chunk_r) {
        u32 cur_r = (total_rows - row0 < chunk_r) ? (total_rows - row0) : chunk_r;
        const u32 gx = ((cur_r >> 2u) + 7u) / 8u;
        void *ra[] = {&out_w0, &out_w1, &tmp_qw, &tmp_qs, &total_rows, &row0, &cur_r, &nb};
        HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_Q4K_WAVE_R13], gx, 1, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
        HIP(H.MemcpyAsync((char *)out_w0 + (size_t)row0 * nb * 16u, tmp_qw, (size_t)cur_r * nb * 16u,
                          hipMemcpyDeviceToDevice, cur_stream));
        HIP(H.MemcpyAsync((char *)out_w1 + (size_t)row0 * nb * 2u, tmp_qs, (size_t)cur_r * nb * 2u,
                          hipMemcpyDeviceToDevice, cur_stream));
        HIP(H.MemcpyAsync((char *)out_w1 + (size_t)total_rows * nb * 2u + (size_t)row0 * nsb * 4u,
                          (char *)tmp_qs + (size_t)cur_r * nb * 2u, (size_t)cur_r * nsb * 4u,
                          hipMemcpyDeviceToDevice, cur_stream));
      }
      HIP(H.DeviceSynchronize());
      HIP(H.Free(tmp_qw));
      HIP(H.Free(tmp_qs));
      b->ink_q4k_wave = 1;
      b->ink_q4k_w0 = out_w0;
      b->ink_q4k_w1 = out_w1;
      fprintf(stderr, "gpu: R72 H36b Q4_K output head wave-repacked (%ux%u, 0.0 MiB persistent VRAM)\n",
              total_rows, m->out.cols);
    }
  }
  /* R72 H37 (IE_INKLING_Q8_REPACK=1, bit 146, opt-in OFF): contiguous packed Q8_0 wave copies for blk.6..17 T=1..16. */
  b->ink_q8_wave = 0;
  if (m->arch == ARCH_INKLING2 && !mk.on && ink_q8_repack_want() &&
      b->k[K_INK_REPACK_Q8_WAVE_R13] && b->k[K_INK_GEMV_Q8_WAVE_HT_R13] &&
      (!getenv("IE_DUMP_GPU_OPS") || getenv("IE_DUMP_GPU_OPS")[0] == '0') &&
      !getenv("IE_GEMV_NOBATCH") && m->loop_end > m->loop_start) {
    struct q8_uniq { void *w0, *w1, *q8p; u32 rows, nb; };
    struct q8_uniq *qu = NULL;
    u32 nqu = 0u, capqu = 0u;
    size_t tot_q8p = 0u;
    for (u32 i = 0u; i < g->n_ops; i++) {
      const op *o = &g->ops[i];
      if (o->kind != OP_GEMV_Q8 || !o->w || o->w->host || o->w->kind != MAT_Q8) continue;
      if (o->layer < (int)m->loop_start || o->layer >= (int)m->loop_end) continue;
      if (o->w->rows < 128u || (o->w->rows & 3u) != 0u || o->w->nb < 8u || (o->w->nb & 7u) != 0u) continue;
      if (!b->d[i].w0 || !b->d[i].w1) continue;
      int seen = 0;
      for (u32 k = 0u; k < nqu; k++)
        if (qu[k].w0 == b->d[i].w0 && qu[k].w1 == b->d[i].w1) { seen = 1; break; }
      if (seen) continue;
      if (nqu == capqu) {
        capqu = capqu ? capqu * 2u : 64u;
        qu = realloc(qu, (size_t)capqu * sizeof(*qu));
        if (!qu) ie_die("out of memory (q8_repack)");
      }
      qu[nqu++] = (struct q8_uniq){b->d[i].w0, b->d[i].w1, NULL, o->w->rows, o->w->nb};
    }
    if (nqu > 0u) {
      b->ink_q8p_op = calloc(g->n_ops, sizeof(void *));
      b->ink_q8p_allocs = calloc(nqu, sizeof(void *));
      if (!b->ink_q8p_op || !b->ink_q8p_allocs) ie_die("out of memory (q8_repack tables)");
      for (u32 k = 0u; k < nqu; k++) {
        const size_t bytes = (size_t)qu[k].rows * (size_t)qu[k].nb * 34u;
        void *q8p = NULL;
        HIP(H.Malloc(&q8p, bytes));
        u32 rows = qu[k].rows, nb = qu[k].nb;
        const u32 gx = ((rows >> 2u) + 7u) / 8u;
        void *ra[] = {&qu[k].w0, &qu[k].w1, &q8p, &rows, &nb};
        HIP(H.ModuleLaunchKernel(b->k[K_INK_REPACK_Q8_WAVE_R13], gx, 1, 1, 256, 1, 1, 0, cur_stream, ra, NULL));
        qu[k].q8p = q8p;
        b->ink_q8p_allocs[b->ink_q8p_nalloc++] = q8p;
        tot_q8p += bytes;
      }
      HIP(H.DeviceSynchronize());
      for (u32 i = 0u; i < g->n_ops; i++) {
        const op *o = &g->ops[i];
        if (o->kind != OP_GEMV_Q8 || !b->d[i].w0) continue;
        for (u32 k = 0u; k < nqu; k++)
          if (qu[k].w0 == b->d[i].w0 && qu[k].w1 == b->d[i].w1) { b->ink_q8p_op[i] = qu[k].q8p; break; }
      }
      b->ink_q8_wave = 1;
      fprintf(stderr, "gpu: R72 H37 Q8_0 wave-repacked %u blk.%u..%u matrices (%.1f MiB opt-in VRAM)\n",
              nqu, m->loop_start, m->loop_end - 1u, (double)tot_q8p / 1048576.0);
    }
    free(qu);
  }
  if (b->moe_c_on) ink_moe_cache_prepop(b);
  HIP(H.EventCreate(&b->e0));
  HIP(H.EventCreate(&b->e1));
  const char *pe = getenv("IE_PROFILE");
  b->prof = pe && pe[0] >= '1' && pe[0] <= '3' ? pe[0] - '0' : 0; /* 1: decode steps; 2: prompt chunks; 3: MTP drafts */
  if (b->prof) {
    b->pev = calloc(b->g->n_ops, sizeof(hipEvent_t));
    b->pms = calloc(b->g->n_ops, sizeof(double));
    if (!b->pev || !b->pms) ie_die("out of memory");
    for (uint32_t i = 0; i < b->g->n_ops; i++) HIP(H.EventCreate(&b->pev[i]));
  }
  const char *te = getenv("IE_TRACE");
  if (te && te[0]) {
    if (!(tr_f = fopen(te, "w"))) ie_die("cannot write %s", te);
    tr_call = tr_n = tr_pos = tr_T = tr_head = tr_pending = tr_dropped = 0;
    tr_reported = tr_invalid = 0;
    fprintf(tr_f, "call,pos,T_run,launch,phase,op,layer,kernel,groups,T,weight_bytes,op_end,commands\n");
    const char *timing = getenv("IE_TRACE_GPU");
    if (timing && !strcmp(timing, "1")) {
      if (!H.EventQuery) ie_die("IE_TRACE_GPU requires hipEventQuery");
      size_t bytes = strlen(te) + sizeof ".gpu.csv";
      char *path = ie_alloc(bytes);
      snprintf(path, bytes, "%s.gpu.csv", te);
      if (!(tr_gpu = fopen(path, "w"))) ie_die("cannot write %s", path);
      free(path);
      tr_events = calloc(TR_EVENT_CAP, sizeof *tr_events);
      if (!tr_events) ie_die("cannot allocate GPU trace events");
      const char *stride = getenv("IE_TRACE_GPU_STRIDE");
      tr_stride = stride ? (uint32_t)strtoul(stride, NULL, 10) : 1u;
      if (!tr_stride) tr_stride = 1u;
      fprintf(tr_gpu, "launch,gpu_us\n");
    }
  }
  if (n_sdev) fprintf(stderr, "gpu: %u arrays (%.2f GB) streamed at load, in %u allocations (IE_SLAB_MB=N: blocks of N MiB)\n", n_sdev, sdev_bytes / 1e9, sdev.n);
  if (n_shost) fprintf(stderr, "gpu: token embedding in pinned host memory (%.2f GB; IE_EMBED_HOST=0: in VRAM)\n", shost_bytes / 1e9);
  if (b->kv_grow == 1)
    fprintf(stderr, "gpu: KV cache mapped as the context grows (chunks of %zu MiB, steps of %u positions; IE_KV_GROW=0: one array of %u positions)\n",
            b->kv_chunk >> 20, b->kv_step, g->n_ctx);
  else if (b->kv_grow == 2)
    fprintf(stderr, "gpu: KV cache in separate arrays per layer (no virtual memory in the runtime)\n");
  fprintf(stderr, "gpu: %u arrays uploaded (%u allocations), arena %u bytes, KV cache %zu bytes, linear state %zu bytes\n", b->nh,
          b->us.n, g->arena, 2 * kv, rbytes + sbytes + 2 * recbytes);
  { /* IE_KV_PREMAP=N: back the first N positions of the KV cache now, with every array uploaded and the GPU idle */
    const char *pm = getenv("IE_KV_PREMAP");
    const long pmn = pm ? atol(pm) : 4096L;
    if (b->kv_grow == 1 && pmn > 1) kv_ensure(b, (u32)(pmn < (long)g->n_ctx ? pmn : (long)g->n_ctx));
  }
  {
    const int sh = !(getenv("IE_SNAP_HOST") && getenv("IE_SNAP_HOST")[0] == '0');
    b->base.snap_in_ram = sh;
  }
  {
    size_t fr = 0, tot = 0; /* what is left for the run: a context that fills the card makes the driver move buffers to system memory */
    if (H.MemGetInfo(&fr, &tot) == 0)
      fprintf(stderr, "gpu: VRAM free after loading: %.0f MB of %.0f MB; %u device allocations\n", fr / 1e6, tot / 1e6, n_dalloc);
  }
  if (b->ink_sp_sync && !b->ink_sp_poisoned) {
    /* Run H17/H16 persistent co-residency probes once at open so first decode/verify step never stalls mid-layer. */
    int probed_any = 0;
    const int k_h17 = b->k[K_INK_LC_PIPE_MLP_EXACT_R16] ? K_INK_LC_PIPE_MLP_EXACT_R16
                    : (b->k[K_INK_LC_PIPE_MLP_R11] ? K_INK_LC_PIPE_MLP_R11 : -1);
    if (k_h17 >= 0) {
      void *zptr = NULL;
      u32 ng = ink_h17_ng(), z32 = 0u, dim = 2304u, nb_dn = 144u, rank = 64u, t1 = 1u, pflags = 4u;
      float eps = m->eps;
      uint64_t bt = 0ull, kt = 0ull;
      void *pa[] = {&zptr, &zptr, &zptr, &zptr, &zptr, &zptr,
                    &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr,
                    &b->ink_sp_sync, &ng, &z32, &dim, &nb_dn, &rank, &t1, &pflags, &eps,
                    &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &bt, &kt};
      HIP(H.ModuleLaunchKernel(b->k[k_h17], ng, 1u, 1u, 256u, 1u, 1u, 0u, cur_stream, pa, NULL));
      b->ink_h17_probed = 1;
      probed_any = 1;
    } else if (b->k[K_INK_LC_PIPE_ATTN_EXACT_R16] || b->k[K_INK_LC_PIPE_ATTN_R11]) {
      const int k_h17a = b->k[K_INK_LC_PIPE_ATTN_EXACT_R16] ? K_INK_LC_PIPE_ATTN_EXACT_R16 : K_INK_LC_PIPE_ATTN_R11;
      void *zptr = NULL;
      u32 ng = ink_h17_ng(), z32 = 0u, dim = 2304u, nb_dn = 144u, rank = 64u, t1 = 1u, pflags = 4u;
      float eps = m->eps;
      uint64_t bt = 0ull, kt = 0ull;
      void *pa[] = {
          &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr,
          &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr,
          &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr, &zptr,
          &b->ink_sp_sync, &ng, &dim, &nb_dn, &rank, &t1, &pflags, &eps,
          &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &z32, &bt, &kt};
      HIP(H.ModuleLaunchKernel(b->k[k_h17a], ng, 1u, 1u, 256u, 1u, 1u, 0u, cur_stream, pa, NULL));
      b->ink_h17_probed = 1;
      probed_any = 1;
    }
    if (b->k[K_INK_MONOMOE_T1_R11]) {
      void *zptr = NULL;
      u32 ng = ink_h16_ng(), z32 = 0u, pflags = (b->ink_iq3_flute ? 1u : 0u) | 2u;
      float zf = 0.0f;
      uint64_t bt = 0ull, kt = 0ull;
      void *pa[] = {&zptr, &zptr, &zptr, &zptr, &zptr, &zf,
                    &zptr, &zptr, &zptr, &z32, &z32, &zf, &zf,
                    &zptr, &zptr, &zptr, &z32, &z32,
                    &zptr, &zptr, &zptr, &zptr, &zf, &z32,
                    &z32, &z32, &z32, &z32, &ng, &pflags, &b->ink_sp_sync, &bt, &kt};
      HIP(H.ModuleLaunchKernel(b->k[K_INK_MONOMOE_T1_R11], ng, 1u, 1u, 256u, 1u, 1u, 0u, cur_stream, pa, NULL));
      b->ink_h16_probed = 1;
      probed_any = 1;
    }
    if (probed_any) {
      HIP(H.StreamSynchronize(cur_stream));
      u32 pf = 0u;
      HIP(H.Memcpy(&pf, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost));
      if (pf != 0u) {
        b->ink_sp_poisoned = 1;
        fprintf(stderr, "gpu: H17/H16 startup co-residency probe FAILED (flag=%u) -> latching off\n", pf);
      }
    }
  }
  route_stats_init(b);
  return &b->base;
}

/* debug, IE_DBG_TWICE=NAME: every launch of kernel NAME runs twice (wrong outputs where it updates in place): a
 * verify's time grows by what that kernel costs there, launch gaps included */
static int dbg_twice(int k) {
  static int t = -2;
  if (t == -2) {
    const char *e = getenv("IE_DBG_TWICE");
    t = -1;
    for (int i = 0; e && i < K_N; i++)
      if (!strcmp(kname[i], e)) t = i;
  }
  return k == t;
}
/* IE_FLUSH_EVERY=N: an event recorded on the stream after every N launches (0: none). On Windows the runtime's queue
 * thread keeps all the launches between two event records as one batch, and when the host waits for the end of a run
 * it first waits for the GPU and then retires the batch's commands one at a time, before it reports any of them as
 * done: a decode step of 2,222 launches is reported about 5 ms after the GPU has finished it (hipEventElapsedTime
 * 6.5 ms, host 13 ms). A record ends the batch (HostQueue::loop flushes on the marker), so the queue thread retires
 * the earlier batches while the GPU runs the later ones. Not while a stream captures a graph (cur_stream set). */
static hipEvent_t fl_ev;
static int fl_every = -2;     /* -2: uninit, -1: auto (Inkling-2 T=1), 0: off, >0: explicit global */
static int fl_every_ver = -2; /* -2: uninit, 0: off, >0: Inkling-2 T=2..16 verify (R40 H19) */
static unsigned fl_cnt;
static void fl_mark(const gpu_backend *b) {
  if (fl_every == -2) {
    const char *e = getenv("IE_FLUSH_EVERY");
    if (e && *e) {
      fl_every = atoi(e);
      if (fl_every < 0) fl_every = 0;
      if (fl_every) fprintf(stderr, "gpu: an event record every %d launches (IE_FLUSH_EVERY)\n", fl_every);
    } else {
      fl_every = -1;
    }
  }
  if (fl_every_ver == -2) {
    const char *ev = getenv("IE_FLUSH_EVERY_VER");
    if (ev && *ev) {
      fl_every_ver = atoi(ev);
      if (fl_every_ver < 0) fl_every_ver = 0;
      if (fl_every_ver) fprintf(stderr, "gpu: verify event record every %d launches (IE_FLUSH_EVERY_VER)\n", fl_every_ver);
    } else {
      fl_every_ver = 0;
    }
  }
  int lim = 0;
  if (fl_every >= 0) {
    lim = fl_every;
  } else if (b->m->arch == ARCH_INKLING2) {
#ifdef _WIN32
    if (b->in_step) lim = 64;
    else if (b->in_verify) lim = fl_every_ver;
#else
    if (b->in_verify) lim = fl_every_ver;
#endif
  }
  if (!lim || cur_stream || ++fl_cnt < (unsigned)lim) return;
  fl_cnt = 0;
  if (!fl_ev) HIP(ie_event_create_notiming(&fl_ev));
  HIP(H.EventRecord(fl_ev, NULL));
}
static inline void hip_launch_raw(gpu_backend *b, int k,
                                  unsigned gx, unsigned gy, unsigned gz,
                                  unsigned bx, unsigned by, unsigned bz,
                                  unsigned lds_bytes, hipStream_t st, void **args) {
  const k_arg_meta *km = &b->kmeta[k];
  if (b->use_packed_args && km->ok) {
    _Alignas(16) uint8_t kbuf[KMETA_MAX_BYTES];
    size_t ksz = (size_t)km->total_bytes;
    uint32_t prev = 0u;
    const uint32_t na = km->n_args;
    for (uint32_t i = 0u; i < na; i++) {
      const uint32_t off = km->off[i];
      const uint32_t sz = km->sz[i];
      if (off > prev) memset(kbuf + prev, 0, off - prev);
      if (sz == 8u) memcpy(kbuf + off, args[i], 8u);
      else if (sz == 4u) memcpy(kbuf + off, args[i], 4u);
      else memcpy(kbuf + off, args[i], sz);
      prev = off + sz;
    }
    void *extra[5] = {
      IE_HIP_LAUNCH_PARAM_BUFFER_POINTER, (void *)kbuf,
      IE_HIP_LAUNCH_PARAM_BUFFER_SIZE,    (void *)&ksz,
      IE_HIP_LAUNCH_PARAM_END
    };
    HIP(H.ModuleLaunchKernel(b->k[k], gx, gy, gz, bx, by, bz, lds_bytes, st, NULL, extra));
  } else {
    HIP(H.ModuleLaunchKernel(b->k[k], gx, gy, gz, bx, by, bz, lds_bytes, st, args, NULL));
  }
}
/* IE_KCAP=NAME[@N][,NAME[@N]...] writes one launch of each named kernel (symbol name) to a file that tools/kbench.c
 * replays, and exits once every name is captured. NAME@N takes that kernel's launch N (0-based), otherwise
 * IE_KCAP_SKIP=N skips the first N launches of each. IE_KCAP_PHASE=P counts
 * only launches in trace phase P (verify, decode, prefill, ds_draft, ...), IE_KCAP_OUT=FILE names the file of a
 * single name (default kcap.bin), IE_KCAP_DIR=DIR writes DIR/NAME.kcap per name instead, IE_KCAP_EXIT=0 keeps
 * running, IE_KCAP_MAX_MB caps the bytes kept per allocation (default 4096).
 * Format (little endian): "IEKCAP01"; u32 name length, name; u32 gx gy gz bx by bz lds; u32 argument count, then per
 * argument u32 size, u32 allocation (~0: a plain value), u64 offset in it, 8 value bytes. An 8-byte argument that
 * hipMemGetAddressRange resolves is a pointer. Then u32 allocation count and, per allocation, its bytes from the
 * lowest argument pointer to its end as pieces (u32 length + bytes, a 0 length ends it; a range mapped on demand,
 * like the KV cache, ends at the first piece that does not read). Last, per allocation, the FNV-1a hash of its bytes
 * after the launch, so a replay can check that it reproduces the engine's result. */
enum { KCAP_MAX_REG = 64, KCAP_PIECE = 4u << 20, KCAP_MAX_NAMES = 64 };
static struct {
  int state; /* 0: env not read, 1: armed, 2: off or done */
  char *names[KCAP_MAX_NAMES];
  long skip[KCAP_MAX_NAMES];
  u32 n_names, n_left;
  const char *phase;
  FILE *f;
  u32 nreg;
  uint8_t *lo[KCAP_MAX_REG];
  size_t len[KCAP_MAX_REG];
  uint8_t *buf;
  char path[1024], tmp[1040]; /* written to tmp, renamed to path when complete: a crash leaves no truncated capture */
} kc;

static uint64_t kcap_hash(uint64_t h, const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
static void kcap_w(const void *p, size_t n) {
  if (fwrite(p, 1, n, kc.f) != n) ie_die("IE_KCAP: write failed");
}
static void kcap_u32(u32 v) { kcap_w(&v, 4); }

/* Before a launch: 1 if this is the launch to capture (its arguments and input bytes are written). */
static int kcap_pre(gpu_backend *b, int k, unsigned gx, unsigned gy, unsigned lds, void **args) {
  if (kc.state == 2) return 0;
  if (!kc.state) {
    const char *e = getenv("IE_KCAP");
    kc.state = (e && e[0]) ? 1 : 2;
    if (kc.state == 2) return 0;
    if (!H.MemGetAddressRange) ie_die("IE_KCAP: the HIP runtime has no hipMemGetAddressRange");
    const long skip = getenv("IE_KCAP_SKIP") ? atol(getenv("IE_KCAP_SKIP")) : 0;
    char *list = strdup(e);
    for (char *t = strtok(list, ","); t; t = strtok(NULL, ",")) {
      if (kc.n_names == KCAP_MAX_NAMES) ie_die("IE_KCAP: more than %d names", KCAP_MAX_NAMES);
      char *at = strchr(t, '@'); /* NAME@N: that kernel's launch N (0-based) instead of IE_KCAP_SKIP */
      kc.skip[kc.n_names] = at ? atol(at + 1) : skip;
      if (at) *at = '\0';
      kc.names[kc.n_names++] = t;
    }
    kc.n_left = kc.n_names;
    kc.phase = (getenv("IE_KCAP_PHASE") && getenv("IE_KCAP_PHASE")[0]) ? getenv("IE_KCAP_PHASE") : NULL;
    if (!kc.n_names) kc.state = 2;
  }
  if (b->ink_graph_cap || (kc.phase && strcmp(tr_phase, kc.phase) != 0)) return 0;
  const char *ln = kmeta_loaded_name(b->m, k);
  u32 ni = 0;
  while (ni < kc.n_names && (!kc.names[ni] || strcmp(ln, kc.names[ni]) != 0)) ni++;
  if (ni == kc.n_names || kc.skip[ni]-- > 0) return 0;
  kc.names[ni] = NULL; /* captured */
  const k_arg_meta *km = &b->kmeta[k];
  if (!km->ok) ie_die("IE_KCAP: no argument metadata for %s", ln);
  char path[1024];
  const char *dir = getenv("IE_KCAP_DIR");
  if (dir && dir[0]) snprintf(path, sizeof path, "%s/%s.kcap", dir, ln);
  else snprintf(path, sizeof path, "%s", (getenv("IE_KCAP_OUT") && getenv("IE_KCAP_OUT")[0]) ? getenv("IE_KCAP_OUT") : "kcap.bin");
  const char *out = path;
  const size_t cap = (getenv("IE_KCAP_MAX_MB") ? (size_t)atol(getenv("IE_KCAP_MAX_MB")) : 4096u) << 20;
  HIP(H.DeviceSynchronize());
  /* The memory of each pointer argument. hipMemGetAddressRange gives one physical chunk of a range mapped on demand
   * (the KV caches: 4 MiB chunks), so a range grows over the chunks of the same size mapped right after it. Ranges that
   * overlap merge, so arguments that share memory still share it in the replay. */
  uint8_t *base[KCAP_MAX_REG], *end[KCAP_MAX_REG];
  int reg[KMETA_MAX_ARGS];
  kc.nreg = 0;
  for (u32 i = 0; i < km->n_args; i++) {
    reg[i] = -1;
    if (km->sz[i] != 8u) continue;
    uint8_t *p;
    memcpy(&p, args[i], 8);
    void *ab = NULL;
    size_t as = 0;
    if (!p || H.MemGetAddressRange(&ab, &as, p) != 0 || !ab || !as) continue;
    uint8_t *b0 = (uint8_t *)ab, *e0 = b0 + as;
    if (as <= (64u << 20)) {
      for (;;) {
        void *nb = NULL;
        size_t ns = 0;
        if ((size_t)(e0 - b0) >= cap || H.MemGetAddressRange(&nb, &ns, e0) != 0 || (uint8_t *)nb != e0 || ns != as) break;
        e0 += ns;
      }
    }
    reg[i] = 0;
    u32 r = 0;
    while (r < kc.nreg && (e0 <= base[r] || b0 >= end[r])) r++;
    if (r == kc.nreg) {
      if (kc.nreg == KCAP_MAX_REG) ie_die("IE_KCAP: more than %d allocations", KCAP_MAX_REG);
      base[r] = b0, end[r] = e0, kc.nreg++;
    } else {
      if (b0 < base[r]) base[r] = b0;
      if (e0 > end[r]) end[r] = e0;
    }
  }
  for (int merged = 1; merged;) { /* a grown range may now overlap others */
    merged = 0;
    for (u32 a = 0; a < kc.nreg && !merged; a++)
      for (u32 c = a + 1; c < kc.nreg && !merged; c++)
        if (base[c] < end[a] && base[a] < end[c]) {
          if (base[c] < base[a]) base[a] = base[c];
          if (end[c] > end[a]) end[a] = end[c];
          base[c] = base[kc.nreg - 1], end[c] = end[kc.nreg - 1], kc.nreg--, merged = 1;
        }
  }
  for (u32 r = 0; r < kc.nreg; r++) kc.lo[r] = end[r];
  for (u32 i = 0; i < km->n_args; i++) {
    if (reg[i] < 0) continue;
    uint8_t *p;
    memcpy(&p, args[i], 8);
    u32 r = 0;
    while (!(p >= base[r] && p < end[r])) r++;
    reg[i] = (int)r;
    if (p < kc.lo[r]) kc.lo[r] = p;
  }
  snprintf(kc.path, sizeof kc.path, "%s", out);
  snprintf(kc.tmp, sizeof kc.tmp, "%s.tmp", out);
  if (!(kc.f = fopen(kc.tmp, "wb"))) ie_die("IE_KCAP: cannot write %s", kc.tmp);
  kcap_w("IEKCAP01", 8);
  kcap_u32((u32)strlen(ln));
  kcap_w(ln, strlen(ln));
  const u32 geo[7] = {gx, gy, 1u, 256u, 1u, 1u, lds};
  kcap_w(geo, sizeof geo);
  kcap_u32(km->n_args);
  for (u32 i = 0; i < km->n_args; i++) {
    uint8_t v[8] = {0};
    uint64_t off = 0;
    memcpy(v, args[i], km->sz[i]);
    if (reg[i] >= 0) {
      uint8_t *p;
      memcpy(&p, args[i], 8);
      off = (uint64_t)(p - kc.lo[reg[i]]);
    }
    kcap_u32(km->sz[i]);
    kcap_u32(reg[i] >= 0 ? (u32)reg[i] : ~0u);
    kcap_w(&off, 8);
    kcap_w(v, 8);
  }
  if (!(kc.buf = malloc(KCAP_PIECE))) ie_die("out of memory");
  kcap_u32(kc.nreg);
  for (u32 r = 0; r < kc.nreg; r++) {
    size_t want = (size_t)(end[r] - kc.lo[r]), got = 0;
    if (want > cap) want = cap;
    while (got < want) {
      size_t n = want - got < KCAP_PIECE ? want - got : KCAP_PIECE;
      if (H.Memcpy(kc.buf, kc.lo[r] + got, n, hipMemcpyDeviceToHost) != 0) break;
      kcap_u32((u32)n);
      kcap_w(kc.buf, n);
      got += n;
    }
    kcap_u32(0u);
    kc.len[r] = got;
    fprintf(stderr, "kcap: allocation %u: %.1f MB\n", r, got / 1048576.0);
  }
  fprintf(stderr, "kcap: %s grid %u x %u, %u arguments, %u allocations -> %s\n", ln, gx, gy, km->n_args, kc.nreg, out);
  return 1;
}
/* After a captured launch: the hashes of the output bytes; once every name is captured, exit unless IE_KCAP_EXIT=0. */
static void kcap_post(void) {
  HIP(H.DeviceSynchronize());
  for (u32 r = 0; r < kc.nreg; r++) {
    uint64_t h = 1469598103934665603ull;
    for (size_t got = 0; got < kc.len[r];) {
      size_t n = kc.len[r] - got < KCAP_PIECE ? kc.len[r] - got : KCAP_PIECE;
      HIP(H.Memcpy(kc.buf, kc.lo[r] + got, n, hipMemcpyDeviceToHost));
      h = kcap_hash(h, kc.buf, n);
      got += n;
    }
    kcap_w(&h, 8);
  }
  if (fclose(kc.f) != 0) ie_die("IE_KCAP: write failed");
  remove(kc.path);
  if (rename(kc.tmp, kc.path) != 0) ie_die("IE_KCAP: cannot rename %s", kc.tmp);
  free(kc.buf);
  if (--kc.n_left) return;
  kc.state = 2;
  fprintf(stderr, "kcap: done\n");
  if (!getenv("IE_KCAP_EXIT") || strcmp(getenv("IE_KCAP_EXIT"), "0") != 0) exit(0);
}

static uint64_t launch_n; /* kernel launches issued so far */
static void launch_grid(gpu_backend *b, int k, unsigned groups, unsigned T, unsigned lds_bytes, void **args) {
  if (mk_put(k, groups, T, lds_bytes, args)) { tr_mk_add(mk.n); return; }
  tr_event *event = tr_begin();
  const int kcap = kcap_pre(b, k, groups, T, lds_bytes, args);
  hip_launch_raw(b, k, groups, T, 1, 256, 1, 1, lds_bytes, cur_stream, args);
  if (kcap) kcap_post();
  launch_n++;
  tr_launch(kname[k], groups, T, &tr_op, 1, event);
  if (dbg_twice(k)) {
    event = tr_begin();
    hip_launch_raw(b, k, groups, T, 1, 256, 1, 1, lds_bytes, cur_stream, args);
    launch_n++;
    tr_launch(kname[k], groups, T, &tr_op, 1, event);
  }
  fl_mark(b);
}
static void launch_lds(gpu_backend *b, int k, unsigned groups, unsigned lds_bytes, void **args) {
  launch_grid(b, k, groups, 1, lds_bytes, args);
}
/* groups x T workgroups: grid dimension y is the token (kernels with byte strides) */
static void launch_t(gpu_backend *b, int k, unsigned groups, unsigned T, void **args) {
  launch_grid(b, k, groups, T, 0, args);
}
static void launch(gpu_backend *b, int k, unsigned groups, void **args) { launch_lds(b, k, groups, 0, args); }

