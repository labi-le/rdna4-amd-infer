
static double ds_now_ms(void) {
#ifdef _WIN32
  LARGE_INTEGER f, t;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&t);
  return 1e3 * (double)t.QuadPart / (double)f.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
#endif
}

static void ds_gemv(gpu_backend *b, int kind, void *w0, void *w1, void *X, void *Y, u32 rows, u32 nb,
                    void *bias, void *R, u32 T, u32 xs, u32 ys, u32 rs, float eps) {
  void *nul = NULL;
  if (kind == MAT_Q4K && b->ink_q4k_wave && w0 == b->ink_q4k_w0) {
    if (T >= 17u) ie_die("dspark: IE_INKLING_Q4K_REPACK=1 does not support T=%u >= 17 ds_gemv", T);
    const u32 gr = (rows + 31u) / 32u;
    u32 unpad0 = 0u;
    float cap0 = 0.0f;
    for (u32 t0 = 0u; t0 < T; t0 += 8u) {
      u32 tn = T - t0 < 8u ? T - t0 : 8u;
      void *Xb = (char *)X + (size_t)t0 * xs, *Yb = (char *)Y + (size_t)t0 * ys * 4u;
      void *Rb = R ? (void *)((char *)R + (size_t)t0 * rs * 4u) : NULL;
      void *qa[] = {&w0, &w1, &Xb, &Yb, &rows, &nb, &bias, &Rb, &tn, &xs, &ys, &rs, &unpad0, &cap0};
      launch(b, K_INK_Q4K_HEAD_WAVE_R13, gr >= 253u && gr <= 256u ? 257u : gr, qa);
    }
    return;
  }
  if (T == 1u) {
    void *a[] = {&w0, &w1, &X, &Y, &rows, &nb, &bias, &R, &nul, &nul, &nul, &eps, &b->gm_count};
    const int k = kind == MAT_Q4K ? K_GEMV_Q4K : kind == MAT_Q6K ? K_GEMV_Q6K : kind == MAT_Q4 ? K_GEMV_Q4 : K_GEMV_Q8;
    launch(b, k, gemv_groups(rows), a);
    return;
  }
  if (kind == MAT_Q4K || kind == MAT_Q6K) { /* the launches of OP_GEMV_Q4K / OP_GEMV_Q6K (run_ops) */
    const int q6 = kind == MAT_Q6K;
    void *a[] = {&w0, &w1, &X, &Y, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
    if (T >= 17u && nb % 8u == 0u) {
      launch(b, q6 ? K_GEMM_Q6KR : K_GEMM_Q4KR, ((rows + 127u) / 128u) * ((T + 63u) / 64u), a);
    } else if (T <= 8u) {
      const u32 g8 = (rows + 63u) / 64u;
      launch(b, q6 ? K_GEMV_Q6K_TR8 : K_GEMV_Q4K_TR8, g8 >= 253u && g8 <= 256u ? 257u : g8, a);
    } else if (T <= 16u) {
      const u32 gr = (rows + 31u) / 32u;
      launch(b, q6 ? K_GEMV_Q6K_TR : K_GEMV_Q4K_TR, gr >= 253u && gr <= 256u ? 257u : gr, a);
    } else {
      ie_die("dspark: a %s matrix of %u columns for %u tokens has no kernel", q6 ? "Q6_K" : "Q4_K", nb * 32u, T);
    }
    return;
  }
  void *a[] = {&w0, &w1, &X, &Y, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
  if (T >= 17u && nb % 4u == 0u) {
    const u32 gk = (b->k[K_INK_GEMM_Q8_MED_R9] && rows >= 512u) ? K_INK_GEMM_Q8_MED_R9
                   : (b->k[K_INK_GEMM_Q8_MED_R7] && rows >= 512u) ? K_INK_GEMM_Q8_MED_R7
                   : (b->k[K_INK_GEMM_Q8_MED_R2] ? K_INK_GEMM_Q8_MED_R2 : K_GEMM_Q8R);
    const u32 gr = (gk == K_INK_GEMM_Q8_MED_R9 || gk == K_INK_GEMM_Q8_MED_R7 || gk == K_INK_GEMM_Q8_MED_R2) ? 128u : 256u;
    launch(b, gk, ((rows + gr - 1u) / gr) * ((T + 63u) / 64u), a);
  } else {
    const u32 gr = (rows + 31u) / 32u;
    launch(b, K_GEMV_Q8_TR, gr >= 253u && gr <= 256u ? 257u : gr, a);
  }
}

static void ds_gemv_zsync(gpu_backend *b, int kind, void *w0, void *w1, void *X, void *Y, u32 rows, u32 nb,
                          void *bias, void *R, void *ds_ctrl) {
  void *a[] = {&w0, &w1, &X, &Y, &rows, &nb, &bias, &R, &ds_ctrl};
  const int k = kind == MAT_Q4K ? K_DS_GEMV_Q4K_ZSYNC_R5
                                : kind == MAT_Q6K ? K_DS_GEMV_Q6K_ZSYNC_R5 : K_DS_GEMV_Q8_ZSYNC_R5;
  launch(b, k, gemv_groups(rows), a);
}

/* IE_DS_SPLIT=1|q4 (default Q4_0: 29.0 MB) or IE_DS_SPLIT=q8 (Q8_0: 54.7 MB): the DSpark draft head in two parts.
 * Draft i's logits are W q8(hidden_i + bias) + P lat_i with P = W Hout ([vocab, r]): W is read once per step for all
 * drafts together, and each draft reads compact P. */
static void ds_split_setup(gpu_backend *b) {
  const dspark *d = b->m->ds;
  const u32 dim = d->dim, r = d->markov_rank, r_nb = r / 32u, nb_dim = dim / 32u, hrows = b->ds.head_rows, B = d->block;
  const char *se = getenv("IE_DS_SPLIT");
  const int use_q8 = se && (se[0] == 'q' || se[0] == 'Q') && se[1] == '8';
  if (r % 32u || (use_q8 ? !ie_q8_sizes_ok(hrows, r_nb) : !ie_sizes_ok(hrows, r_nb))) {
    fprintf(stderr, "gpu: dspark split head not used (%u rows x rank %u is outside %s layout)\n", hrows, r, use_q8 ? "Q8_0" : "Q4_0");
    return;
  }
  const double t0 = ds_now_ms();
  float eps = d->eps;
  void *nul = NULL;
  const size_t lq = q8_bytes(r_nb);
  uint8_t *oh = ie_alloc(lq);
  float *cols = ie_alloc((size_t)r * hrows * 4u);
  HIP(H.Malloc((void **)&b->ds.zero, (size_t)dim * 4u));
  HIP(H.Memset(b->ds.zero, 0, (size_t)dim * 4u));
  for (u32 j = 0; j < r; j++) { /* column j: W q8(Hout e_j) */
    const float one = 1.0f;
    const u32 s1 = 1u;
    memset(oh, 0, lq);
    oh[j] = 1u;                                          /* the int8 value */
    memcpy(oh + 32u * r_nb + 4u * (j / 32u), &one, 4u);  /* its block's scale */
    memcpy(oh + 36u * r_nb + 4u * (j / 32u), &s1, 4u);   /* and sum */
    HIP(H.Memcpy(b->ds.lat_q8, oh, lq, hipMemcpyHostToDevice));
    ds_gemv(b, d->mk_hidden_out.kind, b->ds.mk_ho_w0, b->ds.mk_ho_w1, b->ds.lat_q8, b->ds.delta, dim, r_nb, NULL, NULL, 1u, 0u, 0u, 0u, eps);
    void *ada[] = {&b->ds.delta, &b->ds.zero, &nul, &b->ds.h_q8, (void *)&dim};
    launch(b, K_DS_ADD_Q8_R4, (dim + 255u) / 256u, ada);
    ds_gemv(b, b->ds.head_kind, b->ds.head_w0, b->ds.head_w1, b->ds.h_q8, b->ds.logits, hrows, nb_dim, NULL, NULL, 1u, 0u, 0u, 0u, eps);
    HIP(H.Memcpy(cols + (size_t)j * hrows, b->ds.logits, (size_t)hrows * 4u, hipMemcpyDeviceToHost));
  }
  mat P;
  memset(&P, 0, sizeof P);
  P.rows = hrows, P.cols = r, P.nb = r_nb;
  size_t wb = 0, sb = 0;
  if (use_q8) {
    uint8_t *q8 = ie_alloc((size_t)hrows * r_nb * 34u);
    for (u32 v = 0; v < hrows; v++)
      for (u32 bl = 0; bl < r_nb; bl++) {
        float x[32], amax = 0.0f;
        for (u32 j = 0; j < 32u; j++) x[j] = cols[(size_t)(bl * 32u + j) * hrows + v], amax = fmaxf(amax, fabsf(x[j]));
        uint8_t *o = q8 + ((size_t)v * r_nb + bl) * 34u;
        const uint16_t h = ie_f32_to_f16(amax / 127.0f);
        const float dq = ie_f16_to_f32(h), id = dq != 0.0f ? 1.0f / dq : 0.0f;
        memcpy(o, &h, 2u);
        for (u32 j = 0; j < 32u; j++) {
          float q = roundf(x[j] * id);
          q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
          o[2u + j] = (uint8_t)(int8_t)q;
        }
      }
    free(cols), free(oh);
    P.kind = MAT_Q8;
    repack_q8(&P, q8);
    free(q8);
    wb = (size_t)hrows * r_nb * 32u, sb = (size_t)hrows * r_nb * 2u;
  } else {
    uint8_t *q4 = ie_alloc((size_t)hrows * r_nb * 18u);
    for (u32 v = 0; v < hrows; v++)
      for (u32 bl = 0; bl < r_nb; bl++) {
        float x[32], amax = 0.0f, mx = 0.0f;
        for (u32 j = 0; j < 32u; j++) {
          x[j] = cols[(size_t)(bl * 32u + j) * hrows + v];
          if (fabsf(x[j]) > amax) amax = fabsf(x[j]), mx = x[j];
        }
        uint8_t *o = q4 + ((size_t)v * r_nb + bl) * 18u;
        const uint16_t h = ie_f32_to_f16(mx / -8.0f);
        const float dq = ie_f16_to_f32(h), id = dq != 0.0f ? 1.0f / dq : 0.0f;
        memcpy(o, &h, 2u);
        for (u32 j = 0; j < 16u; j++) {
          int q0 = (int)floorf(x[j] * id + 8.5f), q1 = (int)floorf(x[16u + j] * id + 8.5f);
          if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
          if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
          o[2u + j] = (uint8_t)(q0 | (q1 << 4));
        }
      }
    free(cols), free(oh);
    P.kind = MAT_Q4;
    repack_q4(&P, q4);
    free(q4);
    wb = (size_t)hrows * r_nb * 16u, sb = (size_t)hrows * r_nb * 2u;
  }
  b->ds.p_kind = P.kind;
  HIP(H.Malloc(&b->ds.p_w0, wb));
  HIP(H.Malloc(&b->ds.p_w1, sb));
  HIP(H.Memcpy(b->ds.p_w0, P.qw, wb, hipMemcpyHostToDevice));
  HIP(H.Memcpy(b->ds.p_w1, P.qs, sb, hipMemcpyHostToDevice));
  ie_mat_free(&P);
  b->ds.base_stride = hrows;
  HIP(H.Malloc((void **)&b->ds.base, (size_t)B * b->ds.base_stride * 4u));
  HIP(H.Malloc((void **)&b->ds.hq, (size_t)B * b->ds.xq_str));
  fprintf(stderr, "gpu: dspark split head: P %u x %u %s (%.1f MB) in %.0f ms; a step's drafts read output.weight once\n",
          hrows, r, use_q8 ? "Q8_0" : "Q4_0", (wb + sb) / 1e6, ds_now_ms() - t0);
}

/* R30/R70 (H27): MicroSpec dynamic prompt union + 2-tier (28K+4K -> 60K+4K -> 200K) online miss-rate certificate. */
static void gpu_ds_set_shortlist(backend *bk, const uint32_t *prompt, uint32_t n_prompt) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!b->ds.id_map_dev || !b->m->ds) return;
  const u32 unpad = b->m->ds->vocab_unpadded;
  const size_t bmb = (b->m->vocab + 7u) / 8u;
  int upload_core = 0;
  if (b->ds.id_core_t1_host) {
    if (b->ds.sl_tier != 0) upload_core = 1;
    b->ds.sl_tier = 0;
    b->ds.n_core = b->ds.n_core_t0;
    memcpy(b->ds.core_bm, b->ds.core_t0_bm, bmb);
  }
  memset(b->ds.dyn_bm, 0, bmb);
  b->ds.sl_bypass = 0;
  b->ds.sl_miss_ema = 0.0f;
  u32 nd = 0u, ovf = 0u;
  u32 cap = (b->ds.n_core < 65536u) ? (65536u - b->ds.n_core) : 0u;
  if (cap > 4096u) cap = 4096u;
  for (u32 i = 0; i < n_prompt; i++) {
    const u32 t = prompt[i];
    if (t >= unpad) continue;
    if ((b->ds.core_bm[t >> 3] >> (t & 7u)) & 1u) continue;
    if ((b->ds.dyn_bm[t >> 3] >> (t & 7u)) & 1u) continue;
    if (nd < cap) {
      b->ds.dyn_bm[t >> 3] |= (uint8_t)(1u << (t & 7u));
      b->ds.id_dyn_pin[nd++] = t;
    } else {
      ovf++;
      if (!b->ds.id_core_t1_host) break;
      if (ovf > 64u) break;
    }
  }
  /* H27 proactive escalation: if prompt overflows 4096 dynamic slots at Tier 0, start directly in Tier 1 (60K+4K). */
  if (b->ds.id_core_t1_host && b->ds.sl_tier == 0 && ovf > 64u) {
    b->ds.sl_tier = 1;
    b->ds.n_core = b->ds.n_core_t1;
    memcpy(b->ds.core_bm, b->ds.core_t1_bm, bmb);
    memset(b->ds.dyn_bm, 0, bmb);
    nd = 0u;
    cap = (b->ds.n_core < 65536u) ? (65536u - b->ds.n_core) : 0u;
    if (cap > 4096u) cap = 4096u;
    for (u32 i = 0; i < n_prompt && nd < cap; i++) {
      const u32 t = prompt[i];
      if (t >= unpad) continue;
      if ((b->ds.core_bm[t >> 3] >> (t & 7u)) & 1u) continue;
      if ((b->ds.dyn_bm[t >> 3] >> (t & 7u)) & 1u) continue;
      b->ds.dyn_bm[t >> 3] |= (uint8_t)(1u << (t & 7u));
      b->ds.id_dyn_pin[nd++] = t;
    }
    upload_core = 1;
  }
  b->ds.n_dyn = nd;
  b->ds.n_act = b->ds.n_core + nd;
  if (upload_core) {
    const u32 *src = (b->ds.sl_tier == 1 && b->ds.id_core_t1_host) ? b->ds.id_core_t1_host : b->ds.id_core_host;
    HIP(H.MemcpyAsync(b->ds.id_map_dev, src, (size_t)b->ds.n_core * 4u, hipMemcpyHostToDevice, cur_stream));
  }
  if (nd > 0u)
    HIP(H.MemcpyAsync(b->ds.id_map_dev + b->ds.n_core, b->ds.id_dyn_pin, (size_t)nd * 4u,
                      hipMemcpyHostToDevice, cur_stream));
}

static void gpu_ds_note_tokens(backend *bk, const uint32_t *toks, uint32_t n_toks) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!b->ds.id_map_dev || !b->m->ds) return;
  const u32 unpad = b->m->ds->vocab_unpadded;
  const size_t bmb = (b->m->vocab + 7u) / 8u;
  u32 dyn_dirty_lo = b->ds.n_dyn;
  for (u32 i = 0; i < n_toks; i++) {
    const u32 t = toks[i];
    if (t >= unpad) continue;
    u32 cap = (b->ds.n_core < 65536u) ? (65536u - b->ds.n_core) : 0u;
    if (cap > 4096u) cap = 4096u;
    const int in_sl = (((b->ds.core_bm[t >> 3] >> (t & 7u)) | (b->ds.dyn_bm[t >> 3] >> (t & 7u))) & 1u) != 0u;
    b->ds.sl_miss_ema = 0.90f * b->ds.sl_miss_ema + (in_sl ? 0.0f : 0.10f);
    if (!in_sl && b->ds.n_dyn < cap) {
      b->ds.dyn_bm[t >> 3] |= (uint8_t)(1u << (t & 7u));
      const u32 idx = b->ds.n_dyn++;
      b->ds.id_dyn_pin[idx] = t;
      b->ds.n_act = b->ds.n_core + b->ds.n_dyn;
    }
    if (b->ds.sl_tier == 0 && b->ds.id_core_t1_host && b->ds.sl_miss_ema > 0.06f) {
      /* H27 instant <20 us escalation: Tier 0 (28K+4K) -> Tier 1 (60K+4K) */
      b->ds.sl_tier = 1;
      b->ds.n_core = b->ds.n_core_t1;
      memcpy(b->ds.core_bm, b->ds.core_t1_bm, bmb);
      memset(b->ds.dyn_bm, 0, bmb);
      b->ds.n_dyn = 0u;
      dyn_dirty_lo = 0u;
      b->ds.n_act = b->ds.n_core;
      b->ds.sl_miss_ema = 0.03f;
      HIP(H.MemcpyAsync(b->ds.id_map_dev, b->ds.id_core_t1_host, (size_t)b->ds.n_core * 4u,
                        hipMemcpyHostToDevice, cur_stream));
    } else if (b->ds.sl_miss_ema > 0.12f) {
      b->ds.sl_tier = 2;
      if (b->ds.base_stride < b->ds.head_rows) {
        void *new_base;
        if (H.Malloc(&new_base, (size_t)b->m->ds->block * b->ds.head_rows * 4u) == 0) {
          HIP(H.Free(b->ds.base));
          b->ds.base = (float *)new_base;
          b->ds.base_stride = b->ds.head_rows;
          b->ds.sl_bypass = 1;
        }
      } else {
        b->ds.sl_bypass = 1;
      }
    }
  }
  if (b->ds.n_dyn > dyn_dirty_lo) {
    HIP(H.MemcpyAsync(b->ds.id_map_dev + b->ds.n_core + dyn_dirty_lo, b->ds.id_dyn_pin + dyn_dirty_lo,
                      (size_t)(b->ds.n_dyn - dyn_dirty_lo) * 4u, hipMemcpyHostToDevice, cur_stream));
  }
}

static const char *ds_find_manifest_path(const char *rel_def, const char *hsaco, char *cand, size_t csz) {
  const char *pfx[4] = {"", "../", "../../", "../../../"};
  for (int k = 0; k < 4; k++) {
    snprintf(cand, csz, "%s%s", pfx[k], rel_def);
    FILE *fp = fopen(cand, "rb");
    if (fp) { fclose(fp); return cand; }
  }
  if (hsaco) {
    const char *sl1 = strrchr(hsaco, '/'), *sl2 = strrchr(hsaco, '\\');
    const char *sl = sl1 && sl2 ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
    if (sl) {
      const size_t dlen = (size_t)(sl - hsaco) + 1u;
      if (dlen + 128u < csz) {
        const char *hpfx[2] = {"../../", "../../../"};
        for (int k = 0; k < 2; k++) {
          memcpy(cand, hsaco, dlen);
          snprintf(cand + dlen, csz - dlen, "%s%s", hpfx[k], rel_def);
          FILE *fp = fopen(cand, "rb");
          if (fp) { fclose(fp); return cand; }
        }
      }
    }
  }
  return NULL;
}

static void ds_shortlist_setup(gpu_backend *b, const char *hsaco) {
  if (!b->ds.ready || !b->ds.p_w1 || b->ds.p_kind != MAT_Q4 || b->ds.head_kind != MAT_Q4K) return;
  if (!b->k[K_INK_DS_BASE_Q4K_IDMAP_R7] || !b->k[K_INK_DS_GEMV_P_Q4_IDMAP_ZSYNC_R7] ||
      !b->k[K_INK_DS_CAP_SAMPLE_IDMAP_ZSYNC_R7]) return;
  const char *e = getenv("IE_DS_SHORTLIST");
  if (e && e[0] == '0' && e[1] == '\0') return;
  const char *t2e = getenv("IE_DS_SHORTLIST_TIER2");
  const int tier2_req = !(t2e && t2e[0] == '0') && (!e || !e[0] || strcmp(e, "1") == 0); /* R70 (H27): promoted default 1 (28K+4K -> 60K+4K) */
  static const char *rel_t0 = "data/inkling2-shortlist/inkling2-frspec-28672.manifest.json";
  static const char *rel_t1 = "data/inkling2-shortlist/inkling2-frspec-61440.manifest.json";
  char cand[1024], cand_t1[1024];
  const char *mpath = NULL;
  if (e && e[0] && strcmp(e, "1") != 0 && strcmp(e, "60k") != 0) {
    mpath = e;
  } else {
    mpath = ds_find_manifest_path(tier2_req ? rel_t0 : rel_t1, hsaco, cand, sizeof cand);
    if (!mpath && tier2_req) mpath = ds_find_manifest_path(rel_t1, hsaco, cand, sizeof cand);
  }
  if (!mpath) {
    fprintf(stderr, "gpu: dspark shortlist manifest not found; keeping full vocab\n");
    return;
  }
  u32 n_core = 0u;
  char err[256] = {0};
  u32 *ids = ie_load_vocab_shortlist(mpath, b->m->vocab, &n_core, err, sizeof err);
  if (!ids) {
    fprintf(stderr, "gpu: dspark shortlist refused (%s); keeping full vocab\n", err);
    return;
  }
  const u32 unpad = b->m->ds->vocab_unpadded;
  int ok = (n_core > 0u && n_core <= 61440u);
  for (u32 i = 0; ok && i < n_core; i++) if (ids[i] >= unpad) ok = 0;
  if (!ok) {
    free(ids);
    fprintf(stderr, "gpu: dspark shortlist invalid count/id (%u); keeping full vocab\n", n_core);
    return;
  }
  const size_t bmb = (b->m->vocab + 7u) / 8u;
  b->ds.id_core_host = ids;
  b->ds.core_bm = (uint8_t *)calloc(bmb, 1u);
  b->ds.dyn_bm = (uint8_t *)calloc(bmb, 1u);
  if (!b->ds.core_bm || !b->ds.dyn_bm) ie_die("out of memory (dspark shortlist bitmap)");
  for (u32 i = 0; i < n_core; i++) b->ds.core_bm[ids[i] >> 3] |= (uint8_t)(1u << (ids[i] & 7u));
  b->ds.n_core_t0 = n_core;
  b->ds.sl_tier = 0;
  if (tier2_req && n_core <= 32768u) {
    const char *mpath_t1 = ds_find_manifest_path(rel_t1, hsaco, cand_t1, sizeof cand_t1);
    u32 n_t1 = 0u;
    u32 *ids_t1 = mpath_t1 ? ie_load_vocab_shortlist(mpath_t1, b->m->vocab, &n_t1, err, sizeof err) : NULL;
    if (ids_t1 && n_t1 > n_core && n_t1 <= 61440u) {
      int ok1 = 1;
      for (u32 i = 0; ok1 && i < n_t1; i++) if (ids_t1[i] >= unpad) ok1 = 0;
      if (ok1) {
        b->ds.id_core_t1_host = ids_t1;
        b->ds.n_core_t1 = n_t1;
        b->ds.core_t0_bm = (uint8_t *)calloc(bmb, 1u);
        b->ds.core_t1_bm = (uint8_t *)calloc(bmb, 1u);
        if (!b->ds.core_t0_bm || !b->ds.core_t1_bm) ie_die("out of memory (dspark tier2 bitmap)");
        memcpy(b->ds.core_t0_bm, b->ds.core_bm, bmb);
        for (u32 i = 0; i < n_t1; i++) b->ds.core_t1_bm[ids_t1[i] >> 3] |= (uint8_t)(1u << (ids_t1[i] & 7u));
      } else {
        free(ids_t1);
      }
    } else if (ids_t1) {
      free(ids_t1);
    }
  }
  HIP(H.Malloc((void **)&b->ds.id_map_dev, 65536u * 4u));
  HIP(H.Memcpy(b->ds.id_map_dev, ids, (size_t)n_core * 4u, hipMemcpyHostToDevice));
  if (H.HostMalloc((void **)&b->ds.id_dyn_pin, 4096u * 4u, 0) == 0 && b->ds.id_dyn_pin) {
    b->ds.id_dyn_pinned = 1;
  } else {
    b->ds.id_dyn_pin = (u32 *)ie_alloc(4096u * 4u);
    b->ds.id_dyn_pinned = 0;
  }
  b->ds.n_core = n_core;
  b->ds.n_dyn = 0u;
  b->ds.n_act = n_core;
  b->ds.sl_bypass = 0;
  if (b->ds.base && b->ds.head_rows > 65536u) {
    HIP(H.Free(b->ds.base));
    b->ds.base_stride = 65536u;
    HIP(H.Malloc((void **)&b->ds.base, (size_t)b->m->ds->block * b->ds.base_stride * 4u));
  }
  b->ds.sl_miss_ema = 0.0f;
  b->base.ds_set_shortlist = gpu_ds_set_shortlist;
  b->base.ds_note_tokens = gpu_ds_note_tokens;
  if (b->ds.id_core_t1_host)
    fprintf(stderr, "gpu: dspark 2-tier shortlist T0=%u -> T1=%u + 4096 dynamic tail (+0.256 MiB VRAM, 0 MB extra VRAM)\n",
            n_core, b->ds.n_core_t1);
  else
    fprintf(stderr, "gpu: dspark shortlist %u core + %u dynamic tail (+0.256 MiB VRAM, 0 MB weight copy)\n",
            n_core, (n_core < 65536u && 65536u - n_core < 4096u) ? (65536u - n_core) : 4096u);
}

/* R33/R69: Multi-stream (ctx_pending==1) & same-stream Saguaro (ctx_pending==2) ds_ctx drain. */
static void ds_ctx_drain(gpu_backend *b) {
  if (b->ds.ctx_pending == 1) HIP(H.EventSynchronize(b->ds.ev_ctx_done));
  b->ds.ctx_pending = 0;
}

static void ds_ctx_kv_launch(gpu_backend *b, u32 pos, u32 T, int dsprof, double *tp1, double *tp2, double *tp3, double *tp0) {
  const dspark *d = b->m->ds;
  const graph *g = b->g;
  const u32 dim = d->dim, kvd = d->n_kv * d->hd, nkv = d->n_kv, hd = d->hd, h2 = hd / 2u;
  float eps = d->eps;
  void *nul = NULL;
  const u32 fs = g->bufs[g->ds_feat].stride;
  float *feat = (float *)(b->arena + g->bufs[g->ds_feat].off);
  float *f0 = feat, *f1 = feat + dim, *f2 = feat + 2u * dim, *f3 = feat + 3u * dim;
  u32 TT = T, qs = b->ds.ctx_q8_str, os0 = 0u, nb_dim = dim / 32u;
  u32 kv_ys = b->ds.ctx_kv_str / 4u, rs0 = 0u;
  if (b->ds.rope_otf) {
    if (T > b->ds.rope_cap) ie_die("dspark rope_otf: T=%u > cap=%u", T, b->ds.rope_cap);
    u32 p0 = pos, TT_r = T, h2_r = h2;
    void *rfa[] = {&b->ds.rope_inv_freq, &b->ds.rcos, &b->ds.rsin, &p0, &TT_r, &h2_r};
    launch(b, K_INK_DS_ROPE_FILL_R14, (T * h2 + 255u) / 256u, rfa);
  }
  for (u32 il = 0; il < d->n_layer; il++) {
    u32 li = il;
    void *ma[] = {&f0, &f1, &f2, &f3, &b->ds.fuse_w, &b->ds.dflare_norm[il], &nul, &b->ds.ctx_q8,
                  &li, (void *)&dim, &eps, (void *)&fs, &os0, &qs, &TT};
    launch_t(b, K_DS_DFLARE_MIX_R4, 1u, T, ma);
    if (dsprof && tp1 && tp0) { HIP(H.DeviceSynchronize()); *tp1 += ds_now_ms() - *tp0; *tp0 = ds_now_ms(); }
    float *kb = b->ds.ctx_kv, *vb = b->ds.ctx_kv + kvd;
    ds_gemv(b, d->l[il].wk_ctx.kind, b->ds.wkc0[il], b->ds.wkc1[il], b->ds.ctx_q8, kb, kvd, nb_dim, NULL, NULL, T, qs, kv_ys, rs0, eps);
    ds_gemv(b, d->l[il].wv_ctx.kind, b->ds.wvc0[il], b->ds.wvc1[il], b->ds.ctx_q8, vb, kvd, nb_dim, NULL, NULL, T, qs, kv_ys, rs0, eps);
    if (dsprof && tp2 && tp0) { HIP(H.DeviceSynchronize()); *tp2 += ds_now_ms() - *tp0; *tp0 = ds_now_ms(); }
    const u32 cap = b->ds.kv_cap[il];
    u32 done = 0u, nq0 = 0u, nrot = hd, ins = b->ds.ctx_kv_str, qos0 = 0u, qstr = hd;
    while (done < T) {
      const u32 p_cur = pos + done, row = p_cur % cap;
      u32 cnt = T - done;
      if (row + cnt > cap) cnt = cap - row;
      void *src = (char *)b->ds.ctx_kv + (size_t)done * ins;
      uint16_t *kc = b->ds.kc[il] + (size_t)row * kvd;
      uint16_t *vc = b->ds.vc[il] + (size_t)row * kvd;
      const size_t roff = (size_t)(b->ds.rope_otf ? done : p_cur) * h2;
      float *cs = b->ds.rcos + roff, *sn = b->ds.rsin + roff;
      void *ra[] = {&src, &nul, &kc, &vc, &nul, &b->ds.k_ctx_norm[il], &cs, &sn, &nq0, (void *)&nkv, (void *)&hd, &nrot, &eps, &ins, &qos0, &qstr};
      launch_t(b, K_QKN_ROPE_KV, 2u * nkv, cnt, ra);
      done += cnt;
    }
    if (dsprof && tp3 && tp0) { HIP(H.DeviceSynchronize()); *tp3 += ds_now_ms() - *tp0; *tp0 = ds_now_ms(); }
  }
}

static void ds_ctx_frnn_launch(gpu_backend *b, u32 row_idx) {
  const dspark *d = b->m->ds;
  const graph *g = b->g;
  const u32 dim = d->dim, fs = g->bufs[g->ds_feat].stride;
  float eps = d->eps;
  void *nul = NULL;
  float *feat = (float *)(b->arena + g->bufs[g->ds_feat].off);
  float *fl = (float *)((char *)feat + (size_t)row_idx * fs);
  float *l0 = fl, *l1 = fl + dim, *l2 = fl + 2u * dim, *l3 = fl + 3u * dim;
  u32 li3 = 3u, one = 1u, zero = 0u;
  void *fa[] = {&l0, &l1, &l2, &l3, &b->ds.fuse_w, &b->ds.mk_dflare_norm, &b->ds.frnn, &nul,
                &li3, (void *)&dim, &eps, (void *)&fs, &zero, &zero, &one};
  launch_t(b, K_DS_DFLARE_MIX_R4, 1u, 1u, fa);
}

static void ds_ctx_frnn_finish(gpu_backend *b, u32 pos, u32 T, int save_prev) {
  if (save_prev && b->ds.frnn_prev && b->m->arch == ARCH_INKLING2) {
    const size_t fb = (size_t)b->m->ds->dim * 4u;
    if (T >= 2u) ds_ctx_frnn_launch(b, T - 2u);
    HIP(H.MemcpyAsync(b->ds.frnn_prev, b->ds.frnn, fb, hipMemcpyDeviceToDevice, cur_stream));
    b->ds.frnn_prev_pos = pos + T - 1u;
    b->ds.frnn_prev_valid = 1;
  } else {
    b->ds.frnn_prev_valid = 0;
  }
  ds_ctx_frnn_launch(b, T - 1u);
}

static void gpu_run_once(backend *bk, int sec, const uint32_t *toks, uint32_t T, uint32_t pos, int last_only, uint32_t *out,
                         float *prob) {
  gpu_backend *b = (gpu_backend *)bk;
  if (b->snap_async_busy && (sec == 0 || sec == 2) &&
      (pos < b->snap_async_pos || pos + T >= b->snap_async_pos + b->snap_async_slack))
    snap_async_join(b);
  const graph *g = b->g;
  { /* IE_VRAM_TRACE=1: before the first runs, then every 64th */
    static uint32_t nr;
    if (nr < 6u || nr % 64u == 0u) {
      char w[16];
      snprintf(w, sizeof w, "run%u", nr);
      vram_trace(w, 0);
    }
    nr++;
  }
  if (sec == 1 && g->mtp_argmax < 0) ie_die("the graph has no MTP ops");
  if (sec == 4) { /* the MTP layer only (its KV cache), not its output head */
    tr_run("mtp_kv", pos, T);
    const int fast = g->mtp_a < 0 && g->i_mtp_kv > g->n_main && mtp_kv_fast_on();
    b->kv_only = fast;
    run_ops(b, g->n_main, fast ? g->i_mtp_kv : g->i_mtp_head, toks, T, pos, 0);
    b->kv_only = 0;
    (void)last_only, (void)out, (void)prob;
    return;
  }
  if (sec >= 2) { /* DFlash / DSpark: 2 the context ops, 3 the block / draft ops */
    if (__builtin_expect(b->kv_h2d_piped || b->kv_async_active, 0)) gpu_kv_io_sync(&b->base);
    if (g->ds_feat >= 0 && b->ds.ready) {
      const dspark *d = b->m->ds;
      const u32 dim = d->dim, qd = d->n_head * d->hd, kvd = d->n_kv * d->hd, r = d->markov_rank;
      const u32 nh = d->n_head, nkv = d->n_kv, hd = d->hd, h2 = hd / 2u;
      float eps = d->eps;
      void *nul = NULL;
      if (sec == 2) {
        tr_run("ds_ctx", pos, T);
        b->live_snap = -1;
        if (b->ds.ctx_pending && pos == b->ds.ctx_pos && T <= b->ds.ctx_T) {
          /* R33/R69: KV rows [pos .. pos + T - 1] were already computed on ctx_stream (1) or cur_stream (2). */
          if (b->ds.ctx_pending == 1) HIP(H.StreamWaitEvent(cur_stream, b->ds.ev_ctx_done, 0));
          b->ds.ctx_pending = 0;
          ds_ctx_frnn_finish(b, pos, T, last_only == 2);
          return;
        }
        if (b->ds.ctx_pending) {
          if (b->ds.ctx_pending == 1) HIP(H.StreamWaitEvent(cur_stream, b->ds.ev_ctx_done, 0));
          b->ds.ctx_pending = 0;
        }
        static int dsprof_ctx = -1;
        if (dsprof_ctx < 0) dsprof_ctx = getenv("IE_DS_PROF") && getenv("IE_DS_PROF")[0] == '1';
        const int dsprof = dsprof_ctx;
        double tp0 = 0, tp1 = 0, tp2 = 0, tp3 = 0;
        if (dsprof) { HIP(H.DeviceSynchronize()); tp0 = ds_now_ms(); }
        for (u32 il = 0; il < d->n_layer; il++)
          if (b->ds.kv_vm[il]) { ds_kv_ensure(b, pos + T); break; }
        ds_ctx_kv_launch(b, pos, T, dsprof, &tp1, &tp2, &tp3, &tp0);
        ds_ctx_frnn_finish(b, pos, T, last_only == 2);
        if (dsprof && T >= 16u) {
          HIP(H.DeviceSynchronize());
          fprintf(stderr, "ds_ctx(pos=%u, T=%u): dflare=%.2f ms, gemm=%.2f ms, rope_kv=%.2f ms, frnn=%.2f ms\n",
                  pos, T, tp1, tp2, tp3, ds_now_ms() - tp0);
        }
      } else {
        /* sec == 3: DSpark block forward (B = d->block) + sequential Markov RNN (nd = T steps) */
        tr_run("ds_draft", pos, T);
        static int dsprof_dr = -1;
        if (dsprof_dr < 0) dsprof_dr = getenv("IE_DS_PROF") && getenv("IE_DS_PROF")[0] == '1';
        const int dsprof = dsprof_dr;
        double td0 = 0, td_init = 0, td_blk = 0, td_rnn = 0, td_head = 0;
        if (dsprof) { HIP(H.DeviceSynchronize()); td0 = ds_now_ms(); }
        const u32 B = d->block, nd = T;
        ds_kv_ensure(b, pos); /* the block attention reads context rows 0 .. pos - 1 */
        u32 nb_dim = dim / 32u, nb_qd = qd / 32u, nb_ffn = d->ffn / 32u, anchor = toks[0];
        float meps = b->m->eps;
        static int zsync_env = -1, split_all_env = -1;
        if (zsync_env < 0) zsync_env = !(getenv("IE_DS_ZSYNC") && getenv("IE_DS_ZSYNC")[0] == '0');
        if (split_all_env < 0) split_all_env = !(getenv("IE_DS_SPLIT_ALL") && getenv("IE_DS_SPLIT_ALL")[0] == '0');
        const int split = b->ds.p_w1 != NULL;
        const int use_split_now = split && (nd >= 4u || split_all_env);
        const int ds_gtree_on = b->base.ds_samp && b->base.ds_samp->on == 2;
        const int ds_samp_on = b->base.ds_samp && b->base.ds_samp->on && b->base.ds_samp->temp > 0.0f;
        const int head_q4k_wave = (b->ink_q4k_wave && b->ds.head_w0 == b->ink_q4k_w0);
        const int use_sl = use_split_now && b->ds.id_map_dev && !b->ds.sl_bypass &&
                           b->ds.n_act > 0u && b->ds.n_act <= 65536u &&
                           b->ds.head_kind == MAT_Q4K && b->ds.p_kind == MAT_Q4 && nd <= 8u &&
                           (head_q4k_wave ? b->k[K_INK_DS_BASE_Q4K_WAVE_IDMAP_R13] : b->k[K_INK_DS_BASE_Q4K_IDMAP_R7]) &&
                           (b->k[K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8] ||
                            (b->k[K_INK_DS_GEMV_P_Q4_IDMAP_ZSYNC_R7] && b->k[K_INK_DS_CAP_SAMPLE_IDMAP_ZSYNC_R7]));
        const int fused_ds_p = !use_sl && use_split_now && b->ds.p_kind == MAT_Q4 && b->k[K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8];
        const int zsync_base = zsync_env && !dsprof && !b->m->ds_head.rows && nd <= 16u && b->ds.zbuf &&
                               (!head_q4k_wave || use_split_now) &&
                               b->k[K_DS_BLOCK_INIT_ZSYNC_R5] && b->k[K_DS_CONCAT_Q8_ZSYNC_R5] &&
                               b->k[K_DS_RNN_STEP_ZSYNC_R5] && b->k[K_DS_ADD_Q8_ZSYNC_R5] &&
                               b->k[K_DS_GEMV_Q8_ZSYNC_R5] && b->k[K_DS_GEMV_Q4K_ZSYNC_R5] && b->k[K_DS_GEMV_Q6K_ZSYNC_R5] &&
                               (!use_split_now || b->ds.p_kind != MAT_Q4 || b->k[K_DS_GEMV_P_Q4_ZSYNC_R5] || fused_ds_p || use_sl);
        const int zsync_samp = ds_samp_on && zsync_base && b->ds.zpin && (b->k[K_DS_CAP_SAMPLE_ZSYNC_R7] || fused_ds_p || use_sl);
        const int zsync = zsync_samp || (zsync_base && (b->k[K_DS_CAP_ARGMAX_ZSYNC_R5] || fused_ds_p || use_sl));
        char *zb = (char *)b->ds.zbuf;
        void *ds_ctrl = zb;
        if (zsync) {
          u32 rr = r;
          void *ba[] = {&b->tok0, &b->tok1, &b->ds.tok_norm, &b->ds.mask_embed, &b->ds.h, &b->ds.state, &ds_ctrl,
                        &anchor, (void *)&dim, &nb_dim, &meps, (void *)&B, &rr};
          launch_t(b, K_DS_BLOCK_INIT_ZSYNC_R5, 1u, B, ba);
        } else {
          void *ba[] = {&b->tok0, &b->tok1, &b->ds.tok_norm, &b->ds.mask_embed, &b->ds.h, &anchor, (void *)&dim, &nb_dim, &meps, (void *)&B};
          launch_t(b, K_DS_BLOCK_INIT_R4, 1u, B, ba);
        }
        if (dsprof) { HIP(H.DeviceSynchronize()); td_init = ds_now_ms() - td0; td0 = ds_now_ms(); }
        u32 BB = B, hs = b->ds.h_str, xqs = b->ds.xq_str, qs = b->ds.q_str, kvs = b->ds.kv_str;
        u32 aqs = b->ds.aq_str, gus = b->ds.gu_str, gqs = b->ds.gq_str;
        u32 h_ys = hs / 4u, q_ys = qs / 4u, kv_ys = kvs / 4u, gu_ys = gus / 4u, rs0 = 0u;
        if (b->ds.rope_otf) {
          if (B > b->ds.rope_cap) ie_die("dspark rope_otf: B=%u > cap=%u", B, b->ds.rope_cap);
          u32 p0 = pos, B_r = B, h2_r = h2;
          void *rfa[] = {&b->ds.rope_inv_freq, &b->ds.rcos, &b->ds.rsin, &p0, &B_r, &h2_r};
          launch(b, K_INK_DS_ROPE_FILL_R14, (B * h2 + 255u) / 256u, rfa);
        }
        static int h24a_en = -1, h24b_en = -1, h25a_en = -1, h25b_en = -1, h25c_en = -1, rnn_ng_env = -1;
        if (h24a_en < 0) {
          h24a_en = !(getenv("IE_DS_H24A") && getenv("IE_DS_H24A")[0] == '0');
          h24b_en = !(getenv("IE_DS_H24B") && getenv("IE_DS_H24B")[0] == '0');
          h25a_en = (getenv("IE_DS_H25A") && getenv("IE_DS_H25A")[0] == '1'); /* R66: opt-in off (QKV kernel corrupts acc 95.7%->18.2%) */
          h25b_en = !(getenv("IE_DS_H25B") && getenv("IE_DS_H25B")[0] == '0');
          h25c_en = !(getenv("IE_DS_H25C") && getenv("IE_DS_H25C")[0] == '0');
          rnn_ng_env = getenv("IE_DS_RNN_NG") ? atoi(getenv("IE_DS_RNN_NG")) : 96;
          if (rnn_ng_env < 1) rnn_ng_env = 1; else if (rnn_ng_env > 96) rnn_ng_env = 96;
        }
        const int use_h25a_r17 = b->k[K_INK_DS_QKV_ROPE_Q4K_R17] != NULL;
        const int use_h25a_g = use_h25a_r17 || (h25a_en && b->k[K_DS_QKV_ROPE_Q4K_R12] != NULL);
        const int use_h25b_g = h25b_en && b->k[K_DS_ATTN_WMMA_Q8_R12] != NULL;
        const int use_h25c_g = h25c_en && b->k[K_DS_PROJ_RES_NORM_Q8_Q4K_R12] != NULL &&
                               b->at_part != NULL && b->at_count != NULL &&
                               (dim & 31u) == 0u && B > 0u &&
                               ((B + 3u) / 4u) <= b->m->n_head * b->at_tmax &&
                               (size_t)B * ((dim + 31u) / 32u) <= b->at_part_floats;
        int xq_ready = 0, hidden_ready = 0;
        for (u32 il = 0; il < d->n_layer; il++) {
          /* pre-attn RMSNorm + Q8 (skipped when previous layer's H25c fused it) */
          if (!xq_ready) {
            void *na[] = {&b->ds.h, &b->ds.attn_norm[il], &b->ds.xn, (void *)&dim, &eps, &b->ds.xq, &hs, &hs, &xqs};
            launch_t(b, b->k[K_INK_RMSNORM_MT] ? K_INK_RMSNORM_MT : K_RMSNORM_T, 1u, B, na);
          }
          xq_ready = 0;
          /* Q, K, V projections + per-head Q/K RMSNorm + NeoX RoPE */
          const size_t roff = b->ds.rope_otf ? 0u : (size_t)pos * h2;
          float *cs = b->ds.rcos + roff, *sn = b->ds.rsin + roff;
          u32 nrot = hd;
          if (use_h25a_g && d->l[il].wq.kind == MAT_Q4K && d->l[il].wk.kind == MAT_Q4K &&
              d->l[il].wv.kind == MAT_Q4K && hd == 128u && (nb_dim & 7u) == 0u &&
              b->ds.q_norm[il] && b->ds.k_norm[il]) {
            void *qka[] = {&b->ds.wq0[il], &b->ds.wq1[il], &b->ds.wk0[il], &b->ds.wk1[il],
                           &b->ds.wv0[il], &b->ds.wv1[il], &b->ds.xq, &b->ds.q_norm[il], &b->ds.k_norm[il],
                           &cs, &sn, &b->ds.q, &b->ds.k, &b->ds.v,
                           (void *)&nh, (void *)&nkv, (void *)&hd, &nrot, &nb_dim, &BB, &xqs, &qs, &kvs, &eps};
            launch_t(b, use_h25a_r17 ? K_INK_DS_QKV_ROPE_Q4K_R17 : K_DS_QKV_ROPE_Q4K_R12, nh + 2u * nkv, (B + 3u) / 4u, qka);
          } else {
            ds_gemv(b, d->l[il].wq.kind, b->ds.wq0[il], b->ds.wq1[il], b->ds.xq, b->ds.q, qd, nb_dim, NULL, NULL, BB, xqs, q_ys, rs0, eps);
            ds_gemv(b, d->l[il].wk.kind, b->ds.wk0[il], b->ds.wk1[il], b->ds.xq, b->ds.k, kvd, nb_dim, NULL, NULL, BB, xqs, kv_ys, rs0, eps);
            ds_gemv(b, d->l[il].wv.kind, b->ds.wv0[il], b->ds.wv1[il], b->ds.xq, b->ds.v, kvd, nb_dim, NULL, NULL, BB, xqs, kv_ys, rs0, eps);
            u32 nkv0 = 0u, qstr = hd;
            void *rqa[] = {&b->ds.q, &b->ds.q, &nul, &nul, &b->ds.q_norm[il], &nul, &cs, &sn, (void *)&nh, &nkv0, (void *)&hd, &nrot, &eps, &qs, &qs, &qstr};
            void *rka[] = {&b->ds.k, &b->ds.k, &nul, &nul, &b->ds.k_norm[il], &nul, &cs, &sn, (void *)&nkv, &nkv0, (void *)&hd, &nrot, &eps, &kvs, &kvs, &qstr};
            launch_t(b, K_QKN_ROPE_KV, nh, B, rqa);
            launch_t(b, K_QKN_ROPE_KV, nkv, B, rka);
          }
          /* bidirectional block attention over context KV [0..pos-1] + block KV [0..B-1] (+ optional inline Q8 -> aq) */
          u32 ctx_len = pos, cap = b->ds.kv_cap[il], win = b->ds.kv_win[il];
          int aq_ready = 0;
          if (use_h25b_g && hd == 128u && nkv > 0u && nh == nkv * 3u && B > 0u && ((qs | kvs) & 15u) == 0u) {
            const u32 ctx_start = (win > 0u && ctx_len > win) ? (ctx_len - win) : 0u;
            const u32 ctx_n = (cap > 0u && ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0u;
            u32 nsp = (ctx_n >= 256u && b->at_part && b->at_count) ? (ctx_n + 255u) / 256u : 1u;
            if (nsp > 32u) nsp = 32u;
            const u32 btiles = (B + 7u) >> 3u;
            if (!b->at_count || btiles * nkv > b->m->n_head * b->at_tmax) nsp = 1u;
            while (nsp > 1u && (size_t)B * nh * nsp * 130u > b->at_part_floats) nsp >>= 1u;
            void *part_p = nsp > 1u ? (void *)b->at_part : NULL;
            void *cnt_p = nsp > 1u ? (void *)b->at_count : NULL;
            void *out_nul = NULL;
            u32 os0 = 0u;
            void *aa12[] = {&b->ds.q, &b->ds.kc[il], &b->ds.vc[il], &b->ds.k, &b->ds.v, &out_nul, &b->ds.aq,
                            &ctx_len, &cap, &win, &BB, (void *)&nh, (void *)&nkv, (void *)&hd,
                            &qs, &kvs, &os0, &aqs, &nsp, &part_p, &cnt_p};
            launch_t(b, K_DS_ATTN_WMMA_Q8_R12, nkv * nsp, btiles, aa12);
            aq_ready = 1;
          } else if (b->k[K_DS_ATTN_LONG_R7] && hd == 128u && nkv > 0u && nh == nkv * 3u && B > 0u && ((qs | kvs) & 15u) == 0u) {
            const u32 ctx_start = (win > 0u && ctx_len > win) ? (ctx_len - win) : 0u;
            const u32 ctx_n = (cap > 0u && ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0u;
            u32 nsp = (ctx_n >= 256u && b->at_part && b->at_count) ? (ctx_n + 255u) / 256u : 1u;
            if (nsp > 32u) nsp = 32u;
            const u32 btiles = (B + 7u) >> 3u;
            if (!b->at_count || btiles * nkv > b->m->n_head * b->at_tmax) nsp = 1u;
            while (nsp > 1u && (size_t)B * nh * nsp * 132u > b->at_part_floats) nsp >>= 1u;
            void *part_p = nsp > 1u ? (void *)b->at_part : NULL;
            void *cnt_p = nsp > 1u ? (void *)b->at_count : NULL;
            void *aa7[] = {&b->ds.q, &b->ds.kc[il], &b->ds.vc[il], &b->ds.k, &b->ds.v, &b->ds.att,
                           &ctx_len, &cap, &win, &BB, (void *)&nh, (void *)&nkv, (void *)&hd,
                           &qs, &kvs, &qs, &nsp, &part_p, &cnt_p};
            launch_t(b, K_DS_ATTN_LONG_R7, nkv * nsp, btiles, aa7);
          } else {
            void *aa[] = {&b->ds.q, &b->ds.kc[il], &b->ds.vc[il], &b->ds.k, &b->ds.v, &b->ds.att,
                          &ctx_len, &cap, &win, &BB, (void *)&nh, (void *)&nkv, (void *)&hd, &qs, &kvs, &qs};
            launch_t(b, K_DS_ATTN_R4, nh, B, aa);
          }
          if (!aq_ready) {
            void *qaa[] = {&b->ds.att, &b->ds.aq, &nb_qd, &qs, &aqs};
            launch_t(b, K_QUANT, (nb_qd + 7u) / 8u, B, qaa);
          }
          /* o_proj + residual h + pre-FFN RMSNorm + Q8 */
          if (use_h25c_g && d->l[il].wo.kind == MAT_Q4K && (nb_qd & 7u) == 0u) {
            void *ny_nul = NULL;
            u32 nys0 = 0u;
            void *pa[] = {&b->ds.wo0[il], &b->ds.wo1[il], &b->ds.aq, &b->ds.h, &b->ds.h,
                          &b->ds.ffn_norm[il], &ny_nul, &b->ds.xq, &b->at_part, &b->at_count,
                          (void *)&dim, &nb_qd, &BB, &aqs, &hs, &hs, &nys0, &xqs, &eps};
            launch_t(b, K_DS_PROJ_RES_NORM_Q8_Q4K_R12, (dim + 31u) / 32u, (B + 3u) / 4u, pa);
          } else {
            ds_gemv(b, d->l[il].wo.kind, b->ds.wo0[il], b->ds.wo1[il], b->ds.aq, b->ds.h, dim, nb_qd, NULL, b->ds.h, BB, aqs, h_ys, h_ys, eps);
            void *fna[] = {&b->ds.h, &b->ds.ffn_norm[il], &b->ds.xn, (void *)&dim, &eps, &b->ds.xq, &hs, &hs, &xqs};
            launch_t(b, b->k[K_INK_RMSNORM_MT] ? K_INK_RMSNORM_MT : K_RMSNORM_T, 1u, B, fna);
          }
          /* gate+up -> SwiGLU + Q8 -> down + residual h (fused Q4_K SwiGLU when available) */
          u32 gu_rows = 2u * d->ffn, ffn_n = d->ffn;
          if (d->l[il].wgu.kind == MAT_Q4K && b->has_q4k_swiglu && q4k_swiglu_on() && BB <= 16u && (ffn_n % 32u) == 0u) {
            void *qw0 = b->ds.wgu0[il], *qs0 = b->ds.wgu1[il], *Y = NULL;
            u32 rows0 = gu_rows, roff1 = ffn_n;
            void *sa[] = {&qw0, &qs0, &rows0, &qw0, &qs0, &rows0, &roff1, &b->ds.xq, &Y, &b->ds.gq,
                          &ffn_n, &nb_dim, &BB, &xqs, &gus, &gqs};
            u32 gr = ffn_n / 32u;
            if (gr >= 253u && gr <= 256u) gr = 257u;
            launch(b, K_GEMV_Q4K_SWIGLU, gr, sa);
          } else {
            ds_gemv(b, d->l[il].wgu.kind, b->ds.wgu0[il], b->ds.wgu1[il], b->ds.xq, b->ds.gu, gu_rows, nb_dim, NULL, NULL, BB, xqs, gu_ys, rs0, eps);
            void *gu_up = (char *)b->ds.gu + (size_t)ffn_n * 4u;
            float cl0 = 0.0f;
            void *swa[] = {&b->ds.gu, &gu_up, &ffn_n, &b->ds.gq, &gus, &gqs, &cl0};
            launch_t(b, K_SWIGLU, (ffn_n + 255u) / 256u, B, swa);
          }
          if (use_h25c_g && d->l[il].wdown.kind == MAT_Q4K && (nb_ffn & 7u) == 0u) {
            if (il + 1u < d->n_layer) {
              void *ny_nul = NULL;
              u32 nys0 = 0u;
              void *pa[] = {&b->ds.wd0[il], &b->ds.wd1[il], &b->ds.gq, &b->ds.h, &b->ds.h,
                            &b->ds.attn_norm[il + 1u], &ny_nul, &b->ds.xq, &b->at_part, &b->at_count,
                            (void *)&dim, &nb_ffn, &BB, &gqs, &hs, &hs, &nys0, &xqs, &eps};
              launch_t(b, K_DS_PROJ_RES_NORM_Q8_Q4K_R12, (dim + 31u) / 32u, (B + 3u) / 4u, pa);
              xq_ready = 1;
            } else {
              void *nq_nul = NULL;
              u32 nqs0 = 0u;
              void *pa[] = {&b->ds.wd0[il], &b->ds.wd1[il], &b->ds.gq, &b->ds.h, &b->ds.h,
                            &b->ds.out_norm, &b->ds.hidden, &nq_nul, &b->at_part, &b->at_count,
                            (void *)&dim, &nb_ffn, &BB, &gqs, &hs, &hs, &hs, &nqs0, &eps};
              launch_t(b, K_DS_PROJ_RES_NORM_Q8_Q4K_R12, (dim + 31u) / 32u, (B + 3u) / 4u, pa);
              hidden_ready = 1;
            }
          } else {
            ds_gemv(b, d->l[il].wdown.kind, b->ds.wd0[il], b->ds.wd1[il], b->ds.gq, b->ds.h, dim, nb_ffn, NULL, b->ds.h, BB, gqs, h_ys, h_ys, eps);
          }
        }
        /* final output_norm -> b->ds.hidden [B, dim] */
        if (!hidden_ready) {
          void *ona[] = {&b->ds.h, &b->ds.out_norm, &b->ds.hidden, (void *)&dim, &eps, &nul, &hs, &hs, &rs0};
          launch_t(b, b->k[K_INK_RMSNORM_MT] ? K_INK_RMSNORM_MT : K_RMSNORM_T, 1u, B, ona);
        }
        if (dsprof) { HIP(H.DeviceSynchronize()); td_blk = ds_now_ms() - td0; td0 = ds_now_ms(); }
        const float pmin = prob ? prob[0] : 0.0f;
        const u32 rnn_rows = 3u * r, rnn_nb = (2u * r + 2u * dim) / 32u, r_nb = r / 32u;
        const u32 hrows = b->ds.head_rows;
        const u32 unpad = b->m->ds_head.rows ? hrows : d->vocab_unpadded;
        float cap = d->logit_cap;
        u32 ng_am = ARGMAX_GROUPS, zero = 0u, n_ran = 0u;
        if (zsync) {
          /* R5/R7 zero-sync device-side Markov loop: 0 intermediate CPU syncs, 1 single pinned D2H copy at end. */
          typedef struct {
            u32 ctrl[4];             /* off    0 */
            u32 draft_ids[16];       /* off   16 */
            float draft_probs[16];   /* off   80 */
            uint64_t rng_state;      /* off  144 */
            float draft_entropy[16]; /* off  152 */
            u32 q_n[16];             /* off  216 */
            u32 pad[2];              /* off  280 -> 288 is 16-B aligned */
            u32 q_ids[16][32];       /* off  288 */
            float q_probs[16][32];   /* off 2336 */
          } ds_zsamp_hdr;
          _Static_assert(sizeof(ds_zsamp_hdr) <= 8192u, "ds_zsamp_hdr fits in 8 KiB zpin");
          void *draft_ids = zb + 16u, *draft_probs = zb + 80u;
          void *part_max = zb + 256u, *part_id = zb + 768u, *part_sum = zb + 1280u;
          if (zsync_samp && !ds_gtree_on) {
            *(uint64_t *)b->ds.zpin = b->base.ds_samp->rng;
            HIP(H.MemcpyAsync(zb + offsetof(ds_zsamp_hdr, rng_state), b->ds.zpin, 8u, hipMemcpyHostToDevice, cur_stream));
          }
          if (use_split_now) {
            /* Single-pass base = output.weight * q8(hidden_j + bias) for all nd drafts (no 2-pass mispredicts). */
            if (h24a_en && b->k[K_DS_ADD_Q8_BATCH_R12] && (dim & 31u) == 0u && nd > 0u) {
              float *h1 = (float *)((char *)b->ds.hidden + (size_t)hs);
              u32 nd_u = nd, ds0 = 0u;
              void *aba[] = {&h1, &b->ds.zero, &b->ds.mk_hidden_bias, &b->ds.hq, (void *)&dim, &nd_u, &hs, &ds0, &xqs};
              launch_t(b, K_DS_ADD_Q8_BATCH_R12, (dim + 255u) / 256u, nd, aba);
            } else {
              for (u32 j = 0; j < nd; j++) {
                float *hj = (float *)((char *)b->ds.hidden + (size_t)(j + 1u) * hs);
                uint8_t *qo = b->ds.hq + (size_t)j * xqs;
                void *aba[] = {&hj, &b->ds.zero, &b->ds.mk_hidden_bias, &qo, (void *)&dim};
                launch(b, K_DS_ADD_Q8_R4, (dim + 255u) / 256u, aba);
              }
            }
            if (use_sl) {
              u32 n_act = b->ds.n_act, nd_u = nd, ys_f32 = b->ds.base_stride;
              void *ba7[] = {&b->ds.head_w0, &b->ds.head_w1, &b->ds.hq, &b->ds.id_map_dev, &b->ds.base,
                             (void *)&hrows, &n_act, &nb_dim, &nd_u, &xqs, &ys_f32};
              launch(b, head_q4k_wave ? K_INK_DS_BASE_Q4K_WAVE_IDMAP_R13 : K_INK_DS_BASE_Q4K_IDMAP_R7, (n_act + 31u) / 32u, ba7);
            } else {
              ds_gemv(b, b->ds.head_kind, b->ds.head_w0, b->ds.head_w1, b->ds.hq, b->ds.base, hrows, nb_dim,
                      NULL, NULL, nd, xqs, hrows, 0u, eps);
            }
          }
          const int use_h24b = h24b_en && b->k[K_DS_RNN_FUSED_ZSYNC_R12] != NULL &&
                               d->mk_w1.kind == MAT_Q8 && d->mk_rnn_proj.kind == MAT_Q4K &&
                               (r & 31u) == 0u && (dim & 31u) == 0u && (2u * r + 2u * dim) <= 5120u &&
                               b->am_count != NULL;
          /* R69 (H30): promoted lossless T_draft sharpening for sampled speculation (default 0.75; =1.0 opts out) */
          static float ds_tscale = -1.0f;
          if (ds_tscale < 0.0f) {
            const char *te = getenv("IE_DS_DRAFT_TEMP_SCALE");
            ds_tscale = (te && *te) ? (float)atof(te) : 0.75f;
            if (ds_tscale < 0.25f) ds_tscale = 0.25f; else if (ds_tscale > 1.5f) ds_tscale = 1.5f;
          }
          for (u32 i = 0; i < nd; i++) {
            float *hi = (float *)((char *)b->ds.hidden + (size_t)(i + 1u) * hs);
            if (use_h24b) {
              u32 ng_r = (u32)rnn_ng_env, nt_r = (rnn_rows + 7u) / 8u;
              if (ng_r > nt_r) ng_r = nt_r;
              if (!ng_r) ng_r = 1u;
              void *ra[] = {&b->ds.state, &b->ds.mk_w1_w0, &b->ds.mk_w1_w1, &hi, &b->ds.frnn,
                            &b->ds.mk_rnn_w0, &b->ds.mk_rnn_w1, &b->ds.mk_rnn_bias,
                            &b->ds.raw768, &nul, &b->ds.lat_q8, &ds_ctrl, &b->am_count,
                            (void *)&r, (void *)&dim, (void *)&rnn_rows};
              launch(b, K_DS_RNN_FUSED_ZSYNC_R12, ng_r, ra);
            } else {
              void *ca[] = {&b->ds.state, &b->ds.mk_w1_w0, &b->ds.mk_w1_w1, &hi, &b->ds.frnn, &b->ds.cat_q8,
                            &ds_ctrl, (void *)&r, (void *)&dim};
              launch(b, K_DS_CONCAT_Q8_ZSYNC_R5, (2u * r + 2u * dim + 255u) / 256u, ca);
              ds_gemv_zsync(b, d->mk_rnn_proj.kind, b->ds.mk_rnn_w0, b->ds.mk_rnn_w1, b->ds.cat_q8, b->ds.raw768,
                            rnn_rows, rnn_nb, b->ds.mk_rnn_bias, NULL, ds_ctrl);
              void *sa[] = {&b->ds.raw768, &b->ds.state, &nul, &b->ds.lat_q8, &ds_ctrl, (void *)&r};
              launch(b, K_DS_RNN_STEP_ZSYNC_R5, 1u, sa);
            }
            u32 sidx = i;
            if (use_sl) {
              float *brow = b->ds.base + (size_t)i * b->ds.base_stride;
              u32 n_act = b->ds.n_act;
              ie_ds_samp *ds = zsync_samp ? b->base.ds_samp : NULL;
              static float ds_spmin_sl = -1.0f, ds_sa_sl = -1.0f, ds_sb_sl = -1.0f;
              if (ds_spmin_sl < 0.0f) {
                ds_spmin_sl = getenv("IE_DS_SAMP_PMIN") ? (float)atof(getenv("IE_DS_SAMP_PMIN")) : 0.45f;
                ds_sa_sl = getenv("IE_DS_SURV_A") ? (float)atof(getenv("IE_DS_SURV_A")) : 0.92f;
                ds_sb_sl = getenv("IE_DS_SURV_B") ? (float)atof(getenv("IE_DS_SURV_B")) : 0.30f;
              }
              u32 ng_s = 64u, K_d = ds ? (ds->top_k ? (ds->top_k <= 32u ? ds->top_k : 32u) : 20u) : 1u, K_str = 32u;
              float temp_v = ds ? (ds_gtree_on ? ds->temp : (ds->temp * ds_tscale)) : 0.0f, topp_v = ds ? ds->top_p : 1.0f;
              float pmin_v = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_pmin : ds_spmin_sl) : pmin;
              float surv_a = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_a : ds_sa_sl) : 0.0f;
              float surv_b = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_b : ds_sb_sl) : 0.0f;
              void *pv = zb + 8192u, *pi = zb + 16384u, *ps = zb + 24576u;
              void *rs = (ds && !ds_gtree_on) ? (zb + offsetof(ds_zsamp_hdr, rng_state)) : NULL;
              void *de = ds ? (zb + offsetof(ds_zsamp_hdr, draft_entropy)) : NULL;
              void *qn = ds ? (zb + offsetof(ds_zsamp_hdr, q_n)) : NULL;
              void *qi = ds ? (zb + offsetof(ds_zsamp_hdr, q_ids)) : NULL;
              void *qp = ds ? (zb + offsetof(ds_zsamp_hdr, q_probs)) : NULL;
              static int sl_fuse_p = -1;
              if (sl_fuse_p < 0) sl_fuse_p = !(getenv("IE_DS_SL_FUSE_P") && getenv("IE_DS_SL_FUSE_P")[0] == '0');
              if (sl_fuse_p && b->k[K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8]) {
                void *fa[] = {&b->ds.p_w0, &b->ds.p_w1, &b->ds.lat_q8, &brow, &b->ds.id_map_dev,
                              &pv, &pi, &ps, &b->am_count, &ds_ctrl, &rs,
                              &draft_ids, &draft_probs, &de, &qn, &qi, &qp,
                              (void *)&hrows, &n_act, (void *)&r_nb, &ng_s, &K_d, &K_str, &sidx,
                              &cap, &temp_v, &topp_v, &pmin_v, &surv_a, &surv_b};
                launch(b, K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8, ng_s, fa);
              } else {
                void *pa7[] = {&b->ds.p_w0, &b->ds.p_w1, &b->ds.lat_q8, &brow, &b->ds.id_map_dev, &b->ds.logits,
                               (void *)&hrows, &n_act, (void *)&r_nb, &ds_ctrl};
                launch(b, K_INK_DS_GEMV_P_Q4_IDMAP_ZSYNC_R7, (n_act + 31u) / 32u, pa7);
                void *ama7[] = {&b->ds.logits, &b->ds.id_map_dev, &pv, &pi, &ps, &b->am_count, &ds_ctrl, &rs,
                                &draft_ids, &draft_probs, &de, &qn, &qi, &qp,
                                &n_act, &ng_s, &K_d, &K_str, &sidx,
                                &cap, &temp_v, &topp_v, &pmin_v, &surv_a, &surv_b};
                launch(b, K_INK_DS_CAP_SAMPLE_IDMAP_ZSYNC_R7, ng_s, ama7);
              }
            } else if (fused_ds_p) {
              float *brow = b->ds.base + (size_t)i * hrows;
              void *id_map_nul = NULL;
              static float ds_spmin8 = -1.0f, ds_sa8 = -1.0f, ds_sb8 = -1.0f;
              if (ds_spmin8 < 0.0f) {
                ds_spmin8 = getenv("IE_DS_SAMP_PMIN") ? (float)atof(getenv("IE_DS_SAMP_PMIN")) : 0.45f;
                ds_sa8 = getenv("IE_DS_SURV_A") ? (float)atof(getenv("IE_DS_SURV_A")) : 0.92f;
                ds_sb8 = getenv("IE_DS_SURV_B") ? (float)atof(getenv("IE_DS_SURV_B")) : 0.30f;
              }
              ie_ds_samp *ds = zsync_samp ? b->base.ds_samp : NULL;
              u32 ng_s = 64u, K_d = ds ? (ds->top_k ? (ds->top_k <= 32u ? ds->top_k : 32u) : 20u) : 1u, K_str = 32u;
              float temp_v = ds ? (ds_gtree_on ? ds->temp : (ds->temp * ds_tscale)) : 0.0f, topp_v = ds ? ds->top_p : 1.0f;
              float pmin_v = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_pmin : ds_spmin8) : pmin;
              float surv_a = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_a : ds_sa8) : 0.0f;
              float surv_b = (ds && !ds_gtree_on) ? (ds->fs_on ? ds->surv_b : ds_sb8) : 0.0f;
              void *pv = zb + 8192u, *pi = zb + 16384u, *ps = zb + 24576u;
              void *rs = (ds && !ds_gtree_on) ? (zb + offsetof(ds_zsamp_hdr, rng_state)) : NULL;
              void *de = ds ? (zb + offsetof(ds_zsamp_hdr, draft_entropy)) : NULL;
              void *qn = ds ? (zb + offsetof(ds_zsamp_hdr, q_n)) : NULL;
              void *qi = ds ? (zb + offsetof(ds_zsamp_hdr, q_ids)) : NULL;
              void *qp = ds ? (zb + offsetof(ds_zsamp_hdr, q_probs)) : NULL;
              void *fa[] = {&b->ds.p_w0, &b->ds.p_w1, &b->ds.lat_q8, &brow, &id_map_nul,
                            &pv, &pi, &ps, &b->am_count, &ds_ctrl, &rs,
                            &draft_ids, &draft_probs, &de, &qn, &qi, &qp,
                            (void *)&hrows, (void *)&unpad, (void *)&r_nb, &ng_s, &K_d, &K_str, &sidx,
                            &cap, &temp_v, &topp_v, &pmin_v, &surv_a, &surv_b};
              launch(b, K_DS_GEMV_P_CAP_SAMPLE_ZSYNC_R8, ng_s, fa);
            } else {
            if (use_split_now) {
              float *brow = b->ds.base + (size_t)i * hrows;
              if (b->ds.p_kind == MAT_Q4) {
                void *pa[] = {&b->ds.p_w0, &b->ds.p_w1, &b->ds.lat_q8, &brow, &b->ds.logits,
                              (void *)&hrows, (void *)&r_nb, &ds_ctrl};
                launch(b, K_DS_GEMV_P_Q4_ZSYNC_R5, (hrows + 31u) / 32u, pa);
              } else {
                ds_gemv_zsync(b, MAT_Q8, b->ds.p_w0, b->ds.p_w1, b->ds.lat_q8, b->ds.logits,
                              hrows, r_nb, NULL, brow, ds_ctrl);
              }
            } else {
              ds_gemv_zsync(b, d->mk_hidden_out.kind, b->ds.mk_ho_w0, b->ds.mk_ho_w1, b->ds.lat_q8, b->ds.delta,
                            dim, r_nb, NULL, NULL, ds_ctrl);
              void *ada[] = {&hi, &b->ds.delta, &b->ds.mk_hidden_bias, &b->ds.h_q8, &ds_ctrl, (void *)&dim};
              launch(b, K_DS_ADD_Q8_ZSYNC_R5, (dim + 255u) / 256u, ada);
              ds_gemv_zsync(b, b->ds.head_kind, b->ds.head_w0, b->ds.head_w1, b->ds.h_q8, b->ds.logits,
                            hrows, nb_dim, NULL, NULL, ds_ctrl);
            }
            if (zsync_samp) {
              ie_ds_samp *ds = b->base.ds_samp;
              static float ds_spmin = -1.0f, ds_sa = -1.0f, ds_sb = -1.0f;
              if (ds_spmin < 0.0f) {
                ds_spmin = getenv("IE_DS_SAMP_PMIN") ? (float)atof(getenv("IE_DS_SAMP_PMIN")) : 0.45f;
                ds_sa = getenv("IE_DS_SURV_A") ? (float)atof(getenv("IE_DS_SURV_A")) : 0.92f;
                ds_sb = getenv("IE_DS_SURV_B") ? (float)atof(getenv("IE_DS_SURV_B")) : 0.30f;
              }
              u32 ng_s = 64u, K_d = ds->top_k ? (ds->top_k <= 32u ? ds->top_k : 32u) : 20u, K_str = 32u;
              float temp_v = ds_gtree_on ? ds->temp : (ds->temp * ds_tscale), topp_v = ds->top_p;
              float pmin_v = ds_gtree_on ? pmin : (ds->fs_on ? ds->surv_pmin : ds_spmin);
              float surv_a = ds_gtree_on ? 0.0f : (ds->fs_on ? ds->surv_a : ds_sa);
              float surv_b = ds_gtree_on ? 0.0f : (ds->fs_on ? ds->surv_b : ds_sb);
              void *pv = zb + 8192u, *pi = zb + 16384u, *ps = zb + 24576u;
              void *rs = ds_gtree_on ? NULL : (zb + offsetof(ds_zsamp_hdr, rng_state));
              void *de = zb + offsetof(ds_zsamp_hdr, draft_entropy);
              void *qn = zb + offsetof(ds_zsamp_hdr, q_n);
              void *qi = zb + offsetof(ds_zsamp_hdr, q_ids);
              void *qp = zb + offsetof(ds_zsamp_hdr, q_probs);
              void *ama[] = {&b->ds.logits, &pv, &pi, &ps, &b->am_count, &ds_ctrl, &rs,
                             &draft_ids, &draft_probs, &de, &qn, &qi, &qp,
                             (void *)&unpad, &ng_s, &K_d, &K_str, &sidx,
                             &cap, &temp_v, &topp_v, &pmin_v, &surv_a, &surv_b};
              launch(b, K_DS_CAP_SAMPLE_ZSYNC_R7, ng_s, ama);
            } else {
              float pmin_v = pmin;
              void *ama[] = {&b->ds.logits, &part_max, &part_id, &part_sum, &b->am_count, &ds_ctrl,
                             &draft_ids, &draft_probs, (void *)&unpad, &cap, &pmin_v, &sidx};
              launch(b, K_DS_CAP_ARGMAX_ZSYNC_R5, ng_am, ama);
            }
            }
          }
          if (zsync_samp) {
            HIP(H.MemcpyAsync(b->ds.zpin, b->ds.zbuf, sizeof(ds_zsamp_hdr), hipMemcpyDeviceToHost, cur_stream));
            HIP(H.StreamSynchronize(cur_stream));
            const ds_zsamp_hdr *zh = (const ds_zsamp_hdr *)b->ds.zpin;
            ie_ds_samp *ds = b->base.ds_samp;
            ds->used = 1;
            if (!ds_gtree_on) ds->rng = zh->rng_state;
            static float ds_drop0_h = -1.0f;
            if (ds_drop0_h < 0.0f) ds_drop0_h = getenv("IE_DS_DROP0_H") ? (float)atof(getenv("IE_DS_DROP0_H")) : 1.65f;
            const float drop0 = ds_gtree_on ? 0.0f : (ds->fs_on ? ds->drop0_h : ds_drop0_h);
            u32 got = zh->ctrl[2] < nd ? zh->ctrl[2] : nd;
            if (got > 0u && drop0 > 0.0f && zh->draft_entropy[0] > drop0) got = 0u;
            for (u32 i = 0; i < got; i++) {
              if (out) out[i] = zh->draft_ids[i];
              if (prob) prob[i] = zh->draft_probs[i];
              ds->out_entropy[i] = zh->draft_entropy[i];
              const u32 m_i = zh->q_n[i] <= 32u ? zh->q_n[i] : 32u;
              ds->out_n[i] = m_i;
              if (m_i) {
                memcpy(ds->out_id[i], zh->q_ids[i], (size_t)m_i * 4u);
                memcpy(ds->out_q[i], zh->q_probs[i], (size_t)m_i * 4u);
              }
            }
            for (u32 i = got; i < nd; i++) {
              if (out) out[i] = 0u;
              if (prob) prob[i] = 0.0f;
              ds->out_n[i] = 0u;
              ds->out_entropy[i] = 0.0f;
            }
          } else {
            struct { u32 ctrl[4]; u32 ids[16]; float probs[16]; } zh;
            if (b->am_pin && sizeof zh <= 256u) {
              HIP(H.MemcpyAsync(b->am_pin, b->ds.zbuf, sizeof zh, hipMemcpyDeviceToHost, cur_stream));
              HIP(H.StreamSynchronize(cur_stream));
              memcpy(&zh, b->am_pin, sizeof zh);
            } else {
              HIP(H.Memcpy(&zh, b->ds.zbuf, sizeof zh, hipMemcpyDeviceToHost));
            }
            const u32 got = zh.ctrl[2] < nd ? zh.ctrl[2] : nd;
            for (u32 i = 0; i < got; i++) {
              if (out) out[i] = zh.ids[i];
              if (prob) prob[i] = zh.probs[i];
            }
            for (u32 i = got; i < nd; i++) {
              if (out) out[i] = 0u;
              if (prob) prob[i] = 0.0f;
            }
          }
        } else {
          /* legacy host-synchronized Markov loop (IE_DS_ZSYNC=0, shortlist head, or IE_DS_PROF=1) */
          HIP(H.Memset(b->ds.state, 0, (size_t)r * 4u));
          u32 prev_tok = anchor;
          static u32 ran_last;
          u32 have = 0u;
          for (u32 i = 0; i < nd; i++) {
            n_ran++;
            if (dsprof) { td0 = ds_now_ms(); }
            if (use_split_now && i >= have) {
              u32 n = nd - have;
              if (!have && ran_last && ran_last + 1u < n) n = ran_last + 1u;
              for (u32 j = have; j < have + n; j++) {
                float *hj = (float *)((char *)b->ds.hidden + (size_t)(j + 1u) * hs);
                uint8_t *qo = b->ds.hq + (size_t)j * xqs;
                void *aba[] = {&hj, &b->ds.zero, &b->ds.mk_hidden_bias, &qo, (void *)&dim};
                launch(b, K_DS_ADD_Q8_R4, (dim + 255u) / 256u, aba);
              }
              ds_gemv(b, b->ds.head_kind, b->ds.head_w0, b->ds.head_w1, b->ds.hq + (size_t)have * xqs,
                      b->ds.base + (size_t)have * hrows, hrows, nb_dim, NULL, NULL, n, xqs, hrows, 0u, eps);
              have += n;
              if (dsprof) { HIP(H.DeviceSynchronize()); td_head += ds_now_ms() - td0; td0 = ds_now_ms(); }
            }
            float *hi = (float *)((char *)b->ds.hidden + (size_t)(i + 1u) * hs);
            void *ca[] = {&b->ds.state, &b->ds.mk_w1_w0, &b->ds.mk_w1_w1, &hi, &b->ds.frnn, &b->ds.cat_q8, &prev_tok, (void *)&r, (void *)&dim};
            launch(b, K_DS_CONCAT_Q8_R4, (2u * r + 2u * dim + 255u) / 256u, ca);
            ds_gemv(b, d->mk_rnn_proj.kind, b->ds.mk_rnn_w0, b->ds.mk_rnn_w1, b->ds.cat_q8, b->ds.raw768, rnn_rows, rnn_nb, b->ds.mk_rnn_bias, NULL, 1u, 0u, 0u, 0u, eps);
            void *sa[] = {&b->ds.raw768, &b->ds.state, &nul, &b->ds.lat_q8, (void *)&r};
            launch(b, K_DS_RNN_STEP_R4, 1u, sa);
            if (use_split_now) { /* logits = base_i + P lat_i */
              if (dsprof) { HIP(H.DeviceSynchronize()); td_rnn += ds_now_ms() - td0; td0 = ds_now_ms(); }
              ds_gemv(b, b->ds.p_kind, b->ds.p_w0, b->ds.p_w1, b->ds.lat_q8, b->ds.logits, hrows, r_nb, NULL,
                      b->ds.base + (size_t)i * hrows, 1u, 0u, 0u, 0u, eps);
            } else {
              ds_gemv(b, d->mk_hidden_out.kind, b->ds.mk_ho_w0, b->ds.mk_ho_w1, b->ds.lat_q8, b->ds.delta, dim, r_nb, NULL, NULL, 1u, 0u, 0u, 0u, eps);
              void *ada[] = {&hi, &b->ds.delta, &b->ds.mk_hidden_bias, &b->ds.h_q8, (void *)&dim};
              launch(b, K_DS_ADD_Q8_R4, (dim + 255u) / 256u, ada);
              if (dsprof) { HIP(H.DeviceSynchronize()); td_rnn += ds_now_ms() - td0; td0 = ds_now_ms(); }
              ds_gemv(b, b->ds.head_kind, b->ds.head_w0, b->ds.head_w1, b->ds.h_q8, b->ds.logits, hrows, nb_dim, NULL, NULL, 1u, 0u, 0u, 0u, eps);
            }
            void *lca[] = {&b->ds.logits, &b->ds.logits, (void *)&hrows, (void *)&unpad, &cap, &zero, &zero};
            launch_t(b, K_LOGIT_CAP, (hrows + 255u) / 256u, 1u, lca);
            void *ama[] = {&b->ds.logits, (void *)&unpad, &b->ds.argmax, &b->am_part, &b->am_count, &ng_am};
            launch(b, K_ARGMAX, ng_am, ama);
            u32 res[2];
            HIP(H.Memcpy(res, b->ds.argmax, 8u, hipMemcpyDeviceToHost));
            if (dsprof) { td_head += ds_now_ms() - td0; }
            const u32 tok = b->m->ds_head.rows ? model_draft_tok(b->m, res[0]) : res[0];
            float pr_i;
            memcpy(&pr_i, &res[1], 4u);
            if (out) out[i] = tok;
            if (prob) prob[i] = pr_i;
            prev_tok = tok;
            if (pr_i < pmin) {
              for (u32 j = i + 1u; j < nd; j++) {
                if (out) out[j] = 0u;
                if (prob) prob[j] = 0.0f;
              }
              break;
            }
          }
          ran_last = n_ran;
          if (dsprof) {
            static int ds_p_cnt = 0;
            if (ds_p_cnt++ < 5)
              fprintf(stderr, "ds_draft(pos=%u, ran=%u/%u): init=%.2f ms, 3layers=%.2f ms, rnn=%.2f ms, lm_head+am=%.2f ms\n",
                      pos, n_ran, nd, td_init, td_blk, td_rnn, td_head);
          }
        }
      }
      (void)last_only;
      return;
    }
    if (g->df_feat < 0) ie_die("the graph has no DFlash ops");
    tr_run(sec == 2 ? "df_ctx" : "df_block", pos, T);
    run_ops(b, sec == 2 ? g->i_dfc : g->i_dfb, sec == 2 ? g->i_dfb : g->n_ops, toks, T, pos, 0);
    (void)last_only, (void)out, (void)prob;
    return;
  }
  /* IE_PROFILE=2: the ops of the prompt chunks (ms per chunk in the report) */
  static u32 prof_from = 0xFFFFFFFFu; /* IE_PROFILE_FROM=N: only the chunks that start at position N or later */
  if (prof_from == 0xFFFFFFFFu) prof_from = getenv("IE_PROFILE_FROM") ? (u32)atoi(getenv("IE_PROFILE_FROM")) : 0u;
  const int pc = b->prof == 2 && !sec && T > 1u && pos >= prof_from;
  /* IE_PROFILE=3: the ops of the MTP draft runs (one token), reported per op as IE_PROFILE_CSV (gpu_close) */
  const int pd = b->prof == 3 && sec == 1 && T == 1u;
  if (pc || pd) HIP(H.EventRecord(b->e0, cur_stream));
  tr_run(sec ? "mtp" : last_only ? "prefill" : "verify", pos, T);
  /* P3: non-final prefill chunk (out == NULL, all_logits == 0): run 0 .. i_head asynchronously, skipping output.weight,
   * OP_ARGMAX, and the blocking D2H wait! */
  if (!sec && !out && !b->base.all_logits) {
    mk.rec = 0;
    ink_sp_keep_ring(b, T);
    run_ops(b, 0, g->i_head, toks, T, pos, last_only && T > 1u ? T - 1u : 0u);
    ink_sp_queue_flag(b, 1); /* nothing waits for this run: ink_sp_take_poison does, if it used a persistent kernel */
    mk_flush();
    if (pc) {
      HIP(H.DeviceSynchronize());
      hipEvent_t prev = b->e0;
      for (uint32_t i = 0; i < g->i_head; i++) {
        float d = 0;
        if (H.EventElapsedTime(&d, prev, b->pev[i]) == 0) b->pms[i] += d, prev = b->pev[i];
      }
      b->psteps++;
    }
    mk_check(pos);
    return;
  }
  /* verify runs and MTP drafts (not prompt chunks): the MTP / Inkling verify megakernel (IE_MK_MTP=0: off) */
  const int mk_kv_ok = !b->kvq8 && !b->kvq4 && b->kvb == 2u && !b->kvrot;
  if (b->m->arch == ARCH_INKLING2) {
    mk.set = T == 1u ? MKSET_INKLING : MKSET_INKLING_VER;
    mk.rec = mk.on && mk_kv_ok && !mk.off[mk.set] && mk.mtp && !sec && !(last_only && T > 1u) && T <= 16u &&
             !b->base.ext_rows && (mk.mtp == 1 || mk.mtp == 3);
  } else {
    mk.rec = mk.on && mk_kv_ok && !mk.off[MKSET_MTP] && mk.mtp && !(last_only && T > 1u) && (mk.mtp == 1 || (mk.mtp == 2) == (sec != 0));
    mk.set = MKSET_MTP;
  }
  /* A verify run whose rows the caller samples from the top K (backend.h sample_k): the top K is taken right behind the
   * model's output matrix and read back in the one wait that ends this run, and the argmax of each row is not computed. */
  static int fold_on = -1; /* IE_TOPK_FOLD=0: the old way, argmax read, then the top K in a second launch and wait */
  static int fold_am_on = -1; /* IE_ARGMAX_BATCH=0: T separate ie_argmax launches instead of 1-launch batched K=1 */
  if (fold_on < 0) fold_on = !(getenv("IE_TOPK_FOLD") && getenv("IE_TOPK_FOLD")[0] == '0');
  if (fold_am_on < 0) fold_am_on = !(getenv("IE_ARGMAX_BATCH") && getenv("IE_ARGMAX_BATCH")[0] == '0');
  topk_prefetch_clear();
  const u32 nv_tok = b->m->vocab_unpadded ? b->m->vocab_unpadded : b->m->vocab;
  const int fold = fold_on && !sec && !last_only && b->base.sample_k && b->base.topk && topk_fits(T, nv_tok, b->base.sample_k);
  const u32 head_T = (!sec && last_only) ? 1u : T;
  const u32 head_r0 = (!sec && last_only && T > 1u) ? (T - 1u) : 0u;
  const int fold_head = fold_on && !sec && b->base.sample_k && b->base.topk && topk_fits(head_T, nv_tok, b->base.sample_k);
  const int fold_am_r7 = fold_on && fold_am_on && !fold && !sec && !last_only && !prob && out && T > 1u && T <= 16u &&
                         !b->prof && !mk.rec && b->k[K_INK_ARGMAX_BATCHED_R7] != NULL;
  const int fold_am = !fold_am_r7 && fold_on && fold_am_on && !fold && !sec && !last_only && !prob && out && T > 1u &&
                      !b->prof && !mk.rec && b->k[K_SALUKI_TOPK_R11] && topk_fits(T, nv_tok, 1u);
  const int fused_q4k_head =
      !sec && !b->base.all_logits && !prob && !b->prof && !mk.rec &&
      head_T >= 1u && head_T <= 8u &&
      ((b->ink_q4k_wave && g->i_head < g->n_ops && b->d[g->i_head].w0 == b->ink_q4k_w0)
           ? (b->k[K_INK_Q4K_HEAD_WAVE_CAP_TOPK_R13] != NULL)
           : (b->k[K_INK_Q4K_HEAD_CAP_TOPK_R7] != NULL)) &&
      (fold_head ? (b->base.sample_k >= 1u && b->base.sample_k <= 32u) : (out != NULL)) &&
      g->i_head + 1u < g->n_main &&
      g->ops[g->i_head].kind == OP_GEMV_Q4K && !g->ops[g->i_head].nv &&
      g->ops[g->i_head].res < 0 && g->ops[g->i_head].boff == 0u &&
      g->ops[g->i_head].w->rows > 0u && g->ops[g->i_head].w->nb > 0u &&
      (g->ops[g->i_head].w->nb & 7u) == 0u &&
      g->ops[g->i_head + 1u].kind == OP_LOGIT_CAP &&
      g->ops[g->i_head + 1u].a == g->ops[g->i_head].b &&
      g->ops[g->i_head + 1u].aoff == 0u && g->ops[g->i_head + 1u].boff == 0u &&
      g->ops[g->i_head + 1u].n == g->ops[g->i_head].w->rows &&
      g->ops[g->i_head + 1u].b == g->logits &&
      (g->i_head + 2u == g->n_main || (g->i_head + 3u == g->n_main && g->ops[g->i_head + 2u].kind == OP_ARGMAX));
  b->skip_argmax = fold || fold_am || fold_am_r7 || fused_q4k_head;
  const int tree = !sec && !last_only && b->base.tree_par;
  if (tree) {
    if (!gpu_tree_ok(&b->base, pos, T)) ie_die("a tree verify of %u nodes at %u it cannot run", T, pos);
    tree_begin(b, pos, T);
  }
  struct ie_mtp_tree *mtr = graph_mtp_tr(g);
  const int mtree = sec == 1 && mtr->on;
  if (mtree) {
    mk.rec = 0;
    mtp_tree_begin(b, mtr, pos, T);
  }
  const u32 nv_mtp = b->m->out_draft.rows ? b->m->out_draft.rows : b->m->vocab;
  const int fold_mtp = fold_on && sec == 1 && mtr->topk_k && b->base.topk && topk_fits(mtr->topk_n, nv_mtp, mtr->topk_k);
  if (fold_mtp) mk.rec = 0;
  b->tr_on = tree || mtree;
  const u32 i1 = sec ? (fold_mtp ? g->n_mtp - 1u : g->n_mtp) : (fused_q4k_head ? g->i_head : g->n_main);
  const u32 wf = mtree ? 0u : (last_only ? T - 1u : 0u);
  const int defer_sc = !sec && b->m->arch == ARCH_INKLING2 && T > 1u && !last_only && wf == 0u &&
                       b->sc_hist && b->k[K_INK_SCONV_HIST_R4] && b->k[K_INK_SCONV_COMMIT_R4];
  b->sc_defer = defer_sc;
  if (defer_sc) b->sc_ver_pos = pos, b->sc_ver_T = T;
  if (!sec && pos == 0u) ds_ctx_drain(b);
  const int do_ds_ov = !sec && (b->ds.ov_mode == 1 || b->ds.ov_mode == 2) && b->ds.ctx_stream && b->ds.ready && !last_only &&
                       T >= 2u && !tree && !b->prof && !gdump_on() && !mk.rec && !fused_q4k_head &&
                       g->ds_feat >= 0 && g->i_head + 1u < i1;
  const int do_ss_ctx = (b->ds.ov_mode == 3 && !sec && !last_only && T >= 2u && !tree && !b->prof && !gdump_on() &&
                         !mk.rec && b->ds.ready && g->ds_feat >= 0 && b->ds.ev_head_ready != NULL);
  const int prev_ver = b->in_verify;
  b->in_verify = (!sec && !last_only && T >= 2u && T <= 16u);
  fl_cnt = 0;
  if (!sec && !defer_sc) ink_sp_keep_ring(b, T);
  if (do_ds_ov) {
    const u32 split_op = (b->ds.ov_mode == 1) ? g->i_head : (g->i_head + 1u);
    for (u32 il = 0; il < b->m->ds->n_layer; il++)
      if (b->ds.kv_vm[il]) { ds_kv_ensure(b, pos + T); break; }
    if (b->ds.ctx_pending) {
      HIP(H.StreamWaitEvent(cur_stream, b->ds.ev_ctx_done, 0));
      b->ds.ctx_pending = 0;
    }
    run_ops(b, 0, split_op, toks, T, pos, wf);
    b->sc_defer = 0;
    HIP(H.EventRecord(b->ds.ev_feat_ready, cur_stream));
    {
      hipStream_t saved = cur_stream;
      cur_stream = b->ds.ctx_stream;
      HIP(H.StreamWaitEvent(cur_stream, b->ds.ev_feat_ready, 0));
      ds_ctx_kv_launch(b, pos, T, 0, NULL, NULL, NULL, NULL);
      HIP(H.EventRecord(b->ds.ev_ctx_done, cur_stream));
      cur_stream = saved;
      b->ds.ctx_pending = 1;
      b->ds.ctx_pos = pos;
      b->ds.ctx_T = T;
    }
    run_ops(b, split_op, i1, toks, T, pos, wf);
  } else {
    run_ops(b, sec ? g->n_main : 0, i1, toks, T, pos, wf);
    b->sc_defer = 0;
  }
  /* The tails that copy the run's tokens to am_pin / tk_pin queue the poison flag next to that copy; the others
   * get it here, with an event behind it. */
  if (!fused_q4k_head && (fold_mtp || fold || (!fold_am_r7 && (fold_am || !out)))) ink_sp_queue_flag(b, 1);
  b->in_verify = prev_ver;
  b->tr_on = 0;
  b->skip_argmax = 0;
  mk.rec = 0;
  mk_flush();
  if (fused_q4k_head) {
    ink_fused_q4k_head_run(b, head_r0, head_T, pos, fold_head, do_ss_ctx, out);
    mk_check(pos);
    return;
  }
  if (pc) {
    HIP(H.DeviceSynchronize()); /* the events are on the NULL stream: run with IE_STREAM=0 for exact times */
    hipEvent_t prev = b->e0;
    for (uint32_t i = 0; i < g->n_main; i++) { /* an op a chunk skips has no event: time 0 */
      float d = 0;
      if (H.EventElapsedTime(&d, prev, b->pev[i]) == 0) b->pms[i] += d, prev = b->pev[i];
    }
    b->psteps++;
  }
  if (pd) {
    HIP(H.DeviceSynchronize());
    hipEvent_t prev = b->e0;
    for (uint32_t i = g->n_main; i < g->n_mtp; i++) {
      float d = 0;
      if (H.EventElapsedTime(&d, prev, b->pev[i]) == 0) b->pms[i] += d, prev = b->pev[i];
    }
    b->psteps++;
  }
  if (fold_mtp) {
    if (gpu_topk_lse(&b->base, g->mtp_logits, mtr->topk_row, mtr->topk_n, nv_mtp, mtr->topk_k, mtr->topk_v, mtr->topk_i, mtr->topk_lse))
      mtr->topk_done = 1;
    if (out) {
      for (u32 t = 0; t < T; t++) {
        out[t] = 0;
        if (prob) prob[t] = 0.0f;
      }
    }
    mk_check(pos);
    return;
  }
  if (fold) {
    topk_prefetch(b, T); /* launches the top K and waits for it */
    if (out) {
      for (u32 t = 0; t < T; t++) {
        out[t] = 0; /* no argmax this run */
        if (prob) prob[t] = 0.0f;
      }
    }
    mk_check(pos);
    return;
  }
  if (fold_am_r7) {
    const buf *lgb = &g->bufs[g->logits], *amb = &g->bufs[g->argmax];
    void *lx = b->arena + lgb->off, *lo = b->arena + amb->off;
    u32 n_arg = nv_tok, xs_b = lgb->stride, os_b = amb->stride, np_arg = 0u;
    u32 ng_arg = T >= 4u ? 32u : 64u;
    float cap0 = 0.0f;
    void *ama[] = {&lx, &n_arg, &xs_b, &cap0, &np_arg, &lo, &os_b, &b->am_part, &b->am_count, &ng_arg};
    launch_t(b, K_INK_ARGMAX_BATCHED_R7, ng_arg, T, ama);
    const size_t am_bytes = (size_t)T * amb->stride;
    if (b->am_pin && am_bytes <= 256u) {
      ink_sp_queue_flag(b, 0);
      HIP(H.MemcpyAsync(b->am_pin, lo, am_bytes, hipMemcpyDeviceToHost, cur_stream));
      HIP(H.StreamSynchronize(cur_stream));
      for (u32 t = 0; t < T; t++) out[t] = b->am_pin[t * amb->stride / 4u];
    } else {
      u32 *tmp = malloc(am_bytes);
      if (!tmp) ie_die("out of memory");
      HIP(H.Memcpy(tmp, lo, am_bytes, hipMemcpyDeviceToHost));
      for (u32 t = 0; t < T; t++) out[t] = tmp[t * amb->stride / 4u];
      free(tmp);
    }
    mk_check(pos);
    return;
  }
  if (fold_am) {
    float am_val[16];
    if (!gpu_topk(&b->base, (int)g->logits, 0, T, nv_tok, 1u, am_val, out)) ie_die("batched verify argmax: sizes do not fit");
    mk_check(pos);
    return;
  }
  if (!out) {
    mk_check(pos);
    return;
  }
  const buf *am = &g->bufs[sec ? g->mtp_argmax : g->argmax];
  const u32 am_r0 = (last_only && T > 1u && !sec) ? (T - 1u) : 0u;
  const u32 am_rn = (last_only && T > 1u && !sec) ? 1u : T;
  const size_t am_bytes = (size_t)am_rn * am->stride;
  void *am_src = b->arena + am->off + (size_t)am_r0 * am->stride;
  u32 *tmp = NULL;
  if (b->am_pin && am_bytes <= 256u) {
    ink_sp_queue_flag(b, 0);
    HIP(H.MemcpyAsync(b->am_pin, am_src, am_bytes, hipMemcpyDeviceToHost, cur_stream));
    HIP(H.StreamSynchronize(cur_stream));
    tmp = b->am_pin;
  } else {
    tmp = malloc(am_bytes);
    if (!tmp) ie_die("out of memory");
    HIP(H.Memcpy(tmp, am_src, am_bytes, hipMemcpyDeviceToHost));
  }
  for (u32 t = 0; t < am_rn; t++) {
    out[am_r0 + t] = tmp[t * am->stride / 4u];
    if (prob) memcpy(&prob[am_r0 + t], &tmp[t * am->stride / 4u + 1u], 4);
  }
  if (tmp != b->am_pin) free(tmp);
  mk_check(pos);
}

/* One model run. After a persistent kernel timed out in it, the run is made again (ink_sp_take_poison): it writes
 * its own positions only, once the conv ring is back as the run found it (ink_sp_keep_ring). */
static void gpu_run(backend *bk, int sec, const uint32_t *toks, uint32_t T, uint32_t pos, int last_only, uint32_t *out,
                    float *prob) {
  gpu_backend *b = (gpu_backend *)bk;
  b->sc_ring_kept = 0;
  gpu_run_once(bk, sec, toks, T, pos, last_only, out, prob);
  if (!ink_sp_take_poison(b)) return;
  if (b->sc_ring_kept)
    HIP(H.MemcpyAsync(b->sc_ring, b->sc_ring_keep, b->sc_ring_bytes, hipMemcpyDeviceToDevice, cur_stream));
  gpu_run_once(bk, sec, toks, T, pos, last_only, out, prob);
}

/* The prompt cache snapshot: the current state slot of each linear layer,
 * the whole conv ring (it is indexed by position), and row 0 of hbuf. It is kept in host memory (a save or restore is
 * a copy of about 160 MB over PCIe, tens of ms; it is 2 snapshots less in VRAM, which matters at 128K); IE_SNAP_HOST=0:
 * in VRAM. */
enum { SNAP_PIN_CH = 4u << 20 };
static int snap_host(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_SNAP_HOST") && getenv("IE_SNAP_HOST")[0] == '0');
  return on;
}
static int snap_skip_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_SNAP_SKIP") && getenv("IE_SNAP_SKIP")[0] == '0');
  return on;
}
static int snap_compact_swa(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_SNAP_COMPACT_SWA") && getenv("IE_SNAP_COMPACT_SWA")[0] == '0');
  return on;
}
static int snap_pipe_enabled(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_SNAP_PIPE") && getenv("IE_SNAP_PIPE")[0] == '0');
  return on;
}
static void snap_stream_ensure(gpu_backend *b) {
  if (!b->snap_cs) HIP(H.StreamCreateWithFlags(&b->snap_cs, 1u));
}
typedef struct {
  int on;
  int in_flight[2];
  void *d2h_dst[2];
  size_t d2h_len[2];
  size_t slot;
} snap_pipe;
static void snap_copy_pipe(gpu_backend *b, void *dst, const void *src, size_t n, int save, snap_pipe *pp) {
  if (!n) return;
  if (!snap_host()) {
    HIP(H.Memcpy(dst, src, n, hipMemcpyDeviceToDevice));
    return;
  }
  if (!pp || !pp->on) {
    HIP(H.Memcpy(dst, src, n, save ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice));
    return;
  }
  char *pin[2] = {b->snap_pin, b->snap_pin + SNAP_PIN_CH};
  for (size_t off = 0; off < n; off += SNAP_PIN_CH) {
    const size_t len = n - off < SNAP_PIN_CH ? n - off : (size_t)SNAP_PIN_CH;
    const size_t s = pp->slot;
    if (save) {
      if (pp->in_flight[s]) {
        HIP(H.EventSynchronize(b->snap_ev[s]));
        memcpy(pp->d2h_dst[s], pin[s], pp->d2h_len[s]);
        pp->in_flight[s] = 0;
      }
      HIP(H.MemcpyAsync(pin[s], (const char *)src + off, len, hipMemcpyDeviceToHost, b->snap_cs));
      HIP(H.EventRecord(b->snap_ev[s], b->snap_cs));
      pp->d2h_dst[s] = (char *)dst + off;
      pp->d2h_len[s] = len;
      pp->in_flight[s] = 1;
    } else {
      if (pp->in_flight[s]) HIP(H.EventSynchronize(b->snap_ev[s]));
      memcpy(pin[s], (const char *)src + off, len);
      HIP(H.MemcpyAsync((char *)dst + off, pin[s], len, hipMemcpyHostToDevice, b->snap_cs));
      HIP(H.EventRecord(b->snap_ev[s], b->snap_cs));
      pp->in_flight[s] = 1;
    }
    pp->slot ^= 1u;
  }
}
static void snap_pipe_flush(gpu_backend *b, snap_pipe *pp, int save) {
  if (!pp || !pp->on) return;
  char *pin[2] = {b->snap_pin, b->snap_pin + SNAP_PIN_CH};
  if (save) {
    for (int k = 0; k < 2; k++) {
      const size_t s = (pp->slot + (size_t)k) & 1u;
      if (pp->in_flight[s]) {
        HIP(H.EventSynchronize(b->snap_ev[s]));
        memcpy(pp->d2h_dst[s], pin[s], pp->d2h_len[s]);
        pp->in_flight[s] = 0;
      }
    }
  } else {
    if (pp->in_flight[0] || pp->in_flight[1]) HIP(H.StreamSynchronize(b->snap_cs));
    pp->in_flight[0] = pp->in_flight[1] = 0;
  }
}
static void snap_ring_slice(gpu_backend *b, char *sp, char *gpu_base, size_t rowb, u32 len, u32 w, u32 pos, int save, snap_pipe *pp) {
  if (w >= len) {
    snap_copy_pipe(b, save ? (void *)sp : (void *)gpu_base, save ? (void *)gpu_base : (void *)sp, (size_t)len * rowb, save, pp);
    return;
  }
  if (!save) {
    static int poison = -1;
    if (poison < 0) poison = (getenv("IE_SNAP_POISON_SWA") && getenv("IE_SNAP_POISON_SWA")[0] == '1');
    if (poison) {
      /* Debug verification: fill entire GPU SWA ring with 0x7E7E (f16 qNaN) before scattering valid rows */
      snap_pipe_flush(b, pp, 0);
      HIP(H.Memset(gpu_base, 0x7E, (size_t)len * rowb));
      HIP(H.StreamSynchronize(cur_stream));
    }
  }
  const u32 keep = pos < w ? pos : w;
  if (keep > 0u) {
    const u32 r0 = (pos - keep) % len;
    const u32 first = (len - r0) < keep ? (len - r0) : keep;
    const u32 second = keep - first;
    const size_t n1 = (size_t)first * rowb;
    snap_copy_pipe(b, save ? (void *)sp : (void *)(gpu_base + (size_t)r0 * rowb),
                   save ? (void *)(gpu_base + (size_t)r0 * rowb) : (void *)sp, n1, save, pp);
    if (second > 0u) {
      const size_t n2 = (size_t)second * rowb;
      snap_copy_pipe(b, save ? (void *)(sp + n1) : (void *)gpu_base,
                     save ? (void *)gpu_base : (void *)(sp + n1), n2, save, pp);
    }
  }
  if (save && keep < w) {
    const size_t zoff = (size_t)keep * rowb, zlen = (size_t)(w - keep) * rowb;
    if (snap_host()) memset(sp + zoff, 0, zlen);
    else HIP(H.Memset(sp + zoff, 0, zlen));
  }
}
static inline u32 snap_swa_rows(const model *m, const graph *g, u32 i) {
  const u32 len = g->kv_len[i];
  if (snap_compact_swa() && m->kv_win && m->kv_win[i] && m->kv_win[i] < len) return m->kv_win[i];
  return len;
}
/* snapshot k's arrays (at its first use) */
static void snap_alloc(gpu_backend *b, int k) {
  const model *m = b->m;
  const size_t per = (size_t)m->n_vh * m->sd * m->sd * 4, rbytes = (size_t)m->n_rec * GDN_RING * m->conv_dim * 4;
  const size_t sh = b->g->bufs[b->g->h_out].stride + 4; /* the rows of h buffers have one size */
  if (snap_host()) {
    b->snap_ring[k] = malloc(rbytes + 4), b->snap_st[k] = malloc((size_t)m->n_rec * per + 4), b->snap_h[k] = malloc(sh);
    b->snap_sc[k] = b->sc_ring_bytes ? malloc(b->sc_ring_bytes + 4) : NULL;
    if (!b->snap_ring[k] || !b->snap_st[k] || !b->snap_h[k] || (b->sc_ring_bytes && !b->snap_sc[k])) ie_die("out of memory (prompt cache snapshot)");
    if (!b->snap_pin) {
      if (H.HostMalloc((void **)&b->snap_pin, 2u * SNAP_PIN_CH, 0) == 0 && b->snap_pin) {
        snap_stream_ensure(b);
        HIP(ie_event_create_notiming(&b->snap_ev[0]));
        HIP(ie_event_create_notiming(&b->snap_ev[1]));
      } else {
        b->snap_pin = NULL;
      }
    }
  } else {
    HIP(H.Malloc((void **)&b->snap_ring[k], rbytes + 4));
    HIP(H.Malloc((void **)&b->snap_st[k], (size_t)m->n_rec * per + 4));
    HIP(H.Malloc((void **)&b->snap_h[k], sh));
    if (b->sc_ring_bytes) HIP(H.Malloc((void **)&b->snap_sc[k], b->sc_ring_bytes + 4));
  }
}
static inline int ds_is_ring(const gpu_backend *b, u32 il) { return b->ds.kv_cap[il] < b->g->n_ctx + 16u; }
static inline u32 ds_snap_rows(const gpu_backend *b, u32 il) {
  const u32 cap = b->ds.kv_cap[il];
  const u32 win = b->ds.kv_win[il];
  if (snap_compact_swa() && win && win < cap) return win;
  return cap;
}
static size_t ds_snap_bytes(const gpu_backend *b) {
  if (!b->ds.ready || !b->m->ds) return 0;
  size_t nr = 0;
  for (u32 il = 0; il < b->m->ds->n_layer; il++)
    if (ds_is_ring(b, il)) nr += ds_snap_rows(b, il);
  return 2u * nr * b->ds.kv_rowb + (size_t)b->m->ds->dim * 4u;
}
static int snap_async_on(void) {
  static int on = -1;
  if (on < 0) {
    const char *ae = getenv("IE_SNAP_ASYNC");
    if (ae && *ae) on = atoi(ae) != 0;
    else {
      const char *de = getenv("IE_DEFER_CKSAVE");
      on = (de && *de) ? (atoi(de) >= 2) : 1;
    }
  }
  return on;
}
static void snap_async_exec(gpu_backend *b, int k, u32 pos, size_t nr, size_t ds_bytes) {
  const model *m = b->m;
  const graph *g = b->g;
  snap_pipe pp = {0};
  pp.on = 1;
  if (nr) {
    const size_t kvb = b->kvrowb;
    char *sp = b->snap_kv[k];
    for (uint32_t i = 0; i < m->n_kvl; i++) {
      if (g->kv_len[i] >= g->n_ctx) continue;
      const u32 len = g->kv_len[i], w = snap_swa_rows(m, g, i);
      const size_t wn = (size_t)w * kvb;
      char *kp = kv_ptr(b, 0, i, 0), *vp = kv_ptr(b, 1, i, 0);
      snap_ring_slice(b, sp, kp, kvb, len, w, pos, 1, &pp);
      sp += wn;
      snap_ring_slice(b, sp, vp, kvb, len, w, pos, 1, &pp);
      sp += wn;
    }
  }
  if (ds_bytes) {
    char *sp = b->snap_dskv[k];
    for (u32 il = 0; il < m->ds->n_layer; il++) {
      if (!ds_is_ring(b, il)) continue;
      const u32 len = b->ds.kv_cap[il], w = ds_snap_rows(b, il);
      const size_t wn = (size_t)w * b->ds.kv_rowb;
      snap_ring_slice(b, sp, (char *)b->ds.kc[il], b->ds.kv_rowb, len, w, pos, 1, &pp);
      sp += wn;
      snap_ring_slice(b, sp, (char *)b->ds.vc[il], b->ds.kv_rowb, len, w, pos, 1, &pp);
      sp += wn;
    }
  }
  snap_pipe_flush(b, &pp, 1);
}
#ifdef _WIN32
static DWORD WINAPI snap_async_worker(LPVOID arg) {
  gpu_backend *b = (gpu_backend *)arg;
  for (;;) {
    EnterCriticalSection(&b->snap_async_cs);
    while (!b->snap_async_busy && !b->snap_async_stop)
      SleepConditionVariableCS(&b->snap_async_cv, &b->snap_async_cs, INFINITE);
    if (b->snap_async_stop) {
      LeaveCriticalSection(&b->snap_async_cs);
      break;
    }
    const int k = b->snap_async_k;
    const u32 pos = b->snap_async_pos;
    const size_t nr = b->snap_async_nr, ds_bytes = b->snap_async_ds;
    LeaveCriticalSection(&b->snap_async_cs);
    snap_async_exec(b, k, pos, nr, ds_bytes);
    EnterCriticalSection(&b->snap_async_cs);
    b->snap_async_busy = 0;
    WakeAllConditionVariable(&b->snap_async_cv);
    LeaveCriticalSection(&b->snap_async_cs);
  }
  return 0;
}
static void snap_async_join(gpu_backend *b) {
  if (!b->snap_async_init) return;
  EnterCriticalSection(&b->snap_async_cs);
  while (b->snap_async_busy) SleepConditionVariableCS(&b->snap_async_cv, &b->snap_async_cs, INFINITE);
  LeaveCriticalSection(&b->snap_async_cs);
}
static void snap_async_shutdown(gpu_backend *b) {
  if (!b->snap_async_init) return;
  snap_async_join(b);
  EnterCriticalSection(&b->snap_async_cs);
  b->snap_async_stop = 1;
  WakeAllConditionVariable(&b->snap_async_cv);
  LeaveCriticalSection(&b->snap_async_cs);
  if (b->snap_async_th) {
    WaitForSingleObject(b->snap_async_th, INFINITE);
    CloseHandle(b->snap_async_th);
    b->snap_async_th = NULL;
  }
  DeleteCriticalSection(&b->snap_async_cs);
  b->snap_async_init = 0;
}
static int snap_async_launch(gpu_backend *b, int k, u32 pos, size_t nr, size_t ds_bytes, u32 slack) {
  if (!b->snap_async_init) {
    InitializeCriticalSection(&b->snap_async_cs);
    InitializeConditionVariable(&b->snap_async_cv);
    b->snap_async_stop = 0;
    b->snap_async_busy = 0;
    b->snap_async_th = CreateThread(NULL, 0, snap_async_worker, b, 0, NULL);
    if (!b->snap_async_th) {
      DeleteCriticalSection(&b->snap_async_cs);
      return 0;
    }
    b->snap_async_init = 1;
  }
  EnterCriticalSection(&b->snap_async_cs);
  b->snap_async_k = k;
  b->snap_async_pos = pos;
  b->snap_async_nr = nr;
  b->snap_async_ds = ds_bytes;
  b->snap_async_slack = slack;
  b->snap_async_busy = 1;
  WakeConditionVariable(&b->snap_async_cv);
  LeaveCriticalSection(&b->snap_async_cs);
  return 1;
}
#else
static void *snap_async_worker(void *arg) {
  gpu_backend *b = (gpu_backend *)arg;
  for (;;) {
    pthread_mutex_lock(&b->snap_async_cs);
    while (!b->snap_async_busy && !b->snap_async_stop)
      pthread_cond_wait(&b->snap_async_cv, &b->snap_async_cs);
    if (b->snap_async_stop) {
      pthread_mutex_unlock(&b->snap_async_cs);
      break;
    }
    const int k = b->snap_async_k;
    const u32 pos = b->snap_async_pos;
    const size_t nr = b->snap_async_nr, ds_bytes = b->snap_async_ds;
    pthread_mutex_unlock(&b->snap_async_cs);
    snap_async_exec(b, k, pos, nr, ds_bytes);
    pthread_mutex_lock(&b->snap_async_cs);
    b->snap_async_busy = 0;
    pthread_cond_broadcast(&b->snap_async_cv);
    pthread_mutex_unlock(&b->snap_async_cs);
  }
  return NULL;
}
static void snap_async_join(gpu_backend *b) {
  if (!b->snap_async_init) return;
  pthread_mutex_lock(&b->snap_async_cs);
  while (b->snap_async_busy) pthread_cond_wait(&b->snap_async_cv, &b->snap_async_cs);
  pthread_mutex_unlock(&b->snap_async_cs);
}
static void snap_async_shutdown(gpu_backend *b) {
  if (!b->snap_async_init) return;
  snap_async_join(b);
  pthread_mutex_lock(&b->snap_async_cs);
  b->snap_async_stop = 1;
  pthread_cond_broadcast(&b->snap_async_cv);
  pthread_mutex_unlock(&b->snap_async_cs);
  pthread_join(b->snap_async_th, NULL);
  pthread_cond_destroy(&b->snap_async_cv);
  pthread_mutex_destroy(&b->snap_async_cs);
  b->snap_async_init = 0;
}
static int snap_async_launch(gpu_backend *b, int k, u32 pos, size_t nr, size_t ds_bytes, u32 slack) {
  if (!b->snap_async_init) {
    if (pthread_mutex_init(&b->snap_async_cs, NULL) != 0) return 0;
    if (pthread_cond_init(&b->snap_async_cv, NULL) != 0) {
      pthread_mutex_destroy(&b->snap_async_cs);
      return 0;
    }
    b->snap_async_stop = 0;
    b->snap_async_busy = 0;
    if (pthread_create(&b->snap_async_th, NULL, snap_async_worker, b) != 0) {
      pthread_cond_destroy(&b->snap_async_cv);
      pthread_mutex_destroy(&b->snap_async_cs);
      return 0;
    }
    b->snap_async_init = 1;
  }
  pthread_mutex_lock(&b->snap_async_cs);
  b->snap_async_k = k;
  b->snap_async_pos = pos;
  b->snap_async_nr = nr;
  b->snap_async_ds = ds_bytes;
  b->snap_async_slack = slack;
  b->snap_async_busy = 1;
  pthread_cond_signal(&b->snap_async_cv);
  pthread_mutex_unlock(&b->snap_async_cs);
  return 1;
}
#endif
