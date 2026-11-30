/* Tokens per launch of the multi-token GEMVs (ie_gemv_raw_*_tr,
 * ie_gemv_iq4xsq8_tr; up to 8): IE_TR_TMAX, default 8 (one weight read for
 * a verify of up to 8 tokens: 4 drafts on code 13.4 -> 11.5 ms/token vs 4). */
static u32 tr_tmax(void) {
  static u32 n = 0;
  if (!n) {
    const char *e = getenv("IE_TR_TMAX");
    n = e ? (u32)atoi(e) : 8u;
    if (n < 1u || n > 8u) n = 8u;
  }
  return n;
}

/* The raw-block GEMV kernel of a ggml type (one kernel per format). */
static int raw_kernel(u32 type) {
  switch (type) {
    case GGML_Q2_K: return K_GEMV_RAW_Q2K;
    case GGML_IQ2_XXS: return K_GEMV_RAW_IQ2XXS;
    case GGML_IQ2_XS: return K_GEMV_RAW_IQ2XS;
    case GGML_IQ3_XXS: return K_GEMV_RAW_IQ3XXS;
    case GGML_IQ1_S: return K_GEMV_RAW_IQ1S;
    case GGML_IQ2_S: return K_GEMV_RAW_IQ2S;
    case GGML_IQ1_M: return K_GEMV_RAW_IQ1M;
    case GGML_IQ3_S: return K_GEMV_RAW_IQ3S;
    default: ie_die("MAT_RAWQ: no GEMV kernel for ggml type %u", type);
  }
}
/* The multi-token companion (up to 8 tokens per weight block). */
static int raw_kernel_tr(u32 type) {
  return raw_kernel(type) + (K_GEMV_RAW_Q2K_TR - K_GEMV_RAW_Q2K);
}
/* The same for 2 to 4 tokens (a verify of up to 3 drafts): ie_gemv_raw_*_tr4, two rows per wave with the
 * activation loads of the tokens shared by both rows, so rows / 16 workgroups (kernels/ie_kernels.c). Outputs
 * are bitwise those of the _tr kernels. IE_TR4=0: the _tr kernels for every token count. Megakernel runs keep
 * the _tr kernels (the only ones in its sets). */
static int raw_kernel_tr4(u32 type) {
  return raw_kernel(type) + (K_GEMV_RAW_Q2K_TR4 - K_GEMV_RAW_Q2K);
}
/* Multi-token Q4_K / Q6_K GEMVs (verify runs, prompt chunks of up to 16), all bitwise equal to the one-token kernel.
 * The _ts kernels split the tokens evenly over the waves of a row group (each computes ceil(T / waves) tokens), so
 * the waves read the same weights in step, the later ones from the cache.
 *   IE_TS2_MIN (default 2): n to 8 tokens use ie_gemv_*_ts2 (else ie_gemv_*_tr8);
 *   IE_TS16_MIN (default 9): Q4_K, n to 16 tokens use IE_TS16 (absent or 4: ie_gemv_q4kq8_ts4, 4 waves of 4 tokens;
 *   2: _ts16, 2 waves of 8; 0: the _tr kernels); Q6_K uses _ts16 from TS16_MIN (14) tokens (its _ts4 is slower).
 * MiMo-9B verify run at 55 tokens (ms, before -> after; the old 4 + 2 split of 6 tokens read the weights twice):
 * T 2 11.9 -> 10.9, 4 12.9 -> 11.6, 6 16.5 -> 12.2, 7 14.9 -> 12.7, 11 16.2 -> 14.5, 12 16.5 -> 14.7, 16 17.7 -> 17.3. */
#define TS16_MIN 14u
static int ts16_mode(const gpu_backend *b) {
  static int v = -1;
  if (v < 0) v = getenv("IE_TS16") ? atoi(getenv("IE_TS16")) : 4;
  return b->has_ts16 && !mk_light() ? v : 0;
}
static u32 ts2_min(void) {
  static int v = -1;
  if (v < 0) v = getenv("IE_TS2_MIN") ? atoi(getenv("IE_TS2_MIN")) : 2;
  return (u32)v;
}
static u32 ts16_min(void) {
  static int v = -1;
  if (v < 0) v = getenv("IE_TS16_MIN") ? atoi(getenv("IE_TS16_MIN")) : 9;
  return (u32)v;
}
static int tr4_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR4") && getenv("IE_TR4")[0] == '0');
  return on;
}
static unsigned tr4_groups(u32 rows) {
  const unsigned g = (rows + 15u) / 16u;
  return g >= 253u && g <= 256u ? 257u : g; /* as gemv_groups */
}
/* The same for 5 to 8 tokens (a verify of up to 7 drafts): ie_gemv_raw_*_tr8, with the token count fixed at compile
 * time and the rows per wave of tr8_rpw (IE_TR8_Rn and TR8_R8 in kernels/ie_kernels.c: the two must agree). Outputs are bitwise those of the _tr kernels. IE_TR8=0: the _tr kernels for 5 to 8 tokens.
 * Megakernel runs keep the _tr kernels. */
static int raw_kernel_tr8(u32 type) {
  return raw_kernel(type) + (K_GEMV_RAW_Q2K_TR8 - K_GEMV_RAW_Q2K);
}
/* the most tokens of the _tr8 kernels: 9, a verify of 8 drafts (MTP_DRAFT_MAX) */
#define TR8_TMAX 9u
static int tr8_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR8") && getenv("IE_TR8")[0] == '0');
  return on;
}
static unsigned tr8_rpw(u32 T, u32 type) { /* rows per wave at T tokens (8 tokens: 4 for IQ1_S and IQ1_M, TR8_R8) */
  static const unsigned rpw[10] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2}; /* 9 tokens (8 drafts): IE_TR8_R9 */
  return T == 8u && (type == GGML_IQ1_S || type == GGML_IQ1_M) ? 4u : rpw[T];
}
static unsigned tr8_groups(u32 rows, u32 T, u32 type) {
  const unsigned g = (rows + 8u * tr8_rpw(T, type) - 1u) / (8u * tr8_rpw(T, type));
  return g >= 253u && g <= 256u ? 257u : g; /* as gemv_groups */
}
/* Several raw GEMVs in one launch (ie_gemv_raw_tr8_m, kernels/ie_kernels.c): up to 3 raw GEMV ops in a row that read
 * the same input (the gate and up of a layer, its q / k / v or qkv / z projections), of any types, for a run of 5 to 8
 * tokens. Each row is computed as in its own launch (the same kernel code and rows per wave), so the outputs are
 * bitwise the same; the launches saved save the GPU's gap between kernels and the tail of each. IE_TR8_MULTI=0: one
 * launch per op. */
/* ie_attn_long_e instead of ie_attn_long for the launches of fewer than 64 workgroups (less than one per CU): the V
 * loads start with the K loads. Same arithmetic. IE_ATTN_LONG_E=0: always ie_attn_long. */
static int asp_on(void) { /* IE_ATTN_SPLIT_P=0: ie_attn_split_t for the verify below ie_attn_long's positions */
  static int on = -1;
  if (on < 0) on = !(getenv("IE_ATTN_SPLIT_P") && getenv("IE_ATTN_SPLIT_P")[0] == '0');
  return on;
}
static int atl_e_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_ATTN_LONG_E") && getenv("IE_ATTN_LONG_E")[0] == '0');
  return on;
}
static int atl_mp_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_ATTN_LONG_MP") && getenv("IE_ATTN_LONG_MP")[0] == '0');
  return on;
}
static int mtp_kv_fast_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_MTP_KV_FAST") && getenv("IE_MTP_KV_FAST")[0] == '0');
  return on;
}
static int async_copy_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_ASYNC_COPY") && getenv("IE_ASYNC_COPY")[0] == '0');
  return on;
}
static int tr8m_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR8_MULTI") && getenv("IE_TR8_MULTI")[0] == '0');
  return on;
}
/* IQ4_XS for 5 to 8 tokens: ie_gemv_iq4xsq8_tr8, two rows per wave (rows / 16 workgroups), the activation loads of each
 * token shared by both rows. Outputs are bitwise those of ie_gemv_iq4xsq8_tr. IE_IQ4_TR8=0: ie_gemv_iq4xsq8_tr. */
static int iq4_tr8_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_IQ4_TR8") && getenv("IE_IQ4_TR8")[0] == '0');
  return on;
}
/* The types ie_gemv_raw_tr8_m takes, bit n: GGML type n (all 8 raw types: Q2_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S,
 * IQ2_S, IQ1_M, IQ3_S), as IE_TR8M_TYPES of kernels/ie_kernels.c; IE_TR8M_TYPES=hex: for a kernel file built with others. */
static int tr8m_type(u32 type) {
  static u32 m = 0;
  if (!m) m = getenv("IE_TR8M_TYPES") ? (u32)strtoul(getenv("IE_TR8M_TYPES"), NULL, 16) : 0x206F0400u;
  return type < 32u && (m >> type & 1u);
}
static int tr4m_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR4_MULTI") && getenv("IE_TR4_MULTI")[0] == '0');
  return on;
}
static int tr4m_type(u32 type) {
  static u32 m = 0;
  if (!m) m = getenv("IE_TR4M_TYPES") ? (u32)strtoul(getenv("IE_TR4M_TYPES"), NULL, 16) : 0x206F0400u;
  return type < 32u && (m >> type & 1u);
}
static unsigned tr8m_rpw(u32 T) { /* rows per wave of ie_gemv_raw_tr8_m: those of Q2_K (IQ1_S and IQ1_M too at 8 tokens) */
  return tr8_rpw(T, GGML_Q2_K);
}
static int multi_q8_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_MULTI_Q8") && getenv("IE_MULTI_Q8")[0] == '0');
  return on;
}
static int rqt16_min(void) { /* IE_RQ_T16_MIN: fewest verify tokens for ie_gemm_rq_t16* (default 0: off, coalesced _tr16 is faster) */
  static int v = -1;
  if (v < 0) v = getenv("IE_RQ_T16_MIN") ? atoi(getenv("IE_RQ_T16_MIN")) : 0;
  return v;
}
static int rqt16m_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_T16_MULTI") && getenv("IE_T16_MULTI")[0] == '0');
  return on;
}
static int tr16_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR16") && getenv("IE_TR16")[0] == '0');
  return on;
}
static int tr16m_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TR16_MULTI") && getenv("IE_TR16_MULTI")[0] == '0');
  return on;
}
static int raw_kernel_tr16(u32 type) {
  return raw_kernel(type) + (K_GEMV_RAW_Q2K_TR16 - K_GEMV_RAW_Q2K);
}
static unsigned tr16_groups(u32 rows) {
  const unsigned g = (rows + 15u) / 16u;
  return g >= 253u && g <= 256u ? 257u : g;
}
static int rq32_max(void) { /* IE_RQ32_MAX: max tokens for 32-token tile ie_gemm_rq32_* before 64-token ie_gemm_rq_* */
  static int v = -1;
  if (v < 0) v = getenv("IE_RQ32_MAX") ? atoi(getenv("IE_RQ32_MAX")) : 64;
  return v;
}
static int buf_disjoint(const graph *g, int a, int b) {
  if (a < 0 || b < 0) return 1;
  if (a == b) return 0;
  const buf *ba = &g->bufs[a], *bb = &g->bufs[b];
  return ba->off + ba->size <= bb->off || bb->off + bb->size <= ba->off;
}
/* op j may share the launch of ops i .. j - 1: a raw GEMV (or unbiased Q8 GEMV, e.g. GDN beta/alpha) of the same input,
 * which reads nothing they write and writes nowhere they read or write */
static int tr_gemv_joins(const gpu_backend *b, const graph *g, u32 i, u32 j) {
  const op *f = &g->ops[i], *o = &g->ops[j];
  const int kind_ok = o->kind == OP_GEMV_RAW || (o->kind == OP_GEMV_Q8 && !b->d[j].bias && multi_q8_on());
  if (!kind_ok || !o->w || o->a != f->a || o->aoff != f->aoff || o->w->nb != f->w->nb || b->d[j].nw) return 0;
  if (!buf_disjoint(g, o->a, o->b) || (o->res >= 0 && !buf_disjoint(g, o->res, o->b))) return 0;
  for (u32 k = i; k < j; k++) {
    const op *p = &g->ops[k];
    if (!buf_disjoint(g, o->a, p->b)) return 0;
    if (o->res >= 0 && !buf_disjoint(g, o->res, p->b)) return 0;
    if (p->res >= 0 && !buf_disjoint(g, p->res, o->b)) return 0;
    if (o->b == p->b) {
      if (o->boff + o->w->rows * 4u > p->boff && p->boff + p->w->rows * 4u > o->boff) return 0;
    } else if (!buf_disjoint(g, o->b, p->b)) {
      return 0;
    }
  }
  return 1;
}
static int tr4m_joins(const gpu_backend *b, const graph *g, u32 i, u32 j) {
  const op *o = &g->ops[j];
  const int t_ok = o->kind == OP_GEMV_Q8 ? (!b->d[j].bias && multi_q8_on()) : tr4m_type(o->w ? o->w->sub : 32u);
  return t_ok && tr_gemv_joins(b, g, i, j);
}
static u32 raw_tr4_multi(gpu_backend *b, u32 i, u32 i1, u32 T) {
  const graph *g = b->g;
  u32 n = 1;
  if (b->d[i].nw || !tr4m_type(g->ops[i].w->sub)) return 0;
  while (n < 3u && i + n < i1 && tr4m_joins(b, g, i, i + n)) n++;
  if (n < 2u) return 0;
  void *q[3] = {NULL, NULL, NULL}, *y[3] = {NULL, NULL, NULL}, *res[3] = {NULL, NULL, NULL}, *bias[3] = {NULL, NULL, NULL};
  u32 rows[3] = {0, 0, 0}, type[3] = {0, 0, 0}, ys[3] = {0, 0, 0}, rs[3] = {0, 0, 0}, ng[3] = {0, 0, 0};
  for (u32 k = 0; k < n; k++) {
    const op *o = &g->ops[i + k];
    y[k] = b->arena + g->bufs[o->b].off + o->boff, ys[k] = g->bufs[o->b].stride;
    if (o->res >= 0) res[k] = b->arena + g->bufs[o->res].off, rs[k] = g->bufs[o->res].stride;
    rows[k] = o->w->rows;
    if (o->kind == OP_GEMV_Q8) {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].w0, type[k] = 8u;
      ng[k] = ie_gemv_ngroups(rows[k]) * T;
    } else {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].bias, type[k] = o->w->sub;
      ng[k] = (rows[k] + 15u) / 16u;
    }
  }
  const op *f = &g->ops[i];
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  u32 nb = f->w->nb, xs = g->bufs[f->a].stride, g1 = ng[0], g2 = g1 + ng[1], tot = g2 + ng[2];
  if (tot >= 253u && tot <= 256u) tot = 257u; /* as gemv_groups; the workgroups past the last matrix do nothing */
  void *args[] = {&A, &nb, &T, &xs, &g1, &g2,
                  &q[0], &y[0], &rows[0], &type[0], &ys[0], &res[0], &rs[0], &bias[0],
                  &q[1], &y[1], &rows[1], &type[1], &ys[1], &res[1], &rs[1], &bias[1],
                  &q[2], &y[2], &rows[2], &type[2], &ys[2], &res[2], &rs[2], &bias[2]};
  tr_span(g, i, n);
  launch(b, K_GEMV_RAW_TR4_M, tot, args);
  return n;
}
static int tr8m_joins(const gpu_backend *b, const graph *g, u32 i, u32 j) {
  const op *o = &g->ops[j];
  const int t_ok = o->kind == OP_GEMV_Q8 ? (!b->d[j].bias && multi_q8_on()) : tr8m_type(o->w ? o->w->sub : 32u);
  return t_ok && tr_gemv_joins(b, g, i, j);
}
/* ops i, i + 1, .. (before i1) of a run of T tokens (5 to 9) in one launch if two or more go together: the number
 * of ops launched (0: none, the caller launches op i alone) */
static u32 raw_tr8_multi(gpu_backend *b, u32 i, u32 i1, u32 T) {
  const graph *g = b->g;
  u32 n = 1;
  if (b->d[i].nw || !tr8m_type(g->ops[i].w->sub)) return 0;
  while (n < 3u && i + n < i1 && tr8m_joins(b, g, i, i + n)) n++;
  if (n < 2u) return 0;
  void *q[3] = {NULL, NULL, NULL}, *y[3] = {NULL, NULL, NULL}, *res[3] = {NULL, NULL, NULL}, *bias[3] = {NULL, NULL, NULL};
  u32 rows[3] = {0, 0, 0}, type[3] = {0, 0, 0}, ys[3] = {0, 0, 0}, rs[3] = {0, 0, 0}, ng[3] = {0, 0, 0};
  for (u32 k = 0; k < n; k++) {
    const op *o = &g->ops[i + k];
    y[k] = b->arena + g->bufs[o->b].off + o->boff, ys[k] = g->bufs[o->b].stride;
    if (o->res >= 0) res[k] = b->arena + g->bufs[o->res].off, rs[k] = g->bufs[o->res].stride;
    rows[k] = o->w->rows;
    if (o->kind == OP_GEMV_Q8) {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].w0, type[k] = 8u;
      ng[k] = ie_gemv_ngroups(rows[k]) * T;
    } else {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].bias, type[k] = o->w->sub;
      ng[k] = (rows[k] + 8u * tr8m_rpw(T) - 1u) / (8u * tr8m_rpw(T));
    }
  }
  const op *f = &g->ops[i];
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  u32 nb = f->w->nb, xs = g->bufs[f->a].stride, g1 = ng[0], g2 = g1 + ng[1], tot = g2 + ng[2];
  if (tot >= 253u && tot <= 256u) tot = 257u; /* as gemv_groups; the workgroups past the last matrix do nothing */
  void *args[] = {&A, &nb, &T, &xs, &g1, &g2,
                  &q[0], &y[0], &rows[0], &type[0], &ys[0], &res[0], &rs[0], &bias[0],
                  &q[1], &y[1], &rows[1], &type[1], &ys[1], &res[1], &rs[1], &bias[1],
                  &q[2], &y[2], &rows[2], &type[2], &ys[2], &res[2], &rs[2], &bias[2]};
  tr_span(g, i, n);
  if (b->k[K_SALUKI_IQ1S_Q8_TR8] && n == 2u && T == 8u && nb == 160u &&
      type[0] == GGML_IQ1_S && rows[0] == 16384u && type[1] == GGML_Q8_0 && rows[1] == 96u) {
    void *pair[] = {&A, &xs, &q[0], &y[0], &ys[0], &res[0], &rs[0], &bias[0],
                            &q[1], &y[1], &ys[1], &res[1], &rs[1], &bias[1]};
    launch(b, K_SALUKI_IQ1S_Q8_TR8, rows[0] / 32u + ng[1], pair);
  } else if (b->k[K_SALUKI_GEMV_RAW_TR8_M_R11] && T == 8u && nb > 0u && (nb & 7u) == 0u) {
    int r11_ok = 1;
    u32 ng9[3] = {0, 0, 0};
    for (u32 k = 0; k < n; k++) {
      if (type[k] == GGML_Q8_0) {
        ng9[k] = ng[k];
      } else {
        const uint64_t bytes = (uint64_t)rows[k] * (uint64_t)(nb >> 3u) * (uint64_t)ie_rawq_bs(type[k]);
        if (bytes > 0x7fffffffULL) { r11_ok = 0; break; }
        ng9[k] = (rows[k] + 31u) / 32u;
      }
    }
    if (r11_ok) {
      u32 g1_9 = ng9[0], g2_9 = g1_9 + ng9[1], tot9 = g2_9 + ng9[2];
      if (tot9 >= 253u && tot9 <= 256u) tot9 = 257u;
      void *args9[] = {&A, &nb, &T, &xs, &g1_9, &g2_9,
                       &q[0], &y[0], &rows[0], &type[0], &ys[0], &res[0], &rs[0], &bias[0],
                       &q[1], &y[1], &rows[1], &type[1], &ys[1], &res[1], &rs[1], &bias[1],
                       &q[2], &y[2], &rows[2], &type[2], &ys[2], &res[2], &rs[2], &bias[2]};
      launch(b, K_SALUKI_GEMV_RAW_TR8_M_R11, tot9, args9);
    } else {
      launch(b, K_GEMV_RAW_TR8_M, tot, args);
    }
  } else launch(b, K_GEMV_RAW_TR8_M, tot, args);
  return n;
}
static u32 raw_tr16_multi(gpu_backend *b, u32 i, u32 i1, u32 T) {
  const graph *g = b->g;
  u32 n = 1;
  if (b->d[i].nw || !tr8m_type(g->ops[i].w->sub)) return 0;
  while (n < 3u && i + n < i1 && tr8m_joins(b, g, i, i + n)) n++;
  if (n < 2u) return 0;
  void *q[3] = {NULL, NULL, NULL}, *y[3] = {NULL, NULL, NULL}, *res[3] = {NULL, NULL, NULL}, *bias[3] = {NULL, NULL, NULL};
  u32 rows[3] = {0, 0, 0}, type[3] = {0, 0, 0}, ys[3] = {0, 0, 0}, rs[3] = {0, 0, 0}, ng[3] = {0, 0, 0};
  for (u32 k = 0; k < n; k++) {
    const op *o = &g->ops[i + k];
    y[k] = b->arena + g->bufs[o->b].off + o->boff, ys[k] = g->bufs[o->b].stride;
    if (o->res >= 0) res[k] = b->arena + g->bufs[o->res].off, rs[k] = g->bufs[o->res].stride;
    rows[k] = o->w->rows;
    if (o->kind == OP_GEMV_Q8) {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].w0, type[k] = 8u;
      ng[k] = ie_gemv_ngroups(rows[k]) * T;
    } else {
      q[k] = b->d[i + k].w1, bias[k] = b->d[i + k].bias, type[k] = o->w->sub;
      ng[k] = (rows[k] + 15u) / 16u;
    }
  }
  const op *f = &g->ops[i];
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  u32 nb = f->w->nb, xs = g->bufs[f->a].stride, g1 = ng[0], g2 = g1 + ng[1], tot = g2 + ng[2];
  if (tot >= 253u && tot <= 256u) tot = 257u;
  void *args[] = {&A, &nb, &T, &xs, &g1, &g2,
                  &q[0], &y[0], &rows[0], &type[0], &ys[0], &res[0], &rs[0], &bias[0],
                  &q[1], &y[1], &rows[1], &type[1], &ys[1], &res[1], &rs[1], &bias[1],
                  &q[2], &y[2], &rows[2], &type[2], &ys[2], &res[2], &rs[2], &bias[2]};
  tr_span(g, i, n);
  launch(b, K_GEMV_RAW_TR16_M, tot, args);
  return n;
}
static int raw_swiglu_type(u32 type);
static int t16m_joins(const gpu_backend *b, const graph *g, u32 i, u32 j) {
  const op *o = &g->ops[j];
  const int t_ok = o->kind == OP_GEMV_Q8 ? (!b->d[j].bias && multi_q8_on()) : raw_swiglu_type(o->w ? o->w->sub : 32u);
  return t_ok && tr_gemv_joins(b, g, i, j);
}
static u32 raw_t16_multi(gpu_backend *b, u32 i, u32 i1, u32 T) {
  const graph *g = b->g;
  const op *f = &g->ops[i];
  u32 n = 1;
  if (b->d[i].nw || !f->w || f->w->nb < 8u || (f->w->nb & 7u) != 0u || !raw_swiglu_type(f->w->sub)) return 0;
  while (n < 3u && i + n < i1 && t16m_joins(b, g, i, i + n)) n++;
  if (n < 2u) return 0;
  void *q[3] = {NULL, NULL, NULL}, *qs[3] = {NULL, NULL, NULL}, *y[3] = {NULL, NULL, NULL};
  void *res[3] = {NULL, NULL, NULL}, *bias[3] = {NULL, NULL, NULL};
  u32 rows[3] = {0, 0, 0}, type[3] = {0, 0, 0}, ys[3] = {0, 0, 0}, rs[3] = {0, 0, 0}, ng[3] = {0, 0, 0};
  for (u32 k = 0; k < n; k++) {
    const op *o = &g->ops[i + k];
    y[k] = b->arena + g->bufs[o->b].off + o->boff, ys[k] = g->bufs[o->b].stride;
    if (o->res >= 0) res[k] = b->arena + g->bufs[o->res].off, rs[k] = g->bufs[o->res].stride;
    rows[k] = o->w->rows;
    if (o->kind == OP_GEMV_Q8) {
      q[k] = b->d[i + k].w0, qs[k] = b->d[i + k].w1, bias[k] = b->d[i + k].bias, type[k] = 8u;
    } else {
      q[k] = b->d[i + k].w1, qs[k] = NULL, bias[k] = b->d[i + k].bias, type[k] = o->w->sub;
    }
    ng[k] = (rows[k] + 127u) / 128u;
  }
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  u32 nb = f->w->nb, xs = g->bufs[f->a].stride, g1 = ng[0], g2 = g1 + ng[1], tot = g2 + ng[2];
  void *args[] = {&A, &nb, &T, &xs, &g1, &g2,
                  &q[0], &y[0], &rows[0], &type[0], &ys[0], &res[0], &rs[0], &bias[0],
                  &q[1], &y[1], &rows[1], &type[1], &ys[1], &res[1], &rs[1], &bias[1],
                  &q[2], &y[2], &rows[2], &type[2], &ys[2], &res[2], &rs[2], &bias[2],
                  &qs[0], &qs[1], &qs[2]};
  tr_span(g, i, n);
  launch(b, K_GEMM_RQ_T16_M, tot, args);
  return n;
}
/* Prompt chunks of raw blocks on the matrix cores (ie_gemm_rq_* / ie_gemm_rq32_*, kernels/ie_gemm_raw.inc):
 * for T >= IE_GEMM_MIN tokens (default 17: verify runs stay on TR / rq_t16),
 * T >= IE_RAW_GEMM_MIN and whole 256-weight blocks.
 * IE_RAW_GEMM=0: always the TR kernels. IE_RQ_R (128) rows x IE_RQ_T (64) or 64 x IE_RQ32_T (64) tokens per workgroup. */
#ifndef IE_RQ_R
#define IE_RQ_R 128u
#endif
#ifndef IE_RI_R
#define IE_RI_R 128u
#endif
#ifndef IE_RI_T
#define IE_RI_T 64u /* tokens per workgroup of ie_gemm_ri_* (RI_T of the kernels) */
#endif
#ifndef IE_RQ_T
#define IE_RQ_T 64u
#endif
#ifndef IE_RQ32_T
#define IE_RQ32_T 64u
#endif
static int raw_gemm_ok(u32 T, u32 nb, u32 type) {
  (void)type;
  static int on = -1, gmin = -1, rmin = -1;
  if (on < 0) on = !(getenv("IE_RAW_GEMM") && getenv("IE_RAW_GEMM")[0] == '0');
  if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
  if (rmin < 0) rmin = getenv("IE_RAW_GEMM_MIN") ? atoi(getenv("IE_RAW_GEMM_MIN")) : 0;
  const int tmin = rmin > 0 ? rmin : 17;
  return on && (int)T >= gmin && (int)T >= tmin && nb >= 8u && nb % 8u == 0u;
}
static int gdump_on(void) {
  static int on = -1;
  if (on < 0) on = getenv("IE_DUMP_GPU_OPS") != NULL && getenv("IE_DUMP_GPU_OPS")[0] != '0';
  return on;
}
static int deadb_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_SKIP_DEAD_B") && getenv("IE_SKIP_DEAD_B")[0] == '0') && !gdump_on();
  return on;
}
static int raw_swiglu_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_RAW_SWIGLU") && getenv("IE_RAW_SWIGLU")[0] == '0');
  return on;
}
static int raw_swiglu_type(u32 type) {
  return type < 32u && (0x206F0400u >> type & 1u);
}
/* Fused raw IQ/K gate + up + SwiGLU + Q8 quantization across decode/verify (ie_gemv_raw_swiglu[|_tr4|_tr8],
 * ie_gemm_rq_t16_swiglu) and prefill chunks (ie_gemm_rq_swiglu): matches both the 2-op concatenated wgu + OP_SWIGLU
 * pattern and the 3-op unconcatenated wgate + wup + OP_SWIGLU pattern. */
static u32 raw_swiglu_fuse(gpu_backend *b, u32 i, u32 i1, u32 T) {
  const graph *g = b->g;
  const op *f = &g->ops[i];
  if (T < 1u || f->kind != OP_GEMV_RAW || b->d[i].nw || b->d[i].bias || f->res >= 0 || f->boff != 0u) return 0;
  u32 nb = f->w->nb;
  if (!nb || nb % 8u != 0u || !raw_swiglu_type(f->w->sub)) return 0;
  static int psw_max = -2;
  if (psw_max == -2) {
    const char *em = getenv("IE_RQ_SWIGLU_MAX"), *es = getenv("IE_RQ_SWIGLU");
    if (es && es[0] == '0') psw_max = 0;
    else if (em) psw_max = atoi(em);
    else if (es && es[0] == '1') psw_max = 65536;
    else psw_max = 0;
  }
  const int is_pf = T > 1u && raw_gemm_ok(T, nb, f->w->sub);
  if (is_pf && (!b->has_rq_swiglu || psw_max <= 0 || (int)T > psw_max)) return 0;
  const int is_t16 = !is_pf && rqt16_min() > 0 && T >= (u32)rqt16_min() && T <= 16u && b->has_rqt16_swiglu;
  const int is_tr16 = !is_pf && !is_t16 && T >= 10u && T <= 16u && b->has_swiglu_tr16 && tr16_on() && !mk.rec;
  if (!is_pf && !is_t16 && !is_tr16) {
    if (!b->has_raw_swiglu || T > TR8_TMAX) return 0;
    if (T >= 2u && (T > tr_tmax() && !(T == TR8_TMAX && tr_tmax() == 8u))) return 0;
    if (T >= 2u && T <= 4u && !tr4_on()) return 0;
    if (T >= 5u && !tr8_on()) return 0;
  }
  const op *sw = NULL;
  void *q0 = NULL, *q1 = NULL;
  u32 type0 = 0, type1 = 0, ffn = 0, n_ops = 0;
  if (i + 1u < i1 && g->ops[i + 1u].kind == OP_SWIGLU) { /* 2-op concatenated wgu + OP_SWIGLU */
    sw = &g->ops[i + 1u];
    ffn = sw->n;
    if (!ffn || ffn % 32u != 0u || f->w->rows != 2u * ffn) return 0;
    if (sw->a != f->b || sw->aoff != 0u || sw->b != f->b || sw->boff != ffn * 4u || sw->qo < 0 || sw->clamp != 0.0f) return 0;
    type0 = type1 = f->w->sub;
    q0 = b->d[i].w1;
    q1 = (char *)b->d[i].w1 + (size_t)ffn * (nb / 8u) * ie_rawq_bs(type0);
    n_ops = 2u;
  } else if (i + 2u < i1 && g->ops[i + 1u].kind == OP_GEMV_RAW && g->ops[i + 2u].kind == OP_SWIGLU) { /* 3-op gate + up + OP_SWIGLU */
    const op *u = &g->ops[i + 1u];
    sw = &g->ops[i + 2u];
    ffn = sw->n;
    if (!ffn || ffn % 32u != 0u || f->w->rows != ffn || u->w->rows != ffn || u->w->nb != nb) return 0;
    if (b->d[i + 1u].nw || b->d[i + 1u].bias || u->res >= 0 || !raw_swiglu_type(u->w->sub)) return 0;
    if ((T > 1u && raw_gemm_ok(T, nb, u->w->sub)) != is_pf) return 0;
    if (u->a != f->a || u->aoff != f->aoff || u->b != f->b || u->boff != ffn * 4u) return 0;
    if (sw->a != f->b || sw->aoff != 0u || sw->b != f->b || sw->boff != ffn * 4u || sw->qo < 0 || sw->clamp != 0.0f) return 0;
    type0 = f->w->sub;
    type1 = u->w->sub;
    q0 = b->d[i].w1;
    q1 = b->d[i + 1u].w1;
    n_ops = 3u;
  } else {
    return 0;
  }
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  void *Y = (sw->dead_b && deadb_on()) ? NULL : (void *)(b->arena + g->bufs[sw->a].off);
  if (!buf_disjoint(g, f->a, sw->qo)) return 0;
  if (Y && (!buf_disjoint(g, f->a, sw->a) || !buf_disjoint(g, sw->a, sw->qo))) return 0;
  void *OQ = b->arena + g->bufs[sw->qo].off;
  u32 rows = ffn, xs = g->bufs[f->a].stride, ys = g->bufs[sw->a].stride, qs = g->bufs[sw->qo].stride;
  void *args[] = {&q0, &type0, &q1, &type1, &A, &Y, &OQ, &rows, &nb, &T, &xs, &ys, &qs};
  tr_span(g, i, n_ops);
  if (is_pf) {
    launch(b, K_GEMM_RQ_SWIGLU, ((rows + 127u) / 128u) * ((T + 31u) / 32u), args);
  } else if (is_t16) {
    launch(b, K_GEMM_RQ_T16_SWIGLU, (rows + 127u) / 128u, args);
  } else {
    unsigned gr = rows / 32u;
    if (gr >= 253u && gr <= 256u) gr = 257u;
    const int kern = is_tr16 ? K_GEMV_RAW_SWIGLU_TR16
                             : (T == 1u ? K_GEMV_RAW_SWIGLU : T <= 4u ? K_GEMV_RAW_SWIGLU_TR4 : K_GEMV_RAW_SWIGLU_TR8);
    launch(b, kern, gr, args);
  }
  return n_ops;
}
static int q4k_swiglu_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_Q4K_SWIGLU") && getenv("IE_Q4K_SWIGLU")[0] == '0');
  return on;
}
/* Fused MAT_Q4K gate + up + SwiGLU + Q8 quantization for T = 1 .. 16 tokens (e.g. Saluki blk.64 MTP FFN). */
static u32 q4k_swiglu_fuse(gpu_backend *b, u32 i, u32 i1, u32 T) {
  if (!b->has_q4k_swiglu || T < 1u || T > 16u) return 0;
  static int gmin = -1;
  if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
  if (T > 1u && (int)T >= gmin) return 0;
  const graph *g = b->g;
  const op *f = &g->ops[i];
  if (f->kind != OP_GEMV_Q4K || b->d[i].nw || b->d[i].bias || f->res >= 0 || f->boff != 0u) return 0;
  u32 nb = f->w->nb;
  if (!nb) return 0;
  const op *sw = NULL;
  void *qw0 = NULL, *qs0 = NULL, *qw1 = NULL, *qs1 = NULL;
  u32 rows0 = 0, rows1 = 0, roff1 = 0, ffn = 0, n_ops = 0;
  if (i + 1u < i1 && g->ops[i + 1u].kind == OP_SWIGLU) { /* 2-op concatenated wgu + OP_SWIGLU */
    sw = &g->ops[i + 1u];
    ffn = sw->n;
    if (!ffn || ffn % 32u != 0u || f->w->rows != 2u * ffn) return 0;
    if (sw->a != f->b || sw->aoff != 0u || sw->b != f->b || sw->boff != ffn * 4u || sw->qo < 0 || sw->clamp != 0.0f) return 0;
    qw0 = qw1 = b->d[i].w0;
    qs0 = qs1 = b->d[i].w1;
    rows0 = rows1 = f->w->rows;
    roff1 = ffn;
    n_ops = 2u;
  } else if (i + 2u < i1 && g->ops[i + 1u].kind == OP_GEMV_Q4K && g->ops[i + 2u].kind == OP_SWIGLU) { /* 3-op gate + up + OP_SWIGLU */
    const op *u = &g->ops[i + 1u];
    sw = &g->ops[i + 2u];
    ffn = sw->n;
    if (!ffn || ffn % 32u != 0u || f->w->rows != ffn || u->w->rows != ffn || u->w->nb != nb) return 0;
    if (b->d[i + 1u].nw || b->d[i + 1u].bias || u->res >= 0) return 0;
    if (u->a != f->a || u->aoff != f->aoff || u->b != f->b || u->boff != ffn * 4u) return 0;
    if (sw->a != f->b || sw->aoff != 0u || sw->b != f->b || sw->boff != ffn * 4u || sw->qo < 0 || sw->clamp != 0.0f) return 0;
    qw0 = b->d[i].w0;
    qs0 = b->d[i].w1;
    rows0 = ffn;
    qw1 = b->d[i + 1u].w0;
    qs1 = b->d[i + 1u].w1;
    rows1 = ffn;
    roff1 = 0u;
    n_ops = 3u;
  } else {
    return 0;
  }
  void *A = b->arena + g->bufs[f->a].off + f->aoff;
  void *Y = (sw->dead_b && deadb_on()) ? NULL : (void *)(b->arena + g->bufs[sw->a].off);
  if (!buf_disjoint(g, f->a, sw->qo)) return 0;
  if (Y && (!buf_disjoint(g, f->a, sw->a) || !buf_disjoint(g, sw->a, sw->qo))) return 0;
  void *OQ = b->arena + g->bufs[sw->qo].off;
  u32 rows = ffn, xs = g->bufs[f->a].stride, ys = g->bufs[sw->a].stride, qs = g->bufs[sw->qo].stride;
  void *args[] = {&qw0, &qs0, &rows0, &qw1, &qs1, &rows1, &roff1, &A, &Y, &OQ, &rows, &nb, &T, &xs, &ys, &qs};
  unsigned gr = rows / 32u;
  if (gr >= 253u && gr <= 256u) gr = 257u;
  tr_span(g, i, n_ops);
  launch(b, K_GEMV_Q4K_SWIGLU, gr, args);
  return n_ops;
}
/* Tokens per wave of ie_gemv_q8q8_ts (1 to 4, IE_Q8_TPW; default 1); IE_Q8_TS=0 (0 here): small Q8 GEMVs keep ie_gemv_q8q8_t. */
static unsigned q8ts_tpw(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_Q8_TS"), *t = getenv("IE_Q8_TPW");
    v = e && e[0] == '0' ? 0 : t ? atoi(t) : 1;
    if (v > 4) v = 4;
    if (v < 0) v = 0;
  }
  return (unsigned)v;
}
static unsigned gemv_groups(u32 rows);
/* IE_RAW_GEMM_CHECK=1 (debug): after each raw GEMM, the same op by the TR kernels into a scratch buffer, and
 * the worst relative difference max |gemm - tr| / max |tr| over all ops so far is printed whenever it grows
 * (=2: every op). The outputs include bias and residual. */
static void raw_gemm_check(gpu_backend *b, void *w1, void *A, void *B, void *bias, void *R, u32 rows, u32 nb, u32 T, u32 xs, u32 ys,
                           u32 rs, u32 type) {
  static void *dev = NULL;
  static size_t cap = 0;
  static double worst = 0;
  static unsigned n = 0;
  const size_t need = (size_t)T * ys;
  if (need > cap) {
    if (dev) H.Free(dev);
    HIP(H.Malloc(&dev, need));
    cap = need;
  }
  void *NW = NULL, *NY = NULL, *NQ = NULL;
  float eps = 0.0f;
  const int rt = raw_kernel_tr(type);
  const unsigned gr = gemv_groups(rows);
  const u32 tmax = tr_tmax();
  for (u32 t0 = 0; t0 < T;) {
    u32 TT = T - t0 < tmax ? T - t0 : tmax;
    void *At = (void *)((uint8_t *)A + (size_t)t0 * xs), *Bt = (void *)((uint8_t *)dev + (size_t)t0 * ys);
    void *Rt = R ? (void *)((uint8_t *)R + (size_t)t0 * rs) : NULL;
    void *ta[] = {&w1, &At, &Bt, &rows, &nb, &TT, &bias, &Rt, &NW, &NY, &NQ, &eps, &b->gm_count, &xs, &ys, &rs};
    launch(b, rt, gr, ta);
    t0 += TT;
  }
  HIP(H.DeviceSynchronize());
  float *y1 = malloc(need), *y2 = malloc(need);
  if (!y1 || !y2) ie_die("out of memory");
  HIP(H.Memcpy(y1, B, need, hipMemcpyDeviceToHost));
  HIP(H.Memcpy(y2, dev, need, hipMemcpyDeviceToHost));
  double mx = 0, df = 0;
  for (u32 t = 0; t < T; t++)
    for (u32 r = 0; r < rows; r++) {
      const double u = y1[(size_t)t * (ys / 4u) + r], v = y2[(size_t)t * (ys / 4u) + r];
      if (fabs(v) > mx) mx = fabs(v);
      if (!(fabs(u - v) <= df)) df = fabs(u - v); /* a NaN counts */
    }
  const double rel = mx > 0 ? df / mx : 0;
  n++;
  const char *e = getenv("IE_RAW_GEMM_CHECK");
  if (rel > worst || (e && e[0] == '2')) {
    if (rel > worst) worst = rel;
    fprintf(stderr, "raw gemm check #%u type %u %ux%u T=%u: max |gemm - tr| / max |tr| = %.2e (worst so far %.2e)\n", n, type, rows,
            nb * 32u, T, rel, worst);
  }
  free(y1), free(y2);
}
/* GEMV grids: on the R9700 (gfx1201, 64 CUs) a GEMV with 253 .. 256
 * workgroups runs 2-3 times slower than with 252 or 257 (measured with
 * tools/gemv_bench.c: 2048 rows x 48 blocks, 17.0 us at 256 workgroups,
 * 6.5 us at 257). The cause is not known. A GEMV grid in that range gets
 * extra workgroups up to 257; they have no row (r >= rows) and do nothing. */
static unsigned gemv_groups(u32 rows) {
  const unsigned g = ie_gemv_ngroups(rows);
  return g >= 253u && g <= 256u ? 257u : g;
}

/* Launch op i for token t of a run: tok is its token id, pos its position.
 * For OP_GDN and, when T > 1, OP_GEMV_Q8, one launch does all T tokens (t
 * = 0). slot: the linear attention state slot to read (ie_gdn). */
/* The row of position p in the KV cache: entry kv_off of attention layer kvi, slot p % kv_len. */
#define KVROW(kvi, p) ((size_t)g->kv_off[(kvi)] + (p) % g->kv_len[(kvi)])
/* The K (v = 0) or V cache of attention layer kvi, from its slot `row` (the layer's own array, or the one for all layers). */
static inline char *kv_ptr(const gpu_backend *b, int v, uint32_t kvi, size_t row) {
  const size_t rb = kv_layer_rowb(b, kvi);
  if (b->kv_grow) return (char *)(v ? b->vcl[kvi] : b->kcl[kvi]) + row * rb;
  return (char *)(v ? b->vc : b->kc) + ((size_t)b->g->kv_off[kvi] + row) * b->kvrowb;
}
/* IE_KV_GROW: back positions 0 .. need - 1 (and KV_SLACK rows more) of every attention layer with physical memory: whole
 * chunks, a step of kv_step positions at a time. Nothing is copied, the arrays keep their addresses. */
static void kv_ensure(gpu_backend *b, u32 need) {
  const graph *g = b->g;
  if (b->kv_grow != 1 || need <= b->kv_cap) return;
  if (need > g->n_ctx) ie_die("KV cache: %u positions needed, the context is %u", need, g->n_ctx);
  u32 want = need + b->kv_step - 1u;
  want = want / b->kv_step * b->kv_step;
  if (want > g->n_ctx) want = g->n_ctx;
  const size_t kv_slack = b->ink_glob_kv_mode ? 0u : (size_t)KV_SLACK;
  const size_t kv_pad = b->ink_glob_kv_mode ? 0u : 4u;
  size_t bytes = (((size_t)want + kv_slack) * b->kv_glob_rowb + kv_pad + b->kv_chunk - 1) / b->kv_chunk * b->kv_chunk;
  if (bytes > b->kv_va) bytes = b->kv_va;
  const hipMemAllocProp prop = {1, 0, 1, 0, NULL, 0, 0, 0};
  const hipMemAccDesc acc = {1, 0, 3 /* read and write */};
  const size_t na = b->m->n_kvl ? b->m->n_kvl : 1u;
  if (bytes > b->kv_mapped) {
    for (size_t a = 0; a < na * 2u; a++) {
      if (g->kv_len[a >> 1] < g->n_ctx) continue;
      char *base = (char *)(a & 1u ? b->vcl[a >> 1] : b->kcl[a >> 1]);
      for (size_t off = b->kv_mapped; off < bytes; off += b->kv_chunk) {
        void **h = &b->kv_h[a * b->kv_nchunk + off / b->kv_chunk];
        HIP(H.MemCreate(h, b->kv_chunk, &prop, 0));
        HIP(H.MemMap(base + off, b->kv_chunk, 0, *h, 0));
      }
      HIP(H.MemSetAccess(base + b->kv_mapped, bytes - b->kv_mapped, &acc, 1));
    }
    if (kv_trace_on() >= 2) fprintf(stderr, "kvtrace: main map %zu -> %zu B (need %u)\n", b->kv_mapped, bytes, need);
    b->kv_mapped = bytes;
  }
  /* positions the mapped chunks cover with the slack behind them */
  const size_t rows = bytes > kv_pad ? (bytes - kv_pad) / b->kv_glob_rowb : 0u;
  b->kv_cap = rows > kv_slack ? (u32)(rows - kv_slack < g->n_ctx ? rows - kv_slack : g->n_ctx) : 0u;
}

/* IE_DS_KV_GROW: back positions 0 .. need - 1 of the drafter's global layers with physical memory, and KV_SLACK rows
 * more, a step of kv_step positions at a time, in whole chunks. Nothing is copied: the arrays keep their addresses.
 * The slack is what the main KV cache has: without it a chunk was mapped in the same step a kernel first wrote to it
 * (need = pos + T), and on long answers continued from the cache that write could fault as "Page not present" just
 * past the old end. With it, every chunk is mapped at least KV_SLACK positions before its first use. */
static void ds_kv_ensure(gpu_backend *b, u32 need) {
  const u32 full_cap = b->g->n_ctx + 16u;
  if (!b->ds.kv_grow) return;
  if (need > full_cap) ie_die("dspark KV cache: %u positions needed, the cap is %u", need, full_cap);
  if (need + KV_SLACK <= b->ds.kv_rows || b->ds.kv_rows >= full_cap) return;
  uint64_t want = ((uint64_t)need + KV_SLACK + b->ds.kv_step - 1u) / b->ds.kv_step * b->ds.kv_step;
  if (want > full_cap) want = full_cap;
  size_t bytes = ((size_t)want * b->ds.kv_rowb + b->ds.kv_chunk - 1) / b->ds.kv_chunk * b->ds.kv_chunk;
  if (bytes > b->ds.kv_va) bytes = b->ds.kv_va;
  if (bytes > b->ds.kv_mapped) {
    const hipMemAllocProp prop = {1, 0, 1, 0, NULL, 0, 0, 0};
    const hipMemAccDesc acc = {1, 0, 3 /* read and write */};
    for (u32 a = 0; a < 16u; a++) {
      if (!b->ds.kv_vm[a >> 1]) continue;
      char *base = (char *)(a & 1u ? b->ds.vc[a >> 1] : b->ds.kc[a >> 1]);
      for (size_t off = b->ds.kv_mapped; off < bytes; off += b->ds.kv_chunk) {
        void **h = &b->ds.kv_h[a * b->ds.kv_nchunk + off / b->ds.kv_chunk];
        HIP(H.MemCreate(h, b->ds.kv_chunk, &prop, 0));
        HIP(H.MemMap(base + off, b->ds.kv_chunk, 0, *h, 0));
      }
      HIP(H.MemSetAccess(base + b->ds.kv_mapped, bytes - b->ds.kv_mapped, &acc, 1));
    }
    if (kv_trace_on() >= 2) fprintf(stderr, "kvtrace: ds map %zu -> %zu B (need %u, %zu rows)\n", b->ds.kv_mapped, bytes, need, bytes / b->ds.kv_rowb);
    b->ds.kv_mapped = bytes;
    if (getenv("IE_VRAM_TRACE") && getenv("IE_VRAM_TRACE")[0] == '1') fprintf(stderr, "gpu: dspark KV cache mapped to %zu positions (%.1f MB per array)\n",
                           bytes / b->ds.kv_rowb, bytes / 1e6);
  }
  const size_t rows = bytes / b->ds.kv_rowb;
  b->ds.kv_rows = rows < full_cap ? (u32)rows : full_cap;
}

static int kv_shrink_on(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_KV_SHRINK");
    v = !(e && e[0] == '0');
  }
  return v;
}

static size_t kv_shrink(gpu_backend *b, u32 keep) {
  const graph *g = b->g;
  if (b->kv_grow != 1 || !kv_shrink_on() || !H.MemUnmap || !H.MemRelease) return 0;
  uint64_t want = (uint64_t)(keep > 1u ? keep : 1u) + (uint64_t)b->kv_step;
  want = ((want + b->kv_step - 1u) / b->kv_step) * b->kv_step;
  if (want > g->n_ctx) want = g->n_ctx;
  const size_t kv_slack = b->ink_glob_kv_mode ? 0u : (size_t)KV_SLACK;
  const size_t kv_pad = b->ink_glob_kv_mode ? 0u : 4u;
  size_t bytes = (((size_t)want + kv_slack) * b->kv_glob_rowb + kv_pad + b->kv_chunk - 1) / b->kv_chunk * b->kv_chunk;
  if (bytes > b->kv_va) bytes = b->kv_va;
  if (bytes >= b->kv_mapped) return 0;
  const size_t na = b->m->n_kvl ? b->m->n_kvl : 1u;
  size_t freed = 0;
  for (size_t a = 0; a < na * 2u; a++) {
    if (g->kv_len[a >> 1] < g->n_ctx) continue;
    char *base = (char *)(a & 1u ? b->vcl[a >> 1] : b->kcl[a >> 1]);
    for (size_t off = bytes; off < b->kv_mapped; off += b->kv_chunk) {
      void **h = &b->kv_h[a * b->kv_nchunk + off / b->kv_chunk];
      HIP(H.MemUnmap(base + off, b->kv_chunk));
      HIP(H.MemRelease(*h));
      *h = NULL;
      freed += b->kv_chunk;
    }
  }
  if (kv_trace_on() >= 2) fprintf(stderr, "kvtrace: main unmap %zu -> %zu B (keep %u)\n", b->kv_mapped, bytes, keep);
  b->kv_mapped = bytes;
  const size_t rows = bytes > kv_pad ? (bytes - kv_pad) / b->kv_glob_rowb : 0u;
  b->kv_cap = rows > kv_slack ? (u32)(rows - kv_slack < g->n_ctx ? rows - kv_slack : g->n_ctx) : 0u;
  return freed;
}

static size_t ds_kv_shrink(gpu_backend *b, u32 keep) {
  if (!b->ds.ready || !b->ds.kv_grow || !kv_shrink_on() || !H.MemUnmap || !H.MemRelease) return 0;
  const u32 full_cap = b->g->n_ctx + 16u;
  uint64_t want = (uint64_t)(keep > 1u ? keep : 1u) + (uint64_t)b->ds.kv_step;
  want = ((want + b->ds.kv_step - 1u) / b->ds.kv_step) * b->ds.kv_step;
  if (want > full_cap) want = full_cap;
  size_t bytes = ((size_t)want * b->ds.kv_rowb + b->ds.kv_chunk - 1) / b->ds.kv_chunk * b->ds.kv_chunk;
  if (bytes > b->ds.kv_va) bytes = b->ds.kv_va;
  if (bytes >= b->ds.kv_mapped) return 0;
  size_t freed = 0;
  for (u32 a = 0; a < 16u; a++) {
    if (!b->ds.kv_vm[a >> 1]) continue;
    char *base = (char *)(a & 1u ? b->ds.vc[a >> 1] : b->ds.kc[a >> 1]);
    for (size_t off = bytes; off < b->ds.kv_mapped; off += b->ds.kv_chunk) {
      void **h = &b->ds.kv_h[a * b->ds.kv_nchunk + off / b->ds.kv_chunk];
      HIP(H.MemUnmap(base + off, b->ds.kv_chunk));
      HIP(H.MemRelease(*h));
      *h = NULL;
      freed += b->ds.kv_chunk;
    }
  }
  if (kv_trace_on() >= 2) fprintf(stderr, "kvtrace: ds unmap %zu -> %zu B (keep %u)\n", b->ds.kv_mapped, bytes, keep);
  b->ds.kv_mapped = bytes;
  const size_t rows = bytes / b->ds.kv_rowb;
  b->ds.kv_rows = rows < full_cap ? (u32)rows : full_cap;
  return freed;
}

static void gpu_kv_trim(backend *bk, uint32_t keep_pos) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!kv_shrink_on()) return;
  if (b->kv_grow != 1 && !(b->ds.ready && b->ds.kv_grow)) return;
  gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  if (b->snap_cs) HIP(H.StreamSynchronize(b->snap_cs));
  HIP(H.StreamSynchronize(cur_stream));
  const size_t f0 = kv_shrink(b, keep_pos);
  const size_t f1 = ds_kv_shrink(b, keep_pos);
  if (f0 + f1) {
    size_t fr = 0, tot = 0;
    if (H.MemGetInfo && H.MemGetInfo(&fr, &tot) == 0)
      fprintf(stderr, "gpu: KV cache shrunk to %u pos (freed %.0f MB VRAM; %.0f MB free)\n",
              b->kv_cap, (double)(f0 + f1) / 1e6, (double)fr / 1e6);
    else
      fprintf(stderr, "gpu: KV cache shrunk to %u pos (freed %.0f MB VRAM)\n",
              b->kv_cap, (double)(f0 + f1) / 1e6);
  }
}

/* The row of token t in a buffer: its own, or the last one if the buffer keeps fewer rows (graph_cap_logits). */
static inline u32 buf_row(const buf *B, u32 t) { return B->rows && t >= B->rows ? B->rows - 1u : t; }

/* IE_NORM_F=0: the RMSNorm op on ie_rmsnorm, not ie_rmsnorm_f (all its loads issued at once). */
static int normf_on(void) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_NORM_F") && getenv("IE_NORM_F")[0] == '0');
  return on;
}

static void launch_op(gpu_backend *b, uint32_t i, u32 t, u32 tok, u32 pos, u32 T, u32 slot, u32 wfrom) {
  const model *m = b->m;
  const graph *g = b->g;
  const u32 h2 = m->n_rot / 2, kvd = m->n_kv * m->hd, hd = m->hd, nhd = m->n_head, nkv = m->n_kv, nctx = g->n_ctx;
  (void)slot;
  {
    const op *o = &g->ops[i];
#define TP(id, o_) ((id) >= 0 ? (void *)(b->arena + g->bufs[id].off + (o_) + (size_t)buf_row(&g->bufs[id], t) * g->bufs[id].stride) : NULL)
    void *A = TP(o->a, o->aoff);
    void *B = TP(o->b, o->boff);
    void *C = TP(o->c, o->coff);
    void *NW = b->d[i].nw;
    void *NY = TP(o->nout, 0);
    void *NQ = TP(o->nq, 0);
    float eps = m->eps;
    void *w0 = b->d[i].w0, *w1 = b->d[i].w1, *bias = b->d[i].bias;
    void *Q = TP(o->qo, 0);
    void *R = TP(o->res, 0);
#undef TP
    u32 n = o->n;
    const unsigned elem_groups = (n + 255u) / 256u;
    switch (o->kind) {
      case OP_EMBED: { /* o->w: the MTP head's own table (IE_MTP_EMBED), uploaded as the op's weight */
        const mat *tm = o->w ? o->w : &m->tok;
        void *t0 = o->w ? w0 : b->tok0, *t1 = o->w ? w1 : b->tok1;
        float sc = o->escale > 0.0f ? o->escale : 1.0f; /* ricursive: the embedding scale */
        if (tm->kind == MAT_Q4 || tm->kind == MAT_Q8) {
          u32 nb = tm->nb;
          if (b->ink_graph_cap && T == 1u && tm->kind == MAT_Q8 && b->k[K_INK_EMBED_Q8_CTX_R2] &&
              (o->escale <= 0.0f || o->escale == 1.0f) && nb > 0u) {
            void *ca[] = {&t0, &t1, &A, &nb, &b->ink_ctx_dev};
            launch(b, K_INK_EMBED_Q8_CTX_R2, (nb + 7u) / 8u, ca);
          } else {
            void *args[] = {&A, &t0, &t1, &nb, &tok, &sc};
            launch(b, tm->kind == MAT_Q4 ? K_EMBED_Q4 : K_EMBED_Q8, 1, args);
          }
        } else {
          u32 cols = tm->cols;
          void *args[] = {&A, &t0, &cols, &tok, &sc};
          launch(b, K_EMBED_F32, 1, args);
        }
        break;
      }
      case OP_RMSNORM: {
        u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride, qs = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
        void *Bout = (o->dead_b && Q && !mk.rec && deadb_on()) ? NULL : B;
        void *args[] = {&A, &w0, &Bout, &n, &eps, &Q, &xs, &ys, &qs};
        static int nmt = -1;
        if (nmt < 0) nmt = !(getenv("IE_NORM_MT") && getenv("IE_NORM_MT")[0] == '0');
        static int ntmin = -1; /* IE_NORM_T_MIN: the fewest tokens for one workgroup per token (fallback when IE_NORM_MT=0) */
        if (ntmin < 0) ntmin = getenv("IE_NORM_T_MIN") ? atoi(getenv("IE_NORM_T_MIN")) : 9;
        if (T >= 1u && nmt && b->k[K_INK_RMSNORM_MT] && mk_ok_k(K_INK_RMSNORM_MT) && (n & 31u) == 0u && n >= 32u &&
            ((uintptr_t)A & 15u) == 0u && (T == 1u || (xs & 15u) == 0u) && ((uintptr_t)w0 & 15u) == 0u &&
            (!Bout || (((uintptr_t)Bout & 15u) == 0u && (T == 1u || (ys & 15u) == 0u))))
          launch_t(b, K_INK_RMSNORM_MT, 1u, T, args);
        else if (T >= 1u && nmt && b->has_norm_mt && !mk.rec && (n & 31u) == 0u && ((uintptr_t)A & 15u) == 0u &&
            (T == 1u || (xs & 15u) == 0u) && ((uintptr_t)w0 & 15u) == 0u &&
            (!Bout || (o->a != o->b && ((uintptr_t)Bout & 15u) == 0u && (T == 1u || (ys & 15u) == 0u))))
          launch_t(b, K_RMSNORM_MT, (n + 1023u) / 1024u, T, args);
        else if ((int)T >= ntmin) launch_t(b, K_RMSNORM_T, 1u, T, args); /* many tokens: one workgroup per token */
        else if (normf_on()) launch_t(b, K_RMSNORM_F, (n + 255u) / 256u, T, args); /* the same, every load in flight */
        else launch_t(b, K_RMSNORM, (n + 255u) / 256u, T, args); /* one block of 32 per wave */
        break;
      }
      case OP_QUANT: {
        u32 nb = n / 32u, xs = g->bufs[o->a].stride, qs = g->bufs[o->b].stride;
        void *args[] = {&A, &B, &nb, &xs, &qs};
        launch_t(b, K_QUANT, (nb + 7u) / 8u, T, args);
        break;
      }
      case OP_GEMV_Q4: {
        u32 rows = o->w->rows, nb = o->w->nb;
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, K_GEMV_Q4, gemv_groups(rows), args);
        break;
      }
      case OP_GEMV_IQ4NL: {
        u32 rows = o->w->rows, nb = o->w->nb;
        if (T > 1u) {
          if (NW) ie_die("IQ4_NL GEMV of several tokens: no fused norm");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride, rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
          static int nl_kxmin = -1;
          if (nl_kxmin < 0) nl_kxmin = getenv("IE_IQ4_KX_MIN") ? atoi(getenv("IE_IQ4_KX_MIN")) : 17;
          if (bias == NULL && (int)T >= nl_kxmin && gx_wmma(b, T, nb, (u32)o->w->kind) && !getenv("IE_GEMM_KX_NOD")) {
            void *nul = NULL;
            u32 zero = 0u, one = 1u, kind = (u32)o->w->kind;
            void *ga[] = {&w0, &w1, &A, &B, &rows, &nb, &nul, &nul, &T, &zero, &zero, &xs, &ys, &one, &kind, &R, &rs};
            launch_t(b, K_GEMM_KX, (rows + 127u) / 128u, (T + 63u) / 64u, ga);
          } else {
            for (u32 t0 = 0; t0 < T; t0 += 8u) {
              u32 TT = T - t0 < 8u ? T - t0 : 8u;
              void *At = (uint8_t *)A + (size_t)t0 * xs, *Bt = (uint8_t *)B + (size_t)t0 * ys;
              void *Rt = R ? (void *)((uint8_t *)R + (size_t)t0 * rs) : NULL;
              void *ta[] = {&w0, &w1, &At, &Bt, &rows, &nb, &TT, &bias, &Rt, &xs, &ys, &rs};
              launch(b, K_GEMV_IQ4NL_TR, gemv_groups(rows), ta);
            }
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, K_GEMV_IQ4NL, gemv_groups(rows), args);
        break;
      }
      case OP_GEMV_Q6K: {
        u32 rows = o->w->rows, nb = o->w->nb;
        if (T > 1) { /* all tokens: 8 at a time (8 rows per wave) or 16 at a time */
          if (NW) ie_die("a GEMV with a fused norm (IE_NORM_FUSE) cannot do several tokens");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride / 4u, rs = o->res >= 0 ? g->bufs[o->res].stride / 4u : 0u;
          static int gmin6 = -1;
          if (gmin6 < 0) gmin6 = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
          if ((int)T >= gmin6 && nb % 8u == 0u) { /* WMMA */
            void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
            launch(b, K_GEMM_Q6KR, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args); /* GK_R x GK_T */
            break;
          }
          const u32 step = T <= 8u && !mk_light() ? 8u : 16u; /* <= 8 tokens (verify): 8 rows per wave */
          for (u32 t0 = 0; t0 < T; t0 += step) {
            u32 tn = T - t0 < step ? T - t0 : step;
            void *Ab = (char *)A + (size_t)t0 * xs, *Bb = (char *)B + (size_t)t0 * ys * 4u;
            const void *Rb = R ? (const char *)R + (size_t)t0 * rs * 4u : NULL;
            void *ta[] = {&w0, &w1, &Ab, &Bb, &rows, &nb, &bias, &Rb, &tn, &xs, &ys, &rs};
            const u32 g8 = step == 8u ? (rows + 63u) / 64u : (rows + 31u) / 32u;
            const int t16 = step == 16u && tn >= TS16_MIN ? ts16_mode(b) : 0;
            if (step == 8u && tn >= ts2_min()) { /* the tokens split over 2 waves: more waves in flight */
              const u32 g2 = (rows + 31u) / 32u;
              launch(b, K_GEMV_Q6K_TS2, g2 >= 253u && g2 <= 256u ? 257u : g2, ta);
            } else if (t16 == 2 || t16 == 4) { /* 14 to 16 tokens: 8 rows per wave, the tokens split over 2 waves */
              const u32 gs = (rows + 31u) / 32u;
              launch(b, K_GEMV_Q6K_TS16, gs >= 253u && gs <= 256u ? 257u : gs, ta);
            } else
              launch(b, step == 8u ? K_GEMV_Q6K_TR8 : K_GEMV_Q6K_TR, g8 >= 253u && g8 <= 256u ? 257u : g8, ta);
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, K_GEMV_Q6K, gemv_groups(rows), args);
        break;
      }
      case OP_GEMV_Q4K: {
        u32 rows = o->w->rows, nb = o->w->nb;
        if (b->ink_q4k_wave && w0 == b->ink_q4k_w0) {
          static int gmin_w = -1;
          if (gmin_w < 0) gmin_w = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
          if (T > 1u && (int)T >= gmin_w)
            ie_die("IE_INKLING_Q4K_REPACK=1 is incompatible with T=%u >= %d OP_GEMV_Q4K (--ppl); unset IE_INKLING_Q4K_REPACK", T, gmin_w);
          if (NW) ie_die("IE_INKLING_Q4K_REPACK=1 is incompatible with IE_NORM_FUSE on output head");
          const u32 gr = (rows + 31u) / 32u;
          u32 xs = T > 1u ? g->bufs[o->a].stride : 0u;
          u32 ys = T > 1u ? (g->bufs[o->b].stride / 4u) : 0u;
          u32 rs = (T > 1u && o->res >= 0) ? (g->bufs[o->res].stride / 4u) : 0u;
          u32 unpad0 = 0u;
          float cap0 = 0.0f;
          for (u32 t0 = 0u; t0 < T; t0 += 8u) {
            u32 tn = T - t0 < 8u ? T - t0 : 8u;
            void *Ab = (char *)A + (size_t)t0 * xs, *Bb = (char *)B + (size_t)t0 * ys * 4u;
            const void *Rb = R ? (const char *)R + (size_t)t0 * rs * 4u : NULL;
            void *qa[] = {&w0, &w1, &Ab, &Bb, &rows, &nb, &bias, &Rb, &tn, &xs, &ys, &rs, &unpad0, &cap0};
            launch(b, K_INK_Q4K_HEAD_WAVE_R13, gr >= 253u && gr <= 256u ? 257u : gr, qa);
          }
          break;
        }
        if (T > 1) { /* all tokens, 16 at a time: the weights read once per 16 tokens */
          if (NW) ie_die("a GEMV with a fused norm (IE_NORM_FUSE) cannot do several tokens");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride / 4u, rs = o->res >= 0 ? g->bufs[o->res].stride / 4u : 0u;
          static int gmin = -1;
          if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
          if ((int)T >= gmin && nb % 8u == 0u) { /* WMMA */
            /* IE_GEMM_H=1: ie_gemm_q4k_h (fp16 activations, the weights dequantized to fp16). Off by default:
             * not faster than ie_gemm_q4kr (512 tokens: 34816 x 5120 1.982 vs 1.957 ms; 5120 x 17408 1.269 vs 1.006) */
            static int gh = -1;
            if (gh < 0) gh = getenv("IE_GEMM_H") && getenv("IE_GEMM_H")[0] == '1';
            if (gh && b->xh && rows % 64u == 0u && (size_t)T * nb * 64u <= b->xh_bytes) {
              void *X = b->xh;
              u32 hsb = nb * 64u, hs = nb * 32u; /* fp16 row: bytes, halves */
              void *ca[] = {&A, &X, &nb, &xs, &hsb};
              launch_t(b, K_Q8_F16, (nb * 32u + 255u) / 256u, T, ca);
              void *ga[] = {&w0, &w1, &X, &B, &rows, &nb, &bias, &R, &T, &hs, &ys, &rs};
              static int ht = -1; /* IE_GEMM_HT=256|512: tokens per workgroup (default: by the shape) */
              if (ht < 0) ht = getenv("IE_GEMM_HT") ? atoi(getenv("IE_GEMM_HT")) : 0;
              const int t256 = ht ? ht == 256 : rows < 16384u;
              if (t256) launch(b, K_GEMM_Q4K_H256, (rows / 64u) * ((T + 255u) / 256u), ga);
              else launch(b, K_GEMM_Q4K_H, (rows / 64u) * ((T + 511u) / 512u), ga);
              break;
            }
            static int sb = -1; /* IE_Q4K_SB=1: activations requantized with one scale per 256 (ie_gemm_q4kr_sb) */
            if (sb < 0) sb = getenv("IE_Q4K_SB") && getenv("IE_Q4K_SB")[0] == '1';
            if (sb && b->rq && (size_t)T * xs <= b->rq_bytes) {
              void *Q = b->rq;
              void *ra[] = {&A, &Q, &nb, &xs, &xs};
              launch_t(b, K_REQUANT_SB, (nb / 8u + 7u) / 8u, T, ra);
              void *args[] = {&w0, &w1, &Q, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
              launch(b, K_GEMM_Q4KR_SB, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args);
              break;
            }
            void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
            launch(b, K_GEMM_Q4KR, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args); /* GK_R x GK_T */
            break;
          }
          const u32 gr = (rows + 31u) / 32u;
          for (u32 t0 = 0; t0 < T; t0 += 16u) {
            u32 tn = T - t0 < 16u ? T - t0 : 16u;
            void *Ab = (char *)A + (size_t)t0 * xs, *Bb = (char *)B + (size_t)t0 * ys * 4u;
            const void *Rb = R ? (const char *)R + (size_t)t0 * rs * 4u : NULL;
            void *ta[] = {&w0, &w1, &Ab, &Bb, &rows, &nb, &bias, &Rb, &tn, &xs, &ys, &rs};
            if (mk_light()) { /* the megakernel: 4 rows per wave (fewer registers) */
              launch(b, K_GEMV_Q4K_TR, gr >= 253u && gr <= 256u ? 257u : gr, ta);
            } else if ((b->k[K_INK_Q4K_HEAD_VER_NT_R10] || b->k[K_INK_GEMV_Q4K_HEAD_VER_R7]) && !mk.rec &&
                       tn >= 2u && tn <= 8u && rows > 0u && nb > 0u && (nb & 7u) == 0u) {
              u32 unpad = 0u;
              float cap = 0.0f;
              void *qa[] = {&w0, &w1, &Ab, &Bb, &rows, &nb, &bias, &Rb, &tn, &xs, &ys, &rs, &unpad, &cap};
              const int kh = (b->k[K_INK_Q4K_HEAD_VER_NT_R10] && rows >= 65536u)
                                 ? K_INK_Q4K_HEAD_VER_NT_R10 : K_INK_GEMV_Q4K_HEAD_VER_R7;
              launch(b, kh, gr >= 253u && gr <= 256u ? 257u : gr, qa);
            } else if (tn >= ts2_min() && tn <= 8u) { /* 8 rows per wave, the tokens split over 2 waves: more waves in flight */
              launch(b, K_GEMV_Q4K_TS2, gr >= 253u && gr <= 256u ? 257u : gr, ta);
            } else if (tn <= 8u) { /* 8 rows per wave: half the activation loads per weight byte */
              const u32 g8 = (rows + 63u) / 64u;
              launch(b, K_GEMV_Q4K_TR8, g8 >= 253u && g8 <= 256u ? 257u : g8, ta);
            } else if (tn >= ts16_min() && (ts16_mode(b) == 2 || ts16_mode(b) == 4)) { /* 8 rows per wave, tokens split */
              const int t4 = ts16_mode(b) == 4;
              const u32 gs = t4 ? (rows + 15u) / 16u : (rows + 31u) / 32u;
              launch(b, t4 ? K_GEMV_Q4K_TS4 : K_GEMV_Q4K_TS16, gs >= 253u && gs <= 256u ? 257u : gs, ta);
            } else {
              launch(b, K_GEMV_Q4K_TR, gr >= 253u && gr <= 256u ? 257u : gr, ta);
            }
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, K_GEMV_Q4K, gemv_groups(rows), args);
        break;
      }
      case OP_GEMV_Q8: {
        u32 rows = o->w->rows, nb = o->w->nb;
        if (T > 1) { /* all tokens, the weights read once */
          if (NW) ie_die("a GEMV with a fused norm (IE_NORM_FUSE) cannot do several tokens");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride / 4u, rs = o->res >= 0 ? g->bufs[o->res].stride / 4u : 0u;
          void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
          /* many tokens (prompt chunks): 4 rows per wave, 4 times less
           * activation traffic; few tokens (verify): one row per wave, more
           * workgroups. The same results either way. */
          static int trmin = -1, gmin = -1;
          if (trmin < 0) trmin = getenv("IE_TR_MIN") ? atoi(getenv("IE_TR_MIN")) : 2;
          if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
          /* ie_gemm_q8r (weights straight into registers, 256 rows per
           * workgroup) when nb % 4 == 0; else ie_gemm_q8 (128 rows).
           * IE_GEMM=old: always ie_gemm_q8; IE_GEMM=h: the fp16 WMMA kernel. */
          static int gsel = -1;
          if (gsel < 0) gsel = !getenv("IE_GEMM") ? 0 : getenv("IE_GEMM")[0] == 'h' ? 1 : 2;
          const int gk = gsel == 1 ? K_GEMM_H : gsel == 0 && nb % 4u == 0u ? K_GEMM_Q8R : K_GEMM_Q8;
          const u32 grows = gk == K_GEMM_Q8R ? 256u : 128u;
          static int q8_swiz_mask = -1;
          if (q8_swiz_mask < 0) {
            const char *e = getenv("IE_INK_Q8_SWIZ_MASK");
            q8_swiz_mask = (e && *e) ? atoi(e) : 3; /* bit0: med_swiz, bit1: 64x64_swiz */
          }
          if ((int)T >= gmin) { /* many tokens: the matrix instruction (WMMA) */
            if (b->k[K_INK_GEMM_Q8_NB2] && !mk.rec && rows > 0u && nb == 2u) {
              launch(b, K_INK_GEMM_Q8_NB2, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args);
            } else if (gk == K_GEMM_Q8R && b->k[K_INK_GEMM_Q8_SMALL_R7] && !mk.rec &&
                rows > 0u && rows <= 512u && nb >= 4u && (nb & 3u) == 0u &&
                getenv("IE_INK_Q8_SMALL_R7") && getenv("IE_INK_Q8_SMALL_R7")[0] == '1') {
              const u32 gq = ((rows + 31u) / 32u) * ((T + 63u) / 64u);
              launch(b, K_INK_GEMM_Q8_SMALL_R7, gq >= 253u && gq <= 256u ? 257u : gq, args);
            } else if (gk == K_GEMM_Q8R &&
                ((b->k[K_INK_GEMM_Q8_64X64_SWIZ_R10] && (q8_swiz_mask & 2)) ||
                 b->k[K_INK_GEMM_Q8_64X64_R9] || b->k[K_INK_GEMM_Q8_64X64_R7]) && !mk.rec &&
                rows > 512u && rows <= 1024u && nb >= 4u && (nb & 3u) == 0u) {
              const u32 gq = ((rows + 63u) / 64u) * ((T + 63u) / 64u);
              const int k64 = (b->k[K_INK_GEMM_Q8_64X64_SWIZ_R10] && (q8_swiz_mask & 2))
                                  ? K_INK_GEMM_Q8_64X64_SWIZ_R10
                                  : (b->k[K_INK_GEMM_Q8_64X64_R9] ? K_INK_GEMM_Q8_64X64_R9 : K_INK_GEMM_Q8_64X64_R7);
              launch(b, k64, gq >= 253u && gq <= 256u ? 257u : gq, args);
            } else if (gk == K_GEMM_Q8R && b->k[K_INK_GEMM_Q8_SMALL] && !mk.rec &&
                rows > 0u && rows <= 384u && nb >= 4u && (nb & 3u) == 0u && nb <= 65536u && xs <= 0x0FFFFFFFu) {
              const u32 gq = ((rows + 15u) / 16u) * ((T + 15u) / 16u);
              launch(b, K_INK_GEMM_Q8_SMALL, gq >= 253u && gq <= 256u ? 257u : gq, args);
            } else if (gk == K_GEMM_Q8R && b->k[K_INK_GEMM_Q8_FP8_MED_R10] && (ink_fp8_mode() & 1) && !mk.rec &&
                T >= 64u && rows >= 512u && nb >= 4u && (nb & 3u) == 0u) {
              launch(b, K_INK_GEMM_Q8_FP8_MED_R10, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args);
            } else if (gk == K_GEMM_Q8R && b->k[K_INK_GEMM_Q8_MED_SK_R13] && !mk.rec &&
                b->at_part && b->at_count && rows >= 512u && nb >= 4u && (nb & 3u) == 0u) {
              const u32 total_tiles = ((rows + 127u) / 128u) * ((T + 63u) / 64u);
              u32 sk_wgs = 192u;
              const u32 cap_cnt = m->n_head * b->at_tmax;
              const u32 cap_buf = (u32)(b->at_part_floats / 16384u);
              if (sk_wgs > cap_cnt) sk_wgs = cap_cnt;
              if (sk_wgs > cap_buf) sk_wgs = cap_buf;
              const u32 rem = sk_wgs > 0u ? (total_tiles % sk_wgs) : 0u;
              if (sk_wgs >= 64u && total_tiles > sk_wgs && rem >= 32u && rem <= sk_wgs - 32u) {
                void *sk_part = (void *)b->at_part;
                void *ska[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs, &sk_part, &b->at_count, &sk_wgs};
                launch(b, K_INK_GEMM_Q8_MED_SK_R13, sk_wgs, ska);
              } else if ((b->k[K_INK_GEMM_Q8_MED_SWIZ_R10] && (q8_swiz_mask & 1)) ||
                         b->k[K_INK_GEMM_Q8_MED_R9] || b->k[K_INK_GEMM_Q8_MED_R7]) {
                const int km = (b->k[K_INK_GEMM_Q8_MED_SWIZ_R10] && (q8_swiz_mask & 1))
                                   ? K_INK_GEMM_Q8_MED_SWIZ_R10
                                   : (b->k[K_INK_GEMM_Q8_MED_R9] ? K_INK_GEMM_Q8_MED_R9 : K_INK_GEMM_Q8_MED_R7);
                launch(b, km, total_tiles, args);
              } else {
                launch(b, gk, ((rows + grows - 1u) / grows) * ((T + 63u) / 64u), args);
              }
            } else if (gk == K_GEMM_Q8R &&
                ((b->k[K_INK_GEMM_Q8_MED_SWIZ_R10] && (q8_swiz_mask & 1)) ||
                 b->k[K_INK_GEMM_Q8_MED_R9] || b->k[K_INK_GEMM_Q8_MED_R7]) && !mk.rec &&
                rows >= 512u && nb >= 4u && (nb & 3u) == 0u) {
              const int km = (b->k[K_INK_GEMM_Q8_MED_SWIZ_R10] && (q8_swiz_mask & 1))
                                 ? K_INK_GEMM_Q8_MED_SWIZ_R10
                                 : (b->k[K_INK_GEMM_Q8_MED_R9] ? K_INK_GEMM_Q8_MED_R9 : K_INK_GEMM_Q8_MED_R7);
              launch(b, km, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args);
            } else if (gk == K_GEMM_Q8R && b->k[K_INK_GEMM_Q8_MED_R2] && !mk.rec &&
                rows >= 512u && nb >= 4u && (nb & 3u) == 0u) {
              launch(b, K_INK_GEMM_Q8_MED_R2, ((rows + 127u) / 128u) * ((T + 63u) / 64u), args);
            } else if (gk == K_GEMM_Q8R && b->k[K_SALUKI_GEMM_Q8R_R11] && !mk.rec &&
                rows <= 128u && nb >= 8u && (nb & 7u) == 0u && nb <= 65536u && xs <= 0x0FFFFFFFu) {
              const u32 gq = ((rows + 15u) / 16u) * ((T + 15u) / 16u);
              launch(b, K_SALUKI_GEMM_Q8R_R11, gq >= 253u && gq <= 256u ? 257u : gq, args);
            } else {
              launch(b, gk, ((rows + grows - 1u) / grows) * ((T + 63u) / 64u), args);
            }
            if (getenv("IE_GEMM_CHECK") && !bias && !R) { /* debug: compare with ie_gemv_q8q8_t, 16 tokens at a time (not with bias/residual) */
              static float *dev = NULL;
              static size_t cap = 0;
              const size_t need = (size_t)T * ys * 4;
              if (need > cap) { if (dev) H.Free(dev); HIP(H.Malloc((void **)&dev, need)); cap = need; }
              void *nul = NULL;
              u32 one = 1;
              (void)one;
              float *y1 = malloc(need), *y2 = malloc(need);
              void *ga[] = {&w0, &w1, &A, &dev, &rows, &nb, &nul, &nul, &T, &xs, &ys, &rs};
              launch(b, gk, ((rows + grows - 1u) / grows) * ((T + 63u) / 64u), ga);
              for (u32 t0 = 0; t0 < T; t0 += 16) {
                u32 tn = T - t0 < 16 ? T - t0 : 16;
                char *Ab = (char *)A + (size_t)t0 * xs;
                float *Bb = (float *)B + (size_t)t0 * ys;
                void *ta[] = {&w0, &w1, &Ab, &Bb, &rows, &nb, &nul, &nul, &tn, &xs, &ys, &rs};
                launch(b, K_GEMV_Q8_T, gemv_groups(rows), ta);
              }
              HIP(H.Memcpy(y1, dev, need, hipMemcpyDeviceToHost));
              HIP(H.Memcpy(y2, B, need, hipMemcpyDeviceToHost));
              double mx = 0, d = 0;
              for (u32 t = 0; t < T; t++)
                for (u32 r = 0; r < rows; r++) {
                  double u = y1[(size_t)t * ys + r], v = y2[(size_t)t * ys + r];
                  if (fabs(v) > mx) mx = fabs(v);
                  if (fabs(u - v) > d) d = fabs(u - v);
                }
              fprintf(stderr, "gemm check %ux%u T=%u: max |gemm - gemv| / max |gemv| = %.2e\n", rows, o->w->cols, T, mx > 0 ? d / mx : 0);
              free(y1), free(y2);
            }
          } else if (b->ink_q8_wave && b->k[K_INK_GEMV_Q8_WAVE_HT_R13] && b->ink_q8p_op && b->ink_q8p_op[i] &&
                     !mk.rec && T >= 2u && T <= 16u && rows >= 128u && nb >= 8u && (nb & 7u) == 0u) {
            void *q8p = b->ink_q8p_op[i];
            void *wa[] = {&q8p, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs};
            const u32 gr = (rows + 31u) / 32u;
            launch(b, K_INK_GEMV_Q8_WAVE_HT_R13, gr >= 253u && gr <= 256u ? 257u : gr, wa);
          } else if (b->k[K_INK_GEMV_Q8_HT_R10] && !mk.rec && m->arch == ARCH_INKLING2 &&
                     o->layer >= (int)m->loop_start && o->layer < (int)m->loop_end &&
                     T >= 2u && T <= 16u && rows >= 256u && nb >= 8u && (nb & 7u) == 0u) {
            const u32 gr = (rows + 31u) / 32u;
            launch(b, K_INK_GEMV_Q8_HT_R10, gr >= 253u && gr <= 256u ? 257u : gr, args);
          } else if (b->k[K_INK_GEMV_Q8_BW_R7] && !mk.rec && T >= 2u && T <= 16u &&
                     rows >= 256u && nb >= 8u && (nb & 7u) == 0u) {
            const u32 gr = (rows + 31u) / 32u;
            launch(b, K_INK_GEMV_Q8_BW_R7, gr >= 253u && gr <= 256u ? 257u : gr, args);
          } else if ((int)T >= trmin && rows >= 256u) { /* fewer rows (Qwen3.5's 96-row beta/alpha): more workgroups below */
            static unsigned rpw = 0; /* rows per wave of ie_gemv_q8q8_tr (GEMV_R) */
            if (!rpw) rpw = getenv("IE_TR_R") ? (unsigned)atoi(getenv("IE_TR_R")) : 4u;
            unsigned gr = (rows + 8u * rpw - 1u) / (8u * rpw);
            launch(b, K_GEMV_Q8_TR, gr >= 253u && gr <= 256u ? 257u : gr, args);
          } else if (b->k[K_INK_GEMV_Q8_SMALL_VER_R5] && mk_ok_k(K_INK_GEMV_Q8_SMALL_VER_R5) &&
                     rows > 0u && rows <= 128u && T >= 2u && T <= 16u) {
            launch(b, K_INK_GEMV_Q8_SMALL_VER_R5, rows, args);
          } else if (b->has_q8ts && rows < 256u && T >= 2u && T <= 16u && q8ts_tpw()) {
            /* few rows (the 96-row beta/alpha): the tokens split over workgroups too, ie_gemv_q8q8_ts */
            unsigned tpw = q8ts_tpw(), gr = ie_gemv_ngroups(rows); const unsigned tot = gr * ((T + tpw - 1u) / tpw);
            void *ta[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &T, &xs, &ys, &rs, &gr, &tpw};
            launch(b, K_GEMV_Q8_TS, tot >= 253u && tot <= 256u ? 257u : tot, ta);
          } else {
            launch(b, K_GEMV_Q8_T, gemv_groups(rows), args);
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        static int q8_bw_t1 = -1;
        if (q8_bw_t1 < 0) q8_bw_t1 = getenv("IE_INK_Q8_BW_T1") ? atoi(getenv("IE_INK_Q8_BW_T1")) : 1;
        if (b->k[K_INK_GEMV_Q8_NB2] && mk_ok_k(K_INK_GEMV_Q8_NB2) && rows > 0u && nb == 2u) {
          launch(b, K_INK_GEMV_Q8_NB2, (rows + 63u) / 64u, args);
        } else if (b->k[K_INK_GEMV_Q8_SMALL] && mk_ok_k(K_INK_GEMV_Q8_SMALL) && rows > 0u && rows <= 64u && nb >= 32u) {
          launch(b, K_INK_GEMV_Q8_SMALL, rows, args);
        } else if (b->ink_q8_wave && b->k[K_INK_GEMV_Q8_WAVE_HT_R13] && b->ink_q8p_op && b->ink_q8p_op[i] &&
                   !mk.rec && !NW && rows >= 128u && rows <= 8192u && nb >= 8u && (nb & 7u) == 0u) {
          void *q8p = b->ink_q8p_op[i];
          u32 one = 1u, z0 = 0u;
          void *wa[] = {&q8p, &A, &B, &rows, &nb, &bias, &R, &one, &z0, &z0, &z0};
          const u32 gr = (rows + 31u) / 32u;
          launch(b, K_INK_GEMV_Q8_WAVE_HT_R13, gr >= 253u && gr <= 256u ? 257u : gr, wa);
        } else if (b->k[K_INK_GEMV_Q8_HT_R10] && !mk.rec && !NW && m->arch == ARCH_INKLING2 &&
                   o->layer >= (int)m->loop_start && o->layer < (int)m->loop_end &&
                   rows >= 128u && rows <= 8192u && nb >= 8u && (nb & 7u) == 0u) {
          u32 one = 1u, z0 = 0u;
          void *ba[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &one, &z0, &z0, &z0};
          const u32 gr = (rows + 31u) / 32u;
          launch(b, K_INK_GEMV_Q8_HT_R10, gr >= 253u && gr <= 256u ? 257u : gr, ba);
        } else if (q8_bw_t1 && b->k[K_INK_GEMV_Q8_BW_R7] && !mk.rec && !NW &&
                   rows >= 128u && rows <= 8192u && nb >= 8u && (nb & 7u) == 0u) {
          u32 one = 1u, z0 = 0u;
          void *ba[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &one, &z0, &z0, &z0};
          const u32 gr = (rows + 31u) / 32u;
          launch(b, K_INK_GEMV_Q8_BW_R7, gr >= 253u && gr <= 256u ? 257u : gr, ba);
        } else if (b->k[K_INK_GEMV_Q8_MED_R2] && mk_ok_k(K_INK_GEMV_Q8_MED_R2) && rows >= 128u && rows <= 8192u && nb >= 32u && (nb & 7u) == 0u) {
          launch(b, K_INK_GEMV_Q8_MED_R2, (rows + 31u) / 32u, args);
        } else {
          launch(b, K_GEMV_Q8, gemv_groups(rows), args);
        }
        break;
      }
      case OP_GEMV_F32: {
        u32 rows = o->w->rows, cols = o->w->cols;
        static int gmin = -1, wave32 = -1;
        if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
        if (wave32 < 0) {
          const char *e = getenv("IE_LORA_WAVE32");
          wave32 = e && !strcmp(e, "1");
        }
        /* With 32 columns the usual workgroup reduction has seven empty
         * waves. The wave kernel uses the same 32-lane reduction. */
        const int narrow = wave32 && cols == 32u && !NW && (T == 1 || (int)T < gmin);
        if (T > 1 || narrow) { /* all tokens in one launch (grid y) */
          if (NW) ie_die("a GEMV with a fused norm (IE_NORM_FUSE) cannot do several tokens");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride, rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
          void *ta[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs};
          static int fs = -1; /* IE_GEMM_F32_S=0: off */
          if (fs < 0) fs = !(getenv("IE_GEMM_F32_S") && getenv("IE_GEMM_F32_S")[0] == '0');
          if (!narrow && (int)T >= gmin && fs && rows <= 1024u) { /* small matrix: 8 rows x 8 tokens per workgroup */
            if (wave32 && b->k[K_SALUKI_LORA_B_R11] && !mk.rec &&
                cols == 32u && rows == 1024u && R && !bias && (((uintptr_t)w0) & 15u) == 0u) {
              unsigned gx = (rows + 31u) / 32u;
              if (gx >= 253u && gx <= 256u) gx = 257u;
              u32 t_tile = 32u;
              void *la[] = {&w0, &A, &B, &R, &rows, &T, &xs, &ys, &rs, &t_tile};
              launch_t(b, K_SALUKI_LORA_B_R11, gx, (T + t_tile - 1u) / t_tile, la);
            } else if (wave32 && b->k[K_SALUKI_LORA_B_T32] && b->k[K_SALUKI_LORA_A_T4] && !mk.rec &&
                cols == 32u && rows == 1024u && R && !bias) {
              unsigned gx = (rows + 31u) / 32u;
              if (gx >= 253u && gx <= 256u) gx = 257u;
              void *la[] = {&w0, &A, &B, &R, &rows, &T, &xs, &ys, &rs};
              launch_t(b, K_SALUKI_LORA_B_T32, gx, (T + 31u) / 32u, la);
            } else if (b->k[K_SALUKI_LORA_A_T1] && !mk.rec && rows == 32u && T <= 96u &&
                       cols >= 1024u && (cols % 1024u) == 0u && !bias && !R &&
                       (xs & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &xs, &ys, &TT};
              launch(b, K_SALUKI_LORA_A_T1, T >= 253u && T <= 256u ? 257u : T, sa);
            } else if (b->k[K_SALUKI_LORA_A_T4] && !mk.rec && rows == 32u &&
                       cols >= 256u && (cols % 256u) == 0u && !bias && !R &&
                       (xs & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              unsigned gx = (T + 3u) / 4u;
              if (gx >= 253u && gx <= 256u) gx = 257u;
              u32 TT = T;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &xs, &ys, &TT};
              launch(b, K_SALUKI_LORA_A_T4, gx, sa);
            } else if (ink_router_r13_mode() > 0 && !mk.rec && rows > 0u && cols >= 16u && (cols & 15u) == 0u &&
                       ((ink_router_r13_mode() == 1 && b->k[K_INK_GEMM_F32_ROUTER_BF16_R13]) ||
                        (ink_router_r13_mode() == 2 && b->k[K_INK_GEMM_F32_ROUTER_EXACT_R13])) &&
                       (xs & 15u) == 0u && (((uintptr_t)w0) & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T, K0 = 0u, ost0 = 0u;
              float sc0 = 0.0f;
              void *nul = NULL;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT, &K0, &nul, &sc0, &nul, &ost0, &nul};
              const int kr = (ink_router_r13_mode() == 1) ? K_INK_GEMM_F32_ROUTER_BF16_R13 : K_INK_GEMM_F32_ROUTER_EXACT_R13;
              launch_t(b, kr, (rows + 31u) / 32u, (T + 31u) / 32u, sa);
            } else if (b->k[K_INK_GEMM_F32_ROUTER_BF16_R10] && !mk.rec && rows > 0u && cols >= 16u && (cols & 15u) == 0u &&
                       (xs & 15u) == 0u && (((uintptr_t)w0) & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T, K0 = 0u, ost0 = 0u;
              float sc0 = 0.0f;
              void *nul = NULL;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT, &K0, &nul, &sc0, &nul, &ost0, &nul};
              launch_t(b, K_INK_GEMM_F32_ROUTER_BF16_R10, (rows + 31u) / 32u, (T + 15u) / 16u, sa);
            } else if (b->k[K_INK_ROUTER_ROUTE_PF_R7] && !mk.rec && rows > 0u && cols > 0u && (cols & 3u) == 0u &&
                       (xs & 15u) == 0u && (((uintptr_t)w0) & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T, K0 = 0u, ost0 = 0u;
              float sc0 = 0.0f;
              void *nul = NULL;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT, &K0, &nul, &sc0, &nul, &ost0, &nul};
              launch_t(b, K_INK_ROUTER_ROUTE_PF_R7, (rows + 31u) / 32u, (T + 63u) / 64u, sa);
            } else if (b->k[K_INK_GEMM_F32_ROUTER_R3] && !mk.rec && rows > 0u && cols > 0u && (cols & 3u) == 0u &&
                       (xs & 15u) == 0u && (((uintptr_t)w0) & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT};
              launch_t(b, K_INK_GEMM_F32_ROUTER_R3, (rows + 31u) / 32u, (T + 31u) / 32u, sa);
            } else if (b->k[K_INK_GEMM_F32_ROUTER_R2] && !mk.rec && rows > 0u && cols > 0u && (cols & 3u) == 0u &&
                       (xs & 15u) == 0u && (((uintptr_t)w0) & 15u) == 0u && (((uintptr_t)A) & 15u) == 0u) {
              u32 TT = T;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT};
              launch_t(b, K_INK_GEMM_F32_ROUTER_R2, (rows + 31u) / 32u, (T + 63u) / 64u, sa);
            } else {
              u32 TT = T;
              void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT};
              launch(b, K_GEMM_F32_S, ((rows + 7u) / 8u) * ((T + 7u) / 8u), sa);
            }
          } else if (wave32 && b->k[K_SALUKI_LORA_B_R11] && !mk.rec && cols == 32u &&
                     (rows >= 5120u || (rows == 1024u && (int)T < gmin)) && T >= 3u && R && !bias &&
                     (((uintptr_t)w0) & 15u) == 0u) {
            unsigned gx = (rows + 31u) / 32u;
            if (gx >= 253u && gx <= 256u) gx = 257u;
            u32 t_tile = rows >= 12288u ? 256u : (rows >= 5120u ? 128u : 32u);
            void *la[] = {&w0, &A, &B, &R, &rows, &T, &xs, &ys, &rs, &t_tile};
            launch_t(b, K_SALUKI_LORA_B_R11, gx, (T + t_tile - 1u) / t_tile, la);
          } else if (wave32 && b->k[K_SALUKI_LORA_B_T32] && !mk.rec && cols == 32u &&
                     (rows >= 5120u || (rows == 1024u && (int)T < gmin)) && T >= 3u && R && !bias) {
            unsigned gx = (rows + 31u) / 32u;
            if (gx >= 253u && gx <= 256u) gx = 257u;
            void *la[] = {&w0, &A, &B, &R, &rows, &T, &xs, &ys, &rs};
            launch_t(b, K_SALUKI_LORA_B_T32, gx, (T + 31u) / 32u, la);
          } else if (wave32 && b->k[K_SALUKI_LORA_B] && !mk.rec && cols == 32u && rows >= 5120u && T >= 3u && R && !bias) {
            void *la[] = {&w0, &A, &B, &R, &rows, &T, &xs, &ys, &rs};
            launch_t(b, K_SALUKI_LORA_B, gemv_groups(rows), (T + 3u) / 4u, la);
          } else if (narrow || (int)T >= gmin) launch_t(b, K_GEMV_F32_TW, gemv_groups(rows), T, ta); /* one row per wave */
          else if (b->k[K_SALUKI_LORA_A_V4] && !mk.rec && rows == 32u && !bias && !R && T >= 2u) {
            u32 TT = T;
            void *va[] = {&w0, &A, &B, &rows, &cols, &xs, &ys, &TT};
            launch_t(b, K_SALUKI_LORA_A_V4, rows, (T + 3u) / 4u, va);
          } else if (b->k[K_INK_GEMV_F32_ROUTER_VER_R4] && mk_ok_k(K_INK_GEMV_F32_ROUTER_VER_R4) && T >= 2u && T <= 16u && rows > 0u && cols > 0u) {
            u32 TT = T;
            void *sa[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &xs, &ys, &rs, &TT};
            launch_t(b, K_INK_GEMV_F32_ROUTER_VER_R4, (rows + 3u) / 4u, 1u, sa);
          } else launch_t(b, K_GEMV_F32_T, rows >= 253u && rows <= 256u ? 257u : rows, T, ta); /* one row per workgroup */
          break;
        }
        void *args[] = {&w0, &A, &B, &rows, &cols, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, K_GEMV_F32, rows >= 253u && rows <= 256u ? 257u : rows, args); /* one row per workgroup */
        break;
      }
      case OP_GEMV_Q5K:
      case OP_GEMV_IQ4XS: {
        u32 rows = o->w->rows, nb = o->w->nb;
        static int iq4_kxmin = -1;
        if (iq4_kxmin < 0) iq4_kxmin = getenv("IE_IQ4_KX_MIN") ? atoi(getenv("IE_IQ4_KX_MIN")) : 17;
        if (T > 1u && o->kind == OP_GEMV_IQ4XS && b->m->arch != ARCH_FLINT &&
            (bias != NULL || (int)T < iq4_kxmin || !(gx_wmma(b, T, nb, (u32)o->w->kind) && !getenv("IE_GEMM_KX_NOD")))) {
          /* verify / short prefill: ie_gemv_iq4xsq8_tr / _tr8 / _tr16, the weights read once in one pass up to 16 tokens */
          if (NW) ie_die("IQ4_XS GEMV of several tokens: no fused norm");
          u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride, rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
          const int use_tr16 = T >= 10u && T <= 16u && b->has_iq4tr16 && iq4_tr8_on() && !mk.rec;
          const u32 tmax = use_tr16 ? 16u : (tr_tmax() == 8u && T == TR8_TMAX && b->has_iq4tr8 && iq4_tr8_on() && !mk.rec ? TR8_TMAX : tr_tmax());
          for (u32 t0 = 0; t0 < T;) {
            u32 TT = T - t0 < tmax ? T - t0 : tmax;
            void *At = (void *)((uint8_t *)A + (size_t)t0 * xs), *Bt = (void *)((uint8_t *)B + (size_t)t0 * ys);
            void *Rt = R ? (void *)((uint8_t *)R + (size_t)t0 * rs) : NULL;
            void *ta[] = {&w0, &w1, &At, &Bt, &rows, &nb, &TT, &bias, &Rt, &xs, &ys, &rs};
            if (TT >= 10u && TT <= 16u && b->has_iq4tr16 && iq4_tr8_on() && !mk.rec) {
              const u32 g16 = (rows + 15u) / 16u;
              launch(b, K_GEMV_IQ4XS_TR16, g16 >= 253u && g16 <= 256u ? 257u : g16, ta);
            } else if (TT >= 5u && TT <= TR8_TMAX && b->has_iq4tr8 && iq4_tr8_on() && !mk.rec) {
              const u32 g16 = (rows + 15u) / 16u;
              launch(b, K_GEMV_IQ4XS_TR8, g16 >= 253u && g16 <= 256u ? 257u : g16, ta); /* as gemv_groups */
            } else launch(b, K_GEMV_IQ4XS_TR, gemv_groups(rows), ta);
            t0 += TT;
          }
          break;
        }
        if (T > 1u) { /* all tokens: ie_gemm_kx (WMMA, GK_R x GK_T per workgroup) or ie_gexp_t */
          if (NW || bias) ie_die("Q5_K / IQ4_XS GEMV of several tokens: no fused norm, no bias");
          void *nul = NULL;
          u32 zero = 0u, one = 1u, kind = (u32)o->w->kind, xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride,
              rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
          void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &nul, &nul, &T, &zero, &zero, &xs, &ys, &one, &kind, &R, &rs};
          if (gx_wmma(b, T, nb, kind) && !getenv("IE_GEMM_KX_NOD")) launch_t(b, K_GEMM_KX, (rows + 127u) / 128u, (T + 63u) / 64u, args);
          else {
            if (nb > 128u) ie_die("Q5_K / IQ4_XS GEMV of several tokens: %u blocks per row (at most 128)", nb);
            launch(b, K_GEXP_T, (rows + 63u) / 64u, args); /* GXT_RB rows per workgroup */
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count};
        launch(b, o->kind == OP_GEMV_Q5K ? K_GEMV_Q5K : K_GEMV_IQ4XS, gemv_groups(rows), args);
        break;
      }
      case OP_GEMV_RAW: {
        /* raw GGUF IQ/K blocks: ie_gemv_raw, one row per wave; T > 1 uses
         * grid y (the token), the kernel reads the byte strides */
        u32 rows = o->w->rows, nb = o->w->nb, type = o->w->sub;
        u32 xs = g->bufs[o->a].stride, ys = g->bufs[o->b].stride;
        u32 rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
        if (T > 1u && NW) ie_die("MAT_RAWQ GEMV of several tokens: no fused norm");
        void *args[] = {&w1, &A, &B, &rows, &nb, &type, &bias, &R, &NW, &NY, &NQ, &eps, &b->gm_count, &xs, &ys, &rs};
        if (T > 1u && raw_gemm_ok(T, nb, type)) {
          /* prompt chunk: ie_gemm_rq_<type> / ie_gemm_rq32_<type>, a weight tile decoded once and multiplied with
           * IE_RQ_T (64) or IE_RQ32_T (32) tokens by the matrix cores (kernels/ie_gemm_raw.inc). */
          const buf *ba = &g->bufs[o->a], *bb = &g->bufs[o->b];
          if (!ba->stride || !bb->stride || T > g->T) ie_die("MAT_RAWQ GEMM: %u tokens, strides %u / %u, graph T %u", T, ba->stride, bb->stride, g->T);
          /* every token's Q8 row / output row lies inside its own part of the buffer (stride xs / ys bytes) */
          if ((size_t)o->aoff + 40u * nb > xs || xs % 16u || o->aoff % 16u || (size_t)T * xs > ba->size) ie_die("MAT_RAWQ GEMM: activation offset %u + %u blocks of 40 bytes in a stride of %u, %u tokens (buffer %u)", o->aoff, nb, xs, T, ba->size);
          if ((size_t)o->boff + 4u * rows > ys || ys % 4u || o->boff % 4u || (size_t)T * ys > bb->size) ie_die("MAT_RAWQ GEMM: output offset %u + %u rows in a stride of %u, %u tokens (buffer %u)", o->boff, rows, ys, T, bb->size);
          if (o->res >= 0 && (rs < 4u * rows || rs % 4u || (size_t)T * rs > g->bufs[o->res].size)) ie_die("MAT_RAWQ GEMM: residual stride %u for %u rows, %u tokens", rs, rows, T);
          const u32 nrt = (rows + IE_RQ_R - 1u) / IE_RQ_R, ntt = (T + IE_RQ_T - 1u) / IE_RQ_T;
          if (!rows || (uint64_t)nrt * ntt > 0x7fffffffull) ie_die("MAT_RAWQ GEMM: grid of %u x %u workgroups", nrt, ntt);
          void *ga[] = {&w1, &A, &B, &rows, &nb, &T, &bias, &R, &xs, &ys, &rs};
          /* IE_RAW_GEMM_I256 (default 0: exact per-32 Q8_0 scales via LDS-LUT pipelined ie_gemm_rq_* / ie_gemm_rq32_*;
           * 1: tokens requantized with one scale per 256 via ie_requant_sb + ie_gemm_ri_<type>). */
          static int i256 = -1;
          if (i256 < 0) i256 = getenv("IE_RAW_GEMM_I256") ? getenv("IE_RAW_GEMM_I256")[0] - '0' : 0;
          if (i256 > 0 && b->rq && (size_t)T * xs <= b->rq_bytes) {
            const u32 nri = (rows + IE_RI_R - 1u) / IE_RI_R, ntr = (T + IE_RI_T - 1u) / IE_RI_T;
            if ((uint64_t)nri * ntr > 0x7fffffffull) ie_die("MAT_RAWQ GEMM: grid of %u x %u workgroups", nri, ntr);
            void *Q = b->rq;
            void *ra[] = {&A, &Q, &nb, &xs, &xs};
            launch_t(b, K_REQUANT_SB, (nb / 8u + 7u) / 8u, T, ra);
            void *gi[] = {&w1, &Q, &B, &rows, &nb, &T, &bias, &R, &xs, &ys, &rs};
            if (i256 == 2) launch(b, K_GEMM_RAW_Q2K + (raw_kernel(type) - K_GEMV_RAW_Q2K), nrt * ntt, gi);
            else launch(b, K_GEMM_RAWI_Q2K + (raw_kernel(type) - K_GEMV_RAW_Q2K), nri * ntr, gi);
          } else if (b->has_rq32 && rq32_max() > 0 && (int)T <= rq32_max()) {
            const u32 nr32 = (rows + 63u) / 64u, nt32 = (T + IE_RQ32_T - 1u) / IE_RQ32_T;
            launch(b, K_GEMM_RAW32_Q2K + (raw_kernel(type) - K_GEMV_RAW_Q2K), nr32 * nt32, ga);
          } else {
            const int ridx = raw_kernel(type) - K_GEMV_RAW_Q2K;
            const u32 ntt128 = (T + 127u) / 128u;
            const u32 g128 = nrt * ntt128;
            const int k128 = (ridx >= 0 && ridx < 8)
                ? ((type == GGML_IQ2_XXS && b->k[K_SALUKI_RQ128_IQ2XXS_R11]) ? K_SALUKI_RQ128_IQ2XXS_R11
                   : (type == GGML_IQ2_XXS && b->k[K_SALUKI_RQ128_IQ2XXS_R10]) ? K_SALUKI_RQ128_IQ2XXS_R10
                   : (type == GGML_IQ2_XXS && b->k[K_SALUKI_RQ128_IQ2XXS_SB]) ? K_SALUKI_RQ128_IQ2XXS_SB
                   : (type == GGML_Q2_K && b->k[K_SALUKI_RQ128_Q2K_R10]) ? K_SALUKI_RQ128_Q2K_R10
                   : (type == GGML_Q2_K && b->k[K_SALUKI_RQ128_Q2K_PIPE]) ? K_SALUKI_RQ128_Q2K_PIPE
                   : (type == GGML_IQ1_S && b->k[K_SALUKI_RQ128_IQ1S_R10]) ? K_SALUKI_RQ128_IQ1S_R10
                   : (type == GGML_IQ2_S && b->k[K_SALUKI_RQ128_IQ2S_R11] && xs <= 0x01FFFFFFu) ? K_SALUKI_RQ128_IQ2S_R11
                   : (type == GGML_IQ2_S && b->k[K_SALUKI_RQ128_IQ2S_PIPE]) ? K_SALUKI_RQ128_IQ2S_PIPE
                   : (type == GGML_IQ3_S && b->k[K_SALUKI_RQ128_IQ3S_PIPE]) ? K_SALUKI_RQ128_IQ3S_PIPE
                   : (type == GGML_IQ2_XS && b->k[K_SALUKI_RQ128_IQ2XS_PIPE]) ? K_SALUKI_RQ128_IQ2XS_PIPE
                   : (type == GGML_IQ1_M && b->k[K_SALUKI_RQ128_IQ1M_PIPE]) ? K_SALUKI_RQ128_IQ1M_PIPE
                   : (type == GGML_IQ3_XXS && b->k[K_SALUKI_RQ128_IQ3XXS_PIPE]) ? K_SALUKI_RQ128_IQ3XXS_PIPE
                   : (b->k[K_SALUKI_RQ128_Q2K + ridx] ? K_SALUKI_RQ128_Q2K + ridx : -1))
                : -1;
            if (k128 >= 0 && T >= 193u && (((T - 1u) & 64u) != 0u) && g128 >= 80u) {
              launch(b, k128, g128 >= 253u && g128 <= 256u ? 257u : g128, ga);
            } else if (ridx >= 0 && ridx < 8 && b->k[K_SALUKI_RQ64_Q2K + ridx]) {
              const u32 g64 = nrt * ntt;
              launch(b, K_SALUKI_RQ64_Q2K + ridx, g64 >= 253u && g64 <= 256u ? 257u : g64, ga);
            } else {
              launch(b, K_GEMM_RAW_Q2K + ridx, nrt * ntt, ga);
            }
          }
          static int chk = -1;
          if (chk < 0) chk = getenv("IE_RAW_GEMM_CHECK") != NULL;
          if (chk) raw_gemm_check(b, w1, A, B, bias, R, rows, nb, T, xs, ys, rs, type);
          break;
        }
        if (T > 1u) {
          if (b->has_rqt16 && !mk.rec && rqt16_min() > 0 && T >= (u32)rqt16_min() && T <= 16u && nb >= 8u && (nb & 7u) == 0u) {
            void *ga[] = {&w1, &A, &B, &rows, &nb, &T, &bias, &R, &xs, &ys, &rs};
            launch(b, K_GEMM_RQ_T16_Q2K + (raw_kernel(type) - K_GEMV_RAW_Q2K), (rows + 127u) / 128u, ga);
            break;
          }
          /* prefill / verify: tr_tmax() tokens per weight-block read (or 10..16 in one coalesced _tr16 launch) */
          const int rt = raw_kernel_tr(type);
          unsigned gr = gemv_groups(rows);
          u32 t0 = 0;
          const int use_tr16 = T >= 10u && T <= 16u && b->has_tr16 && tr16_on() && !mk.rec;
          const u32 tmax = use_tr16 ? 16u : (tr_tmax() == 8u && T == TR8_TMAX && tr8_on() && !mk.rec ? TR8_TMAX : tr_tmax());
          while (t0 < T) {
            u32 TT = T - t0 < tmax ? T - t0 : tmax;
            void *At = (void *)((uint8_t *)A + (size_t)t0 * xs);
            void *Bt = (void *)((uint8_t *)B + (size_t)t0 * ys);
            void *Rt = R ? (void *)((uint8_t *)R + (size_t)t0 * rs) : NULL;
            void *ta[] = {&w1, &At, &Bt, &rows, &nb, &TT, &bias, &Rt, &NW, &NY, &NQ, &eps, &b->gm_count, &xs, &ys, &rs};
            if (TT >= 2u && TT <= 4u && tr4_on() && !mk.rec) launch(b, raw_kernel_tr4(type), tr4_groups(rows), ta);
            else if (TT >= 5u && TT <= TR8_TMAX && tr8_on() && !mk.rec) {
              const int saluki_shape = (rows == 5120u && nb == 17408u / 32u) ||
                                       ((rows == 17408u || rows == 10240u) && nb == 5120u / 32u);
              const int saluki_xxs_tr9 = (rows == 5120u && nb == 17408u / 32u) ||
                                         ((rows == 17408u || rows == 12288u) && nb == 5120u / 32u);
              const int saluki_xxs_tr9_p1 = (rows == 17408u || rows == 12288u || rows == 10240u) && nb == 5120u / 32u;
              const int saluki_xxs_r10 = (rows == 5120u && nb == 17408u / 32u) ||
                                         ((rows == 17408u || rows == 12288u || rows == 10240u) && nb == 5120u / 32u);
              if (b->k[K_SALUKI_IQ2XXS_R4_LDS] && type == GGML_IQ2_XXS && TT == 8u && saluki_xxs_r10)
                launch(b, K_SALUKI_IQ2XXS_R4_LDS, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XXS_TR9_R10] && type == GGML_IQ2_XXS && TT == 8u &&
                       rows == 5120u && nb == 17408u / 32u)
                launch(b, K_SALUKI_IQ2XXS_TR9_R10, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XXS_TR9_PIPE1] && type == GGML_IQ2_XXS && TT == 8u && saluki_xxs_tr9_p1)
                launch(b, K_SALUKI_IQ2XXS_TR9_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XXS_TR9] && type == GGML_IQ2_XXS && TT == 8u && saluki_xxs_tr9)
                launch(b, K_SALUKI_IQ2XXS_TR9, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XXS_TR8] && type == GGML_IQ2_XXS && TT == 8u && saluki_shape)
                launch(b, K_SALUKI_IQ2XXS_TR8, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2S_R4_LDS] && type == GGML_IQ2_S && TT == 8u && rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ2S_R4_LDS, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2S_TR8_PIPE1] && type == GGML_IQ2_S && TT == 8u && rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ2S_TR8_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2S_TR8] && type == GGML_IQ2_S && TT == 8u && rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ2S_TR8, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1S_TR9_R10] && type == GGML_IQ1_S && TT == 8u &&
                       rows == 5120u && nb == 544u)
                launch(b, K_SALUKI_IQ1S_TR9_R10, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1S_TR8_PIPE1] && type == GGML_IQ1_S && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ1S_TR8_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1S_TR8] && type == GGML_IQ1_S && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ1S_TR8, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1S_DOWN_TR8] && type == GGML_IQ1_S && TT == 8u &&
                       rows == 5120u && nb == 544u)
                launch(b, K_SALUKI_IQ1S_DOWN_TR8, rows / 32u, ta);
              else if (b->k[K_SALUKI_Q2K_TR9_R11] && type == GGML_Q2_K && TT == 8u &&
                       (rows == 17408u || rows == 12288u) && nb == 160u)
                launch(b, K_SALUKI_Q2K_TR9_R11, rows / 32u, ta);
              else if (b->k[K_SALUKI_Q2K_R4_LDS] && type == GGML_Q2_K && TT == 8u &&
                       (rows == 17408u || rows == 12288u) && nb == 160u)
                launch(b, K_SALUKI_Q2K_R4_LDS, rows / 32u, ta);
              else if (b->k[K_SALUKI_Q2K_TR8_R4_PIPE1] && type == GGML_Q2_K && TT == 8u &&
                       (rows == 17408u || rows == 12288u) && nb == 160u)
                launch(b, K_SALUKI_Q2K_TR8_R4_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_Q2K_TR8_R4] && type == GGML_Q2_K && TT == 8u &&
                       (rows == 17408u || rows == 12288u) && nb == 160u)
                launch(b, K_SALUKI_Q2K_TR8_R4, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XS_R4_LDS] && type == GGML_IQ2_XS && TT == 8u &&
                       (rows == 17408u || rows == 12288u || rows == 10240u) && nb == 160u)
                launch(b, K_SALUKI_IQ2XS_R4_LDS, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XS_TR9_PIPE1] && type == GGML_IQ2_XS && TT == 8u &&
                       (rows == 17408u || rows == 12288u || rows == 10240u) && nb == 160u)
                launch(b, K_SALUKI_IQ2XS_TR9_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ2XS_TR9] && type == GGML_IQ2_XS && TT == 8u &&
                       rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ2XS_TR9, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1M_TR9_R10] && type == GGML_IQ1_M && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ1M_TR9_R10, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1M_TR8_R4_PIPE1] && type == GGML_IQ1_M && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ1M_TR8_R4_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ1M_TR8_R4] && type == GGML_IQ1_M && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ1M_TR8_R4, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ3S_TR8_R4] && type == GGML_IQ3_S && TT == 8u &&
                       rows == 248320u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ3S_TR8_R4, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ3S_R4_LDS] && type == GGML_IQ3_S && TT == 8u &&
                       ((rows == 17408u && nb == 160u && !bias && !Rt) || (rows == 5120u && nb == 544u)))
                launch(b, K_SALUKI_IQ3S_R4_LDS, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ3S_TR8_R2_PIPE1] && type == GGML_IQ3_S && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ3S_TR8_R2_PIPE1, rows / 16u, ta);
              else if (b->k[K_SALUKI_IQ3S_TR8_R2] && type == GGML_IQ3_S && TT == 8u &&
                       rows == 17408u && nb == 160u && !bias && !Rt)
                launch(b, K_SALUKI_IQ3S_TR8_R2, rows / 16u, ta);
              else if (b->k[K_SALUKI_IQ3XXS_TR9_PIPE1] && type == GGML_IQ3_XXS && TT == 8u &&
                       rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ3XXS_TR9_PIPE1, rows / 32u, ta);
              else if (b->k[K_SALUKI_IQ3XXS_TR9] && type == GGML_IQ3_XXS && TT == 8u &&
                       rows == 17408u && nb == 160u)
                launch(b, K_SALUKI_IQ3XXS_TR9, rows / 32u, ta);
              else launch(b, raw_kernel_tr8(type), tr8_groups(rows, TT, type), ta);
            }
            else if (TT >= 10u && TT <= 16u && b->has_tr16 && tr16_on() && !mk.rec) launch(b, raw_kernel_tr16(type), tr16_groups(rows), ta);
            else launch(b, rt, gr, ta);
            t0 += TT;
          }
          break;
        }
        /* one row per wave, lanes over 32-weight sub-blocks: all 32 lanes are
         * busy at any row width, so no narrow-matrix variant is needed */
        launch(b, raw_kernel(type), gemv_groups(rows), args);
        break;
      }
      case OP_MOE_ROUTE: {
        u32 K = o->nh;
        float sc = m->escale;
        void *EB = b->d[i].w0; /* the router bias (o->v), or NULL */
        u32 ls = g->bufs[o->a].stride, ost = g->bufs[o->b].stride;
        void *args[] = {&A, &n, &K, &EB, &sc, &B, &ls, &ost};
        launch_t(b, K_MOE_ROUTE, 1, T, args);
        if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o, B, ost, T);
        if (T > 1u) { /* the pairs by expert for ie_gexp_t */
          u32 ne = m->n_exp;
          if (T * K > IE_MS_MAXP || ne > 1024u) ie_die("flint chunk: %u pairs (at most %u), %u experts (at most 1024)", T * K, IE_MS_MAXP, ne);
          const u32 slot_max = ink_moe_slot_max(b);
          const int skip_sort = T >= 2u && T <= 16u && T <= slot_max && b->ink_moe_all_slot && !b->ink_iq3_flute && !b->ink_iq4_wave && !mk.rec &&
                                b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && b->k[K_INK_GEXP_IQ4NL_SLOT_R6];
          const u32 mp_a = T * K, mp_b = ne + (T * K) / 4u;
          const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
          if (skip_sort) {
            /* direct per-slot R6 MoE kernels read route directly without sort */
          } else if (T >= 2u && T <= 16u && !mk.rec && !b->ink_iq3_flute && !b->ink_iq4_wave && b->k[K_INK_MOE_SORT_ADAP_R8] &&
                     ink_moe_adap_mode() == 1 && b->ms_packs1 && b->ms_npacks1 && b->ms_packsM && b->ms_npacksM &&
                     ne <= 256u && T * K <= 4096u && max_packs <= 512u) {
            void *sa[] = {&B, &ost, &T, &K, &ne, &b->ms_offs, &b->ms_list,
                          &b->ms_packs1, &b->ms_npacks1, &b->ms_packsM, &b->ms_npacksM};
            launch(b, K_INK_MOE_SORT_ADAP_R8, 1, sa);
          } else if (T >= 2u && T <= 16u && b->k[K_INK_MOE_SORT_COMPACT_R6] && mk_ok_k(K_INK_MOE_SORT_COMPACT_R6) &&
                     b->ms_packs && b->ms_npacks && ne <= 256u && T * K <= 4096u && max_packs <= 160u) {
            void *sa[] = {&B, &ost, &T, &K, &ne, &b->ms_offs, &b->ms_list, &b->ms_packs, &b->ms_npacks};
            launch(b, K_INK_MOE_SORT_COMPACT_R6, 1, sa);
          } else if (T >= 17u && !mk.rec && b->k[K_INK_MOE_PF_WORKLIST_R7] &&
                     b->ms_packs && b->ms_npacks && ne > 0u && ne <= 256u && T * K <= 8192u &&
                     (T * K < ne + (T * K) / 64u ? T * K : ne + (T * K) / 64u) <= 512u) {
            void *sa[] = {&B, &ost, &T, &K, &ne, &b->ms_offs, &b->ms_list, &b->ms_packs, &b->ms_npacks};
            launch(b, K_INK_MOE_PF_WORKLIST_R7, 1, sa);
          } else {
            void *sa[] = {&B, &ost, &T, &K, &ne, &b->ms_offs, &b->ms_list};
            launch(b, (b->k[K_INK_MOE_SORT] && mk_ok_k(K_INK_MOE_SORT) && T * K <= (mk.rec ? 512u : 8192u) && ne <= (mk.rec ? 256u : 1024u)) ? K_INK_MOE_SORT : K_MOE_SORT, 1, sa);
          }
        }
        break;
      }
      case OP_GEMV_EXP: {
        const mat *w = o->w;
        if (w->kind == MAT_RAWQ) {
          if (b->ink_iq3_flute && w->sub == 18u)
            ie_die("OP_GEMV_EXP: FLUTE IQ3_XXS repacked weights reached AoS fallback (T=%u)", T);
          u32 rows = w->rows, nb = w->nb, as = o->astr, bs = o->bstr, type = w->sub, q_bytes = (u32)ie_rawq_bytes(w);
          if (T > 1u) {
            if (g->bufs[o->b].rows && T > g->bufs[o->b].rows)
              ie_die("OP_GEMV_EXP: exp_gu capped to %u rows (T=%u) but fused IQ3+SITU R6 did not run", g->bufs[o->b].rows, T);
            const u32 K = o->nh, at = g->bufs[o->a].stride, bt = g->bufs[o->b].stride;
            if (bt != K * bs || (as && at != K * as)) ie_die("raw expert GEMV of a chunk: token strides %u, %u (slots %u, %u)", at, bt, as, bs);
            u32 xs = as ? as : at, xdiv = as ? 1u : K, zero = 0u;
            void *nul = NULL;
            static int rq_exp_min = -1;
            if (rq_exp_min < 0) rq_exp_min = getenv("IE_GEMM_RQ_EXP_MIN") ? atoi(getenv("IE_GEMM_RQ_EXP_MIN")) : 32;
            const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
            const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
            if (type == 18u /* GGML_IQ3_XXS */ && (int)T >= rq_exp_min && rows % 32u == 0u && nb >= 8u && (nb & 7u) == 0u &&
                !getenv("IE_GEMM_RQ_EXP_NO")) {
              void *ta[] = {&w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_offs, &zero, &q_bytes, &xs, &bs, &xdiv, &nul, &zero};
              const int kk = (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_R3] && !mk.rec && rows > 0u)
                                 ? K_INK_GEMM_RQ_EXP_IQ3XXS_R3
                                 : (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_R2] && !mk.rec && rows > 0u)
                                       ? K_INK_GEMM_RQ_EXP_IQ3XXS_R2
                                       : (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS] && !mk.rec && rows > 0u) ? K_INK_GEMM_RQ_EXP_IQ3XXS
                                                                                                  : K_GEMM_RQ_EXP_IQ3XXS;
              launch_t(b, kk, (rows + 127u) / 128u, m->n_exp, ta);
            } else if (T >= 2u && T <= 16u && T <= ink_moe_slot_max(b) &&
                       b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && mk_ok_k(K_INK_GEXP_RAW_IQ3XXS_SLOT_R6) &&
                       type == 18u && rows > 0u && nb >= 8u && (nb & 7u) == 0u) {
              u32 rst = g->bufs[o->c].stride, KK = K;
              void *ta[] = {&w1, &A, &B, &rows, &nb, &C, &rst, &KK, &q_bytes, &xs, &bs, &xdiv, &nul, &zero};
              launch_t(b, K_INK_GEXP_RAW_IQ3XXS_SLOT_R6, (rows + 31u) / 32u, T * K, ta);
            } else if (T >= 2u && T <= 16u &&
                       b->k[K_INK_GEXP_RAW_IQ3XXS_COMPACT_R6] && mk_ok_k(K_INK_GEXP_RAW_IQ3XXS_COMPACT_R6) &&
                       b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_packs && b->ms_npacks &&
                       type == 18u && rows > 0u && nb >= 8u && (nb & 7u) == 0u &&
                       m->n_exp <= 256u && T * K <= 4096u && max_packs <= 160u) {
              void *ta[] = {&w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &q_bytes, &xs, &bs, &xdiv, &nul, &zero};
              launch_t(b, K_INK_GEXP_RAW_IQ3XXS_COMPACT_R6, (rows + 31u) / 32u, max_packs, ta);
            } else if (b->k[K_INK_GEXP_RAW_IQ3XXS_VER_R4] && mk_ok_k(K_INK_GEXP_RAW_IQ3XXS_VER_R4) && T >= 2u && T <= 16u &&
                       type == 18u && rows > 0u && nb >= 8u && (nb & 7u) == 0u) {
              void *ta[] = {&w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_offs, &zero, &q_bytes, &xs, &bs, &xdiv, &nul, &zero};
              launch_t(b, K_INK_GEXP_RAW_IQ3XXS_VER_R4, (rows + 31u) / 32u, m->n_exp, ta);
            } else {
              void *ta[] = {&w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_offs, &zero, &q_bytes, &xs, &bs, &xdiv, &type, &nul, &zero};
              launch_t(b, K_GEXP_RAW_T, (rows + 15u) / 16u, m->n_exp, ta);
            }
          } else {
            void *args[] = {&w1, &A, &B, &rows, &nb, &C, &q_bytes, &as, &bs, &type};
            const int kg = (type == 18u && rows > 0u && nb >= 8u && (nb & 7u) == 0u)
                               ? ((b->k[K_INK_GEXP_IQ3XXS_T1_NT_R10] && !mk.rec)
                                      ? K_INK_GEXP_IQ3XXS_T1_NT_R10
                                      : (b->k[K_INK_GEXP_RAW_IQ3XXS_R3] && mk_ok_k(K_INK_GEXP_RAW_IQ3XXS_R3))
                                            ? K_INK_GEXP_RAW_IQ3XXS_R3
                                            : (b->k[K_INK_GEXP_RAW_IQ3XXS] && mk_ok_k(K_INK_GEXP_RAW_IQ3XXS))
                                                  ? K_INK_GEXP_RAW_IQ3XXS
                                                  : -1)
                               : -1;
            if (kg >= 0) {
              launch_t(b, kg, (rows + 31u) / 32u, o->nh, args);
            } else {
              launch_t(b, K_GEXP_RAW, gemv_groups(rows), o->nh, args);
            }
          }
          break;
        }
        if (w->kind != MAT_Q4 && w->kind != MAT_Q8 && w->kind != MAT_Q4K && w->kind != MAT_Q6K &&
            w->kind != MAT_Q5K && w->kind != MAT_IQ4XS && w->kind != MAT_IQ4NL)
          ie_die("expert GEMV: kind %d has no GPU kernel", w->kind);
        u32 rows = w->rows, nb = w->nb, as = o->astr, bs = o->bstr, kind = (u32)w->kind;
        u32 qwn = (u32)mat_qw_words(w->kind, w->rows, w->cols), qsn = (u32)mat_qs_n(w->kind, w->rows, w->cols);
        /* IE_GEXP_TWO=1: the gate/up experts (nb 64) two rows per wave too. Off by
         * default: measured slower (flint UD-Q4_K_XL: 1.45 vs 1.26 ms per token in ie_gexp) */
        static int two_env = -1;
        if (two_env < 0) two_env = getenv("IE_GEXP_TWO") && getenv("IE_GEXP_TWO")[0] == '1';
        u32 two_off = !two_env;
        if (T > 1u) { /* a prompt chunk: by expert (ie_moe_sort in OP_MOE_ROUTE), ie_gexp_t */
          const u32 K = o->nh, at = g->bufs[o->a].stride, bt = g->bufs[o->b].stride;
          if (bt != K * bs || (as && at != K * as)) ie_die("expert GEMV of a chunk: token strides %u, %u (slots %u, %u)", at, bt, as, bs);
          u32 xs = as ? as : at, xdiv = as ? 1u : K, zero = 0u;
          void *nul = NULL;
          void *ta[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_offs, &zero, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
          if (b->ink_iq4_wave && kind == (u32)MAT_IQ4NL) {
            const int kw_pf = b->k[K_INK_GEMM_IQ4NL_WAVE_M64_R17] ? K_INK_GEMM_IQ4NL_WAVE_M64_R17 : K_INK_GEMM_IQ4NL_WAVE_EXPMAJ_R13;
            if (gx_wmma(b, T, nb, kind) && !getenv("IE_GEMM_KX_NOE") && !mk.rec &&
                b->k[kw_pf] && nb > 0u && (nb & 3u) == 0u) {
              launch_t(b, kw_pf, (rows + 127u) / 128u, m->n_exp, ta);
            } else if (T >= 2u && T <= 16u && !mk.rec && b->k[K_INK_GEXP_IQ4NL_WAVE_COMPACT_R13] &&
                       b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_packs && b->ms_npacks &&
                       rows > 0u && nb > 0u && m->n_exp <= 256u && T * K <= 4096u &&
                       (T * K < m->n_exp + (T * K) / 4u ? T * K : m->n_exp + (T * K) / 4u) <= 160u) {
              const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
              const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
              void *ca[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
              launch_t(b, K_INK_GEXP_IQ4NL_WAVE_COMPACT_R13, (rows + 31u) / 32u, max_packs, ca);
            } else {
              ie_die("OP_GEMV_EXP: wave-repacked IQ4_NL reached AoS fallback (T=%u)", T);
            }
            break;
          }
          if (gx_wmma(b, T, nb, kind) && !getenv("IE_GEMM_KX_NOE")) {
            const u32 mt_a = T * K, mt_b = m->n_exp + (T * K) / 64u;
            const u32 max_tiles = mt_a < mt_b ? mt_a : mt_b;
            if (b->k[K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10] && (ink_fp8_mode() & 2) && !mk.rec &&
                kind == (u32)MAT_IQ4NL && nb >= 4u && (nb & 3u) == 0u) {
              launch_t(b, K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10, (rows + 127u) / 128u, m->n_exp, ta);
            } else if (b->k[K_INK_GEMM_IQ4NL_EXPMAJ_R10] && !mk.rec && kind == (u32)MAT_IQ4NL && nb > 0u && (nb & 3u) == 0u) {
              launch_t(b, K_INK_GEMM_IQ4NL_EXPMAJ_R10, (rows + 127u) / 128u, m->n_exp, ta);
            } else if ((b->k[K_INK_GEMM_IQ4NL_EXP_R9] || b->k[K_INK_GEMM_IQ4NL_EXP_R7]) && b->k[K_INK_MOE_PF_WORKLIST_R7] && !mk.rec &&
                kind == (u32)MAT_IQ4NL && nb > 0u && (nb & 3u) == 0u &&
                b->ms_packs && b->ms_npacks && m->n_exp <= 256u && T * K <= 8192u && max_tiles <= 512u) {
              void *t7[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
              const int ki4 = b->k[K_INK_GEMM_IQ4NL_EXP_R9] ? K_INK_GEMM_IQ4NL_EXP_R9 : K_INK_GEMM_IQ4NL_EXP_R7;
              launch_t(b, ki4, (rows + 127u) / 128u, max_tiles, t7);
            } else if (b->k[K_INK_GEMM_IQ4NL_EXP_R2] && !mk.rec && kind == (u32)MAT_IQ4NL && nb > 0u && (nb & 3u) == 0u) {
              launch_t(b, K_INK_GEMM_IQ4NL_EXP_R2, (rows + 127u) / 128u, m->n_exp, ta);
            } else if (b->k[K_INK_GEMM_IQ4NL_EXP] && !mk.rec && kind == (u32)MAT_IQ4NL && nb > 0u && (nb & 3u) == 0u) {
              launch_t(b, K_INK_GEMM_IQ4NL_EXP, (rows + 127u) / 128u, m->n_exp, ta);
            } else {
              launch_t(b, K_GEMM_KX, (rows + 127u) / 128u, m->n_exp, ta); /* WMMA, GK_R rows per workgroup */
            }
            if (getenv("IE_KX_CHECK")) { /* debug: against ie_gexp_t (into a copy), the worst pair and row */
              const size_t need = (size_t)T * K * bs;
              float *y1 = malloc(need), *y2 = malloc(need);
              void *dev;
              HIP(H.Malloc(&dev, need));
              HIP(H.Memcpy(dev, B, need, hipMemcpyDeviceToDevice));
              void *t2[] = {&w0, &w1, &A, &dev, &rows, &nb, &b->ms_list, &b->ms_offs, &zero, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
              HIP(H.Memcpy(y1, B, need, hipMemcpyDeviceToHost));
              launch_t(b, K_GEXP_T, (rows + 63u) / 64u, m->n_exp, t2);
              HIP(H.Memcpy(y2, dev, need, hipMemcpyDeviceToHost));
              double mx = 0, d = 0;
              size_t wi = 0;
              int nn = 0;
              for (size_t p = 0; p < (size_t)T * K; p++)
                for (u32 r = 0; r < rows; r++) {
                  const double u = y1[p * (bs / 4) + r], v = y2[p * (bs / 4) + r];
                  if (u != u) nn++;
                  if (fabs(v) > mx) mx = fabs(v);
                  if (!(fabs(u - v) <= d)) d = fabs(u - v), wi = p * 100000 + r;
                }
              fprintf(stderr, "kx check layer %d %ux%u kind %u: max |kx - gexp_t| %.3e of %.3e (pair %zu row %zu), %d nan\n", o->layer, rows, w->cols,
                      kind, d, mx, wi / 100000, wi % 100000, nn);
              H.Free(dev), free(y1), free(y2);
            }
          }
          else if (T >= 2u && T <= 16u && T <= ink_moe_slot_max(b) &&
                   b->k[K_INK_GEXP_IQ4NL_SLOT_R6] && mk_ok_k(K_INK_GEXP_IQ4NL_SLOT_R6) &&
                   kind == (u32)MAT_IQ4NL && rows > 0u && nb > 0u) {
            u32 rst = g->bufs[o->c].stride, KK = K;
            void *sa[] = {&w0, &w1, &A, &B, &rows, &nb, &C, &rst, &KK, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
            launch_t(b, K_INK_GEXP_IQ4NL_SLOT_R6, (rows + 31u) / 32u, T * K, sa);
          } else if (T >= 2u && T <= 16u && !mk.rec &&
                     b->k[K_INK_GEXP_IQ4NL_NJ1_R8] && b->k[K_INK_GEXP_IQ4NL_NJM_R8] &&
                     ((ink_moe_adap_mode() >= 1 && b->k[K_INK_MOE_SORT_ADAP_R8] && b->ms_packs1 && b->ms_npacks1 && b->ms_packsM && b->ms_npacksM) ||
                      (ink_moe_adap_mode() == 0 && b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_packs && b->ms_npacks)) &&
                     kind == (u32)MAT_IQ4NL && rows > 0u && nb > 0u &&
                     m->n_exp <= 256u && T * K <= 4096u &&
                     (T * K < m->n_exp + (T * K) / 4u ? T * K : m->n_exp + (T * K) / 4u) <= 160u) {
            const int sep = (ink_moe_adap_mode() >= 1 && b->k[K_INK_MOE_SORT_ADAP_R8]);
            const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
            const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
            const u32 mp1 = sep ? (T * K < m->n_exp ? T * K : m->n_exp) : max_packs;
            const u32 mpM = sep ? ((T * K) / 2u < max_packs ? (T * K) / 2u : max_packs) : max_packs;
            void *p1 = sep ? b->ms_packs1 : b->ms_packs, *np1 = sep ? b->ms_npacks1 : b->ms_npacks;
            void *pM = sep ? b->ms_packsM : b->ms_packs, *npM = sep ? b->ms_npacksM : b->ms_npacks;
            void *ca1[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &p1, &np1, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
            void *caM[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &pM, &npM, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
            if (mp1) launch_t(b, K_INK_GEXP_IQ4NL_NJ1_R8, (rows + 31u) / 32u, mp1, ca1);
            if (mpM) launch_t(b, K_INK_GEXP_IQ4NL_NJM_R8, (rows + 31u) / 32u, mpM, caM);
          } else if (T >= 2u && T <= 16u &&
                     (b->k[K_INK_GEXP_IQ4NL_BW_COMPACT_R7] || (b->k[K_INK_GEXP_IQ4NL_COMPACT_R6] && mk_ok_k(K_INK_GEXP_IQ4NL_COMPACT_R6))) &&
                     b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_packs && b->ms_npacks &&
                     kind == (u32)MAT_IQ4NL && rows > 0u && nb > 0u &&
                     m->n_exp <= 256u && T * K <= 4096u &&
                     (T * K < m->n_exp + (T * K) / 4u ? T * K : m->n_exp + (T * K) / 4u) <= 160u) {
            const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
            const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
            void *ca[] = {&w0, &w1, &A, &B, &rows, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &qwn, &qsn, &xs, &bs, &xdiv, &kind, &nul, &zero};
            const int kc4 = (b->k[K_INK_GEXP_IQ4NL_BW_COMPACT_R7] && !mk.rec) ? K_INK_GEXP_IQ4NL_BW_COMPACT_R7 : K_INK_GEXP_IQ4NL_COMPACT_R6;
            launch_t(b, kc4, (rows + 31u) / 32u, max_packs, ca);
          } else if (b->k[K_INK_GEXP_IQ4NL_VER_R4] && mk_ok_k(K_INK_GEXP_IQ4NL_VER_R4) && T >= 2u && T <= 16u &&
                     kind == (u32)MAT_IQ4NL && rows > 0u && nb > 0u) {
            launch_t(b, K_INK_GEXP_IQ4NL_VER_R4, (rows + 31u) / 32u, m->n_exp, ta);
          } else {
            if (nb > 128u) ie_die("expert GEMV of a chunk: %u blocks per row (at most 128)", nb);
            launch_t(b, K_GEXP_T, (rows + 63u) / 64u, m->n_exp, ta); /* GXT_RB rows per workgroup */
          }
          break;
        }
        void *args[] = {&w0, &w1, &A, &B, &rows, &nb, &C, &qwn, &qsn, &as, &bs, &kind, &two_off};
        if (b->ink_iq4_wave && kind == (u32)MAT_IQ4NL) {
          if (!b->k[K_INK_GEXP_IQ4NL_WAVE_T1_R13] || mk.rec)
            ie_die("OP_GEMV_EXP: wave-repacked IQ4_NL reached T=1 AoS fallback");
          launch_t(b, K_INK_GEXP_IQ4NL_WAVE_T1_R13, (rows + 31u) / 32u, o->nh, args);
          break;
        }
        const int kg4 = (kind == (u32)MAT_IQ4NL)
                            ? ((b->k[K_INK_GEXP_IQ4NL_T1_NT_R10] && !mk.rec)
                                   ? K_INK_GEXP_IQ4NL_T1_NT_R10
                                   : (b->k[K_INK_GEXP_IQ4NL_BW_T1_R7] && !mk.rec)
                                         ? K_INK_GEXP_IQ4NL_BW_T1_R7
                                         : (b->k[K_INK_GEXP_IQ4NL_R3] && mk_ok_k(K_INK_GEXP_IQ4NL_R3))
                                               ? K_INK_GEXP_IQ4NL_R3
                                               : (b->k[K_INK_GEXP_IQ4NL] && mk_ok_k(K_INK_GEXP_IQ4NL))
                                                     ? K_INK_GEXP_IQ4NL
                                                     : -1)
                            : -1;
        if (kg4 >= 0) {
          launch_t(b, kg4, (rows + 31u) / 32u, o->nh, args);
        } else {
          /* nb <= 64: two rows per wave, 16 per workgroup (ie_gexp) */
          const unsigned gx = nb <= 16u || (nb <= 64u && !two_off) ? (rows + 15u) / 16u : gemv_groups(rows);
          launch_t(b, K_GEXP, gx, o->nh, args);
        }
        break;
      }
      case OP_MOE_SWIGLU: { /* per slot: ie_swiglu with the slot strides (grid y = slot) */
        void *Bu = (char *)A + (size_t)n * 4u;
        u32 as = o->astr, qs = o->bstr; /* the slot strides */
        float cl0 = 0.0f;
        void *args[] = {&A, &Bu, &n, &Q, &as, &qs, &cl0};
        if (T > 1u && (g->bufs[o->a].stride != o->nh * as || g->bufs[o->qo].stride != o->nh * qs))
          ie_die("expert SwiGLU of a chunk: token strides %u, %u (slots %u, %u)", g->bufs[o->a].stride, g->bufs[o->qo].stride, as, qs);
        launch_t(b, K_SWIGLU, elem_groups, o->nh * T, args); /* the pairs t K + k: grid y */
        break;
      }
      case OP_MOE_SUM: {
        if (g->bufs[o->a].rows && T > g->bufs[o->a].rows)
          ie_die("OP_MOE_SUM: exp_down capped to %u rows (T=%u) without bit 113 scatter", g->bufs[o->a].rows, T);
        u32 K = o->nh;
        u32 ys = g->bufs[o->a].stride, os = g->bufs[o->b].stride, rts = g->bufs[o->c].stride, rs = o->res >= 0 ? g->bufs[o->res].stride : 0u;
        void *args[] = {&A, &B, &C, &R, &n, &K, &ys, &os, &rts, &rs};
        if (b->k[K_INK_MOE_SUM] && mk_ok_k(K_INK_MOE_SUM) && (n & 3u) == 0u && (ys & 15u) == 0u && (os & 15u) == 0u && (!R || (rs & 15u) == 0u)) {
          launch_t(b, K_INK_MOE_SUM, ((n >> 2u) + 255u) / 256u, T, args);
        } else {
          launch_t(b, K_MOE_SUM, elem_groups, T, args);
        }
        break;
      }
      case OP_BIAS: {
        void *args[] = {&A, &w0, &n};
        launch(b, K_BIAS, elem_groups, args);
        break;
      }
      case OP_ADD: {
        if (T > 1u) {
          u32 as = g->bufs[o->a].stride, bs = g->bufs[o->b].stride, cs = g->bufs[o->c].stride;
          void *args[] = {&A, &B, &C, &n, &as, &bs, &cs};
          launch_t(b, K_ADD_T, elem_groups, T, args);
        } else {
          void *args[] = {&A, &B, &C, &n};
          launch(b, K_ADD, elem_groups, args);
        }
        break;
      }
      case OP_COPY: {
        u32 as = g->bufs[o->a].stride / 4u, bs = g->bufs[o->b].stride / 4u;
        void *args[] = {&A, &B, &n, &as, &bs};
        launch_t(b, K_COPY_ROWS, elem_groups, T, args);
        break;
      }
      case OP_DF_CONV: {
        const dflash *d = m->df;
        u32 which = o->nh, gs = d->group, as = g->bufs[o->a].stride / 4u, bs = g->bufs[o->b].stride / 4u,
            ds = g->bufs[o->c].stride / 4u, rs = o->res >= 0 ? g->bufs[o->res].stride / 4u : 0u;
        void *args[] = {&A, &B, &C, &w0, &R, &n, &which, &gs, &as, &bs, &ds, &rs};
        launch_t(b, K_DF_CONV, elem_groups, T, args);
        break;
      }
      case OP_DF_QKV: {
        const dflash *d = m->df;
        const size_t lofs = (size_t)o->layer * b->df_ring * d->n_kv * d->hd;
        float *kc = b->dfk + lofs, *vc = b->dfv + lofs;
        u32 xs = g->bufs[o->a].stride / 4u, nh = o->nh, nk = d->n_kv, dh = d->hd, ring = b->df_ring;
        float de = d->eps, rb = d->rope_base;
        void *qw = w0;
        void *args[] = {&A, &xs, &qw, &NW, &kc, &vc, &nh, &nk, &dh, &pos, &de, &rb, &ring};
        launch_t(b, K_DF_QKV, nh + 2u * nk, T, args);
        break;
      }
      case OP_DF_ATTN: {
        const dflash *d = m->df;
        const size_t lofs = (size_t)o->layer * b->df_ring * d->n_kv * d->hd;
        float *kc = b->dfk + lofs, *vc = b->dfv + lofs;
        u32 qs = g->bufs[o->a].stride / 4u, os = g->bufs[o->b].stride / 4u, nh = o->nh, nk = d->n_kv, dh = d->hd, win = d->window,
            ring = b->df_ring;
        void *args[] = {&A, &qs, &B, &os, &kc, &vc, &pos, &T, &nh, &nk, &dh, &win, &ring};
        /* 4 query heads per KV head, hd 128: ie_df_attn_g (each K/V row read once for the 4 heads; IE_DFLASH_ATTN=0:
         * ie_df_attn, a workgroup per query head) */
        static int dfg = -1;
        if (dfg < 0) dfg = !(getenv("IE_DFLASH_ATTN") && getenv("IE_DFLASH_ATTN")[0] == '0');
        if (dfg && b->has_dfg && nh == 4u * nk && dh == 128u) launch_t(b, K_DF_ATTN_G, nk, T, args);
        else launch_t(b, K_DF_ATTN, nh, T, args);
        break;
      }
      case OP_SWIGLU: {
        u32 as = g->bufs[o->a].stride, qs = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
        u32 n_arg = (o->dead_b && Q && !mk.rec && deadb_on()) ? (n | 0x80000000u) : n;
        float cl = o->clamp;
        void *args[] = {&A, &B, &n_arg, &Q, &as, &qs, &cl};
        const int use_saluki_sw = b->k[K_SALUKI_SWIGLU_V4] && !mk.rec && T >= 17u && n > 0u && (n & 31u) == 0u &&
                                  ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && (as & 15u) == 0u &&
                                  (!Q || (((uintptr_t)Q & 3u) == 0u && (qs & 3u) == 0u));
        if (use_saluki_sw) {
          const u32 sw_g = (n + 1023u) / 1024u;
          launch_t(b, K_SALUKI_SWIGLU_V4, sw_g >= 253u && sw_g <= 256u ? 257u : sw_g, T, args);
        } else {
          launch_t(b, K_SWIGLU, elem_groups, T, args);
        }
        break;
      }
      case OP_VRES: {
        u32 bs = g->bufs[o->b].stride, as = g->bufs[o->a].stride, cs = g->bufs[o->c].stride,
            qs = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
        float lam = o->lam;
        void *args[] = {&B, &A, &C, &n, &Q, &bs, &as, &cs, &qs, &lam};
        launch_t(b, K_VRES, elem_groups, T, args);
        break;
      }
      case OP_GATE: {
        u32 as = g->bufs[o->a].stride, bs = g->bufs[o->b].stride, qs = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
        if (T > 1u && b->k[K_INK_GATE_Q8_R2] && mk_ok_k(K_INK_GATE_Q8_R2) && (n & 31u) == 0u &&
            (((uintptr_t)A) & 15u) == 0u && (((uintptr_t)B) & 15u) == 0u &&
            (!Q || (((uintptr_t)Q) & 3u) == 0u) &&
            (((as | bs) & 15u) == 0u && (!Q || (qs & 3u) == 0u))) {
          void *Bout = (m->arch == ARCH_INKLING2 && Q != NULL && !gdump_on()) ? NULL : A;
          void *ga[] = {&A, &B, &Bout, &Q, &n, &as, &bs, &as, &qs};
          launch_t(b, K_INK_GATE_Q8_R2, (n + 1023u) / 1024u, T, ga);
        } else {
          void *args[] = {&A, &B, &n, &Q, &as, &bs, &qs};
          launch_t(b, K_GATE, elem_groups, T, args);
        }
        break;
      }
      case OP_ROPE: {
        float *cs = b->rcos + (size_t)pos * h2, *sn = b->rsin + (size_t)pos * h2;
        u32 nh = o->nh, neox = m->rope == ROPE_NEOX;
        void *args[] = {&A, &cs, &sn, &nh, (void *)&hd, &neox};
        launch(b, K_ROPE, (nh * h2 + 255u) / 256u, args);
        break;
      }
      case OP_ROPE_KV: {
        float *cs = b->rcos + (size_t)pos * h2, *sn = b->rsin + (size_t)pos * h2;
        const u32 kvi = m->arch == ARCH_INKLING2 ? o->kvi : m->l[o->layer].kvi;
        void *kc = kv_ptr(b, 0, kvi, pos % g->kv_len[kvi]), *vc = kv_ptr(b, 1, kvi, pos % g->kv_len[kvi]);
        u32 nq = o->nh, neox = m->rope == ROPE_NEOX;
        void *args[] = {&A, &B, &C, &kc, &vc, &cs, &sn, &nq, (void *)&nkv, (void *)&hd, &neox};
        launch(b, K_ROPE_KV, ((nq + nkv) * h2 + kvd + 255u) / 256u, args);
        break;
      }
      case OP_QKN_ROPE_KV: {
        float *cs = b->rcos + (size_t)pos * h2, *sn = b->rsin + (size_t)pos * h2;
        const u32 kvi = m->arch == ARCH_INKLING2 ? o->kvi : m->l[o->layer].kvi;
        const u32 kv_pos = (o->layer == (int)m->n_layer && graph_mtp_tr(g)->on) ? pos + graph_mtp_tr(g)->slot_base : pos;
        void *kc = kv_ptr(b, 0, kvi, kv_pos % g->kv_len[kvi]), *vc = kv_ptr(b, 1, kvi, kv_pos % g->kv_len[kvi]);
        if (m->arch == ARCH_FLINT || m->arch == ARCH_RICURSIVE) { /* q heads of qstr floats, no RoPE for a norope layer; T tokens (grid y) */
          void *kl = kv_ptr(b, 0, kvi, 0), *vl = kv_ptr(b, 1, kvi, 0);
          u32 nq = o->nh, nrot = o->norope ? 0u : m->n_rot, qstr = o->qstr, ins = g->bufs[o->a].stride, qos = g->bufs[o->b].stride,
              len = g->kv_len[kvi], h2r = h2;
          void *args[] = {&A, &B, &kl, &vl, &w0, &NW, &b->rcos, &b->rsin, &nq, (void *)&nkv, (void *)&hd, &nrot, &eps, &qstr,
                          &ins, &qos, &pos, &len, &h2r};
          launch_t(b, K_QKN_ROPE_KV2, nq + 2u * nkv, T, args);
          break;
        }
        u32 nq = o->nh, nrot = m->n_rot, qstr = o->qstr; /* qwen35: q heads are [q | gate] (2 hd); qwen3: hd */
        u32 ins = g->bufs[o->a].stride, qos = g->bufs[o->b].stride;
        if (b->tr_on) cs = b->tr_rope, sn = b->tr_rope + 16u * h2; /* a tree: node t's row is of position pos + its depth */
        b->q16_ready_op = -1;
        if (b->kv_only && g->i_mtp_wq >= 0) {
          void *Akv = (char *)A + (size_t)nq * qstr * 4u, *B0 = NULL, *w0_null = NULL;
          u32 nq0 = 0u;
          const int use_r11_kv = b->k[K_SALUKI_QKN_ROPE_KV_R11] && b->kvq8 && !b->kvrot && !mk.rec &&
                                 hd == 256u && T > 0u && (nrot == 0u || nrot == 64u || nrot == 128u || nrot == 256u) &&
                                 (qstr & 3u) == 0u && ((uintptr_t)Akv & 15u) == 0u && (T == 1u || (ins & 15u) == 0u) &&
                                 ((uintptr_t)kc & 15u) == 0u && ((uintptr_t)vc & 15u) == 0u && ((uintptr_t)NW & 15u) == 0u &&
                                 (nrot == 0u || (((uintptr_t)cs & 15u) == 0u && ((uintptr_t)sn & 15u) == 0u));
          if (use_r11_kv) {
            void *q16_null = NULL;
            u32 TT = T;
            void *akv11[] = {&Akv, &B0, &kc, &vc, &w0_null, &NW, &cs, &sn, &nq0, (void *)&nkv, (void *)&hd, &nrot, &eps, &ins, &qos, &qstr, &TT, &q16_null};
            const u32 tpw = T >= 128u ? 4u : 1u;
            launch_t(b, K_SALUKI_QKN_ROPE_KV_R11, (2u * nkv + 7u) >> 3u, (T + tpw - 1u) / tpw, akv11);
            break;
          }
          void *akv[] = {&Akv, &B0, &kc, &vc, &w0_null, &NW, &cs, &sn, &nq0, (void *)&nkv, (void *)&hd, &nrot, &eps, &ins, &qos, &qstr};
          launch_t(b, b->kvrot ? K_QKN_ROPE_KV_ROT : K_QKN_ROPE_KV, 2u * nkv, T, akv);
          break;
        }
        {
          static int q11_agmin = -1, q11_fa = -1, q11_pl_env = -1, q11_pl_min = 0, q11_fa_min_env = -2, q11_pl_q16 = -1;
          if (q11_agmin < 0) {
            q11_agmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
            q11_fa = !(getenv("IE_ATTN_FA") && getenv("IE_ATTN_FA")[0] == '0');
            q11_pl_env = !(getenv("IE_ATTN_PL") && getenv("IE_ATTN_PL")[0] == '0');
            q11_pl_min = getenv("IE_ATTN_PL_MIN") ? atoi(getenv("IE_ATTN_PL_MIN")) : 0;
            q11_fa_min_env = getenv("IE_ATTN_FA_MIN") ? atoi(getenv("IE_ATTN_FA_MIN")) : -1;
            q11_pl_q16 = !(getenv("IE_PL_Q16") && getenv("IE_PL_Q16")[0] == '0');
          }
          const int q11_pl_ok = b->has_pl && q11_pl_env && b->kvq8 && b->kvb != 4u && !b->kvq4 && hd == 256u && nhd / nkv <= 6u;
          const int q11_fa_min = q11_fa_min_env >= 0 ? q11_fa_min_env : (q11_pl_ok ? 64 : 1024);
          const u32 q11_qn = nq * 256u;
          const int fuse_q16 =
              !b->kv_only && !b->kvrot && !b->tr_on && !mk.rec && !b->attn_check && !gdump_on() && t == 0u &&
              T > 1u && (int)T >= q11_agmin && nq == nhd &&
              q11_fa && q11_pl_ok && (pos + T > (u32)q11_fa_min) && ((int)(pos + T) >= q11_pl_min) &&
              q11_pl_q16 && b->has_q_scale_f16 && b->xh && (size_t)T * q11_qn * 2u <= b->xh_bytes &&
              i + 1u < g->n_ops && g->ops[i + 1u].kind == OP_ATTN &&
              g->ops[i + 1u].a == o->b && g->ops[i + 1u].layer == o->layer &&
              o->boff == 0u && g->ops[i + 1u].aoff == 0u &&
              ((uintptr_t)B & 15u) == 0u && (qos & 15u) == 0u;
          void *Q16 = fuse_q16 ? b->xh : NULL;
          void *Bout = (fuse_q16 && deadb_on()) ? NULL : B;
          const int use_r11 = b->k[K_SALUKI_QKN_ROPE_KV_R11] && b->kvq8 && !b->kvrot && !mk.rec &&
                              hd == 256u && T > 0u && (nrot == 0u || nrot == 64u || nrot == 128u || nrot == 256u) &&
                              (qstr & 3u) == 0u && ((uintptr_t)A & 15u) == 0u && (T == 1u || (ins & 15u) == 0u) &&
                              ((uintptr_t)kc & 15u) == 0u && ((uintptr_t)vc & 15u) == 0u &&
                              ((uintptr_t)NW & 15u) == 0u && (nq == 0u || ((uintptr_t)w0 & 15u) == 0u) &&
                              (!Bout || (((uintptr_t)Bout & 15u) == 0u && (T == 1u || (qos & 15u) == 0u))) &&
                              (nrot == 0u || (((uintptr_t)cs & 15u) == 0u && ((uintptr_t)sn & 15u) == 0u));
          if (use_r11) {
            u32 TT = T;
            void *a11[] = {&A, &Bout, &kc, &vc, &w0, &NW, &cs, &sn, &nq, (void *)&nkv, (void *)&hd, &nrot, &eps, &ins, &qos, &qstr, &TT, &Q16};
            const u32 tpw = T >= 128u ? 4u : 1u;
            if (fuse_q16) b->q16_ready_op = (int)(i + 1u);
            launch_t(b, K_SALUKI_QKN_ROPE_KV_R11, (nq + 2u * nkv + 7u) >> 3u, (T + tpw - 1u) / tpw, a11);
            break;
          }
        }
        void *args[] = {&A, &B, &kc, &vc, &w0, &NW, &cs, &sn, &nq, (void *)&nkv, (void *)&hd, &nrot, &eps, &ins, &qos, &qstr};
        launch_t(b, b->kvrot ? K_QKN_ROPE_KV_ROT : K_QKN_ROPE_KV, nq + 2u * nkv, T, args);
        break;
      }
      case OP_GDN: {
        const layer *L = &m->l[o->layer];
        float *ring = b->ring + (size_t)L->sti * GDN_RING * m->conv_dim;
        float *st = b->st + (size_t)L->sti * b->ns * m->n_vh * m->sd * m->sd;
        u32 ns = b->ns;
        /* a verify run with records: the records of tokens 1 .. T - 1 of this layer */
        float *rec = NULL;
        if (b->rec && wfrom == 0u && T > 1u) {
          if (T > b->vmax) ie_die("a verify run of %u tokens; the linear attention records hold %u", T, b->vmax);
          rec = b->rec + (size_t)L->sti * (b->vmax - 1u) * m->n_vh * GDN_RECF;
          b->rec_n = T - 1u;
        }
        void *cw = b->d[i].w0, *dtb = b->d[i].w1, *sa = b->d[i].bias, *nw = b->d[i].nw;
        u32 cd = m->conv_dim, nk = m->n_kh, nv = m->n_vh;
        u32 is = g->bufs[o->a].stride / 4u, os = g->bufs[o->b].stride / 4u, qs = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
        /* a prompt chunk (wfrom > 0) may have more tokens than the ring has
         * slots: ie_gdn does not write the ring, ie_ring_store does after it */
        u32 rw = wfrom == 0;
        if (T <= 8u || (wfrom == 0u && T <= b->vmax)) { /* decode and verify: one kernel, the norm fused */
          void *trp = b->tr_on ? (void *)b->tr_dev : NULL;
          void *Bout = (o->dead_b && Q && !mk.rec && deadb_on()) ? NULL : B;
          void *lrec = b->lazy_mask ? (void *)b->lazy_rec : NULL;
          u32 lmask = b->lazy_mask, r_idx = L->sti;
          uint64_t lrls = b->lazy_rls;
          void *a1[] = {&A, &Bout, &Q, &ring, &st, &cw, &dtb, &sa, &nw, &pos, &cd, &nk, &nv, &eps, &T, &is, &os, &qs, &slot, &wfrom, &rw, &ns, &rec, &trp,
                        &lrec, &lmask, &lrls, &r_idx};
          /* IE_GDN1P=0: ie_gdn1 for every run. Verify runs of 2 .. 16 tokens: ie_gdn1p (not recorded into the megakernel) */
          static int gp = -1;
          if (gp < 0) gp = !(getenv("IE_GDN1P") && getenv("IE_GDN1P")[0] == '0');
          const int k1p = (gp || b->tr_on) && b->has_gdn1p && T >= 2u && T <= 16u && !mk.rec;
          if (b->tr_on && !k1p) ie_die("a tree verify needs ie_gdn1p");
          if (k1p) {
            const int saluki_gdn = b->k[K_SALUKI_GDN1P] && !trp && rec && T == 8u && nk == 16u && nv == 48u &&
                                   cd == 10240u && ns == 1u && slot == 0u && wfrom == 0u && rw == 1u;
            const int saluki_gdn_tr = b->k[K_SALUKI_GDN1P_TR] && trp && rec && T == 8u && nk == 16u && nv == 48u &&
                                      cd == 10240u && ns == 1u && slot == 0u && wfrom == 0u && rw == 1u;
            launch(b, saluki_gdn ? K_SALUKI_GDN1P : saluki_gdn_tr ? K_SALUKI_GDN1P_TR : K_GDN1P, nv, a1);
          }
          else {
            a1[23] = NULL; /* ie_gdn1: no tree argument */
            launch(b, K_GDN1, nv, a1);
          }
          if (!rw) {
            void *a2[] = {&A, &ring, &pos, &T, &cd, &is};
            launch(b, K_RING_STORE, (3u * cd + 255u) / 256u, a2);
          }
          break;
        }
        static int cmin = -1;
        if (cmin < 0) cmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
        if (b->cq_qk && wfrom == T - 1u && (int)T >= cmin && m->sd == 128u) {
          /* the chunked form: only the state after the last token is kept */
          static int gchk = -1, gdn_sc = -1;
          if (gchk < 0) gchk = getenv("IE_GDN_CHECK") != NULL;
          if (gdn_sc < 0) gdn_sc = getenv("IE_GDN_SCALAR") != NULL && getenv("IE_GDN_SCALAR")[0] != '0';
          float *ref = NULL, *sref = NULL;
          const size_t ob = (size_t)T * os * 4u, sb = (size_t)nv * 16384u * 4u;
          float *sw = st + (size_t)((slot + T - 1u) % ns) * nv * 16384u;
          /* debug: the sequential kernel first, its output and state kept (not
           * when the state after the chunk goes to the slot it is read from) */
          if (gchk && (slot + T - 1u) % ns == slot) gchk = 2;
          else if (gchk == 2) gchk = 1;
          if (gchk == 1) {
            void *args[] = {&A, &B, &ring, &st, &cw, &dtb, &sa, &pos, &cd, &nk, &nv, &eps, &T, &is, &os, &slot, &wfrom, &rw, &ns, &rec};
            launch(b, K_GDN, nv * 4u, args);
            ref = malloc(ob), sref = malloc(sb);
            HIP(H.Memcpy(ref, B, ob, hipMemcpyDeviceToHost));
            HIP(H.Memcpy(sref, sw, sb, hipMemcpyDeviceToHost));
          }
          if (b->has_gdn_wmma && !gdn_sc && !mk.rec) {
            void *p1[] = {&A, &ring, &cw, &dtb, &sa, &pos, &T, &cd, &nk, &nv, &eps, &is, &b->cq_qk, &b->cq_v, &b->cq_bg};
            launch(b, K_GDN_PREP_RING, 2u * nk + nv, p1);
            void *p2[] = {&b->cq_qk, &b->cq_v, &b->cq_bg, &b->cq_u, &b->cq_w, &b->cq_m, &b->cq_g, &T, &nk, &nv};
            if (b->k[K_SALUKI_GDN_WY_WMMA_R11] && !mk.rec && nk == 16u && nv == 48u) {
              u32 gr = ((T + 31u) / 32u) * 16u;
              if (gr >= 253u && gr <= 256u) gr = 257u;
              launch(b, K_SALUKI_GDN_WY_WMMA_R11, gr, p2);
            } else {
              launch(b, K_GDN_WY_WMMA, nv * ((T + 31u) / 32u), p2);
            }
            const int saluki_gdn_seq = b->k[K_SALUKI_GDN_SEQ_WMMA_GNORM] && !mk.rec && nk == 16u && nv == 48u && cd == 10240u;
            if (gchk != 1) {
              void *Bout = (o->dead_b && Q && deadb_on()) ? NULL : B;
              void *p3[] = {&b->cq_qk, &b->cq_u, &b->cq_w, &b->cq_m, &b->cq_g, &A, &nw, &Bout, &Q, &cd, &eps, &is, &os, &qs, &st, &slot, &ns, &pos, &T, &nk, &nv};
              launch(b, saluki_gdn_seq ? K_SALUKI_GDN_SEQ_WMMA_GNORM : K_GDN_SEQ_WMMA_GNORM, nv, p3);
              break;
            }
            void *nw0 = NULL, *oq0 = NULL;
            void *p3[] = {&b->cq_qk, &b->cq_u, &b->cq_w, &b->cq_m, &b->cq_g, &A, &nw0, &B, &oq0, &cd, &eps, &is, &os, &qs, &st, &slot, &ns, &pos, &T, &nk, &nv};
            launch(b, saluki_gdn_seq ? K_SALUKI_GDN_SEQ_WMMA_GNORM : K_GDN_SEQ_WMMA_GNORM, nv, p3);
            rw = 1u;
          } else {
            void *p1[] = {&A, &ring, &cw, &dtb, &sa, &pos, &cd, &nk, &nv, &eps, &is, &b->cq_qk, &b->cq_v, &b->cq_bg};
            launch_t(b, K_GDN_PREP, 1, T, p1);
            void *p2[] = {&b->cq_qk, &b->cq_v, &b->cq_bg, &b->cq_u, &b->cq_w, &b->cq_m, &b->cq_g, &T, &nk, &nv};
            launch(b, K_GDN_WY, nv * ((T + 31u) / 32u), p2);
            void *p3[] = {&b->cq_qk, &b->cq_u, &b->cq_w, &b->cq_m, &b->cq_g, &B, &os, &st, &slot, &ns, &pos, &T, &nk, &nv};
            launch(b, K_GDN_SEQ, nv * 4u, p3); /* 4 workgroups per value head (GD_SPLIT) */
          }
          if (gchk == 1) {
            float *x = malloc(ob), *y = malloc(sb);
            HIP(H.Memcpy(x, B, ob, hipMemcpyDeviceToHost));
            HIP(H.Memcpy(y, sw, sb, hipMemcpyDeviceToHost));
            double eo = 0, mo = 0, es = 0, ms = 0;
            for (u32 t = 0; t < T; t++)
              for (u32 k = 0; k < nv * 128u; k++) {
                const double a = ref[(size_t)t * os + k], d = fabs(a - x[(size_t)t * os + k]);
                if (d > eo) eo = d;
                if (fabs(a) > mo) mo = fabs(a);
              }
            for (size_t k = 0; k < sb / 4u; k++) {
              const double d = fabs(sref[k] - y[k]);
              if (d > es) es = d;
              if (fabs(sref[k]) > ms) ms = fabs(sref[k]);
            }
            fprintf(stderr, "gdn check layer %u T %u pos %u: out %.3g / %.3g, state %.3g / %.3g\n", o->layer, T, pos, eo, mo, es, ms);
            free(x), free(y), free(ref), free(sref);
          }
        } else {
          void *args[] = {&A, &B, &ring, &st, &cw, &dtb, &sa, &pos, &cd, &nk, &nv, &eps, &T, &is, &os, &slot, &wfrom, &rw, &ns, &rec};
          launch(b, K_GDN, nv * 4u, args); /* verify runs of 9 tokens and more, prompt chunks: 4 workgroups per value head (GD_SPLIT) */
        }
        if (!rw) {
          void *a2[] = {&A, &ring, &pos, &T, &cd, &is};
          launch(b, K_RING_STORE, (3u * cd + 255u) / 256u, a2);
        }
        u32 isb = is * 4u, osb = os * 4u; /* the gated norm, all tokens: grid y */
        u32 nv_gn = (o->dead_b && Q && !mk.rec && deadb_on()) ? (nv | 0x80000000u) : nv;
        void *a3[] = {&B, &A, &nw, &Q, &nv_gn, &cd, &eps, &isb, &osb, &qs};
        launch_t(b, K_GNORM, (nv + 7u) / 8u, T, a3);
        break;
      }
      case OP_KV: {
        const u32 kvi = m->arch == ARCH_INKLING2 ? o->kvi : m->l[o->layer].kvi;
        if (b->ink_glob_kv_mode == 2 && g->kv_len[kvi] >= g->n_ctx) {
          void *kc = kv_ptr(b, 0, kvi, 0), *vc = kv_ptr(b, 1, kvi, 0);
          u32 kvlen = g->kv_len[kvi], ks = g->bufs[o->a].stride, vs = g->bufs[o->b].stride;
          u32 TT = T, rot = b->ink_glob_kv_rot;
          if (b->k[K_INK_KV_STORE_GLOB_Q4_ROT_PF_R16]) {
            float k_clamp = 0.0f, v_eps = 0.0f;
            void *args[] = {&A, &B, &kc, &vc, &pos, &TT, &kvlen, (void *)&nkv, (void *)&hd, &ks, &vs, &k_clamp, &v_eps, &rot};
            launch(b, K_INK_KV_STORE_GLOB_Q4_ROT_PF_R16, (T * nkv + 7u) / 8u, args);
          } else {
            void *args[] = {&A, &B, &kc, &vc, &pos, &TT, &kvlen, (void *)&nkv, (void *)&hd, &ks, &vs, &rot};
            launch_t(b, K_INK_KV_STORE_GLOB_Q4_R14, nkv, T, args);
          }
        } else if (T > 1u || b->kvq8 || b->kvq4) {
          void *kc = kv_ptr(b, 0, kvi, 0), *vc = kv_ptr(b, 1, kvi, 0);
          u32 kvlen = g->kv_len[kvi], ks = g->bufs[o->a].stride, vs = g->bufs[o->b].stride;
          void *args[] = {&A, &B, &kc, &vc, (void *)&hd, (void *)&nkv, &pos, &kvlen, &ks, &vs};
          launch_t(b, K_KV_T, elem_groups, T, args);
        } else if (b->ink_graph_cap && b->k[K_INK_KV_STORE_CTX_R2] && !b->kvq8 && !b->kvq4 &&
                   g->kv_len[kvi] > 0u && (n & 3u) == 0u) {
          void *kc0 = kv_ptr(b, 0, kvi, 0), *vc0 = kv_ptr(b, 1, kvi, 0);
          u32 kvlen = g->kv_len[kvi];
          void *ca[] = {&A, &B, &kc0, &vc0, &kvlen, &n, &b->ink_ctx_dev};
          launch(b, K_INK_KV_STORE_CTX_R2, ((n >> 2u) + 255u) / 256u, ca);
        } else {
          void *kc = kv_ptr(b, 0, kvi, pos % g->kv_len[kvi]), *vc = kv_ptr(b, 1, kvi, pos % g->kv_len[kvi]);
          void *args[] = {&A, &B, &kc, &vc, &n};
          launch(b, K_KV, elem_groups, args);
        }
        break;
      }
      case OP_ATTN: {
        const int q16_pre = (b->q16_ready_op == (int)i);
        b->q16_ready_op = -1;
        const u32 kvi = m->arch == ARCH_INKLING2 ? o->kvi : m->l[o->layer].kvi;
        void *kc = kv_ptr(b, 0, kvi, 0), *vc = kv_ptr(b, 1, kvi, 0);
        if (m->arch == ARCH_FLINT || m->arch == ARCH_RICURSIVE) { /* one token: window, ring, sinks (ie_attn_sw) */
          if (T > 1u) { /* a prompt chunk: ie_attn_fa_sw (window, ring, sinks), then the Q8 copy */
            u32 len = g->kv_len[kvi], win = o->win, qs = g->bufs[o->a].stride, os = g->bufs[o->b].stride;
            void *SK = b->d[i].w1;
            if (hd > 128u || hd % 32u) ie_die("flint chunk attention: hd %u", hd);
            void *fa[] = {&A, &kc, &vc, &B, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &qs, &os, &T, &win, &len, &SK};
            launch(b, K_ATTN_FA_SW, nkv * ((T + 15u) / 16u) * ((nhd / nkv + 7u) / 8u), fa);
            if (Q) {
              u32 nb = nhd * hd / 32u, qst = g->bufs[o->qo].stride;
              void *qa[] = {&B, &Q, &nb, &os, &qst};
              launch_t(b, K_QUANT, (nb + 7u) / 8u, T, qa);
            }
            break;
          }
          u32 len = g->kv_len[kvi], p0 = o->win && pos + 1u > o->win ? pos + 1u - o->win : 0u, np = pos + 1u - p0;
          /* ie_attn_gq (the q heads of a kv head together, chunks of 256
           * positions) when it can; IE_ATTN_SW=1: ie_attn_sw */
          const int gq = gq_use(b, pos) && nhd / nkv <= 8u && hd <= 128u && hd % 8u == 0u;
          /* ie_attn_gq: passes of 256 positions; at most gq_s splits per kv head
           * (long positions: fewer, longer splits, a cheap merge) */
          u32 ch = gq ? b->gq_ch : ie_att_ch(pos);
          if (gq && !b->gq_ch_fixed) {
            const u32 per = (np + b->gq_s - 1u) / b->gq_s;
            ch = per <= 256u ? 256u : (per + 255u) & ~255u;
          }
          u32 nsplit = (np + ch - 1u) / ch;
          void *SK = b->d[i].w1; /* the sinks (gpu_open), or NULL */
          void *args[] = {&A, &kc, &vc, &C, &B, &p0, &np, &len, (void *)&hd, (void *)&nhd, (void *)&nkv, &nsplit, &ch,
                          &b->at_count, &Q, &SK};
          launch(b, gq ? K_ATTN_GQ : K_ATTN_SW, (gq ? nkv : nhd) * nsplit, args);
          break;
        }
        /* IE_KV_ROT=1: the attention kernels run without the gate and the Q8 copy; ie_attn_unrot after them rotates
         * the output back and applies both */
        const int ogt = o->gt >= 0 && !b->kvrot;
        void *const Qr = Q;
        const u32 Tr = T; /* ie_attn_long may leave T at its lower tokens */
        const int skip_att_b = o->dead_b && Qr && !mk.rec && !b->kvrot && !b->attn_check && deadb_on();
        void *Bout = skip_att_b ? NULL : B;
        do {
        void *Q = b->kvrot ? NULL : Qr;
        void *GT = ogt ? b->arena + g->bufs[o->gt].off + o->gtoff + (size_t)t * g->bufs[o->gt].stride : NULL;
        u32 gs = o->gstride;
        static int agmin = -1;
        if (agmin < 0) agmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
        if (T > 1 && (int)T >= agmin) { /* a prompt chunk on the fast path: all tokens in one launch */
          GT = ogt ? b->arena + g->bufs[o->gt].off + o->gtoff : NULL;
          u32 qst = g->bufs[o->a].stride, ost = g->bufs[o->b].stride, oqst = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
          u32 gst = o->gt >= 0 ? g->bufs[o->gt].stride : 0u;
          /* ie_attn_fa (fp16 WMMA flash attention; IE_ATTN_FA=0: off): K/V read once per 16 tokens and
           * group of query heads, Q K^T and P V on the matrix units */
          static int fa = -1, pl = -1, pl_min = 0, fa_min_env = -2;
          if (fa < 0) {
            fa = !(getenv("IE_ATTN_FA") && getenv("IE_ATTN_FA")[0] == '0');
            pl = b->has_pl && !(getenv("IE_ATTN_PL") && getenv("IE_ATTN_PL")[0] == '0');
            pl_min = getenv("IE_ATTN_PL_MIN") ? atoi(getenv("IE_ATTN_PL_MIN")) : 0;
            fa_min_env = getenv("IE_ATTN_FA_MIN") ? atoi(getenv("IE_ATTN_FA_MIN")) : -1;
          }
          const int pl_ok = pl && b->kvb != 4u && !b->kvq4 && hd == 256u && nhd / nkv <= 6u;
          const int fa_min = fa_min_env >= 0 ? fa_min_env : (pl_ok ? 64 : 1024);
          if (fa && pos + T > (u32)fa_min && nhd / nkv <= 8u && hd % 32u == 0u && hd <= 256u) {
            u32 TT = T;
            const u32 ntile = (T + 15u) / 16u, nparts = (hd + 127u) / 128u;
            /* ie_attn_fa2 (IE_ATTN_FA2=0: off): S once per block for all columns, the output tiles on all 8 waves */
            static int fa2 = -1;
            if (fa2 < 0) fa2 = !(getenv("IE_ATTN_FA2") && getenv("IE_ATTN_FA2")[0] == '0');
            if (pl_ok && (int)(pos + T) >= pl_min) {
              void *Q16 = NULL;
              u32 qn = nhd * 256u;
              if (q16_pre) {
                Q16 = b->xh;
              } else if (b->has_q_scale_f16 && b->xh && (size_t)TT * qn * 2u <= b->xh_bytes &&
                  ((uintptr_t)A & 15u) == 0u && (qst & 15u) == 0u && !(getenv("IE_PL_Q16") && getenv("IE_PL_Q16")[0] == '0')) {
                Q16 = b->xh;
                void *qa[] = {&A, &Q16, &qn, &qst};
                launch_t(b, K_Q_SCALE_F16, (qn + 1023u) / 1024u, TT, qa);
              }
              void *apl[] = {&A, &kc, &vc, &Bout, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &GT, &gs, &qst, &ost, &gst, &TT, &Q, &oqst, &Q16};
              const int use_saluki_pl_r10 = b->k[K_SALUKI_ATTN_PL_R10] && b->kvq8 && !mk.rec && hd == 256u && nhd == 24u && nkv == 4u && ntile == 32u;
              const int use_saluki_pl = b->k[K_SALUKI_ATTN_PL] && b->kvq8 && !mk.rec && hd == 256u && nhd == 24u && nkv == 4u;
              const u32 pl_g = nkv * ntile;
              launch(b, use_saluki_pl_r10 ? K_SALUKI_ATTN_PL_R10 : use_saluki_pl ? K_SALUKI_ATTN_PL : K_ATTN_PL,
                     (use_saluki_pl_r10 || use_saluki_pl) && pl_g >= 253u && pl_g <= 256u ? 257u : pl_g, apl);
            } else {
              void *a1[] = {&A, &kc, &vc, &B, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &GT, &gs, &qst, &ost, &gst, &TT};
              if (fa2 && hd == 256u && nhd / nkv <= 6u) launch(b, K_ATTN_FA2, nkv * ntile, a1);
              else launch(b, K_ATTN_FA, nkv * nparts * ntile * ((nhd / nkv + 7u) / 8u), a1);
              if (Q) {
                u32 nbq = nhd * hd / 32u;
                void *a2[] = {&B, &Q, &nbq, &ost, &oqst};
                launch_t(b, K_ATTN_FA_Q8, (nbq + 7u) / 8u, T, a2);
              }
            }
            break;
          }
          void *args[] = {&A, &kc, &vc, &Bout, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &Q, &GT, &gs, &qst, &ost, &oqst, &gst};
          if (nhd / nkv <= 8u) launch_t(b, K_ATTN_PFG, nkv, T, args); /* K/V read once per group of query heads */
          else launch_t(b, K_ATTN_PF, nhd, T, args);
          break;
        }
        /* decode and verify at long positions (or any tree/MTP frontier run): ie_attn_long (kernels/ie_kernels.c). */
        if (b->attn_long && T <= b->at_tmax && (pos + T > b->long_min || b->tr_on)) {
          const u32 j0 = (b->tr_on || pos >= b->long_min) ? 0u : b->long_min - pos;
          u32 nhv = nhd, nkvv = nkv, gsv = gs, gmx = b->at_gmax;
          const u32 grp = nhd / nkv;
          u32 qst = g->bufs[o->a].stride, ost = g->bufs[o->b].stride, oqst = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
          u32 gst = o->gt >= 0 ? g->bufs[o->gt].stride : 0u;
          const size_t area = (size_t)b->at_lstride * b->at_ltmax; /* floats of the part area (T > 1) */
          static int mwin = -1;
          if (mwin < 0) mwin = getenv("IE_MTP_DRAFT_WIN") ? atoi(getenv("IE_MTP_DRAFT_WIN")) : 2048;
          for (u32 s = j0, Tl = 0; s < T; s += Tl) {
            const int use_atp = (T > 1u || b->tr_on) && b->at_part != NULL;
            u32 p0 = pos + s, pst = use_atp ? b->at_lstride : 0u, tmx = b->at_ltmax;
            void *kcl = kc, *vcl = vc;
            { /* IE_DBG_ATL_WIN=OFF,LEN or OFF:LEN (debug, wrong outputs): attention over the LEN positions from OFF only */
              static long woff = -2, wlen = 0;
              if (woff == -2) {
                const char *e = getenv("IE_DBG_ATL_WIN");
                woff = -1;
                if (e && sscanf(e, "%ld%*c%ld", &woff, &wlen) != 2) woff = -1;
              }
              if (woff >= 0 && wlen > 0 && (u32)(woff + wlen) <= pos) {
                kcl = (char *)kc + (size_t)woff * b->kvrowb, vcl = (char *)vc + (size_t)woff * b->kvrowb;
                p0 = (u32)wlen + s;
              }
            }
            Tl = T - s < b->at_tmax ? T - s : b->at_tmax;
            const u32 wbeg = (o->layer == (int)m->n_layer && hd == 256u && mwin > 0 && p0 > 4096u && p0 > 64u + (u32)mwin) ? p0 - (u32)mwin : 0u;
            const u32 wskip = wbeg >= 256u ? wbeg / IE_ATL_CH - 1u : 0u;
            const u32 kspan0 = b->tr_on ? (u32)b->tr_tab[IE_TR_KEND] : Tl;
            if (use_atp && b->at_lpack) { /* the stride of these positions' splits and groups (at most at_lstride) */
              const u32 sm = (p0 + kspan0 - 1u) / IE_ATL_CH + 1u - wskip;
              pst = nhd * (sm + (sm + IE_ATL_G - 1u) / IE_ATL_G) * IE_ATL_PSZ;
              const size_t fit = area / pst;
              tmx = fit < b->at_tmax ? (u32)fit : b->at_tmax;
            }
            if (Tl > tmx) Tl = tmx;
            const u32 kspan = b->tr_on ? (u32)b->tr_tab[IE_TR_KEND] : Tl;
            const u32 smx = (p0 + kspan - 1u) / IE_ATL_CH + 1u - wskip;
            const u32 npg = (grp * Tl + 15u) / 16u;
            u32 npg_arg = npg | (wbeg << 5);
            if (!Tl || !kspan || p0 + kspan > g->n_ctx || (use_atp && ((size_t)nhd * (smx + (smx + IE_ATL_G - 1u) / IE_ATL_G) * IE_ATL_PSZ > pst ||
                                                                       (size_t)pst * Tl > area)))
              ie_die("ie_attn_long: positions %u .. %u, %u tokens: beyond the context (%u) or the part area", p0, p0 + kspan - 1u, Tl, g->n_ctx);
            void *GL = ogt ? (T == 1u ? GT : b->arena + g->bufs[o->gt].off + o->gtoff) : NULL;
            if (GL) GL = (char *)GL + (size_t)s * gst;
            void *QL = (char *)A + (size_t)s * qst, *OL = (skip_att_b && hd == 256u) ? NULL : (char *)B + (size_t)s * ost, *OQ = Q ? (char *)Q + (size_t)s * oqst : NULL;
            void *PL = use_atp ? (void *)b->at_part : C;
            void *CL = b->at_count + (size_t)s * nhd;
            void *GC = b->at_gcount + (size_t)s * nhd * b->at_gmax;
            void *trp = b->tr_on ? (void *)b->tr_dev : NULL;
            if (b->tr_on && (s || Tl != T)) ie_die("a tree verify in more than one ie_attn_long launch");
            void *args[] = {&QL, &kcl, &vcl, &PL, &OL, &p0, &nhv, &nkvv, &Tl, &npg_arg, &CL, &GC, &gmx, &OQ, &GL, &gsv, &qst, &ost, &oqst, &gst, &pst, &trp};
            static int saluki_mp_min = -1;
            if (saluki_mp_min < 0) {
              const char *e = getenv("IE_SALUKI_ATTN_MIN_POS");
              saluki_mp_min = e && *e ? atoi(e) : 2048;
              if (saluki_mp_min < 0) saluki_mp_min = 0;
            }
            const int use_mp = b->kvq8 && b->has_long_mp && hd == 256u && npg >= 2u && npg <= 3u && atl_mp_on();
            const int use_saluki_mp_r11 = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_R11] && !mk.rec && !wbeg && use_atp &&
                                          Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp_r10 = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_R10] && !mk.rec && !trp && !wbeg &&
                                          Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp_p1 = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_PIPE1] && !mk.rec && !trp && !wbeg &&
                                         Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp = use_mp && b->k[K_SALUKI_ATTN_LONG_MP] && !mk.rec && !trp && !wbeg &&
                                      Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp_tr_r10 = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_TR_R10] && !mk.rec && trp && !wbeg &&
                                             Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp_tr_ns = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_TR_NOSPILL] && !mk.rec && trp && !wbeg &&
                                            Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const int use_saluki_mp_tr = use_mp && b->k[K_SALUKI_ATTN_LONG_MP_TR] && !mk.rec && trp && !wbeg &&
                                         Tl == 8u && nhv == 24u && nkvv == 4u && p0 >= (u32)saluki_mp_min;
            const u32 nwg = use_mp ? nkv * smx : nkv * smx * npg;
            const u32 mp_nwg = (use_saluki_mp_r11 || use_saluki_mp_r10 || use_saluki_mp_tr_r10) && nwg >= 253u && nwg <= 256u ? 257u : nwg;
            { /* IE_DBG_ATL=N: print the first N launches' arguments (debug) */
              static int dn = -1;
              if (dn < 0) dn = getenv("IE_DBG_ATL") ? atoi(getenv("IE_DBG_ATL")) : 0;
              static u32 dfrom = 0;
              if (dn < 0 || !dfrom) dfrom = getenv("IE_DBG_ATL_FROM") ? (u32)atoi(getenv("IE_DBG_ATL_FROM")) : 1u;
              if (dn > 0 && p0 >= dfrom) {
                dn--;
                fprintf(stderr, "atl%s: p0 %u Tl %u npg %u smx %u nwg %u nh %u nkv %u gmx %u pst %u qst %u ost %u oqst %u gst %u gs %u "
                        "q %p k %p v %p part %p out %p cnt %p gc %p oq %p gate %p\n", use_mp ? "_mp" : "", p0, Tl, npg, smx, nwg, nhv, nkvv, gmx, pst, qst, ost,
                        oqst, gst, gsv, QL, kc, vc, PL, OL, CL, GC, OQ, GL);
              }
            }
            launch(b, use_mp ? (use_saluki_mp_r11 ? K_SALUKI_ATTN_LONG_MP_R11 :
                                use_saluki_mp_r10 ? K_SALUKI_ATTN_LONG_MP_R10 :
                                use_saluki_mp_p1 ? K_SALUKI_ATTN_LONG_MP_PIPE1 :
                                use_saluki_mp ? K_SALUKI_ATTN_LONG_MP :
                                use_saluki_mp_tr_r10 ? K_SALUKI_ATTN_LONG_MP_TR_R10 :
                                use_saluki_mp_tr_ns ? K_SALUKI_ATTN_LONG_MP_TR_NOSPILL :
                                use_saluki_mp_tr ? K_SALUKI_ATTN_LONG_MP_TR : K_ATTN_LONG_MP) :
                              (b->has_long_e && nwg < 64u && atl_e_on() ? K_ATTN_LONG_E : K_ATTN_LONG), mp_nwg, args);
          }
          if (j0 == 0u) break;
          T = j0; /* the lower tokens: the kernels below */
        }
        /* decode and verify: ie_attn_kv (bitwise equal to ie_attn_split per
         * token) from IE_ATTN_KV_MIN positions (default 768). Measured on the
         * R9700 (27B, one token, ms/token in attention, ie_attn_kv vs
         * ie_attn_split): 100 positions 0.67 vs 0.39, 600: 0.91 vs 0.88,
         * 900: 1.09 vs 1.09, 7300: 3.44 vs 7.43. */
        static int kv_min = -1;
        if (kv_min < 0) kv_min = getenv("IE_ATTN_KV_MIN") ? atoi(getenv("IE_ATTN_KV_MIN")) : 768;
        if (b->tr_on) ie_die("a tree verify below ie_attn_long's positions");
        if (b->attn_kv && T <= b->at_tmax && pos + T > (u32)kv_min) {
          u32 ch = ie_att_ch(pos), smax = ie_att_nsplit(pos + T - 1u);
          if (ie_att_ch(pos + T - 1u) != ch) ie_die("ie_attn_kv: the chunk depends on the position");
          if (T == 1u) GT = ogt ? b->arena + g->bufs[o->gt].off + o->gtoff + (size_t)t * g->bufs[o->gt].stride : NULL;
          else GT = ogt ? b->arena + g->bufs[o->gt].off + o->gtoff : NULL;
          u32 qst = g->bufs[o->a].stride, ost = g->bufs[o->b].stride, oqst = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
          u32 gst = o->gt >= 0 ? g->bufs[o->gt].stride : 0u;
          /* one token: the part area is C (as ie_attn_split); more: at_part, at_pstride floats per token */
          void *P = T == 1u ? C : (void *)b->at_part;
          u32 pst = T == 1u ? 0u : b->at_pstride, TT = T, nb = (nhd / nkv * T + 7u) / 8u;
          /* splits per workgroup: about 128 workgroups (2 per CU). Measured on the
           * R9700 (27B, one token): at 7300 positions 8 splits per workgroup
           * (116 workgroups) 3.44 ms/token in attention, 1 split 4.42; at 900
           * positions 1 split (116) 1.09, 8 splits 2.21. It does not change the result. */
          static int spw_env = -1;
          if (spw_env < 0) spw_env = getenv("IE_ATTN_SPW") ? atoi(getenv("IE_ATTN_SPW")) : 0;
          u32 spw = spw_env > 0 ? (u32)spw_env : (u32)(smax * nkv * nb / 128u);
          if (spw < 1u) spw = 1u;
          if (spw > 16u) spw = 16u;
          const u32 ngs = (smax + spw - 1u) / spw;
          void *args[] = {&A, &kc, &vc, &P, &Bout, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &smax, &ch,
                          &b->at_count, &Q, &GT, &gs, &qst, &ost, &oqst, &gst, &pst, &TT, &nb, &spw};
          launch(b, K_ATTN_KV, nkv * ngs * nb, args);
          break;
        }
        if (b->attn_split && T > 1) { /* verify: all tokens in one launch (ie_attn_split_t: bitwise equal per token) */
          u32 ch = ie_att_ch(pos), smax = ie_att_nsplit(pos + T - 1u);
          if (ie_att_ch(pos + T - 1u) != ch) ie_die("ie_attn_split_t: the chunk depends on the position");
          if (T > b->at_tmax) ie_die("ie_attn_split_t: %u tokens, room for %u", T, b->at_tmax);
          u32 qst = g->bufs[o->a].stride, ost = g->bufs[o->b].stride, oqst = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
          u32 gst = o->gt >= 0 ? g->bufs[o->gt].stride : 0u, pst = b->at_pstride;
          GT = ogt ? b->arena + g->bufs[o->gt].off + o->gtoff : NULL;
          void *args[] = {&A, &kc, &vc, &b->at_part, &Bout, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &smax, &ch,
                          &b->at_count, &Q, &GT, &gs, &qst, &ost, &oqst, &gst, &pst};
          launch_t(b, b->has_split_tp && ch <= 32u && asp_on() ? K_ATTN_SPLIT_TP : K_ATTN_SPLIT_T, nhd * smax, T, args);
          break;
        }
        if (b->attn_split) {
          u32 ch = ie_att_ch(pos), nsplit = ie_att_nsplit(pos);
          void *args[] = {&A, &kc, &vc, &C, &Bout, &pos, (void *)&hd, (void *)&nhd, (void *)&nkv, &nsplit, &ch, &b->at_count, &Q, &GT, &gs};
          launch(b, K_ATTN_SPLIT, nhd * nsplit, args);
          if (b->attn_check) {
            void *nq = NULL;
            void *a2[] = {&A, &kc, &vc, &C, &b->chk, &pos, (void *)&nctx, (void *)&hd, (void *)&nhd, (void *)&nkv, &nq, &GT, &gs};
            launch(b, K_ATTN, nhd, a2);
            const size_t nb = (size_t)nhd * hd * 4u;
            HIP(H.Memcpy(b->chk_a, B, nb, hipMemcpyDeviceToHost));
            HIP(H.Memcpy(b->chk_b, b->chk, nb, hipMemcpyDeviceToHost));
            double mx = 0, d = 0;
            for (u32 j = 0; j < nhd * hd; j++) {
              const double x = b->chk_b[j], y = b->chk_a[j];
              if (fabs(x) > mx) mx = fabs(x);
              if (fabs(x - y) > d) d = fabs(x - y);
            }
            if (mx > 0 && d / mx > b->chk_worst) b->chk_worst = d / mx;
            b->chk_n++;
          }
        } else {
          void *args[] = {&A, &kc, &vc, &C, &Bout, &pos, (void *)&nctx, (void *)&hd, (void *)&nhd, (void *)&nkv, &Q, &GT, &gs};
          launch(b, K_ATTN, nhd, args);
        }
        } while (0);
        if (b->kvrot) {
          void *GU = o->gt >= 0 ? b->arena + g->bufs[o->gt].off + o->gtoff + (Tr == 1u ? (size_t)t * g->bufs[o->gt].stride : 0u) : NULL;
          u32 gsu = o->gstride, ost = g->bufs[o->b].stride, oqst = o->qo >= 0 ? g->bufs[o->qo].stride : 0u;
          u32 gst = o->gt >= 0 ? g->bufs[o->gt].stride : 0u;
          void *QU = Qr;
          void *args[] = {&B, &QU, &GU, (void *)&hd, (void *)&nhd, &gsu, &ost, &oqst, &gst};
          launch_t(b, K_ATTN_UNROT, nhd, Tr, args);
        }
        break;
      }
      case OP_VCLIP: {
        if (o->b >= 0 && g->bufs[o->b].rows && T > g->bufs[o->b].rows)
          ie_die("OP_VCLIP: capped buffer %s (%u rows) hit at T=%u", g->bufs[o->b].name, g->bufs[o->b].rows, T);
        u32 nh = o->nh, qhd = o->qstr, norope = o->norope, win = o->win;
        u32 as = g->bufs[o->a].stride, bs = g->bufs[o->b].stride;
        float clamp = o->clamp, esc = o->escale;
        if (b->ink_graph_cap && T == 1u && b->k[K_INK_VCLIP_CTX_R2] && !mk.rec && (qhd == 128u || qhd == 16u) &&
            ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && (!w0 || ((uintptr_t)w0 & 15u) == 0u)) {
          u32 gx = (qhd == 128u) ? ((nh + 7u) / 8u) : ((nh + 63u) / 64u);
          if (gx > 256u) gx = 256u;
          if (!gx) gx = 1u;
          void *va[] = {&A, &B, &w0, &nh, &qhd, &clamp, &norope, &esc, &win, &b->ink_ctx_dev};
          launch(b, K_INK_VCLIP_CTX_R2, gx, va);
        } else if (b->k[K_INK_VCLIP] && mk_ok_k(K_INK_VCLIP) && (qhd == 128u || qhd == 16u) &&
            ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && (!w0 || ((uintptr_t)w0 & 15u) == 0u) &&
            (T == 1u || (((as | bs) & 15u) == 0u))) {
          u32 TT = T, total_h = T * nh;
          u32 gx = (qhd == 128u) ? ((total_h + 7u) / 8u) : ((total_h + 63u) / 64u);
          if (gx > 256u) gx = 256u;
          if (!gx) gx = 1u;
          void *va[] = {&A, &B, &w0, &nh, &qhd, &clamp, &norope, &esc, &win, &pos, &TT, &as, &bs};
          launch(b, K_INK_VCLIP, gx, va);
        } else {
          void *args[] = {&A, &B, &w0, &nh, &qhd, &clamp, &norope, &esc, &win, &pos, &as, &bs};
          launch_t(b, K_VCLIP, (nh + 7u) / 8u, T, args);
        }
        break;
      }
      case OP_ATTN_RES: {
        u32 M = o->nh, K = o->qstr, as = o->a >= 0 ? g->bufs[o->a].stride : 0u, cs = o->c >= 0 ? g->bufs[o->c].stride : 0u,
            bs = g->bufs[o->b].stride;
        int has_c = o->c >= 0;
        float *Qp = (float *)w0 + o->roff;
        void *args[] = {&A, &C, &Qp, &B, &M, &K, &n, &eps, &as, &cs, &bs, &has_c};
        const int ok_ar = b->k[K_INK_ATTN_RES] && mk_ok_k(K_INK_ATTN_RES) && M >= 1u && M <= 64u && K >= 1u && K <= 8u && n >= 1u &&
                          ((n & 3u) != 0u || ((!A || ((uintptr_t)A & 15u) == 0u) && (!has_c || ((uintptr_t)C & 15u) == 0u) &&
                                              ((uintptr_t)Qp & 15u) == 0u && ((uintptr_t)B & 15u) == 0u &&
                                              (T == 1u || ((!A || (as & 15u) == 0u) && (!has_c || (cs & 15u) == 0u) && (bs & 15u) == 0u))));
        launch_t(b, ok_ar ? K_INK_ATTN_RES : K_ATTN_RES, 1u, T, args);
        break;
      }
      case OP_LOOP_GATE: {
        void *GT = o->gt >= 0 ? b->arena + g->bufs[o->gt].off + o->gtoff + (T == 1u ? (size_t)t * g->bufs[o->gt].stride : 0u) : NULL;
        u32 as = g->bufs[o->a].stride, cs = g->bufs[o->c].stride, gs = g->bufs[o->gt].stride, bs = g->bufs[o->b].stride;
        if (b->k[K_INK_LOOP_GATE] && mk_ok_k(K_INK_LOOP_GATE) && (n & 3u) == 0u &&
            ((uintptr_t)A & 15u) == 0u && ((uintptr_t)C & 15u) == 0u && ((uintptr_t)GT & 15u) == 0u && ((uintptr_t)B & 15u) == 0u &&
            (T == 1u || (((as | cs | gs | bs) & 15u) == 0u))) {
          u32 TT = T, total4 = T * (n >> 2u);
          u32 gx = (T == 1u) ? ((total4 + 255u) / 256u) : ((total4 + 1023u) / 1024u);
          if (!gx) gx = 1u;
          void *la[] = {&A, &C, &GT, &B, &n, &TT, &as, &cs, &gs, &bs};
          launch(b, K_INK_LOOP_GATE, gx, la);
        } else {
          void *args[] = {&A, &C, &GT, &B, &n, &as, &cs, &gs, &bs};
          launch_t(b, K_LOOP_GATE, elem_groups, T, args);
        }
        break;
      }
      case OP_SCONV: {
        if (o->b >= 0 && g->bufs[o->b].rows && T > g->bufs[o->b].rows)
          ie_die("OP_SCONV: capped buffer %s (%u rows) hit at T=%u", g->bufs[o->b].name, g->bufs[o->b].rows, T);
        float *ring = b->sc_ring + (size_t)o->scoff * 4u;
        u32 nh = o->nh, as = g->bufs[o->a].stride, cs = o->c >= 0 ? g->bufs[o->c].stride : 0u, bs = g->bufs[o->b].stride;
        float esc = o->escale;
        u32 TT = T;
        if (b->tr_on && m->arch == ARCH_INKLING2 && b->ink_tree_nonlin) {
          if (!(b->ink_tree_split > 0u && b->ink_tree_split < T))
            ie_die("OP_SCONV: multi-depth tree requires bit 131/163 tree-aware sconv kernels");
          /* R32 exact 2-branch depth-1 tree sconv: Branch A [0..s-1] at pos, write x[0]->ring[pos%4], Branch B [s..T-1] at pos+1. */
          const u32 s_br = b->ink_tree_split, nb_br = T - s_br;
          const int use_ik = b->k[K_INK_SCONV] && mk_ok_k(K_INK_SCONV) && (n & 3u) == 0u &&
                             (!C || (nh > 0u && ((n / nh) & 3u) == 0u)) &&
                             ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && ((uintptr_t)w0 & 15u) == 0u &&
                             ((uintptr_t)ring & 15u) == 0u && (!C || ((uintptr_t)C & 15u) == 0u) &&
                             (((as | bs | (C ? cs : 0u)) & 15u) == 0u);
          u32 ta = s_br, tb = nb_br, t1 = 1u, pos_b = pos + 1u;
          void *aa[] = {&A, &w0, &C, &ring, &B, &n, &nh, &esc, &pos, &ta, &as, &cs, &bs};
          if (use_ik) launch_t(b, K_INK_SCONV, ((n >> 2u) + 255u) / 256u, (ta + 7u) / 8u, aa);
          else launch_t(b, K_SCONV, elem_groups, ta, aa);
          void *ra0[] = {&A, &ring, &n, &pos, &t1, &as};
          launch(b, K_SCONV_RING, elem_groups, ra0);
          void *Ab = (char *)A + (size_t)s_br * as;
          void *Bb = (char *)B + (size_t)s_br * bs;
          void *Cb = C ? ((char *)C + (size_t)s_br * cs) : NULL;
          void *ab[] = {&Ab, &w0, &Cb, &ring, &Bb, &n, &nh, &esc, &pos_b, &tb, &as, &cs, &bs};
          if (use_ik) launch_t(b, K_INK_SCONV, ((n >> 2u) + 255u) / 256u, (tb + 7u) / 8u, ab);
          else launch_t(b, K_SCONV, elem_groups, tb, ab);
          if (b->sc_defer) {
            float *hp = b->sc_hist + (size_t)o->scoff;
            u32 hrs = b->sc_hist_stride;
            void *ha[] = {&A, &hp, &n, &TT, &as, &hrs};
            launch_t(b, K_INK_SCONV_HIST_R4, ((n >> 2u) + 255u) / 256u, T, ha);
          }
          break;
        }
        void *args[] = {&A, &w0, &C, &ring, &B, &n, &nh, &esc, &pos, &TT, &as, &cs, &bs};
        if (b->ink_graph_cap && T == 1u && b->k[K_INK_SCONV_CTX_R2] && !mk.rec && (n & 3u) == 0u &&
            (!C || (nh > 0u && ((n / nh) & 3u) == 0u)) &&
            ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && ((uintptr_t)w0 & 15u) == 0u &&
            ((uintptr_t)ring & 15u) == 0u && (!C || ((uintptr_t)C & 15u) == 0u)) {
          void *ca[] = {&A, &w0, &C, &ring, &B, &n, &nh, &esc, &b->ink_ctx_dev};
          launch(b, K_INK_SCONV_CTX_R2, ((n >> 2u) + 255u) / 256u, ca);
        } else if (b->k[K_INK_SCONV] && mk_ok_k(K_INK_SCONV) && (n & 3u) == 0u && (!C || (nh > 0u && ((n / nh) & 3u) == 0u)) &&
            ((uintptr_t)A & 15u) == 0u && ((uintptr_t)B & 15u) == 0u && ((uintptr_t)w0 & 15u) == 0u &&
            ((uintptr_t)ring & 15u) == 0u && (!C || ((uintptr_t)C & 15u) == 0u) &&
            (T == 1u || (((as | bs | (C ? cs : 0u)) & 15u) == 0u))) {
          launch_t(b, K_INK_SCONV, ((n >> 2u) + 255u) / 256u, (T + 7u) / 8u, args);
        } else {
          launch_t(b, K_SCONV, elem_groups, T, args);
        }
        if (T > 1u) {
          if (b->sc_defer) {
            float *hp = b->sc_hist + (size_t)o->scoff;
            u32 hrs = b->sc_hist_stride;
            void *ha[] = {&A, &hp, &n, &TT, &as, &hrs};
            launch_t(b, K_INK_SCONV_HIST_R4, ((n >> 2u) + 255u) / 256u, T, ha);
          } else {
            void *ra[] = {&A, &ring, &n, &pos, &TT, &as};
            launch(b, K_SCONV_RING, elem_groups, ra);
          }
        }
        break;
      }
      case OP_REL_ATTN: {
        u32 kvi = o->kvi, kvlen = g->kv_len[kvi], nh = o->nh, d_rel = o->qstr, relext = m->rel_extent, win = o->win;
        if (__builtin_expect(b->kv_h2d_piped && kvi < 64u && b->kv_h2d_ev_valid[kvi], 0)) {
          HIP(H.StreamWaitEvent(cur_stream, b->kv_h2d_ev[kvi], 0));
          b->kv_h2d_ev_valid[kvi] = 0u;
        }
        void *kc = kv_ptr(b, 0, kvi, 0), *vc = kv_ptr(b, 1, kvi, 0);
        if (b->ink_glob_kv_mode == 2 && win == 0u && kvlen >= g->n_ctx) {
          u32 rot = b->ink_glob_kv_rot;
          if (T == 1u) {
            const int k_q4w = b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] ? K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17
                                                                             : K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15;
            if (ink_q4_wmma_t1() && b->k[k_q4w] && b->at_part && b->at_count &&
                ((uintptr_t)A & 15u) == 0u) {
              u32 np = pos + 1u, TT1 = 1u;
              u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
              u32 cap_sp = ink_q4_dec_maxsp();
              if (nsplit > cap_sp) nsplit = cap_sp;
              while (nsplit > 1u && (size_t)nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
              u32 qs = g->bufs[o->a].stride, rs = g->bufs[o->nq].stride, ss = g->bufs[o->res].stride, os = g->bufs[o->b].stride;
              u32 gs0 = 0u, oqs0 = 0u;
              void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
              void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT1, &kvlen, (void *)&hd, &nh,
                            (void *)&nkv, &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count,
                            &ag_nul, &oq_nul, &gs0, &oqs0, &rot};
              launch_t(b, k_q4w, nkv * nsplit, 1u, va);
            } else {
              const int use_fast = b->k[K_INK_REL_ATTN_DEC_GLOB_Q4_FAST_R15] != NULL;
              const u32 cap_sp = ink_q4_dec_maxsp();
              const int use_atp = use_fast && cap_sp > 64u && b->at_part && ((size_t)nh * cap_sp * 130u <= b->at_part_floats);
              void *part_p = use_atp ? (void *)b->at_part : C;
              u32 np = pos + 1u;
              u32 max_sp = use_atp ? cap_sp : (u32)(g->bufs[o->c].size / ((size_t)nh * (hd + 2u) * 4u));
              if (!use_atp && max_sp > 64u) max_sp = 64u;
              if (max_sp > cap_sp) max_sp = cap_sp;
              if (max_sp == 0u) max_sp = 1u;
              u32 nsplit = (np >= 128u && b->at_count) ? (np + 63u) / 64u : 1u;
              if (nsplit > max_sp) nsplit = max_sp;
              u32 ch = (np + nsplit - 1u) / nsplit;
              nsplit = (np + ch - 1u) / ch;
              void *ag_nul = NULL, *oq_nul = NULL;
              void *ga[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                            &relext, &win, &nsplit, &ch, &b->at_count, &ag_nul, &oq_nul, &rot};
              launch(b, use_fast ? K_INK_REL_ATTN_DEC_GLOB_Q4_FAST_R15 : K_INK_REL_ATTN_DEC_GLOB_Q4_R14, nkv * nsplit, ga);
            }
          } else {
            u32 qs = g->bufs[o->a].stride, rs = g->bufs[o->nq].stride, ss = g->bufs[o->res].stride, os = g->bufs[o->b].stride;
            u32 TT = T;
            if (T <= 16u && b->at_part && b->at_count) {
              if (b->tr_on && T <= 8u && b->k[K_INK_REL_ATTN_VER_GLOB_Q4_TREE_R16] &&
                  ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
                u32 np = pos + T;
                u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
                u32 vcap = ink_q4_ver_maxsp();
                if (nsplit > vcap) nsplit = vcap;
                while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
                void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
                u32 gs0 = 0u, oqs0 = 0u;
                uint64_t tmask = b->ink_tree_mask;
                u32 tdep = b->ink_tree_dep_pack;
                void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh,
                              (void *)&nkv, &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count,
                              &tmask, &tdep, &ag_nul, &oq_nul, &gs0, &oqs0, &rot};
                launch_t(b, K_INK_REL_ATTN_VER_GLOB_Q4_TREE_R16, nkv * nsplit, 1u, va);
              } else if ((b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] || b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15]) && !b->tr_on &&
                  ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
                const int k_q4w = b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] ? K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17
                                                                                 : K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15;
                for (u32 s0 = 0u; s0 < T; s0 += 8u) {
                  u32 sT = (T - s0 > 8u) ? 8u : (T - s0);
                  u32 spos = pos + s0;
                  void *A_s = (char *)A + (size_t)s0 * qs;
                  void *NQ_s = (char *)NQ + (size_t)s0 * rs;
                  void *R_s = (char *)R + (size_t)s0 * ss;
                  void *B_s = (char *)B + (size_t)s0 * os;
                  u32 np = spos + sT;
                  u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
                  u32 vcap = ink_q4_ver_maxsp();
                  if (nsplit > vcap) nsplit = vcap;
                  while (nsplit > 1u && (size_t)sT * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
                  void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
                  u32 gs0 = 0u, oqs0 = 0u;
                  void *va[] = {&A_s, &kc, &vc, &NQ_s, &w0, &R_s, &part_p, &B_s, &spos, &sT, &kvlen, (void *)&hd, &nh,
                                (void *)&nkv, &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count,
                                &ag_nul, &oq_nul, &gs0, &oqs0, &rot};
                  launch_t(b, k_q4w, nkv * nsplit, 1u, va);
                }
              } else {
                u32 np = pos + T;
                u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
                if (nsplit > 64u) nsplit = 64u;
                while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
                void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
                u32 gs0 = 0u, oqs0 = 0u;
                void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                              &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag_nul, &oq_nul, &gs0, &oqs0, &rot};
                launch_t(b, K_INK_REL_ATTN_VER_GLOB_Q4_R14, nkv * nsplit, (T + 3u) / 4u, va);
              }
            } else {
              const u32 ntile = (T + 31u) / 32u;
              u32 pf_nsplit = 0u;
              if (b->k[K_INK_REL_ATTN_PF_SPLIT_GLOB_Q4_R15] && !mk.rec && T >= 17u && T <= 256u &&
                  pos >= ink_pf_split_min_pos() && b->at_part && b->at_count &&
                  ntile * nkv <= m->n_head * b->at_tmax) {
                u32 max_sp = (u32)(b->at_part_floats / ((size_t)T * nh * 132u));
                if (max_sp > 16u) max_sp = 16u;
                u32 sp = (256u + ntile * nkv - 1u) / (ntile * nkv);
                if (sp < 2u) sp = 2u;
                if (sp > max_sp) sp = max_sp;
                if (sp >= 2u) pf_nsplit = sp;
              }
              if (pf_nsplit >= 2u) {
                void *part_p = (void *)b->at_part;
                void *sa[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                              &d_rel, &relext, &win, &pf_nsplit, &qs, &rs, &ss, &os, &b->at_count, &rot};
                launch_t(b, K_INK_REL_ATTN_PF_SPLIT_GLOB_Q4_R15, ntile * pf_nsplit, nkv, sa);
              } else if (b->k[K_INK_REL_ATTN_PF_FAR_GLOB_Q4_R15] && b->k[K_INK_REL_ATTN_PF_NEAR_GLOB_Q4_R15] &&
                         !mk.rec && pos >= ink_pf_far_min_pos() && b->at_part &&
                         (size_t)T * nh * 132u <= b->at_part_floats) {
                void *part_p = (void *)b->at_part;
                void *fa[] = {&A, &kc, &vc, &R, &part_p, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv, &relext,
                              &qs, &ss, &rot};
                void *na[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                              &d_rel, &relext, &win, &qs, &rs, &ss, &os, &rot};
                launch_t(b, K_INK_REL_ATTN_PF_FAR_GLOB_Q4_R15, ntile, nkv, fa);
                launch_t(b, K_INK_REL_ATTN_PF_NEAR_GLOB_Q4_R15, ntile, nkv, na);
              } else {
                const int kp = b->k[K_INK_REL_ATTN_PF_GLOB_Q4_FAST_R15] ? K_INK_REL_ATTN_PF_GLOB_Q4_FAST_R15
                                                                        : K_INK_REL_ATTN_PF_GLOB_Q4_R14;
                void *pa[] = {&A, &kc, &vc, &NQ, &w0, &R, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                              &relext, &win, &qs, &rs, &ss, &os, &rot};
                launch_t(b, kp, ntile, nkv, pa);
              }
            }
          }
          break;
        }
        if (T > 1u) {
          u32 qs = g->bufs[o->a].stride, rs = g->bufs[o->nq].stride, ss = g->bufs[o->res].stride, os = g->bufs[o->b].stride;
          u32 TT = T;
          void *args[] = {&A, &kc, &vc, &NQ, &w0, &R, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                          &relext, &win, &qs, &rs, &ss, &os};
          if (b->tr_on && win == 0u && pos >= 2048u && b->k[K_INK_REL_ATTN_VER_GLOB_WMMA_TREE_R12] &&
              !b->kvq8 && !b->kvq4 && !mk.rec && T >= 2u && T <= 8u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && b->at_part && b->at_count &&
              ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            u32 np = pos + T;
            u32 nsplit = (np >= 256u) ? (np + 255u) / 256u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
            void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
            u32 gs0 = 0u, oqs0 = 0u;
            uint64_t tmask = b->ink_tree_mask;
            u32 tdep = b->ink_tree_dep_pack;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &tmask, &tdep,
                          &ag_nul, &oq_nul, &gs0, &oqs0};
            launch_t(b, K_INK_REL_ATTN_VER_GLOB_WMMA_TREE_R12, nkv * nsplit, 1u, va);
          } else if (b->tr_on && b->k[K_INK_REL_ATTN_VER_TREE_R8] && !b->kvq8 && !b->kvq4 && !mk.rec &&
              T >= 2u && T <= 8u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            u32 np_pfx = (win > 0u && pos + T > win) ? win : pos;
            u32 nsplit = (np_pfx >= 128u && b->at_part && b->at_count) ? (np_pfx + 63u) / 64u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
            void *part_p = (void *)b->at_part;
            uint64_t tmask = b->ink_tree_mask;
            u32 tdep = b->ink_tree_dep_pack;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &tmask, &tdep};
            launch_t(b, K_INK_REL_ATTN_VER_TREE_R8, nkv * nsplit, T, va);
          } else if (((ink_h21_mode() == 1 && (b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_WMMA_R11]) && T <= 8u) ||
                      (ink_h21_mode() == 2 && (b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_QT2_R11]) && T <= 16u) ||
                      (ink_h21_mode() == 3 && b->k[K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16] && T <= 16u)) &&
              !b->kvq8 && !b->kvq4 && !mk.rec && !b->tr_on &&
              win > 0u && T >= 2u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && b->at_part && b->at_count &&
              ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            const int hm = ink_h21_mode();
            const int use_qtile_ex = (hm == 3 && b->k[K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16] != NULL);
            const int use_wmma = (!use_qtile_ex && hm == 1 && T <= 8u &&
                                  (b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_WMMA_R11]));
            u32 np_u = use_qtile_ex ? ((pos + T > win) ? (win + 3u) : (pos + T))
                                    : ((pos + T > win) ? (win + T) : (pos + T));
            u32 nsplit = (np_u >= 128u) ? (np_u + 63u) / 64u : 1u;
            const u32 sp_cap = use_qtile_ex ? 64u : 16u;
            if (nsplit > sp_cap) nsplit = sp_cap;
            while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
            void *part_p = (void *)b->at_part, *ag_nul = NULL, *oq_nul = NULL;
            u32 gs0 = 0u, oqs0 = 0u;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag_nul, &oq_nul, &gs0, &oqs0};
            if (use_qtile_ex) launch_t(b, K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16, nkv * nsplit, (T + 3u) / 4u, va);
            else if (use_wmma) launch_t(b, b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] ? K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16 : K_INK_REL_ATTN_VER_SWA_WMMA_R11, nkv * nsplit, 1u, va);
            else launch_t(b, b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] ? K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16 : K_INK_REL_ATTN_VER_SWA_QT2_R11, nkv * nsplit, (T + 1u) / 2u, va);
          } else if (b->k[K_INK_REL_ATTN_VER_SWA_QTILE_R7] && !b->kvq8 && !b->kvq4 && mk_ok_k(K_INK_REL_ATTN_VER_SWA_QTILE_R7) &&
              win > 0u && T >= 2u && T <= 16u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            u32 np_u = (pos + T > win) ? (win + 3u) : (pos + T);
            u32 nsplit = (np_u >= 128u && b->at_part && b->at_count) ? (np_u + 63u) / 64u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            void *part_p = (void *)b->at_part;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count};
            launch_t(b, K_INK_REL_ATTN_VER_SWA_QTILE_R7, nkv * nsplit, (T + 3u) / 4u, va);
          } else if (b->k[K_INK_REL_ATTN_VER_GLOB_WMMA_R7] && !b->kvq8 && !b->kvq4 && !mk.rec && !b->tr_on &&
              win == 0u && pos >= 2048u && T >= 2u && T <= (ink_ver_slice8() ? 16u : 8u) && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            for (u32 s0 = 0u; s0 < T; s0 += 8u) {
              u32 sT = (T - s0 > 8u) ? 8u : (T - s0);
              u32 spos = pos + s0;
              void *A_s = (char *)A + (size_t)s0 * qs;
              void *NQ_s = (char *)NQ + (size_t)s0 * rs;
              void *R_s = (char *)R + (size_t)s0 * ss;
              void *B_s = (char *)B + (size_t)s0 * os;
              u32 np = spos + sT;
              u32 nsplit = (np >= 256u && b->at_part && b->at_count) ? (np + 255u) / 256u : 1u;
              if (nsplit > 64u) nsplit = 64u;
              while (nsplit > 1u && (size_t)sT * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
              void *part_p = (void *)b->at_part;
              void *va[] = {&A_s, &kc, &vc, &NQ_s, &w0, &R_s, &part_p, &B_s, &spos, &sT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                            &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count};
              launch_t(b, K_INK_REL_ATTN_VER_GLOB_WMMA_R7, nkv * nsplit, 1u, va);
            }
          } else if (b->k[K_INK_REL_ATTN_VER_QTILE_R6] && !b->kvq8 && !b->kvq4 && mk_ok_k(K_INK_REL_ATTN_VER_QTILE_R6) &&
              win == 0u && pos >= ink_qtile_min() && T >= 2u && T <= 16u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            u32 np = pos + T;
            u32 nsplit = (np >= 128u && b->at_part && b->at_count) ? (np + 63u) / 64u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            void *part_p = (void *)b->at_part;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count};
            launch_t(b, K_INK_REL_ATTN_VER_QTILE_R6, nkv * nsplit, (T + 3u) / 4u, va);
          } else if (b->k[K_INK_REL_ATTN_VER_R4] && !b->kvq8 && !b->kvq4 && mk_ok_k(K_INK_REL_ATTN_VER_R4) &&
              T >= 2u && T <= 16u && hd == 128u && d_rel == 16u && nkv > 0u &&
              nh == nkv * 3u && kvlen > 0u && ((qs | os) & 15u) == 0u && ((uintptr_t)A & 15u) == 0u) {
            u32 np = (win > 0u && pos + T > win) ? win : (pos + T);
            u32 nsplit = (np >= 128u && b->at_part && b->at_count) ? (np + 63u) / 64u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            void *part_p = (void *)b->at_part;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count};
            launch_t(b, K_INK_REL_ATTN_VER_R4, nkv * nsplit, T, va);
          } else if (b->k[K_INK_REL_ATTN_PF_SPLIT_R7] && !b->kvq8 && !b->kvq4 && !mk.rec &&
              win == 0u && pos >= 2048u && T >= 17u && T <= 96u && hd == 128u && d_rel == 16u &&
              nkv > 0u && nh == nkv * 3u && kvlen > 0u && b->at_part && b->at_count &&
              ((T + 31u) / 32u) * nkv <= m->n_head * b->at_tmax) {
            const u32 ntile = (T + 31u) / 32u;
            u32 nsplit = (128u + ntile * nkv - 1u) / (ntile * nkv);
            if (nsplit < 2u) nsplit = 2u;
            if (nsplit > 8u) nsplit = 8u;
            while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit--;
            if (nsplit >= 2u) {
              void *part_p = (void *)b->at_part;
              void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                            &d_rel, &relext, &win, &nsplit, &qs, &rs, &ss, &os, &b->at_count};
              launch_t(b, K_INK_REL_ATTN_PF_SPLIT_R7, ntile * nsplit, nkv, va);
            } else {
              const int ka = b->k[K_INK_REL_ATTN_PF_SWA_FAST_R17] ? K_INK_REL_ATTN_PF_SWA_FAST_R17
                           : (b->k[K_INK_REL_ATTN_PF_SB_POLY_R13] ? K_INK_REL_ATTN_PF_SB_POLY_R13
                           : (b->k[K_INK_REL_ATTN_PF_SB_R10] ? K_INK_REL_ATTN_PF_SB_R10
                           : (b->k[K_INK_REL_ATTN_PF_R7] ? K_INK_REL_ATTN_PF_R7
                           : (b->k[K_INK_REL_ATTN_PF_R3] ? K_INK_REL_ATTN_PF_R3 : K_INK_REL_ATTN_PF))));
              launch_t(b, ka, ntile, nkv, args);
            }
          } else if ((b->k[K_INK_REL_ATTN_PF_FAR_POLY_R13] || b->k[K_INK_REL_ATTN_PF_FAR_R10]) && b->k[K_INK_REL_ATTN_PF_NEAR_MERGE_R10] &&
              !b->kvq8 && !b->kvq4 && !mk.rec && win == 0u && pos >= 2048u && T > 1u &&
              hd == 128u && d_rel == 16u && nkv > 0u && nh == nkv * 3u && kvlen > 0u &&
              b->at_part && (size_t)T * nh * 130u <= b->at_part_floats) {
            void *part_p = (void *)b->at_part;
            const u32 ntile = (T + 31u) / 32u;
            void *fa[] = {&A, &kc, &vc, &R, &part_p, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv, &relext, &qs, &ss};
            void *na[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &B, &pos, &TT, &kvlen, (void *)&hd, &nh, (void *)&nkv,
                          &d_rel, &relext, &win, &qs, &rs, &ss, &os};
            launch_t(b, b->k[K_INK_REL_ATTN_PF_FAR_POLY_R13] ? K_INK_REL_ATTN_PF_FAR_POLY_R13 : K_INK_REL_ATTN_PF_FAR_R10, ntile, nkv, fa);
            launch_t(b, K_INK_REL_ATTN_PF_NEAR_MERGE_R10, ntile, nkv, na);
          } else if ((b->k[K_INK_REL_ATTN_PF_SWA_FAST_R17] || b->k[K_INK_REL_ATTN_PF_SB_POLY_R13] || b->k[K_INK_REL_ATTN_PF_SB_R10] || b->k[K_INK_REL_ATTN_PF_R7] || b->k[K_INK_REL_ATTN_PF_R3] || b->k[K_INK_REL_ATTN_PF]) &&
              !b->kvq8 && !b->kvq4 && !mk.rec && hd == 128u && d_rel == 16u && nkv > 0u && nh == nkv * 3u && kvlen > 0u) {
            const int ka = b->k[K_INK_REL_ATTN_PF_SWA_FAST_R17] ? K_INK_REL_ATTN_PF_SWA_FAST_R17
                         : (b->k[K_INK_REL_ATTN_PF_SB_POLY_R13] ? K_INK_REL_ATTN_PF_SB_POLY_R13
                         : (b->k[K_INK_REL_ATTN_PF_SB_R10] ? K_INK_REL_ATTN_PF_SB_R10
                         : (b->k[K_INK_REL_ATTN_PF_R7] ? K_INK_REL_ATTN_PF_R7
                         : (b->k[K_INK_REL_ATTN_PF_R3] ? K_INK_REL_ATTN_PF_R3 : K_INK_REL_ATTN_PF))));
            launch_t(b, ka, (T + 31u) / 32u, nkv, args);
          } else {
            launch_t(b, K_REL_ATTN_PF, (T + 7u) / 8u, nh, args);
          }
        } else {
          u32 np = (win > 0u && pos + 1u > win) ? win : (pos + 1u);
          u32 max_sp = (u32)(g->bufs[o->c].size / ((size_t)nh * (hd + 2u) * 4u));
          if (max_sp > 64u) max_sp = 64u;
          if (max_sp == 0u) max_sp = 1u;
          if (b->ink_graph_cap && b->k[K_INK_REL_ATTN_DEC_CTX_R2] && !b->kvq8 && !b->kvq4 && !mk.rec &&
              hd == 128u && d_rel == 16u && nkv > 0u && nh == 3u * nkv && kvlen > 0u) {
            u32 nsplit = win > 0u ? b->ink_swa_nsplit : b->ink_glob_nsplit;
            if (nsplit > max_sp) nsplit = max_sp;
            if (!nsplit) nsplit = 1u;
            void *ca[] = {&A, &kc, &vc, &NQ, &w0, &R, &C, &B, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                          &relext, &win, &nsplit, &b->at_count, &b->ink_ctx_dev};
            launch(b, K_INK_REL_ATTN_DEC_CTX_R2, nkv * nsplit, ca);
          } else if (win == 0u && b->k[K_INK_REL_ATTN_DEC_GLOB_R11] && !b->kvq8 && !b->kvq4 && !mk.rec &&
                     hd == 128u && d_rel == 16u && nkv > 0u && nh == 3u * nkv && kvlen > 0u) {
            u32 nsplit = (np >= 128u && b->at_count) ? (np + 63u) / 64u : 1u;
            if (nsplit > max_sp) nsplit = max_sp;
            u32 ch = (np + nsplit - 1u) / nsplit;
            nsplit = (np + ch - 1u) / ch;
            void *ag_nul = NULL, *oq_nul = NULL;
            void *ga[] = {&A, &kc, &vc, &NQ, &w0, &R, &C, &B, &pos, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                          &relext, &win, &nsplit, &ch, &b->at_count, &ag_nul, &oq_nul};
            launch(b, K_INK_REL_ATTN_DEC_GLOB_R11, nkv * nsplit, ga);
          } else {
            const int use_dec = b->k[K_INK_REL_ATTN_DEC] && !b->kvq8 && !b->kvq4 && mk_ok_k(K_INK_REL_ATTN_DEC) &&
                                hd == 128u && d_rel == 16u && nkv > 0u && nh == 3u * nkv;
            u32 nsplit = use_dec ? ((np >= 128u && b->at_count) ? (np + 63u) / 64u : 1u)
                                 : ((np >= 256u && b->at_count) ? (np + 127u) / 128u : 1u);
            if (nsplit > max_sp) nsplit = max_sp;
            u32 ch = (np + nsplit - 1u) / nsplit;
            nsplit = (np + ch - 1u) / ch;
            void *args[] = {&A, &kc, &vc, &NQ, &w0, &R, &C, &B, &pos, &kvlen, (void *)&hd, &nh, (void *)&nkv, &d_rel,
                            &relext, &win, &nsplit, &ch, &b->at_count};
            if (use_dec) launch(b, K_INK_REL_ATTN_DEC, nkv * nsplit, args);
            else launch(b, K_REL_ATTN, nh * nsplit, args);
          }
        }
        break;
      }
      case OP_SITU: {
        if (g->bufs[o->a].rows && T > g->bufs[o->a].rows)
          ie_die("OP_SITU: exp_gu capped to %u rows (T=%u) without R6 fusion", g->bufs[o->a].rows, T);
        u32 as = o->astr, qs = o->bstr;
        void *Bout = o->b >= 0 ? B : (Q ? NULL : A);
        u32 bs = o->b >= 0 ? (g->bufs[o->b].stride / o->nh) : (Q ? 0u : as);
        float beta = o->clamp, lbeta = o->lam;
        if (T > 1u && (g->bufs[o->a].stride != o->nh * as || (o->qo >= 0 && g->bufs[o->qo].stride != o->nh * qs)))
          ie_die("expert SITU of a chunk: token strides %u, %u (slots %u, %u)", g->bufs[o->a].stride,
                 o->qo >= 0 ? g->bufs[o->qo].stride : 0u, as, qs);
        void *args[] = {&A, &Bout, &Q, &n, &as, &bs, &qs, &beta, &lbeta};
        if (b->k[K_INK_SITU] && mk_ok_k(K_INK_SITU) && (n & 31u) == 0u && (as & 15u) == 0u &&
            (!Bout || (bs & 15u) == 0u) && (!Q || (qs & 3u) == 0u)) {
          const u32 gx = (o->nh * T >= 32u) ? 1u : (((n >> 5u) + 31u) / 32u);
          launch_t(b, K_INK_SITU, gx, o->nh * T, args);
        } else {
          launch_t(b, K_SITU, elem_groups, o->nh * T, args);
        }
        break;
      }
      case OP_LOGIT_CAP: {
        u32 unpad = o->nh, as = g->bufs[o->a].stride, bs = g->bufs[o->b].stride;
        float cap = o->clamp;
        void *args[] = {&A, &B, &n, &unpad, &cap, &as, &bs};
        launch_t(b, K_LOGIT_CAP, elem_groups, T, args);
        break;
      }
      case OP_ARGMAX: {
        if (b->skip_argmax && i < g->n_main) break; /* sampled run: the top K is taken instead, the MTP head's argmax still runs */
        u32 ng = ARGMAX_GROUPS;
        void *args[] = {&A, &n, &B, &b->am_part, &b->am_count, &ng};
        launch(b, K_ARGMAX, ng, args);
        break;
      }
    }
  }
}

/* IE_DUMP_GPU_OPS=1: print every op's output like the CPU backend's IE_DUMP_OPS,
 * to find the first op where the two backends disagree (debug only). */
static void dump_gpu_op(gpu_backend *b, uint32_t i, u32 t) {
  const graph *g = b->g;
  const op *o = &g->ops[i];
  /* the op's own output: OP_ADD writes c, OP_GATE rewrites a, the rest write b */
  const int to_c = o->kind == OP_ADD, to_a = o->kind == OP_GATE;
  const int ob = to_c ? o->c : to_a ? o->a : (o->b >= 0 ? o->b : o->a);
  if (ob < 0 || o->n == 0) return;
  const u32 oo = to_c ? o->coff : to_a ? o->aoff : (o->b >= 0 ? o->boff : o->aoff);
  const size_t off = oo + (size_t)buf_row(&g->bufs[ob], t) * g->bufs[ob].stride;
  u32 n = o->n;
  if (g->bufs[ob].size <= oo) return;
  if (n > 1024u) n = 1024u; /* the CPU dump prints the same 1024 floats */
  if (n > (g->bufs[ob].size - oo) / 4u) n = (g->bufs[ob].size - oo) / 4u;
  float *h = (float *)malloc((size_t)n * 4);
  if (!h) return;
  HIP(H.DeviceSynchronize());
  HIP(H.Memcpy(h, b->arena + g->bufs[ob].off + off, (size_t)n * 4, hipMemcpyDeviceToHost));
  double ss = 0.0;
  for (u32 j = 0; j < n; j++) ss += (double)h[j] * h[j];
  fprintf(stderr, "gop %3u kind %3u layer %2d n %5u |out| %.6g [", i, o->kind, o->layer, n, sqrt(ss));
  for (u32 j = 0; j < n && j < 4; j++) fprintf(stderr, " %.6g", h[j]);
  fprintf(stderr, "]");
  if (o->qo >= 0 && o->n % 32u == 0u) { /* fingerprint of the fused Q8 copy */
    const u32 nb = o->n / 32u;
    uint8_t *qh = (uint8_t *)malloc(40u * nb);
    if (qh) {
      HIP(H.Memcpy(qh, b->arena + g->bufs[o->qo].off, 40u * (size_t)nb, hipMemcpyDeviceToHost));
      u32 hh = 2166136261u; double ds = 0.0; unsigned long long sa = 0;
      for (u32 j = 0; j < 32u * nb; j++) hh = (hh ^ qh[j]) * 16777619u;
      for (u32 b2 = 0; b2 < nb; b2++) {
        float d2; u32 a2;
        memcpy(&d2, qh + 32u * nb + 4u * b2, 4); memcpy(&a2, qh + 36u * nb + 4u * b2, 4);
        ds += d2; sa += a2;
      }
      fprintf(stderr, " q8 %u %08x %.9g %llu", nb, hh, ds, sa);
    }
    free(qh);
  }
  fprintf(stderr, "\n");
  free(h);
}

static int gdn_eager_replay(void) {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("IE_GDN_EAGER_REPLAY");
    on = e != NULL && e[0] != '0';
  }
  return on;
}

static void gpu_flush_gdn_replay(gpu_backend *b) {
  if (!b->lazy_mask || !b->lazy_rec) return;
  const model *m = b->m;
  uint64_t sls = (uint64_t)m->n_vh * m->sd * m->sd, rls = b->lazy_rls;
  u32 nv = m->n_vh, mask = b->lazy_mask;
  void *rec = b->lazy_rec;
  b->lazy_mask = 0;
  b->lazy_rec = NULL;
  if (mk.n) mk_flush();
  const int saved_rec = mk.rec;
  mk.rec = 0;
  void *args[] = {&b->st, &rec, &nv, &mask, &sls, &rls};
  launch(b, K_GDN_REPLAY, m->n_rec * nv, args);
  mk.rec = saved_rec;
}

static u32 mtp_prenorm_fuse(gpu_backend *b, u32 i, u32 i1, const u32 *toks, u32 T) {
  const graph *g = b->g;
  const model *m = b->m;
  static int on = -1;
  if (on < 0) on = !(getenv("IE_MTP_PRENORM") && getenv("IE_MTP_PRENORM")[0] == '0');
  if (!on || !b->has_mtp_prenorm || g->mtp_h < 0 || mk.rec) return 0;
  /* Case 1 (T <= 16, i == n_main): fuse OP_EMBED + OP_RMSNORM(e) + OP_RMSNORM(h) [+ OP_QUANT(cat)].
   * Case 2 (T > 16, i == n_main + 1): OP_EMBED already ran; fuse OP_RMSNORM(e) + OP_RMSNORM(h) [+ OP_QUANT(cat)]. */
  const int with_emb = (i == g->n_main && T >= 1u && T <= 16u);
  if (!with_emb && !(i == g->n_main + 1u && T > 16u)) return 0;
  const u32 ir = with_emb ? i + 1u : i;
  if (ir + 1u >= i1) return 0;
  const op *o0 = with_emb ? &g->ops[i] : NULL;
  const op *o1 = &g->ops[ir], *o2 = &g->ops[ir + 1u];
  if (o0 && (o0->kind != OP_EMBED || o0->a != o1->a || o0->aoff != 0u || o0->n != o1->n)) return 0;
  u32 dim = o1->n;
  if (!dim || (dim & 31u) != 0u) return 0;
  if (o1->kind != OP_RMSNORM || o1->aoff != 0u || o1->boff != 0u || o1->qo >= 0 || !b->d[ir].w0) return 0;
  if (o2->kind != OP_RMSNORM || o2->a != g->mtp_h || o2->aoff != 0u || o2->b != o1->b || o2->boff != dim * 4u ||
      o2->n != dim || o2->qo >= 0 || !b->d[ir + 1u].w0)
    return 0;
  const op *o3 = (ir + 2u < i1 && g->ops[ir + 2u].kind == OP_QUANT && g->ops[ir + 2u].a == o1->b &&
                  g->ops[ir + 2u].aoff == 0u && g->ops[ir + 2u].boff == 0u && g->ops[ir + 2u].n == 2u * dim)
                     ? &g->ops[ir + 2u]
                     : NULL;
  const u32 n_ops = (with_emb ? 3u : 2u) + (o3 ? 1u : 0u);
  u32 tok_kind = 0u;
  void *tw0 = NULL, *tw1 = NULL;
  float escale = 1.0f;
  if (with_emb) {
    const mat *tm = o0->w ? o0->w : &m->tok;
    tw0 = o0->w ? b->d[i].w0 : b->tok0;
    tw1 = o0->w ? b->d[i].w1 : b->tok1;
    escale = o0->escale > 0.0f ? o0->escale : 1.0f;
    tok_kind = tm->kind == MAT_Q4 ? 1u : tm->kind == MAT_Q8 ? 2u : tm->kind == MAT_F32 ? 3u : 0u;
    if (!tok_kind) return 0;
    if (tok_kind == 3u && (((uintptr_t)tw0 & 15u) != 0u || (dim & 3u) != 0u)) return 0;
  }
  int cat_live = !o3 || !deadb_on() || o1->b == g->mtp_r || o1->b == g->mtp_a || o1->b == g->mtp_y;
  int e_live = 0;
  for (u32 j = i + n_ops; j < g->n_ops; j++) {
    const op *p = &g->ops[j];
    if (p->a == o1->b || p->b == o1->b || p->c == o1->b || p->res == o1->b || p->gt == o1->b) cat_live = 1;
    if (with_emb && (p->a == o0->a || p->b == o0->a || p->c == o0->a || p->res == o0->a || p->gt == o0->a)) e_live = 1;
  }
  if (with_emb && (o0->a == g->mtp_r || o0->a == g->mtp_a || o0->a == g->mtp_y)) e_live = 1;
  if (cat_live && (!buf_disjoint(g, o2->a, o1->b) || (!with_emb && !buf_disjoint(g, o1->a, o1->b)))) return 0;
  if (o3 && (!buf_disjoint(g, o2->a, o3->b) || (!with_emb && !buf_disjoint(g, o1->a, o3->b)))) return 0;
  if (cat_live && o3 && !buf_disjoint(g, o1->b, o3->b)) return 0;
  if (e_live && (!buf_disjoint(g, o2->a, o0->a) || (cat_live && !buf_disjoint(g, o0->a, o1->b)) || (o3 && !buf_disjoint(g, o0->a, o3->b))))
    return 0;
  void *E_in = with_emb ? NULL : (void *)(b->arena + g->bufs[o1->a].off);
  void *E_out = (with_emb && e_live) ? (void *)(b->arena + g->bufs[o0->a].off) : NULL;
  void *H_in = b->arena + g->bufs[o2->a].off;
  void *ew = b->d[ir].w0, *hw = b->d[ir + 1u].w0;
  void *cat = cat_live ? (void *)(b->arena + g->bufs[o1->b].off) : NULL;
  void *catq = o3 ? (void *)(b->arena + g->bufs[o3->b].off) : NULL;
  u32 es = g->bufs[o1->a].stride, hs = g->bufs[o2->a].stride, cs = g->bufs[o1->b].stride, qs = o3 ? g->bufs[o3->b].stride : 0u;
  if (((uintptr_t)H_in & 15u) || (hs & 15u) || ((uintptr_t)ew & 15u) || ((uintptr_t)hw & 15u)) return 0;
  if (E_in && (((uintptr_t)E_in & 15u) || (es & 15u))) return 0;
  if (E_out && (((uintptr_t)E_out & 15u) || (es & 15u))) return 0;
  if (cat && (((uintptr_t)cat & 15u) || (cs & 15u))) return 0;
  float eps = m->eps;
  uint64_t tp[8] = {0};
  if (with_emb)
    for (u32 t = 0; t < T; t++) tp[t >> 1] |= (uint64_t)toks[t] << (32u * (t & 1u));
  void *args[] = {&E_in, &E_out, &H_in, &ew, &hw, &cat, &catq, &tw0, &tw1, &dim, &eps, &escale, &tok_kind,
                  &es, &hs, &cs, &qs, &tp[0], &tp[1], &tp[2], &tp[3], &tp[4], &tp[5], &tp[6], &tp[7]};
  tr_span(g, i, n_ops);
  launch_t(b, K_MTP_PRENORM_Q8, 2u * ((dim + 1023u) / 1024u), T, args);
  return n_ops;
}

/* IE_INKLING_T1_FUSE=MASK (default 0): the fused kernels that so far run for prompt chunks and verifies only, also
 * for one token (a decode step, a draft of the main model, a one-token verify). They do not change what the GPU
 * computes per step, they are fewer launches: 1 the loop controller's two norms and their Q8 copy
 * (ie_inkling_lc_prenorm_q8_r2, 2 launches less per controller, 96 controllers per token), 2 its gate
 * (ie_inkling_lc_wfg_gate_r2, 2 less), 4 the K/V conv, clip and store (ie_inkling_kv_sconv_vclip_store_r2, bit 25 of
 * IE_INKLING_KERNEL_MASK, 4 or 5 less per layer visit), 8 a conv with its residual add (ie_inkling_sconv_add_r2). */
static unsigned ink_t1_fuse(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_INKLING_T1_FUSE");
    v = e ? (int)(strtoul(e, NULL, 0) & 15u) : 0;
    if (v) fprintf(stderr, "gpu: inkling fused kernels for one token: mask %d (IE_INKLING_T1_FUSE)\n", v);
  }
  return (unsigned)v;
}

static void hip_h2d_staged_async(gpu_backend *b, void *dst, const void *src, size_t bytes) {
  if (!bytes) return;
  if (b->stage_pending && b->stage_ev) {
    HIP(H.EventSynchronize(b->stage_ev));
    b->stage_pending = 0;
  }
  if (bytes > b->stage_pin_cap) {
    if (b->stage_pin) H.HostFree(b->stage_pin), b->stage_pin = NULL, b->stage_pin_cap = 0u;
    size_t cap = bytes < 65536u ? 65536u : bytes;
    if (H.HostMalloc(&b->stage_pin, cap, 0) == 0 && b->stage_pin) b->stage_pin_cap = cap;
    else b->stage_pin = NULL, b->stage_pin_cap = 0u;
  }
  if (!b->stage_pin) {
    HIP(H.Memcpy(dst, src, bytes, hipMemcpyHostToDevice));
    return;
  }
  if (!b->stage_ev) HIP(ie_event_create_notiming(&b->stage_ev));
  memcpy(b->stage_pin, src, bytes);
  HIP(H.MemcpyAsync(dst, b->stage_pin, bytes, hipMemcpyHostToDevice, cur_stream));
  HIP(H.EventRecord(b->stage_ev, cur_stream));
  b->stage_pending = 1;
}

static void ink_moe_cache_flush_pf(ink_moe_cache_layer *C, int merge_scores) {
  if (C->pf_offs_pending) {
    HIP(H.EventSynchronize(C->pf_offs_ev));
    for (u32 e = 0u; e < C->n_exp; e++) {
      const u32 lo = C->pf_offs_pin[e], hi = C->pf_offs_pin[e + 1u];
      if (hi > lo) C->pf_freq[e] += (uint64_t)(hi - lo);
    }
    C->pf_offs_pending = 0;
    C->pf_dirty = 1;
  }
  if (merge_scores && C->pf_dirty) {
    uint64_t max_f = 0ULL;
    for (u32 e = 0u; e < C->n_exp; e++)
      if (C->pf_freq[e] > max_f) max_f = C->pf_freq[e];
    if (max_f > 0ULL) {
      for (u32 e = 0u; e < C->n_exp; e++) {
        const u32 add = (u32)((C->pf_freq[e] * 64ULL) / max_f);
        const u32 ns = C->score[e] + add;
        C->score[e] = ns > 128u ? 128u : ns;
        C->pf_freq[e] = 0ULL;
      }
    }
    const u32 pin_req = ink_h38_pin_hot_req();
    if (pin_req > 0u && C->n_slots >= 4u) {
      u32 pin_k = (pin_req == 1u) ? (C->n_slots / 4u) : pin_req;
      if (pin_k < 1u) pin_k = 1u;
      if (pin_k > C->n_slots / 2u) pin_k = C->n_slots / 2u;
      memset(C->hot_pin, 0, C->n_exp);
      for (u32 p = 0u; p < pin_k; p++) {
        int best_e = -1;
        u32 best_sc = 0u;
        for (u32 e = 0u; e < C->n_exp; e++) {
          if (C->hot_pin[e] || C->score[e] == 0u) continue;
          if (best_e < 0 || C->score[e] > best_sc) { best_e = (int)e; best_sc = C->score[e]; }
        }
        if (best_e < 0) break;
        C->hot_pin[best_e] = 1u;
      }
    }
    C->pf_dirty = 0;
  }
}

static void ink_moe_cache_sync_w0(ink_moe_cache_layer *C) {
  if (!C->w0_prefetched) return;
  HIP(H.EventSynchronize(C->w0_ready));
  C->w0_prefetched = 0;
  const u32 half = C->n_slots / 2u;
  const u32 cnt = half < C->n_exp ? half : C->n_exp;
  for (u32 s = 0u; s < cnt; s++) {
    const int old_e = C->exp_of[s];
    if (old_e >= 0) C->slot_of[old_e] = -1;
    C->exp_of[s] = -1;
  }
  for (u32 s = 0u; s < cnt; s++) {
    const int prev_s = C->slot_of[s];
    if (prev_s >= 0) C->exp_of[prev_s] = -1;
    C->exp_of[s] = (int16_t)s;
    C->slot_of[s] = (int16_t)s;
    C->prot[s] = 0u;
    C->tick_of[s] = ++C->tick;
  }
}

static void ink_moe_cache_prefetch_w0(gpu_backend *b, u32 ip) {
  if (!b->moe_c_on || !b->moe_c || !b->moe_c_cs || ip >= b->m->n_layer) return;
  ink_moe_cache_layer *C = &b->moe_c[ip];
  if (!C->active || C->w0_prefetched || C->n_slots < 16u) return;
  const u32 half = C->n_slots / 2u;
  const u32 cnt = half < C->n_exp ? half : C->n_exp;
  if (C->pf_done_valid) HIP(H.StreamWaitEvent(b->moe_c_cs, C->pf_done_ev, 0));
  HIP(H.MemcpyAsync(C->egu_dev, C->egu_host, (size_t)cnt * C->egu_eb, hipMemcpyHostToDevice, b->moe_c_cs));
  HIP(H.MemcpyAsync(C->ed0_dev, C->ed0_host, (size_t)cnt * C->ed0_eb, hipMemcpyHostToDevice, b->moe_c_cs));
  HIP(H.MemcpyAsync(C->ed1_dev, C->ed1_host, (size_t)cnt * C->ed1_eb, hipMemcpyHostToDevice, b->moe_c_cs));
  HIP(H.EventRecord(C->w0_ready, b->moe_c_cs));
  C->w0_prefetched = 1;
  b->moe_c_waves++;
  b->moe_c_dma_bytes += (uint64_t)cnt * (uint64_t)C->tot_eb;
}

static void ink_moe_cache_enqueue_ed(gpu_backend *b, ink_moe_cache_layer *C,
                                     const u32 *miss_e, const u32 *miss_s, u32 n_miss) {
  if (!n_miss) return;
  HIP(H.StreamWaitEvent(b->moe_c_cs, b->moe_c_egu_ev, 0));
  for (u32 mi = 0u; mi < n_miss;) {
    const size_t e = (size_t)miss_e[mi], s = (size_t)miss_s[mi];
    u32 run = 1u;
    while (mi + run < n_miss && miss_e[mi + run] == miss_e[mi] + run && miss_s[mi + run] == miss_s[mi] + run) run++;
    HIP(H.MemcpyAsync((char *)C->ed0_dev + s * C->ed0_eb, (const char *)C->ed0_host + e * C->ed0_eb,
                      (size_t)run * C->ed0_eb, hipMemcpyHostToDevice, b->moe_c_cs));
    HIP(H.MemcpyAsync((char *)C->ed1_dev + s * C->ed1_eb, (const char *)C->ed1_host + e * C->ed1_eb,
                      (size_t)run * C->ed1_eb, hipMemcpyHostToDevice, b->moe_c_cs));
    mi += run;
  }
  HIP(H.EventRecord(b->moe_c_ed_ev, b->moe_c_cs));
}

/* Resolve SLRU cache for T_sub tokens in rt_rows (planar per token: u32 ids[K], float w[K]),
 * DMA missed experts from pinned host RAM into C->*_dev, remap ids in-place to VRAM slot [0..n_slots-1],
 * and upload remapped rt_rows to b->moe_rt_dev. Caller guarantees |unique(ids)| <= C->n_slots.
 * When defer_ed != 0, copies only egu on cur_stream and returns miss_e/miss_s for concurrent ed DMA on moe_c_cs. */
static void ink_moe_cache_resolve(gpu_backend *b, ink_moe_cache_layer *C,
                                  char *rt_rows, u32 rst, u32 T_sub, u32 K,
                                  u32 *miss_e_out, u32 *miss_s_out, u32 *n_miss_out,
                                  int defer_ed, int is_first_sub) {
  const u32 ne = C->n_exp, ns = C->n_slots;
  const int slru_pct = ink_h38_slru_pct();
  const int draft_prot = ink_h38_draft_prot();
  const u32 n_prot_max = slru_pct > 0 ? ((ns * (u32)slru_pct) / 100u > 0u ? (ns * (u32)slru_pct) / 100u : 1u) : 0u;
  uint8_t pin[INK_MOE_C_MAXE], is_t0[INK_MOE_C_MAXE];
  u32 uniq[INK_MOE_C_MAXE];
  memset(pin, 0, ne);
  memset(is_t0, 0, ne);
  u32 nu = 0u;
  for (u32 t = 0u; t < T_sub; t++) {
    u32 *ids = (u32 *)(rt_rows + (size_t)t * rst);
    for (u32 k = 0u; k < K; k++) {
      const u32 e = ids[k];
      if (e >= ne) ie_die("H38: expert id %u >= n_exp %u", e, ne);
      if (is_first_sub && t == 0u) is_t0[e] = 1u;
      if (!pin[e]) {
        pin[e] = 1u;
        uniq[nu++] = e;
      }
    }
  }
  if (nu > ns) ie_die("H38: resolve overflow (%u > %u)", nu, ns);

  u32 miss_e[INK_MOE_C_MAXE], miss_s[INK_MOE_C_MAXE];
  u32 n_miss = 0u;
  for (u32 u = 0u; u < nu; u++) {
    const u32 e = uniq[u];
    int s = C->slot_of[e];
    if (s < 0) {
      int vic = -1;
      for (u32 j = 0u; j < ns; j++) {
        if (C->exp_of[j] < 0) { vic = (int)j; break; }
      }
      if (vic < 0) {
        const int use_hp = ink_h38_pin_hot_req() > 0u;
        u32 best_pr = 4u, best_sc = 0xffffffffu, best_tk = 0xffffffffu;
        for (u32 j = 0u; j < ns; j++) {
          const int old_e = C->exp_of[j];
          if (pin[old_e]) continue;
          const u32 hp = (use_hp && C->hot_pin[old_e]) ? 2u : 0u;
          const u32 pr = hp + (slru_pct > 0 ? (u32)C->prot[j] : 0u);
          const u32 sc = C->score[old_e], tk = C->tick_of[j];
          if (vic < 0 || pr < best_pr ||
              (pr == best_pr && (sc < best_sc || (sc == best_sc && tk < best_tk)))) {
            vic = (int)j;
            best_pr = pr;
            best_sc = sc;
            best_tk = tk;
          }
        }
      }
      if (vic < 0) ie_die("H38: no unpinned eviction victim (nu=%u ns=%u)", nu, ns);
      const int old_e = C->exp_of[vic];
      if (old_e >= 0) C->slot_of[old_e] = -1;
      C->exp_of[vic] = (int16_t)e;
      C->slot_of[e] = (int16_t)vic;
      C->prot[vic] = 0u;
      miss_e[n_miss] = e;
      miss_s[n_miss] = (u32)vic;
      n_miss++;
      s = vic;
    } else {
      b->moe_c_hits++;
      if (slru_pct > 0 && C->prot[s] == 0u && (draft_prot || is_t0[e])) {
        C->prot[s] = 1u;
        u32 n_prot = 0u;
        int dem = -1;
        u32 dem_tk = 0xffffffffu;
        for (u32 j = 0u; j < ns; j++) {
          if (C->exp_of[j] >= 0 && C->prot[j]) {
            n_prot++;
            if (j != (u32)s && C->tick_of[j] < dem_tk) {
              dem = (int)j;
              dem_tk = C->tick_of[j];
            }
          }
        }
        if (n_prot > n_prot_max && dem >= 0) C->prot[dem] = 0u;
      }
    }
    C->tick_of[s] = ++C->tick;
    const u32 inc = (!draft_prot && T_sub > 1u && !is_t0[e]) ? 1u : 4u;
    C->score[e] = (C->score[e] + inc > 252u) ? 252u : (C->score[e] + inc);
  }
  b->moe_c_misses += (uint64_t)n_miss;
  b->moe_c_dma_bytes += (uint64_t)n_miss * (uint64_t)C->tot_eb;

  for (u32 t = 0u; t < T_sub; t++) {
    u32 *ids = (u32 *)(rt_rows + (size_t)t * rst);
    for (u32 k = 0u; k < K; k++) ids[k] = (u32)C->slot_of[ids[k]];
  }
  HIP(H.MemcpyAsync(b->moe_rt_dev, rt_rows, (size_t)T_sub * rst, hipMemcpyHostToDevice, cur_stream));
  for (u32 mi = 0u; mi < n_miss;) {
    const size_t e = (size_t)miss_e[mi], s = (size_t)miss_s[mi];
    u32 run = 1u;
    while (mi + run < n_miss && miss_e[mi + run] == miss_e[mi] + run && miss_s[mi + run] == miss_s[mi] + run) run++;
    HIP(H.MemcpyAsync((char *)C->egu_dev + s * C->egu_eb, (const char *)C->egu_host + e * C->egu_eb,
                      (size_t)run * C->egu_eb, hipMemcpyHostToDevice, cur_stream));
    if (!defer_ed) {
      HIP(H.MemcpyAsync((char *)C->ed0_dev + s * C->ed0_eb, (const char *)C->ed0_host + e * C->ed0_eb,
                        (size_t)run * C->ed0_eb, hipMemcpyHostToDevice, cur_stream));
      HIP(H.MemcpyAsync((char *)C->ed1_dev + s * C->ed1_eb, (const char *)C->ed1_host + e * C->ed1_eb,
                        (size_t)run * C->ed1_eb, hipMemcpyHostToDevice, cur_stream));
    }
    mi += run;
  }
  if (defer_ed) {
    if (n_miss > 0u) HIP(H.EventRecord(b->moe_c_egu_ev, cur_stream));
    if (miss_e_out && miss_s_out && n_miss > 0u) {
      memcpy(miss_e_out, miss_e, (size_t)n_miss * sizeof(u32));
      memcpy(miss_s_out, miss_s, (size_t)n_miss * sizeof(u32));
    }
    if (n_miss_out) *n_miss_out = n_miss;
  } else if (n_miss_out) {
    *n_miss_out = 0u;
  }
}

static u32 ink_moe_cache_exec(gpu_backend *b, u32 i, u32 i1, u32 T, u32 pos) {
  const graph *g = b->g;
  const model *m = b->m;
  const op *o0 = &g->ops[i];
  if (o0->layer < 0 || (u32)o0->layer >= m->n_layer) return 0u;
  ink_moe_cache_layer *C = &b->moe_c[o0->layer];
  if (!C->active) return 0u;
  if (o0->w != &m->l[o0->layer].egu) return 0u;
  if (i + 2u >= i1) ie_die("H38: truncated outer MoE sequence at op %u", i);
  const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
  if (o1->kind != OP_SITU || o2->kind != OP_GEMV_EXP || o2->w != &m->l[o0->layer].ed ||
      o1->a != o0->b || o1->qo < 0 || o2->a != o1->qo || o2->c != o0->c)
    ie_die("H38: unexpected outer MoE op sequence at layer %d op %u", o0->layer, i);

  const u32 K = o0->nh, ne = C->n_exp, ns = C->n_slots;
  const u32 eff = o1->n, nb = o0->w->nb, q_bytes = (u32)C->egu_eb;
  const u32 drows = o2->w->rows, dnb = o2->w->nb;
  const u32 qwn = (u32)mat_qw_words(o2->w->kind, drows, o2->w->cols);
  const u32 qsn = (u32)mat_qs_n(o2->w->kind, drows, o2->w->cols);
  const u32 rst = g->bufs[o0->c].stride;
  void *X = b->arena + g->bufs[o0->a].off + o0->aoff;
  void *qout = b->arena + g->bufs[o1->qo].off;
  void *yd = b->arena + g->bufs[o2->b].off + o2->boff;
  void *rt_orig = b->arena + g->bufs[o0->c].off + o0->coff;
  void *qw = C->egu_dev, *w0 = C->ed0_dev, *w1 = C->ed1_dev;
  void *bout = NULL, *nul = NULL;
  u32 bstr0 = 0u, zero = 0u, qstr = o1->bstr, dkind = (u32)o2->w->kind;
  float beta = o1->clamp, lbeta = o1->lam;

  /* --- Mode A: T == 1 decode --- */
  if (T == 1u) {
    if ((size_t)rst > 16384u) ie_die("H38: route stride %u > 16384", rst);
    HIP(H.MemcpyAsync(b->moe_rt_pin, rt_orig, rst, hipMemcpyDeviceToHost, cur_stream));
    HIP(H.EventRecord(b->moe_c_rt_ev, cur_stream));
    ink_moe_cache_sync_w0(C);
    HIP(H.EventSynchronize(b->moe_c_rt_ev));
    ink_moe_cache_flush_pf(C, 1);
    if ((++C->step_ctr & 63u) == 0u) {
      for (u32 e = 0u; e < ne; e++) C->score[e] >>= 1u;
    }
    const int do_ov = ink_h38_ed_overlap() && b->moe_c_cs && b->moe_c_exec_s && !mk.rec;
    hipStream_t saved_s = cur_stream;
    if (do_ov && !cur_stream) cur_stream = b->moe_c_exec_s;
    u32 miss_e[INK_MOE_C_MAXE], miss_s[INK_MOE_C_MAXE], n_miss = 0u;
    ink_moe_cache_resolve(b, C, (char *)b->moe_rt_pin, rst, 1u, K, miss_e, miss_s, &n_miss, do_ov, 1);

    u32 astr = o0->astr, dastr = o2->astr, dbstr = o2->bstr;
    u32 eff_u = eff, nb_u = nb, qb_u = q_bytes, drows_u = drows, dnb_u = dnb;
    u32 qwn_u = qwn, qsn_u = qsn;
    static int two_env = -1;
    if (two_env < 0) two_env = getenv("IE_GEXP_TWO") && getenv("IE_GEXP_TWO")[0] == '1';
    u32 two_off = !two_env;
    void *rt_dev = b->moe_rt_dev;
    void *args1[] = {&qw, &X, &bout, &qout, &eff_u, &nb_u, &rt_dev, &qb_u, &astr, &bstr0, &qstr, &beta, &lbeta};
    const int ks = b->ink_iq3_flute
                       ? (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10]
                              ? K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10
                              : K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_R7)
                       : (b->k[K_INK_GEXP_IQ3XXS_SITU_R3] ? K_INK_GEXP_IQ3XXS_SITU_R3 : K_INK_GEXP_IQ3XXS_SITU_R2);
    tr_span(g, i, 2u);
    launch_t(b, ks, (eff + 31u) / 32u, K, args1);
    if (do_ov && n_miss > 0u) {
      ink_moe_cache_enqueue_ed(b, C, miss_e, miss_s, n_miss);
      HIP(H.StreamWaitEvent(cur_stream, b->moe_c_ed_ev, 0));
    }

    void *args2[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u, &rt_dev, &qwn_u, &qsn_u, &dastr, &dbstr, &dkind, &two_off};
    const int kg4 = b->ink_iq4_wave
                        ? K_INK_GEXP_IQ4NL_WAVE_T1_R13
                        : ((b->k[K_INK_GEXP_IQ4NL_T1_NT_R10] && !mk.rec)
                               ? K_INK_GEXP_IQ4NL_T1_NT_R10
                               : (b->k[K_INK_GEXP_IQ4NL_BW_T1_R7] && !mk.rec)
                                     ? K_INK_GEXP_IQ4NL_BW_T1_R7
                                     : (b->k[K_INK_GEXP_IQ4NL_R3] && mk_ok_k(K_INK_GEXP_IQ4NL_R3))
                                           ? K_INK_GEXP_IQ4NL_R3
                                           : (b->k[K_INK_GEXP_IQ4NL] && mk_ok_k(K_INK_GEXP_IQ4NL))
                                                 ? K_INK_GEXP_IQ4NL : -1);
    tr_span(g, i + 2u, 1u);
    if (kg4 >= 0) launch_t(b, kg4, (drows + 31u) / 32u, K, args2);
    else launch_t(b, K_GEXP, (dnb <= 16u || (dnb <= 64u && !two_off)) ? (drows + 15u) / 16u : gemv_groups(drows), K, args2);
    if (b->moe_c_cs) {
      HIP(H.EventRecord(C->pf_done_ev, cur_stream));
      C->pf_done_valid = 1;
    }
    cur_stream = saved_s;
    return 3u;
  }

  /* --- Mode B: T = 2..16 speculative verify (fast single-pass or exact sub-batch overflow) --- */
  if (T <= 16u) {
    const size_t rt_bytes = (size_t)T * rst;
    if (rt_bytes > 16384u) ie_die("H38: verify route bytes %zu > 16384", rt_bytes);
    HIP(H.MemcpyAsync(b->moe_rt_pin, rt_orig, rt_bytes, hipMemcpyDeviceToHost, cur_stream));
    HIP(H.EventRecord(b->moe_c_rt_ev, cur_stream));
    ink_moe_cache_sync_w0(C);
    HIP(H.EventSynchronize(b->moe_c_rt_ev));
    ink_moe_cache_flush_pf(C, 1);
    if ((++C->step_ctr & 63u) == 0u) {
      for (u32 e = 0u; e < ne; e++) C->score[e] >>= 1u;
    }

    uint8_t seen[INK_MOE_C_MAXE];
    memset(seen, 0, ne);
    u32 nu = 0u;
    for (u32 t = 0u; t < T; t++) {
      const u32 *ids = (const u32 *)((const char *)b->moe_rt_pin + (size_t)t * rst);
      for (u32 k = 0u; k < K; k++) {
        const u32 e = ids[k];
        if (e < ne && !seen[e]) { seen[e] = 1u; nu++; }
      }
    }

    u32 xs = o0->astr ? o0->astr : g->bufs[o0->a].stride;
    u32 xdiv = o0->astr ? 1u : K;
    u32 dxs = o2->astr ? o2->astr : g->bufs[o2->a].stride;
    u32 dys = o2->bstr, dxdiv = o2->astr ? 1u : K;
    u32 eff_u = eff, nb_u = nb, qb_u = q_bytes, drows_u = drows, dnb_u = dnb;
    u32 qwn_u = qwn, qsn_u = qsn, KK = K, ns_u = ns, rst_u = rst;
    const int kf = b->ink_iq3_flute
                       ? (b->k[K_INK_FLUTE_SITU_VER_T8_R17]
                              ? K_INK_FLUTE_SITU_VER_T8_R17
                              : (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10]
                                     ? K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10
                                     : K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_R7))
                       : K_INK_GEXP_IQ3XXS_SITU_COMPACT_R7;
    const int kc4 = b->ink_iq4_wave
                        ? K_INK_GEXP_IQ4NL_WAVE_COMPACT_R13
                        : ((b->k[K_INK_GEXP_IQ4NL_BW_COMPACT_R7] && !mk.rec)
                               ? K_INK_GEXP_IQ4NL_BW_COMPACT_R7 : K_INK_GEXP_IQ4NL_COMPACT_R6);
    if (!b->k[kf] || !b->k[kc4]) ie_die("H38: missing compact verify MoE kernels");

    const int do_ov = ink_h38_ed_overlap() && b->moe_c_cs && b->moe_c_exec_s && !mk.rec;
    hipStream_t saved_s = cur_stream;
    if (do_ov && !cur_stream) cur_stream = b->moe_c_exec_s;

    if (nu <= ns) {
      /* Fast single-pass path (guaranteed whenever T * K <= ns). */
      u32 miss_e[INK_MOE_C_MAXE], miss_s[INK_MOE_C_MAXE], n_miss = 0u;
      ink_moe_cache_resolve(b, C, (char *)b->moe_rt_pin, rst, T, K, miss_e, miss_s, &n_miss, do_ov, 1);
      u32 TT = T;
      void *rt_dev = b->moe_rt_dev;
      void *sa[] = {&rt_dev, &rst_u, &TT, &KK, &ns_u, &b->ms_offs, &b->ms_list, &b->ms_packs, &b->ms_npacks};
      launch(b, K_INK_MOE_SORT_COMPACT_R6, 1u, sa);

      const u32 mp_a = T * K, mp_b = ns + (T * K) / 4u;
      const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
      void *fa[] = {&qw, &X, &bout, &qout, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                    &qb_u, &xs, &bstr0, &qstr, &xdiv, &beta, &lbeta};
      tr_span(g, i, 2u);
      launch_t(b, kf, eff / 32u, max_packs, fa);
      if (do_ov && n_miss > 0u) {
        ink_moe_cache_enqueue_ed(b, C, miss_e, miss_s, n_miss);
        HIP(H.StreamWaitEvent(cur_stream, b->moe_c_ed_ev, 0));
      }

      /* Try exact B2 fused tail (matches ink_r2_fuse:7226-7296). */
      static int moe_tail_mode = -1;
      if (moe_tail_mode < 0) {
        const char *me = getenv("IE_INK_MOE_TAIL_MODE");
        moe_tail_mode = me ? atoi(me) : 0;
      }
      const int sc_tree = b->tr_on && b->ink_tree_nonlin;
      const int b2_wave = b->ink_iq4_wave && b->k[K_INK_GEXP_IQ4NL_WAVE_VER_R13] != NULL && (!sc_tree || T <= 8u);
      const int b2_tree = !b2_wave && sc_tree && T <= 8u && b->k[K_INK_EXP_DOWN_TAIL_VER_TREE_R12] != NULL;
      const int allow_b2 = (b2_wave || !sc_tree || b2_tree) && !mk.rec && b->ink_moe_rcount &&
                           (b2_wave || b2_tree || b->k[K_INK_EXP_DOWN_TAIL_VER_R7] != NULL) &&
                           (moe_tail_mode == 0 || moe_tail_mode == 2) && i + 5u < i1 && max_packs <= 160u;
      if (allow_b2) {
        const op *o3 = &g->ops[i + 3u], *o4 = &g->ops[i + 4u], *o5 = &g->ops[i + 5u];
        const u32 yts = g->bufs[o2->b].stride;
        if (o3->kind == OP_MOE_SUM && o3->res < 0 && o3->a == o2->b && o3->aoff == 0u &&
            o3->c == o2->c && o3->coff == o2->coff && o3->n == drows && o3->nh == K &&
            o4->kind == OP_SCONV && o4->c < 0 && o4->a == o3->b && o4->aoff == 0u && o4->n == drows &&
            o5->kind == OP_ADD && o5->n == drows && (o5->a == o4->b || o5->b == o4->b) &&
            yts == K * dys && (!o2->astr || g->bufs[o2->a].stride == K * o2->astr) &&
            buf_disjoint(g, o2->a, o5->c) && buf_disjoint(g, o2->b, o5->c) && buf_disjoint(g, o2->c, o5->c)) {
          const int rb = (o5->a == o4->b) ? o5->b : o5->a;
          const u32 roff = (o5->a == o4->b) ? o5->boff : o5->aoff;
          void *v = b->d[i + 4u].w0;
          float *ring = b->sc_ring + (size_t)o4->scoff * 4u;
          void *res = b->arena + g->bufs[rb].off + roff;
          void *out = b->arena + g->bufs[o5->c].off + o5->coff;
          float *hist = b->sc_defer ? (b->sc_hist + (size_t)o4->scoff) : NULL;
          u32 rs = g->bufs[rb].stride, os = g->bufs[o5->c].stride, yts_u = yts;
          u32 hrs = hist ? b->sc_hist_stride : 0u;
          float esc = o4->escale;
          if (((uintptr_t)yd & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
              ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u &&
              ((yts | rs | os) & 15u) == 0u &&
              (!hist || (((uintptr_t)hist & 15u) == 0u && (hrs & 3u) == 0u))) {
            tr_span(g, i + 2u, 4u);
            if (b2_wave || b2_tree) {
              u32 tpar = sc_tree ? b->ink_tree_par_pack : 0xFFFFFFFFu;
              void *fb[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u,
                            &b->ms_list, &b->ms_packs, &b->ms_npacks,
                            &qwn_u, &qsn_u, &dxs, &dys, &dxdiv,
                            &rt_dev, &KK, &rst_u, &v, &ring, &res, &out, &hist,
                            &esc, &pos, &TT, &yts_u, &rs, &os, &hrs, &b->ink_moe_rcount, &tpar};
              launch_t(b, b2_wave ? K_INK_GEXP_IQ4NL_WAVE_VER_R13 : K_INK_EXP_DOWN_TAIL_VER_TREE_R12, (drows + 31u) / 32u, max_packs, fb);
            } else {
              void *fb[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u,
                            &b->ms_list, &b->ms_packs, &b->ms_npacks,
                            &qwn_u, &qsn_u, &dxs, &dys, &dxdiv,
                            &rt_dev, &KK, &rst_u, &v, &ring, &res, &out, &hist,
                            &esc, &pos, &TT, &yts_u, &rs, &os, &hrs, &b->ink_moe_rcount};
              launch_t(b, K_INK_EXP_DOWN_TAIL_VER_R7, (drows + 31u) / 32u, max_packs, fb);
            }
            if (b->moe_c_cs) {
              HIP(H.EventRecord(C->pf_done_ev, cur_stream));
              C->pf_done_valid = 1;
            }
            cur_stream = saved_s;
            return 6u;
          }
        }
      }
      void *ca[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                    &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
      tr_span(g, i + 2u, 1u);
      launch_t(b, kc4, (drows + 31u) / 32u, max_packs, ca);
      if (b->moe_c_cs) {
        HIP(H.EventRecord(C->pf_done_ev, cur_stream));
        C->pf_done_valid = 1;
      }
      cur_stream = saved_s;
      return 3u;
    }

    /* Overflow path (|U| > n_slots): sub-batch tokens in groups of T_sub = n_slots / K so overflow is impossible.
     * Leaves OP_MOE_SUM + OP_SCONV + OP_ADD to run once unmodified across all T tokens via B1 (100% bit-exact!). */
    const u32 t_sub = ns / K;
    if (t_sub < 1u) ie_die("H38: n_slots=%u < K=%u", ns, K);
    const size_t x_tok_str = g->bufs[o0->a].stride;
    const size_t q_tok_str = g->bufs[o1->qo].stride;
    const size_t y_tok_str = g->bufs[o2->b].stride;
    tr_span(g, i, 3u);
    for (u32 t0 = 0u; t0 < T; t0 += t_sub) {
      u32 len = (T - t0 < t_sub) ? (T - t0) : t_sub;
      b->moe_c_subbatches++;
      char *rt_slice = (char *)b->moe_rt_pin + (size_t)t0 * rst;
      u32 miss_e[INK_MOE_C_MAXE], miss_s[INK_MOE_C_MAXE], n_miss = 0u;
      ink_moe_cache_resolve(b, C, rt_slice, rst, len, K, miss_e, miss_s, &n_miss, do_ov, t0 == 0u);
      void *rt_dev = b->moe_rt_dev;
      void *sa[] = {&rt_dev, &rst_u, &len, &KK, &ns_u, &b->ms_offs, &b->ms_list, &b->ms_packs, &b->ms_npacks};
      launch(b, K_INK_MOE_SORT_COMPACT_R6, 1u, sa);

      const u32 mp_a = len * K, mp_b = ns + (len * K) / 4u;
      const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
      void *X_sub = (char *)X + (size_t)t0 * x_tok_str;
      void *Q_sub = (char *)qout + (size_t)t0 * q_tok_str;
      void *Y_sub = (char *)yd + (size_t)t0 * y_tok_str;
      void *fa[] = {&qw, &X_sub, &bout, &Q_sub, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                    &qb_u, &xs, &bstr0, &qstr, &xdiv, &beta, &lbeta};
      launch_t(b, kf, eff / 32u, max_packs, fa);
      if (do_ov && n_miss > 0u) {
        ink_moe_cache_enqueue_ed(b, C, miss_e, miss_s, n_miss);
        HIP(H.StreamWaitEvent(cur_stream, b->moe_c_ed_ev, 0));
      }

      void *ca[] = {&w0, &w1, &Q_sub, &Y_sub, &drows_u, &dnb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                    &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
      launch_t(b, kc4, (drows + 31u) / 32u, max_packs, ca);
    }
    if (b->moe_c_cs) {
      HIP(H.EventRecord(C->pf_done_ev, cur_stream));
      C->pf_done_valid = 1;
    }
    cur_stream = saved_s;
    return 3u;
  }

  /* --- Mode C: T >= 17 prefill wave-streaming (0 extra VRAM, 100% bit-exact) --- */
  if (ns < ne && (!buf_disjoint(g, o0->a, o2->b) || !buf_disjoint(g, o0->a, o1->qo)))
    ie_die("H38: ffn_in_q8 aliases exp_down/exp_mid_q8 across prefill waves (layer %d)", o0->layer);
  /* Flush previous chunk's prefill counts (completed ~100 ms ago -> 0 stall), then async-snapshot this chunk's ms_offs. */
  ink_moe_cache_flush_pf(C, 0);
  HIP(H.MemcpyAsync(C->pf_offs_pin, b->ms_offs, (size_t)(ne + 1u) * sizeof(u32), hipMemcpyDeviceToHost, cur_stream));
  HIP(H.EventRecord(C->pf_offs_ev, cur_stream));
  C->pf_offs_pending = 1;

  u32 xs = o0->astr ? o0->astr : g->bufs[o0->a].stride;
  u32 xdiv = o0->astr ? 1u : K;
  u32 dxs = o2->astr ? o2->astr : g->bufs[o2->a].stride;
  u32 dys = o2->bstr, dxdiv = o2->astr ? 1u : K;
  u32 eff_u = eff, nb_u = nb, qb_u = q_bytes, drows_u = drows, dnb_u = dnb;
  u32 qwn_u = qwn, qsn_u = qsn, ne_u = ne;

  /* Check if bit 113 atomic-scatter fusion is enabled (not default, supported cleanly). */
  int use_scatter = 0;
  void *ysum_sc = NULL;
  u32 os_sc = 0u, rst_sc = rst, KK_sc = K;
  if (!mk.rec && !b->ink_iq4_wave && b->k[K_INK_GEMM_IQ4NL_SCATTER_R10] && i + 3u < i1 &&
      gx_wmma(b, T, dnb, dkind) && !getenv("IE_GEMM_KX_NOE") &&
      drows > 0u && dnb > 0u && (dnb & 3u) == 0u) {
    const op *o3 = &g->ops[i + 3u];
    if (o3->kind == OP_MOE_SUM && o3->res < 0 && o3->a == o2->b && o3->aoff == 0u && o3->boff == 0u &&
        o3->c == o2->c && o3->coff == o2->coff && o3->n == drows && o3->nh == K &&
        (o2->astr == 0u || g->bufs[o2->a].stride == K * o2->astr) &&
        buf_disjoint(g, o2->a, o3->b) && buf_disjoint(g, o2->c, o3->b)) {
      use_scatter = 1;
      ysum_sc = b->arena + g->bufs[o3->b].off + o3->boff;
      os_sc = g->bufs[o3->b].stride;
      HIP(H.MemsetAsync(ysum_sc, 0, (size_t)T * os_sc, cur_stream));
    }
  }

  tr_span(g, i, use_scatter ? 4u : 3u);
  if (ink_h38_async_pf() && b->moe_c_cs && b->moe_c_exec_s && ns >= 16u && !mk.rec) {
    /* R57 (H38-ASYNC-PF): Ping-pong half-cache [0..half) / [half..2*half) async DMA overlap on moe_c_cs
     * with cross-layer Wave-0 prefetch + core-visit exit prefetch (blk.18..23). 0 B extra VRAM, 100% bit-exact. */
    hipStream_t saved_s = cur_stream;
    if (!cur_stream) cur_stream = b->moe_c_exec_s;
    const u32 half = ns / 2u;
    const u32 n_waves = (ne + half - 1u) / half;
    hipEvent_t w0_ev;
    if (C->w0_prefetched) {
      w0_ev = C->w0_ready;
      C->w0_prefetched = 0;
    } else {
      const u32 cnt0 = half < ne ? half : ne;
      HIP(H.EventRecord(b->moe_c_done[0], cur_stream));
      HIP(H.StreamWaitEvent(b->moe_c_cs, b->moe_c_done[0], 0));
      HIP(H.MemcpyAsync(C->egu_dev, C->egu_host, (size_t)cnt0 * C->egu_eb, hipMemcpyHostToDevice, b->moe_c_cs));
      HIP(H.MemcpyAsync(C->ed0_dev, C->ed0_host, (size_t)cnt0 * C->ed0_eb, hipMemcpyHostToDevice, b->moe_c_cs));
      HIP(H.MemcpyAsync(C->ed1_dev, C->ed1_host, (size_t)cnt0 * C->ed1_eb, hipMemcpyHostToDevice, b->moe_c_cs));
      HIP(H.EventRecord(b->moe_c_ready[0], b->moe_c_cs));
      w0_ev = b->moe_c_ready[0];
      b->moe_c_waves++;
      b->moe_c_dma_bytes += (uint64_t)cnt0 * (uint64_t)C->tot_eb;
    }
    HIP(H.EventRecord(b->moe_c_done[1], cur_stream));

    u32 last_lo_h[2] = {0u, 0u}, last_hi_h[2] = {0u, 0u};
    for (u32 w = 0u; w < n_waves; w++) {
      const u32 p = w & 1u, pn = p ^ 1u;
      u32 e_lo = w * half;
      u32 e_hi = e_lo + half;
      if (e_hi > ne) e_hi = ne;
      const u32 cnt = e_hi - e_lo;
      last_lo_h[p] = e_lo;
      last_hi_h[p] = e_hi;

      /* Enqueue NEXT wave DMA onto moe_c_cs BEFORE launching current wave compute for full overlap! */
      if (w + 1u < n_waves) {
        const u32 n_lo = (w + 1u) * half;
        const u32 n_hi = (n_lo + half < ne) ? (n_lo + half) : ne;
        const u32 n_cnt = n_hi - n_lo;
        void *dqw = (char *)C->egu_dev + (size_t)pn * half * C->egu_eb;
        void *dw0 = (char *)C->ed0_dev + (size_t)pn * half * C->ed0_eb;
        void *dw1 = (char *)C->ed1_dev + (size_t)pn * half * C->ed1_eb;
        HIP(H.StreamWaitEvent(b->moe_c_cs, b->moe_c_done[pn], 0));
        HIP(H.MemcpyAsync(dqw, (const char *)C->egu_host + (size_t)n_lo * C->egu_eb,
                          (size_t)n_cnt * C->egu_eb, hipMemcpyHostToDevice, b->moe_c_cs));
        HIP(H.MemcpyAsync(dw0, (const char *)C->ed0_host + (size_t)n_lo * C->ed0_eb,
                          (size_t)n_cnt * C->ed0_eb, hipMemcpyHostToDevice, b->moe_c_cs));
        HIP(H.MemcpyAsync(dw1, (const char *)C->ed1_host + (size_t)n_lo * C->ed1_eb,
                          (size_t)n_cnt * C->ed1_eb, hipMemcpyHostToDevice, b->moe_c_cs));
        HIP(H.EventRecord(b->moe_c_ready[pn], b->moe_c_cs));
        b->moe_c_waves++;
        b->moe_c_dma_bytes += (uint64_t)n_cnt * (uint64_t)C->tot_eb;
      } else {
        /* Last wave of layer o0->layer: cross-layer Wave-0 prefetch! */
        const u32 ip = (u32)o0->layer;
        if (ip + 1u < m->loop_start || (ip >= m->loop_end && ip + 1u < m->n_layer)) {
          ink_moe_cache_prefetch_w0(b, ip + 1u);
        } else if (ip + 1u == m->loop_start) {
          /* Entering 36 core visits (blk.6..17 x 3): hide all 6 exit layers' Wave 0 behind core compute! */
          for (u32 ex_ip = m->loop_end; ex_ip < m->n_layer; ex_ip++)
            ink_moe_cache_prefetch_w0(b, ex_ip);
        }
      }

      /* Compute Wave w from half p on cur_stream. */
      HIP(H.StreamWaitEvent(cur_stream, (w == 0u) ? w0_ev : b->moe_c_ready[p], 0));
      void *qw_p = (char *)C->egu_dev + (size_t)p * half * C->egu_eb;
      void *w0_p = (char *)C->ed0_dev + (size_t)p * half * C->ed0_eb;
      void *w1_p = (char *)C->ed1_dev + (size_t)p * half * C->ed1_eb;

      const int use_fl_m64_em = b->ink_iq3_flute && b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17] &&
                                ink_r17_flute_pf64_mode() == 2;
      const int iq4_uses_packs = !use_scatter && !b->ink_iq4_wave && !b->k[K_INK_GEMM_IQ4NL_EXPMAJ_R10] &&
                                 !(b->k[K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10] && (ink_fp8_mode() & 2)) &&
                                 (b->k[K_INK_GEMM_IQ4NL_EXP_R9] || b->k[K_INK_GEMM_IQ4NL_EXP_R7]);
      if (!use_fl_m64_em || iq4_uses_packs) {
        void *wf[] = {&b->ms_offs, &ne_u, &e_lo, &e_hi, &b->ms_packs, &b->ms_npacks, &nul};
        launch(b, K_INK_MOE_WL_FILTER_R14, 1u, wf);
      }

      u32 *offs_w = b->ms_offs + e_lo;
      const u32 mt_a = T * K, mt_b = cnt + (T * K) / 64u;
      const u32 max_tiles = mt_a < mt_b ? mt_a : mt_b;
      if (b->ink_iq3_flute) {
        if (use_fl_m64_em) {
          void *nt_nul = NULL;
          void *fa[] = {&qw_p, &X, &qout, &eff_u, &nb_u, &b->ms_list, &offs_w, &nt_nul,
                        &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
          launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17, (eff + 63u) / 64u, cnt, fa);
        } else {
          void *fa[] = {&qw_p, &X, &qout, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                        &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
          const int kfl = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17]
                              ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17
                              : (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13]
                                     ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13
                                     : K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10);
          launch_t(b, kfl, (eff + 63u) / 64u, max_tiles, fa);
        }
      } else if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7]) {
        void *fa[] = {&qw_p, &X, &qout, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                      &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
        const int ki3 = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] ? K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9 : K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7;
        launch_t(b, ki3, (eff + 63u) / 64u, max_tiles, fa);
      } else if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6]) {
        void *fa[] = {&qw_p, &X, &qout, &eff_u, &nb_u, &b->ms_list, &offs_w, &zero,
                      &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
        launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6, (eff + 63u) / 64u, cnt, fa);
      } else {
        ie_die("H38: no fused prefill IQ3_XXS+SITU kernel available");
      }

      if (use_scatter) {
        void *fs[] = {&w0_p, &w1_p, &qout, &ysum_sc, &drows_u, &dnb_u, &b->ms_list, &offs_w,
                      &rt_orig, &rst_sc, &KK_sc, &qwn_u, &qsn_u, &dxs, &os_sc, &dxdiv};
        launch_t(b, K_INK_GEMM_IQ4NL_SCATTER_R10, (drows + 127u) / 128u, cnt, fs);
      } else {
        void *ta[] = {&w0_p, &w1_p, &qout, &yd, &drows_u, &dnb_u, &b->ms_list, &offs_w, &zero,
                      &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
        if (b->ink_iq4_wave) {
          const int kw_pf = b->k[K_INK_GEMM_IQ4NL_WAVE_M64_R17] ? K_INK_GEMM_IQ4NL_WAVE_M64_R17 : K_INK_GEMM_IQ4NL_WAVE_EXPMAJ_R13;
          if (!gx_wmma(b, T, dnb, dkind) || getenv("IE_GEMM_KX_NOE") || !b->k[kw_pf])
            ie_die("H38 Mode C: wave-repacked IQ4_NL reached AoS fallback (T=%u)", T);
          launch_t(b, kw_pf, (drows + 127u) / 128u, cnt, ta);
        } else if (gx_wmma(b, T, dnb, dkind) && !getenv("IE_GEMM_KX_NOE")) {
          if (b->k[K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10] && (ink_fp8_mode() & 2) && !mk.rec && dnb >= 4u && (dnb & 3u) == 0u) {
            launch_t(b, K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10, (drows + 127u) / 128u, cnt, ta);
          } else if (b->k[K_INK_GEMM_IQ4NL_EXPMAJ_R10] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
            launch_t(b, K_INK_GEMM_IQ4NL_EXPMAJ_R10, (drows + 127u) / 128u, cnt, ta);
          } else if ((b->k[K_INK_GEMM_IQ4NL_EXP_R9] || b->k[K_INK_GEMM_IQ4NL_EXP_R7]) && !mk.rec &&
                     dnb > 0u && (dnb & 3u) == 0u && max_tiles <= 512u) {
            void *t7[] = {&w0_p, &w1_p, &qout, &yd, &drows_u, &dnb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                          &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
            const int ki4 = b->k[K_INK_GEMM_IQ4NL_EXP_R9] ? K_INK_GEMM_IQ4NL_EXP_R9 : K_INK_GEMM_IQ4NL_EXP_R7;
            launch_t(b, ki4, (drows + 127u) / 128u, max_tiles, t7);
          } else if (b->k[K_INK_GEMM_IQ4NL_EXP_R2] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
            launch_t(b, K_INK_GEMM_IQ4NL_EXP_R2, (drows + 127u) / 128u, cnt, ta);
          } else if (b->k[K_INK_GEMM_IQ4NL_EXP] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
            launch_t(b, K_INK_GEMM_IQ4NL_EXP, (drows + 127u) / 128u, cnt, ta);
          } else {
            launch_t(b, K_GEMM_KX, (drows + 127u) / 128u, cnt, ta);
          }
        } else {
          launch_t(b, K_GEXP_T, (drows + 63u) / 64u, cnt, ta);
        }
      }
      HIP(H.EventRecord(b->moe_c_done[p], cur_stream));
    }
    HIP(H.EventRecord(C->pf_done_ev, cur_stream));
    C->pf_done_valid = 1;
    cur_stream = saved_s;

    /* Update cache metadata across BOTH ping-pong halves currently resident in VRAM slots. */
    for (u32 e = 0u; e < ne; e++) C->slot_of[e] = -1;
    for (u32 s = 0u; s < ns; s++) { C->exp_of[s] = -1; C->tick_of[s] = 0u; C->prot[s] = 0u; }
    for (u32 h = 0u; h < 2u; h++) {
      const u32 hcnt = last_hi_h[h] > last_lo_h[h] ? (last_hi_h[h] - last_lo_h[h]) : 0u;
      for (u32 k = 0u; k < hcnt; k++) {
        const u32 s = h * half + k;
        const u32 e = last_lo_h[h] + k;
        C->exp_of[s] = (int16_t)e;
        C->slot_of[e] = (int16_t)s;
        C->tick_of[s] = C->tick;
      }
    }
    return use_scatter ? 4u : 3u;
  }

  u32 last_lo = 0u, last_hi = 0u;
  for (u32 e_lo = 0u; e_lo < ne; e_lo += ns) {
    u32 e_hi = e_lo + ns;
    if (e_hi > ne) e_hi = ne;
    const u32 cnt = e_hi - e_lo;
    last_lo = e_lo;
    last_hi = e_hi;
    b->moe_c_waves++;
    b->moe_c_dma_bytes += (uint64_t)cnt * (uint64_t)C->tot_eb;

    HIP(H.MemcpyAsync(C->egu_dev, (const char *)C->egu_host + (size_t)e_lo * C->egu_eb,
                      (size_t)cnt * C->egu_eb, hipMemcpyHostToDevice, cur_stream));
    HIP(H.MemcpyAsync(C->ed0_dev, (const char *)C->ed0_host + (size_t)e_lo * C->ed0_eb,
                      (size_t)cnt * C->ed0_eb, hipMemcpyHostToDevice, cur_stream));
    HIP(H.MemcpyAsync(C->ed1_dev, (const char *)C->ed1_host + (size_t)e_lo * C->ed1_eb,
                      (size_t)cnt * C->ed1_eb, hipMemcpyHostToDevice, cur_stream));

    const int use_fl_m64_em = b->ink_iq3_flute && b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17] &&
                              ink_r17_flute_pf64_mode() == 2;
    const int iq4_uses_packs = !use_scatter && !b->ink_iq4_wave && !b->k[K_INK_GEMM_IQ4NL_EXPMAJ_R10] &&
                               !(b->k[K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10] && (ink_fp8_mode() & 2)) &&
                               (b->k[K_INK_GEMM_IQ4NL_EXP_R9] || b->k[K_INK_GEMM_IQ4NL_EXP_R7]);
    if (!use_fl_m64_em || iq4_uses_packs) {
      void *wf[] = {&b->ms_offs, &ne_u, &e_lo, &e_hi, &b->ms_packs, &b->ms_npacks, &nul};
      launch(b, K_INK_MOE_WL_FILTER_R14, 1u, wf);
    }

    u32 *offs_w = b->ms_offs + e_lo;
    const u32 mt_a = T * K, mt_b = cnt + (T * K) / 64u;
    const u32 max_tiles = mt_a < mt_b ? mt_a : mt_b;
    if (b->ink_iq3_flute) {
      if (use_fl_m64_em) {
        void *nt_nul = NULL;
        void *fa[] = {&qw, &X, &qout, &eff_u, &nb_u, &b->ms_list, &offs_w, &nt_nul,
                      &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
        launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17, (eff + 63u) / 64u, cnt, fa);
      } else {
        void *fa[] = {&qw, &X, &qout, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                      &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
        const int kfl = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17]
                            ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17
                            : (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13]
                                   ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13
                                   : K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10);
        launch_t(b, kfl, (eff + 63u) / 64u, max_tiles, fa);
      }
    } else if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7]) {
      void *fa[] = {&qw, &X, &qout, &eff_u, &nb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                    &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
      const int ki3 = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] ? K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9 : K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7;
      launch_t(b, ki3, (eff + 63u) / 64u, max_tiles, fa);
    } else if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6]) {
      void *fa[] = {&qw, &X, &qout, &eff_u, &nb_u, &b->ms_list, &offs_w, &zero,
                    &qb_u, &xs, &qstr, &xdiv, &beta, &lbeta};
      launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6, (eff + 63u) / 64u, cnt, fa);
    } else {
      ie_die("H38: no fused prefill IQ3_XXS+SITU kernel available");
    }

    if (use_scatter) {
      void *fs[] = {&w0, &w1, &qout, &ysum_sc, &drows_u, &dnb_u, &b->ms_list, &offs_w,
                    &rt_orig, &rst_sc, &KK_sc, &qwn_u, &qsn_u, &dxs, &os_sc, &dxdiv};
      launch_t(b, K_INK_GEMM_IQ4NL_SCATTER_R10, (drows + 127u) / 128u, cnt, fs);
    } else {
      void *ta[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u, &b->ms_list, &offs_w, &zero,
                    &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
      if (b->ink_iq4_wave) {
        const int kw_pf = b->k[K_INK_GEMM_IQ4NL_WAVE_M64_R17] ? K_INK_GEMM_IQ4NL_WAVE_M64_R17 : K_INK_GEMM_IQ4NL_WAVE_EXPMAJ_R13;
        if (!gx_wmma(b, T, dnb, dkind) || getenv("IE_GEMM_KX_NOE") || !b->k[kw_pf])
          ie_die("H38 Mode C: wave-repacked IQ4_NL reached AoS fallback (T=%u)", T);
        launch_t(b, kw_pf, (drows + 127u) / 128u, cnt, ta);
      } else if (gx_wmma(b, T, dnb, dkind) && !getenv("IE_GEMM_KX_NOE")) {
        if (b->k[K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10] && (ink_fp8_mode() & 2) && !mk.rec && dnb >= 4u && (dnb & 3u) == 0u) {
          launch_t(b, K_INK_GEMM_IQ4NL_FP8_EXPMAJ_R10, (drows + 127u) / 128u, cnt, ta);
        } else if (b->k[K_INK_GEMM_IQ4NL_EXPMAJ_R10] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
          launch_t(b, K_INK_GEMM_IQ4NL_EXPMAJ_R10, (drows + 127u) / 128u, cnt, ta);
        } else if ((b->k[K_INK_GEMM_IQ4NL_EXP_R9] || b->k[K_INK_GEMM_IQ4NL_EXP_R7]) && !mk.rec &&
                   dnb > 0u && (dnb & 3u) == 0u && max_tiles <= 512u) {
          void *t7[] = {&w0, &w1, &qout, &yd, &drows_u, &dnb_u, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                        &qwn_u, &qsn_u, &dxs, &dys, &dxdiv, &dkind, &nul, &zero};
          const int ki4 = b->k[K_INK_GEMM_IQ4NL_EXP_R9] ? K_INK_GEMM_IQ4NL_EXP_R9 : K_INK_GEMM_IQ4NL_EXP_R7;
          launch_t(b, ki4, (drows + 127u) / 128u, max_tiles, t7);
        } else if (b->k[K_INK_GEMM_IQ4NL_EXP_R2] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
          launch_t(b, K_INK_GEMM_IQ4NL_EXP_R2, (drows + 127u) / 128u, cnt, ta);
        } else if (b->k[K_INK_GEMM_IQ4NL_EXP] && !mk.rec && dnb > 0u && (dnb & 3u) == 0u) {
          launch_t(b, K_INK_GEMM_IQ4NL_EXP, (drows + 127u) / 128u, cnt, ta);
        } else {
          launch_t(b, K_GEMM_KX, (drows + 127u) / 128u, cnt, ta);
        }
      } else {
        launch_t(b, K_GEXP_T, (drows + 63u) / 64u, cnt, ta);
      }
    }
  }

  /* Update cache metadata to match the final wave currently sitting in VRAM slots. */
  for (u32 e = 0u; e < ne; e++) C->slot_of[e] = -1;
  const u32 last_cnt = last_hi - last_lo;
  for (u32 s = 0u; s < ns; s++) {
    C->prot[s] = 0u;
    if (s < last_cnt) {
      const u32 e = last_lo + s;
      C->exp_of[s] = (int16_t)e;
      C->slot_of[e] = (int16_t)s;
      C->tick_of[s] = C->tick;
    } else {
      C->exp_of[s] = -1;
      C->tick_of[s] = 0u;
    }
  }
  return use_scatter ? 4u : 3u;
}

