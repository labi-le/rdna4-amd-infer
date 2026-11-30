/* Prompt lookup: the drafts from the text so far. t[0 .. n) are the tokens
 * (t[n-1]: the token at the step's position). Finds the earlier place whose
 * tokens before it match the longest suffix of t (up to LOOKUP_NMAX tokens,
 * the latest place on a tie) and copies up to D tokens after that place to
 * d[1 ..]. Returns the number of drafts; *mlen: the match length (0: none). */
enum { LOOKUP_NMAX = 16 };

/* The most tokens of a verify run: 8 (7 MTP drafts), or 1 + IE_LOOKUP_MAX
 * (default 7, up to 15) with the prompt lookup on; the GPU backend keeps
 * this many linear attention states. Default 7: 8 states (1.2 GB for Saluki
 * 27B) fit in VRAM next to the desktop's; with 16 (2.5 GB) part of the
 * model moved to system memory and a 16-token verify ran at PCIe speed
 * (RX 9070 XT, 2026-10-29: repeated text 5.6 vs 9.4 ms/token). At least 1 +
 * the drafts of spec_set_draft (8 drafts: 9 tokens). */
/* The most tokens of a verify run: 16 by default (supporting up to 15 tree or
 * lookup drafts + root in one target verify pass; IE_GDN_RECORDS=1 stores one
 * GDN state + 15 compact replay records in ~107 MB instead of 16 full states).
 * IE_VERIFY_MAX=N (2 .. 16) overrides. */
static uint32_t spec_dmax;
void spec_set_draft(uint32_t D) { spec_dmax = D; }
uint32_t spec_verify_max(void) {
  const uint32_t dn = spec_dmax + 1u > 8u ? spec_dmax + 1u : 8u;
  const char *vm = getenv("IE_VERIFY_MAX");
  if (vm && atoi(vm) >= 2) {
    uint32_t v = (uint32_t)atoi(vm);
    if (v > 16u) v = 16u;
    return v > dn ? v : dn;
  }
  const char *mt = getenv("IE_MTP_TREE");
  if (!(mt && mt[0] == '0')) return 16u > dn ? 16u : dn;
  const char *e = getenv("IE_LOOKUP");
  if (e && e[0] == '0') return dn;
  e = getenv("IE_LOOKUP_MAX");
  uint32_t n = e ? (uint32_t)atoi(e) : 15u;
  if (n > 15u) n = 15u;
  return n + 1u > dn ? n + 1u : dn;
}

/* The positions past the generated tokens that a verify run may use. */
uint32_t spec_room(uint32_t draft) {
  const uint32_t r = spec_verify_max() - 1u;
  return draft ? (r > draft ? r : draft) : 0u;
}
/* R31: Compact O(1) online Suffix Automaton (SAM) for prompt/history lookup with strict endpos <= n - 2 invariant. */
typedef struct {
  int32_t link;
  uint32_t len;
  uint32_t first_pos;
  uint32_t last_pos;
  int32_t head_edge;
} sam_state;
typedef struct {
  uint32_t tok;
  int32_t to;
  int32_t next;
} sam_edge;
typedef struct {
  uint64_t key;
  int32_t edge;
} sam_hslot;
typedef struct {
  sam_state *st;
  sam_edge *ed;
  sam_hslot *ht;
  uint32_t n_st, cap_st;
  uint32_t n_ed, cap_ed;
  uint32_t ht_mask;
  int32_t last;
  uint32_t built;
  uint32_t lp_done;
} ie_sam;

static inline uint64_t sam_key(int32_t st, uint32_t tok) {
  return ((uint64_t)(uint32_t)st << 24) | (uint64_t)(tok & 0xFFFFFFu);
}
static inline uint32_t sam_hash(uint64_t k, uint32_t mask) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  return (uint32_t)k & mask;
}
static int sam_init(ie_sam *S, uint32_t max_n) {
  memset(S, 0, sizeof *S);
  if (max_n < 64u) max_n = 64u;
  S->cap_st = 2u * max_n + 8u;
  S->cap_ed = 3u * max_n + 16u;
  uint32_t hsz = 64u;
  const uint64_t need = (uint64_t)S->cap_ed * 2u + 16u;
  while ((uint64_t)hsz < need && hsz < (1u << 24)) hsz <<= 1u;
  S->st = (sam_state *)malloc((size_t)S->cap_st * sizeof(sam_state));
  S->ed = (sam_edge *)malloc((size_t)S->cap_ed * sizeof(sam_edge));
  S->ht = (sam_hslot *)malloc((size_t)hsz * sizeof(sam_hslot));
  if (!S->st || !S->ed || !S->ht) {
    free(S->st), free(S->ed), free(S->ht);
    memset(S, 0, sizeof *S);
    return 0;
  }
  memset(S->ht, 0xFF, (size_t)hsz * sizeof(sam_hslot));
  S->ht_mask = hsz - 1u;
  S->n_st = 1u;
  S->st[0].link = -1;
  S->st[0].len = 0u;
  S->st[0].first_pos = 0u;
  S->st[0].last_pos = 0u;
  S->st[0].head_edge = -1;
  S->last = 0;
  return 1;
}
static void sam_free(ie_sam *S) {
  free(S->st), free(S->ed), free(S->ht);
  memset(S, 0, sizeof *S);
}
static inline int32_t sam_find_edge(const ie_sam *S, int32_t st, uint32_t tok) {
  const uint64_t k = sam_key(st, tok);
  uint32_t h = sam_hash(k, S->ht_mask);
  for (;;) {
    const uint64_t ck = S->ht[h].key;
    if (ck == 0xFFFFFFFFFFFFFFFFULL) return -1;
    if (ck == k) return S->ht[h].edge;
    h = (h + 1u) & S->ht_mask;
  }
}
static inline void sam_add_edge(ie_sam *S, int32_t st, uint32_t tok, int32_t to) {
  if (S->n_ed >= S->cap_ed) return;
  const int32_t ei = (int32_t)S->n_ed++;
  S->ed[ei].tok = tok;
  S->ed[ei].to = to;
  S->ed[ei].next = S->st[st].head_edge;
  S->st[st].head_edge = ei;
  const uint64_t k = sam_key(st, tok);
  uint32_t h = sam_hash(k, S->ht_mask);
  while (S->ht[h].key != 0xFFFFFFFFFFFFFFFFULL) h = (h + 1u) & S->ht_mask;
  S->ht[h].key = k;
  S->ht[h].edge = ei;
}
static void sam_extend(ie_sam *S, uint32_t tok, uint32_t pos) {
  if (!S->st || S->n_st + 2u > S->cap_st || S->n_ed + 8u > S->cap_ed) return;
  const int32_t cur = (int32_t)S->n_st++;
  S->st[cur].len = S->st[S->last].len + 1u;
  S->st[cur].first_pos = pos;
  S->st[cur].last_pos = pos;
  S->st[cur].head_edge = -1;
  int32_t p = S->last;
  while (p >= 0) {
    const int32_t ei = sam_find_edge(S, p, tok);
    if (ei >= 0) break;
    sam_add_edge(S, p, tok, cur);
    p = S->st[p].link;
  }
  if (p < 0) {
    S->st[cur].link = 0;
  } else {
    const int32_t q = S->ed[sam_find_edge(S, p, tok)].to;
    if (S->st[p].len + 1u == S->st[q].len) {
      S->st[cur].link = q;
    } else {
      const int32_t cl = (int32_t)S->n_st++;
      S->st[cl].len = S->st[p].len + 1u;
      S->st[cl].link = S->st[q].link;
      S->st[cl].first_pos = S->st[q].first_pos;
      S->st[cl].last_pos = S->st[q].last_pos;
      S->st[cl].head_edge = -1;
      for (int32_t e = S->st[q].head_edge; e >= 0; e = S->ed[e].next) {
        if (S->n_ed < S->cap_ed) sam_add_edge(S, cl, S->ed[e].tok, S->ed[e].to);
      }
      while (p >= 0) {
        const int32_t ei = sam_find_edge(S, p, tok);
        if (ei < 0 || S->ed[ei].to != q) break;
        S->ed[ei].to = cl;
        p = S->st[p].link;
      }
      S->st[q].link = cl;
      S->st[cur].link = cl;
    }
  }
  S->last = cur;
  S->built = pos + 1u;
}
static inline void sam_mark_lastpos(ie_sam *S, int32_t st_id, uint32_t pos) {
  int32_t v = S->st[st_id].link;
  for (int h = 0; h < 6 && v > 0; h++, v = S->st[v].link) S->st[v].last_pos = pos;
}
static uint32_t sam_query(ie_sam *S, const uint32_t *out, uint32_t n, uint32_t cap, uint32_t *ld, uint32_t *mlen) {
  *mlen = 0u;
  if (!S->st || n < 2u || cap == 0u) return 0u;
  if (S->built > 0u && S->lp_done < S->built && S->built < n) {
    sam_mark_lastpos(S, S->last, S->built - 1u);
    S->lp_done = S->built;
  }
  for (uint32_t p = S->built; p + 1u < n; p++) {
    sam_extend(S, out[p], p);
    sam_mark_lastpos(S, S->last, p);
    S->lp_done = p + 1u;
  }
  if (S->built < n) sam_extend(S, out[n - 1u], n - 1u);
  const int32_t v = S->st[S->last].link;
  if (v <= 0) return 0u;
  const uint32_t ml = S->st[v].len;
  if (ml == 0u) return 0u;
  uint32_t bi = S->st[v].last_pos;
  if (bi >= n - 1u || (n - 1u - bi < 4u && S->st[v].first_pos + 4u <= n - 1u)) bi = S->st[v].first_pos;
  if (bi >= n - 1u || out[bi] != out[n - 1u]) return 0u;
  const uint32_t avail = n - 1u - bi;
  const uint32_t c = avail < cap ? avail : cap;
  for (uint32_t j = 1u; j <= c; j++) ld[j] = out[bi + j];
  *mlen = ml;
  return c;
}

static void sam_reset(ie_sam *S) {
  if (!S || !S->st || !S->ht) return;
  memset(S->ht, 0xFF, (size_t)(S->ht_mask + 1u) * sizeof(sam_hslot));
  S->n_st = 1u;
  S->n_ed = 0u;
  S->st[0].link = -1;
  S->st[0].len = 0u;
  S->st[0].first_pos = 0u;
  S->st[0].last_pos = 0u;
  S->st[0].head_edge = -1;
  S->last = 0;
  S->built = 0u;
  S->lp_done = 0u;
}

/* R71 (H29): Persistent 2-Tier 256K Prompt-Suffix SAM (9.00 + 12.75 = 21.75 MiB host RAM <= 32 MiB, 0 B VRAM). */
#define PSAM_BUCKETS (1u << 20)   /* 1,048,576 buckets x 8 B (2-way) = 8.00 MiB */
#define PSAM_MAX_POS (1u << 18)   /* 262,144 positions x 4 B chain   = 1.00 MiB */
#define PSAM_WIN     65536u       /* Tier 2 exact SAM window         = 12.75 MiB */

typedef struct ie_sam_persist {
  uint32_t head[PSAM_BUCKETS][2]; /* [0]=most recent pos+1, [1]=second recent pos+1 (0=empty) */
  uint32_t prev[PSAM_MAX_POS];    /* singly linked chain of earlier occurrences at same bucket */
  uint32_t indexed_n;             /* prompt tokens already indexed in [0 .. indexed_n) */
  uint64_t prefix_hash;           /* sampled FNV-64 of tokens [0 .. indexed_n) to guard against convo switch */
  ie_sam recent;                  /* Tier 2 exact SAM over [recent_base .. n) */
  uint32_t recent_base;
} ie_sam_persist;

static inline uint32_t psam_fnv4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  uint64_t h = 14695981039346656037ULL;
  h = (h ^ (uint64_t)a) * 1099511628211ULL;
  h = (h ^ (uint64_t)b) * 1099511628211ULL;
  h = (h ^ (uint64_t)c) * 1099511628211ULL;
  h = (h ^ (uint64_t)d) * 1099511628211ULL;
  h ^= h >> 33;
  return (uint32_t)h;
}

static uint64_t psam_prefix_fp(const uint32_t *toks, uint32_t n) {
  uint64_t h = 14695981039346656037ULL ^ (uint64_t)n;
  const uint32_t h0 = n < 64u ? n : 64u;
  for (uint32_t i = 0u; i < h0; i++) h = (h ^ (uint64_t)toks[i]) * 1099511628211ULL;
  if (n > 64u) {
    const uint32_t s = n - 64u;
    for (uint32_t i = s; i < n; i++) h = (h ^ (uint64_t)toks[i]) * 1099511628211ULL;
    for (uint32_t i = 64u; i < s; i += 256u) h = (h ^ (uint64_t)toks[i]) * 1099511628211ULL;
  }
  return h;
}

static ie_sam_persist *psam_create(void) {
  ie_sam_persist *P = (ie_sam_persist *)calloc(1u, sizeof(ie_sam_persist));
  if (!P) return NULL;
  if (!sam_init(&P->recent, PSAM_WIN)) {
    free(P);
    return NULL;
  }
  return P;
}

static void psam_free(ie_sam_persist *P) {
  if (!P) return;
  sam_free(&P->recent);
  free(P);
}

static inline void psam_push(ie_sam_persist *P, uint32_t p, const uint32_t *toks) {
  const uint32_t b = psam_fnv4(toks[p - 3u], toks[p - 2u], toks[p - 1u], toks[p]) & (PSAM_BUCKETS - 1u);
  P->prev[p] = P->head[b][1];
  P->head[b][1] = P->head[b][0];
  P->head[b][0] = p + 1u;
}

static void psam_sync_prompt(ie_sam_persist *P, const uint32_t *toks, uint32_t n_prompt, uint32_t common_L) {
  if (!P || !toks) return;
  const uint32_t lim = n_prompt < PSAM_MAX_POS ? n_prompt : PSAM_MAX_POS;
  const int can_inc = (P->indexed_n > 0u && common_L >= P->indexed_n && P->indexed_n <= lim &&
                       psam_prefix_fp(toks, P->indexed_n) == P->prefix_hash);
  if (can_inc) {
    uint32_t start = P->indexed_n >= 3u ? P->indexed_n : 3u;
    for (uint32_t p = start; p < lim; p++) psam_push(P, p, toks);
    /* Extend Tier 2 exact SAM incrementally if still within window with >= 4K headroom for generated tokens */
    if (common_L >= P->recent_base + P->recent.built && n_prompt >= P->recent_base + P->recent.built &&
        n_prompt - P->recent_base <= PSAM_WIN - 4096u) {
      for (uint32_t p = P->recent_base + P->recent.built; p < n_prompt; p++) {
        sam_extend(&P->recent, toks[p], p - P->recent_base);
        sam_mark_lastpos(&P->recent, P->recent.last, p - P->recent_base);
        P->recent.lp_done = (p - P->recent_base) + 1u;
      }
    } else {
      P->recent_base = n_prompt > 49152u ? (n_prompt - 49152u) : 0u;
      sam_reset(&P->recent);
      for (uint32_t p = P->recent_base; p < n_prompt; p++) {
        sam_extend(&P->recent, toks[p], p - P->recent_base);
        sam_mark_lastpos(&P->recent, P->recent.last, p - P->recent_base);
        P->recent.lp_done = (p - P->recent_base) + 1u;
      }
    }
  } else {
    memset(P->head, 0, sizeof P->head);
    for (uint32_t p = 3u; p < lim; p++) psam_push(P, p, toks);
    P->recent_base = n_prompt > 49152u ? (n_prompt - 49152u) : 0u;
    sam_reset(&P->recent);
    for (uint32_t p = P->recent_base; p < n_prompt; p++) {
      sam_extend(&P->recent, toks[p], p - P->recent_base);
      sam_mark_lastpos(&P->recent, P->recent.last, p - P->recent_base);
      P->recent.lp_done = (p - P->recent_base) + 1u;
    }
  }
  P->indexed_n = lim;
  P->prefix_hash = psam_prefix_fp(toks, lim);
}

static uint32_t psam_query(ie_sam_persist *P, const uint32_t *out, uint32_t n, uint32_t n_prompt, uint32_t cap,
                           uint32_t *ld, uint32_t *mlen, int *from_tier1) {
  *mlen = 0u;
  if (from_tier1) *from_tier1 = 0;
  if (!P || n < 2u || cap == 0u) return 0u;
  uint32_t best_c = 0u, best_ml = 0u;
  /* Tier 2: exact 64K recent suffix + generated output SAM */
  if (n > P->recent_base + 1u && n - P->recent_base < PSAM_WIN) {
    best_c = sam_query(&P->recent, out + P->recent_base, n - P->recent_base, cap, ld, &best_ml);
  }
  /* Tier 1: full 256K 4-gram 2-way prompt hash index (exact backwards verification up to 32 tokens) */
  if (n >= 5u && n_prompt >= 5u) {
    const uint32_t b = psam_fnv4(out[n - 4u], out[n - 3u], out[n - 2u], out[n - 1u]) & (PSAM_BUCKETS - 1u);
    uint32_t slots[6];
    int ns = 0;
    if (P->head[b][0]) slots[ns++] = P->head[b][0];
    if (P->head[b][1] && P->head[b][1] != P->head[b][0]) slots[ns++] = P->head[b][1];
    uint32_t cur = P->head[b][1] ? P->prev[P->head[b][1] - 1u] : 0u;
    for (int hop = 0; hop < 4 && cur && ns < 6; hop++) {
      slots[ns++] = cur;
      cur = P->prev[cur - 1u];
    }
    uint32_t t1_ml = 0u, t1_bi = 0u;
    for (int s = 0; s < ns; s++) {
      const uint32_t cand = slots[s] - 1u;
      if (cand < 3u || cand + 1u >= n || cand >= n_prompt) continue;
      if (out[cand] != out[n - 1u]) continue;
      uint32_t L = 1u;
      while (L < 32u && L <= cand && L < n && out[cand - L] == out[n - 1u - L]) L++;
      if (L >= 4u && L > t1_ml) {
        t1_ml = L;
        t1_bi = cand;
        if (t1_ml == 32u) break;
      }
    }
    if (t1_ml >= 4u && t1_ml > best_ml) {
      const uint32_t avail = n - 1u - t1_bi;
      const uint32_t c = avail < cap ? avail : cap;
      for (uint32_t j = 1u; j <= c; j++) ld[j] = out[t1_bi + j];
      best_c = c;
      best_ml = t1_ml;
      if (from_tier1) *from_tier1 = 1;
    }
  }
  *mlen = best_ml;
  return best_c;
}

static ie_sam_persist *g_sam_p_cur = NULL;

static uint32_t lookup_draft(const uint32_t *t, uint32_t n, uint32_t D, uint32_t *d, uint32_t *mlen) {
  uint32_t best = 0, bi = 0;
  *mlen = 0;
  if (n < 2) return 0;
  const uint32_t last = t[n - 1];
  for (uint32_t i = n - 1; i-- > 0;) {
    if (t[i] != last) continue;
    uint32_t L = 1;
    while (L < LOOKUP_NMAX && L <= i && t[i - L] == t[n - 1 - L]) L++;
    if (L > best) {
      best = L, bi = i;
      if (best == LOOKUP_NMAX) break;
    }
  }
  if (!best) return 0;
  uint32_t c = n - 1 - bi; /* tokens after the place */
  if (c > D) c = D;
  for (uint32_t j = 0; j < c; j++) d[j + 1] = t[bi + 1 + j];
  *mlen = best;
  return c;
}

/* DFlash: drafts for the block [t(P), mask...] at P (the drafter context
 * is up to date): the block run, the top-k candidates of rows 1 .. n, and
 * the selector's path from the anchor t(P) (greedy). Returns n. */
static float *g_df_hp = NULL, *g_df_pc = NULL, *g_df_sc = NULL;
static size_t g_df_hp_cap = 0, g_df_r_cap = 0;

static float *g_spec_lg = NULL;
static size_t g_spec_lg_cap = 0;
static int g_spec_first_emitted = 0;

static float *spec_lg_ensure(size_t bytes) {
  if (bytes > g_spec_lg_cap) {
    float *p = realloc(g_spec_lg, bytes);
    if (!p) ie_die("spec_generate: out of memory");
    g_spec_lg = p;
    g_spec_lg_cap = bytes;
  }
  return g_spec_lg;
}

static void gen_scratch_free(void) {
  free(g_df_hp); g_df_hp = NULL; g_df_hp_cap = 0;
  free(g_df_pc); g_df_pc = NULL;
  free(g_df_sc); g_df_sc = NULL; g_df_r_cap = 0;
  free(g_spec_lg); g_spec_lg = NULL; g_spec_lg_cap = 0;
}

static uint32_t df_draft(backend *b, const model *m, const graph *g, sampler *sp, uint32_t tP, uint32_t P, uint32_t n, uint32_t *d,
                         float pmin) {
  const dflash *df = m->df;
  const uint32_t K = df->top_k, R = df->rank, B = n + 1;
  uint32_t bt[17];
  bt[0] = tP;
  for (uint32_t j = 1; j < B; j++) bt[j] = df->mask;
  float *uv = sp->cv;
  uint32_t *ci = sp->ci;
  static int nosel_env = -1; /* IE_DFLASH_SEL=0: the top candidate of each position (no selector) */
  if (nosel_env < 0) nosel_env = getenv("IE_DFLASH_SEL") && getenv("IE_DFLASH_SEL")[0] == '0';
  const int nosel = nosel_env || !df->has_sel; /* DFlash v1: no selector */
  const uint32_t ss = nosel ? 0u : g->bufs[g->df_sel].stride / 4u;
  /* IE_DFLASH_PASSES=N (default 1): run the block N times, each pass seeded with the previous
   * pass's chain (coarse first pass, then refinement against it), the last pass's top k the
   * drafts. IE_DFLASH_FILL=k: only the chain's first k rows are seeded (default: all n).
   * IE_DFLASH_STRIDE=s (default 1): seed the rows j with (j - 1) % s == 0, a skeleton at every
   * s-th position (s = 2: half the block known, the rest interpolated). */
  static int npass = -1, nfill = -1, nstride = -1;
  if (npass < 0) {
    const char *e = getenv("IE_DFLASH_PASSES");
    const char *f = getenv("IE_DFLASH_FILL");
    const char *s = getenv("IE_DFLASH_STRIDE");
    npass = e ? atoi(e) : 1;
    if (npass < 1) npass = 1;
    if (npass > 4) npass = 4;
    nfill = f ? atoi(f) : (int)n;
    if (nfill < 0) nfill = 0;
    if (nfill > (int)n) nfill = (int)n;
    nstride = s ? atoi(s) : 1;
    if (nstride < 1) nstride = 1;
  }
  float *hp = NULL, *pc = NULL, *sc = NULL;
  if (!nosel) {
    const size_t hp_need = (size_t)n * ss * 4u, r_need = (size_t)R * 4u;
    if (hp_need > g_df_hp_cap) {
      float *p = realloc(g_df_hp, hp_need);
      if (!p) ie_die("df_draft: out of memory");
      g_df_hp = p; g_df_hp_cap = hp_need;
    }
    if (r_need > g_df_r_cap) {
      float *p1 = realloc(g_df_pc, r_need), *p2 = realloc(g_df_sc, r_need);
      if (!p1 || !p2) ie_die("df_draft: out of memory");
      g_df_pc = p1; g_df_sc = p2; g_df_r_cap = r_need;
    }
    hp = g_df_hp; pc = g_df_pc; sc = g_df_sc;
  }
  for (int pass = 0; pass < npass; pass++) {
    b->run(b, 3, bt, B, P, 0, NULL, NULL);
    if (!b->topk(b, g->df_logits, 1, n, m->df_head.rows ? m->df_head.rows : m->vocab, K, uv, ci))
      ie_die("dflash: top k on the GPU failed");
    if (m->df_head.rows) /* draft vocabulary rows -> token ids */
      for (uint32_t j = 0; j < n * K; j++) ci[j] = model_draft_tok(m, ci[j]);
    if (!nosel) b->read_rows(b, g->df_sel, 1, n, hp);
    uint32_t prev = tP;
    for (uint32_t j = 0; j < n && nosel; j++) {
      uint32_t bi = 0;
      for (uint32_t c = 1; c < K; c++) if (uv[j * K + c] > uv[j * K + bi]) bi = c;
      d[j + 1] = ci[j * K + bi];
    }
    for (uint32_t j = 0; j < n && !nosel; j++) {
      model_df_code(m, 0, prev, pc);
      const float *h = hp + (size_t)j * ss;
      for (uint32_t r = 0; r < R; r++) pc[r] *= h[r];
      float best = -INFINITY;
      uint32_t bi = 0;
      for (uint32_t c = 0; c < K; c++) {
        const uint32_t tok = ci[j * K + c];
        model_df_code(m, 1, tok, sc);
        float s = 0.0f;
        for (uint32_t r = 0; r < R; r++) s += pc[r] * sc[r];
        s += uv[j * K + c];
        if (s > best) best = s, bi = tok;
      }
      d[j + 1] = prev = bi;
    }
    if (pass + 1 < npass) /* the next pass reads the chain: the coarse plan, then the refinement */
      for (uint32_t j = 1; j <= (uint32_t)nfill; j++)
        if ((int)((j - 1) % (uint32_t)nstride) == 0) bt[j] = d[j];
  }
  /* Keep the drafts while the drafter's probability of each (softmax over
   * its top K logits) is at least pmin, as the MTP drafts. */
  uint32_t nd = 0;
  for (uint32_t j = 0; j < n; j++) {
    const float *u = uv + j * K;
    float mx = u[0], z = 0.0f, pd = 0.0f;
    for (uint32_t c = 1; c < K; c++) mx = u[c] > mx ? u[c] : mx;
    for (uint32_t c = 0; c < K; c++) {
      const float e = expf(u[c] - mx);
      z += e;
      if (ci[j * K + c] == d[j + 1]) pd = e;
    }
    if (pd < pmin * z) break;
    nd = j + 1;
  }
  return nd;
}

/* DDTree (arXiv 2604.12989) from one DFlash block: the most likely prefixes of the block's per-row candidates (row
 * j: the top K of position P + j, softmax over them), best first by the product of their probabilities, while that
 * product is at least pmin, at most B nodes; node 0 the root tP. Laid out depth first, the most likely child first
 * (so the usual path, the top candidate of each row, is nodes 1, 2, ..: no rows to move at accept). Returns the
 * number of nodes (1: none); tok / par get them. */
static uint32_t dd_tree(const float *uv, const uint32_t *ci, uint32_t K, uint32_t rows, uint32_t B, float pmin, uint32_t tP,
                        uint32_t *tok, uint8_t *par, const float *vc, float td) {
  float pr[16][64];
  for (uint32_t j = 0; j < rows && j < 16u; j++) { /* softmax over the row's top K (values descending) */
    const float *u = uv + (size_t)j * K;
    float z = 0.0f;
    for (uint32_t c = 0; c < K; c++) z += expf(u[c] - u[0]);
    for (uint32_t c = 0; c < K; c++) pr[j][c] = expf(u[c] - u[0]) / z;
  }
  /* best first: candidates (prob, parent node, depth, rank); nodes in pop order */
  typedef struct { float p; uint32_t par, dep, rank; } cand;
  cand cq[64];
  uint32_t nc = 0, n = 1, ndep[16], nrank[16], npar[16];
  float np[16];
  np[0] = 1.0f, ndep[0] = 0, nrank[0] = 0, npar[0] = 0;
  if (rows) cq[nc++] = (cand){pr[0][0], 0, 1, 0};
  while (nc && n <= B && n < 16u) {
    uint32_t bi = 0;
    for (uint32_t i = 1; i < nc; i++) if (cq[i].p > cq[bi].p) bi = i;
    const cand c = cq[bi];
    cq[bi] = cq[--nc];
    if (c.p < pmin) break;
    np[n] = c.p, npar[n] = c.par, ndep[n] = c.dep, nrank[n] = c.rank;
    if (c.rank + 1u < K && nc < 64u) cq[nc++] = (cand){np[c.par] * pr[c.dep - 1u][c.rank + 1u], c.par, c.dep, c.rank + 1u};
    if (c.dep < rows && c.dep < 15u && nc < 64u) cq[nc++] = (cand){c.p * pr[c.dep][0], n, c.dep + 1u, 0};
    n++;
  }
  /* the cost cut (vc: the verify time of 1 .. 16 tokens, td: the draft time, both relative): the nodes come in order
   * of falling path probability, so each first n is a tree; keep the n with the most expected tokens per time,
   * (1 + the sum of the path probabilities) / (td + vc[n - 1]) */
  if (vc && n > 1u) {
    float e = 0.0f, best = 1.0f / (td + vc[0]);
    uint32_t bn = 1;
    for (uint32_t i = 1; i < n; i++) {
      e += np[i];
      const float r = (1.0f + e) / (td + vc[i]);
      if (r > best) best = r, bn = i + 1u;
    }
    n = bn;
  }
  /* depth first, children by rank (= probability) */
  uint32_t order[16], no = 0, stk[16], ns = 0, idx[16];
  stk[ns++] = 0;
  while (ns) {
    const uint32_t x = stk[--ns];
    idx[x] = no, order[no++] = x;
    for (uint32_t r = 16; r-- > 0;) /* push the children, the largest rank first: rank 0 on top */
      for (uint32_t y = 1; y < n; y++)
        if (npar[y] == x && nrank[y] == r && ns < 16u) stk[ns++] = y;
  }
  for (uint32_t i = 0; i < no; i++) {
    const uint32_t x = order[i];
    tok[i] = x ? ci[(size_t)(ndep[x] - 1u) * K + nrank[x]] : tP;
    par[i] = (uint8_t)(x ? idx[npar[x]] : 0u);
  }
  return no;
}

/* ---- Batched Probability-Guided MTP Tree Speculation + Free Suffix Lookup ----
 *
 * Builds a multi-branch draft tree of up to W drafts (IE_MTP_TREE_W, default 12,
 * max 15 -> T <= 16 target verify tokens) in ~2.5-3 MTP passes instead of 5-7
 * serial 1-token passes:
 *   - Catch-up pass (mandatory): updates blk.64 KV for positions P-k .. P and
 *     fetches root top-K (K = 8, fitting ie_topk_max + ie_topk_sel fast path
 *     for 40,960-row out_draft). Selects up to 3 root branches (c0, c1, c2).
 *   - Batched MTP Pass 1 (T = 1..3 in ONE blk.64 pass): expands (c0, c1[, c2])
 *     together via graph.mtp_tr -> picks top depth-2 children (c00, c01, c10, ..).
 *   - Batched MTP Pass 2 (T = 1..3 in ONE blk.64 pass): expands depth-2 frontier
 *     -> picks top depth-3 children (c000, c001, c010, ..).
 *   - Gated MTP Pass 3 (T = 1..2 when path prob >= 0.25) [+ optional T = 1 Pass 4
 *     when path prob >= 0.40]: extends deepest high-confidence branch to c0000[0].
 *   - Free 0-ms CPU suffix-lookup graft (lookup_draft): grafts 2..4 tokens from
 *     the longest prompt/answer suffix match into remaining node budget up to W,
 *     deduplicating shared prefix edges against already-drafted MTP nodes. */
enum { MTP_TK = 8, QDIST_MAX = 32 };

typedef struct {
  uint32_t tok;
  uint8_t par, dep, slot, stoch, from_lk;
  uint8_t path[16]; /* blk.64 KV slot offsets relative to P along root .. self */
  float p;
} mtp_tnode;

typedef struct {
  uint8_t n; /* > 0 when this node's primary child was sampled from q[0..n-1] */
  uint32_t id[QDIST_MAX];
  double q[QDIST_MAX];
} mtp_qdist;

static double drng_u01(uint64_t *r) {
  *r ^= *r >> 12, *r ^= *r << 25, *r ^= *r >> 27;
  return (double)((*r * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}

static void mtp_qdist_make(const sampler *sp, uint32_t V, int rej_on, const float *uv, const uint32_t *ci,
                           const float *up_in, float *ep_out, mtp_qdist *qd) {
  qd->n = 0;
  for (uint32_t c = 0; c < MTP_TK; c++) ep_out[c] = up_in[c];
  if (!rej_on || !sp || sp->temp <= 0.0f) return;
  const uint32_t lim = sp->vocab ? sp->vocab : V;
  const uint32_t kcap = sample_k(sp, V);
  uint32_t id_t[MTP_TK], nq = 0;
  float v_t[MTP_TK];
  for (uint32_t c = 0; c < MTP_TK && nq < kcap; c++) {
    if (ci[c] >= lim || !isfinite(uv[c]) || !(up_in[c] > 0.0f)) continue;
    int dup = 0;
    for (uint32_t j = 0; j < nq; j++)
      if (id_t[j] == ci[c]) { dup = 1; break; }
    if (dup) continue;
    id_t[nq] = ci[c], v_t[nq] = uv[c], nq++;
  }
  if (!nq) return;
  double w[MTP_TK], z8 = 0.0;
  for (uint32_t c = 0; c < nq; c++) {
    const double e = exp((double)(v_t[c] - v_t[0]) / (double)sp->temp);
    w[c] = isfinite(e) ? e : 0.0;
    z8 += w[c];
  }
  if (!(z8 > 0.0) || !isfinite(z8)) return;
  double mass8 = 0.0;
  for (uint32_t c = 0; c < MTP_TK; c++)
    if (up_in[c] > 0.0f && isfinite(up_in[c])) mass8 += (double)up_in[c];
  double z_tail = 0.0;
  if (mass8 < 0.999999 && up_in[0] > 1e-12f) {
    const double tail1 = (1.0 - mass8) / (double)up_in[0];
    const double v_edge = (double)(v_t[nq - 1] - v_t[0]);
    z_tail = sp->temp <= 1.0f ? tail1 * exp(v_edge * (1.0 / (double)sp->temp - 1.0)) : tail1;
    if (!isfinite(z_tail) || z_tail < 0.0) z_tail = 0.0;
  }
  const double inv_tot = 1.0 / (z8 + z_tail);
  for (uint32_t c = 0; c < MTP_TK; c++) ep_out[c] = 0.0f;
  for (uint32_t c = 0; c < nq; c++) ep_out[c] = (float)(w[c] * inv_tot);

  uint32_t mq = nq;
  double zq = z8;
  if (sp->top_p < 1.0f && nq > 1u) {
    double cum = 0.0;
    uint32_t m = 0;
    while (m < nq && cum < (double)sp->top_p * z8) cum += w[m++];
    if (!m) m = 1u, cum = w[0];
    mq = m, zq = cum;
  }
  if (!(zq > 0.0) || !isfinite(zq)) return;
  qd->n = (uint8_t)mq;
  const double inv_q = 1.0 / zq;
  for (uint32_t c = 0; c < mq; c++) qd->id[c] = id_t[c], qd->q[c] = w[c] * inv_q;
}

static uint32_t mtp_qdist_draw(const mtp_qdist *qd, uint64_t *drng) {
  double u = drng_u01(drng);
  uint32_t last = 0;
  for (uint32_t c = 0; c < qd->n; c++) {
    if (qd->q[c] > 0.0) last = c;
    u -= qd->q[c];
    if (u <= 0.0 && qd->q[c] > 0.0) return c;
  }
  return last;
}

static void mtp_probs(const float *uv, uint32_t K, float *pr) {
  if (!K || !isfinite(uv[0])) {
    for (uint32_t c = 0; c < K; c++) pr[c] = 0.0f;
    return;
  }
  float z = 0.0f;
  for (uint32_t c = 0; c < K; c++) {
    const float e = isfinite(uv[c]) ? expf(uv[c] - uv[0]) : 0.0f;
    pr[c] = e, z += e;
  }
  const float inv = z > 0.0f ? 1.0f / z : 0.0f;
  for (uint32_t c = 0; c < K; c++) pr[c] *= inv;
}

static void mtp_run_topk(backend *b, const model *m, const graph *g, const uint32_t *toks, uint32_t T, uint32_t pos,
                         int last_only, uint32_t r0, uint32_t nrows, float *uv, uint32_t *ci, float *up) {
  struct ie_mtp_tree *mtr = graph_mtp_tr(g);
  const uint32_t nv = m->out_draft.rows ? m->out_draft.rows : m->vocab;
  const uint32_t K = nv < MTP_TK ? nv : MTP_TK;
  uint32_t da[16];
  float dp[16], lse[16];
  for (uint32_t r = 0; r < 16u; r++) lse[r] = NAN;
  mtr->topk_k = K, mtr->topk_row = r0, mtr->topk_n = nrows;
  mtr->topk_v = uv, mtr->topk_i = ci, mtr->topk_lse = lse, mtr->topk_done = 0;
  b->run(b, 1, toks, T, pos, last_only, da, dp);
  const int done = mtr->topk_done;
  mtr->on = 0, mtr->topk_k = 0, mtr->topk_v = NULL, mtr->topk_i = NULL, mtr->topk_lse = NULL, mtr->topk_done = 0;
  if (!done && !b->topk(b, g->mtp_logits, r0, nrows, nv, K, uv, ci))
    ie_die("mtp tree: top k on the GPU failed");
  if (m->out_draft.rows)
    for (uint32_t j = 0; j < nrows * K; j++) ci[j] = model_draft_tok(m, ci[j]);
  for (uint32_t r = nrows; r-- > 0;) {
    float rp[MTP_TK];
    uint32_t ri[MTP_TK];
    if (done && isfinite(lse[r])) {
      for (uint32_t c = 0; c < K; c++) {
        const float v = uv[(size_t)r * K + c];
        rp[c] = isfinite(v) ? expf(v - lse[r]) : 0.0f;
      }
    } else {
      mtp_probs(uv + (size_t)r * K, K, rp);
    }
    for (uint32_t c = 0; c < K; c++) ri[c] = ci[(size_t)r * K + c];
    for (uint32_t c = K; c < MTP_TK; c++) rp[c] = 0.0f, ri[c] = 0u;
    memcpy(up + (size_t)r * MTP_TK, rp, sizeof rp);
    memcpy(ci + (size_t)r * MTP_TK, ri, sizeof ri);
  }
}

static void mtp_run_frontier(backend *b, const model *m, const graph *g, uint32_t P, mtp_tnode *tr, const uint8_t *fidx,
                             uint32_t nf, uint32_t *slot_next, uint8_t *pgrow, float *uv, uint32_t *ci, float *up) {
  struct ie_mtp_tree *mtr = graph_mtp_tr(g);
  uint8_t ngrow[16] = {0};
  int contig = nf == 1u && *slot_next == tr[fidx[0]].dep;
  if (contig) {
    const uint8_t u = fidx[0], pu = tr[u].par;
    for (uint32_t e = 0; e <= tr[pu].dep; e++)
      if (tr[pu].path[e] != e) contig = 0;
  }
  if (contig) {
    const uint8_t u = fidx[0], pu = tr[u].par;
    tr[u].slot = (uint8_t)(*slot_next)++;
    memcpy(tr[u].path, tr[pu].path, tr[pu].dep + 1u);
    tr[u].path[tr[u].dep] = tr[u].slot;
    b->copy_rows(b, g->mtp_h, 0, g->mtp_g, pgrow[pu], 1);
    mtr->on = 0;
    mtp_run_topk(b, m, g, &tr[u].tok, 1u, P + tr[u].dep, 1, 0u, 1u, uv, ci, up);
    ngrow[u] = 0;
    memcpy(pgrow, ngrow, sizeof ngrow);
    return;
  }
  uint32_t ftok[16];
  for (uint32_t f = 0; f < nf; f++) {
    const uint8_t u = fidx[f], pu = tr[u].par;
    tr[u].slot = (uint8_t)(*slot_next + f);
    memcpy(tr[u].path, tr[pu].path, tr[pu].dep + 1u);
    tr[u].path[tr[u].dep] = tr[u].slot;
    mtr->dep[f] = tr[u].dep;
    memcpy(mtr->path[f], tr[u].path, tr[u].dep + 1u);
    ftok[f] = tr[u].tok;
    b->copy_rows(b, g->mtp_h, f, g->mtp_g, pgrow[pu], 1);
    ngrow[u] = (uint8_t)f;
  }
  mtr->on = 1, mtr->slot_base = *slot_next;
  *slot_next += nf;
  mtp_run_topk(b, m, g, ftok, nf, P, 0, 0u, nf, uv, ci, up);
  memcpy(pgrow, ngrow, sizeof ngrow);
}

typedef struct {
  uint32_t tok;
  uint8_t par;
  float p;
} mtp_cand;

static void mtp_sort_cands(mtp_cand *c, uint32_t n) {
  for (uint32_t i = 1; i < n; i++) {
    const mtp_cand x = c[i];
    uint32_t j = i;
    while (j && c[j - 1].p < x.p) c[j] = c[j - 1], j--;
    c[j] = x;
  }
}

static int mtp_ch_gt(const mtp_tnode *tr, uint32_t a, uint32_t b) {
  if (tr[a].stoch != tr[b].stoch) return tr[a].stoch > tr[b].stoch;
  return tr[a].p > tr[b].p;
}

static void mtp_draft_tree(backend *b, const model *m, const graph *g, const sampler *sp, uint32_t V, int rej_on,
                           uint64_t *drng, const uint32_t *out, uint32_t n, uint32_t P, uint32_t k, uint32_t hrow,
                           uint32_t tP, uint32_t D, uint32_t max_tn, int lk_on, uint32_t lk_min, uint32_t lk_long,
                           uint32_t lk_agree, uint32_t lk_max, float pmin, float p_branch, float p_child, float p_deep,
                           float *uv, uint32_t *ci, uint32_t *d, uint32_t *nd_out, uint32_t *tk, uint8_t *tpar,
                           uint32_t *tree_n_out, mtp_qdist *q_out, uint32_t *lk_np) {
  static int max_d_env = -1;
  static float p_unc = -1.0f, p_par1 = -1.0f, p_t9 = -1.0f, p_t16 = -1.0f;
  if (max_d_env < 0) max_d_env = getenv("IE_MTP_MAX_D") ? atoi(getenv("IE_MTP_MAX_D")) : 0;
  if (p_unc < 0.0f) p_unc = getenv("IE_MTP_UNC_P") ? (float)atof(getenv("IE_MTP_UNC_P")) : 0.06f;
  if (p_par1 < 0.0f) p_par1 = getenv("IE_MTP_PAR1_P") ? (float)atof(getenv("IE_MTP_PAR1_P")) : 0.18f;
  if (p_t9 < 0.0f) p_t9 = getenv("IE_MTP_TIER9_P") ? (float)atof(getenv("IE_MTP_TIER9_P")) : 0.10f;
  if (p_t16 < 0.0f) p_t16 = getenv("IE_MTP_TIER16_P") ? (float)atof(getenv("IE_MTP_TIER16_P")) : 0.42f;

  static int mp_env = -1;
  if (mp_env < 0) mp_env = !(getenv("IE_ATTN_LONG_MP") && getenv("IE_ATTN_LONG_MP")[0] == '0');
  const int mp_q8 = mp_env && m->hd == 256u && (m->n_kv ? m->n_head / m->n_kv : 6u) == 6u &&
                    b->kv_rowb == (uint64_t)m->n_kvl * m->n_kv * (m->hd + (m->hd >> 4)) * 2u;
  static int has_t16_env = -1, has_par1_env = -1;
  if (has_t16_env < 0) has_t16_env = getenv("IE_MTP_TIER16_P") != NULL;
  if (has_par1_env < 0) has_par1_env = getenv("IE_MTP_PAR1_P") != NULL;
  /* When ie_attn_long_mp is active (hd=256, grp=6, Q8 KV), nt <= 8 runs _tr8 + 1-pass ie_attn_long_mp
   * whereas nt >= 9 jumps to _tr16 + 4..6-pass ie_attn_long; keep pure MTP trees inside nt <= 8. */
  const uint32_t mtp_cap = (mp_q8 && max_tn > 8u && !has_t16_env && max_d_env <= 0) ? 8u : max_tn;

  const int samp = (sp && sp->temp > 0.0f);
  const float p_keep = samp ? pmin * (P >= 8192u ? 0.68f : 0.80f) : pmin;
  const float p_deep_eff = samp ? (P >= 8192u ? 0.24f : 0.32f) : p_deep;
  /* At short context (< 8K) nf=1 avoids WDDM H2D table copies unless root is genuinely split;
   * at long context (>= 8K), verify KV cost dominates so nf=2 2-branch expansion wins */
  const float p_par_eff = has_par1_env ? p_par1
                                       : (samp ? (P >= 8192u ? 0.16f : 2.0f) : (P >= 8192u ? p_par1 : 0.28f));
  const float p_br_eff = samp ? (p_branch < 0.05f ? p_branch : 0.05f) : p_branch;
  const float p_ch_eff = samp ? (p_child < 0.04f ? p_child : 0.04f) : p_child;

  float up[16 * MTP_TK], ep0_arr[MTP_TK], ep1_arr[MTP_TK];
  mtp_qdist tr_q[16];
  memset(tr_q, 0, sizeof tr_q);
  memset(q_out, 0, 16u * sizeof *q_out);

  struct ie_mtp_tree *mtr = graph_mtp_tr(g);
  mtr->on = 0;
  b->copy_rows(b, g->mtp_h, 0, g->h_out, hrow, k + 1u);
  mtp_run_topk(b, m, g, &out[P - k], k + 1u, P - k, 0, k, 1u, uv, ci, up);

  mtp_qdist qd0;
  mtp_qdist_make(sp, V, rej_on, uv, ci, up, ep0_arr, &qd0);
  tr_q[0] = qd0;

  uint32_t ml = 0, ld[16], nl = lk_on ? lookup_draft(out, n, lk_max, ld, &ml) : 0u;
  if (nl && ml < lk_min) nl = 0u;

  mtp_tnode tr[16];
  memset(tr, 0, sizeof tr);
  tr[0].tok = tP, tr[0].par = 0, tr[0].dep = 0, tr[0].slot = 0, tr[0].path[0] = 0, tr[0].p = 1.0f;
  uint32_t nt = 1u, slot_next = 1u;
  uint8_t pgrow[16] = {0};
  pgrow[0] = (uint8_t)k;

  /* 1. Uncertain root: run ZERO extra MTP passes (0 ms draft cost),
   *    verifying up to 3 deterministic top root candidates inside ultra-fast _tr4 (nt <= 4). */
  const float r_u0 = P >= 8192u ? 0.60f : 0.78f, r_u1 = P >= 8192u ? 1.05f : 1.30f;
  const int root_unc = samp ? (ep0_arr[0] < pmin * r_u0 && (ep0_arr[0] + ep0_arr[1]) < pmin * r_u1)
                            : (ep0_arr[0] < pmin);
  if (root_unc) {
    const uint32_t cap4 = max_tn < 4u ? max_tn : 4u;
    const uint32_t nr0 = qd0.n > 0u ? qd0.n : MTP_TK;
    for (uint32_t r = 0; r < 3u && r < nr0 && nt < cap4; r++) {
      const uint32_t rtok = qd0.n > 0u ? qd0.id[r] : ci[r];
      if (ep0_arr[r] < p_unc) break;
      const uint8_t idx = (uint8_t)nt++;
      tr[idx].tok = rtok, tr[idx].par = 0, tr[idx].dep = 1, tr[idx].p = ep0_arr[r];
    }
    if (nl >= 1u && ml >= 3u && nt < cap4) {
      int dup = 0;
      for (uint32_t y = 1; y < nt; y++)
        if (tr[y].par == 0u && tr[y].tok == ld[1]) dup = 1;
      if (!dup) {
        const uint8_t idx = (uint8_t)nt++;
        tr[idx].tok = ld[1], tr[idx].par = 0, tr[idx].dep = 1, tr[idx].p = 0.05f, tr[idx].from_lk = 1;
        (*lk_np)++;
      }
    }
    goto emit_tree;
  }

  /* 2. Deterministic Top-K multi-branch frontier (nf <= 2) + free sibling leaves + lookup rules (a) & (b).
   *    Keeping ci[0] deterministic on the primary trunk prevents random draws from truncating the trunk, while
   *    spec_rej_step's without-replacement conditional verification preserves the exact target distribution and
   *    accepts any drafted child at a node with full sum_r p_target(child_r) probability. */
  uint32_t max_d = max_d_env > 0 ? (uint32_t)max_d_env
                                 : (samp ? (P >= 16384u ? (ep0_arr[0] >= 0.32f ? D : (D > 5u ? 5u : D))
                                                        : (ep0_arr[0] >= 0.58f ? D : (D > 4u ? 4u : D)))
                                         : (D >= 5u ? D + 1u : D));
  if (max_d + 1u > mtp_cap) max_d = mtp_cap - 1u;
  const uint32_t lk_cap = (mp_q8 && (P >= 32768u || nl < 11u) && max_tn > 8u) ? 8u : max_tn;

  const uint32_t r0_tok = qd0.n > 0u ? qd0.id[0] : ci[0];
  const uint32_t r0_cnt = qd0.n > 0u ? qd0.n : MTP_TK;
  int lk_match_top = (nl > lk_agree && r0_tok == ld[1]);
  if (lk_match_top && ml >= lk_long && (lk_agree <= 1u || D < 2u || P + slot_next + 1u > g->n_ctx)) {
    for (uint32_t j = 1; j <= nl; j++) d[j] = ld[j];
    *nd_out = nl, *tree_n_out = 0u, (*lk_np)++;
    return;
  }

  mtp_cand sibs[48];
  uint32_t nsib = 0;
  uint8_t fcur[2] = {1, 0};
  uint32_t nf = 1u;
  int lk_match = lk_match_top;

  tr[1].tok = r0_tok, tr[1].par = 0, tr[1].dep = 1, tr[1].p = ep0_arr[0], nt = 2u;
  if (!lk_match && r0_cnt > 1u && ep0_arr[1] >= p_par_eff && nt + 1u < mtp_cap && D >= 2u &&
      slot_next + 2u <= 16u && P + slot_next + 2u <= g->n_ctx) {
    const uint8_t idx = (uint8_t)nt++;
    tr[idx].tok = qd0.n > 0u ? qd0.id[1] : ci[1];
    tr[idx].par = 0, tr[idx].dep = 1, tr[idx].p = ep0_arr[1];
    fcur[nf++] = idx;
  }
  for (uint32_t r = nf; r < 4u && r < r0_cnt && nsib < 48u; r++) {
    const uint32_t rtok = qd0.n > 0u ? qd0.id[r] : ci[r];
    if (ep0_arr[r] >= p_br_eff) sibs[nsib++] = (mtp_cand){rtok, 0, ep0_arr[r]};
  }

  uint8_t trunk_end = 1u;
  uint32_t trunk_len = 1u;

  for (uint32_t dep = 1u; dep < max_d && nt < mtp_cap && slot_next + nf <= 16u && P + slot_next + nf <= g->n_ctx; dep++) {
    mtp_run_frontier(b, m, g, P, tr, fcur, nf, &slot_next, pgrow, uv, ci, up);

    const uint8_t u0 = fcur[0];
    mtp_qdist qd_u0;
    mtp_qdist_make(sp, V, rej_on, uv, ci, up, ep0_arr, &qd_u0);
    tr_q[u0] = qd_u0;
    const uint32_t cnt0 = qd_u0.n > 0u ? qd_u0.n : MTP_TK;
    const uint32_t tok0 = qd_u0.n > 0u ? qd_u0.id[0] : ci[0];
    const float ep0 = ep0_arr[0], cp0 = tr[u0].p * ep0;

    uint8_t u1 = 0;
    uint32_t cnt1 = 0, tok1_top = 0;
    float ep1_top = 0.0f, cp1_top = 0.0f;
    if (nf == 2u) {
      u1 = fcur[1];
      mtp_qdist qd_u1;
      mtp_qdist_make(sp, V, rej_on, uv + MTP_TK, ci + MTP_TK, up + MTP_TK, ep1_arr, &qd_u1);
      tr_q[u1] = qd_u1;
      cnt1 = qd_u1.n > 0u ? qd_u1.n : MTP_TK;
      tok1_top = qd_u1.n > 0u ? qd_u1.id[0] : ci[MTP_TK];
      ep1_top = ep1_arr[0], cp1_top = tr[u1].p * ep1_top;
    }

    /* Rule (a): long lookup match agreed on lk_agree drafts -> take full lookup chain immediately! */
    if (lk_match && ep0 >= p_keep && tok0 == ld[dep + 1u] && dep + 1u >= lk_agree && ml >= lk_long) {
      for (uint32_t r = 1u; r < 3u && r < cnt0 && nsib < 48u; r++) {
        const uint32_t rtok = qd_u0.n > 0u ? qd_u0.id[r] : ci[r];
        const float ep = ep0_arr[r], cp = tr[u0].p * ep;
        if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u0, cp};
      }
      if (nf == 2u) {
        for (uint32_t r = 0u; r < 2u && r < cnt1 && nsib < 48u; r++) {
          const uint32_t rtok = tr_q[u1].n > 0u ? tr_q[u1].id[r] : ci[MTP_TK + r];
          const float ep = ep1_arr[r], cp = tr[u1].p * ep;
          if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u1, cp};
        }
      }
      for (uint32_t j = dep + 1u; j <= nl && nt < lk_cap; j++) {
        const uint8_t idx = (uint8_t)nt++;
        tr[idx].tok = ld[j], tr[idx].par = trunk_end, tr[idx].dep = (uint8_t)j, tr[idx].p = cp0, tr[idx].from_lk = 1;
        trunk_end = idx, trunk_len = j;
      }
      (*lk_np)++;
      lk_match = 0;
      break;
    }

    const int keep_trunk = (dep < D) ? (ep0 >= p_keep) : (ep0 >= p_keep && cp0 >= p_deep_eff);
    if (!keep_trunk) {
      for (uint32_t r = 0u; r < 3u && r < cnt0 && nsib < 48u; r++) {
        const uint32_t rtok = qd_u0.n > 0u ? qd_u0.id[r] : ci[r];
        const float ep = ep0_arr[r], cp = tr[u0].p * ep;
        if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u0, cp};
      }
      if (nf == 2u) {
        for (uint32_t r = 0u; r < 2u && r < cnt1 && nsib < 48u; r++) {
          const uint32_t rtok = tr_q[u1].n > 0u ? tr_q[u1].id[r] : ci[MTP_TK + r];
          const float ep = ep1_arr[r], cp = tr[u1].p * ep;
          if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u1, cp};
        }
      }
      break;
    }

    const uint8_t idx0 = (uint8_t)nt++;
    tr[idx0].tok = tok0, tr[idx0].par = u0, tr[idx0].dep = (uint8_t)(dep + 1u), tr[idx0].p = cp0;
    trunk_end = idx0, trunk_len = dep + 1u;
    if (lk_match && (dep + 1u > nl || tok0 != ld[dep + 1u])) lk_match = 0;

    /* Dynamic 2nd frontier node at dep == 1 only (keeping dep >= 2 on fast contiguous nf=1 path) */
    const uint32_t tok0_alt = cnt0 > 1u ? (qd_u0.n > 0u ? qd_u0.id[1] : ci[1]) : 0u;
    const float ep0_alt = cnt0 > 1u ? ep0_arr[1] : 0.0f, cp0_alt = tr[u0].p * ep0_alt;
    const int can_par = !lk_match && dep == 1u && dep + 1u < max_d && nt + 1u < mtp_cap &&
                        slot_next + 2u <= 16u && P + slot_next + 2u <= g->n_ctx;
    const int ok_b = (nf == 2u && cnt1 > 0u && ep1_top >= p_keep && cp1_top >= p_par_eff);
    const int ok_a = (cnt0 > 1u && ep0_alt >= p_par_eff && cp0_alt >= p_par_eff);

    fcur[0] = idx0, nf = 1u;
    uint32_t r0_start = 1u, r1_start = 0u;
    if (can_par && (ok_b || ok_a)) {
      if (ok_b && (!ok_a || cp1_top >= cp0_alt)) {
        const uint8_t idx1 = (uint8_t)nt++;
        tr[idx1].tok = tok1_top, tr[idx1].par = u1, tr[idx1].dep = (uint8_t)(dep + 1u), tr[idx1].p = cp1_top;
        fcur[nf++] = idx1, r1_start = 1u;
      } else {
        const uint8_t idx1 = (uint8_t)nt++;
        tr[idx1].tok = tok0_alt, tr[idx1].par = u0, tr[idx1].dep = (uint8_t)(dep + 1u), tr[idx1].p = cp0_alt;
        fcur[nf++] = idx1, r0_start = 2u;
      }
    }

    for (uint32_t r = r0_start; r < 4u && r < cnt0 && nsib < 48u; r++) {
      const uint32_t rtok = qd_u0.n > 0u ? qd_u0.id[r] : ci[r];
      const float ep = ep0_arr[r], cp = tr[u0].p * ep;
      if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u0, cp};
    }
    if (u1) {
      for (uint32_t r = r1_start; r < 3u && r < cnt1 && nsib < 48u; r++) {
        const uint32_t rtok = tr_q[u1].n > 0u ? tr_q[u1].id[r] : ci[MTP_TK + r];
        const float ep = ep1_arr[r], cp = tr[u1].p * ep;
        if (ep >= p_br_eff && cp >= p_ch_eff) sibs[nsib++] = (mtp_cand){rtok, u1, cp};
      }
    }
  }

  /* Rule (b): after MTP trunk stops, if all trunk_len >= lk_agree drafts matched lookup, extend trunk with lookup! */
  if (lk_match && trunk_len >= lk_agree && nl > trunk_len) {
    for (uint32_t j = trunk_len + 1u; j <= nl && nt < lk_cap; j++) {
      const uint8_t idx = (uint8_t)nt++;
      tr[idx].tok = ld[j], tr[idx].par = trunk_end, tr[idx].dep = (uint8_t)j, tr[idx].p = 0.25f, tr[idx].from_lk = 1;
      trunk_end = idx, trunk_len = j;
    }
    (*lk_np)++;
    lk_match = 0;
  }

  /* Context-aware verify-tier & KV pair-group (npg) knapsack packing for free sibling leaves */
  mtp_sort_cands(sibs, nsib);
  {
    const uint32_t kv_pgrp = mp_q8 ? 48u : 16u; /* ie_attn_long_mp handles up to 48 pairs (npg <= 3, nt <= 8) in 1 KV pass */
    const uint32_t grp = m->n_kv ? m->n_head / m->n_kv : 6u;
    const uint32_t sib_cap = nt > mtp_cap ? nt : mtp_cap;
    float ctx_pen = P > 2048u ? (float)(P - 2048u) * (0.16f / 32768.0f) : 0.0f;
    if (ctx_pen > 0.24f) ctx_pen = 0.24f;
    for (uint32_t i = 0; i < nsib && nt < sib_cap; i++) {
      int dup = 0;
      for (uint32_t y = 1; y < nt; y++)
        if (tr[y].par == sibs[i].par && tr[y].tok == sibs[i].tok) { dup = 1; break; }
      if (dup || tr[sibs[i].par].dep >= 15u) continue;

      const uint32_t npg_cur = (grp * nt + kv_pgrp - 1u) / kv_pgrp;
      const uint32_t npg_nxt = (grp * (nt + 1u) + kv_pgrp - 1u) / kv_pgrp;
      float p_req = p_ch_eff;
      if (nt == 4u) {
        const float g8 = samp ? 0.09f : p_t9;
        if (p_req < g8) p_req = g8;
      }
      if (nt == 8u || nt == 9u) {
        /* _tr8 (<= 8 nodes, 2-4 rows/wave GEMV + 1-pass ie_attn_long_mp) -> _tr16 (9..16 nodes + 4-pass KV at 80K):
         * only cross past nt = 8 when cumulative path probability covers both weight and long-KV step cost */
        const float g16 = (samp ? 0.30f : p_t16) + ctx_pen + (P >= 49152u ? 0.08f : 0.0f);
        if (p_req < g16) p_req = g16;
      } else if (npg_nxt > npg_cur) {
        /* 1 extra KV pair-group pass (only when kv_pgrp == 16): break-even across the bucket */
        const float gnpg = 0.05f + ctx_pen * 0.30f;
        if (p_req < gnpg) p_req = gnpg;
      }

      if (sibs[i].p < p_req) {
        if (nt == 8u || nt == 9u) break;
        /* Bucket lookahead: if multiple remaining candidates fit into the new (tier, npg) bucket,
         * enter the bucket when their combined acceptance gain covers the step's crossing cost. */
        uint32_t tier_end = (nt + 1u) <= 4u ? 4u : (nt + 1u) <= 8u ? 8u : sib_cap;
        if (tier_end > sib_cap) tier_end = sib_cap;
        uint32_t b_end = nt + 1u;
        while (b_end < tier_end && (grp * (b_end + 1u) + kv_pgrp - 1u) / kv_pgrp == npg_nxt) b_end++;
        float b_sum = 0.0f;
        uint32_t b_cnt = 0, cap_cnt = b_end - nt;
        for (uint32_t j = i; j < nsib && b_cnt < cap_cnt; j++) {
          if (sibs[j].p < p_ch_eff || tr[sibs[j].par].dep >= 15u) continue;
          int d2 = 0;
          for (uint32_t y = 1; y < nt; y++)
            if (tr[y].par == sibs[j].par && tr[y].tok == sibs[j].tok) { d2 = 1; break; }
          if (d2) continue;
          b_sum += sibs[j].p, b_cnt++;
        }
        if (b_sum < p_req) break;
      }

      const uint8_t idx = (uint8_t)nt++;
      tr[idx].tok = sibs[i].tok, tr[idx].par = sibs[i].par;
      tr[idx].dep = (uint8_t)(tr[sibs[i].par].dep + 1u), tr[idx].p = sibs[i].p;
    }

    /* Optional 0-ms lookup graft when lookup did not match trunk, staying inside the current (tier, npg) bucket */
    if (nl >= 2u && ml >= 3u) {
      const uint32_t npg_cur = (grp * nt + kv_pgrp - 1u) / kv_pgrp;
      uint32_t b_cap = nt <= 4u ? (P < 8192u && ml >= 4u ? 5u : 4u) : nt <= 8u ? 8u : max_tn;
      while (P >= 16384u && b_cap > nt && (grp * b_cap + kv_pgrp - 1u) / kv_pgrp > npg_cur) b_cap--;
      const uint32_t cap = b_cap < max_tn ? b_cap : max_tn;
      if (nt < cap) {
        const uint32_t glim = nl < 3u ? nl : 3u;
        uint8_t cur = 0;
        int added = 0;
        float gp = 0.045f;
        for (uint32_t j = 1; j <= glim; j++, gp *= 0.85f) {
          uint8_t hit = 0;
          for (uint32_t y = 1; y < nt; y++)
            if (tr[y].par == cur && tr[y].tok == ld[j]) { hit = (uint8_t)y; break; }
          if (hit) { cur = hit; continue; }
          if (nt >= cap || tr[cur].dep >= 15u) break;
          const uint8_t idx = (uint8_t)nt++;
          tr[idx].tok = ld[j], tr[idx].par = cur, tr[idx].dep = (uint8_t)(tr[cur].dep + 1u);
          tr[idx].p = gp, tr[idx].from_lk = 1;
          cur = idx, added = 1;
        }
        if (added) (*lk_np)++;
      }
    }
  }

emit_tree:
  /* Finalize per-node q_out:
   * - Nodes with >= 2 children or whose child has grandchildren use q_out.n = 0 (exact sequential conditional
   *   multi-draft verification in spec_rej_step, giving full sum_r p_target(child_r) acceptance and preserving trunk).
   * - A node whose ONLY child is an unexpanded MTP leaf upgrades that leaf to a Leviathan q-draw (sum min(p, q)). */
  if (rej_on && samp) {
    uint8_t nch[16] = {0}, only_ch[16] = {0};
    for (uint32_t y = 1; y < nt; y++) {
      const uint8_t p = tr[y].par;
      nch[p]++, only_ch[p] = (uint8_t)y;
    }
    for (uint32_t u = 0; u < nt; u++) {
      if (nch[u] == 1u) {
        const uint8_t v = only_ch[u];
        if (nch[v] == 0u && !tr[v].from_lk && tr_q[u].n > 0u) {
          const uint32_t pick = mtp_qdist_draw(&tr_q[u], drng);
          tr[v].tok = tr_q[u].id[pick], tr[v].stoch = 1;
          continue;
        }
      }
      tr_q[u].n = 0;
    }
  } else {
    for (uint32_t u = 0; u < nt; u++) tr_q[u].n = 0;
  }

  /* Emit DFS order visiting stochastic child first, then highest-probability child */
  {
    uint32_t order[16], no = 0, stk[16], ns = 0, map[16] = {0};
    stk[ns++] = 0;
    while (ns) {
      const uint32_t x = stk[--ns];
      map[x] = no, order[no++] = x;
      uint32_t ch[16], nc = 0;
      for (uint32_t y = 1; y < nt; y++)
        if (tr[y].par == x) ch[nc++] = y;
      for (uint32_t i = 1; i < nc; i++) { /* ascending priority -> pushed lowest-first -> popped highest-first */
        const uint32_t v = ch[i];
        uint32_t j = i;
        while (j && mtp_ch_gt(tr, ch[j - 1], v)) ch[j] = ch[j - 1], j--;
        ch[j] = v;
      }
      for (uint32_t i = 0; i < nc && ns < 16u; i++) stk[ns++] = ch[i];
    }
    int is_chain = 1;
    for (uint32_t i = 0; i < no; i++) {
      const uint32_t x = order[i];
      tk[i] = tr[x].tok;
      tpar[i] = (uint8_t)(x ? map[tr[x].par] : 0u);
      q_out[i] = tr_q[x];
      if (i && tpar[i] != i - 1u) is_chain = 0;
    }
    if (is_chain) {
      *tree_n_out = 0u, *nd_out = no - 1u;
      for (uint32_t j = 1; j < no; j++) d[j] = tk[j];
    } else {
      *tree_n_out = no, *nd_out = 0u;
    }
  }
}

/* Exact multi-draft speculative rejection step (Leviathan et al. 2023 / SpecInfer):
 * builds the exact target candidate distribution (matching sample_cands / sample with dry_apply, temp, top_k, top_p),
 * tests stochastic primary child (if qd->n > 0) via min(1, p(c)/q(c)) + max(0, p - q) residual, then tests any
 * remaining deterministic sibling children via point-mass rejection, and samples the bonus token from residual p. */
static uint32_t spec_rej_step(sampler *sp, float *cv_row, uint32_t *ci_row, uint32_t KS, int cands, const float *lg_row,
                              uint32_t V, const mtp_qdist *qd, const uint32_t *ctok, const uint32_t *cid_node,
                              uint32_t n_child, uint32_t *acc_node) {
  *acc_node = 0u;
  const uint32_t lim = sp->vocab ? sp->vocab : 0xFFFFFFFFu;
  float v_buf[1024];
  uint32_t id_buf[1024];
  uint32_t m = 0;

  if (cands) {
    for (uint32_t i = 0; i < KS && m < 1024u; i++) {
      if (ci_row[i] < lim && isfinite(cv_row[i])) v_buf[m] = cv_row[i], id_buf[m] = ci_row[i], m++;
    }
  } else {
    const uint32_t K = sample_k(sp, V);
    if (K >= V || K > 1024u) return sample(sp, lg_row, V);
    uint32_t hn = 0;
    for (uint32_t i = 0; i < V; i++) {
      if (hn < K) {
        uint32_t c = hn++;
        id_buf[c] = i;
        while (c && lg_row[id_buf[(c - 1u) / 2u]] > lg_row[id_buf[c]]) {
          uint32_t pp = (c - 1u) / 2u, t = id_buf[pp];
          id_buf[pp] = id_buf[c], id_buf[c] = t, c = pp;
        }
      } else if (lg_row[i] > lg_row[id_buf[0]]) {
        id_buf[0] = i;
        uint32_t c = 0;
        for (;;) {
          uint32_t l = 2u * c + 1u, r = l + 1u, mn = c;
          if (l < hn && lg_row[id_buf[l]] < lg_row[id_buf[mn]]) mn = l;
          if (r < hn && lg_row[id_buf[r]] < lg_row[id_buf[mn]]) mn = r;
          if (mn == c) break;
          uint32_t t = id_buf[mn];
          id_buf[mn] = id_buf[c], id_buf[c] = t, c = mn;
        }
      }
    }
    for (uint32_t i = 0; i < hn; i++) v_buf[i] = lg_row[id_buf[i]];
    for (uint32_t i = 1; i < hn; i++) {
      const float vv = v_buf[i];
      const uint32_t ii = id_buf[i];
      uint32_t j = i;
      while (j && (v_buf[j - 1] < vv || (v_buf[j - 1] == vv && id_buf[j - 1] > ii)))
        v_buf[j] = v_buf[j - 1], id_buf[j] = id_buf[j - 1], j--;
      v_buf[j] = vv, id_buf[j] = ii;
    }
    for (uint32_t i = 0; i < hn; i++) {
      if (id_buf[i] < lim && isfinite(v_buf[i])) {
        if (m != i) v_buf[m] = v_buf[i], id_buf[m] = id_buf[i];
        m++;
      }
    }
  }
  if (!m) return 0u;
  if (sp->dry_mult > 0.0f && sp->dry_allowed && sp->dry_bits) dry_apply(sp, v_buf, id_buf, m);
  if (sp->temp <= 0.0f) return id_buf[0];

  double pd[1024], z = 0.0;
  const float mx = v_buf[0];
  for (uint32_t i = 0; i < m; i++) {
    const float w = expf((v_buf[i] - mx) / sp->temp);
    pd[i] = isfinite(w) ? (double)w : 0.0;
    z += pd[i];
  }
  if (!(z > 0.0) || !isfinite(z)) return id_buf[0];
  if (sp->top_p < 1.0f && m > 1u) {
    double c = 0.0;
    uint32_t keep = 0;
    while (keep < m && c < (double)sp->top_p * z) c += pd[keep++];
    if (!keep) keep = 1u, c = pd[0];
    m = keep, z = c;
  }
  const double inv_z = 1.0 / z;
  for (uint32_t i = 0; i < m; i++) pd[i] *= inv_z;

  uint32_t r0 = 0u;
  if (qd && qd->n > 0u && n_child > 0u) {
    const uint32_t ztok = ctok[0];
    double qz = 0.0, pz = 0.0;
    for (uint32_t c = 0; c < qd->n; c++)
      if (qd->id[c] == ztok) { qz = qd->q[c]; break; }
    for (uint32_t i = 0; i < m; i++)
      if (id_buf[i] == ztok) { pz = pd[i]; break; }
    if (qz > 0.0) {
      if (pz >= qz || (pz > 0.0 && rng_u01(sp) * qz < pz)) {
        *acc_node = cid_node[0];
        return ztok;
      }
      double rsum = 0.0;
      for (uint32_t i = 0; i < m; i++) {
        double qi = 0.0;
        for (uint32_t c = 0; c < qd->n; c++)
          if (qd->id[c] == id_buf[i]) { qi = qd->q[c]; break; }
        pd[i] = pd[i] > qi ? pd[i] - qi : 0.0;
        rsum += pd[i];
      }
      if (rsum > 1e-15) {
        const double inv = 1.0 / rsum;
        for (uint32_t i = 0; i < m; i++) pd[i] *= inv;
      } else {
        for (uint32_t i = 0; i < m; i++) pd[i] = 0.0;
        pd[0] = 1.0;
      }
      r0 = 1u;
    }
  }

  for (uint32_t r = r0; r < n_child; r++) {
    const uint32_t ztok = ctok[r];
    int32_t hit = -1;
    for (uint32_t i = 0; i < m; i++)
      if (id_buf[i] == ztok) { hit = (int32_t)i; break; }
    if (hit < 0 || !(pd[hit] > 0.0)) continue;
    if (pd[hit] >= 1.0 - 1e-12 || rng_u01(sp) < pd[hit]) {
      *acc_node = cid_node[r];
      return ztok;
    }
    pd[hit] = 0.0;
    double rsum = 0.0;
    for (uint32_t i = 0; i < m; i++) rsum += pd[i];
    if (rsum > 1e-15) {
      const double inv = 1.0 / rsum;
      for (uint32_t i = 0; i < m; i++) pd[i] *= inv;
    } else {
      pd[0] = 1.0;
      break;
    }
  }

  double u = rng_u01(sp);
  uint32_t last_nz = 0;
  for (uint32_t i = 0; i < m; i++) {
    if (pd[i] > 0.0) last_nz = i;
    u -= pd[i];
    if (u <= 0.0 && pd[i] > 0.0) return id_buf[i];
  }
  return id_buf[last_nz];
}

/* Greedy decoding with the MTP head drafting D tokens per step (GPU).
 * Positions < P are done in the model and in the MTP KV cache (MTP position
 * q holds the pair (h(q-1), token q), h = the model's normed final hidden
 * state). A step: (1) the MTP head catches up the tokens accepted in the last
 * step with their true h and drafts d1 from (h(P-1), t(P)); (2) for D >= 2 it
 * drafts d2 from (its own h, d1), and so on; (3) the model runs [t(P), d1, .., dD] at
 * P .. P + D in one pass (the weights read once) and gives the greedy token
 * a_j after each; (4) d_j is accepted while d_j == a_(j-1). So the output is
 * exactly the plain greedy output. The linear attention state after the
 * last accepted token is in slot (slot + k) % 4 (ie_gdn). out[0 .. n_prompt)
 * is the prompt; returns the number of tokens in out. */
uint32_t spec_generate(backend *b, const model *m, const graph *g, uint32_t *out, uint32_t n_prompt, uint32_t total, uint32_t D,
                       int64_t eos, int stop, uint32_t first, uint32_t hrow, sampler *sp, uint32_t V, double *gen_ms,
                       uint32_t *n_steps, uint32_t *n_acc, float pmin, uint32_t *n_drafted, gen_emit emit, void *ectx,
                       const int64_t *stops, uint32_t n_stops, uint32_t *p_done, uint32_t *h_row) {
  /* With sampling (temp > 0): the model samples its token a_j after each
   * of t(P), d1, .., dD from its own logits, and d_(j+1) is accepted while
   * it equals a_j ("sample and match"). The drafts are fixed, so each emitted
   * token is drawn once from the model's exact distribution given the tokens
   * before it (with incremental dry_commit at every depth). Allocate 16 rows
   * so tree and lookup verify runs (up to 16 nodes) never overflow lg. */
  const int first_already_emitted = g_spec_first_emitted;
  g_spec_first_emitted = 0;
  if (m && m->vocab_unpadded && V > m->vocab_unpadded) V = m->vocab_unpadded;
  if (stop && eos < 0 && m && m->arch == ARCH_INKLING2 && V > 200006u) eos = 200006;
  const uint32_t lg_rows = D + 1u > 16u ? D + 1u : 16u;
  const int do_samp = sp->temp > 0.0f;
  const size_t lg_bytes = (size_t)lg_rows * g->bufs[g->logits].stride;
  float *lg = NULL;
  double sample_ms = 0; /* host time of the sampling (with the reads of the logits or of the top K) */
  uint32_t a[16], d[16], tk[16];
  /* the prompt is done (prefill): the model and the MTP KV cache for
   * positions < P; first: the greedy token at P; h(P-1) in h_out row hrow */
  uint32_t P = n_prompt, n = n_prompt, k = 0, tP = first;
  /* IE_SPEC_TIME=1: the host time of the drafts and of the verify runs (each run ends with a read of its argmax, so it waits for the GPU) */
  const int stime = getenv("IE_SPEC_TIME") != NULL;
  double t_draft = 0, t_verify = 0, tq;
  /* prompt lookup: IE_LOOKUP=0 off; IE_LOOKUP_MIN: the shortest match used
   * (default 2); IE_LOOKUP_LONG: the match that skips the rest of the MTP
   * chain (default 16); IE_LOOKUP_AGREE: the MTP drafts that must agree
   * (default 2); IE_LOOKUP_MAX: lookup drafts per step (default 15) */
  const char *ev = getenv("IE_LOOKUP");
  const int lk_on = !(ev && ev[0] == '0');
  ev = getenv("IE_LOOKUP_MIN");
  const uint32_t lk_min = ev ? (uint32_t)atoi(ev) : 2u;
  ev = getenv("IE_LOOKUP_LONG");
  const uint32_t lk_long = ev ? (uint32_t)atoi(ev) : 16u;
  ev = getenv("IE_LOOKUP_AGREE");
  const uint32_t lk_agree = ev ? (uint32_t)atoi(ev) : 2u;
  uint32_t lk_n = 0;
  /* Multi-branch batched MTP tree speculation (default on when D >= 3 and b->tree_ok; IE_MTP_TREE=0 reverts to chain) */
  const char *mte = getenv("IE_MTP_TREE");
  const int mtp_tr_allow = !(mte && mte[0] == '0') && D >= 3u && b->tree_ok && b->accept_tree && b->topk;
  uint32_t mtp_W = getenv("IE_MTP_TREE_W") ? (uint32_t)atoi(getenv("IE_MTP_TREE_W")) : 15u;
  if (mtp_W < 1u) mtp_W = 1u;
  if (mtp_W > 15u) mtp_W = 15u;
  const float mtp_pb = getenv("IE_MTP_BRANCH_P") ? (float)atof(getenv("IE_MTP_BRANCH_P")) : 0.08f;
  const float mtp_pc = getenv("IE_MTP_CHILD_P") ? (float)atof(getenv("IE_MTP_CHILD_P")) : 0.06f;
  const float mtp_pd = getenv("IE_MTP_DEEP_P") ? (float)atof(getenv("IE_MTP_DEEP_P")) : 0.25f;
  /* DFlash (m->df, the graph's DFlash ops): IE_DFLASH=0 uses the MTP head */
  const char *dfe = getenv("IE_DFLASH");
  const int dfm = g->df_feat >= 0 && !(dfe && dfe[0] == '0');
  const int dsm = g->ds_feat >= 0 && m->ds != NULL;
  /* drafts per DFlash block: 15 (twice the trained block, as lucebox; measured faster than 7 on code and prose) */
  uint32_t ing = 0, df_n = dfm ? 15u : 0u;
  if (dfm && df_n > spec_verify_max() - 1u) df_n = spec_verify_max() - 1u;
  if (dfm && b->verify_max && df_n > b->verify_max - 1u) df_n = b->verify_max - 1u;
  if (dfm && df_n + 1u > g->T) df_n = g->T - 1u;
  if (dfm && getenv("IE_DFLASH_N")) df_n = (uint32_t)atoi(getenv("IE_DFLASH_N"));
  const float df_pmin = getenv("IE_DFLASH_PMIN") ? (float)atof(getenv("IE_DFLASH_PMIN")) : 0.3f;
  /* IE_DFLASH_AUTO=0: DFlash at every step (the MTP head not run) */
  const int df_auto = dfm && g->mtp_h >= 0 && !(getenv("IE_DFLASH_AUTO") && getenv("IE_DFLASH_AUTO")[0] == '0'); /* no MTP head: DFlash alone */
  int df_mode = 1, use_df = 0, df_seen[2] = {0, 0};
  /* a DFlash step verifies a DDTree (dd_tree) where the backend can (IE_DFLASH_TREE=0: the chain): at most
   * IE_TREE_B nodes (default 15) of path probability at least IE_TREE_PMIN (default 0.05) */
  const int tr_on = dfm && b->tree_ok && !(getenv("IE_DFLASH_TREE") && getenv("IE_DFLASH_TREE")[0] == '0');
  uint32_t tr_B = getenv("IE_TREE_B") ? (uint32_t)atoi(getenv("IE_TREE_B")) : 15u;
  if (tr_B > 15u) tr_B = 15u;
  if (b->verify_max && tr_B > b->verify_max - 1u) tr_B = b->verify_max - 1u;
  const float tr_pmin = getenv("IE_TREE_PMIN") ? (float)atof(getenv("IE_TREE_PMIN")) : 0.05f;
  /* the tree's size by cost (dd_tree; IE_TREE_COST=0: all nodes down to IE_TREE_PMIN): the verify time of 1 .. 16
   * tokens (ms, MiMo-9B at 55 tokens, IE_VERIFY_BENCH; the shape matters, not the scale) and IE_TREE_TD, the time of
   * a DFlash draft in the same units (default 4.9) */
  static const float tr_vc_ms[16] = {9.8f, 10.9f, 11.4f, 11.6f, 12.0f, 12.2f, 12.7f, 12.9f,
                                     14.1f, 14.5f, 14.5f, 14.7f, 16.2f, 17.1f, 17.3f, 17.6f};
  const float *tr_vc = getenv("IE_TREE_COST") && getenv("IE_TREE_COST")[0] == '0' ? NULL : tr_vc_ms;
  /* IE_TREE_VC=t1,t2,..,t16: another model's verify times (IE_VERIFY_BENCH=1 prints them), e.g. a dense 8B */
  static float tr_vc_env[16];
  if (tr_vc && getenv("IE_TREE_VC")) {
    const char *s = getenv("IE_TREE_VC");
    uint32_t i = 0;
    for (; i < 16u && *s; i++) {
      char *e;
      tr_vc_env[i] = strtof(s, &e);
      if (e == s) break;
      s = *e == ',' ? e + 1 : e;
    }
    if (i == 16u) tr_vc = tr_vc_env;
    else fprintf(stderr, "IE_TREE_VC: 16 comma separated times needed; the built-in ones are used\n");
  }
  const float tr_td = getenv("IE_TREE_TD") ? (float)atof(getenv("IE_TREE_TD")) : 4.9f;
  uint32_t tree_n = 0, tr_steps = 0;
  uint8_t tpar[16], tpath[16];
  mtp_qdist qnode[16];
  const char *reje = getenv("IE_SPEC_REJ");
  const int rej_on = do_samp && !(reje && reje[0] == '0') && sample_k(sp, V) <= 1024u;
  uint64_t drng = (sp->rng ^ 0x9E3779B97F4A7C15ull) | 1ull;
  /* IE_TREE_DUMP=FILE (debug, with --dflash and IE_DFLASH_AUTO=0): each step also runs the whole MTP chain (D drafts,
   * no pmin cut) and writes both drafters' candidates: "S P tP", "M d p ..." (the MTP chain and its probabilities),
   * "F j id logit ..." (DFlash's top K at each block row j); "I ids" at the end (the output). The verify is the
   * DFlash chain as without it, so the output is unchanged (tools: research/mimo-9b/tools/tree_oracle.py). */
  FILE *tdump = dfm && getenv("IE_TREE_DUMP") ? fopen(getenv("IE_TREE_DUMP"), "w") : NULL;
  double df_rate[2] = {0, 0}, df_tok[2] = {0, 0}, df_ms[2] = {0, 0};
  uint32_t df_used[2] = {0, 0};
  if (dfm && getenv("IE_DFLASH_N") && b->verify_max && df_n > b->verify_max - 1u) df_n = b->verify_max - 1u;
  if (dfm && (df_n < 1 || df_n > 15 || df_n + 1 > g->T || df_n > spec_verify_max() - 1u)) ie_die("IE_DFLASH_N: 1 to 15 (the verify room)");
  if (b->verify_max && D + 1u > b->verify_max) { /* fewer linear attention states than asked for (VRAM) */
    fprintf(stderr, "spec: %u drafts, but a verify run holds %u tokens: %u drafts\n", D, b->verify_max, b->verify_max - 1u);
    D = b->verify_max - 1u;
  }
  uint32_t lk_max = spec_verify_max() - 1u; /* lookup drafts per step: the graph's room and the backend's states */
  if (b->verify_max && lk_max > b->verify_max - 1u) lk_max = b->verify_max - 1u;
  if (lk_max > g->T - 1u) lk_max = g->T - 1u;
  if (lk_max < D) lk_max = D;
  /* R30: register prompt tokens into DSpark MicroSpec shortlist (no-op if inactive) */
  if (dsm && b->ds_set_shortlist) b->ds_set_shortlist(b, out, n_prompt);
  /* R29 ForeSpark online entropy-calibrated survival stopping (IE_DS_FORESPARK=1; default 0 until A/B-proven) */
  static int fs_env = -1;
  static float fs_gain = 1.0f, fs_tau_fix = 0.0f, fs_tau_min = 0.18f, fs_tau_max = 0.62f;
  if (fs_env < 0) {
    const char *e = getenv("IE_DS_FORESPARK");
    fs_env = (e && e[0] && e[0] != '0') ? 1 : 0;
    if (getenv("IE_DS_FORESPARK_GAIN")) fs_gain = (float)atof(getenv("IE_DS_FORESPARK_GAIN"));
    if (getenv("IE_DS_SURV_TAU")) fs_tau_fix = (float)atof(getenv("IE_DS_SURV_TAU"));
    if (getenv("IE_DS_FORESPARK_MIN")) fs_tau_min = (float)atof(getenv("IE_DS_FORESPARK_MIN"));
    if (getenv("IE_DS_FORESPARK_MAX")) fs_tau_max = (float)atof(getenv("IE_DS_FORESPARK_MAX"));
  }
  static const float fs_prior[8] = {0.92f, 0.85f, 0.78f, 0.70f, 0.62f, 0.54f, 0.45f, 0.35f};
  float fs_num[8], fs_den[8], ds_last_ent[16];
  for (int i = 0; i < 8; i++) fs_num[i] = 4.0f * fs_prior[i], fs_den[i] = 4.0f;
  double fs_step_tok = 0.0, fs_step_ms = 0.0;
  uint32_t ds_prob_nd = 0u;
  /* R31/R71 O(1) CPU Suffix Automaton pre-check + persistent 2-tier 256K prompt SAM (promoted default 1; =0 opts out) */
  static int sam_env = -1, sam_pre_env = -1, sam_persist_env = -1;
  static uint32_t sam_min_ml = 12u, sam_hi_temp_ml = 14u, sam_prompt_ml = 12u, sam_min_draft = 4u, sam_max_draft = 7u;
  static float sam_max_temp = 0.3f;
  if (sam_env < 0) {
    const char *e = getenv("IE_SAM_LOOKUP");
    sam_env = !(e && e[0] == '0');
    const char *pe = getenv("IE_SAM_PRECHECK");
    sam_pre_env = (pe && pe[0] == '0') ? 0 : 1;
    const char *pse = getenv("IE_SAM_PERSIST");
    sam_persist_env = !(pse && pse[0] == '0');
    if (getenv("IE_SAM_MIN_ML")) sam_min_ml = (uint32_t)atoi(getenv("IE_SAM_MIN_ML"));
    if (getenv("IE_SAM_HI_TEMP_ML")) sam_hi_temp_ml = (uint32_t)atoi(getenv("IE_SAM_HI_TEMP_ML"));
    if (getenv("IE_SAM_PROMPT_ML")) sam_prompt_ml = (uint32_t)atoi(getenv("IE_SAM_PROMPT_ML"));
    if (getenv("IE_SAM_MIN_DRAFT")) sam_min_draft = (uint32_t)atoi(getenv("IE_SAM_MIN_DRAFT"));
    if (getenv("IE_SAM_MAX_DRAFT")) sam_max_draft = (uint32_t)atoi(getenv("IE_SAM_MAX_DRAFT"));
    if (getenv("IE_SAM_MAX_TEMP")) sam_max_temp = (float)atof(getenv("IE_SAM_MAX_TEMP"));
  }
  ie_sam sam;
  memset(&sam, 0, sizeof sam);
  ie_sam_persist *sam_p = NULL;
  int sam_p_owned = 0;
  int sam_on = 0;
  if (dsm && sam_env) {
    if (sam_persist_env) {
      if (g_sam_p_cur) {
        sam_p = g_sam_p_cur;
        sam_on = 1;
      } else {
        sam_p = psam_create();
        if (sam_p) {
          sam_p_owned = 1;
          psam_sync_prompt(sam_p, out, n_prompt, 0u);
          sam_on = 1;
        }
      }
    } else {
      sam_on = sam_init(&sam, total < g->n_ctx ? total : g->n_ctx);
      if (sam_on && n_prompt > 0u) {
        /* Pre-extend prompt tokens [0..n_prompt-1] before decode timer t0 (all strictly <= n-2 since out[n_prompt]=tP). */
        for (uint32_t p = 0u; p < n_prompt; p++) {
          sam_extend(&sam, out[p], p);
          sam_mark_lastpos(&sam, sam.last, p);
          sam.lp_done = p + 1u;
        }
      }
    }
  }
  uint32_t sam_skip_n = 0u, sam_t1_hits = 0u;
/* R70 (H28): verify-aware EMA adaptive draft depth D in [3..7] (promoted default 1; =0 opts out) */
  static int adap_d_env = -1;
  if (adap_d_env < 0) {
    const char *ae = getenv("IE_DS_ADAP_D");
    adap_d_env = (ae && *ae) ? atoi(ae) : 1;
  }
  double ema_ver_ms = 22.0, ema_dr_ms = 1.6, ema_alpha = 0.65;
  int adap_steps = 0;
  /* R32/R68 8-node DSpark tree verify (IE_DS_TREE=1 2-branch, =2 linear parity, =3 8-node OPT-Tree) */
  static int ds_tree_env = -1;
  static float ds_tree_pmax = 0.78f, ds_tree_p2 = -1.0f;
  if (ds_tree_env < 0) {
    const char *e = getenv("IE_DS_TREE");
    ds_tree_env = e ? atoi(e) : 0;
    if (getenv("IE_DS_TREE_PMAX")) ds_tree_pmax = (float)atof(getenv("IE_DS_TREE_PMAX"));
    if (getenv("IE_DS_TREE_P2")) ds_tree_p2 = (float)atof(getenv("IE_DS_TREE_P2"));
    else ds_tree_p2 = (ds_tree_env >= 3) ? 0.08f : 0.12f;
  }
  out[n++] = tP;
  commit_output_token(sp, tP);
  /* out[n_prompt .. sent) went to emit; a nonzero return ends the loop */
  uint32_t sent = first_already_emitted ? (n_prompt + 1u) : n_prompt;
  int ended = 0;
#define SPEC_EMIT() (emit && !ended && n > sent ? (emit(ectx, out + sent, n - sent) ? (ended = 1) : (sent = n, 0)) : 0)
  const double t0 = now_ms();
  *n_steps = 0, *n_acc = 0, *n_drafted = 0;
  if (getenv("IE_VERIFY_BENCH")) { /* debug: the time of a verify run of T tokens at P (T = 1 .. 16), a tree of 16 nodes
                                    * (a chain), and the one-token step; then exit */
    const int reps = 20;
    uint8_t cpar[16];
    /* IE_VERIFY_BENCH_TEXT=1: the run holds the last 16 tokens of the text instead of 16 copies of one token (distinct
     * tokens route to more MoE experts, as real drafts do) */
    const int vb_text = getenv("IE_VERIFY_BENCH_TEXT") && n >= 16u;
    for (uint32_t j = 0; j < 16u; j++) tk[j] = vb_text ? out[n - 16u + j] : tP, cpar[j] = (uint8_t)(j ? j - 1u : 0u);
    const uint32_t vb_t = (uint32_t)atoi(getenv("IE_VERIFY_BENCH")); /* 1: all T; T > 1: that T only (IE_PROFILE=2) */
    for (uint32_t T = vb_t > 1u ? vb_t : 1u; T <= (vb_t > 1u ? vb_t : 16u); T++) {
      if (T + 1u > g->T) break;
      for (int r = -3; r < reps; r++) {
        if (r == 0) tq = now_ms();
        b->run(b, 0, tk, T, P, 0, a, NULL);
      }
      fprintf(stderr, "verify bench: T %2u %.3f ms\n", T, (now_ms() - tq) / reps);
    }
    if (vb_t <= 1u && b->tree_ok && b->tree_ok(b, P, 16u)) {
      for (int r = -3; r < reps; r++) {
        if (r == 0) tq = now_ms();
        b->tree_par = cpar;
        b->run(b, 0, tk, 16u, P, 0, a, NULL);
        b->tree_par = NULL;
      }
      fprintf(stderr, "verify bench: tree 16 %.3f ms\n", (now_ms() - tq) / reps);
    }
    for (int r = -3; r < reps; r++) { /* last: the step changes the state */
      if (r == 0) tq = now_ms();
      b->step(b, tP, P, NULL, NULL);
    }
    fprintf(stderr, "verify bench: step %.3f ms\n", (now_ms() - tq) / reps);
    if (vb_t > 1u) b->close(b); /* the IE_PROFILE report */
    exit(0);
  }
  while (n < total && !(stop && (int64_t)out[n - 1] == eos)) {
    if (SPEC_EMIT()) break;
    /* (1) catch up positions P-k .. P-1 and draft at P: tokens out[P-k .. P].
     * A draft is kept only while the MTP head's probability of it is at
     * least pmin: nd drafts (0 .. D) this step. */
    float pr[16];
    uint32_t nd = 0;
    double step_dr_ms = 0.0, t_ver_dt = 0.0;
    int sam_skipped = 0, lkl = 0;
    tq = stime ? now_ms() : 0;
    const double t_step = now_ms();
    /* DFlash: the context of the last accepted tokens (every step, so the
     * drafter can be used at any step). With the MTP head kept current too
     * (df_auto), each step uses the drafter with the better measured rate
     * (tokens per ms) and tries the other one every 16th step. */
    uint32_t sam_ml = 0u, sam_ld[16];
    uint32_t sam_nl = 0u;
    int sam_from_t1 = 0, sam_hit = 0;
    if (dsm && sam_on) {
      const uint32_t room = g->n_ctx > P + 1u ? g->n_ctx - P - 1u : 0u;
      const uint32_t sam_cap = lk_max < room ? lk_max : room;
      if (sam_cap > 0u) {
        sam_nl = sam_p ? psam_query(sam_p, out, n, n_prompt, sam_cap, sam_ld, &sam_ml, &sam_from_t1)
                       : sam_query(&sam, out, n, sam_cap, sam_ld, &sam_ml);
      }
      uint32_t min_ml = (sp && sp->temp > sam_max_temp) ? sam_hi_temp_ml : sam_min_ml;
      if (sam_from_t1 && n_prompt >= 65536u && sam_prompt_ml < min_ml) {
        min_ml = (sp && sp->temp > sam_max_temp) ? (sam_prompt_ml + 2u) : sam_prompt_ml;
      }
      if (sam_pre_env && sam_nl >= sam_min_draft && sam_ml >= min_ml) sam_hit = 1;
    }
    if ((dfm || dsm) && ing) b->run(b, 2, &out[P - ing], ing, P - ing, 0, NULL, NULL);
    if (dfm && ing && g->df_cap >= 0) df_capture(b, g, &out[P - ing], ing, P - ing); /* IE_DF_CAPTURE */
    if (dsm) {
      static int ds_prob_env = -1;
      if (ds_prob_env < 0) ds_prob_env = !(getenv("IE_DS_PROB") && getenv("IE_DS_PROB")[0] == '0');
      const int use_ds_prob = ds_prob_env && rej_on && sp && sp->temp > 0.0f;
      ds_prob_nd = 0u;
      if (sam_hit) {
        nd = sam_nl < sam_max_draft ? sam_nl : sam_max_draft;
        for (uint32_t j = 1u; j <= nd; j++) d[j] = sam_ld[j];
        tree_n = 0u;
        memset(qnode, 0, sizeof qnode);
        lk_n++, sam_skip_n++, sam_skipped = 1;
        if (sam_from_t1) sam_t1_hits++;
        goto verify;
      }
      uint32_t ds_n = D;
      float ds_pmin_eff = pmin;
  if (adap_d_env >= 1 && adap_steps >= 2) {
        uint32_t d_hi = (ema_ver_ms >= 22.0) ? 7u : (D > 3u ? D : 3u);
        if (d_hi > 7u) d_hi = 7u;
        double a = ema_alpha;
        if (a < 0.05) a = 0.05; else if (a > 0.96) a = 0.96;
        double best_g = -1.0;
        uint32_t best_d = ds_n;
        double ap = a * a * a; /* a^3 */
        for (uint32_t dd = 3u; dd <= d_hi; dd++) {
          ap *= a; /* a^(dd+1) */
          const double e_tok = (1.0 - ap) / (1.0 - a);
          const double cost = ema_ver_ms + ema_dr_ms * (0.45 + 0.55 * (double)dd / 5.0);
          const double g_val = cost > 1e-3 ? e_tok / cost : 0.0;
          if (g_val > best_g) { best_g = g_val; best_d = dd; }
        }
        ds_n = best_d;
        if (ds_n >= 7u && ds_pmin_eff > 0.45f) ds_pmin_eff = 0.45f;
        else if (ds_n == 6u && ds_pmin_eff > 0.50f) ds_pmin_eff = 0.50f;
      }
      if (ds_n > m->ds->block - 1u) ds_n = m->ds->block - 1u;
      if (b->verify_max && ds_n > b->verify_max - 1u) ds_n = b->verify_max - 1u;
      if (ds_n + 1u > g->T) ds_n = g->T - 1u;
      if (P + ds_n + 1u > g->n_ctx) ds_n = g->n_ctx > P + 1u ? g->n_ctx - P - 1u : 0u;
      memset(qnode, 0, sizeof qnode);
      if (ds_n > 0u) {
        const double t_dr0 = adap_d_env ? now_ms() : 0.0;
        const int use_ds_gtree = (ds_tree_env >= 3 && !use_ds_prob && b->tree_ok && b->accept_tree);
        ie_ds_samp dss;
        if (use_ds_prob || use_ds_gtree) {
          memset(&dss, 0, sizeof dss);
          if (use_ds_gtree) {
            dss.on = 2;
            dss.temp = 1.0f;
            dss.top_p = 1.0f;
            dss.top_k = 4u;
          } else {
            dss.on = 1;
            dss.temp = sp->temp;
            dss.top_p = sp->top_p;
            const uint32_t sk = sample_k(sp, V);
            dss.top_k = (sk > 0u && sk < QDIST_MAX) ? sk : QDIST_MAX;
            dss.rng = drng;
            if (fs_env) {
              /* Weighted linear regression of 8-bin calibrated EMA alpha_lut[b] vs H_b = 0.4*b + 0.2 */
              double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
              for (int bi = 0; bi < 8; bi++) {
                const double w = (double)fs_den[bi];
                const double x = 0.4 * (double)bi + 0.2;
                const double y = (double)(fs_num[bi] / fs_den[bi]);
                sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
              }
              const double den = sw * sxx - sx * sx;
              double slope = den > 1e-9 ? (sw * sxy - sx * sy) / den : -0.30;
              double icpt = sw > 1e-9 ? (sy - slope * sx) / sw : 0.92;
              float sa = (float)icpt;
              float sb = (float)(-slope);
              if (sa < 0.55f) sa = 0.55f; else if (sa > 1.00f) sa = 1.00f;
              if (sb < 0.05f) sb = 0.05f; else if (sb > 0.65f) sb = 0.65f;
              const float ms_tok = (fs_step_tok > 1.0) ? (float)(fs_step_ms / fs_step_tok) : 5.8f;
              const float dt_dr = b->ds_set_shortlist ? 0.10f : 0.18f;
              const float d_vc = 1.05f;
              float tau = fs_tau_fix > 0.0f ? fs_tau_fix : (fs_gain * (dt_dr + d_vc) / (ms_tok > 1.0f ? ms_tok : 1.0f));
              if (tau < fs_tau_min) tau = fs_tau_min; else if (tau > fs_tau_max) tau = fs_tau_max;
              float d0h = (sb > 1e-4f) ? (sa - 0.5f * tau) / sb : 2.5f;
              if (d0h < 1.2f) d0h = 1.2f; else if (d0h > 2.8f) d0h = 2.8f;
              dss.fs_on = 1;
              dss.surv_a = sa;
              dss.surv_b = sb;
              dss.surv_pmin = tau;
              dss.drop0_h = d0h;
            }
          }
          b->ds_samp = &dss;
        }
        pr[0] = ds_pmin_eff;
        b->run(b, 3, &tP, ds_n, P, 0, d + 1, pr);
        if (adap_d_env) step_dr_ms = now_ms() - t_dr0;
        const int prob_used = (use_ds_prob || use_ds_gtree) && dss.used;
        if (use_ds_prob || use_ds_gtree) {
          if (use_ds_prob && dss.used) drng = dss.rng;
          b->ds_samp = NULL;
        }
        for (uint32_t j = 0; j < ds_n; j++) {
          if (prob_used) {
            if (!dss.out_n[j]) break;
            nd = j + 1u;
            ds_last_ent[j] = dss.out_entropy[j];
            const uint32_t qn = dss.out_n[j] <= QDIST_MAX ? dss.out_n[j] : QDIST_MAX;
            double qsum = 0.0;
            for (uint32_t c = 0; c < qn; c++) qsum += (double)dss.out_q[j][c];
            if (qsum > 0.0 && isfinite(qsum)) {
              qnode[j].n = (uint8_t)qn;
              const double inv = 1.0 / qsum;
              for (uint32_t c = 0; c < qn; c++) {
                qnode[j].id[c] = dss.out_id[j][c];
                qnode[j].q[c] = (double)dss.out_q[j][c] * inv;
              }
            }
          } else {
            if (pr[j] < ds_pmin_eff) break;
            nd = j + 1u;
          }
        }
        if (use_ds_prob && dss.used) ds_prob_nd = nd;
        if (lk_on && nd >= lk_agree) {
          uint32_t ml = sam_on ? sam_ml : 0u, ld[16];
          const uint32_t nl = sam_on ? (memcpy(ld, sam_ld, sizeof ld), sam_nl)
                                     : lookup_draft(out, n, lk_max, ld, &ml);
          if (nl > lk_agree && ml >= lk_min && !memcmp(d + 1, ld + 1, lk_agree * sizeof *d)) {
            if ((ml >= lk_long && nl >= nd) || (nl > nd && !memcmp(d + 1, ld + 1, nd * sizeof *d))) {
              for (uint32_t j = 1; j <= nl; j++) {
                if (j > nd || d[j] != ld[j]) qnode[j - 1u].n = 0; /* lookup-grafted token: exact point-mass rej */
                d[j] = ld[j];
              }
              nd = nl, lk_n++;
            }
          }
        }
        /* R32/R68: 8-node speculative tree verify (IE_DS_TREE=2 linear parity, =1 2-branch, =3 8-node OPT-Tree) */
        if (ds_tree_env && b->tree_ok && b->accept_tree && nd >= 1u) {
          if (ds_tree_env == 2 && nd + 1u <= 8u && b->tree_ok(b, P, nd + 1u)) {
            tree_n = nd + 1u;
            tk[0] = tP; tpar[0] = 0u;
            for (uint32_t j = 1u; j <= nd; j++) tk[j] = d[j], tpar[j] = (uint8_t)(j - 1u);
            goto verify;
          }
          if (ds_tree_env == 3 && prob_used) {
            uint32_t pnd = nd <= 7u ? nd : 7u;
            double cum_p[8];
            cum_p[0] = 1.0;
            for (uint32_t m = 0u; m < pnd; m++) {
              double pp = 0.0;
              for (uint32_t c = 0u; c < qnode[m].n; c++)
                if (qnode[m].id[c] == d[m + 1u]) { pp = qnode[m].q[c]; break; }
              cum_p[m + 1u] = cum_p[m] * pp;
            }
            /* If primary chain already fills all 8 slots (pnd==7), trade tail node for a higher-EV branch if available */
            if (pnd == 7u && qnode[0].n >= 2u) {
              double best_alt = 0.0;
              for (uint32_t dep = 0u; dep < 3u; dep++)
                for (uint32_t c = 0u; c < qnode[dep].n; c++)
                  if (qnode[dep].id[c] != d[dep + 1u]) {
                    const double pb = cum_p[dep] * qnode[dep].q[c];
                    if (pb > best_alt) best_alt = pb;
                  }
              if (best_alt >= (double)ds_tree_p2 && best_alt > cum_p[7]) pnd = 6u;
            }
            uint32_t tn = pnd + 1u;
            tk[0] = tP; tpar[0] = 0u;
            for (uint32_t j = 1u; j <= pnd; j++) tk[j] = d[j], tpar[j] = (uint8_t)(j - 1u);
            const uint32_t max_dep = pnd < 3u ? pnd : 3u;
            while (tn < 8u && b->tree_ok(b, P, tn + 1u)) {
              double best_pb = (double)ds_tree_p2;
              uint32_t best_dep = 0u, best_tok = 0u;
              int found = 0;
              for (uint32_t dep = 0u; dep < max_dep; dep++) {
                for (uint32_t c = 0u; c < qnode[dep].n; c++) {
                  const uint32_t cand = qnode[dep].id[c];
                  int dup = 0;
                  for (uint32_t y = 1u; y < tn; y++)
                    if (tpar[y] == (uint8_t)dep && tk[y] == cand) { dup = 1; break; }
                  if (dup) continue;
                  const double pb = cum_p[dep] * qnode[dep].q[c];
                  if (pb >= best_pb) { best_pb = pb; best_dep = dep; best_tok = cand; found = 1; }
                }
              }
              if (!found) break;
              tk[tn] = best_tok;
              tpar[tn] = (uint8_t)best_dep;
              qnode[tn].n = 0u;
              tn++;
            }
            if (tn > pnd + 1u && b->tree_ok(b, P, tn)) {
              tree_n = tn;
              goto verify;
            }
          }
          if (ds_tree_env == 1 && prob_used && qnode[0].n >= 2u && nd <= 6u && b->tree_ok(b, P, nd + 2u)) {
            double p_prim = 0.0, p_alt = 0.0;
            uint32_t alt_tok = 0u;
            int have_alt = 0;
            for (uint32_t c = 0u; c < qnode[0].n; c++) {
              if (qnode[0].id[c] == d[1]) p_prim = qnode[0].q[c];
              else if (!have_alt || qnode[0].q[c] > p_alt) { p_alt = qnode[0].q[c]; alt_tok = qnode[0].id[c]; have_alt = 1; }
            }
            if (have_alt && p_prim < (double)ds_tree_pmax && p_alt >= (double)ds_tree_p2) {
              tree_n = nd + 2u;
              tk[0] = tP; tpar[0] = 0u;
              for (uint32_t j = 1u; j <= nd; j++) tk[j] = d[j], tpar[j] = (uint8_t)(j - 1u);
              tk[nd + 1u] = alt_tok; tpar[nd + 1u] = 0u;
              qnode[nd + 1u].n = 0u;
              goto verify;
            }
          }
        }
      }
      tree_n = 0;
      goto verify;
    }

    /* the other drafter at steps 1 and 16, 32, ... (a probe) */
    const int probe = *n_steps == 1u || (*n_steps && *n_steps % 16u == 0u);
    /* a long match in the text: the MTP path, whose chain stops after the
     * first lk_agree drafts agree with the lookup (cheaper than a DFlash
     * block); such steps do not count in the rates */
    uint32_t ml0 = 0, ld0[16];
    lkl = df_auto && lk_on && lookup_draft(out, n, lk_max, ld0, &ml0) > lk_agree && ml0 >= lk_long;
    use_df = dfm && !lkl && (!df_auto || (probe ? !df_mode : df_mode));
    tree_n = 0;
    memset(qnode, 0, sizeof qnode);
    if (!use_df && !tdump && mtp_tr_allow) {
      uint32_t max_tn = mtp_W + 1u;
      if (max_tn > spec_verify_max()) max_tn = spec_verify_max();
      if (b->verify_max && max_tn > b->verify_max) max_tn = b->verify_max;
      if (max_tn > g->T) max_tn = g->T;
      if (P + max_tn > g->n_ctx) max_tn = g->n_ctx > P ? g->n_ctx - P : 1u;
      while (max_tn > 2u && !b->tree_ok(b, P, max_tn)) max_tn--;
      if (max_tn >= 2u && b->tree_ok(b, P, max_tn)) {
        const uint32_t hr0 = hrow;
        hrow = 0;
        mtp_draft_tree(b, m, g, sp, V, rej_on, &drng, out, n, P, k, hr0, tP, D, max_tn, lk_on, lk_min, lk_long,
                       lk_agree, lk_max, pmin, mtp_pb, mtp_pc, mtp_pd, sp->cv, sp->ci, d, &nd, tk, tpar, &tree_n,
                       qnode, &lk_n);
        goto verify;
      }
    }
    if (!use_df || df_auto || tdump) { /* (1) the MTP catch-up and its first draft (DFlash: the KV cache only) */
      b->copy_rows(b, g->mtp_h, 0, g->h_out, hrow, k + 1);
      hrow = 0;
      b->run(b, use_df && !tdump ? 4 : 1, &out[P - k], k + 1, P - k, 0, tk, pr);
    }
    if (use_df && tdump) { /* the MTP chain at this step too (its KV rows past P are written again later) */
      uint32_t md[16];
      float mp[16];
      md[1] = model_draft_tok(m, tk[k]), mp[1] = pr[k];
      for (uint32_t j = 2; j <= D; j++) {
        b->copy_rows(b, g->mtp_h, 0, g->mtp_g, j == 2 ? k : 0, 1);
        b->run(b, 1, &md[j - 1], 1, P + j - 1, 0, tk, pr);
        md[j] = model_draft_tok(m, tk[0]), mp[j] = pr[0];
      }
      fprintf(tdump, "S %u %u\nM", P, tP);
      for (uint32_t j = 1; j <= D; j++) fprintf(tdump, " %u %.5g", md[j], mp[j]);
      fprintf(tdump, "\n");
    }
    if (use_df) {
      nd = df_draft(b, m, g, sp, tP, P, df_n, d, df_pmin);
      const uint32_t lk0 = lk_n;
      if (tdump) {
        if (getenv("IE_DF_RAW") && getenv("IE_DF_RAW")[0]) { /* debug: the drafter's full logits, rows 1 .. df_n */
          static FILE *fr;
          const uint32_t nvb = m->df_head.rows ? m->df_head.rows : m->vocab;
          if (!fr) fr = fopen(getenv("IE_DF_RAW"), "wb");
          float *rw = malloc((size_t)nvb * 4);
          const uint32_t hd_raw[3] = {P, df_n, nvb};
          fwrite(hd_raw, 4, 3, fr);
          for (uint32_t j = 1; j <= df_n; j++) {
            b->read_rows(b, g->df_logits, j, 1, rw);
            fwrite(rw, 4, nvb, fr);
          }
          free(rw);
          fflush(fr);
        }
        for (uint32_t j = 0; j < df_n; j++) {
          fprintf(tdump, "F %u", j + 1);
          for (uint32_t c = 0; c < m->df->top_k; c++)
            fprintf(tdump, " %u %.6g", sp->ci[j * m->df->top_k + c], sp->cv[j * m->df->top_k + c]);
          fprintf(tdump, "\n");
        }
      }
      if (lk_on && nd >= lk_agree) { /* the prompt lookup, as with the MTP chain: (a) replaces, (b) extends the drafts */
        uint32_t ml = 0, ld[16];
        const uint32_t nl = lookup_draft(out, n, lk_max, ld, &ml);
        if (nl > lk_agree && ml >= lk_min && !memcmp(d + 1, ld + 1, lk_agree * sizeof *d)) {
          if ((ml >= lk_long && nl >= nd) || (nl > nd && !memcmp(d + 1, ld + 1, nd * sizeof *d))) {
            for (uint32_t j = 1; j <= nl; j++) d[j] = ld[j];
            nd = nl, lk_n++;
          }
        }
      }
      if (tr_on && lk_n == lk0) { /* the DDTree of the block (more than the chain), if the backend can verify it */
        uint32_t ttok[16];
        const uint32_t tn = dd_tree(sp->cv, sp->ci, m->df->top_k, df_n, tr_B, tr_pmin, tP, ttok, tpar, tr_vc, tr_td);
        if (b->tree_ok(b, P, tn > 2u ? tn : 2u)) {
          if (tn > (tr_vc ? 1u : nd + 1u)) { /* with the cost cut, the tree (it may be smaller than the chain) */
            tree_n = tn;
            for (uint32_t j = 0; j < tn; j++) tk[j] = ttok[j];
          } else if (tr_vc)
            nd = 0; /* no draft is worth its verify time */
        }
      }
      goto verify;
    }
    if (pr[k] >= pmin) d[1] = model_draft_tok(m, tk[k]), nd = 1;
    /* Prompt lookup (IE_LOOKUP, default on): an earlier place in the text
     * that ends like the text now (a match of ml >= lk_min tokens) gives up
     * to lk_max drafts: its next tokens. A verify of 16 tokens costs about
     * 1.6 times one of 8, so they are used only where the MTP chain agrees:
     * (a) ml >= lk_long: when the chain's first lk_agree drafts are the
     *     lookup's, the lookup's drafts are used and the rest of the chain is
     *     not run; (b) else, after the chain: when its nd >= lk_agree drafts
     *     are all the lookup's, the lookup's next tokens are added. The verify
     *     step is the same, so the output is the same; only the drafts change. */
    uint32_t ml = 0, ld[16], nl = lk_on ? lookup_draft(out, n, lk_max, ld, &ml) : 0;
    if (nl && (ml < lk_min || nl <= lk_agree)) nl = 0;
    /* the chain so far differs from the lookup: no lookup this step */
#define LK_DIFF() (nd && d[nd] != ld[nd])
    if (nl && LK_DIFF()) nl = 0;
    for (uint32_t j = 2; j <= D && nd == j - 1; j++) { /* (2) */
      if (nl && ml >= lk_long && nd >= lk_agree) { /* (a) */
        for (uint32_t i = nd + 1; i <= nl; i++) d[i] = ld[i];
        nd = nl, lk_n++;
        goto verify;
      }
      b->copy_rows(b, g->mtp_h, 0, g->mtp_g, j == 2 ? k : 0, 1);
      b->run(b, 1, &d[j - 1], 1, P + j - 1, 0, tk, pr);
      if (pr[0] >= pmin) d[j] = model_draft_tok(m, tk[0]), nd = j;
      if (nl && LK_DIFF()) nl = 0;
    }
#undef LK_DIFF
    if (nl > nd && nd >= lk_agree) { /* (b) */
      for (uint32_t i = nd + 1; i <= nl; i++) d[i] = ld[i];
      nd = nl, lk_n++;
    }
  verify: /* (3) lossless target verification + incremental DRY history commit */
    if (stime) t_draft += now_ms() - tq, tq = now_ms();
    sp->dry_xn = 0;
    if (tree_n) { /* a tree: one run of its nodes, then walk from root drawing once per visited node and committing
                   * each accepted token into DRY history BEFORE evaluating depth + 1 (100% draft=0 equivalence) */
      static int host_topk_tr = -1;
      if (host_topk_tr < 0) host_topk_tr = getenv("IE_HOST_TOPK") != NULL;
      b->sample_k = do_samp && b->topk && sample_k(sp, V) < V && !host_topk_tr ? sample_k(sp, V) : 0;
      b->tree_par = tpar;
      b->run(b, 0, tk, tree_n, P, 0, a, NULL);
      b->sample_k = 0;
      if (stime) t_verify += now_ms() - tq;
      const double ts1 = now_ms();
      const uint32_t KS = do_samp ? sample_k(sp, V) : 0u;
      const int cands = do_samp && gpu_cands(sp, b, g, 0, tree_n, V, sp->cv, sp->ci);
      if (do_samp && !cands) {
        if (!lg) lg = spec_lg_ensure(lg_bytes);
        b->read_rows(b, g->logits, 0, tree_n, lg);
      }
      uint32_t cur = 0, kk = 0, pt[17];
      const uint32_t lst = g->bufs[g->logits].stride / 4u;
      tpath[0] = 0;
      for (;;) {
        uint32_t tok = a[cur], c = 0;
        const int force_end = reasoning_exhausted(sp);
        if (do_samp && rej_on && !force_end) {
          uint32_t ctok[16], cnode[16], nc = 0;
          for (uint32_t y = cur + 1u; y < tree_n; y++)
            if (tpar[y] == cur) ctok[nc] = tk[y], cnode[nc] = y, nc++;
          tok = spec_rej_step(sp, sp->cv + (size_t)cur * KS, sp->ci + (size_t)cur * KS, KS, cands,
                              (!cands && lg) ? lg + (size_t)cur * lst : NULL, V, &qnode[cur], ctok, cnode, nc, &c);
          commit_output_token(sp, tok);
          int st = (stop && (int64_t)tok == eos) || (n + kk + 1u >= total);
          for (uint32_t s = 0; s < n_stops; s++) st |= stops[s] >= 0 && (int64_t)tok == stops[s];
          if (st) c = 0;
        } else {
          if (force_end) tok = sp->reasoning_end_plus_one - 1u;
          else if (do_samp) {
            tok = cands ? sample_cands(sp, sp->cv + (size_t)cur * KS, sp->ci + (size_t)cur * KS, KS)
                        : sample(sp, lg + (size_t)cur * lst, V);
          }
          commit_output_token(sp, tok);
          int st = (stop && (int64_t)tok == eos) || (n + kk + 1u >= total);
          for (uint32_t s = 0; s < n_stops; s++) st |= stops[s] >= 0 && (int64_t)tok == stops[s];
          for (uint32_t y = cur + 1u; !st && y < tree_n; y++)
            if (tpar[y] == cur && tk[y] == tok) { c = y; break; }
        }
        if (!c) { a[kk] = tok; break; } /* bonus / terminal token of this step */
        tpath[++kk] = (uint8_t)c, pt[kk] = tok, cur = c;
      }
      sample_ms += now_ms() - ts1;
      for (uint32_t j = 1; j <= kk; j++) d[j] = pt[j];
      for (uint32_t j = 0; j < kk; j++) a[j] = d[j + 1];
      *n_drafted += tree_n - 1u;
      k = kk;
      tr_steps++;
      goto commit_step;
    }
    tk[0] = tP;
    for (uint32_t j = 1; j <= nd; j++) tk[j] = d[j];
    /* sampling from the top K on the GPU (gpu_cands below): the verify run takes that top K itself, in its one wait */
    static int host_topk_ver = -1;
    if (host_topk_ver < 0) host_topk_ver = getenv("IE_HOST_TOPK") != NULL;
    b->sample_k = do_samp && b->topk && sample_k(sp, V) < V && !host_topk_ver ? sample_k(sp, V) : 0;
    const double t_ver0 = (dsm && adap_d_env) ? now_ms() : 0.0;
    b->run(b, 0, tk, nd + 1, P, 0, a, NULL);
    b->sample_k = 0;
    t_ver_dt = (dsm && adap_d_env) ? (now_ms() - t_ver0) : 0.0;
    if (stime) t_verify += now_ms() - tq;
    const double ts0 = now_ms();
    {
      const uint32_t KS = do_samp ? sample_k(sp, V) : 0u;
      const int cands = do_samp && gpu_cands(sp, b, g, 0, nd + 1, V, sp->cv, sp->ci);
      const uint32_t lst = g->bufs[g->logits].stride / 4u;
      if (do_samp && !cands) {
        if (!lg) lg = spec_lg_ensure(lg_bytes);
        b->read_rows(b, g->logits, 0, nd + 1, lg);
      }
      k = 0;
      for (uint32_t j = 0; j <= nd; j++) {
        uint32_t acc_c = 0;
        if (reasoning_exhausted(sp)) {
          a[j] = sp->reasoning_end_plus_one - 1u;
          acc_c = (j < nd && a[j] == d[j + 1]) ? (j + 1u) : 0u;
        } else if (do_samp && rej_on) {
          const uint32_t ctok = j < nd ? d[j + 1] : 0u;
          const uint32_t cid1 = j + 1u;
          a[j] = spec_rej_step(sp, sp->cv + (size_t)j * KS, sp->ci + (size_t)j * KS, KS, cands,
                               (!cands && lg) ? lg + (size_t)j * lst : NULL, V, &qnode[j], &ctok, &cid1, j < nd ? 1u : 0u, &acc_c);
        } else if (do_samp) {
          a[j] = cands ? sample_cands(sp, sp->cv + (size_t)j * KS, sp->ci + (size_t)j * KS, KS)
                       : sample(sp, lg + (size_t)j * lst, V);
          acc_c = (j < nd && a[j] == d[j + 1]) ? (j + 1u) : 0u;
        } else {
          acc_c = (j < nd && a[j] == d[j + 1]) ? (j + 1u) : 0u;
        }
        const uint32_t tok = a[j];
        commit_output_token(sp, tok);
        int st = (stop && (int64_t)tok == eos) || (n + j + 1u >= total);
        for (uint32_t s = 0; s < n_stops; s++) st |= stops[s] >= 0 && (int64_t)tok == stops[s];
        if (st || j == nd || !acc_c) { k = j; break; }
      }
    }
    sample_ms += now_ms() - ts0;
    *n_drafted += nd;
    if (ie_spec_nk && nd <= 8u && k <= 8u) ie_spec_nk[nd * 9u + k]++;
  commit_step: /* (4) accept */
    {
      static int spec_trace_env = -1;
      if (spec_trace_env < 0) spec_trace_env = getenv("IE_SPEC_TRACE") != NULL;
      if (spec_trace_env) {
        const uint32_t show = tree_n ? k : nd;
        fprintf(stderr, "step P=%u t=%u%s drafts", P, tP, tree_n ? " (tree)" : "");
        for (uint32_t j = 1; j <= show; j++) fprintf(stderr, " %u", d[j]);
        fprintf(stderr, " model");
        for (uint32_t j = 0; j <= k; j++) fprintf(stderr, " %u", a[j]);
        fprintf(stderr, " -> k=%u\n", k);
      }
    }
    const uint32_t n_prev = n;
    for (uint32_t j = 1; j <= k && n < total; j++) out[n++] = d[j];
    if (n < total) out[n++] = a[k];
    if (dsm && b->ds_note_tokens) b->ds_note_tokens(b, &a[k], 1u);
    if (dsm && fs_env) {
      if (ds_prob_nd > 0u) {
        const uint32_t lim = (k < ds_prob_nd) ? (k + 1u) : ds_prob_nd;
        for (uint32_t j = 0u; j < lim; j++) {
          if (qnode[j].n == 0u) continue;
          int bi = (int)(2.5f * ds_last_ent[j]);
          if (bi < 0) bi = 0; else if (bi > 7) bi = 7;
          const float obs = (j < k) ? 1.0f : 0.0f;
          fs_num[bi] = 0.95f * fs_num[bi] + obs;
          fs_den[bi] = 0.95f * fs_den[bi] + 1.0f;
        }
      }
      fs_step_tok = 0.9 * fs_step_tok + (double)(k + 1u);
      fs_step_ms = 0.9 * fs_step_ms + (now_ms() - t_step);
    }
    if (tree_n) b->accept_tree(b, tpath, k); /* the path's rows into place, the state after its last node */
    else b->accept(b, k); /* the linear attention state after token k */
    ing = k + 1; /* DFlash: positions P .. P + k into the drafter context (their features: verify rows 0 .. k) */
    if (df_auto && !lkl) { /* the rate of the drafter of this step */
      /* the rate: decayed sums of tokens and of time (about the last 10 steps of that drafter) */
      const int u = use_df;
      df_tok[u] = 0.9 * df_tok[u] + (k + 1), df_ms[u] = 0.9 * df_ms[u] + (now_ms() - t_step);
      df_rate[u] = df_tok[u] / df_ms[u];
      df_seen[u] = 1, df_used[u]++;
      /* switch only when the other drafter's rate is 10 % higher */
      if (df_seen[0] && df_seen[1] && df_rate[!df_mode] > 1.1 * df_rate[df_mode]) df_mode = !df_mode;
    }
    P += k + 1;
    tP = a[k];
    (*n_steps)++, *n_acc += k;
    if (dsm && adap_d_env && nd > 0u && !tree_n) {
      const double beta = 0.15;
      const double obs_a = (double)k / (double)nd;
      if (adap_steps == 0) {
        if (t_ver_dt > 0.1) ema_ver_ms = t_ver_dt;
        if (!sam_skipped && step_dr_ms > 0.05) ema_dr_ms = step_dr_ms;
        ema_alpha = obs_a;
      } else {
        if (t_ver_dt > 0.1) ema_ver_ms = (1.0 - beta) * ema_ver_ms + beta * t_ver_dt;
        if (!sam_skipped && step_dr_ms > 0.05) ema_dr_ms = (1.0 - beta) * ema_dr_ms + beta * step_dr_ms;
        ema_alpha = (1.0 - beta) * ema_alpha + beta * obs_a;
      }
      adap_steps++;
    }
    if (stop)
      for (uint32_t j = n_prev; j < n; j++)
        if ((int64_t)out[j] == eos) { n = j + 1; break; }
  }
  SPEC_EMIT(); /* the last step's tokens (the result does not matter now) */
  if (tdump) {
    fprintf(tdump, "I");
    for (uint32_t j = 0; j < n; j++) fprintf(tdump, " %u", out[j]);
    fprintf(tdump, "\n");
    fclose(tdump);
  }
#undef SPEC_EMIT
  /* If the caller caches this answer (ie-serve multi-turn), catch up the last step's k accepted tokens in blk.64 KV
   * with their true target h_out[0..k-1] so positions < P have exact teacher-forced MTP KV on the next turn. */
  if (p_done && *n_steps && k > 0 && g->mtp_h >= 0 && (!dfm || df_auto)) {
    b->copy_rows(b, g->mtp_h, 0, g->h_out, 0, k);
    b->run(b, 4, &out[P - k], k, P - k, 1, NULL, NULL);
  }
  if (p_done && *n_steps && dsm && ing) {
    b->run(b, 2, &out[P - ing], ing, P - ing, 0, NULL, NULL);
  }
  if (p_done) *p_done = P, *h_row = hrow ? hrow : k; /* the last verify's row k holds h(P - 1) */
  if (lk_on && !emit && *n_steps) fprintf(stderr, "lookup: %u of %u steps drafted from the text\n", lk_n, *n_steps);
  if ((sam_skip_n || getenv("IE_SAM_DEBUG")) && (!emit || getenv("IE_SAM_DEBUG")) && *n_steps)
    fprintf(stderr, "sam: %u of %u steps skipped ds_draft (tier1_256k=%u)\n", sam_skip_n, *n_steps, sam_t1_hits);
  if (!dfm && tr_steps && !emit) fprintf(stderr, "%s tree: %u of %u steps\n", dsm ? "dspark" : "mtp", tr_steps, *n_steps);
  if (df_auto && !emit) fprintf(stderr, "dflash: %u steps DFlash, %u steps MTP (rates %.3f / %.3f tokens per ms)\n", df_used[1], df_used[0], df_rate[1], df_rate[0]);
  if (dfm && !emit) fprintf(stderr, "dflash: %u tree steps\n", tr_steps);
  if (stime && *n_steps)
    fprintf(stderr, "spec time: drafts %.2f ms/step, verify %.2f ms/step (%u steps)\n", t_draft / *n_steps, t_verify / *n_steps, *n_steps);
  *gen_ms = now_ms() - t0;
  if (do_samp) fprintf(stderr, "sampling: %.1f ms in all (%.3f ms per step)\n", sample_ms, *n_steps ? sample_ms / *n_steps : 0.0);
  if (sam_p_owned) psam_free(sam_p);
  sam_free(&sam);
  return n;
}
