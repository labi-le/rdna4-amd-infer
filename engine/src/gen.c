/* gen.c -- generation on a backend (see gen.h). The sampling, prefill and
 * spec_generate code came from main.c unchanged, except the emit callback. */
#include <dirent.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _WIN32
#include <direct.h>
#include <sys/utime.h>
#define dc_mkdir(p) _mkdir(p)
#define dc_touch(p) _utime(p, NULL)
#else
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#include <utime.h>
#define dc_mkdir(p) mkdir(p, 0755)
#define dc_touch(p) utime(p, NULL)
#endif

#include "common.h"
#include "gen.h"

double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}


static uint32_t model_vocab(const model *m) {
  return m && m->vocab_unpadded ? m->vocab_unpadded : m->vocab;
}

static double rng_u01(sampler *sp) { /* xorshift64*, 53 bits */
  sp->rng ^= sp->rng >> 12, sp->rng ^= sp->rng << 25, sp->rng ^= sp->rng >> 27;
  return (double)((sp->rng * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}
static uint32_t sample_argmax(const float *lg, uint32_t V) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < V; i++)
    if (lg[i] > lg[best]) best = i;
  return best;
}
/* The number of candidates: top_k, or (top_p < 1) the 1000 largest, or all. */
uint32_t sample_k(const sampler *sp, uint32_t V) {
  uint32_t K = sp->top_k ? sp->top_k : (sp->top_p < 1.0f ? 1000u : V);
  return K > V ? V : K;
}
/* ---- the loop penalty (gen.h: sampler.dry_*) ----
 * A bit set of hashes of every dry_allowed-token span of the output (the
 * current span set) makes the common case cheap: when the last dry_allowed
 * tokens are not in it, nothing repeats that long and no candidate is
 * penalized. Only then is the output scanned for the earlier occurrences
 * and their match lengths. */
#define DRY_BITS (1u << 21)
#define DRY_HTAB (1u << 15)
#define DRY_MAX_MATCH 512u /* match lengths are counted up to this */
static uint32_t dry_tok(const sampler *sp, uint32_t i) { return i < sp->dry_n ? sp->dry_h[i] : sp->dry_x[i - sp->dry_n]; }
static uint32_t dry_hash(const sampler *sp, uint32_t end) { /* the dry_allowed tokens before end */
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = end - sp->dry_allowed; i < end; i++) h = (h ^ dry_tok(sp, i)) * 1099511628211ull;
  return (uint32_t)((h ^ (h >> 29)) & (DRY_BITS - 1u));
}
void dry_begin(sampler *sp) {
  sp->dry_n = sp->dry_seg = sp->dry_xn = sp->dry_hits = 0;
  sp->dry_paused = 0;
  sp->dry_pause_wait_reset = sp->dry_pause_after_reset && sp->dry_reset >= 0;
  sp->dry_x = NULL;
  if (sp->dry_mult <= 0.0f || !sp->dry_allowed) return;
  if (!sp->dry_bits && !(sp->dry_bits = malloc(DRY_BITS / 8))) ie_die("dry: out of memory");
  memset(sp->dry_bits, 0, DRY_BITS / 8);
  if (!sp->dry_head && !(sp->dry_head = malloc((size_t)DRY_HTAB * sizeof(int32_t)))) ie_die("dry: out of memory");
  memset(sp->dry_head, 0xFF, (size_t)DRY_HTAB * sizeof(int32_t));
}
void dry_commit(sampler *sp, const uint32_t *t, uint32_t n) {
  if (sp->dry_mult <= 0.0f || !sp->dry_allowed || !sp->dry_bits) return;
  if (sp->dry_n + n > sp->dry_cap) {
    sp->dry_cap = (sp->dry_n + n) * 2 + 1024;
    if (!(sp->dry_h = realloc(sp->dry_h, (size_t)sp->dry_cap * 4))) ie_die("dry: out of memory");
    if (!(sp->dry_prev = realloc(sp->dry_prev, (size_t)sp->dry_cap * sizeof(int32_t)))) ie_die("dry: out of memory");
  }
  const uint32_t xn = sp->dry_xn;
  sp->dry_xn = 0;
  for (uint32_t k = 0; k < n; k++) {
    const uint32_t p = sp->dry_n++;
    sp->dry_h[p] = t[k];
    if (sp->dry_reset >= 0 && (int64_t)t[k] == sp->dry_reset) { /* a new span set */
      sp->dry_seg = p + 1;
      sp->dry_paused = 0;
      sp->dry_pause_wait_reset = 0;
      memset(sp->dry_bits, 0, DRY_BITS / 8);
      if (sp->dry_head) memset(sp->dry_head, 0xFF, (size_t)DRY_HTAB * sizeof(int32_t));
    } else if (!sp->dry_pause_wait_reset && sp->dry_pause_open_plus_one && t[k] == sp->dry_pause_open_plus_one - 1u) {
      sp->dry_paused = 1;
    } else if (!sp->dry_pause_wait_reset && sp->dry_paused && sp->dry_pause_close_plus_one &&
               t[k] == sp->dry_pause_close_plus_one - 1u) {
      sp->dry_paused = 0;
      sp->dry_seg = p + 1;
      memset(sp->dry_bits, 0, DRY_BITS / 8);
      if (sp->dry_head) memset(sp->dry_head, 0xFF, (size_t)DRY_HTAB * sizeof(int32_t));
    } else if (!sp->dry_paused && p + 1 - sp->dry_seg >= sp->dry_allowed) {
      const uint32_t b = dry_hash(sp, p + 1);
      sp->dry_bits[b >> 6] |= 1ull << (b & 63u);
      if (sp->dry_head && sp->dry_prev) {
        const uint32_t hb = b & (DRY_HTAB - 1u);
        sp->dry_prev[p] = sp->dry_head[hb];
        sp->dry_head[hb] = (int32_t)p;
      }
    }
  }
  sp->dry_xn = xn;
}

static int reasoning_exhausted(const sampler *sp) {
  return sp->reasoning_end_plus_one && !sp->reasoning_left;
}

static void commit_output_token(sampler *sp, uint32_t token) {
  if (sp->reasoning_end_plus_one) {
    if (token == sp->reasoning_end_plus_one - 1u) {
      sp->reasoning_limited = !sp->reasoning_left;
      sp->reasoning_end_plus_one = 0;
    } else if (sp->reasoning_left) sp->reasoning_left--;
  }
  dry_commit(sp, &token, 1);
}
/* Lower the candidates that continue a repeat; sort again (value descending, equal values smaller id first). */
static void dry_apply(sampler *sp, float *v, uint32_t *id, uint32_t n) {
  const uint32_t A = sp->dry_allowed, L = sp->dry_n + sp->dry_xn;
  uint32_t S = sp->dry_seg;
  int paused = sp->dry_paused;
  int wait_reset = sp->dry_pause_wait_reset;
  for (uint32_t k = 0; k < sp->dry_xn; k++) {
    const uint32_t tok = sp->dry_x[k];
    const uint32_t pos = sp->dry_n + k;
    if (sp->dry_reset >= 0 && (int64_t)tok == sp->dry_reset) {
      S = pos + 1u;
      paused = 0;
      wait_reset = 0;
    } else if (!wait_reset && sp->dry_pause_open_plus_one && tok == sp->dry_pause_open_plus_one - 1u) {
      paused = 1;
    } else if (!wait_reset && paused && sp->dry_pause_close_plus_one && tok == sp->dry_pause_close_plus_one - 1u) {
      paused = 0;
      S = pos + 1u;
    }
  }
  if (paused || L < S + A + 1u) return;
  const uint32_t b = dry_hash(sp, L);
  if (!(sp->dry_bits[b >> 6] >> (b & 63u) & 1u)) return; /* the last A tokens are new: no repeat that long */
  /* best[c]: the longest match that candidate c would continue (n <= the top K, at most 1000) */
  uint32_t best[1024];
  if (n > 1024u) n = 1024u;
  memset(best, 0, (size_t)n * 4);
  int any = 0;
  const uint32_t last = dry_tok(sp, L - 1);
  static int dry_hash_on = -1;
  if (dry_hash_on < 0) dry_hash_on = !(getenv("IE_DRY_HASH") && getenv("IE_DRY_HASH")[0] == '0');
  /* i: the end of an earlier occurrence of the last tokens; dry_h[i + 1] would continue the repeat */
  if (dry_hash_on && sp->dry_head && sp->dry_prev) {
    for (int32_t ii = sp->dry_head[b & (DRY_HTAB - 1u)]; ii >= 0; ii = sp->dry_prev[ii]) {
      const uint32_t i = (uint32_t)ii;
      if (i < S + A - 1u) break;
      if (i + 1u >= sp->dry_n || i + 1u >= L) continue;
      if (sp->dry_h[i] != last) continue;
      uint32_t m = 0;
      while (m < DRY_MAX_MATCH && m <= i - S && sp->dry_h[i - m] == dry_tok(sp, L - 1 - m)) m++;
      if (m < A) continue;
      const uint32_t f = sp->dry_h[i + 1];
      for (uint32_t c = 0; c < n; c++)
        if (id[c] == f) {
          if (m > best[c]) best[c] = m, any = 1;
          break;
        }
    }
  } else {
    for (uint32_t i = S + A - 1u; i + 1u < sp->dry_n && i + 1u < L; i++) {
      if (sp->dry_h[i] != last) continue;
      uint32_t m = 0;
      while (m < DRY_MAX_MATCH && m <= i - S && sp->dry_h[i - m] == dry_tok(sp, L - 1 - m)) m++;
      if (m < A) continue;
      const uint32_t f = sp->dry_h[i + 1];
      for (uint32_t c = 0; c < n; c++)
        if (id[c] == f) {
          if (m > best[c]) best[c] = m, any = 1;
          break;
        }
    }
  }
  if (!any) return;
  for (uint32_t c = 0; c < n; c++)
    if (best[c]) {
      const uint32_t e = best[c] - A < 40u ? best[c] - A : 40u;
      v[c] -= sp->dry_mult * powf(sp->dry_base, (float)e);
      sp->dry_hits++;
    }
  for (uint32_t i = 1; i < n; i++) { /* insertion sort: n <= K */
    const float x = v[i];
    const uint32_t t = id[i];
    uint32_t j = i;
    while (j && (v[j - 1] < x || (v[j - 1] == x && id[j - 1] > t))) v[j] = v[j - 1], id[j] = id[j - 1], j--;
    v[j] = x, id[j] = t;
  }
}

/* Sample from n candidates (values v, ids id) in the order value
 * descending, equal values smaller id first: weights exp((v - v[0]) /
 * temp), the nucleus top_p, one draw. v may alias sp->pr. */
uint32_t sample_cands(sampler *sp, float *v, uint32_t *id, uint32_t n) {
  const uint32_t lim = sp->vocab ? sp->vocab : 0xFFFFFFFFu;
  if (!n || !v || !id) {
    fprintf(stderr, "sample_cands: empty candidate set (n=%u)\n", n);
    return 0;
  }
  uint32_t vn = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (id[i] < lim && isfinite(v[i])) {
      if (vn != i) v[vn] = v[i], id[vn] = id[i];
      vn++;
    }
  }
  if (!vn) {
    static unsigned warn_n;
    if (warn_n < 8u) {
      warn_n++;
      fprintf(stderr, "sample_cands: invalid/NaN candidates (n=%u, v[0]=%g, id[0]=0x%x, vocab=%u); falling back to 0\n",
              n, v[0], id[0], sp->vocab);
    }
    return 0;
  }
  n = vn;
  if (sp->dry_mult > 0.0f && sp->dry_allowed && sp->dry_bits) dry_apply(sp, v, id, n);
  if (sp->temp <= 0.0f) return id[0];
  const float mx = v[0];
  double z = 0;
  for (uint32_t i = 0; i < n; i++) {
    const float w = expf((v[i] - mx) / sp->temp);
    sp->pr[i] = isfinite(w) ? w : 0.0f;
    z += sp->pr[i];
  }
  if (!(z > 0.0) || !isfinite(z)) return id[0];
  if (sp->top_p < 1.0f && n > 1) { /* the weights are already descending: keep the nucleus */
    double c = 0;
    uint32_t m = 0;
    while (m < n && c < sp->top_p * z) c += sp->pr[m++];
    if (!m) m = 1, c = sp->pr[0];
    n = m, z = c;
  }
  double u = rng_u01(sp) * z;
  for (uint32_t i = 0; i < n; i++) {
    u -= sp->pr[i];
    if (u <= 0) return id[i];
  }
  return id[n - 1];
}
/* The candidates of rows r0 .. r0 + n - 1 of the logits on the GPU (top K):
 * 1 if done (cv, ci: n * K entries), 0 if the backend cannot (then the
 * host reads the rows and selects). */
int gpu_cands(const sampler *sp, backend *b, const graph *g, uint32_t r0, uint32_t n, uint32_t V, float *cv, uint32_t *ci) {
  static int host_topk_env = -1;
  if (host_topk_env < 0) host_topk_env = getenv("IE_HOST_TOPK") != NULL;
  const uint32_t K = sample_k(sp, V);
  if (!b->topk || K >= V || host_topk_env) return 0;
  return b->topk(b, g->logits, r0, n, V, K, cv, ci);
}
uint32_t sample(sampler *sp, const float *lg, uint32_t V) {
  if (sp->temp <= 0.0f) return sample_argmax(lg, V);
  const uint32_t K = sample_k(sp, V);
  uint32_t n = 0;
  if (K == V && !(sp->top_p < 1.0f)) {
    if (!V) return 0;
    float mx = -INFINITY;
    for (uint32_t i = 0; i < V; i++)
      if (isfinite(lg[i]) && lg[i] > mx) mx = lg[i];
    if (!isfinite(mx)) {
      static unsigned warn_s0;
      if (warn_s0 < 8u) {
        warn_s0++;
        fprintf(stderr, "sample: invalid/NaN logits (V=%u, lg[0]=%g); falling back to 0\n", V, lg[0]);
      }
      return 0;
    }
    const float th = mx - 104.0f * sp->temp;
    double z = 0;
    for (uint32_t i = 0; i < V; i++) {
      const float x = lg[i];
      float w = 0.0f;
      if (x >= th && isfinite(x)) {
        w = expf((x - mx) / sp->temp);
        if (!isfinite(w)) w = 0.0f;
      }
      sp->pr[i] = w;
      z += w;
    }
    if (!(z > 0.0) || !isfinite(z)) return 0;
    double u = rng_u01(sp) * z;
    for (uint32_t i = 0; i < V; i++) {
      u -= sp->pr[i];
      if (u <= 0) return i;
    }
    return V - 1u;
  }
  if (K == V) {
    for (uint32_t i = 0; i < V; i++) sp->idx[n++] = i;
  } else { /* the K largest: a min-heap of K ids */
    for (uint32_t i = 0; i < V; i++) {
      if (n < K) {
        uint32_t c = n++;
        sp->idx[c] = i;
        while (c && lg[sp->idx[(c - 1) / 2]] > lg[sp->idx[c]]) {
          uint32_t pp = (c - 1) / 2, t = sp->idx[pp];
          sp->idx[pp] = sp->idx[c], sp->idx[c] = t, c = pp;
        }
      } else if (lg[i] > lg[sp->idx[0]]) {
        sp->idx[0] = i;
        uint32_t c = 0;
        for (;;) {
          uint32_t l = 2 * c + 1, r = l + 1, m = c;
          if (l < n && lg[sp->idx[l]] < lg[sp->idx[m]]) m = l;
          if (r < n && lg[sp->idx[r]] < lg[sp->idx[m]]) m = r;
          if (m == c) break;
          uint32_t t = sp->idx[m];
          sp->idx[m] = sp->idx[c], sp->idx[c] = t, c = m;
        }
      }
    }
  }
  if (K < V) { /* the candidates in the order of the GPU top K: value descending, equal values smaller index first */
    for (uint32_t i = 0; i < n; i++) sp->pr[i] = lg[sp->idx[i]];
    for (uint32_t i = 1; i < n; i++) { /* insertion sort: n <= K */
      const float v = sp->pr[i];
      const uint32_t id = sp->idx[i];
      uint32_t j = i;
      while (j && (sp->pr[j - 1] < v || (sp->pr[j - 1] == v && sp->idx[j - 1] > id))) sp->pr[j] = sp->pr[j - 1], sp->idx[j] = sp->idx[j - 1], j--;
      sp->pr[j] = v, sp->idx[j] = id;
    }
    return sample_cands(sp, sp->pr, sp->idx, n);
  }
  if (!n) return 0;
  float mx = -INFINITY;
  for (uint32_t i = 0; i < n; i++)
    if (isfinite(lg[sp->idx[i]]) && lg[sp->idx[i]] > mx) mx = lg[sp->idx[i]];
  if (!isfinite(mx)) {
    static unsigned warn_s;
    if (warn_s < 8u) {
      warn_s++;
      fprintf(stderr, "sample: invalid/NaN logits (V=%u, lg[0]=%g); falling back to 0\n", V, lg[0]);
    }
    return 0;
  }
  double z = 0;
  for (uint32_t i = 0; i < n; i++) {
    const float x = lg[sp->idx[i]];
    const float w = isfinite(x) ? expf((x - mx) / sp->temp) : 0.0f;
    sp->pr[i] = isfinite(w) ? w : 0.0f;
    z += sp->pr[i];
  }
  if (!(z > 0.0) || !isfinite(z)) return sp->idx[0] < V ? sp->idx[0] : 0;
  if (sp->top_p < 1.0f && n > 1) { /* sort by weight, keep the nucleus */
    for (uint32_t i = 1; i < n; i++) { /* insertion sort: n <= top_k (small) */
      float w = sp->pr[i];
      uint32_t id = sp->idx[i], j = i;
      while (j && sp->pr[j - 1] < w) sp->pr[j] = sp->pr[j - 1], sp->idx[j] = sp->idx[j - 1], j--;
      sp->pr[j] = w, sp->idx[j] = id;
    }
    double c = 0;
    uint32_t m = 0;
    while (m < n && c < sp->top_p * z) c += sp->pr[m++];
    if (!m) m = 1, c = sp->pr[0];
    n = m, z = c;
  }
  double u = rng_u01(sp) * z;
  for (uint32_t i = 0; i < n; i++) {
    u -= sp->pr[i];
    if (u <= 0) return sp->idx[i];
  }
  return sp->idx[n - 1];
}


static void ppl_add(ppl_acc *pa, const float *lg, uint32_t vocab, uint32_t next) {
  double mx = lg[0], z = 0;
  for (uint32_t i = 1; i < vocab; i++) mx = lg[i] > mx ? lg[i] : mx;
  for (uint32_t i = 0; i < vocab; i++) z += exp((double)lg[i] - mx);
  const double lse = mx + log(z);
  pa->nll += lse - lg[next];
  if (pa->ksave || pa->kbase) {
    if (!pa->klp) pa->klp = malloc((size_t)vocab * 4), pa->kref = malloc((size_t)vocab * 4);
    for (uint32_t i = 0; i < vocab; i++) pa->klp[i] = (float)((double)lg[i] - lse);
    if (pa->ksave && fwrite(pa->klp, 4, vocab, pa->ksave) != vocab) ie_die("--kld-save: write failed");
    if (pa->kbase) {
      if (fread(pa->kref, 4, vocab, pa->kbase) != vocab) ie_die("--kld: the reference file has fewer scored positions");
      double kl = 0;
      uint32_t ar = 0, at = 0;
      for (uint32_t i = 0; i < vocab; i++) {
        const double r = pa->kref[i];
        kl += exp(r) * (r - (double)pa->klp[i]);
        if (pa->kref[i] > pa->kref[ar]) ar = i;
        if (pa->klp[i] > pa->klp[at]) at = i;
      }
      pa->kl = realloc(pa->kl, (size_t)(pa->n + 1) * 4);
      pa->kl[pa->n] = (float)kl;
      pa->ktop += ar == at;
      pa->knll -= pa->kref[next];
    }
  }
  pa->n++;
}

/* IE_MTP_CAPTURE=FILE (graph built with mtp_r / mtp_a): after each prompt
 * chunk's MTP run, append one record per position q: u32 q, u32 token q,
 * then f32 rows: the MTP FFN input x (dim), the ffn_down input (ffn), the
 * model's h(q) (dim, the normed hidden state the MTP output at q stands in
 * for) and the MTP normed output g(q) (dim). Header: "MTPC", u32 dim, u32 ffn. */
FILE *ie_mtp_cap_file;
uint32_t *ie_spec_nk;

static void mtp_capture(backend *b, const graph *g, const uint32_t *toks, uint32_t T, uint32_t p0) {
  static FILE *fe; /* IE_MTP_CAPTURE */
  const uint32_t dim = g->bufs[g->mtp_g].stride / 4u, ffn = g->bufs[g->mtp_a].stride / 8u;
  if (!ie_mtp_cap_file && !fe) {
    fe = fopen(getenv("IE_MTP_CAPTURE"), "wb");
    if (!fe) ie_die("IE_MTP_CAPTURE: cannot write %s", getenv("IE_MTP_CAPTURE"));
  }
  FILE *f = ie_mtp_cap_file ? ie_mtp_cap_file : fe;
  if (ftell(f) == 0) {
    const uint32_t hd[3] = {0x4350544Du, dim, ffn};
    fwrite(hd, 4, 3, f);
  }
  float *r = malloc((size_t)T * dim * 4), *a = malloc((size_t)T * ffn * 8), *h = malloc((size_t)T * dim * 4),
        *o = malloc((size_t)T * dim * 4);
  b->read_rows(b, g->mtp_r, 0, T, r);
  b->read_rows(b, g->mtp_a, 0, T, a);
  b->read_rows(b, g->h_out, 0, T, h);
  b->read_rows(b, g->mtp_g, 0, T, o);
  for (uint32_t t = 0; t < T; t++) {
    const uint32_t id[2] = {p0 + t, toks[t]};
    fwrite(id, 4, 2, f);
    fwrite(r + (size_t)t * dim, 4, dim, f);
    fwrite(a + (size_t)t * ffn * 2, 4, ffn, f);
    fwrite(h + (size_t)t * dim, 4, dim, f);
    fwrite(o + (size_t)t * dim, 4, dim, f);
  }
  fflush(f);
  free(r), free(a), free(h), free(o);
}

/* IE_DF_CAPTURE: append the drafter's context input (cn) for T positions (below). */
static void df_capture(backend *b, const graph *g, const uint32_t *toks, uint32_t T, uint32_t p0);

/* The prompt in chunks of up to `chunk` tokens (GPU): one model run per
 * chunk reads the weights once for all its tokens. With mtp, the MTP head
 * also fills its KV cache for every prompt position q (the pair (h(q-1),
 * token q), h(-1) = 0, as llama.cpp). pa: perplexity of the prompt (needs
 * every row of logits). Returns the greedy token after the prompt; *hrow:
 * the row of g->h_out that holds h(n-1). */
static int bal_chunk_on(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_BALANCED_CHUNK");
    v = (e && *e) ? (atoi(e) != 0) : 0; /* R50 (H49): rejected on odd_tail (+17 ms at chunk=1024); opt-in via IE_BALANCED_CHUNK=1 */
  }
  return v;
}
static uint32_t next_chunk_len(uint32_t rem, uint32_t chunk) {
  if (rem <= chunk) return rem;
  if (bal_chunk_on() && chunk >= 128u && rem <= chunk + 64u) {
    uint32_t t = ((rem + 1u) / 2u + 15u) & ~15u;
    if (t > chunk) t = chunk;
    if (t < 1u) t = 1u;
    return t;
  }
  return chunk;
}
uint32_t prefill_at(backend *b, const graph *g, uint32_t vocab, const uint32_t *toks, uint32_t n, uint32_t pos0,
                    uint32_t chunk, int mtp, ppl_acc *pa, uint32_t *hrow) {
  uint32_t *a = malloc(chunk * 4), last = 0, T = 1;
  float *lg = pa && pa->on ? malloc((size_t)chunk * g->bufs[g->logits].stride) : NULL;
  b->all_logits = lg != NULL;
  mtp = mtp && g->mtp_h >= 0; /* a DFlash drafter alone: no MTP head to keep current */
  if (b->kv_io && n) b->kv_io(b, 0, pos0 + n, 0, NULL); /* pre-map exact prompt KV capacity upfront in 1 idle VMM batch */
  if (mtp) b->copy_rows(b, g->mtp_h, 0, -1, 0, 1); /* h(-1) = 0 */
  for (uint32_t p0 = 0; p0 < n; p0 += T) {
    T = next_chunk_len(n - p0, chunk);
    const int is_last = p0 + T >= n;
    b->all_logits = lg && p0 + T > pa->first; /* the model head for every row only where positions are scored */
    b->run(b, 0, toks + p0, T, pos0 + p0, 1, (is_last || b->all_logits) ? a : NULL, NULL);
    b->accept(b, T - 1);
    if (is_last) last = a[T - 1];
    if (g->df_feat >= 0 || g->ds_feat >= 0) b->run(b, 2, toks + p0, T, pos0 + p0, 0, NULL, NULL); /* DFlash/DSpark context */
    if (g->df_cap >= 0) df_capture(b, g, toks + p0, T, pos0 + p0);              /* IE_DF_CAPTURE */
    if (lg && p0 + T > pa->first) {
      b->read_rows(b, g->logits, 0, T, lg);
      const uint32_t stride = g->bufs[g->logits].stride / 4u;
      for (uint32_t t = 0; t < T; t++)
        if (p0 + t >= pa->first && p0 + t + 1 < n) ppl_add(pa, lg + (size_t)t * stride, vocab, toks[p0 + t + 1]);
    }
    if (mtp) { /* MTP positions pos0+p0 .. pos0+p0+T-1: h rows [h(p0-1) (row 0, from before), h(p0) .. h(p0+T-2)] */
      if (T > 1) b->copy_rows(b, g->mtp_h, 1, g->h_out, 0, T - 1);
      b->run(b, 4, toks + p0, T, pos0 + p0, 1, NULL, NULL); /* async KV-only catch-up: skips out_draft + host sync */
      if (g->mtp_a >= 0 && (ie_mtp_cap_file || getenv("IE_MTP_CAPTURE"))) mtp_capture(b, g, toks + p0, T, pos0 + p0);
      b->copy_rows(b, g->mtp_h, 0, g->h_out, T - 1, 1);
    }
  }
  free(lg), free(a);
  *hrow = T - 1;
  return last;
}
uint32_t prefill(backend *b, const graph *g, uint32_t vocab, const uint32_t *toks, uint32_t n, uint32_t chunk,
                 int mtp, ppl_acc *pa, uint32_t *hrow) {
  return prefill_at(b, g, vocab, toks, n, 0u, chunk, mtp, pa, hrow);
}

/* IE_DF_CAPTURE: the drafter's context input (enc_norm(fc(the target
 * layers' outputs))) for every prefill position, the rows a drafter trained
 * outside the engine needs. f32 rows: u32 position, u32 token, dim floats.
 * Header: u32 magic "IDPC", u32 dim, u32 reserved. */
static void df_capture(backend *b, const graph *g, const uint32_t *toks, uint32_t T, uint32_t p0) {
  static FILE *fe;
  const uint32_t dim = g->bufs[g->df_cap].stride / 4u;
  if (!fe) {
    fe = fopen(getenv("IE_DF_CAPTURE"), "wb");
    if (!fe) ie_die("IE_DF_CAPTURE: cannot write %s", getenv("IE_DF_CAPTURE"));
  }
  if (ftell(fe) == 0) {
    const uint32_t hd[3] = {0x43504449u, dim, 0};
    fwrite(hd, 4, 3, fe);
  }
  float *r = malloc((size_t)T * dim * 4);
  b->read_rows(b, g->df_cap, 0, T, r);
  for (uint32_t t = 0; t < T; t++) {
    const uint32_t id[2] = {p0 + t, toks[t]};
    fwrite(id, 4, 2, fe);
    fwrite(r + (size_t)t * dim, 4, dim, fe);
  }
  fflush(fe);
  free(r);
}

#include "gen_spec.inc"
/* ---- one request (ie-serve) ---- */

static void dc_free(struct dcache *d);
void gen_init(gen_ctx *c, backend *b, const model *m, const graph *g) {
  memset(c, 0, sizeof *c);
  c->b = b, c->m = m, c->g = g;
  const uint32_t V = model_vocab(m);
  c->sp.vocab = V;
  c->sp.idx = malloc((size_t)m->vocab * 4);
  c->sp.pr = malloc((size_t)m->vocab * 4);
  c->sp.cv = malloc(16 * 64 * 4);
  c->sp.ci = malloc(16 * 64 * 4);
  /* read_rows writes a full row (buf.stride bytes, 256-aligned), step writes vocab floats */
  size_t n = g->bufs[g->logits].stride;
  if (n < (size_t)m->vocab * 4) n = (size_t)m->vocab * 4;
  c->logits = malloc(n);
  c->nl = calloc(m->vocab, 1);
  if (!c->sp.idx || !c->sp.pr || !c->sp.cv || !c->sp.ci || !c->logits || !c->nl) ie_die("gen_init: out of memory");
  for (uint32_t t = 0; t < V && t < m->n_tokens; t++) {
    const char *s = m->tokens[t];
    if (!s || !*s) continue;
    if (m->tok_gpt2) {
      for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (p[0] == 0xC4u && p[1] == 0x8Au) { c->nl[t] = 1; break; }
    } else {
      c->nl[t] = (strchr(s, '\n') != NULL) || !strcmp(s, "<0x0A>") || !strcmp(s, "<0x0a>");
    }
  }
}

void gen_free(gen_ctx *c) {
  free(c->sp.idx), free(c->sp.pr), free(c->sp.cv), free(c->sp.ci), free(c->logits), free(c->kv_toks), free(c->nl);
  free(c->sp.dry_h), free(c->sp.dry_bits), free(c->sp.dry_head), free(c->sp.dry_prev), free(c->kv_imgs);
  psam_free(c->sam_p);
  dc_free(c->dc);
  gen_scratch_free();
  memset(c, 0, sizeof *c);
}

static const float *img_row_at(const gen_img *imgs, uint32_t n_imgs, uint32_t dim, uint32_t pos) {
  for (uint32_t k = 0; k < n_imgs; k++) {
    if (pos >= imgs[k].pos && pos < imgs[k].pos + imgs[k].n_tok)
      return imgs[k].embd + (size_t)(pos - imgs[k].pos) * dim;
  }
  return NULL;
}

/* The prompt tokens toks[start .. end) at their positions, in chunks (GPU),
 * as prefill does but from any start: the MTP h input for start (row 0 of
 * mtp_h) is already set. When need_last == 0 (intermediate checkpoint spans)
 * or on non-final chunks, passes out = NULL so output.weight + D2H sync are
 * skipped, and runs MTP catch-up via sec = 4 (async KV-only). Returns the
 * greedy token after the last one when need_last != 0; *hrow: row T - 1. */
static uint32_t prefill_range(backend *b, const graph *g, const uint32_t *toks, uint32_t start, uint32_t end, uint32_t chunk,
                              int mtp, int need_last, uint32_t sample_k_last, uint32_t *hrow, const gen_img *imgs, uint32_t n_imgs, uint32_t dim) {
  if (chunk > g->T) chunk = g->T;
  if (chunk < 1u) chunk = 1u;
  uint32_t *a = need_last ? malloc((size_t)chunk * 4) : NULL, last = 0, T = 1;
  const float **erows = n_imgs ? malloc((size_t)chunk * sizeof *erows) : NULL;
  if ((need_last && !a) || (n_imgs && !erows)) ie_die("prefill_range: out of memory");
  mtp = mtp && g->mtp_h >= 0; /* a DFlash drafter alone: no MTP head to keep current */
  b->all_logits = 0;
  if (b->kv_io && end > start) b->kv_io(b, 0, end, 0, NULL); /* pre-map up to end in 1 idle VMM batch */
  for (uint32_t p0 = start; p0 < end; p0 += T) {
    T = next_chunk_len(end - p0, chunk);
    const int is_last = need_last && p0 + T >= end;
    int has_img = 0;
    if (n_imgs) {
      for (uint32_t t = 0; t < T; t++) {
        erows[t] = img_row_at(imgs, n_imgs, dim, p0 + t);
        if (erows[t]) has_img = 1;
      }
    }
    b->ext_rows = has_img ? erows : NULL;
    if (is_last) b->sample_k = sample_k_last;
    b->run(b, 0, toks + p0, T, p0, 1, is_last ? a : NULL, NULL);
    b->sample_k = 0u;
    b->accept(b, T - 1);
    if (is_last) last = a[T - 1];
    if (g->df_feat >= 0 || g->ds_feat >= 0)
      b->run(b, 2, toks + p0, T, p0, (is_last && need_last == 2) ? 2 : 0, NULL, NULL); /* DFlash/DSpark context */
    if (g->df_cap >= 0) df_capture(b, g, toks + p0, T, p0);              /* IE_DF_CAPTURE */
    if (mtp) {
      if (T > 1) b->copy_rows(b, g->mtp_h, 1, g->h_out, 0, T - 1);
      b->run(b, 4, toks + p0, T, p0, 1, NULL, NULL); /* async KV-only catch-up: skips out_draft + host sync */
      b->copy_rows(b, g->mtp_h, 0, g->h_out, T - 1, 1);
    }
    b->ext_rows = NULL;
  }
  free(erows);
  free(a);
  *hrow = T - 1;
  return last;
}

/* ---- the prompt cache (gen_ctx: kv_toks and the checkpoints) ---- */

/* IE_CACHE_CKPT: the most checkpoints (2 .. GEN_CK_MAX, default 16). Models with sliding window layers keep 2 in VRAM,
 * or up to 8 (IE_CACHE_CKPT) in host RAM for Inkling-2 when IE_SNAP_HOST != 0 (0 extra VRAM, compact SWA). */
static uint32_t ck_limit(const gen_ctx *c) {
  const char *ce = getenv("IE_CACHE_CKPT");
  const int v = ce ? atoi(ce) : 16; /* read each time: the tests change it */
  for (uint32_t i = 0; i < c->m->n_kvl; i++)
    if (c->g->kv_len[i] < c->g->n_ctx) {
      if (c->m->arch == ARCH_INKLING2 && !(getenv("IE_SNAP_HOST") && getenv("IE_SNAP_HOST")[0] == '0')) {
        const int iv = ce ? atoi(ce) : 8;
        return iv < 2 ? 2u : iv > GEN_CK_MAX ? (uint32_t)GEN_CK_MAX : (uint32_t)iv;
      }
      return 2u;
    }
  return v < 2 ? 2u : v > GEN_CK_MAX ? (uint32_t)GEN_CK_MAX : (uint32_t)v;
}
/* IE_CACHE_EVERY: a checkpoint every this many positions of a prompt (default 4096; 0: none) */
static uint32_t ck_every(void) {
  const int v = getenv("IE_CACHE_EVERY") ? atoi(getenv("IE_CACHE_EVERY")) : 4096;
  return v > 0 ? (uint32_t)v : 0u;
}
/* kv_toks[pos .. pos + n) = t[0 .. n), and the cache holds pos + n tokens */
static void kv_put(gen_ctx *c, uint32_t pos, const uint32_t *t, uint32_t n) {
  if (pos + n > c->kv_cap) {
    c->kv_cap = pos + n + 4096;
    c->kv_toks = realloc(c->kv_toks, (size_t)c->kv_cap * 4);
    if (!c->kv_toks) ie_die("gen: out of memory");
  }
  if (n) memcpy(c->kv_toks + pos, t, (size_t)n * 4);
  c->kv_n = pos + n;
}
/* the order of dropping when the cache is full: periodic ones first, then the ends of the last prompt and answer, then the places
 * where a prompt first differed (they mark where a prompt changes: the next one with the same start uses them) */
static int ck_rank(int kind) {
  if (kind == GEN_CK_PREFIX) return 3;
  return kind == GEN_CK_SPLIT || kind == GEN_CK_MARK ? 2 : kind == GEN_CK_ANSWER || kind == GEN_CK_PROMPT ? 1 : 0;
}
static int ck_at(const gen_ctx *c, uint32_t pos) {
  for (uint32_t i = 0; i < c->n_ck; i++)
    if (c->ck[i].pos == pos) return (int)i;
  return -1;
}
static void dp_evict(gen_ctx *c, uint32_t i); /* the disk cache policy, below */
/* the checkpoint (index) for position pos: the one there, a new one with a free snapshot slot, or, all slots used, the
 * one to drop (its slot is reused) */
static int ck_slot(gen_ctx *c, uint32_t pos) {
  int i = ck_at(c, pos);
  const int same = i >= 0;
  if (!same && c->n_ck < ck_limit(c)) { /* a free snapshot slot: the lowest one no checkpoint uses */
    int slot = 0;
    for (int used = 1; used; slot += used) {
      used = 0;
      for (uint32_t j = 0; j < c->n_ck; j++) used |= c->ck[j].slot == slot;
    }
    i = (int)c->n_ck++;
    c->ck[i].slot = slot;
  } else if (!same) { /* full: of those this request neither made nor used, the lowest rank, then the least recently
                       * used; if this request made or used them all, the least recently used */
    int old = 0;
    for (uint32_t j = 0; j < c->n_ck; j++) old |= c->ck[j].used < c->req_tick;
    i = -1;
    for (uint32_t j = 0; j < c->n_ck; j++) {
      if (old && c->ck[j].used >= c->req_tick) continue;
      if (i < 0) { i = (int)j; continue; }
      const int rj = ck_rank(c->ck[j].kind), ri = ck_rank(c->ck[i].kind);
      if (rj < ri || (rj == ri && c->ck[j].used < c->ck[i].used)) i = (int)j;
    }
    if (i >= 0) dp_evict(c, (uint32_t)i); /* an admitted one that is not on disk yet is queued before its slot is reused */
  }
  return i;
}
/* a checkpoint of the backend's state now, after the first pos tokens of kv_toks */
static void ck_save(gen_ctx *c, uint32_t pos, int kind, int hbuf) {
  const int same = ck_at(c, pos) >= 0, i = ck_slot(c, pos);
  /* Checkpoints past the first image hold non-reconstructible vision KV rows: keep in memory only, never write to disk. */
  c->ck[i].disk = (c->kv_n_imgs > 0 && pos > c->kv_imgs[0].pos) ? 1 : 0;
  c->ck[i].h = hbuf >= 0;
  /* the end of a newer prompt or answer: the older ends are checkpoints inside the cached tokens now */
  if (kind == GEN_CK_PROMPT || kind == GEN_CK_ANSWER)
    for (uint32_t j = 0; j < c->n_ck; j++)
      if ((int)j != i && c->ck[j].kind == kind) c->ck[j].kind = GEN_CK_EVERY;
  c->b->snap(c->b, 1, c->ck[i].slot, hbuf, pos);
  if (!same || ck_rank(kind) > ck_rank(c->ck[i].kind)) c->ck[i].kind = kind;
  c->ck[i].pos = pos, c->ck[i].used = ++c->tick;
}
/* where the line of position L starts in t: after the last token before L whose text holds a newline, at most 512
 * tokens back; L if there is none. A prompt whose changing part (omp's recalled memories) differs from the last one a
 * few tokens earlier than the last two did still finds the checkpoint there */
static uint32_t line_start(const gen_ctx *c, const uint32_t *t, uint32_t L) {
  for (uint32_t B = L; B > 0 && L - B < 512u; B--)
    if (t[B - 1] < c->m->vocab && c->nl[t[B - 1]]) return B;
  return L;
}
/* IE_CACHE_MARKS: the distances before the end of the system message at which a prompt gets a checkpoint (default
 * 256,1024,4096; 0 or off: no checkpoints at message positions at all). n distances (at most 8) in d, 0 if off */
static uint32_t ck_mark_dists(uint32_t *d) {
  const char *e = getenv("IE_CACHE_MARKS");
  if (!e) e = "256,1024,4096";
  uint32_t n = 0;
  for (; *e && n < 8; e++) {
    if (*e < '0' || *e > '9') continue;
    const uint32_t v = (uint32_t)atoi(e);
    while (*e >= '0' && *e <= '9') e++;
    e--;
    if (v) d[n++] = v;
  }
  return n;
}
/* IE_CACHE_MARK_GAP: a checkpoint within this many tokens of another is not made (default 128: that is 0.1 s of prefill) */
static uint32_t ck_mark_gap(void) {
  const int v = getenv("IE_CACHE_MARK_GAP") ? atoi(getenv("IE_CACHE_MARK_GAP")) : 128;
  return v > 0 ? (uint32_t)v : 1u;
}
static int near_pos(uint32_t a, uint32_t b, uint32_t gap) { return (a > b ? a - b : b - a) < gap; }
/* Tool lists can change within the first disk block. Prefix checkpoints are
 * worth keeping at smaller positions than ordinary conversation checkpoints. */
static uint32_t ck_prefix_min(uint32_t disk_min) {
  return disk_min < 128u ? disk_min : 128u;
}
/* the checkpoints of a prompt run from S to end, in order: L (the start of the line where it first differs; SPLIT),
 * the xm[0 .. nxm) positions (MARK: where prompts are likely to differ; not within the gap of a checkpoint that is
 * there or planned) and every IE_CACHE_EVERY positions (a multiple of it if more would fill over half the cache) */
static uint32_t ck_marks(const gen_ctx *c, uint32_t S, uint32_t L, uint32_t end, const uint32_t *xm, uint32_t nxm,
                         const gen_params *p, uint32_t learned, uint32_t prefix_min, uint32_t *mk, int *kind) {
  uint32_t ev = ck_every();
  const uint32_t half = ck_limit(c) / 2u, gap = ck_mark_gap();
  if (ev && end > S)
    while ((end - S) / ev > half) ev += ck_every();
  uint32_t n = 0;
  const uint32_t pins[] = {p->tools_end, p->prefix[0], p->prefix[1], p->prefix[2], learned};
  for (uint32_t i = 0; i < sizeof pins / sizeof pins[0]; i++) {
    const uint32_t pos = pins[i];
    int add = pos > S && pos < end && pos >= prefix_min;
    for (uint32_t j = 0; add && j < n; j++) add = mk[j] != pos;
    if (add) {
      mk[n] = pos, kind[n++] = GEN_CK_PREFIX;
      if (L == pos) L = 0;
    }
  }
  if (L > S && L < end) mk[n] = L, kind[n++] = GEN_CK_SPLIT;
  for (uint32_t k = 0; k < nxm && n < GEN_CK_MAX; k++) {
    int ok = xm[k] > S && xm[k] < end;
    for (uint32_t j = 0; ok && j < c->n_ck; j++) ok = !near_pos(c->ck[j].pos, xm[k], gap);
    for (uint32_t j = 0; ok && j < n; j++) ok = !near_pos(mk[j], xm[k], gap);
    if (ok) mk[n] = xm[k], kind[n++] = GEN_CK_MARK;
  }
  for (uint32_t e = ev ? (S / ev + 1u) * ev : UINT32_MAX; e < end && n < GEN_CK_MAX; e += ev) {
    int ok = 1;
    for (uint32_t j = 0; ok && j < n; j++) ok = mk[j] != e;
    if (ok) mk[n] = e, kind[n++] = GEN_CK_EVERY;
  }
  for (uint32_t i = 1; i < n; i++) { /* in order of position */
    const uint32_t p = mk[i];
    const int k = kind[i];
    uint32_t j = i;
    for (; j > 0 && mk[j - 1] > p; j--) mk[j] = mk[j - 1], kind[j] = kind[j - 1];
    mk[j] = p, kind[j] = k;
  }
  return n;
}

#include "gen_dcache.inc"

static void gen_setup_mrope(gen_ctx *c, const gen_params *p, uint32_t n_prompt) {
  backend *b = c->b;
  const model *m = c->m;
  const graph *g = c->g;
  if (!b->set_rope || m->n_rot == 0u || m->arch == ARCH_INKLING2) return;
  const uint32_t h2 = m->n_rot / 2u;
  if (!p->n_imgs) {
    if (c->rope_custom_n) {
      b->set_rope(b, 0, c->rope_custom_n, g->rope_cos, g->rope_sin);
      c->rope_custom_n = 0;
    }
    return;
  }
  uint32_t n_rope = n_prompt + p->max_new + spec_room(p->draft) + 16u;
  if (n_rope > g->n_ctx) n_rope = g->n_ctx;
  float *cs = malloc((size_t)n_rope * h2 * 4u);
  float *sn = malloc((size_t)n_rope * h2 * 4u);
  double *inv_f = malloc((size_t)h2 * sizeof(double));
  if (!cs || !sn || !inv_f) ie_die("mrope: out of memory");
  for (uint32_t i = 0; i < h2; i++) inv_f[i] = pow((double)m->rope_base, -2.0 * (double)i / (double)m->n_rot);
  uint32_t s_h = m->mrope_sec[1], s_w = m->mrope_sec[2];
  if (!s_h && !s_w && h2 == 32u) s_h = 11u, s_w = 10u; /* Qwen3.5/3.8 default [11, 11, 10] */

  uint32_t plog = 0, ik = 0;
  for (uint32_t kv = 0; kv < n_prompt;) {
    if (ik < p->n_imgs && kv == p->imgs[ik].pos) {
      const gen_img *im = &p->imgs[ik++];
      for (uint32_t my = 0; my < im->ny && kv < n_prompt; my++) {
        for (uint32_t mx = 0; mx < im->nx && kv < n_prompt; mx++) {
          const uint32_t pt = plog, ph = plog + my, pw = plog + mx;
          float *rc = cs + (size_t)kv * h2, *rs = sn + (size_t)kv * h2;
          for (uint32_t i = 0; i < h2; i++) {
            const uint32_t pi = (i % 3u == 1u && i < 3u * s_h) ? ph
                              : (i % 3u == 2u && i < 3u * s_w) ? pw : pt;
            const double th = (double)pi * inv_f[i];
            rc[i] = (float)cos(th);
            rs[i] = (float)sin(th);
          }
          kv++;
        }
      }
      plog += im->ny > im->nx ? im->ny : im->nx;
    } else {
      memcpy(cs + (size_t)kv * h2, g->rope_cos + (size_t)plog * h2, (size_t)h2 * 4u);
      memcpy(sn + (size_t)kv * h2, g->rope_sin + (size_t)plog * h2, (size_t)h2 * 4u);
      kv++, plog++;
    }
  }
  for (uint32_t kv = n_prompt; kv < n_rope; kv++, plog++) {
    memcpy(cs + (size_t)kv * h2, g->rope_cos + (size_t)plog * h2, (size_t)h2 * 4u);
    memcpy(sn + (size_t)kv * h2, g->rope_sin + (size_t)plog * h2, (size_t)h2 * 4u);
  }
  b->set_rope(b, 0, n_rope, cs, sn);
  if (c->rope_custom_n > n_rope)
    b->set_rope(b, n_rope, c->rope_custom_n - n_rope, g->rope_cos + (size_t)n_rope * h2, g->rope_sin + (size_t)n_rope * h2);
  c->rope_custom_n = n_rope;
  free(inv_f), free(sn), free(cs);
}

static uint32_t img_prefix_limit(const gen_img *a, uint32_t na, const gen_img *b, uint32_t nb, uint32_t L) {
  uint32_t ia = 0, ib = 0;
  while (ia < na || ib < nb) {
    const uint32_t pa = ia < na ? a[ia].pos : UINT32_MAX;
    const uint32_t pb = ib < nb ? b[ib].pos : UINT32_MAX;
    const uint32_t pmin = pa < pb ? pa : pb;
    if (pmin >= L) break;
    if (ia >= na || ib >= nb || a[ia].pos != b[ib].pos || a[ia].n_tok != b[ib].n_tok ||
        a[ia].nx != b[ib].nx || a[ia].ny != b[ib].ny || a[ia].hash != b[ib].hash) {
      L = pmin;
      break;
    }
    ia++, ib++;
  }
  return L;
}

static int ie_defer_cksave_mode(void) {
  static int v = -1;
  if (v < 0) {
    const char *e = getenv("IE_DEFER_CKSAVE");
    v = (e && *e) ? atoi(e) : 1; /* R38 (H42): default 1 on Inkling-2; 0 opts out */
  }
  return v;
}

typedef struct {
  gen_ctx *c;
  gen_emit inner_emit;
  void *inner_ctx;
  uint32_t ck_pos;
  int ck_hbuf;
  int pending;
} defer_ck_ctx;

static int defer_ck_emit(void *vctx, const uint32_t *toks, uint32_t n) {
  defer_ck_ctx *d = (defer_ck_ctx *)vctx;
  const int stop = d->inner_emit ? d->inner_emit(d->inner_ctx, toks, n) : 0;
  if (d->pending) {
    d->pending = 0;
    ck_save(d->c, d->ck_pos, GEN_CK_PROMPT, d->ck_hbuf);
  }
  return stop;
}

/* Wave 15 R79 (H44b): GPU-local ephemeral KV stash/restore (promoted default ON; =0 opts out to host RAM + kv_io). */
static int ie_ephem_fast_on(void) {
  const char *e = getenv("IE_EPHEM_FAST");
  return !(e && e[0] == '0');
}

void gen_run(gen_ctx *c, const uint32_t *prompt, uint32_t n_prompt, const gen_params *p, gen_stats *st) {
  backend *b = c->b;
  const graph *g = c->g;
  sampler *sp = &c->sp;
  const uint32_t V = model_vocab(c->m);
  sp->temp = p->temp, sp->top_p = p->top_p, sp->top_k = p->top_k;
  sp->dry_mult = p->temp > 0.0f ? p->dry_mult : 0.0f, sp->dry_base = p->dry_base, sp->dry_allowed = p->dry_allowed;
  sp->dry_reset = p->dry_reset;
  sp->dry_pause_open_plus_one = p->dry_pause_open_plus_one && p->dry_pause_open_plus_one - 1u < V
                                    ? p->dry_pause_open_plus_one : 0u;
  sp->dry_pause_close_plus_one = p->dry_pause_close_plus_one && p->dry_pause_close_plus_one - 1u < V
                                     ? p->dry_pause_close_plus_one : 0u;
  sp->dry_pause_after_reset = p->dry_pause_after_reset && sp->dry_reset >= 0;
  sp->reasoning_end_plus_one = p->reasoning_budget && p->dry_reset >= 0 && p->dry_reset < V
                                  ? (uint32_t)p->dry_reset + 1u : 0u;
  sp->reasoning_left = p->reasoning_budget;
  sp->reasoning_limited = 0;
  dry_begin(sp);
  sp->rng = p->seed * 0x9E3779B97F4A7C15ull + 1; /* as ie-run --seed */
  memset(st, 0, sizeof *st);
  st->n_prompt = n_prompt;
  c->req_tick = c->tick + 1u; /* the checkpoints this request makes or uses get ticks from here on */

  /* the prompt: positions 0 .. n_prompt - 1 (position 0 starts a new
   * sequence: the linear attention state and the conv ring read as zero).
   * The prompt cache: L = the prompt's first tokens that equal the cached ones; continue from the latest
   * checkpoint at most L (and short of the last prompt token, which is always run) */
  const int mtp = p->draft > 0 && g->mtp_h >= 0;
  const int cache = p->cache && b->snap;
  const int hbuf = mtp ? g->mtp_h : -1;
  gen_setup_mrope(c, p, n_prompt);
  uint32_t S = 0, L = 0;
  int use = -1;
  st->cache_hit = -1;
  const double t0 = now_ms();
  /* Ephemeral side-request cache immunity (Inkling-2, IE_EPHEMERAL_CACHE=0 off): when a short divergent request
   * arrives while a long conversation (>= 2048 tokens) is cached, stash ONLY the overwritten global KV prefix
   * [0 .. stash_n) in host RAM (36 KiB/pos, 0 extra VRAM) and restore it afterward so the long prefix survives. */
  int ephem = 0, ephem_gpu = 0;
  uint32_t stash_n = 0;
  void *stash_buf = NULL;
  double stash_ms = 0.0;
  if (cache) {
    while (L < c->kv_n && L < n_prompt && prompt[L] == c->kv_toks[L]) L++;
    if (c->kv_n_imgs || p->n_imgs) L = img_prefix_limit(c->kv_imgs, c->kv_n_imgs, p->imgs, p->n_imgs, L);
    uint32_t best_ck_pos = 0;
    for (uint32_t i = 0; i < c->n_ck; i++)
      if (c->ck[i].pos > best_ck_pos) best_ck_pos = c->ck[i].pos;
    const char *ee = getenv("IE_EPHEMERAL_CACHE");
    const int ephem_on = c->m->arch == ARCH_INKLING2 && !(ee && ee[0] == '0') && b->run && b->kv_io && b->kv_rowb > 0 &&
                         !p->n_imgs;
    const char *eme = getenv("IE_EPHEMERAL_MAX");
    const uint32_t ephem_max = eme && atoi(eme) > 0 ? (uint32_t)atoi(eme) : 2048u;
    const uint32_t ephem_cap = ephem_max > 4096u ? ephem_max : 4096u;
    if (ephem_on && best_ck_pos >= 2048u && L < best_ck_pos / 4u && n_prompt <= ephem_max && n_prompt < best_ck_pos / 2u && p->max_new <= 2048u) {
      uint64_t req_max = (uint64_t)n_prompt + (uint64_t)p->max_new + (uint64_t)spec_room(p->draft) + 16ull;
      stash_n = req_max < (uint64_t)ephem_cap ? (uint32_t)req_max : ephem_cap;
      if (stash_n > c->kv_n) stash_n = c->kv_n;
      if (stash_n > 0u) {
        if (ie_ephem_fast_on() && b->kv_ephem_copy) {
          const double ts = now_ms();
          if (b->kv_ephem_copy(b, 1, stash_n)) {
            stash_ms = now_ms() - ts;
            ephem = 1;
            ephem_gpu = 1;
            st->common = L;
          }
        }
        if (!ephem) {
          stash_buf = malloc((size_t)stash_n * b->kv_rowb);
          if (stash_buf) {
            const double ts = now_ms();
            b->kv_io(b, 1, 0, stash_n, stash_buf);
            stash_ms = now_ms() - ts;
            ephem = 1;
            st->common = L;
          }
        }
      }
    }
    if (!ephem) {
      const uint32_t lim = L < n_prompt - 1 ? L : n_prompt - 1;
      for (uint32_t i = 0; i < c->n_ck; i++)
        if (c->ck[i].pos && c->ck[i].pos <= lim && (use < 0 || c->ck[i].pos > c->ck[use].pos)) use = (int)i;
      if (use >= 0) S = c->ck[use].pos, st->cache_hit = c->ck[use].kind, c->ck[use].used = ++c->tick;
      st->common = L;
      if (c->dc) { /* another conversation: write the one in memory before its checkpoints past L are dropped */
        dp_learn_load(c);
        if (!dp_continues(c, L)) dp_flush(c, "switch", L);
      }
    }
  }
  const int cache_run = cache && !ephem;
  uint64_t deh = 0;
  uint32_t P = 0, kind = 0, has_h = 0, learned = 0;
  const double t_sw = now_ms();
  const uint32_t learn_end = p->prefix_client ? p->sys_end : 0;
  const uint32_t dc_lim = p->n_imgs && p->imgs[0].pos < n_prompt - 1 ? p->imgs[0].pos : n_prompt - 1;
  uint64_t *dc_ch = NULL;
  const int dfound = cache_run && c->dc && dc_lim > S &&
                     dc_best_ch(c->dc, prompt, dc_lim, S, mtp, &deh, &P, &kind, &has_h, learn_end, &learned, &dc_ch);
  if (L > learned && L < learn_end && L < c->kv_n) learned = L;
  const double t_best = now_ms();
  if (dfound) {
    /* the disk cache holds more of this prompt: its rows replace those in the KV cache */
    uint32_t w = 0; /* the checkpoints past L are of other tokens */
    for (uint32_t r = 0; r < c->n_ck; r++)
      if (c->ck[r].pos <= L) c->ck[w++] = c->ck[r];
    c->n_ck = w;
    const int i = ck_slot(c, P), added = c->n_ck > w;
    const int r = dc_load_ch(c, deh, P, prompt, c->ck[i].slot, dc_ch);
    free(dc_ch);
    dc_ch = NULL;
    if (!r) {
      c->ck[i].pos = P, c->ck[i].kind = (int)kind, c->ck[i].used = ++c->tick, c->ck[i].disk = 1, c->ck[i].h = (uint8_t)has_h;
      use = i, S = P, st->cache_hit = GEN_CK_DISK, st->disk_ms = now_ms() - t0;
      if (L < P) L = P;
      fprintf(stderr, "disk cache: continued from %u tokens (%.0f MB) after %.0f ms (the last conversation's checkpoints %.0f ms, "
              "finding this one %.0f ms, reading it %.0f ms)\n", P, (c->dc->snapb + (double)P * c->dc->rowb) / 1e6, st->disk_ms,
              t_sw - t0, t_best - t_sw, now_ms() - t_best);
    } else {
      if (added) c->n_ck--;
      if (r == -2) c->n_ck = 0, c->kv_n = 0, L = 0, S = 0, use = -1, st->cache_hit = -1; /* rows overwritten: start over */
      fprintf(stderr, "disk cache: a file of the checkpoint at %u is missing or damaged (the checkpoint is deleted)\n", P);
      dc_drop(c->dc, deh);
    }
  }
  st->cached = S;
  if (cache_run && L < c->kv_n && L < n_prompt && getenv("IE_SERVE_DEBUG")) { /* where the prompt leaves the cached tokens */
    fprintf(stderr, "cache: the prompt (%u tokens) differs from the cached tokens (%u) at %u:", n_prompt, c->kv_n, L);
    for (uint32_t k = L > 3 ? L - 3 : 0; k < L + 5 && k < c->kv_n; k++) fprintf(stderr, " %u", c->kv_toks[k]);
    fprintf(stderr, " | prompt:");
    for (uint32_t k = L > 3 ? L - 3 : 0; k < L + 5 && k < n_prompt; k++) fprintf(stderr, " %u", prompt[k]);
    fprintf(stderr, "\n");
  }
  uint32_t first, hrow = 0;
  if (use >= 0) b->snap(b, 0, c->ck[use].slot, hbuf, c->ck[use].pos);
  /* this request writes the positions from S on: the checkpoints past L are of other tokens */
  uint32_t mk[GEN_CK_MAX], nm = 0;
  int mkind[GEN_CK_MAX];
  if (cache_run) {
    uint32_t w = 0;
    for (uint32_t r = 0; r < c->n_ck; r++)
      if (c->ck[r].pos <= L) c->ck[w++] = c->ck[r];
    c->n_ck = w;
    kv_put(c, 0, prompt, n_prompt);
    free(c->kv_imgs);
    c->kv_imgs = NULL, c->kv_n_imgs = 0;
    if (p->n_imgs) {
      c->kv_imgs = malloc((size_t)p->n_imgs * sizeof *c->kv_imgs);
      if (!c->kv_imgs) ie_die("gen_run: out of memory");
      for (uint32_t k = 0; k < p->n_imgs; k++) {
        c->kv_imgs[k] = p->imgs[k];
        c->kv_imgs[k].embd = NULL;
      }
      c->kv_n_imgs = p->n_imgs;
    }
    const uint32_t A = L > S ? line_start(c, prompt, L) : L; /* the checkpoint for where the prompt changed */
    uint32_t xm[16];
    const uint32_t nxm = dp_places(c, p, prompt, n_prompt, xm);
    if (learned <= S || learned - S < ck_mark_gap()) learned = 0;
    const uint32_t prefix_min = c->dc ? ck_prefix_min(c->dc->min) : 128u;
    nm = ck_marks(c, S, A > S ? A : L, n_prompt - 1, xm, nxm, p, learned, prefix_min, mk, mkind);
    for (uint32_t k = 0; k < nm; k++) /* the system prompt differed from the last one here: learn the distance */
      if (mkind[k] == GEN_CK_SPLIT && p->sys_end && mk[k] < p->sys_end) dp_learn_add(c, p->sys_end - mk[k]);
  } else if (!ephem) c->n_ck = 0, c->kv_n = 0, free(c->kv_imgs), c->kv_imgs = NULL, c->kv_n_imgs = 0; /* a run without the cache changes all positions */
  defer_ck_ctx dck = {c, p->emit, p->ctx, 0u, hbuf, 0};
  if (b->run) { /* GPU: chunks */
    static int cache_dbg = -1; if (cache_dbg < 0) cache_dbg = getenv("IE_CACHE_DEBUG") != NULL;
    static int host_topk_pf = -1; if (host_topk_pf < 0) host_topk_pf = getenv("IE_HOST_TOPK") != NULL;
    const uint32_t pf_sk = (sp->temp > 0.0f && !cache_dbg && b->topk && sample_k(sp, V) < V && !host_topk_pf) ? sample_k(sp, V) : 0u;
    if (!ephem && b->kv_trim) b->kv_trim(b, n_prompt > S ? n_prompt : S);
    if (b->kv_io && n_prompt) b->kv_io(b, 0, n_prompt, 0, NULL); /* pre-map full prompt KV capacity once across all checkpoint segments */
    if (!S && mtp) b->copy_rows(b, g->mtp_h, 0, -1, 0, 1); /* h(-1) = 0 */
    if (!cache_run) first = prefill_range(b, g, prompt, 0, n_prompt, p->chunk, mtp, 1, pf_sk, &hrow, p->imgs, p->n_imgs, c->m->dim); /* as ie-run */
    else { /* up to each checkpoint, then all but the last token, its checkpoint, then the last token */
      uint32_t from = S;
      for (uint32_t i = 0; i < nm; i++) {
        prefill_range(b, g, prompt, from, mk[i], p->chunk, mtp, 0, 0u, &hrow, p->imgs, p->n_imgs, c->m->dim);
        ck_save(c, mk[i], mkind[i], hbuf);
        from = mk[i];
      }
      const int defer_prompt_ck = c->m->arch == ARCH_INKLING2 && !mtp &&
                                  ie_defer_cksave_mode() >= 1 && n_prompt >= 2u &&
                                  from < n_prompt - 1u && ck_at(c, n_prompt - 1u) < 0;
      if (defer_prompt_ck) {
        /* R38 (H42): fold final token into prefill chunk (-8 ms T=1 pass) and defer GEN_CK_PROMPT post-token-1 */
        first = prefill_range(b, g, prompt, from, n_prompt, p->chunk, mtp, 2, pf_sk, &hrow, p->imgs, p->n_imgs, c->m->dim);
        dck.ck_pos = n_prompt - 1u;
        dck.ck_hbuf = hbuf;
        dck.pending = 1;
      } else {
        if (n_prompt - 1 > from) prefill_range(b, g, prompt, from, n_prompt - 1, p->chunk, mtp, 0, 0u, &hrow, p->imgs, p->n_imgs, c->m->dim);
        if (ck_at(c, n_prompt - 1) < 0) ck_save(c, n_prompt - 1, GEN_CK_PROMPT, hbuf);
        first = prefill_range(b, g, prompt, n_prompt - 1, n_prompt, p->chunk, mtp, 1, pf_sk, &hrow, p->imgs, p->n_imgs, c->m->dim);
      }
    }
    if (cache_dbg) { /* the first token's 5 largest logits (a cached and an uncached run compared) */
      b->read_rows(b, g->logits, hrow, 1, c->logits);
      uint32_t top[5] = {0, 0, 0, 0, 0};
      float tv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
      for (uint32_t v = 0; v < V; v++) {
        const float x = c->logits[v];
        if (!(x > tv[4])) continue;
        uint32_t k = 4;
        for (; k > 0 && x > tv[k - 1]; k--) tv[k] = tv[k - 1], top[k] = top[k - 1];
        tv[k] = x, top[k] = v;
      }
      fprintf(stderr, "cache: first token logits (from %u):", S);
      for (uint32_t k = 0; k < 5u; k++) fprintf(stderr, " %u:%.4f", top[k], tv[k]);
      fprintf(stderr, "\n");
    }
    if (sp->temp > 0.0f) {
      if (gpu_cands(sp, b, g, hrow, 1, V, sp->cv, sp->ci)) first = sample_cands(sp, sp->cv, sp->ci, sample_k(sp, V));
      else {
        b->read_rows(b, g->logits, hrow, 1, c->logits);
        first = sample(sp, c->logits, V);
      }
    }
  } else { /* CPU: one token per step */
    double ms;
    uint32_t mi = 0;
    for (uint32_t pos = S; pos + 1 < n_prompt; pos++) {
      const float *er = p->n_imgs ? img_row_at(p->imgs, p->n_imgs, c->m->dim, pos) : NULL;
      b->ext_rows = er ? &er : NULL;
      b->step(b, prompt[pos], pos, NULL, &ms);
      b->ext_rows = NULL;
      if (mi < nm && pos + 1 == mk[mi]) {
        ck_save(c, mk[mi], mkind[mi], -1);
        mi++;
      }
    }
    if (cache && ck_at(c, n_prompt - 1) < 0) ck_save(c, n_prompt - 1, GEN_CK_PROMPT, -1);
    const float *er_last = p->n_imgs ? img_row_at(p->imgs, p->n_imgs, c->m->dim, n_prompt - 1) : NULL;
    b->ext_rows = er_last ? &er_last : NULL;
    first = b->step(b, prompt[n_prompt - 1], n_prompt - 1, sp->temp > 0.0f ? c->logits : NULL, &ms);
    b->ext_rows = NULL;
    if (sp->temp > 0.0f) first = sample(sp, c->logits, V);
  }
  st->prefill_ms = now_ms() - t0;

  if (p->draft) { /* MTP: the same loop as ie-run --draft */
    /* Emit Token 1 immediately before psam_sync_prompt, ds_set_shortlist, and out[] malloc/memcpy
     * to remove 10-30 ms of host setup from TTFT. */
    const int stop0 = dck.pending ? defer_ck_emit(&dck, &first, 1u)
                                  : (p->emit ? p->emit(p->ctx, &first, 1u) : 0);
    if (stop0 || p->max_new <= 1u) {
      commit_output_token(sp, first);
      st->n_out = 1u;
      st->dry_hits = sp->dry_hits;
      st->reasoning_limited = sp->reasoning_limited;
      if (ephem) {
        uint32_t max_w = n_prompt + spec_room(p->draft) + 2u;
        if (max_w <= stash_n) {
          const double tr = now_ms();
          if (ephem_gpu && b->kv_ephem_copy) b->kv_ephem_copy(b, 0, stash_n);
          else b->kv_io(b, 0, 0, stash_n, stash_buf);
          fprintf(stderr, "cache: ephemeral side request (%u+%u tok) preserved %u-token prefix (%u ckpts, %u rows in %.1f ms%s)\n",
                  n_prompt, st->n_out, c->kv_n, c->n_ck, stash_n, stash_ms + (now_ms() - tr),
                  ephem_gpu ? ", gpu-stash" : "");
        } else {
          c->n_ck = 0, c->kv_n = 0;
          if (b->kv_trim) b->kv_trim(b, c->kv_n);
        }
        free(stash_buf);
        st->n_ck = c->n_ck;
        return;
      }
      dp_save_prefixes(c, p->prefix_client, mk, mkind, nm, learned);
      st->n_ck = c->n_ck;
      return;
    }
    const uint32_t total = n_prompt + p->max_new;
    uint32_t *out = malloc((size_t)total * 4);
    if (!out) ie_die("gen_run: out of memory");
    memcpy(out, prompt, (size_t)n_prompt * 4);
    /* R71 (H29): Persistent 2-tier 256K prompt-suffix SAM (promoted default 1; <= 21.75 MiB RAM, 0 B VRAM) */
    static int g_psam_env = -1;
    if (g_psam_env < 0) {
      const char *pse = getenv("IE_SAM_PERSIST");
      g_psam_env = !(pse && pse[0] == '0');
    }
    if (g_psam_env && c->m->arch == ARCH_INKLING2 && !ephem) {
      if (!c->sam_p) c->sam_p = psam_create();
      if (c->sam_p) {
        const double ts_sam = now_ms();
        psam_sync_prompt(c->sam_p, prompt, n_prompt, L);
        if (getenv("IE_SAM_DEBUG"))
          fprintf(stderr, "sam_persist: synced %u prompt tokens (common=%u) in %.3f ms\n",
                  n_prompt, L, now_ms() - ts_sam);
        g_sam_p_cur = c->sam_p;
      }
    }
    uint32_t done = 0, hr = 0;
    g_spec_first_emitted = 1;
    const uint32_t n = spec_generate(b, c->m, g, out, n_prompt, total, p->draft, -1, 0, first, hrow, sp, V, &st->gen_ms,
                                     &st->steps, &st->acc, p->pmin, &st->drafted,
                                     p->emit, p->ctx,
                                     p->stops, p->n_stops, &done, &hr);
    g_sam_p_cur = NULL;
    if (dck.pending) {
      dck.pending = 0;
      ck_save(c, dck.ck_pos, GEN_CK_PROMPT, dck.ck_hbuf);
    }
    st->n_out = n - n_prompt;
    st->dry_hits = sp->dry_hits;
    st->reasoning_limited = sp->reasoning_limited;
    if (ephem) {
      uint32_t max_w = (done > n_prompt ? done : n_prompt) + spec_room(p->draft) + 2u;
      if (max_w <= stash_n) {
        const double tr = now_ms();
        if (ephem_gpu && b->kv_ephem_copy) b->kv_ephem_copy(b, 0, stash_n);
        else b->kv_io(b, 0, 0, stash_n, stash_buf);
        fprintf(stderr, "cache: ephemeral side request (%u+%u tok) preserved %u-token prefix (%u ckpts, %u rows in %.1f ms%s)\n",
                n_prompt, st->n_out, c->kv_n, c->n_ck, stash_n, stash_ms + (now_ms() - tr),
                ephem_gpu ? ", gpu-stash" : "");
      } else {
        c->n_ck = 0, c->kv_n = 0;
        if (done > n_prompt) {
          if (mtp) b->copy_rows(b, g->mtp_h, 0, g->h_out, hr, 1);
          kv_put(c, 0, out, done);
          ck_save(c, done, GEN_CK_ANSWER, hbuf);
        }
        if (b->kv_trim) b->kv_trim(b, c->kv_n);
      }
      free(stash_buf);
      st->n_ck = c->n_ck;
      free(out);
      return;
    }
    if (cache_run && done > n_prompt) { /* a checkpoint after the prompt and the answer tokens that were run */
      if (mtp) b->copy_rows(b, g->mtp_h, 0, g->h_out, hr, 1); /* the MTP h input of the next position */
      kv_put(c, n_prompt, out + n_prompt, done - n_prompt);
      ck_save(c, done, GEN_CK_ANSWER, hbuf);
    }
    dp_save_prefixes(c, p->prefix_client, mk, mkind, nm, learned);
    st->n_ck = c->n_ck;
    free(out);
    return;
  }

  /* one token per step, as the ie-run loop */
  const double t1 = now_ms();
  uint32_t tok = first, pos = n_prompt, *ov = cache_run ? malloc((size_t)p->max_new * 4) : NULL;
  if (ov) ov[0] = first;
  st->n_out = 1;
  commit_output_token(sp, first);
  const int stop0 = p->emit ? p->emit(p->ctx, &tok, 1) : 0;
  if (dck.pending) {
    dck.pending = 0;
    ck_save(c, dck.ck_pos, GEN_CK_PROMPT, dck.ck_hbuf);
  }
  if (!stop0) {
    static int host_topk_step = -1;
    if (host_topk_step < 0) host_topk_step = getenv("IE_HOST_TOPK") != NULL;
    for (; st->n_out < p->max_new; st->n_out++, pos++) {
      const int gk = sp->temp > 0.0f && b->topk && sample_k(sp, V) <= 64u && !host_topk_step;
      uint32_t next = b->step(b, tok, pos, (sp->temp > 0.0f && !gk) ? c->logits : NULL, NULL);
      if (reasoning_exhausted(sp)) next = sp->reasoning_end_plus_one - 1u;
      else if (sp->temp > 0.0f) {
        if (gk && gpu_cands(sp, b, g, 0, 1, V, sp->cv, sp->ci)) next = sample_cands(sp, sp->cv, sp->ci, sample_k(sp, V));
        else {
          if (gk) b->read_rows(b, g->logits, 0, 1, c->logits);
          next = sample(sp, c->logits, V);
        }
      }
      tok = next;
      commit_output_token(sp, tok);
      if (ov) ov[st->n_out] = tok;
      if (p->emit(p->ctx, &tok, 1)) { st->n_out++; break; }
    }
  }
  st->gen_ms = now_ms() - t1;
  st->dry_hits = sp->dry_hits;
  st->reasoning_limited = sp->reasoning_limited;
  if (ephem) {
    uint32_t max_w = n_prompt + st->n_out + 2u;
    if (max_w <= stash_n) {
      const double tr = now_ms();
      if (ephem_gpu && b->kv_ephem_copy) b->kv_ephem_copy(b, 0, stash_n);
      else b->kv_io(b, 0, 0, stash_n, stash_buf);
      fprintf(stderr, "cache: ephemeral side request (%u+%u tok) preserved %u-token prefix (%u ckpts, %u rows in %.1f ms%s)\n",
              n_prompt, st->n_out, c->kv_n, c->n_ck, stash_n, stash_ms + (now_ms() - tr),
              ephem_gpu ? ", gpu-stash" : "");
    } else {
      c->n_ck = 0, c->kv_n = 0;
    }
    free(stash_buf);
    st->n_ck = c->n_ck;
    free(ov);
    return;
  }
  /* a checkpoint after the answer: the last token given out was not run; all before it were */
  if (ov && st->n_out > 1) {
    kv_put(c, n_prompt, ov, st->n_out - 1);
    ck_save(c, n_prompt + st->n_out - 1, GEN_CK_ANSWER, hbuf);
  }
  dp_save_prefixes(c, p->prefix_client, mk, mkind, nm, learned);
  st->n_ck = c->n_ck;
  free(ov);
}
