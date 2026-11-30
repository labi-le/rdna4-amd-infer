static void gpu_snap(backend *bk, int save, int k, int hbuf, uint32_t pos) {
  gpu_backend *b = (gpu_backend *)bk;
  gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  const model *m = b->m;
  const graph *g = b->g;
  const size_t per = (size_t)m->n_vh * m->sd * m->sd * 4, rbytes = (size_t)m->n_rec * GDN_RING * m->conv_dim * 4;
  const size_t hb = hbuf >= 0 ? g->bufs[hbuf].stride : 0;
  if (!b->snap_ring[k]) {
    if (!save) ie_die("gpu_snap: no snapshot %d to restore", k);
    snap_alloc(b, k);
  }
  size_t nr = 0;
  for (uint32_t i = 0; i < m->n_kvl; i++)
    if (g->kv_len[i] < g->n_ctx) nr += snap_swa_rows(m, g, i);
  const size_t ds_bytes = ds_snap_bytes(b);
  if (!save && snap_skip_on() && b->live_snap == k && (hbuf < 0 || b->live_hbuf == hbuf) &&
      ((!nr && !b->sc_ring_bytes && !ds_bytes) || (m->arch == ARCH_INKLING2 && b->live_snap_pos == pos))) {
    static int poison_chk = -1;
    if (poison_chk < 0) poison_chk = (getenv("IE_SNAP_POISON_SWA") && getenv("IE_SNAP_POISON_SWA")[0] == '1');
    if (!poison_chk) {
      b->lazy_mask = 0;
      b->lazy_rec = NULL;
      b->rec_n = 0;
      return;
    }
  }
  if (save) gpu_flush_gdn_replay(b);
  else {
    b->lazy_mask = 0;
    b->lazy_rec = NULL;
    b->rec_n = 0;
    b->ds.frnn_prev_valid = 0;
  }
  snap_pipe pp = {0};
  pp.on = snap_host() && b->snap_pin && snap_pipe_enabled();
  if (pp.on) HIP(H.StreamSynchronize(cur_stream));
  float *snap_ring = b->snap_ring[k], *snap_st = b->snap_st[k];
  char *snap_h = b->snap_h[k];
  if (b->ns == 1u && m->n_rec) {
    snap_copy_pipe(b, save ? (void *)snap_st : (void *)b->st, save ? (void *)b->st : (void *)snap_st, (size_t)m->n_rec * per, save, &pp);
  } else {
    for (uint32_t l = 0; l < m->n_rec; l++) {
      char *live = (char *)b->st + ((size_t)l * b->ns + b->slot) * per, *keep = (char *)snap_st + (size_t)l * per;
      snap_copy_pipe(b, save ? keep : live, save ? live : keep, per, save, &pp);
    }
  }
  if (rbytes) snap_copy_pipe(b, save ? (void *)snap_ring : (void *)b->ring, save ? (void *)b->ring : (void *)snap_ring, rbytes, save, &pp);
  if (b->sc_ring_bytes) snap_copy_pipe(b, save ? (void *)b->snap_sc[k] : (void *)b->sc_ring, save ? (void *)b->sc_ring : (void *)b->snap_sc[k], b->sc_ring_bytes, save, &pp);
  if (hb) {
    char *row = b->arena + g->bufs[hbuf].off;
    snap_copy_pipe(b, save ? snap_h : row, save ? row : snap_h, hb, save, &pp);
  }
  /* a ring slot is reused by a later position: keep the live window (or full ring when IE_SNAP_COMPACT_SWA=0) */
  const size_t kvb = b->kvrowb;
  if (nr && !b->snap_kv[k]) {
    if (snap_host()) {
      b->snap_kv[k] = malloc(2u * nr * kvb);
      if (!b->snap_kv[k]) ie_die("out of memory (prompt cache KV ring snapshot)");
    } else {
      HIP(H.Malloc((void **)&b->snap_kv[k], 2u * nr * kvb));
    }
  }
  if (ds_bytes && !b->snap_dskv[k]) {
    if (snap_host()) {
      b->snap_dskv[k] = malloc(ds_bytes);
      if (!b->snap_dskv[k]) ie_die("out of memory (dspark KV ring snapshot)");
    } else {
      HIP(H.Malloc((void **)&b->snap_dskv[k], ds_bytes));
    }
  }
  int used_frnn_prev = 0;
  if (save && m->arch == ARCH_INKLING2 && pp.on && !b->prof && !tr_f && !tr_gpu && snap_async_on() && (nr || ds_bytes)) {
    u32 min_slack = UINT32_MAX;
    for (uint32_t i = 0; i < m->n_kvl; i++) {
      if (g->kv_len[i] >= g->n_ctx) continue;
      const u32 len = g->kv_len[i], w = snap_swa_rows(m, g, i);
      const u32 sl = len > w ? len - w : 0u;
      if (sl < min_slack) min_slack = sl;
    }
    if (ds_bytes) {
      for (u32 il = 0; il < m->ds->n_layer; il++) {
        if (!ds_is_ring(b, il)) continue;
        const u32 len = b->ds.kv_cap[il], w = ds_snap_rows(b, il);
        const u32 sl = len > w ? len - w : 0u;
        if (sl < min_slack) min_slack = sl;
      }
    }
    if (min_slack >= 512u && min_slack != UINT32_MAX) {
      /* Copy wrap-sensitive frnn (9.2 KB) synchronously into its exact tail offset, flush sc_ring+frnn (< 0.5 ms),
       * then offload the 44 SWA KV rings (176.8 MB) to the background thread on b->snap_cs! */
      if (ds_bytes) {
        const size_t fb = (size_t)m->ds->dim * 4u;
        char *frnn_dst = b->snap_dskv[k] + (ds_bytes - fb);
        used_frnn_prev = b->ds.frnn_prev && b->ds.frnn_prev_valid && b->ds.frnn_prev_pos == pos;
        void *frnn_src = used_frnn_prev ? (void *)b->ds.frnn_prev : (void *)b->ds.frnn;
        snap_copy_pipe(b, (void *)frnn_dst, frnn_src, fb, 1, &pp);
        if (used_frnn_prev) b->ds.frnn_prev_valid = 0;
      }
      snap_pipe_flush(b, &pp, 1);
      if (!used_frnn_prev) {
        b->live_snap = k;
        b->live_snap_pos = pos;
        b->live_hbuf = hbuf;
      } else {
        b->live_snap = -1;
        b->live_hbuf = -1;
      }
      if (snap_async_launch(b, k, pos, nr, ds_bytes, min_slack - 64u)) return;
      /* Thread creation failed (rare): fall through to synchronous ring copy below */
    }
  }
  if (nr) {
    char *sp = b->snap_kv[k];
    for (uint32_t i = 0; i < m->n_kvl; i++) {
      if (g->kv_len[i] >= g->n_ctx) continue;
      const u32 len = g->kv_len[i], w = snap_swa_rows(m, g, i);
      const size_t wn = (size_t)w * kvb;
      char *kp = kv_ptr(b, 0, i, 0), *vp = kv_ptr(b, 1, i, 0);
      snap_ring_slice(b, sp, kp, kvb, len, w, pos, save, &pp);
      sp += wn;
      snap_ring_slice(b, sp, vp, kvb, len, w, pos, save, &pp);
      sp += wn;
    }
  }
  if (ds_bytes) {
    char *sp = b->snap_dskv[k];
    for (u32 il = 0; il < m->ds->n_layer; il++) {
      if (!ds_is_ring(b, il)) continue;
      const u32 len = b->ds.kv_cap[il], w = ds_snap_rows(b, il);
      const size_t wn = (size_t)w * b->ds.kv_rowb;
      snap_ring_slice(b, sp, (char *)b->ds.kc[il], b->ds.kv_rowb, len, w, pos, save, &pp);
      sp += wn;
      snap_ring_slice(b, sp, (char *)b->ds.vc[il], b->ds.kv_rowb, len, w, pos, save, &pp);
      sp += wn;
    }
    const size_t fb = (size_t)m->ds->dim * 4u;
    used_frnn_prev = save && b->ds.frnn_prev && b->ds.frnn_prev_valid && b->ds.frnn_prev_pos == pos;
    void *frnn_src = used_frnn_prev ? (void *)b->ds.frnn_prev : (void *)b->ds.frnn;
    snap_copy_pipe(b, save ? (void *)sp : (void *)b->ds.frnn, save ? frnn_src : (void *)sp, fb, save, &pp);
    if (!save || used_frnn_prev) b->ds.frnn_prev_valid = 0;
  }
  snap_pipe_flush(b, &pp, save);
  if ((!nr && !ds_bytes) || (m->arch == ARCH_INKLING2 && !used_frnn_prev)) {
    b->live_snap = k;
    b->live_snap_pos = pos;
    b->live_hbuf = hbuf;
  } else if (used_frnn_prev) {
    b->live_snap = -1;
    b->live_hbuf = -1;
  }
}
/* backend.snap_io / kv_io (the disk prompt cache): snapshot k is the linear attention states, the conv ring slots a run
 * from position pos reads (the conv of token pos looks back at the inputs of positions pos - 3 .. pos - 1, d_conv - 1
 * of them: ie_gdn reads the ring only there, before the launch's own tokens, and every later position is read after its
 * slot is written, also after a verify run's rollback) and an h row. The other slots read as zero after a restore.
 * inkling2 adds what gpu_snap keeps besides: its short-conv ring (sc_ring, every visit's last 4 inputs, indexed by
 * pos & 3), the compact (or full) K/V rings of its sliding window visits, and (when DSpark is loaded) DSpark's SWA KV rings + frnn.
 * kv_io then moves the full-length layers (including DSpark's global layers). Other models with rings (flint) are off. */
static size_t gpu_snap_io(backend *bk, int k, int out, void *buf, uint32_t pos) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!out || !snap_host()) gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  const model *m = b->m;
  const graph *g = b->g;
  size_t nr = 0; /* ring rows (sliding window layers), as gpu_snap counts them */
  for (uint32_t i = 0; i < m->n_kvl; i++)
    if (g->kv_len[i] < g->n_ctx) nr += snap_swa_rows(m, g, i);
  if (nr && m->arch != ARCH_INKLING2) return SIZE_MAX;
  const uint32_t rs = m->d_conv - 1u; /* ring slots kept per layer */
  const size_t per = (size_t)m->n_vh * m->sd * m->sd * 4, rowb = (size_t)m->conv_dim * 4, rall = (size_t)m->n_rec * GDN_RING * rowb;
  const size_t ds_bytes = ds_snap_bytes(b);
  const size_t part[6] = {(size_t)m->n_rec * per, (size_t)m->n_rec * rs * rowb, g->bufs[g->h_out].stride + 4,
                          m->arch == ARCH_INKLING2 ? b->sc_ring_bytes : 0, 2u * nr * b->kvrowb, ds_bytes};
  const size_t total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5];
  if (!buf) return total;
  if (!b->snap_ring[k]) {
    if (out) ie_die("gpu_snap_io: no snapshot %d to write out", k);
    snap_alloc(b, k);
  }
  const int host = snap_host();
  if (part[4] && !b->snap_kv[k]) { /* gpu_snap allocates the same size at its first save */
    if (out) ie_die("gpu_snap_io: snapshot %d has no KV rings to write out", k);
    if (host) {
      b->snap_kv[k] = malloc(part[4]);
      if (!b->snap_kv[k]) ie_die("out of memory (prompt cache KV ring snapshot)");
    } else {
      HIP(H.Malloc((void **)&b->snap_kv[k], part[4]));
    }
  }
  if (part[5] && !b->snap_dskv[k]) {
    if (out) ie_die("gpu_snap_io: snapshot %d has no DSpark rings to write out", k);
    if (host) {
      b->snap_dskv[k] = malloc(part[5]);
      if (!b->snap_dskv[k]) ie_die("out of memory (dspark KV ring snapshot)");
    } else {
      HIP(H.Malloc((void **)&b->snap_dskv[k], part[5]));
    }
  }
  if (!out && b->live_snap == k) b->live_snap = -1, b->live_hbuf = -1;
  void *mine[6] = {b->snap_st[k], b->snap_ring[k], b->snap_h[k], b->snap_sc[k], b->snap_kv[k], b->snap_dskv[k]};
  char *p = buf;
  for (int i = 0; i < 6; p += part[i++]) {
    if (!part[i] || i == 1) continue;
    if (host) memcpy(out ? (void *)p : mine[i], out ? mine[i] : (void *)p, part[i]);
    else HIP(H.Memcpy(out ? (void *)p : mine[i], out ? mine[i] : (void *)p, part[i], out ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice));
  }
  if (part[1]) {
    char *ring = mine[1], *q = buf;
    q += part[0];
    if (!out) { /* slots not in the file: zero */
      if (host) memset(ring, 0, rall);
      else HIP(H.Memset(ring, 0, rall));
    }
    for (uint32_t l = 0; l < m->n_rec; l++)
      for (uint32_t j = 0; j < rs; j++, q += rowb) {
        char *slot = ring + ((size_t)l * GDN_RING + ((pos + GDN_RING - rs + j) & (GDN_RING - 1u))) * rowb;
        if (host) memcpy(out ? (void *)q : (void *)slot, out ? (void *)slot : (void *)q, rowb);
        else HIP(H.Memcpy(out ? (void *)q : (void *)slot, out ? (void *)slot : (void *)q, rowb, out ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice));
      }
  }
  return total;
}
/* pinned host memory for the disk cache's buffers (NULL if the driver refuses) */
static void *gpu_host_alloc(backend *bk, size_t n) {
  (void)bk;
  void *p = NULL;
  if (H.HostMalloc(&p, n, 0) != 0 || !p) return NULL;
  if ((uintptr_t)p & 4095u) {
    H.HostFree(p);
    return NULL;
  }
  return p;
}
static void gpu_host_free(backend *bk, void *p) {
  (void)bk;
  if (p) H.HostFree(p);
}
static void gpu_kv_io(backend *bk, int out, uint32_t p0, uint32_t n, void *buf) {
  gpu_backend *b = (gpu_backend *)bk;
  gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  if (!n) {
    if (!out && !buf && p0) {
      kv_ensure(b, p0);
      if (b->ds.ready) ds_kv_ensure(b, p0);
    }
    return;
  }
  if (!out) {
    b->live_snap = -1;
    kv_ensure(b, p0 + n);
    if (b->ds.ready) ds_kv_ensure(b, p0 + n);
  }
  const int async_io = snap_pipe_enabled();
  if (async_io) {
    snap_stream_ensure(b);
    HIP(H.StreamSynchronize(cur_stream));
  }
  const int kind = out ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
  const size_t len = (size_t)n * b->kv_glob_rowb;
  char *p = buf;
  for (uint32_t i = 0; i < b->m->n_kvl; i++) {
    if (b->g->kv_len[i] < b->g->n_ctx) continue; /* a ring (sliding window): in the snapshot, gpu_snap_io */
    for (int v = 0; v < 2; v++, p += len) {
      char *rows = kv_ptr(b, v, i, p0);
      if (async_io) HIP(H.MemcpyAsync(out ? (void *)p : rows, out ? (void *)rows : (void *)p, len, kind, b->snap_cs));
      else HIP(H.Memcpy(out ? (void *)p : rows, out ? (void *)rows : (void *)p, len, kind));
    }
  }
  if (b->ds.ready && b->m->ds) {
    const size_t dlen = (size_t)n * b->ds.kv_rowb;
    for (u32 il = 0; il < b->m->ds->n_layer; il++) {
      if (ds_is_ring(b, il)) continue;
      for (int v = 0; v < 2; v++, p += dlen) {
        char *rows = (char *)(v ? b->ds.vc[il] : b->ds.kc[il]) + (size_t)p0 * b->ds.kv_rowb;
        if (async_io) HIP(H.MemcpyAsync(out ? (void *)p : rows, out ? (void *)rows : (void *)p, dlen, kind, b->snap_cs));
        else HIP(H.Memcpy(out ? (void *)p : rows, out ? (void *)rows : (void *)p, dlen, kind));
      }
    }
  }
  if (async_io) HIP(H.StreamSynchronize(b->snap_cs));
}

/* Wave 15 (R78-R80): async/pipelined KV I/O, GPU byte-plane unshuffler, and fast pinned ephemeral stash. */
static void gpu_kv_io_sync(backend *bk) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!b->kv_async_active && !b->kv_h2d_piped) return;
  if (b->snap_cs) HIP(H.StreamSynchronize(b->snap_cs));
  memset(b->kv_h2d_ev_valid, 0, sizeof(b->kv_h2d_ev_valid));
  b->kv_h2d_piped = 0;
  b->kv_async_active = 0;
}

static void gpu_kv_io_async(backend *bk, int out, uint32_t p0, uint32_t n, void *buf, int layer_pipe) {
  gpu_backend *b = (gpu_backend *)bk;
  ds_ctx_drain(b);
  snap_async_join(b);
  if (!n) {
    if (!out && !buf && p0) {
      kv_ensure(b, p0);
      if (b->ds.ready) ds_kv_ensure(b, p0);
    }
    return;
  }
  if (!out) {
    b->live_snap = -1;
    kv_ensure(b, p0 + n);
    if (b->ds.ready) ds_kv_ensure(b, p0 + n);
  }
  snap_stream_ensure(b);
  if (!b->kv_async_active) HIP(H.StreamSynchronize(cur_stream));
  const int kind = out ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
  const int use_pipe = (!out && layer_pipe != 0);
  const size_t len = (size_t)n * b->kv_glob_rowb;
  char *p = (char *)buf;
  for (uint32_t i = 0; i < b->m->n_kvl; i++) {
    if (b->g->kv_len[i] < b->g->n_ctx) continue;
    for (int v = 0; v < 2; v++, p += len) {
      char *rows = kv_ptr(b, v, i, p0);
      HIP(H.MemcpyAsync(out ? (void *)p : rows, out ? (void *)rows : (void *)p, len, kind, b->snap_cs));
    }
    if (use_pipe && i < 64u) {
      if (!b->kv_h2d_ev[i]) HIP(ie_event_create_notiming(&b->kv_h2d_ev[i]));
      HIP(H.EventRecord(b->kv_h2d_ev[i], b->snap_cs));
      b->kv_h2d_ev_valid[i] = 1u;
    }
  }
  if (b->ds.ready && b->m->ds) {
    const size_t dlen = (size_t)n * b->ds.kv_rowb;
    for (u32 il = 0; il < b->m->ds->n_layer; il++) {
      if (ds_is_ring(b, il)) continue;
      for (int v = 0; v < 2; v++, p += dlen) {
        char *rows = (char *)(v ? b->ds.vc[il] : b->ds.kc[il]) + (size_t)p0 * b->ds.kv_rowb;
        HIP(H.MemcpyAsync(out ? (void *)p : rows, out ? (void *)rows : (void *)p, dlen, kind, b->snap_cs));
      }
    }
  }
  b->kv_async_active = 1;
  if (use_pipe) b->kv_h2d_piped = 1;
}

static void kv_unshuf_f16_slice(gpu_backend *b, const char *src, char *dst, size_t len) {
  const size_t n_elems = len / 2u;
  if (!n_elems) return;
  if (len <= b->dc_stage_bytes) {
    HIP(H.MemcpyAsync(b->dc_stage_dev, src, len, hipMemcpyHostToDevice, b->snap_cs));
    void *lo_p = b->dc_stage_dev;
    void *hi_p = (char *)b->dc_stage_dev + n_elems;
    void *dst_p = dst;
    unsigned long long ne_u = (unsigned long long)n_elems;
    const u32 gx = (u32)((ne_u + 2047ull) >> 11u);
    void *ua[] = {&lo_p, &hi_p, &dst_p, &ne_u};
    hip_launch_raw(b, K_INK_DCACHE_UNSHUF_F16_R16, gx, 1u, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ua);
    return;
  }
  const size_t max_el = b->dc_stage_bytes / 2u;
  for (size_t e0 = 0u; e0 < n_elems; e0 += max_el) {
    const size_t m_el = (n_elems - e0 < max_el) ? (n_elems - e0) : max_el;
    void *lo_p = b->dc_stage_dev;
    void *hi_p = (char *)b->dc_stage_dev + m_el;
    void *dst_p = dst + e0 * 2u;
    HIP(H.MemcpyAsync(lo_p, src + e0, m_el, hipMemcpyHostToDevice, b->snap_cs));
    HIP(H.MemcpyAsync(hi_p, src + n_elems + e0, m_el, hipMemcpyHostToDevice, b->snap_cs));
    unsigned long long ne_u = (unsigned long long)m_el;
    const u32 gx = (u32)((ne_u + 2047ull) >> 11u);
    void *ua[] = {&lo_p, &hi_p, &dst_p, &ne_u};
    hip_launch_raw(b, K_INK_DCACHE_UNSHUF_F16_R16, gx, 1u, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ua);
  }
}

static void kv_unshuf_q4_slice(gpu_backend *b, const char *src, char *dst, size_t len, uint32_t fmt) {
  const size_t n_rec = len / 72u; /* 72 B/head record: 64 B nibbles + 8 B (4x f16) scales */
  if (!n_rec) return;
  const int split_scl = (fmt == 1u);
  if (len <= b->dc_stage_bytes) {
    HIP(H.MemcpyAsync(b->dc_stage_dev, src, len, hipMemcpyHostToDevice, b->snap_cs));
    void *nib_p = b->dc_stage_dev;
    void *slo_p = (char *)b->dc_stage_dev + n_rec * 64u;
    void *shi_p = split_scl ? ((char *)b->dc_stage_dev + n_rec * 68u) : NULL;
    void *dst_p = dst;
    unsigned long long nr_u = (unsigned long long)n_rec;
    const u32 gx = (u32)((nr_u + 63ull) >> 6u);
    void *ua[] = {&nib_p, &slo_p, &shi_p, &dst_p, &nr_u};
    hip_launch_raw(b, K_INK_DCACHE_UNSHUF_Q4_R16, gx, 1u, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ua);
    return;
  }
  const size_t max_rec = b->dc_stage_bytes / 72u;
  for (size_t r0 = 0u; r0 < n_rec; r0 += max_rec) {
    const size_t m_rec = (n_rec - r0 < max_rec) ? (n_rec - r0) : max_rec;
    void *nib_p = b->dc_stage_dev;
    void *slo_p = (char *)b->dc_stage_dev + m_rec * 64u;
    void *shi_p = split_scl ? ((char *)b->dc_stage_dev + m_rec * 68u) : NULL;
    void *dst_p = dst + r0 * 72u;
    HIP(H.MemcpyAsync(nib_p, src + r0 * 64u, m_rec * 64u, hipMemcpyHostToDevice, b->snap_cs));
    if (split_scl) {
      HIP(H.MemcpyAsync(slo_p, src + n_rec * 64u + r0 * 4u, m_rec * 4u, hipMemcpyHostToDevice, b->snap_cs));
      HIP(H.MemcpyAsync(shi_p, src + n_rec * 68u + r0 * 4u, m_rec * 4u, hipMemcpyHostToDevice, b->snap_cs));
    } else {
      HIP(H.MemcpyAsync(slo_p, src + n_rec * 64u + r0 * 8u, m_rec * 8u, hipMemcpyHostToDevice, b->snap_cs));
    }
    unsigned long long nr_u = (unsigned long long)m_rec;
    const u32 gx = (u32)((nr_u + 63ull) >> 6u);
    void *ua[] = {&nib_p, &slo_p, &shi_p, &dst_p, &nr_u};
    hip_launch_raw(b, K_INK_DCACHE_UNSHUF_Q4_R16, gx, 1u, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ua);
  }
}

static int gpu_kv_io_unshuf(backend *bk, uint32_t p0, uint32_t n, const void *buf, uint32_t fmt, int async_pipe) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!n || !buf) return 0;
  int has_ds_glob = 0;
  if (b->ds.ready && b->m->ds) {
    for (u32 il = 0u; il < b->m->ds->n_layer; il++)
      if (!ds_is_ring(b, il)) { has_ds_glob = 1; break; }
  }
  if (fmt == 1u || fmt == 2u) {
    if (b->ink_glob_kv_mode != 2 || b->kv_glob_rowb != 576u || !b->k[K_INK_DCACHE_UNSHUF_Q4_R16]) return 0;
    if (has_ds_glob && (!b->k[K_INK_DCACHE_UNSHUF_F16_R16] || (b->ds.kv_rowb & 1u) != 0u)) return 0;
  } else if (fmt == 0u) {
    if (b->ink_glob_kv_mode != 0 || (b->kv_glob_rowb & 1u) != 0u || !b->k[K_INK_DCACHE_UNSHUF_F16_R16]) return 0;
    if (has_ds_glob && (b->ds.kv_rowb & 1u) != 0u) return 0;
  } else {
    return 0;
  }
  ds_ctx_drain(b);
  snap_async_join(b);
  b->live_snap = -1;
  kv_ensure(b, p0 + n);
  if (b->ds.ready) ds_kv_ensure(b, p0 + n);
  snap_stream_ensure(b);
  if (!b->kv_async_active) HIP(H.StreamSynchronize(cur_stream));
  const size_t len = (size_t)n * b->kv_glob_rowb;
  const size_t dlen = has_ds_glob ? ((size_t)n * b->ds.kv_rowb) : 0u;
  const size_t need_st = len > dlen ? len : dlen;
  const size_t cap_max = 16u << 20;
  const size_t want_st = need_st < cap_max ? need_st : cap_max;
  if (want_st > b->dc_stage_bytes) {
    if (b->dc_stage_dev) {
      HIP(H.StreamSynchronize(b->snap_cs));
      H.Free(b->dc_stage_dev);
      b->dc_stage_dev = NULL;
      b->dc_stage_bytes = 0u;
    }
    if (H.Malloc(&b->dc_stage_dev, want_st) != 0 || !b->dc_stage_dev) return 0;
    b->dc_stage_bytes = want_st;
  }
  const char *p = (const char *)buf;
  for (uint32_t i = 0u; i < b->m->n_kvl; i++) {
    if (b->g->kv_len[i] < b->g->n_ctx) continue;
    for (int v = 0; v < 2; v++, p += len) {
      char *rows = kv_ptr(b, v, i, p0);
      if (fmt == 0u) kv_unshuf_f16_slice(b, p, rows, len);
      else kv_unshuf_q4_slice(b, p, rows, len, fmt);
    }
    if (async_pipe && i < 64u) {
      if (!b->kv_h2d_ev[i]) HIP(ie_event_create_notiming(&b->kv_h2d_ev[i]));
      HIP(H.EventRecord(b->kv_h2d_ev[i], b->snap_cs));
      b->kv_h2d_ev_valid[i] = 1u;
    }
  }
  if (has_ds_glob) {
    for (u32 il = 0u; il < b->m->ds->n_layer; il++) {
      if (ds_is_ring(b, il)) continue;
      for (int v = 0; v < 2; v++, p += dlen) {
        char *rows = (char *)(v ? b->ds.vc[il] : b->ds.kc[il]) + (size_t)p0 * b->ds.kv_rowb;
        kv_unshuf_f16_slice(b, p, rows, dlen);
      }
    }
  }
  if (async_pipe) {
    b->kv_async_active = 1;
    b->kv_h2d_piped = 1;
  } else {
    HIP(H.StreamSynchronize(b->snap_cs));
    memset(b->kv_h2d_ev_valid, 0, sizeof(b->kv_h2d_ev_valid));
    b->kv_h2d_piped = 0;
    b->kv_async_active = 0;
  }
  return 1;
}

static void tree_alloc(gpu_backend *b);

static int gpu_kv_ephem_copy(backend *bk, int save, uint32_t pos) {
  gpu_backend *b = (gpu_backend *)bk;
  if (!ink_ephem_fast_want()) return 0;
  if (!pos) {
    if (save) { b->ephem_pos_saved = 0u; return 1; }
    return (b->ephem_pos_saved == 0u) ? 1 : 0;
  }
  gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  const size_t len = (size_t)pos * b->kv_glob_rowb;
  const size_t dlen = (b->ds.ready && b->m->ds) ? ((size_t)pos * b->ds.kv_rowb) : 0u;
  size_t tot = 0u, max_sl = 0u;
  u32 n_ops = 0u;
  for (uint32_t i = 0u; i < b->m->n_kvl; i++) {
    if (b->g->kv_len[i] < b->g->n_ctx) continue;
    tot += 2u * len;
    n_ops += 2u;
    if (len > max_sl) max_sl = len;
  }
  if (b->ds.ready && b->m->ds) {
    for (u32 il = 0u; il < b->m->ds->n_layer; il++) {
      if (ds_is_ring(b, il)) continue;
      tot += 2u * dlen;
      n_ops += 2u;
      if (dlen > max_sl) max_sl = dlen;
    }
  }
  if (!tot || !n_ops) {
    if (save) b->ephem_pos_saved = pos;
    return 1;
  }
  if ((b->k[K_INK_KV_COPY_LIST_R16] || b->has_cl) && (size_t)n_ops * 24u <= 65536u && !b->cl_dev)
    tree_alloc(b);
  const int use_gpu_scr = (b->k[K_INK_KV_COPY_LIST_R16] || b->has_cl) &&
                          (size_t)n_ops * 24u <= 65536u && b->cl_dev && b->cl_scr && tot <= b->cl_scr_bytes;
  if (!save) {
    if (b->ephem_pos_saved != pos || (!use_gpu_scr && (!b->ephem_pin || tot > b->ephem_pin_cap))) return 0;
    b->live_snap = -1;
    kv_ensure(b, pos);
    if (b->ds.ready) ds_kv_ensure(b, pos);
  } else if (!use_gpu_scr && tot > b->ephem_pin_cap) {
    if (b->ephem_pin) { H.HostFree(b->ephem_pin); b->ephem_pin = NULL; b->ephem_pin_cap = 0u; }
    if (H.HostMalloc(&b->ephem_pin, tot, 0) != 0 || !b->ephem_pin) {
      b->ephem_pin = NULL;
      b->ephem_pin_cap = 0u;
      b->ephem_pos_saved = 0u;
      return 0;
    }
    b->ephem_pin_cap = tot;
  }
  snap_stream_ensure(b);
  HIP(H.StreamSynchronize(cur_stream));
  /* Tier A: pack/scatter all global KV slices directly inside GPU-local b->cl_scr in 1 launch (0 PCIe DMA). */
  if (use_gpu_scr) {
    {
      const size_t desc_b = (size_t)n_ops * 24u;
      unsigned long long *l = b->cl_pin
                                  ? (unsigned long long *)((char *)b->cl_pin + (size_t)(b->cl_ring++ % 16u) * 65536u)
                                  : (unsigned long long *)malloc(desc_b);
      if (l) {
        size_t off = 0u;
        u32 idx = 0u;
        for (uint32_t i = 0u; i < b->m->n_kvl; i++) {
          if (b->g->kv_len[i] < b->g->n_ctx) continue;
          for (int v = 0; v < 2; v++) {
            char *kvp = kv_ptr(b, v, i, 0);
            char *scp = (char *)b->cl_scr + off;
            l[3u * idx] = (unsigned long long)(uintptr_t)(save ? kvp : scp);
            l[3u * idx + 1u] = (unsigned long long)(uintptr_t)(save ? scp : kvp);
            l[3u * idx + 2u] = (unsigned long long)len;
            off += len;
            idx++;
          }
        }
        if (b->ds.ready && b->m->ds) {
          for (u32 il = 0u; il < b->m->ds->n_layer; il++) {
            if (ds_is_ring(b, il)) continue;
            for (int v = 0; v < 2; v++) {
              char *kvp = (char *)(v ? b->ds.vc[il] : b->ds.kc[il]);
              char *scp = (char *)b->cl_scr + off;
              l[3u * idx] = (unsigned long long)(uintptr_t)(save ? kvp : scp);
              l[3u * idx + 1u] = (unsigned long long)(uintptr_t)(save ? scp : kvp);
              l[3u * idx + 2u] = (unsigned long long)dlen;
              off += dlen;
              idx++;
            }
          }
        }
        if (b->cl_pin) {
          HIP(H.MemcpyAsync(b->cl_dev, l, desc_b, hipMemcpyHostToDevice, b->snap_cs));
        } else {
          HIP(H.Memcpy(b->cl_dev, l, desc_b, hipMemcpyHostToDevice));
          free(l);
        }
        if (b->k[K_INK_KV_COPY_LIST_R16]) {
          u32 n_u = n_ops;
          u32 wpo = (max_sl >= 65536u) ? 4u : 1u;
          void *ca[] = {&b->cl_dev, &n_u, &wpo};
          hip_launch_raw(b, K_INK_KV_COPY_LIST_R16, n_u, wpo, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ca);
        } else {
          u32 n_u = n_ops;
          void *ca[] = {&b->cl_dev, &n_u};
          hip_launch_raw(b, K_COPY_LIST, n_u, 1u, 1u, 256u, 1u, 1u, 0u, b->snap_cs, ca);
        }
        HIP(H.StreamSynchronize(b->snap_cs));
        if (save) b->ephem_pos_saved = pos;
        return 1;
      }
    }
  }
  /* Tier B: async pinned multi-slice DMA on b->snap_cs + single StreamSynchronize. */
  const int kind = save ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
  char *p = (char *)b->ephem_pin;
  for (uint32_t i = 0u; i < b->m->n_kvl; i++) {
    if (b->g->kv_len[i] < b->g->n_ctx) continue;
    for (int v = 0; v < 2; v++, p += len) {
      char *rows = kv_ptr(b, v, i, 0);
      HIP(H.MemcpyAsync(save ? (void *)p : rows, save ? (void *)rows : (void *)p, len, kind, b->snap_cs));
    }
  }
  if (b->ds.ready && b->m->ds) {
    for (u32 il = 0u; il < b->m->ds->n_layer; il++) {
      if (ds_is_ring(b, il)) continue;
      for (int v = 0; v < 2; v++, p += dlen) {
        char *rows = (char *)(v ? b->ds.vc[il] : b->ds.kc[il]);
        HIP(H.MemcpyAsync(save ? (void *)p : rows, save ? (void *)rows : (void *)p, dlen, kind, b->snap_cs));
      }
    }
  }
  HIP(H.StreamSynchronize(b->snap_cs));
  if (save) b->ephem_pos_saved = pos;
  return 1;
}

static void gpu_synth_kv_seed(backend *bk, uint32_t synth_pos) {
  gpu_backend *b = (gpu_backend *)bk;
  const graph *g = b->g;
  const model *m = b->m;
  if (!synth_pos) return;
  if (m->arch != ARCH_INKLING2) ie_die("IE_KV_SYNTH_POS: supported for inkling2 only");
  if (synth_pos >= g->n_ctx) ie_die("IE_KV_SYNTH_POS=%u must be < --ctx %u", synth_pos, g->n_ctx);
  const double t0 = ds_now_ms();
  gpu_kv_io_sync(bk);
  ds_ctx_drain(b);
  snap_async_join(b);
  u32 need = synth_pos + 1024u;
  if (need > g->n_ctx) need = g->n_ctx;
  kv_ensure(b, need);
  if (b->ds.ready && m->ds) {
    u32 ds_need = synth_pos + 1024u;
    if (ds_need > g->n_ctx + 16u) ds_need = g->n_ctx + 16u;
    ds_kv_ensure(b, ds_need);
  }
  /* Fill byte 0x2C (fallback) or ie_inkling_kv_synth_fill_r15 (bit 157):
   * valid finite non-zero values for both FP16 and 72-B Q4_0, 0 NaNs/Infs. */
  const int fill_byte = 0x2C;
  const int use_synth_k = b->k[K_INK_KV_SYNTH_FILL_R15] != NULL;
  size_t glob_b = 0, swa_b = 0, ds_b = 0;
  if (b->kv_grow) {
    for (u32 i = 0; i < m->n_kvl; i++) {
      const int is_glob = (g->kv_len[i] >= g->n_ctx);
      const size_t rows = is_glob ? (size_t)(synth_pos < b->kv_cap ? synth_pos : b->kv_cap) : (size_t)g->kv_len[i];
      const size_t len = rows * kv_layer_rowb(b, i);
      if (len) {
        if (use_synth_k) {
          uint64_t nb = (uint64_t)len;
          u32 mode = (is_glob && b->ink_glob_kv_mode == 2) ? 0u : 1u;
          u32 wg = (u32)((nb + 8191ull) / 8192ull);
          u32 sd0 = i * 2u + 1u, sd1 = i * 2u + 2u;
          void *dk = b->kcl[i], *dv = b->vcl[i];
          void *ak[] = {&dk, &nb, &mode, &sd0};
          void *av[] = {&dv, &nb, &mode, &sd1};
          launch(b, K_INK_KV_SYNTH_FILL_R15, wg, ak);
          launch(b, K_INK_KV_SYNTH_FILL_R15, wg, av);
        } else {
          HIP(H.MemsetAsync(b->kcl[i], fill_byte, len, cur_stream));
          HIP(H.MemsetAsync(b->vcl[i], fill_byte, len, cur_stream));
        }
        if (is_glob) glob_b += 2u * len;
        else swa_b += 2u * len;
      }
    }
  } else {
    const size_t len = (size_t)g->kv_total * b->kvrowb;
    if (use_synth_k) {
      uint64_t nb = (uint64_t)len;
      u32 mode = 1u, wg = (u32)((nb + 8191ull) / 8192ull);
      u32 sd0 = 101u, sd1 = 102u;
      void *dk = b->kc, *dv = b->vc;
      void *ak[] = {&dk, &nb, &mode, &sd0};
      void *av[] = {&dv, &nb, &mode, &sd1};
      launch(b, K_INK_KV_SYNTH_FILL_R15, wg, ak);
      launch(b, K_INK_KV_SYNTH_FILL_R15, wg, av);
    } else {
      HIP(H.MemsetAsync(b->kc, fill_byte, len, cur_stream));
      HIP(H.MemsetAsync(b->vc, fill_byte, len, cur_stream));
    }
    glob_b += 2u * len;
  }
  if (b->sc_ring && b->sc_ring_bytes) HIP(H.MemsetAsync(b->sc_ring, 0, b->sc_ring_bytes, cur_stream));
  if (b->ds.ready && m->ds) {
    for (u32 il = 0; il < m->ds->n_layer; il++) {
      const size_t rows = b->ds.kv_vm[il]
                              ? (size_t)(synth_pos < b->ds.kv_rows ? synth_pos : b->ds.kv_rows)
                              : (size_t)b->ds.kv_cap[il];
      const size_t len = rows * b->ds.kv_rowb;
      if (len) {
        if (use_synth_k) {
          uint64_t nb = (uint64_t)len;
          u32 mode = 1u, wg = (u32)((nb + 8191ull) / 8192ull);
          u32 sd0 = 200u + il * 2u, sd1 = 201u + il * 2u;
          void *dk = b->ds.kc[il], *dv = b->ds.vc[il];
          void *ak[] = {&dk, &nb, &mode, &sd0};
          void *av[] = {&dv, &nb, &mode, &sd1};
          launch(b, K_INK_KV_SYNTH_FILL_R15, wg, ak);
          launch(b, K_INK_KV_SYNTH_FILL_R15, wg, av);
        } else {
          HIP(H.MemsetAsync(b->ds.kc[il], fill_byte, len, cur_stream));
          HIP(H.MemsetAsync(b->ds.vc[il], fill_byte, len, cur_stream));
        }
        ds_b += 2u * len;
      }
    }
    if (b->ds.frnn && m->ds->dim)
      HIP(H.MemsetAsync(b->ds.frnn, 0, (size_t)m->ds->dim * 4u, cur_stream));
  }
  HIP(H.StreamSynchronize(cur_stream));
  vram_trace("synthkv", glob_b);
  uint64_t dxgi_b = 0, dxgi_u = 0;
  if (dxgi_local_mem(&dxgi_b, &dxgi_u) && dxgi_b > 0ULL) {
    fprintf(stderr, "gpu: IE_KV_SYNTH_POS=%u seeded (glob=%.1f MiB, swa=%.1f MiB, ds=%.1f MiB, DXGI=%.2f/%.2f GiB, headroom=%.0f MiB) in %.1f ms\n",
            synth_pos, glob_b / 1048576.0, swa_b / 1048576.0, ds_b / 1048576.0,
            dxgi_u / 1073741824.0, dxgi_b / 1073741824.0,
            (dxgi_b > dxgi_u ? (double)(dxgi_b - dxgi_u) : 0.0) / 1048576.0,
            ds_now_ms() - t0);
  } else {
    fprintf(stderr, "gpu: IE_KV_SYNTH_POS=%u seeded (glob=%.1f MiB, swa=%.1f MiB, ds=%.1f MiB) in %.1f ms\n",
            synth_pos, glob_b / 1048576.0, swa_b / 1048576.0, ds_b / 1048576.0,
            ds_now_ms() - t0);
  }
}

/* Debug: IE_GDN_HASH=1 prints a hash of the linear attention state (the current slot of every layer) after each
 * accept, to compare IE_GDN_RECORDS=0 and 1; IE_GDN_DUMP=N,FILE also writes the state after accept N to FILE
 * (the first mismatch of two such files: tools or cmp -l). */
static void gdn_state_check(gpu_backend *b, uint32_t k) {
  static int hash = -1, dump_at = -1;
  static const char *dump_file;
  static unsigned n_acc;
  if (hash < 0) {
    hash = getenv("IE_GDN_HASH") != NULL;
    const char *e = getenv("IE_GDN_DUMP");
    if (e && strchr(e, ',')) dump_at = atoi(e), dump_file = strchr(e, ',') + 1;
  }
  const model *m = b->m;
  if (!(hash || dump_at >= 0) || !m->n_rec) return;
  gpu_flush_gdn_replay(b);
  const size_t per = (size_t)m->n_vh * m->sd * m->sd * 4;
  unsigned char *buf = malloc(per);
  FILE *f = (int)n_acc == dump_at ? fopen(dump_file, "wb") : NULL;
  uint64_t hs = 1469598103934665603ull;
  HIP(H.DeviceSynchronize());
  for (uint32_t l = 0; l < m->n_rec; l++) {
    HIP(H.Memcpy(buf, (char *)b->st + ((size_t)l * b->ns + b->slot) * per, per, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < per; i++) hs = (hs ^ buf[i]) * 1099511628211ull;
    if (f) fwrite(buf, 1, per, f);
  }
  if (f) fclose(f);
  free(buf);
  fprintf(stderr, "gdn state after accept %u (k=%u): %016llx\n", n_acc++, k, (unsigned long long)hs);
}

static void gpu_accept(backend *bk, uint32_t k) {
  tr_run("commit", tr_pos, k + 1u);
  gpu_backend *b = (gpu_backend *)bk;
  b->live_snap = -1;
  b->live_hbuf = -1;
  b->q16_ready_op = -1;
  b->ds.frnn_prev_valid = 0;
  b->slot = (b->slot + k) % b->ns;
  /* with records: the slot holds the state after token 0 of the verify run; apply the records of tokens 1 .. k */
  if (b->rec_n && k) {
    if (k > b->rec_n) ie_die("accept %u: the last verify run has records for %u tokens", k, b->rec_n);
    const model *m = b->m;
    /* the kernel reads these strides as 64-bit values: uint64_t here (unsigned long is 32 bits on Windows) */
    uint64_t sls = (uint64_t)m->n_vh * m->sd * m->sd, rls = (uint64_t)(b->vmax - 1u) * m->n_vh * GDN_RECF;
    u32 nv = m->n_vh, n = k;
    /* the largest float the replay touches in the state and in the records, against the allocations */
    if (b->ns != 1u || (uint64_t)m->n_rec * rls * 4 > b->rec_bytes || (uint64_t)(n - 1u) * nv * GDN_RECF + nv * GDN_RECF > rls)
      ie_die("gdn replay: out of the state or record allocation (ns %u, k %u)", b->ns, k);
    u32 mask = ((2u << n) - 1u) & ~1u; /* the nodes 1 .. k */
    gpu_flush_gdn_replay(b);
    if (gdn_eager_replay() || !b->rec_buf[1]) {
      void *args[] = {&b->st, &b->rec, &nv, &mask, &sls, &rls};
      launch(b, K_GDN_REPLAY, m->n_rec * nv, args);
    } else {
      b->lazy_rec = b->rec;
      b->lazy_mask = mask;
      b->lazy_rls = rls;
      b->rec_idx ^= 1;
      b->rec = b->rec_buf[b->rec_idx];
    }
  }
  b->rec_n = 0;
  if (b->sc_ver_T) {
    u32 tot = b->m->sc_tot, pos0 = b->sc_ver_pos, n_acc = k + 1u, hrs = b->sc_hist_stride;
    if (n_acc > b->sc_ver_T) ie_die("sconv commit: n_acc %u > ver_T %u", n_acc, b->sc_ver_T);
    void *ca[] = {&b->sc_ring, &b->sc_hist, &tot, &pos0, &n_acc, &hrs};
    launch(b, K_INK_SCONV_COMMIT_R4, (tot + 255u) / 256u, ca);
    b->sc_ver_T = 0;
  }
  gdn_state_check(b, k);
}

/* ---- tree verify ---- */
/* the node table (kernels/ie_kernels.c TR_*) */
#define TR_DEP 0u
#define TR_PATH 16u
#define TR_PAR 272u
#define TR_A1 288u
#define TR_ANC 336u
static void tree_table(unsigned char *t, const uint8_t *par, u32 n) {
  memset(t, 0, 384);
  memset(t + TR_A1, 0xFF, 48);
  unsigned short anc[16] = {0};
  for (u32 j = 0; j < n; j++) {
    const u32 p = j ? par[j] : 0u, d = j ? t[TR_DEP + p] + 1u : 0u;
    t[TR_DEP + j] = (unsigned char)d, t[TR_PAR + j] = (unsigned char)p;
    if (j) anc[j] = (unsigned short)(anc[p] | (1u << j));
    for (u32 a = j, e = d;; a = t[TR_PAR + a], e--) { /* the path: node a at depth e */
      t[TR_PATH + 16u * j + e] = (unsigned char)a;
      if (!e) break;
    }
    for (u32 x = 1; x <= 3u && x <= d; x++) t[TR_A1 + 16u * (x - 1u) + j] = t[TR_PATH + 16u * j + d - x];
  }
  memcpy(t + TR_ANC, anc, 32);
  t[IE_TR_KEND] = (unsigned char)n;
}
static int gpu_tree_ok(backend *bk, uint32_t pos, uint32_t T) {
  gpu_backend *b = (gpu_backend *)bk;
  static int on = -1; /* IE_TREE=0: no tree verify */
  if (on < 0) on = !(getenv("IE_TREE") && getenv("IE_TREE")[0] == '0');
  if (b->m->arch == ARCH_INKLING2) {
    const int glob_ok = !b->ink_glob_kv_mode ||
                        (b->ink_glob_kv_mode == 2 && b->k[K_INK_REL_ATTN_VER_GLOB_Q4_TREE_R16] != NULL &&
                         b->k[K_INK_C1_SCONV_VCLIP_GLOB_Q4_STORE_R16] != NULL);
    const int ink2 = b->k[K_INK_REL_ATTN_VER_TREE_R8] && b->kvb == 2u && !b->kvq8 && !b->kvq4 && !b->kvrot &&
                     glob_ok &&
                     b->sc_hist && b->k[K_INK_SCONV_HIST_R4] && b->k[K_INK_SCONV_COMMIT_R4];
    return on && b->has_cl && ink2 && b->at_part && b->at_count && !mk.on &&
           T >= 2u && T <= 8u && T <= b->vmax && pos + T <= b->g->n_ctx;
  }
  /* qwen35: the linear attention records and an fp16 or q8_0 KV cache; qwen3 (dense, heads of 128): ie_attn_long128 has
   * the tree path for every cache format (not the rotated one) */
  const int q35 = b->has_gdn1p && b->rec && b->ns == 1u && (b->kvb == 2u || b->kvq8) && !b->kvq4 && !b->kvrot && b->m->arch == ARCH_QWEN35;
  const int q3 = b->m->qk_norm && !b->m->n_rec && b->m->hd == 128u && !b->kvrot;
  const u32 sm = (pos + T - 1u) / IE_ATL_CH + 1u;
  const size_t pst = (size_t)b->m->n_head * (sm + (sm + IE_ATL_G - 1u) / IE_ATL_G) * IE_ATL_PSZ;
  const int fit = T <= b->at_ltmax || (b->at_lpack && pst * T <= (size_t)b->at_lstride * b->at_ltmax);
  return on && b->has_cl && (q35 || q3) && b->attn_long && b->at_part && !mk.on && T >= 2u && T <= 16u && fit &&
         (q3 || T <= b->vmax) && T <= b->at_tmax && pos + T <= b->g->n_ctx;
}
enum { TR_PIN_RING = 16, CL_PIN_RING = 16 };
static void tree_alloc(gpu_backend *b) {
  if (b->tr_dev) return;
  const model *m = b->m;
  const graph *g = b->g;
  const u32 h2 = m->n_rot / 2u;
  HIP(H.Malloc((void **)&b->tr_dev, 512));
  if (h2 > 0u) HIP(H.Malloc((void **)&b->tr_rope, (size_t)32u * h2 * 4u));
  HIP(H.Malloc((void **)&b->cl_dev, 65536));
  size_t row = 2u * (size_t)m->n_kvl * b->kvrowb + (size_t)m->n_rec * m->conv_dim * 4u + 2048u;
  if (g->h_out >= 0) row += g->bufs[g->h_out].stride + 256u;
  if (g->df_feat >= 0) row += g->bufs[g->df_feat].stride + 256u;
  if (g->ds_feat >= 0) row += g->bufs[g->ds_feat].stride + 256u;
  b->cl_scr_bytes = 16u * (row + 256u * (2u * m->n_kvl + m->n_rec + 4u));
  HIP(H.Malloc((void **)&b->cl_scr, b->cl_scr_bytes));
  if (H.HostMalloc((void **)&b->tr_pin, (size_t)TR_PIN_RING * 512u, 0) != 0) b->tr_pin = NULL;
  if (H.HostMalloc((void **)&b->cl_pin, (size_t)CL_PIN_RING * 65536u, 0) != 0) b->cl_pin = NULL;
  const u32 n_cl_l = m->n_kvl > m->n_layer ? m->n_kvl : m->n_layer;
  b->cl_host = malloc((size_t)16u * (2u * n_cl_l + 4u) * 3u * 8u);
  if (!b->cl_host) ie_die("out of memory");
}
static void tr_tab_upload(gpu_backend *b) {
  if (b->tr_pin && async_copy_on()) {
    unsigned char *p = b->tr_pin + (size_t)(b->tr_ring++ % TR_PIN_RING) * 512u;
    memcpy(p, b->tr_tab, 384);
    HIP(H.MemcpyAsync(b->tr_dev, p, 384, hipMemcpyHostToDevice, cur_stream));
  } else {
    HIP(H.Memcpy(b->tr_dev, b->tr_tab, 384, hipMemcpyHostToDevice));
  }
}
/* n copies (src, dst, bytes) in two launches through the scratch (sources and destinations may overlap) */
static void copy_list(gpu_backend *b, const unsigned long long *e, u32 n) {
  if (!n) return;
  if (!b->cl_dev) tree_alloc(b);
  const size_t bytes = (size_t)n * 2u * 24u;
  if (bytes > 65536u) ie_die("copy list: %u entries (%zu bytes > 65536)", n, bytes);
  const int async = b->cl_pin && async_copy_on();
  unsigned long long *l = async ? (unsigned long long *)((char *)b->cl_pin + (size_t)(b->cl_ring++ % CL_PIN_RING) * 65536u)
                                : (unsigned long long *)malloc(bytes);
  if (!l) ie_die("out of memory");
  size_t off = 0;
  for (u32 i = 0; i < n; i++) {
    l[3 * i] = e[3 * i], l[3 * i + 1] = (unsigned long long)(size_t)(b->cl_scr + off), l[3 * i + 2] = e[3 * i + 2];
    l[3 * (n + i)] = (unsigned long long)(size_t)(b->cl_scr + off), l[3 * (n + i) + 1] = e[3 * i + 1], l[3 * (n + i) + 2] = e[3 * i + 2];
    off += (size_t)((e[3 * i + 2] + 255u) & ~255ull);
  }
  if (off > b->cl_scr_bytes) ie_die("copy list: %u entries, %zu bytes", n, off);
  if (async) HIP(H.MemcpyAsync(b->cl_dev, l, bytes, hipMemcpyHostToDevice, cur_stream));
  else {
    HIP(H.Memcpy(b->cl_dev, l, bytes, hipMemcpyHostToDevice));
    free(l);
  }
  void *a1[] = {&b->cl_dev, &n};
  launch(b, K_COPY_LIST, n, a1);
  unsigned long long *l2 = b->cl_dev + 3u * n;
  void *a2[] = {&l2, &n};
  launch(b, K_COPY_LIST, n, a2);
}
/* before a tree run: the table, the nodes' RoPE rows */
static void tree_begin(gpu_backend *b, u32 pos, u32 T) {
  const model *m = b->m;
  const u32 h2 = m->n_rot / 2u;
  tree_alloc(b);
  tree_table(b->tr_tab, b->base.tree_par, T);
  if (m->arch == ARCH_INKLING2) {
    uint64_t tmask = 0ULL;
    u32 tdep = 0u, tpar = 0u, split = T;
    int nonlin = 0;
    for (u32 t = 0; t < T; t++) {
      u32 row = 0u, a = t;
      for (;;) {
        row |= (1u << a);
        if (a == 0u) break;
        a = b->base.tree_par[a];
      }
      tmask |= ((uint64_t)row << (t * 8u));
      tdep |= ((u32)(b->tr_tab[TR_DEP + t] & 0xFu) << (t * 4u));
      if (t < 8u) tpar |= ((u32)(b->base.tree_par[t] & 0xFu) << (t * 4u));
      if (t >= 1u && b->base.tree_par[t] != t - 1u) nonlin = 1;
      if (t >= 2u && b->base.tree_par[t] == 0u && split == T) split = t;
    }
    b->ink_tree_mask = tmask;
    b->ink_tree_dep_pack = tdep;
    b->ink_tree_par_pack = tpar;
    b->ink_tree_split = split;
    b->ink_tree_nonlin = nonlin;
    b->tr_pos = pos;
    return;
  }
  tr_tab_upload(b);
  unsigned long long e[32 * 3];
  for (u32 t = 0; t < T; t++) {
    const size_t p = (size_t)pos + b->tr_tab[TR_DEP + t];
    e[6 * t] = (unsigned long long)(size_t)(b->rcos + p * h2), e[6 * t + 1] = (unsigned long long)(size_t)(b->tr_rope + (size_t)t * h2);
    e[6 * t + 2] = h2 * 4u;
    e[6 * t + 3] = (unsigned long long)(size_t)(b->rsin + p * h2), e[6 * t + 4] = (unsigned long long)(size_t)(b->tr_rope + (16u + t) * (size_t)h2);
    e[6 * t + 5] = h2 * 4u;
  }
  copy_list(b, e, 2u * T);
  b->tr_pos = pos;
}
/* before a batched MTP frontier run (sec == 1 && mtr->on): node depths, KV slot paths, RoPE rows */
static void mtp_tree_begin(gpu_backend *b, const struct ie_mtp_tree *mtr, u32 pos, u32 T) {
  const model *m = b->m;
  const u32 h2 = m->n_rot / 2u;
  tree_alloc(b);
  memset(b->tr_tab, 0, 384);
  u32 kend = 1u;
  for (u32 t = 0; t < T; t++) {
    const u32 d = mtr->dep[t];
    b->tr_tab[TR_DEP + t] = (unsigned char)d;
    memcpy(b->tr_tab + TR_PATH + 16u * t, mtr->path[t], d + 1u);
    if (d + 1u > kend) kend = d + 1u;
  }
  b->tr_tab[IE_TR_KEND] = (unsigned char)kend;
  tr_tab_upload(b);
  unsigned long long e[32 * 3];
  for (u32 t = 0; t < T; t++) {
    const size_t p = (size_t)pos + mtr->dep[t];
    e[6 * t] = (unsigned long long)(size_t)(b->rcos + p * h2), e[6 * t + 1] = (unsigned long long)(size_t)(b->tr_rope + (size_t)t * h2);
    e[6 * t + 2] = h2 * 4u;
    e[6 * t + 3] = (unsigned long long)(size_t)(b->rsin + p * h2), e[6 * t + 4] = (unsigned long long)(size_t)(b->tr_rope + (16u + t) * (size_t)h2);
    e[6 * t + 5] = h2 * 4u;
  }
  copy_list(b, e, 2u * T);
  b->tr_pos = pos;
}
/* the accepted path into place: KV rows of the attention layers, conv ring rows, h_out and df_feat rows (row path[i]
 * to row i), then the linear attention state: the records of the path's nodes */
static void gpu_accept_tree(backend *bk, const uint8_t *path, uint32_t k) {
  tr_run("commit", tr_pos, k + 1u);
  gpu_backend *b = (gpu_backend *)bk;
  b->live_snap = -1;
  b->live_hbuf = -1;
  b->q16_ready_op = -1;
  b->ds.frnn_prev_valid = 0;
  const model *m = b->m;
  const graph *g = b->g;
  const u32 pos = b->tr_pos;
  if (!b->cl_host) tree_alloc(b);
  unsigned long long *e = b->cl_host;
  u32 n = 0;
#define CL(s, d, nb) (e[3 * n] = (unsigned long long)(size_t)(s), e[3 * n + 1] = (unsigned long long)(size_t)(d), e[3 * n + 2] = (nb), n++)
  for (u32 i = 1; i <= k; i++) {
    const u32 f = path[i];
    if (f == i) continue;
    if (m->arch == ARCH_INKLING2) {
      for (u32 kvi = 0u; kvi < m->n_kvl; kvi++) {
        const u32 kl = g->kv_len[kvi];
        const size_t lrb = kv_layer_rowb(b, kvi);
        for (int v = 0; v < 2; v++) CL(kv_ptr(b, v, kvi, (pos + f) % kl), kv_ptr(b, v, kvi, (pos + i) % kl), (unsigned long long)lrb);
      }
    } else {
      for (u32 l = 0; l < m->n_layer; l++) {
        const layer *L = &m->l[l];
        if (L->rec) {
          float *r = b->ring + (size_t)L->sti * GDN_RING * m->conv_dim;
          CL(r + (size_t)((pos + f) & (GDN_RING - 1u)) * m->conv_dim, r + (size_t)((pos + i) & (GDN_RING - 1u)) * m->conv_dim,
             (unsigned long long)m->conv_dim * 4u);
        } else {
          const u32 kl = g->kv_len[L->kvi];
          const size_t lrb = kv_layer_rowb(b, L->kvi);
          for (int v = 0; v < 2; v++) CL(kv_ptr(b, v, L->kvi, (pos + f) % kl), kv_ptr(b, v, L->kvi, (pos + i) % kl), lrb);
        }
      }
    }
    const int rb[3] = {g->h_out, g->df_feat, g->ds_feat};
    for (u32 q = 0; q < 3u; q++)
      if (rb[q] >= 0) {
        const buf *B = &g->bufs[rb[q]];
        char *base = (char *)b->arena + B->off;
        CL(base + (size_t)buf_row(B, f) * B->stride, base + (size_t)buf_row(B, i) * B->stride, B->stride);
      }
  }
#undef CL
  copy_list(b, e, n);
  if (b->sc_ver_T) {
    /* R32 Inkling-2 tree sconv commit: compact accepted path rows path[1..k] -> 1..k in sc_hist (path[j] >= j always). */
    for (u32 j = 1u; j <= k; j++) {
      if (path[j] != j)
        HIP(H.MemcpyAsync(b->sc_hist + (size_t)j * b->sc_hist_stride,
                          b->sc_hist + (size_t)path[j] * b->sc_hist_stride,
                          (size_t)b->m->sc_tot * 4u, hipMemcpyDeviceToDevice, cur_stream));
    }
    u32 tot = b->m->sc_tot, pos0 = b->sc_ver_pos, n_acc = k + 1u, hrs = b->sc_hist_stride;
    void *ca[] = {&b->sc_ring, &b->sc_hist, &tot, &pos0, &n_acc, &hrs};
    launch(b, K_INK_SCONV_COMMIT_R4, (tot + 255u) / 256u, ca);
    b->sc_ver_T = 0;
  }
  /* the state: records of the path's nodes onto the slot (the state after node 0) */
  if (b->rec_n && k) {
    uint64_t sls = (uint64_t)m->n_vh * m->sd * m->sd, rls = (uint64_t)(b->vmax - 1u) * m->n_vh * GDN_RECF;
    u32 nv = m->n_vh, mask = 0;
    for (u32 i = 1; i <= k; i++) {
      if (path[i] > b->rec_n || (i > 1u && path[i] <= path[i - 1u])) ie_die("accept_tree: path node %u", path[i]);
      mask |= 1u << path[i];
    }
    gpu_flush_gdn_replay(b);
    if (gdn_eager_replay() || !b->rec_buf[1]) {
      void *args[] = {&b->st, &b->rec, &nv, &mask, &sls, &rls};
      launch(b, K_GDN_REPLAY, m->n_rec * nv, args);
    } else {
      b->lazy_rec = b->rec;
      b->lazy_mask = mask;
      b->lazy_rls = rls;
      b->rec_idx ^= 1;
      b->rec = b->rec_buf[b->rec_idx];
    }
  }
  b->rec_n = 0;
  b->base.tree_par = NULL;
}

static void gpu_read_rows(backend *bk, int id, uint32_t r0, uint32_t n, float *dst) {
  gpu_backend *b = (gpu_backend *)bk;
  const buf *B = &b->g->bufs[id];
  HIP(H.Memcpy(dst, b->arena + B->off + (size_t)buf_row(B, r0) * B->stride, (size_t)n * B->stride, hipMemcpyDeviceToHost));
}

/* top K on the GPU (ie_topk_part, ie_topk_merge): see ie_kernels.c */
enum { TK_MAX = 64, TK_CS = 4096, TK_ROWS = 16, TK_NG = 64 };
static int topk_fits(uint32_t n, uint32_t nv, uint32_t K) {
  return K != 0u && K <= TK_MAX && n <= TK_ROWS && (nv + TK_CS - 1u) / TK_CS <= TK_NG;
}
/* IE_TOPK_FAST=0: always the K-pass kernels (ie_topk_part, ie_topk_merge); else ie_topk_max + ie_topk_sel when K is at
 * most the number of segments (same result, see ie_kernels.c). IE_TOPK_CHECK=1: every call is also done the slow way
 * and compared; a difference ends the run. */
static int topk_fast_on(const gpu_backend *b, uint32_t nv, uint32_t K) {
  static int on = -1;
  if (on < 0) on = !(getenv("IE_TOPK_FAST") && getenv("IE_TOPK_FAST")[0] == '0');
  return on && b->has_topk_fast && K <= (nv + TK_CS - 1u) / TK_CS;
}
enum { TF_CAP = 1024 }; /* candidates per row (ie_kernels.c TF_CAP) */
/* The launches of the top K of rows r0 .. r0 + n - 1 of buffer id; the result stays on the device. Returns it
 * (TK_ROWS * TK_MAX values, then as many indices; row r at r * K), or NULL if the sizes do not fit. */
static float *topk_launch(gpu_backend *b, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, int fast, int need_lse) {
  const u32 ng = (nv + TK_CS - 1u) / TK_CS;
  if (!topk_fits(n, nv, K)) return NULL;
  const buf *B = &b->g->bufs[id];
  const size_t tk_base_f = (size_t)TK_ROWS * (TK_NG + 1u) * TK_MAX * 2u; /* 133,120 floats */
  if (!b->tk_buf) {
    HIP(H.Malloc((void **)&b->tk_buf, (tk_base_f + 2064u + TK_ROWS) * 4u));
    HIP(H.Memset(b->tk_buf + tk_base_f + 2064u, 0, (size_t)TK_ROWS * 4u));
  }
  if (!b->tk_pin) HIP(H.HostMalloc((void **)&b->tk_pin, ((size_t)TK_ROWS * TK_MAX * 2u + TK_ROWS) * 4u, 0));
  float *cv = b->tk_buf, *ov = cv + (size_t)TK_ROWS * TK_NG * TK_MAX * 2u;
  u32 *ci = (u32 *)(cv + (size_t)TK_ROWS * TK_NG * TK_MAX), *oi = (u32 *)(ov + (size_t)TK_ROWS * TK_MAX);
  void *x = b->arena + B->off + (size_t)buf_row(B, r0) * B->stride;
  u32 xs = B->stride / 4u, cs = (nv + ng - 1u) / ng, nc = ng * K;
  tr_run("sample", tr_pos, n);
  if (fast) { /* candidate lists in cv / ci (TF_CAP per row), then the segment maxima and the counters */
    if ((b->k[K_INK_TOPK_BATCHED_R7] || b->k[K_SALUKI_TOPK_R11]) && !mk.rec && nv > 0u && n > 0u) {
      u32 lse_flag = need_lse ? 1u : 0u;
      float *smax_r11 = b->tk_buf + tk_base_f;
      u32 *done_r11 = (u32 *)(smax_r11 + 2064u);
      if (b->k[K_INK_TOPK_BATCHED_R7]) {
        float cap0 = 0.0f;
        void *a[] = {&x, &nv, &xs, &K, &cs, (void *)&ng, &cap0, &lse_flag, &smax_r11, &cv, &ci, &done_r11, &ov, &oi};
        launch_t(b, K_INK_TOPK_BATCHED_R7, ng, n, a);
      } else {
        void *a[] = {&x, &nv, &xs, &K, &cs, (void *)&ng, &lse_flag, &smax_r11, &cv, &ci, &done_r11, &ov, &oi};
        launch_t(b, K_SALUKI_TOPK_R11, ng, n, a);
      }
      return ov;
    }
    float *smax = cv + (size_t)TK_ROWS * TF_CAP;
    u32 *cnt = ci + (size_t)TK_ROWS * TF_CAP, *fin = cnt + TK_ROWS;
    void *a1[] = {&x, &nv, &xs, &cs, &smax, &cnt, &fin};
    launch_t(b, K_TOPK_MAX, ng, n, a1);
    void *a2[] = {&x, &nv, &xs, &K, &cs, (void *)&ng, &smax, &cv, &ci, &cnt, &fin, &ov, &oi};
    launch_t(b, K_TOPK_SEL, ng, n, a2);
    return ov;
  }
  void *a1[] = {&x, &nv, &xs, &K, &cs, (void *)&ng, &cv, &ci};
  launch_t(b, K_TOPK_PART, ng, n, a1);
  void *a2[] = {&cv, &ci, &nc, &K, &ov, &oi};
  launch(b, K_TOPK_MERGE, n, a2);
  return ov;
}
static unsigned tk_calls, tk_slow;
static void topk_check_report(void) {
  fprintf(stderr, "top K check: %u calls, %u of them needed the slow kernels (too many candidates), no difference\n", tk_calls, tk_slow);
}
/* The top K of n rows, in res (values, then indices: TK_ROWS * TK_MAX * 2 floats); 0 if the sizes do not fit. */
static int topk_fetch_ex(gpu_backend *b, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *res, float *lse) {
  const int fast = topk_fast_on(b, nv, K);
  float *ov = topk_launch(b, id, r0, n, nv, K, fast, lse != NULL);
  if (!ov) return 0;
  const size_t bytes = (size_t)TK_ROWS * TK_MAX * 2u * 4u;
  const float *lse_src = (lse && fast)
      ? (((b->k[K_INK_TOPK_BATCHED_R7] || b->k[K_SALUKI_TOPK_R11]) && !mk.rec && nv > 0u && n > 0u)
             ? (b->tk_buf + (size_t)TK_ROWS * (TK_NG + 1u) * TK_MAX * 2u + 2048u)
             : (b->tk_buf + (size_t)TK_ROWS * TF_CAP + 2048u))
      : NULL;
  if (b->tk_pin) {
    HIP(H.MemcpyAsync(b->tk_pin, ov, bytes, hipMemcpyDeviceToHost, cur_stream));
    if (lse_src) HIP(H.MemcpyAsync(b->tk_pin + TK_ROWS * TK_MAX * 2u, lse_src, (size_t)n * 4u, hipMemcpyDeviceToHost, cur_stream));
    HIP(H.StreamSynchronize(cur_stream));
    memcpy(res, b->tk_pin, bytes);
  } else {
    HIP(H.Memcpy(res, ov, bytes, hipMemcpyDeviceToHost));
  }
  int again = 0; /* a row with more than TF_CAP candidates: the slow kernels for the whole call */
  if (fast)
    for (uint32_t r = 0; r < n; r++) again |= ((const u32 *)(res + TK_ROWS * TK_MAX))[(size_t)r * K] == 0xFFFFFFFFu;
  if (lse) {
    if (fast && !again) {
      if (b->tk_pin) memcpy(lse, b->tk_pin + TK_ROWS * TK_MAX * 2u, (size_t)n * 4u);
      else HIP(H.Memcpy(lse, lse_src, (size_t)n * 4u, hipMemcpyDeviceToHost));
    } else {
      for (uint32_t r = 0; r < n; r++) lse[r] = NAN;
    }
  }
  if (again) {
    ov = topk_launch(b, id, r0, n, nv, K, 0, 0);
    if (b->tk_pin) {
      HIP(H.MemcpyAsync(b->tk_pin, ov, bytes, hipMemcpyDeviceToHost, cur_stream));
      HIP(H.StreamSynchronize(cur_stream));
      memcpy(res, b->tk_pin, bytes);
    } else {
      HIP(H.Memcpy(res, ov, bytes, hipMemcpyDeviceToHost));
    }
  }
  static int chk = -1;
  if (chk < 0) {
    chk = getenv("IE_TOPK_CHECK") != NULL && getenv("IE_TOPK_CHECK")[0] == '1';
    if (chk) atexit(topk_check_report);
  }
  if (chk) {
    static float slow[TK_ROWS * TK_MAX * 2];
    tk_calls++, tk_slow += (unsigned)again;
    ov = topk_launch(b, id, r0, n, nv, K, 0, 0);
    HIP(H.Memcpy(slow, ov, bytes, hipMemcpyDeviceToHost));
    if (memcmp(slow, res, (size_t)n * K * 4u) || memcmp(slow + TK_ROWS * TK_MAX, res + TK_ROWS * TK_MAX, (size_t)n * K * 4u))
      ie_die("top K check: the fast and the slow kernels differ (rows %u, K %u)", n, K);
  }
  return 1;
}
static int topk_fetch(gpu_backend *b, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *res) {
  return topk_fetch_ex(b, id, r0, n, nv, K, res, NULL);
}
/* The top K that a verify run took right behind the model's output matrix (gpu_run, backend.h sample_k), and what it is of. */
static struct {
  int valid;
  uint32_t id, r0, n, nv, K;
  float res[TK_ROWS * TK_MAX * 2]; /* values, then indices */
} tk_pre;
static void topk_prefetch_clear(void) { tk_pre.valid = 0; }
/* Launch the top K of the T rows of the logits of the run just launched and wait for it: the one wait of a run that
 * does not read the argmax. */
static void topk_prefetch(gpu_backend *b, uint32_t T) {
  const uint32_t id = b->g->logits, nv = b->m->vocab_unpadded ? b->m->vocab_unpadded : b->m->vocab, K = b->base.sample_k;
  if (!topk_fetch(b, (int)id, 0, T, nv, K, tk_pre.res)) ie_die("top K of the verify run: sizes do not fit");
  tk_pre.id = id, tk_pre.r0 = 0, tk_pre.n = T, tk_pre.nv = nv, tk_pre.K = K, tk_pre.valid = 1;
}
/* R7 bit 84 + R69 (H31): persistent 1-launch fused Q4_K output head + softcap + Argmax/Top-K (+ optional Saguaro ds_ctx). */
static void ink_fused_q4k_head_run(gpu_backend *b, uint32_t r0, uint32_t T, uint32_t pos, int fold, int do_ss_ctx, uint32_t *out) {
  const graph *g = b->g;
  const u32 ih = g->i_head;
  const op *o0 = &g->ops[ih], *o1 = &g->ops[ih + 1u];
  const size_t tk_base_f = (size_t)TK_ROWS * (TK_NG + 1u) * TK_MAX * 2u;
  if (!b->tk_buf) {
    HIP(H.Malloc((void **)&b->tk_buf, (tk_base_f + 2064u + TK_ROWS) * 4u));
    HIP(H.Memset(b->tk_buf + tk_base_f + 2064u, 0, (size_t)TK_ROWS * 4u));
  }
  if (!b->tk_pin) HIP(H.HostMalloc((void **)&b->tk_pin, ((size_t)TK_ROWS * TK_MAX * 2u + TK_ROWS) * 4u, 0));
  float *part_v = b->tk_buf;
  u32 *part_i = (u32 *)(b->tk_buf + 32768u);
  float *ov_d = b->tk_buf + (size_t)TK_ROWS * TK_NG * TK_MAX * 2u;
  u32 *oi_d = (u32 *)(ov_d + (size_t)TK_ROWS * TK_MAX);
  void *qw = b->d[ih].w0, *qs = b->d[ih].w1, *bias = b->d[ih].bias;
  const size_t xs = g->bufs[o0->a].stride;
  void *xq = b->arena + g->bufs[o0->a].off + o0->aoff + (size_t)r0 * xs;
  u32 rows = o0->w->rows, unpad = o1->nh, nb = o0->w->nb, TT = T, xss = xs;
  float cap = o1->clamp;
  u32 K = fold ? b->base.sample_k : 1u, ng = 128u;
  const buf *amb = &g->bufs[g->argmax];
  void *out_am = fold ? NULL : (b->arena + amb->off);
  u32 am_stride = fold ? 0u : amb->stride;
  void *ov_p = fold ? (void *)ov_d : NULL, *oi_p = fold ? (void *)oi_d : NULL;
  void *fa[] = {&qw, &qs, &xq, &bias, &rows, &unpad, &nb, &TT, &xss, &cap, &K, &ng,
                &part_v, &part_i, &b->am_count, &out_am, &am_stride, &ov_p, &oi_p};
  launch(b, (b->ink_q4k_wave && qw == b->ink_q4k_w0) ? K_INK_Q4K_HEAD_WAVE_CAP_TOPK_R13 : K_INK_Q4K_HEAD_CAP_TOPK_R7, ng, fa);
  if (fold) {
    const size_t bytes = (size_t)TK_ROWS * TK_MAX * 2u * 4u;
    ink_sp_queue_flag(b, 0);
    HIP(H.MemcpyAsync(b->tk_pin, ov_d, bytes, hipMemcpyDeviceToHost, cur_stream));
    if (do_ss_ctx) {
      HIP(H.EventRecord(b->ds.ev_head_ready, cur_stream));
      for (u32 il = 0; il < b->m->ds->n_layer; il++)
        if (b->ds.kv_vm[il]) { ds_kv_ensure(b, pos + T); break; }
      ds_ctx_kv_launch(b, pos, T, 0, NULL, NULL, NULL, NULL);
      b->ds.ctx_pending = 2;
      b->ds.ctx_pos = pos;
      b->ds.ctx_T = T;
      HIP(H.EventSynchronize(b->ds.ev_head_ready));
    } else {
      HIP(H.StreamSynchronize(cur_stream));
    }
    memcpy(tk_pre.res, b->tk_pin, bytes);
    const u32 nv = b->m->vocab_unpadded ? b->m->vocab_unpadded : b->m->vocab;
    tk_pre.id = g->logits, tk_pre.r0 = r0, tk_pre.n = T, tk_pre.nv = nv, tk_pre.K = K, tk_pre.valid = 1;
    if (out) for (u32 t = 0; t < T; t++) out[r0 + t] = 0u;
  } else {
    const size_t am_bytes = (size_t)T * amb->stride;
    if (b->am_pin && am_bytes <= 256u) {
      ink_sp_queue_flag(b, 0);
      HIP(H.MemcpyAsync(b->am_pin, out_am, am_bytes, hipMemcpyDeviceToHost, cur_stream));
      if (do_ss_ctx) {
        HIP(H.EventRecord(b->ds.ev_head_ready, cur_stream));
        for (u32 il = 0; il < b->m->ds->n_layer; il++)
          if (b->ds.kv_vm[il]) { ds_kv_ensure(b, pos + T); break; }
        ds_ctx_kv_launch(b, pos, T, 0, NULL, NULL, NULL, NULL);
        b->ds.ctx_pending = 2;
        b->ds.ctx_pos = pos;
        b->ds.ctx_T = T;
        HIP(H.EventSynchronize(b->ds.ev_head_ready));
      } else {
        HIP(H.StreamSynchronize(cur_stream));
      }
      for (u32 t = 0; t < T; t++) out[r0 + t] = b->am_pin[t * amb->stride / 4u];
    } else {
      u32 *tmp = malloc(am_bytes);
      if (!tmp) ie_die("out of memory");
      HIP(H.Memcpy(tmp, out_am, am_bytes, hipMemcpyDeviceToHost));
      for (u32 t = 0; t < T; t++) out[r0 + t] = tmp[t * amb->stride / 4u];
      free(tmp);
    }
  }
}
static int gpu_topk_lse(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *val, uint32_t *idx, float *lse) {
  gpu_backend *b = (gpu_backend *)bk;
  static float tmp[TK_ROWS * TK_MAX * 2]; /* values, then indices: one copy */
  const float *res = tmp;
  if (!lse && tk_pre.valid && (uint32_t)id == tk_pre.id && r0 == tk_pre.r0 && n == tk_pre.n && nv == tk_pre.nv && K == tk_pre.K) {
    tk_pre.valid = 0; /* already taken by the run */
    res = tk_pre.res;
  } else if (!topk_fetch_ex(b, id, r0, n, nv, K, tmp, lse)) {
    return 0;
  }
  memcpy(val, res, (size_t)n * K * 4u);
  memcpy(idx, res + TK_ROWS * TK_MAX, (size_t)n * K * 4u);
  return 1;
}
static int gpu_topk(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *val, uint32_t *idx) {
  return gpu_topk_lse(bk, id, r0, n, nv, K, val, idx, NULL);
}

static void gpu_copy_rows(backend *bk, int dst, uint32_t d0, int src, uint32_t r0, uint32_t n) {
  gpu_backend *b = (gpu_backend *)bk;
  if (dst == b->live_hbuf) b->live_hbuf = -1;
  const graph *g = b->g;
  const buf *D = &g->bufs[dst];
  char *dp = b->arena + D->off + (size_t)d0 * D->stride;
  /* a device-to-device copy / memset in the launch stream: no wait for the host (the blocking one drains the GPU first
   * and wakes the host before the next launches can begin); IE_ASYNC_COPY=0: the blocking copy */
  static int async = -1;
  if (async < 0) async = !(getenv("IE_ASYNC_COPY") && getenv("IE_ASYNC_COPY")[0] == '0');
  if (src < 0) {
    if (async && H.MemsetAsync) HIP(H.MemsetAsync(dp, 0, (size_t)n * D->stride, cur_stream));
    else HIP(H.Memset(dp, 0, (size_t)n * D->stride));
    return;
  }
  const buf *S = &g->bufs[src];
  if (S->stride != D->stride) ie_die("copy_rows: strides differ");
  void *sp = b->arena + S->off + (size_t)r0 * S->stride;
  if (async) HIP(H.MemcpyAsync(dp, sp, (size_t)n * D->stride, hipMemcpyDeviceToDevice, cur_stream));
  else HIP(H.Memcpy(dp, sp, (size_t)n * D->stride, hipMemcpyDeviceToDevice));
}

/* The kernel of op o (as gpu_step launches it). */
static int op_kernel(const gpu_backend *b, const op *o) {
  const model *m = b->m;
  switch (o->kind) {
    case OP_EMBED: {
      const mat *tm = o->w ? o->w : &m->tok;
      return tm->kind == MAT_Q4 ? K_EMBED_Q4 : tm->kind == MAT_Q8 ? K_EMBED_Q8 : K_EMBED_F32;
    }
    case OP_QKN_ROPE_KV: return K_QKN_ROPE_KV;
    case OP_GDN: return K_GDN;
    case OP_RMSNORM: return K_RMSNORM;
    case OP_QUANT: return K_QUANT;
    case OP_GEMV_Q4: return K_GEMV_Q4;
    case OP_GEMV_IQ4NL: return K_GEMV_IQ4NL;
    case OP_GEMV_Q4K: return K_GEMV_Q4K;
    case OP_GEMV_Q6K: return K_GEMV_Q6K;
    case OP_GEMV_Q8: return K_GEMV_Q8;
    case OP_GEMV_F32: return K_GEMV_F32;
    case OP_BIAS: return K_BIAS;
    case OP_ADD: return K_ADD;
    case OP_SWIGLU: return K_SWIGLU;
    case OP_VRES: return K_VRES;
    case OP_GATE: return K_GATE;
    case OP_ROPE: return K_ROPE;
    case OP_KV: return K_KV;
    case OP_ROPE_KV: return K_ROPE_KV;
    case OP_ATTN: return (m->arch == ARCH_FLINT || m->arch == ARCH_RICURSIVE) ? (b->attn_gq && b->gq_min <= 1u ? K_ATTN_GQ : K_ATTN_SW) : b->attn_long ? K_ATTN_LONG : b->attn_kv ? K_ATTN_KV : b->attn_split ? K_ATTN_SPLIT : K_ATTN;
    case OP_GEMV_Q5K: return K_GEMV_Q5K;
    case OP_GEMV_IQ4XS: return K_GEMV_IQ4XS;
    case OP_MOE_ROUTE: return K_MOE_ROUTE;
    case OP_MOE_SUM: return K_MOE_SUM;
    case OP_MOE_SWIGLU: return K_SWIGLU;
    case OP_GEMV_EXP: return o->w->kind == MAT_RAWQ ? K_GEXP_RAW : K_GEXP;
    case OP_GEMV_RAW: return raw_kernel(o->w->sub);
    case OP_VCLIP: return K_VCLIP;
    case OP_ATTN_RES: return K_ATTN_RES;
    case OP_LOOP_GATE: return K_LOOP_GATE;
    case OP_SCONV: return K_SCONV;
    case OP_REL_ATTN: return K_REL_ATTN;
    case OP_SITU: return K_SITU;
    case OP_LOGIT_CAP: return K_LOGIT_CAP;
    default: return K_ARGMAX;
  }
}

/* Weight bytes that op o reads (0 if it reads no weight matrix). */
static double op_wbytes(const op *o) {
  if (o->kind == OP_GEMV_RAW) return (double)o->w->rows * (o->w->nb / 8u) * ie_rawq_bs(o->w->sub);
  if (o->kind == OP_GEMV_Q4 || o->kind == OP_GEMV_Q4K || o->kind == OP_GEMV_IQ4NL) return (double)o->w->rows * o->w->nb * 18.0;
  if (o->kind == OP_GEMV_Q6K) return (double)o->w->rows * o->w->nb * 26.25;
  if (o->kind == OP_GEMV_Q8) return (double)o->w->rows * o->w->nb * 34.0;
  if (o->kind == OP_GEMV_F32) return (double)o->w->rows * o->w->cols * 4.0;
  if (o->kind == OP_GEMV_Q5K) return (double)o->w->rows * o->w->nb * 22.0;
  if (o->kind == OP_GEMV_IQ4XS) return (double)o->w->rows * o->w->nb * 17.0;
  if (o->kind == OP_GEMV_EXP) {
    const int k = o->w->kind;
    if (k == MAT_RAWQ) return (double)o->w->rows * (o->w->nb / 8u) * ie_rawq_bs(o->w->sub) * o->nh;
    const double per = k == MAT_Q8 ? 34.0 : k == MAT_Q5K ? 22.0 : k == MAT_IQ4XS ? 17.0 : k == MAT_Q6K ? 26.25 : 18.0;
    return (double)o->w->rows * o->w->nb * per * o->nh;
  }
  return 0;
}

/* Per kernel and matrix shape: ops per token, ms per token, share, GB/s. */
static void prof_report(gpu_backend *b) {
  const graph *g = b->g;
  if (!b->psteps) return;
  enum { MAXR = 64 };
  struct { int k; u32 rows, cols; double ms, bytes; u32 cnt; } r[MAXR];
  int nr = 0;
  double total = 0;
  for (uint32_t i = 0; i < g->n_main; i++) {
    const op *o = &g->ops[i];
    int k = op_kernel(b, o);
    u32 rows = o->w && (o->kind == OP_GEMV_Q4 || o->kind == OP_GEMV_Q4K || o->kind == OP_GEMV_Q6K || o->kind == OP_GEMV_Q8 || o->kind == OP_GEMV_F32) ? o->w->rows : 0;
    u32 cols = rows ? o->w->cols : 0;
    int j = 0;
    while (j < nr && !(r[j].k == k && r[j].rows == rows && r[j].cols == cols)) j++;
    if (j == nr) {
      if (nr == MAXR) continue;
      r[nr].k = k, r[nr].rows = rows, r[nr].cols = cols, r[nr].ms = 0, r[nr].bytes = 0, r[nr].cnt = 0;
      nr++;
    }
    r[j].ms += b->pms[i] / b->psteps;
    r[j].bytes += op_wbytes(o);
    r[j].cnt++;
    total += b->pms[i] / b->psteps;
  }
  fprintf(stderr, "profile: %u steps, %.3f ms/token in the ops\n", b->psteps, total);
  fprintf(stderr, "  %-14s %13s %6s %9s %6s %10s %8s\n", "kernel", "rows x cols", "ops", "ms/token", "share",
          "MB/token", "GB/s");
  for (int pass = 0; pass < nr; pass++) { /* largest time first */
    int best = -1;
    for (int j = 0; j < nr; j++)
      if (r[j].cnt && (best < 0 || r[j].ms > r[best].ms)) best = j;
    if (best < 0) break;
    char shape[32] = "-";
    if (r[best].rows) snprintf(shape, sizeof shape, "%ux%u", r[best].rows, r[best].cols);
    fprintf(stderr, "  %-14s %13s %6u %9.4f %5.1f%%", kname[r[best].k], shape, r[best].cnt, r[best].ms,
            100.0 * r[best].ms / total);
    if (r[best].bytes > 0)
      fprintf(stderr, " %10.2f %8.1f\n", r[best].bytes / 1e6, r[best].bytes / (r[best].ms * 1e6));
    else
      fprintf(stderr, " %10s %8s\n", "-", "-");
    r[best].cnt = 0;
  }
}

/* Per layer: ms per token, ops, weight MB, GB/s, and the split into the
 * attention half (up to the first residual add) and the FFN half. Ops
 * outside the layers (embedding, output norm, output matrix, argmax) are
 * one row each. IE_PROFILE_CSV=FILE also writes every op as CSV. */
static void prof_layers(gpu_backend *b) {
  const graph *g = b->g;
  const model *m = b->m;
  const uint32_t nl = m->n_layer;
  double *ms = calloc(nl, sizeof(double)), *att = calloc(nl, sizeof(double)), *gemv = calloc(nl, sizeof(double));
  double *by = calloc(nl, sizeof(double));
  uint32_t *cnt = calloc(nl, sizeof(uint32_t));
  int *half = calloc(nl, sizeof(int));
  if (!ms || !att || !gemv || !by || !cnt || !half) ie_die("out of memory");
  double total = 0, in_layers = 0;
  for (uint32_t i = 0; i < g->n_main; i++) total += b->pms[i] / b->psteps;
  fprintf(stderr, "profile by layer (ms/token):\n");
  fprintf(stderr, "  %-7s %9s %9s %9s %9s %6s %6s %9s %7s\n", "layer", "total", "attn", "ffn", "gemv", "share", "ops",
          "MB", "GB/s");
  for (uint32_t i = 0; i < g->n_main; i++) {
    const op *o = &g->ops[i];
    double t = b->pms[i] / b->psteps;
    if (o->layer < 0) {
      double wb = op_wbytes(o);
      fprintf(stderr, "  %-7s %9.4f %9s %9s %9s %5.1f%% %6u", kname[op_kernel(b, o)] + 3, t, "-", "-", "-",
              100.0 * t / total, 1u);
      if (wb > 0) fprintf(stderr, " %9.2f %7.1f\n", wb / 1e6, wb / (t * 1e6));
      else fprintf(stderr, " %9s %7s\n", "-", "-");
      continue;
    }
    uint32_t l = (uint32_t)o->layer;
    ms[l] += t, cnt[l]++, by[l] += op_wbytes(o);
    if (o->kind == OP_GEMV_Q4 || o->kind == OP_GEMV_Q4K || o->kind == OP_GEMV_Q6K || o->kind == OP_GEMV_Q8 || o->kind == OP_GEMV_F32) gemv[l] += t;
    if (!half[l]) att[l] += t;
    if (o->kind == OP_ADD) half[l] = 1; /* the first add ends the attention half */
    in_layers += t;
  }
  for (uint32_t l = 0; l < nl; l++)
    fprintf(stderr, "  %-7u %9.4f %9.4f %9.4f %9.4f %5.1f%% %6u %9.2f %7.1f\n", l, ms[l], att[l], ms[l] - att[l],
            gemv[l], 100.0 * ms[l] / total, cnt[l], by[l] / 1e6, ms[l] > 0 ? by[l] / (ms[l] * 1e6) : 0.0);
  double sa = 0, sg = 0, sb = 0;
  uint32_t sc = 0;
  for (uint32_t l = 0; l < nl; l++) sa += att[l], sg += gemv[l], sb += by[l], sc += cnt[l];
  fprintf(stderr, "  %-7s %9.4f %9.4f %9.4f %9.4f %5.1f%% %6u %9.2f %7.1f\n", "layers", in_layers, sa, in_layers - sa,
          sg, 100.0 * in_layers / total, sc, sb / 1e6, sb / (in_layers * 1e6));
  fprintf(stderr, "  %-7s %9.4f\n", "all", total);

  const char *csv = getenv("IE_PROFILE_CSV");
  if (csv && csv[0]) {
    FILE *f = fopen(csv, "w");
    if (!f) ie_die("cannot write %s", csv);
    fprintf(f, "op,layer,kernel,rows,cols,ms_per_token,weight_bytes\n");
    for (uint32_t i = 0; i < g->n_main; i++) {
      const op *o = &g->ops[i];
      int mat = o->kind == OP_GEMV_Q4 || o->kind == OP_GEMV_Q4K || o->kind == OP_GEMV_Q6K || o->kind == OP_GEMV_Q8 || o->kind == OP_GEMV_F32 ||
                o->kind == OP_GEMV_RAW;
      fprintf(f, "%u,%d,%s,%u,%u,%.6f,%.0f\n", i, o->layer, kname[op_kernel(b, o)], mat ? o->w->rows : 0,
              mat ? o->w->cols : 0, b->pms[i] / b->psteps, op_wbytes(o));
    }
    fclose(f);
    fprintf(stderr, "profile: wrote %u ops to %s\n", g->n_main, csv);
  }
  free(ms), free(att), free(gemv), free(by), free(cnt), free(half);
}

static void gpu_close(backend *bk) {
  vram_trace("close", 0);
  gpu_backend *b = (gpu_backend *)bk;
  if (b->host_n && b->host_launches)
    fprintf(stderr, "gpu: host issue time %.3f ms/token (%.0f launches per token for %u ops)\n", b->host_ms / b->host_n,
            (double)b->host_launches / b->host_n, b->g->n_ops);
  else if (b->host_n)
    fprintf(stderr, "gpu: host issue time %.3f ms/token (%u ops per token)\n", b->host_ms / b->host_n, b->g->n_ops);
  if (b->attn_check) {
    fprintf(stderr, "attn check: %u calls, max |split - old| / max |old| = %.2e\n", b->chk_n, b->chk_worst);
    H.Free(b->chk), free(b->chk_a), free(b->chk_b);
  }
  if (b->prof == 3 && b->psteps) { /* the MTP draft ops: ms per draft run, by kernel and (IE_PROFILE_CSV) per op */
    const graph *g = b->g;
    double tot = 0;
    for (uint32_t i = g->n_main; i < g->n_mtp; i++) tot += b->pms[i] / b->psteps;
    fprintf(stderr, "profile of the MTP draft runs (%u runs): %.4f ms per run, %u ops\n", b->psteps, tot, g->n_mtp - g->n_main);
    const char *csv = getenv("IE_PROFILE_CSV");
    FILE *f = csv && csv[0] ? fopen(csv, "w") : NULL;
    if (f) fprintf(f, "op,layer,kernel,rows,cols,ms_per_token,weight_bytes\n");
    for (uint32_t i = g->n_main; i < g->n_mtp; i++) {
      const op *o = &g->ops[i];
      const int mat = o->kind == OP_GEMV_Q4 || o->kind == OP_GEMV_Q4K || o->kind == OP_GEMV_Q6K || o->kind == OP_GEMV_Q8 ||
                      o->kind == OP_GEMV_F32 || o->kind == OP_GEMV_RAW || o->kind == OP_GEMV_IQ4XS || o->kind == OP_GEMV_Q5K;
      if (f)
        fprintf(f, "%u,%d,%s,%u,%u,%.6f,%.0f\n", i, o->layer, kname[op_kernel(b, o)], mat ? o->w->rows : 0,
                mat ? o->w->cols : 0, b->pms[i] / b->psteps, op_wbytes(o));
    }
    if (f) fclose(f), fprintf(stderr, "profile: wrote the MTP ops to %s\n", csv);
  } else if (b->prof && b->psteps) prof_report(b), prof_layers(b);
  if (mk.on && mk.psteps) {
    double tot = 0;
    for (int k = 0; k < K_N; k++) tot += mk.pus[k];
    fprintf(stderr, "megakernel: %.1f commands joined per launch\n", (double)mk.joined / mk.launches);
    fprintf(stderr, "megakernel profile: %u launches, %.3f ms per launch (commands 2 .. n-1, barrier included)\n",
            mk.psteps, tot / 1e3 / mk.psteps);
    for (int k = 0; k < K_N; k++)
      if (mk.pcnt[k])
        fprintf(stderr, "  %-18s %5.1f per launch %9.2f us each %8.3f ms per launch\n", kname[k],
                (double)mk.pcnt[k] / mk.psteps, mk.pus[k] / mk.pcnt[k], mk.pus[k] / 1e3 / mk.psteps);
  }
  gpu_kv_io_sync(bk);
  snap_async_shutdown(b);
  HIP(H.DeviceSynchronize());
  if (vis_borrow_base && vis_borrow_base == b->arena) {
    vis_borrow_base = NULL;
    vis_borrow_size = 0;
    vis_borrow_used = 0;
  }
  if (b->moe_c_on && b->moe_c) {
    const uint64_t tot_ref = b->moe_c_hits + b->moe_c_misses;
    const double hrate = tot_ref ? (100.0 * (double)b->moe_c_hits / (double)tot_ref) : 0.0;
    fprintf(stderr, "gpu: H38 cache stats: slots=%u layers=%u hits=%llu misses=%llu (hit_rate=%.2f%%) dma=%.2f GiB waves=%llu subbatches=%llu\n",
            b->moe_c_slots, b->moe_c_nlayers,
            (unsigned long long)b->moe_c_hits, (unsigned long long)b->moe_c_misses, hrate,
            (double)b->moe_c_dma_bytes / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)b->moe_c_waves, (unsigned long long)b->moe_c_subbatches);
    for (u32 ip = 0; ip < b->m->n_layer; ip++) {
      ink_moe_cache_layer *L = &b->moe_c[ip];
      if (!L->active) continue;
      if (L->slab_dev) H.Free(L->slab_dev);
      if (L->pf_offs_pin) H.HostFree(L->pf_offs_pin);
      if (L->pf_offs_ev) H.EventDestroy(L->pf_offs_ev);
      if (L->w0_ready) H.EventDestroy(L->w0_ready);
      if (L->pf_done_ev) H.EventDestroy(L->pf_done_ev);
    }
    if (b->moe_c_ready[0]) H.EventDestroy(b->moe_c_ready[0]);
    if (b->moe_c_ready[1]) H.EventDestroy(b->moe_c_ready[1]);
    if (b->moe_c_done[0]) H.EventDestroy(b->moe_c_done[0]);
    if (b->moe_c_done[1]) H.EventDestroy(b->moe_c_done[1]);
    if (b->moe_c_egu_ev) H.EventDestroy(b->moe_c_egu_ev);
    if (b->moe_c_ed_ev) H.EventDestroy(b->moe_c_ed_ev);
    if (b->moe_c_rt_ev) H.EventDestroy(b->moe_c_rt_ev);
    if (b->moe_c_cs && H.StreamDestroy) H.StreamDestroy(b->moe_c_cs), b->moe_c_cs = NULL;
    if (b->moe_c_exec_s && H.StreamDestroy) H.StreamDestroy(b->moe_c_exec_s), b->moe_c_exec_s = NULL;
    free(b->moe_c), b->moe_c = NULL;
    if (b->moe_rt_pin) H.HostFree(b->moe_rt_pin), b->moe_rt_pin = NULL;
    if (b->moe_rt_dev) H.Free(b->moe_rt_dev), b->moe_rt_dev = NULL;
    b->moe_c_on = 0;
  }
  gpu_trace_flush();
  if (b->saluki_mod) H.ModuleUnload(b->saluki_mod);
  if (b->inkling_mod) H.ModuleUnload(b->inkling_mod);
  for (u32 p = 0; p < 8u; p++) {
    if (b->ink_pgraph[p] && H.GraphExecDestroy) H.GraphExecDestroy(b->ink_pgraph[p]);
    if (b->ink_pev[p]) H.EventDestroy(b->ink_pev[p]);
  }
  if (b->ink_gstream && H.StreamDestroy) H.StreamDestroy(b->ink_gstream);
  if (b->main_stream && H.StreamDestroy) {
    if (cur_stream == b->main_stream) cur_stream = NULL;
    H.StreamDestroy(b->main_stream);
    b->main_stream = NULL;
  }
  if (b->ink_sp_dev) H.Free(b->ink_sp_dev);
  if (b->ink_sp_pin) H.HostFree(b->ink_sp_pin);
  for (u32 k = 0; k < 64u; k++) if (b->ink_sp_ev[k]) H.EventDestroy(b->ink_sp_ev[k]);
  if (b->ink_sp_sync) H.Free(b->ink_sp_sync);
  if (b->ink_sp_flag_ev) H.EventDestroy(b->ink_sp_flag_ev);
  if (b->sc_ring_keep) H.Free(b->sc_ring_keep);
  if (b->ink_ctx_dev) H.Free(b->ink_ctx_dev);
  if (b->ink_ctx_host) H.HostFree(b->ink_ctx_host);
  if (b->ink_toks_dev) H.Free(b->ink_toks_dev);
  if (b->ink_lc_count) H.Free(b->ink_lc_count);
  if (b->ms_packs) H.Free(b->ms_packs);
  if (b->ms_npacks) H.Free(b->ms_npacks);
  if (tr_f) fprintf(stderr, "trace: wrote %u launches in %u runs\n", tr_n, tr_call), fclose(tr_f), tr_f = NULL;
  if (tr_gpu) {
    fclose(tr_gpu), tr_gpu = NULL;
    for (unsigned i = 0; i < TR_EVENT_CAP; i++) {
      if (!tr_events[i].begin) continue;
      HIP(H.EventDestroy(tr_events[i].begin));
      HIP(H.EventDestroy(tr_events[i].end));
    }
    free(tr_events), tr_events = NULL;
  }
  slab_free(&b->us);
  slab_free(&sdev);
  slab_free(&sdev_hot);
  g_weights_loaded = 0;
  n_sdev = 0, sdev_bytes = 0;
  if (b->ink_q8p_allocs) {
    for (u32 k = 0u; k < b->ink_q8p_nalloc; k++)
      if (b->ink_q8p_allocs[k]) H.Free(b->ink_q8p_allocs[k]);
    free(b->ink_q8p_allocs), b->ink_q8p_allocs = NULL;
    b->ink_q8p_nalloc = 0u;
  }
  free(b->ink_q8p_op), b->ink_q8p_op = NULL;
  for (u32 k = 0u; k < 64u; k++)
    if (b->kv_h2d_ev[k]) H.EventDestroy(b->kv_h2d_ev[k]), b->kv_h2d_ev[k] = NULL;
  if (b->dc_stage_dev) H.Free(b->dc_stage_dev), b->dc_stage_dev = NULL, b->dc_stage_bytes = 0u;
  if (b->ephem_pin) H.HostFree(b->ephem_pin), b->ephem_pin = NULL, b->ephem_pin_cap = 0u;
  for (uint32_t i = 0; i < n_shost; i++) H.HostFree(shost[i]);
  n_shost = 0, shost_bytes = 0;
  H.Free(b->arena), H.Free(b->kc), H.Free(b->vc), H.Free(b->ring), H.Free(b->sc_ring), H.Free(b->sc_hist), H.Free(b->st), H.Free(b->rec_buf[0]), H.Free(b->rec_buf[1]);
  if (b->ds.ready) {
    if (b->ds.kv_grow) {
      for (u32 a = 0; a < 16u; a++) {
        if (!b->ds.kv_vm[a >> 1]) continue;
        uint16_t **slot = a & 1u ? &b->ds.vc[a >> 1] : &b->ds.kc[a >> 1];
        for (size_t off = 0; off < b->ds.kv_mapped; off += b->ds.kv_chunk) {
          H.MemUnmap((char *)*slot + off, b->ds.kv_chunk);
          H.MemRelease(b->ds.kv_h[a * b->ds.kv_nchunk + off / b->ds.kv_chunk]);
        }
        H.MemAddressFree(*slot, b->ds.kv_va), *slot = NULL;
      }
      free(b->ds.kv_h), b->ds.kv_h = NULL;
    }
    for (u32 il = 0; il < 8u; il++) H.Free(b->ds.kc[il]), H.Free(b->ds.vc[il]);
    H.Free(b->ds.ctx_q8), H.Free(b->ds.ctx_kv), H.Free(b->ds.frnn);
    if (b->ds.frnn_prev) H.Free(b->ds.frnn_prev);
    H.Free(b->ds.h), H.Free(b->ds.xn), H.Free(b->ds.xq), H.Free(b->ds.q), H.Free(b->ds.k), H.Free(b->ds.v);
    H.Free(b->ds.att), H.Free(b->ds.aq), H.Free(b->ds.gu), H.Free(b->ds.gq), H.Free(b->ds.hidden);
    H.Free(b->ds.state), H.Free(b->ds.cat_q8), H.Free(b->ds.raw768), H.Free(b->ds.lat_q8), H.Free(b->ds.delta);
    H.Free(b->ds.h_q8), H.Free(b->ds.logits), H.Free(b->ds.argmax);
    if (b->ds.zbuf) H.Free(b->ds.zbuf);
    if (b->ds.zpin) H.HostFree(b->ds.zpin);
    if (b->ds.id_map_dev) H.Free(b->ds.id_map_dev);
    if (b->ds.id_dyn_pin) {
      if (b->ds.id_dyn_pinned) H.HostFree(b->ds.id_dyn_pin);
      else free(b->ds.id_dyn_pin);
    }
    free(b->ds.id_core_host), free(b->ds.id_core_t1_host), free(b->ds.core_bm), free(b->ds.core_t0_bm), free(b->ds.core_t1_bm), free(b->ds.dyn_bm);
    if (b->ds.ev_feat_ready) H.EventDestroy(b->ds.ev_feat_ready);
    if (b->ds.ev_ctx_done) H.EventDestroy(b->ds.ev_ctx_done);
    if (b->ds.ev_head_ready) H.EventDestroy(b->ds.ev_head_ready);
    if (b->ds.ctx_stream && H.StreamDestroy) H.StreamDestroy(b->ds.ctx_stream);
    if (b->ds.p_w1) H.Free(b->ds.p_w0), H.Free(b->ds.p_w1), H.Free(b->ds.base), H.Free(b->ds.hq);
    if (b->ds.zero) H.Free(b->ds.zero);
  }
  if (b->kv_grow == 1) {
    const size_t na = b->m->n_kvl ? b->m->n_kvl : 1u;
    for (size_t a = 0; a < na * 2u; a++) {
      if (b->g->kv_len[a >> 1] < b->g->n_ctx) continue;
      char *base = (char *)(a & 1u ? b->vcl[a >> 1] : b->kcl[a >> 1]);
      for (size_t off = 0; off < b->kv_mapped; off += b->kv_chunk) {
        H.MemUnmap(base + off, b->kv_chunk);
        H.MemRelease(b->kv_h[a * b->kv_nchunk + off / b->kv_chunk]);
      }
      H.MemAddressFree(base, b->kv_va);
    }
    free(b->kv_h), free(b->kcl), free(b->vcl);
  } else if (b->kv_grow) { /* the arrays were in b->us (slab_free above) */
    free(b->kcl), free(b->vcl);
  }
  for (int k = 0; k < IE_SNAP_MAX; k++) {
    if (snap_host()) {
      if (b->snap_ring[k]) free(b->snap_ring[k]), free(b->snap_st[k]), free(b->snap_h[k]), free(b->snap_sc[k]);
      free(b->snap_kv[k]), free(b->snap_dskv[k]);
    } else {
      if (b->snap_ring[k]) H.Free(b->snap_ring[k]), H.Free(b->snap_st[k]), H.Free(b->snap_h[k]), H.Free(b->snap_sc[k]);
      if (b->snap_kv[k]) H.Free(b->snap_kv[k]);
      if (b->snap_dskv[k]) H.Free(b->snap_dskv[k]);
    }
  }
  H.Free(b->am_part), H.Free(b->am_count), H.Free(b->at_count), H.Free(b->at_gcount), H.Free(b->at_part), H.Free(b->tk_buf), H.Free(b->gm_count), H.Free(b->ink_moe_rcount), H.Free(b->ink_qhead_cnt), H.Free(b->ink_sconv_rcnt), H.Free(b->ms_packs1), H.Free(b->ms_npacks1), H.Free(b->ms_packsM), H.Free(b->ms_npacksM);
  H.Free(b->tr_dev), H.Free(b->tr_rope), H.Free(b->cl_dev), H.Free(b->cl_scr);
  if (b->tr_pin) H.HostFree(b->tr_pin);
  if (b->cl_pin) H.HostFree(b->cl_pin);
  if (b->tk_pin) H.HostFree(b->tk_pin);
  if (b->am_pin) H.HostFree(b->am_pin);
  if (b->stage_ev) H.EventDestroy(b->stage_ev);
  if (b->stage_pin) H.HostFree(b->stage_pin);
  if (b->ink_toks_pin) {
    for (u32 k = 0; k < 16u; k++) if (b->ink_toks_ev[k]) H.EventDestroy(b->ink_toks_ev[k]);
    H.HostFree(b->ink_toks_pin);
  }
  if (b->snap_pin) {
    H.EventDestroy(b->snap_ev[0]), H.EventDestroy(b->snap_ev[1]);
    H.HostFree(b->snap_pin);
  }
  if (b->snap_cs && H.StreamDestroy) H.StreamDestroy(b->snap_cs);
  free(b->cl_host);
  if (fl_ev) H.EventDestroy(fl_ev), fl_ev = NULL;
  fl_every = -2, fl_cnt = 0;
  if (b->prof) {
    for (uint32_t i = 0; i < b->g->n_ops; i++) H.EventDestroy(b->pev[i]);
    free(b->pev), free(b->pms);
  }
  route_stats_finish(b);
  free(b->hk), free(b->hv), free(b->d), free(b);
}

static void gpu_set_rope(backend *bk, uint32_t pos0, uint32_t n, const float *cos_tab, const float *sin_tab) {
  gpu_backend *b = (gpu_backend *)bk;
  const u32 h2 = b->m->n_rot / 2u;
  if (!n || pos0 + n > b->g->n_ctx) return;
  const size_t off = (size_t)pos0 * h2;
  const size_t bytes = (size_t)n * h2 * 4u;
  if (b->stage_pending && b->stage_ev) {
    HIP(H.EventSynchronize(b->stage_ev));
    b->stage_pending = 0;
  }
  const size_t need = bytes * 2u;
  if (need > b->stage_pin_cap) {
    if (b->stage_pin) H.HostFree(b->stage_pin), b->stage_pin = NULL, b->stage_pin_cap = 0u;
    size_t cap = need < 65536u ? 65536u : need;
    if (H.HostMalloc(&b->stage_pin, cap, 0) == 0 && b->stage_pin) b->stage_pin_cap = cap;
    else b->stage_pin = NULL, b->stage_pin_cap = 0u;
  }
  if (b->stage_pin) {
    if (!b->stage_ev) HIP(ie_event_create_notiming(&b->stage_ev));
    char *sp = (char *)b->stage_pin;
    memcpy(sp, cos_tab, bytes);
    memcpy(sp + bytes, sin_tab, bytes);
    HIP(H.MemcpyAsync(b->rcos + off, sp, bytes, hipMemcpyHostToDevice, cur_stream));
    HIP(H.MemcpyAsync(b->rsin + off, sp + bytes, bytes, hipMemcpyHostToDevice, cur_stream));
    HIP(H.EventRecord(b->stage_ev, cur_stream));
    b->stage_pending = 1;
  } else {
    HIP(H.Memcpy(b->rcos + off, cos_tab, bytes, hipMemcpyHostToDevice));
    HIP(H.Memcpy(b->rsin + off, sin_tab, bytes, hipMemcpyHostToDevice));
  }
}

typedef struct { void *va; void **hs; size_t nh, chunk, sz; } vis_vmm_rec;
static vis_vmm_rec vis_vmm[32];

int gpu_vis_ready(void) { return H.lib != NULL; }
void *gpu_vis_alloc(size_t bytes) {
  const size_t req = bytes ? bytes : 16u;
  /* Zero-VRAM fast path: borrow idle Inkling-2 LLM prefill arena (140-273 MiB) when
   * vision runs serialized before gen_run() -> 0.00 MiB extra VRAM even at peak! */
  if (vis_borrow_base && !vis_borrow_used && req <= vis_borrow_size) {
    HIP(H.DeviceSynchronize());
    vis_borrow_used = 1;
    return vis_borrow_base;
  }
  /* Standalone / fallback path: map fixed 4 MiB VMM chunks so repeated mixed resolutions
   * share one single fixed-size pool bucket instead of caching per-resolution slabs. */
  if (req >= (1u << 20) && H.MemAddressReserve && H.MemCreate && H.MemMap && H.MemSetAccess &&
      H.MemUnmap && H.MemRelease && H.MemAddressFree && H.MemGetAllocationGranularity &&
      !(getenv("IE_KV_VMM") && getenv("IE_KV_VMM")[0] == '0')) {
    int slot = -1;
    for (int i = 0; i < 32; i++) if (!vis_vmm[i].va) { slot = i; break; }
    if (slot >= 0) {
      const hipMemAllocProp prop = {1 /* pinned */, 0, 1 /* device */, 0, NULL, 0, 0, 0};
      const hipMemAccDesc acc = {1, 0, 3 /* read and write */};
      size_t gran = 0;
      if (H.MemGetAllocationGranularity(&gran, &prop, 0) == 0 && gran) {
        const size_t want_chunk = (size_t)4u << 20;
        const size_t chunk = (want_chunk + gran - 1u) / gran * gran;
        const size_t nh = (req + chunk - 1u) / chunk;
        const size_t sz = nh * chunk;
        void *va = NULL;
        void **hs = calloc(nh, sizeof(void *));
        if (hs && H.MemAddressReserve(&va, sz, 0, NULL, 0) == 0) {
          size_t k = 0;
          int ok = 1;
          for (; k < nh && ok; k++) {
            if (H.MemCreate(&hs[k], chunk, &prop, 0) != 0 ||
                H.MemMap((char *)va + k * chunk, chunk, 0, hs[k], 0) != 0) {
              ok = 0;
              break;
            }
          }
          if (ok && H.MemSetAccess(va, sz, &acc, 1) == 0) {
            vis_vmm[slot] = (vis_vmm_rec){va, hs, nh, chunk, sz};
            vram_trace("visvmm", sz);
            return va;
          }
          for (size_t j = 0; j < nh; j++) {
            if (hs[j]) {
              if (j < k) H.MemUnmap((char *)va + j * chunk, chunk);
              H.MemRelease(hs[j]);
            }
          }
          H.MemAddressFree(va, sz);
        }
        free(hs);
      }
    }
  }
  void *p = NULL;
  HIP(H.Malloc(&p, req));
  return p;
}
void gpu_vis_free(void *p) {
  if (!p) return;
  if (vis_borrow_used && p == vis_borrow_base) {
    vis_borrow_used = 0;
    return;
  }
  for (int i = 0; i < 32; i++) {
    if (vis_vmm[i].va == p) {
      for (size_t k = 0; k < vis_vmm[i].nh; k++) {
        HIP(H.MemUnmap((char *)vis_vmm[i].va + k * vis_vmm[i].chunk, vis_vmm[i].chunk));
        HIP(H.MemRelease(vis_vmm[i].hs[k]));
      }
      HIP(H.MemAddressFree(vis_vmm[i].va, vis_vmm[i].sz));
      free(vis_vmm[i].hs);
      vis_vmm[i] = (vis_vmm_rec){NULL, NULL, 0, 0, 0};
      vram_trace("visfre", 0);
      return;
    }
  }
  H.Free(p);
}
void gpu_vis_h2d(void *dst, const void *src, size_t bytes) {
  if (bytes) HIP(H.Memcpy(dst, src, bytes, hipMemcpyHostToDevice));
}
void gpu_vis_d2h(void *dst, const void *src, size_t bytes) {
  if (bytes) HIP(H.Memcpy(dst, src, bytes, hipMemcpyDeviceToHost));
}
void *gpu_vis_host_alloc(size_t bytes) {
  void *p = NULL;
  HIP(H.HostMalloc(&p, bytes ? bytes : 16u, 0u));
  return p;
}
void gpu_vis_host_free(void *p) {
  if (p) H.HostFree(p);
}
void *gpu_vis_stream_create(void) {
  hipStream_t st = NULL;
  HIP(H.StreamCreateWithFlags ? H.StreamCreateWithFlags(&st, 1u) : H.StreamCreate(&st));
  return (void *)st;
}
void gpu_vis_stream_destroy(void *st) {
  if (st && H.StreamDestroy) H.StreamDestroy((hipStream_t)st);
}
void *gpu_vis_event_create(void) {
  hipEvent_t ev = NULL;
  HIP(ie_event_create_notiming(&ev));
  return (void *)ev;
}
void gpu_vis_event_destroy(void *ev) {
  if (ev && H.EventDestroy) H.EventDestroy((hipEvent_t)ev);
}
void gpu_vis_h2d_async(void *dst, const void *src, size_t bytes, void *st) {
  if (bytes) HIP(H.MemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st ? (hipStream_t)st : cur_stream));
}
void gpu_vis_d2h_async(void *dst, const void *src, size_t bytes, void *st) {
  if (bytes) HIP(H.MemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, st ? (hipStream_t)st : cur_stream));
}
void gpu_vis_event_record(void *ev, void *st) {
  HIP(H.EventRecord((hipEvent_t)ev, st ? (hipStream_t)st : cur_stream));
}
void gpu_vis_event_sync(void *ev) {
  HIP(H.EventSynchronize((hipEvent_t)ev));
}
void gpu_vis_stream_wait(void *st, void *ev) {
  HIP(H.StreamWaitEvent(st ? (hipStream_t)st : cur_stream, (hipEvent_t)ev, 0u));
}
void gpu_vis_stream_sync(void *st) {
  HIP(H.StreamSynchronize(st ? (hipStream_t)st : cur_stream));
}
void *gpu_vis_load_mod(const char *path) {
  if (!H.lib || !path) return NULL;
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz <= 0) { fclose(f); return NULL; }
  void *buf = malloc((size_t)sz);
  if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  hipModule_t mod = NULL;
  hipError_t e = H.ModuleLoadData(&mod, buf);
  free(buf);
  return e == 0 ? (void *)mod : NULL;
}
void *gpu_vis_get_fn(void *mod, const char *name) {
  hipFunction_t fn = NULL;
  if (!mod || H.ModuleGetFunction(&fn, (hipModule_t)mod, name) != 0) return NULL;
  return (void *)fn;
}
void gpu_vis_unload_mod(void *mod) {
  if (mod && H.ModuleUnload) H.ModuleUnload((hipModule_t)mod);
}
void gpu_vis_launch(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void **args) {
  HIP(H.ModuleLaunchKernel((hipFunction_t)fn, gx, gy, gz, bx, by, bz, 0, cur_stream, args, NULL));
}
void gpu_vis_sync(void) {
  if (cur_stream && H.StreamSynchronize) HIP(H.StreamSynchronize(cur_stream));
  else HIP(H.DeviceSynchronize());
}
void gpu_vis_mem_info(size_t *free_b, size_t *total_b) {
  size_t fb = 0, tb = 0;
  if (H.lib && H.MemGetInfo) HIP(H.MemGetInfo(&fb, &tb));
  if (free_b) *free_b = fb;
  if (total_b) *total_b = tb;
}
int gpu_vis_dxgi_info(uint64_t *usage_out, uint64_t *budget_out) {
  return dxgi_local_mem(budget_out, usage_out);
}
