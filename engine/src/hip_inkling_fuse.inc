static u32 ink_r2_fuse(gpu_backend *b, u32 i, u32 i1, const u32 *toks, u32 T, u32 pos, u32 slot, u32 wfrom) {
  const graph *g = b->g;
  const model *m = b->m;
  const op *o0 = &g->ops[i];
  const int k0 = o0->kind;
  const int ctx_on = b->ink_graph_cap && T == 1u;
  const unsigned t1f = T == 1u ? ink_t1_fuse() : 0u;

  /* H38 (bit 91): Outer-layer host-backed VRAM SLRU expert cache across T=1, T=2..16, and T>=17. */
  if (__builtin_expect(b->moe_c_on && k0 == OP_GEMV_EXP, 0)) {
    const u32 mc = ink_moe_cache_exec(b, i, i1, T, pos);
    if (mc) return mc;
  }

  /* R7 Wave 4 bit 76 / R10 bit 107 NT / R72 H36b bit 145: [OP_GEMV_Q4K, OP_LOGIT_CAP] (T=1..8) */
  if (k0 == OP_GEMV_Q4K && !mk.rec && T >= 1u && T <= 8u && i + 1u < i1 &&
      ((b->ink_q4k_wave && b->d[i].w0 == b->ink_q4k_w0) ||
       b->k[K_INK_Q4K_HEAD_VER_NT_R10] || b->k[K_INK_GEMV_Q4K_HEAD_VER_R7]) && !o0->nv &&
      o0->w->rows > 0u && o0->w->nb > 0u && (o0->w->nb & 7u) == 0u && o0->boff == 0u) {
    const op *o1 = &g->ops[i + 1u];
    static int q4k_min_t = -1;
    if (q4k_min_t < 0) q4k_min_t = getenv("IE_INK_Q4K_HEAD_MIN_T") ? atoi(getenv("IE_INK_Q4K_HEAD_MIN_T")) : 1;
    if ((int)T >= q4k_min_t && o1->kind == OP_LOGIT_CAP && o1->a == o0->b && o1->aoff == 0u && o1->boff == 0u &&
        o1->n == o0->w->rows && (o1->b == o0->b || buf_disjoint(g, o0->a, o1->b))) {
      void *qw = b->d[i].w0, *qs = b->d[i].w1, *bias = b->d[i].bias;
      void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *y = b->arena + g->bufs[o1->b].off + o1->boff;
      void *res = o0->res >= 0 ? (b->arena + g->bufs[o0->res].off) : NULL;
      u32 rows = o0->w->rows, nb = o0->w->nb, TT = T;
      u32 xs = g->bufs[o0->a].stride, ys = g->bufs[o1->b].stride / 4u;
      u32 rs = o0->res >= 0 ? g->bufs[o0->res].stride / 4u : 0u;
      u32 unpad = o1->nh;
      float cap = o1->clamp;
      u32 gr = (rows + 31u) / 32u;
      void *fa[] = {&qw, &qs, &xq, &y, &rows, &nb, &bias, &res, &TT, &xs, &ys, &rs, &unpad, &cap};
      const int kh = (b->ink_q4k_wave && qw == b->ink_q4k_w0)
                         ? K_INK_Q4K_HEAD_WAVE_R13
                         : ((b->k[K_INK_Q4K_HEAD_VER_NT_R10] && rows >= 65536u)
                                ? K_INK_Q4K_HEAD_VER_NT_R10 : K_INK_GEMV_Q4K_HEAD_VER_R7);
      tr_span(g, i, 2u);
      launch(b, kh, gr >= 253u && gr <= 256u ? 257u : gr, fa);
      return 2u;
    }
  }

  /* Wave 11 R54 (H15 bit 110 + H19b bit 126 + R14 global Q4 bit 153 + R64 H21 SWA bit 125/143): [OP_REL_ATTN, OP_GATE(qo=aq)] -> fused attn+sigmoid_gate+q8 (elides att) */
  if (k0 == OP_REL_ATTN && !mk.rec && !b->kvq8 && !b->kvq4 && !b->tr_on && !ctx_on && T >= 1u && T <= 16u &&
      i + 1u < i1 && m->hd == 128u && o0->qstr == 16u && m->n_kv > 0u && o0->nh == m->n_kv * 3u &&
      (b->k[K_INK_REL_ATTN_DEC_GATE_Q8_R10] || b->k[K_INK_REL_ATTN_VER_GATE_Q8_R10] ||
       b->k[K_INK_REL_ATTN_VER_GLOB_WMMA_GATE_Q8_R10] || (T == 1u && o0->win == 0u && b->k[K_INK_REL_ATTN_DEC_GLOB_R11]) ||
       (T >= 2u && o0->win > 0u && (b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] ||
                                    b->k[K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16] ||
                                    b->k[K_INK_REL_ATTN_VER_SWA_WMMA_R11] || b->k[K_INK_REL_ATTN_VER_SWA_QT2_R11])) ||
       (b->ink_glob_kv_mode == 2 && o0->win == 0u && g->kv_len[o0->kvi] >= g->n_ctx))) {
    const op *o1 = &g->ops[i + 1u];
    const u32 nh = o0->nh, nkv = m->n_kv, hd = 128u, d_rel = 16u, qd = nh * hd;
    const u32 kvi = o0->kvi, kvlen = g->kv_len[kvi], relext = m->rel_extent, win = o0->win;
    const int is_glob_q4 = (b->ink_glob_kv_mode == 2 && win == 0u && kvlen >= g->n_ctx);
    if (o1->kind == OP_GATE && o1->a == o0->b && o1->aoff == 0u && o1->b >= 0 && o1->qo >= 0 &&
        o1->n == qd && kvlen > 0u && g->bufs[o0->b].last <= i + 1u &&
        buf_disjoint(g, o0->a, o1->qo) && buf_disjoint(g, o0->nq, o1->qo) &&
        buf_disjoint(g, o0->res, o1->qo) && buf_disjoint(g, o0->c, o1->qo) &&
        buf_disjoint(g, o1->b, o1->qo)) {
      if (__builtin_expect(b->kv_h2d_piped && kvi < 64u && b->kv_h2d_ev_valid[kvi], 0)) {
        HIP(H.StreamWaitEvent(cur_stream, b->kv_h2d_ev[kvi], 0));
        b->kv_h2d_ev_valid[kvi] = 0u;
      }
      void *A = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *NQ = b->arena + g->bufs[o0->nq].off;
      void *R = b->arena + g->bufs[o0->res].off;
      void *w0 = b->d[i].w0;
      void *kc = kv_ptr(b, 0, kvi, 0), *vc = kv_ptr(b, 1, kvi, 0);
      void *ag = b->arena + g->bufs[o1->b].off + o1->boff;
      void *oq = b->arena + g->bufs[o1->qo].off;
      void *out_p = gdump_on() ? (b->arena + g->bufs[o0->b].off + o0->boff) : NULL;
      const int h15m = ink_h15_mode();
      if (is_glob_q4) {
        u32 hd_u = hd, nh_u = nh, nkv_u = nkv, dr_u = d_rel, re_u = relext, win_u = win, kv_u = kvlen;
        u32 rot = b->ink_glob_kv_rot;
        if (T == 1u && (h15m & 1) && (((uintptr_t)A | (uintptr_t)ag) & 15u) == 0u && (((uintptr_t)oq) & 3u) == 0u) {
          const int k_q4w = b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] ? K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17
                                                                           : K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15;
          if (ink_q4_wmma_t1() && b->k[k_q4w] && b->at_part && b->at_count) {
            u32 qs = g->bufs[o0->a].stride, rs = g->bufs[o0->nq].stride, ss = g->bufs[o0->res].stride;
            u32 os = g->bufs[o0->b].stride, gs = g->bufs[o1->b].stride, oqs = g->bufs[o1->qo].stride;
            void *part_p = (void *)b->at_part;
            u32 np = pos + 1u, TT1 = 1u;
            u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
            u32 cap_sp = ink_q4_dec_maxsp();
            if (nsplit > cap_sp) nsplit = cap_sp;
            while (nsplit > 1u && (size_t)nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &out_p, &pos, &TT1, &kv_u, &hd_u, &nh_u, &nkv_u,
                          &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag, &oq, &gs, &oqs, &rot};
            tr_span(g, i, 2u);
            launch_t(b, k_q4w, nkv * nsplit, 1u, va);
            return 2u;
          }
          const int use_fast = b->k[K_INK_REL_ATTN_DEC_GLOB_Q4_FAST_R15] != NULL;
          const u32 cap_sp = ink_q4_dec_maxsp();
          const int use_atp = use_fast && cap_sp > 64u && b->at_part && ((size_t)nh * cap_sp * 130u <= b->at_part_floats);
          void *C = b->arena + g->bufs[o0->c].off;
          void *part_p = use_atp ? (void *)b->at_part : C;
          u32 np = pos + 1u;
          u32 max_sp = use_atp ? cap_sp : (u32)(g->bufs[o0->c].size / ((size_t)nh * (hd + 2u) * 4u));
          if (!use_atp && max_sp > 64u) max_sp = 64u;
          if (max_sp > cap_sp) max_sp = cap_sp;
          if (max_sp == 0u) max_sp = 1u;
          u32 nsplit = (np >= 128u && b->at_count) ? (np + 63u) / 64u : 1u;
          if (nsplit > max_sp) nsplit = max_sp;
          u32 ch = (np + nsplit - 1u) / nsplit;
          nsplit = (np + ch - 1u) / ch;
          void *fa[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &out_p, &pos, &kv_u, &hd_u, &nh_u, &nkv_u,
                        &dr_u, &re_u, &win_u, &nsplit, &ch, &b->at_count, &ag, &oq, &rot};
          tr_span(g, i, 2u);
          launch(b, use_fast ? K_INK_REL_ATTN_DEC_GLOB_Q4_FAST_R15 : K_INK_REL_ATTN_DEC_GLOB_Q4_R14, nkv * nsplit, fa);
          return 2u;
        } else if (T >= 2u && (h15m & 6) && b->at_part && b->at_count) {
          u32 qs = g->bufs[o0->a].stride, rs = g->bufs[o0->nq].stride, ss = g->bufs[o0->res].stride;
          u32 os = g->bufs[o0->b].stride, gs = g->bufs[o1->b].stride, oqs = g->bufs[o1->qo].stride;
          if ((((uintptr_t)A | (uintptr_t)ag) & 15u) == 0u && (((uintptr_t)oq) & 3u) == 0u &&
              ((qs | os | gs) & 15u) == 0u && (oqs & 3u) == 0u) {
            void *part_p = (void *)b->at_part;
            if (b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] || b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15]) {
              const int k_q4w = b->k[K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17] ? K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_FAST_R17
                                                                               : K_INK_REL_ATTN_VER_GLOB_Q4_WMMA_R15;
              tr_span(g, i, 2u);
              for (u32 s0 = 0u; s0 < T; s0 += 8u) {
                u32 sT = (T - s0 > 8u) ? 8u : (T - s0);
                u32 spos = pos + s0;
                void *A_s = (char *)A + (size_t)s0 * qs;
                void *NQ_s = (char *)NQ + (size_t)s0 * rs;
                void *R_s = (char *)R + (size_t)s0 * ss;
                void *out_s = out_p ? ((char *)out_p + (size_t)s0 * os) : NULL;
                void *ag_s = (char *)ag + (size_t)s0 * gs;
                void *oq_s = (char *)oq + (size_t)s0 * oqs;
                u32 np = spos + sT;
                u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
                u32 vcap = ink_q4_ver_maxsp();
                if (nsplit > vcap) nsplit = vcap;
                while (nsplit > 1u && (size_t)sT * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
                void *va[] = {&A_s, &kc, &vc, &NQ_s, &w0, &R_s, &part_p, &out_s, &spos, &sT, &kv_u, &hd_u, &nh_u, &nkv_u,
                              &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag_s, &oq_s, &gs, &oqs, &rot};
                launch_t(b, k_q4w, nkv * nsplit, 1u, va);
              }
              return 2u;
            } else {
              u32 np = pos + T;
              u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
              if (nsplit > 64u) nsplit = 64u;
              while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
              u32 TT = T;
              void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &out_p, &pos, &TT, &kv_u, &hd_u, &nh_u, &nkv_u,
                            &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag, &oq, &gs, &oqs, &rot};
              tr_span(g, i, 2u);
              launch_t(b, K_INK_REL_ATTN_VER_GLOB_Q4_R14, nkv * nsplit, (T + 3u) / 4u, va);
              return 2u;
            }
          }
        }
      } else if (T == 1u && (h15m & 1) && (((uintptr_t)A | (uintptr_t)ag) & 15u) == 0u && (((uintptr_t)oq) & 3u) == 0u) {
        const int kd = (win == 0u && b->k[K_INK_REL_ATTN_DEC_GLOB_R11]) ? K_INK_REL_ATTN_DEC_GLOB_R11
                     : (b->k[K_INK_REL_ATTN_DEC_GATE_Q8_R10] ? K_INK_REL_ATTN_DEC_GATE_Q8_R10 : -1);
        if (kd >= 0) {
          void *C = b->arena + g->bufs[o0->c].off;
          u32 np = (win > 0u && pos + 1u > win) ? win : (pos + 1u);
          u32 max_sp = (u32)(g->bufs[o0->c].size / ((size_t)nh * (hd + 2u) * 4u));
          if (max_sp > 64u) max_sp = 64u;
          if (max_sp == 0u) max_sp = 1u;
          u32 nsplit = (np >= 128u && b->at_count) ? (np + 63u) / 64u : 1u;
          if (nsplit > max_sp) nsplit = max_sp;
          u32 ch = (np + nsplit - 1u) / nsplit;
          nsplit = (np + ch - 1u) / ch;
          u32 hd_u = hd, nh_u = nh, nkv_u = nkv, dr_u = d_rel, re_u = relext, win_u = win, kv_u = kvlen;
          void *fa[] = {&A, &kc, &vc, &NQ, &w0, &R, &C, &out_p, &pos, &kv_u, &hd_u, &nh_u, &nkv_u,
                        &dr_u, &re_u, &win_u, &nsplit, &ch, &b->at_count, &ag, &oq};
          tr_span(g, i, 2u);
          launch(b, kd, nkv * nsplit, fa);
          return 2u;
        }
      } else if (T >= 2u && b->at_part && b->at_count) {
        u32 qs = g->bufs[o0->a].stride, rs = g->bufs[o0->nq].stride, ss = g->bufs[o0->res].stride;
        u32 os = g->bufs[o0->b].stride, gs = g->bufs[o1->b].stride, oqs = g->bufs[o1->qo].stride;
        if ((((uintptr_t)A | (uintptr_t)ag) & 15u) == 0u && (((uintptr_t)oq) & 3u) == 0u &&
            ((qs | os | gs) & 15u) == 0u && (oqs & 3u) == 0u) {
          u32 hd_u = hd, nh_u = nh, nkv_u = nkv, dr_u = d_rel, re_u = relext, win_u = win, kv_u = kvlen;
          void *part_p = (void *)b->at_part;
          if (win == 0u && pos >= 2048u && T <= (ink_ver_slice8() ? 16u : 8u) && (h15m & 2) &&
              b->k[K_INK_REL_ATTN_VER_GLOB_WMMA_GATE_Q8_R10]) {
            tr_span(g, i, 2u);
            for (u32 s0 = 0u; s0 < T; s0 += 8u) {
              u32 sT = (T - s0 > 8u) ? 8u : (T - s0);
              u32 spos = pos + s0;
              void *A_s = (char *)A + (size_t)s0 * qs;
              void *NQ_s = (char *)NQ + (size_t)s0 * rs;
              void *R_s = (char *)R + (size_t)s0 * ss;
              void *B_s = out_p ? ((char *)out_p + (size_t)s0 * os) : NULL;
              void *ag_s = (char *)ag + (size_t)s0 * gs;
              void *oq_s = (char *)oq + (size_t)s0 * oqs;
              u32 np = spos + sT;
              u32 nsplit = (np >= 256u) ? (np + 255u) / 256u : 1u;
              if (nsplit > 64u) nsplit = 64u;
              while (nsplit > 1u && (size_t)sT * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
              void *va[] = {&A_s, &kc, &vc, &NQ_s, &w0, &R_s, &part_p, &B_s, &spos, &sT, &kv_u, &hd_u, &nh_u, &nkv_u,
                            &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag_s, &oq_s, &gs, &oqs};
              launch_t(b, K_INK_REL_ATTN_VER_GLOB_WMMA_GATE_Q8_R10, nkv * nsplit, 1u, va);
            }
            return 2u;
          } else if (win > 0u && ink_h21_fuse_gate() &&
                     ((ink_h21_mode() == 1 && (b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_WMMA_R11]) && T <= 8u) ||
                      (ink_h21_mode() == 2 && (b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_QT2_R11]) && T <= 16u) ||
                      (ink_h21_mode() == 3 && b->k[K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16] && T <= 16u))) {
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
            u32 TT = T;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &out_p, &pos, &TT, &kv_u, &hd_u, &nh_u, &nkv_u,
                          &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag, &oq, &gs, &oqs};
            tr_span(g, i, 2u);
            if (use_qtile_ex) launch_t(b, K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16, nkv * nsplit, (T + 3u) / 4u, va);
            else if (use_wmma) launch_t(b, b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] ? K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16 : K_INK_REL_ATTN_VER_SWA_WMMA_R11, nkv * nsplit, 1u, va);
            else launch_t(b, b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] ? K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16 : K_INK_REL_ATTN_VER_SWA_QT2_R11, nkv * nsplit, (T + 1u) / 2u, va);
            return 2u;
          } else if ((h15m & 4) && b->k[K_INK_REL_ATTN_VER_GATE_Q8_R10] &&
                     !(win > 0u && !ink_h21_fuse_gate() &&
                       (b->k[K_INK_REL_ATTN_VER_SWA_WMMA_EXACT_R16] || b->k[K_INK_REL_ATTN_VER_SWA_QT2_EXACT_R16] ||
                        b->k[K_INK_REL_ATTN_VER_SWA_QTILE_EXACT_R16]))) {
            u32 np = (win > 0u && pos + T > win) ? win : (pos + T);
            u32 nsplit = (np >= 128u) ? (np + 63u) / 64u : 1u;
            if (nsplit > 64u) nsplit = 64u;
            while (nsplit > 1u && (size_t)T * nh * nsplit * 130u > b->at_part_floats) nsplit >>= 1u;
            u32 TT = T;
            void *va[] = {&A, &kc, &vc, &NQ, &w0, &R, &part_p, &out_p, &pos, &TT, &kv_u, &hd_u, &nh_u, &nkv_u,
                          &dr_u, &re_u, &win_u, &nsplit, &qs, &rs, &ss, &os, &b->at_count, &ag, &oq, &gs, &oqs};
            tr_span(g, i, 2u);
            launch_t(b, K_INK_REL_ATTN_VER_GATE_Q8_R10, nkv * nsplit, T, va);
            return 2u;
          }
        }
      }
    }
  }

  /* R6 bit 50 (Exp #2): 2 adjacent K=2 OP_ATTN_RES bank reads (msg_qm, msg_kv) -> ie_inkling_attn_res_4out_r6 */
  if (k0 == OP_ATTN_RES && i + 1u < i1 && b->k[K_INK_ATTN_RES_4OUT_R6] && mk_ok_k(K_INK_ATTN_RES_4OUT_R6)) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_ATTN_RES && o0->c < 0 && o1->c < 0 && o0->a >= 0 && o0->a == o1->a && o0->aoff == o1->aoff &&
        o0->nh == o1->nh && o0->qstr == 2u && o1->qstr == 2u && o0->n == o1->n && o0->nh >= 1u && o0->nh <= 64u &&
        o0->n >= 1u && o0->b >= 0 && o1->b >= 0 &&
        buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b)) {
      void *a = b->arena + g->bufs[o0->a].off + o0->aoff, *c_nul = NULL;
      float *q0 = (float *)b->d[i].w0 + o0->roff;
      float *q1 = (float *)b->d[i + 1u].w0 + o1->roff;
      void *b0 = b->arena + g->bufs[o0->b].off + o0->boff;
      void *b1 = b->arena + g->bufs[o1->b].off + o1->boff;
      u32 M = o0->nh, n = o0->n;
      float eps = m->eps;
      u32 as = g->bufs[o0->a].stride, cs = 0u, bs0 = g->bufs[o0->b].stride, bs1 = g->bufs[o1->b].stride;
      const int al_ok = (n & 3u) != 0u || (
          ((uintptr_t)a & 15u) == 0u && ((uintptr_t)q0 & 15u) == 0u && ((uintptr_t)q1 & 15u) == 0u &&
          ((uintptr_t)b0 & 15u) == 0u && ((uintptr_t)b1 & 15u) == 0u &&
          (T == 1u || ((as | bs0 | bs1) & 15u) == 0u));
      if (al_ok) {
        void *args[] = {&a, &c_nul, &q0, &q1, &b0, &b1, &M, &n, &eps, &as, &cs, &bs0, &bs1};
        tr_span(g, i, 2u);
        launch_t(b, K_INK_ATTN_RES_4OUT_R6, 1u, T, args);
        return 2u;
      }
    }
  }

  /* R62 (H17 bit 122 / exact rescue bit 142): 1-launch persistent MLP loop controller [opt OP_ATTN_RES + 8-op LC] */
  if ((k0 == OP_ATTN_RES || (k0 == OP_RMSNORM && o0->v == &m->ones_dim)) &&
      !ctx_on && !mk.rec && !b->ink_sp_poisoned && T >= 1u && T <= 8u &&
      (b->k[K_INK_LC_PIPE_MLP_EXACT_R16] || b->k[K_INK_LC_PIPE_MLP_R11]) && b->ink_sp_sync) {
    const int k_lc_mlp = b->k[K_INK_LC_PIPE_MLP_EXACT_R16] ? K_INK_LC_PIPE_MLP_EXACT_R16 : K_INK_LC_PIPE_MLP_R11;
    const int has_ar = (k0 == OP_ATTN_RES);
    const u32 n_span = has_ar ? 9u : 8u;
    if (i + n_span - 1u < i1) {
      const op *oar = has_ar ? o0 : NULL;
      const u32 ib0 = has_ar ? (i + 1u) : i;
      const op *r0 = &g->ops[ib0], *r1 = &g->ops[ib0 + 1u], *rq = &g->ops[ib0 + 2u];
      const op *od = &g->ops[ib0 + 3u], *oq = &g->ops[ib0 + 4u], *og = &g->ops[ib0 + 5u];
      const op *ol = &g->ops[ib0 + 6u], *on = &g->ops[ib0 + 7u];
      int ok = (r0->kind == OP_RMSNORM && r1->kind == OP_RMSNORM && rq->kind == OP_QUANT &&
                od->kind == OP_GEMV_Q8 && oq->kind == OP_QUANT && og->kind == OP_GEMV_Q8 &&
                ol->kind == OP_LOOP_GATE && on->kind == OP_RMSNORM &&
                r0->v == &m->ones_dim && r1->v == &m->ones_dim && r0->qo < 0 && r1->qo < 0 &&
                r0->n == 2304u && r1->n == 2304u && rq->n == 4608u &&
                r0->b >= 0 && r0->b == r1->b && r0->b == rq->a &&
                r0->boff == 0u && r1->boff == 2304u * 4u && rq->aoff == 0u && rq->boff == 0u &&
                od->a == rq->b && od->aoff == 0u && !od->v && od->res < 0 && !od->nv &&
                od->w->nb == 144u && od->w->rows == 64u &&
                oq->a == od->b && oq->n == 64u && oq->boff == 0u &&
                og->a == oq->b && og->aoff == 0u && og->boff == 0u && !og->v && og->res < 0 && !og->nv &&
                og->w->nb == 2u && og->w->rows == 4608u &&
                ol->gt == og->b && ol->gtoff == 0u && ol->boff == 0u && ol->n == 2304u &&
                ol->a == r0->a && ol->aoff == r0->aoff && ol->c == r1->a && ol->coff == r1->aoff &&
                on->a == ol->b && on->aoff == 0u && on->boff == 0u && on->n == 2304u && on->v && on->qo >= 0);
      if (ok && has_ar) {
        if (oar->qstr != 1u || oar->c < 0 || oar->n != 2304u || oar->nh < 1u || oar->nh > 32u ||
            oar->b != r0->a || oar->boff != r0->aoff || r0->aoff != 0u)
          ok = 0;
      }
      if (ok) {
        void *blk_p = (has_ar && oar->a >= 0) ? (b->arena + g->bufs[oar->a].off + oar->aoff) : NULL;
        void *cinp_p = has_ar ? (b->arena + g->bufs[oar->c].off + oar->coff) : NULL;
        void *arq_p = has_ar ? (void *)((float *)b->d[i].w0 + oar->roff) : NULL;
        void *fres_p = b->arena + g->bufs[r0->a].off + r0->aoff;
        void *msg_p = b->arena + g->bufs[r1->a].off + r1->aoff;
        void *cq_p = b->arena + g->bufs[rq->b].off + rq->boff;
        void *qwd_p = b->d[ib0 + 3u].w0, *qsd_p = b->d[ib0 + 3u].w1;
        void *h_p = b->arena + g->bufs[od->b].off + od->boff;
        void *qwf_p = b->d[ib0 + 5u].w0, *qsf_p = b->d[ib0 + 5u].w1;
        void *minp_p = b->arena + g->bufs[ol->b].off + ol->boff;
        void *nw_p = b->d[ib0 + 7u].w0;
        void *ffn_in_p = (on->dead_b && deadb_on()) ? NULL : (b->arena + g->bufs[on->b].off + on->boff);
        void *ffn_q8_p = b->arena + g->bufs[on->qo].off;
        u32 bs_blk = (has_ar && oar->a >= 0) ? g->bufs[oar->a].stride : 0u;
        u32 cs_inp = has_ar ? g->bufs[oar->c].stride : 0u;
        u32 fs = g->bufs[r0->a].stride, ms = g->bufs[r1->a].stride, cqs = g->bufs[rq->b].stride;
        u32 hs = g->bufs[od->b].stride, ts = g->bufs[ol->b].stride;
        u32 ys = g->bufs[on->b].stride, qso = g->bufs[on->qo].stride;
        u32 ng = ink_h17_ng(), M_ar = has_ar ? oar->nh : 0u, dim = 2304u, nb_dn = 144u, rank = 64u, TT = T;
        u32 flags = 0u;
        float eps = m->eps;
        uint64_t bt = 0ull, kt = 0ull;
        if (((uintptr_t)fres_p & 15u) == 0u && ((uintptr_t)msg_p & 15u) == 0u &&
            ((uintptr_t)minp_p & 15u) == 0u && ((uintptr_t)nw_p & 15u) == 0u &&
            (!ffn_in_p || ((uintptr_t)ffn_in_p & 15u) == 0u) &&
            (!blk_p || ((uintptr_t)blk_p & 15u) == 0u) && (!cinp_p || ((uintptr_t)cinp_p & 15u) == 0u) &&
            (!arq_p || ((uintptr_t)arq_p & 15u) == 0u)) {
          if (!b->ink_h17_probed) {
            u32 pflags = 4u;
            void *pa[] = {&blk_p, &cinp_p, &arq_p, &fres_p, &msg_p, &cq_p,
                          &qwd_p, &qsd_p, &h_p, &qwf_p, &qsf_p, &minp_p, &nw_p, &ffn_in_p, &ffn_q8_p,
                          &b->ink_sp_sync, &ng, &M_ar, &dim, &nb_dn, &rank, &TT, &pflags, &eps,
                          &bs_blk, &cs_inp, &fs, &ms, &cqs, &hs, &ts, &ys, &qso, &bt, &kt};
            launch(b, k_lc_mlp, ng, pa);
            HIP(H.StreamSynchronize(cur_stream));
            u32 pf = 0u;
            HIP(H.Memcpy(&pf, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost));
            b->ink_h17_probed = 1;
            if (pf != 0u) {
              b->ink_sp_poisoned = 1;
              fprintf(stderr, "gpu: H17 persistent co-residency probe FAILED (flag=%u) -> latching off\n", pf);
            }
          }
          if (!b->ink_sp_poisoned) {
            void *fa[] = {&blk_p, &cinp_p, &arq_p, &fres_p, &msg_p, &cq_p,
                          &qwd_p, &qsd_p, &h_p, &qwf_p, &qsf_p, &minp_p, &nw_p, &ffn_in_p, &ffn_q8_p,
                          &b->ink_sp_sync, &ng, &M_ar, &dim, &nb_dn, &rank, &TT, &flags, &eps,
                          &bs_blk, &cs_inp, &fs, &ms, &cqs, &hs, &ts, &ys, &qso, &bt, &kt};
            b->ink_sp_used = 1;
            tr_span(g, i, n_span);
            launch(b, k_lc_mlp, ng, fa);
            return n_span;
          }
        }
      }
    }
  }

  /* R62 (H17 bit 122 / exact rescue bit 142): 1-launch persistent 3-controller attention loop pipeline (24 ops -> 1 launch) */
  if (k0 == OP_RMSNORM && o0->v == &m->ones_dim && !ctx_on && !mk.rec && !b->ink_sp_poisoned &&
      T >= 1u && T <= 8u && i + 23u < i1 &&
      (b->k[K_INK_LC_PIPE_ATTN_EXACT_R16] || b->k[K_INK_LC_PIPE_ATTN_R11]) && b->ink_sp_sync) {
    const int k_lc_attn = b->k[K_INK_LC_PIPE_ATTN_EXACT_R16] ? K_INK_LC_PIPE_ATTN_EXACT_R16 : K_INK_LC_PIPE_ATTN_R11;
    void *inp[3], *msg[3], *cq[3], *qwd[3], *qsd[3], *h[3], *qwf[3], *qsf[3], *tmp[3], *nw[3], *ny[3], *nq[3];
    u32 is[3], ms[3], cqs = 0u, hs = 0u, ts = 0u, ys = 0u, qso = 0u;
    int ok = 1;
    for (u32 c = 0u; ok && c < 3u; c++) {
      const op *r0 = &g->ops[i + 3u * c], *r1 = &g->ops[i + 3u * c + 1u], *rq = &g->ops[i + 3u * c + 2u];
      const op *od = &g->ops[i + 9u + c];
      const op *oq = &g->ops[i + 12u + 3u * c], *og = &g->ops[i + 13u + 3u * c], *ol = &g->ops[i + 14u + 3u * c];
      const op *on = &g->ops[i + 21u + c];
      if (r0->kind != OP_RMSNORM || r1->kind != OP_RMSNORM || rq->kind != OP_QUANT ||
          od->kind != OP_GEMV_Q8 || oq->kind != OP_QUANT || og->kind != OP_GEMV_Q8 ||
          ol->kind != OP_LOOP_GATE || on->kind != OP_RMSNORM ||
          r0->v != &m->ones_dim || r1->v != &m->ones_dim || r0->qo >= 0 || r1->qo >= 0 ||
          r0->n != 2304u || r1->n != 2304u || rq->n != 4608u ||
          r0->b < 0 || r0->b != r1->b || r0->b != rq->a ||
          r0->boff != 0u || r1->boff != 2304u * 4u || rq->aoff != 0u || rq->boff != 0u ||
          od->a != rq->b || od->aoff != 0u || od->v || od->res >= 0 || od->nv ||
          od->w->nb != 144u || od->w->rows != 64u ||
          oq->a != od->b || oq->n != 64u || oq->boff != 0u ||
          og->a != oq->b || og->aoff != 0u || og->boff != 0u || og->v || og->res >= 0 || og->nv ||
          og->w->nb != 2u || og->w->rows != 4608u ||
          ol->gt != og->b || ol->gtoff != 0u || ol->boff != 0u || ol->n != 2304u ||
          ol->a != r0->a || ol->aoff != r0->aoff || ol->c != r1->a || ol->coff != r1->aoff ||
          on->a != ol->b || on->aoff != 0u || on->boff != 0u || on->n != 2304u || !on->v || on->qo < 0) {
        ok = 0; break;
      }
      inp[c] = b->arena + g->bufs[r0->a].off + r0->aoff;
      msg[c] = b->arena + g->bufs[r1->a].off + r1->aoff;
      cq[c] = b->arena + g->bufs[rq->b].off + rq->boff;
      qwd[c] = b->d[i + 9u + c].w0; qsd[c] = b->d[i + 9u + c].w1;
      h[c] = b->arena + g->bufs[od->b].off + od->boff;
      qwf[c] = b->d[i + 13u + 3u * c].w0; qsf[c] = b->d[i + 13u + 3u * c].w1;
      tmp[c] = b->arena + g->bufs[ol->b].off + ol->boff;
      nw[c] = b->d[i + 21u + c].w0;
      ny[c] = (on->dead_b && deadb_on()) ? NULL : (b->arena + g->bufs[on->b].off + on->boff);
      nq[c] = b->arena + g->bufs[on->qo].off;
      is[c] = g->bufs[r0->a].stride; ms[c] = g->bufs[r1->a].stride;
      if (c == 0u) {
        cqs = g->bufs[rq->b].stride; hs = g->bufs[od->b].stride; ts = g->bufs[ol->b].stride;
        ys = g->bufs[on->b].stride; qso = g->bufs[on->qo].stride;
      } else if (g->bufs[rq->b].stride != cqs || g->bufs[od->b].stride != hs ||
                 g->bufs[ol->b].stride != ts || g->bufs[on->b].stride != ys ||
                 g->bufs[on->qo].stride != qso) {
        ok = 0; break;
      }
      if (((uintptr_t)inp[c] & 15u) != 0u || ((uintptr_t)msg[c] & 15u) != 0u ||
          ((uintptr_t)tmp[c] & 15u) != 0u || ((uintptr_t)nw[c] & 15u) != 0u ||
          (ny[c] && ((uintptr_t)ny[c] & 15u) != 0u)) { ok = 0; break; }
    }
    if (ok) {
      u32 ng = ink_h17_ng(), dim = 2304u, nb_dn = 144u, rank = 64u, TT = T;
      u32 shared = (inp[0] == inp[1] && inp[0] == inp[2] && (T == 1u || (is[0] == is[1] && is[0] == is[2]))) ? 1u : 0u;
      float eps = m->eps;
      uint64_t bt = 0ull, kt = 0ull;
      if (!b->ink_h17_probed) {
        u32 pflags = 4u;
        void *pa[] = {
            &inp[0], &msg[0], &cq[0], &qwd[0], &qsd[0], &h[0], &qwf[0], &qsf[0], &tmp[0], &nw[0], &ny[0], &nq[0],
            &inp[1], &msg[1], &cq[1], &qwd[1], &qsd[1], &h[1], &qwf[1], &qsf[1], &tmp[1], &nw[1], &ny[1], &nq[1],
            &inp[2], &msg[2], &cq[2], &qwd[2], &qsd[2], &h[2], &qwf[2], &qsf[2], &tmp[2], &nw[2], &ny[2], &nq[2],
            &b->ink_sp_sync, &ng, &dim, &nb_dn, &rank, &TT, &pflags, &eps,
            &is[0], &is[1], &is[2], &ms[0], &ms[1], &ms[2], &cqs, &hs, &ts, &ys, &qso, &bt, &kt};
        launch(b, k_lc_attn, ng, pa);
        HIP(H.StreamSynchronize(cur_stream));
        u32 pf = 0u;
        HIP(H.Memcpy(&pf, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost));
        b->ink_h17_probed = 1;
        if (pf != 0u) {
          b->ink_sp_poisoned = 1;
          fprintf(stderr, "gpu: H17 attn persistent co-residency probe FAILED (flag=%u) -> latching off\n", pf);
        }
      }
      if (!b->ink_sp_poisoned) {
        void *fa[] = {
            &inp[0], &msg[0], &cq[0], &qwd[0], &qsd[0], &h[0], &qwf[0], &qsf[0], &tmp[0], &nw[0], &ny[0], &nq[0],
            &inp[1], &msg[1], &cq[1], &qwd[1], &qsd[1], &h[1], &qwf[1], &qsf[1], &tmp[1], &nw[1], &ny[1], &nq[1],
            &inp[2], &msg[2], &cq[2], &qwd[2], &qsd[2], &h[2], &qwf[2], &qsf[2], &tmp[2], &nw[2], &ny[2], &nq[2],
            &b->ink_sp_sync, &ng, &dim, &nb_dn, &rank, &TT, &shared, &eps,
            &is[0], &is[1], &is[2], &ms[0], &ms[1], &ms[2], &cqs, &hs, &ts, &ys, &qso, &bt, &kt};
        b->ink_sp_used = 1;
        tr_span(g, i, 24u);
        launch(b, k_lc_attn, ng, fa);
        return 24u;
      }
    }
  }

  /* R7 Fusion E2 bit 67 / R75 H12 bit 151: non-loop [OP_ATTN_RES(K=1..3, n=2304), K x OP_RMSNORM[+Q8]] */
  if (k0 == OP_ATTN_RES && !mk.rec &&
      (b->k[K_INK_ATTN_RES_NORM_Q8_R7] || (T >= 17u && ink_pf_polish_r13_want() && b->k[K_INK_ATTN_RES_NORM_Q8_PF_R13])) &&
      o0->n == 2304u && o0->nh >= 1u && o0->nh <= 32u && o0->qstr >= 1u && o0->qstr <= 3u &&
      o0->b >= 0 && i + o0->qstr < i1 && g->bufs[o0->b].last <= i + o0->qstr) {
    const u32 K = o0->qstr, M = o0->nh, n = 2304u;
    void *nw[3] = {NULL, NULL, NULL}, *ny[3] = {NULL, NULL, NULL}, *nq[3] = {NULL, NULL, NULL};
    u32 ys[3] = {0u, 0u, 0u}, qs[3] = {0u, 0u, 0u};
    int yb[3] = {-1, -1, -1}, qb[3] = {-1, -1, -1};
    int ok = 1;
    for (u32 k = 0u; ok && k < K; k++) {
      const op *rn = &g->ops[i + 1u + k];
      if (rn->kind != OP_RMSNORM || rn->a != o0->b || rn->aoff != k * 2304u * 4u ||
          rn->n != 2304u || !rn->v || rn->v == &m->ones_dim || rn->boff != 0u) {
        ok = 0; break;
      }
      nw[k] = b->d[i + 1u + k].w0;
      const int y_dead = rn->dead_b && deadb_on();
      if (!y_dead && rn->b >= 0) {
        ny[k] = b->arena + g->bufs[rn->b].off + rn->boff;
        yb[k] = rn->b;
        ys[k] = g->bufs[rn->b].stride;
      }
      if (rn->qo >= 0) {
        nq[k] = b->arena + g->bufs[rn->qo].off;
        qb[k] = rn->qo;
        qs[k] = g->bufs[rn->qo].stride;
      }
      if ((!ny[k] && !nq[k]) || ((uintptr_t)nw[k] & 15u) != 0u ||
          (ny[k] && ((uintptr_t)ny[k] & 15u) != 0u) ||
          (nq[k] && ((uintptr_t)nq[k] & 3u) != 0u) ||
          (T > 1u && ((ny[k] && (ys[k] & 15u) != 0u) || (nq[k] && (qs[k] & 3u) != 0u)))) {
        ok = 0; break;
      }
    }
    if (ok) {
      int outb[6] = {yb[0], yb[1], yb[2], qb[0], qb[1], qb[2]};
      for (int a = 0; ok && a < 6; a++) {
        if (outb[a] < 0) continue;
        if (o0->a >= 0 && !buf_disjoint(g, o0->a, outb[a])) ok = 0;
        if (o0->c >= 0 && !buf_disjoint(g, o0->c, outb[a])) ok = 0;
        for (int d = a + 1; ok && d < 6; d++)
          if (outb[d] >= 0 && !buf_disjoint(g, outb[a], outb[d])) ok = 0;
      }
    }
    if (ok) {
      void *a_p = o0->a >= 0 ? (b->arena + g->bufs[o0->a].off + o0->aoff) : NULL;
      void *c_p = o0->c >= 0 ? (b->arena + g->bufs[o0->c].off + o0->coff) : NULL;
      float *Qp = (float *)b->d[i].w0 + o0->roff;
      u32 as = o0->a >= 0 ? g->bufs[o0->a].stride : 0u;
      u32 cs = o0->c >= 0 ? g->bufs[o0->c].stride : 0u;
      int has_c = o0->c >= 0;
      float eps = m->eps;
      if ((!a_p || ((uintptr_t)a_p & 15u) == 0u) && (!has_c || ((uintptr_t)c_p & 15u) == 0u) &&
          ((uintptr_t)Qp & 15u) == 0u &&
          (T == 1u || ((!a_p || (as & 15u) == 0u) && (!has_c || (cs & 15u) == 0u)))) {
        u32 M_u = M, K_u = K, n_u = n;
        void *fa[] = {&a_p, &c_p, &Qp,
                      &nw[0], &ny[0], &nq[0], &nw[1], &ny[1], &nq[1], &nw[2], &ny[2], &nq[2],
                      &M_u, &K_u, &n_u, &eps,
                      &as, &cs, &ys[0], &qs[0], &ys[1], &qs[1], &ys[2], &qs[2], &has_c};
        tr_span(g, i, 1u + K);
        launch_t(b, (T >= 17u && ink_pf_polish_r13_want() && b->k[K_INK_ATTN_RES_NORM_Q8_PF_R13])
                        ? K_INK_ATTN_RES_NORM_Q8_PF_R13 : K_INK_ATTN_RES_NORM_Q8_R7, 1u, T, fa);
        return 1u + K;
      }
    }
  }

  /* R6 bit 51 (Exp #2): 3x (or 1x MLP) [OP_RMSNORM(ones), OP_RMSNORM(ones), OP_QUANT(2*dim)] -> ie_inkling_lc_prenorm_q8_4x_r6 */
  if (k0 == OP_RMSNORM && b->k[K_INK_LC_PRENORM_Q8_4X_R6] && mk_ok_k(K_INK_LC_PRENORM_Q8_4X_R6) && o0->v == &m->ones_dim) {
    for (u32 nc = 3u; nc >= 1u; nc = (nc == 3u) ? 1u : 0u) {
      if (i + 3u * nc - 1u >= i1) continue;
      void *inp[4] = {NULL, NULL, NULL, NULL}, *msg[4] = {NULL, NULL, NULL, NULL}, *q[4] = {NULL, NULL, NULL, NULL};
      u32 is[4] = {0, 0, 0, 0}, ms[4] = {0, 0, 0, 0}, dim = o0->n, qs = 0u;
      int ib[4] = {-1, -1, -1, -1}, mb[4] = {-1, -1, -1, -1}, qb[4] = {-1, -1, -1, -1};
      int ok = (dim >= 32u && (dim & 31u) == 0u);
      for (u32 c = 0u; ok && c < nc; c++) {
        const op *r0 = &g->ops[i + 3u * c], *r1 = &g->ops[i + 3u * c + 1u], *rq = &g->ops[i + 3u * c + 2u];
        if (r0->kind != OP_RMSNORM || r1->kind != OP_RMSNORM || rq->kind != OP_QUANT ||
            r0->v != &m->ones_dim || r1->v != &m->ones_dim || r0->qo >= 0 || r1->qo >= 0 ||
            r0->b < 0 || r0->b != r1->b || r0->b != rq->a ||
            r0->boff != 0u || r1->boff != dim * 4u || rq->aoff != 0u || rq->boff != 0u ||
            r0->n != dim || r1->n != dim || rq->n != 2u * dim) { ok = 0; break; }
        ib[c] = r0->a; mb[c] = r1->a; qb[c] = rq->b;
        inp[c] = b->arena + g->bufs[r0->a].off + r0->aoff;
        msg[c] = b->arena + g->bufs[r1->a].off + r1->aoff;
        q[c] = b->arena + g->bufs[rq->b].off + rq->boff;
        is[c] = g->bufs[r0->a].stride; ms[c] = g->bufs[r1->a].stride;
        if (c == 0u) qs = g->bufs[rq->b].stride;
        else if (g->bufs[rq->b].stride != qs) { ok = 0; break; }
        if (((uintptr_t)inp[c] & 15u) != 0u || ((uintptr_t)msg[c] & 15u) != 0u || ((uintptr_t)q[c] & 3u) != 0u) { ok = 0; break; }
        if (T > 1u && (((is[c] | ms[c]) & 15u) != 0u || (qs & 3u) != 0u)) { ok = 0; break; }
      }
      for (u32 a = 0u; ok && a < nc; a++)
        for (u32 d = 0u; ok && d < nc; d++) {
          if (a != d && !buf_disjoint(g, qb[a], qb[d])) ok = 0;
          if (!buf_disjoint(g, ib[a], qb[d]) || !buf_disjoint(g, mb[a], qb[d])) ok = 0;
        }
      if (!ok) continue;
      int same_inp = (nc > 1u);
      for (u32 c = 1u; same_inp && c < nc; c++)
        if (inp[c] != inp[0] || (T > 1u && is[c] != is[0])) same_inp = 0;
      int down_next = 0;
      if (same_inp && nc == 3u && T <= 16u && i + 11u < i1 &&
          b->k[K_INK_LC_DOWN_4X_R6] && mk_ok_k(K_INK_LC_DOWN_4X_R6)) {
        const op *d0 = &g->ops[i + 9u], *d1 = &g->ops[i + 10u], *d2 = &g->ops[i + 11u];
        if (d0->kind == OP_GEMV_Q8 && d1->kind == OP_GEMV_Q8 && d2->kind == OP_GEMV_Q8 &&
            d0->a == qb[0] && d1->a == qb[1] && d2->a == qb[2] &&
            d0->aoff == 0u && d1->aoff == 0u && d2->aoff == 0u &&
            !d0->v && !d1->v && !d2->v && d0->res < 0 && d1->res < 0 && d2->res < 0 && !d0->nv && !d1->nv && !d2->nv &&
            d0->w->rows > 0u && d0->w->nb > 0u && (d0->w->nb & 1u) == 0u &&
            d1->w->rows == d0->w->rows && d2->w->rows == d0->w->rows &&
            d1->w->nb == d0->w->nb && d2->w->nb == d0->w->nb &&
            g->bufs[d0->b].stride == g->bufs[d1->b].stride && g->bufs[d0->b].stride == g->bufs[d2->b].stride &&
            buf_disjoint(g, d0->b, d1->b) && buf_disjoint(g, d0->b, d2->b) && buf_disjoint(g, d1->b, d2->b) &&
            buf_disjoint(g, qb[0], d0->b) && buf_disjoint(g, qb[0], d1->b) && buf_disjoint(g, qb[0], d2->b) &&
            buf_disjoint(g, qb[1], d0->b) && buf_disjoint(g, qb[1], d1->b) && buf_disjoint(g, qb[1], d2->b) &&
            buf_disjoint(g, qb[2], d0->b) && buf_disjoint(g, qb[2], d1->b) && buf_disjoint(g, qb[2], d2->b))
          down_next = 1;
      }
      float eps = m->eps;
      u32 n_ctrl = nc, flags = same_inp ? (down_next ? 3u : 1u) : 0u;
      void *args[] = {&inp[0], &inp[1], &inp[2], &inp[3], &msg[0], &msg[1], &msg[2], &msg[3],
                      &q[0], &q[1], &q[2], &q[3], &dim, &eps, &n_ctrl, &flags,
                      &is[0], &is[1], &is[2], &is[3], &ms[0], &ms[1], &ms[2], &ms[3], &qs};
      tr_span(g, i, 3u * nc);
      launch_t(b, K_INK_LC_PRENORM_Q8_4X_R6, (flags & 1u) ? (1u + n_ctrl) : (2u * n_ctrl), T, args);
      return 3u * nc;
    }
  }

  /* R6 bit 52 (Exp #2): 3x OP_GEMV_Q8 loop down projections (T<=16) -> ie_inkling_lc_down_4x_r6 */
  if (k0 == OP_GEMV_Q8 && T >= 1u && T <= 16u && i + 2u < i1 &&
      b->k[K_INK_LC_DOWN_4X_R6] && mk_ok_k(K_INK_LC_DOWN_4X_R6) &&
      !o0->v && o0->res < 0 && !o0->nv && o0->w->rows > 0u && o0->w->nb > 0u) {
    const op *d[3] = {o0, &g->ops[i + 1u], &g->ops[i + 2u]};
    u32 rows = o0->w->rows, nb = o0->w->nb, xs = g->bufs[o0->a].stride, ys = g->bufs[o0->b].stride;
    int ok = 1;
    void *qw[4] = {NULL, NULL, NULL, NULL}, *qs[4] = {NULL, NULL, NULL, NULL};
    void *xq[4] = {NULL, NULL, NULL, NULL}, *y[4] = {NULL, NULL, NULL, NULL};
    for (u32 c = 0u; ok && c < 3u; c++) {
      if (d[c]->kind != OP_GEMV_Q8 || d[c]->v || d[c]->res >= 0 || d[c]->nv ||
          d[c]->w->rows != rows || d[c]->w->nb != nb ||
          g->bufs[d[c]->a].stride != xs || g->bufs[d[c]->b].stride != ys) { ok = 0; break; }
      qw[c] = b->d[i + c].w0; qs[c] = b->d[i + c].w1;
      xq[c] = b->arena + g->bufs[d[c]->a].off + d[c]->aoff;
      y[c] = b->arena + g->bufs[d[c]->b].off + d[c]->boff;
      if (((uintptr_t)qw[c] & 3u) != 0u || ((uintptr_t)qs[c] & 3u) != 0u ||
          ((uintptr_t)xq[c] & 3u) != 0u || ((uintptr_t)y[c] & 3u) != 0u) { ok = 0; break; }
    }
    if (ok && (T == 1u || ((xs | ys) & 3u) == 0u)) {
      for (u32 a = 0u; ok && a < 3u; a++)
        for (u32 c = 0u; ok && c < 3u; c++) {
          if (a != c && !buf_disjoint(g, d[a]->b, d[c]->b)) ok = 0;
          if (!buf_disjoint(g, d[a]->a, d[c]->b)) ok = 0;
        }
      if (ok) {
        u32 shared_inp = 0u;
        if ((nb & 1u) == 0u && i >= 9u && d[0]->aoff == 0u && d[1]->aoff == 0u && d[2]->aoff == 0u) {
          const op *p0 = &g->ops[i - 9u], *p1 = &g->ops[i - 6u], *p2 = &g->ops[i - 3u];
          const op *q0 = &g->ops[i - 7u], *q1 = &g->ops[i - 4u], *q2 = &g->ops[i - 1u];
          if (p0->kind == OP_RMSNORM && p1->kind == OP_RMSNORM && p2->kind == OP_RMSNORM &&
              p0->v == &m->ones_dim && p1->v == &m->ones_dim && p2->v == &m->ones_dim &&
              p0->a == p1->a && p0->aoff == p1->aoff && p0->a == p2->a && p0->aoff == p2->aoff &&
              q0->kind == OP_QUANT && q1->kind == OP_QUANT && q2->kind == OP_QUANT &&
              q0->b == d[0]->a && q1->b == d[1]->a && q2->b == d[2]->a)
            shared_inp = 1u;
        }
        u32 TT = T, n_ctrl = 3u;
        void *args[] = {&qw[0], &qs[0], &xq[0], &y[0], &qw[1], &qs[1], &xq[1], &y[1],
                        &qw[2], &qs[2], &xq[2], &y[2], &qw[3], &qs[3], &xq[3], &y[3],
                        &rows, &nb, &TT, &n_ctrl, &shared_inp, &xs, &ys};
        u32 gx = n_ctrl * rows;
        if (gx >= 253u && gx <= 256u) gx = 257u;
        tr_span(g, i, 3u);
        launch(b, K_INK_LC_DOWN_4X_R6, gx, args);
        return 3u;
      }
    }
  }

  /* R6 bit 53 / Wave 11 R52 bit 111 (55 VGPR 4-WG/CU cliff fix): T<=16 3x (or 1x MLP) [QUANT(64), GEMV_Q8(wfg,nb=2), LOOP_GATE] + OP_RMSNORM(qo)
   * (T>=17 prefill stays on K_INK_LC_WFG_GATE_R2 + K_INK_RMSNORM_MT, which is ~50-60 ms faster at C512.) */
  if (k0 == OP_QUANT && T <= 16u && o0->n == 64u && b->ink_lc_count &&
      ((b->k[K_INK_LC_WFG_GATE_NORM_R11] && !mk.rec) || (b->k[K_INK_LC_WFG_GATE_NORM_R6] && mk_ok_k(K_INK_LC_WFG_GATE_NORM_R6)))) {
    const int k_wfg_r = (b->k[K_INK_LC_WFG_GATE_NORM_R11] && !mk.rec) ? K_INK_LC_WFG_GATE_NORM_R11 : K_INK_LC_WFG_GATE_NORM_R6;
    for (u32 nc = 3u; nc >= 1u; nc = (nc == 3u) ? 1u : 0u) {
      if (i + 4u * nc - 1u >= i1) continue;
      void *qw[4] = {NULL}, *qs[4] = {NULL}, *h[4] = {NULL}, *inp[4] = {NULL}, *msg[4] = {NULL};
      void *tmp[4] = {NULL}, *nw[4] = {NULL}, *ny[4] = {NULL}, *nq[4] = {NULL};
      int hb[4] = {-1, -1, -1, -1}, ib[4] = {-1, -1, -1, -1}, mb[4] = {-1, -1, -1, -1};
      int tb[4] = {-1, -1, -1, -1}, nyb[4] = {-1, -1, -1, -1}, nqb[4] = {-1, -1, -1, -1};
      u32 is[4] = {0}, ms[4] = {0};
      u32 dim = 0u, hs = 0u, ts = 0u, ys = 0u, qs_out = 0u;
      int ok = 1, any_ny = 0;
      for (u32 c = 0u; ok && c < nc; c++) {
        const u32 iq = i + 3u * c, ig = iq + 1u, il = iq + 2u, inr = i + 3u * nc + c;
        const op *oq = &g->ops[iq], *og = &g->ops[ig], *ol = &g->ops[il], *on = &g->ops[inr];
        if (oq->kind != OP_QUANT || oq->n != 64u || oq->boff != 0u ||
            og->kind != OP_GEMV_Q8 || og->a != oq->b || og->aoff != 0u || og->boff != 0u ||
            og->v || og->res >= 0 || og->nv || og->w->nb != 2u ||
            ol->kind != OP_LOOP_GATE || ol->gt != og->b || ol->gtoff != 0u || ol->boff != 0u ||
            ol->n < 32u || (ol->n & 31u) != 0u || og->w->rows != 2u * ol->n ||
            on->kind != OP_RMSNORM || on->a != ol->b || on->aoff != 0u || on->boff != 0u ||
            on->n != ol->n || !on->v || on->qo < 0) { ok = 0; break; }
        if (c == 0u) {
          dim = ol->n; hs = g->bufs[oq->a].stride; ts = g->bufs[ol->b].stride;
          ys = g->bufs[on->b].stride; qs_out = g->bufs[on->qo].stride;
        } else if (ol->n != dim || g->bufs[oq->a].stride != hs || g->bufs[ol->b].stride != ts ||
                   g->bufs[on->b].stride != ys || g->bufs[on->qo].stride != qs_out) { ok = 0; break; }
        hb[c] = oq->a; ib[c] = ol->a; mb[c] = ol->c; tb[c] = ol->b; nqb[c] = on->qo;
        qw[c] = b->d[ig].w0; qs[c] = b->d[ig].w1;
        h[c] = b->arena + g->bufs[oq->a].off + oq->aoff;
        inp[c] = b->arena + g->bufs[ol->a].off + ol->aoff;
        msg[c] = b->arena + g->bufs[ol->c].off + ol->coff;
        tmp[c] = b->arena + g->bufs[ol->b].off + ol->boff;
        nw[c] = b->d[inr].w0;
        nq[c] = b->arena + g->bufs[on->qo].off;
        if (on->dead_b && deadb_on()) {
          ny[c] = NULL; nyb[c] = -1;
        } else {
          ny[c] = b->arena + g->bufs[on->b].off + on->boff;
          nyb[c] = on->b;
          any_ny = 1;
        }
        is[c] = g->bufs[ol->a].stride; ms[c] = g->bufs[ol->c].stride;
        if (((uintptr_t)qw[c] & 3u) != 0u || ((uintptr_t)qs[c] & 3u) != 0u ||
            ((uintptr_t)h[c] & 3u) != 0u || ((uintptr_t)inp[c] & 3u) != 0u || ((uintptr_t)msg[c] & 3u) != 0u ||
            ((uintptr_t)tmp[c] & 15u) != 0u || ((uintptr_t)nw[c] & 15u) != 0u || ((uintptr_t)nq[c] & 3u) != 0u ||
            (ny[c] && ((uintptr_t)ny[c] & 15u) != 0u)) { ok = 0; break; }
        if (T > 1u && (((is[c] | ms[c]) & 3u) != 0u)) { ok = 0; break; }
      }
      if (ok && T > 1u && ((ts & 15u) != 0u || (any_ny && (ys & 15u) != 0u) || ((hs | qs_out) & 3u) != 0u)) ok = 0;
      for (u32 a = 0u; ok && a < nc; a++)
        for (u32 d = 0u; ok && d < nc; d++) {
          if (a != d) {
            if (!buf_disjoint(g, tb[a], tb[d]) || !buf_disjoint(g, nqb[a], nqb[d])) ok = 0;
            if (nyb[a] >= 0 && nyb[d] >= 0 && !buf_disjoint(g, nyb[a], nyb[d])) ok = 0;
          }
          if (!buf_disjoint(g, hb[a], tb[d]) || !buf_disjoint(g, ib[a], tb[d]) || !buf_disjoint(g, mb[a], tb[d])) ok = 0;
          if (!buf_disjoint(g, hb[a], nqb[d]) || !buf_disjoint(g, ib[a], nqb[d]) || !buf_disjoint(g, mb[a], nqb[d])) ok = 0;
          if (!buf_disjoint(g, tb[a], nqb[d])) ok = 0;
          if (nyb[d] >= 0) {
            if (!buf_disjoint(g, hb[a], nyb[d]) || !buf_disjoint(g, ib[a], nyb[d]) ||
                !buf_disjoint(g, mb[a], nyb[d]) || !buf_disjoint(g, tb[a], nyb[d]) || !buf_disjoint(g, nqb[a], nyb[d])) ok = 0;
          }
        }
      if (!ok) continue;
      u32 nb = 2u, TT = T, n_ctrl = nc;
      float eps = m->eps;
      void *args[] = {
          &qw[0], &qs[0], &h[0], &inp[0], &msg[0], &tmp[0], &nw[0], &ny[0], &nq[0],
          &qw[1], &qs[1], &h[1], &inp[1], &msg[1], &tmp[1], &nw[1], &ny[1], &nq[1],
          &qw[2], &qs[2], &h[2], &inp[2], &msg[2], &tmp[2], &nw[2], &ny[2], &nq[2],
          &qw[3], &qs[3], &h[3], &inp[3], &msg[3], &tmp[3], &nw[3], &ny[3], &nq[3],
          &b->ink_lc_count, &dim, &nb, &TT, &n_ctrl, &eps,
          &hs, &is[0], &is[1], &is[2], &is[3], &ms[0], &ms[1], &ms[2], &ms[3],
          &ts, &ys, &qs_out};
      tr_span(g, i, 4u * nc);
      if (T <= 16u) launch_t(b, k_wfg_r, (dim + 31u) / 32u, n_ctrl, args);
      else launch_t(b, k_wfg_r, (dim + 127u) / 128u, n_ctrl * ((T + 63u) / 64u), args);
      return 4u * nc;
    }
  }

  /* g11 bit 23: [OP_RMSNORM(ones), OP_RMSNORM(ones), OP_QUANT(2*dim)] -> ie_inkling_lc_prenorm_q8_r2 (T>1 prefill) */
  if (k0 == OP_RMSNORM && (T > 1u || (t1f & 1u)) && i + 2u < i1 && b->k[K_INK_LC_PRENORM_Q8_R2] && mk_ok_k(K_INK_LC_PRENORM_Q8_R2)) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
    if (o1->kind == OP_RMSNORM && o2->kind == OP_QUANT &&
        o0->v == &m->ones_dim && o1->v == &m->ones_dim && o0->qo < 0 && o1->qo < 0 &&
        o0->b >= 0 && o0->b == o1->b && o0->b == o2->a &&
        o0->boff == 0u && o1->boff == o0->n * 4u && o2->aoff == 0u &&
        o0->n == o1->n && o2->n == 2u * o0->n && o0->n >= 32u && (o0->n & 31u) == 0u) {
      void *inp = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *msg = b->arena + g->bufs[o1->a].off + o1->aoff;
      void *q = b->arena + g->bufs[o2->b].off + o2->boff;
      void *cat = NULL;
      u32 dim = o0->n;
      float eps = m->eps;
      u32 is = g->bufs[o0->a].stride, ms = g->bufs[o1->a].stride, qs = g->bufs[o2->b].stride, cs = 0u;
      if (((uintptr_t)inp & 15u) == 0u && ((uintptr_t)msg & 15u) == 0u &&
          (T == 1u || ((is | ms) & 15u) == 0u)) {
        void *args[] = {&inp, &msg, &q, &cat, &dim, &eps, &is, &ms, &qs, &cs};
        tr_span(g, i, 3u);
        launch_t(b, K_INK_LC_PRENORM_Q8_R2, 2u, T, args);
        return 3u;
      }
    }
  }

  /* g11 bit 24: [OP_QUANT(64), OP_GEMV_Q8(wfg 2*dim x 64, nb=2), OP_LOOP_GATE] -> ie_inkling_lc_wfg_gate_r2 (T>=2) */
  if (k0 == OP_QUANT && i + 2u < i1 && b->k[K_INK_LC_WFG_GATE_R2] && mk_ok_k(K_INK_LC_WFG_GATE_R2) && (T >= 2u || (t1f & 2u))) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
    if (o1->kind == OP_GEMV_Q8 && o2->kind == OP_LOOP_GATE &&
        o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u && !o1->v && o1->res < 0 && !o1->nv &&
        o2->gt == o1->b && o2->gtoff == 0u && o1->boff == 0u &&
        o1->w->nb == 2u && o0->n == 64u && o2->n > 0u && o1->w->rows == 2u * o2->n) {
      void *qw = b->d[i + 1u].w0, *qs = b->d[i + 1u].w1;
      void *h = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *inp = b->arena + g->bufs[o2->a].off + o2->aoff;
      void *msg = b->arena + g->bufs[o2->c].off + o2->coff;
      void *out = b->arena + g->bufs[o2->b].off + o2->boff;
      u32 dim = o2->n, nb = 2u, TT = T;
      u32 hs = g->bufs[o0->a].stride, is = g->bufs[o2->a].stride, ms = g->bufs[o2->c].stride, os = g->bufs[o2->b].stride;
      if (((uintptr_t)qw & 3u) == 0u && ((uintptr_t)qs & 3u) == 0u &&
          (T == 1u || ((hs | is | ms | os) & 3u) == 0u)) {
        void *args[] = {&qw, &qs, &h, &inp, &msg, &out, &dim, &nb, &TT, &hs, &is, &ms, &os};
        tr_span(g, i, 3u);
        if (T == 1u) launch_t(b, K_INK_LC_WFG_GATE_R2, (dim + 31u) / 32u, 1u, args);
        else launch_t(b, K_INK_LC_WFG_GATE_R2, (dim + 127u) / 128u, (T + 63u) / 64u, args);
        return 3u;
      }
    }
  }

  /* R7 Fusion C1 bit 61 (f16), R68 tree bit 131 (f16 T<=8), & R65 C1-GLOB-Q4 bit 163 (q4rot T<=8): [sconv(k), vclip(k), sconv(v), vclip(v), kv_store] */
  const int sc_tree = b->tr_on && b->ink_tree_nonlin;
  if (k0 == OP_SCONV && !mk.rec && !ctx_on && T >= 1u && T <= 16u && !b->kvq8 && !b->kvq4 &&
      m->n_kv == 8u && m->hd == 128u && o0->n == 1024u &&
      (b->k[K_INK_KV_SCONV_VCLIP_STORE_R7] || b->k[K_INK_KV_SCONV_VCLIP_STORE_TREE_R12] ||
       b->k[K_INK_C1_SCONV_VCLIP_GLOB_Q4_STORE_R16]) && i + 4u < i1) {
    const op *okc = &g->ops[i + 1u], *ov = &g->ops[i + 2u], *ovc = &g->ops[i + 3u], *okv = &g->ops[i + 4u];
    if (okc->kind == OP_VCLIP && ov->kind == OP_SCONV && ovc->kind == OP_VCLIP && okv->kind == OP_KV &&
        okc->a == o0->b && okc->aoff == 0u && ov->n == 1024u && ovc->a == ov->b && ovc->aoff == 0u &&
        okv->a == okc->b && okv->b == ovc->b && o0->escale == ov->escale &&
        okc->clamp > 0.0f && !okc->v && !okc->norope && !ovc->v && ovc->clamp == 0.0f &&
        g->kv_len[okv->kvi] > 0u) {
      const int is_gq4 = (b->ink_glob_kv_mode == 2 && g->kv_len[okv->kvi] >= g->n_ctx);
      const int can_gq4 = is_gq4 && T <= 8u && b->k[K_INK_C1_SCONV_VCLIP_GLOB_Q4_STORE_R16] != NULL;
      const int can_f16_tr = sc_tree && !is_gq4 && !(b->ink_glob_kv_mode && g->kv_len[okv->kvi] >= g->n_ctx) &&
                             T <= 8u && b->k[K_INK_KV_SCONV_VCLIP_STORE_TREE_R12] != NULL;
      const int can_f16 = !sc_tree && !is_gq4 && !(b->ink_glob_kv_mode && g->kv_len[okv->kvi] >= g->n_ctx) &&
                          b->k[K_INK_KV_SCONV_VCLIP_STORE_R7] != NULL;
      if (can_gq4 || can_f16_tr || can_f16) {
        void *ka = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *vk = b->d[i].w0;
        void *ck = o0->c >= 0 ? (b->arena + g->bufs[o0->c].off + o0->coff) : NULL;
        float *ring_k = b->sc_ring + (size_t)o0->scoff * 4u;
        float *hist_k = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)o0->scoff) : NULL;
        void *va = b->arena + g->bufs[ov->a].off + ov->aoff;
        void *vv = b->d[i + 2u].w0;
        void *cv = ov->c >= 0 ? (b->arena + g->bufs[ov->c].off + ov->coff) : NULL;
        float *ring_v = b->sc_ring + (size_t)ov->scoff * 4u;
        float *hist_v = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)ov->scoff) : NULL;
        void *kc0 = kv_ptr(b, 0, okv->kvi, 0), *vc0 = kv_ptr(b, 1, okv->kvi, 0);
        u32 kas = g->bufs[o0->a].stride, cks = o0->c >= 0 ? g->bufs[o0->c].stride : 0u;
        u32 vas = g->bufs[ov->a].stride, cvs = ov->c >= 0 ? g->bufs[ov->c].stride : 0u;
        u32 hrs = hist_k ? b->sc_hist_stride : 0u;
        const uintptr_t kv_am = can_gq4 ? 7u : 15u;
        if (((uintptr_t)ka & 15u) == 0u && ((uintptr_t)vk & 15u) == 0u && ((uintptr_t)ring_k & 15u) == 0u &&
            ((uintptr_t)va & 15u) == 0u && ((uintptr_t)vv & 15u) == 0u && ((uintptr_t)ring_v & 15u) == 0u &&
            ((uintptr_t)kc0 & kv_am) == 0u && ((uintptr_t)vc0 & kv_am) == 0u &&
            (!ck || ((uintptr_t)ck & 15u) == 0u) && (!cv || ((uintptr_t)cv & 15u) == 0u) &&
            (!hist_k || (((uintptr_t)hist_k & 15u) == 0u && ((uintptr_t)hist_v & 15u) == 0u && (hrs & 3u) == 0u)) &&
            (T == 1u || ((kas | vas | (ck ? cks : 0u) | (cv ? cvs : 0u)) & 15u) == 0u)) {
          float sc_esc = o0->escale, k_clamp = okc->clamp, v_eps = ovc->escale;
          u32 kvlen = g->kv_len[okv->kvi], TT = T;
          u32 tpar = sc_tree ? b->ink_tree_par_pack : 0x65432100u;
          tr_span(g, i, 5u);
          if (can_gq4) {
            u32 rot = b->ink_glob_kv_rot;
            void *fa[] = {&ka, &vk, &ck, &ring_k, &hist_k, &va, &vv, &cv, &ring_v, &hist_v,
                          &kc0, &vc0, &sc_esc, &k_clamp, &v_eps, &pos, &TT, &kvlen,
                          &kas, &cks, &vas, &cvs, &hrs, &tpar, &rot};
            launch(b, K_INK_C1_SCONV_VCLIP_GLOB_Q4_STORE_R16, 2u, fa);
          } else if (can_f16_tr) {
            void *fa[] = {&ka, &vk, &ck, &ring_k, &hist_k, &va, &vv, &cv, &ring_v, &hist_v,
                          &kc0, &vc0, &sc_esc, &k_clamp, &v_eps, &pos, &TT, &kvlen,
                          &kas, &cks, &vas, &cvs, &hrs, &tpar};
            launch(b, K_INK_KV_SCONV_VCLIP_STORE_TREE_R12, 1u, fa);
          } else {
            void *fa[] = {&ka, &vk, &ck, &ring_k, &hist_k, &va, &vv, &cv, &ring_v, &hist_v,
                          &kc0, &vc0, &sc_esc, &k_clamp, &v_eps, &pos, &TT, &kvlen,
                          &kas, &cks, &vas, &cvs, &hrs};
            launch(b, K_INK_KV_SCONV_VCLIP_STORE_R7, 1u, fa);
          }
          return 5u;
        }
      }
    }
  }

  /* g12 bits 25/26 & R8 bit 75 & R75 H12 bit 151: 5-op KV pipeline [sconv(k), vclip(k), (opt v_dyn), sconv(v), vclip(v), kv_store] (T>1 prefill or graph ctx) */
  if (k0 == OP_SCONV && !sc_tree && !mk.rec && (T > 1u || ctx_on || (t1f & 4u)) && !b->kvq8 && !b->kvq4 && m->n_kv == 8u && m->hd == 128u && o0->n == 1024u) {
    const int use_r13_kv = T >= 17u && !ctx_on && !b->sc_defer && ink_pf_polish_r13_want() &&
                           b->k[K_INK_KV_SCONV_VCLIP_STORE_PF_R13] != NULL && b->ink_sconv_rcnt != NULL;
    const int use_r8_kv = !use_r13_kv && T >= 17u && !ctx_on && !b->sc_defer &&
                          b->k[K_INK_KV_SCONV_VCLIP_STORE_PF_R8] != NULL && b->ink_sconv_rcnt != NULL;
    const int have_kv = use_r13_kv || use_r8_kv ||
                        (ctx_on ? (b->k[K_INK_KV_SCONV_VCLIP_STORE_CTX_R2] != NULL)
                                : (b->k[K_INK_KV_SCONV_VCLIP_STORE_R2] != NULL &&
                                   (T == 1u || b->k[K_INK_KV_RING_STORE_R2] != NULL)));
    if (have_kv) {
      u32 n_span = 0u;
      int has_vdyn = 0;
      const op *okc = NULL, *ov = NULL, *ovc = NULL, *okv = NULL;
      if (i + 4u < i1 && g->ops[i + 1u].kind == OP_VCLIP && g->ops[i + 2u].kind == OP_SCONV &&
          g->ops[i + 3u].kind == OP_VCLIP && g->ops[i + 4u].kind == OP_KV) {
        okc = &g->ops[i + 1u]; ov = &g->ops[i + 2u]; ovc = &g->ops[i + 3u]; okv = &g->ops[i + 4u];
        n_span = 5u;
      } else if (i + 5u < i1 && g->ops[i + 1u].kind == OP_VCLIP && g->ops[i + 2u].kind == OP_GEMV_Q8 &&
                 g->ops[i + 3u].kind == OP_SCONV && g->ops[i + 4u].kind == OP_VCLIP && g->ops[i + 5u].kind == OP_KV) {
        const op *ovd = &g->ops[i + 2u];
        okc = &g->ops[i + 1u]; ov = &g->ops[i + 3u]; ovc = &g->ops[i + 4u]; okv = &g->ops[i + 5u];
        if (ovd->b == ov->c && ovd->a != o0->b && ovd->a != okc->b) {
          has_vdyn = 1;
          n_span = 6u;
        }
      }
      if (n_span && okc->a == o0->b && okc->aoff == 0u && ov->n == 1024u && ovc->a == ov->b && ovc->aoff == 0u &&
          okv->a == okc->b && okv->b == ovc->b && o0->escale == ov->escale &&
          okc->clamp > 0.0f && !okc->v && !okc->norope && !ovc->v && ovc->clamp == 0.0f &&
          g->kv_len[okv->kvi] > 0u && !(b->ink_glob_kv_mode && g->kv_len[okv->kvi] >= g->n_ctx)) {
        const u32 iv_idx = has_vdyn ? (i + 3u) : (i + 2u);
        void *ka = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *vk = b->d[i].w0;
        void *ck = o0->c >= 0 ? (b->arena + g->bufs[o0->c].off + o0->coff) : NULL;
        float *ring_k = b->sc_ring + (size_t)o0->scoff * 4u;
        void *va = b->arena + g->bufs[ov->a].off + ov->aoff;
        void *vv = b->d[iv_idx].w0;
        void *cv = ov->c >= 0 ? (b->arena + g->bufs[ov->c].off + ov->coff) : NULL;
        float *ring_v = b->sc_ring + (size_t)ov->scoff * 4u;
        void *kc0 = kv_ptr(b, 0, okv->kvi, 0), *vc0 = kv_ptr(b, 1, okv->kvi, 0);
        u32 kas = g->bufs[o0->a].stride, cks = o0->c >= 0 ? g->bufs[o0->c].stride : 0u;
        u32 vas = g->bufs[ov->a].stride, cvs = ov->c >= 0 ? g->bufs[ov->c].stride : 0u;
        if (((uintptr_t)ka & 15u) == 0u && ((uintptr_t)vk & 15u) == 0u && ((uintptr_t)ring_k & 15u) == 0u &&
            ((uintptr_t)va & 15u) == 0u && ((uintptr_t)vv & 15u) == 0u && ((uintptr_t)ring_v & 15u) == 0u &&
            ((uintptr_t)kc0 & 15u) == 0u && ((uintptr_t)vc0 & 15u) == 0u &&
            (!ck || ((uintptr_t)ck & 15u) == 0u) && (!cv || ((uintptr_t)cv & 15u) == 0u) &&
            (T == 1u || ((kas | vas | (ck ? cks : 0u) | (cv ? cvs : 0u)) & 15u) == 0u)) {
          if (has_vdyn) {
            tr_span(g, i + 2u, 1u);
            launch_op(b, i + 2u, 0, toks[0], pos, T, slot, wfrom);
          }
          float sc_esc = o0->escale, k_clamp = okc->clamp, v_eps = ovc->escale;
          u32 kvlen = g->kv_len[okv->kvi], TT = T;
          tr_span(g, i, n_span);
          if (use_r13_kv || use_r8_kv) {
            void *fa[] = {&ka, &vk, &ck, &ring_k, &va, &vv, &cv, &ring_v, &kc0, &vc0,
                          &sc_esc, &k_clamp, &v_eps, &pos, &TT, &kvlen, &kas, &cks, &vas, &cvs,
                          &b->ink_sconv_rcnt};
            if (use_r13_kv) launch_t(b, K_INK_KV_SCONV_VCLIP_STORE_PF_R13, 1u, (T + 3u) / 4u, fa);
            else launch_t(b, K_INK_KV_SCONV_VCLIP_STORE_PF_R8, 1u, (T + 31u) / 32u, fa);
          } else if (ctx_on) {
            void *ca[] = {&ka, &vk, &ck, &ring_k, &va, &vv, &cv, &ring_v, &kc0, &vc0,
                          &sc_esc, &k_clamp, &v_eps, &b->ink_ctx_dev, &kvlen};
            launch(b, K_INK_KV_SCONV_VCLIP_STORE_CTX_R2, 1u, ca);
          } else {
            void *fa[] = {&ka, &vk, &ck, &ring_k, &va, &vv, &cv, &ring_v, &kc0, &vc0,
                          &sc_esc, &k_clamp, &v_eps, &pos, &TT, &kvlen, &kas, &cks, &vas, &cvs};
            launch_t(b, K_INK_KV_SCONV_VCLIP_STORE_R2, 1u, T == 1u ? 1u : (T + 3u) / 4u, fa);
            if (T > 1u) {
              if (b->sc_defer) {
                float *hpk = b->sc_hist + (size_t)o0->scoff;
                float *hpv = b->sc_hist + (size_t)ov->scoff;
                u32 nk = o0->n, nv = ov->n, hrs = b->sc_hist_stride;
                void *hak[] = {&ka, &hpk, &nk, &TT, &kas, &hrs};
                void *hav[] = {&va, &hpv, &nv, &TT, &vas, &hrs};
                launch_t(b, K_INK_SCONV_HIST_R4, ((nk >> 2u) + 255u) / 256u, T, hak);
                launch_t(b, K_INK_SCONV_HIST_R4, ((nv >> 2u) + 255u) / 256u, T, hav);
              } else {
                void *ra[] = {&ka, &va, &ring_k, &ring_v, &pos, &TT, &kas, &vas};
                launch(b, K_INK_KV_RING_STORE_R2, 1u, ra);
              }
            }
          }
          return n_span;
        }
      }
    }
  }

  /* R7 Fusion B2 bit 63 / R10 bit 106 NT / R68 tree bit 131 / R72 H36a bit 144: 4-op [OP_GEMV_EXP(IQ4_NL), OP_MOE_SUM, OP_SCONV(c=-1), OP_ADD] */
  if (k0 == OP_GEMV_EXP && !mk.rec && !ctx_on && T >= 1u && T <= 16u && i + 3u < i1 &&
      o0->w->kind == MAT_IQ4NL && o0->boff == 0u && b->ink_moe_rcount &&
      ((b->ink_iq4_wave &&
        ((!sc_tree && T == 1u && b->k[K_INK_GEXP_IQ4NL_WAVE_TAIL_T1_R13]) ||
         (T >= 2u && (!sc_tree || T <= 8u) && b->k[K_INK_GEXP_IQ4NL_WAVE_VER_R13]))) ||
       (!b->ink_iq4_wave &&
        ((!sc_tree && T == 1u && (b->k[K_INK_GEXP_IQ4NL_TAIL_T1_NT_R10] || b->k[K_INK_EXP_DOWN_TAIL_T1_R7])) ||
         (!sc_tree && T >= 2u && b->k[K_INK_EXP_DOWN_TAIL_VER_R7]) ||
         (sc_tree && T >= 2u && T <= 8u && b->k[K_INK_EXP_DOWN_TAIL_VER_TREE_R12]))))) {
    /* IE_INK_MOE_TAIL_MODE: 0=hybrid (B1 on T==1, B2 on T=2..16), 1=B1 all, 2=B2 all */
    static int moe_tail_mode = -1;
    if (moe_tail_mode < 0) {
      const char *e = getenv("IE_INK_MOE_TAIL_MODE");
      moe_tail_mode = e ? atoi(e) : 0;
    }
    const int adap_nob2 = (T >= 2u && !b->ink_iq3_flute && !b->ink_iq4_wave && b->k[K_INK_MOE_SORT_ADAP_R8] && ink_moe_adap_mode() == 1);
    const int allow_b2 = !adap_nob2 && ((moe_tail_mode == 2) || (moe_tail_mode == 0 && T >= 2u));
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u], *o3 = &g->ops[i + 3u];
    const u32 rows = o0->w->rows, nb = o0->w->nb, K = o0->nh;
    if (allow_b2 && rows > 0u && (rows & 3u) == 0u && nb > 0u && K > 0u && o0->bstr == rows * 4u &&
        o1->kind == OP_MOE_SUM && o1->res < 0 && o1->a == o0->b && o1->aoff == 0u &&
        o1->c == o0->c && o1->coff == o0->coff && o1->n == rows && o1->nh == K &&
        o2->kind == OP_SCONV && o2->c < 0 && o2->a == o1->b && o2->aoff == 0u && o2->n == rows &&
        o3->kind == OP_ADD && o3->n == rows && (o3->a == o2->b || o3->b == o2->b) &&
        buf_disjoint(g, o0->a, o3->c) && buf_disjoint(g, o0->b, o3->c) && buf_disjoint(g, o0->c, o3->c) &&
        buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->c, o0->b)) {
      const int rb = (o3->a == o2->b) ? o3->b : o3->a;
      const u32 roff = (o3->a == o2->b) ? o3->boff : o3->aoff;
      void *qw = b->d[i].w0, *qs = b->d[i].w1;
      void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *yd = b->arena + g->bufs[o0->b].off + o0->boff;
      void *rt = b->arena + g->bufs[o0->c].off + o0->coff;
      void *v = b->d[i + 2u].w0;
      float *ring = b->sc_ring + (size_t)o2->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[o3->c].off + o3->coff;
      u32 r_u = rows, nb_u = nb, K_u = K;
      u32 qwn = (u32)mat_qw_words(o0->w->kind, rows, o0->w->cols);
      u32 qsn = (u32)mat_qs_n(o0->w->kind, rows, o0->w->cols);
      float esc = o2->escale;
      if (((uintptr_t)yd & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u) {
        if (T == 1u) {
          u32 astr = o0->astr, bstr = o0->bstr;
          void *fa[] = {&qw, &qs, &xq, &yd, &r_u, &nb_u, &rt, &K_u, &qwn, &qsn, &astr, &bstr,
                        &v, &ring, &res, &out, &esc, &pos, &b->ink_moe_rcount};
          const int kb2 = b->ink_iq4_wave
                              ? K_INK_GEXP_IQ4NL_WAVE_TAIL_T1_R13
                              : (b->k[K_INK_GEXP_IQ4NL_TAIL_T1_NT_R10]
                                     ? K_INK_GEXP_IQ4NL_TAIL_T1_NT_R10 : K_INK_EXP_DOWN_TAIL_T1_R7);
          tr_span(g, i, 4u);
          launch_t(b, kb2, (rows + 31u) / 32u, K, fa);
          return 4u;
        } else {
          const int skip_sort = T <= ink_moe_slot_max(b) && b->ink_moe_all_slot && !b->ink_iq3_flute && !b->ink_iq4_wave &&
                                b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && b->k[K_INK_GEXP_IQ4NL_SLOT_R6];
          const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
          const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
          const u32 at = g->bufs[o0->a].stride, ys = o0->bstr, yts = g->bufs[o0->b].stride;
          const u32 rts = g->bufs[o0->c].stride, rs = g->bufs[rb].stride, os = g->bufs[o3->c].stride;
          float *hist = b->sc_defer ? (b->sc_hist + (size_t)o2->scoff) : NULL;
          u32 hrs = hist ? b->sc_hist_stride : 0u;
          if (!skip_sort && b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_list && b->ms_packs && b->ms_npacks &&
              m->n_exp <= 256u && T * K <= 4096u && max_packs <= 160u &&
              yts == K * ys && (!o0->astr || at == K * o0->astr) &&
              ((yts | rs | os) & 15u) == 0u &&
              (!hist || (((uintptr_t)hist & 15u) == 0u && (hrs & 3u) == 0u))) {
            u32 xs = o0->astr ? o0->astr : at, ys_u = ys, xdiv = o0->astr ? 1u : K;
            u32 TT = T, rts_u = rts, yts_u = yts, rs_u = rs, os_u = os;
            tr_span(g, i, 4u);
            if (b->ink_iq4_wave || sc_tree) {
              u32 tpar = sc_tree ? b->ink_tree_par_pack : 0xFFFFFFFFu;
              void *fa[] = {&qw, &qs, &xq, &yd, &r_u, &nb_u,
                            &b->ms_list, &b->ms_packs, &b->ms_npacks,
                            &qwn, &qsn, &xs, &ys_u, &xdiv,
                            &rt, &K_u, &rts_u, &v, &ring, &res, &out, &hist,
                            &esc, &pos, &TT, &yts_u, &rs_u, &os_u, &hrs, &b->ink_moe_rcount, &tpar};
              launch_t(b, b->ink_iq4_wave ? K_INK_GEXP_IQ4NL_WAVE_VER_R13 : K_INK_EXP_DOWN_TAIL_VER_TREE_R12, (rows + 31u) / 32u, max_packs, fa);
            } else {
              void *fa[] = {&qw, &qs, &xq, &yd, &r_u, &nb_u,
                            &b->ms_list, &b->ms_packs, &b->ms_npacks,
                            &qwn, &qsn, &xs, &ys_u, &xdiv,
                            &rt, &K_u, &rts_u, &v, &ring, &res, &out, &hist,
                            &esc, &pos, &TT, &yts_u, &rs_u, &os_u, &hrs, &b->ink_moe_rcount};
              launch_t(b, K_INK_EXP_DOWN_TAIL_VER_R7, (rows + 31u) / 32u, max_packs, fa);
            }
            return 4u;
          }
        }
      }
    }
  }

  /* R7 Fusion B1 bit 63: 3-op [OP_MOE_SUM(res=-1), OP_SCONV(c=-1), OP_ADD] (+ inline sc_hist/ring) */
  if (k0 == OP_MOE_SUM && !sc_tree && !mk.rec && !ctx_on && T >= 1u && T <= 16u && i + 2u < i1 && o0->res < 0 &&
      b->k[K_INK_MOE_SUM_SCONV_ADD_R7]) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
    if (o1->kind == OP_SCONV && o1->c < 0 && o1->a == o0->b && o1->aoff == 0u && o1->n == o0->n &&
        o2->kind == OP_ADD && o2->n == o0->n && (o2->a == o1->b || o2->b == o1->b) &&
        (o0->n & 3u) == 0u && o0->nh > 0u &&
        buf_disjoint(g, o0->a, o2->c) && buf_disjoint(g, o0->c, o2->c)) {
      const int rb = (o2->a == o1->b) ? o2->b : o2->a;
      const u32 roff = (o2->a == o1->b) ? o2->boff : o2->aoff;
      void *y = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *rt = b->arena + g->bufs[o0->c].off + o0->coff;
      void *v = b->d[i + 1u].w0;
      float *ring = b->sc_ring + (size_t)o1->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[o2->c].off + o2->coff;
      float *hist = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)o1->scoff) : NULL;
      u32 n = o0->n, K = o0->nh, TT = T;
      u32 ys = g->bufs[o0->a].stride, rts = g->bufs[o0->c].stride;
      u32 rs = g->bufs[rb].stride, os = g->bufs[o2->c].stride;
      u32 hrs = hist ? b->sc_hist_stride : 0u;
      float esc = o1->escale;
      if (((uintptr_t)y & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u &&
          (T == 1u || ((ys | rs | os) & 15u) == 0u) &&
          (!hist || (((uintptr_t)hist & 15u) == 0u && (hrs & 3u) == 0u))) {
        void *fa[] = {&y, &rt, &v, &ring, &res, &out, &hist, &n, &K, &esc, &pos, &TT, &ys, &rts, &rs, &os, &hrs};
        tr_span(g, i, 3u);
        launch(b, K_INK_MOE_SUM_SCONV_ADD_R7, ((n >> 2u) + 255u) / 256u, fa);
        return 3u;
      }
    }
  }

  /* g13 bit 28 (or g16 bit 34 ctx): T==1 [OP_MOE_SUM(res=-1), OP_SCONV(c=-1), OP_ADD] -> moe_sum_sconv_add */
  if (k0 == OP_MOE_SUM && !mk.rec && T == 1u && i + 2u < i1 && o0->res < 0 &&
      (ctx_on ? (b->k[K_INK_MOE_SUM_SCONV_ADD_CTX_R2] != NULL) : (b->k[K_INK_MOE_SUM_SCONV_ADD_R2] != NULL))) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
    if (o1->kind == OP_SCONV && o1->c < 0 && o1->a == o0->b && o1->aoff == 0u && o1->n == o0->n &&
        o2->kind == OP_ADD && o2->n == o0->n && (o2->a == o1->b || o2->b == o1->b) && (o0->n & 3u) == 0u && o0->nh > 0u &&
        buf_disjoint(g, o0->c, o2->c)) {
      const int rb = (o2->a == o1->b) ? o2->b : o2->a;
      const u32 roff = (o2->a == o1->b) ? o2->boff : o2->aoff;
      void *y = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *rt = b->arena + g->bufs[o0->c].off + o0->coff;
      void *v = b->d[i + 1u].w0;
      float *ring = b->sc_ring + (size_t)o1->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[o2->c].off + o2->coff;
      u32 n = o0->n, K = o0->nh;
      float esc = o1->escale;
      if (((uintptr_t)y & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u) {
        tr_span(g, i, 3u);
        if (ctx_on) {
          void *ca[] = {&y, &rt, &v, &ring, &res, &out, &n, &K, &esc, &b->ink_ctx_dev};
          launch(b, K_INK_MOE_SUM_SCONV_ADD_CTX_R2, ((n >> 2u) + 255u) / 256u, ca);
        } else {
          void *fa[] = {&y, &rt, &v, &ring, &res, &out, &n, &K, &esc, &pos};
          launch(b, K_INK_MOE_SUM_SCONV_ADD_R2, ((n >> 2u) + 255u) / 256u, fa);
        }
        return 3u;
      }
    }
  }

  /* R7/R9/R64 Fusion E3 (bit 68 r7 / bit 98 r9 / bit 124 H18 r11): T=1..16 [OP_GEMV_Q8(wo), OP_SCONV(c=-1), OP_ADD | OP_COPY] (+ inline sc_hist/ring) */
  if (k0 == OP_GEMV_Q8 && !sc_tree && !mk.rec && !ctx_on && T >= 1u && T <= 16u && i + 2u < i1 &&
      ((T == 1u && b->k[K_INK_WO_SCONV_POST_T1_R9]) || (T >= 2u && (b->k[K_INK_WO_SCONV_POST_T8_R11] || b->k[K_INK_WO_SCONV_POST_T8_R9])) || b->k[K_INK_WO_SCONV_POST_R7]) &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->rows > 0u && o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u) {
    static int wo_r9_mode = -1;
    if (wo_r9_mode < 0) wo_r9_mode = getenv("IE_INK_WO_R9_MODE") ? atoi(getenv("IE_INK_WO_R9_MODE")) : 1; /* 1=T1 only, 2=T2..16 only, 3=both */
    const int use_r11_t8 = (T >= 2u && b->k[K_INK_WO_SCONV_POST_T8_R11] != NULL);
    const int use_r9_t1 = (T == 1u && b->k[K_INK_WO_SCONV_POST_T1_R9] && (wo_r9_mode & 1));
    const int use_r9_t8 = (!use_r11_t8 && T >= 2u && b->k[K_INK_WO_SCONV_POST_T8_R9] && (wo_r9_mode & 2));
    if (use_r11_t8 || use_r9_t1 || use_r9_t8 || b->k[K_INK_WO_SCONV_POST_R7]) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
    if (o1->kind == OP_SCONV && o1->c < 0 && o1->a == o0->b && o1->aoff == 0u && o1->n == o0->w->rows &&
        g->bufs[o0->b].last <= i + 2u) {
      const int is_add = o2->kind == OP_ADD && o2->n == o1->n && (o2->a == o1->b || o2->b == o1->b) &&
                         g->bufs[o1->b].last <= i + 2u && buf_disjoint(g, o0->a, o2->c);
      const int is_cpy = !is_add && o2->kind == OP_COPY && o2->n == o1->n && o2->a != o1->b && o2->b != o1->b &&
                         buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->a, o2->b) && buf_disjoint(g, o1->b, o2->b);
      if (is_add || is_cpy) {
        const int rb = is_add ? ((o2->a == o1->b) ? o2->b : o2->a) : o2->a;
        const u32 roff = is_add ? ((o2->a == o1->b) ? o2->boff : o2->aoff) : o2->aoff;
        const int ob = is_add ? o2->c : o1->b;
        const u32 ooff = is_add ? o2->coff : o1->boff;
        if (buf_disjoint(g, rb, ob) && (!is_cpy || buf_disjoint(g, rb, o2->b))) {
          void *qw = b->d[i].w0, *qs = b->d[i].w1;
          void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
          void *v = b->d[i + 1u].w0;
          float *ring = b->sc_ring + (size_t)o1->scoff * 4u;
          void *res = b->arena + g->bufs[rb].off + roff;
          void *out = b->arena + g->bufs[ob].off + ooff;
          void *blk_dst = is_cpy ? (b->arena + g->bufs[o2->b].off + o2->boff) : NULL;
          float *hist = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)o1->scoff) : NULL;
          u32 dim = o0->w->rows, nb = o0->w->nb, TT = T;
          float esc = o1->escale;
          u32 xs = g->bufs[o0->a].stride, rs = g->bufs[rb].stride, os = g->bufs[ob].stride;
          u32 bds = is_cpy ? g->bufs[o2->b].stride : 0u;
          u32 hrs = hist ? b->sc_hist_stride : 0u;
          if (((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u) {
            tr_span(g, i, 3u);
            if (use_r11_t8) {
              u32 flags = 0u;
              u32 gx = ink_h18_ng(dim);
              void *fa[] = {&qw, &qs, &xq, &v, &ring, &res, &out, &blk_dst, &hist,
                            &dim, &nb, &esc, &pos, &TT, &xs, &rs, &os, &bds, &hrs, &flags};
              launch(b, K_INK_WO_SCONV_POST_T8_R11, gx, fa);
            } else {
              void *fa[] = {&qw, &qs, &xq, &v, &ring, &res, &out, &blk_dst, &hist,
                            &dim, &nb, &esc, &pos, &TT, &xs, &rs, &os, &bds, &hrs};
              const int kw = use_r9_t1 ? K_INK_WO_SCONV_POST_T1_R9 : (use_r9_t8 ? K_INK_WO_SCONV_POST_T8_R9 : K_INK_WO_SCONV_POST_R7);
              u32 gx = (kw == K_INK_WO_SCONV_POST_T8_R9) ? ((dim + 15u) / 16u) : ((dim + 31u) / 32u);
              if (gx >= 253u && gx <= 256u) gx = 257u;
              launch(b, kw, gx, fa);
            }
            return 3u;
          }
        }
      }
    }
    }
  }

  /* R7 Fusion C2 bit 62 & R68 tree bit 131: T=1..16 [OP_SCONV(c=-1), OP_ADD | OP_COPY] (+ inline sc_hist/ring) */
  if (k0 == OP_SCONV && !mk.rec && !ctx_on && T >= 1u && T <= 16u && o0->c < 0 && (o0->n & 3u) == 0u &&
      i + 1u < i1 && ((!sc_tree && b->k[K_INK_SCONV_POST_R7]) || (sc_tree && T <= 8u && b->k[K_INK_SCONV_POST_TREE_R12]))) {
    const op *o1 = &g->ops[i + 1u];
    const int is_add = o1->kind == OP_ADD && o1->n == o0->n && (o1->a == o0->b || o1->b == o0->b) &&
                       (T == 1u || buf_disjoint(g, o0->a, o1->c));
    const int is_cpy = !is_add && o1->kind == OP_COPY && o1->n == o0->n && o1->a != o0->b && o1->b != o0->b &&
                       buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b) &&
                       (T == 1u || buf_disjoint(g, o0->a, o0->b));
    if (is_add || is_cpy) {
      const int rb = is_add ? ((o1->a == o0->b) ? o1->b : o1->a) : o1->a;
      const u32 roff = is_add ? ((o1->a == o0->b) ? o1->boff : o1->aoff) : o1->aoff;
      const int ob = is_add ? o1->c : o0->b;
      const u32 ooff = is_add ? o1->coff : o0->boff;
      void *A = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *v = b->d[i].w0;
      float *ring = b->sc_ring + (size_t)o0->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[ob].off + ooff;
      void *blk_dst = is_cpy ? (b->arena + g->bufs[o1->b].off + o1->boff) : NULL;
      float *hist = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)o0->scoff) : NULL;
      u32 n = o0->n, TT = T;
      u32 as = g->bufs[o0->a].stride, rs = g->bufs[rb].stride, os = g->bufs[ob].stride;
      u32 bds = is_cpy ? g->bufs[o1->b].stride : 0u;
      u32 hrs = hist ? b->sc_hist_stride : 0u;
      float esc = o0->escale;
      if (((uintptr_t)A & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u &&
          (!blk_dst || ((uintptr_t)blk_dst & 15u) == 0u) &&
          (!hist || (((uintptr_t)hist & 15u) == 0u && (hrs & 3u) == 0u)) &&
          (T == 1u || ((as | rs | os | (blk_dst ? bds : 0u)) & 15u) == 0u)) {
        tr_span(g, i, 2u);
        if (sc_tree) {
          u32 tpar = b->ink_tree_par_pack;
          void *fa[] = {&A, &v, &ring, &res, &out, &blk_dst, &hist, &n, &esc, &pos, &TT, &as, &rs, &os, &bds, &hrs, &tpar};
          launch(b, K_INK_SCONV_POST_TREE_R12, ((n >> 2u) + 255u) / 256u, fa);
        } else {
          void *fa[] = {&A, &v, &ring, &res, &out, &blk_dst, &hist, &n, &esc, &pos, &TT, &as, &rs, &os, &bds, &hrs};
          launch(b, K_INK_SCONV_POST_R7, ((n >> 2u) + 255u) / 256u, fa);
        }
        return 2u;
      }
    }
  }

  /* R8 Wave 3 bit 75 / R75 H12 bit 151: T >= 17 prefill [OP_SCONV(c=-1), OP_ADD | OP_COPY] + race-free ring commit */
  if (k0 == OP_SCONV && !mk.rec && !ctx_on && !b->sc_defer && T >= 17u && o0->c < 0 && (o0->n & 3u) == 0u &&
      i + 1u < i1 && ((ink_pf_polish_r13_want() && b->k[K_INK_SCONV_POST_PF_R13]) || b->k[K_INK_SCONV_POST_PF_R8]) &&
      b->ink_sconv_rcnt && (((o0->n >> 2u) + 255u) / 256u) <= 16u) {
    const op *o1 = &g->ops[i + 1u];
    const int is_add = o1->kind == OP_ADD && o1->n == o0->n && (o1->a == o0->b || o1->b == o0->b) &&
                       buf_disjoint(g, o0->a, o1->c);
    const int is_cpy = !is_add && o1->kind == OP_COPY && o1->n == o0->n && o1->a != o0->b && o1->b != o0->b &&
                       buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b) && buf_disjoint(g, o0->a, o0->b);
    if (is_add || is_cpy) {
      const int rb = is_add ? ((o1->a == o0->b) ? o1->b : o1->a) : o1->a;
      const u32 roff = is_add ? ((o1->a == o0->b) ? o1->boff : o1->aoff) : o1->aoff;
      const int ob = is_add ? o1->c : o0->b;
      const u32 ooff = is_add ? o1->coff : o0->boff;
      void *A = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *v = b->d[i].w0;
      float *ring = b->sc_ring + (size_t)o0->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[ob].off + ooff;
      void *blk_dst = is_cpy ? (b->arena + g->bufs[o1->b].off + o1->boff) : NULL;
      u32 n = o0->n, TT = T;
      u32 as = g->bufs[o0->a].stride, rs = g->bufs[rb].stride, os = g->bufs[ob].stride;
      u32 bds = is_cpy ? g->bufs[o1->b].stride : 0u;
      float esc = o0->escale;
      if (((uintptr_t)A & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u &&
          (!blk_dst || ((uintptr_t)blk_dst & 15u) == 0u) &&
          ((as | rs | os | (blk_dst ? bds : 0u)) & 15u) == 0u) {
        void *fa[] = {&A, &v, &ring, &res, &out, &blk_dst, &n, &esc, &pos, &TT, &as, &rs, &os, &bds, &b->ink_sconv_rcnt};
        tr_span(g, i, 2u);
        if (ink_pf_polish_r13_want() && b->k[K_INK_SCONV_POST_PF_R13])
          launch_t(b, K_INK_SCONV_POST_PF_R13, ((n >> 2u) + 255u) / 256u, (T + 7u) / 8u, fa);
        else
          launch_t(b, K_INK_SCONV_POST_PF_R8, ((n >> 2u) + 255u) / 256u, (T + 31u) / 32u, fa);
        return 2u;
      }
    }
  }

  /* g13 bit 27 (or g16 bit 34 ctx): [OP_SCONV, OP_ADD] -> ie_inkling_sconv_add_r2 (T>1 prefill or graph ctx) */
  if (k0 == OP_SCONV && !sc_tree && (T > 1u || ctx_on || (t1f & 8u)) && i + 1u < i1 &&
      (ctx_on ? (b->k[K_INK_SCONV_ADD_CTX_R2] != NULL && !mk.rec) : (b->k[K_INK_SCONV_ADD_R2] != NULL && mk_ok_k(K_INK_SCONV_ADD_R2)))) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_ADD && o1->n == o0->n && (o1->a == o0->b || o1->b == o0->b) && (o0->n & 3u) == 0u &&
        (T == 1u || buf_disjoint(g, o0->a, o1->c))) {
      const int rb = (o1->a == o0->b) ? o1->b : o1->a;
      const u32 roff = (o1->a == o0->b) ? o1->boff : o1->aoff;
      void *A = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *v = b->d[i].w0;
      void *C = o0->c >= 0 ? (b->arena + g->bufs[o0->c].off + o0->coff) : NULL;
      float *ring = b->sc_ring + (size_t)o0->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[o1->c].off + o1->coff;
      u32 n = o0->n, nh = o0->nh, TT = T;
      u32 as = g->bufs[o0->a].stride, cs = o0->c >= 0 ? g->bufs[o0->c].stride : 0u;
      u32 rs = g->bufs[rb].stride, os = g->bufs[o1->c].stride;
      float esc = o0->escale;
      if ((!C || (nh > 0u && ((n / nh) & 3u) == 0u)) &&
          ((uintptr_t)A & 15u) == 0u && ((uintptr_t)v & 15u) == 0u && ((uintptr_t)ring & 15u) == 0u &&
          ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u && (!C || ((uintptr_t)C & 15u) == 0u) &&
          (T == 1u || ((as | rs | os | (C ? cs : 0u)) & 15u) == 0u)) {
        tr_span(g, i, 2u);
        if (ctx_on) {
          void *ca[] = {&A, &v, &C, &ring, &res, &out, &n, &nh, &esc, &b->ink_ctx_dev};
          launch(b, K_INK_SCONV_ADD_CTX_R2, ((n >> 2u) + 255u) / 256u, ca);
        } else {
          void *fa[] = {&A, &v, &C, &ring, &res, &out, &n, &nh, &esc, &pos, &TT, &as, &cs, &rs, &os};
          launch_t(b, K_INK_SCONV_ADD_R2, ((n >> 2u) + 255u) / 256u, (T + 7u) / 8u, fa);
          if (T > 1u) {
            if (b->sc_defer) {
              float *hp = b->sc_hist + (size_t)o0->scoff;
              u32 hrs = b->sc_hist_stride;
              void *ha[] = {&A, &hp, &n, &TT, &as, &hrs};
              launch_t(b, K_INK_SCONV_HIST_R4, ((n >> 2u) + 255u) / 256u, T, ha);
            } else {
              void *ra[] = {&A, &ring, &n, &pos, &TT, &as};
              launch(b, K_SCONV_RING, (n + 255u) / 256u, ra);
            }
          }
        }
        return 2u;
      }
    }
  }

  /* R10 Wave 10 H02b bit 113: T >= 17 [OP_GEMV_EXP(MAT_IQ4NL), OP_MOE_SUM(res=-1)] -> atomic scatter into ysum */
  if (k0 == OP_GEMV_EXP && !mk.rec && !b->ink_iq4_wave && T >= 17u && i + 1u < i1 &&
      b->k[K_INK_GEMM_IQ4NL_SCATTER_R10] && o0->w->kind == MAT_IQ4NL && o0->boff == 0u &&
      gx_wmma(b, T, o0->w->nb, (u32)o0->w->kind) && !getenv("IE_GEMM_KX_NOE") &&
      b->ms_list && b->ms_offs) {
    const op *o1 = &g->ops[i + 1u];
    const u32 rows = o0->w->rows, nb = o0->w->nb, K = o0->nh;
    if (rows > 0u && nb > 0u && (nb & 3u) == 0u && K > 0u &&
        o1->kind == OP_MOE_SUM && o1->res < 0 && o1->a == o0->b && o1->aoff == 0u && o1->boff == 0u &&
        o1->c == o0->c && o1->coff == o0->coff && o1->n == rows && o1->nh == K &&
        (o0->astr == 0u || g->bufs[o0->a].stride == K * o0->astr) &&
        buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->c, o1->b)) {
      void *qw0 = b->d[i].w0, *qs0 = b->d[i].w1;
      void *X = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *ysum = b->arena + g->bufs[o1->b].off + o1->boff;
      void *rt = b->arena + g->bufs[o1->c].off + o1->coff;
      u32 r_u = rows, nb_u = nb, K_u = K;
      u32 qwn = (u32)mat_qw_words(o0->w->kind, rows, o0->w->cols);
      u32 qsn = (u32)mat_qs_n(o0->w->kind, rows, o0->w->cols);
      u32 xs = o0->astr ? o0->astr : g->bufs[o0->a].stride;
      u32 os = g->bufs[o1->b].stride, rts = g->bufs[o1->c].stride;
      u32 xdiv = o0->astr ? 1u : K;
      HIP(H.MemsetAsync(ysum, 0, (size_t)T * os, cur_stream));
      void *fa[] = {&qw0, &qs0, &X, &ysum, &r_u, &nb_u, &b->ms_list, &b->ms_offs,
                    &rt, &rts, &K_u, &qwn, &qsn, &xs, &os, &xdiv};
      tr_span(g, i, 2u);
      launch_t(b, K_INK_GEMM_IQ4NL_SCATTER_R10, (rows + 127u) / 128u, m->n_exp, fa);
      return 2u;
    }
  }

  /* R17 bit 170 / R10 bit 104 FLUTE / R9 bit 102 / R7 bit 70 / R6 bit 57: T >= 17 [OP_GEMV_EXP(IQ3_XXS egu), OP_SITU(Q8)] */
  if (k0 == OP_GEMV_EXP && !mk.rec && T >= 17u && i + 1u < i1 &&
      ((b->ink_iq3_flute && (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10])) ||
       (!b->ink_iq3_flute && (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6]))) &&
      !getenv("IE_GEMM_RQ_EXP_NO") &&
      o0->w->kind == MAT_RAWQ && o0->w->sub == 18u) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_SITU && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->nh == o0->nh && o1->b < 0 && o1->qo >= 0 &&
        o1->n > 0u && (o1->n & 31u) == 0u && o0->w->rows == 2u * o1->n &&
        o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u &&
        g->bufs[o1->qo].stride == o1->nh * o1->bstr && (o1->bstr & 3u) == 0u &&
        (o0->astr == 0u || g->bufs[o0->a].stride == o0->nh * o0->astr) &&
        buf_disjoint(g, o0->a, o1->qo)) {
      void *qw = b->d[i].w1;
      void *X = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *Qout = b->arena + g->bufs[o1->qo].off;
      u32 eff = o1->n, nb = o0->w->nb, np = 0u, q_bytes = (u32)ie_rawq_bytes(o0->w);
      u32 xs = o0->astr ? o0->astr : g->bufs[o0->a].stride;
      u32 qstr = o1->bstr, xdiv = o0->astr ? 1u : o0->nh;
      float beta = o1->clamp, lbeta = o1->lam;
      const u32 mt_a = T * o0->nh, mt_b = m->n_exp + (T * o0->nh) / 64u;
      const u32 max_tiles = mt_a < mt_b ? mt_a : mt_b;
      if (b->ink_iq3_flute) {
        if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17] && ink_r17_flute_pf64_mode() == 2 &&
            b->ms_list && b->ms_offs && m->n_exp > 0u && m->n_exp <= 256u) {
          void *nt_nul = NULL;
          void *args[] = {&qw, &X, &Qout, &eff, &nb, &b->ms_list, &b->ms_offs, &nt_nul, &q_bytes, &xs, &qstr, &xdiv, &beta, &lbeta};
          tr_span(g, i, 2u);
          launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17, (eff + 63u) / 64u, m->n_exp, args);
          return 2u;
        }
        if (!b->k[K_INK_MOE_PF_WORKLIST_R7] || !b->ms_packs || !b->ms_npacks ||
            m->n_exp > 256u || T * o0->nh > 8192u || max_tiles > 512u)
          ie_die("FLUTE IQ3_XXS prefill preconditions failed (T=%u, max_tiles=%u)", T, max_tiles);
        void *args[] = {&qw, &X, &Qout, &eff, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &q_bytes, &xs, &qstr, &xdiv, &beta, &lbeta};
        const int kfl = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17]
                            ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_M64_R17
                            : (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13]
                                   ? K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_L0LUT_R13
                                   : K_INK_GEMM_RQ_EXP_IQ3XXS_FLUTE_SITU_R10);
        tr_span(g, i, 2u);
        launch_t(b, kfl, (eff + 63u) / 64u, max_tiles, args);
        return 2u;
      } else if ((b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] || b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7]) &&
          b->k[K_INK_MOE_PF_WORKLIST_R7] &&
          b->ms_packs && b->ms_npacks && m->n_exp <= 256u && T * o0->nh <= 8192u && max_tiles <= 512u) {
        void *args[] = {&qw, &X, &Qout, &eff, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks, &q_bytes, &xs, &qstr, &xdiv, &beta, &lbeta};
        const int ki3 = b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9] ? K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R9 : K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R7;
        tr_span(g, i, 2u);
        launch_t(b, ki3, (eff + 63u) / 64u, max_tiles, args);
        return 2u;
      } else if (b->k[K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6]) {
        void *args[] = {&qw, &X, &Qout, &eff, &nb, &b->ms_list, &b->ms_offs, &np, &q_bytes, &xs, &qstr, &xdiv, &beta, &lbeta};
        tr_span(g, i, 2u);
        launch_t(b, K_INK_GEMM_RQ_EXP_IQ3XXS_SITU_R6, (eff + 63u) / 64u, m->n_exp, args);
        return 2u;
      }
    }
  }

  /* R17 bit 167 / R10 FLUTE / R7 Fusion E1 bit 66 / R8 Adaptive MoE bit 86: T=2..16 compact [OP_GEMV_EXP(IQ3_XXS egu), OP_SITU(Q8)] */
  if (k0 == OP_GEMV_EXP && !mk.rec && T >= 2u && T <= 16u && i + 1u < i1 &&
      ((b->ink_iq3_flute && (b->k[K_INK_FLUTE_SITU_VER_T8_R17] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_R7])) ||
       (!b->ink_iq3_flute && ((b->k[K_INK_GEXP_IQ3XXS_SITU_NJ1_R8] && b->k[K_INK_GEXP_IQ3XXS_SITU_NJM_R8]) || b->k[K_INK_GEXP_IQ3XXS_SITU_COMPACT_R7]))) &&
      o0->w->kind == MAT_RAWQ && o0->w->sub == 18u) {
    const op *o1 = &g->ops[i + 1u];
    const u32 K = o0->nh;
    const int skip_sort = T <= ink_moe_slot_max(b) && b->ink_moe_all_slot && !b->ink_iq3_flute &&
                          b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && b->k[K_INK_GEXP_IQ4NL_SLOT_R6];
    const u32 mp_a = T * K, mp_b = m->n_exp + (T * K) / 4u;
    const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
    const int use_adap = !b->ink_iq3_flute && b->k[K_INK_GEXP_IQ3XXS_SITU_NJ1_R8] && b->k[K_INK_GEXP_IQ3XXS_SITU_NJM_R8];
    const int sep_packs = use_adap && ink_moe_adap_mode() >= 1 && b->k[K_INK_MOE_SORT_ADAP_R8] &&
                          b->ms_packs1 && b->ms_npacks1 && b->ms_packsM && b->ms_npacksM;
    const int has_packs = sep_packs || (b->k[K_INK_MOE_SORT_COMPACT_R6] && b->ms_packs && b->ms_npacks);
    if (!skip_sort && has_packs && b->ms_list &&
        m->n_exp <= 256u && T * K <= 4096u && max_packs <= 160u &&
        o1->kind == OP_SITU && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->nh == K && o1->b < 0 && o1->qo >= 0 && g->bufs[o0->b].last <= i + 1u &&
        o1->n > 0u && (o1->n & 31u) == 0u && o0->w->rows == 2u * o1->n &&
        o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u &&
        g->bufs[o1->qo].stride == K * o1->bstr && (o1->bstr & 3u) == 0u &&
        (o0->astr == 0u || g->bufs[o0->a].stride == K * o0->astr) &&
        buf_disjoint(g, o0->a, o1->qo)) {
      void *qw = b->d[i].w1;
      void *X = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *bout = NULL;
      void *qout = b->arena + g->bufs[o1->qo].off;
      u32 eff = o1->n, nb = o0->w->nb, q_bytes = (u32)ie_rawq_bytes(o0->w);
      u32 xs = o0->astr ? o0->astr : g->bufs[o0->a].stride;
      u32 bstr = 0u, qstr = o1->bstr, xdiv = o0->astr ? 1u : K;
      float beta = o1->clamp, lbeta = o1->lam;
      tr_span(g, i, 2u);
      if (b->ink_iq3_flute) {
        void *fa[] = {&qw, &X, &bout, &qout, &eff, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                      &q_bytes, &xs, &bstr, &qstr, &xdiv, &beta, &lbeta};
        const int kf = b->k[K_INK_FLUTE_SITU_VER_T8_R17]
                           ? K_INK_FLUTE_SITU_VER_T8_R17
                           : (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10]
                                  ? K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_NT_R10
                                  : K_INK_GEXP_IQ3XXS_FLUTE_SITU_COMPACT_R7);
        launch_t(b, kf, eff / 32u, max_packs, fa);
      } else if (use_adap) {
        const u32 mp1 = sep_packs ? (T * K < m->n_exp ? T * K : m->n_exp) : max_packs;
        const u32 mpM = sep_packs ? ((T * K) / 2u < max_packs ? (T * K) / 2u : max_packs) : max_packs;
        void *p1 = sep_packs ? b->ms_packs1 : b->ms_packs, *np1 = sep_packs ? b->ms_npacks1 : b->ms_npacks;
        void *pM = sep_packs ? b->ms_packsM : b->ms_packs, *npM = sep_packs ? b->ms_npacksM : b->ms_npacks;
        void *fa1[] = {&qw, &X, &bout, &qout, &eff, &nb, &b->ms_list, &p1, &np1,
                       &q_bytes, &xs, &bstr, &qstr, &xdiv, &beta, &lbeta};
        void *faM[] = {&qw, &X, &bout, &qout, &eff, &nb, &b->ms_list, &pM, &npM,
                       &q_bytes, &xs, &bstr, &qstr, &xdiv, &beta, &lbeta};
        if (mp1) launch_t(b, K_INK_GEXP_IQ3XXS_SITU_NJ1_R8, eff / 32u, mp1, fa1);
        if (mpM) launch_t(b, K_INK_GEXP_IQ3XXS_SITU_NJM_R8, eff / 32u, mpM, faM);
      } else {
        void *fa[] = {&qw, &X, &bout, &qout, &eff, &nb, &b->ms_list, &b->ms_packs, &b->ms_npacks,
                      &q_bytes, &xs, &bstr, &qstr, &xdiv, &beta, &lbeta};
        launch_t(b, K_INK_GEXP_IQ3XXS_SITU_COMPACT_R7, eff / 32u, max_packs, fa);
      }
      return 2u;
    }
  }

  /* R10 FLUTE / g18 bit 37 / g09 bit 19: T==1 [OP_GEMV_EXP(IQ3_XXS egu), OP_SITU(Q8)] */
  if (k0 == OP_GEMV_EXP && !mk.rec && T == 1u && i + 1u < i1 &&
      ((b->ink_iq3_flute && (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10] || b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_R7])) ||
       (!b->ink_iq3_flute && (b->k[K_INK_GEXP_IQ3XXS_SITU_R3] || b->k[K_INK_GEXP_IQ3XXS_SITU_R2]))) &&
      o0->w->kind == MAT_RAWQ && o0->w->sub == 18u) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_SITU && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->nh == o0->nh && o1->n > 0u && (o1->n & 31u) == 0u && o0->w->rows == 2u * o1->n &&
        o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u && o1->b < 0 && o1->qo >= 0 &&
        buf_disjoint(g, o0->a, o1->qo)) {
      void *qw = b->d[i].w1;
      void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *bout = NULL;
      void *qout = b->arena + g->bufs[o1->qo].off;
      void *rt = b->arena + g->bufs[o0->c].off + o0->coff;
      u32 eff = o1->n, nb = o0->w->nb, q_bytes = (u32)ie_rawq_bytes(o0->w);
      u32 astr = o0->astr, bstr = 0u, qstr = o1->bstr;
      float beta = o1->clamp, lbeta = o1->lam;
      void *args[] = {&qw, &xq, &bout, &qout, &eff, &nb, &rt, &q_bytes, &astr, &bstr, &qstr, &beta, &lbeta};
      const int ks = b->ink_iq3_flute
                         ? (b->k[K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10]
                                ? K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_NT_R10
                                : K_INK_GEXP_IQ3XXS_FLUTE_SITU_T1_R7)
                         : (b->k[K_INK_GEXP_IQ3XXS_SITU_R3] ? K_INK_GEXP_IQ3XXS_SITU_R3 : K_INK_GEXP_IQ3XXS_SITU_R2);
      tr_span(g, i, 2u);
      launch_t(b, ks, (eff + 31u) / 32u, o0->nh, args);
      return 2u;
    }
  }

  /* Wave 11 R55 (H20 bit 121) + R89 (H20 Q4-global-KV bit 172): Single-Launch [QKV + q_clip + inline k_dyn/v_dyn + K/V sconv + vclip + f16/Q4 KV] */
  if (k0 == OP_GEMV_Q8 && !sc_tree && !mk.rec && !ctx_on && !b->kvq8 && !b->kvq4 && T >= 1u && T <= 8u &&
      (b->k[K_INK_QKV_SCONV_KV_R11] || b->k[K_INK_QKV_SCONV_KV_GLOB_Q4_R18]) &&
      b->ink_qhead_cnt && m->hd == 128u && m->n_head > 0u && m->n_kv == 8u &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u) {
    const u32 nh = m->n_head, nkv = m->n_kv, hd = 128u, qd = nh * hd, kvd = nkv * hd, nb = o0->w->nb;
    u32 n_d1 = 0u, i_qc = 0u;
    int packed = 0, has_dyn = 0;
    if (o0->w->rows == qd + 2u * kvd && i + 6u < i1 && g->ops[i + 1u].kind == OP_VCLIP) {
      const op *oqc = &g->ops[i + 1u];
      if (oqc->a == o0->b && oqc->aoff == 0u && oqc->n == qd && oqc->nh == nh && oqc->qstr == hd) {
        packed = 1; n_d1 = 2u; i_qc = i + 1u;
      }
    } else if (o0->w->rows == qd && i + 8u < i1 &&
               g->ops[i + 1u].kind == OP_GEMV_Q8 && g->ops[i + 2u].kind == OP_GEMV_Q8 &&
               g->ops[i + 3u].kind == OP_VCLIP) {
      const op *ok = &g->ops[i + 1u], *ov = &g->ops[i + 2u], *oqc = &g->ops[i + 3u];
      if (!ok->v && ok->res < 0 && !ok->nv && ok->boff == 0u && ok->w->rows == kvd && ok->w->nb == nb &&
          !ov->v && ov->res < 0 && !ov->nv && ov->boff == 0u && ov->w->rows == kvd && ov->w->nb == nb &&
          oqc->a == o0->b && oqc->aoff == 0u && oqc->n == qd && oqc->nh == nh && oqc->qstr == hd) {
        n_d1 = 4u; i_qc = i + 3u;
        if (i + 10u < i1 && g->ops[i + 4u].kind == OP_GEMV_Q8 && g->ops[i + 5u].kind == OP_GEMV_Q8) {
          const op *okd = &g->ops[i + 4u], *ovd = &g->ops[i + 5u];
          if (!okd->v && okd->res < 0 && !okd->nv && okd->boff == 0u && okd->w->nb == nb && okd->w->rows == 4u * nkv &&
              !ovd->v && ovd->res < 0 && !ovd->nv && ovd->boff == 0u && ovd->w->nb == nb && ovd->w->rows == 4u * nkv &&
              okd->a == ok->a && okd->aoff == ok->aoff && ovd->a == ov->a && ovd->aoff == ov->aoff) {
            has_dyn = 1; n_d1 = 6u;
          }
        }
      }
    }
    if (n_d1 && i + n_d1 + 4u < i1) {
      const u32 i_sc = i + n_d1, i_kv = i_sc + 4u;
      const op *oqc = &g->ops[i_qc];
      const op *ok = packed ? o0 : &g->ops[i + 1u];
      const op *ov = packed ? o0 : &g->ops[i + 2u];
      const op *okd = has_dyn ? &g->ops[i + 4u] : NULL;
      const op *ovd = has_dyn ? &g->ops[i + 5u] : NULL;
      const op *osck = &g->ops[i_sc], *okc = &g->ops[i_sc + 1u];
      const op *oscv = &g->ops[i_sc + 2u], *ovc = &g->ops[i_sc + 3u], *okv = &g->ops[i_kv];
      const int is_gq4 = (b->ink_glob_kv_mode == 2 && g->kv_len[okv->kvi] >= g->n_ctx);
      const int can_gq4 = is_gq4 && b->k[K_INK_QKV_SCONV_KV_GLOB_Q4_R18] != NULL;
      const int can_f16 = !(b->ink_glob_kv_mode && g->kv_len[okv->kvi] >= g->n_ctx) && b->k[K_INK_QKV_SCONV_KV_R11] != NULL;
      if (osck->kind == OP_SCONV && okc->kind == OP_VCLIP && oscv->kind == OP_SCONV &&
          ovc->kind == OP_VCLIP && okv->kind == OP_KV &&
          osck->n == kvd && oscv->n == kvd &&
          osck->a == ok->b && osck->aoff == (packed ? qd * 4u : 0u) &&
          oscv->a == ov->b && oscv->aoff == (packed ? (qd + kvd) * 4u : 0u) &&
          osck->c == (has_dyn ? okd->b : -1) && oscv->c == (has_dyn ? ovd->b : -1) &&
          (!has_dyn || (osck->coff == 0u && oscv->coff == 0u &&
                        g->bufs[okd->b].last <= i_kv && g->bufs[ovd->b].last <= i_kv)) &&
          okc->a == osck->b && okc->aoff == 0u && ovc->a == oscv->b && ovc->aoff == 0u &&
          okv->a == okc->b && okv->b == ovc->b && osck->escale == oscv->escale &&
          okc->clamp > 0.0f && !okc->v && !okc->norope && !ovc->v && ovc->clamp == 0.0f &&
          g->kv_len[okv->kvi] > 0u && (can_gq4 || can_f16) &&
          g->bufs[osck->b].last <= i_kv && g->bufs[okc->b].last <= i_kv &&
          g->bufs[oscv->b].last <= i_kv && g->bufs[ovc->b].last <= i_kv) {
        const int inb[3] = {o0->a, ok->a, ov->a};
        const int outb[4] = {o0->b, oqc->b, packed ? -1 : ok->b, packed ? -1 : ov->b};
        int ok_dj = 1;
        for (int a = 0; ok_dj && a < 4; a++) {
          if (outb[a] < 0) continue;
          for (int c = 0; ok_dj && c < 3; c++)
            if (!buf_disjoint(g, inb[c], outb[a])) ok_dj = 0;
          for (int d = a + 1; ok_dj && d < 4; d++)
            if (outb[d] >= 0 && !buf_disjoint(g, outb[a], outb[d])) ok_dj = 0;
        }
        if (ok_dj) {
          void *qw_q = b->d[i].w0, *qs_q = b->d[i].w1;
          void *xq_q = b->arena + g->bufs[o0->a].off + o0->aoff;
          void *y_q_raw = b->arena + g->bufs[o0->b].off + o0->boff;
          void *y_q_clip = b->arena + g->bufs[oqc->b].off + oqc->boff;
          void *qw_k = packed ? (void *)((uint32_t *)qw_q + (size_t)qd * nb * 8u) : b->d[i + 1u].w0;
          void *qs_k = packed ? (void *)((uint16_t *)qs_q + (size_t)qd * nb) : b->d[i + 1u].w1;
          void *xq_k = packed ? xq_q : (b->arena + g->bufs[ok->a].off + ok->aoff);
          void *y_k = packed ? (void *)((float *)y_q_raw + qd) : (b->arena + g->bufs[ok->b].off + ok->boff);
          void *qw_v = packed ? (void *)((uint32_t *)qw_q + (size_t)(qd + kvd) * nb * 8u) : b->d[i + 2u].w0;
          void *qs_v = packed ? (void *)((uint16_t *)qs_q + (size_t)(qd + kvd) * nb) : b->d[i + 2u].w1;
          void *xq_v = packed ? xq_q : (b->arena + g->bufs[ov->a].off + ov->aoff);
          void *y_v = packed ? (void *)((float *)y_q_raw + qd + kvd) : (b->arena + g->bufs[ov->b].off + ov->boff);
          void *qw_kd = has_dyn ? b->d[i + 4u].w0 : NULL, *qs_kd = has_dyn ? b->d[i + 4u].w1 : NULL;
          void *qw_vd = has_dyn ? b->d[i + 5u].w0 : NULL, *qs_vd = has_dyn ? b->d[i + 5u].w1 : NULL;
          void *v_qclip = b->d[i_qc].w0;
          void *vk = b->d[i_sc].w0, *vv = b->d[i_sc + 2u].w0;
          float *ring_k = b->sc_ring + (size_t)osck->scoff * 4u;
          float *ring_v = b->sc_ring + (size_t)oscv->scoff * 4u;
          float *hist_k = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)osck->scoff) : NULL;
          float *hist_v = (T > 1u && b->sc_defer) ? (b->sc_hist + (size_t)oscv->scoff) : NULL;
          void *kc0 = kv_ptr(b, 0, okv->kvi, 0), *vc0 = kv_ptr(b, 1, okv->kvi, 0);
          u32 nh_u = nh, nkv_u = nkv, hd_u = hd, nb_u = nb, kvlen = g->kv_len[okv->kvi];
          u32 norope = oqc->norope, win = oqc->win, TT = T;
          float q_clamp = oqc->clamp, q_esc = oqc->escale;
          float sc_esc = osck->escale, k_clamp = okc->clamp, v_eps = ovc->escale;
          u32 xs_q = g->bufs[o0->a].stride, xs_k = g->bufs[ok->a].stride, xs_v = g->bufs[ov->a].stride;
          u32 ys_qr = g->bufs[o0->b].stride, ys_qc = g->bufs[oqc->b].stride;
          u32 ys_k = g->bufs[ok->b].stride, ys_v = g->bufs[ov->b].stride;
          u32 hrs = hist_k ? b->sc_hist_stride : 0u;
          const uintptr_t kv_am = can_gq4 ? 7u : 15u;
          if ((((uintptr_t)y_q_raw | (uintptr_t)y_q_clip | (uintptr_t)y_k | (uintptr_t)y_v |
                (uintptr_t)vk | (uintptr_t)vv | (uintptr_t)ring_k | (uintptr_t)ring_v) & 15u) == 0u &&
              (((uintptr_t)kc0 | (uintptr_t)vc0) & kv_am) == 0u &&
              (!v_qclip || ((uintptr_t)v_qclip & 15u) == 0u) &&
              (!hist_k || ((((uintptr_t)hist_k | (uintptr_t)hist_v) & 15u) == 0u && (hrs & 3u) == 0u)) &&
              (T == 1u || ((ys_qr | ys_qc | ys_k | ys_v) & 15u) == 0u)) {
            u32 gx = (qd >> 4u) + (kvd >> 4u) + (kvd >> 4u);
            tr_span(g, i, n_d1 + 5u);
            if (can_gq4) {
              u32 rot = b->ink_glob_kv_rot;
              void *fa_q4[] = {&qw_q, &qs_q, &xq_q, &y_q_raw, &y_q_clip,
                               &qw_k, &qs_k, &xq_k, &y_k,
                               &qw_v, &qs_v, &xq_v, &y_v,
                               &qw_kd, &qs_kd, &qw_vd, &qs_vd,
                               &v_qclip,
                               &vk, &ring_k, &hist_k,
                               &vv, &ring_v, &hist_v,
                               &kc0, &vc0, &b->ink_qhead_cnt,
                               &nh_u, &nkv_u, &hd_u, &nb_u, &kvlen,
                               &q_clamp, &norope, &q_esc, &win,
                               &sc_esc, &k_clamp, &v_eps,
                               &pos, &TT,
                               &xs_q, &xs_k, &xs_v,
                               &ys_qr, &ys_qc, &ys_k, &ys_v, &hrs, &rot};
              launch(b, K_INK_QKV_SCONV_KV_GLOB_Q4_R18, gx, fa_q4);
            } else {
              void *fa[] = {&qw_q, &qs_q, &xq_q, &y_q_raw, &y_q_clip,
                            &qw_k, &qs_k, &xq_k, &y_k,
                            &qw_v, &qs_v, &xq_v, &y_v,
                            &qw_kd, &qs_kd, &qw_vd, &qs_vd,
                            &v_qclip,
                            &vk, &ring_k, &hist_k,
                            &vv, &ring_v, &hist_v,
                            &kc0, &vc0, &b->ink_qhead_cnt,
                            &nh_u, &nkv_u, &hd_u, &nb_u, &kvlen,
                            &q_clamp, &norope, &q_esc, &win,
                            &sc_esc, &k_clamp, &v_eps,
                            &pos, &TT,
                            &xs_q, &xs_k, &xs_v,
                            &ys_qr, &ys_qc, &ys_k, &ys_v, &hrs};
              launch(b, K_INK_QKV_SCONV_KV_R11, gx, fa);
            }
            return n_d1 + 5u;
          }
        }
      }
    }
  }

  /* R7/R9 Fusion D1 (bit 64 r7 T<=4 / bit 96 r9 CT=8 T=2..8; R53 2-slice T=9..16): (wqkv | wq+wk+wv) + q_clip [+ k_dyn + v_dyn] */
  if (k0 == OP_GEMV_Q8 && !mk.rec && !ctx_on && T >= 1u &&
      ((b->k[K_INK_QKV_QCLIP_T8_R9] && T <= (ink_ver_slice8() ? 16u : 8u)) || (b->k[K_INK_QKV_QCLIP_R7] && T <= 4u)) &&
      i + 1u < i1 && b->ink_qhead_cnt && m->hd == 128u && m->n_head > 0u && m->n_kv > 0u &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u) {
    static int d1_r9_t1 = -1;
    if (d1_r9_t1 < 0) d1_r9_t1 = getenv("IE_INK_D1_R9_T1") ? atoi(getenv("IE_INK_D1_R9_T1")) : 1;
    const int use_d1_r9 = b->k[K_INK_QKV_QCLIP_T8_R9] && (T >= 2u || d1_r9_t1 || !b->k[K_INK_QKV_QCLIP_R7]);
    const u32 nh = m->n_head, nkv = m->n_kv, hd = 128u, qd = nh * hd, kvd = nkv * hd, nb = o0->w->nb;
    u32 n_span = 0u, i_qc = 0u;
    int packed = 0, has_dyn = 0;
    if (o0->w->rows == qd + 2u * kvd && g->ops[i + 1u].kind == OP_VCLIP) {
      const op *oqc = &g->ops[i + 1u];
      if (oqc->a == o0->b && oqc->aoff == 0u && oqc->n == qd && oqc->nh == nh && oqc->qstr == hd) {
        packed = 1; n_span = 2u; i_qc = i + 1u;
      }
    } else if (o0->w->rows == qd && i + 3u < i1 &&
               g->ops[i + 1u].kind == OP_GEMV_Q8 && g->ops[i + 2u].kind == OP_GEMV_Q8 &&
               g->ops[i + 3u].kind == OP_VCLIP) {
      const op *ok = &g->ops[i + 1u], *ov = &g->ops[i + 2u], *oqc = &g->ops[i + 3u];
      if (!ok->v && ok->res < 0 && !ok->nv && ok->boff == 0u && ok->w->rows == kvd && ok->w->nb == nb &&
          !ov->v && ov->res < 0 && !ov->nv && ov->boff == 0u && ov->w->rows == kvd && ov->w->nb == nb &&
          oqc->a == o0->b && oqc->aoff == 0u && oqc->n == qd && oqc->nh == nh && oqc->qstr == hd) {
        n_span = 4u; i_qc = i + 3u;
        if (i + 5u < i1 && g->ops[i + 4u].kind == OP_GEMV_Q8 && g->ops[i + 5u].kind == OP_GEMV_Q8) {
          const op *okd = &g->ops[i + 4u], *ovd = &g->ops[i + 5u];
          if (!okd->v && okd->res < 0 && !okd->nv && okd->boff == 0u && okd->w->nb == nb && okd->w->rows > 0u &&
              !ovd->v && ovd->res < 0 && !ovd->nv && ovd->boff == 0u && ovd->w->nb == nb && ovd->w->rows > 0u &&
              okd->a == ok->a && okd->aoff == ok->aoff && ovd->a == ov->a && ovd->aoff == ov->aoff) {
            has_dyn = 1; n_span = 6u;
          }
        }
      }
    }
    if (n_span) {
      const op *oqc = &g->ops[i_qc];
      const op *ok = packed ? o0 : &g->ops[i + 1u];
      const op *ov = packed ? o0 : &g->ops[i + 2u];
      const op *okd = has_dyn ? &g->ops[i + 4u] : NULL;
      const op *ovd = has_dyn ? &g->ops[i + 5u] : NULL;
      const int inb[3] = {o0->a, ok->a, ov->a};
      const int outb[6] = {o0->b, oqc->b, packed ? -1 : ok->b, packed ? -1 : ov->b,
                           has_dyn ? okd->b : -1, has_dyn ? ovd->b : -1};
      int ok_dj = 1;
      for (int a = 0; ok_dj && a < 6; a++) {
        if (outb[a] < 0) continue;
        for (int c = 0; ok_dj && c < 3; c++)
          if (!buf_disjoint(g, inb[c], outb[a])) ok_dj = 0;
        for (int d = a + 1; ok_dj && d < 6; d++)
          if (outb[d] >= 0 && !buf_disjoint(g, outb[a], outb[d])) ok_dj = 0;
      }
      if (ok_dj) {
        void *qw_q = b->d[i].w0, *qs_q = b->d[i].w1;
        void *xq_q = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *y_q_raw = b->arena + g->bufs[o0->b].off + o0->boff;
        void *y_q_clip = b->arena + g->bufs[oqc->b].off + oqc->boff;
        void *qw_k = packed ? (void *)((uint32_t *)qw_q + (size_t)qd * nb * 8u) : b->d[i + 1u].w0;
        void *qs_k = packed ? (void *)((uint16_t *)qs_q + (size_t)qd * nb) : b->d[i + 1u].w1;
        void *xq_k = packed ? xq_q : (b->arena + g->bufs[ok->a].off + ok->aoff);
        void *y_k = packed ? (void *)((float *)y_q_raw + qd) : (b->arena + g->bufs[ok->b].off + ok->boff);
        void *qw_v = packed ? (void *)((uint32_t *)qw_q + (size_t)(qd + kvd) * nb * 8u) : b->d[i + 2u].w0;
        void *qs_v = packed ? (void *)((uint16_t *)qs_q + (size_t)(qd + kvd) * nb) : b->d[i + 2u].w1;
        void *xq_v = packed ? xq_q : (b->arena + g->bufs[ov->a].off + ov->aoff);
        void *y_v = packed ? (void *)((float *)y_q_raw + qd + kvd) : (b->arena + g->bufs[ov->b].off + ov->boff);
        void *qw_kd = has_dyn ? b->d[i + 4u].w0 : NULL, *qs_kd = has_dyn ? b->d[i + 4u].w1 : NULL;
        void *y_kd = has_dyn ? (b->arena + g->bufs[okd->b].off + okd->boff) : NULL;
        void *qw_vd = has_dyn ? b->d[i + 5u].w0 : NULL, *qs_vd = has_dyn ? b->d[i + 5u].w1 : NULL;
        void *y_vd = has_dyn ? (b->arena + g->bufs[ovd->b].off + ovd->boff) : NULL;
        void *v_qclip = b->d[i_qc].w0;
        u32 rows_kd = has_dyn ? okd->w->rows : 0u, rows_vd = has_dyn ? ovd->w->rows : 0u;
        u32 nh_u = nh, nkv_u = nkv, hd_u = hd, nb_u = nb, norope = oqc->norope, win = oqc->win;
        float clamp = oqc->clamp, esc = oqc->escale;
        u32 xs_q = g->bufs[o0->a].stride, xs_k = g->bufs[ok->a].stride, xs_v = g->bufs[ov->a].stride;
        u32 ys_qr = g->bufs[o0->b].stride, ys_qc = g->bufs[oqc->b].stride;
        u32 ys_k = g->bufs[ok->b].stride, ys_v = g->bufs[ov->b].stride;
        u32 ys_kd = has_dyn ? g->bufs[okd->b].stride : 0u, ys_vd = has_dyn ? g->bufs[ovd->b].stride : 0u;
        if (((uintptr_t)y_q_raw & 15u) == 0u && ((uintptr_t)y_q_clip & 15u) == 0u &&
            (!v_qclip || ((uintptr_t)v_qclip & 15u) == 0u) &&
            (T == 1u || ((ys_qr | ys_qc) & 15u) == 0u)) {
          u32 gx = use_d1_r9
                       ? ((qd >> 4u) + ((kvd + 15u) >> 4u) + ((kvd + 15u) >> 4u) +
                          (rows_kd ? ((rows_kd + 15u) >> 4u) : 0u) + (rows_vd ? ((rows_vd + 15u) >> 4u) : 0u))
                       : ((qd >> 5u) + ((kvd + 31u) >> 5u) + ((kvd + 31u) >> 5u) +
                          (rows_kd ? ((rows_kd + 31u) >> 5u) : 0u) + (rows_vd ? ((rows_vd + 31u) >> 5u) : 0u));
          if (gx >= 253u && gx <= 256u) gx = 257u;
          tr_span(g, i, n_span);
          const u32 step = use_d1_r9 ? 8u : 4u;
          for (u32 s0 = 0u; s0 < T; s0 += step) {
            u32 sT = (T - s0 > step) ? step : (T - s0);
            u32 spos = pos + s0;
            void *xq_qs = (char *)xq_q + (size_t)s0 * xs_q;
            void *y_qrs = (char *)y_q_raw + (size_t)s0 * ys_qr;
            void *y_qcs = (char *)y_q_clip + (size_t)s0 * ys_qc;
            void *xq_ks = (char *)xq_k + (size_t)s0 * xs_k;
            void *y_ks = (char *)y_k + (size_t)s0 * ys_k;
            void *xq_vs = (char *)xq_v + (size_t)s0 * xs_v;
            void *y_vs = (char *)y_v + (size_t)s0 * ys_v;
            void *y_kds = y_kd ? ((char *)y_kd + (size_t)s0 * ys_kd) : NULL;
            void *y_vds = y_vd ? ((char *)y_vd + (size_t)s0 * ys_vd) : NULL;
            void *fa[] = {&qw_q, &qs_q, &xq_qs, &y_qrs, &y_qcs,
                          &qw_k, &qs_k, &xq_ks, &y_ks,
                          &qw_v, &qs_v, &xq_vs, &y_vs,
                          &qw_kd, &qs_kd, &y_kds,
                          &qw_vd, &qs_vd, &y_vds,
                          &v_qclip, &b->ink_qhead_cnt,
                          &nh_u, &nkv_u, &hd_u, &rows_kd, &rows_vd, &nb_u,
                          &clamp, &norope, &esc, &win, &spos, &sT,
                          &xs_q, &xs_k, &xs_v,
                          &ys_qr, &ys_qc, &ys_k, &ys_v, &ys_kd, &ys_vd};
            launch(b, use_d1_r9 ? K_INK_QKV_QCLIP_T8_R9 : K_INK_QKV_QCLIP_R7, gx, fa);
          }
          return n_span;
        }
      }
    }
  }

  /* R7/R9 Fusion D2 (bit 65 r7 T<=4 / bit 97 r9 CT=8 T=2..8; R53 2-slice T=9..16): [wrel, r_clip(d_rel=16), wsink, wagt] */
  if (k0 == OP_GEMV_Q8 && !mk.rec && !ctx_on && T >= 1u &&
      ((b->k[K_INK_REL_CLIP_SINK_GATE_T8_R9] && T <= (ink_ver_slice8() ? 16u : 8u)) || (b->k[K_INK_REL_CLIP_SINK_GATE_R7] && T <= 4u)) &&
      i + 3u < i1 && m->n_head > 0u &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u && o0->w->rows == m->n_head * 16u) {
    static int d2_r9_t1 = -1;
    if (d2_r9_t1 < 0) d2_r9_t1 = getenv("IE_INK_D2_R9_T1") ? atoi(getenv("IE_INK_D2_R9_T1")) : 1;
    const int use_d2_r9 = b->k[K_INK_REL_CLIP_SINK_GATE_T8_R9] && (T >= 2u || d2_r9_t1 || !b->k[K_INK_REL_CLIP_SINK_GATE_R7]);
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u], *o3 = &g->ops[i + 3u];
    const u32 nh = m->n_head, d_rel = 16u, nb = o0->w->nb;
    if (o1->kind == OP_VCLIP && o1->a == o0->b && o1->aoff == 0u && o1->n == nh * d_rel && o1->nh == nh && o1->qstr == d_rel &&
        o2->kind == OP_GEMV_Q8 && o2->a == o0->a && o2->aoff == o0->aoff &&
        !o2->v && o2->res < 0 && !o2->nv && o2->w->nb == nb && o2->w->rows == nh &&
        o3->kind == OP_GEMV_Q8 && o3->a == o0->a && o3->aoff == o0->aoff &&
        !o3->v && o3->res < 0 && !o3->nv && o3->w->nb == nb && o3->w->rows > 0u &&
        buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->a, o2->b) && buf_disjoint(g, o0->a, o3->b) &&
        buf_disjoint(g, o1->b, o2->b) && buf_disjoint(g, o1->b, o3->b) && buf_disjoint(g, o2->b, o3->b)) {
      void *qw_r = b->d[i].w0, *qs_r = b->d[i].w1, *v_rc = b->d[i + 1u].w0;
      void *y_rc = b->arena + g->bufs[o1->b].off + o1->boff;
      void *qw_s = b->d[i + 2u].w0, *qs_s = b->d[i + 2u].w1;
      void *y_s = b->arena + g->bufs[o2->b].off + o2->boff;
      void *qw_g = b->d[i + 3u].w0, *qs_g = b->d[i + 3u].w1;
      void *y_g = b->arena + g->bufs[o3->b].off + o3->boff;
      void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
      u32 nh_u = nh, dr_u = d_rel, rows_g = o3->w->rows, nb_u = nb;
      u32 norope = o1->norope, win = o1->win;
      float clamp = o1->clamp, esc = o1->escale;
      u32 xs = g->bufs[o0->a].stride, ys_rc = g->bufs[o1->b].stride;
      u32 ys_s = g->bufs[o2->b].stride, ys_g = g->bufs[o3->b].stride;
      if (((uintptr_t)y_rc & 15u) == 0u && (!v_rc || ((uintptr_t)v_rc & 15u) == 0u) &&
          (T == 1u || (ys_rc & 15u) == 0u)) {
        u32 gx = use_d2_r9 ? (nh + ((nh + 15u) >> 4u) + ((rows_g + 15u) >> 4u))
                           : (((nh + 7u) >> 3u) + ((nh + 31u) >> 5u) + ((rows_g + 31u) >> 5u));
        if (gx >= 253u && gx <= 256u) gx = 257u;
        tr_span(g, i, 4u);
        const u32 step = use_d2_r9 ? 8u : 4u;
        for (u32 s0 = 0u; s0 < T; s0 += step) {
          u32 sT = (T - s0 > step) ? step : (T - s0);
          u32 spos = pos + s0;
          void *xq_s = (char *)xq + (size_t)s0 * xs;
          void *y_rcs = (char *)y_rc + (size_t)s0 * ys_rc;
          void *y_ss = (char *)y_s + (size_t)s0 * ys_s;
          void *y_gs = (char *)y_g + (size_t)s0 * ys_g;
          void *fa[] = {&qw_r, &qs_r, &v_rc, &y_rcs,
                        &qw_s, &qs_s, &y_ss,
                        &qw_g, &qs_g, &y_gs,
                        &xq_s, &nh_u, &dr_u, &rows_g, &nb_u,
                        &clamp, &norope, &esc, &win, &spos, &sT,
                        &xs, &ys_rc, &ys_s, &ys_g};
          launch(b, use_d2_r9 ? K_INK_REL_CLIP_SINK_GATE_T8_R9 : K_INK_REL_CLIP_SINK_GATE_R7, gx, fa);
        }
        return 4u;
      }
    }
  }

  /* g10 bit 21: T==1 adjacent [OP_GEMV_Q8, OP_GEMV_Q8] sharing xq (wsink + wagt) -> ie_inkling_gemv_q8_multi2_r2 */
  if (k0 == OP_GEMV_Q8 && !mk.rec && T == 1u && i + 1u < i1 && b->k[K_INK_GEMV_Q8_MULTI2_R2]) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_GEMV_Q8 && o0->a == o1->a && o0->aoff == o1->aoff &&
        o0->res < 0 && o1->res < 0 && !o0->nv && !o1->nv &&
        o0->w->nb == o1->w->nb && o0->w->nb >= 8u && (o0->w->nb & 7u) == 0u &&
        o0->w->rows > 0u && o1->w->rows > 0u) {
      void *qw0 = b->d[i].w0, *qs0 = b->d[i].w1, *bias0 = b->d[i].bias;
      void *y0 = b->arena + g->bufs[o0->b].off + o0->boff;
      u32 rows0 = o0->w->rows;
      void *qw1 = b->d[i + 1u].w0, *qs1 = b->d[i + 1u].w1, *bias1 = b->d[i + 1u].bias;
      void *y1 = b->arena + g->bufs[o1->b].off + o1->boff;
      u32 rows1 = o1->w->rows;
      void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
      u32 nb = o0->w->nb;
      void *args[] = {&qw0, &qs0, &bias0, &y0, &rows0, &qw1, &qs1, &bias1, &y1, &rows1, &xq, &nb};
      tr_span(g, i, 2u);
      launch(b, K_INK_GEMV_Q8_MULTI2_R2, ((rows0 + 31u) / 32u) + ((rows1 + 31u) / 32u), args);
      return 2u;
    }
  }

  /* R74 H07 (IE_INK_Q8_MULTI3=1, bit 148, opt-in OFF): T >= 17 multi-projection Q8_0 prefill WMMA */
  if (k0 == OP_GEMV_Q8 && !mk.rec && !ctx_on && !gdump_on() && T >= 17u &&
      ink_q8_multi3_want() && b->k[K_INK_GEMM_Q8_MULTI3_R13] &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->nb >= 4u && (o0->w->nb & 3u) == 0u && o0->w->rows > 0u) {
    const u32 nb = o0->w->nb;
    /* Pattern 1 (4 ops): [wrel, r_clip(d_rel=16), wsink, wagt] sharing xq -> 1 launch */
    if (i + 3u < i1 && m->n_head > 0u && o0->w->rows == m->n_head * 16u) {
      const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u], *o3 = &g->ops[i + 3u];
      if (o1->kind == OP_VCLIP && o1->a == o0->b && o1->aoff == 0u && o1->n == m->n_head * 16u &&
          o1->nh == m->n_head && o1->qstr == 16u && g->bufs[o0->b].last <= i + 1u &&
          o2->kind == OP_GEMV_Q8 && o2->a == o0->a && o2->aoff == o0->aoff &&
          !o2->v && o2->res < 0 && !o2->nv && o2->w->nb == nb && o2->w->rows > 0u &&
          o3->kind == OP_GEMV_Q8 && o3->a == o0->a && o3->aoff == o0->aoff &&
          !o3->v && o3->res < 0 && !o3->nv && o3->w->nb == nb && o3->w->rows > 0u &&
          buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->a, o2->b) && buf_disjoint(g, o0->a, o3->b) &&
          buf_disjoint(g, o1->b, o2->b) && buf_disjoint(g, o1->b, o3->b) && buf_disjoint(g, o2->b, o3->b)) {
        void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *qwA = b->d[i].w0, *qsA = b->d[i].w1, *yA = b->arena + g->bufs[o1->b].off + o1->boff;
        void *qwB = b->d[i + 2u].w0, *qsB = b->d[i + 2u].w1, *yB = b->arena + g->bufs[o2->b].off + o2->boff;
        void *qwC = b->d[i + 3u].w0, *qsC = b->d[i + 3u].w1, *yC = b->arena + g->bufs[o3->b].off + o3->boff;
        void *av_v = b->d[i + 1u].w0;
        u32 nb_u = nb, TT = T, xs = g->bufs[o0->a].stride;
        u32 rowsA = o0->w->rows, ysA = g->bufs[o1->b].stride / 4u;
        u32 rowsB = o2->w->rows, ysB = g->bufs[o2->b].stride / 4u;
        u32 rowsC = o3->w->rows, ysC = g->bufs[o3->b].stride / 4u;
        u32 vhd = 16u, vnr = o1->norope, vwin = o1->win, vpos0 = pos;
        float vcl = o1->clamp, vesc = o1->escale;
        const u32 nrt = ((rowsA + 63u) / 64u) + ((rowsB + 63u) / 64u) + ((rowsC + 63u) / 64u);
        void *ma[] = {&xq, &nb_u, &TT, &xs,
                      &qwA, &qsA, &yA, &rowsA, &ysA,
                      &qwB, &qsB, &yB, &rowsB, &ysB,
                      &qwC, &qsC, &yC, &rowsC, &ysC,
                      &av_v, &vhd, &vcl, &vnr, &vesc, &vwin, &vpos0};
        tr_span(g, i, 4u);
        launch(b, K_INK_GEMM_Q8_MULTI3_R13, nrt * ((T + 63u) / 64u), ma);
        return 4u;
      }
    }
    /* Pattern 2 (3 ops): [wq, wk, wv] sharing xq -> 1 launch */
    if (i + 2u < i1) {
      const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u];
      if (o1->kind == OP_GEMV_Q8 && o2->kind == OP_GEMV_Q8 &&
          o1->a == o0->a && o1->aoff == o0->aoff && o2->a == o0->a && o2->aoff == o0->aoff &&
          !o1->v && o1->res < 0 && !o1->nv && o1->w->nb == nb && o1->w->rows > 0u &&
          !o2->v && o2->res < 0 && !o2->nv && o2->w->nb == nb && o2->w->rows > 0u &&
          buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->a, o2->b) &&
          buf_disjoint(g, o0->b, o1->b) && buf_disjoint(g, o0->b, o2->b) && buf_disjoint(g, o1->b, o2->b)) {
        void *xq = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *qwA = b->d[i].w0, *qsA = b->d[i].w1, *yA = b->arena + g->bufs[o0->b].off + o0->boff;
        void *qwB = b->d[i + 1u].w0, *qsB = b->d[i + 1u].w1, *yB = b->arena + g->bufs[o1->b].off + o1->boff;
        void *qwC = b->d[i + 2u].w0, *qsC = b->d[i + 2u].w1, *yC = b->arena + g->bufs[o2->b].off + o2->boff;
        void *av_v = NULL;
        u32 nb_u = nb, TT = T, xs = g->bufs[o0->a].stride;
        u32 rowsA = o0->w->rows, ysA = g->bufs[o0->b].stride / 4u;
        u32 rowsB = o1->w->rows, ysB = g->bufs[o1->b].stride / 4u;
        u32 rowsC = o2->w->rows, ysC = g->bufs[o2->b].stride / 4u;
        u32 vhd = 0u, vnr = 0u, vwin = 0u, vpos0 = 0u;
        float vcl = 0.0f, vesc = 0.0f;
        const u32 nrt = ((rowsA + 63u) / 64u) + ((rowsB + 63u) / 64u) + ((rowsC + 63u) / 64u);
        void *ma[] = {&xq, &nb_u, &TT, &xs,
                      &qwA, &qsA, &yA, &rowsA, &ysA,
                      &qwB, &qsB, &yB, &rowsB, &ysB,
                      &qwC, &qsC, &yC, &rowsC, &ysC,
                      &av_v, &vhd, &vcl, &vnr, &vesc, &vwin, &vpos0};
        tr_span(g, i, 3u);
        launch(b, K_INK_GEMM_Q8_MULTI3_R13, nrt * ((T + 63u) / 64u), ma);
        return 3u;
      }
    }
  }

  /* R63 (H16 bit 123): 1-launch persistent MonoMoE for T==1 core resident MoE layers (8 ops -> 1 launch) */
  if (k0 == OP_GEMV_F32 && !ctx_on && !mk.rec && !b->ink_sp_poisoned && T == 1u && i + 7u < i1 &&
      b->k[K_INK_MONOMOE_T1_R11] && b->ink_sp_sync &&
      (!b->moe_c_on || !b->moe_c || o0->layer < 0 || (u32)o0->layer >= m->n_layer || !b->moe_c[o0->layer].active) &&
      !o0->v && o0->res < 0 && !o0->nv && o0->boff == 0u &&
      o0->w->rows > 0u && o0->w->rows <= 256u && o0->w->cols > 0u && (o0->w->cols & 31u) == 0u) {
    const op *o1 = &g->ops[i + 1u], *o2 = &g->ops[i + 2u], *o3 = &g->ops[i + 3u];
    const op *o4 = &g->ops[i + 4u], *o5 = &g->ops[i + 5u], *o6 = &g->ops[i + 6u], *o7 = &g->ops[i + 7u];
    if (o1->kind == OP_MOE_ROUTE && o2->kind == OP_GEMV_EXP && o3->kind == OP_SITU &&
        o4->kind == OP_GEMV_EXP && o5->kind == OP_MOE_SUM && o6->kind == OP_SCONV && o7->kind == OP_ADD &&
        o1->a == o0->b && o1->aoff == 0u && o1->n == o0->w->rows && o1->nh > 0u && o1->nh <= 32u &&
        o2->w->kind == MAT_RAWQ && o2->w->sub == 18u && o2->c == o1->b && o2->boff == 0u &&
        o2->nh == o1->nh && o2->w->nb >= 8u && (o2->w->nb & 7u) == 0u &&
        o3->a == o2->b && o3->aoff == 0u && o3->nh == o1->nh && o3->n > 0u && (o3->n & 31u) == 0u &&
        o2->w->rows == 2u * o3->n && o3->b < 0 && o3->qo >= 0 &&
        o4->w->kind == MAT_IQ4NL && o4->a == o3->qo && o4->c == o1->b && o4->nh == o1->nh &&
        o4->w->rows == o0->w->cols && o4->w->cols == o3->n &&
        o5->res < 0 && o5->a == o4->b && o5->c == o1->b && o5->n == o0->w->cols && o5->nh == o1->nh &&
        o6->c < 0 && o6->a == o5->b && o6->aoff == 0u && o6->n == o0->w->cols &&
        o7->n == o0->w->cols && (o7->a == o6->b || o7->b == o6->b)) {
      const int rb = (o7->a == o6->b) ? o7->b : o7->a;
      const u32 roff = (o7->a == o6->b) ? o7->boff : o7->aoff;
      void *w_rtr = b->d[i].w0;
      void *ffn_in = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *logits = b->arena + g->bufs[o0->b].off + o0->boff;
      void *ebias = b->d[i + 1u].w0;
      void *route = b->arena + g->bufs[o1->b].off + o1->boff;
      float r_scale = m->escale;
      void *qw_gu = b->d[i + 2u].w1;
      void *ffn_in_q8 = b->arena + g->bufs[o2->a].off + o2->aoff;
      void *exp_mid_q8 = b->arena + g->bufs[o3->qo].off;
      u32 q_bytes_gu = (u32)ie_rawq_bytes(o2->w), qstr_mid = o3->bstr;
      float beta = o3->clamp, lbeta = o3->lam;
      void *qw_dn = b->d[i + 4u].w0, *qs_dn = b->d[i + 4u].w1;
      void *yd = b->arena + g->bufs[o4->b].off + o4->boff;
      u32 qwn_dn = (u32)mat_qw_words(o4->w->kind, o4->w->rows, o4->w->cols);
      u32 qsn_dn = (u32)mat_qs_n(o4->w->kind, o4->w->rows, o4->w->cols);
      void *v_conv = b->d[i + 6u].w0;
      float *ring = b->sc_ring + (size_t)o6->scoff * 4u;
      void *res = b->arena + g->bufs[rb].off + roff;
      void *out = b->arena + g->bufs[o7->c].off + o7->coff;
      float escale = o6->escale;
      u32 dim = o0->w->cols, eff = o3->n, n_exp = o0->w->rows, K = o1->nh;
      u32 ng = ink_h16_ng(), flags = b->ink_iq3_flute ? 1u : 0u;
      uint64_t bt = 0ull, kt = 0ull;
      if (((uintptr_t)yd & 15u) == 0u && ((uintptr_t)v_conv & 15u) == 0u &&
          ((uintptr_t)ring & 15u) == 0u && ((uintptr_t)res & 15u) == 0u && ((uintptr_t)out & 15u) == 0u) {
        if (!b->ink_h16_probed) {
          u32 pflags = flags | 2u;
          void *pa[] = {&w_rtr, &ffn_in, &logits, &ebias, &route, &r_scale,
                        &qw_gu, &ffn_in_q8, &exp_mid_q8, &q_bytes_gu, &qstr_mid, &beta, &lbeta,
                        &qw_dn, &qs_dn, &yd, &qwn_dn, &qsn_dn,
                        &v_conv, &ring, &res, &out, &escale, &pos,
                        &dim, &eff, &n_exp, &K, &ng, &pflags, &b->ink_sp_sync, &bt, &kt};
          launch(b, K_INK_MONOMOE_T1_R11, ng, pa);
          HIP(H.StreamSynchronize(cur_stream));
          u32 pf = 0u;
          HIP(H.Memcpy(&pf, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost));
          b->ink_h16_probed = 1;
          if (pf != 0u) {
            b->ink_sp_poisoned = 1;
            fprintf(stderr, "gpu: H16 MonoMoE co-residency probe FAILED (flag=%u) -> latching off\n", pf);
          }
        }
        if (!b->ink_sp_poisoned) {
          void *fa[] = {&w_rtr, &ffn_in, &logits, &ebias, &route, &r_scale,
                        &qw_gu, &ffn_in_q8, &exp_mid_q8, &q_bytes_gu, &qstr_mid, &beta, &lbeta,
                        &qw_dn, &qs_dn, &yd, &qwn_dn, &qsn_dn,
                        &v_conv, &ring, &res, &out, &escale, &pos,
                        &dim, &eff, &n_exp, &K, &ng, &flags, &b->ink_sp_sync, &bt, &kt};
          b->ink_sp_used = 1;
          tr_span(g, i, 8u);
          launch(b, K_INK_MONOMOE_T1_R11, ng, fa);
          if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o1, route, g->bufs[o1->b].stride, 1u);
          return 8u;
        }
      }
    }
  }

  /* R7 Fusion A bit 59: T==1 exact [OP_GEMV_F32(router), OP_MOE_ROUTE] -> ie_inkling_router_route_exact_t1_r7 */
  if (k0 == OP_GEMV_F32 && !mk.rec && T == 1u && i + 1u < i1 && b->k[K_INK_ROUTER_ROUTE_EXACT_T1_R7] &&
      !o0->v && o0->res < 0 && !o0->nv && o0->w->rows > 0u && o0->w->rows <= 256u && o0->w->cols > 0u &&
      b->gm_count) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_MOE_ROUTE && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->n == o0->w->rows && o1->nh > 0u && o1->nh <= 32u &&
        buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b)) {
      void *w = b->d[i].w0;
      void *x = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *lg = b->arena + g->bufs[o0->b].off + o0->boff;
      void *eb = b->d[i + 1u].w0;
      void *rt = b->arena + g->bufs[o1->b].off + o1->boff;
      u32 rows = o0->w->rows, cols = o0->w->cols, K = o1->nh;
      float sc = m->escale;
      u32 gx = (rows >= 253u && rows <= 256u) ? 257u : rows;
      void *args[] = {&w, &x, &lg, &rows, &cols, &K, &eb, &sc, &rt, &b->gm_count};
      tr_span(g, i, 2u);
      launch(b, K_INK_ROUTER_ROUTE_EXACT_T1_R7, gx, args);
      if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o1, rt, g->bufs[o1->b].stride, 1u);
      return 2u;
    }
  }

  /* R7 Fusion A bit 60: T=2..16 exact [OP_GEMV_F32(router), OP_MOE_ROUTE (+ compact sort)] -> ie_inkling_router_route_sort_ver_r7 */
  if (k0 == OP_GEMV_F32 && !mk.rec && T >= 2u && T <= 16u && i + 1u < i1 && b->k[K_INK_ROUTER_ROUTE_SORT_VER_R7] &&
      !(!b->ink_iq3_flute && !b->ink_iq4_wave && b->k[K_INK_MOE_SORT_ADAP_R8] && ink_moe_adap_mode() == 1) &&
      !o0->v && o0->res < 0 && !o0->nv && o0->w->rows > 0u && o0->w->rows <= 256u && o0->w->cols > 0u &&
      b->gm_count) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_MOE_ROUTE && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->n == o0->w->rows && o1->nh > 0u && o1->nh <= 32u && T * o1->nh <= 512u &&
        buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b)) {
      const u32 K = o1->nh, ne = m->n_exp;
      const u32 slot_max = ink_moe_slot_max(b);
      const int skip_sort = T <= slot_max && b->ink_moe_all_slot && !b->ink_iq3_flute && !b->ink_iq4_wave &&
                            b->k[K_INK_GEXP_RAW_IQ3XXS_SLOT_R6] && b->k[K_INK_GEXP_IQ4NL_SLOT_R6];
      const u32 mp_a = T * K, mp_b = ne + (T * K) / 4u;
      const u32 max_packs = mp_a < mp_b ? mp_a : mp_b;
      const int need_compact = !skip_sort && o0->w->rows == ne && b->k[K_INK_MOE_SORT_COMPACT_R6] &&
                               b->ms_offs && b->ms_list && b->ms_packs && b->ms_npacks &&
                               ne <= 256u && max_packs <= 160u;
      if (skip_sort || need_compact) {
        void *w = b->d[i].w0;
        void *x = b->arena + g->bufs[o0->a].off + o0->aoff;
        void *lg = b->arena + g->bufs[o0->b].off + o0->boff;
        void *eb = b->d[i + 1u].w0;
        void *rt = b->arena + g->bufs[o1->b].off + o1->boff;
        u32 rows = o0->w->rows, cols = o0->w->cols, TT = T, KK = K;
        u32 xs = g->bufs[o0->a].stride, ls = g->bufs[o0->b].stride, rst = g->bufs[o1->b].stride;
        float sc = m->escale;
        void *offs_p = need_compact ? (void *)b->ms_offs : NULL;
        void *list_p = need_compact ? (void *)b->ms_list : NULL;
        void *packs_p = need_compact ? (void *)b->ms_packs : NULL;
        void *npacks_p = need_compact ? (void *)b->ms_npacks : NULL;
        void *args[] = {&w, &x, &lg, &rows, &cols, &TT, &KK, &eb, &sc, &rt, &xs, &ls, &rst,
                        &offs_p, &list_p, &packs_p, &npacks_p, &b->gm_count};
        tr_span(g, i, 2u);
        launch(b, K_INK_ROUTER_ROUTE_SORT_VER_R7, (rows + 3u) / 4u, args);
        if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o1, rt, rst, T);
        if (need_compact && !b->ink_iq3_flute && !b->ink_iq4_wave && b->k[K_INK_MOE_SORT_ADAP_R8] && ink_moe_adap_mode() == 2 &&
            b->ms_packs1 && b->ms_npacks1 && b->ms_packsM && b->ms_npacksM) {
          u32 ne_u = ne;
          void *sa[] = {&rt, &rst, &TT, &KK, &ne_u, &b->ms_offs, &b->ms_list,
                        &b->ms_packs1, &b->ms_npacks1, &b->ms_packsM, &b->ms_npacksM};
          launch(b, K_INK_MOE_SORT_ADAP_R8, 1u, sa);
        }
        return 2u;
      }
    }
  }

  /* R49 bit 151 / R10 bit 117 (H08) / R7 bit 74: T >= 17 [OP_GEMV_F32(router), OP_MOE_ROUTE] (+ worklist/sort) */
  if (k0 == OP_GEMV_F32 && !mk.rec && T >= 17u && i + 1u < i1 &&
      ((ink_router_r13_mode() == 1 && b->k[K_INK_GEMM_F32_ROUTER_BF16_R13]) ||
       (ink_router_r13_mode() == 2 && b->k[K_INK_GEMM_F32_ROUTER_EXACT_R13]) ||
       b->k[K_INK_GEMM_F32_ROUTER_BF16_R10] || b->k[K_INK_ROUTER_ROUTE_PF_R7]) &&
      !o0->v && o0->res < 0 && !o0->nv && o0->w->rows > 0u && o0->w->rows <= 256u &&
      o0->w->cols > 0u && (o0->w->cols & 3u) == 0u && b->at_count) {
    const int r13_m = ink_router_r13_mode();
    const int use_r13_bf16 = (r13_m == 1) && b->k[K_INK_GEMM_F32_ROUTER_BF16_R13] &&
                             o0->w->cols >= 16u && (o0->w->cols & 15u) == 0u &&
                             ((T + 31u) / 32u) <= m->n_head * b->at_tmax;
    const int use_r13_exact = !use_r13_bf16 && (r13_m == 2) && b->k[K_INK_GEMM_F32_ROUTER_EXACT_R13] &&
                              o0->w->cols >= 16u && (o0->w->cols & 15u) == 0u &&
                              ((T + 31u) / 32u) <= m->n_head * b->at_tmax;
    const int use_bf16 = !use_r13_bf16 && !use_r13_exact && b->k[K_INK_GEMM_F32_ROUTER_BF16_R10] &&
                         o0->w->cols >= 16u && (o0->w->cols & 15u) == 0u &&
                         ((T + 15u) / 16u) <= m->n_head * b->at_tmax;
    const int use_r7 = !use_r13_bf16 && !use_r13_exact && !use_bf16 &&
                       b->k[K_INK_ROUTER_ROUTE_PF_R7] && ((T + 63u) / 64u) <= m->n_head * b->at_tmax;
    const op *o1 = &g->ops[i + 1u];
    if ((use_r13_bf16 || use_r13_exact || use_bf16 || use_r7) && o1->kind == OP_MOE_ROUTE && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->n == o0->w->rows && o1->nh > 0u && o1->nh <= 32u &&
        buf_disjoint(g, o0->a, o0->b) && buf_disjoint(g, o0->a, o1->b) && buf_disjoint(g, o0->b, o1->b)) {
      void *w = b->d[i].w0;
      void *x = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *lg = b->arena + g->bufs[o0->b].off + o0->boff;
      void *eb = b->d[i + 1u].w0;
      void *rt = b->arena + g->bufs[o1->b].off + o1->boff;
      void *nul = NULL;
      u32 rows = o0->w->rows, cols = o0->w->cols, TT = T, K = o1->nh;
      u32 xs = g->bufs[o0->a].stride, ys = g->bufs[o0->b].stride, rs = 0u, ost = g->bufs[o1->b].stride;
      float sc = m->escale;
      if ((xs & 15u) == 0u && (((uintptr_t)w) & 15u) == 0u && (((uintptr_t)x) & 15u) == 0u) {
        void *fa[] = {&w, &x, &lg, &rows, &cols, &nul, &nul, &xs, &ys, &rs, &TT,
                      &K, &eb, &sc, &rt, &ost, &b->at_count};
        tr_span(g, i, 2u);
        if (use_r13_bf16) launch_t(b, K_INK_GEMM_F32_ROUTER_BF16_R13, (rows + 31u) / 32u, (T + 31u) / 32u, fa);
        else if (use_r13_exact) launch_t(b, K_INK_GEMM_F32_ROUTER_EXACT_R13, (rows + 31u) / 32u, (T + 31u) / 32u, fa);
        else if (use_bf16) launch_t(b, K_INK_GEMM_F32_ROUTER_BF16_R10, (rows + 31u) / 32u, (T + 15u) / 16u, fa);
        else launch_t(b, K_INK_ROUTER_ROUTE_PF_R7, (rows + 31u) / 32u, (T + 63u) / 64u, fa);
        if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o1, rt, ost, T);
        u32 ne = m->n_exp;
        if (T * K > IE_MS_MAXP || ne > 1024u)
          ie_die("flint chunk: %u pairs (at most %u), %u experts (at most 1024)", T * K, IE_MS_MAXP, ne);
        const u32 mt_a = T * K, mt_b = ne + (T * K) / 64u;
        const u32 max_tiles = mt_a < mt_b ? mt_a : mt_b;
        if (b->k[K_INK_MOE_PF_WORKLIST_R7] && b->ms_packs && b->ms_npacks &&
            ne > 0u && ne <= 256u && T * K <= 8192u && max_tiles <= 512u) {
          void *sa[] = {&rt, &ost, &TT, &K, &ne, &b->ms_offs, &b->ms_list, &b->ms_packs, &b->ms_npacks};
          launch(b, K_INK_MOE_PF_WORKLIST_R7, 1, sa);
        } else {
          void *sa[] = {&rt, &ost, &TT, &K, &ne, &b->ms_offs, &b->ms_list};
          launch(b, (b->k[K_INK_MOE_SORT] && mk_ok_k(K_INK_MOE_SORT) && T * K <= 8192u && ne <= 1024u) ? K_INK_MOE_SORT : K_MOE_SORT, 1, sa);
        }
        return 2u;
      }
    }
  }

  /* g14 bit 31: T==1 [OP_GEMV_F32(router), OP_MOE_ROUTE] -> ie_inkling_router_route_dec_r2 */
  if (k0 == OP_GEMV_F32 && !mk.rec && T == 1u && i + 1u < i1 && b->k[K_INK_ROUTER_ROUTE_DEC_R2] &&
      !o0->v && o0->res < 0 && !o0->nv && o0->w->rows > 0u && o0->w->rows <= 256u &&
      o0->w->cols > 0u && (o0->w->cols & 3u) == 0u) {
    const op *o1 = &g->ops[i + 1u];
    if (o1->kind == OP_MOE_ROUTE && o1->a == o0->b && o1->aoff == 0u && o0->boff == 0u &&
        o1->n == o0->w->rows && o1->nh > 0u && o1->nh <= 32u) {
      void *w = b->d[i].w0;
      void *x = b->arena + g->bufs[o0->a].off + o0->aoff;
      void *lg = b->arena + g->bufs[o0->b].off + o0->boff;
      void *eb = b->d[i + 1u].w0;
      void *rt = b->arena + g->bufs[o1->b].off + o1->boff;
      u32 rows = o0->w->rows, cols = o0->w->cols, K = o1->nh;
      float sc = m->escale;
      if (((uintptr_t)w & 15u) == 0u && ((uintptr_t)x & 15u) == 0u && b->gm_count) {
        void *args[] = {&w, &x, &lg, &rows, &cols, &K, &eb, &sc, &rt, &b->gm_count};
        tr_span(g, i, 2u);
        launch(b, K_INK_ROUTER_ROUTE_DEC_R2, (rows + 3u) / 4u, args);
        if (__builtin_expect(b->route_stats != NULL, 0)) route_stats_record(b, o1, rt, g->bufs[o1->b].stride, 1u);
        return 2u;
      }
    }
  }

  /* R34 bit 90: Low-VGPR (<=64) WDDM-guarded sub-span persistent glue dispatcher (ie_inkling_subspan_glue_r8). */
  if (!ctx_on && !mk.rec && !b->ink_sp_poisoned && b->k[K_INK_SUBSPAN_GLUE_R8] &&
      b->ink_sp_dev && b->ink_sp_sync && T >= 1u && T <= 16u) {
    typedef struct __attribute__((aligned(16))) {
      u32 op, flags, n, a0, a1, a2, a3, f0, f1, a4;
      unsigned long long p0, p1, p2, p3, p4;
    } ink_r8_sp_task_t;
    _Static_assert(sizeof(ink_r8_sp_task_t) == 80u, "ink_r8_sp_task_t must be 80 bytes");
    static int sp_min_env = -1, sp_ng_env = -1;
    if (sp_min_env < 0) {
      sp_min_env = getenv("IE_INK_SUBSPAN_MIN") ? atoi(getenv("IE_INK_SUBSPAN_MIN")) : 2;
      if (sp_min_env < 1) sp_min_env = 1;
      sp_ng_env = getenv("IE_INK_SUBSPAN_NG") ? atoi(getenv("IE_INK_SUBSPAN_NG")) : 32;
      if (sp_ng_env < 1) sp_ng_env = 1;
      if (sp_ng_env > 64) sp_ng_env = 64; /* hard WDDM co-residency cap <= 64 */
    }
    ink_r8_sp_task_t tasks[16];
    int wbufs[32];
    u32 nt = 0u, nw = 0u;
    for (u32 j = i; j < i1 && nt < 16u; j++) {
      const op *oj = &g->ops[j];
      ink_r8_sp_task_t tk;
      memset(&tk, 0, sizeof tk);
      int rb[3] = {-1, -1, -1}, wb[2] = {-1, -1};
      int ok = 0;
      if (oj->kind == OP_COPY && oj->n > 0u && (oj->n & 3u) == 0u) {
        void *s_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *d_p = b->arena + g->bufs[oj->b].off + oj->boff;
        const u32 ss = g->bufs[oj->a].stride, ds = g->bufs[oj->b].stride;
        if (((uintptr_t)s_p & 15u) == 0u && ((uintptr_t)d_p & 15u) == 0u && (T == 1u || ((ss | ds) & 15u) == 0u)) {
          tk.op = 1u; tk.n = oj->n; tk.a0 = T; tk.a1 = ss; tk.a2 = ds;
          tk.p0 = (unsigned long long)(uintptr_t)s_p; tk.p1 = (unsigned long long)(uintptr_t)d_p;
          rb[0] = oj->a; wb[0] = oj->b; ok = 1;
        }
      } else if (oj->kind == OP_ADD && oj->n > 0u && (oj->n & 3u) == 0u) {
        void *a_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *b_p = b->arena + g->bufs[oj->b].off + oj->boff;
        void *c_p = b->arena + g->bufs[oj->c].off + oj->coff;
        const u32 as = g->bufs[oj->a].stride, bs = g->bufs[oj->b].stride, cs = g->bufs[oj->c].stride;
        if (((uintptr_t)a_p & 15u) == 0u && ((uintptr_t)b_p & 15u) == 0u && ((uintptr_t)c_p & 15u) == 0u &&
            (T == 1u || ((as | bs | cs) & 15u) == 0u)) {
          tk.op = 0u; tk.n = oj->n; tk.a0 = T; tk.a1 = as; tk.a2 = bs; tk.a3 = cs;
          tk.p0 = (unsigned long long)(uintptr_t)a_p; tk.p1 = (unsigned long long)(uintptr_t)b_p;
          tk.p2 = (unsigned long long)(uintptr_t)c_p;
          rb[0] = oj->a; rb[1] = oj->b; wb[0] = oj->c; ok = 1;
        }
      } else if (oj->kind == OP_RMSNORM && oj->n == 2304u && oj->v != NULL &&
                 !(b->base.ext_rows && oj->v == &b->m->tok_norm)) {
        void *x_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *w_p = b->d[j].w0;
        void *q_p = oj->qo >= 0 ? (b->arena + g->bufs[oj->qo].off) : NULL;
        void *y_p = (oj->dead_b && deadb_on() && q_p) ? NULL : (b->arena + g->bufs[oj->b].off + oj->boff);
        const u32 xs = g->bufs[oj->a].stride, ys = g->bufs[oj->b].stride, qs = oj->qo >= 0 ? g->bufs[oj->qo].stride : 0u;
        if (((uintptr_t)x_p & 15u) == 0u && ((uintptr_t)w_p & 15u) == 0u &&
            (!y_p || ((uintptr_t)y_p & 15u) == 0u) && (T == 1u || ((xs | ys | qs) & 15u) == 0u)) {
          tk.op = 3u; tk.n = 2304u; tk.a0 = T; tk.a1 = xs; tk.a2 = ys; tk.a3 = qs;
          float eps = m->eps; memcpy(&tk.f0, &eps, 4u);
          tk.p0 = (unsigned long long)(uintptr_t)x_p; tk.p1 = (unsigned long long)(uintptr_t)w_p;
          tk.p2 = (unsigned long long)(uintptr_t)y_p; tk.p3 = (unsigned long long)(uintptr_t)q_p;
          rb[0] = oj->a; wb[0] = oj->b; wb[1] = oj->qo; ok = 1;
        }
      } else if (oj->kind == OP_GATE && oj->n > 0u && (oj->n & 31u) == 0u) {
        void *a_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *gt_p = b->arena + g->bufs[oj->b].off + oj->boff;
        void *q_p = oj->qo >= 0 ? (b->arena + g->bufs[oj->qo].off) : NULL;
        void *o_p = (oj->dead_b && deadb_on() && q_p) ? NULL : a_p;
        const u32 as = g->bufs[oj->a].stride, gs = g->bufs[oj->b].stride, qs = oj->qo >= 0 ? g->bufs[oj->qo].stride : 0u;
        if (((uintptr_t)a_p & 15u) == 0u && ((uintptr_t)gt_p & 15u) == 0u && (T == 1u || ((as | gs | qs) & 15u) == 0u)) {
          tk.op = 2u; tk.n = oj->n; tk.a0 = T; tk.a1 = as; tk.a2 = gs; tk.a3 = as; tk.a4 = qs;
          tk.p0 = (unsigned long long)(uintptr_t)a_p; tk.p1 = (unsigned long long)(uintptr_t)gt_p;
          tk.p2 = (unsigned long long)(uintptr_t)o_p; tk.p3 = (unsigned long long)(uintptr_t)q_p;
          rb[0] = oj->a; rb[1] = oj->b; wb[0] = oj->a; wb[1] = oj->qo; ok = 1;
        }
      } else if (oj->kind == OP_VCLIP && (oj->qstr == 128u || oj->qstr == 16u)) {
        void *a_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *b_p = b->arena + g->bufs[oj->b].off + oj->boff;
        void *v_p = oj->v ? b->d[j].w0 : NULL;
        const u32 as = g->bufs[oj->a].stride, bs = g->bufs[oj->b].stride;
        if (((uintptr_t)a_p & 15u) == 0u && ((uintptr_t)b_p & 15u) == 0u &&
            (!v_p || ((uintptr_t)v_p & 15u) == 0u) && (T == 1u || ((as | bs) & 15u) == 0u)) {
          tk.op = 4u; tk.flags = oj->norope ? 2u : 0u;
          tk.n = oj->nh; tk.a0 = oj->qstr; tk.a1 = T; tk.a2 = oj->win; tk.a3 = pos; tk.a4 = as;
          float cl = oj->clamp, es = oj->escale; memcpy(&tk.f0, &cl, 4u); memcpy(&tk.f1, &es, 4u);
          tk.p0 = (unsigned long long)(uintptr_t)a_p; tk.p1 = (unsigned long long)(uintptr_t)b_p;
          tk.p2 = (unsigned long long)(uintptr_t)v_p; tk.p3 = (unsigned long long)bs;
          rb[0] = oj->a; wb[0] = oj->b; ok = 1;
        }
      } else if (oj->kind == OP_SITU && oj->b < 0 && oj->qo >= 0 && oj->n > 0u && (oj->n & 31u) == 0u &&
                 g->bufs[oj->a].stride == oj->nh * oj->astr && g->bufs[oj->qo].stride == oj->nh * oj->bstr) {
        void *a_p = b->arena + g->bufs[oj->a].off + oj->aoff;
        void *q_p = b->arena + g->bufs[oj->qo].off;
        tk.op = 7u; tk.n = oj->n; tk.a0 = T * oj->nh; tk.a1 = oj->astr; tk.a2 = oj->bstr;
        float bt = oj->clamp, lb = oj->lam; memcpy(&tk.f0, &bt, 4u); memcpy(&tk.f1, &lb, 4u);
        tk.p0 = (unsigned long long)(uintptr_t)a_p; tk.p1 = (unsigned long long)(uintptr_t)q_p;
        rb[0] = oj->a; wb[0] = oj->qo; ok = 1;
      }
      if (!ok) break;
      int hazard = 0;
      for (int r = 0; r < 3 && !hazard; r++)
        if (rb[r] >= 0)
          for (u32 w = 0u; w < nw; w++)
            if (!buf_disjoint(g, rb[r], wbufs[w])) { hazard = 1; break; }
      if (hazard && nt > 0u) {
        tasks[nt - 1u].flags |= 1u;
        nw = 0u;
      }
      tasks[nt++] = tk;
      for (int w = 0; w < 2; w++)
        if (wb[w] >= 0 && nw < 32u) wbufs[nw++] = wb[w];
    }
    if ((int)nt >= sp_min_env) {
      const u32 ridx = b->ink_sp_ring++;
      const u32 rslot = ridx & 63u;
      if (ridx >= 64u && b->ink_sp_ev[rslot]) HIP(H.EventSynchronize(b->ink_sp_ev[rslot]));
      const size_t bytes = (size_t)nt * sizeof(ink_r8_sp_task_t);
      ink_r8_sp_task_t *dev_t = (ink_r8_sp_task_t *)b->ink_sp_dev + (size_t)rslot * 16u;
      if (b->ink_sp_pin) {
        ink_r8_sp_task_t *pin_t = (ink_r8_sp_task_t *)b->ink_sp_pin + (size_t)rslot * 16u;
        memcpy(pin_t, tasks, bytes);
        HIP(H.MemcpyAsync(dev_t, pin_t, bytes, hipMemcpyHostToDevice, cur_stream));
      } else {
        HIP(H.Memcpy(dev_t, tasks, bytes, hipMemcpyHostToDevice));
      }
      u32 ng_u = (u32)sp_ng_env;
      unsigned long long bar_lim = 25000000ull, krn_lim = 90000000ull;
      void *spa[] = {&dev_t, &nt, &ng_u, &b->ink_sp_sync, &bar_lim, &krn_lim};
      tr_span(g, i, nt);
      launch(b, K_INK_SUBSPAN_GLUE_R8, ng_u, spa);
      if (b->ink_sp_ev[rslot]) HIP(H.EventRecord(b->ink_sp_ev[rslot], cur_stream));
      b->ink_sp_used = 1;
      return nt;
    }
  }

  return 0u;
}

/* Run the ops [i0, i1) for T tokens toks at positions pos .. pos + T - 1. */
static void run_ops(gpu_backend *b, uint32_t i0, uint32_t i1, const u32 *toks, u32 T, u32 pos, u32 wfrom) {
  const u32 slot = b->slot;
  b->live_snap = -1;
  b->live_hbuf = -1;
  b->q16_ready_op = -1;
  b->ds.frnn_prev_valid = 0;
  if (!i0) {
    b->rec_n = 0; /* a new model run without an accept: as accept(0) */
    if (pos == 0u) {
      b->lazy_mask = 0;
      b->lazy_rec = NULL;
    }
  }
  /* a prompt chunk (wfrom > 0 on the main model, more than one token): the model head only for
   * the last token, the MTP head not at all (its drafts are not needed) */
  const graph *g = b->g;
  const int chunk = wfrom > 0 && i0 < g->n_main && !b->base.all_logits;
  const struct ie_mtp_tree *mtr = graph_mtp_tr(g);
  const u32 kv_base = (i0 >= g->n_main && mtr->on) ? pos + mtr->slot_base : pos;
  for (u32 t = 0; t < T; t++) {
    if (toks[t] >= b->m->vocab) ie_die("token %u >= vocab %u", toks[t], b->m->vocab);
    if (kv_base + t >= g->n_ctx) ie_die("position %u >= context %u", kv_base + t, g->n_ctx);
  }
  if (T > g->T) ie_die("%u tokens in one run; the graph has room for %u", T, g->T);
  u32 kv_need = kv_base + T;
  if (b->tr_on && pos + (u32)b->tr_tab[IE_TR_KEND] > kv_need) kv_need = pos + (u32)b->tr_tab[IE_TR_KEND];
  kv_ensure(b, kv_need);
  int lazy_in_1p = 0;
  if (b->lazy_mask) {
    u32 ngdn = 0;
    for (uint32_t j = i0; j < i1; j++)
      if (g->ops[j].kind == OP_GDN) ngdn++;
    if (ngdn > 0u) {
      static int gp_env = -1;
      if (gp_env < 0) gp_env = !(getenv("IE_GDN1P") && getenv("IE_GDN1P")[0] == '0');
      const int use_1p = b->m->arch != ARCH_FLINT && (gp_env || b->tr_on) && b->has_gdn1p &&
                         T >= 2u && T <= 16u && (T <= 8u || (wfrom == 0u && T <= b->vmax)) && !mk.rec;
      if (use_1p && ngdn == b->m->n_rec) lazy_in_1p = 1;
      else gpu_flush_gdn_replay(b);
    }
  }
  for (uint32_t i = i0; i < i1; i++) {
    if (b->kv_only && (int32_t)i == g->i_mtp_wq) {
      if (b->prof == 3) HIP(H.EventRecord(b->pev[i], cur_stream));
      continue;
    }
    const int k = g->ops[i].kind;
    if (b->hs_on) hs_before(b, i); /* IE_HOST_STREAM: this op's layer in its slot, the last layer's slot refilled */
    tr_span(g, i, 1);
    if (chunk && i >= g->i_head && i < g->n_main) { /* last token only (its row T - 1) */
      launch_op(b, i, T - 1, toks[T - 1], pos + T - 1, 1, slot, wfrom);
      continue;
    }
    if (chunk && g->mtp_logits >= 0 && i >= g->i_mtp_head && i < g->n_mtp) continue;
    if (T > 1 && !mtr->on && g->mtp_logits >= 0 && i >= g->i_mtp_head && i < g->n_mtp) { /* MTP catch-up: only the last token's draft is used */
      launch_op(b, i, T - 1, toks[T - 1], pos + T - 1, 1, slot, wfrom);
      continue;
    }
    static int nobatch = -1;
    if (nobatch < 0) nobatch = getenv("IE_GEMV_NOBATCH") != NULL; /* debug: one GEMV launch per token */
    /* fused MTP prenorm + Q8 quantization (D3.2: 4 ops in 1 launch for T <= 16, 3 ops for T > 16) */
    if ((i == g->n_main || i == g->n_main + 1u) && !nobatch && !mk.rec && !gdump_on() && !b->base.ext_rows) {
      const u32 n = mtp_prenorm_fuse(b, i, i1, toks, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* Inkling-2 R2 batched prefill/verify Q8 embedding (T launches -> 1 launch).
     * For ARCH_INKLING2 with ext_rows, IMAGE_PAD_ID is a valid vocab row; vision rows bypass
     * token_embd_norm by overwriting OP_RMSNORM(tok_norm)'s output buffer right after it runs. */
    if (k == OP_EMBED && T > 1u && (!b->base.ext_rows || b->m->arch == ARCH_INKLING2) &&
        b->k[K_INK_EMBED_Q8_BATCH_R2] && mk_ok_k(K_INK_EMBED_Q8_BATCH_R2) && !gdump_on()) {
      const op *oe = &g->ops[i];
      const mat *tm = oe->w ? oe->w : &b->m->tok;
      if (tm->kind == MAT_Q8 && (oe->escale <= 0.0f || oe->escale == 1.0f) && tm->nb > 0u) {
        if (T > b->ink_toks_cap) {
          if (b->ink_toks_dev) H.Free(b->ink_toks_dev);
          HIP(H.Malloc((void **)&b->ink_toks_dev, (size_t)T * 4u));
          b->ink_toks_cap = T;
        }
        if (b->ink_toks_pin && T <= b->ink_toks_slot) {
          const u32 ridx = b->ink_toks_ring++;
          const u32 rslot = ridx & 15u;
          if (ridx >= 16u && b->ink_toks_ev[rslot]) HIP(H.EventSynchronize(b->ink_toks_ev[rslot]));
          u32 *tp = b->ink_toks_pin + (size_t)rslot * b->ink_toks_slot;
          memcpy(tp, toks, (size_t)T * 4u);
          HIP(H.MemcpyAsync(b->ink_toks_dev, tp, (size_t)T * 4u, hipMemcpyHostToDevice, cur_stream));
          if (b->ink_toks_ev[rslot]) HIP(H.EventRecord(b->ink_toks_ev[rslot], cur_stream));
        } else {
          HIP(H.Memcpy(b->ink_toks_dev, toks, (size_t)T * 4u, hipMemcpyHostToDevice));
        }
        void *t0 = oe->w ? b->d[i].w0 : b->tok0, *t1 = oe->w ? b->d[i].w1 : b->tok1;
        void *out = b->arena + g->bufs[oe->a].off + oe->aoff;
        u32 nb = tm->nb, os = g->bufs[oe->a].stride, TT = T;
        void *ea[] = {&t0, &t1, &b->ink_toks_dev, &out, &nb, &os, &TT};
        launch_t(b, K_INK_EMBED_Q8_BATCH_R2, (nb + 7u) / 8u, T, ea);
        if (b->prof && (i < g->n_main || b->prof == 3)) HIP(H.EventRecord(b->pev[i], cur_stream));
        continue;
      }
    }
    /* Inkling-2 R2 consecutive-op fusions (g09, g10, g11, g12, g13, g14) */
    if (b->m->arch == ARCH_INKLING2 && !nobatch && !gdump_on() && !(chunk && i >= g->i_head && i < g->n_main)) {
      const u32 nf = ink_r2_fuse(b, i, (chunk && i < g->i_head && i1 > g->i_head) ? g->i_head : i1, toks, T, pos, slot, wfrom);
      if (nf) {
        if (b->prof)
          for (u32 j = i; j < i + nf; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += nf - 1u;
        continue;
      }
    }
    /* external vision embeddings injected directly into OP_EMBED output rows (non-Inkling2;
     * Inkling2 injects after OP_RMSNORM(tok_norm) so vision embeddings bypass token_embd_norm). */
    if (k == OP_EMBED && b->base.ext_rows && b->m->arch != ARCH_INKLING2) {
      const op *o = &g->ops[i];
      const size_t stride = g->bufs[o->a].stride;
      const size_t rowb = (size_t)b->m->dim * 4u;
      for (u32 t = 0; t < T;) {
        if (!b->base.ext_rows[t]) {
          launch_op(b, i, t, toks[t], pos + t, 1, slot, wfrom);
          t++;
        } else {
          u32 t1 = t + 1u;
          while (t1 < T && b->base.ext_rows[t1] &&
                 b->base.ext_rows[t1] == b->base.ext_rows[t] + (size_t)(t1 - t) * b->m->dim && stride == rowb)
            t1++;
          void *dst = b->arena + g->bufs[o->a].off + o->aoff + (size_t)buf_row(&g->bufs[o->a], t) * stride;
          hip_h2d_staged_async(b, dst, b->base.ext_rows[t], (size_t)(t1 - t) * rowb);
          t = t1;
        }
      }
      if (gdump_on()) dump_gpu_op(b, i, 0);
      if (b->prof && (i < g->n_main || b->prof == 3)) HIP(H.EventRecord(b->pev[i], cur_stream));
      continue;
    }
    /* fused raw gate + up + SwiGLU + Q8 quantization across decode, verify (tr4/tr8/t16), and prefill chunks (rq_swiglu) */
    if (k == OP_GEMV_RAW && T >= 1u && !nobatch && !mk.rec &&
        (b->has_raw_swiglu || b->has_rqt16_swiglu || b->has_rq_swiglu) && raw_swiglu_on() && !gdump_on()) {
      const u32 n = raw_swiglu_fuse(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* fused MAT_Q4K gate + up + SwiGLU + Q8 quantization across decode and verify (T = 1 .. 16, e.g. MTP blk.64 FFN) */
    if (k == OP_GEMV_Q4K && T >= 1u && T <= 16u && !nobatch && !mk.rec && b->has_q4k_swiglu &&
        q4k_swiglu_on() && !gdump_on()) {
      const u32 n = q4k_swiglu_fuse(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* a verify of 2 to 4 tokens: raw (+ unbiased Q8) GEMVs of one input together (raw_tr4_multi) */
    if (k == OP_GEMV_RAW && T >= 2u && T <= 4u && T <= tr_tmax() && !chunk && !nobatch && !mk.rec && b->has_tr4m &&
        tr4_on() && tr4m_on() && !gdump_on()) {
      const u32 n = raw_tr4_multi(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* a verify of 5 to 9 tokens (when < rqt16_min): raw (+ unbiased Q8) GEMVs of one input together (raw_tr8_multi) */
    if (k == OP_GEMV_RAW && T >= 5u && (rqt16_min() <= 0 || T < (u32)rqt16_min() || !b->has_rqt16_m) &&
        (T <= tr_tmax() || (T == TR8_TMAX && tr_tmax() == 8u)) && T <= TR8_TMAX && !chunk && !nobatch && !mk.rec &&
        b->has_tr8m && tr8_on() && tr8m_on() && !gdump_on()) {
      const u32 n = raw_tr8_multi(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* a verify of 10 to 16 tokens: coalesced multi-projection raw GEMV (raw_tr16_multi) */
    if (k == OP_GEMV_RAW && T >= 10u && T <= 16u && (rqt16_min() <= 0 || T < (u32)rqt16_min() || !b->has_rqt16_m) &&
        !chunk && !nobatch && !mk.rec && b->has_tr16m && tr16_on() && tr16m_on() && !gdump_on()) {
      const u32 n = raw_tr16_multi(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* a verify of rqt16_min .. 16 tokens: single-pass matrix-core multi-projection (raw_t16_multi) */
    if (k == OP_GEMV_RAW && rqt16_min() > 0 && T >= (u32)rqt16_min() && T <= 16u && !chunk && !nobatch &&
        !mk.rec && b->has_rqt16_m && rqt16m_on() && !gdump_on()) {
      const u32 n = raw_t16_multi(b, i, i1, T);
      if (n) {
        if (b->prof)
          for (u32 j = i; j < i + n; j++)
            if (j < g->n_main || b->prof == 3) HIP(H.EventRecord(b->pev[j], cur_stream));
        i += n - 1u;
        continue;
      }
    }
    /* one launch for all tokens: GDN (sequential inside), Q8 GEMV (weights
     * read once), and the per-token kernels with a token grid dimension */
    static int gmin = -1;
    if (gmin < 0) gmin = getenv("IE_GEMM_MIN") ? atoi(getenv("IE_GEMM_MIN")) : 17;
    static int fpf = -1; /* IE_FLINT_PF=0: flint prompt chunks one token at a time (debug) */
    if (fpf < 0) fpf = !(getenv("IE_FLINT_PF") && getenv("IE_FLINT_PF")[0] == '0');
    const int all = b->m->arch == ARCH_FLINT
                        ? fpf && (k == OP_RMSNORM || k == OP_QUANT || k == OP_SWIGLU || k == OP_COPY || k == OP_GEMV_Q8 ||
                                  k == OP_GEMV_Q4K || k == OP_GEMV_Q6K || k == OP_GEMV_F32 || k == OP_GEMV_Q5K ||
                                  k == OP_GEMV_IQ4XS || k == OP_QKN_ROPE_KV || k == OP_ATTN || k == OP_MOE_ROUTE ||
                                  k == OP_GEMV_EXP || k == OP_MOE_SWIGLU || k == OP_MOE_SUM)
                        : b->m->arch == ARCH_INKLING2
                              ? (k == OP_RMSNORM || k == OP_QUANT || k == OP_SWIGLU || k == OP_GATE || k == OP_ADD ||
                                 k == OP_COPY || k == OP_GEMV_IQ4NL || k == OP_GEMV_Q8 || k == OP_GEMV_Q4K ||
                                 k == OP_GEMV_Q6K || k == OP_GEMV_F32 || k == OP_GEMV_IQ4XS || k == OP_GEMV_RAW ||
                                 k == OP_KV || k == OP_MOE_ROUTE || k == OP_GEMV_EXP || k == OP_SITU || k == OP_MOE_SUM ||
                                 k == OP_VCLIP || k == OP_ATTN_RES || k == OP_LOOP_GATE || k == OP_SCONV ||
                                 k == OP_REL_ATTN || k == OP_LOGIT_CAP)
                              :
                    k == OP_GDN || ((k == OP_GEMV_Q8 || k == OP_GEMV_Q4K || k == OP_GEMV_Q6K || k == OP_GEMV_F32 || k == OP_GEMV_RAW || k == OP_GEMV_IQ4XS) && !nobatch) || k == OP_RMSNORM || k == OP_QUANT || k == OP_SWIGLU ||
                    k == OP_QKN_ROPE_KV || k == OP_COPY || k == OP_DF_CONV || k == OP_DF_QKV || k == OP_DF_ATTN || (k == OP_ATTN && (int)T >= gmin) /* the fast (not bitwise) prefill path */
                    || (k == OP_ATTN && b->attn_split && T <= b->at_tmax && b->at_part); /* verify: ie_attn_split_t (bitwise) */
    if (all) launch_op(b, i, 0, toks[0], pos, T, slot, wfrom);
    else
      for (u32 t = 0; t < T; t++) launch_op(b, i, t, toks[t], pos + t, 1, slot, wfrom);
    /* Inkling-2 vision injection: bypass token_embd_norm by overwriting vision rows in OP_RMSNORM(tok_norm)'s output. */
    if (k == OP_RMSNORM && b->m->arch == ARCH_INKLING2 && b->base.ext_rows && g->ops[i].v == &b->m->tok_norm) {
      const op *o = &g->ops[i];
      const size_t stride = g->bufs[o->b].stride;
      const size_t rowb = (size_t)b->m->dim * 4u;
      for (u32 t = 0; t < T;) {
        if (!b->base.ext_rows[t]) { t++; continue; }
        u32 t1 = t + 1u;
        while (t1 < T && b->base.ext_rows[t1] &&
               b->base.ext_rows[t1] == b->base.ext_rows[t] + (size_t)(t1 - t) * b->m->dim && stride == rowb)
          t1++;
        void *dst = b->arena + g->bufs[o->b].off + o->boff + (size_t)buf_row(&g->bufs[o->b], t) * stride;
        hip_h2d_staged_async(b, dst, b->base.ext_rows[t], (size_t)(t1 - t) * rowb);
        t = t1;
      }
    }
    if (gdump_on()) dump_gpu_op(b, i, 0);
    if (b->prof && (i < g->n_main || b->prof == 3)) HIP(H.EventRecord(b->pev[i], cur_stream));
  }
  if (lazy_in_1p) {
    b->lazy_mask = 0;
    b->lazy_rec = NULL;
  }
  if (b->hs_on && b->hs_pending >= 0 && i1 > b->hs_last[b->hs_pending]) { /* the pass's last streamed layer */
    hs_after(b, (u32)b->hs_pending);
    b->hs_pending = -1;
  }
}

static u32 ink_nsplit_bucket(u32 np, u32 max_sp) {
  u32 n = (np >= 128u) ? (np + 63u) / 64u : 1u;
  if (n > max_sp) n = max_sp;
  u32 b = 1u;
  while (b < n && b < max_sp) b <<= 1u;
  if (b > max_sp) b = max_sp;
  return b ? b : 1u;
}

/* The persistent kernels (the H17 loop pipes, monomoe, the sub-span glue) hold their workgroups together with a grid
 * barrier that is guarded by the wall clock. A workgroup that waits too long sets the sticky flag sync[2] and the
 * kernel returns unfinished: what the run computed behind it is wrong, and every later launch of these kernels
 * returns at its first barrier. So a run that used them reads the flag before the host takes its tokens.
 * ink_sp_queue_flag() queues that read. Its place is right in front of the copy that brings the run's tokens to the
 * host, so the wait for the tokens covers both copies and the run gets no wait of its own for the flag. A run that
 * ends without such a copy passes with_event, and the event marks the read as done. */
static void ink_sp_queue_flag(gpu_backend *b, int with_event) {
  b->ink_sp_flag_q = 0;
  if (!b->ink_sp_used || !b->ink_sp_sync || !b->am_pin) return;
  HIP(H.MemcpyAsync(b->am_pin + AM_PIN_SP, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost, cur_stream));
  b->ink_sp_flag_q = 1;
  if (with_event) {
    if (!b->ink_sp_flag_ev) HIP(ie_event_create_notiming(&b->ink_sp_flag_ev));
    HIP(H.EventRecord(b->ink_sp_flag_ev, cur_stream));
    b->ink_sp_flag_q = 2;
  }
}

/* 1 if the run that just ended used a persistent kernel that timed out. Those kernels are then off for the process
 * and the caller runs the same tokens again: the regular kernels write every row of that run anew. */
static int ink_sp_take_poison(gpu_backend *b) {
  if (!b->ink_sp_used) return 0;
  b->ink_sp_used = 0;
  if (!b->ink_sp_sync) return 0;
  u32 pf = 0u;
  if (b->ink_sp_flag_q) {
    if (b->ink_sp_flag_q == 2) {
      static int sync_sp = -1;
      if (sync_sp < 0) sync_sp = (getenv("IE_INK_SP_SYNC") && getenv("IE_INK_SP_SYNC")[0] == '1') || (getenv("IE_INK_SP_FAULT") && atoi(getenv("IE_INK_SP_FAULT")) > 0);
      if (sync_sp) HIP(H.EventSynchronize(b->ink_sp_flag_ev));
    }
    pf = b->am_pin[AM_PIN_SP];
  } else {
    HIP(H.StreamSynchronize(cur_stream));
    HIP(H.Memcpy(&pf, b->ink_sp_sync + 2u, 4u, hipMemcpyDeviceToHost));
  }
  b->ink_sp_flag_q = 0;
  /* IE_INK_SP_FAULT=N (debug): the Nth run checked here counts as timed out, to exercise the repeat. The GPU is
   * not made to fail: the run itself was a good one. */
  static int fault_at = -1, n_checked;
  if (fault_at < 0) fault_at = getenv("IE_INK_SP_FAULT") ? atoi(getenv("IE_INK_SP_FAULT")) : 0;
  if (fault_at > 0 && ++n_checked == fault_at) pf |= 0x80000000u;
  if (!pf) return 0;
  b->ink_sp_poisoned = 1;
  fprintf(stderr, "gpu: a persistent kernel timed out at its grid barrier (flag=0x%x): these kernels are off for this "
                  "process, and the run is repeated without them\n", pf);
  return 1;
}

/* A run of several tokens that stores them in the conv ring as it goes (a prompt chunk; a verify run keeps them in
 * sc_hist until gpu_accept) cannot simply be made again: the ring then no longer holds the three positions before
 * the run. Such a run of a size the persistent kernels take copies the ring first, for gpu_run to put back. */
static void ink_sp_keep_ring(gpu_backend *b, u32 T) {
  if (T < 2u || T > 16u || !b->sc_ring || !b->ink_sp_sync || b->ink_sp_poisoned || (!b->k[K_INK_SUBSPAN_GLUE_R8] && T > 8u)) return;
  if (!b->sc_ring_keep) HIP(H.Malloc((void **)&b->sc_ring_keep, b->sc_ring_bytes));
  HIP(H.MemcpyAsync(b->sc_ring_keep, b->sc_ring, b->sc_ring_bytes, hipMemcpyDeviceToDevice, cur_stream));
  b->sc_ring_kept = 1;
}

static uint32_t gpu_step_once(backend *bk, uint32_t tok, uint32_t pos, float *logits, double *ms) {
  gpu_backend *b = (gpu_backend *)bk;
  if (b->snap_async_busy && (pos < b->snap_async_pos || pos + 1u >= b->snap_async_pos + b->snap_async_slack))
    snap_async_join(b);
  const model *m = b->m;
  const graph *g = b->g;
  static int gb = -1;
  if (gb < 0) gb = getenv("IE_GRAPH_BENCH") ? atoi(getenv("IE_GRAPH_BENCH")) : 0;
  if (gb > 0 && pos > 0) { /* debug: one step as a HIP graph, replayed gb times, against the stream */
    hipStream_t s;
    HIP(H.StreamCreateWithFlags ? H.StreamCreateWithFlags(&s, 1u) : H.StreamCreate(&s));
    cur_stream = s;
    HIP(H.DeviceSynchronize());
    HIP(H.EventRecord(b->e0, s));
    for (int r = 0; r < gb; r++) run_ops(b, 0, g->n_main, &tok, 1, pos, 0);
    HIP(H.EventRecord(b->e1, s));
    HIP(H.EventSynchronize(b->e1));
    float ts = 0, tg = 0;
    HIP(H.EventElapsedTime(&ts, b->e0, b->e1));
    void *gr, *ge;
    HIP(H.StreamBeginCapture(s, 2));
    run_ops(b, 0, g->n_main, &tok, 1, pos, 0);
    HIP(H.StreamEndCapture(s, &gr));
    HIP(H.GraphInstantiate(&ge, gr, NULL, NULL, 0));
    HIP(H.GraphLaunch(ge, s));
    HIP(H.StreamSynchronize(s));
    HIP(H.EventRecord(b->e0, s));
    for (int r = 0; r < gb; r++) HIP(H.GraphLaunch(ge, s));
    HIP(H.EventRecord(b->e1, s));
    HIP(H.EventSynchronize(b->e1));
    HIP(H.EventElapsedTime(&tg, b->e0, b->e1));
    fprintf(stderr, "graph bench: stream %.3f ms/step, graph %.3f ms/step\n", ts / gb, tg / gb);
    exit(0);
  }
  static int ink_gr_env = -1, ink_gr_pieces = -1;
  if (ink_gr_env < 0) {
    const char *e = getenv("IE_INKLING_GRAPH");
    ink_gr_env = (e && *e) ? atoi(e) : 0; /* 0: off, 1: monolithic, 2: piecewise (R35 default 4 x 12 visits) */
    const char *pw = getenv("IE_INKLING_PWGRAPH");
    if (pw && pw[0] == '1' && !ink_gr_env) ink_gr_env = 2;
    const char *pe = getenv("IE_INKLING_GRAPH_PIECES");
    ink_gr_pieces = (pe && atoi(pe) >= 1) ? atoi(pe) : (ink_gr_env >= 2 ? 4 : 1);
    if (ink_gr_pieces > 8) ink_gr_pieces = 8;
  }
  const int use_ink_graph =
      ink_gr_env && m->arch == ARCH_INKLING2 && !b->prof && !gdump_on() && !mk.on && !b->hs_on &&
      !b->route_stats && !tr_f && !tr_gpu && !b->base.ext_rows && !b->kvq8 && !b->kvq4 && !b->ink_glob_kv_mode &&
      !b->moe_c_on &&
      b->ink_ctx_dev && b->ink_ctx_host &&
      b->k[K_INK_EMBED_Q8_CTX_R2] && b->k[K_INK_VCLIP_CTX_R2] && b->k[K_INK_SCONV_CTX_R2] &&
      b->k[K_INK_KV_STORE_CTX_R2] && b->k[K_INK_REL_ATTN_DEC_CTX_R2] &&
      H.StreamBeginCapture && H.StreamEndCapture && H.GraphInstantiate && H.GraphLaunch;
  if (use_ink_graph) {
    if (tok >= m->vocab) ie_die("token %u >= vocab %u", tok, m->vocab);
    if (pos >= g->n_ctx) ie_die("position %u >= context %u", pos, g->n_ctx);
    kv_ensure(b, pos + 1u);
    if (!b->ink_gstream) {
      HIP(H.StreamCreateWithFlags ? H.StreamCreateWithFlags(&b->ink_gstream, 1u) : H.StreamCreate(&b->ink_gstream));
      for (u32 p = 0; p < 8u; p++) HIP(ie_event_create_notiming(&b->ink_pev[p]));
    }
    const u32 swa_np = (pos + 1u > 1024u) ? 1024u : (pos + 1u);
    const u32 swa_sp = b->at_count ? ink_nsplit_bucket(swa_np, 64u) : 1u;
    const u32 glob_sp = b->at_count ? ink_nsplit_bucket(pos + 1u, 64u) : 1u;
    u32 np_cfg = (u32)ink_gr_pieces;
    if (np_cfg < 1u) np_cfg = 1u;
    if (np_cfg > 1u && g->n_visits_rec < np_cfg) np_cfg = 1u;
    const uint64_t mhash = (b->ink_mask ^ (b->ink_mask >> 32)) ^
                           ((b->ink_mask2 ^ (b->ink_mask2 >> 32)) * 0x9e3779b9ULL) ^
                           ((b->ink_mask3 ^ (b->ink_mask3 >> 32)) * 0xbf58476dULL) ^
                           ((uint64_t)np_cfg * 0x85ebca6bULL);
    const uint64_t key = ((uint64_t)swa_sp << 48) | ((uint64_t)glob_sp << 32) | (mhash & 0xffffffffULL);
    if (!b->ink_n_pieces || !b->ink_pgraph[0] || b->ink_graph_key != key) {
      if (b->ink_n_pieces && H.GraphExecDestroy) {
        HIP(H.StreamSynchronize(b->ink_gstream));
        for (u32 p = 0; p < b->ink_n_pieces; p++)
          if (b->ink_pgraph[p]) H.GraphExecDestroy(b->ink_pgraph[p]), b->ink_pgraph[p] = NULL;
      }
      b->ink_n_pieces = 0u;
      u32 p_lo[8], p_hi[8];
      p_lo[0] = 0u;
      for (u32 p = 1u; p < np_cfg; p++) {
        const u32 v = (p * g->n_visits_rec) / np_cfg;
        p_lo[p] = g->visit_start[v];
        p_hi[p - 1u] = p_lo[p];
      }
      p_hi[np_cfg - 1u] = g->n_main;
      b->ink_swa_nsplit = swa_sp;
      b->ink_glob_nsplit = glob_sp;
      b->ink_graph_cap = 1;
      cur_stream = b->ink_gstream;
      for (u32 p = 0u; p < np_cfg; p++) {
        void *gr = NULL;
        HIP(H.StreamBeginCapture(b->ink_gstream, 2));
        run_ops(b, p_lo[p], p_hi[p], &tok, 1, pos, 0);
        HIP(H.StreamEndCapture(b->ink_gstream, &gr));
        HIP(H.GraphInstantiate(&b->ink_pgraph[p], gr, NULL, NULL, 0));
        if (H.GraphDestroy) H.GraphDestroy(gr);
      }
      b->ink_graph_cap = 0;
      cur_stream = b->main_stream;
      b->ink_n_pieces = np_cfg;
      b->ink_graph_key = key;
      fprintf(stderr, "gpu: inkling graph captured (pieces=%u swa=%u glob=%u)\n", np_cfg, swa_sp, glob_sp);
    }
    if (ms) HIP(H.EventRecord(b->e0, b->ink_gstream));
    struct timespec h0, h1;
    clock_gettime(CLOCK_MONOTONIC, &h0);
    b->ink_ctx_host[0] = tok;
    b->ink_ctx_host[1] = pos;
    HIP(H.MemcpyAsync(b->ink_ctx_dev, b->ink_ctx_host, 8u, hipMemcpyHostToDevice, b->ink_gstream));
    for (u32 p = 0u; p < b->ink_n_pieces; p++) {
      HIP(H.GraphLaunch(b->ink_pgraph[p], b->ink_gstream));
      if (p + 1u < b->ink_n_pieces) HIP(H.EventRecord(b->ink_pev[p], b->ink_gstream));
    }
    clock_gettime(CLOCK_MONOTONIC, &h1);
    if (pos > 0) b->host_ms += (h1.tv_sec - h0.tv_sec) * 1e3 + (h1.tv_nsec - h0.tv_nsec) / 1e6, b->host_n++;
    if (ms) HIP(H.EventRecord(b->e1, b->ink_gstream));
    if (logits)
      HIP(H.MemcpyAsync(logits, b->arena + g->bufs[g->logits].off, m->vocab * 4, hipMemcpyDeviceToHost, b->ink_gstream));
    HIP(H.MemcpyAsync(&b->ink_ctx_host[2], b->arena + g->bufs[g->argmax].off, 4, hipMemcpyDeviceToHost, b->ink_gstream));
    HIP(H.StreamSynchronize(b->ink_gstream));
    if (ms) {
      float t = 0;
      HIP(H.EventElapsedTime(&t, b->e0, b->e1));
      *ms = t;
    }
    return b->ink_ctx_host[2];
  }
  static int st_on = -1; /* IE_STEP_TIME=1: a step's host time by part (launches, the wait for the GPU, the read of the token) */
  static double st_ms[4];
  static u32 st_n;
  if (st_on < 0) st_on = getenv("IE_STEP_TIME") != NULL;
  const int need_ev = (ms != NULL) || (b->prof == 1) || st_on;
  const double st0 = st_on ? ds_now_ms() : 0;
  if (need_ev) HIP(H.EventRecord(b->e0, cur_stream));
  struct timespec h0 = {0, 0}, h1 = {0, 0};
  const uint64_t l0 = launch_n;
  if (st_on) clock_gettime(CLOCK_MONOTONIC, &h0);
  tr_run("decode", pos, 1);
  mk.set = b->flint ? (gq_use(b, pos) ? MKSET_FLINTL : MKSET_FLINT)
                    : m->arch == ARCH_INKLING2 ? MKSET_INKLING : MKSET_DECODE;
  mk.rec = mk.on && !mk.off[mk.set] && !b->kvq8 && !b->kvq4 && b->kvb == 2u && !b->kvrot && !b->base.ext_rows;
  fl_cnt = 0;
  b->in_step = 1;
  run_ops(b, 0, g->n_main, &tok, 1, pos, 0); /* state: slot -> slot */
  b->in_step = 0;
  mk.rec = 0;
  mk_flush();
  if (st_on) clock_gettime(CLOCK_MONOTONIC, &h1);
  if (pos > 0) {
    if (st_on) b->host_ms += (h1.tv_sec - h0.tv_sec) * 1e3 + (h1.tv_nsec - h0.tv_nsec) / 1e6;
    b->host_n++;
    b->host_launches += launch_n - l0;
  }
  const double st1 = st_on ? ds_now_ms() : 0;
  if (need_ev) HIP(H.EventRecord(b->e1, cur_stream));
  u32 r = 0;
  double st2 = 0;
  if (logits) HIP(H.MemcpyAsync(logits, b->arena + g->bufs[g->logits].off, m->vocab * 4, hipMemcpyDeviceToHost, cur_stream));
  ink_sp_queue_flag(b, 0); /* read in the wait for the token (without am_pin: by ink_sp_take_poison) */
  if (b->am_pin) {
    HIP(H.MemcpyAsync(b->am_pin, b->arena + g->bufs[g->argmax].off, 4, hipMemcpyDeviceToHost, cur_stream));
    HIP(H.StreamSynchronize(cur_stream));
    st2 = st_on ? ds_now_ms() : 0;
    r = b->am_pin[0];
  } else {
    if (need_ev) HIP(H.EventSynchronize(b->e1));
    st2 = st_on ? ds_now_ms() : 0;
    HIP(H.Memcpy(&r, b->arena + g->bufs[g->argmax].off, 4, hipMemcpyDeviceToHost));
  }
  float t = 0;
  if (need_ev) {
    HIP(H.EventElapsedTime(&t, b->e0, b->e1));
    if (ms) *ms = t;
    if (b->prof == 1 && pos > 0) { /* skip the first step (warm up) */
      for (uint32_t i = 0; i < g->n_main; i++) {
        float d = 0;
        HIP(H.EventElapsedTime(&d, i ? b->pev[i - 1] : b->e0, b->pev[i]));
        b->pms[i] += d;
      }
      b->psteps++;
    }
  }
  if (st_on && pos > 0) {
    st_ms[0] += st1 - st0, st_ms[1] += st2 - st1, st_ms[2] += ds_now_ms() - st2, st_ms[3] += t;
    if (++st_n % 32u == 0u)
      fprintf(stderr, "step time: launches %.3f ms, wait %.3f ms, read %.3f ms per token (GPU clock %.3f ms; %u steps)\n",
              st_ms[0] / st_n, st_ms[1] / st_n, st_ms[2] / st_n, st_ms[3] / st_n, st_n);
  }
  mk_check(pos);
  return r;
}

/* One decode step. A step writes its own position only (its KV rows, its slot of the conv ring), so after a
 * persistent kernel timed out it is simply run again. */
static uint32_t gpu_step(backend *bk, uint32_t tok, uint32_t pos, float *logits, double *ms) {
  uint32_t r = gpu_step_once(bk, tok, pos, logits, ms);
  if (ink_sp_take_poison((gpu_backend *)bk)) r = gpu_step_once(bk, tok, pos, logits, ms);
  return r;
}

static int gpu_topk(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *val, uint32_t *idx);
static int gpu_topk_lse(backend *bk, int id, uint32_t r0, uint32_t n, uint32_t nv, uint32_t K, float *val, uint32_t *idx, float *lse);
static void mtp_tree_begin(gpu_backend *b, const struct ie_mtp_tree *mtr, u32 pos, u32 T);
