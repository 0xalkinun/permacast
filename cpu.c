// The CPU baseline: a Permacast model run on one core.
//
// cc -O3 -march=native -fwrapv -o cpu cpu.c
// ./cpu model.pc [seed] < input    prints the output of each step, a line each
//
// It trusts ref.py to have checked the model. Every value fits in 32 bits, so
// arithmetic that wraps at 32 bits gives exact results. Matrices are packed to
// 2, 4, 8 or 16 bits in contiguous multi-row blocks according to their static
// bounds, matmul epilogues (mul/add/shr/clamp) are fused into the store, and
// AVX2/AVX-VNNI runs the inner loops when available.
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

enum { ROW, MATMUL, ADD, SUB, MUL, SHR, CLAMP, TAKE, ARGMAX, RAND, LERP, NOOP, NOPS };
static const char *OPS[NOPS] = {"row", "matmul", "add", "sub", "mul", "shr", "clamp", "take", "argmax", "rand", "", ""};
enum { PK_NONE, PK_I2, PK_I4, PK_U8, PK_I8, PK_I16 };

typedef struct {
    char *name;
    int32_t *v;
    int64_t lo, hi;
    int n, cols, cols_pad, pack_kind;
    int is_const, is_state;
    uint8_t *packed;
    int16_t *halves;
    int32_t *sums;
} Value;

typedef struct {
    int op, y, a, b, c;
    int32_t k, lo, hi;
    int fast;
    const int32_t *ep_mul, *ep_add;
    int32_t ep_shr, ep_lo, ep_hi;
    int ep_clamp;
} Line;

static Value values[4096];
static Line code[4096];
static int nvalues, ncode, nstates, nrands, states[4096], nexts[4096], swap_ok[4096];
static int rand_idx[4096], input, input_vec, output = -1;
static uint32_t rng;
static int8_t *scratch_i8;
static uint8_t *scratch_u8;
static int16_t *scratch_i16;
static int scratch_cap;

static void *xalloc(size_t align, size_t size) {
    size_t n = (size + align - 1) & ~(align - 1);
    if (!n) n = align;
    void *p = aligned_alloc(align, n);
    if (!p) exit(1);
    memset(p, 0, n);
    return p;
}

static void ensure_scratch(int cols_pad) {
    if (cols_pad <= scratch_cap) return;
    free(scratch_i8); free(scratch_u8); free(scratch_i16);
    scratch_cap = cols_pad;
    scratch_i8 = xalloc(64, (size_t)cols_pad);
    scratch_u8 = xalloc(64, (size_t)cols_pad);
    scratch_i16 = xalloc(64, (size_t)cols_pad * sizeof(int16_t));
}

static int find(const char *name) {
    for (int i = 0; i < nvalues; i++)
        if (!strcmp(values[i].name, name)) return i;
    fprintf(stderr, "unknown name: %s\n", name);
    exit(1);
}

static int create(const char *name, int n, int cols, int64_t lo, int64_t hi) {
    int pad = (n + 15) & ~15;
    values[nvalues] = (Value){
        strdup(name), xalloc(64, (size_t)pad * sizeof(int32_t)),
        lo, hi, n, cols, 0, PK_NONE, 0, 0, NULL, NULL, NULL
    };
    return nvalues++;
}

static void pack_matrix(Value *c, int prefer_u8) {
    if (c->pack_kind != PK_NONE) return;
    int rows = c->n / c->cols, cols = c->cols;
    int cp = (cols + 31) & ~31;
    c->cols_pad = cp;
    ensure_scratch(cp);
#ifdef __AVX2__
#ifdef __AVXVNNI__
    if (prefer_u8 && c->lo >= INT8_MIN && c->hi <= INT8_MAX) {
        c->pack_kind = PK_U8;
        int r12 = ((rows + 11) / 12) * 12;
        c->packed = xalloc(64, (size_t)r12 * (size_t)cp);
        uint8_t *dst = c->packed;
        for (int r = 0; r < r12; r += 12) {
            for (int j = 0; j < cp; j += 32) {
                for (int g = 0; g < 12; g++) {
                    for (int k = 0; k < 32; k++)
                        dst[k] = (uint8_t)(((r + g < rows && j + k < cols) ? c->v[(r + g) * cols + j + k] : 0) + 128);
                    dst += 32;
                }
            }
        }
        return;
    }
#endif
    if (c->lo >= -2 && c->hi <= 1) {
        c->pack_kind = PK_I2;
        int r8 = (rows + 7) & ~7;
        c->packed = xalloc(64, (size_t)(r8 / 8) * (size_t)(cp / 32) * 64);
        uint8_t *dst = c->packed;
        for (int r = 0; r < r8; r += 8) {
            for (int j = 0; j < cp; j += 32) {
                for (int g = 0; g < 2; g++) {
                    int rb = r + g * 4;
                    for (int k = 0; k < 32; k++) {
                        uint8_t u0 = (uint8_t)(((rb < rows && j + k < cols) ? c->v[rb * cols + j + k] : 0) + 2);
                        uint8_t u1 = (uint8_t)(((rb + 1 < rows && j + k < cols) ? c->v[(rb + 1) * cols + j + k] : 0) + 2);
                        uint8_t u2 = (uint8_t)(((rb + 2 < rows && j + k < cols) ? c->v[(rb + 2) * cols + j + k] : 0) + 2);
                        uint8_t u3 = (uint8_t)(((rb + 3 < rows && j + k < cols) ? c->v[(rb + 3) * cols + j + k] : 0) + 2);
                        dst[k] = (uint8_t)(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                    }
                    dst += 32;
                }
            }
        }
        return;
    }
    if (c->lo >= -8 && c->hi <= 7) {
        c->pack_kind = PK_I4;
        int r10 = ((rows + 9) / 10) * 10;
        c->packed = xalloc(64, (size_t)(r10 / 10) * (size_t)(cp / 32) * 160);
        uint8_t *dst = c->packed;
        for (int r = 0; r < r10; r += 10) {
            for (int j = 0; j < cp; j += 32) {
                for (int g = 0; g < 5; g++) {
                    int r0 = r + g * 2, r1 = r0 + 1;
                    for (int k = 0; k < 32; k++) {
                        uint8_t u0 = (uint8_t)(((r0 < rows && j + k < cols) ? c->v[r0 * cols + j + k] : 0) + 8);
                        uint8_t u1 = (uint8_t)(((r1 < rows && j + k < cols) ? c->v[r1 * cols + j + k] : 0) + 8);
                        dst[k] = (uint8_t)(u0 | (u1 << 4));
                    }
                    dst += 32;
                }
            }
        }
        return;
    }
#endif
    if (c->lo >= INT8_MIN && c->hi <= INT8_MAX) {
        c->pack_kind = PK_I8;
        int r8 = (rows + 7) & ~7;
        c->packed = xalloc(64, (size_t)r8 * (size_t)cp);
        c->sums = xalloc(64, (size_t)r8 * sizeof(int32_t));
        int8_t *dst = (int8_t *)c->packed;
        for (int r = 0; r < rows; r++) {
            int32_t s = 0;
            for (int j = 0; j < cols; j++) s += 128 * (int8_t)c->v[r * cols + j];
            c->sums[r] = s;
        }
        for (int r = 0; r < r8; r += 8) {
            for (int j = 0; j < cp; j += 32) {
                for (int g = 0; g < 8; g++) {
                    for (int k = 0; k < 32; k++)
                        dst[k] = (r + g < rows && j + k < cols) ? (int8_t)c->v[(r + g) * cols + j + k] : 0;
                    dst += 32;
                }
            }
        }
        return;
    }
    if (c->lo >= INT16_MIN && c->hi <= INT16_MAX) {
        c->pack_kind = PK_I16;
        int r4 = (rows + 3) & ~3;
        c->halves = xalloc(64, (size_t)r4 * (size_t)cp * sizeof(int16_t));
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
                c->halves[r * cp + j] = (int16_t)c->v[r * cols + j];
    }
}

static void fuse_epilogues(void) {
    int uses[4096] = {0};
    for (int i = 0; i < ncode; i++) {
        Line *l = &code[i];
        if (l->op == RAND || l->op == NOOP) continue;
        uses[l->a]++;
        if (l->op != SHR && l->op != CLAMP && l->op != ARGMAX) uses[l->b]++;
    }
    if (output >= 0) uses[output]++;
    for (int i = 0; i < nstates; i++) uses[nexts[i]]++;

    for (int i = 0; i < ncode; i++) {
        Line *mm = &code[i];
        if (mm->op != MATMUL) continue;
        int cur = mm->y, stage = 0; // 0:mul, 1:add, 2:shr, 3:clamp
        for (int j = i + 1; j < ncode; j++) {
            Line *nx = &code[j];
            if (nx->op == NOOP || nx->op == RAND) continue;
            if (uses[cur] != 1) break;
            if (stage <= 0 && nx->op == MUL && ((nx->a == cur && values[nx->b].is_const) || (nx->b == cur && values[nx->a].is_const))) {
                mm->ep_mul = values[nx->a == cur ? nx->b : nx->a].v;
                cur = mm->y = nx->y;
                nx->op = NOOP;
                stage = 1;
            } else if (stage <= 1 && nx->op == ADD && ((nx->a == cur && values[nx->b].is_const) || (nx->b == cur && values[nx->a].is_const))) {
                mm->ep_add = values[nx->a == cur ? nx->b : nx->a].v;
                cur = mm->y = nx->y;
                nx->op = NOOP;
                stage = 2;
            } else if (stage <= 2 && nx->op == SHR && nx->a == cur) {
                mm->ep_shr = nx->k;
                cur = mm->y = nx->y;
                nx->op = NOOP;
                stage = 3;
            } else if (stage <= 3 && nx->op == CLAMP && nx->a == cur) {
                mm->ep_clamp = 1;
                mm->ep_lo = nx->lo;
                mm->ep_hi = nx->hi;
                cur = mm->y = nx->y;
                nx->op = NOOP;
                stage = 4;
            } else {
                break;
            }
        }
    }
    // Fuse clamp(b + ((c * (a - b)) >> k), lo, hi) (MinGRU recurrence & token shift).
    for (int i = 0; i + 4 < ncode; i++) {
        Line *l0 = &code[i], *l1 = &code[i + 1], *l2 = &code[i + 2], *l3 = &code[i + 3], *l4 = &code[i + 4];
        if (l0->op != SUB || l1->op != MUL || l2->op != SHR || l3->op != ADD || l4->op != CLAMP) continue;
        if (uses[l0->y] != 1 || uses[l1->y] != 1 || uses[l2->y] != 1 || uses[l3->y] != 1) continue;
        int w_id = (l1->a == l0->y) ? l1->b : (l1->b == l0->y) ? l1->a : -1;
        if (w_id < 0 || l2->a != l1->y) continue;
        int base_ok = (l3->a == l0->b && l3->b == l2->y) || (l3->b == l0->b && l3->a == l2->y);
        if (!base_ok || l4->a != l3->y) continue;
        l0->op = LERP;
        l0->c = w_id;
        l0->k = l2->k;
        l0->lo = l4->lo;
        l0->hi = l4->hi;
        l0->y = l4->y;
        l1->op = l2->op = l3->op = l4->op = NOOP;
    }
}

static void load(FILE *f) {
    char *line = NULL, *t[8];
    size_t size = 0;
    while (getline(&line, &size, f) > 0) {
        line[strcspn(line, "#")] = 0;
        int n = 0;
        for (char *s = strtok(line, " \t\n"); s && n < 8; s = strtok(NULL, " \t\n")) t[n++] = s;
        if (n == 0 || !strcmp(t[0], "permacast")) continue;
        if (!strcmp(t[0], "in")) {
            input_vec = n >= 5;
            int64_t lo = input_vec ? atoll(t[3]) : 0;
            int64_t hi = input_vec ? atoll(t[4]) : atoll(t[2]) - 1;
            input = create(t[1], input_vec ? atoi(t[2]) : 1, 1, lo, hi);
        } else if (!strcmp(t[0], "state")) {
            int id = create(t[1], atoi(t[2]), 1, atoll(t[3]), atoll(t[4]));
            values[id].is_state = 1;
            states[nstates++] = id;
        } else if (!strcmp(t[0], "next")) {
            for (int i = 0; i < nstates; i++)
                if (states[i] == find(t[1])) nexts[i] = find(t[2]);
        } else if (!strcmp(t[0], "out")) output = find(t[1]);
        else if (!strcmp(t[0], "const")) {
            int rows = n == 4 ? atoi(t[2]) : 1, cols = atoi(t[n - 1]);
            int id = create(t[1], rows * cols, cols, INT64_MAX, INT64_MIN);
            Value *c = &values[id];
            c->is_const = 1;
            for (int i = 0; i < c->n;) {
                if (getline(&line, &size, f) <= 0) exit(1);
                for (char *s = strtok(line, " \t\n"); s; s = strtok(NULL, " \t\n")) {
                    int32_t v = atoi(s);
                    c->v[i++] = v;
                    if (v < c->lo) c->lo = v;
                    if (v > c->hi) c->hi = v;
                }
            }
        } else {
            Line l = {0};
            while (l.op < LERP && strcmp(OPS[l.op], t[0])) l.op++;
            if (l.op == LERP) { fprintf(stderr, "unknown operation: %s\n", t[0]); exit(1); }
            if (l.op == RAND) l.k = atoi(t[3]);
            else {
                l.a = find(t[2]);
                if (l.op == SHR) l.k = atoi(t[3]);
                else if (l.op == CLAMP) l.lo = atoi(t[3]), l.hi = atoi(t[4]);
                else if (l.op != ARGMAX) l.b = find(t[3]);
            }
            Value *a = &values[l.a], *b = &values[l.b];
            int vn = l.op == RAND ? atoi(t[2]) : l.op == ROW ? a->cols : l.op == MATMUL ? a->n / a->cols
                   : l.op == ARGMAX ? 1 : l.op == TAKE ? b->n : a->n;
            int64_t lo = INT32_MIN, hi = INT32_MAX;
            switch (l.op) {
            case RAND: lo = 0; hi = ((int64_t)1 << l.k) - 1; break;
            case ROW: case TAKE: lo = a->lo; hi = a->hi; break;
            case ARGMAX: lo = 0; hi = a->n - 1; break;
            case SHR: lo = a->lo >> l.k; hi = a->hi >> l.k; break;
            case CLAMP:
                lo = a->lo < l.lo ? l.lo : a->lo > l.hi ? l.hi : a->lo;
                hi = a->hi < l.lo ? l.lo : a->hi > l.hi ? l.hi : a->hi;
                break;
            case ADD: lo = a->lo + b->lo; hi = a->hi + b->hi; break;
            case SUB: lo = a->lo - b->hi; hi = a->hi - b->lo; break;
            case MUL: {
                int64_t p0 = a->lo * b->lo, p1 = a->lo * b->hi, p2 = a->hi * b->lo, p3 = a->hi * b->hi;
                lo = p0 < p1 ? p0 : p1; if (p2 < lo) lo = p2; if (p3 < lo) lo = p3;
                hi = p0 > p1 ? p0 : p1; if (p2 > hi) hi = p2; if (p3 > hi) hi = p3;
                break;
            }
            case MATMUL: {
                int rows = a->n / a->cols, cols = a->cols;
                lo = INT64_MAX; hi = INT64_MIN;
                for (int r = 0; r < rows; r++) {
                    int64_t pos = 0, neg = 0;
                    for (int j = 0; j < cols; j++) {
                        int32_t w = a->v[r * cols + j];
                        if (w > 0) pos += w; else neg += w;
                    }
                    int64_t rlo = pos * b->lo + neg * b->hi;
                    int64_t rhi = pos * b->hi + neg * b->lo;
                    if (rlo < lo) lo = rlo;
                    if (rhi > hi) hi = rhi;
                }
                break;
            }
            }
            l.y = create(t[1], vn, 1, lo, hi);
            if (l.op == RAND) rand_idx[nrands++] = ncode;
            code[ncode++] = l;
        }
    }
    free(line);
    // Pack matmul matrices once total weight footprint is known: models that fit
    // in L2 at 1 B/weight use zero-unpack 12-row vpdpbusd; larger L3 models pack 2/4-bit.
    int64_t total_mat = 0;
    for (int i = 0; i < ncode; i++)
        if (code[i].op == MATMUL) total_mat += values[code[i].a].n;
    int prefer_u8 = total_mat <= 900000;
    for (int i = 0; i < ncode; i++) {
        Line *l = &code[i];
        if (l->op != MATMUL) continue;
        Value *a = &values[l->a], *b = &values[l->b];
        int rows = a->n / a->cols, cols = a->cols;
        pack_matrix(a, prefer_u8);
        if (b->lo >= INT8_MIN && b->hi <= INT8_MAX &&
            (a->pack_kind == PK_I2 || a->pack_kind == PK_I4 || a->pack_kind == PK_U8 || a->pack_kind == PK_I8))
            l->fast = a->pack_kind;
        else if (b->lo >= INT16_MIN && b->hi <= INT16_MAX && a->lo >= INT16_MIN && a->hi <= INT16_MAX) {
            if (!a->halves) {
                int r4 = (rows + 3) & ~3, cp = a->cols_pad;
                a->halves = xalloc(64, (size_t)r4 * (size_t)cp * sizeof(int16_t));
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < cols; j++)
                        a->halves[r * cp + j] = (int16_t)a->v[r * cols + j];
            }
            l->fast = PK_I16;
        }
    }
    fuse_epilogues();
    // Compact out fused NOOPs and rebuild rand_idx.
    int out_n = 0;
    nrands = 0;
    for (int i = 0; i < ncode; i++) {
        if (code[i].op == NOOP) continue;
        if (code[i].op == RAND) rand_idx[nrands++] = out_n;
        code[out_n++] = code[i];
    }
    ncode = out_n;
    for (int i = 0; i < nstates; i++) {
        int src = nexts[i];
        int ok = !values[src].is_const && !values[src].is_state && src != input && src != output;
        for (int j = 0; j < nstates && ok; j++)
            if (j != i && nexts[j] == src) ok = 0;
        swap_ok[i] = ok;
    }
}

static inline int32_t apply_ep_scalar(int32_t v, int r, const Line *l) {
    if (l->ep_mul) v *= l->ep_mul[r];
    if (l->ep_add) v += l->ep_add[r];
    if (l->ep_shr) v >>= l->ep_shr;
    if (l->ep_clamp) v = v < l->ep_lo ? l->ep_lo : v > l->ep_hi ? l->ep_hi : v;
    return v;
}

#ifdef __AVX2__
static inline __m256i dpbusd(__m256i acc, __m256i u8, __m256i i8) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_epi32(acc, u8, i8);
#else
    __m256i p = _mm256_maddubs_epi16(u8, i8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
#endif
}

static inline __m128i hsum4(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i t01 = _mm256_hadd_epi32(a0, a1);
    __m256i t23 = _mm256_hadd_epi32(a2, a3);
    __m256i t = _mm256_hadd_epi32(t01, t23);
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}

static inline void store_ep(int32_t *restrict y, int r, int rows, int n_out, __m128i s, const Line *l) {
    if (r >= rows) return;
    if (l->ep_mul) s = _mm_mullo_epi32(s, _mm_loadu_si128((const __m128i *)(l->ep_mul + r)));
    if (l->ep_add) s = _mm_add_epi32(s, _mm_loadu_si128((const __m128i *)(l->ep_add + r)));
    if (l->ep_shr) s = _mm_srai_epi32(s, l->ep_shr);
    if (l->ep_clamp) s = _mm_min_epi32(_mm_max_epi32(s, _mm_set1_epi32(l->ep_lo)), _mm_set1_epi32(l->ep_hi));
    if (n_out == 4 && r + 4 <= rows) {
        _mm_storeu_si128((__m128i *)(y + r), s);
    } else {
        int32_t tail[4];
        _mm_storeu_si128((__m128i *)tail, s);
        int lim = rows - r;
        if (lim > n_out) lim = n_out;
        for (int k = 0; k < lim; k++) y[r + k] = tail[k];
    }
}

static inline int32_t prep_i8(const int32_t *restrict b, int8_t *restrict dst, int cols, int cp) {
    __m256i vsum = _mm256_setzero_si256();
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int j = 0;
    for (; j + 32 <= cols; j += 32) {
        __m256i x0 = _mm256_load_si256((const __m256i *)(b + j));
        __m256i x1 = _mm256_load_si256((const __m256i *)(b + j + 8));
        __m256i x2 = _mm256_load_si256((const __m256i *)(b + j + 16));
        __m256i x3 = _mm256_load_si256((const __m256i *)(b + j + 24));
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(x0, x1), _mm256_add_epi32(x2, x3)));
        __m256i pb = _mm256_packs_epi16(_mm256_packs_epi32(x0, x1), _mm256_packs_epi32(x2, x3));
        _mm256_store_si256((__m256i *)(dst + j), _mm256_permutevar8x32_epi32(pb, perm));
    }
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
    s128 = _mm_hadd_epi32(s128, s128);
    s128 = _mm_hadd_epi32(s128, s128);
    int32_t sum = _mm_cvtsi128_si32(s128);
    for (; j < cols; j++) { int32_t v = b[j]; dst[j] = (int8_t)v; sum += v; }
    for (; j < cp; j++) dst[j] = 0;
    return sum;
}

__attribute__((noinline))
static void matmul_i2(const Value *restrict m, const int8_t *restrict a, int32_t sum_a, int32_t *restrict y, const Line *l) {
    int rows = m->n / m->cols, cp = m->cols_pad;
    const __m128i bias2 = _mm_set1_epi32(2 * sum_a);
    const __m256i m3 = _mm256_set1_epi8(3);
    const uint8_t *w = m->packed;
#ifdef __AVXVNNI__
    if (cp <= 65536) {
        const __m256i m0c = _mm256_set1_epi8(0x0c);
        const __m256i m30 = _mm256_set1_epi8(0x30);
        const __m256i mc0 = _mm256_set1_epi8((char)0xc0);
        for (int r = 0; r < rows; r += 8) {
            __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
            __m256i c4 = c0, c5 = c0, c6 = c0, c7 = c0;
            for (int j = 0; j < cp; j += 32) {
                __m256i va = _mm256_load_si256((const __m256i *)(a + j));
                __m256i v0 = _mm256_load_si256((const __m256i *)(w));
                c0 = _mm256_dpbusd_epi32(c0, _mm256_and_si256(v0, m3),  va);
                c1 = _mm256_dpbusd_epi32(c1, _mm256_and_si256(v0, m0c), va);
                c2 = _mm256_dpbusd_epi32(c2, _mm256_and_si256(v0, m30), va);
                c3 = _mm256_dpbusd_epi32(c3, _mm256_and_si256(v0, mc0), va);
                __m256i v1 = _mm256_load_si256((const __m256i *)(w + 32));
                w += 64;
                c4 = _mm256_dpbusd_epi32(c4, _mm256_and_si256(v1, m3),  va);
                c5 = _mm256_dpbusd_epi32(c5, _mm256_and_si256(v1, m0c), va);
                c6 = _mm256_dpbusd_epi32(c6, _mm256_and_si256(v1, m30), va);
                c7 = _mm256_dpbusd_epi32(c7, _mm256_and_si256(v1, mc0), va);
            }
            c1 = _mm256_srai_epi32(c1, 2); c2 = _mm256_srai_epi32(c2, 4); c3 = _mm256_srai_epi32(c3, 6);
            c5 = _mm256_srai_epi32(c5, 2); c6 = _mm256_srai_epi32(c6, 4); c7 = _mm256_srai_epi32(c7, 6);
            store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), bias2), l);
            store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), bias2), l);
        }
        return;
    }
#endif
    for (int r = 0; r < rows; r += 8) {
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
        __m256i c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        for (int j = 0; j < cp; j += 32) {
            __m256i va = _mm256_load_si256((const __m256i *)(a + j));
            __m256i v0 = _mm256_load_si256((const __m256i *)(w));
            c0 = dpbusd(c0, _mm256_and_si256(v0, m3), va);
            c1 = dpbusd(c1, _mm256_and_si256(_mm256_srli_epi16(v0, 2), m3), va);
            c2 = dpbusd(c2, _mm256_and_si256(_mm256_srli_epi16(v0, 4), m3), va);
            c3 = dpbusd(c3, _mm256_and_si256(_mm256_srli_epi16(v0, 6), m3), va);
            __m256i v1 = _mm256_load_si256((const __m256i *)(w + 32));
            w += 64;
            c4 = dpbusd(c4, _mm256_and_si256(v1, m3), va);
            c5 = dpbusd(c5, _mm256_and_si256(_mm256_srli_epi16(v1, 2), m3), va);
            c6 = dpbusd(c6, _mm256_and_si256(_mm256_srli_epi16(v1, 4), m3), va);
            c7 = dpbusd(c7, _mm256_and_si256(_mm256_srli_epi16(v1, 6), m3), va);
        }
        store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), bias2), l);
        store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), bias2), l);
    }
}

__attribute__((noinline))
static void matmul_i4(const Value *restrict m, const int8_t *restrict a, int32_t sum_a, int32_t *restrict y, const Line *l) {
    int rows = m->n / m->cols, cp = m->cols_pad;
    const __m128i bias8 = _mm_set1_epi32(8 * sum_a);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const uint8_t *w = m->packed;
#ifdef __AVXVNNI__
    if (cp <= 65536) {
        const __m256i mf0 = _mm256_set1_epi8((char)0xf0);
        for (int r = 0; r < rows; r += 10) {
            __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0, c4 = c0;
            __m256i c5 = c0, c6 = c0, c7 = c0, c8 = c0, c9 = c0;
            for (int j = 0; j < cp; j += 32) {
                __m256i va = _mm256_load_si256((const __m256i *)(a + j));
                __m256i p = _mm256_load_si256((const __m256i *)(w));
                c0 = _mm256_dpbusd_epi32(c0, _mm256_and_si256(p, m0f), va);
                c1 = _mm256_dpbusd_epi32(c1, _mm256_and_si256(p, mf0), va);
                p = _mm256_load_si256((const __m256i *)(w + 32));
                c2 = _mm256_dpbusd_epi32(c2, _mm256_and_si256(p, m0f), va);
                c3 = _mm256_dpbusd_epi32(c3, _mm256_and_si256(p, mf0), va);
                p = _mm256_load_si256((const __m256i *)(w + 64));
                c4 = _mm256_dpbusd_epi32(c4, _mm256_and_si256(p, m0f), va);
                c5 = _mm256_dpbusd_epi32(c5, _mm256_and_si256(p, mf0), va);
                p = _mm256_load_si256((const __m256i *)(w + 96));
                c6 = _mm256_dpbusd_epi32(c6, _mm256_and_si256(p, m0f), va);
                c7 = _mm256_dpbusd_epi32(c7, _mm256_and_si256(p, mf0), va);
                p = _mm256_load_si256((const __m256i *)(w + 128));
                w += 160;
                c8 = _mm256_dpbusd_epi32(c8, _mm256_and_si256(p, m0f), va);
                c9 = _mm256_dpbusd_epi32(c9, _mm256_and_si256(p, mf0), va);
            }
            c1 = _mm256_srai_epi32(c1, 4); c3 = _mm256_srai_epi32(c3, 4);
            c5 = _mm256_srai_epi32(c5, 4); c7 = _mm256_srai_epi32(c7, 4);
            c9 = _mm256_srai_epi32(c9, 4);
            store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), bias8), l);
            store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), bias8), l);
            store_ep(y, r + 8, rows, 2, _mm_sub_epi32(hsum4(c8, c9, c8, c9), bias8), l);
        }
        return;
    }
#endif
    for (int r = 0; r < rows; r += 10) {
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0, c4 = c0;
        __m256i c5 = c0, c6 = c0, c7 = c0, c8 = c0, c9 = c0;
        for (int j = 0; j < cp; j += 32) {
            __m256i va = _mm256_load_si256((const __m256i *)(a + j));
            __m256i p = _mm256_load_si256((const __m256i *)(w));
            c0 = dpbusd(c0, _mm256_and_si256(p, m0f), va);
            c1 = dpbusd(c1, _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f), va);
            p = _mm256_load_si256((const __m256i *)(w + 32));
            c2 = dpbusd(c2, _mm256_and_si256(p, m0f), va);
            c3 = dpbusd(c3, _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f), va);
            p = _mm256_load_si256((const __m256i *)(w + 64));
            c4 = dpbusd(c4, _mm256_and_si256(p, m0f), va);
            c5 = dpbusd(c5, _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f), va);
            p = _mm256_load_si256((const __m256i *)(w + 96));
            c6 = dpbusd(c6, _mm256_and_si256(p, m0f), va);
            c7 = dpbusd(c7, _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f), va);
            p = _mm256_load_si256((const __m256i *)(w + 128));
            w += 160;
            c8 = dpbusd(c8, _mm256_and_si256(p, m0f), va);
            c9 = dpbusd(c9, _mm256_and_si256(_mm256_srli_epi16(p, 4), m0f), va);
        }
        store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), bias8), l);
        store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), bias8), l);
        store_ep(y, r + 8, rows, 2, _mm_sub_epi32(hsum4(c8, c9, c8, c9), bias8), l);
    }
}

#ifdef __AVXVNNI__
__attribute__((noinline))
static void matmul_u8(const Value *restrict m, const int8_t *restrict a, int32_t sum_a, int32_t *restrict y, const Line *l) {
    int rows = m->n / m->cols, cp = m->cols_pad;
    const __m128i bias128 = _mm_set1_epi32(128 * sum_a);
    const uint8_t *w = m->packed;
    for (int r = 0; r < rows; r += 12) {
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
        __m256i c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        __m256i c8 = c0, c9 = c0, c10 = c0, c11 = c0;
        for (int j = 0; j < cp; j += 32) {
            __m256i va = _mm256_load_si256((const __m256i *)(a + j));
            c0  = _mm256_dpbusd_epi32(c0,  _mm256_load_si256((const __m256i *)(w)),       va);
            c1  = _mm256_dpbusd_epi32(c1,  _mm256_load_si256((const __m256i *)(w + 32)),  va);
            c2  = _mm256_dpbusd_epi32(c2,  _mm256_load_si256((const __m256i *)(w + 64)),  va);
            c3  = _mm256_dpbusd_epi32(c3,  _mm256_load_si256((const __m256i *)(w + 96)),  va);
            c4  = _mm256_dpbusd_epi32(c4,  _mm256_load_si256((const __m256i *)(w + 128)), va);
            c5  = _mm256_dpbusd_epi32(c5,  _mm256_load_si256((const __m256i *)(w + 160)), va);
            c6  = _mm256_dpbusd_epi32(c6,  _mm256_load_si256((const __m256i *)(w + 192)), va);
            c7  = _mm256_dpbusd_epi32(c7,  _mm256_load_si256((const __m256i *)(w + 224)), va);
            c8  = _mm256_dpbusd_epi32(c8,  _mm256_load_si256((const __m256i *)(w + 256)), va);
            c9  = _mm256_dpbusd_epi32(c9,  _mm256_load_si256((const __m256i *)(w + 288)), va);
            c10 = _mm256_dpbusd_epi32(c10, _mm256_load_si256((const __m256i *)(w + 320)), va);
            c11 = _mm256_dpbusd_epi32(c11, _mm256_load_si256((const __m256i *)(w + 352)), va);
            w += 384;
        }
        store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), bias128), l);
        store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), bias128), l);
        store_ep(y, r + 8, rows, 4, _mm_sub_epi32(hsum4(c8, c9, c10, c11), bias128), l);
    }
}
#endif

__attribute__((noinline))
static void matmul_i8(const Value *restrict m, const int32_t *restrict b, int32_t *restrict y, const Line *l) {
    int rows = m->n / m->cols, cols = m->cols, cp = m->cols_pad;
    for (int j = 0; j < cols; j++) scratch_u8[j] = (uint8_t)(b[j] + 128);
    for (int j = cols; j < cp; j++) scratch_u8[j] = 0;
    const int8_t *w = (const int8_t *)m->packed;
    const int32_t *sums = m->sums;
    const uint8_t *a = scratch_u8;
    for (int r = 0; r < rows; r += 8) {
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
        __m256i c4 = c0, c5 = c0, c6 = c0, c7 = c0;
#ifdef __AVXVNNI__
        for (int j = 0; j < cp; j += 32) {
            __m256i va = _mm256_load_si256((const __m256i *)(a + j));
            c0 = _mm256_dpbusd_epi32(c0, va, _mm256_load_si256((const __m256i *)(w)));
            c1 = _mm256_dpbusd_epi32(c1, va, _mm256_load_si256((const __m256i *)(w + 32)));
            c2 = _mm256_dpbusd_epi32(c2, va, _mm256_load_si256((const __m256i *)(w + 64)));
            c3 = _mm256_dpbusd_epi32(c3, va, _mm256_load_si256((const __m256i *)(w + 96)));
            c4 = _mm256_dpbusd_epi32(c4, va, _mm256_load_si256((const __m256i *)(w + 128)));
            c5 = _mm256_dpbusd_epi32(c5, va, _mm256_load_si256((const __m256i *)(w + 160)));
            c6 = _mm256_dpbusd_epi32(c6, va, _mm256_load_si256((const __m256i *)(w + 192)));
            c7 = _mm256_dpbusd_epi32(c7, va, _mm256_load_si256((const __m256i *)(w + 224)));
            w += 256;
        }
#else
        for (int j = 0; j < cp; j += 32) {
            for (int h = 0; h < 2; h++) {
                __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(a + j + h * 16)));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + h * 16)))));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 32 + h * 16)))));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 64 + h * 16)))));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 96 + h * 16)))));
                c4 = _mm256_add_epi32(c4, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 128 + h * 16)))));
                c5 = _mm256_add_epi32(c5, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 160 + h * 16)))));
                c6 = _mm256_add_epi32(c6, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 192 + h * 16)))));
                c7 = _mm256_add_epi32(c7, _mm256_madd_epi16(va, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(w + 224 + h * 16)))));
            }
            w += 256;
        }
#endif
        store_ep(y, r, rows, 4, _mm_sub_epi32(hsum4(c0, c1, c2, c3), _mm_loadu_si128((const __m128i *)(sums + r))), l);
        store_ep(y, r + 4, rows, 4, _mm_sub_epi32(hsum4(c4, c5, c6, c7), _mm_loadu_si128((const __m128i *)(sums + r + 4))), l);
    }
}

__attribute__((noinline))
static void matmul_i16(const Value *restrict m, const int32_t *restrict b, int32_t *restrict y, const Line *l) {
    int rows = m->n / m->cols, cols = m->cols, cp = m->cols_pad;
    for (int j = 0; j < cols; j++) scratch_i16[j] = (int16_t)b[j];
    for (int j = cols; j < cp; j++) scratch_i16[j] = 0;
    const int16_t *w = m->halves, *a = scratch_i16;
    for (int r = 0; r < rows; r += 4) {
        const int16_t *w0 = w + (size_t)r * cp;
        const int16_t *w1 = w0 + cp, *w2 = w1 + cp, *w3 = w2 + cp;
        __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
        for (int j = 0; j < cp; j += 16) {
            __m256i va = _mm256_load_si256((const __m256i *)(a + j));
            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(va, _mm256_load_si256((const __m256i *)(w0 + j))));
            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(va, _mm256_load_si256((const __m256i *)(w1 + j))));
            c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(va, _mm256_load_si256((const __m256i *)(w2 + j))));
            c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(va, _mm256_load_si256((const __m256i *)(w3 + j))));
        }
        store_ep(y, r, rows, 4, hsum4(c0, c1, c2, c3), l);
    }
}

static inline int argmax_avx2(const int32_t *restrict a, int n) {
    if (n < 8) {
        int best = 0; int32_t bv = a[0];
        for (int e = 1; e < n; e++) if (a[e] > bv) { bv = a[e]; best = e; }
        return best;
    }
    __m256i bv = _mm256_load_si256((const __m256i *)a);
    __m256i bi = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i ci = bi, step8 = _mm256_set1_epi32(8);
    int e = 8;
    for (; e + 8 <= n; e += 8) {
        ci = _mm256_add_epi32(ci, step8);
        __m256i cv = _mm256_load_si256((const __m256i *)(a + e));
        __m256i gt = _mm256_cmpgt_epi32(cv, bv);
        bv = _mm256_blendv_epi8(bv, cv, gt);
        bi = _mm256_blendv_epi8(bi, ci, gt);
    }
    int32_t vals[8], idxs[8];
    _mm256_storeu_si256((__m256i *)vals, bv);
    _mm256_storeu_si256((__m256i *)idxs, bi);
    int best = idxs[0]; int32_t bestv = vals[0];
    for (int k = 1; k < 8; k++)
        if (vals[k] > bestv || (vals[k] == bestv && idxs[k] < best)) { bestv = vals[k]; best = idxs[k]; }
    for (; e < n; e++)
        if (a[e] > bestv) { bestv = a[e]; best = e; }
    return best;
}
#endif

static int32_t dot32(const int32_t *restrict w, const int32_t *restrict a, int n) {
    int32_t sum = 0;
    for (int j = 0; j < n; j++) sum += w[j] * a[j];
    return sum;
}

static void step(void) {
    for (int r = 0; r < nrands; r++) {
        Line *l = &code[rand_idx[r]];
        Value *y = &values[l->y];
        int shift = 32 - l->k;
        uint32_t s = rng;
        for (int e = 0; e < y->n; e++) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            y->v[e] = (int32_t)(s >> shift);
        }
        rng = s;
    }
#ifdef __AVX2__
    int prep_id = -1, prep_cp = 0;
    int32_t prep_sum = 0;
#endif
    for (int i = 0; i < ncode; i++) {
        Line *l = &code[i];
        int32_t *restrict y = __builtin_assume_aligned(values[l->y].v, 32);
        const int32_t *restrict a = __builtin_assume_aligned(values[l->a].v, 32);
        const int32_t *restrict b = __builtin_assume_aligned(values[l->b].v, 32);
        int n = values[l->y].n;
        switch (l->op) {
        case ROW: memcpy(y, a + (size_t)b[0] * values[l->a].cols, (size_t)n * sizeof(int32_t)); break;
        case MATMUL:
#ifdef __AVX2__
            if (l->fast == PK_I2 || l->fast == PK_I4 || l->fast == PK_U8) {
                Value *m = &values[l->a];
                if (prep_id != l->b || prep_cp < m->cols_pad) {
                    prep_sum = prep_i8(b, scratch_i8, m->cols, m->cols_pad);
                    prep_id = l->b; prep_cp = m->cols_pad;
                }
#ifdef __AVXVNNI__
                if (l->fast == PK_U8) { matmul_u8(m, scratch_i8, prep_sum, y, l); break; }
#endif
                if (l->fast == PK_I4) matmul_i4(m, scratch_i8, prep_sum, y, l);
                else matmul_i2(m, scratch_i8, prep_sum, y, l);
                break;
            }
            if (l->fast == PK_I8) { matmul_i8(&values[l->a], b, y, l); break; }
            if (l->fast == PK_I16) { matmul_i16(&values[l->a], b, y, l); break; }
#endif
            for (int r = 0; r < n; r++)
                y[r] = apply_ep_scalar(dot32(a + (size_t)r * values[l->a].cols, b, values[l->a].cols), r, l);
            break;
        case ADD: for (int e = 0; e < n; e++) y[e] = a[e] + b[e]; break;
        case SUB: for (int e = 0; e < n; e++) y[e] = a[e] - b[e]; break;
        case MUL: for (int e = 0; e < n; e++) y[e] = a[e] * b[e]; break;
        case SHR: { int k = l->k; for (int e = 0; e < n; e++) y[e] = a[e] >> k; break; }
        case CLAMP: {
            int32_t lo = l->lo, hi = l->hi;
            for (int e = 0; e < n; e++) y[e] = a[e] < lo ? lo : a[e] > hi ? hi : a[e];
            break;
        }
        case TAKE: for (int e = 0; e < n; e++) y[e] = a[b[e]]; break;
        case ARGMAX:
#ifdef __AVX2__
            y[0] = argmax_avx2(a, values[l->a].n);
#else
            {
                int best = 0; int32_t bv = a[0];
                for (int e = 1; e < values[l->a].n; e++)
                    if (a[e] > bv) { bv = a[e]; best = e; }
                y[0] = best;
            }
#endif
            break;
        case LERP: {
            const int32_t *restrict c = __builtin_assume_aligned(values[l->c].v, 32);
            int k = l->k; int32_t lo = l->lo, hi = l->hi;
            for (int e = 0; e < n; e++) {
                int32_t v = b[e] + ((c[e] * (a[e] - b[e])) >> k);
                y[e] = v < lo ? lo : v > hi ? hi : v;
            }
            break;
        }
        case RAND: case NOOP: break;
        }
    }
    for (int i = 0; i < nstates; i++) {
        if (swap_ok[i]) {
            int32_t *tmp = values[states[i]].v;
            values[states[i]].v = values[nexts[i]].v;
            values[nexts[i]].v = tmp;
        } else {
            memcpy(values[states[i]].v, values[nexts[i]].v, (size_t)values[states[i]].n * sizeof(int32_t));
        }
    }
}

int main(int argc, char **argv) {
    FILE *f = argc > 1 ? fopen(argv[1], "r") : NULL;
    if (!f) { fprintf(stderr, "usage: cpu model.pc [seed] < input\n"); return 1; }
    load(f);
    rng = argc > 2 ? strtoul(argv[2], NULL, 10) : 1;
    double seconds = 0;
    long steps = 0;
    for (;;) {
        if (input_vec) {
            int j = 0;
            for (; j < values[input].n && scanf("%d", &values[input].v[j]) == 1; j++);
            if (j < values[input].n) break;
        } else {
            int c = getchar();
            if (c == EOF) break;
            values[input].v[0] = c;
        }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        step();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        seconds += t1.tv_sec - t0.tv_sec + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        steps++;
        Value *y = &values[output];
        for (int e = 0; e < y->n; e++) printf(e ? " %d" : "%d", y->v[e]);
        putchar('\n');
    }
    fprintf(stderr, "%.0f steps per second\n", steps / seconds);
    return 0;
}
