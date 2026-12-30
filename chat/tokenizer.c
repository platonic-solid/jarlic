// Qwen byte-level BPE tokenizer.
//
// Encoding follows Hugging Face's Qwen2 tokenizer: the text is first split with Qwen's pre-tokenizer pattern
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
//   | \s+(?!\S) | \s+
// (tried in that order at each position), then each piece's bytes are merged pairwise by merge rank.
// Unicode classes are approximated for the scripts a chat in Latin languages needs: letters are ASCII letters
// plus everything outside ASCII except punctuation, symbol and space blocks; numbers are ASCII digits and the
// Latin-1 superscripts / fractions.

#include "tokenizer.h"

#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static int build_cmap(Tokenizer* t);   // (Gemma 4: the codepoint -> id table, below)

int tok_load(Tokenizer* t, const uint8_t* data, size_t size) {
    if (size < 12 + 1024 || (memcmp(data, "PTOK", 4) && memcmp(data, "PTKG", 4))) return -1;
    memset(t, 0, sizeof(*t));
    t->gemma = !memcmp(data, "PTKG", 4);
    t->n_vocab = rd32(data + 4);
    t->n_merges = rd32(data + 8);
    t->data = data;
    t->byte_id = (const uint32_t*)(data + 12);
    const uint8_t *p = data + 12 + 1024, *end = data + size;
    t->raw_off = malloc(sizeof(*t->raw_off) * t->n_vocab);
    if (!t->raw_off) return -3;
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        if (end - p < 3 || end - p < 3 + (p[1] | p[2] << 8)) return -2;
        t->raw_off[i] = (uint32_t)(p + 3 - data);
        p += 3 + (p[1] | p[2] << 8);
    }
    if ((size_t)(end - p) != (size_t)t->n_merges * 12) return -2;
    t->merges = p;   // (read in place: the hash holds only their ranks)
    uint32_t cap = 1;
    while (cap < t->n_merges * 2) cap <<= 1;
    t->mask = cap - 1;
    t->slot = calloc(cap, sizeof(uint32_t));
    if (!t->slot) return -3;
    for (uint32_t r = 0; r < t->n_merges; r++) {   // (of a pair merged twice, the lower rank is the one found)
        const uint8_t* m = p + (size_t)r * 12;
        uint64_t key = ((uint64_t)rd32(m) << 32 | rd32(m + 4)) + 1;
        uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & t->mask, s;
        while ((s = t->slot[h]) && memcmp(p + (size_t)(s - 1) * 12, m, 8)) h = (h + 1) & t->mask;
        if (!s) t->slot[h] = r + 1;
    }
    if (t->gemma && build_cmap(t)) return -2;
    return 0;
}

// ---- Gemma 4: codepoint -> id table (pc/export_tokenizer_gemma.py) ---------------------------------------------
// The tokens' bytes are their display form: a space stands for U+2581 (▁). A token that is exactly one codepoint
// (or " ", i.e. ▁) is a starting symbol of the BPE; the <0xXX> byte tokens (flag bit 1) are the byte fallback.
static int single_cp(const uint8_t* b, int n) {
    if (n == 1) return b[0] < 0x80;
    int l = (b[0] >> 5) == 6 ? 2 : (b[0] >> 4) == 14 ? 3 : (b[0] >> 3) == 30 ? 4 : 0;
    if (l != n) return 0;
    for (int j = 1; j < n; j++)
        if ((b[j] & 0xC0) != 0x80) return 0;
    return 1;
}

// key of a starting symbol: len << 32 | the bytes little endian (▁ for ' '); 0 if the token is not one codepoint
static uint64_t cp_key(const Tokenizer* t, uint32_t i) {
    if (tok_special(t, i) || tok_byte(t, i)) return 0;
    const uint8_t* b = tok_raw(t, i);
    int n = tok_len(t, i);
    if (n == 1 && b[0] == ' ') return (uint64_t)3 << 32 | 0x8196E2u;   // E2 96 81 = U+2581
    if (n > 4 || !single_cp(b, n)) return 0;
    uint64_t k = (uint64_t)n << 32;
    for (int j = 0; j < n; j++) k |= (uint64_t)b[j] << (8 * j);
    return k;
}

static uint32_t cmap_hash(uint64_t key, uint32_t mask) {
    return (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & mask;
}

static int build_cmap(Tokenizer* t) {
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < t->n_vocab; i++) cnt += cp_key(t, i) != 0;
    uint32_t cap = 16;
    while (cap < cnt * 2) cap <<= 1;
    t->cmap_mask = cap - 1;
    t->cmap_key = calloc(cap, sizeof(uint64_t));
    t->cmap_val = malloc(cap * sizeof(uint32_t));
    if (!t->cmap_key || !t->cmap_val) return -3;
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        uint64_t key = cp_key(t, i);
        if (!key) continue;
        uint32_t h = cmap_hash(key, t->cmap_mask);
        while (t->cmap_key[h] && t->cmap_key[h] != key) h = (h + 1) & t->cmap_mask;
        if (!t->cmap_key[h]) t->cmap_key[h] = key, t->cmap_val[h] = i;   // (first token wins)
    }
    return 0;
}

static int find_merge(const Tokenizer* t, uint32_t a, uint32_t b, uint32_t* merged) {
    uint64_t key = ((uint64_t)a << 32 | b) + 1;
    uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & t->mask;
    for (uint32_t s; (s = t->slot[h]); h = (h + 1) & t->mask) {
        const uint8_t* m = t->merges + (size_t)(s - 1) * 12;
        if (rd32(m) == a && rd32(m + 4) == b) {
            *merged = rd32(m + 8);
            return (int)(s - 1);
        }
    }
    return -1;
}

// ---- Unicode helpers -------------------------------------------------------------------------------------------

static uint32_t next_cp(const uint8_t* s, int n, int i, int* len) {
    uint8_t c = s[i];
    int l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + l > n) l = 1;
    uint32_t cp = l == 1 ? c : l == 2 ? c & 0x1F : l == 3 ? c & 0x0F : c & 0x07;
    for (int k = 1; k < l; k++) cp = cp << 6 | (s[i + k] & 0x3F);
    *len = l;
    return cp;
}

static int is_space(uint32_t c) {
    return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int is_num(uint32_t c) {
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
}

static int is_letter(uint32_t c) {
    if (c < 0x80) return (c | 32) >= 'a' && (c | 32) <= 'z';
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c == 0xD7 || c == 0xF7) return 0;
    if (is_space(c) || is_num(c)) return 0;
    if ((c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE30 && c <= 0xFE4F) ||
        (c >= 0xFF00 && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65) ||
        (c >= 0x1F000 && c <= 0x1FAFF) || (c >= 0xE000 && c <= 0xF8FF) || c == 0xFFFD)
        return 0;
    return 1;
}

// Length in bytes of the pre-token starting at byte i.
static int pretoken(const Tokenizer* t, const uint8_t* s, int n, int i) {
    int l0, l1;
    uint32_t c = next_cp(s, n, i, &l0);

    // 1. contractions 's 't 're 've 'm 'll 'd (case-insensitive)
    if (c == '\'' && i + 1 < n) {
        static const char* suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (int k = 0; k < 7; k++) {
            int m = (int)strlen(suf[k]);
            if (i + 1 + m <= n) {
                int ok = 1;
                for (int j = 0; j < m; j++)
                    if ((s[i + 1 + j] | 32) != suf[k][j]) ok = 0;
                if (ok) return 1 + m;
            }
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
        int j = i;
        if (!is_letter(c) && c != '\r' && c != '\n' && !is_num(c) && i + l0 < n) {
            uint32_t c2 = next_cp(s, n, i + l0, &l1);
            if (is_letter(c2)) j = i + l0;
        }
        int k = j;
        while (k < n) {
            uint32_t ck = next_cp(s, n, k, &l1);
            if (!is_letter(ck)) break;
            k += l1;
        }
        if (k > j) return k - i;
    }
    // 3. \p{N} (Qwen: one digit) or, for Llama 3, \p{N}{1,3} (a run of up to three digits)
    if (is_num(c)) {
        if (!t->num3) return l0;
        int k3 = i + l0, cnt = 1;
        while (cnt < 3 && k3 < n) {
            uint32_t ck = next_cp(s, n, k3, &l1);
            if (!is_num(ck)) break;
            k3 += l1, cnt++;
        }
        return k3 - i;
    }
    // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
    {
        int j = i;
        if (c == ' ') j += 1;
        int k = j;
        while (k < n) {
            uint32_t ck = next_cp(s, n, k, &l1);
            if (is_space(ck) || is_letter(ck) || is_num(ck)) break;
            k += l1;
        }
        if (k > j) {
            while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
            return k - i;
        }
    }
    // whitespace run starting here
    int end = i, last_nl = -1;
    while (end < n) {
        uint32_t ce = next_cp(s, n, end, &l1);
        if (!is_space(ce)) break;
        if (ce == '\r' || ce == '\n') last_nl = end + l1;
        end += l1;
    }
    // 5. \s*[\r\n]+
    if (last_nl > i) return last_nl - i;
    // 6. \s+(?!\S): whole run at the end of the text, else all but its last character
    if (end > i) {
        if (end == n) return end - i;
        int k = i, prev = i;
        while (k < end) {
            prev = k;
            next_cp(s, n, k, &l1);
            k += l1;
        }
        if (prev > i) return prev - i;
        return end - i;   // 7. \s+ (a single whitespace character)
    }
    return l0;
}

// ---- merging one pre-token -------------------------------------------------------------------------------------
// As Hugging Face's BPE does it: the adjacent pair with the lowest merge rank is merged (of equal ones the leftmost),
// again and again, until no pair has a merge.

// A pre-token of up to 512 bytes (nearly all of them): on the stack, each merge found by a look at every pair.
static int bpe(const Tokenizer* t, const uint8_t* s, int n, uint32_t* out, int max) {
    uint32_t buf[512];   // (n <= 512: longer ones go to bpe_long)
    for (int i = 0; i < n; i++) buf[i] = t->byte_id[s[i]];
    int len = n;
    for (;;) {
        int best = -1, best_i = -1;
        uint32_t best_id = 0, m;
        for (int i = 0; i + 1 < len; i++) {
            int r = find_merge(t, buf[i], buf[i + 1], &m);
            if (r >= 0 && (best < 0 || r < best)) {
                best = r;
                best_i = i;
                best_id = m;
            }
        }
        if (best < 0) break;
        buf[best_i] = best_id;
        memmove(buf + best_i + 1, buf + best_i + 2, (len - best_i - 2) * sizeof(uint32_t));
        len--;
    }
    if (len > max) len = max;
    memcpy(out, buf, len * sizeof(uint32_t));
    return len;
}

// A longer pre-token: a run without spaces of letters (Thai or Chinese without punctuation, "aaaa..."), of symbols
// (a line of "=", emoji) or of spaces and line breaks. The same merges in the same order, with a heap of the pairs,
// in windows of BPE_WINDOW bytes, so the work memory stays small whatever the length (40 bytes a byte of the window:
// 160 KiB, freed after the pre-token):
// - a window's tokens are kept up to BPE_MARGIN bytes before its end (all of them in the last window), and the next
//   window begins where the last token kept ends;
// - BPE's tokens are a sequence in which every two neighbours are exactly what BPE makes of the two together. A
//   window's tokens are, so where the last token kept and the next window's first are such a pair too, the tokens
//   are the whole pre-token's. Where they are not, the last token kept is given back and read again with the next
//   window (while what was given back is under half of what a window keeps, so the next one still goes further).
#define BPE_WINDOW 4096
#define BPE_MARGIN 512            // (4 times Qwen's longest token, 128 bytes)
#define BPE_DEAD 0xFFFFFFFFu      // a symbol merged into the one before it

typedef struct {
    uint32_t rank;
    int32_t pos;                  // the pair's first symbol (its first byte in the window)
} BpePair;

static int pair_before(BpePair a, BpePair b) { return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos); }

static void heap_push(BpePair* h, int* n, BpePair v) {
    int i = (*n)++;
    while (i > 0 && pair_before(v, h[(i - 1) / 2])) {
        h[i] = h[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    h[i] = v;
}

static BpePair heap_pop(BpePair* h, int* n) {
    BpePair top = h[0], v = h[--*n];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && pair_before(h[c + 1], h[c])) c++;
        if (!pair_before(h[c], v)) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = v;
    return top;
}

// The pair of symbol p and the next one onto the heap, if it has a merge.
static void push_pair(const Tokenizer* t, const uint32_t* id, const int32_t* next, BpePair* h, int* hn, int p) {
    uint32_t m;
    int r = find_merge(t, id[p], id[next[p]], &m);
    if (r >= 0) heap_push(h, hn, (BpePair){(uint32_t)r, p});
}

// BPE of s (n <= win bytes) into ids, in the work memory of a window of win bytes. Returns the number of tokens.
static int bpe_heap(const Tokenizer* t, void* mem, int win, const uint8_t* s, int n, uint32_t* ids) {
    uint32_t* id = mem;                     // the symbol that begins at each byte (BPE_DEAD: none)
    int32_t* next = (int32_t*)(id + win);   // the next and the previous symbol (-1: none)
    int32_t* prev = next + win;
    BpePair* heap = (BpePair*)(prev + 2 * win);   // (after ids: up to 3 pairs a byte, n - 1 at first, 2 a merge)
    int hn = 0;
    for (int i = 0; i < n; i++) id[i] = t->byte_id[s[i]], next[i] = i + 1 < n ? i + 1 : -1, prev[i] = i - 1;
    for (int i = 0; i + 1 < n; i++) push_pair(t, id, next, heap, &hn, i);
    while (hn) {
        BpePair top = heap_pop(heap, &hn);
        int p = top.pos, q = next[p];
        uint32_t m;
        // (a pair whose symbols have changed since it was pushed is left out: its rank is not the same any more)
        if (id[p] == BPE_DEAD || q < 0 || find_merge(t, id[p], id[q], &m) != (int)top.rank) continue;
        id[p] = m, id[q] = BPE_DEAD;
        next[p] = next[q];
        if (next[p] >= 0) prev[next[p]] = p;
        if (prev[p] >= 0) push_pair(t, id, next, heap, &hn, prev[p]);
        if (next[p] >= 0) push_pair(t, id, next, heap, &hn, p);
    }
    int k = 0;
    for (int p = 0; p >= 0; p = next[p]) ids[k++] = id[p];
    return k;
}

// 1 if BPE leaves the neighbours a, b as they are: the bytes of a then those of b make exactly a and b.
static int pair_kept(const Tokenizer* t, uint32_t a, uint32_t b) {
    uint8_t s[512];
    uint32_t ids[3];
    int la = tok_len(t, a), lb = tok_len(t, b);
    if (la + lb > 512) return 1;   // (no two tokens are that long together: Qwen's longest has 128 bytes)
    memcpy(s, tok_raw(t, a), la);
    memcpy(s + la, tok_raw(t, b), lb);
    return bpe(t, s, la + lb, ids, 3) == 2 && ids[0] == a && ids[1] == b;
}

static int bpe_long(const Tokenizer* t, const uint8_t* s, int n, uint32_t* out, int max) {
    int win = n < BPE_WINDOW ? n : BPE_WINDOW;
    void* mem = malloc((size_t)win * 40);   // id, next, prev, ids (4 bytes each), the heap (3 pairs of 8)
    uint32_t small[512];
    int margin = BPE_MARGIN;
    uint32_t* ids = mem ? (uint32_t*)mem + 3 * win : small;
    if (!mem) win = 512, margin = 256;   // (out of memory: windows of 512 bytes as the short pre-tokens, slower)
    int count = 0, at = 0, backed = 0;   // out[0, count) is s[0, at); backed: bytes given back since then
    while (at < n && count < max) {
        int len = n - at < win ? n - at : win;
        int k = mem ? bpe_heap(t, mem, win, s + at, len, ids) : bpe(t, s + at, len, ids, len);
        if (count > 0 && !pair_kept(t, out[count - 1], ids[0]) &&
            backed + tok_len(t, out[count - 1]) < (win - margin) / 2) {
            count--;   // (the last token kept is read again with this window)
            at -= tok_len(t, out[count]);
            backed += tok_len(t, out[count]);
            continue;
        }
        int keep = 0, end = 0;   // the tokens kept: all in the last window, else those before the margin (one at least)
        while (keep < k && keep < max - count &&
               (at + len == n || keep == 0 || end + tok_len(t, ids[keep]) <= len - margin))
            end += tok_len(t, ids[keep++]);
        memcpy(out + count, ids, (size_t)keep * sizeof(uint32_t));
        count += keep, at += end, backed = 0;
    }
    free(mem);
    return count;
}

// ---- Gemma 4 encoding ------------------------------------------------------------------------------------------
// Space -> U+2581; every codepoint is its token from cmap if it has one, else its bytes through byte_id (byte
// fallback); then the symbols are merged pairwise by merge rank over the whole text (a heap of the pairs, as
// bpe_heap). Display bytes of a token already read as text (▁ -> space), so decoding is copying tok_piece's bytes.
static int gemma_symbols(const Tokenizer* t, const uint8_t* s, int n, uint32_t* id, int cap) {
    int k = 0;
    for (int i = 0; i < n && k < cap;) {
        uint8_t cp[4];
        int l;
        if (s[i] == ' ') {
            cp[0] = 0xE2, cp[1] = 0x96, cp[2] = 0x81, l = 3, i++;
        } else {
            uint8_t c = s[i];
            int l0 = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (l0 == 0 || i + l0 > n) l0 = 0;
            for (int j = 1; l0 && j < l0; j++)
                if ((s[i + j] & 0xC0) != 0x80) l0 = 0;
            if (!l0) {
                id[k++] = t->byte_id[s[i++]];
                continue;
            }
            memcpy(cp, s + i, (size_t)l0);
            l = l0, i += l;
        }
        uint64_t key = (uint64_t)l << 32;
        for (int j = 0; j < l; j++) key |= (uint64_t)cp[j] << (8 * j);
        uint32_t h, tid = 0;
        int found = 0;
        for (h = cmap_hash(key, t->cmap_mask); t->cmap_key[h]; h = (h + 1) & t->cmap_mask)
            if (t->cmap_key[h] == key) {
                tid = t->cmap_val[h], found = 1;
                break;
            }
        if (found) {
            id[k++] = tid;
        } else {
            for (int j = 0; j < l && k < cap; j++) id[k++] = t->byte_id[cp[j]];
        }
    }
    return k;
}

static int encode_gemma(const Tokenizer* t, const uint8_t* s, int n, uint32_t* out, int max) {
    if (n <= 0 || max <= 0) return 0;
    uint32_t* id = malloc((size_t)n * 4 + 64);
    if (!id) return gemma_symbols(t, s, n, out, max);   // (no memory: no merges)
    int k = gemma_symbols(t, s, n, id, n);
    void* mem = malloc((size_t)n * 32 + 64);   // next n, prev n, heap 3n pairs of 8 bytes
    if (mem && k > 1) {
        int32_t* next = mem, *prev = next + n;
        BpePair* heap = (BpePair*)(prev + n);
        int hn = 0;
        for (int i = 0; i < k; i++) next[i] = i + 1 < k ? i + 1 : -1, prev[i] = i - 1;
        for (int i = 0; i + 1 < k; i++) push_pair(t, id, next, heap, &hn, i);
        while (hn) {
            BpePair top = heap_pop(heap, &hn);
            int p = top.pos, q = next[p];
            uint32_t m;
            if (id[p] == BPE_DEAD || q < 0 || find_merge(t, id[p], id[q], &m) != (int)top.rank) continue;
            id[p] = m, id[q] = BPE_DEAD;
            next[p] = next[q];
            if (next[p] >= 0) prev[next[p]] = p;
            if (prev[p] >= 0) push_pair(t, id, next, heap, &hn, prev[p]);
            if (next[p] >= 0) push_pair(t, id, next, heap, &hn, p);
        }
        int c = 0;
        for (int p = 0; p >= 0 && c < max; p = next[p]) out[c++] = id[p];
        free(mem);
        free(id);
        return c;
    }
    free(mem);
    if (k > max) k = max;
    memcpy(out, id, (size_t)k * sizeof(uint32_t));
    free(id);
    return k;
}

int tok_encode(const Tokenizer* t, const char* utf8, uint32_t* out, int max) {
    const uint8_t* s = (const uint8_t*)utf8;
    int n = (int)strlen(utf8), i = 0, count = 0;
    if (t->gemma) return encode_gemma(t, s, n, out, max);
    while (i < n && count < max) {
        int l = pretoken(t, s, n, i);
        if (l <= 512) count += bpe(t, s + i, l, out + count, max - count);
        else count += bpe_long(t, s + i, l, out + count, max - count);
        i += l;
    }
    return count;
}

int tok_piece(const Tokenizer* t, uint32_t id, const uint8_t** bytes) {
    if (id >= t->n_vocab || tok_special(t, id)) return 0;
    *bytes = tok_raw(t, id);
    return tok_len(t, id);
}
