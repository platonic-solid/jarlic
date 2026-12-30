// Host test for chat/tokenizer.c in Gemma 4 mode (chat/assets_gemma4/tokenizer.bin, magic "PTKG"):
//  - the cases file (pc/export_tokenizer_gemma.py --cases=FILE: "<text hex>\t<ids,comma,separated>") must encode
//    to exactly the ids Hugging Face's tokenizers give;
//  - every encoding decodes back to the text through tok_piece (▁ is stored as a space);
//  - long texts (4 KiB to 100 KiB of words, spaces, newlines, CJK, emoji) tokenize and decode back whole.
// Build and run (from the repository root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/tokenizer_gemma_test.c -o build/tokenizer_gemma_test
//   build/tokenizer_gemma_test chat/assets_gemma4/tokenizer.bin tests/gemma_tok_cases.txt
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.c"

static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)

static Tokenizer tok;

static int hexval(int c) { return c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1; }

static size_t decode(const uint32_t* ids, int n, char* out) {
    size_t k = 0;
    for (int i = 0; i < n; i++) {
        const uint8_t* b;
        int l = tok_piece(&tok, ids[i], &b);
        if (l > 0) memcpy(out + k, b, (size_t)l);
        k += (size_t)(l > 0 ? l : 0);
    }
    out[k] = 0;
    return k;
}

static void test_cases(const char* path) {
    FILE* f = fopen(path, "r");
    CHECK(f != NULL);
    if (!f) return;
    static char line[1 << 16], text[1 << 15], back[1 << 15];
    static uint32_t ids[1 << 15], want[1 << 15];
    int n = 0, ok = 0;
    while (fgets(line, sizeof(line), f)) {
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        size_t nl = strlen(line), nb = nl / 2;
        for (size_t i = 0; i < nb; i++) text[i] = (char)(hexval(line[2 * i]) << 4 | hexval(line[2 * i + 1]));
        text[nb] = 0;
        int nw = 0;
        for (char* p = tab + 1; *p && *p != '\n';) {
            char* e;
            long v = strtol(p, &e, 10);
            if (e == p) break;
            want[nw++] = (uint32_t)v;
            p = *e == ',' ? e + 1 : e;
        }
        int k = tok_encode(&tok, text, ids, (int)(sizeof(ids) / sizeof(ids[0])));
        int same = k == nw && !memcmp(ids, want, (size_t)k * sizeof(uint32_t));
        size_t dl = decode(ids, k, back);
        int rt = dl == nb && !memcmp(back, text, nb);
        n++;
        ok += same && rt;
        if (!same || !rt) {
            printf("  case %d: %zu bytes, %d ids (want %d) %s, roundtrip %s\n", n, nb, k, nw, same ? "ok" : "DIFFER",
                   rt ? "ok" : "BROKEN");
            if (!same && n <= 3)
                for (int i = 0; i < k && i < nw; i++)
                    if (ids[i] != want[i]) {
                        printf("    first diff at %d: got %u want %u\n", i, ids[i], want[i]);
                        break;
                    }
        }
    }
    fclose(f);
    CHECK(ok == n);
    printf("cases: %d of %d encode to HF's ids and decode back to the text\n", ok, n);
}

// A text of n bytes drawn from pieces of the sentences below (spaces included, so merges cross words).
static void test_long(void) {
    static const char* pieces[] = {"The quick brown fox ", "jumps over the lazy dog. ", "Hello, world! ",
                                   "¿Qué tal? ¡Bien! ", "你好世界，", "Привет, мир! ", "😀😃 ", "\n\n", "     ",
                                   "1234567890 ", "a very long word without spaces at all ", "x", " "};
    static char text[110000], back[110000];
    static uint32_t ids[110000];
    uint32_t rnd = 7;
    for (int rep = 0; rep < 3; rep++) {
        size_t lens[] = {4096, 16384, 100000};
        size_t n = 0;
        while (n + 64 < lens[rep]) {
            rnd = rnd * 1664525u + 1013904223u;
            const char* p = pieces[(rnd >> 16) % (sizeof(pieces) / sizeof(pieces[0]))];
            size_t l = strlen(p);
            memcpy(text + n, p, l);
            n += l;
        }
        text[n] = 0;
        int k = tok_encode(&tok, text, ids, 110000);
        size_t dl = decode(ids, k, back);
        CHECK(dl == n && !memcmp(back, text, n));
        printf("long text: %zu bytes -> %d ids (%.2f bytes a token), decodes back\n", n, k, (double)n / k);
    }
    memset(text, 'a', 65536);
    text[65536] = 0;
    CHECK(tok_encode(&tok, text, ids, 110000) == 8192);   // (one token of 8 a's: HF's answer for 64 KiB of a)
    CHECK(tok_encode(&tok, "hello world", ids, 1) == 1);
    int k = tok_encode(&tok, "hello world", ids, 10);
    CHECK(k >= 2 && ids[0] != ids[1]);
    printf("limits hold (max 1 -> 1 id)\n");
}

int main(int argc, char** argv) {
    const char* bin = argc > 1 ? argv[1] : "chat/assets_gemma4/tokenizer.bin";
    const char* cases = argc > 2 ? argv[2] : "tests/gemma_tok_cases.txt";
    FILE* f = fopen(bin, "rb");
    if (!f) {
        printf("cannot read %s\n", bin);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* data = malloc((size_t)size);
    if (!data || fread(data, 1, (size_t)size, f) != (size_t)size || tok_load(&tok, data, (size_t)size)) {
        printf("%s is not a tokenizer\n", bin);
        return 1;
    }
    fclose(f);
    CHECK(tok.gemma == 1);
    printf("tokenizer: %u tokens, %u merges, gemma %d; codepoint table %u slots (%.0f KiB)\n", tok.n_vocab, tok.n_merges,
           tok.gemma, tok.cmap_mask + 1, (tok.cmap_mask + 1) * 12.0 / 1024);
    test_cases(cases);
    test_long();
    // the byte tokens keep their single byte; the ▁ token reads as a space
    {
        const uint8_t* b;
        CHECK(tok_piece(&tok, tok.byte_id['A'], &b) == 1 && b[0] == 'A');
        CHECK(tok_byte(&tok, tok.byte_id['A']) == 1);
        CHECK(tok_special(&tok, 2) == 1 && tok_special(&tok, tok.byte_id['A']) == 0);   // <bos> special
        CHECK(tok_piece(&tok, 2, &b) == 0);
    }
    free(data);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
