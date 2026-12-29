#include "unit_tests.hh"

#include "assert.hh"
#include "diff.hh"
#include "utf8.hh"
#include "string.hh"

#include <cstdint>

namespace Kakoune
{

UnitTest test_utf8{[]()
{
    StringView str = "maïs mélange bientôt";
    kak_assert(utf8::distance(std::begin(str), std::end(str)) == 20);
    kak_assert(utf8::codepoint(std::begin(str) + 2, std::end(str)) == 0x00EF);

    auto ref_distance = [](const char* begin, const char* end) {
        CharCount dist = 0;
        for (const char* p = begin; p != end; ++p)
            if (utf8::is_character_start(*p))
                ++dist;
        return dist;
    };

    // Empty ranges (including null pointers)
    const char* null_p = nullptr;
    kak_assert(utf8::distance(null_p, null_p) == 0);
    kak_assert(StringView{}.char_length() == 0);

    // Every possible byte value 0x00..0xFF individually
    for (int b = 0; b < 256; ++b)
    {
        char c = static_cast<char>(b);
        CharCount expected = ((b & 0xC0) != 0x80) ? 1 : 0;
        kak_assert(utf8::distance(&c, &c + 1) == expected);
    }

    // Deterministic mixed-byte buffer covering SIMD, SWAR, and accumulator flush boundaries
    constexpr size_t max_len = 8200;
    char buf[max_len + 64];
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < sizeof(buf); ++i)
    {
        state = 1664525u * state + 1013904223u;
        buf[i] = static_cast<char>(state >> 24);
    }

    // All lengths 0..260 plus chunk and flush boundaries (SWAR 248, SSE2/NEON 4032, AVX2 8064)
    for (size_t len = 0; len <= 260; ++len)
    {
        CharCount expected = ref_distance(buf, buf + len);
        kak_assert(utf8::distance(buf, buf + len) == expected);
        kak_assert(StringView{buf, ByteCount{(int)len}}.char_length() == expected);
    }
    for (size_t len : {300u, 511u, 512u, 513u, 1024u, 2048u,
                       4031u, 4032u, 4033u, 4096u, 8063u, 8064u, 8065u, 8200u})
    {
        CharCount expected = ref_distance(buf, buf + len);
        kak_assert(utf8::distance(buf, buf + len) == expected);
        kak_assert(StringView{buf, ByteCount{(int)len}}.char_count_to(ByteCount{(int)len}) == expected);
    }

    // Unaligned pointer offsets across a 64-byte cache line
    for (size_t off = 0; off < 64; ++off)
    {
        CharCount expected = ref_distance(buf + off, buf + off + 137);
        kak_assert(utf8::distance(buf + off, buf + off + 137) == expected);
    }

    // Extremal saturation patterns (catches uint8 lane / SWAR accumulator overflow)
    for (char fill : {'\x41', '\x7F', '\x80', '\xBF', '\xC0', '\xFF'})
    {
        char sat[8200];
        std::memset(sat, fill, sizeof(sat));
        bool is_start = utf8::is_character_start(fill);
        for (size_t len : {7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 127u, 128u,
                           248u, 256u, 4032u, 4096u, 8064u, 8200u})
        {
            CharCount expected = is_start ? CharCount{(int)len} : 0_char;
            kak_assert(utf8::distance(sat, sat + len) == expected);
        }
    }
}};

UnitTest test_diff{[]()
{
    struct Diff{DiffOp op; int len;};
    auto check_diff = [](StringView a, StringView b, std::initializer_list<Diff> diffs) {
        size_t count = 0;
        for_each_diff(a.begin(), (int)a.length(), b.begin(), (int)b.length(),
                      [&](DiffOp op, int len) {
                          kak_assert(count < diffs.size());
                          auto& d = diffs.begin()[count++];
                          kak_assert(d.op == op and d.len == len);
                      });
        kak_assert(count == diffs.size());
    };
    check_diff("a?", "!", {{DiffOp::Remove, 1}, {DiffOp::Add, 1}, {DiffOp::Remove, 1}});
    check_diff("abcde", "cd", {{DiffOp::Remove, 2}, {DiffOp::Keep, 2}, {DiffOp::Remove, 1}});
    check_diff("abcd", "cdef", {{DiffOp::Remove, 2}, {DiffOp::Keep, 2}, {DiffOp::Add, 2}});

    check_diff("mais que fais la police", "mais ou va la police",
               {{DiffOp::Keep, 5}, {DiffOp::Remove, 1}, {DiffOp::Add, 1}, {DiffOp::Keep, 1},
                {DiffOp::Remove, 1}, {DiffOp::Keep, 1}, {DiffOp::Add, 1}, {DiffOp::Remove, 1},
                {DiffOp::Keep, 1}, {DiffOp::Remove, 2}, {DiffOp::Keep, 10}} );

    check_diff("abcdefghijk",  "1cdef2hij34",
               {{DiffOp::Remove, 2}, {DiffOp::Add, 1}, {DiffOp::Keep, 4}, {DiffOp::Remove, 1},
                {DiffOp::Add, 1}, {DiffOp::Keep, 3}, {DiffOp::Add, 2}, {DiffOp::Remove, 1}});

}};

#ifdef KAK_DEBUG
UnitTest* UnitTest::list = nullptr;

void UnitTest::run_all_tests()
{
    for (const UnitTest* test = UnitTest::list; test; test = test->next)
        test->func();
}
#endif

}
