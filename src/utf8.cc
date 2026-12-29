#include "utf8.hh"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace Kakoune::utf8::detail
{

namespace
{

// A byte b is a UTF-8 continuation byte iff (b & 0xC0) == 0x80, i.e.,
// b in [0x80, 0xBF], which as a two's-complement int8_t is [-128, -65].
// Therefore int8_t(b) > -65 (equivalently int8_t(b) >= -64) matches
// is_character_start(b) for all 256 byte values regardless of char signedness.
constexpr int8_t continuation_max = -65;

// For each byte b in a 64-bit word w, bit 7 of (w & ~(w << 1)) equals
// b7 & ~b6, which is 1 iff (b & 0xC0) == 0x80 (a continuation byte).
// Shifting right by 7 moves each byte's flag into bit 0 (value 0 or 1).
constexpr uint64_t high_bits_mask = 0x8080808080808080ULL;
constexpr uint64_t byte_sum_mult  = 0x0101010101010101ULL;

[[gnu::always_inline]]
inline uint64_t continuation_flags_u64(const char* p) noexcept
{
    uint64_t w;
    std::memcpy(&w, p, sizeof(w));
    return ((w & ~(w << 1)) & high_bits_mask) >> 7;
}

} // namespace

CharCount distance_contiguous(const char* begin, const char* end) noexcept
{
    size_t len = static_cast<size_t>(end - begin);
    const char* p = begin;
    size_t dist = 0;

#if defined(__AVX2__)
    if (len >= 16)
    {
        if (len >= 32)
        {
            const __m256i thresh = _mm256_set1_epi8(continuation_max);
            const __m256i zero = _mm256_setzero_si256();

            while (len >= 128)
            {
                // 4 vectors per iteration add <= 4 per uint8 lane; 63 * 4 = 252 <= 255.
                size_t iters = len / 128;
                if (iters > 63)
                    iters = 63;

                __m256i acc = zero;
                for (size_t i = 0; i < iters; ++i)
                {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96));
                    __m256i s0 = _mm256_add_epi8(_mm256_cmpgt_epi8(v0, thresh),
                                                 _mm256_cmpgt_epi8(v1, thresh));
                    __m256i s1 = _mm256_add_epi8(_mm256_cmpgt_epi8(v2, thresh),
                                                 _mm256_cmpgt_epi8(v3, thresh));
                    acc = _mm256_sub_epi8(acc, _mm256_add_epi8(s0, s1));
                    p += 128;
                }
                __m256i sad = _mm256_sad_epu8(acc, zero);
                __m128i lo = _mm256_castsi256_si128(sad);
                __m128i hi = _mm256_extracti128_si256(sad, 1);
                __m128i sum = _mm_add_epi32(lo, hi);
                sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
                dist += static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
                len -= iters * 128;
            }

            if (len >= 32)
            {
                __m256i acc = zero;
                do
                {
                    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(v, thresh));
                    p += 32;
                    len -= 32;
                } while (len >= 32);
                __m256i sad = _mm256_sad_epu8(acc, zero);
                __m128i lo = _mm256_castsi256_si128(sad);
                __m128i hi = _mm256_extracti128_si256(sad, 1);
                __m128i sum = _mm_add_epi32(lo, hi);
                sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
                dist += static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
            }
        }

        if (len >= 16)
        {
            const __m128i thresh128 = _mm_set1_epi8(continuation_max);
            const __m128i zero128 = _mm_setzero_si128();
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            __m128i acc = _mm_sub_epi8(zero128, _mm_cmpgt_epi8(v, thresh128));
            __m128i sad = _mm_sad_epu8(acc, zero128);
            sad = _mm_add_epi32(sad, _mm_srli_si128(sad, 8));
            dist += static_cast<uint32_t>(_mm_cvtsi128_si32(sad));
            p += 16;
            len -= 16;
        }
    }
#elif defined(__SSE2__)
    if (len >= 16)
    {
        const __m128i thresh = _mm_set1_epi8(continuation_max);
        const __m128i zero = _mm_setzero_si128();

        while (len >= 64)
        {
            // 4 vectors per iteration add <= 4 per uint8 lane; 63 * 4 = 252 <= 255.
            size_t iters = len / 64;
            if (iters > 63)
                iters = 63;

            __m128i acc = zero;
            for (size_t i = 0; i < iters; ++i)
            {
                __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
                __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
                __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48));
                __m128i s0 = _mm_add_epi8(_mm_cmpgt_epi8(v0, thresh),
                                          _mm_cmpgt_epi8(v1, thresh));
                __m128i s1 = _mm_add_epi8(_mm_cmpgt_epi8(v2, thresh),
                                          _mm_cmpgt_epi8(v3, thresh));
                acc = _mm_sub_epi8(acc, _mm_add_epi8(s0, s1));
                p += 64;
            }
            __m128i sad = _mm_sad_epu8(acc, zero);
            sad = _mm_add_epi32(sad, _mm_srli_si128(sad, 8));
            dist += static_cast<uint32_t>(_mm_cvtsi128_si32(sad));
            len -= iters * 64;
        }

        if (len >= 16)
        {
            __m128i acc = zero;
            do
            {
                __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                acc = _mm_sub_epi8(acc, _mm_cmpgt_epi8(v, thresh));
                p += 16;
                len -= 16;
            } while (len >= 16);
            __m128i sad = _mm_sad_epu8(acc, zero);
            sad = _mm_add_epi32(sad, _mm_srli_si128(sad, 8));
            dist += static_cast<uint32_t>(_mm_cvtsi128_si32(sad));
        }
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    if (len >= 16)
    {
        const int8x16_t thresh = vdupq_n_s8(continuation_max);

        while (len >= 64)
        {
            // 4 vectors per iteration add <= 4 per uint8 lane; 63 * 4 = 252 <= 255.
            size_t iters = len / 64;
            if (iters > 63)
                iters = 63;

            uint8x16_t acc = vdupq_n_u8(0);
            for (size_t i = 0; i < iters; ++i)
            {
                int8x16_t v0 = vld1q_s8(reinterpret_cast<const int8_t*>(p));
                int8x16_t v1 = vld1q_s8(reinterpret_cast<const int8_t*>(p + 16));
                int8x16_t v2 = vld1q_s8(reinterpret_cast<const int8_t*>(p + 32));
                int8x16_t v3 = vld1q_s8(reinterpret_cast<const int8_t*>(p + 48));
                uint8x16_t s0 = vaddq_u8(vcgtq_s8(v0, thresh), vcgtq_s8(v1, thresh));
                uint8x16_t s1 = vaddq_u8(vcgtq_s8(v2, thresh), vcgtq_s8(v3, thresh));
                acc = vsubq_u8(acc, vaddq_u8(s0, s1));
                p += 64;
            }
            dist += vaddlvq_u8(acc);
            len -= iters * 64;
        }

        if (len >= 16)
        {
            uint8x16_t acc = vdupq_n_u8(0);
            do
            {
                int8x16_t v = vld1q_s8(reinterpret_cast<const int8_t*>(p));
                acc = vsubq_u8(acc, vcgtq_s8(v, thresh));
                p += 16;
                len -= 16;
            } while (len >= 16);
            dist += vaddlvq_u8(acc);
        }
    }
#else
    if (len >= 8)
    {
        const size_t swar_bytes = len & ~size_t(7);
        size_t rem = swar_bytes;
        size_t cont = 0;
        while (rem >= 8)
        {
            // Sum of 8 byte-lanes in acc is <= chunks * 8; 31 * 8 = 248 <= 255
            // so the horizontal byte-sum multiply never overflows bit 63.
            size_t chunks = rem / 8;
            if (chunks > 31)
                chunks = 31;

            uint64_t acc = 0;
            for (size_t i = 0; i < chunks; ++i)
            {
                acc += continuation_flags_u64(p);
                p += 8;
            }
            cont += static_cast<size_t>((acc * byte_sum_mult) >> 56);
            rem -= chunks * 8;
        }
        dist += swar_bytes - cont;
        len -= swar_bytes;
    }
#endif

#if defined(__AVX2__) || defined(__SSE2__) || (defined(__ARM_NEON) && defined(__aarch64__))
    if (len >= 8)
    {
        uint64_t flags = continuation_flags_u64(p);
        dist += 8 - static_cast<size_t>((flags * byte_sum_mult) >> 56);
        p += 8;
        len -= 8;
    }
#endif

    while (len--)
        dist += static_cast<int8_t>(*p++) > continuation_max;

    return CharCount{static_cast<int>(dist)};
}

} // namespace Kakoune::utf8::detail
