#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Input must end on a complete UTF-8 character. Keep the first occurrence of
// a periodic suffix, including when the latest token ends mid-repetition.
// Return the period in code points, or zero when the text is unchanged.
inline int asr_stop_repetition(std::string & text) {
    if (text.size() < 17) {
        return 0;
    }

    constexpr char marker[] = "<asr_text>";
    const size_t tag = text.find(marker);
    const size_t begin = tag == std::string::npos ? 0 : tag + sizeof(marker) - 1;
    std::vector<size_t> offsets;
    for (size_t i = begin; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xc0) != 0x80) {
            offsets.push_back(i);
        }
    }
    const size_t n = offsets.size();
    offsets.push_back(text.size());
    for (size_t period = 1; period <= 16 && 5 * period <= n; ++period) {
        size_t keep = n;
        while (keep > period) {
            const size_t a = keep - 1;
            const size_t b = a - period;
            if (text.compare(offsets[a], offsets[a+1] - offsets[a],
                             text, offsets[b], offsets[b+1] - offsets[b]) != 0) {
                break;
            }
            --keep;
        }
        // Require five copies AND at least 16 redundant code points.
        if (n - keep >= 4 * period && n - keep >= 16) {
            text.resize(offsets[keep]);
            return static_cast<int>(period);
        }
    }
    return 0;
}
