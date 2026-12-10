#pragma once
#include <cstddef>
#include <climits>
#include <limits>
#include <stdexcept>
namespace fnx {
inline int arena_slots_for_pages(int pages,size_t page_bytes,size_t offset,size_t slot_bytes) {
    // Windows is LLP64: long wraps at 2 GiB even in a 64-bit build. A wrapped
    // count can refill live K/V pages with experts, corrupting long requests.
    if(pages<0 || !page_bytes || !slot_bytes)throw std::invalid_argument("arena: invalid byte geometry");
    if((size_t)pages>std::numeric_limits<size_t>::max()/page_bytes)throw std::overflow_error("arena: page bytes overflow");
    const size_t bytes=(size_t)pages*page_bytes;
    if(bytes<=offset)return 0;
    const size_t need=bytes-offset;
    const size_t slots=need/slot_bytes+(need%slot_bytes!=0);
    if(slots>(size_t)INT_MAX)throw std::overflow_error("arena: slot count overflow");
    return (int)slots;
}
}
