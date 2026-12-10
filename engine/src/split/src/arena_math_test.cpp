#include "arena_math.hpp"
#include <cstdio>
#include <stdexcept>
#include <initializer_list>
int main() {
    try {
        const size_t mib=1ull<<20;
        struct Case { int pages;size_t offset;int expected; };
        for(const Case& c: {Case{31,32*mib,0},Case{32,32*mib,0},Case{33,32*mib,1},
                           Case{2047,32*mib,1008},Case{2048,32*mib,1008},Case{2049,32*mib,1009},
                           Case{2079,32*mib,1024},Case{2080,32*mib,1024},Case{2081,32*mib,1025},
                           Case{4095,32*mib,2032},Case{4096,32*mib,2032},Case{5000,4128*mib,436}}) {
            const int actual=fnx::arena_slots_for_pages(c.pages,mib,c.offset,2*mib);
            if(actual!=c.expected) {
                std::fprintf(stderr,"FAIL pages=%d offset=%zu expected=%d actual=%d sizeof(long)=%zu\n",c.pages,c.offset,c.expected,actual,sizeof(long));
                return 1;
            }
        }
        std::puts("arena byte arithmetic across 2 GiB and 4 GiB: PASS");return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what());return 1; }
}
