#include "tensor_convert.hpp"

namespace fnx {

void moe_reference_decode_row(uint32_t type, const uint8_t* row, int cols, float* values) {
    conv::dequantize(type, row, cols, values);
}

}  // namespace fnx
