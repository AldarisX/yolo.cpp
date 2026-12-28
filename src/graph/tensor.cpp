#include "yolo/tensor.h"
#include "core/base.h"

namespace yolo {

std::string TensorDesc::str() const { return strfmt("[%d,%d,%d,%d]", n, c, h, w); }

}  // namespace yolo
