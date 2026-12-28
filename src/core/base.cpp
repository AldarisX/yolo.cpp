// base.cpp - small shared helpers (strfmt)
#include "core/base.h"

#include <cstdarg>

namespace yolo {

std::string strfmt(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

}  // namespace yolo
