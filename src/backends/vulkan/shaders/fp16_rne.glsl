// fp16_rne.glsl - round fp16 write-backs to nearest-even.
//
// Some Vulkan implementations convert float -> half with round-toward-zero when
// the SPIR-V OpFConvert has no explicit FPRoundingMode (AMD RX 6800 XT observed),
// while others use round-to-nearest-even (Intel Arc A380). The reference paths
// (host fp32_to_fp16, HIP __float2half) use RNE.
//
// Preferred path (hardware): when the device exposes shaderRoundingModeRTEFloat16,
// the host patches final half-store conversions with FPRoundingMode RTE. This asks
// only the store conversions to use hardware RNE, rather than globally changing the
// rounding mode of every fp16 operation (global ExecutionMode RoundingModeRTE 16 is
// dramatically slower on RDNA2). In that case YOLO_FP16_NATIVE_RNE is specialized
// true and the helper functions below fold to identity.
//
// Fallback path: for devices without the RTE capability a startup probe checks the
// native conversion; native-RNE drivers again fold the helpers, while RTZ drivers
// use the compensating fast path below for final stores. f16_rne_exact provides
// exact RNE for intermediate round-trips (residual fusion, scale constants) that
// cannot carry a store-only decoration.
#ifndef YOLO_FP16_RNE_GLSL
#define YOLO_FP16_RNE_GLSL

layout(constant_id = 0) const bool YOLO_FP16_NATIVE_RNE = false;

float f16_rne(float v) {
    if (YOLO_FP16_NATIVE_RNE) return v;
    const uint x = floatBitsToUint(v);
    const uint ax = x & 0x7fffffffu;
    if (ax >= 0x38800000u && ax < 0x7f800000u) {
        const uint delta = 0x0fffu + ((ax >> 13) & 1u);
        const uint y = x + delta;
        if (ax + delta >= 0x47800000u)
            return ((y & 0x80000000u) != 0u) ? uintBitsToFloat(0xff800000u) : uintBitsToFloat(0x7f800000u);
        return uintBitsToFloat(y);
    }
    return v;
}

vec4 f16_rne4(vec4 v) {
    if (YOLO_FP16_NATIVE_RNE) return v;
    const uvec4 x = floatBitsToUint(v);
    const uvec4 ax = x & 0x7fffffffu;
    uvec4 delta = 0x0fffu + ((ax >> 13) & 1u);
    delta = mix(uvec4(0u), delta, greaterThanEqual(ax, uvec4(0x38800000u)));
    uvec4 y = x + delta;
    if (any(greaterThanEqual(ax + delta, uvec4(0x47800000u)))) {
        for (int i = 0; i < 4; i++)
            if (ax[i] >= 0x7f800000u)
                y[i] = x[i];  // NaN / Inf: leave the native conversion untouched
            else if (ax[i] + delta[i] >= 0x47800000u)
                y[i] = (x[i] & 0x80000000u) | 0x7f800000u;
    }
    return uintBitsToFloat(y);
}

// Exact IEEE binary16 RNE returning a float that is exactly representable as half.
// Used for intermediate round-trips that cannot carry an FPRoundingMode decoration
// (residual fusion) and therefore must not depend on the driver's default rounding.
float f16_rne_exact(float v) {
    const uint x = floatBitsToUint(v);
    const uint sign = x & 0x80000000u;
    const uint exp = (x >> 23) & 0xffu;
    const uint mant = x & 0x007fffffu;
    if (exp == 0xffu)
        return mant != 0u ? uintBitsToFloat(sign | 0x7fc00000u) : v;
    const int e = int(exp) - 127;
    if (e > 15) return uintBitsToFloat(sign | 0x7f800000u);
    if (e >= -14) {
        uint mh = mant >> 13;
        const uint rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mh & 1u) != 0u)) mh++;
        uint he = uint(e + 15) + (mh >> 10);
        mh &= 0x3ffu;
        if (he >= 31u) return uintBitsToFloat(sign | 0x7f800000u);
        return uintBitsToFloat(sign | ((he + 112u) << 23) | (mh << 13));
    }
    if (e >= -25) {
        const uint mm = mant | 0x00800000u;
        const uint shift = uint(-1 - e);
        uint h = mm >> shift;
        const uint rem = mm & ((1u << shift) - 1u);
        const uint halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u) != 0u)) h++;
        const float value = float(h) * 5.9604644775390625e-08;
        return sign != 0u ? -value : value;
    }
    return uintBitsToFloat(sign);
}

#endif
