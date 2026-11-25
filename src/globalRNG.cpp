#include "globalRNG.hpp"

GA_NAMESPACE_BEGIN

globalRNG_t globalRNG;

u32 randomBits(u32 n) {
    if (n == 0)
        return 0;
    return static_cast<u32>(globalRNG()) >> (32 - n);
}

bool randomBool() {
    return randomBits(1);
}

u8 randomU8() {
    return static_cast<u8>(randomBits(8));
}

u32 randomU32() {
    return globalRNG();
}

u32 randomU32(u32 max) {
    return std::uniform_int_distribution<u32>(0, max)(globalRNG);
}

i32 randomI32(i32 min, i32 max) {
    return std::uniform_int_distribution<i32>(min, max)(globalRNG);
}

u64 randomU64() {
    u64 high = globalRNG();
    u64 low = globalRNG();
    return (high << 32) | low;
}

u64 randomU64(u64 max) {
    return std::uniform_int_distribution<u64>(0, max)(globalRNG);
}

i64 randomI64(i64 min, i64 max) {
    return std::uniform_int_distribution<i64>(min, max)(globalRNG);
}

f32 randomF32(f32 max) {
    return randomF32(0, max);
}

f32 randomF32(f32 min, f32 max) {
    return std::uniform_real_distribution<f32>(min, max)(globalRNG);
}

f64 randomF64(f64 max) {
    return randomF64(0, max);
}

f64 randomF64(f64 min, f64 max) {
    return std::uniform_real_distribution<f64>(min, max)(globalRNG);
}

GA_NAMESPACE_END
