/**
 * @file types.h
 * @brief 基础类型及常量封装
 * @author ternaryop8479
 * @date 2026-09-26
 */

#ifndef LRMT_INCLUDE_BASIC_TYPES_H
#define LRMT_INCLUDE_BASIC_TYPES_H

namespace lrmt {

// 基础类型
typedef signed char i8;
typedef unsigned char u8;
typedef signed short i16;
typedef unsigned short u16;
typedef signed int i32;
typedef unsigned int u32;
typedef signed long long i64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef long double f128;
typedef u64 szt;

// 数值常量
constexpr f32 EPSILON32 = 1e-6f;
constexpr f64 EPSILON64 = 1e-16;
constexpr f128 EPSILON128 = 1e-18l;
constexpr u32 INVALID_NUM = ~0u;
constexpr u64 INVALID_NUM64 = ~0ull;

} // namespace lrmt

#endif // LRMT_INCLUDE_BASIC_TYPES_H
