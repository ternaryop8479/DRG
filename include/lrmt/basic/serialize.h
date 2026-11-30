/**
 * @file serialize.h
 * @brief 序列化用的一些接口
 * @author ternaryop8479
 * @date 2026-11-30
 */

#ifndef LRMT_INCLUDE_BASIC_SERIALIZE_H
#define LRMT_INCLUDE_BASIC_SERIALIZE_H

#include "lrmt/basic/types.h"
#include <cstring>
#include <string>

namespace lrmt {

// 不支持非GCC系编译器(你说是叭 MSVC小姐（）)
#if !defined(__GNUC__)
#error "LRMT only supports GCC series toolchains."
#endif

// 大小端序常量
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
constexpr bool IS_LITTLE_ENDIAN = true;
#elif defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
constexpr bool IS_LITTLE_ENDIAN = false;
#else
#error "__BYTE_ORDER__ not defined"
#endif

// 大小端序转换
inline u16 to_le16(u16 k) {
	return IS_LITTLE_ENDIAN ? k : __builtin_bswap16(k);
}
inline u32 to_le32(u32 k) {
	return IS_LITTLE_ENDIAN ? k : __builtin_bswap32(k);
}
inline u64 to_le64(u64 k) {
	return IS_LITTLE_ENDIAN ? k : __builtin_bswap64(k);
}

// 序列化过程中的字段读写
inline void append_u16(std::string &s, u16 k) {
	k = to_le16(k);
	s.append(reinterpret_cast<const char *>(&k), 2);
}
inline void append_u32(std::string &s, u32 k) {
	k = to_le32(k);
	s.append(reinterpret_cast<const char *>(&k), 4);
}
inline void append_u64(std::string &s, u64 k) {
	k = to_le64(k);
	s.append(reinterpret_cast<const char *>(&k), 8);
}
inline void append_f32(std::string &s, f32 k) {
	static_assert(sizeof(f32) == 4, "f32 must be 4 bytes.");
	u32 bits;
	std::memcpy(&bits, &k, 4); // 浮点数需要用memcpy拷裸内存成u32处理
	append_u32(s, bits);
}
inline void append_f64(std::string &s, f64 k) {
	static_assert(sizeof(f64) == 8, "f64 must be 8 bytes.");
	u64 bits;
	std::memcpy(&bits, &k, 8);
	append_u64(s, bits);
}
inline u16 read_u16(const char *p) {
	u16 k;
	std::memcpy(&k, p, 2);
	return to_le16(k);
}
inline u32 read_u32(const char *p) {
	u32 k;
	std::memcpy(&k, p, 4);
	return to_le32(k);
}
inline u64 read_u64(const char *p) {
	u64 k;
	std::memcpy(&k, p, 8);
	return to_le64(k);
}
inline f32 read_f32(const char *p) {
	u32 bits = read_u32(p);
	f32 k;
	std::memcpy(&k, &bits, 4);
	return k;
}
inline f64 read_f64(const char *p) {
	u64 bits = read_u64(p);
	f64 k;
	std::memcpy(&k, &bits, 8);
	return k;
}

} // namespace lrmt

#endif // LRMT_INCLUDE_BASIC_SERIALIZE_H
