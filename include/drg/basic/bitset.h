/**
 * @file bitset.h
 * @brief 位图数据结构声明
 * @author ternaryop8479
 */

#ifndef DRG_INCLUDE_BASIC_BITSET_H
#define DRG_INCLUDE_BASIC_BITSET_H

#include "drg/basic/types.h"
#include <algorithm>
#include <cassert>
#include <vector>

namespace drg {

/**
 * @brief 可变长bit集，同std::bitset
 * @note 对于长度为0的BitSet，除n_bits()外的所有调用均不保证正确性或可执行
 */
class BitSet {
public:
	BitSet();
	explicit BitSet(u32 n); ///< 初始化一个拥有n个bit且全部为0的BitSet

	u32 n_bits() const; ///< 获取bit数

	void set(u32 i); ///< 将指定位置的bit置换为1
	void unset(u32 i); ///< 将指定位置的bit置换为0
	bool test(u32 i) const; ///< 获取指定位置的bit状态
	u32 next(u32 i) const; ///< 获取从i开始，下一个1的位置

	void clear(); ///< 将BitSet覆写为0
	u32 count() const; ///< 获取BitSet中1的个数
	bool empty() const; ///< 查询BitSet是否全部为0

	u64 hash() const; ///< 获取BitSet的哈希值

	u32 and_count(const BitSet &bitset) const; ///< 获取两个BitSet的交集中1的个数
	bool and_count_ge(const BitSet &bitset, u32 threshold) const; ///< 判断两个BitSet交集中1的个数是否超过阈值

	BitSet operator&(const BitSet &b) const; ///< 获取两个BitSet的交集(按位AND)
	BitSet &operator&=(const BitSet &b); ///< 就地构造交集

private:
	std::vector<u64> bits_;
	u32 n_bits_;
};

// 内联函数实现

inline BitSet::BitSet()
	: n_bits_(0) {
}

inline BitSet::BitSet(u32 n)
	: bits_((n + 63) / 64, 0), n_bits_(n) {
	assert(n + 63u >= 63u);
}

inline u32 BitSet::n_bits() const {
	return n_bits_;
}

inline void BitSet::set(u32 i) {
	assert(i < n_bits_);
	bits_[i >> 6] |= 1ULL << (i & 63);
}

inline void BitSet::unset(u32 i) {
	assert(i < n_bits_);
	bits_[i >> 6] &= ~(1ULL << (i & 63));
}

inline bool BitSet::test(u32 i) const {
	assert(i < n_bits_);
	return (bits_[i >> 6] >> (i & 63)) & 1ULL;
}

inline u32 BitSet::next(u32 i) const {
	if (i >= n_bits_) {
		return INVALID_NUM;
	}
	u32 wi = i >> 6;
	u64 w = bits_[wi] & (~0ULL << (i & 63));
	while (wi < bits_.size()) {
		if (w) {
			return wi * 64 + __builtin_ctzll(w);
		}
		if (++wi >= bits_.size()) {
			return INVALID_NUM;
		}
		w = bits_[wi];
	}
	return INVALID_NUM;
}

inline void BitSet::clear() {
	std::fill(bits_.begin(), bits_.end(), 0ULL);
}

inline u32 BitSet::count() const {
	u32 result = 0;
	for (u64 bit : bits_) {
		result += (u32)__builtin_popcountll(bit);
	}
	return result;
}

inline bool BitSet::empty() const {
	for (u64 bit : bits_) {
		if (bit) {
			return false;
		}
	}
	return true;
}

inline u32 BitSet::and_count(const BitSet &b) const {
	assert(b.n_bits_ == n_bits_);
	u32 result = 0;
	for (u32 i = 0; i < bits_.size(); ++i) {
		result += (u32)__builtin_popcountll(bits_[i] & b.bits_[i]);
	}
	return result;
}

inline bool BitSet::and_count_ge(const BitSet &b, u32 threshold) const {
	assert(b.n_bits_ == n_bits_);
	u32 n = 0;
	for (u32 i = 0; i < bits_.size(); ++i) {
		n += (u32)__builtin_popcountll(bits_[i] & b.bits_[i]);
		if (n >= threshold) {
			return true;
		}
	}
	return false;
}

inline BitSet BitSet::operator&(const BitSet &b) const {
	assert(b.n_bits_ == n_bits_);
	BitSet r(n_bits_);
	for (u32 i = 0; i < bits_.size(); ++i) {
		r.bits_[i] = bits_[i] & b.bits_[i];
	}
	return r;
}

inline BitSet &BitSet::operator&=(const BitSet &b) {
	assert(b.n_bits_ == n_bits_);
	for (u32 i = 0; i < bits_.size(); ++i) {
		bits_[i] &= b.bits_[i];
	}
	return *this;
}

} // namespace drg

#endif // DRG_INCLUDE_BASIC_BITSET_H
