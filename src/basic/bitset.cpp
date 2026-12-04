/**
 * @file bitset.cpp
 * @brief 位图数据结构实现
 * @author ternaryop8479
 */

#include "drg/basic/bitset.h"
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace drg {

u64 BitSet::hash() const {
	return XXH3_64bits(bits_.data(), bits_.size() * sizeof(u64));
}

}
