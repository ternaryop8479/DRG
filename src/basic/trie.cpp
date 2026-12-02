/**
 * @file trie.cpp
 * @brief SetTrie显式实例化
 * @author ternaryop8479
 * @date 2026-11-30
 */

#include "drg/basic/trie.h"

namespace drg {

template class SetTrie<u32, f32>;
template class SetTrie<u32, f64>;
template class SetTrie<u64, f64>;

} // namespace drg
