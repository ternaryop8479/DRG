/**
 * @file trie.h
 * @brief 加权子集Trie树
 * @author ternaryop8479
 * @date 2026-11-30
 */

#ifndef LRMT_INCLUDE_BASIC_TRIE_H
#define LRMT_INCLUDE_BASIC_TRIE_H

#include "lrmt/basic/types.h"
#include <algorithm>
#include <vector>

namespace lrmt {

/**
 * @brief 加权子集Trie树(给定若干个集合和一个全集，求是该全集子集的集合权重和)
 * @tparam KeyT 集合元素(Trie键)类型(e.g. u16/u32/u64)
 * @tparam WeightT 集合权重(Trie值)类型(e.g. f32/f64)
 */
template <typename KeyT, typename WeightT>
class SetTrie {
public:
	SetTrie() = default;

	/**
	 * @brief 从根据若干个集合和每个集合的权重构建Trie
	 * @param[in] sets 若干个集合，每个std::vector<KeyT>代表一个集合
	 * @param[in] weights 每个集合的权重
	 */
	void build(const std::vector<std::vector<KeyT>> &sets, const std::vector<WeightT> &weights);

	/**
	 * @brief 查询所有在全集中匹配的子集的条目权重之和
	 * @param[in] sorted_set 按键升序排序后的全集
	 * @return 全集所有匹配子集权重之和
	 */
	WeightT query(const KeyT *sorted_set, u32 n) const;

	u32 num_nodes() const { ///< 获取Trie节点数
		return (u32)nodes_.size();
	}
	u32 num_edges() const { ///< 获取Trie边数
		return (u32)edge_key_.size();
	}
	u32 num_entries() const { ///< 获取Trie中集合的数量
		return (u32)values_.size();
	}

private:
	struct Node {
		u32 edge_begin = 0; ///< 出边起点
		u32 edge_end = 0; ///< 出边结束位置(不含)
		u32 terminal_idx = INVALID_NUM; ///< 若当前节点是集合的尾元素，则terminal_idx为该集合的权重在values_中的下标；否则为INVALID_NUM
	};

	std::vector<Node> nodes_; ///< Trie节点表，root = nodes_[0]
	std::vector<KeyT> edge_key_; ///< 出边的key(每节点内部升序)
	std::vector<u32> edge_child_; ///< 出边目标节点
	std::vector<WeightT> values_; ///< 集合权重

	/**
	 * @brief 获取以node为根的子树中，所有key均在q[start..n)中的集合的权值和
	 * @param[in] node 当前Trie节点
	 * @param[in] start q中下一个可匹配位置
	 * @param[in] q 目标全集中元素按升序排列后的数组
	 * @param[in] n q的长度
	 * @param[in,out] acc 上述权重和(累加到acc)
	 */
	void dfs_weight_sum(u32 node, u32 start, const KeyT *q, u32 n, WeightT &acc) const;
};

// Implement

template <typename KeyT, typename WeightT>
void SetTrie<KeyT, WeightT>::build(const std::vector<std::vector<KeyT>> &sets, const std::vector<WeightT> &weights) {
	if (sets.size() != weights.size()) {
		nodes_.clear();
		edge_key_.clear();
		edge_child_.clear();
		values_.clear();
		return;
	}

	// 对所有集合的数组进行排序去重，相同key序列则合并权重
	struct Entry {
		std::vector<KeyT> keys;
		WeightT weight;
	};
	std::vector<Entry> entries;
	entries.reserve(sets.size());
	for (u32 i = 0; i < (u32)sets.size(); ++i) {
		std::vector<KeyT> sorted = sets[i];
		std::sort(sorted.begin(), sorted.end());
		sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
		entries.push_back({ std::move(sorted), weights[i] });
	}
	std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
		return a.keys < b.keys;
	});

	nodes_.clear();
	edge_key_.clear();
	edge_child_.clear();
	values_.clear();
	nodes_.emplace_back();

	// 模拟栈进行构建
	struct Frame {
		u32 node;
		u32 begin, end;
		u32 depth;
	};
	std::vector<Frame> stack;
	stack.push_back({ 0, 0, (u32)entries.size(), 0 });
	while (!stack.empty()) {
		Frame f = stack.back();
		stack.pop_back();
		if (f.begin >= f.end) {
			continue;
		}

		// 按当前深度的key分组
		std::vector<KeyT> child_keys;
		std::vector<std::pair<u32, u32>> child_ranges;
		u32 i = f.begin;
		while (i < f.end) {
			if (entries[i].keys.size() == f.depth) { // 遍历到终点，于是设置terminal_idx和集合权重
				u32 vidx = nodes_[f.node].terminal_idx;
				if (vidx == INVALID_NUM) {
					vidx = (u32)values_.size();
					values_.push_back(entries[i].weight);
					nodes_[f.node].terminal_idx = vidx;
				} else {
					values_[vidx] += entries[i].weight;
				}

				++i;
				continue;
			}

			KeyT k = entries[i].keys[f.depth];
			u32 j = i;
			while (j < f.end && entries[j].keys.size() > f.depth && entries[j].keys[f.depth] == k) {
				++j;
			}

			child_keys.push_back(k);
			child_ranges.emplace_back(i, j);
			i = j;
		}
		if (child_keys.empty()) {
			continue;
		}

		// 写入节点&边
		const u32 n_child = (u32)child_keys.size();
		const u32 child_begin = (u32)nodes_.size();
		const u32 edge_begin = (u32)edge_key_.size();
		nodes_.resize(child_begin + n_child);
		edge_key_.resize(edge_begin + n_child);
		edge_child_.resize(edge_begin + n_child);
		nodes_[f.node].edge_begin = edge_begin;
		nodes_[f.node].edge_end = edge_begin + n_child;

		for (u32 ci = 0; ci < n_child; ++ci) {
			u32 child = child_begin + ci;
			edge_key_[edge_begin + ci] = child_keys[ci];
			edge_child_[edge_begin + ci] = child;
			stack.push_back({ child, child_ranges[ci].first, child_ranges[ci].second, f.depth + 1 });
		}
	}
}

template <typename KeyT, typename WeightT>
void SetTrie<KeyT, WeightT>::dfs_weight_sum(u32 node, u32 start, const KeyT *q, u32 n, WeightT &acc) const {
	const Node &nd = nodes_[node];
	if (nd.terminal_idx != INVALID_NUM) { // 匹配完一个完整集合
		acc += values_[nd.terminal_idx];
	}
	u32 deg = nd.edge_end - nd.edge_begin;
	const u32 remain = n - start;
	if (deg == 0 || remain == 0) {
		return;
	}

	if (deg <= remain) { ///< 出边少则遍历出边并在q中二分
		for (u32 e = nd.edge_begin; e < nd.edge_end; ++e) {
			const KeyT k = edge_key_[e];
			const KeyT *it = std::lower_bound(q + start, q + n, k);
			if (it != q + n && *it == k) {
				u32 child = edge_child_[e];
				dfs_weight_sum(child, (u32)(it - q) + 1, q, n, acc);
			}
		}
	} else { ///< 出边多则遍历Q并在出边中二分
		const KeyT *eb = edge_key_.data() + nd.edge_begin;
		const KeyT *ee = edge_key_.data() + nd.edge_end;

		for (u32 j = start; j < n; ++j) {
			const KeyT k = q[j];
			const KeyT *it = std::lower_bound(eb, ee, k);
			if (it != ee && *it == k) {
				u32 child = edge_child_[(u32)(it - edge_key_.data())];
				dfs_weight_sum(child, j + 1, q, n, acc);
			}
		}
	}
}

template <typename KeyT, typename WeightT>
WeightT SetTrie<KeyT, WeightT>::query(const KeyT *sorted_set, u32 n) const {
	WeightT acc = WeightT(0);
	dfs_weight_sum(0, 0, sorted_set, n, acc);
	return acc;
}

} // namespace lrmt

#endif // LRMT_INCLUDE_BASIC_TRIE_H
