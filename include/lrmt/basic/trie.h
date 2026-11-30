/**
 * @file trie.h
 * @brief 加权子集Trie树
 * @author ternaryop8479
 * @date 2026-11-30
 */

#ifndef LRMT_INCLUDE_BASIC_TRIE_H
#define LRMT_INCLUDE_BASIC_TRIE_H

#include "lrmt/basic/serialize.h"
#include "lrmt/basic/types.h"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace lrmt {

const std::string LRMT_SETTRIE_MAGIC = "LRMT_SETTRIE_MGC_A"; ///< SetTrie序列化魔数(A依旧代表第A版设计)

// 序列化用的一些封装以及表头
namespace trie_serializing {

	template <typename T>
	inline void append_elem(std::string &s, T v) {
		if constexpr (std::is_same_v<T, u16>) {
			append_u16(s, v);
		} else if constexpr (std::is_same_v<T, u32>) {
			append_u32(s, v);
		} else if constexpr (std::is_same_v<T, u64>) {
			append_u64(s, v);
		} else if constexpr (std::is_same_v<T, f32>) {
			append_f32(s, v);
		} else if constexpr (std::is_same_v<T, f64>) {
			append_f64(s, v);
		} else {
			static_assert(sizeof(T) == 0, "Unsupported element type for SetTrie serialization");
		}
	}

	template <typename T>
	inline T read_elem(const char *p) {
		if constexpr (std::is_same_v<T, u16>) {
			return read_u16(p);
		} else if constexpr (std::is_same_v<T, u32>) {
			return read_u32(p);
		} else if constexpr (std::is_same_v<T, u64>) {
			return read_u64(p);
		} else if constexpr (std::is_same_v<T, f32>) {
			return read_f32(p);
		} else if constexpr (std::is_same_v<T, f64>) {
			return read_f64(p);
		} else {
			static_assert(sizeof(T) == 0, "Unsupported element type for SetTrie deserialization");
		}
	}

	// 序列化用的表头结构
	struct __attribute__((packed)) Serialized {
		u32 num_nodes; ///< nodes_的元素数
		u32 num_edges; ///< edge_key_/edge_child_的元素数
		u32 num_entries; ///< values_的元素数
		u32 key_size; ///< sizeof(KeyT) (用来在反序列化时校验模板参数)
		u32 weight_size; ///< sizeof(WeightT) (用来在反序列化时校验模板参数)
	};
	static_assert(sizeof(Serialized) == 20, "Unknown serializing format");
	static_assert(offsetof(Serialized, key_size) == 12, "Unknown serializing layout");

} // namespace trie_serializing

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

	/**
	 * @brief 序列化当前SetTrie
	 * @return 序列化后按字节存储的字符串
	 */
	std::string serialize() const;

	/**
	 * @brief 反序列化SetTrie
	 * @param[in] s serialize()序列化后的字符串
	 * @return 反序列化后的SetTrie，若格式有误则返回空SetTrie
	 */
	static SetTrie from_serialized(const std::string &s);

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

template <typename KeyT, typename WeightT>
std::string SetTrie<KeyT, WeightT>::serialize() const {
	const u64 MAGIC_LENGTH = (u64)LRMT_SETTRIE_MAGIC.size();
	const u64 nodes_count = (u64)nodes_.size();
	const u64 edges_count = (u64)edge_key_.size();
	const u64 entries_count = (u64)values_.size();

	std::string s;
	s.reserve(MAGIC_LENGTH + sizeof(trie_serializing::Serialized)
		+ nodes_count * 12
		+ edges_count * sizeof(KeyT)
		+ edges_count * 4
		+ entries_count * sizeof(WeightT));

	s.append(LRMT_SETTRIE_MAGIC);

	// 表头
	append_u32(s, (u32)nodes_count);
	append_u32(s, (u32)edges_count);
	append_u32(s, (u32)entries_count);
	append_u32(s, (u32)sizeof(KeyT));
	append_u32(s, (u32)sizeof(WeightT));

	// nodes_
	for (const Node &n : nodes_) {
		append_u32(s, n.edge_begin);
		append_u32(s, n.edge_end);
		append_u32(s, n.terminal_idx);
	}

	// edge_key_
	for (KeyT k : edge_key_) {
		trie_serializing::append_elem(s, k);
	}

	// edge_child_
	for (u32 c : edge_child_) {
		append_u32(s, c);
	}

	// values_
	for (WeightT w : values_) {
		trie_serializing::append_elem(s, w);
	}

	return s;
}

template <typename KeyT, typename WeightT>
SetTrie<KeyT, WeightT> SetTrie<KeyT, WeightT>::from_serialized(const std::string &s) {
	SetTrie out;

	const u64 MAGIC_LENGTH = (u64)LRMT_SETTRIE_MAGIC.size();
	const u64 total = (u64)s.size();

	// check magic
	if (total < (MAGIC_LENGTH + sizeof(trie_serializing::Serialized)) || std::memcmp(s.data(), LRMT_SETTRIE_MAGIC.data(), MAGIC_LENGTH) != 0) {
		return out;
	}

	// 读表头
	const char *header = s.data() + MAGIC_LENGTH;
	const u32 num_nodes = read_u32(header + 0);
	const u32 num_edges = read_u32(header + 4);
	const u32 num_entries = read_u32(header + 8);
	const u32 key_size = read_u32(header + 12);
	const u32 weight_size = read_u32(header + 16);

	// check模板参数类型
	if (key_size != (u32)sizeof(KeyT)) {
		return out;
	}
	if (weight_size != (u32)sizeof(WeightT)) {
		return out;
	}

	// 校验总长度
	const u64 expected = MAGIC_LENGTH + sizeof(trie_serializing::Serialized)
		+ (u64)num_nodes * 12
		+ (u64)num_edges * key_size
		+ (u64)num_edges * 4
		+ (u64)num_entries * weight_size;
	if (total != expected) {
		return out;
	}

	const char *p = header + sizeof(trie_serializing::Serialized); ///< 起始指针

	// nodes_
	out.nodes_.resize(num_nodes);
	for (u32 i = 0; i < num_nodes; ++i) {
		const char *q = p + (u64)i * 12;
		out.nodes_[i].edge_begin = read_u32(q + 0);
		out.nodes_[i].edge_end = read_u32(q + 4);
		out.nodes_[i].terminal_idx = read_u32(q + 8);
	}
	p += (u64)num_nodes * 12;

	// edge_key_
	out.edge_key_.resize(num_edges);
	for (u32 i = 0; i < num_edges; ++i) {
		out.edge_key_[i] = trie_serializing::read_elem<KeyT>(p + (u64)i * key_size);
	}
	p += (u64)num_edges * key_size;

	// edge_child_
	out.edge_child_.resize(num_edges);
	for (u32 i = 0; i < num_edges; ++i) {
		out.edge_child_[i] = read_u32(p + (u64)i * 4);
	}
	p += (u64)num_edges * 4;

	// values_
	out.values_.resize(num_entries);
	for (u32 i = 0; i < num_entries; ++i) {
		out.values_[i] = trie_serializing::read_elem<WeightT>(p + (u64)i * weight_size);
	}

	return out;
}

} // namespace lrmt

#endif // LRMT_INCLUDE_BASIC_TRIE_H
