/**
 * @file model.cpp
 * @brief 模型(用来推理&持久化存储)实现
 * @author ternaryop8479
 * @date 2026-12-01
 */

#include "lrmt/model/model.h"
#include <cstddef>
#include <cstring>

namespace lrmt {

namespace {

	// Model序列化用的表头结构
	struct __attribute__((packed)) Serialized {
		u32 n_classes; ///< 类别数
		u32 n_features; ///< 特征数
		u32 n_rules; ///< 规则数
		u32 task; ///< 任务类型(枚举类型)
		u64 binset_bytes; ///< 负责存储binset_的段的总字节数
	};
	static_assert(sizeof(Serialized) == 24, "Unknown serializing format");
	static_assert(offsetof(Serialized, binset_bytes) == 16, "Unknown serializing layout");

} // namespace

void Model::expand_literals(const RuleSet &ruleset, u32 rule_index,
	std::vector<u32> &keys) const {
	const Rule &r = ruleset.rules[rule_index];
	if (r.literal != INVALID_NUM) {
		keys.push_back(r.literal);
		return;
	}
	expand_literals(ruleset, r.lparent, keys);
	expand_literals(ruleset, r.rparent, keys);
}

Model Model::build(const RuleSet &ruleset, BinSet binset, TaskType task) {
	Model m;
	m.task_ = task;
	m.binset_ = std::move(binset);
	m.n_features_ = m.binset_.num_features();
	m.n_classes_ = (u32)ruleset.base.size();
	m.base_ = ruleset.base;

	// 整理权重非零的规则以及它们的键集和权重
	std::vector<std::vector<u32>> rule_keys;
	std::vector<std::vector<f64>> rule_weights;
	for (u32 r = 0; r < (u32)ruleset.rules.size(); ++r) {
		bool any_nz = false;
		for (u32 c = 0; c < m.n_classes_; ++c) {
			if (ruleset.w[(u64)r * m.n_classes_ + c] != 0.0) {
				any_nz = true;
				break;
			}
		}
		if (!any_nz) {
			continue;
		}

		std::vector<u32> keys;
		m.expand_literals(ruleset, r, keys);
		std::vector<f64> w(m.n_classes_);
		for (u32 c = 0; c < m.n_classes_; ++c) {
			w[c] = ruleset.w[(u64)r * m.n_classes_ + c];
		}

		rule_keys.push_back(std::move(keys));
		rule_weights.push_back(std::move(w));
	}
	m.n_rules_ = (u32)rule_keys.size();

	// 构建Trie树(每个class一个，二分类/回归则只有一类)
	m.trie_.resize(m.n_classes_);
	std::vector<f64> w_c;
	w_c.reserve(m.n_rules_);
	for (u32 c = 0; c < m.n_classes_; ++c) {
		w_c.clear();
		for (u32 i = 0; i < m.n_rules_; ++i) {
			w_c.push_back(rule_weights[i][c]);
		}

		m.trie_[c].build(rule_keys, w_c);
	}

	return m;
}

std::vector<f64> Model::predict(const f64 *raw_features) const {
	std::vector<f64> out(n_classes_);
	std::vector<u32> feat_bins(n_features_);

	for (u32 f = 0; f < n_features_; ++f) {
		feat_bins[f] = binset_.bin_for(f, (f32)raw_features[f]);
	}

	for (u32 c = 0; c < n_classes_; ++c) {
		out[c] = base_[c] + trie_[c].query(feat_bins.data(), n_features_);
	}

	return out;
}

void Model::predict_batch(const f64 *raw, u32 n, f64 *out) const {
	if (n == 0) {
		return;
	}

	std::vector<u32> feat_bins(n_features_);

	for (u32 i = 0; i < n; ++i) {
		const f64 *r = raw + (u64)i * n_features_;
		f64 *o = out + (u64)i * n_classes_;

		for (u32 f = 0; f < n_features_; ++f) {
			feat_bins[f] = binset_.bin_for(f, (f32)r[f]);
		}

		for (u32 c = 0; c < n_classes_; ++c) {
			o[c] = base_[c] + trie_[c].query(feat_bins.data(), n_features_);
		}
	}
}

std::string Model::serialize() const {
	std::string serialized = LRMT_MODEL_MAGIC;

	const std::string binset_bytes = binset_.serialize(); ///< 序列化BinSet

	// 序列化SetTrie数组并统计Trie树段长度
	std::vector<std::string> trie_bytes(n_classes_);
	u64 trie_bytes_total = 0;
	for (u32 c = 0; c < n_classes_; ++c) {
		trie_bytes[c] = trie_[c].serialize();
		trie_bytes_total += (u64)trie_bytes[c].size();
	}

	// pre reserve
	const u64 base_bytes = (u64)n_classes_ * sizeof(f64);
	const u64 trie_lengths_bytes = (u64)n_classes_ * sizeof(u64);
	serialized.reserve(serialized.size()
		+ sizeof(Serialized)
		+ base_bytes
		+ (u64)binset_bytes.size()
		+ trie_lengths_bytes
		+ trie_bytes_total);

	// 写入表头
	append_u32(serialized, n_classes_);
	append_u32(serialized, n_features_);
	append_u32(serialized, n_rules_);
	append_u32(serialized, (u32)task_);
	append_u64(serialized, (u64)binset_bytes.size());

	// 写入base_
	for (f64 v : base_) {
		append_f64(serialized, v);
	}

	// 写入binset_
	serialized.append(binset_bytes);

	// 写入各个Trie树的序列化后长度
	for (u32 c = 0; c < n_classes_; ++c) {
		append_u64(serialized, (u64)trie_bytes[c].size());
	}

	// 写入Trie树
	for (u32 c = 0; c < n_classes_; ++c) {
		serialized.append(trie_bytes[c]);
	}

	return serialized;
}

Model Model::from_serialized(const std::string &s) {
	const u64 MAGIC_LENGTH = (u64)LRMT_MODEL_MAGIC.size();
	const u64 total = (u64)s.size();

	Model model;

	// check MAGIC
	if (total < (MAGIC_LENGTH + sizeof(Serialized)) || std::memcmp(s.data(), LRMT_MODEL_MAGIC.data(), MAGIC_LENGTH) != 0) {
		return model;
	}

	// 读取表头
	const char *header = s.data() + MAGIC_LENGTH;
	const u32 n_classes = read_u32(header + 0);
	const u32 n_features = read_u32(header + 4);
	const u32 n_rules = read_u32(header + 8);
	const u32 task_value = read_u32(header + 12);
	const u64 binset_bytes_len = read_u64(header + 16);

	// 各段长度
	const u64 base_bytes = (u64)n_classes * sizeof(f64);
	const u64 trie_lengths_bytes = (u64)n_classes * sizeof(u64);

	// 写入元数据
	model.n_classes_ = n_classes;
	model.n_features_ = n_features;
	model.n_rules_ = n_rules;
	model.task_ = (TaskType)task_value;

	// 各段起始指针
	const char *base_ptr = header + sizeof(Serialized);
	const char *binset_ptr = base_ptr + base_bytes;
	const char *trie_lengths_ptr = binset_ptr + binset_bytes_len;
	const char *trie_content_ptr = trie_lengths_ptr + trie_lengths_bytes;

	// 反序列化base_
	model.base_.resize(n_classes);
	for (u32 c = 0; c < n_classes; ++c) {
		model.base_[c] = read_f64(base_ptr + (u64)c * sizeof(f64));
	}

	// binset_
	std::string binset_bytes(binset_ptr, binset_bytes_len);
	model.binset_ = BinSet::from_serialized(binset_bytes);
	if (model.binset_.num_features() != n_features) {
		return Model {};
	}

	// 读取各个SetTrie的长度
	std::vector<u64> trie_lengths(n_classes);
	for (u32 c = 0; c < n_classes; ++c) {
		trie_lengths[c] = read_u64(trie_lengths_ptr + (u64)c * sizeof(u64));
	}

	// 反序列化trie_
	model.trie_.resize(n_classes);
	u64 offset = 0;
	for (u32 c = 0; c < n_classes; ++c) {
		std::string trie_bytes(trie_content_ptr + offset, trie_lengths[c]);
		model.trie_[c] = SetTrie<u32, f64>::from_serialized(trie_bytes);

		offset += trie_lengths[c];
	}

	return model;
}

} // namespace lrmt
