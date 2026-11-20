/**
 * @file binset.cpp
 * @brief 分桶逻辑与数据结构实现
 * @author ternaryop8479
 * @date 2026-11-20
 */

#include "lrmt/train/binset.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace lrmt {

namespace {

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
	inline u32 to_le32(u32 k) {
		return IS_LITTLE_ENDIAN ? k : __builtin_bswap32(k);
	}
	inline u64 to_le64(u64 k) {
		return IS_LITTLE_ENDIAN ? k : __builtin_bswap64(k);
	}

	// 序列化过程中的字段读写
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

	// 序列化用的结构体
	struct __attribute__((packed)) Serialized {
		u32 num_features; ///< num_features_
		u64 cuts_bytes; ///< 负责存储cuts_的段的总字节数
	};
	static_assert(sizeof(Serialized) == 12, "Unknown serializing format");
	static_assert(offsetof(Serialized, cuts_bytes) == 4, "Unknown serializing layout");

}

BinSet BinSet::from_raw(const f32 *features, const f32 *labels,
	u32 num_samples, u32 num_features,
	std::vector<u32> train_rows,
	std::vector<u32> val_rows,
	u16 max_bin) {
	BinSet binset; ///< result

	assert(num_samples != 0 && num_features != 0);
	assert(max_bin != 0);
	assert(!train_rows.empty() && !val_rows.empty());

	// basic data
	binset.has_dataset_ = true;
	binset.num_features_ = num_features;
	binset.labels_.assign(labels, labels + num_samples);
	binset.train_rows_ = std::move(train_rows);
	binset.val_rows_ = std::move(val_rows);
	binset.cuts_.resize(num_features);
	binset.n_valid_bin_.resize(num_features);
	binset.is_exact_.resize(num_features);
	binset.bin_offset_.resize(num_features + 1, 0);
	binset.bins_.resize((u64)num_samples * num_features);

	// 遍历特征，并对每个特征进行分桶
	for (u32 f = 0; f < num_features; ++f) {
		// 对该特征在样本集中出现过的所有有效值进行排序
		std::vector<f32> sorted; ///< 排序后的特征值
		sorted.reserve(binset.train_rows_.size());
		for (u32 row : binset.train_rows_) { // 遍历训练集所有行
			f32 v = features[(u64)row * num_features + f];
			if (std::isfinite(v)) {
				sorted.push_back(v);
			}
		}

		std::sort(sorted.begin(), sorted.end());

		std::vector<f32> u = sorted; ///< 获取该特征在样本集中单独出现过的有效值(即去重后的sorted)
		u.erase(std::unique(u.begin(), u.end()), u.end());

		if (u.size() <= max_bin) { // 一共还没有max_bin种不同的值，采用点分桶
			binset.is_exact_[f] = 1;
			binset.cuts_[f] = u;
			binset.n_valid_bin_[f] = (u32)u.size();
		} else { // u.size() > max_bin，采用等频分桶
			binset.is_exact_[f] = 0;

			// 等频搜索切点
			for (u32 q = 1; q < max_bin; ++q) {
				u64 ix = (u64)((f64)q * sorted.size() / max_bin);
				if (ix >= sorted.size()) {
					ix = sorted.size() - 1;
				}
				binset.cuts_[f].push_back(sorted[ix]);
			}

			std::sort(binset.cuts_[f].begin(), binset.cuts_[f].end());
			binset.cuts_[f].erase(std::unique(binset.cuts_[f].begin(), binset.cuts_[f].end()), binset.cuts_[f].end());
			binset.n_valid_bin_[f] = (u32)binset.cuts_[f].size() + 1;
		}

		binset.bin_offset_[f + 1] = binset.bin_offset_[f] + binset.n_valid_bin_[f];

		// 对所有样本应用分桶
		for (u32 i = 0; i < num_samples; ++i) {
			f32 v = features[(u64)i * num_features + f];
			binset.bins_[(u64)i * num_features + f] = binset.bin_for(f, v);
		}
	}
	return binset;
}

std::string BinSet::serialize() const {
	std::string serialized = LRMT_BINSET_MAGIC;

	// 处理cuts_的每个内层std::vector<f32>的长度(字节)
	std::vector<u64> lengths(num_features_);
	u64 cuts_bytes = 0;
	for (u32 f = 0; f < num_features_; ++f) {
		lengths[f] = (u64)cuts_[f].size() * sizeof(f32);
		cuts_bytes += lengths[f];
	}

	// 给serialized预分配空间
	serialized.reserve(serialized.size() + sizeof(Serialized) + (u64)num_features_ * 8 + cuts_bytes + (u64)num_features_ * 4 + (u64)num_features_);

	// 按顺序写入表头
	append_u32(serialized, num_features_);
	append_u64(serialized, cuts_bytes);

	// 写入cuts_的lengths
	for (u32 f = 0; f < num_features_; ++f) {
		append_u64(serialized, lengths[f]);
	}

	// 序列化cuts_
	for (u32 f = 0; f < num_features_; ++f) {
		for (f32 k : cuts_[f]) {
			append_f32(serialized, k);
		}
	}

	// n_valid_bin_
	for (u32 k : n_valid_bin_) {
		append_u32(serialized, k);
	}

	// is_exact_
	for (bool k : is_exact_) {
		serialized.push_back(k ? '\x01' : '\x00'); ///< 需要给std::vector<bool>做特化(因为std::vector<bool>是按位存储)
	}

	return serialized;
}

BinSet BinSet::from_serialized(const std::string &serialized_string) {
	const u64 MAGIC_LENGTH = LRMT_BINSET_MAGIC.size(); ///< 魔数长度(字节)

	BinSet binset;
	binset.has_dataset_ = false;

	const char *base = serialized_string.data();
	const u64 total = serialized_string.size();

	// 校验魔数
	if (total < MAGIC_LENGTH || std::memcmp(base, LRMT_BINSET_MAGIC.data(), MAGIC_LENGTH) != 0) {
		return binset;
	}

	// 校验表头
	if (total < MAGIC_LENGTH + sizeof(Serialized)) {
		return binset;
	}

	// 表头元数据
	const char *header = base + MAGIC_LENGTH;
	const u32 num_feats = read_u32(header + 0);
	const u64 cuts_bytes = read_u64(header + 4);

	// 各段长度
	const u64 cuts_table_bytes = (u64)num_feats * 8;
	const u64 n_valid_bins_bytes = (u64)num_feats * 4;

	// 各段起始指针
	const char *cuts_table_ptr = header + sizeof(Serialized);
	const char *cuts_content_ptr = cuts_table_ptr + cuts_table_bytes;
	const char *n_valid_bins_ptr = cuts_content_ptr + cuts_bytes;
	const char *is_exact_ptr = n_valid_bins_ptr + n_valid_bins_bytes;

	binset.num_features_ = num_feats;

	// 反序列化cuts_
	binset.cuts_.resize(num_feats);
	u64 offset = 0;
	for (u32 f = 0; f < num_feats; ++f) {
		const u64 length = read_u64(cuts_table_ptr + (u64)f * 8);
		const char *q = cuts_content_ptr + offset;
		const u64 cut_count = length / sizeof(f32);

		binset.cuts_[f].resize((u64)cut_count);
		for (u64 i = 0; i < cut_count; ++i) {
			binset.cuts_[f][i] = read_f32(q + i * 4);
		}

		offset += length;
	}

	// 反序列化n_valid_bin_
	binset.n_valid_bin_.resize(num_feats);
	for (u32 f = 0; f < num_feats; ++f) {
		binset.n_valid_bin_[f] = read_u32(n_valid_bins_ptr + (u64)f * 4);
	}

	// 反序列化is_exact_
	binset.is_exact_.resize(num_feats);
	for (u32 f = 0; f < num_feats; ++f) {
		binset.is_exact_[f] = is_exact_ptr[f] != 0;
	}

	// 重建bin_offset_
	binset.bin_offset_.assign((u64)num_feats + 1, 0);
	for (u32 f = 0; f < num_feats; ++f) {
		binset.bin_offset_[f + 1] = binset.bin_offset_[f] + binset.n_valid_bin_[f];
	}

	// 最后校验一遍反序列化后的数据完整性(n_valid_bin_必须和cuts_里记录的切点数量匹配)
	for (u32 f = 0; f < num_feats; ++f) {
		const u64 expect = binset.is_exact_[f] ? (u64)binset.cuts_[f].size()
											   : (u64)binset.cuts_[f].size() + 1;
		if ((u64)binset.n_valid_bin_[f] != expect) {
			return BinSet {};
		}
	}

	return binset;
}

u32 BinSet::num_features() const {
	return num_features_;
}

u32 BinSet::total_bins() const {
	return bin_offset_[num_features_];
}

u32 BinSet::num_bins(u32 feature) const {
	return n_valid_bin_[feature];
}

u32 BinSet::num_train() const {
	assert(has_dataset_);
	return train_rows_.size();
}

u32 BinSet::num_val() const {
	assert(has_dataset_);
	return val_rows_.size();
}

const std::vector<u32> &BinSet::train_rows() const {
	assert(has_dataset_);
	return train_rows_;
}

const std::vector<u32> &BinSet::val_rows() const {
	assert(has_dataset_);
	return val_rows_;
}

f32 BinSet::label(u32 sample) const {
	assert(has_dataset_);
	return labels_[sample];
}

u32 BinSet::bin_offset(u32 feature) const {
	return bin_offset_[feature];
}

u32 BinSet::bin_for(u32 feature, f32 raw_value) const {
	u32 n_valid = n_valid_bin_[feature]; ///< feature的有效桶数
	if (!std::isfinite(raw_value) || n_valid == 0) {
		return INVALID_NUM;
	}

	const std::vector<f32> &c = cuts_[feature];
	u32 i;
	if (is_exact_[feature]) { // 点分箱
		auto it = std::lower_bound(c.begin(), c.end(), raw_value);
		if (it != c.end() && *it - raw_value < EPSILON32) {
			i = (u32)(it - c.begin());
		} else if (it != c.begin() && raw_value - *(it - 1) < EPSILON32) {
			i = (u32)(it - 1 - c.begin());
		} else { // 不存在的点
			return INVALID_NUM;
		}
	} else { // 等频分箱
		u32 idx = (u32)(std::lower_bound(c.begin(), c.end(), raw_value) - c.begin());
		i = idx < n_valid ? idx : n_valid - 1;
	}

	return bin_offset_[feature] + i;
}

u32 BinSet::bin_at(u32 sample, u32 feature) const {
	assert(has_dataset_);
	return bins_[(u64)sample * num_features_ + feature];
}

} // namespace lrmt
