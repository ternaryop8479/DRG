/**
 * @file binset.cpp
 * @brief 分桶逻辑与数据结构实现
 * @author ternaryop8479
 * @date 2026-11-15
 */

#include "lrmt/train/binset.h"
#include <cassert>
#include <algorithm>
#include <cmath>

namespace lrmt {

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
	binset.num_features_ = num_features;
	binset.labels_.assign(labels, labels + num_samples);
	binset.train_rows_ = std::move(train_rows);
	binset.val_rows_ = std::move(val_rows);
	binset.cuts_.resize(num_features);
	binset.n_valid_bin_.resize(num_features);
	binset.is_exact_.resize(num_features);
	binset.bin_offset_.resize(num_features + 1, 0);
	binset.bins_.resize((size_t)num_samples * num_features);

	// 遍历特征，并对每个特征进行分桶
	for (u32 f = 0; f < num_features; ++f) {
		// 对该特征在样本集中出现过的所有有效值进行排序
		std::vector<f32> sorted; ///< 排序后的特征值
		sorted.reserve(binset.train_rows_.size());
		for (u32 row : binset.train_rows_) { // 遍历训练集所有行
			f32 v = features[(size_t)row * num_features + f];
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
				size_t ix = (size_t)((f64)q * sorted.size() / max_bin);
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
			f32 v = features[(size_t)i * num_features + f];
			binset.bins_[(size_t)i * num_features + f] = binset.bin_for(f, v);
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
	return train_rows_.size();
}

u32 BinSet::num_val() const {
	return val_rows_.size();
}

const std::vector<u32> &BinSet::train_rows() const {
	return train_rows_;
}

const std::vector<u32> &BinSet::val_rows() const {
	return val_rows_;
}

f32 BinSet::label(u32 sample) const {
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
	return bins_[(size_t)sample * num_features_ + feature];
}

} // namespace lrmt
