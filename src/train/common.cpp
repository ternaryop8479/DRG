/**
 * @file common.cpp
 * @brief 训练通用算法&数据结构实现
 * @author ternaryop8479
 * @date 2026-11-15
 */

#include "lrmt/train/common.h"
#include <cmath>

namespace lrmt {

bool matches(const RuleSet &rs, const BinSet &bs, u32 rid, u32 sample) {
	const Rule &r = rs.rules[rid];
	if (r.literal != INVALID_NUM) {
		return bs.bin_at(sample, r.begin_feat) == r.literal;
	}
	return matches(rs, bs, r.lparent, sample) && matches(rs, bs, r.rparent, sample);
}

f64 compute_metric(const f64 *predictions, const f32 *labels, u32 n, u32 k, TaskType task, MetricFunction metric) {
	if (task == TaskType::Binary) { // 二分类，把原始predictions变成sigmoid概率
		std::vector<f64> probs(n);
		for (u32 i = 0; i < n; ++i) {
			probs[i] = 1.0 / (1.0 + std::exp(-predictions[i]));
		}
		return metric(probs.data(), labels, n, 1);
	}

	if (task == TaskType::Regression) { // 回归任务，直接传predictions
		return metric(predictions, labels, n, 1);
	}

	// 多分类，要把原始predictions矩阵转换为softmax概率矩阵
	std::vector<f64> probs((size_t)n * k);
	for (u32 i = 0; i < n; ++i) {
		const f64 *z = &predictions[(size_t)i * k];
		f64 mx = *std::max_element(z, z + k);
		f64 s = 0.0;
		for (u32 c = 0; c < k; ++c) {
			probs[(size_t)i * k + c] = std::exp(z[c] - mx);
			s += probs[(size_t)i * k + c];
		}
		for (u32 c = 0; c < k; ++c) {
			probs[(size_t)i * k + c] /= s;
		}
	}

	return metric(probs.data(), labels, n, k);
}

} // namespace lrmt
