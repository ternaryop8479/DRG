/**
 * @file common.cpp
 * @brief 训练通用算法&数据结构实现
 * @author ternaryop8479
 * @date 2026-11-29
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

f64 compute_huber_delta(const f64 *predictions, const f32 *labels, u32 n, u32 k, TaskType task, f64 q) {
	if (task == TaskType::Multiclass) { // 多分类不使用Huber
		return 1.0;
	}
	if (q <= 0.0 || n == 0) { // 禁用Huber
		return INFINITY;
	}
	if (q > 1.0) {
		q = 1.0;
	}

	// 残差的绝对值
	std::vector<f64> absr(n);
	if (task == TaskType::Binary) {
		for (u32 i = 0; i < n; ++i) {
			f64 p = 1.0 / (1.0 + std::exp(-predictions[(size_t)i * k]));
			absr[i] = std::fabs(p - (f64)labels[i]);
		}
	} else { // 回归
		for (u32 i = 0; i < n; ++i) {
			absr[i] = std::fabs(predictions[(size_t)i * k] - (f64)labels[i]);
		}
	}

	// delta = absr的q分位数
	u32 idx = (u32)((f64)q * (f64)(n - 1));
	std::nth_element(absr.begin(), absr.begin() + idx, absr.end());
	f64 delta = absr[idx];

	f64 mean = 0.0;
	for (f64 v : absr) {
		mean += v;
	}
	mean /= n;
	f64 var = 0.0;
	for (f64 v : absr) {
		var += (v - mean) * (v - mean);
	}

	return std::max(delta, 0.01 * std::sqrt(var / n));
}

} // namespace lrmt
