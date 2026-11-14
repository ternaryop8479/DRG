/**
 * @file metric.cpp
 * @brief Metric回调函数实现
 * @author ternaryop8479
 * @date 2026-11-14
 */

#include "lrmt/basic/metric.h"
#include "lrmt/basic/types.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <utility>
#include <vector>

namespace lrmt {

namespace {

	// ln x but 防除零
	inline f64 safe_ln(f64 x) {
		return std::log(std::max(x, 1e-15));
	}

	// 返回p[0~k-1]中最大元素的下标(不是address)
	inline u32 argmax(const f64 *p, u32 k) {
		return static_cast<u32>(std::max_element(p, p + k) - p);
	}

} // namespace

// 分类任务通用

f64 BuiltinMetrics::ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes) {
	assert(n != 0 && classes >= 2);

	u32 correct = 0; ///< 分类正确的样本数量
	if (classes <= 2) {
		for (u32 i = 0; i < n; ++i) {
			u32 pred = (predictions[i] > 0.5) ? 1 : 0;
			correct += pred == static_cast<u32>(labels[i]);
		}
	} else {
		for (u32 i = 0; i < n; ++i) {
			u32 pred = argmax(predictions + static_cast<size_t>(i) * classes, classes);
			correct += pred == static_cast<u32>(labels[i]);
		}
	}

	return static_cast<f64>(correct) / n;
}
f64 BuiltinMetrics::LOGLOSS(const f64 *predictions, const f32 *labels, u32 n, u32 classes) {
	assert(n != 0 && classes >= 2);

	f64 loss = 0.0;
	if (classes <= 2) {
		for (u32 i = 0; i < n; ++i) {
			f64 p = predictions[i];
			loss -= safe_ln(static_cast<u32>(labels[i]) == 1 ? p : 1.0 - p);
		}
	} else {
		for (u32 i = 0; i < n; ++i) {
			u32 y = static_cast<u32>(labels[i]);
			loss -= safe_ln(y < classes ? predictions[static_cast<size_t>(i) * classes + y] : 1.0);
		}
	}

	return loss / n;
}

// 二分类专用

f64 BuiltinMetrics::ROC_AUC(const f64 *predictions, const f32 *labels, u32 n, u32) {
	assert(n != 0);

	u32 pos = 0, neg = 0; ///< 获取正类和负类数量
	for (u32 i = 0; i < n; pos += static_cast<u32>(labels[i]), neg += !static_cast<u32>(labels[i]), ++i)
		;
	if (pos == 0 || neg == 0) {
		return 0.5;
	}

	std::vector<std::pair<f64, bool>> pred_label(n); ///< (prediction, label)对
	for (u32 i = 0; i < n; ++i) {
		pred_label[i] = { predictions[i], labels[i] };
	}
	std::sort(pred_label.begin(), pred_label.end());

	f64 rank_sum = 0.0; ///< 正类秩和
	u32 i = 0;
	while (i < n) {
		u32 j = i;
		for (; j < n && pred_label[j].first == pred_label[i].first; ++j)
			; // 获取相同预测值区间
		f64 avg_rank = (i + j + 1) / 2.0;
		for (u32 k = i; k < j; ++k) {
			rank_sum += pred_label[k].second * avg_rank;
		}
		i = j;
	}

	f64 pos_d = static_cast<f64>(pos), neg_d = static_cast<f64>(neg);
	return (rank_sum - pos_d * (pos_d + 1) / 2.0) / (pos_d * neg_d);
}
f64 BuiltinMetrics::PR_AUC(const f64 *predictions, const f32 *labels, u32 n, u32) {
	assert(n != 0);

	u32 pos = 0; ///< 获取正类样本数
	for (u32 i = 0; i < n; pos += static_cast<u32>(labels[i++]))
		;
	if (pos == 0) {
		return 0.0;
	}

	std::vector<std::pair<f64, bool>> pred_label(n); ///< (prediction, label)对
	for (u32 i = 0; i < n; ++i) {
		pred_label[i] = { predictions[i], labels[i] };
	}
	std::sort(pred_label.begin(), pred_label.end(),
		[](const std::pair<f64, bool> &a, const std::pair<f64, bool> &b) {
			return a.first > b.first;
		});

	f64 ap = 0.0; ///< 平均精度
	u32 tp = 0, fp = 0; ///< 真/假正例数
	u32 i = 0;
	while (i < n) {
		u32 j = i;
		for (; j < n && pred_label[j].first == pred_label[i].first; ++j)
			; // 获取相同预测值区间
		u32 range_tp = 0, range_fp = 0; ///< 区间真/假正例数
		for (u32 k = i; k < j; ++k) {
			range_tp += pred_label[k].second;
			range_fp += !pred_label[k].second;
		}
		tp += range_tp;
		fp += range_fp;
		f64 precision = (tp + fp > 0) ? static_cast<f64>(tp) / (tp + fp) : 0.0;
		ap += precision * (static_cast<f64>(range_tp) / pos);
		i = j;
	}

	return ap;
}

// 多分类专用

f64 BuiltinMetrics::MACRO_F1(const f64 *predictions, const f32 *labels, u32 n, u32 classes) {
	assert(n != 0 && classes >= 2);

	std::vector<u32> tp(classes, 0), fp(classes, 0), fn(classes, 0); ///< 每类真正例、假正例、假负例数
	for (u32 i = 0; i < n; ++i) {
		u32 pred = argmax(predictions + static_cast<size_t>(i) * classes, classes);
		u32 label = static_cast<u32>(labels[i]);
		if (label >= classes) {
			continue;
		}
		bool is_pred_true = pred == label;
		tp[label] += is_pred_true;
		fp[pred] += !is_pred_true;
		fn[label] += !is_pred_true;
	}

	f64 f1_sum = 0.0; ///< 有效类别的F1和
	u32 counted = 0; ///< 有效类别数
	for (u32 c = 0; c < classes; ++c) {
		if (tp[c] + fn[c] == 0) {
			continue; // 该类在labels中不存在，跳过
		}
		f64 precision = (tp[c] + fp[c] > 0) ? static_cast<f64>(tp[c]) / (tp[c] + fp[c]) : 0.0;
		f64 recall = static_cast<f64>(tp[c]) / (tp[c] + fn[c]);
		f64 f1 = (precision + recall > 0) ? 2.0 * precision * recall / (precision + recall) : 0.0;
		f1_sum += f1;
		++counted;
	}

	return counted > 0 ? f1_sum / counted : 0.0;
}
f64 BuiltinMetrics::BALANCED_ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes) {
	assert(n != 0 && classes >= 2);

	std::vector<u32> correct(classes, 0), total(classes, 0); ///< 每类真正例数和总样本数
	for (u32 i = 0; i < n; ++i) {
		u32 pred = argmax(predictions + static_cast<size_t>(i) * classes, classes);
		u32 y = static_cast<u32>(labels[i]);
		if (y >= classes) {
			continue;
		}
		++total[y];
		correct[y] += pred == y;
	}

	f64 recall_sum = 0.0; ///< 有效类别召回和
	u32 counted = 0; ///< 有效类别数
	for (u32 c = 0; c < classes; ++c) {
		if (total[c] == 0) {
			continue;
		}
		recall_sum += static_cast<f64>(correct[c]) / total[c];
		++counted;
	}

	return counted > 0 ? recall_sum / counted : 0.0;
}

// 回归任务专用

f64 BuiltinMetrics::RMSE(const f64 *predictions, const f32 *labels, u32 n, u32) {
	assert(n != 0);

	f64 sum_sq = 0.0;
	for (u32 i = 0; i < n; ++i) {
		f64 e = predictions[i] - static_cast<f64>(labels[i]);
		sum_sq += e * e;
	}

	return std::sqrt(sum_sq / n);
}
f64 BuiltinMetrics::MAE(const f64 *predictions, const f32 *labels, u32 n, u32) {
	assert(n != 0);

	f64 sum_abs = 0.0;
	for (u32 i = 0; i < n; ++i) {
		sum_abs += std::abs(predictions[i] - static_cast<f64>(labels[i]));
	}

	return sum_abs / n;
}
f64 BuiltinMetrics::R2_SCORE(const f64 *predictions, const f32 *labels, u32 n, u32) {
	assert(n != 0);

	f64 mean_y = 0.0;
	for (u32 i = 0; i < n; ++i) {
		mean_y += static_cast<f64>(labels[i]);
	}
	mean_y /= n;

	f64 ss_res = 0.0, ss_tot = 0.0;
	for (u32 i = 0; i < n; ++i) {
		f64 e = predictions[i] - static_cast<f64>(labels[i]);
		ss_res += e * e;
		f64 d = static_cast<f64>(labels[i]) - mean_y;
		ss_tot += d * d;
	}

	return ss_tot < EPSILON64 ? (ss_res < EPSILON64 ? 1.0 : 0.0) : 1.0 - ss_res / ss_tot;
}

} // namespace lrmt
