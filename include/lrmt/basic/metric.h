/**
 * @file metric.h
 * @brief Metric回调函数及内建回调函数声明
 * @author ternaryop8479
 * @date 2026-11-14
 */

#ifndef LRMT_INCLUDE_BASIC_METRIC_H
#define LRMT_INCLUDE_BASIC_METRIC_H

#include "lrmt/basic/types.h"

namespace lrmt {

using MetricFunction = f64 (*)(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Metric评估函数回调类型

// Metric迭代方向
enum class MetricDirection {
	Greater,
	Lesser
};

/**
 * @brief 内建Metric回调函数
 */
struct BuiltinMetrics {
	// 分类任务通用
	static f64 ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Accuracy，迭代方向Greater
	static f64 LOGLOSS(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< LogLoss，迭代方向Lesser

	// 二分类专用(predictions为n个sigmoid概率)
	static f64 ROC_AUC(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< ROC-AUC，迭代方向Greater
	static f64 PR_AUC(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< PR-AUC(AP)，迭代方向Greater

	// 多分类专用(predictions为n * k个softmax的概率矩阵)
	static f64 MACRO_F1(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Macro F1，迭代方向Greater
	static f64 BALANCED_ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Balanced Accuracy，迭代方向Greater

	// 回归任务专用(predictions为每个样本的预测值)
	static f64 RMSE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< RMSE，迭代方向Lesser
	static f64 MAE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< MAE，迭代方向Lesser
	static f64 R2_SCORE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< R2 Score，迭代方向Greater
};

} // namespace lrmt

#endif // LRMT_INCLUDE_BASIC_METRIC_H
