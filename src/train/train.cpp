/**
 * @file train.cpp
 * @brief 训练编排接口实现
 * @author ternaryop8479
 * @date 2026-11-15
 */

#include "lrmt/train/train.h"
#include "lrmt/train/common.h"
#include "lrmt/train/initialize.h"
#include "lrmt/train/layer/lbfgs.h"
#include "lrmt/train/layer/mine.h"
#include "lrmt/train/layer/postprocess.h"
#include <cmath>
#include <vector>

namespace lrmt {

namespace {

	// 在验证集上评估当前RuleSet的metric
	f64 evaluate_model(const BinSet &binset, const TrainingConfig &config, const RuleSet &ruleset) {
		// alias
		const u32 k = (u32)ruleset.base.size();
		const u32 n_val = binset.num_val();
		const std::vector<u32> &va = binset.val_rows();

		// 当前模型在验证集上的预测值
		std::vector<f64> f_val((size_t)n_val * k, 0.0);
		for (u32 q = 0; q < n_val; ++q) {
			for (u32 c = 0; c < k; ++c) {
				f_val[(size_t)q * k + c] = ruleset.base[c];
			}
		}
		for (u32 r = 0; r < (u32)ruleset.rules.size(); ++r) {
			const Rule &rule = ruleset.rules[r];
			if (rule.coverage.empty()) {
				continue;
			}

			const f64 *wr = &ruleset.w[(size_t)r * k];
			bool any_nz = false;
			for (u32 c = 0; c < k; ++c) {
				if (wr[c] != 0.0) {
					any_nz = true;
					break;
				}
			}
			if (!any_nz) {
				continue;
			}

			for (u32 q = 0; q < n_val; ++q) {
				if (matches(ruleset, binset, r, va[q])) {
					for (u32 c = 0; c < k; ++c) {
						f_val[(size_t)q * k + c] += wr[c];
					}
				}
			}
		}

		// 验证集标签
		std::vector<f32> y_val(n_val);
		for (u32 i = 0; i < n_val; ++i) {
			y_val[i] = binset.label(va[i]);
		}

		return compute_metric(f_val.data(), y_val.data(), n_val, k, config.task, config.metric_function);
	}

} // namespace

RuleSet train(const TrainingConfig &config_in, const BinSet &binset) {
	TrainingConfig config = config_in; ///< 拷贝一份config副本
	RuleSet ruleset; ///< 模型最终的规则集(result)
	LayerContext context; ///< 层上下文
	if (!initialize(config, binset, ruleset, context)) {
		return ruleset;
	}

	f64 best_metric = NAN; ///< 最优层metric
	u32 best_rule_count = 0; ///< 最优层规则数
	u32 no_improve = 0;

	// 按层迭代
	for (u32 layer = 0; layer < config.layers; ++layer) {
		layer_mine(config, binset, ruleset, context);
		layer_lbfgs(config, binset, ruleset, context);
		layer_postprocess(config, binset, ruleset, context);

		f64 metric = evaluate_model(binset, config, ruleset); ///< 对当前模型评估metric
		bool improved = std::isnan(best_metric) ||
			((config.metric_direction == MetricDirection::Greater)
			? (metric > best_metric + config.epsilon)
			: (metric < best_metric - config.epsilon));

		if (improved) {
			best_metric = metric;
			best_rule_count = (u32)ruleset.rules.size();
			no_improve = 0;
		} else if (++no_improve >= config.layer_patience) {
			break;
		}
	}

	const u32 k = (u32)ruleset.base.size(); ///< 预测值维度数(二分类/回归则k=1，多分类则k=classes)
	if (best_rule_count < ruleset.rules.size()) { ///< 取最优层模型
		ruleset.rules.resize(best_rule_count);
		ruleset.w.resize((size_t)best_rule_count * k);
	}

	return ruleset;
}

} // namespace lrmt
