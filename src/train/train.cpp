/**
 * @file train.cpp
 * @brief 训练编排接口实现
 * @author ternaryop8479
 * @date 2026-11-21
 */

#include "lrmt/train/train.h"
#include "lrmt/train/common.h"
#include "lrmt/train/config.h"
#include "lrmt/train/initialize.h"
#include "lrmt/train/layer/lbfgs.h"
#include "lrmt/train/layer/mine.h"
#include "lrmt/train/layer/postprocess.h"
#include "lrmt/utils/logs.h"
#include <cmath>
#include <string>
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
	log_info(":: train start.");
	if (!initialize(config, binset, ruleset, context)) {
		return ruleset;
	}
	log_info(":: initialize done. total " + std::to_string(binset.total_bins()) + " bins, " + std::to_string(binset.num_features()) + " feats.");

	f64 best_metric = NAN; ///< 最优层metric
	u32 best_rule_count = 0; ///< 最优层规则数
	u32 no_improve = 0;

	// 按层迭代
	for (u32 layer = 0; layer < config.layers; ++layer) {
		log_info(":: layer " + std::to_string(layer) + " start.");
		u32 candidate = context.fim_range.size(); ///< candidate = 所有字面量规则+上一层所有存活规则+上一层所有存活规则的组件规则
		layer_mine(config, binset, ruleset, context);
		u32 mined = context.new_rules.size();
		layer_lbfgs(config, binset, ruleset, context);
		u32 new_rule = 0;
		for (u32 r = 0; r < context.new_rules.size(); ++r) {
			const u32 k = (config.task == TaskType::Multiclass) ? config.classes : 1;
			const f64 *wr = &context.new_rules_w[(size_t)r * k];
			for (u32 c = 0; c < k; ++c) {
				if (wr[c] != 0.0) {
					++new_rule;
					break;
				}
			}
		}
		layer_postprocess(config, binset, ruleset, context);

		f64 metric = evaluate_model(binset, config, ruleset); ///< 对当前模型评估metric
		bool improved = std::isnan(best_metric) || ((config.metric_direction == MetricDirection::Greater) ? (metric > best_metric + config.epsilon) : (metric < best_metric - config.epsilon));
		no_improve += !improved;
		no_improve = (improved) ? 0 : no_improve;

		log_info(":: layer " + std::to_string(layer) + " summary:\n    candidate=" + std::to_string(candidate) + ", mined=" + std::to_string(mined) + ", new=" + std::to_string(new_rule) + ", metric=" + std::to_string(metric) + (!improved ? "(no improve)" : "") + ", no_improve=" + std::to_string(no_improve));

		if (improved) {
			best_metric = metric;
			best_rule_count = (u32)ruleset.rules.size();
		} else if (no_improve >= config.layer_patience) {
			break;
		}
	}

	const u32 k = (u32)ruleset.base.size(); ///< 预测值维度数(二分类/回归则k=1，多分类则k=classes)
	if (best_rule_count < ruleset.rules.size()) { ///< 取最优层模型
		ruleset.rules.resize(best_rule_count);
		ruleset.w.resize((size_t)best_rule_count * k);
	}
	log_info(":: train done, best metric=" + std::to_string(best_metric) + ".");

	return ruleset;
}

} // namespace lrmt
