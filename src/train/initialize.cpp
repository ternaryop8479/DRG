/**
 * @file initialize.cpp
 * @brief 训练数据初始化方法实现
 * @author ternaryop8479
 * @date 2026-11-21
 */

#include "lrmt/train/initialize.h"
#include "lbfgs.h"
#include "lrmt/train/layer/lbfgs.h"
#include "lrmt/utils/logs.h"
#include <algorithm>
#include <cassert>
#include <cmath>

namespace lrmt {

bool initialize(TrainingConfig &config, const BinSet &binset, RuleSet &ruleset, LayerContext &context) {
	assert(binset.num_features() != 0);
	if (config.layers == 0) {
		config.layers = std::max(1u, (u32)(4.0 * std::log2((f64)binset.num_features())));
	}

	// alias
	u32 k = (config.task == TaskType::Multiclass) ? config.classes : 1;
	u32 n_train = binset.num_train();
	u32 total_bins = binset.total_bins();
	const std::vector<u32> &tr = binset.train_rows();

	ruleset.rules.clear();
	ruleset.w.clear();
	ruleset.base.assign(k, 0.0);
	context.fim_range.clear();
	context.new_rules.clear();
	context.new_rules_w.clear();

	// 枚举所有桶并构建字面量规则
	for (u32 f = 0; f < binset.num_features(); ++f) {
		u32 off = binset.bin_offset(f);
		for (u32 b = 0; b < binset.num_bins(f); ++b) {
			u32 rid = (u32)ruleset.rules.size();
			Rule r;
			r.literal = off + b;
			r.lparent = r.rparent = rid;
			r.begin_feat = r.end_feat = f;
			r.coverage = BitSet(n_train);
			ruleset.rules.push_back(std::move(r));
		}
	}
	ruleset.w.assign((size_t)total_bins * k, 0.0);

	// 给所有字面量规则填充覆盖
	for (u32 i = 0; i < n_train; ++i) {
		for (u32 f = 0; f < binset.num_features(); ++f) {
			u32 g = binset.bin_at(tr[i], f);
			if (g != INVALID_NUM) {
				ruleset.rules[g].coverage.set(i);
			}
		}
	}

	// 构建所有字面量规则的base(基础权重)
	if (config.task == TaskType::Binary) {
		u32 pos = 0;
		for (u32 row : tr) {
			pos += binset.label(row) == 1.0f;
		}
		ruleset.base[0] = std::log((pos + 0.5) / (n_train - pos + 0.5));
	} else if (config.task == TaskType::Regression) {
		f64 s = 0;
		for (u32 row : tr) {
			s += binset.label(row);
		}
		ruleset.base[0] = s / n_train;
	} else { // Multiclass
		std::vector<u32> cnt(k, 0);
		for (u32 row : tr) {
			u32 c = (u32)binset.label(row);
			(c < k) ? ++cnt[c] : 0;
		}

		for (u32 c = 0; c < k; ++c) {
			ruleset.base[c] = std::log((cnt[c] + 0.5) / (n_train + 0.5 * k));
		}
	}

	{ // 给字面量规则运行一次调参
		std::vector<lbfgsfloatval_t> x((size_t)total_bins * k, 0.0);

		LBFGSParam param;
		param.binset = &binset;
		param.config = &config;
		param.ruleset = &ruleset;
		param.new_rules = &ruleset.rules;
		param.k = k;
		param.n_stable = 0;
		param.n_new = total_bins;
		param.n_train = n_train;
		param.n_val = binset.num_val();
		param.f_train.assign((size_t)n_train * k, 0.0);
		param.p_train.assign((size_t)n_train * k, 0.0);
		param.f_val.assign((size_t)param.n_val * k, 0.0);
		param.y_train.resize(n_train);
		param.y_val.resize(param.n_val);
		for (u32 i = 0; i < n_train; ++i) {
			param.y_train[i] = binset.label(tr[i]);
		}
		for (u32 i = 0; i < param.n_val; ++i) {
			param.y_val[i] = binset.label(binset.val_rows()[i]);
		}
		param.best_metric = NAN;
		param.best_x.assign(x.size(), 0.0);

		{ // 计算Huber阈值
			std::vector<f64> f0((size_t)n_train * k);
			for (u32 i = 0; i < n_train; ++i) {
				for (u32 c = 0; c < k; ++c) {
					f0[(size_t)i * k + c] = ruleset.base[c];
				}
			}
			param.delta = compute_huber_delta(f0.data(), param.y_train.data(), n_train, k, config.task, config.huber_q);
		}

		{ // 初始权重评估
			std::fill(param.f_val.begin(), param.f_val.end(), 0.0);
			for (u32 q = 0; q < param.n_val; ++q) {
				for (u32 c = 0; c < k; ++c) {
					param.f_val[(size_t)q * k + c] = ruleset.base[c];
				}
			}
			param.best_metric = compute_metric(param.f_val.data(), param.y_val.data(), param.n_val, k, config.task, config.metric_function);
			param.best_x = x;
		}

		lbfgs_parameter_t lbfgs_config;
		lbfgs_parameter_init(&lbfgs_config);
		lbfgs_config.orthantwise_c = config.lambda;
		lbfgs_config.orthantwise_start = 0;
		lbfgs_config.orthantwise_end = (int)x.size();
		lbfgs_config.linesearch = LBFGS_LINESEARCH_BACKTRACKING;
		lbfgs_config.max_iterations = (int)config.max_iter;
		lbfgs_config.max_linesearch = (int)config.max_linesearch;
		lbfgs_config.m = (int)config.m;
		lbfgs_config.epsilon = config.epsilon;

		lbfgsfloatval_t fx;
		int result = lbfgs((int)x.size(), x.data(), &fx, lbfgs_callback::evaluate, lbfgs_callback::progress, &param, &lbfgs_config);
		(void)fx; // meishayong
		if (result != LBFGS_SUCCESS && result != LBFGS_STOP) {
			if (result == LBFGS_ALREADY_MINIMIZED) {
				log_warn_error("::[WARN] lbfgs: " + std::string(lbfgs_strerror(result)));
			} else {
				log_warn_error("::[ERROR] lbfgs failed (" + std::to_string(result) + "): " + std::string(lbfgs_strerror(result)));
			}
		}

		if (!param.best_x.empty()) {
			for (size_t i = 0; i < x.size(); ++i) {
				x[i] = param.best_x[i];
			}
		}

		for (size_t i = 0; i < x.size(); ++i) {
			ruleset.w[i] = x[i];
		}
	}

	// 设置首层挖掘面向的对象(初始化LayerContext)
	context.fim_range.clear();
	for (u32 r = 0; r < total_bins; ++r) {
		if (!ruleset.rules[r].coverage.empty()) {
			context.fim_range.push_back(r);
		}
	}

	return true;
}

} // namespace lrmt
