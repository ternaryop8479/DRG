/**
 * @file lbfgs.cpp
 * @brief libLBFGS相关的代码实现和callback实现
 * @author ternaryop8479
 * @date 2026-11-21
 */

#include "lrmt/train/layer/lbfgs.h"
#include "lbfgs.h"
#include "lrmt/basic/types.h"
#include "lrmt/utils/logs.h"
#include <cmath>
#include <string>

namespace lrmt {

lbfgsfloatval_t lbfgs_callback::evaluate(void *inst, const lbfgsfloatval_t *x, lbfgsfloatval_t *g, const int n, lbfgsfloatval_t) {
	LBFGSParam *param = static_cast<LBFGSParam *>(inst); ///< 输入参数

	// alias
	const u32 k = param->k, n_train = param->n_train;
	const RuleSet &ruleset = *param->ruleset;
	const std::vector<Rule> &new_rules = *param->new_rules;

	std::fill(param->f_train.begin(), param->f_train.end(), 0.0);

	// 计算param->f_train(即模型当前对各个样本(和各类)的预测)
	for (u32 r = 0; r < param->n_stable; ++r) { // 非本层新规则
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

		for (u32 i = rule.coverage.next(0); i != INVALID_NUM; i = rule.coverage.next(i + 1)) {
			for (u32 c = 0; c < k; ++c) {
				param->f_train[(size_t)i * k + c] += wr[c];
			}
		}
	}

	for (u32 r = 0; r < param->n_new; ++r) { // 本层新规则
		const Rule &rule = new_rules[r];
		if (rule.coverage.empty()) {
			continue;
		}

		const f64 *wr = x + r * k;
		for (u32 i = rule.coverage.next(0); i != INVALID_NUM; i = rule.coverage.next(i + 1)) {
			for (u32 c = 0; c < k; ++c) {
				param->f_train[(size_t)i * k + c] += wr[c];
			}
		}
	}

	for (u32 i = 0; i < n_train; ++i) {
		for (u32 c = 0; c < k; ++c) {
			param->f_train[(size_t)i * k + c] += ruleset.base[c];
		}
	}

	// Gradients
	param->p_train.assign((size_t)n_train * k, 0.0);
	if (param->config->task == TaskType::Binary) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 p = 1.0 / (1.0 + std::exp(-param->f_train[i]));
			f64 r = std::fabs(p - (f64)param->y_train[i]);
			f64 w = (r <= param->delta) ? 1.0 : param->delta / r; ///< Huber权重
			param->p_train[i] = w * (p - param->y_train[i]);
		}
	} else if (param->config->task == TaskType::Regression) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 e = param->f_train[i] - (f64)param->y_train[i];
			f64 r = std::fabs(e);
			f64 w = (r <= param->delta) ? 1.0 : param->delta / r; ///< Huber权重
			param->p_train[i] = w * e;
		}
	} else { // Multiclass
		std::vector<f64> p(k);
		for (u32 i = 0; i < n_train; ++i) {
			f64 *z = &param->f_train[(size_t)i * k];
			f64 mx = *std::max_element(z, z + k), s = 0;
			for (u32 c = 0; c < k; ++c) {
				p[c] = std::exp(z[c] - mx);
				s += p[c];
			}
			for (u32 c = 0; c < k; p[c++] /= s)
				;

			u32 yi = (u32)param->y_train[i];
			for (u32 c = 0; c < k; ++c) {
				param->p_train[(size_t)i * k + c] = p[c] - (c == yi ? 1.0 : 0.0);
			}
		}
	}

	std::fill(g, g + n, 0.0);
	for (u32 r = 0; r < param->n_new; ++r) {
		const Rule &rule = new_rules[r];
		if (rule.coverage.empty()) {
			continue;
		}

		f64 *gr = g + r * k;
		for (u32 i = rule.coverage.next(0); i != INVALID_NUM; i = rule.coverage.next(i + 1)) {
			for (u32 c = 0; c < k; ++c) {
				gr[c] += param->p_train[(size_t)i * k + c];
			}
		}
	}

	// Loss
	f64 loss = 0.0;
	if (param->config->task == TaskType::Binary) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 p = 1.0 / (1.0 + std::exp(-param->f_train[i]));
			f64 r = std::fabs(p - (f64)param->y_train[i]);
			p = std::max(1e-15, std::min(1.0 - 1e-15, p));
			f64 w = (r <= param->delta) ? 1.0 : param->delta / r; ///< Huber w
			loss -= w * (param->y_train[i] * std::log(p) + (1.0 - param->y_train[i]) * std::log(1.0 - p));
		}
	} else if (param->config->task == TaskType::Regression) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 e = param->f_train[i] - (f64)param->y_train[i];
			f64 ae = std::fabs(e);
			loss += (ae <= param->delta) ? 0.5 * e * e : param->delta * ae - 0.5 * param->delta * param->delta;
		}
	} else { // Multiclass
		std::vector<f64> p(k);
		for (u32 i = 0; i < n_train; ++i) {
			f64 *z = &param->f_train[(size_t)i * k];
			f64 mx = *std::max_element(z, z + k), s = 0;
			for (u32 c = 0; c < k; ++c) {
				p[c] = std::exp(z[c] - mx);
				s += p[c];
			}
			for (u32 c = 0; c < k; p[c++] /= s)
				;

			u32 yi = (u32)param->y_train[i];
			loss -= yi < k ? std::log(std::max(1e-15, p[yi])) : 0.0;
		}
	}

	return loss;
}

int lbfgs_callback::progress(void *inst, const lbfgsfloatval_t *x,
	const lbfgsfloatval_t *, lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t,
	int n, int k_iter,
	int) {
	LBFGSParam *param = static_cast<LBFGSParam *>(inst); ///< 输入参数
	if (k_iter % param->config->eval_every != 0) {
		return 0;
	}

	// alias
	const u32 k = param->k, n_val = param->n_val;
	const std::vector<u32> &va = param->binset->val_rows();

	// 初始化param->f_val(即验证集上的预测矩阵)
	std::fill(param->f_val.begin(), param->f_val.end(), 0.0);
	for (u32 q = 0; q < n_val; ++q) {
		for (u32 c = 0; c < k; ++c) {
			param->f_val[(size_t)q * k + c] = param->ruleset->base[c];
		}
	}

	// 计算param->f_val(对验证集进行预测)
	for (u32 r = 0; r < param->n_stable; ++r) { // 前层的规则
		const f64 *wr = &param->ruleset->w[(size_t)r * k];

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
			if (matches(*param->ruleset, *param->binset, r, va[q])) {
				for (u32 c = 0; c < k; ++c) {
					param->f_val[(size_t)q * k + c] += wr[c];
				}
			}
		}
	}
	for (u32 r = 0; r < param->n_new; ++r) { // 本层的新规则
		const Rule &rule = (*param->new_rules)[r];
		const f64 *wr = x + r * k;
		for (u32 q = 0; q < n_val; ++q) {
			if (matches(*param->ruleset, *param->binset, rule.lparent, va[q]) && matches(*param->ruleset, *param->binset, rule.rparent, va[q])) {
				for (u32 c = 0; c < k; ++c) {
					param->f_val[(size_t)q * k + c] += wr[c];
				}
			}
		}
	}

	// metric & improved & early stop评估
	f64 metric = compute_metric(param->f_val.data(), param->y_val.data(), param->n_val, param->k, param->config->task, param->config->metric_function);
	bool improved = (param->config->metric_direction == MetricDirection::Greater)
		? (metric > param->best_metric + param->config->epsilon)
		: (metric < param->best_metric - param->config->epsilon);
	param->no_improve += !improved;
	param->no_improve = (improved) ? 0 : param->no_improve;

	log_info("        lbfgs eval: iter=" + std::to_string(k_iter) + ", metric=" + std::to_string(metric) + (!improved ? "(no improve)" : "") + ", no_improve=" + std::to_string(param->no_improve));

	if (improved) {
		param->best_metric = metric;
		param->best_x.assign(x, x + n);
	} else if (param->no_improve >= param->config->lbfgs_patience) {
		param->early_stopped = true; // 这里原本是只有早停了才回滚所以标记了一下，但是后来改成始终回滚到最优一次迭代了，所以这里没有用
									 // 但是我懒得删qwq
		return 1;
	}

	return 0;
}

void layer_lbfgs(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context) {
	// alias
	const u32 k = (u32)ruleset.base.size(); ///< 输出维度
	assert(k > 0);
	const u32 nf = (u32)context.new_rules.size(); ///< 本层新规则数
	if (nf == 0) {
		return;
	}
	const u32 n_var = nf * k; ///< 优化目标总数

	std::vector<lbfgsfloatval_t> x(n_var, 0.0); ///< libLBFGS对所有本层的新规则设置的权重(result)

	LBFGSParam param; ///< LBFGSParam
	param.binset = &binset;
	param.config = &config;
	param.ruleset = &ruleset;
	param.new_rules = &context.new_rules;
	param.k = k;
	param.n_stable = (u32)ruleset.rules.size();
	param.n_new = nf;
	param.n_train = binset.num_train();
	param.n_val = binset.num_val();
	param.f_train.assign((size_t)param.n_train * k, 0.0);
	param.p_train.assign((size_t)param.n_train * k, 0.0);
	param.f_val.assign((size_t)param.n_val * k, 0.0);
	param.y_train.resize(param.n_train);
	param.y_val.resize(param.n_val);
	for (u32 i = 0; i < param.n_train; ++i) {
		param.y_train[i] = binset.label(binset.train_rows()[i]);
	}
	for (u32 i = 0; i < param.n_val; ++i) {
		param.y_val[i] = binset.label(binset.val_rows()[i]);
	}
	param.best_metric = NAN;
	param.best_x.assign(n_var, 0.0);

	{ // 计算Huber阈值
		std::fill(param.f_train.begin(), param.f_train.end(), 0.0);
		for (u32 r = 0; r < param.n_stable; ++r) {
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

			for (u32 i = rule.coverage.next(0); i != INVALID_NUM; i = rule.coverage.next(i + 1)) {
				for (u32 c = 0; c < k; ++c) {
					param.f_train[(size_t)i * k + c] += wr[c];
				}
			}
		}

		for (u32 i = 0; i < param.n_train; ++i) {
			for (u32 c = 0; c < k; ++c) {
				param.f_train[(size_t)i * k + c] += ruleset.base[c];
			}
		}

		param.delta = compute_huber_delta(param.f_train.data(), param.y_train.data(), param.n_train, k, config.task, config.huber_q);
	}

	{ // 构建初始参数(base)
		const std::vector<u32> &va = binset.val_rows();

		std::fill(param.f_val.begin(), param.f_val.end(), 0.0);
		for (u32 q = 0; q < param.n_val; ++q) {
			for (u32 c = 0; c < k; ++c) {
				param.f_val[(size_t)q * k + c] = ruleset.base[c];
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

			for (u32 q = 0; q < param.n_val; ++q) {
				if (matches(ruleset, binset, r, va[q])) {
					for (u32 c = 0; c < k; ++c) {
						param.f_val[(size_t)q * k + c] += wr[c];
					}
				}
			}
		}

		param.best_metric = compute_metric(param.f_val.data(), param.y_val.data(), param.n_val, k, config.task, config.metric_function);
		param.best_x = x;
	}

	lbfgs_parameter_t lbfgs_config;
	lbfgs_parameter_init(&lbfgs_config);
	lbfgs_config.orthantwise_c = config.lambda;
	lbfgs_config.orthantwise_start = 0;
	lbfgs_config.orthantwise_end = (int)n_var;
	lbfgs_config.linesearch = LBFGS_LINESEARCH_BACKTRACKING;
	lbfgs_config.max_iterations = (int)config.max_iter;
	lbfgs_config.max_linesearch = (int)config.max_linesearch;
	lbfgs_config.m = (int)config.m;
	lbfgs_config.epsilon = config.epsilon;

	lbfgsfloatval_t fx;
	int result = lbfgs((int)n_var, x.data(), &fx, lbfgs_callback::evaluate, lbfgs_callback::progress, &param, &lbfgs_config);
	(void)fx; // meishayong
	log_lbfgs_result(result);

	if (!param.best_x.empty()) { ///< 不管是否早停都取最优轮
		for (u32 i = 0; i < n_var; ++i) {
			x[i] = param.best_x[i];
		}
	}

	for (u32 r = 0; r < nf; ++r) {
		for (u32 c = 0; c < k; ++c) {
			context.new_rules_w[(size_t)r * k + c] = x[r * k + c];
		}
	}
}

void log_lbfgs_result(int retval) {
	switch (retval) {
	// 正常退出
	case LBFGS_SUCCESS:
	case LBFGS_STOP:
	case LBFGS_ALREADY_MINIMIZED:
		break;

	// DEBUG
	case LBFGSERR_MAXIMUMITERATION:
	case LBFGSERR_MAXIMUMLINESEARCH:
		log_debug("::[DEBUG] lbfgs (" + std::to_string(retval) + "): " + std::string(lbfgs_strerror(retval)));
		break;

	// WARN
	case LBFGSERR_CANCELED:
	case LBFGSERR_ROUNDING_ERROR:
	case LBFGSERR_MINIMUMSTEP:
	case LBFGSERR_WIDTHTOOSMALL:
		log_warn_error("::[WARN] lbfgs (" + std::to_string(retval) + "): " + std::string(lbfgs_strerror(retval)));
		break;

	default: // ERROR
		log_warn_error("::[ERROR] lbfgs failed (" + std::to_string(retval) + "): " + std::string(lbfgs_strerror(retval)));
		break;
	}
}

} // namespace lrmt
