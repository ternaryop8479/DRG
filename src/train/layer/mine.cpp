/**
 * @file mine.cpp
 * @brief 每层规则挖掘方法实现
 * @author ternaryop8479
 */

#include "drg/train/layer/mine.h"
#include "drg/utils/logs.h"
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace drg {

void layer_mine(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context) {
	// alias
	u32 n_train = binset.num_train();
	u32 k = (u32)ruleset.base.size();
	const std::vector<u32> &tr = binset.train_rows();

	// 训练集上的预测值f_train
	std::vector<f64> f_train((size_t)n_train * k, 0.0);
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

		for (u32 i = rule.coverage.next(0); i != INVALID_NUM; i = rule.coverage.next(i + 1)) {
			for (u32 c = 0; c < k; ++c) {
				f_train[(size_t)i * k + c] += wr[c];
			}
		}
	}
	for (u32 i = 0; i < n_train; ++i) {
		for (u32 c = 0; c < k; ++c) {
			f_train[(size_t)i * k + c] += ruleset.base[c];
		}
	}

	// 损失函数一阶/二阶导g_train / h_train
	std::vector<f32> label(n_train); ///< 训练集样本标签y
	for (u32 i = 0; i < n_train; ++i) {
		label[i] = binset.label(tr[i]);
	}
	const f64 delta = compute_huber_delta(f_train.data(), label.data(), n_train, k, config.task, config.huber_q); ///< Huber阈值
	std::vector<f64> g_train((size_t)n_train * k, 0.0), h_train((size_t)n_train * k, 0.0);
	if (config.task == TaskType::Binary) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 p = 1.0 / (1.0 + std::exp(-f_train[i]));
			f64 r = std::fabs(p - (f64)label[i]);
			f64 w = (r <= delta) ? 1.0 : delta / r;
			g_train[i] = w * (p - label[i]) / (f64)n_train;
			h_train[i] = std::max(0.01, w * p * (1.0 - p)) / (f64)n_train;
		}
	} else if (config.task == TaskType::Regression) {
		for (u32 i = 0; i < n_train; ++i) {
			f64 r = std::fabs(f_train[i] - (f64)label[i]);
			f64 w = (r <= delta) ? 1.0 : delta / r;
			g_train[i] = w * (f_train[i] - label[i]) / (f64)n_train;
			h_train[i] = w / (f64)n_train;
		}
	} else { // Multiclass
		std::vector<f64> p(k);
		for (u32 i = 0; i < n_train; ++i) {
			f64 *z = &f_train[(size_t)i * k];
			f64 mx = *std::max_element(z, z + k), s = 0;
			for (u32 c = 0; c < k; ++c) {
				p[c] = std::exp(z[c] - mx);
				s += p[c];
			}
			for (u32 c = 0; c < k; p[c++] /= s)
				;

			u32 yi = (u32)label[i];
			for (u32 c = 0; c < k; ++c) {
				g_train[(size_t)i * k + c] = (p[c] - (c == yi ? 1.0 : 0.0)) / (f64)n_train;
				h_train[(size_t)i * k + c] = std::max(0.01, p[c] * (1.0 - p[c])) / (f64)n_train;
			}
		}
	}

	// FIM的单个候选项
	struct Candidate {
		u32 rule_id;
		u32 support;
	};

	const f64 lam = config.lambda; ///< L1 lambda
	const u32 min_support = std::max<u32>(2, (u32)(config.min_support * n_train)); ///< 最小支持度

	std::vector<Candidate> candidates; ///< FIM枚举的候选
	candidates.reserve(context.fim_range.size());
	for (u32 r : context.fim_range) { // push候选规则
		u32 support = ruleset.rules[r].coverage.count();
		if (support < min_support) {
			continue;
		}
		candidates.push_back({ r, support });
	}

	// 对候选按feat index和支持度排序，优先确保feat index升序，然后确保支持度降序
	// (feat index升序是为了防止搜索过程中出现重复规则，支持度降序是为了早停剪枝)
	std::sort(candidates.begin(), candidates.end(), [&](const Candidate &a, const Candidate &b) {
		u32 feat_a = ruleset.rules[a.rule_id].begin_feat, feat_b = ruleset.rules[b.rule_id].begin_feat; ///< feat A and B的index
		if (feat_a != feat_b) {
			return feat_a < feat_b;
		}
		return a.support > b.support;
	});

	std::multimap<f64, Rule> new_rules; ///< 本层的新规则
	f64 cur_min_gain = 0.0; ///< 当前保留的规则中最小的gain
	u32 no_improve = 0; ///< 用来标记是否无提升

	// 清理context
	context.new_rules.clear();
	context.new_rules_w.clear();

	// 执行搜索
	u32 node_count = 0;
	for (size_t i = 0; i < candidates.size() && no_improve < config.fim_patience; ++i) {
		const Rule &rule_i = ruleset.rules[candidates[i].rule_id]; ///< alias
		for (size_t j = i + 1; j < candidates.size() && no_improve < config.fim_patience; ++j) {
			const Rule &rule_j = ruleset.rules[candidates[j].rule_id]; ///< alias
			if (!(rule_i.end_feat < rule_j.begin_feat || rule_j.end_feat < rule_i.begin_feat)) { // 确保feat index单调递增
				continue;
			}

			u32 new_support = rule_i.coverage.and_count(rule_j.coverage);
			if (new_support < min_support) { // 支持度剪枝
				continue;
			}
			if (new_support == candidates[i].support || new_support == candidates[j].support) { // 闭集剪枝(行为和后面的coverage去重相同，但是这样可以节省一次位图AND和位图构造)
				continue;
			}

			BitSet new_coverage = rule_i.coverage & rule_j.coverage; ///< 新规则的覆盖

			u64 new_hash = new_coverage.hash(); ///< 新规则覆盖的HashCode
			if (context.coverage_hashes.count(new_hash)) { // 和历史规则的覆盖重复
				continue;
			}
			if (!context.new_coverage_hashes.insert(new_hash).second) { // 本层已经构造过了覆盖相同的规则
				continue;
			}

			std::vector<f64> G(k, 0.0), H(k, 0.0); ///< 新规则上损失函数的一阶/二阶导
			for (u32 s = new_coverage.next(0); s != INVALID_NUM; s = new_coverage.next(s + 1)) {
				for (u32 c = 0; c < k; ++c) {
					G[c] += g_train[(size_t)s * k + c];
					H[c] += h_train[(size_t)s * k + c];
				}
			}
			f64 gain = 0.0; ///< 新规则的Gain
			for (u32 c = 0; c < k; ++c) {
				f64 a = std::fabs(G[c]) - lam;
				if (a > 0.0) {
					gain += a * a / H[c];
				}
			}
			if (gain <= 0.0) {
				continue;
			}

			u32 prev_size = new_rules.size(); ///< 规则emplace前，new_rules的大小

			Rule new_rule; ///< 构造新的Rule(要么是简单赋值要么是移动构造，所以不需要先判断gain够不够)
			new_rule.lparent = candidates[i].rule_id;
			new_rule.rparent = candidates[j].rule_id;
			new_rule.literal = INVALID_NUM;
			new_rule.begin_feat = rule_i.begin_feat;
			new_rule.end_feat = rule_j.end_feat;
			new_rule.coverage = std::move(new_coverage);
			new_rules.emplace(gain, std::move(new_rule));

			++node_count;

			// 规则已经emplace了，如果禁用预算了就直接跳过Top-K削减和早停
			if (config.budget == 0) {
				continue;
			}

			// 削规则数
			while (new_rules.size() > config.budget) {
				new_rules.erase(new_rules.begin());
			}

			// (如果预算已经用完了的话)检查第budget条规则的gain是否发生变化(一直不发生变化就是要早停)
			if (prev_size < config.budget) {
				no_improve = 0;
			} else if (new_rules.begin()->first == cur_min_gain) {
				++no_improve;
			} else {
				no_improve = 0;
			}

			cur_min_gain = new_rules.begin()->first;
		}
	}
	if (no_improve >= config.fim_patience) {
		log_info("        mine early stopped. " + std::to_string(node_count) + " nodes searched.");
	}

	// 写入新规则
	context.new_rules.reserve(new_rules.size());
	for (auto &p : new_rules) {
		context.new_rules.emplace_back(std::move(p.second));
	}
	context.new_rules_w.assign(context.new_rules.size() * k, 0.0);
}

} // namespace drg
