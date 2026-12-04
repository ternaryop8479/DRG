/**
 * @file postprocess.cpp
 * @brief 每层后处理方法实现
 * @author ternaryop8479
 */

#include "drg/train/layer/postprocess.h"

namespace drg {

void layer_postprocess(const TrainingConfig &config, const BinSet &binset, RuleSet &ruleset, LayerContext &context) {
	const u32 k = ruleset.base.size(); ///< alias

	std::vector<u32> selected_new; ///< 本层被新挖掘出，且存在一个维度的权重不为0的规则
	for (u32 r = 0; r < (u32)context.new_rules.size(); ++r) {
		bool alive = false;
		for (u32 c = 0; c < k; ++c) {
			if (context.new_rules_w[(size_t)r * k + c] != 0.0) {
				alive = true;
				break;
			}
		}
		if (alive) {
			selected_new.emplace_back(r);
		}
	}

	std::vector<u32> selected_global; ///< 本层新规则在全局RuleSet中的rule index
	selected_global.reserve(selected_new.size());
	ruleset.rules.reserve(ruleset.rules.size() + selected_new.size());
	ruleset.w.reserve(ruleset.w.size() + selected_new.size() * (size_t)k);
	context.coverage_hashes.reserve(context.coverage_hashes.size() + selected_new.size());
	for (u32 nr : selected_new) {
		// 更新下一层context的coverage_hashes
		context.coverage_hashes.insert(context.new_rules[nr].coverage.hash());

		// 更新ruleset
		selected_global.emplace_back((u32)ruleset.rules.size());
		ruleset.rules.emplace_back(std::move(context.new_rules[nr]));
		for (u32 c = 0; c < k; ++c) {
			ruleset.w.emplace_back(context.new_rules_w[(size_t)nr * k + c]);
		}
	}

	// next_candidate = selected_global ∪ selected_global的组件规则(lparent ∪ rparent)
	std::vector<u32> next_candidate;
	next_candidate.reserve(selected_global.size() * 3 + (config.mine_literals ? binset.total_bins() : 0)); // 这里每条规则最多能多产生3条候选(自己+l/rparent)
	for (u32 g : selected_global) {
		next_candidate.emplace_back(g);
		const Rule &r = ruleset.rules[g];
		if (r.literal == INVALID_NUM) {
			next_candidate.emplace_back(r.lparent);
			next_candidate.emplace_back(r.rparent);
		}
	}
	if (config.mine_literals) { // 把字面量规则也加入到下一层的候选中
		for (u32 r = 0; r < binset.total_bins(); ++r) {
			if (!ruleset.rules[r].coverage.empty()) {
				next_candidate.emplace_back(r);
			}
		}
	}

	// 去除重复规则
	std::sort(next_candidate.begin(), next_candidate.end());
	next_candidate.erase(std::unique(next_candidate.begin(), next_candidate.end()), next_candidate.end());

	// 构造下一层LayerContext
	context.fim_range = std::move(next_candidate);
	context.new_rules.clear();
	context.new_rules_w.clear();
	context.new_coverage_hashes.clear();
}

} // namespace drg
