/**
 * @file common.h
 * @brief 训练通用算法&数据结构声明
 * @node 此处声明的数据结构等内容不仅限于train模块自身使用
 * @author ternaryop8479
 */

#ifndef DRG_INCLUDE_TRAIN_COMMON_H
#define DRG_INCLUDE_TRAIN_COMMON_H

#include "drg/basic/bitset.h"
#include "drg/basic/metric.h"
#include "drg/basic/types.h"
#include "drg/train/binset.h"
#include "drg/train/config.h"
#include <unordered_set>
#include <vector>

namespace drg {

// 通用算法&数据结构

/**
 * @brief 规则DAG的节点
 */
struct Rule {
	u32 lparent; ///< 左父节点，即组成该规则的第一个组件规则
	u32 rparent; ///< 右父节点，即组成该规则的第二个组件规则
	BitSet coverage; ///< 该规则的覆盖
	u32 literal = INVALID_NUM; ///< literal不为INVALID_NUM的时候，当前Rule为字面量，literal存储该字面量的bin index
	u32 begin_feat; ///< 规则的第一个feat的feat index
	u32 end_feat; ///< 规则的最后一个feat的feat index
};

/**
 * @brief 训练输出的规则集(包含规则DAG&权重)
 */
struct RuleSet {
	std::vector<Rule> rules; ///< 规则数据
	std::vector<double> w; ///< 每条规则的权重，二分类或回归任务下w为朴素一维数组，多分类则为多维数组，宽度为类别数
	std::vector<f64> base; ///< 全局截距
};

/**
 * @brief 每层之间用于不同训练步骤间传递数据的上下文
 */
struct LayerContext {
	std::vector<u32> fim_range; ///< 用来标记需要参与本层FIM的Rule Index
	std::vector<Rule> new_rules; ///< 本层新挖掘出的规则
	std::vector<f64> new_rules_w; ///< 本层新挖掘出的规则的权重
	std::unordered_set<u64> coverage_hashes; ///< 不含本层新规则的所有规则的覆盖哈希值的表，用来去除重复coverage
	std::unordered_set<u64> new_coverage_hashes; ///< 本层所有新规则的覆盖哈希值的表
};

/**
 * @brief 检查行号为sample的样本是否匹配节点索引为rule_index的规则
 * @param ruleset 模型规则集
 * @param binset 模型分桶集合
 * @param rule_index 规则在规则DAG中对应的节点编号
 * @param sample 样本行号
 * @return 样本是否匹配规则，匹配则返回true，否则为false
 */
bool matches(const RuleSet &ruleset, const BinSet &binset, u32 rule_index, u32 sample);

/**
 * @brief 对原始predictions进行输出变换后计算metric
 * @param[in] predictions 当前模型对每个样本(的每类)的预测，行代表样本，纵代表当前模型(对各类的)预测
 * @param[in] labels 每个样本的标签
 * @param[in] n 样本数
 * @param[in] k predictions每个样本的预测维度，二分类/回归为1维，多分类维度数等于类别数
 * @param[in] task 任务类型(二分类/多分类/回归)
 * @param[in] metric metric评估函数(callback)
 * @return 当前模型在给定predictions上的metric
 */
f64 compute_metric(const f64 *predictions, const f32 *labels, u32 n, u32 k, TaskType task, MetricFunction metric);

/**
 * @brief 计算Huber稳健化的delta阈值
 * @param[in] predictions 当前模型对每个样本(的每类)的预测，行代表样本，纵代表当前模型(对各类的)预测
 * @param[in] labels 每个样本的标签
 * @param[in] n 样本数
 * @param[in] k predictions每个样本的预测维度，二分类/回归为1维，多分类维度数等于类别数
 * @param[in] task 任务类型(二分类/多分类/回归)
 * @param[in] q Huber分位数，<=0表示禁用
 * @return Huber损失的分段阈值delta，其中多分类恒返回1，禁用时返回正无穷
 */
f64 compute_huber_delta(const f64 *predictions, const f32 *labels, u32 n, u32 k, TaskType task, f64 q);

} // namespace drg

#endif // DRG_INCLUDE_TRAIN_COMMON_H
