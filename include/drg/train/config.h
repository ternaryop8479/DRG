/**
 * @file config.h
 * @brief 训练配置&超参数结构体声明
 * @author ternaryop8479
 */

#ifndef DRG_INCLUDE_TRAIN_CONFIG_H
#define DRG_INCLUDE_TRAIN_CONFIG_H

#include "drg/basic/metric.h"
#include "drg/basic/types.h"

namespace drg {

/**
 * @brief 任务类型枚举
 */
enum class TaskType {
	Binary, ///< 二分类
	Regression, ///< 回归
	Multiclass ///< 多分类
};

/**
 * @brief 训练超参数
 */
struct TrainingConfig {
	// 分箱配置
	u16 max_bin = 4; ///< 最大桶数

	// FIM配置
	f32 min_support = 0.002f; ///< 最小支持度
	u32 budget = 10000; ///< 每层挖掘输出预算(每层FIM最多返回budget条新组合)
	u32 fim_patience = 2000; ///< 连续搜索fim_patience个节点，候选堆顶gain仍未提高则早停
	bool mine_literals = false; ///< 是否允许字面量规则(即仅由单个特征组成的规则)被无条件加入每层FIM的候选

	// 层配置
	u32 layers = 0; ///< 最大迭代层数，设置为0则会被自动调整为4*log_2(特征维度数)
	u32 layer_patience = 3; ///< 连续layer_patience层无metric收益则早停

	// OWL-QN配置
	u32 max_iter = 200; ///< 最大迭代步数
	u32 eval_every = 5; ///< 每eval_every步评估一次metric
	u32 lbfgs_patience = 5; ///< 连续lbfgs_patience次评估无提升则早停
	u32 m = 6; ///< 历史窗口大小
	u32 max_linesearch = 40; ///< 每次外层迭代线搜索回溯上限
	f32 lambda = 1.75e-3f; ///< L1 Lambda
	f32 epsilon = 1e-5f; ///< 梯度收敛容差
	f32 huber_q = 0.9f; ///< Huber稳健化分位数，值域[0, 1]，设为0(或<=0)则禁用，越小则被视为离群(降权)的样本越多

	// Metric配置
	MetricFunction metric_function = BuiltinMetrics::ROC_AUC; ///< metric评估函数
	MetricDirection metric_direction = MetricDirection::Greater; ///< metric迭代方向

	// 任务配置
	TaskType task = TaskType::Binary; ///< 任务类型
	u32 classes = 1; ///< 类别数，仅多分类起效
};

} // namespace drg

#endif // DRG_INCLUDE_TRAIN_CONFIG_H
