/**
 * @file lbfgs.h
 * @brief libLBFGS相关的代码封装和callback
 * @author ternaryop8479
 * @date 2026-11-29
 */

#ifndef LRMT_INCLUDE_TRAIN_LAYER_LBFGS_H
#define LRMT_INCLUDE_TRAIN_LAYER_LBFGS_H

#include "lrmt/basic/types.h"
#include "lrmt/train/binset.h"
#include "lrmt/train/common.h"
#include "lrmt/train/config.h"
#include <cmath>
#include <vector>
extern "C" {
#include <lbfgs.h>
}

namespace lrmt {

/**
 * @brief libLBFGS的callback参数结构体
 * @details libLBFGS的callback自定义参数需要传void*，所以这里用一个结构体把参数封装一下
 */
struct LBFGSParam {
	// 输入数据
	const BinSet *binset = nullptr; ///< 分箱后的数据集
	const TrainingConfig *config = nullptr; ///< 训练配置
	const RuleSet *ruleset = nullptr; ///< 已处理的规则集
	const std::vector<Rule> *new_rules = nullptr; ///< 本层新挖掘出的规则(还没有写入RuleSet)

	// 输入常量
	u32 k = 1; ///< 输出维度(二分类/回归为1，多分类为类别数)
	u32 n_stable = 0; ///< ruleset中的规则数
	u32 n_new = 0; ///< 本层参与调参的新规则数
	u32 n_train = 0; ///< 训练集样本数
	u32 n_val = 0; ///< 验证集样本数
	f64 delta = 1.0; ///< Huber稳健化阈值
	std::vector<f32> y_train; ///< 训练集样本标签
	std::vector<f32> y_val; ///< 验证集样本标签

	// workspace
	std::vector<f64> stable_f_train; ///< 不包含新规则的模型(base+w_已优化完成的规则)对训练集的预测
	std::vector<f64> stable_f_val; ///< 不包含新规则的模型(base+w_已优化完成的规则)对验证集的预测
	std::vector<f64> f_train; ///< 训练集各个样本的预测
	std::vector<f64> f_val; ///< 验证集各个样本的预测
	std::vector<f64> p_train; ///< 训练集各个样本的残差

	// 早停相关状态
	std::vector<f64> best_x; ///< 验证集metric最优时的x数组(即参与优化的规则(对每类)的权重)，用来手动回滚
	f64 best_metric = NAN; ///< 验证集当前最优metric
	u32 no_improve = 0; ///< 标记连续未改善的评估次数
	bool early_stopped = false; ///< 是否已触发早停
};

/**
 * @brief libLBFGS回调函数
 */
namespace lbfgs_callback {

	/**
	 * @brief libLBFGS的目标函数及梯度回调
	 * @param[in] inst 指向LBFGSParam，为参数指针
	 * @param[in] x 当前优化对象参数变量
	 * @param[out] g 梯度向量
	 * @param[in] n 优化对象总数
	 * @return 当前参数下的目标函数值f(x)
	 */
	lbfgsfloatval_t evaluate(void *inst, const lbfgsfloatval_t *x, lbfgsfloatval_t *g, const int n, lbfgsfloatval_t);

	/**
	 * @brief libLBFGS的进度回调函数，用于early stop
	 * @param[in] inst 指向LBFGSParam，为参数指针
	 * @param[in] x 当前优化对象参数变量
	 * @param[in] n 优化对象总数
	 * @param[in] k_iter 当前已迭代轮次
	 * @return 是否终止优化，返回非零早停，返回0继续迭代
	 */
	int progress(void *inst, const lbfgsfloatval_t *x,
		const lbfgsfloatval_t *, lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t, lbfgsfloatval_t, // 这里是用不到的参数
		int n, int k_iter,
		int); // 最后一个参数也用不到

} // namespace lbfgs_callback

/**
 * @brief 在每层内对LayerContext中的新规则进行调参
 * @param[in] config 训练超参数&配置
 * @param[in] binset 分桶后的数据集
 * @param[in] ruleset 已经训练完成的规则集
 * @param[out] context 每层上下文，新规则的参数会被写入此处
 */
void layer_lbfgs(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context);

/**
 * @brief 根据libLBFGS库lbfgs()的返回值输出日志(error/warn/debug)
 * @param[in] retval lbfgs()的返回值
 */
void log_lbfgs_result(int retval);

} // namespace lrmt

#endif // LRMT_INCLUDE_TRAIN_LAYER_LBFGS_H
