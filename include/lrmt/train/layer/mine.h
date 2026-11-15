/**
 * @file lbfgs.h
 * @brief libLBFGS相关的代码封装和callback
 * @author ternaryop8479
 * @date 2026-11-15
 */

#ifndef LRMT_INCLUDE_TRAIN_LAYER_MINE_H
#define LRMT_INCLUDE_TRAIN_LAYER_MINE_H

#include "lrmt/train/binset.h"
#include "lrmt/train/common.h"
#include "lrmt/train/config.h"

namespace lrmt {

/**
 * @brief 在每层内对指定范围的规则进行组合与挖掘，并输出一个增量规则集
 * @param[in] config 训练配置&超参数
 * @param[in] binset 分桶后的数据集
 * @param[in] ruleset 已有的规则集
 * @param[out] context 增量规则集会被输出到context
 */
void layer_mine(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context);

} // namespace lrmt

#endif // LRMT_INCLUDE_TRAIN_LAYER_MINE_H
