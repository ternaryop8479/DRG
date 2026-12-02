/**
 * @file mine.h
 * @brief 每层规则挖掘方法声明
 * @author ternaryop8479
 * @date 2026-11-15
 */

#ifndef DRG_INCLUDE_TRAIN_LAYER_MINE_H
#define DRG_INCLUDE_TRAIN_LAYER_MINE_H

#include "drg/train/binset.h"
#include "drg/train/common.h"
#include "drg/train/config.h"

namespace drg {

/**
 * @brief 在每层内对指定范围的规则进行组合与挖掘，并输出一个增量规则集
 * @param[in] config 训练配置&超参数
 * @param[in] binset 分桶后的数据集
 * @param[in] ruleset 已有的规则集
 * @param[out] context 增量规则集会被输出到context
 */
void layer_mine(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context);

} // namespace drg

#endif // DRG_INCLUDE_TRAIN_LAYER_MINE_H
