/**
 * @file train.h
 * @brief 训练接口编排
 * @author ternaryop8479
 * @date 2026-11-15
 */

#ifndef DRG_INCLUDE_TRAIN_TRAIN_H
#define DRG_INCLUDE_TRAIN_TRAIN_H

#include "drg/train/binset.h"
#include "drg/train/common.h"
#include "drg/train/config.h"

namespace drg {

/**
 * @brief 训练流程编排
 * @param[in] config 训练配置&训练超参数
 * @param[in] binset 分桶后的数据集
 * @return 训练流程生成的规则集，若出现训练错误则返回空RuleSet
 */
RuleSet train(const TrainingConfig &config, const BinSet &binset);

} // namespace drg

#endif // DRG_INCLUDE_TRAIN_TRAIN_H
