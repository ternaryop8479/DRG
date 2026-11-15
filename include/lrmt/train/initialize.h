/**
 * @file initialize.h
 * @brief 初始化训练数据用的方法
 * @author ternaryop8479
 * @date 2026-11-15
 */

#ifndef LRMT_INCLUDE_TRAIN_INITIALIZE_H
#define LRMT_INCLUDE_TRAIN_INITIALIZE_H

#include "lrmt/train/binset.h"
#include "lrmt/train/common.h"
#include "lrmt/train/config.h"

namespace lrmt {

/**
 * @brief 初始化训练数据(即RuleSet及LayerContext和部分TrainingConfig中未设置的参数)用于首层学习
 * @param[in] config 训练配置&训练超参数
 * @param[in] binset 分桶后的数据集
 * @param[out] ruleset 只包含原始字面量规则的规则集
 * @param[out] context 首层的LayerContext
 * @return 是否初始化成功，初始化成功则返回true，反之返回false
 */
bool initialize(const TrainingConfig &config, const BinSet &binset, RuleSet &ruleset, LayerContext &context);

} // namespace lrmt

#endif // LRMT_INCLUDE_TRAIN_INITIALIZE_H
