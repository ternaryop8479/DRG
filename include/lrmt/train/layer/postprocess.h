/**
 * @file postprocess.h
 * @brief 每层后处理方法声明
 * @author ternaryop8479
 * @date 2026-11-15
 */

#ifndef LRMT_INCLUDE_TRAIN_LAYER_POSTPROCESS_H
#define LRMT_INCLUDE_TRAIN_LAYER_POSTPROCESS_H

#include "lrmt/train/binset.h"
#include "lrmt/train/common.h"
#include "lrmt/train/config.h"

namespace lrmt {

/**
 * @brief 在每层结尾对context和ruleset执行后处理，并生成下一层的LayerContext
 * @param[in] config 训练配置&训练超参数
 * @param[in] binset 分桶后的数据集
 * @param[out] ruleset 本层的LayerContext中的内容会被整理进ruleset
 * @param[out] context 下一层的LayerContext内容输出
 */
void layer_postprocess(const TrainingConfig &config, const BinSet &binset, RuleSet &ruleset, LayerContext &context);

} // namespace lrmt

#endif // LRMT_INCLUDE_TRAIN_LAYER_POSTPROCESS_H
