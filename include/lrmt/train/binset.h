/**
 * @file binset.h
 * @brief 分桶逻辑与数据结构声明
 * @author ternaryop8479
 * @date 2026-11-14
 */

#ifndef LRMT_INCLUDE_TRAIN_BINSET_H
#define LRMT_INCLUDE_TRAIN_BINSET_H

#include "lrmt/basic/types.h"
#include <string>
#include <vector>

namespace lrmt {

const std::string LRMT_BINSET_MAGIC = "LRMT_BINSET_MGC_A"; ///< BinSet序列化魔数，A代表第A版设计(26进制)

/**
 * @brief 预处理后的桶集合，用于整合数据集相关操作
 */
class BinSet {
public:
	BinSet() = default;

	/**
	 * @brief 根据原始数据集进行分箱
	 * @details 该函数会对每个特征分别进行等频分箱或基于原始值的点分箱(取决于每个特征有多少个不同的值，>max_bin则为等频分箱，否则为点分箱)
	 * @note 对于特征值，标记为NaN或Inf的会被忽略，若要表示一个能够参与训练的无效值，请使用除Nan和Inf以外的值
	 * @param[in] features 输入的特征矩阵，行代表样本，列代表特征
	 * @param[in] labels 标签矩阵，长度和features的行数相等，代表每个样本的标签
	 * @param[in] num_samples 样本数量
	 * @param[in] num_features 特征维度
	 * @param[in] train_rows 训练集中每个样本在features和labels中的行号(和val_rows无交集)
	 * @param[in] val_rows 验证集中每个样本在features和labels中的行号(和train_rows无交集)
	 * @param[in] max_bin 每个特征最多分多少个桶，最高为65535
	 * @return 分箱完成的BinSet，分箱失败则返回空BinSet
	 */
	static BinSet from_raw(const f32 *features, const f32 *labels,
		u32 num_samples, u32 num_features,
		std::vector<u32> train_rows,
		std::vector<u32> val_rows,
		u16 max_bin);

	std::string serialize() const; ///< 获取BinSet持久化数据的序列化字符串
	static BinSet from_serialized(const std::string &serialized_string); ///< 通过序列化字符串还原BinSet

	u32 num_features() const; ///< 获取特征数量
	u32 total_bins() const; ///< 获取总bin数量(即字面量数)
	u32 num_bins(u32 feature) const; ///< 获取指定特征的bin数量

	u32 num_train() const; ///< 获取训练集样本数(数据集操作)
	u32 num_val() const; ///< 获取验证集样本数(数据集操作)
	const std::vector<u32> &train_rows() const; ///< 获取训练集样本所属的行号的集合(数据集操作)
	const std::vector<u32> &val_rows() const; ///< 获取验证集样本所属的行号的集合(数据集操作)
	f32 label(u32 sample) const; ///< 获取行号为sample的样本的标签(数据集操作)

	u32 bin_offset(u32 feature) const; ///< 获取列号为feature的特征的起始bin index
	u32 bin_for(u32 feature, f32 raw_value) const; ///< 获取列号为feature的特征在raw_value点上的bin index
	u32 bin_at(u32 sample, u32 feature) const; ///< 获取行号为sample，列号为feature处的bin index(数据集操作)

private:
	bool has_dataset_ = false; ///< 用来标记当前BinSet实例是否持有数据集

	// 需要持久化序列化的内容(不包含数据集)
	u32 num_features_ = 0; ///< 特征数量
	std::vector<std::vector<f32>> cuts_; ///< 点分箱时每个点的值或等频分箱时的切点
	std::vector<u32> n_valid_bin_; ///< 有效桶数
	std::vector<bool> is_exact_; ///< 是否使用点分箱
	std::vector<u32> bin_offset_; ///< 每个特征的桶的起始bin index(每个特征的所有bin的bin index全部连续)

	// 不需要持久化的数据集相关内容(只有训练的时候用到)
	std::vector<u32> bins_; ///< bins_[sample * num_features_ + feature] = "样本sample的特征feature的桶编号"
	std::vector<f32> labels_; ///< 数据集中每个样本的标签
	std::vector<u32> train_rows_; ///< 训练集的标签/数据行编号
	std::vector<u32> val_rows_; ///< 验证集的标签/数据行编号
};

} // namespace lrmt

#endif // LRMT_INCLUDE_TRAIN_BINSET_H
