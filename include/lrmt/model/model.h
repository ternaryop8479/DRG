/**
 * @file model.h
 * @brief 模型(用来推理&持久化存储)声明
 * @author ternaryop8479
 * @date 2026-12-01
 */

#ifndef LRMT_INCLUDE_MODEL_MODEL_H
#define LRMT_INCLUDE_MODEL_MODEL_H

#include "lrmt/basic/trie.h"
#include "lrmt/basic/types.h"
#include "lrmt/train/binset.h"
#include "lrmt/train/common.h"
#include <string>
#include <vector>

namespace lrmt {

const std::string LRMT_MODEL_MAGIC = "LRMT_MODEL_MGC_A"; ///< Model序列化魔数(A依旧代表第A版设计)

/**
 * @brief LRMT模型(用来推理&持久化存储)类型声明
 */
class Model {
public:
	Model() = default;

	/**
	 * @brief 从训练所得内容构建Model
	 * @param[in] ruleset train输出的规则集
	 * @param[in] binset 分桶数据(可以使用std::move以减少拷贝)
	 * @param[in] task 任务类型
	 * @return 构建完成的Model
	 */
	static Model build(const RuleSet &ruleset, BinSet binset, TaskType task);

	/**
	 * @brief 单样本推理
	 * @param[in] raw_features num_features维特征向量
	 * @return 模型预测数据(num_classes维，代表每类概率，二分类/回归则只有一个值)
	 */
	std::vector<f64> predict(const f64 *raw_features) const;

	/**
	 * @brief 批量推理
	 * @details 主要用于减少每个样本推理过程中的数据拷贝(like feats, predictions)
	 * @param[in] raw 行主序特征矩阵(n * num_features)
	 * @param[in] n 样本数
	 * @param[out] out 行主序预测矩阵(n * num_classes)
	 */
	void predict_batch(const f64 *raw, u32 n, f64 *out) const;

	/**
	 * @brief 序列化当前Model实例
	 * @return 序列化后按字节存储的字符串
	 */
	std::string serialize() const;

	/**
	 * @brief 反序列化Model到Model实例
	 * @param[in] s serialize()序列化后的字符串
	 * @return 反序列化后的Model，若格式有误则返回空Model
	 */
	static Model from_serialized(const std::string &s);

	u32 num_classes() const { ///< 模型类别数(二分类/回归则为1)
		return n_classes_;
	}
	u32 num_features() const { ///< 模型特征数量
		return n_features_;
	}
	u32 num_rules() const { ///< 模型中存储的规则树两
		return n_rules_;
	}
	TaskType task() const { ///< 模型任务类型
		return task_;
	}

private:
	BinSet binset_; ///< 分桶数据
	std::vector<SetTrie<u32, f64>> trie_; ///< 每类一个trie(n_classes_ = 1则只有一个)
	std::vector<f64> base_; ///< num_classes个base
	u32 n_classes_ = 1; ///< 类别数(二分类/回归则为1)
	u32 n_features_ = 0; ///< 特征数
	u32 n_rules_ = 0; ///< 规则数
	TaskType task_ = TaskType::Binary; ///< 任务类型

	/**
	 * @brief 按feat_index升序展开Rule的DAG到bin_index序列
	 * @param[in] ruleset 规则集
	 * @param[in] rule_index 规则在规则集中的索引
	 * @param[out] keys 展开后的bin_index(即SetTrie键)序列
	 */
	void expand_literals(const RuleSet &ruleset, u32 rule_index, std::vector<u32> &keys) const;
};

} // namespace lrmt

#endif // LRMT_INCLUDE_MODEL_MODEL_H
