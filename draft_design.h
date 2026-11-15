#include <cmath>
#include <string>
#include <vector>

// 基本类型
typedef signed char i8;
typedef unsigned char u8;
typedef signed short i16;
typedef unsigned short u16;
typedef signed int i32;
typedef unsigned int u32;
typedef signed long long i64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef long double f128;

// 数值常量
constexpr f32 EPSILON32 = 1e-6f;
constexpr f64 EPSILON64 = 1e-16;
constexpr f128 EPSILON128 = 1e-18l;
constexpr u32 INVALID_NUM = ~0u;
constexpr u64 INVALID_NUM64 = ~0ull;

// Metric评估函数类型
using MetricFunction = f64 (*)(const f64 *predictions, const f32 *labels, u32 n, u32 classes);

// 内建のMetric评估函数
struct BuiltinMetrics {
	// 分类任务通用
	static f64 ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Accuracy，迭代方向Greater
	static f64 LOGLOSS(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< LogLoss，迭代方向Lesser

	// 二分类专用(predictions为n个sigmoid概率)
	static f64 ROC_AUC(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< ROC-AUC，迭代方向Greater
	static f64 PR_AUC(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< PR-AUC(AP)，迭代方向Greater

	// 多分类专用(predictions为n * k个softmax的概率矩阵)
	static f64 MACRO_F1(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Macro F1，迭代方向Greater
	static f64 BALANCED_ACCURACY(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< Balanced Accuracy，迭代方向Greater

	// 回归任务专用(predictions为每个样本的预测值)
	static f64 RMSE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< RMSE，迭代方向Lesser
	static f64 MAE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< MAE，迭代方向Lesser
	static f64 R2_SCORE(const f64 *predictions, const f32 *labels, u32 n, u32 classes); ///< R2 Score，迭代方向Greater
};

// Metric迭代方向
enum class MetricDirection {
	Greater,
	Lesser
};

// 任务类型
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
	u16 max_bin = 8; ///< 最大桶数

	// FIM配置
	f32 min_support = 0.005f; ///< 最小支持度
	u32 budget = 10000; ///< 每层挖掘输出预算(每层FIM最多返回budget条新组合)
	u32 fim_patience = 2000; ///< 连续搜索fim_patience个节点，候选堆顶gain仍未提高则早停

	// 层配置
	u32 layers = 0; ///< 最大迭代层数，设置为0则会被自动调整为4*log_2(特征维度数)
	u32 layer_patience = 3; ///< 连续layer_patience层无metric收益则早停

	// OWL-QN配置
	u32 max_iter = 200; ///< 最大迭代步数
	u32 eval_every = 5; ///< 每eval_every步评估一次metric
	u32 lbfgs_patience = 5; ///< 连续lbfgs_patience次评估无提升则早停
	u32 m = 6; ///< 历史窗口大小
	u32 max_linesearch = 40; ///< 每次外层迭代线搜索回溯上限
	f32 lambda = 3.0; ///< L1 Lambda
	f32 epsilon = 1e-4f; ///< 梯度收敛容差

	// Metric配置
	MetricFunction metric_function = BuiltinMetrics::ROC_AUC; ///< metric评估函数
	MetricDirection metric_direction = MetricDirection::Greater; ///< metric迭代方向

	// 任务配置
	TaskType task = TaskType::Binary; ///< 任务类型
	u32 classes = 2; ///< 类别数，仅多分类起效
};

// BitSet
class BitSet {
public:
	BitSet();
	explicit BitSet(u32 n);

	u32 n_bits() const; ///< 获取bit数

	void set(u32 i); ///< 将指定位置的bit置换为1
	void unset(u32 i); ///< 将指定位置的bit置换为0
	bool test(u32 i) const; ///< 获取指定位置的bit状态
	u32 next(u32 i) const; ///< 获取从i开始，下一个1的位置

	void clear(); ///< 将BitSet覆写为0
	u32 count() const; ///< 获取BitSet中1的个数
	bool empty() const; ///< 查询BitSet是否全部为0

	u32 and_count(const BitSet &bitset) const; ///< 获取两个BitSet的交集中1的个数
	bool and_count_ge(const BitSet &bitset, u32 threshold) const; ///< 判断两个BitSet交集中1的个数是否超过阈值

	BitSet operator&(const BitSet &b) const; ///< 获取两个BitSet的交集(按位AND)
	BitSet &operator&=(const BitSet &b); ///< 就地构造交集

private:
	std::vector<u64> bits_;
	u32 n_bits_;
};

// BinSet
class BinSet {
public:
	BinSet() = default;

	static BinSet from_raw(const f32 *features, const f32 *labels,
		u32 num_samples, u32 num_features,
		std::vector<u32> train_rows,
		std::vector<u32> val_rows,
		u16 max_bin); ///< 根据原始数据集分箱(等频分箱 or 原始值点分箱)

	u32 num_features() const; ///< 获取特征数量
	u32 total_bins() const; ///< 获取总bin数量(即字面量数)
	u32 num_bins(u32 feature) const; ///< 获取指定特征的bin数量

	u32 num_train() const; ///< 获取训练集样本数
	u32 num_val() const; ///< 获取验证集样本数
	const std::vector<u32> &train_rows() const; ///< 获取训练集样本所属的行编号的集合
	const std::vector<u32> &val_rows() const; ///< 获取测试集样本所属的行编号的集合
	f32 label(u32 sample) const; ///< 获取指定样本的标签

	u32 bin_offset(u32 feature) const;
	u32 bin_for(u32 feature, f32 raw_value) const; ///< 根据特征和该特征上的点得到其所属bin index
	u32 bin_at(u32 sample, u32 feature) const; ///< 根据样本和它的feat得到bin index

private:
	u32 num_features_ = 0; ///< 特征数量
	std::vector<u32> bins_; ///< bins_[sample * num_features_ + feature]="样本sample的特征feature的桶编号"
	std::vector<std::vector<f32>> cuts_; ///< 点分箱时每个点的值或等频分箱时的切点
	std::vector<u32> n_valid_bin_; ///< 有效桶数(不含缺省桶)
	std::vector<bool> is_exact_; ///< 是否使用点分箱
	std::vector<u32> bin_offset_;
	std::vector<f32> labels_; ///< 数据集中每个样本的标签
	std::vector<u32> train_rows_; ///< 训练集的标签/数据行编号
	std::vector<u32> val_rows_; ///< 验证集的标签/数据行编号
};

struct Rule {
	u32 lparent, rparent; ///< 左父节点和右父节点，即组成该Rule的两个Rule
	BitSet coverage; ///< 存储该规则的覆盖
	u32 literal = INVALID_NUM; ///< "lparent == rparent == 当前Rule Index"<=>"literal!=INVALID_NUM，且代表该字面量的Bin Index"
	u32 begin_feat, end_feat; ///< 该规则的起始Feat Index及结尾Feat Index
};

struct RuleSet {
	std::vector<Rule> rules; ///< 规则数据
	std::vector<double> w; ///< 每条规则的权重，二分类或回归任务下w为朴素一维数组，多分类则为多维数组，宽度为类别数
	std::vector<f64> base; ///< 全局截距
};

struct LayerContext {
	std::vector<u32> fim_range; ///< 用来标记需要参与本层FIM的Rule Index
	std::vector<Rule> new_rules; ///< 本层新挖掘出的规则
	std::vector<f64> new_rules_w; ///< 本层新挖掘出的规则的权重
};

// 全局信息初始化(初始化首层LayerContext及RuleSet，同时计算config中的自动参数)
bool initialize(const BinSet &binset, TrainingConfig &config, RuleSet &ruleset, LayerContext &context);

// 每层挖掘任务(将挖掘输出写入至LayerContext.new_rules)
void layer_mine(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context);

// 每层迭代
void layer_lbfgs(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, LayerContext &context);

// 后处理(清除无用规则位图、固化Rule、初始化下一层LayerContext等)
void layer_postprocess(const TrainingConfig &config, const BinSet &binset, RuleSet &ruleset, LayerContext &context);

// 训练编排
RuleSet train(const TrainingConfig &config, const BinSet &binset);

/*
暂时不写

// 推理&预测
std::vector<f64> predict(const TrainingConfig &config, const BinSet &binset, const RuleSet &ruleset, const std::vector<f64> &feats);

// 获取规则集所有Rule的字符串表示
std::vector<std::string> get_rules(const BinSet &binset, const RuleSet &ruleset);

*/
