# analyze_answer_correctness_plots.py 使用说明

本文档面向 AutoTest 项目的一般 git 用户，说明如何准备评测数据并运行回答正确性统计脚本。

脚本位置：[analyze_answer_correctness_plots.py](analyze_answer_correctness_plots.py)

---

## 1. 数据准备（目录、文件名、列名、一致性要求）

### 1.1 输入目录结构要求

脚本需要一个“输入目录”，目录中必须包含：

- `问答对_metadata.csv`
- 若干个评分结果 CSV（文件名满足“方法名+轮次数字”的格式，见 1.3）

默认输入目录为：

- `outputs/知识库AI人工评估1216`

你也可以通过参数 `--input_dir` 指定任意目录（见第 2 章）。

### 1.2 问答对_metadata.csv（分类信息表）

文件名必须是：

- `问答对_metadata.csv`

必须包含以下列（列名需完全一致，区分大小写）：

- `user_input`：问题文本（作为跨文件匹配的主键）
- `问题类型`
- `上下文类型`

编码建议：`UTF-8 with BOM`（即 `utf-8-sig`）。

### 1.3 评分结果 CSV（每轮次的评测输出）

#### 1.3.1 文件名格式

脚本会扫描输入目录下的 `*.csv`，并按以下规则识别“评分结果 CSV”：

- 文件名满足：`{测试方法}{轮次}.csv`
- 例如：`纯净1.csv`、`干扰语言2.csv`、`问题+上下文直答1.csv`

注意：

- `问答对_metadata.csv` 会被排除，不作为评分文件读取。
- 不符合上述命名规则的 CSV 会被忽略。

#### 1.3.2 评分结果 CSV 必要列

每个评分结果 CSV 必须包含以下列：

- `user_input`
- `answer_correctness`

其中：

- `answer_correctness` 会被转换为数值；无法转换的内容会变成空值（NaN），并在后续统计中被忽略。

可选列：

- `reference`：用于在报告的“测试集问题详情”表中填充“标准答案”。
  - 如果某些 CSV 没有 `reference` 列也没关系；脚本会尽量从存在 `reference` 的 CSV 里收集。

### 1.4 跨文件一致性要求（非常重要）

脚本通过 `user_input` 将 `问答对_metadata.csv` 与各轮次评分 CSV 进行匹配与合并。

因此必须满足：

- 同一个问题在所有文件中 `user_input` 文本必须**完全一致**
  - 包括：空格、标点、全角/半角、换行、大小写、末尾多余空格等

否则会出现：

- 脚本输出 `[WARN] ... 在 metadata 中未找到` 的警告
- 这些未匹配到分类信息的问题会被排除在“按问题类型/上下文类型”的统计之外（但仍可参与整体均分、直方图等不依赖分类的统计）

建议做法：

- 以 `问答对_metadata.csv` 中的 `user_input` 为唯一权威来源
- 生成各轮次 CSV 时直接复用相同的 `user_input` 字段，不要进行二次清洗/改写

---

## 2. 如何运行脚本（参数、产物、常见报错处理）

### 2.1 环境与依赖

在 AutoTest 项目中，建议使用项目自带的虚拟环境 `.venv`。

依赖包括：

- `pandas`
- `matplotlib`

如果你使用的是项目现有环境，通常无需额外操作；若环境缺依赖，请按项目的依赖管理方式安装（例如 `pip install -r requirements.txt`）。

### 2.2 最常用的运行方式（Windows PowerShell）

在项目根目录执行：

- 使用默认输入目录（`outputs/知识库AI人工评估1216`）：

  `& .\.venv\Scripts\python.exe .\analyze_answer_correctness_plots.py`

- 指定输入目录：

  `& .\.venv\Scripts\python.exe .\analyze_answer_correctness_plots.py --input_dir "C:\\path\\to\\your\\folder"`

### 2.3 参数说明

- `--input_dir`：输入数据目录
  - 默认：`outputs/知识库AI人工评估1216`

- `--output_dir`：图表输出目录
  - 默认：`{input_dir}/plots`

- `--report_date`：报告日期字符串
  - 格式：`YYYYMMDD`
  - 默认：当天日期

- `--no_report`：只生成图表，不生成 Markdown 报告

示例：

- 只出图不出报告，并把图输出到自定义目录：

  `& .\.venv\Scripts\python.exe .\analyze_answer_correctness_plots.py --no_report --output_dir "C:\\tmp\\plots"`

### 2.4 运行产物说明

脚本会生成：

1) 图表（PNG），输出到：

- 默认：`{input_dir}/plots`

常见图表包括：

- `all_methods_overall.png`：所有测试方法的整体均分对比
- `rag_methods_score_hist_grouped.png`：不同 RAG 方法得分分布（0.1 区间）合并分组柱状图
- `rag_methods_variance_hist_grouped.png`：不同 RAG 方法方差分布（0.1 区间）合并分组柱状图
- `rag_methods_by_question_type_grouped.png`：不同 RAG 方法按问题类型均分对比（合并图）
- `rag_methods_by_context_type_grouped.png`：不同 RAG 方法按上下文类型均分对比（合并图）

2) Markdown 报告，输出到：

- `{input_dir}/知识库AI回答正确性评估报告_{YYYYMMDD}.md`

报告中会引用 `plots/` 下的图片路径，因此不要在生成报告后随意移动图片文件夹。

### 2.5 常见报错与处理方法

- `输入目录不存在: ...`
  - 处理：检查 `--input_dir` 路径是否正确；注意 Windows 路径中的反斜杠与引号。

- `找不到 metadata: ...\问答对_metadata.csv`
  - 处理：确认输入目录下存在 `问答对_metadata.csv`，且文件名完全一致。

- `未找到符合命名规则的评分 CSV（例如 纯净1.csv）`
  - 处理：确认输入目录下存在形如 `{方法名}{数字}.csv` 的评分结果文件。

- `... 缺少列: ['user_input', 'answer_correctness']`
  - 处理：检查评分结果 CSV 表头；列名必须完全一致。

- 控制台出现 `[WARN] ... 在 metadata 中未找到`
  - 含义：评分 CSV 的 `user_input` 与 `问答对_metadata.csv` 里的 `user_input` 文本不完全一致。
  - 影响：这些问题不会进入“按问题类型/上下文类型”的统计。
  - 处理：统一 `user_input` 来源，确保文本完全一致（见 1.4）。

---

## 3. 可选：如何扩展/适配新的测试方法名称

脚本用常量列表控制“RAG 方法”与“所有方法”的展示顺序：

- `RAG_METHODS`
- `ALL_METHODS`

如果你新增了新的方法名（例如新的干扰类型或新的直答策略），只需要：

- 保证 CSV 文件名中的 `{测试方法}` 与脚本常量中的方法名完全一致
- 并把该方法名加入对应列表中（以便排序与绘图展示）
