# AutoTest

完整的一键回归配置、1.0/2.0 示例及 VS Code 运行方法请参阅 [AutoTest 自动化评估脚本使用指南](AutoTest_使用指南.md)。
基于RAGAS的自动化测试RAG系统脚本

## 项目简介
本项目是一个基于 RAGAS 框架的 RAG（Retrieval-Augmented Generation）系统自动化测试工具。通过生成测试数据集和评估指标，帮助您验证和优化 RAG 系统的性能。

## 安装步骤

### 1. 创建虚拟环境
```bash
python -m venv .venv
```

### 2. 激活虚拟环境
在 Windows 系统中：
```bash
.venv\Scripts\activate
```

在 Linux/macOS 系统中：
```bash
source .venv/bin/activate
```

### 3. 安装 RAGAS
从官方仓库克隆并安装 RAGAS 0.3.6 版本：
```bash
git clone https://github.com/explodinggradients/ragas.git
cd ragas
git checkout v0.3.6
pip install -e .
```

### 4. 安装项目依赖
```bash
pip install -r requirements.txt
```

### 5. 代码修改说明
考虑到中文分词计数差异和 RAG 长输出文本场景下的测试性能问题，可能需要对 ragas 库的代码进行手动修改。具体修改内容请参考项目文档或联系维护者。

## 使用方法

### 运行版本化回归评测

所有评测流程现在位于同一个仓库。每个 `testset.pipeline.yaml` 通过
`evaluation_version` 选择流程：

```yaml
dataset_id: 示例数据集
evaluation_version: "1.0"  # 原 AutoTest 流程

stage3_evaluate:
  enabled: true
  metrics:
    - answer_correctness
    - context_metrics
    - reliability_metrics
    - relevance_metrics
    - professionalism_metrics
```

或：

```yaml
dataset_id: 视频与扩展指标数据集
evaluation_version: "2.0"  # AutoTest-video-2.0 流程

stage3_evaluate:
  enabled: true
  metrics:
    - answer_correctness
    - context_metrics
    - reliability_metrics
    - relevance_metrics
    - professionalism_metrics
    - citation
    - tool_call
```

`evaluation_version` 是必填字段。版本、指标、并发数和超时等评测参数均以
当前数据集的 `testset.pipeline.yaml` 为准，不再合并额外的版本默认 YAML。

1.0 支持以下基础指标：`answer_correctness`、`context_precision`、
`evidence_consistency`、`all_citation_completeness`、`question_coverage`、
`requirement_alignment`、`answer_professionalism`。也可以使用示例中的四个
指标组；指标组会在运行时展开，列表中未配置的指标不会执行。

1.0 还支持可选的 `citation` 视频引用评测。启用后，Stage 1 会将
`answer.metadata.video_refs` 写入 CSV 的 `video_refs` 列，并原样保留回答中的
`[videoref:片段序号:起止秒]` 标记；Stage 3 在常规指标完成后运行
`scripts/evaluate_video_qa.py`，追加视频引用准确度、OCR、时序和跨模态评分。
数据集需在 `video.sources` 中配置 `video_id` 到本地路径或 URL 的映射。
运行该指标前还需设置环境变量 `SILICONFLOW_API_KEY`，并确保系统可调用
`ffmpeg`。

`config/regression_pipeline.yaml` 可以同时列出 1.0 和 2.0 数据集：

```bash
python scripts/run_regression.py \
  --config-yaml config/regression_pipeline.yaml \
  --summary-excel outputs/regression_summary.xlsx
```

每个数据集输出目录会生成 `run_metadata.yaml` 和
`resolved_pipeline.yaml`，用于记录实际使用的版本和最终配置。

回归任务会逐条保存 Stage 1 和 Stage 2 的样本检查点到各数据集的
`qa_data/generated/.checkpoints/`。无显式 `run_id` 时，脚本会在检测到相同配置的
未完成任务后自动复用其 `run_id`；显式指定 `--run-id` 时，重启需使用相同 ID。
已成功完成且输入内容未变化的样本会跳过，失败、未完成或输入已变化的样本会重跑。
需要全量重新生成回答时，请使用新的 `run_id`。

Stage 1 也按版本分流：1.0 使用 `scripts/answer_with_context_RAG.py`
及旧版 `answer_with_context` 请求体；2.0 使用
`scripts/answer_with_context_RAG_v2.py` 及 `/api/v1/eval/runs` 请求体。

### 建立测试集

#### 步骤 1：准备知识文本
1. 准备好 RAG 系统的知识文本（推荐转为 `.md` 格式）
2. 将文本文件放在一个目录下（例如 `./docs/`）
3. 在 `config.yaml` 中修改 `testset_builder.directory` 的值为您的知识文本目录路径

#### 步骤 2：生成测试集
```bash
python build_test_dataset.py
```
生成的测试集（CSV 文件）将保存在 `config.yaml` 中 `testset_builder.output` 指定的文件路径。

### 计算评估指标

#### 步骤 1：准备测试数据
基于生成的测试集，使用您的 RAG 系统生成回答与检索到的上下文，并更新至测试结果 CSV 文件。

#### 步骤 2：运行评估
1. 在 `config.yaml` 的 `testset_evaluator` 部分配置输入输出文件路径
2. 运行评估脚本：
```bash
python evaluate.py
```

## 配置文件说明
项目使用 `config.yaml` 文件进行配置，主要包含以下部分：
- `testset_builder`: 测试集生成相关配置
- `testset_evaluator`: 评估指标计算相关配置
  - `correctness_only`:是否只使用回答正确性这一指标。通常用于对比RAG系统与其他方法的回答正确性指标的测试。

## 文件结构
```
AutoTest/
├── build_test_dataset.py  # 测试集生成脚本
├── evaluate.py           # 1.0 评估器
├── evaluate_v2.py        # 2.0 扩展评估器
├── config.yaml          # 配置文件
├── config/               # 各数据集的 testset.pipeline.yaml
├── scripts/
│   ├── run_regression.py        # 统一回归入口
│   ├── run_regression_v2.py     # 2.0 流程实现
│   └── evaluate_video_qa.py     # 1.0 citation/视频引用评测
├── persona.json         # 角色配置文件
├── requirements.txt     # 项目依赖
├── README.md           # 项目说明文档
└── test/               # 测试相关文件
```

## 许可证
本项目基于 LICENSE 文件中指定的许可证进行分发。
