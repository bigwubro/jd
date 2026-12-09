# 自动化脚本使用SOP

当前虚拟环境为 Python 3\.11\.9。

# 一、从零开始运行

### 1\. 准备环境

在项目根目录执行：

```Plain Text
cd E:\测试代码\AutoTest

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e .\ragas
pip install -r requirements.txt
```

仓库现有 `.venv` 已可直接使用。如果全新安装后提示缺包，说明当前 `requirements.txt` 没有完整记录所有运行依赖，需要按报错补装，例如 `openpyxl`、`pyyaml`、`python-dotenv`、`loguru`、`langchain-openai` 等。

### 2\. 配置环境变量

至少需要：

```Plain Text
$env:VIKNOW_ACCESS_TOKEN = "你的 Viknow Token"
$env:SILICONFLOW_API_KEY = "你的 SiliconFlow Key"
```

用途：

- `VIKNOW_ACCESS_TOKEN`：Stage 1 调用知识库/Agent 接口。

- `SILICONFLOW_API_KEY`：Stage 2、`citation`、`tool_call` 等模型评分。

- 如果只执行已有结果的普通 RAGAS 评分，可以按实际启用的阶段减少变量。

虽然项目根目录有 `.env`，但 `run_regression.py` 本身不主动加载它。VS Code 调试通常会加载 `.env`，直接在 PowerShell 中运行时，建议显式设置 `$env:...`。

### 3\. 准备一个数据集目录

2.0 以 \[仪表测试\]作为模板，只需要流水线配置和问答 CSV：

```Plain Text
config/新数据集/
├── testset.pipeline.yaml
└── 新数据集汇总.csv
```

1.0 数据集还需要 `知识库AI人工评估配置.yaml` 和
`新数据集知识库AI评估_测试组合.csv`。

问答 CSV 最少需要：

```Plain Text
user_input,reference
问题1,标准答案1
问题2,标准答案2
```

还可以增加：

- `synthesizer_name`：报告中的问题类型。

- `上下文类型`：报告中的上下文类型。

1.0 的测试组合 CSV：

```Plain Text
问题对CSV文件名,测试方法,知识库ID
新数据集汇总.csv,混合,实际知识库ID
```

一行代表一种“问答文件 × 测试方法 × 知识库”的组合；2.0 不使用此文件。

### 4\. 把数据集加入总控配置

修改 \[regression\_pipeline\.yaml \]：

```Plain Text
run:
  regression_root: outputs/回归测试
  run_id: null

datasets:
  - config/新数据集/testset.pipeline.yaml
```

需要执行哪个数据集就保留哪一行；前面加 `#` 就是停用。

### 5\. 启动回归

在 VS Code 的“运行和调试”中选择：

```Plain Text
AutoTest：一键回归（1.0/2.0自动分流）
```

配置入口位于 \[launch\.json\]。运行前同步修改其中的 `--run-id` 和 `--summary-excel` 文件名。

如需和旧任务比较：

```Plain Text
--old-run-id 回归测试260801 `
  --delta-threshold 0.3
```

`0.3` 表示新旧分数变化达到 0\.3 时，纳入变化/错题分析。

### 6\. 查看结果

输出结构大致为：

```Plain Text
outputs/回归测试/{run_id}/{dataset_id}/
├── run_metadata.yaml
├── resolved_pipeline.yaml
├── qa_data/
│   ├── source/
│   └── generated/
├── evaluation_data/
│   ├── input/
│   ├── scores/
│   ├── plots/
│   └── analysis/
├── logs/
└── xxx评估报告_YYYYMMDD.md
```

任务结束后还会生成：

- `--summary-excel` 指定的综合 Excel。

- `{run_id}/全部知识库指标均分.csv`。

- 各数据集的评分 CSV、图表、报告和错题分析。

---

# 二、launch\.json配置说明

```Plain Text
run:                                      # 本次回归的全局设置
  regression_root: outputs/回归测试       # 所有回归任务的输出根目录
  run_id: null                            # 任务名；null 时自动生成时间戳

datasets:                                 # 本次要执行的数据集列表
  - config/仪表测试/testset.pipeline.yaml # 一个数据集的一体化配置
  # - config/半导体/testset.pipeline.yaml # 加 # 表示不执行
```

命令行参数的优先级高于这里：

- `--run-id` 覆盖 `run.run_id`。

- `--regression-root` 覆盖 `run.regression_root`。

- `--dataset-dirs` 可以直接指定数据集目录，覆盖 `datasets`。

---

# 三、testset\.pipeline\.yaml配置说明

### 基本信息

```Plain Text
evaluation_version: "2.0"  # 必填；只能是 "1.0" 或 "2.0"
dataset_id: 仪表测试       # 输出目录名、报告中的数据集名称
```

- `1.0`：调用旧版 `answer_with_context` 流程。

- `2.0`：调用 `/api/v1/eval/runs`，保留 Agent trace、工具调用和引用信息。

- 两种版本可以同时写入总控 `datasets`，入口脚本会自动分流。

### 问答和报告元数据

```Plain Text
qa:
  source_qa_csv: 仪表测试汇总.csv
  question_type_column: synthesizer_name
  context_type_column: 上下文类型
  metadata_filename: 问答对_metadata.csv
```

- `source_qa_csv`：原始问答 CSV。相对路径以该数据集目录为基准，也支持列表。

- `question_type_column`：将哪一列作为报告中的“问题类型”。

- `context_type_column`：将哪一列作为“上下文类型”。

- `metadata_filename`：生成的报告元数据文件名。

### Stage 1：调用被测 RAG/Agent

```Plain Text
stage1_rag:
  enabled: true
  rounds: 3
  access_token_env: VIKNOW_ACCESS_TOKEN
  agent_model: 默认模型
  trace_name: AutoTest-2.0-仪表测试
  max_workers: 4
  timeout: 600
  retries: 2
  # api_url: http://example/api/v1/eval/runs
  # style: detailed
```

- `enabled`：是否生成知识库回答。第一次跑新任务通常必须为 `true`。

- `rounds`：2.0 的答案生成轮次。2.0 的问答文件直接读取 `qa.source_qa_csv`。

- `config_yaml`：仅 1.0 使用，用于配置问答文件、知识库组合和轮次。

- `access_token_env`：从哪个环境变量读取访问令牌。

- `agent_model`：2\.0 API 使用的 Agent 模型；1\.0 不使用该字段。

- `trace_name`：2.0 请求体中的 Langfuse trace 名称，可按数据集或测试任务自定义。

- 2.0 Stage 1 会把接口返回的 `langfuse_trace_id` 写入结果 CSV 的 `trace_id` 列，并随评分结果传递到错题和异常值 CSV。

- `max_workers`：并发请求数。

- `timeout`：单次请求超时秒数。

- `retries`：失败后的额外重试次数。

- `api_url`：可选，自定义 API 地址。

- `style`：可选，传递给接口的回答风格。

- 还支持 `date`、`log_level` 等可选覆盖。

### Stage 2：SiliconFlow 直答基线\(基本不用\)

### Stage 3：评分

```Plain Text
stage3_evaluate:
  enabled: true
  max_workers: 4
  timeout: 600
  metrics:
    - answer_correctness
    - context_metrics
    - reliability_metrics
    - relevance_metrics
    - professionalism_metrics
    - citation
    - tool_call
```

- `enabled`：是否执行评分。

- `max_workers`：评分并发数。

- `timeout`：评分任务超时秒数。

- `metrics`：本数据集默认执行的指标。

指标组会展开为：

#### 2\.0Tool Call 配置

```Plain Text
tool_call:
    context_column: context
    knowledge_search_top_k: 5
    video_time_tolerance_seconds: 5
    dimensions:
      - knowledge_search
      - video_inspect
      - image_inspect
      - text_inspect
    standard_answer: ""
```

- `context_column`：Stage 1 输出中保存 Agent trace/工具消息的列。

- `knowledge_search_top_k`：检查知识搜索结果时考虑前多少条。

- `video_time_tolerance_seconds`：视频定位允许的时间偏差。

- `dimensions`：启用的工具调用评分维度。

- `knowledge_search`：知识库搜索是否正确。

- `video_inspect`：视频查看调用及时间范围是否正确。

- `image_inspect`：图片查看调用是否合理。

- `text_inspect`：文本查看调用是否合理。

- 还支持 `knowledge_discover`、`list_video_segment`、`evidence_asr`、`evidence_ocr`。

- `standard_answer`：当前评分代码没有读取这个字段，现在没有实际效果，可忽略。

部分工具维度需要调用 SiliconFlow 模型，因此需要 `SILICONFLOW_API_KEY`。

#### 视频路径

```Plain Text
video_roots:
    - 'E:/example video/'
```

用于 `citation` 评分：脚本会到这些目录中查找引用的视频。没有本地视频或不执行 `citation` 时可以删除。

#### 评分任务

```Plain Text
jobs:
    - source: stage1:query_type=仪表测试,round=1
      target_name: 混合1.csv
```

- `source`：本次评分的输入来源。

- `query_type`：Stage 1 配置中的问题类别。

- `round`：答案生成轮次。

- `target_name`：评分结果文件名，写入 `evaluation_data/scores`。

也支持：

```Plain Text
source: stage2:某个输出文件.csv
```

每个 job 还可以单独设置 `metrics`，覆盖 Stage 3 顶层指标。

### Stage 4：报告（一般不改配置）

```Plain Text
stage4_report:
  enabled: true
  report_filename_template: 仪表测试知识库AI回答正确性评估报告_{date}.md
  report_date: null
  no_report: false
  # filename_map: report_filename_map.yaml
```

- `enabled`：是否生成元数据、图表和报告。

- `report_filename_template`：报告文件名；`{date}` 替换为运行日期。

- `report_date`：报告中显示的日期；`null` 使用当天日期。

- `no_report`：`true` 时只生成统计和图片，不生成 Markdown 报告。

- `filename_map`：评分文件名不符合“方法\+轮次\.csv”时，用映射文件告诉报告生成器如何识别。

---

### 例子

##### 1\.0

```YAML
dataset_id: 菠萝咕咾肉
evaluation_version: "1.0"

qa:
  source_qa_csv: 菠萝咕咾肉汇总.csv
  question_type_column: synthesizer_name
  context_type_column: 上下文类型
  metadata_filename: 问答对_metadata.csv

stage1_rag:
  enabled: false
  config_yaml: 知识库AI人工评估配置.yaml
  access_token_env: VIKNOW_ACCESS_TOKEN
  max_workers: 4
  timeout: 300
  retries: 2

stage2_siliconflow:
  enabled: false

stage3_evaluate:
  enabled: true
  model: "Qwen/Qwen3.6-35B-A3B"
  max_workers: 8
  timeout: 600
  video_roots:
    - "E:/example video/"
  metrics:
    - answer_correctness
    - context_metrics
    - reliability_metrics
    - relevance_metrics
    - professionalism_metrics
    - citation
  jobs:
    - source: stage1:query_type=菠萝咕咾肉,method=混合,round=1
      target_name: 混合1.csv

stage4_report:
  enabled: true
  report_filename_template: 菠萝咕咾肉知识库AI综合评估报告_{date}.md
  report_date: null
  no_report: false
```

##### 2\.0

```YAML
evaluation_version: "2.0"
dataset_id: 复杂问题

qa:
  source_qa_csv: 复杂问题.csv
  metadata_filename: 问答对_metadata.csv

stage1_rag:
  enabled: false
  rounds: 3
  access_token_env: VIKNOW_ACCESS_TOKEN
  agent_model: siliconflow:zai-org/GLM-5.2
  max_workers: 8
  timeout: 600
  retries: 2

stage2_siliconflow:
  enabled: false
  input_csv: stage1:round=1
  auto_split: true

stage3_evaluate:
  enabled: false
  max_workers: 8
  timeout: 600
  metrics:
    - answer_correctness
    - context_metrics
    - reliability_metrics
    - relevance_metrics
    - professionalism_metrics
    - citation
    - tool_call
  tool_call:
    context_column: context
    knowledge_search_top_k: 5
    video_time_tolerance_seconds: 5
    dimensions:
      #- knowledge_discover
      - knowledge_search
      - video_inspect
      - image_inspect
      - text_inspect
      #- list_video_segment
      #- evidence_asr
      #- evidence_ocr
    standard_answer: ""
  video_roots:
    - 'E:/example video/'
  jobs:
    - source: stage1:query_type=复杂问题,round=1
      target_name: 混合1.csv
    - source: stage1:query_type=复杂问题,round=2
      target_name: 混合2.csv
    - source: stage1:query_type=复杂问题,round=3
      target_name: 混合3.csv

stage4_report:
  enabled: true
  report_filename_template: 复杂问题知识库AI回答引用正确性评估报告_{date}.md
  report_date: null
  no_report: false

```

# 四、1.0 知识库AI人工评估配置\.yaml/\.csv

## 知识库AI人工评估配置\.yaml

```Plain Text
测试问答对文件:
  仪表测试:
    - config/仪表测试/仪表测试汇总.csv

测试方法与知识库配置文件: config/仪表测试/仪表知识库AI评估_测试组合.csv

答案生成轮次: 1
```

含义：

- `测试问答对文件`：问题类别到问答 CSV 列表的映射。

- `仪表测试`：问题类别名称，对应 Stage 3 的 `query_type=仪表测试`。

- 列表中的路径：这个类别要执行的问答文件。

- `测试方法与知识库配置文件`：指定问答文件、方法和知识库 ID 的组合 CSV（仅 1.0）。

- `答案生成轮次`：每个组合重复调用几轮，用于观察回答稳定性。

## xx知识库AI评估\_测试组合\.csv

必填3列

1\.问题对CSV文件名——填对应数据集csv

2\.测试方法——一般填混合

3\.知识库ID——填写1\.0问题对应的知识库ID。

> 这一 YAML 和组合 CSV 均仅供 1.0 使用；2.0 的输入 CSV 和轮次直接配置在 `testset.pipeline.yaml`。



# 五、数据集构建和功能简介

## 1\.0 输入CSV

#### stage1输入

最小可用表头：

```Plain Text
user_input,reference,did,attachments
```

## 1\.0 输出CSV

### stage1输出

### stage3输出

### 1\.0 Citation输出



---

## 2\.0 输入CSV

#### stage1输入

最小推荐表头：

```Plain Text
user_input,reference
```

### stage1工具调用标注输入

推荐完整表头：

```Plain Text
user_input,reference,chunk_id,lib_id,file_id,video_time,video_chunk,ocr_reference,asr_reference,synthesizer_name,上下文类型
```

## 2\.0 输出CSV

#### stage1输出

2\.0最终答案生成CSV会删除中间列`retrieved_contexts`，统一保留`context`。

#### stage3输出

#### 2\.0Citation输出

视频引用根据`citations`中的视频标识，在`video_roots`下查找对应MP4文件。

### 2\.0工具调用输出

只输出实际发生调用的工具：

```Plain Text
tool_call_score
{工具名}_score
{工具名}_call_count
```

例如：

```Plain Text
tool_call_score,knowledge_search_score,knowledge_search_call_count,video_inspect_score,video_inspect_call_count
```

另外生成：



# 六、注意事项

1\.构建2\.0评测代码时是依据1\.0的代码进行修改得到，2\.0部分地方话没有剪枝，但是不影响流程的实现。

2\.1\.0的工程指标接口返回只有token\_in/out/total\(stage1都还没有记录输出\),2\.0评测代码还不支持附件上传和多轮对话的评测。

3\.1\.0和2\.0的接口返回的数据格式不同，后续搭建新的评测流程时需要区分1\.0和2\.0，不要混淆
