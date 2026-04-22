# LetMeTalk MVP 技术方案

- 项目名称：LetMeTalk
- 文档类型：Technical Design
- 文档版本：v0.1
- 当前状态：Draft
- 更新时间：2026-04-22
- 对应产品文档：[PRD.md](./PRD.md)

## 1. 目标与边界

本文档用于把 PRD 中的 MVP 需求收敛为可落地的工程方案。本文档默认采用以下已经确认的 MVP 决策：

1. 首期只支持 `Python`
2. 首期只接入 `官方文档 + Migration Guide`
3. 首期采用 `CLI First`

### 1.1 MVP 目标

MVP 需要先跑通一个完整闭环：

1. 拉取并清洗官方资料
2. 切分并写入 Milvus
3. 根据用户问题做版本感知检索
4. 生成带适用范围和引用来源的回答

### 1.2 MVP 不做的内容

以下内容暂不纳入首期实现：

- Web UI
- GitHub Issues / Discussions
- JavaScript 支持
- 自动持续同步数据源
- 复杂 Agent 编排
- 用户系统与云端部署

## 2. 设计原则

MVP 的设计遵循以下原则：

1. 先正确，再复杂：优先保证版本一致性和引用可靠性，而不是堆更多花哨能力。
2. 先可复现，再自动化：首期允许半自动导入和手工配置来源，不急于做通用爬虫。
3. 先结构化，再生成：回答质量主要依赖检索和元数据，而不是完全依赖 Prompt。
4. 先一个主链路，再扩意图：先做标准问答链路，再扩到学习路线和迁移辅助。
5. 尽量保留原始资料：便于后续重建索引、调试切分和做评测。

## 3. 技术选型

### 3.1 技术栈

推荐首期采用以下技术：

- 语言：Python
- 向量数据库：Milvus Lite
- 检索编排：LangChain 生态 + 自定义检索逻辑
- CLI：Typer
- 数据建模：Pydantic
- 文档抓取：`httpx` + `BeautifulSoup4`
- 文本清洗：`trafilatura` 或自定义 HTML 提取逻辑
- 关键词检索：`rank-bm25` 或轻量本地倒排索引
- 日志与终端展示：`rich`

### 3.2 选型说明

1. `Milvus Lite` 适合 MVP 本地开发，不需要额外服务编排，与你当前仓库已有 `pymilvus[milvus-lite]` 依赖一致。
2. `LangChain` 适合做文档加载、嵌入调用、基础链路编排，但版本过滤和排序逻辑建议自己掌控，不要完全黑盒依赖默认 Retriever。
3. `CLI First` 可以最小成本完成闭环验证，避免前期把大量时间投入前端与交互状态管理。

### 3.3 工程建议

当前仓库 `pyproject.toml` 中使用的是 `>=3.14`。从工程稳妥性考虑，建议在真正进入实现前把运行时收敛到 `Python 3.11` 或 `3.12`，以降低第三方 AI 生态依赖的兼容性风险。

## 4. 总体架构

```mermaid
flowchart TD
    A["官方 Docs / Migration Guides"] --> B["抓取与清洗"]
    B --> C["结构化切分"]
    C --> D["Embedding 生成"]
    C --> E["本地处理产物 JSONL"]
    D --> F["Milvus Lite"]
    G["CLI 提问"] --> H["Query 解析"]
    H --> I["意图路由"]
    I --> J["版本过滤 + 混合检索"]
    J --> F
    J --> K["重排序"]
    K --> L["回答生成"]
    L --> M["结构化输出 + 引用"]
```

## 5. 模块划分

建议将系统拆成 6 个核心模块。

### 5.1 Source Registry

职责：

- 维护首期支持的数据源配置
- 描述每个来源的框架、语言、版本、文档类型、入口 URL

设计建议：

- 使用 `configs/sources.yaml` 维护来源配置
- 每个来源至少包含：
  - `source_id`
  - `framework`
  - `language`
  - `version`
  - `doc_type`
  - `seed_urls`
  - `authority_score`

MVP 建议的来源：

- `langchain_python_v1_docs`
- `langchain_python_v1_migration`
- `langgraph_python_v1_docs`
- `milvus_docs`
- `openai_api_docs`

### 5.2 Ingestion 模块

职责：

- 根据来源配置抓取网页
- 保存原始页面
- 提取正文
- 生成标准化文档对象

实现建议：

1. 首期不做通用站点爬虫，只抓已配置 URL 列表或 sitemap 展开的 URL。
2. 每个页面抓取后保留：
   - 原始 URL
   - 抓取时间
   - 原始 HTML 或 Markdown
   - 清洗后的正文
3. 将标准化后的文档保存到本地 `data/processed/documents/*.jsonl`

标准化文档对象建议字段：

- `doc_id`
- `source_id`
- `framework`
- `language`
- `version`
- `doc_type`
- `title`
- `source_url`
- `content`
- `heading_tree`
- `publish_date`
- `fetched_at`
- `authority_score`

### 5.3 Chunking 模块

职责：

- 将长文档切分为适合嵌入与检索的 Chunk
- 保留层级结构和上下文信息

切分策略建议：

1. 优先按标题层级切分，而不是纯字符长度切分。
2. 代码块不跨 Chunk 强拆。
3. Migration Guide 以“变更点”为最小切分单元。
4. 单个 Chunk 控制在约 `300-800 tokens` 的量级。
5. 相邻 Chunk 保留少量重叠，建议 `50-100 tokens`。

Chunk 元数据建议字段：

- `chunk_id`
- `doc_id`
- `source_id`
- `framework`
- `language`
- `version`
- `doc_type`
- `title`
- `heading_path`
- `source_url`
- `content`
- `authority_score`
- `publish_date`
- `chunk_order`

### 5.4 Indexing 模块

职责：

- 为 Chunk 生成向量
- 写入 Milvus 集合
- 维护本地处理产物

实现建议：

1. Chunk 处理完成后，先写入本地 `jsonl`，再写入 Milvus。
2. 本地产物用于：
   - 调试切分质量
   - 构建关键词索引
   - 未来重建向量索引
3. 嵌入模型通过抽象层调用，不在业务逻辑中写死厂商。

## 6. 存储设计

MVP 建议采用“两层存储”：

1. Milvus：负责向量检索和结构化过滤
2. 本地文件：负责保存原始文档、标准化文档、Chunk 和评测数据

### 6.1 本地目录建议

```text
data/
  raw/
    pages/
  processed/
    documents/
    chunks/
  eval/
    questions.jsonl
  cache/
configs/
  sources.yaml
milvus_db/
src/
  letmetalk/
```

### 6.2 Milvus 集合设计

首期建议只用一个主集合：`knowledge_chunks`

字段建议如下：

| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_id` | `VARCHAR` | 主键 |
| `embedding` | `FLOAT_VECTOR` | 向量字段 |
| `content` | `VARCHAR` | Chunk 文本 |
| `framework` | `VARCHAR` | 框架名 |
| `language` | `VARCHAR` | 语言，首期固定 Python |
| `version` | `VARCHAR` | 版本标签，例如 `v1`, `v1.x` |
| `doc_type` | `VARCHAR` | `docs` / `migration` |
| `source_id` | `VARCHAR` | 来源标识 |
| `title` | `VARCHAR` | 文档标题 |
| `heading_path` | `VARCHAR` | 标题路径 |
| `source_url` | `VARCHAR` | 原始链接 |
| `authority_score` | `FLOAT` | 来源权重 |
| `publish_ts` | `INT64` | 发布时间戳，可为空 |
| `chunk_order` | `INT64` | 在原文中的顺序 |

### 6.3 为什么先只用一个集合

因为首期重点是跑通检索闭环，而不是做复杂数据建模。单集合更容易：

- 简化入库逻辑
- 简化过滤逻辑
- 简化调试过程

后续如果需要再拆成多集合，例如：

- `knowledge_chunks`
- `learning_paths`
- `error_cases`

## 7. Query 解析与路由设计

Query 解析模块的目标是先判断“用户到底在问什么”，而不是马上生成回答。

### 7.1 解析字段

建议至少识别以下字段：

- `intent`
- `framework`
- `language`
- `target_version`
- `keywords`
- `error_text`
- `needs_clarification`

### 7.2 首期支持的意图

- `ask`
- `migrate`
- `learn`
- `troubleshoot`
- `compare`

### 7.3 识别方式

建议采用“规则优先 + LLM 补充”的轻量方案：

1. 先用规则抽取显式信息：
   - `LangChain`
   - `LangGraph`
   - `Milvus`
   - `OpenAI`
   - `v1`
   - `0.x`
   - `import error`
   - `ModuleNotFoundError`
2. 如果规则无法确定意图，再用小模型或主模型做一次结构化分类。

这样做的原因是：

- 版本和框架关键词往往是显式的
- 规则更稳定、可控、易调试
- 可以减少模型调用成本

## 8. 检索与排序设计

这是 MVP 最关键的模块，也是项目差异化最强的部分。

### 8.1 检索目标

不是“尽量找更多相关内容”，而是：

1. 找到正确框架的内容
2. 找到正确版本的内容
3. 优先返回权威来源
4. 尽量减少旧版内容污染

### 8.2 检索策略

建议采用三步检索：

1. 过滤
2. 召回
3. 重排序

#### 第一步：过滤

根据 Query 解析结果进行元数据过滤：

- `framework`
- `language`
- `version`
- `doc_type`

如果用户没有明确版本：

- 默认优先当前主版本
- 同时允许少量 Migration Chunk 参与召回，用于解释新旧差异

#### 第二步：召回

采用混合检索：

- 向量检索：处理概念理解、相似问题、自然语言表达
- 关键词检索：处理 API 名称、模块路径、报错文本

召回建议：

- 向量 `top_k = 8`
- BM25 `top_k = 8`
- 合并去重后进入重排序

#### 第三步：重排序

重排序分数建议由以下部分组成：

- 向量相似度分
- 关键词匹配分
- 权威分加权
- 版本匹配加权
- 文档类型加权

可用一个简单公式表示：

```text
final_score =
  vector_score * 0.45 +
  bm25_score * 0.25 +
  authority_score * 0.15 +
  version_match_score * 0.10 +
  doc_type_bonus * 0.05
```

首期不必追求最优参数，但要保证评分逻辑透明、可调。

### 8.3 意图驱动的排序偏好

不同意图下，排序偏好略有不同：

- `ask`：优先官方 Docs，其次 Migration
- `migrate`：优先 Migration，其次 Docs
- `learn`：优先 Overview / Getting Started / Core Concepts
- `troubleshoot`：优先与 API、模块路径、错误信息最接近的 Chunk

### 8.4 结果截断

最终传给生成器的上下文建议保留 `4-6` 个 Chunk，避免上下文过长引入噪声。

## 9. 回答生成设计

### 9.1 输出目标

回答生成器的目标不是“写得像聊天机器人”，而是输出一个可靠、结构化、可验证的答案。

### 9.2 推荐输出模板

对于版本敏感问题，固定输出以下结构：

1. 适用范围
2. 简短结论
3. 原因解释
4. 与旧版差异
5. 建议下一步
6. 参考来源

### 9.3 生成策略

建议使用“检索优先、生成约束”的方式：

1. 先向模型输入 Query 解析结果
2. 再输入筛选后的 Chunk
3. 明确要求：
   - 不要捏造未出现在上下文中的版本结论
   - 无法确认时要说不确定
   - 必须引用来源
   - 必须说明适用版本

### 9.4 不确定性处理

以下情况应触发澄清或保守回答：

- 用户同时提到多个框架但没说比较意图
- 用户提到“现在怎么写”但没指定框架
- 检索到的高分结果横跨多个版本且差异明显

策略：

- 优先只问一个最关键的澄清问题
- 如果不问也能回答，就明确说明默认假设

## 10. CLI 设计

首期建议 CLI 只支持少量高价值命令。

### 10.1 命令建议

```text
letmetalk ingest fetch --source langchain_python_v1_docs
letmetalk ingest build --source langchain_python_v1_docs
letmetalk ask "LangChain v1 里如何创建 agent？"
letmetalk ask "0.x 升级到 1.x 有哪些变化？" --intent migrate
letmetalk ask "我会 Python，想两周学会 Agent 开发" --intent learn
```

### 10.2 CLI 输出要求

- 终端输出尽量分段
- 引用来源要可读
- 调试模式下可显示：
  - Query 解析结果
  - 检索命中列表
  - 最终进入生成器的 Chunk

## 11. 目录结构建议

建议把当前仓库从单文件 demo 逐步演进为包结构：

```text
src/
  letmetalk/
    __init__.py
    cli.py
    config.py
    schemas/
      documents.py
      query.py
    ingestion/
      sources.py
      fetch.py
      normalize.py
      chunk.py
    indexing/
      embeddings.py
      milvus_store.py
      build_index.py
    retrieval/
      parser.py
      filters.py
      hybrid.py
      rerank.py
    generation/
      prompts.py
      answer.py
    evaluation/
      runner.py
      metrics.py
```

### 11.1 当前仓库的处理建议

当前已有的 [vdb_demo.py](</C:/Users/lau/PycharmProjects/letmetalk/src/vdb_demo.py>) 可以作为 Milvus 验证脚本保留，但不建议继续作为主入口扩展。

## 12. 推荐依赖

MVP 推荐逐步引入这些依赖：

- `langchain`
- `langchain-openai` 或你选择的模型提供方 SDK
- `pydantic`
- `typer`
- `rich`
- `httpx`
- `beautifulsoup4`
- `trafilatura`
- `rank-bm25`

引依赖策略建议：

1. 先只补齐入库和 CLI 需要的依赖
2. 再补齐问答与评测依赖
3. 不要一开始装完整个 LangChain 生态全家桶

## 13. 评测与调试设计

MVP 至少需要一个最小评测集。

### 13.1 评测集格式

建议用 `jsonl`，每条包含：

- `question`
- `intent`
- `framework`
- `expected_version`
- `expected_doc_type`
- `must_include_terms`

### 13.2 MVP 核心指标

- 版本一致性
- 引用覆盖率
- 检索相关性
- 回答结构完整度

### 13.3 调试抓手

调试时应记录：

- Query 解析结果
- 检索过滤条件
- 向量命中结果
- 关键词命中结果
- 重排序后的 Top N
- 最终回答引用了哪些 Chunk

## 14. 分阶段开发计划

### Phase 0：项目骨架

目标：

- 建立 `src/letmetalk` 包结构
- 增加 CLI 入口
- 增加配置文件与数据目录

交付：

- CLI 能启动
- Source Registry 可加载

### Phase 1：单来源入库闭环

目标：

- 先只接 `LangChain Python v1 Docs`
- 完成抓取、清洗、切分、Milvus 入库

交付：

- 能成功把一批文档写入 Milvus
- 能打印出入库统计信息

### Phase 2：标准问答链路

目标：

- 支持 Query 解析
- 支持混合检索
- 支持结构化回答

交付：

- `letmetalk ask "..."` 可返回带引用的回答

### Phase 3：版本感知增强

目标：

- 加入显式版本过滤
- 加入 Migration Guide
- 输出新旧差异说明

交付：

- 升级/迁移类问题能稳定返回版本化答案

### Phase 4：学习路线与评测

目标：

- 支持 `learn` 意图
- 增加评测集与基础指标

交付：

- 学习路线可生成
- 能运行基础评测

## 15. 已知风险

1. 文档站点结构可能不统一，导致抓取清洗成本高于预期。
2. 版本标签在官方文档中并不总是显式标注，需要部分人工配置。
3. 如果 Chunk 切分过粗，容易造成版本信息混入同一段上下文。
4. 如果完全依赖向量检索，API 名称与模块路径类问题会明显变差。
5. Python 版本过新可能带来依赖兼容性问题。

## 16. 当前最推荐的下一步

技术方案确定后，最值得立刻推进的不是 UI，而是第一个最小闭环：

1. 建立包结构和 CLI 入口
2. 配置一个来源：`LangChain Python v1 Docs`
3. 实现抓取、清洗、切分、Milvus 入库
4. 实现一个最小 `ask` 命令，只返回检索结果和来源

只要这一步跑通，项目就从“方案”进入“系统实现阶段”了。
