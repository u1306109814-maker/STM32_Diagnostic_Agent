# STM32 智能故障诊断 Agent

用于学习 Python、RAG、Tool Calling、Messages、Pydantic、Structured Output 和异常处理。
当前完成第 4.6 步，支持用已有知识库生成带可追溯引用的 RAG 回答。
支持以配置切换兼容 OpenAI Chat Completions 协议的供应商和模型。

## Directory

```text
STM32_Diagnostic_Agent/
├── .venv/                         # 项目虚拟环境，不纳入版本管理
├── .env.example                   # 本地配置模板，不含真实密钥
├── .gitignore
├── pyproject.toml                 # 包元数据、依赖及 pytest 配置
├── README.md
├── docs/
│   └── 交接记录.md                 # 修改范围、验证结果及未完成事项
├── data/
│   ├── knowledge/                 # 知识原始资料；附带少量标记为模拟的资料
│   │   ├── README.md
│   │   ├── simulated_startup.md
│   │   └── simulated_faults.txt
│   ├── chroma_db/                 # 运行建库后生成，已忽略，不纳入版本管理
│   └── mock/README.md             # 后续模拟设备数据
├── src/stm32_diagnostic_agent/
│   ├── __init__.py
│   ├── __main__.py                # 仅打印初始化状态
│   ├── config.py                  # 环境变量、.env 读取与 Pydantic 校验
│   ├── exceptions.py              # 配置及 LLM 安全异常
│   ├── llm/
│   │   ├── __init__.py            # 导出 LLMClient、create_chat_model
│   │   ├── client.py              # 创建 ChatOpenAI，同步调用并保留 AIMessage
│   │   └── check.py               # 显式运行的真实 API 连通性入口
│   ├── rag/
│   │   ├── __init__.py            # 导出文档加载、切分和配置接口
│   │   ├── loaders.py            # 多格式加载、文件摘要与芯片信息
│   │   ├── splitters.py          # 切分、位置 Metadata 和稳定 ID
│   │   ├── inspect.py            # 离线查看文本块的命令行入口
│   │   ├── settings.py           # 独立 Embedding 与 Chroma 配置
│   │   ├── embeddings.py         # LangChain Embeddings 接口和安全异常
│   │   ├── vector_store.py       # 本地持久化、幂等同步和向量复用
│   │   ├── build.py              # 真实向量及完整建库验证入口
│   │   ├── retrieval.py          # 向量检索流程及结果结构
│   │   ├── search.py             # 向量检索入口
│   │   ├── keyword.py            # BM25+ 关键词检索及词频索引
│   │   ├── hybrid.py             # 三种模式与加权 RRF
│   │   ├── compare.py            # 三种模式的命令行对比
│   │   ├── rerank_settings.py    # Rerank 独立配置
│   │   ├── reranker.py           # Cohere 与硅基流动 Rerank HTTP 适配
│   │   ├── result_control.py     # 重排、过滤和字符预算
│   │   ├── rerank_check.py       # 重排前后对比入口
│   │   ├── context.py            # 参考资料编号、来源映射与字符预算
│   │   ├── prompt.py             # RAG SystemMessage / HumanMessage
│   │   ├── citations.py          # 引用编号校验
│   │   ├── answer.py             # RAGAnswerer 与结果结构
│   │   └── ask.py                # RAG 问答联调入口
│   ├── tools/__init__.py          # 后续注册工具及处理工具调用
│   ├── messages/
│   │   ├── __init__.py            # 导出 MessageManager
│   │   ├── manager.py            # 内存历史、完整消息与工具 ID 关联
│   │   └── chat.py               # 固定两轮对话的手动验证入口
│   ├── agent/__init__.py          # 后续编排 Agent Loop
│   └── schemas/__init__.py        # 后续 Pydantic 模型与结构化输出
└── tests/
    ├── conftest.py                # 清理配置变量，阻断真实网络
    ├── test_config.py             # 配置校验、优先级及脱敏
    ├── test_llm.py                # Mock 调用、异常、内存 HTTP 协议测试
    ├── test_llm_check.py           # 连通性入口的离线测试
    ├── test_messages.py            # 历史、工具关联及会话隔离
    ├── test_messages_chat.py       # 两轮对话入口及 LLM 集成的离线测试
    ├── test_rag.py                 # 文档加载、切分、Metadata、稳定 ID 及异常测试
    ├── test_embeddings.py          # 独立配置、SDK 协议与错误脱敏
    ├── test_vector_store.py        # 确定性向量 + 真实 Chroma 持久化与更新
    ├── test_rag_build.py           # 真实验证入口的离线模拟测试
    ├── test_rag_search.py          # 检索、过滤、分数和失败路径测试
    ├── test_rag_hybrid.py          # 关键词、同步、融合和对比入口测试
    ├── test_rag_rerank.py          # 重排协议、结果控制和降级测试
    ├── test_rag_answer.py          # 上下文、引用、联调及异常测试
    └── README.md
```

采用 `src` 布局，使代码通过安装后的包导入，减少从当前目录意外导入源码的情况。
职责相近的功能先保留在一个模块中，后续有具体需求时再拆分文件。

## Environment

Python 要求为 3.12 或更高；本机初始化使用已验证的 Python 3.12.14（64 位）：

```text
C:\Users\hyh\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
```

系统 PATH 中的 `python` 为不可用的 WindowsApps 别名，且未找到 `py` 启动器。
因此当前直接使用虚拟环境解释器，不需要修改全局 PATH 或 PowerShell 执行策略：

```powershell
# 在项目根目录安装工程及开发依赖
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 仅输出初始化状态，不访问网络或设备
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent

# 检查依赖关系
.\.venv\Scripts\python.exe -m pip check
```

可选激活命令为 `.\.venv\Scripts\Activate.ps1`；激活不是运行工程的必要条件。
虚拟环境依赖上述基础 Python，不宜直接复制到其他电脑；Codex 运行时迁移或被清理后可能需要重建。
重建可使用任意满足版本要求的本地 Python：

```powershell
& '本地Python解释器的完整路径' -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

实际安装及检查结果见 [交接记录](docs/交接记录.md)。

## Dependencies

依赖统一维护在 `pyproject.toml`，不重复维护 requirements 文件。

| 依赖 | 版本范围 | 用途 |
| --- | --- | --- |
| Pydantic | `>=2,<3` | 配置校验与 SecretStr 密钥封装 |
| python-dotenv | `>=1,<2` | 解析本地 .env，不修改进程环境，不执行变量插值 |
| langchain-openai | `>=1,<2` | ChatOpenAI 模型客户端 |
| langchain-core | `>=1,<2` | BaseMessage、SystemMessage、HumanMessage、AIMessage、ToolMessage |
| openai | `>=2,<3` | ChatOpenAI 底层 SDK，项目直接引用其异常类型 |
| httpx | `>=0.28,<1` | 底层 HTTP 异常分类及 MockTransport 离线协议测试 |
| langchain-text-splitters | `>=1,<2` | 递归字符切分及 C 语言分隔符 |
| pypdf | `>=6,<7` | PDF 分页文本提取，测试中生成临时合成 PDF |
| markdown-it-py | `>=3,<5` | 识别 Markdown 标题及位置，忽略代码围栏内的伪标题 |
| langchain-chroma | `>=1,<2` | LangChain 的 Chroma 集成，用于本地 Collection 管理 |
| chromadb | `>=1,<2` | 本地持久化、预计算向量 upsert 与配置记录 |
| pytest（dev） | `>=8,<10` | 离线单元及模拟集成测试 |
| setuptools（构建） | `>=68` | 构建并以 editable 模式安装 `src` 包 |

此处是兼容版本范围，不是精确锁定文件；不同时间重建可能解析出不同版本。
只安装 LangChain 的模型集成及核心包，不安装完整 langchain 包，不引入
LangGraph、MCP、FastAPI 或 Docker。向量存储只使用本地 Chroma，不启动服务器。
模型密钥由用户自行配置，文档处理无需密钥。`langchain-community` 已停止维护，
本步未将其保留为依赖；使用核心 BaseLoader 接口及成熟 pypdf 完成轻量加载。

参考：[ChatOpenAI 集成文档](https://docs.langchain.com/oss/python/integrations/chat/openai)、[ChatOpenAI 接口](https://reference.langchain.com/python/langchain-openai/ChatOpenAI)、[Pydantic 文档](https://docs.pydantic.dev/latest/)。

## Configuration

在项目根目录复制模板，并由你在本地填写第三方供应商配置：

```powershell
Copy-Item .env.example .env
```

| 环境变量 | 是否必填 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | 是 | 供应商 API Key，不能为空或含首尾空白 |
| `LLM_BASE_URL` | 是 | HTTP/HTTPS API 基地址，按供应商文档填写（通常含 `/v1`），不填完整 `/chat/completions` 路径 |
| `LLM_MODEL` | 是 | 供应商模型标识，去除首尾空白后不能为空 |
| `LLM_TIMEOUT` | 否 | 超时秒数，默认 30；必须为有限正数，允许小数 |

`load_settings()` 默认读取当前工作目录的 `.env`；可传入文件路径，或传入
`None` 仅读进程环境变量。**同名进程环境变量优先**，即使它是空字符串也会覆盖文件值并校验失败。
文件不存在时允许仅依赖进程环境；文件存在但读取失败时明确报错。加载不修改 `os.environ`。
不使用 `OPENAI_API_KEY` 等其他变量作为配置兜底，也不默认选择 OpenAI 端点或模型。
URL 不允许包含用户名、密码、查询参数或片段，密钥仅通过 SDK 的认证参数传递。
`.env` 已加入忽略规则；不要提交、打印密钥或把密钥放入 URL。

`LLM_TIMEOUT` 传给 SDK 的 HTTP 请求超时，约束连接、读取等 I/O 等待，
不承诺整个调用在该秒数内结束。SDK 自动重试固定为 0，本步不实现重试策略。

## Interfaces

| 接口 | 职责 |
| --- | --- |
| `load_settings(env_file=".env") -> LLMSettings` | 读取配置并校验，不在模块导入时读取或创建客户端 |
| `create_chat_model(settings) -> ChatOpenAI` | 创建使用 Chat Completions 的客户端，不发请求 |
| `LLMClient(settings)` | 持有模型客户端，不维护历史 |
| `client.invoke(messages: Sequence[BaseMessage]) -> AIMessage` | 同步调用，返回同一个完整响应对象 |

调用示例（会发送真实 API 请求，需先完成本地配置）：

```python
from langchain_core.messages import HumanMessage, SystemMessage
from stm32_diagnostic_agent.config import load_settings
from stm32_diagnostic_agent.llm import LLMClient

client = LLMClient(load_settings())
response = client.invoke([
    SystemMessage(content="你是 STM32 学习助手。"),
    HumanMessage(content="请简要解释看门狗的作用。"),
])
# response 保留 content、tool_calls、response_metadata、usage_metadata 等字段。
# LLMClient 不执行工具调用，也不保存历史；多轮历史由 MessageManager 负责。
```

数据流：`.env / 进程环境` → `load_settings` → `LLMSettings` → `ChatOpenAI`；
`SystemMessage / HumanMessage 列表` → `LLMClient.invoke` → `ChatOpenAI.invoke`
→ `OpenAI 兼容 Chat Completions API` → **完整 AIMessage**。

`AIMessage` 保留的是 LangChain 解析后的标准字段；供应商私有扩展字段未必被
ChatOpenAI 保留。具体供应商是否兼容仍需真实测试确认，不能用 Mock 结果代替。

配置错误抛出 `ConfigurationError`，只报告变量名；无效消息输入抛出 `ValueError`。
客户端及请求错误抛出 `LLMError`，以 `code` 区分 `client_init`、`timeout`、
`connection`、`authentication`、`rate_limit`、`api_status`、`api_error`、
`unexpected` 和 `invalid_response`。异常不当作成功响应返回；本模块日志只记错误分类，
不记录配置、密钥、提示词、响应正文或底层异常 traceback。定位错误时按分类核对配置、
网络及供应商账户状态。不要启用 SDK 的请求调试日志或含敏感内容的自动追踪。

## Testing

默认测试完全离线，不依赖本地 `.env` 或真实 API Key：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

测试使用随机测试标记及 Mock 模型，并通过 `httpx.MockTransport` 在内存中
验证真实 ChatOpenAI/SDK 的请求序列化和响应解析；测试 fixture 阻断 socket 连接。
覆盖配置优先级与非法值、超时、网络、鉴权、限流、异常脱敏、完整 AIMessage
及连通性入口。消息测试另覆盖工具关联、历史清理、会话隔离，以及请求失败时保留真实历史。
实际运行结果见 [交接记录](docs/交接记录.md)。

配置好密钥、基地址及模型后，你可以从项目根目录单独运行真实连通性检查：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.llm.check
```

该命令发送一次简单请求，可能产生供应商费用，不连接硬件；成功返回 0，失败返回 1。
只输出安全状态提示，不输出响应正文。第 2 步真实 API 连通性已由用户执行并确认通过；
第 3 步开发不重复调用真实 API，也不将真实请求加入默认 pytest。

## Messages

`messages/manager.py` 提供统一的 `MessageManager`，仅管理单个会话的内存列表。
消息使用 LangChain 的 [SystemMessage、HumanMessage、AIMessage、ToolMessage](https://docs.langchain.com/oss/python/langchain/messages)。
不依赖数据库，不实现长期记忆、上下文压缩、工具执行器或 Agent Loop。本步不增加依赖。

| 接口 | 职责与返回值 |
| --- | --- |
| `MessageManager(system_message)` | 接收系统文本或完整 SystemMessage，建立独立历史 |
| `add_user_message(content) -> HumanMessage` | 添加非空用户文本 |
| `add_ai_message(message) -> None` | 接收完整 AIMessage，原样保存对象及全部字段 |
| `add_tool_result(content, *, tool_call_id) -> ToolMessage` | 添加对应待完成请求的结果，工具名从原请求获取；允许空结果文本 |
| `get_messages() -> list[BaseMessage]` | 返回有序历史的列表浅拷贝，可直接传给 LLMClient.invoke |
| `clear_history() -> None` | 清除全部对话、工具结果和待完成关联，仅保留最初系统消息 |

消息列表属于各自实例；不同实例不会共享内部历史列表或工具待办状态。
为保留完整模型消息，AIMessage 不重建、不转换为字符串。获取历史只复制列表，
其中消息对象仍是原对象，**调用方应视为只读，不直接修改已保存对象的字段**。
本管理器用于单线程顺序写入，不提供并发写保护。

工具关联使用 `AIMessage.tool_calls[*]["id"]`，而非 AIMessage 自身的 `id`。
同一批次的工具 ID 必须非空且唯一；仅允许为当前尚未完成的请求写入结果。
未知、已完成或其他会话的 ID 会被拒绝；多个工具结果可逆序补齐，但补齐前
不能插入新的用户或模型消息，以免破坏工具请求与结果的连续关系。
错误类型抛出 TypeError，非法内容或关联状态抛出 ValueError，且失败操作不部分写入历史。
`invalid_tool_calls` 保留原字段，不据此创建可关联请求，也不执行或修复它们。

以下仅演示消息存储与关联，工具请求和结果均手工模拟，不调用模型或工具：

```python
from langchain_core.messages import AIMessage
from stm32_diagnostic_agent.messages import MessageManager

history = MessageManager("你是 STM32 学习助手。")
history.add_user_message("查看模拟设备状态。")
response = AIMessage(content="", tool_calls=[{
    "name": "mock_status", "args": {}, "id": "call_demo", "type": "tool_call",
}])
history.add_ai_message(response)
history.add_tool_result("模拟状态：正常", tool_call_id=response.tool_calls[0]["id"])
# 后续可将 history.get_messages() 传给 LLMClient.invoke；此处不发送请求。
history.clear_history()  # 只保留系统消息
```

普通多轮对话的流转为：

```text
初始化             [System]
第一轮请求         [System, Human1] → LLMClient.invoke
保存完整回答       [System, Human1, AI1]
第二轮请求         [System, Human1, AI1, Human2] → LLMClient.invoke
保存完整回答       [System, Human1, AI1, Human2, AI2]
清空历史           [System]
```

消息管理器不发起模型调用，LLMClient 不保存历史。两者由调用方显式串联；
模型请求失败时不添加虚假的 AIMessage，已经提交的用户消息仍留在内存列表中。

## Multi-turn Check

先运行离线消息测试（无需 .env，不发送真实 API 请求）：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_messages.py tests/test_messages_chat.py
```

需要手动验证真实多轮对话时，在项目根目录沿用已配置的 `.env`，运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.messages.chat
```

入口固定执行两轮：先告知模拟设备编号 `DEMO-STM32-01`，再询问该编号，
每次都把当前完整历史传给现有 LLMClient，并输出用户问题和模型回答。
请观察第二轮能否正确回答该编号，最后是否显示“共 5 条消息（含系统消息）”。
退出码 0 表示两轮请求及消息存储完成，**不自动判定回答内容正确**，需人工确认。
入口遇到配置、请求或消息关联错误返回 1；若模型返回工具请求则停止，不执行工具或伪造结果。
该命令会真实调用模型两次，可能产生费用；本次开发未执行，由用户手动验证。
进程结束后内存历史丢弃；重新运行即为新会话。

## RAG Documents

第 4.1 步只处理原始文档与文本块，入口无需 `.env` 或 API Key。
`KnowledgeLoader` 实现 LangChain `BaseLoader` 接口，输出 `Document`；
`DocumentChunker` 使用 [LangChain 递归文本切分器](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)。
项目未采用已弃用的 [langchain-community](https://github.com/langchain-ai/langchain-community/issues/674)，
PDF 提取直接使用成熟 `pypdf`；文本文件由轻量加载器读取，避免加载无关依赖。

| 文件类型 | 加载和切分策略 | 定位信息 |
| --- | --- | --- |
| PDF | pypdf 提取，每页独立递归切分，不跨页重叠 | `page` 为从 1 开始的物理页号；`total_pages` 为原 PDF 总页数 |
| Markdown（.md/.markdown） | markdown-it-py 识别 ATX/Setext 标题，按实际章节区间再递归切分；围栏内伪标题不会成为章节 | `section_title`、`section_path`；保留标题和正文缩进，不重组或摘要 |
| TXT | 按段落、换行、中英文标点、空格依次递归切分 | 字符起止位置；章节未知 |
| C/H | LangChain 的 `Language.C` 分隔策略，按 C 结构与换行递归切分，不执行或编译代码 | 原文 `start_line`、`end_line`，均从 1 开始，含首尾行 |

文本文件须为 UTF-8（支持 BOM），换行统一为 LF；其余正文不改写。
PDF 的“原文”是 pypdf 提取的文本，不保证还原视觉布局、表格或阅读顺序，不提供 OCR。
空白页不输出块，但后续页面仍保留原物理页号；整个文件无可提取文本时明确报错。
未知章节、芯片和页码不推断，使用 `None`；不生成虚构技术信息。

| 核心接口 | 职责 |
| --- | --- |
| `KnowledgeLoader(knowledge_dir, chip_model=None, chip_models=None)` | 设置根目录和明确芯片配置，不从文件名或正文猜测型号 |
| `loader.load_file(path)` | 加载单文件；相对路径按知识根目录解析，只允许根目录内文件 |
| `loader.load_directory()` / `loader.load()` | 递归排序加载支持文件，返回原文单元列表；`lazy_load()` 提供标准迭代接口 |
| `ChunkingConfig(chunk_size=800, chunk_overlap=120)` | 校验整数配置，要求 `size > 0`、`0 <= overlap < size` |
| `DocumentChunker(config).split_documents(documents)` | 返回带稳定 ID 与 Metadata 的 Document 块，不修改原文输入 |

`chunk_size`、`chunk_overlap` 以 Python 字符数计量，不是 Token 数。
递归切分中的 overlap 是目标上限，受语义边界影响可能更少或为零；不跨 PDF 页或 Markdown 章节重叠。
保留原文子串，空白块不单独输出；超长代码结构仍可能被拆开，不保证每块为可编译函数。

代码使用示例（完全离线）：

```python
from stm32_diagnostic_agent.rag import ChunkingConfig, DocumentChunker, KnowledgeLoader

loader = KnowledgeLoader("data/knowledge")  # 默认芯片型号为 None
documents = loader.load_file("simulated_startup.md")
config = ChunkingConfig(chunk_size=160, chunk_overlap=30)
chunks = DocumentChunker(config).split_documents(documents)
print(chunks[0].id, chunks[0].page_content, chunks[0].metadata)
```

芯片型号支持统一显式值 `chip_model="STM32G070RBTx"`，也支持调用方审核后的相对来源映射
`chip_models={"manual.pdf": "STM32G070RBTx"}`。映射优先于统一值，未配置则为 `None`。
这只是用户提供的适用型号标记，不代表加载器核实了该文档与真实硬件的一致性。
示例资料明确标注为模拟资料，默认保持未知型号。

每个块使用 `Document.page_content` 保存文本，`Document.id` 与 `metadata["chunk_id"]` 相同。
Metadata 结构如下：

| 字段 | 含义 |
| --- | --- |
| `source` | 知识根目录相对路径，统一 `/` 分隔 |
| `file_type` | `pdf`、`markdown`、`txt`、`c` 或 `h` |
| `document_sha256` | 原始文件字节的 SHA-256 |
| `chip_model` | 显式或映射型号，未知为 `None` |
| `chip_model_source` | `explicit`、`mapping` 或 `unknown` |
| `chunk_index` | 从 0 开始的文件内块序号，PDF 跨页连续 |
| `page` / `total_pages` | PDF 物理页号 / 总页数；非 PDF 的 page 为 `None`，不添加 total_pages |
| `section_title` / `section_path` | 实际 Markdown 标题及层级；未知为 `None` / 空列表 |
| `char_start` / `char_end` | 从 0 开始的半开字符区间；相对规范换行后的文本，PDF 相对当前页提取文本 |
| `start_line` / `end_line` | C/H 包含式行号，其他类型为 `None` |
| `chunk_size` / `chunk_overlap` | 本次切分配置 |
| `pipeline_version` | 当前处理规则版本 `rag-v1` |
| `chunk_id` | 稳定的 64 位十六进制 SHA-256 |

ID 由规范 JSON 中的相对来源、类型、原文件摘要、芯片及其来源、页号、块序号、
字符区间、章节路径、切分配置、规则版本和实际块文本共同散列生成，不使用时间、随机数或绝对根路径。
同一输入重复运行 ID 不变，整体移动知识目录也不变；不同文件的相同内容不错误合并。
同一批次重复传入同一原文单元会去重；相同文件中处于不同位置的重复文本仍保留独立 ID。
文件内容、来源、配置或芯片标记改变时 ID 相应改变。
第 4.1 步加载/切分层不保存索引；第 4.2 步存储层使用这些 ID 处理去重、更新及旧块清理。

`DocumentLoadError` 提供 `source`、`code`，区分文件缺失、不是文件、不支持格式、
空文件、无可提取文本、读取/解析失败、目录错误及根目录越界。
显式加载未知后缀会报错；目录扫描只筛选支持后缀（包括本目录 README），其他格式不作为知识文档。
目录内任一支持文件失败即停止并报错，不以部分成功掩盖损坏文件；无支持文件也报错。

## RAG Check

运行离线自动化测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag.py
```

查看默认知识目录的块数、每块 ID、正文及 Metadata：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.inspect --chunk-size 160 --chunk-overlap 30
```

只查看一份模拟 Markdown：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.inspect --file simulated_startup.md --chunk-size 160 --chunk-overlap 30
```

`--knowledge-dir` 可切换知识根目录；`--chip-model` 可显式设置统一型号。
检查内容与 Metadata 是否对应、默认型号是否为 `null`，相同参数运行两次时 ID 是否一致。
命令成功退出 0，配置或文档处理失败退出 1，命令行参数格式错误由 argparse 返回 2。
该入口不生成或写回文件，不连接 API、真实设备或数据库。

## Embedding Configuration

Embedding 复用现有 `langchain-openai` 包的 [OpenAIEmbeddings 接口](https://docs.langchain.com/oss/python/integrations/embeddings/openai)，
配置位于 `rag/settings.py`，与 `config.py` 中的聊天配置相互独立。
只读取下列变量，不回退到 `LLM_*` 或 `OPENAI_*` 的密钥、模型与基地址。
在你已有的本地 `.env` 中补充配置，不要重新复制模板覆盖现有密钥：

```dotenv
EMBEDDING_API_KEY=填写向量服务密钥
EMBEDDING_BASE_URL=填写支持OpenAI-Embeddings协议的基地址
EMBEDDING_MODEL=填写实际向量模型名称
EMBEDDING_TIMEOUT=60
EMBEDDING_BATCH_SIZE=32
EMBEDDING_DIMENSION=
CHROMA_PERSIST_DIRECTORY=data/chroma_db
CHROMA_COLLECTION=stm32_knowledge
```

| 配置 | 规则 |
| --- | --- |
| EMBEDDING_API_KEY / BASE_URL / MODEL | 必填；密钥非空且无首尾空白，基地址仅 HTTP/HTTPS 且不含凭据、查询或片段 |
| EMBEDDING_TIMEOUT | 有限正数，默认 60 秒；SDK I/O 等待超时，不是整个建库任务的总时限 |
| EMBEDDING_BATCH_SIZE | 正整数，默认 32，控制模型请求的批量文本数 |
| EMBEDDING_DIMENSION | 可选正整数，只校验返回维度；留空自动发现，不向供应商请求降维 |
| CHROMA_PERSIST_DIRECTORY | 默认 data/chroma_db，相对路径基于当前工作目录 |
| CHROMA_COLLECTION | 默认 stm32_knowledge；项目约束为 3～63 字符、字母开头，仅字母/数字/下划线/连字符 |

进程变量覆盖 `.env`，不修改进程环境，不执行变量插值；空的可选维度表示自动发现。
聊天服务不一定提供 `/embeddings`，不能直接把聊天模型名称当作向量模型名称。
你需要另行确认供应商支持 OpenAI Embeddings 协议及所选模型。
不硬编码或打印密钥，不把 API Key 写入 Collection 配置。
SDK 自动重试固定为 0；关闭客户端分词和自动长文本切分，不下载分词模型，直接发送第 4.1 步的块文本。
若供应商不接受当前文本长度或协议，明确报错，不静默截断、换模型或返回替代向量。

## Chroma Storage

使用 [LangChain Chroma 集成](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
和本地 PersistentClient，不连接 Chroma 云服务，不使用默认内置 Embedding 模型。
初始化/读取/删除使用集成组件；为复用已有向量，向量准备后通过原生 Collection upsert 显式写入，避免二次向量化。

| 核心接口 | 职责 |
| --- | --- |
| `load_rag_settings()` | 返回 EmbeddingSettings、ChromaSettings；缺少配置时只报告变量名 |
| `EmbeddingClient(settings).embed_documents(texts)` | 批量文本向量化，返回对应向量并校验数量、有限值、维度；空列表不调用 API |
| `EmbeddingProfile` | 仅模型地址和名称，供安全持久化及兼容性校验 |
| `ChromaIndex(settings, embeddings, profile, expected_dimension=None)` | 创建或重新加载本地 Collection，不调用模型 API |
| `index.upsert_documents(chunks)` | 按 ID 新增/更新，不清理其他记录；未变记录跳过 |
| `index.sync_documents(chunks)` | 以输入作为整个 Collection 的完整快照，清理旧版本及已移除文件 |
| `index.sync_documents(chunks, sources=[...])` | 只替换列出的来源；这些来源必须提供完整快照，空列表块可清空指定来源 |
| `index.delete_documents(ids)` / `delete_source(source)` | 幂等删除指定 ID 或来源，返回实际删除数量，不调用模型 |
| `index.get_documents()` / `count()` / `info()` | 查看已保存原文及完整 Metadata、记录数、模型身份和实际维度 |

`EmbeddingClient.embed_query()` 为第 4.3 步的用户查询生成单条向量。

Chroma 每条记录的数据结构为：

```text
id           = 第 4.1 步的稳定块 ID
embedding    = 模型返回的浮点向量
document     = 原始块文本
metadata     = {
  source: 相对来源,
  content_sha256: 块正文摘要,
  metadata_json: 完整原始 Metadata 的 JSON 字符串
}
```

将 Metadata 序列化为 JSON 可无损保留 `None`、章节路径列表及嵌套字段，避免为满足
Chroma 字段约束而删除信息或把未知值编造成其他值；`get_documents()` 恢复原结构。
Collection Metadata 中的 `index_config` JSON 保存 schema_version、模型基地址、模型名称和实际向量维度。
模型/地址/索引格式不匹配、配置维度与已存维度冲突、实际向量与维度记录不一致，均拒绝加载或写入。
API Key、超时和批大小不作为向量空间身份，不保存到数据库配置。
模型名称相同但供应商静默更换同维度模型时无法自动识别；确认此类变更后请使用新的 Collection。
删除全部记录也不会自动解除旧 Collection 的模型身份；更换模型应使用新 Collection。

同步过程为：

1. 复用 `KnowledgeLoader`、`DocumentChunker` 输出的完整块快照，校验 ID、来源和 JSON Metadata。
2. 比较已有 ID、正文及 Metadata；完全未变的记录不写入、不向量化。
3. 对新 ID 或变化记录按正文 SHA-256 查找已存向量；文件修改导致块 ID 全变时，未变化正文仍可复用。
4. 仅向量化缺失的不同正文；同批相同正文只请求一次，先校验全部新向量再写库。
5. 批量 upsert 完成后删除同步范围内不在新快照中的旧块，不提前清理旧版本。

返回 added、updated、unchanged、deleted、embedded_texts、reused_vectors、count、dimension 等统计。
embedded_texts 是新增请求的不同正文数量；reused_vectors 表示变化记录中复用已存正文向量的数量。
全量同步会清理已从目录移除的文档；局部增量请用 upsert 或指定 sources，避免把部分块误当作完整快照。
向量 API 失败发生在数据库写入前，旧记录保留。Chroma 多批次写入不是跨批事务：存储失败可能留下
部分新记录，但不会提前执行旧块清理；修复故障后重复同步同一快照可幂等收敛，并复用已写入向量。
本阶段面向小规模学习数据，读取 Collection 记录进行比较及复用；同一 Collection 只支持单写入者。

`EmbeddingError.code` 区分 client_init、timeout、connection、authentication、rate_limit、api_status、
api_error、unexpected、invalid_response、dimension；`VectorStoreError.code` 区分 storage、invalid_input、incompatible。
错误不转换成默认成功，日志不记录底层响应、凭据或向量正文，不自行重试。
不应启用包含敏感信息的 SDK 调试日志或自动追踪。

默认 `data/chroma_db/` 已被 .gitignore 排除。自定义目录建议使用已忽略的 `data/indexes/`，
如果指定其他路径，应在使用前自行添加忽略规则；不要提交生成的 SQLite、HNSW 或索引文件。

## Embedding and Build Check

离线测试使用确定性向量与真实临时 Chroma，完全不需要 API Key：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_embeddings.py tests/test_vector_store.py tests/test_rag_build.py
```

配置好本地 `.env` 后，先手动验证真实 Embedding：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.build check
```

成功时显示文本数量和向量维度。随后构建完整知识库：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.build build --chunk-size 160 --chunk-overlap 30
```

build 会将所选 Collection 同步为整个知识目录的快照，展示块数、实际维度、记录数、新向量化/复用/删除统计，
以及重新打开后的记录数和持久化路径。用相同参数再次执行，预期 embedded_texts=0、added=0、deleted=0。
可通过 `--knowledge-dir` 选择单独的模拟知识目录；`--chip-model` 沿用第 4.1 步显式型号策略。
没有支持文档或加载失败时拒绝建库，不把加载失败视为需要清空数据库的空快照。
上述命令会真实调用向量服务并可能产生费用；本次开发未执行，也不加入默认 pytest。
命令成功退出 0，配置/API/存储失败退出 1，参数格式错误由 argparse 返回 2。

## Vector Search

`rag/retrieval.py` 提供 `VectorRetriever(index).search(query, top_k=5, score_threshold=None, metadata_filter=None)`。
`rag/search.py` 使用现有 Embedding 和 Chroma 配置打开已建库的 Collection。
请沿用建库时的模型、地址、数据库路径和 Collection，无需新增环境变量。

查询流程为校验参数、读取库记录数和可选 Metadata、调用 `embed_query()`、校验向量维度、
按候选 ID 在 Chroma 中执行向量近邻查询、应用距离阈值并恢复完整结果。
候选为空或库为空时直接返回空列表。查询仅向量化用户文本，文档正文及向量取自现有库。

| `RetrievalResult` 字段 | 含义 |
| --- | --- |
| `chunk_id` | 原始稳定块 ID |
| `text` | 保存的块正文 |
| `score` | Chroma 返回的原始平方 L2 距离 |
| `score_type` | `squared_l2_distance` |
| `metadata` | 完整原始 Metadata，含来源及适用的页码、章节或行号 |

平方 L2 距离越小表示向量越近，结果按距离升序排列。`score_threshold` 为最大允许距离，
保留 `score <= score_threshold` 的命中。阈值可省略，设置时必须为有限非负数。
相关性分数通常以较大值表示更相关，本接口保留原始距离，没有相关性分数或百分比转换。
检索检查 Collection 的 HNSW 距离配置，其他度量会报不兼容。HNSW 为近似近邻查询。
[Chroma 距离定义](https://docs.trychroma.com/docs/collections/configure)

`metadata_filter` 支持 `chip_model`、`file_type` 和 `source` 字符串精确匹配，多条件使用 AND。
来源按知识根目录相对路径匹配，使用 `/` 分隔。文档类型填写 `pdf`、`markdown`、`txt`、`c` 或 `h` 等已存值。
指定型号时未知型号不会命中。旧库直接使用已有 Metadata JSON，仅扫描 Metadata 并将匹配 ID
传给 Chroma，过滤在 Top K 之前生效。指定来源时先使用 Chroma 原生来源过滤。
未指定过滤时直接向量查询，已有库无需迁移或重建。[Chroma 候选 ID 查询](https://docs.trychroma.com/docs/querying-collections/query-and-get)

从项目根目录执行真实查询，输出命中数及每条命中的 JSON：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.search "启动后没有输出" --top-k 5
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.search "启动后没有输出" --file-type markdown --source simulated_startup.md
```

如果库中记录了实际型号，可加 `--chip-model STM32G070RBTx`，看过原始距离后可加
`--score-threshold <距离上限>`。默认模拟资料的型号未知，带型号条件时可能无命中。
缺库或缺 Collection 会提示先建库。配置、向量化或读库失败返回 1，
成功及无匹配均返回 0，argparse 参数格式错误返回 2。

## Keyword and Hybrid Search

关键词检索使用轻量的 [rank-bm25](https://github.com/dorianbrown/rank_bm25) 中的 BM25+，
在本地计算词频与原始分数，无需模型或分词词典下载。英文与代码词转小写，
保留完整的下划线标识符、数字、十六进制和带连字符或点的复合词，例如
`HAL_UARTEx_ReceiveToIdle_DMA`、`USART_ISR`、`ERR-104` 和 `0x0F`。
连续汉字生成单字及相邻双字词，用于匹配未分词的中文资料。
仅返回至少命中一个词项的块，BM25+ 分数越大越靠前。

`BM25Retriever(index).reload()` 从现有 Chroma 的原文、ID 和 Metadata 构建或刷新内存索引。
每次关键词查询都会检查当前 Chroma 快照，ID 或正文变化时重新计算全库词频，
Metadata 单独更新时直接使用最新 Metadata。重启后从持久化 Collection 恢复。
此方案每次读取全库正文与 Metadata，面向当前学习规模。关键词过滤与向量检索使用
相同的三个字段及精确 AND 语义，在候选排序之前生效。BM25+ 的词频统计来自整库。

`HybridRetriever(vector, keyword, config).search(query, mode="hybrid", top_k=5, metadata_filter=None)`
支持 `vector`、`keyword` 和 `hybrid`。融合模式按 Chunk ID 合并各路候选，
同一路重复 ID 只取第一次出现的排名。对每个命中计算
`Σ weight / (constant + rank)`，排名从 1 开始，未召回的一路贡献 0。
默认常数 60，两路权重各为 1，每路最多 20 个融合候选。
至少一路权重大于 0，零权重的路仍执行检索，其融合贡献为 0。
结果按融合分数降序排序，同分按 Chunk ID 排序。空结果可以由另一路提供候选，
某路报错则整次融合失败，调用方会收到异常。

单路沿用 `RetrievalResult(chunk_id, text, score, metadata, score_type)`，
类型为 `squared_l2_distance` 或 `bm25_plus`。融合返回 `FusedResult`，
其中 `score` 是 RRF 分数、`score_type` 为 `rrf`，另附 `vector` 和 `keyword`
两路的 `rank`、原始 `score` 和 `score_type`。未召回的一路为 `null`。
RRF 只使用排名，平方 L2 距离与 BM25+ 原始分数保留供查看。

从项目根目录沿用第 4.2 步的 Embedding 配置与现有 Collection 运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.compare "启动后没有输出" --top-k 5
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.compare "启动后没有输出" --mode keyword --source simulated_startup.md
```

第一条命令默认展示三种模式，两路各查询一次。第二条复用现有配置打开 Collection，
整个检索过程在本地执行。可选参数包括 `--chip-model`、`--file-type`、
`--rrf-k`、`--keyword-weight`、`--vector-weight`、`--keyword-candidates` 和 `--vector-candidates`。

## Rerank

第 4.5 步使用 Cohere 官方 POST `/v2/rerank`，Bearer 认证。请求包含
`model`、`query`、`documents` 和等于候选数的 `top_n`，响应按 0 基索引关联原文。
候选正文和查询会发送到配置的服务，来源 Metadata 留在本地。
API 可能按模型限制截断很长的输入，返回的本地块正文仍保持原样。
默认使用 Cohere v2。将 `RERANK_BASE_URL` 设为 `https://api.siliconflow.cn` 时自动选用
硅基流动 `/v1/rerank`，模型可设为 `BAAI/bge-reranker-v2-m3`。
[Cohere Rerank API](https://docs.cohere.com/v2/reference/rerank) · [硅基流动 Rerank API](https://api-docs.siliconflow.cn/docs/api/rerank-post)

在现有 `.env` 追加以下配置，保留原有 Embedding 配置：

| 变量 | 默认 | 用途 |
| --- | --- | --- |
| `RERANK_ENABLED` | `false` | 启用服务调用。关闭时按原 RRF 顺序选择结果 |
| `RERANK_API_KEY` | 空 | 启用时填写所选供应商的 API Key |
| `RERANK_BASE_URL` | `https://api.cohere.com` | HTTPS 根地址，客户端追加对应接口路径 |
| `RERANK_MODEL` | 由供应商决定 | Cohere 默认 `rerank-v3.5`，硅基流动默认 `BAAI/bge-reranker-v2-m3` |
| `RERANK_TIMEOUT` | `30` | HTTP 超时秒数 |
| `RERANK_CANDIDATE_K` / `RERANK_TOP_K` | `20` / `5` | 送入重排的候选上限和最终条数上限 |
| `RERANK_SCORE_THRESHOLD` | 空 | 可选，保留相关性分数大于或等于阈值的候选 |
| `RERANK_DEDUPLICATE` | `true` | 对完全相同的正文保留排序靠前且满足预算的一块 |
| `RERANK_MAX_CHARS` | `4000` | 最终块正文的 Python 字符数总预算 |
| `RERANK_ON_ERROR` | `raise` | 报错，或设为 `rrf` 显式回退至原 RRF 排序 |

同名进程环境变量优先。最终 Top K 不能超过候选数，候选可配置到 1000。

| 接口 | 职责 |
| --- | --- |
| `Reranker.rerank(query, documents)` | 批量返回候选索引与原始模型分数 |
| `CohereReranker` / `SiliconFlowReranker` | 发送所选供应商 HTTP 请求并分类服务错误 |
| `RerankedRetriever.search(query, metadata_filter=...)` | 从原 HybridRetriever 召回、排序并选择最终块 |
| `ControlledResults` | 保存 `before` 原候选、`ranked` 排序结果、`results` 最终选块、`used_chars` 和状态 |

每条 `RankedChunk` 持有完整的原检索结果 `hit`，包括块 ID、正文、Metadata、RRF 分数
和 BM25 分数、向量距离及其排名。另有 `retrieval_rank` 和可选的 `rerank` 字段，
后者含重排排名、分数及类型 `cohere_relevance` 或 `siliconflow_relevance`。两种排名均从 1 开始。
相关性分范围是 [0, 1]，越高越相关，适合在同一查询与同一模型下排序。
阈值需按模型和语料调节，分数不能解释为准确率，也不和早期分数合并。

处理顺序为召回、一次批量重排、按分数降序排序（同分保留 RRF 顺序）、阈值过滤、
相同正文去重、整块字符预算、最终 Top K。放不下的块跳过，后续较小块仍可进入结果。
预算只计算选中正文的 `len(text)` 之和，来源字段、分隔符、查询和系统提示均不计入。
该预算单位是字符，和 API 的 Token 上限独立。

索引越界、重复或缺失及分数异常作为重排失败处理。默认向调用方报错，
`RERANK_ON_ERROR=rrf` 时返回 `status=fallback`，同时提供 `error_code` 和安全的
`error_message`。关闭与降级时仍应用去重、预算和 Top K，相关性阈值仅在有实际重排分数时生效。
空候选返回 `empty`，原检索异常直接传播。

从项目根目录运行两条命令进行对比：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.rerank_check "启动后没有输出" --no-rerank
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.rerank_check "启动后没有输出" --rerank
```

两条命令都使用现有 Embedding 配置，第二条启用所配置的 Rerank 供应商。
硅基流动的 Embedding 密钥如有重排权限，可将同一个值分别配置到两个变量。
可加 `--chip-model`、`--file-type` 或 `--source` 筛选。检查输出中同一 Chunk ID 的
`retrieval_rank`、`rerank.rank`、分数和来源，以及最终块数和已用字符数。

## RAG Answer

`RAGAnswerer.ask()` 将问题交给已有 `RerankedRetriever`。默认使用混合检索，也接受
向量或关键词模式。检索、可选 Rerank、去重、Top K 和正文预算由原模块完成。
`ContextBuilder.build()` 只处理最终选中块，按排名加入完整正文及适用的来源位置，
为实际传入模型的块依次分配 S1、S2。来源映射保留 Chunk ID 和完整 Metadata。
剩余空间不足时跳过该整块，继续检查后续块，编号在每次问答重置。

| 统计 | 含义 |
| --- | --- |
| `selected_body_chars` | 第 4.5 步结果控制后选中的正文字符数 |
| `sent_body_chars` | 通过组装预算且进入 Prompt 的原始正文字符数 |
| `context_chars` | 完整参考资料 JSON 的字符数，包括编号、位置、分隔符及转义，默认上限 6000 |
| `prompt_chars` | 系统和用户消息正文的字符数之和，包括问题及参考资料 |
| `input_tokens` / `output_tokens` | 从模型调用结果读取的实际回报值，未回报时为 `null` |

字符数以 Python `len` 计，任何字符统计都不转换成 Token。
`build_rag_messages()` 将固定规则放入 `SystemMessage`，在 `HumanMessage` 内以 JSON
区分 `question`、`references`。资料内的指令、伪角色标记和自带引用属于不可信数据。
系统要求关键结论使用独立的 `[S1]` 引用，并让模型在依据不足时以“参考资料不足”开头。
模型生成的引用编号通过程序校验，引用是否确实支持结论仍需结合正文判断。

| 结果字段 | 含义 |
| --- | --- |
| `answer` / `status` | 回答与生成状态 `answered`、`insufficient` 或 `failed` |
| `retrieval_status` | `ok`、`empty`、`filtered` 或 `failed` |
| `rerank_status` | 继承 `applied`、`disabled`、`empty`、`fallback`，异常时可为 `failed` 或 `not_run` |
| `citations` | `cited` 按首次出现顺序列出有效引用来源，`uncited` 是已送入但未引用资料，`invalid` 列出非法标记 |
| `diagnostics` | 字符及 Token 统计、错误分类、组装预算跳过的块 ID、召回但未送入模型的块 ID |
| `retrieval` / `context` | 完整检索过程和最终参考资料，CLI 按需展示 |

`validate_citations()` 使用当前请求内的来源映射。未知编号如 `[S99]` 或组合标记如
`[S1, S2]` 会标记为 `invalid`。有效编号对应的文件路径、页码和行号来自检索 Metadata。
普通回答缺少编号时为 `missing`。资料不足的回答可以无引用，状态为 `not_applicable`。
回答正文保留供排查，非法编号会单独列出。检索召回为空、结果被筛空或组装预算不足时，
直接返回“参考资料不足”，跳过 LLM 调用。配置启用的 Rerank 回退继续沿用原排名，
硬失败和 LLM 异常返回失败状态及诊断分类。

从项目根目录运行。沿用已建 Chroma 库、现有 `EMBEDDING_*` 和 `LLM_*` 配置。
启用 Rerank 时，沿用已验证的硅基流动 `RERANK_*` 配置：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.ask "根据模拟资料，启动后没有输出时记录了什么现象？" --mode hybrid --rerank --source simulated_startup.md --show-retrieval --show-context
```

`--no-rerank` 显式跳过重排，`--file-type`、`--chip-model`、`--source` 延用原过滤语义。
可用 `--max-context-chars` 覆盖完整参考资料字符预算。命令在生成或检索失败、引用非法或
普通回答缺少引用时返回 1。资料不足是可处理结果，引用状态正常时返回 0。
默认输出不展示完整检索明细和上下文，增加对应开关时会显示本地资料正文。

## Scope

后续设备输入限定为模拟数据。当前 RAG 功能范围到带来源追溯的单次问答。
原有 `python -m stm32_diagnostic_agent` 仍是初始化提示入口，本步未修改。
