# 测试目录

当前测试覆盖 LLM 模块配置、同步调用、完整 AIMessage、错误分类、日志脱敏及连通性入口。
第 3 步新增消息类型、历史顺序、工具 ID 关联、清空、会话隔离和两轮对话集成测试。
第 4.1 步新增 `test_rag.py`，验证多格式文档加载、切分、重叠、位置 Metadata、
稳定 ID、重复输入去重、明确芯片配置及错误处理；PDF 为测试内生成的临时合成资料。
第 4.2 步新增独立向量配置/SDK 协议和安全异常测试、真实 Chroma 本地持久化测试及建库入口离线测试。
外部服务使用 Mock 或内存 HTTP 响应。文档与索引集成测试使用本地模拟资料和临时真实 Chroma。
fixture 清理 LLM 配置变量并阻断真实 socket 连接。测试配置使用夹具，无需真实密钥或硬件。

安装开发依赖后使用：

```powershell
.\.venv\Scripts\python.exe -m pytest
```

`test_config.py` 验证配置加载；`test_llm.py` 验证客户端与协议；
`test_llm_check.py` 替换客户端后验证连通性入口的输出及退出码。
`test_messages.py` 验证 MessageManager；`test_messages_chat.py` 验证两轮请求的
历史传递、失败保留与停止行为，并用真实 LLMClient/SDK 加 MockTransport 验证两轮协议。

只执行消息相关离线测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_messages.py tests/test_messages_chat.py
```

真实 API 检查不在 pytest 中自动执行。配置好 .env 后从项目根目录显式运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.llm.check
```

该命令会调用供应商并可能产生费用；第 2 步已由用户手动执行并反馈通过。
第 3 步未重新运行；Mock 测试通过不代表任意供应商配置均可连通。

真实两轮对话验证需另行显式运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.messages.chat
```

请核对第二轮回答包含前一轮告知的模拟设备编号，以及最后的 5 条消息统计。
该入口不属于默认测试，本次开发未执行真实请求。

只执行文档加载与切分测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag.py
```

手动检查知识目录的全部文本块（同样完全离线，无需 .env）：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.inspect --chunk-size 160 --chunk-overlap 30
```

也可通过 `--file simulated_startup.md` 指定知识根目录内的单个文件，
通过 `--knowledge-dir` 更换根目录；输出包含内容、位置、芯片未知状态和 64 位十六进制 ID。
相同参数重复运行应得到相同 ID，不会写入数据库。目录中任一支持文件处理失败即返回错误，
不会静默跳过损坏文件。PDF 不支持 OCR，未知内容或信息不自动补齐。

只执行 Embedding 和向量存储离线测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_embeddings.py tests/test_vector_store.py tests/test_rag_build.py
```

`test_embeddings.py` 使用 Mock/内存 HTTP 验证独立配置、真实 SDK 批处理、超时、API 异常和日志脱敏。
`test_vector_store.py` 使用确定性摘要向量与真实临时 Chroma，验证独立进程重开、完整 Metadata、
幂等构建、文档更新旧块清理、正文向量复用、删除、模型/维度兼容、存储失败和部分批次写入后的重试收敛。
`test_rag_build.py` 替换向量模型，离线执行 check/build 入口；不会读取真实 .env 或调用服务。
测试数据库均在 pytest 临时目录，不写入项目默认 data/chroma_db。

真实验证需在本地补充 EMBEDDING_*、CHROMA_* 配置，再从项目根目录显式运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.build check
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.build build --chunk-size 160 --chunk-overlap 30
```

第二个命令是整个 Collection 的完整快照同步，会清理旧版本及已移除文件；局部输入需使用 Python 接口的来源范围同步。
两次相同建库的记录数应一致，第二次 embedded_texts 应为 0。本次开发不执行真实 API，费用由所选供应商计算。

第 4.3 步的离线测试使用确定性查询向量和真实临时 Chroma 验证
Top K、原始平方 L2 距离、阈值边界、过滤交集、旧库重开、异常及命令行输出。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_search.py
```

沿用第 4.2 步的 Embedding 配置及建好的库，可手动发送真实查询：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.search "启动后没有输出" --top-k 5 --source simulated_startup.md
```

第 4.4 步离线测试用临时 Chroma、模拟资料和确定性向量覆盖中文及完整代码词、
过滤、索引更新和删除、RRF 排名与去重、异常和命令行对比：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_hybrid.py
```

沿用现有库和 Embedding 配置，执行同一问题的真实对比：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.compare "启动后没有输出" --top-k 5
```

第 4.5 步离线验证使用模拟候选和 HTTP 响应，覆盖批量协议、乱序索引绑定、
阈值和预算、分数及 Metadata 保留、配置、API 失败和显式降级：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_rerank.py
```

沿用现有 Embedding 和 Chroma 库，配置 Cohere 或硅基流动的 Rerank 密钥后手动比较：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.rerank_check "启动后没有输出" --rerank
```

第 4.6 步使用模拟 LLM 响应验证问答闭环、来源编号、原文及位置映射、字符预算、
非法引用、空结果、Rerank 降级和 CLI。该测试不使用实际 API。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_answer.py
```

真实联调沿用第 2 步 LLM、已有 Embedding、Chroma 和已验证的硅基流动 Rerank 配置：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.ask "根据模拟资料，启动后没有输出时记录了什么现象？" --mode hybrid --rerank --source simulated_startup.md --show-context
```

核对回答引用的编号及 `citations.cited` 的源文件、块 ID 和位置，确认它们与
`context.sources` 对应。可添加 `--show-retrieval` 查看被筛选的候选及重排序结果。

第 5 步验证注册表、参数约束、模拟设备、临时 Chroma 知识检索、模型绑定和 CLI。
工具选择的离线协议测试通过内存 HTTP 模拟供应商响应。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_tool_registry.py tests/test_tool_selection.py
```

真实工具选择沿用现有 LLM 配置。核对返回的 `name`、`args` 和 `id`。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.tools.check select "请用工具读取模拟设备 SIM-002 的温度。"
```

第 6 步离线覆盖直接回答、单工具、同轮多个工具、多轮循环、知识证据、失败回执、非法 ID、
执行上限及终端输出。内存 HTTP 额外核对实际请求里的 assistant 调用与 tool 回执 ID。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_agent_loop.py
```

真实联调使用现有 LLM、Embedding、Chroma 和启用时的 Rerank 配置。核对 JSON 中的轨迹、
模拟读数和知识块来源：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.run "请查控制板 B 的编号并读取模拟温度和故障码，再用知识工具检索启动无输出的模拟资料并说明来源。" --verbose
```

## 第 7 步 结构化诊断报告

离线测试使用真实本地模拟设备工具、替换后的知识检索和模型响应。
MockTransport 核对 JSON 模式实际请求参数，并覆盖拒绝、超时、非完整 JSON 和截断。
还验证多设备归属、冲突读数、缺失数据、跨轮次来源去重、非法引用、枚举校验及 Agent 上限。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_diagnosis.py
.\.venv\Scripts\python.exe -m pytest -q
```

真实联调从项目根目录运行，使用现有聊天模型、Embedding、Chroma 及启用时的 Rerank 配置。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.diagnose "请查模拟设备控制板 B 的编号，分别读取其温度、电压和故障码，再用 search_knowledge 检索 STM32 启动后没有输出的模拟资料，综合诊断并给出排查建议。" --structured-method json_mode
```

核对 `devices` 和 `observations`，控制板 B 的模拟编号为 `SIM-002`，温度 `87.6`，
电压 `2.8`，故障码 `MOCK_OVERTEMP`。核对 `analysis.reference_ids` 与 `references`
的编号、Chunk ID、原始位置一致。若为 `partial` 或 `failed`，查看 `issues`、
`citation_status`、`error_code`，并确认不可用读数保留 `null`。

## 第 8 步 异常处理与安全退出

执行以下命令查看离线模拟场景的请求重试和 Agent 退出轨迹。时钟、等待和 HTTP 响应均由测试控制。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_execution.py -o log_cli=true --log-cli-level=INFO
.\.venv\Scripts\python.exe -m pytest -q
```

断言覆盖 HTTP 请求次数、SDK 无叠加重试、退避与 Retry-After、永久错误、参数纠错、
重复调用、预算耗尽、同步工具迟到回执、Rerank 降级、结构化校验及错误脱敏。

真实回归从项目根目录执行，使用已验证的模型和知识库。

```powershell
$task = '请查模拟设备控制板 B 的编号，分别读取其温度、电压和故障码，再用 search_knowledge 检索 STM32 启动后没有输出的模拟资料，综合诊断并给出排查建议。'
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.run $task --verbose
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.diagnose $task --structured-method json_mode
```

核对两条命令的状态、工具轨迹、模拟读数和来源。正常情况下 `retry_attempts` 为 0。
若环境已有较短的预算，检查超限结果是否保留已获取的证据，并通过 `error_code` 区分退出原因。

## 第 9 步 综合验收

全量测试覆盖阶段一功能。单独运行综合用例可检查建库、Chroma 重开、独立 RAG 引用和
Agent 结构化报告。该组还覆盖不存在的设备、无知识命中、退出码和已知读数保留。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q tests/test_stage_one_acceptance.py
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m pip check
```

如默认 pytest 临时目录有权限冲突，使用本次独立目录，可关闭 pytest 缓存。

```powershell
$testRoot = Join-Path $env:TEMP ('stm32-stage1-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $testRoot -p no:cacheprovider
```

真实接口只需执行 [README 的综合验证](../README.md#从配置到故障诊断) 中的两条调用。
验收证据和覆盖表见 [阶段一验收报告](../docs/阶段一验收报告.md)。
