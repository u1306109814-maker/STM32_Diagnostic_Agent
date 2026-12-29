# STM32 智能故障诊断 Agent

用于学习 Python、RAG、Tool Calling、Messages、Pydantic、Structured Output 和异常处理。
阶段一已完成模拟设备工具、独立 RAG 问答、Agent 循环、结构化诊断和执行控制。
验收结果、核心接口与维护边界见 [阶段一验收报告](docs/阶段一验收报告.md)。

## 进程内 AgentService

### PostgreSQL 长任务服务

阶段 6.5 增加了基于 PostgreSQL 的任务队列。每个 Uvicorn Worker 启动一个调度器和两个同步 Agent 执行名额。HTTP 提交收到 202 后可关闭连接，再按任务 ID 查询。

在工程根目录安装可选依赖，并对专用 PostgreSQL 数据库执行一次迁移。通过进程环境提供 `STM32_TASK_DSN` 和 `STM32_TASK_LOCAL_TOKEN`。DSN 使用 `postgresql://`，本地令牌用于 `Authorization: Bearer ...`，服务身份固定为 `local-diagnostic-user`。可信宿主可通过 `create_app` 注入自己的身份依赖。

本地工厂适用于绑定 `127.0.0.1` 的测试环境。升级已有 6.5.8-2 实例时，先停止所有 Worker 再执行迁移。迁移会补齐历史 Pending Writes 的任务归属。验收使用 PostgreSQL 17.12、LangGraph Checkpoint PostgreSQL 3.3.0 和 psycopg 3.2.9。本机 Windows 应用控制曾拦截 3.3.10 的二进制扩展。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[server,mcp]'
& $py -m stm32_diagnostic_agent.tasks.migrate
& $py -m uvicorn stm32_diagnostic_agent.tasks.api:create_local_app --factory --host 127.0.0.1 --port 8000 --workers 4
```

使用现有 .env 配置模型。可设置 `STM32_TASK_MCP=stdio` 启用 MCP，设置 `STM32_TASK_SKILLS=1` 启用 Skills。诊断知识库沿用现有 Chroma。多 Worker 运行期间将知识库作为只读资源使用。

| 接口 | 输入 |
|---|---|
| `POST /tasks` | `Idempotency-Key` 请求头，JSON 含 `thread_id` 和 `query` |
| `GET /tasks/{task_id}` | 任务 ID |
| `POST /tasks/{task_id}/cancel` | 任务 ID |
| `POST /tasks/{task_id}/approvals/{approval_id}` | JSON 含 `decision`，值为 `approve` 或 `reject` |
| `GET /tasks/{task_id}/events` | SSE 事件流，可用 `Last-Event-ID` 或 `after` 续传 |

任务超时使用现有 Agent 配置。运行中的同步调用收到取消或超时时，执行名额保留到线程退出和资源回收完成。审批、失败或取消后的检查点无法安全闭合时保留会话冻结，`NEEDS_REVIEW` 需要人工核验。服务端 Checkpoint 由数据库触发器约束，通过任意独立 SQLite CLI 会话仍可使用原有 CLI。

PostgreSQL 在写入事务内校验租约，并根据持锁任务行生成 Checkpoint 归属。Checkpoint、Blob 和 Pending Writes 都受保护。只有确知未开始的任务、可恢复的审批或确认已结束的快照可自动协调。外部工具回执不明确时保留人工核验。

PostgreSQL 集成测试使用 `STM32_TASK_TEST_DSN` 指向专用测试数据库，每例创建并清理随机 Schema。测试使用模拟模型；运行方式和恢复范围见 [6.5 开发记录](docs/6.5长任务管理开发记录.md)。

### 订阅实时事件

先停止 Worker 并执行上面的迁移命令，将数据库升级到 `0003_agent_events`。以下命令从第一条事件开始读取。续传时用 `Last-Event-ID` 请求头发送最后成功处理的事件 ID。

```powershell
curl.exe -N -H ("Authorization: Bearer " + $env:STM32_TASK_LOCAL_TOKEN) "http://127.0.0.1:8000/tasks/<task_id>/events"
curl.exe -N -H ("Authorization: Bearer " + $env:STM32_TASK_LOCAL_TOKEN) -H "Last-Event-ID: 108" "http://127.0.0.1:8000/tasks/<task_id>/events"
```

服务每批最多读取 100 条，空闲时每秒查询，约 15 秒发送一次注释心跳。等待审批及人工核验可保持订阅。任务终态的剩余事件发完后关闭流，已经读完时返回 HTTP 204。任务的权威状态和审批详情通过 `GET /tasks/{task_id}` 查询。HTTP 断线只结束订阅，后台任务可继续执行。

浏览器原生 `EventSource` 无法设置自定义 Bearer 请求头。本地测试使用支持请求头的 HTTP 流式客户端。事件与迁移细节见 [6.6 实时事件开发记录](docs/6.6实时事件开发记录.md)。

没有 `Last-Event-ID` 时，客户端也可用 `?after=108` 从该位置之后读取。补发覆盖已持久化的事件。普通进度写入失败时该条进度可能缺失，关键业务事件和状态变更同步提交。慢客户端可能长时间占用 HTTP 连接，当前 SSE 实现没有 ASGI 发送超时。

### 多用户安全服务（6.7）

安装 `.[server,mcp]`，停止旧 Worker 后执行迁移至 `0004_agent_security`。设置 `STM32_TASK_DSN`、`STM32_TASK_REDIS_URL`、`STM32_TASK_JWT_SECRET`、`STM32_TASK_JWT_ISSUER` 和 `STM32_TASK_JWT_AUDIENCE`。所有 Worker 使用相同签发配置。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m stm32_diagnostic_agent.tasks.migrate
& $py -m uvicorn stm32_diagnostic_agent.tasks.api:create_secure_app --factory --host 127.0.0.1 --port 8000 --workers 4
```

预配置用户和设备授权后，通过 `python -m stm32_diagnostic_agent.tasks.auth --user-id <用户ID> --ttl 300` 离线签发测试 JWT。任务需要显式传入 `device_id`。`create_local_app` 继续提供单身份兼容入口。初始化方式、审批请求和 SSE 示例见 [6.7 安全与权限开发记录](docs/6.7安全与权限开发记录.md)。

### 健康检查与请求关联

所有 HTTP 响应带有 `X-Request-ID`。日志记录路由模板、状态码、响应头就绪耗时和总连接时间。任务提交、审批及取消日志会关联 Task ID。

- `GET /health/live` 检查进程能否响应。
- `GET /health/ready` 检查 Runtime 和 PostgreSQL。Redis 不可用时返回 `degraded`，使现有查询和取消仍可达，新任务提交返回 503。
- `GET /metrics` 返回处理该请求的 Worker 的 JSON 统计。安全入口要求启用的数据库管理员身份，本地兼容入口使用现有本地认证。指标只代表单 Worker。

### 进程内调用示例

宿主使用现有 `build_agent_workflow()` 创建启用 Checkpointer 的工作流，在保存器的有效期内复用 `AgentService`。调用示例使用模拟模型，整个示例无需配置 LLM。

```python
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from stm32_diagnostic_agent.service import AgentService, ExecutionContext
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import open_checkpointer

model = Mock()
model.invoke.return_value = AIMessage(content="当前缺少设备读数，请先核对串口配置。")
owners = {"session-1": "user-1"}
context = ExecutionContext("user-1", "task-1", "session-1", "trace-1")

with open_checkpointer("memory") as saver:
    workflow = build_agent_workflow(model, create_tool_registry(), checkpointer=saver)
    service = AgentService(workflow, owner_of=owners.get)
    output = service.invoke({"query": "设备启动后串口无输出"}, context=context, progress=print)
    print(output.status, output.answer)
    print(service.get_status(context=context))
```

`ExecutionContext` 和会话归属由可信宿主管理。会话 ID 在保存器范围内唯一，归属在会话期间固定。若输出为 `pending_approval`，宿主核验审批者后，用相同用户、任务和会话 ID，以及新的 `trace_id` 调用 `service.resume(output.approval_id, "approve", context=resume_context)`。原工作流继续验证审批、工具契约及累计预算。公开输出只提供诊断结果、证据块 ID、必要计数及待审批工具名称等投影字段。

`progress` 同步接收 `ServiceEvent`。每段的 `sequence` 从 1 开始，事件类型包括 `node_completed`、`resumed`、`paused`、`finished` 和异常时的 `failed`。宿主应使用短时回调。同一会话的执行和审批恢复沿用工作流的同进程互斥，状态读取返回最新可用检查点的摘要。

## 阶段四 LangGraph Agent Skills

使用 `--agent --skills` 启用项目级技能。默认扫描 `.agents/skills/`，可用 `--skills-root` 指定可信本地目录。模型先看到名称和描述，需要技能时才调用 `activate_skill`。参考资料由后续批次的 `read_skill_resource` 按需读取。同批次首次激活与读取时，读取会被拒绝，模型可在下一批次重试。

阶段四四项最终真实 API 回归均已由用户验证通过，归档版本为 `v0.4.0`。阶段四全量离线测试为 712 项，其中新增 70 项。可在项目根目录使用已有 LLM 配置复核以下场景，结果中的 `skills_status`、`skills_count` 和 `tools` 分别显示技能可用状态、目录条数和调用轨迹。详细记录见[阶段四 Agent Skills 设计与验收](docs/阶段四AgentSkills设计与验收.md)。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -m stm32_diagnostic_agent.workflow --agent --skills "STM32 使用 DMA 加 IDLE 中断接收串口数据时偶尔丢包，请根据适用的诊断技能分析原因，必要时查阅参考资料。"
& $py -X utf8 -m stm32_diagnostic_agent.workflow --agent --skills --mcp stdio "请结合适用的诊断技能，通过 MCP 查询模拟设备 SIM-002 的供电电压，并给出异常排查建议。"
& $py -X utf8 -m stm32_diagnostic_agent.workflow --agent --skills "FreeRTOS 中任务通知与消息队列有什么区别？"
& $py -X utf8 -m stm32_diagnostic_agent.workflow --agent "STM32 使用 DMA 加 IDLE 中断接收串口数据时偶尔丢包，请给出分层排查建议。"
```

第一条核对技能选择与参考资料按需读取。第二条核对成功的 MCP 电压回执及模拟标记，`SIM-002` 的模拟电压为 2.8 V。第三条预期直接回答，无需激活不相关技能。第四条关闭 Skills，应仍能输出诊断建议，且没有 Skills 工具轨迹和技能目录状态字段。模型工具序列可能变化，应按轨迹和回答共同判断。使用人工审批时，恢复命令须保留同样的 Skills 开关与根目录。审批恢复会重新核对已激活技能身份，已修改的技能需要重新激活。

单任务技能正文和参考资料的完整回执累计上限为 128 KiB，可用 `--skills-max-bytes` 修改。目录披露另有 16 KiB 上限。审批恢复命令也须使用相同的累计限额。仅使用可信根目录和本机检查点，为 SQLite 文件及备份限制访问权限并配置保留周期。安全边界和故障注入测试见[第 4.5 步交接记录](docs/交接记录.md#阶段四第-45-步-skill-安全控制与异常处理)。

## 阶段三 MCP Server

阶段三将同一套 MCP Server、Client 和工具适配器接入原生 Python Agent 与 LangGraph Agent。两种 Agent 默认使用本地工具，显式启用 MCP 时才发现并绑定获准的远端工具。项目架构、职责和归档清单见[阶段三综合验收与成果总结](docs/阶段三开发记录.md#第-38-步-综合验收与成果总结)。

在项目根目录使用现有虚拟环境。首次安装开发及 MCP 依赖时运行第一行。MCP 独立入口使用官方 Python SDK 2.3.0。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,mcp]"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/mcp-test-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_server.py -p no:cacheprovider --basetemp $tempDir
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.mcp_server
```

最后一条命令启动 stdio Server 并等待协议请求。可用 `Ctrl+C` 结束。
stdout 专供 MCP 协议消息，普通日志走 stderr。专项测试包含进程内调用和实际 stdio 子进程。

四个工具都接收 `{"device_id":"SIM-002"}` 形式的参数，并通过现有加载器读取
`data/mock/devices.json`。成功结果均带 `device_id` 和 `simulated: true`。

| 工具 | 示例结果字段 |
| --- | --- |
| `get_device_status` | `status: "fault"` |
| `read_voltage` | `voltage_v: 2.8`，`unit: "V"` |
| `read_temperature` | `temperature_c: 87.6`，`unit: "°C"` |
| `get_fault_code` | `fault_code: "MOCK_OVERTEMP"` |

不存在的编号、非法参数与无效快照会返回 MCP 工具错误。

第 3.3 步增加了可读取的数据和可获取的任务模板。

| 类型 | URI 或名称 | 内容或参数 |
| --- | --- | --- |
| 静态 Resource | `stm32://manual/diagnosis` | 项目已有的 STM32 启动排查模拟资料，Markdown |
| Resource Template | `stm32://devices/{device_id}/snapshot` | 对应设备的 JSON 记录，包含 `simulated: true` |
| Prompt | `diagnose_device` | `device_id`、`symptom`，故障现象最多 500 字符 |
| Prompt | `analyze_serial_log` | `log_text`，日志最多 12,000 字符 |

两个 Prompt 都返回任务说明和输入数据两条消息。资源读取仅使用服务端登记的本地模拟数据和资料。
本入口无需 API Key。协议调用示例、参数校验和错误行为见[阶段三开发记录](docs/阶段三开发记录.md)。

### 应用侧 MCP Client

在项目根目录运行。stdio 模式由客户端用当前解释器启动并回收 Server 子进程。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.mcp_client --transport stdio
```

Streamable HTTP 模式使用两个 PowerShell 窗口。先运行第一条命令，等服务报告就绪后，在第二个窗口运行第二条。验证完可在第一个窗口按 `Ctrl+C` 关闭服务。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.mcp_server --transport streamable-http --port 8000
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.mcp_client --transport streamable-http --url http://127.0.0.1:8000/mcp
```

两种方式均输出协议版本、能力、动态工具及 Schema、`SIM-002` 模拟电压（2.8 V）、快照及诊断提示词。
HTTP 仅使用本机 `127.0.0.1`。客户端支持 `--connect-timeout` 和 `--call-timeout`，单位为秒，默认分别为 15 和 10。
客户端及 Server 联合离线验证可用以下命令。

```powershell
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/mcp-test-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_client.py tests/test_mcp_server.py -p no:cacheprovider --basetemp $tempDir
```

### 原生 Python Agent 接入 MCP

加 `--mcp stdio` 后，单次任务发现并注册获准的四个模拟设备工具，例如 `mcp_device__read_voltage`。本地工具仍可使用。模型内部回执沿用原始 `tool_call_id`，终端用相同的摘要关联 `trace[].call_id` 与 `tool_results[].call_id`。MCP 成功结果附带来源。

以下命令使用项目现有 LLM 配置。在项目根目录运行，要求模型支持 Tool Calling，命令会发送真实模型请求。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.agent.run --mcp stdio "请通过 MCP 查询模拟设备 SIM-002 的供电电压。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.agent.run --mcp stdio "请全部使用 MCP 工具综合检查 SIM-002 的状态、电压、温度和故障码，并区分实际模拟读数和可能原因。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.agent.run --mcp stdio "请通过 MCP 查询模拟设备 SIM-999 的供电电压。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.agent.run "请调用本地 read_voltage 读取模拟设备 SIM-002 的供电电压。"
```

核对 `trace` 和 `tool_results`。前两条应分别出现一个和四个 `mcp_device__` 工具的成功记录。第三条的失败回执为 `mcp_tool_error`，没有设备读数。该失败未恢复时，原 Agent 返回 `failed / unresolved_tools`，退出码为 1。第四条应出现本地 `read_voltage` 成功记录，且无 MCP 来源。

若使用 HTTP，按上一节启动本机 Server，再运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.agent.run --mcp streamable-http --mcp-url http://127.0.0.1:8000/mcp "请通过 MCP 查询模拟设备 SIM-002 的供电电压。"
```

适配器与 Agent 本地离线验收命令：

```powershell
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/mcp-agent-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_adapter.py tests/test_mcp_agent.py -p no:cacheprovider --basetemp $tempDir
```

第 3.5 步真实 LLM 联调已由用户人工验收。离线测试使用 Mock LLM，并真实连接本机 MCP Server。设计与测试记录见[阶段三开发记录](docs/阶段三开发记录.md)。

### LangGraph Agent 接入 MCP

在项目根目录使用现有 LLM 配置执行下列命令。仅指定 `--agent` 时继续使用本地工具。显式指定 `--mcp` 时发现并绑定获准的 MCP 工具。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.workflow --agent --mcp stdio "请通过 MCP 查询模拟设备 SIM-002 的供电电压。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.workflow --agent --mcp stdio "请通过 MCP 综合检查 SIM-002 的状态、电压、温度和故障码，并区分模拟观测和可能原因。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.workflow --agent --mcp stdio "请通过 MCP 查询模拟设备 SIM-999 的供电电压。"
.\.venv\Scripts\python.exe -X utf8 -m stm32_diagnostic_agent.workflow --agent "请调用本地 read_voltage 读取模拟设备 SIM-002 的供电电压。"
```

核对输出的 `tools`。第一条应看到 `mcp_device__read_voltage` 和 `status: ok`。第二条核对四个 `mcp_device__` 工具的轨迹。第三条应出现 `mcp_tool_error`，且没有取得读数。最终可能为 `insufficient`，此状态可返回退出码 0，以 JSON 状态和工具记录为准。第四条应出现本地 `read_voltage`。模型只给出答案却没有对应工具轨迹时，该次联调尚未验证 MCP 取证。需要直接核对 LangGraph 的关联 ID 和回执读数时，使用[只输出摘要的真实 API 检查脚本](docs/阶段三开发记录.md#langgraph-原始调用关联核验)。

如需使用 HTTP，先在另一个 PowerShell 窗口启动服务，再将上述命令中的 `--mcp stdio` 替换为 `--mcp streamable-http --mcp-url http://127.0.0.1:8000/mcp`。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.mcp_server --transport streamable-http --port 8000
```

使用 SQLite 人工审批时，复用原有 `--require-approval` 和 `--resume`。例如以 `--checkpointer sqlite --thread-id mcp-review --require-approval --approval-tools mcp_device__read_voltage` 暂停电压工具请求。恢复命令保留相同的 `--mcp`、传输参数、保存器、线程、审批工具和预算配置，加上 `--resume --approval-id <实际ID> --decision approve` 并省略原问题。批准后重新发现并验证工具，拒绝时直接关闭待审批批次。

第 3.6 步真实 LLM API 已由用户验收。离线专项使用 Mock LLM 和真实本机 MCP 服务，具体设计见[阶段三开发记录](docs/阶段三开发记录.md#第-36-步-mcp-接入-langgraph-agent)。

```powershell
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/workflow-mcp-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_mcp.py -p no:cacheprovider --basetemp $tempDir
```

### MCP 安全与故障注入

Agent 仍只允许预先确认的四个只读工具，`device_id` 在发送前按本项目格式校验。MCP 结构化读数只保留项目约定字段和来源，工具结果在进入模型前有 **16 KiB** 限额。协议不一致、断连和超时均不会自动重发工具。客户端停止等待后，对端仍可能继续执行原请求。

专项使用 Mock LLM、本机测试 Server 和虚假密钥。它不调用真实模型或设备。

```powershell
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/mcp-security-' + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q tests/test_mcp_security.py -p no:cacheprovider --basetemp $tempDir
```

安全检查、受控日志和剩余边界见[阶段三开发记录](docs/阶段三开发记录.md#第-37-步-mcp-安全与执行预算加固)。

### 阶段三最终验收

在项目根目录串行运行 MCP 联合专项和全量离线回归。每次分配独立的 pytest 临时目录，避免与已有缓存和检查点争用。

```powershell
$py = '.\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path logs | Out-Null
$tempDir = Join-Path $PWD ('logs/mcp-acceptance-' + [guid]::NewGuid())
& $py -m pytest -q tests/test_mcp_server.py tests/test_mcp_client.py tests/test_mcp_adapter.py tests/test_mcp_agent.py tests/test_workflow_mcp.py tests/test_mcp_security.py -p no:cacheprovider --basetemp $tempDir
$tempDir = Join-Path $PWD ('logs/full-acceptance-' + [guid]::NewGuid())
& $py -m pytest -q -p no:cacheprovider --basetemp $tempDir
& $py -m pip check
& $py -m compileall -q src tests
git diff --check
```

真实 API 复验使用上面两个 Agent 小节的命令。综合结果应将 `fault`、`2.8 V`、`87.6 °C` 和 `MOCK_OVERTEMP` 标为模拟观测，可能原因与排查建议单独表述。启动和调用计入预算，核对原生的 `tool_calls` 或 LangGraph 的 `tool_call_count` 与停止状态。stdio 请求完成后由客户端回收子进程。HTTP 请求结束后客户端关闭连接，手动启动的 Server 由启动窗口按 `Ctrl+C` 停止。

阶段三 MCP 工程实践已全部通过人工验收。原生 Python Agent、LangGraph Agent 的真实 API 验证以及 stdio 与 Streamable HTTP 综合验证均通过。最终结果为全量离线 642 项、MCP 专项 92 项。阶段四 Agent Skills 以 `v0.3.0` 为工程基线。验收范围和限制见[阶段三综合验收记录](docs/阶段三开发记录.md#第-38-步-综合验收与成果总结)。

## 阶段二 最小 LangGraph 工作流

第 2.12 步的架构审查、缺陷修复、验收结果及真实 API 综合命令见
[阶段二验收报告](docs/阶段二验收报告.md)。

在项目根目录使用现有虚拟环境安装阶段二依赖并运行独立入口。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "STM32串口接收偶尔丢包"
```

命令输出 JSON，包括去除首尾空白后的问题、模拟上下文、演示结果、执行顺序和消息。
预期 `diagnosis_context.simulated` 为 `true`，`visited_nodes` 依次包含
`validate_input`、`prepare_diagnosis`、`finalize`。空白问题退出码为 `2`。
`messages` 依次输出一条 `human` 和一条 `ai`，每条包含 `type` 和 `content`。
图使用 `operator.add` 追加节点记录，使用 `MessagesState` 的 `add_messages` 按消息 ID 合并。
工作流独立于阶段一 Agent，可直接用本地模拟输入练习 State 与 Reducer。

使用 `--real` 启动真实诊断图。该模式沿用本地 `.env` 的 LLM、Embedding、
Chroma 和可选 Rerank 配置，需先按下文完成知识库建库。默认混合检索，可通过 `--mode` 切换，
或以 `--rerank`、`--no-rerank` 覆盖当次重排配置。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "根据模拟资料，STM32 启动后没有输出时记录了什么？" --real --source simulated_startup.md
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "根据模拟资料，STM32 启动后没有输出时记录了什么？" --real --mode keyword --no-rerank --source '..'
```

第 2.4 步在 `retrieve_knowledge` 后按可提交给模型的来源映射选择分支。
第一条有可用证据时走 `validate_input → retrieve_knowledge → generate_diagnosis → finalize`。
第二条通过关键词模式和精确来源过滤验证
`validate_input → retrieve_knowledge → insufficient_evidence → finalize`。
由工程正常建库的文档来源是知识根目录内的相对文件路径，`..` 不会匹配其中任何文件。
该命令需要有效的本地配置和已有索引，执行这条分支时无需请求 Embedding、Rerank 或聊天模型。
输出 `status`、诊断文本、已引用来源和提交给模型的来源摘要。仓库内模拟资料标为
`simulated: true`。无可用证据时返回 `insufficient`，两个来源列表为空。
模型也可能在有证据的分支报告 `insufficient`，实际分支可由 `visited_nodes` 识别。
配置、检索、模型或序列化失败时输出受控错误分类，退出码为 1。

结构、State 字段和验证记录见 [阶段二开发记录](docs/阶段二开发记录.md)。

### 阶段二第 2.5 步 工具调用型 Agent

用 `--agent` 运行 ToolNode 循环，沿用聊天模型配置和原只读工具注册表。设备工具使用本地模拟数据，
只有模型选择知识库工具时才需要相应的知识库和检索配置。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "请调用 read_voltage 读取模拟设备 SIM-002 的电压，明确这是模拟读数。" --agent
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "请调用 read_voltage 读取模拟设备 SIM-002 的电压。" --agent --max-tool-calls 0
```

上面的命令用真实模型决定是否调用工具。第一条若选中工具，`visited_nodes` 将显示
`call_model → tools → call_model`，正常完成后为 `completed`。第二条在模型发出工具请求时
返回 `budget_exhausted`，工具计数为 0，退出码为 1。默认额度为 8 次模型调用、16 条提交给
ToolNode 的工具请求。普通问答仍可直接结束。输出包含工具状态和经工具回执校验的知识来源摘要。

稳定验证工具执行与整批超限时，可运行使用 Fake 模型的离线用例：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_agent.py -k "one_tool_message_round_trip or budget_cancels_whole_batch"
```

第 2.6 步的 `--agent` 沿用 `AGENT_*` 执行配置。默认整体 120 秒、单个工具 30 秒、
模型每轮最多 3 次尝试（含首次）。可用 `--task-timeout` 和 `--max-attempts` 覆盖本次设置。
后者只影响模型节点，工具内的请求重试仍取 `AGENT_MAX_RETRIES`。
输出分别统计模型逻辑调用、节点尝试、模型接口尝试和 HTTP 请求尝试，超时返回 `timed_out` 和退出码 1。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_reliability.py
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "请用 read_voltage 查询模拟设备 SIM-002 的电压，并注明数据为模拟值。" --agent --task-timeout 60 --max-attempts 3
```

第一条用模拟 HTTP 和时钟稳定验证重试、退避、时限和异常退出。第二条按真实配置执行，
正常时返回 `completed` 以及非空结果。若模型选择工具，结果应标为模拟值。
同步请求的传输超时会按剩余预算收紧，正在阻塞的同步操作可能在截止时间之后才返回。

### 阶段二第 2.7 步 Tracing 与 Streaming

`--agent` 支持本地追踪和实时进度。下面的手动命令使用现有聊天模型，工具读取仓库内的模拟设备。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "请用 read_voltage 读取模拟设备 SIM-002 的电压，明确标注模拟数据。" --agent --stream --trace-local
Get-ChildItem .\logs\traces\*.jsonl | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | Get-Content -Encoding UTF8
```

`--stream` 将节点、工具、重试和错误等安全事件逐行写入 stderr，stdout 仍输出一次最终 JSON。
该 JSON 包含 `trace_id`、`elapsed_seconds`、执行计数、`token_usage` 和追踪状态。
`--trace-local` 将任务及其各层 span 写到 Git 忽略的 `logs/traces/<trace_id>.jsonl`。
读取到的电压是模拟值。若模型选择工具，可在追踪中看到 `tools` 和 `tool_call`。
未配置真实接口时，运行离线专项测试可稳定复现重试、预算耗尽和超时。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_observability.py
```

云端追踪需显式启用 `--agent --trace-langsmith`。上传使用空输入和经过白名单筛选的执行摘要。
模拟和独立 RAG CLI 继续使用原有输出与入口。`--stream` 提供进度事件，同步模型的最终回答一次性返回。
完整统计口径、安全边界与 [LangSmith 手动验收步骤](docs/阶段二开发记录.md#langsmith-手动验收) 见阶段二开发记录。

### 阶段二第 2.8 步 Checkpointer 与会话

工具型 Agent 默认使用 `--checkpointer none`。`memory` 在同一个 Python 进程内复用状态，`sqlite` 支持跨进程读写。
启用保存器时请提供独立的演示 `--thread-id`。SQLite 默认使用 `data/checkpoints/agent.sqlite3`。

~~~powershell
# 离线验证同一内存线程续问及不同线程隔离，使用 Fake 模型。
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_checkpoint.py -k 'memory or across_processes'

# 使用现有模型配置运行进程内两轮对话。
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "记住模拟标记 DEMO-28。" --agent --checkpointer memory --thread-id memory-demo --next-query "上一问的标记是什么？"

# 使用两个独立进程向同一个 SQLite 线程发问，再查看摘要。
$threadId = "demo-" + [guid]::NewGuid().ToString("N")
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "记住模拟标记 DEMO-28。" --agent --checkpointer sqlite --thread-id $threadId
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "上一问的标记是什么？" --agent --checkpointer sqlite --thread-id $threadId --stream
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow --agent --checkpointer sqlite --thread-id $threadId --show-state
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow --agent --checkpointer sqlite --thread-id $threadId --show-history
~~~

查询摘要使用 LangGraph 原生快照接口，无需模型密钥。指定 `--checkpoint-db` 时使用可信的本地 `.sqlite3` 文件，查询和写入使用同一路径。
该文件可以包含原始对话、模拟工具结果和知识资料。请只使用演示数据与不含身份信息的会话 ID。持久化格式、状态字段和失败后续问规则见
[阶段二开发记录](docs/阶段二开发记录.md#2026-12-07-第-28-步-checkpointer-与状态持久化)。

### 阶段二第 2.9 步 工具人工审批

审批默认关闭。开启 `--require-approval` 后，包含 `read_voltage` 的整批请求会在实际执行前暂停。
使用 `--approval-tools` 指定其他已注册工具，可重复传入。CLI 暂停时输出 `pending_approval`、`thread_id`、
`approval_id` 和安全批次摘要，退出码为 3。批准从同一检查点继续，拒绝为每条请求写入取消回执并返回退出码 4。

~~~powershell
# 使用 Fake 模型，离线验证批准、拒绝和 SQLite 跨进程恢复。
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_approval.py

# 使用现有模型配置，在当前内存进程看到审批请求后，输入 approve 或 reject。
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "请调用 read_voltage 读取模拟设备 SIM-002 的电压。" --agent --checkpointer memory --thread-id approval-demo --require-approval --interactive-approval
~~~

使用 SQLite 时，在同一 Thread ID 下先发起请求，再执行 `--resume --decision approve|reject --approval-id <ID>`。
恢复命令省略原问题，并沿用发起时的工具审批策略和执行预算。两种决定的完整命令和预期结果见
[阶段二开发记录](docs/阶段二开发记录.md#第-29-步-人工审批)。

### 阶段二第 2.10 步 Send 并行诊断

通过 `--parallel` 启动独立诊断图。重复传入 `--task` 选择 `knowledge`、`voltage`、`temperature` 或 `fault_code`。
设备检查需要显式提供 `--device-id`。默认最多同时运行 3 个 Worker，整批最多 8 项检查和 24 次 HTTP 请求尝试。
通过 `--max-concurrency`、`--max-tasks`、`--max-requests` 和 `--task-timeout` 调整额度。

~~~powershell
# 离线验证实际并发、调用额度、结果归并和异常分支。
New-Item -ItemType Directory -Force .\logs | Out-Null
$parallelTestDir = Join-Path $PWD ("logs\pytest-parallel-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp $parallelTestDir tests/test_workflow_parallel.py

# 空任务离线验证。预期 insufficient / no_tasks，模型调用数为 0。
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "模拟检查" --parallel --stream --trace-local

# 使用现有模型及知识库配置，手动综合验证模拟读数和知识资料。
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "结合资料排查启动无输出，并说明模拟设备读数。" --parallel --task knowledge --task voltage --task fault_code --device-id SIM-002 --max-concurrency 3 --stream --trace-local
~~~

最终 JSON 区分计划、分发、实际执行、成功、失败和信息不足，按计划编号展示任务结果。
知识工作项通过 Chunk ID 关联引用，设备结果标为模拟。流式进度通过 stderr 输出，JSONL 保存于 `logs/traces/`。
并行入口接受本地追踪，人工审批、跨轮会话及云端追踪使用原有入口。详细设计和预期结果见
[阶段二开发记录](docs/阶段二开发记录.md#第-210-步-send-并行诊断)。

### 阶段二第 2.11 步 子图与结构化诊断

使用 `--modular --diagnosis-mode knowledge|parallel` 选择知识或并行诊断子图。两个入口均输出同一 Pydantic 报告，
含可信执行状态、来源、检查结果、模型分析和执行计数。设备检查仍需显式提供模拟编号。

~~~powershell
# 离线验收父子图、结构化解析与共享预算。
.\.venv\Scripts\python.exe -m pytest -q tests/test_workflow_modular.py

# 真实 API 手动验收，沿用现有模型和知识库配置。
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "根据模拟资料排查 STM32 启动无输出。" --modular --diagnosis-mode knowledge --mode keyword --source simulated_startup.md --no-rerank --stream --trace-local
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.workflow "结合资料和模拟电压排查启动无输出。" --modular --diagnosis-mode parallel --task knowledge --task voltage --device-id SIM-002 --max-concurrency 2 --stream --trace-local
~~~

默认使用 `--structured-method json_mode`。模型支持工具调用时可显式选择 `function_calling`。只支持普通文本 API 的模型可试用
`prompt_json`，仍按同一 Schema 严格解析。供应商拒绝所选方式或返回非法结构时会报告失败，需手动选择适用方式。
正常诊断仅使用子图中的一次逻辑模型调用。子图输入输出、追踪及实际限制见
[阶段二开发记录](docs/阶段二开发记录.md#第-211-步-子图与结构化诊断)。

## 从配置到故障诊断

1. 在项目根目录准备 Python 3.12 或更高版本。已有可用的 `.venv` 时可直接安装项目依赖。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   .\.venv\Scripts\python.exe -m pip check
   ```

   如果根目录还没有 `.env`，执行 `Copy-Item .env.example .env`，再编辑本地文件。
   `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 对应支持 Tool Calling 和所选结构化输出方式的聊天模型。
   `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL` 对应独立的向量模型。
   知识库默认使用 `data/chroma_db/`。如需重排，配置 `RERANK_ENABLED=true` 及对应供应商的密钥、地址和模型。
   进程环境覆盖同名 `.env` 项，执行预算默认值见第 8 步。

2. 首次使用时建立知识库。已有同配置、同知识目录的索引时可直接查询。
   建库将目标 Collection 同步为输入目录的完整快照，移除已不在输入目录的旧块。

   ```powershell
   .\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.build build --knowledge-dir data/knowledge
   ```

3. 运行两条代表性的真实接口验证。第一条只走独立 RAG，第二条验证 Agent、模拟设备、知识检索和结构化报告。

   ```powershell
   .\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.ask "根据模拟资料，启动后没有输出时记录了什么？" --source simulated_startup.md --show-context
   $task = '查模拟设备控制板 B 的编号，分别读取温度、电压和故障码，再用 search_knowledge 查询 simulated_startup.md，综合诊断并给出排查建议。'
   .\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.diagnose $task --structured-method json_mode
   ```

   核对独立 RAG 的 `citations.cited` 与上下文映射，再核对报告的 `SIM-002`、
   `87.6 °C`、`2.8 V`、`MOCK_OVERTEMP` 和 `references`。
   报告退出码 0、2、1 分别表示完整、部分、失败或超限。
   如需查看自然语言结果及完整工具回执摘要，可以用 `agent.run $task --verbose` 替换第二条命令。
   相关测试和本地离线命令见 [测试说明](tests/README.md)。

## Directory

```text
STM32_Diagnostic_Agent/
├── .venv/                         # 项目虚拟环境，不纳入版本管理
├── .env.example                   # 本地配置模板，不含真实密钥
├── .gitignore
├── pyproject.toml                 # 包元数据、依赖及 pytest 配置
├── README.md
├── docs/
│   ├── 交接记录.md                 # 修改范围、验证结果及未完成事项
│   ├── 阶段二开发记录.md           # 最小 LangGraph 工作流与验证记录
│   └── 阶段一验收报告.md           # 架构、覆盖矩阵与维护边界
├── data/
│   ├── knowledge/                 # 知识原始资料；附带少量标记为模拟的资料
│   │   ├── README.md
│   │   ├── simulated_startup.md
│   │   └── simulated_faults.txt
│   ├── chroma_db/                 # 运行建库后生成，已忽略，不纳入版本管理
│   └── mock/                     # 模拟设备快照及说明
├── src/stm32_diagnostic_agent/
│   ├── __init__.py
│   ├── __main__.py                # 仅打印初始化状态
│   ├── config.py                  # 环境变量、.env 读取与 Pydantic 校验
│   ├── exceptions.py              # 安全异常与统一错误类型
│   ├── execution.py               # 任务预算、请求计数与退避重试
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
│   ├── tools/                    # 模拟设备、知识检索、注册表及验证入口
│   ├── messages/
│   │   ├── __init__.py            # 导出 MessageManager
│   │   ├── manager.py            # 内存历史、完整消息与工具 ID 关联
│   │   └── chat.py               # 固定两轮对话的手动验证入口
│   ├── agent/                    # 执行循环、报告生成与 CLI
│   ├── workflow/                 # 独立的最小 LangGraph 工作流
│   └── schemas/                  # Pydantic 诊断事实、分析和最终报告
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
    ├── test_stage_one_acceptance.py # 临时 Chroma + CLI 综合验收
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
# 在项目根目录安装工程及全量测试所需依赖
.\.venv\Scripts\python.exe -m pip install -e ".[dev,mcp]"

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
.\.venv\Scripts\python.exe -m pip install -e ".[dev,mcp]"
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
| langgraph | `>=1.2.25,<1.3` | 阶段二 Graph API 的 State、节点和固定边 |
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
项目使用 LangChain 的模型集成及核心包，阶段二单独引入 LangGraph。向量存储使用本地 Chroma。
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

按 Environment 安装 `.[dev,mcp]` 后运行全量离线测试，无需本地 `.env` 或真实 API Key：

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

## Tool Definition and Registry

`create_tool_registry()` 用 LangChain `StructuredTool` 注册五个工具。
名称和描述来自工具定义，参数来自带类型、约束和描述的 Pydantic 模型。
`schema` 命令调用 LangChain 的 `convert_to_openai_tool()` 查看模型收到的工具结构。

| 工具 | 参数与返回 |
| --- | --- |
| `get_device_id` | `device_name` 为完整模拟设备名称，返回编号、名称及模拟状态 |
| `read_temperature` | `device_id` 格式为 `SIM-001`，返回 `temperature_c`，单位 °C |
| `read_voltage` | 同一编号格式，返回 `voltage_v`，单位 V |
| `read_fault_code` | 同一编号格式，返回模拟 `fault_code`，`NONE` 表示样例无故障 |
| `search_knowledge` | 必填 `query`，可选 `mode`（默认 hybrid，可选 vector 或 keyword）、`chip_model`、`file_type`、`source` |

`data/mock/devices.json` 的顶层包含 `simulated: true` 和 `devices` 数组。
设备记录包含 `device_id`、`device_name`、`state`、`temperature_c`、`voltage_v`
和 `fault_code`。控制板 A 为正常样例，控制板 B 和采集板 C 为不同异常样例。
读数和故障代码仅演示模拟查询。名称或合法编号未找到时返回 `status: not_found`。
设备结果均带 `simulated: true`。

`ToolRegistry.register()` 注册工具，`get()` 查找，`contains()` 检查存在性，
`remove()` 移除，`list_tools()` 返回能直接交给 `bind_tools()` 的列表。
名称规则为小写字母开头，最多 64 字符，可含小写字母、数字及下划线。非法名称或重名
抛 `ValueError`，按名称查找或移除未注册项抛 `KeyError`。

`search_knowledge` 打开第 4 步已准备的 Chroma，复用 HybridRetriever、
Rerank 和结果控制。过滤为精确匹配，多个条件取交集。
输出 `status`、`mode`、`rerank_status`、`rerank_error_code`、`used_chars` 和
`results`。每条 `results[].hit` 含 Chunk ID、原文、Metadata、原始检索分数及类型，
外层保留名次与可用的重排分。该工具到原始证据块为止。生成式问答仍由原 `rag.ask` 提供。

`LLMClient.invoke(messages, tools=registry.list_tools())` 在该请求上使用
`ChatOpenAI.bind_tools()`，并返回完整 `AIMessage`。
`select` 检查并展示 `tool_calls` 的 `name`、`args`、`id`，
使用现有 `LLM_*` 配置和支持 Tool Calling 的模型。模型调用请求与工具执行是分开的，
其中直接执行只由手动 `call` 命令触发。模型没有选择工具或选择无效时，`select` 返回 1。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.tools.check list
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.tools.check schema read_temperature
'{"device_id":"SIM-002"}' | .\.venv\Scripts\python.exe -m stm32_diagnostic_agent.tools.check call read_temperature --args -
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.tools.check select "请用工具读取模拟设备 SIM-002 的温度。"
```

使用 `call search_knowledge` 时沿用现有库及 `EMBEDDING_*`、`RERANK_*` 配置。
`--args -` 从标准输入接收 JSON 参数。只有实际调用知识库工具才读取对应检索配置。

## Agent Loop

`AgentLoop(llm, registry, system_message=..., max_rounds=8, max_tool_calls=16).run(task)`
创建独立的 `MessageManager`，保存系统消息和用户任务。每轮调用现有 `LLMClient` 并绑定注册工具，
保留原始 `AIMessage` 和它的调用及元数据。Python 按本轮请求顺序从注册表查找工具并执行，
由 LangChain 工具校验 Pydantic 参数。完整工具 JSON 通过 `ToolMessage` 回传，
`tool_call_id` 使用原始调用 ID。当前批次全部补齐后，模型才收到完整历史并继续。
无工具请求且有完整文本时，Agent 返回最终回答。

四个设备工具读取本地模拟数据，`search_knowledge` 返回第 5 步保存的证据块和 Metadata。
模型可基于这些结果分析。独立的带编号引用问答仍用 `rag.ask`。

| 结果字段 | 含义 |
| --- | --- |
| `status` / `answer` | `completed`、`failed` 或 `limit_reached`，完成时提供最终文本 |
| `model_rounds` | 实际尝试的模型请求轮数，包含失败请求 |
| `tool_calls` | 已处理的工具请求数，包含未知工具、非法参数和执行失败 |
| `trace` | 每条请求的轮次、关联 ID、注册工具名、脱敏参数、状态和错误分类 |
| `messages` | Python 接口保留完整历史及工具 JSON，非法关联的响应另存于 `rejected_response` |
| `error_code` / `error_message` | 失败或上限退出原因 |

有合法关联的未知工具、参数错误、工具执行失败会收到同一 ID 的错误 `ToolMessage`，
其余同轮请求继续处理。SDK 标记为解析失败的请求若仍有完整关联，也会收到错误回执。
缺失或重复 ID 等无法关联的问题在整批执行前终止。模型异常、空回答和已识别的截断返回失败。
最后一轮仍要求工具或整批请求超出工具额度时，跳过整批并返回 `limit_reached`，
轨迹标记为 `skipped`，不计入已处理工具数。工具次数刚好用完时，剩余模型轮次仍可生成最终回答。

从项目根目录运行真实联调。沿用支持工具调用的生成模型配置和已建好的知识库：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.run "先查模拟设备控制板 B 的编号，再读取温度、电压和故障码。请用 search_knowledge 检索启动后没有输出的模拟资料，综合结果并说明来源。" --verbose
```

`--max-rounds` 和 `--max-tool-calls` 覆盖默认上限。标准输出为 JSON，展示回答、工具轨迹、
模拟读数和检索位置。 `--verbose` 在标准错误显示轮次、工具名、调用 ID、脱敏参数和状态。
自由文本参数保留在内存原始消息中，日志只展示字段和安全摘要。退出码 0 表示收到最终回答，1 表示失败或达到上限。

## 结构化故障诊断报告

`DiagnosisReporter(llm, method="json_mode").generate(agent_result)` 接收一次已有
`AgentLoop.run(task)` 的结果。报告从消息中按调用 ID 和工具名读取成功回执，
比对设备编号或名称，按设备聚合读数。相同读数合并，冲突字段置为 `null`，
各次原始观测和冲突原因留在报告中。报告阶段使用同一个 LLM 发起至多一次逻辑分析调用，
临时 HTTP 错误按第 8 步策略重试。报告直接复用已有工具和检索结果。

| JSON 字段 | 职责 |
| --- | --- |
| `status` / `agent_status` | 报告状态与原 Agent 退出状态独立记录 |
| `simulated` / `devices` | 模拟数据标识、按编号聚合的名称、状态、摄氏温度、伏特电压和故障码 |
| `observations` | 单次成功工具读数、工具名称和原调用 ID |
| `analysis` | 模型生成的风险等级、可能原因、排查建议、总结及参考编号。风险为 `unknown`、`low`、`medium` 或 `high` |
| `references` | 经程序验证的实际引用，每项含任务编号、Chunk ID 及原始 Metadata |
| `data_insufficient` / `issues` | 证据不足标志和可定位的冲突、无效或失败回执 |
| `citation_status` / `invalid_reference_ids` / `error_code` | 引用校验状态、格式合法但不存在的编号及失败分类 |

跨轮次按 Chunk ID 去重后统一分配 `S1`、`S2` 等编号。同 ID 对应不同内容或来源时剔除。
模型收到问题、设备事实和带编号的证据正文。最终的文件位置、页码和行号只从本地
Metadata 映射恢复。程序校验声明的编号和分析正文中的引用编号。编号可验证来源关联，
结论是否受到正文支持仍需人工核对。模拟风险是模型分析。

默认的 `json_mode` 使用 DeepSeek Chat Completions 的 JSON Output 协议
`response_format={"type":"json_object"}`，提示词给出 JSON 示例，响应经 LangChain 和本地
Pydantic 解析。沿用已有的 `LLM_*` 配置。其他供应商需确认具体模型支持所选方式，
支持函数工具参数生成的模型可显式选择 `--structured-method function_calling`。
函数方式这里只用于解析报告参数，不调度业务工具。服务拒绝时报告错误，不自动切换方式。
[DeepSeek JSON Output 文档](https://api-docs.deepseek.com/guides/json_mode/)

读数缺失、证据为空或报告未引用已有证据时，按实际情况输出 `partial`，生成的分析风险置为
`unknown`。设备和知识证据均为空时跳过报告请求。Agent 失败或触及上限时沿用原状态，
保留已收集的事实。报告请求失败、结构校验失败或包含非法引用时保留事实，
输出 `failed`，`analysis` 为 `null`。

从项目根目录执行完整联调，沿用支持 Tool Calling 和 JSON Output 的模型、
现有 Embedding 配置、已建 Chroma 库及启用时的 Rerank 配置。

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.agent.diagnose "请查模拟设备控制板 B 的编号，分别读取其温度、电压和故障码，再用 search_knowledge 检索 STM32 启动后没有输出的模拟资料，综合诊断并给出排查建议。" --structured-method json_mode
```

标准输出为格式化 JSON。退出码 `0` 表示报告完整，`2` 表示证据或报告不完整，
`1` 表示失败或达到 Agent 上限。普通 `agent.run` 和独立 `rag.ask` 仍可分别运行。

## 第 8 步 异常处理与安全退出

现有 LLM、Embedding、Rerank 客户端保留各自的异常及历史 `code`。
新增 `kind` 区分错误类别。例如 HTTP 401 与 403 的旧 `code` 都可能是
`authentication`，但 `kind` 分别为 `authentication` 和 `permission`。
诊断字段只保存底层异常类型名、HTTP 状态和受控错误码。日志不会记录请求头、响应正文或底层异常堆栈。

| 类别 | 处理 |
| --- | --- |
| `configuration`、`authentication`、`permission` | 不重试。模型请求或未降级的工具依赖触发失败退出 |
| 临时 `network`、`timeout`、`rate_limit`、`server` | 只重试安全的推理请求。覆盖可恢复的连接错误、请求超时、HTTP 408、429、500、502、503、504。已识别的证书错误及明确的额度耗尽不重试 |
| `invalid_arguments`、`unknown_tool` | 以关联的错误 ToolMessage 回传。参数错误允许模型在纠错额度内重新提交修正后的请求 |
| `structured_output` | 格式不支持、解析失败或校验失败时报告失败，保留工具事实。后续尝试需来自新的任务 |
| `budget` | 停止发起新调用，给同批未执行请求补上带原调用 ID 的错误 ToolMessage，保留已获得的事实和轨迹 |

`AgentLoop` 使用单调时钟管理整个任务和每次工具调用的预算。
每次 SDK/HTTP 尝试使用服务自身超时与剩余预算中的较小值。ChatOpenAI 和 OpenAIEmbeddings
的 SDK 重试设置为 0，Rerank 的 HTTP 适配器也只由任务层重试。重试范围仅包含聊天推理、单个
Embedding HTTP 批次和一次 Rerank 评分请求。这些请求没有设备或索引写入副作用，但重试可能增加 API 费用。
独立 LLM、Embedding 与 Rerank 命令保持原有的无自动重试行为。

退避为 `base × 2^(重试序号-1)`，乘以 `1 + jitter × U[0,1)` 后受最大等待限制。
遇到 429 时优先满足有效的 `Retry-After`（秒数或 HTTP 日期）。如果服务器要求的延时超过
等待上限，或等完已没有任务或工具预算，则保留原请求错误并停止重试。
Rerank 的 `RERANK_ON_ERROR=rrf` 仍会显式降级，并通过 `rerank_status` 和错误分类报告。

工具在调用线程内同步执行。预算可阻止新调用，也可缩短嵌套 HTTP 的阶段超时。
已经阻塞的本地工具、数据库操作或底层传输可能在截止时间后才返回。SDK 超时按连接、读取等阶段生效。
若工具迟到但成功，保留该回执，任务状态仍为 `limit_reached`，其余请求以错误回执结束。

| 新环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `AGENT_TASK_TIMEOUT` | 120 秒 | 整个任务预算，诊断 CLI 的结构化报告调用共享该预算 |
| `AGENT_TOOL_TIMEOUT` | 30 秒 | 每次同步工具调用预算 |
| `AGENT_MAX_RETRIES` | 2 | 每条可重试 HTTP 请求的额外尝试数，0 关闭 |
| `AGENT_RETRY_BASE_DELAY` | 0.5 秒 | 首次重试基础延迟 |
| `AGENT_RETRY_MAX_DELAY` | 8 秒 | 每次退避的等待上限 |
| `AGENT_RETRY_JITTER` | 0.25 | 乘法抖动比例，范围 0～1，0 关闭 |
| `AGENT_MAX_REPEAT_CALLS` | 2 | 同工具名和同参数最多执行次数，0 关闭。JSON 对象按键排序，数组顺序和参数值保留 |
| `AGENT_MAX_TOOL_CORRECTIONS` | 2 | 每次任务允许反馈参数错误后继续请模型修正的次数 |

命令行从进程环境及 `.env` 读取上述设置，Python 调用可传入 `ExecutionSettings`。
默认的 8 轮模型请求和 16 条工具请求上限继续有效。纠错请求计入工具次数，
被跳过的请求只记录轨迹。模型最终给出文本，但仍有未恢复的工具错误时，
状态为 `failed`，错误码为 `unresolved_tools`，同时保留文本和已取得的证据。

`model_rounds` 是 Agent 逻辑轮数，`model_request_attempts` 是模型 SDK 请求尝试数，
`request_attempts` 还包括 Embedding 和 Rerank 请求尝试数。`retry_attempts` 只记录
实际启动的额外请求，`retry_events` 记录服务、尝试序号、错误类别和等待时间。
`agent.diagnose` 的 `execution` 另列报告逻辑调用数 `report_model_calls`，并保留工具轨迹。
失败报告仍列出 `evidence_sources` 和 `rerank_fallbacks`，实际引用见 `references`。

离线异常验证可查看实时日志。真实回归沿用前两节的 `agent.run` 与 `agent.diagnose` 命令。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_execution.py -o log_cli=true --log-cli-level=INFO
```

## Scope

后续设备输入限定为模拟数据。当前 RAG 功能范围到带来源追溯的单次问答。
原有 `python -m stm32_diagnostic_agent` 仍是初始化提示入口，本步未修改。
第六章最终测试结果、审批边界和部署限制见[第六章验收报告](docs/第六章验收报告.md)。

第八章统一 ContextBuilder 覆盖普通及结构化模型调用、RAG 和 Agent 工作流，默认 128K 窗口、100K 输入预算与 16K 输出上限。正式多 Worker 部署目标为 Linux Python 3.12，原生 Windows 四 Worker 关闭仍有已知限制。源码审查、测试和归档说明见[第八章验收报告](docs/第八章验收报告.md)。
