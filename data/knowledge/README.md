# 知识资料目录

本目录作为第 4.1 步离线文档处理的默认根目录，支持 PDF、Markdown、TXT、C、H。

`simulated_startup.md` 和 `simulated_faults.txt` 是**明确标记的模拟资料**，仅验证加载、
切分、Metadata 与 ID，不是官方手册，不作为真实设备诊断或硬件操作的依据。
默认芯片型号均为未知；不得从文件名、目录名或正文提到的芯片名称自动推断适配型号。

默认递归扫描支持的后缀，因此本 README 也会作为 Markdown 文档加载。
目录中的其他格式不参与扫描；显式指定不支持格式的文件会报错。
文本仅接受 UTF-8（支持 BOM），换行统一为 LF；扫描 PDF 不执行 OCR。

从项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m stm32_diagnostic_agent.rag.inspect --chunk-size 160 --chunk-overlap 30
```

输出每块的内容、稳定 ID 和 Metadata；不调用模型，不生成向量或索引。
