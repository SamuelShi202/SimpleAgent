# SimpleAgent 项目规范

## 项目简介
SimpleAgent — 轻量级 AI Agent 核心框架，用于构建可扩展的智能体系统。

## 构建与运行
- **环境管理**：Python 3.13+，使用 venv 虚拟环境
- **包管理**：pip，国内清华镜像源 `https://pypi.tuna.tsinghua.edu.cn/simple`
- **启动**：`python main.py` 或 `python -m src.entry`
- **测试**：`python -m pytest tests/ -v`
- **依赖安装**：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

## 代码规范
- **语言**：代码注释和 docstring 使用中文
- **类型注解**：所有函数必须包含类型注解（Python typing）
- **错误处理**：统一使用自定义 `AgentError`，不吞异常
- **日志**：使用 `logging` 模块，日志级别清晰（DEBUG/INFO/ERROR）
- **异步**：I/O 密集型操作优先使用 `asyncio`

## 架构原则
- **模块化**：每个 Agent 能力作为一个独立模块（tool / skill / connector）
- **配置驱动**：运行时行为由 YAML/JSON 配置控制，避免硬编码
- **可观测**：关键路径必须打日志，支持 tracing
- **国产化优先**：依赖优先选用国内开源方案，网络操作配置国内镜像

## 仓库规范
- **分支命名**：`feature/xxx`、`fix/xxx`、`refactor/xxx`
- **提交信息**：中文简述变更内容，一行标题 + 可选正文
- **工作流**：改完代码先跑测试，再提交

## 开发环境
- **OS**：Windows
- **Shell**：Git Bash
- **Python**：3.13.12（managed by WorkBuddy）
- **Node**：22.22.2 / 24.14.0
- **IDE**：WorkBuddy / CodeBuddy

## 常见陷阱
- `pip install` 永远加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`
- 路径使用正斜杠 `/` 或双反斜杠 `\\`，Windows 注意转义
- 异步代码中避免混用 `asyncio.run()` 和事件循环嵌套
