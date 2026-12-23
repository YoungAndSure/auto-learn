# Auto Learn

给一份材料，先看作者试图回答哪些问题，再用自己的话解释。程序对照证据指出最影响结论的差距。你修正后再核查，达到这道题的目标就继续。

[品茶示例](examples/tea.md) · [两轮对话记录](examples/tea-session.md) · [设计方案](DESIGN.md) · [LangGraph 主图](auto_learn/graph.py)

## 在聊天中学习

安装 [Auto Learn Skill](skills/auto-learn/SKILL.md) 后，直接在 Codex 对话中发送链接、文件或粘贴正文。也可以用 `$auto-learn` 明确指定。

> 用 Auto Learn 带我学这篇文章。我想能判断两次试茶是否足以说明水温的作用。
>
> 开始。
>
> 我觉得可能是降温让茶更好喝。
>
> 今天先到这儿。

下一次说「继续上次的试茶学习」。多项任务无法区分时先选择任务。学习中可以说「给点提示」「请复核 Q01，原文还提到了时间」「我还想问……」「修改目标为……」「切到 Q02」「结束学习」。

### 两个角色如何配合

- **聊天前端**只使用 [JSON 入口](auto_learn/chat.py)。`start` 传材料、目标等，`list` 列出聊天任务，`resume` 取当前提示，`send` 携带会话、当前提示的凭据和原话。前端按 `message` 展示，遇到 `wait_for_user` 即停，不能自动代答或跳题。凭据失效时取回新提示，不重放旧答案。协议不接收模型、评分条件和任意状态更新。前端协议是行为约束，无法阻止拥有文件编辑权限的其他程序直接篡改文件。
- **图内 Agent** 由 [LangGraph](auto_learn/graph.py) 的节点调用。默认使用 [Codex 适配器](auto_learn/agents.py)，通过本机已有的 ChatGPT 登录运行独立的只读非交互任务。只把相应节点的提示词、材料片段和回答交给模型，不提供前端对话历史。不配置 API Key。若调用失败，保留进度，禁止自动更换后端。模型会处理传入内容并消耗 Codex 使用额度。聊天模式默认回查所给材料，关闭额外的网络搜索。缺少外部依据时保留未决项。
- **本机数据**默认放在 `~/.auto-learn/<任务编号>/`，可由宿主通过 `LEARN_HOME` 指定。每个任务包含单独的 SQLite 和文件记录。聊天入口只接管由其创建的任务。

### 安装和扩展（维护者）

另一台 Mac 或 Linux 机器需要已登录的 Codex CLI、uv 和项目源码。可让 Codex 执行 [安装脚本](scripts/install_chat.py)，它用锁文件安装独立的非编辑环境到 `~/.local/share/auto-learn/runtime`，复制技能到用户的 Codex 技能目录，遇到同名安装会停止。单独的 wheel 提供两条程序入口，不自动安装技能。首次使用未发现技能时，重新打开 Codex 会话。

新建任务使用宿主预设的 `LEARN_CHAT_AGENT` 和 `LEARN_CHAT_MODEL`，缺省为 `codex` 和 `default`。已有任务固定使用创建时的配置。显式选择其他服务时需要对应的可用模型和认证。第三方适配器通过 Python 入口点组 `auto_learn.agents` 注册一个接受 `(prompt: str, model: str)`、返回 JSON 字符串的函数。只应安装可信插件，插件代码有宿主进程的权限。所有后端共用同一组输出校验、证据核查和收敛规则。

## 可选的终端入口

运行环境为 macOS 或 Linux、Python 3.11+ 和 uv。在项目目录执行一次安装。

```bash
uv sync --locked
```

如果终端已配置 Anthropic 兼容接口和 `ANTHROPIC_MODEL`，可以直接试下面这条命令。模型会收到示例内容和你输入的回答，可能产生 API 费用。

```bash
uv run learn new examples/tea.md --id tea --provider anthropic \
  --goal '能解释两杯茶的比较为什么不能单独归因于温度，并提出验证方法'
```

计划出现后输入「开始」，也可以直接输入题号。每次用一段话表达自己的理解，回车提交。试着提出一个猜想，然后根据反馈修正。输入 `/pause` 暂停，下一次继续用同一个任务名。

```bash
uv run learn list
uv run learn resume tea
```

只提供材料也可以。程序会拟定目标、生成三组候选问题并给出学习计划。下面演示本地模型的用法，需先启动 Ollama 并安装指定模型。

```bash
uv run learn new examples/tea.md --model qwen3:8b --id local-tea
```

| 使用方式 | 模型设置 | 数据流向 |
|---|---|---|
| 使用本机 ChatGPT 登录 | `--provider codex` | 图内模型接收相应节点的输入，使用 Codex 额度 |
| 本地推理，终端默认 | `--provider ollama --model qwen3:8b`，默认端口 11434 | 调用本机的 Ollama。需有能力按 JSON Schema 稳定输出的模型 |
| Anthropic 兼容接口 | `--provider anthropic`，使用 `ANTHROPIC_API_KEY` 或 `ANTHROPIC_AUTH_TOKEN`，可指定 `ANTHROPIC_BASE_URL`、`ANTHROPIC_MODEL` | 材料分段、问题、回答和核验上下文发给配置的服务 |
| OpenAI 兼容接口 | `--provider openai`，使用 `OPENAI_API_KEY`、`OPENAI_MODEL` 和可选的 `OPENAI_BASE_URL` | 使用支持 JSON 输出的 Chat Completions 服务 |

`--model` 优先于环境变量。凭证只从当前进程环境读取。使用远程接口前检查材料范围。默认不执行外部搜索，使用网址作为材料时仍需下载该网址。

## 材料与目标

```bash
uv run learn new ./path/to/repo --id code --provider anthropic \
  --goal '能从请求入口追踪到数据库读写，说明错误如何返回' \
  -q '请求从哪里进入？' -q '哪些逻辑负责事务？' \
  --seed '我猜每个请求都只执行一次查询。' \
  --context '会 Python，先不研究部署。少提示，让我自己推理。'
```

- 材料支持 UTF-8 文本、Markdown、HTML、带文字层的 PDF、无 DRM 的 EPUB、本地目录、HTTPS 静态网页和形如 `https://github.com/owner/repo` 的公开仓库。私有仓库用本地路径。
- 只需要一个位置参数。用 `--goal` 描述想达到的能力，`-q` 可重复，`--seed` 存放你的猜想，`--context` 提供基础、边界和偏好。加 `--direct` 可直接进入第一题。
- 目录优先读取 Git 跟踪文件的当前工作区内容。普通目录按扩展名筛选。忽略隐藏文件、符号链接、常见依赖及构建目录、部分敏感文件名和超过 1 MiB 的代码文件。过滤无法识别全部敏感内容。公开 GitHub 地址读取默认分支快照。
- 每个阅读单元需要一次模型分析，长材料还要分批归纳。大仓库建议先指定目标模块。用 `--jobs 1` 将片段阅读并发数降到 1。中途断开后 `resume` 会复用已保存的结果。
- 无文字的 PDF 页会列为缺口。程序不做 OCR、动态网页渲染或仓库代码执行。代码结论来自静态阅读，模型对作者动机的推断仍可能有误。

## 学习时的命令

| 输入 | 作用 |
|---|---|
| `/plan`、`/why Q01` | 看完整路径，或查看某题的理由、验收条件和边界。后者可能透露解题方向 |
| `/hint`、`/explain` | 要提示或完整解释，均不计作你已掌握 |
| `/review Q01 理由` | 复核该题最近一次本人回答。复核记录另存，依赖同一回答的条件也会重评 |
| `/skip`、`/defer` | 跳过或暂存。核心题尚未达标时总结会写明部分完成 |
| `/goto Q02` | 切换或重开一道题。选中备选题会将它加入核心路径 |
| `/ask 新问题`、`/goal 新目标` | 重新拟定路径，保留原计划和可沿用的题目记录 |
| `/refresh` | 从原位置读取新快照，对照题目、材料片段和引用变化更新计划 |
| `/pause`、Ctrl-D | 保留提示并退出。在交互终端使用 |
| `/end` | 生成总结，关闭任务。要保留重开题目的能力可用 `/pause` |

也可直接输入「跳过」「给点提示」「这个问题先放着」「今天先到这儿」等常用短语。其余自由文本默认按本人回答处理。完成全部核心题后会自动总结，备选问题不会延长任务。

## 证据与判断

核验节点在本地按关键词和题目来源选取最多三段原文。每一条已支持的判断要有实际存在的引文，每项达标记录还要能找到你的原话和所关联的判断。程序能检查原文是否存在，语义上的支持关系仍由模型判断，可以用 `/review` 质疑。未证实的关键事实会暂缓，不要求你一直修改答案。

可以在 `new` 时附带下列选项。

- `--reference https://…` 指定额外的 HTTPS 文本页，可重复。程序实际读取页面后才将片段加入核验依据。
- `--web` 使用 Brave Search，需要 `BRAVE_API_KEY`。每轮最多两条搜索词，查阅最多三个外部页面。程序要求模型去除私人细节，但无法保证搜索词完全匿名。私有内容建议关闭搜索。
- 在线读取只接受公开 HTTPS 地址，验证每次重定向。若使用把公网域名映射到 `198.18.0.0/15` 的可信 TUN 代理，显式指定的来源可直接读取。需要把自动检索结果也交给该代理时，才设置 `LEARN_TUN_DNS=1`。

## 保存与恢复

终端入口默认目录是 `learning/<任务名>/`。通过 `LEARN_HOME` 或 `uv run learn --root 路径 ...` 自定义。任务文件和 SQLite 均含学习信息，默认 Git 忽略 `learning/`，本地文件未加密。备份时在程序暂停后复制整个目录。

| 位置 | 内容 |
|---|---|
| `sources/S01/v1/` | 原文片段、位置、覆盖情况、知识地图和本地索引 |
| `plans/v1/` | 三个视角的候选题、目标、验收条件、依赖关系和覆盖表 |
| `questions/Q01/R01/` | 本轮提问、回答原文、断言、调查计划、证据、核验、收敛判断、反馈和提交记录 |
| `events/`、`progress.json` | 交互边界的状态历史与当前进度 |
| `backlog.md`、`summary.md` | 暂不展开的问题，以及完成或结束时整理的认知变化 |
| `runtime/` | LangGraph 的 SQLite 检查点、待处理输入和模型调用缓存 |

四个子图分别负责阅读、问题规划、核验和收敛判断。主图在 `interrupt()` 处等待。等待期间进程可以退出。模型请求失败时先修复服务，运行 `resume` 恢复。检查点文件缺失或检测到损坏时，程序尝试从事件和待处理输入重建。业务文件也丢失时需要备份。外部服务响应返回到本地写盘之间的故障可能产生重复费用。

### 单次命令与测试

```bash
uv run learn resume tea --once
uv run learn reply tea '这里还改变了浸泡时长。' --ticket 上条命令打印的编号
uv run pytest -q
uv run ruff check auto_learn tests
```

`--once` 在等待回答时打印 ticket 并退出。相同 ticket 和相同回答重复提交只消费一次，过期 ticket 不会把回答写到下一题。测试使用固定模型返回和真实 LangGraph、SQLite、文件系统，不需要 API 凭证。

完整目标与示意见 [DESIGN.md](DESIGN.md)。当前版采用 JSON 保存结构化业务记录，片段阅读用线程池，三视角用 LangGraph 并行节点。当前未实现隔离代码实验，也没有后台自动运行任务。
