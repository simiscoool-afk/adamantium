# 运行服务器

[English](../running.md)

设置：[配置](configuration/index.md)。诊断标志：`bin/basalt --help`。多个模型：[模型与路由](configuration/models.md)。每个状态码对客户端意味着什么：[HTTP 接口](../api.md)。

## 启动

页面立刻就绪，模型在它后面加载。加载权重时顶部显示 `Loading` 和进度条上的百分比；在选择器里选一个模型就是加载它。
`/health` 和 `/metrics` 显示加载状态。启动时加载失败会结束服务器。加载期间请求会等待，失败则得到 503。引擎从可执行文件自身的位置找到安装根目录，因此 `data/` 必须在 `bin/` 旁边（或传入 `--expert-profile`）。

## 并发请求：`--parallel N`

`--parallel N`（1 到 8）在批处理槽位里同时服务 N 个请求。更多请求按到达顺序等待。`--max-context` 是共享的：
每个槽位持有 `max-context / N` 个 token（`--parallel 4 --max-context 262144` 得到四个 65,536 的槽位）。比槽位更长的请求
会以 400 拒绝，并指出长度。`--slot-full-context` 让每个槽位都持有完整的 `--max-context`，代价是 N 倍的 KV 缓存。

每个槽位保留两个 checkpoint（系统提示词末尾、最后一轮），因此共用长系统提示词的请求只读一次。

### 会话亲和

开启 `--parallel` 后，指定了会话的请求会进入该会话上次使用的槽位，下一轮就在已有的 K/V 上继续。会话取自这些请求头里第一个
被设置的，其次是请求体的 `session_id`：`x-llm-flow-id`、`x-claude-code-session-id`、`x-session-id`、`x-session-affinity`。
都没有指定的请求按最长公共前缀挑选槽位，其次是最近最少使用的。当该会话的槽位正忙时，请求走平常的挑选逻辑，而这个槽位成为
该会话新的槽位。Claude Code 为一个会话及其并行的 subagent 发送同一个 `x-claude-code-session-id`，所以它们重叠的请求会分散到
不同槽位。

### 与解码槽位并行的提示词

16,384 个 token 以内的提示词一次读完，槽位等待几秒。更长的提示词在自己的线程上与它们并行读取，槽位继续解码。期间到达的
短请求排在当前块的末尾先执行。

## 控制台日志

每行都以 `[server]` 开头，值是 `key=value`。启动时打印一份图例、每个模型一行，以及 `ready`、`loaded`、`kv`、`slots`。
读取提示词时，槽位打印 `pp=<已读>/<总数>` 和速率。请求生成时每 2 秒出现一行 `live`。每个请求以一行 `done` 结束：

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<提示词 token>/<缓存>c`：速率只统计新读的 token。
- `acc`：被接受的 draft 除以提供的 draft。`dl`：每个窗口的 token 数。请求没有 draft 时两者都不出现。
- `end`：`stop`、`length`、`cancelled`、`disconnect` 或 `error`。
- `hit`：专家缓存命中率。`pcie`：路由专家中经 PCIe 读取的比例。

引擎自己的 `basalt ...` 行写入 `~/.cache/basalt/<id>/engine.log`，每个模型文件一个目录（`<id>` 是从文件中取出的 16 位
十六进制数）；引擎启动失败时 `[server] engine log: PATH` 会指出它。该目录也存放会话缓存。不会从模型文件解包任何
内容：服务器从文件 section 读取分词器，引擎与 `basalt-vision` 就地读取其中的 vision projector。

## 统计页面

服务器地址提供一个页面，每秒从 `/metrics`、`/slots` 和 `/api/logs` 更新：GPU 负载、功耗、VRAM 和温度、RAM 与磁盘、
带 60 秒图表的 decode 与 prefill 速率、槽位、最新请求，以及控制台行。

用 `--api-monitor` 启动服务器后，`/api-monitor` 会多出一个请求浏览器：每个模型最近 100 次调用，把提示词、回复、
思考过程与工具调用并列显示。它是一个需要显式开启的开关，而不是默认就有的功能，因为它保存的是别人对你模型说了
什么、模型又回答了什么——留在内存里、交给持有 API key 的人，并在服务器重启时消失。

## 磁盘上的会话：`--conversation-cache-disk-mib`

`0` 表示关闭。给定预算后，至少 8,192 个 token 的会话在离开 RAM、离开会话或退出时写入模型缓存目录下的 `conversations`。
只存系统提示词和最后三轮的状态。文件与创建时的模型和设置绑定，并按哈希校验；坏文件会被删除。目录受预算限制
（最久未用的先删），并且每次写入总是给卷留下 4 GiB 空闲。重启后，以已存会话开头的提示词会把它读回来。

## 睡眠：`--idle-sleep`

在没有请求达到给定秒数后，引擎释放它的 VRAM（驱动把 GPU 状态移到主机内存）。进程和它在 RAM 里的专家副本保留。下一个请求
几秒内唤醒它。仅 Linux。当 GPU 状态放不进空闲 RAM（还要留 8 GiB）时，服务器保持清醒。`--idle-unload` 改为结束进程。

## 按需加载与卸载

`POST /models/load` 与 `POST /models/unload`（与 `/v1/load`、`/v1/unload` 是同一端点）可在不重启服务器的情况下加载模型或将其释放。
请求体为 `{"model": "<名称>"}`（多模型时指定其一），或 `{}`（页面当前显示的模型）。应答为 `{"status": ...}` 并附带该模型的
`/v1/status` 字段；服务器没有该名称时返回 `404`，若有请求正在运行或排队则卸载被拒，返回 `409 model_busy`。两者都要求 JSON
请求体且不得来自外部 `Origin`，因此其他站点的页面无法控制模型；设置 `--api-key` 时由密钥决定调用者能否进入。
`--idle-sleep` 与 `--idle-unload` 按计时器执行相同操作。

## 内存下限

Basalt 会拒绝让机器没有内存可用的设置，并且绝不会缩小你要求的量：

- `--vram-reserve-mib` 低于 256 时在 Windows 和 WSL2 上被拒绝（Linux 上 128）：空闲 VRAM 更少会让驱动把 GPU 内存换页。
- `--ram-reserve-mib`（默认 2048）是留给系统其余部分的空闲 RAM。引擎先分配自己的 host 缓冲，或者在之后页锁定时占住它们的
  RAM；专家层随后取得空闲 RAM 减去保留量、再减去驱动对其 pin 住页面的跟踪（启动日志里的 `RAM floor ...`）。当一部分专家仍留在文件里时，
  专家层还会给读取这些专家所经过的操作系统文件缓存留一个下限：一个提示词 chunk 的文件读取量，加上这些专家中两层的份额，
  至少 4 GiB。在很小的保留量旁边闲置的程序可能被换出。
- 服务期间 RAM 守卫守住保留量：低于它时，把会话停放到磁盘或丢弃。请求最多等 30 秒让 RAM 回来。只有在 RAM 危急时（空闲低于
  1 GiB，或在内存压力下低于保留量）运行中的请求才会以错误停止。`--ram-reserve-mib 0` 关闭守卫。
- SSD 上的专家给出一条警告，所有模型相同：`N experts on SSD (X GiB) · free X GiB RAM`。控制台重复它，统计页面把它的
  Experts 块变为琥珀色。
- 磁盘层保持比保留量高 1 GiB 的下限。
- 会让空闲低于该下限的 `--resident-budget-gib` 会被拒绝，并给出最大的安全值。

## 视觉：`--vision`

`--vision off | dynamic | cpu | <GPU 编号>`（配置：`server` 中的 `"vision"`）。编码器是 Basalt 自己的，所有模式给出的嵌入
逐位相同。所有模式都就地读取模型文件 `vision/mmproj` section 中的 projector。文本仍可能因模式而不同：sidecar 的 VRAM
开销会缩小专家缓存，而哪些专家在 GPU 或 CPU 上运行会改变 logits 的最后几位，所以贪心答案可能在某些 token 后分叉
（`dynamic` 以不同的缓存大小也是如此）。

| 模式 | 编码器运行在 | VRAM 开销 |
| --- | --- | --- |
| `off` | 不运行 | 无 |
| GPU 编号 | 那张卡上的 sidecar `bin/basalt-vision` | 约 2.2 GiB 的专家缓存 |
| `dynamic` | 引擎内，主 GPU 上 | 静息时不占（0.85 GiB pinned RAM） |
| `cpu` | CPU 上的 sidecar | 无 |

`dynamic` 为每张图借用缓存的最后几个槽位，之后再填回（约 70 ms），所以之后缓存完全一致。请求可以命名哪些图像：
[图像来源](configuration/image-sources.md)。图像不能放在系统提示词里。

## 视频

开启图像输入后，Qwen3.8-Flash-Next 也能读取视频。用户消息像指定图像一样指定视频，来源也相同：
[图像来源](configuration/image-sources.md)：

| API | 部件 |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`；llama.cpp 的 `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`，或 `url` 来源 |

采样帧的方式与模型自己的处理器一致：每秒 2 帧，4 到 768 帧，均匀分布。部件可以设置 `fps`（最大 60）与 `max_frames`
（4 到 768）。所有帧缩放到同一尺寸，使整段视频能装进 `video-max-tokens`（默认 8192 个图像 token），每两帧作为一张图读取，
并在提示词里带上时间。不读取音频与旋转元数据：手机拍的竖屏片段会横着到达。

解码使用机器上的 FFmpeg 6、7 或 8（[平台](platforms.md#视频用的-ffmpeg)）。启动时服务器打印
`video  on, FFmpeg 8 (...)`，或者打印 `video  off` 并给出原因，此后视频请求会连同该原因被拒绝。一个视频最大 1 GiB。

帧在编码器所在的 GPU 上用 NVDEC 解码（H.264、HEVC、AV1、VP9 以及 FFmpeg 的 NVDEC 支持的更老的编码）；NVDEC 拒绝的码流在
CPU 上解码，像素完全相同。`dynamic` 模式下，没有回复在运行时，专家缓存把解码所需的显存借给 NVDEC（借出与填回各需几十毫秒）；
如果有回复正在运行，视频就在 CPU 上解码，而回复继续进行直到帧被编码完成。关于同一段视频的下一个问题，无论在同一个聊天还是新的
聊天里，都从已经读取的视频开始。

NVFP4 pack、`dynamic`、400 W + 180 W、冷启动、从请求到第一个 token 的时间（由上游在 Blackwell 上测得；本分叉不构建 NVFP4 pack，
Ada 上的实测仍未完成）：30 秒 1280x720 的片段（8,202 个 prompt token）2.7 秒；一分钟 3840x2160 的 HEVC 5.2 秒（解码 2.6 秒、
编码 0.3 秒、读取 prompt 1.9 秒）；1920x1080 的 H.264 为 4.3 秒。同一段 30 秒视频上的下一个问题：0.4 秒。

## 无需生成的分词

`POST /tokenize` 针对 `{"content": "..."}` 返回该模型的 token id；`POST /detokenize` 针对 `{"tokens": [1, 2, 3]}` 返回对应文本——即通过 HTTP 使用分词器，不向推理引擎发出请求。特殊 token 文本（`<|im_start|>`）默认按其单个 token 解析；若发送 `"parse_special": false`，同样的文本将按字节处理。两者默认处理页面当前显示的模型，也可用 `"model"` 指定。词表之外的 token id，或不符合要求的请求体（`content` 不是字符串、`tokens` 不是 id 列表）都会得到指明字段的 `400`。若要统计整段对话提示的长度而非单个字符串，请使用 `POST /v1/messages/count_tokens`，它会先渲染模板。
