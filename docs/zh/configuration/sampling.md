# 采样与思考

[English](../../configuration/sampling.md)

请求自己的采样字段优先。请求没有给出的字段取同名服务器选项，然后取模型文件的 `sampling` 默认值，最后取引擎的。
`/props` 报告当前生效的值。超出范围的取值会得到 400，并指出是哪个字段。

| 字段 | 类型、取值 | 作用 |
| --- | --- | --- |
| `temperature` | 数字 >= 0 | `0` 是贪婪。贪婪请求在其他任何设置下都保持精确。 |
| `top_p` | (0, 1] | 保留累积概率达到该值的最小集合。`1` 关闭。 |
| `top_k` | 整数 >= 0 | 保留最可能的 K 个 token。`0` 或 `-1` 关闭。 |
| `min_p` | [0, 1] | 丢掉概率低于最高 token 概率乘以 `min_p` 的 token。 |
| `repetition_penalty` | > 0 | 对窗口内 token 的乘性惩罚。`1` 关闭。 |
| `presence_penalty`、`frequency_penalty` | 数字 | 定额惩罚与按次数计数的惩罚。`0` 关闭。 |
| `penalty_last_n` | 0..4096 | 惩罚的窗口（默认 64）。 |
| `seed` | 整数 | 固定抽样，得到可复现的采样回复。 |
| `relaxed_drafting` | [0, 1] 或 `false` | 该请求的宽松 drafting 阈值。`false` 或 `0` 强制精确采样。 |

同时会读取：`max_tokens` / `max_completion_tokens`（`0` 或 `-1` 表示用到上下文剩余部分）、`stop`、`logit_bias`、
`reasoning_effort`、`enable_thinking`、`reasoning_budget_tokens`（`0` 表示不限思考预算）。Anthropic 的
`thinking.budget_tokens` 是同一个预算。

## 对数概率

请求可以要求给出每个生成 token 的对数概率，以及该位置上最可能的几个 token。引擎在这些行完整的 head logits 基础上于 GPU 上
计算它们：该 token 在模型自身分布下的概率的自然对数，在温度、惩罚、`logit_bias`、top-k/top-p 与任何语法掩码之前。带与不带
这些字段，回复的 token 是一样的，解码速度的变化在百分之几以内。

- **Chat Completions：** `logprobs: true` 与 `top_logprobs`（0 到 20）。`choices[0].logprobs.content` 每个答案 token 一项，
  `{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}]}`，最可能的排在前面。流式时每个 chunk 带上它那些 token 的条目。
- **思考与工具调用：** Basalt 另外给出 `logprobs.reasoning_content`（思考的 token）与 `logprobs.tool_calls`
  （`[{index, content}]`，每个调用的 token 按模型写出的原样，标记也在）：一次调用里概率最低的那个 token，就是模型在猜的位置。
- **Responses：** `include: ["message.output_text.logprobs"]` 配合 `top_logprobs` 会填充 `output_text.logprobs` 与每个
  `response.output_text.delta`；Basalt 还给 reasoning 与 call 条目（以及 `response.reasoning_text.delta` 与
  `response.function_call_arguments.delta`）加上 `logprobs`。
- **Anthropic Messages**（Basalt 的扩展；这个 API 没有相应字段）：同样的 `logprobs` 与 `top_logprobs`。每个
  `content_block_delta` 带上 `logprobs`，即它那些 token 的条目；message，或者 `message_delta`，带上上面那个 `logprobs` 对象。
- **用途：** 把 `response_format` 设为一个字段是 `enum` 的 schema 时，该取值第一个 token 处的 `top_logprobs` 给出每个标签的
  概率（这就是一个分类器）；在 agent 里，一次工具调用若其概率最低的 token 远低于备选，说明模型对它并不确定。
- 服务器自己写出的 token（思考预算的收束）没有这些条目。按层把并行槽位分到多张卡上（流水线式的批处理组）时该功能被拒绝。

## 思考

- **预算：** `answer-room` 把思考限制在“上限减去预留量”，为收束和答案留下输出 token。更小的预算（请求自己的，否则条目的
  `reasoning-budget-tokens`）仍然优先。预留的空间不保证答案完整。
  - `auto`（默认）：预留量是 `min(max(512, cap // 4), cap // 2)`。8,192 token 的上限允许 6,144 个思考 token、保留 2,048；
    700 token 的上限允许 350、保留 350。小于 32 token 的上限原样不动。
  - 整数 `N`：在任何上限下都是固定预留，可以比 `auto` 大也可以更小，思考被限制在 `cap - N`（4,096 的上限配 `1024` 留下
    3,072）。`0` 不预留。`N` 大于等于上限时思考只剩一个 token。
  - 配置文件里的值是 `"auto"` 或一个整数，写作 `100` 或 `"100"`；命令行上是 `--answer-room auto` 或 `--answer-room 100`。
    负数、`true`、`false` 或其他任何文本都会在启动时被拒绝。例如 `"answer-room": "auto"`、`"answer-room": 2048`
    （大上限下想得更久）、`"answer-room": 0`（不预留）。
  - 请求显式给出 0 或更小的预算时，在任何模式下都不预留。
- **收束语句。** `--thinking-wrap-up`（默认关闭）在思考达到预算时，先用一句模型口吻的话
  `I have thought about this long enough; time to give my answer.` 再接结束标记来收束：只给一个光秃秃的结束标记会把模型从
  思绪中间打断，agent 之后偶尔会碰到一个什么都不回答的 `run_command`。这句话是服务器写的而不是模型写的，它和思考的其余部分
  一样出现在 `reasoning_content` 里，下一轮会把它作为提示词的一部分读取。开关打开时 `/v1/answer_now` 也用同样的方式收束。
  因为重复同一个 token 而结束的思考无论如何都只用裸结束标记——那里没有写了一半需要收尾的思绪。该改动的作者实测：在 150 条
  代码提示里，以工具调用形式返回的答案从 7 个降到 0 个（单侧 p = 0.008）。

## 立即作答

客户端可以在一个回复的思考还在进行时结束它：`POST /v1/answer_now` 收束思考，该回复在同一个响应里继续给出答案。引擎会先做完
正在进行的解码窗口，所以可能还会先到几个思考 token；随后按预算收束的同一方式接上收束语，且无论思考有多长，引擎只读取这段收束。
`/v1/chat/completions`、`/v1/messages` 与 `/v1/responses` 都支持，流式与非流式都行，`--parallel` 槽位下也一样。没有被调用的
请求与之前完全一样运行。

- **指定请求：** 每个 chat 响应都带 `X-Request-Id`，就是响应自己的 id（`chatcmpl-...`、`msg_...`、`resp_...`，也是流式 chunk
  的 `id`）。发送 `{"request_id": "<id>"}` 即可。在请求里带 `x-client-request-id` 的客户端，可以在任何响应到达之前就用那个值。
  或者指定会话：调用里给 `{"session_id": "<id>"}`，或该请求用的[会话请求头](../running.md#会话亲和)，取该会话最新的正在运行的请求。
- **应答：** `200 {"object": "answer_now", "request_id": "...", "state": "thinking"}`。仍在 `queued` 或正在读取 `prompt` 的
  请求也接受这个调用，并在它的第一个 token 处收束思考。
- **拒绝：** `409`，`error.code` 是 `not_thinking`，`error.state` 是 `answering` 或 `finished`，或者一条说明思考已关闭的消息；
  `404` 配 `unknown_request` 或 `unknown_session`；既没有 request id 也没有会话时是 `400` `no_target`。

```sh
curl -s localhost:8080/v1/answer_now -H 'Content-Type: application/json' -d '{"request_id": "chatcmpl-..."}'
```

这个调用像每个 `/v1` 路由一样要 API key。其他来源的页面要用 `--cors-origin` 才能读取 `X-Request-Id`。

### 识别 Basalt

`/props`（llama.cpp 的路由，对它的客户端不变）多带一个键 `basalt`：`{"version": "...", "capabilities":
["answer_now", "logprobs", "documents"]}`。在这里找到 `basalt` 的客户端就是在同 Basalt 说话；
`"answer_now" in basalt.capabilities` 说明上面那个端点在服务，`"logprobs"` 说明三个 API 都会返回对数概率，并带上思考的与工具
调用的 token（[对数概率](#对数概率)），`"documents"` 说明消息可以携带 PDF 与文本文档（[文档](documents.md)），`"video"`
（仅在视频开启时给出）说明这个模型此刻接受视频部件（图像输入已开启、模型能读视频、且找到了 FFmpeg：
[视频](../running.md#视频)）。之后的特性会把名字加进同一个列表。

## 思考循环

- **循环：** 当同一个 token 在思考中连续重复 256 次时，服务器收束思考并让模型作答（`thinking-loop-tokens`）。
  只监视思考部分。`finish_reason` 保持如实。

## 模型文件中的默认值

模型 GGUF 元数据里的 `general.sampling.temp`、`top_p`、`top_k`、`min_p`、`penalty_repeat` 和 `penalty_last_n` 是对应字段的
默认值。取值不合法会让启动停止。生效的默认值会打印在模型那一行（`temp=1.0 top_p=0.95 ...`）。
