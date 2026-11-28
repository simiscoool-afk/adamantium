# 文档

[English](../../configuration/documents.md)

一条消息可以携带一个文档，如同托管 API 那样：PDF、Office 文件或文本文件，出现在用户轮次里或工具结果里。每个模型、每个 API 都能读取它。Claude Code 的 Read 工具就是这样发送 PDF 的，因此让 Claude Code 去读一篇论文、一份规格书或一份说明书，对着 Basalt 也能工作。

| API | 部件 | 字节 |
|---|---|---|
| Anthropic Messages | `{"type": "document", "source": {...}, "title": "...", "context": "..."}` | 类型为 `base64`（PDF 或文本）、`text`、`content` 或 `url` 的 `source` |
| Chat Completions | `{"type": "file", "file": {"filename": "...", "file_data": "data:application/pdf;base64,..."}}` | `file_data` |
| Responses | `{"type": "input_file", "filename": "...", "file_data": "data:application/pdf;base64,..."}` | `file_data` 或 `file_url` |

`url` 来源或 `file_url` 可以是一个 `http(s)` URL、一个 `file:` URL 或一个路径，按照与以此方式命名的图像相同的规则读取（[图像来源](image-sources.md)）：来自本机时任意一种皆可，来自别处时仅限服务器允许的主机与目录。同一台机器上的 harness 可以只点名文件，而不必每一轮都发送它的字节。

## 页码

Basalt 会在文档的其它字段旁边接受 `"pages"`（在 Chat Completions 里是 `file.pages`）：形如 `"1-5,8"` 的页与页区间。只读取这些页，并沿用它们各自的页码，frame 会指明读了哪些（`read="1-5,8"`）。有了路径，harness 可以把一本长手册的第 40 到 55 页交给模型，而无需自行解析。

## 模型看到什么

- PDF 的文本层，逐页地，放在 `<document name="..." pages="N">` 里，每页前有一行 `[page K]`，好让模型能点名页码。`context`（Anthropic）排在最前，放在 `<context>` 里。
- 一个没有文本、内容是一张图（扫描件）的页，就是那张图，像消息里的任何图像一样由视觉编码器读取（`[page K: scanned, as an image]`）。一个文本少于 200 字符的页（一张幻灯片、一枚盖章的扫描件）会给出其文本，随后在其最大的一张图（当它至少 512 × 512 像素时）给出（`[page K, with its image]`）。图像需要 `--vision`；系统提示里不能放图。既无文本也无图的页会写 `[page K: no text]`。
- 一个 Word（`.docx`）文件给出它的段落与表格（单元格以 ` | ` 分隔），一个 PowerPoint（`.pptx`）文件给出各幻灯片文本（按演示顺序，`[slide K]`，`slides="N"`），一个 Excel（`.xlsx`）文件给出每个工作表的行（`[sheet NAME]`，`sheets="N"`）。
- 一个文本文档（`text/*`、JSON、YAML、XML）给出它的文本。一个 `content` 文档（Anthropic）给出它自身的文本与图像块。

同样的字节每次都给出同样的文本，且解析过的 PDF 会被保留，所以一个每轮重发其文档的对话能保留其缓存前缀并只解析一次。

## 拒绝

每一种都是一个点名该文档的 400：受密码保护或无法读取的 PDF、读取超过 600 页、指向末尾之后的页、给文本文档指定 `pages`、超过 64 MiB、PDF 或文本之外的媒体类型、非 UTF-8 的文本、被图像规则拒绝的 URL 或路径。服务器不保存任何文件：`file_id` 或 `file` 来源会被拒绝，并告知应改发的字段。不产出引用（citations）。

## 示例

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d @- <<EOF
{"model": "model.basalt", "max_tokens": 1024, "messages": [{"role": "user", "content": [
  {"type": "document", "title": "paper.pdf",
   "source": {"type": "base64", "media_type": "application/pdf", "data": "$(base64 -w0 paper.pdf)"}},
  {"type": "text", "text": "What does section 3 measure?"}]}]}
EOF
```
