# Adamant

[English](README.md)

Adamant 是 [Basalt](https://github.com/jesdga95/basalt) 的分支；Basalt 是 **Qwen3.8-Flash-Next** 混合专家模型的本地推理引擎，其本身基于 Strata。Adamant 面向 NVIDIA Ada Lovelace（RTX 40 系列，sm_89）与 Ampere（RTX 30 系列，sm_86）GPU。Ada 一侧的工作出自本分支所延续的那个 fork；Ampere 才是本分支实际运行的地方，它的测试记录（尚薄，但确是实测所得）见 [Ada 平台的执行与验证](docs/zh/precision/ada.md)。

> **状态：早期开发阶段。** Ada 移植可以构建，并在一块 RTX 4090 上通过其 Linux 测试套件——那是 [nixcat-dev](https://github.com/nixcat-dev) 的实测，随 Adamant 这条线一并继承过来。本分支没有 Ada 显卡，所以这些数字自写下之后未曾复现。本分支真正运行的是 Ampere：`sm_86` 每天在一块 3080 Ti 加一块 3060 上提供模型服务。数值质量与整体性能在两者上都仍是未关闭的关口——见 [Ada 平台的执行与验证](docs/zh/precision/ada.md)。下面的性能数字是在一块卡上的开发性测试，不是维护者的官方基准数字。可能出现故障；标志、默认值和 pack 布局仍可能变化。保留 Linux 和 Windows 平台支持是一项移植要求。

放不进 VRAM 的专家驻留在系统 RAM 中，并且可以可选地使用第二块 GPU 作为对等专家层。
一台工作站就能运行大型 MoE 模型，对外提供 OpenAI 和 Anthropic 兼容的 API。

<p align="center"><img src="docs/img/frontend.gif" alt="回复流式输出中的网页 UI" width="720"></p>

**需要帮助：** 有多余算力可以借出来做测试？见[贡献指南](CONTRIBUTING.zh-CN.md#其他贡献方式)。

## 环境要求

- 支持 AVX2 的 Linux x86-64（存在 AVX-512 时会使用它），或 Windows 10 1903+ x64（[平台](docs/zh/platforms.md)）。
- 一块带 CUDA 13 的 NVIDIA Ada Lovelace（compute capability 8.9）或 Ampere（8.6）GPU。Ampere 尚未经过验证：sm_86 构建可以编译，但 Ampere 上的一致性、质量与性能仍待测量。
- CMake 3.24 或更新版本、GCC 13 或更新版本（Linux）、Python 3.10 或更新版本，以及足够的系统 RAM，用来存放放不进 VRAM 的专家。

## 快速开始

```sh
git clone <adamant remote> && cd adamant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ4_XS.basalt --local-dir models
```

在 Windows 上请加上 `-G Ninja`：CMake 在该平台的默认生成器是 Visual Studio，而 [平台](docs/zh/platforms.md)
测试的是 Ninja。无论用哪一种，二进制文件都会落在 `bin/` 里：以前多重配置（multi-config）生成器会把它们放进
`bin/Debug/`，于是 `data/` 的位置不对，`basalt serve` 也找不到自己的 Python 包（它从可执行文件所在目录往上找一层）；
而不指定配置的 `cmake --build build` 现在构建的是 Release，而不是 Debug。

构建默认面向 sm_89，也支持 sm_86；`-DCMAKE_CUDA_ARCHITECTURES` 接受 `86`、`89` 或 `86;89`，其他值会被拒绝。下面结果所使用的工具链和测试调用方式记录在 [Ada 平台的执行与验证](docs/zh/precision/ada.md) 中，该页同时列出 Ampere 上仍未完成的工作。

二进制和文件格式的名称保持为 `basalt` 和 `.basalt`：这些 pack 仍然是 Basalt 读取的同一批文件，一个改名的分支会破坏所有现有模型。Adamant 是项目名，不是新格式。

把你的设置写进 `basalt_config.json`：`models` 列表列出多个 pack，每一项自己的 `gpu` 和 `kv` 优先于顶层的 `engine` 块（[模型与路由](docs/zh/configuration/models.md)）：

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-UD-IQ4_XS.basalt", "gpu": "0,1", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

服务器默认监听 127.0.0.1。每一项设置：[配置](docs/zh/configuration/index.md)。更多示例：
[示例配置](docs/zh/configuration/examples.md)。

## Ada 上的实测

继承而来的实测：这些由 [nixcat-dev](https://github.com/nixcat-dev) 在构建 Adamant 移植时于一块 RTX 4090 上取得。本分支没有 Ada 硬件，因此这里只是引用而非复现，也没有任何内容说明当前的构建在那块卡上表现如何。哪些算已验证、又是在什么硬件上验证的，见 [Ada 平台的执行与验证](docs/zh/precision/ada.md)。

开发性测试，不是维护者的官方基准：一块功耗限制设为 **450 W** 的 RTX 4090，用 `tools/convert` 转换的 GSQ-RCO IQ3_S pack，int8 KV，expert cache auto——全部专家驻留在 17.4 GiB VRAM 和 29.4 GiB 页锁定 RAM 中，均不读自 SSD。

一项跨三个 fixture、两种提示词长度的 Adamant 对 Strata 实测开发对比记录在[对比报告](docs/zh/benchmarks/strata-comparison.md)中。

`basalt-bench` fixtures，MTP drafter 关 → 开：conv 115 → 190、struct 116 → 372、prose 116 → 169 tok/s（draft 接受率 69%、94%、60%）。这一差距来自不同内容的 drafting 接受率，而不是引擎速度。没有启用任何降低精度的选项（`--route-tail-skip`、`--route-prior`、`--relaxed-drafting` 均为关闭）。

## 模型

| | Qwen3.8-Flash-Next |
|---|---|
| Packs | 默认 `Qwen3.8-FN-NVFP4-DQ6_K`，[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| Context | 默认 8,192；`--max-context` 可设置 |
| Drafting | pack 内置的 MTP drafter，开启；`--spec` 默认 8 |
| Images | 支持 |
| 指南 | [指南](docs/zh/models/qwen38-flash-next.md) |
| 精度 | [精度](docs/zh/precision/qwen38-flash-next.md) |

所有模型对比：[模型](docs/zh/models/index.md)。

在 Ada 上，NVFP4 pack 经由整数 MMQ 路径运行，而不是原生 FP4 张量指令，因此其数值与 Blackwell 上的运行不同；IQ3_S、Q4_K 和 Q5_K 格式使用相同的 kernel。`Qwen3.8-FN-UD-IQ4_XS`（快速开始中预构建的 pack）是 24 GB 显卡的推荐起点；上述精度数据是在 `Qwen3.8-FN-GSQ-RCO-IQ3_S` 量化上测得的，该量化可从 GGUF 在本地构建，包括 drafter（[模型文件](docs/zh/model-file.md)、[Ada 上的精度](docs/zh/precision/ada.md)）。

## 文档

- **运行：**[运行](docs/zh/running.md)、[配置](docs/zh/configuration/index.md)、[模型与路由](docs/zh/configuration/models.md)、
  [采样](docs/zh/configuration/sampling.md)、[图像来源](docs/zh/configuration/image-sources.md)、
  [诊断](docs/zh/configuration/diagnostics.md)、[basalt-probe](docs/zh/probe.md)、[平台](docs/zh/platforms.md)。
- **模型：**[模型](docs/zh/models/index.md)、[Flash-Next](docs/zh/models/qwen38-flash-next.md)、
  [`.basalt` 文件](docs/zh/model-file.md)、[文件格式变更](docs/zh/basalt-file-changelog.md)。
- **质量：**[精度](docs/zh/precision/index.md)、[方法](docs/zh/precision/quality.md)。
- **构建与开发：**[构建与测试](docs/zh/building.md)、[新增模型](docs/zh/adding-a-model.md)、[社区实测](docs/zh/community.md)、
  [更新日志](docs/zh/changelog/index.md)、[版本编号](docs/versioning.md)、[贡献指南](CONTRIBUTING.zh-CN.md)。

## 致谢

- [Basalt](https://github.com/jesdga95/basalt)，作者 [Jesús Gulfo](https://github.com/jesdga95)：Adamant 从中 fork 出来的项目（MIT）。[LICENSE](LICENSE) 中保留的正是他的版权声明，并且继续保留。
- [Strata](https://github.com/Niko1221/Strata)，作者 [Niko1221](https://github.com/Niko1221)：Basalt 从中 fork 出来的项目（MIT）。
- [Adamant](https://github.com/nixcat-dev/adamant)，作者 [nixcat-dev](https://github.com/nixcat-dev)：本分支所延续的 Ada 移植。`sm_89` 的 kernel、对 Ampere 的接受，以及 [Ada 平台的执行与验证](docs/zh/precision/ada.md) 中的 Ada 验证记录——包括本 README 引用的每一项 RTX 4090 实测——都出自他们。
- 历史记录中的每一个人：`git shortlog -sne` 列出 2,822 次提交中的 30 位作者，本分支新增的是其中 74 次。
- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)：模型本身。pack 依据 [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) 发布，而非 Basalt 的 MIT 许可证。
- [unsloth](https://huggingface.co/unsloth)：pack 构建所基于的 UD 和 Q8_0 GGUF。
- IST Austria DAS Lab：GSQ-RCO 量化；请引用 [GSQ](https://arxiv.org/abs/2604.18556) 和 [RCO](https://arxiv.org/abs/2605.00649)。
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)：NVFP4 专家。
- [ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)：被提取到 `src/` 中的量化格式与 kernel（MIT，见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)）。

## 许可证

MIT，见 [LICENSE](LICENSE)。
