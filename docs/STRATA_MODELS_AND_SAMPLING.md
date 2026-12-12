# Strata 模型与采样说明

适用于 2026-12-12 的本地维护构建。本地入口只显示 Strata；API 保持独立，按所选供应商及模型的已知能力启用参数。原来的本地路径配置保留在本机，模型与素材不会被删除。

## 模型下载

目前集成的是 Windows NVIDIA 上的 Qwen4-35B-A3B 原生 `.strata` 图片视觉路径。下面是同一模型的三种压缩档位，不是三个不同参数规模的模型。

| 档位 | 选择一个主模型 | 主文件体积 | 官方主模型显卡建议 |
| --- | --- | --- | --- |
| 入门 Compact | `Qwen4-35B-A3B-Compact.strata` | 11.49 GB | 12 GB |
| 均衡 Balanced | `Qwen4-35B-A3B-Balanced.strata` | 22.64 GB | 24 GB |
| 旗舰 Ultra | `Qwen4-35B-A3B-Ultra.strata` | 28.08 GB | 32 GB |

- [ModelScope 官方模型仓库](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/files)
- [Hugging Face 官方模型仓库](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/main)
- [Strata 内核发布](https://github.com/Niko1221/Strata/releases/latest)

以上体积仅为主模型，另需 PLE Q4 约 11.52 GB、视觉塔约 0.89 GB，以及分词器。显卡建议不包含视觉、上下文和其他软件开销；显存不足时可借助内存/磁盘，速度会下降。已在本机 8 GB NVIDIA 显卡上测试用户现有的 Balanced 衍生模型和视觉塔；尚未在本机测试 Compact、Ultra，不承诺三档的视觉质量或吞吐相同。官方卡片的文本量化测试不能视为视觉准确率。

本轮选择已适配的不带 `-v3` 的文件；仓库中的新 `-v3` 格式尚未适配，界面会明确拒绝。不要下载 GGUF 主模型替代 `.strata` 主模型，也不要混用其他模型的配套组件。

## 文件放置

模型可以放在任意有足够空间的目录，不需要放进 EXE 所在目录。例如：

```text
Qwen4-local/
├── Qwen4-35B-A3B-Balanced.strata       # Compact / Balanced / Ultra 三选一
├── Qwen4-35B-A3B-Vision.strata         # 必需
├── Qwen4-35B-A3B-PLE-Q4.gguf           # 必需，也可手选官方 Q8_0 PLE
├── Qwen4-35B-A3B-MTP.strata            # 仅开启 MTP 时需要
└── tokenizer/
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── chat_template.jinja
    └── generation_config.json
```

完整下载官方 `tokenizer/` 文件夹。加载时使用 Strata 自带的转换器，在应用会话目录生成运行用分词器，保留下载的原文件。已有的完整 `packs/.../tokenizer` 导出目录也支持，不会重复转换。

选择“本地模型 → Strata → 选择模型”，选中主文件，软件自动匹配组件。未匹配时在“配套设置”中手动选择。点击“准备 / 更新内核”后加载模型。8 GB 显卡可先用上下文 8192、并发 1、MTP 关闭；增加上下文或开启 MTP 后，重新观察显存与内存。

## 共用采样面板

主工作区和单次反推共用同一份设置。以下建议是客观图片打标的调试起点，不是经过大数据集验证的最优解。模型官方建议优先；推荐参数不会自动覆盖用户已经输入的数值，需要主动选择预设。

| 分组 | 参数 | 作用与起点 |
| --- | --- | --- |
| 输出与随机性 | Max Tokens | 输出 token 上限，区别于字数和上下文。起点 1600，长描述/思考按需增加；不是越大越准确。 |
| 输出与随机性 | Temperature | 起点 0.2。0 为贪心，此时候选过滤不控制选词；低温不保证事实正确。 |
| 候选过滤 | Top P | 累计概率过滤，起点 0.9；1 不过滤，不能填 0。 |
| 候选过滤 | Top K | Strata 范围 1–64，工作台起点 40；API 的范围与 0 的意义依供应商而定。 |
| 候选过滤 | Min P | 相对最高候选的概率阈值，默认 0；需要时单独试 0.02–0.05。 |
| 重复控制 | Repeat Penalty | 乘性惩罚，1 中性；Strata 打标可先试 1.05。 |
| 重复控制 | Frequency Penalty | 按出现次数的加性惩罚，打标先 0。 |
| 重复控制 | Presence Penalty | 只考虑出现过与否的加性惩罚，打标先 0；不要与多项强惩罚叠加。 |
| 可复现性 | Seed | 留空为每次随机；骰子填入一个固定正整数，方便对比。固定种子不保证跨硬件/版本逐字一致。 |

鼠标悬停标签或输入框可查看完整解释、合法范围、推荐设置及副作用。中英文标签分行，长文字自动换行；左侧整列可滚动，滚轮不会改变关闭状态的下拉框或数值框。

### 本地 Strata

完整发送上述参数，重复惩罚映射为 `repetition_penalty`。思考强度支持 Off / Low / High / XHigh，独立于“移除思考标签”；后者仅清理结果中的思考段。惩罚窗口 `penalty_last_n` 默认 64，可设 1–8192；窗口越大，越容易影响必要重复词。

Qwen4 官方通用基线已作为单独预设加入，不与工作台经验起点混淆：

| 预设 | Temperature | Top P | Top K | Min P | Repeat | Presence | 思考 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 工作台稳定标注 | 0.2 | 0.9 | 40 | 0 | 1.05 | 0 | Off |
| Qwen4 官方关思考 | 0.7 | 0.8 | 20 | 0 | 1 | 1.5 | Off |
| Qwen4 官方开思考 | 1.0 | 0.95 | 20 | 0 | 1 | 0 | High |

官方提示较高的 Presence Penalty 可能引起语言混用或表现下降。思考会消耗输出预算；输入图片、提示词、思考和最终标注共用上下文。输出截断、模型拒绝或空结果均记失败，不生成或覆盖 TXT。

### 外部 API

推荐文字按当前平台变化，只展示当前接口可用的起点。选择“稳定标注”仅应用可用项；不支持的参数置灰、不发送。模型固定采样分布时，仅建议和发送输出上限。切换 API 不会把 Strata 的思考强度、惩罚窗口或 Qwen4 官方预设传给其他模型。

自定义接口没有可靠的自动能力声明，实际接受范围以其文档为准，不能因为兼容 OpenAI 协议就认定支持所有采样字段。运行日志列出本次准备发送的采样项；遇到上游拒绝参数，保留错误原因，不自动丢参后重发。

## 小样本评估

固定提示词与 Seed，选取相同的 20–50 张代表图片，每轮只调一个参数，分别检查事实遗漏、幻觉、重复、字数和耗时。复杂照片、细小物体、图中文字、SFW/NSFW 的中性描述应各有样本。先确认结果可信，再增加任务量；不以降低图片细节或输出长度掩盖提速代价。

核验来源（2026-12-12）：[Qwen4 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[Strata 模型卡](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)、所安装 Control 0.1.78 的 Qwen4 采样/分词器实现。API 的能力映射复用项目现有实现，本轮未调用私人密钥做付费推理。
