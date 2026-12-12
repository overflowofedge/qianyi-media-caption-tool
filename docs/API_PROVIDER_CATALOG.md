# API 接口与视觉模型维护

核对日期：2026-12-12。此清单记录本轮构建依据，不等于软件会实时抓取厂商网页更新清单。账户权限、模型可用性、套餐权益以对应控制台为准。

## 接口选择

| 平台 | 接口类型 | OpenAI 兼容 Base URL |
| --- | --- | --- |
| 火山方舟 | 通用 API | `https://ark.cn-beijing.volces.com/api/v3` |
| 火山方舟 | Coding Plan | `https://ark.cn-beijing.volces.com/api/coding/v3` |
| OpenAI | 通用 API | `https://api.openai.com/v1` |
| Google Gemini | OpenAI 兼容 | `https://generativelanguage.googleapis.com/v1beta/openai` |
| 月之暗面 | 中国内地 / 国际 | `https://api.moonshot.cn/v1` / `https://api.moonshot.ai/v1` |
| 千问百炼 | 中国内地 / 新加坡 | `https://dashscope.aliyuncs.com/compatible-mode/v1` / `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` |
| 千问百炼 | Coding Plan | `https://coding.dashscope.aliyuncs.com/v1` |
| 硅基流动 | 中国内地 / 国际 | `https://api.siliconflow.cn/v1` / `https://api.siliconflow.com/v1` |
| DeepSeek | 通用 API | `https://api.deepseek.com/v1` |
| 智谱 | 通用 API | `https://open.bigmodel.cn/api/paas/v4` |
| 智谱 | Coding Plan | `https://open.bigmodel.cn/api/coding/paas/v4` |

切换“接口类型”同步推荐模型列表与 Base URL；实际反推与非生成式连接测试使用同一服务根地址。失败、套餐用尽、模型从套餐移除时不会自动改用按量接口。连接测试仅测试模型列表接口，不代表图片推理权限、余额或内容支持已验证。

Coding Plan 属于有使用范围限制的订阅服务，不是通用 API 余额。火山说明套餐仅在支持的 AI 编程或智能体工具中生效；百炼明确限制自动化脚本、自定义后端和非交互式批量调用。保留入口供用户选择并不意味着此工作台的全部使用场景获服务商许可；批量打标应核对自身服务协议。相关提示放在接口选择悬停说明中。

千问、智谱的套餐与通用 Key，以及各平台不同地区的 Key 分开保存。切换后需要在对应类型下填写 Key，禁止将 Key、项目、模型或私人模板收进公开构建。火山沿用现有 Key 存储；新装默认通用 API，旧安装根据已保存的 URL 恢复选择。

## 模型选择

- 火山通用 API 使用日期版本 ID，例如 `doubao-seed-2-1-pro-260915`；Coding Plan 使用 `doubao-seed-2.1-pro`。两者不能只改 URL 而沿用错误 ID。
- 当前推荐含 Seed Evolving、Seed 2.1 Pro/Lite、Seed 2.0 Mini、GLM 5.4/5.3 Flash、DeepSeek V4.1 Flash/Economy、Kimi K3.1 Pro。Seed 2.1 Turbo 与 Seed 2.0 Lite 仍在通用列表，未列入当前套餐推荐。
- OpenAI 增加 GPT-6.3 Astra、6.2 Sol/Astra、6.1 Terra/Sol、6 Sol/Luna；移除弃用型号的推荐项并保留手填。新版 reasoning 模型不能套用 GPT-5 的 `reasoning_effort=none`。
- Gemini 推荐 Gemini 4 Carbon/Neon/Hydrogen、3.8 Flash 和 3.5 Flash Lite，去掉已迁移的旧别名和旧预览推荐。
- Kimi 推荐 K3.1 Pro/Highspeed 与仍在官方清单的 K3；K2.7/K2.6 处于停止向新用户提供、预计月底下线状态，移出推荐，不篡改用户仍可使用的手填 ID。
- 百炼通用列表增加 Qwen4 Max 与 Qwen3.8 Omni Flash；套餐列表独立维护，不能把通用模型全量复制进去。
- SiliconFlow 加入 `deepseek-ai/DeepSeek-V4.1-Flash`，移除公告下线的 `Qwen/Qwen3.5-397B-A17B`、`nex-agi/Nex-N2-Pro` 等；不根据别家平台名称猜测其尚未确认的模型 ID。其视觉模型文档明确要求以模型广场“视觉”标签筛选为准。
- DeepSeek 直连提供支持视觉的 `deepseek-flash`，不推荐仅文本的 V4 Pro；智谱直连提供 GLM 5.4、5.3 Flash/FlashX、4.6V。

所有模型下拉框均可手填账户可用的视觉模型 ID；火山通用接口也可以填写推理接入点 `ep-...`。未知的私人模型 ID 保留，不自动当成过期型号。模型退役与仅从套餐移除是不同状态，不能因此偷偷更换计费接口。

Kimi K3.1 的 temperature、top_p、频率/存在惩罚等为固定值，面板相应置灰；请求仅发送当前输出上限（`max_completion_tokens`）及 `reasoning_effort=low`。无法关闭内部思考的模型仍可清理输出中的思考标签。其余后端按接口支持范围传递工作台采样参数，LM Studio 继续沿用服务端设置。

## 官方核对来源

- 火山模型清单：https://docs.volcengine.com/docs/zh/ark/model-list.md
- 火山 Coding Plan 模型/权益：https://docs.volcengine.com/docs/zh/ark/coding-plan-personal-plan-overview.md
- 火山 OpenAI 兼容接口地址：https://docs.volcengine.com/docs/zh/ark/coding-plan-personal-ai-codex.md
- OpenAI 模型及弃用：https://developers.openai.com/api/docs/models.md 、https://developers.openai.com/api/docs/deprecations.md
- GPT-6.2 Sol 参数/模态：https://developers.openai.com/api/docs/models/gpt-6.2-sol.md
- Gemini 模型与兼容接口：https://ai.google.dev/gemini-api/docs/models.md 、https://ai.google.dev/gemini-api/docs/openai.md
- Kimi 模型：https://platform.moonshot.cn/docs/models
- Kimi K3.1 参数：https://platform.moonshot.cn/docs/guide/kimi-k3-1-pro-quickstart
- 百炼模型/视觉：https://help.aliyun.com/zh/model-studio/models 、https://help.aliyun.com/zh/model-studio/vision
- 百炼接口及套餐：https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope 、https://help.aliyun.com/zh/model-studio/coding-plan
- SiliconFlow 视觉与下线公告：https://docs.siliconflow.cn/cn/userguide/capabilities/vision 、https://docs.siliconflow.cn/cn/release-notes/overview
- DeepSeek 视觉支持与参数：https://api-docs.deepseek.com/quick_start/pricing 、https://api-docs.deepseek.com/guides/thinking_mode
- 智谱 GLM 5.4/接口：https://docs.bigmodel.cn/cn/guide/models/glm-5.4.md 、https://docs.bigmodel.cn/cn/guide/develop/openai/introduction
- 智谱套餐端点与密钥：https://docs.bigmodel.cn/cn/coding-plan/tool/others.md 、https://docs.bigmodel.cn/cn/coding-plan/notice/api-key-management.md

验证使用模拟 HTTP 请求、临时空配置和 GUI 回归；不以私人素材进行付费推理，不读取用户 API Key。后续模型权限需要用户用自己的账户进行实际反推确认。
