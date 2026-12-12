# v3.6.9 发布测试报告

日期：2026-12-12。测试环境：Windows 11 x64、Python 3.12.13、NVIDIA RTX 4060 Laptop 8 GB、64 GB 内存。测试数据为临时生成的图片、音视频和配置；未调用私人 Key 进行付费云推理。

## 自动化回归

`python -m pytest -q`：**167 项测试、69 个子测试全部通过**，耗时 90.17 秒，无跳过、失败或错误。JUnit 中的 236 为主测试与子测试合计，主测试节点为 167 个。

| 范围 | 覆盖内容 | 结果 |
| --- | --- | --- |
| 素材与结果 | 递归扫描、EXIF、HEIC、损坏文件、缺失/无效/孤立 TXT、输出冲突、相似图片、原子写入、二次覆盖 | 通过 |
| 任务生命周期 | 批量与单次、暂停/继续、取消、初始化失败、恢复跳过、失败项重试、项目元数据、日志与导出 | 通过 |
| API 请求 | 各内置接口类型、模型别名、地址切换、供应商采样能力、代理会话隔离、连接复用、不重复发送生成请求、错误脱敏 | 模拟接口通过 |
| 本地推理 | Strata 组件校验、下载摘要、格式兼容、采样/思考/MTP 请求映射、复用与卸载；旧后端兼容回归 | 通过 |
| 输出保护 | 服务端拦截、模型拒绝、空结果、思考段清理、截断与退化输出；失败不创建/覆盖 TXT，保留详情 | 通过 |
| 配置与隐私 | 旧配置迁移、异常值、分平台 DPAPI 凭据、公开默认值、备份与诊断包 | 通过 |
| GUI | 主工作区/单次共享设置、按钮回调、滚动与滚轮、1366×768/1600×900/1780×1000 布局、日光/夜光、主题审计、导航及任务栏恢复 | 通过 |
| 更新 | 版本比较、GitHub/网盘解析、包提取、校验及 Windows 更新脚本/进程环境 | 通过 |

版本升级使两个“未来版本”测试中的固定版本号失效，本轮将测试数据改为由当前版本派生；未改动更新比较逻辑。首轮曾在 `tk.Tk()` 创建应用之前出现本机 Tcl 脚本读取异常；完整重跑及后续隔离 EXE 检查通过。它仍是测试宿主的已观察不稳定项，未据此修改业务控件。

## 实际运行验证

| 场景 | 方式与结果 |
| --- | --- |
| Strata 图片 | 本机现有 Qwen4 Balanced 衍生模型，官方原始 HF 分词器自动转换；两组“左圆右方”颜色/形状识别正确，单张 12.83 / 9.26 秒，加载 32.69 秒 |
| Strata 批量 | 2 张图片全部成功，生成 TXT 内容正确，复用已加载进程；耗时 20.28 秒，最后卸载自有进程 |
| 真实媒体 Worker | 源码及冻结版分别通过 11 项：健康检查、视频/音轨/时长探测、均匀与智能抽帧、保留音轨和静音截取、音频封装、提取音轨、无效令牌拒绝、目录白名单、退出无残留 |
| 最小化停留 | 打开完整设置弹窗，3 轮分别在任务栏停留 60 秒，通过原生任务栏恢复命令恢复主窗及弹窗、输入占用和主题；专项耗时 184.26 秒 |
| 独立单文件 EXE | 仅复制 EXE 至空临时目录，隔离 AppData，移除 Python/Tcl 环境和开发工具 PATH；首次、重复、保存 Strata 模式后三次启动自检均退出 0 |
| 打包内容 | 校验内嵌 Strata host 与源码一致，包含 core/worker/sampling/strata；无 settings.json、credentials.bin、模型权重；Windows 产品版本 3.6.9 / 文件版本 3.6.9.0 |

单文件启动自检包含启动背景和导航/供应商图标、普通与最大化状态下的弹窗恢复、系统说明转图像/视频导航、日光→夜光→日光文本区与画布颜色同步。产品截图使用临时生成素材和空密钥配置。

## 标准压力测试

| 场景 | 规模 | 结果 |
| --- | --- | --- |
| 扫描 | 10,000 个有效媒体、50 个坏文件、100 个孤立 TXT | 14.547 秒，峰值 RSS 68.33 MB |
| 模拟批量请求 | 2,000 项、10 并发，注入 117 个 HTTP 503 | 1,883 成功、117 预期失败，峰值活跃 10，3.232 秒 |
| 负载中取消 | 2,000 项 | 34 完成、1,966 取消，取消延迟 0.185 秒 |
| 导出 | 10,000 条 JSONL 与 CSV | 12.333 秒，峰值 RSS 79.15 MB |
| 最坏相似图分组 | 1,500 张同组图片 | 1.799 秒 |

五项均满足测试阈值，总耗时 66.936 秒。原始匿名结果见 [stress-report.json](stress-report.json)。

## 复现命令

```powershell
python -m pytest -q --junitxml=dist-validation/tests.xml
python tools/stress_test.py --profile standard --output dist-validation/stress.json
python tools/verify_media_workflow.py --output dist-validation/media-source.json
python tools/verify_media_workflow.py --exe dist-release-3.6.9/MediaCaptionTool-3.6.9-Windows-x64.exe --output dist-validation/media-frozen.json
python tools/verify_frozen_release.py dist-release-3.6.9/MediaCaptionTool-3.6.9-Windows-x64.exe --output dist-validation/frozen.json
python tools/check_public_release.py
```

真实 Strata 另用 `tools/verify_strata_vision.py --model-dir <模型目录> --tokenizer-dir <官方分词器目录> --output-dir <临时输出目录>` 验证。长停留专项设置 `MEDIA_CAPTION_MINIMIZE_TEST_SECONDS=60` 后运行 `tests/test_media_caption_gui.py::GuiTests::test_taskbar_restore_with_open_modal_settings`。

## 验证边界

这是当前仓库全部自动化用例加集成与压力验证，不等于穷尽所有软件测试可能性。云端额度、真实付费模型的质量/限流/内容支持、跨机器兼容、长达数小时或十万张以上持续作业、真实 NSFW 中性描述质量尚未实测。真实 Strata 推理为源码路径；冻结版验证启动、资源和真实媒体 Worker，未宣称冻结版已做完整模型反推。Compact、Ultra、`-v3` 格式和其他模型家族不在本机视觉验证范围；前两者需自行评估，后两者本入口暂不支持。测试机不能代表所有 Windows、显卡、DPI、杀毒软件或网络环境。
