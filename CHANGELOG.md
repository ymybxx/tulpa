# Changelog

tulpa 的用户可感知变化记录在这里。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Changed

- 开源协议从 MIT 改为 AGPL-3.0：修改后再分发或拿来提供网络服务，都要公开完整源码；闭源商用需要另外获取商业授权。0.1.6 及更早的版本仍是 MIT。

## [0.1.6] - 2026-12-06

### Changed

- 发现新版本时先提示，点「下载更新」才开始下载；下载中显示进度和速度，可以随时取消。
- 设置页顶部、主窗口导航、托盘菜单和桌宠快捷面板都会提示新版本，点一下就到更新入口。

### Fixed

- 修复 macOS 上下载完立刻点「重启并更新」会卡住的问题：现在安装包准备好后才显示「重启并更新」。

## [0.1.5] - 2026-12-06

### Fixed

- 修复 Windows 上点击桌宠头顶胶囊后，陪伴菜单被桌宠挡住的问题。
- 修复 Windows 上搜狗输入法等原生浮窗导致 Tulpa 暂停读取屏幕的问题。
- Windows 上关闭屏幕感知后，系统截图可以包含桌宠和主窗口。
- 修复 Windows 上说话表情测试读取含中文的配置时出现 GBK 解码错误。
- AI 换装可以解析模型直接返回的文字配色描述。
- AI 换装遇到千问账号欠费时显示账务提示。

## [0.1.4] - 2026-12-03

### Changed

- 首次引导在填写阿里云百炼 API Key 时同屏提供业务空间 ID 输入框，明确标注填写后可解锁说话实时表情与肢体动作，并在打字、语音、主动陪伴所有模式下生效。
- 引导页、设置页与角色语音页直接展示百炼北京区密钥页、业务空间页及火山方舟密钥页的具体直达网址，同时支持直接粘贴百炼专属域名自动提取空间 ID。

## [0.1.3] - 2026-12-02

### Changed

- 阿里云百炼决策模型从预览版切换为正式版 `decision-model`，显著提升开口时机、回忆/搜索/Agent 通道分流与说话表情的准确度。

### Fixed

- 修复 macOS 安装包（`.dmg`）首次打开校验耗时长且缺少拖拽安装布局的问题，双击后秒级打开安装窗口。

## [0.1.2] - 2026-11-28

### Added

- 自动更新：tulpa 会在后台检查 GitHub 上的新版本。macOS 上自动下载好，在「设置 → 通用 → 版本」或菜单栏图标里点「重启并更新」即可，退出时也会自动装上；Windows 暂时只提示有新版本并打开下载页。0.1.1 及更早的版本还需要手动更新这一次。
- 「设置 → 通用 → 运行日志」里随时可以「导出诊断信息」，不必等到服务启动失败；麦克风没反应这类问题也能把日志发给开发者。

## [0.1.1] - 2026-11-25

### Added

- 首次开源：tulpa 桌面应用（macOS Apple 芯片、Windows 11 x64）与其本地服务的完整源码。
- TA 的服务启动失败时，设置页的提示条多了「导出诊断信息」：把版本、系统和最近的运行日志存成一个文本文件放到桌面，密钥会自动隐去，直接发给开发者就能排查。

## [0.1.0] - 2026-11-01

- 第一个公开版本。

[Unreleased]: https://github.com/ymybxx/tulpa/compare/v0.1.6...HEAD
[0.1.5]: https://github.com/ymybxx/tulpa/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/ymybxx/tulpa/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/ymybxx/tulpa/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/ymybxx/tulpa/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/ymybxx/tulpa/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ymybxx/tulpa/releases/tag/v0.1.0
