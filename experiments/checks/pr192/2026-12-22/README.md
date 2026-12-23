# Splash #192 的独立补丁

基准为 [paperniuk/splash#192](https://github.com/paperniuk/splash/pull/192) 的 `18360247`，对照为 [m1-port191 的 d72725f4](https://github.com/paperniuk/splash/commit/d72725f4392294dac7777bde97dbc1c33ade728f)。测试环境为 M2 Max、macOS 27.4、Xcode 27.3。三个补丁各自以 `18360247` 为父提交，均已独立检查可应用性。没有向上游发送消息或提交 PR。

## 优先建议提交 Muse Glimmer 测试补充

[pr192-muse-image-rows.patch](pr192-muse-image-rows.patch) 仅改动 dev/native.mk。#192 在 Apple7/8 上遇到验证器无法编译的 Q4_1 管线时会跳过整个图像行测试。补丁保留验证模式，并额外在普通模式运行相同的断言。单段和分段输入的最大相对误差均为 0.00207，限值为 0.01，位置错误为 0。见[隔离测试日志](muse-verification.log)。

维护者若已转到 1.9.1，可先采用 #192 的 `18360247`，再加上这个补丁。单独加测试命令无法修复缺少上游跳过逻辑的旧版本。

## 仅供 1.9.0 分支选用的 CI 修复

[pr192-kernel-memory.patch](pr192-kernel-memory.patch) 让检查器追踪经 uint2、线程组 uint4 记录和 SIMD shuffle 传递的页地址，添加一条仍能识别非一致读写的回归用例，记录只更新自身元素的内核，并移除融合投影中未使用的输出别名。保留 #192 的稀疏注意力内核。未测量性能收益。

原始 #192 在 [CI](https://github.com/paperniuk/splash/actions/runs/50752442383/job/156612216689) 和[本机](baseline.log) 均未通过 kernel-memory-check。隔离应用后，同一批 60 个文件的 4,658 个内核通过，3 项回归测试及 Ruff 检查通过。见[验证日志](checker-verification.log)。维护者的 [55ec2a32](https://github.com/paperniuk/splash/commit/55ec2a32) 已用不同实现解决此问题，此补丁与 m1-port191 冲突，不建议在该分支叠加。

## 可另发的应用测试修复

[optional-drawer.patch](optional-drawer.patch) 缩窄测试窗口，保证短主目录名也能触发横向滚动，保留原断言。app 目录相对 #192 仅此差异。[单项测试通过](drawer-check.log)。与 #192 的 GPU 适配无关，建议另发。

## 无需重复提交

- [d72725f4](https://github.com/paperniuk/splash/commit/d72725f4) 已覆盖草稿、短卷积、分片门控、精度测试的线程上限。
- [1903ece6](https://github.com/paperniuk/splash/commit/1903ece6) 已修复 ANE 分段对照组的最小行数。
- Q8 分块预填充和 Muse Glimmer 的验证器兼容处理已在 [18360247](https://github.com/paperniuk/splash/commit/18360247) 中。
- runtime-resources 的预算修复针对 m2max 增加的可选 ANE mixer。提示词查找和单行 MoE 配对依赖本地实现。

## 应用方法

在目标仓库的干净分支上，按需选用单个补丁。以下示例假定当前目录有补丁文件。

```sh
git apply --check pr192-muse-image-rows.patch
git am pr192-muse-image-rows.patch
```
