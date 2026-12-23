# m2max · Splash 1.9.1 GPU 验证

2026-12-22，M2 Max 38 核，macOS 27.4，Xcode 27.3。合并提交 `acb19ebd`，父提交为 `fe6e210d` 和 `d72725f4`。四项测试最终都通过。使用独立构建目录 `build/port191`。

| 测试 | 着色器验证 | 最终结果 |
| --- | --- | --- |
| [GDN Decode](gdn-decode.log) | 开 | 通过 |
| [Q8 Flash Attention](q8-flash-attention.log) | 关 | 通过 |
| [Target Sampling](sampling-retry.log) | 开 | 单独复测通过 |
| [Target Sampling 16](target-sampling-16.log) | 开 | 通过 |

[首次并发运行](results.json) 中，[标准采样](target-sampling.log) 在 248,320 词表的停用词元排除测试中被 macOS 以 `Impacting Interactivity` 终止。其他测试结束后，原命令单独运行通过，退出码为 0。未降低线程数、缩小测试范围或关闭验证。并发是否为唯一原因尚未确认。[含重试记录的最终结果](final-results.json)

合并前的 [1.9.0 日志](../2026-12-22-0913/results.json) 单独保留。该版 GDN 和 Q8 通过，两项采样均被系统中止。最终结论仅针对合并后的 1.9.1。

[构建和内核检查](build191.log) · [默认构建核验](default-build.log) · [协议与计划](core191.log) · [分词与协议测试](python191.log) · [资源预算、ANE、投影与注意力](features191.log)

测试和日志只保存在本机。项目中的日志目录独立于 build，已排除 Git 跟踪。
