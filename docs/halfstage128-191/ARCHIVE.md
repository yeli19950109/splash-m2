# 归档与还原

本分支基于 [apple7-m1-1.9.1 的 8f16763d](https://github.com/paperniuk/splash/commit/8f16763dc3132197ef78996775fc096e8059a009)，源码已应用整模型测试使用的 `kv-swap`。本次决定保留日常分支原有实现。[实验报告](README.md)和 [128 对单层记录](results/summary.csv)保留了测量时的数据。

## 选择一个候选

以下补丁互相独立。在原版 `8f16763d` 上用 `git apply` 应用其中一个即可。归档前已逐一还原，与当时编译的对应源码逐字节比较。

| 补丁 | 处理方式 |
|---|---|
| [k](k/variant.patch) | 仅 K 转为 FP16，随后以 INT8 暂存 V |
| [kv](kv/variant.patch) | K 和 V 先后以 FP16 复用同一片线程组内存 |
| [kv-swap](kv-swap/variant.patch) | 在 kv 基础上错开相邻槽的 K 加载顺序 |
| [separate](separate/variant.patch) | FP16 K 和 INT8 V 分开存放 |

## 复核和复测

在此目录运行 `shasum -a 256 -c SHA256SUMS` 验证原始资料。运行报告末尾列出的三个统计命令可从日志复算表格。归档时已复算并核对三份 CSV。大范围测试首次缺少 Metal 函数的日志与修复测试库后的四份专项校验日志均保留在 results 目录。

重新测量时请把本目录复制到干净的临时目录，使用完整 Git 检出将 `8f16763d` 放在副本下的 `src/`。需要 Apple Silicon、Xcode Metal 工具和 Python 3.10 以上。运行 `bash reproduce.sh` 可重新构建并执行单层测试。若同时复测真实模型，先把环境变量 `MODEL_ROOT` 指向本机已安装的 SC117 模型根目录。复测会写入副本下的 results 目录。原始 `report.py` 中关于机器、首组波动和采用决定的文字仅适用于本次归档，应按新生成的 CSV 重新判断。
