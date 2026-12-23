from pathlib import Path
p=Path('docs/m2-max-porting-analysis.md')
s=p.read_text()
def replace_line(prefix,line):
 global s
 matches=[a for a in s.splitlines() if a.startswith(prefix)]
 assert len(matches)==1, prefix
 s=s.replace(matches[0],line)
replace_line('**12 月 14 日复查。**','**12 月 14 日更新。** `m2max` 已合入 [Shadow SAM（#168）](https://github.com/paperniuk/splash/pull/168) 的 `97e1ad57`，在自适应验证时为代码回写提供 JSON 转义和 diff 行前缀候选。升级时需同时更新 Python 服务端和原生引擎。详见[第 5.1 节的适用条件和实测限制](#51-strata-复查与-m2-max-实测2026-12-14)。')
s=s.replace('后续优先评估第 5.1 节的变换查找。','代码回写使用第 5.1 节的变换查找，仍由目标模型验证。')
s=s.replace('1.8.1 / `daff3adc`，历史基准','1.8.1 / `daff3adc` + `97e1ad57`，历史基准')
replace_line('| **5.1**','| **5.1** | 已合入（`97e1ad57`） | 代码回写 | JSON 转义与 diff 行前缀查找 | Strata | `auto` 下缩短了两组代码回写的请求时间 | `all` 不启用，普通写作尚无稳定收益证据 |')
replace_line('**代码代理经常','''**当前实现。** [Python 分词器](../server/tokenization.py)检查渲染后提示的末尾 4,096 个字符。发现缩进行时，为符合条件的纯文本请求生成 JSON 字符串转义、空格、`-` 和 `+` 四种写法，合计最多 8,192 个 32 位字，包含分隔符。[原生协议](../runtime/engine/Protocol.hpp)升级到 v21，前端与引擎须配套部署。

在 `--verify-rows auto` 下，[运行时](../runtime/model/Runtime.cpp)为请求单独建索引。[查找器](../runtime/model/LookupProposals.cpp)最多回看 64 个 token，变换匹配更长且能继续时才替换原文候选。两类查找分别统计接受率，候选仍须经过目标模型验证，不会写入原始提示或占用 KV 上下文。固定验证 `--verify-rows all`、受约束的请求和图像请求跳过该机制。详见[模型文档](./models.md)。

**合并验证。** BENCHMARK''')
a=s.index('#### 移植顺序及退出条件')
b=s.index('3. **暂不按匹配长度跳过 DFlash2。**',a)
s=s[:a]+'''#### 后续验证

1. **JSON 回写**。扩大 Unicode、首尾空白、特殊 token 和多轮恢复的覆盖面，分别记录格式合规率与内容一致率。
2. **Diff 回写**。用真实编辑记录测完整补丁的应用率、测试通过率及每个成功任务的总时间。加入无需复制的对照组，计入分词、索引内存、TTFT 和多 lane 排队。
'''+s[b:]
p.write_text(s)
