from pathlib import Path
d=Path(__file__).resolve().parent/'trial/docs'
p=d/'m2-max-porting-analysis.md'
s=p.read_text().replace('**当前分支基于 1.8.2。**','**1.8.2 历史记录。**')
s=s.replace('2026-12-16 · Apple M2 Max','2026-12-23 · Apple M2 Max')
s=s.replace('**12 月 14 日更新。**','**12 月 23 日更新。** 已合入 1.9.1 的 Apple7/8 上游分支（`8f16763d`）。MoE 多行解码和预填充沿用上游。38 核 M2 Max 的专用单行条件和测量结果见[解码对照](./m2-max-benchmark-results.md#9-moe-单行配对复测)。\n\n**12 月 14 日更新。**')
s=s.replace('Apple7/8 保留 1–8 行原地读取。9–16 行恢复 gather。','Apple7/8 的多行 MoE 采用上游输入收集和内核。')
s=s.replace('1.8.2 / `9fbac1ee` + 本地 `b64b21f0`，历史基准 `67d58c5a`','1.9.1 / `8f16763d`，本次调整前为 `2df0440d`')
i=s.index('2. **MoE**。')
s=s[:i]+'''2. **MoE**。单行解码使用专用 Gate/Up 的条件是 38 核 Apple8、一个共享专家、路由 Gate 和 Up 均为 Q4_K、共享 Gate 和 Up 同为 Q4_K 或同为 Q8_0。其他格式与多行步骤沿用上游。单行管线单独预热，自动验证仍采用上游的成本分组。'''+s[s.index('[执行计划]',i):]
s=s.replace('保留 8 行上限，16 行版归档于','1.9.1 多行沿用上游，16 行版归档于')
p.write_text(s)
p=d/'m2-max-benchmark-results.md'
s=p.read_text().replace('复测 2026-12-14','复测 2026-12-14、2026-12-23').replace('**当前 `m2max` 保留 Apple7/8 的 1–8 行 MoE 直读，9–16 行恢复 gather。**','**1.9.1 的 MoE 仅在特定单行解码中配对，多行沿用上游，详见[第 9 节](#9-moe-单行配对复测)。**')
s=s.replace('在当前分支上，16 行版比 8 行版','在当时的分支上，16 行版比 8 行版')
p.write_text(s.rstrip()+'\n\n## 9. MoE 单行配对复测\n\n'+(d.parents[1]/'result-note.md').read_text().strip()+'\n')
