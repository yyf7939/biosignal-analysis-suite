# 专项操作

这里的 `biosig` 沿用技能入口指定的解释器和脚本。先用对应子命令的 `--help` 核对参数，不把示意路径当作实际输入。

## 表格与历史特征

1. `biosig stats catalog` 列出方法与参数。请求 JSON 可以包括 `sources`、`operations`、`design`、`methods` 和 `outputs`。统计入口直接输出 JSON，不加 `--json`。
2. 用 `biosig stats inspect --request <请求>` 检查来源和单位。查看已交付特征可用 `biosig stats inspect --from-run <运行目录>`。跨表配对核对被试和条件，时间连接核对时间单位与时钟。不要把同一人的多个时间窗当成独立被试。
3. `biosig stats preview --request <请求>` 返回顶层 `confirmation_token`。展示方法、方向、有效样本、缺失处理及校正范围，等待用户明确确认。执行 `biosig stats run --request <请求> --confirm-plan <确认码> --out <不存在的目录>`。若使用 `$current`，预览与执行均传相同的 `--from-run`。
4. 查看 `status`、各方法的 `status`、`issue` 或 `error` 以及 `tables/index.csv`。仅报告可用结果，不自行加做其他检验。

## 复用、追加与复现

- 复用用 `biosig reuse --seed <种子> --data <新记录清单> --check-only --json`。追加用 `biosig extend --from-run <原运行目录> --add <追加清单> --check-only --json`。核对顶层 `analysis_preview` 和 `label_alignment`，说明继承方法和变化。输入清单只含新记录。
- 若 `requires_confirmation` 为真，先展示清单并等待明确同意。获准后将 `--check-only` 换成 `--out <新目录>`，带上相同输入和变更参数，需要确认时另传 `--confirm-plan`。标签映射、异常标签确认及模型信任分别处理。不能自动接受猜测的映射。执行后读取 `delivery`、`problems` 和 `exit_code`。
- 外部验证模型的路径声明和 `--trust-model` 是两件事。用户明确授权信任同一文件后才能传信任参数。涉及训练的专项另核对 `allow_training`。分析计划确认不能代替这些授权。
- 复现已完成运行用 `biosig reproduce --from-run <原运行目录> --out <新目录> --json`。若返回 `needs_confirmation`，向用户展示返回的预览，确认后再带 `--confirm-plan`。只有明确要求继续中断任务时才用 `biosig run --resume <运行目录> --require-complete --json`，不得同时传 `--out`。

## 固定流程导出

按需执行 `biosig export inspect --from-run <运行目录> --json`。从单次完整交付中选取可用结果，用 `export preview` 核对 `--select` 或 `--all` 的范围、依赖和阻断信息。用户要求生成时才以相同选项执行 `export build`，另传 `--out` 指向新目录。不要为导出重新训练或修改历史运行。
