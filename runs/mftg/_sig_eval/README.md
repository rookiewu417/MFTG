# 信号口径评估结果（2026-10-31 至 11-01）

从这一轮起项目不做组合优化，只按信号评估。结论和表格写在 TRACKS.md 的"信号口径重新评估""风格暴露""每个风格的占比与分层"三节；这里是对应的原始输出。全部在远程机器镜像 `~/remote/projects/MFTG` 上运行，命令见 `run.sh`（`bash runs/mftg/_sig_eval/run.sh styles layers` 只重跑后两批）。

口径：8 个半年（2022H2–2026H1，197 个周截面）为样本内，2026H2X（2026-07-01 至 09-10，约 9 周）为样本外；可交易股票池，标签 y10；集成 = 成员逐日 z-score 后等权。

| 目录 | 脚本 | 远程机器输出 | 内容 |
|---|---|---|---|
| `main/` | `mftg/sig_eval.py` | `~/remote/sig_eval` | 27 个集成和单成员（含三组独立种子）：IC / 中性化 IC、十分组、头部 10% 组合、分股票池、衰减、5 风格暴露、相对 NEU4 的增量 IC |
| `prune/` | `mftg/sig_eval.py` | `~/remote/sig_eval2` | 第一候选去掉 / 加入成员（CAND-C、CAND-H、CAND-HC、CAND+F、CAND-C+dX） |
| `pt_mkt/` | `mftg/sig_eval.py` | `~/remote/sig_eval3` | PatchTST 与市场状态门控成员 |
| `styles/` | `mftg/sty_eval.py` | `~/remote/sty_eval` | 14 个风格：单变量 / 多元暴露、按半年的暴露、逐层中性化的 IC、风格自身 IC、FM 纯因子收益、行业偏离 |
| `layers/` | `mftg/sty_layer.py` | `~/remote/sty_layer` | IC 的可加拆分（行业 + 14 个风格 + 纯残差，按半年）、原始 / 纯残差十分组、按 10 个风格各分 5 层的层内 IC 和价差 |

每个目录里的 `stdout.log` 是运行时打印的汇总表，`*.csv` 是汇总，`*_weekly.csv.gz` / `weekly.csv.gz`（只有 styles、layers 有）是逐周明细，可以直接重算任何汇总而不必重跑。各 CSV 的列含义写在对应脚本开头的说明里。

集成名称：NEU4 = Daily-Neu + Daily-Neu-H256 + Daily-Neu-CSI800 + Full-Neu（基准）；CAND = dDMV9 + H256_6 + C800_6 + fVOL9（第一候选）；CAND-C = CAND 去掉 C800_6；`+dX` = 再加 e2e/dX；`m_` 开头为单成员。

## mach 重训后的评估（2026-11-29）

数据层迁移到 mach、面板延长到 2026-11-25 后，基准和候选的全部成员在新数据包上重训（预测在 `runs/mftg/mach/` 和 `runs/mftg/_merge/mach/`）。这三个目录都在本机用 `mftg/sig_eval.py` 生成，基础面板是 `build/mach`。结论写在 TRACKS.md 的"迁移到 mach 与完整重训"一节。

| 目录 | 内容 |
|---|---|
| `mach_main/` | 重训后的预测：NEU4、CAND（dDMV9 + H256_6 + C800_6 + fVOLf）、CAND-C 和 8 个单成员。样本外是 2026-07-01 至 11-05 的 18 个周截面。`oos_weekly.csv` 是样本外逐周的 IC / 中性化 IC / 头部 IC |
| `mach_old_ctrl/` | 对照：迁移前的预测放到新面板上评估。样本内与 `cand_fvol3/` 四位小数一致；样本外只到 09-10（11 个周截面） |
| `mach_main_cut/` | 重训后的预测，2026H2X 截到 09-10，用来和 `mach_old_ctrl/` 做同口径的样本外对比 |

命令（第一个集成是基准；`mach_old_ctrl` 把成员换成迁移前的路径，`mach_main_cut` 用截到 `feature_date <= 20260910` 的 2026H2X 预测）：

```bash
python mftg/sig_eval.py --out runs/mftg/_sig_eval/mach_main --jobs 5 \
    NEU4=mach/Daily-Neu+mach/H256+mach/C800+mach/Full-Neu \
    CAND=_merge/mach/dDMV9+_merge/mach/H256_6+_merge/mach/C800_6+mach/fVOLf \
    CAND-C=_merge/mach/dDMV9+_merge/mach/H256_6+mach/fVOLf \
    m_D=mach/Daily-Neu m_H=mach/H256 m_C=mach/C800 m_F=mach/Full-Neu \
    m_dDMV9=_merge/mach/dDMV9 m_H6=_merge/mach/H256_6 m_C6=_merge/mach/C800_6 m_fVOL3=mach/fVOLf
```

各目录旁边的 `*.stdout.log` 是运行时打印的汇总表。

