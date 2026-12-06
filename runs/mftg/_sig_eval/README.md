# 信号口径评估结果（2026-10-31 至 11-01）

> **去风格口径（2026-12-07）。** `conv/`、`tick/`、`fwd/` 之外的所有目录，去风格的指标（中性化 IC、纯 IC、增量 IC、风格 R²、右尾铰链 IC 等）都是对打分的均匀排名取残差算的。`mftg/sig_eval.py`、`sty_eval.py`、`sty_layer.py` 现在默认对正态化的排名取残差，下面的命令要在前面加 `MFTG_RESID=rank` 才得到这些目录里的数（`mftg/diag/oos_weeks.py`、`sig_eval_7h.py` 同理；其余 `mftg/diag/` 脚本没有变）。新生成的目录里有 `convention.txt` 写明口径。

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

## 收尾评估与训练长度实验（2026-12-04）

结论和表格在 TRACKS.md"收尾评估与训练长度实验"。`s0_*` 旁边的 `*.stdout.log`、`traj*` 目录里的 `stdout.log` 是运行时打印的汇总表。

| 目录 | 脚本 | 内容 |
|---|---|---|
| `s0_mach/` | `mftg/sig_eval.py` | mach 预测：候选的几种构成（加入 Full-Neu、去掉或替换 C800_6 / H256_6）、每个成员只用 3 个种子的三组候选、换种子的基准 |
| `s0_old_pl/` | `mftg/sig_eval.py` | 旧数据管线的预测：头部池内损失成员 dPL1、dPL3 替换 Daily-Neu |
| `s0_old_sh/` | `mftg/diag/sig_eval_7h.py` | 旧数据管线的预测，7 个半年（缺 2024H1）：风格中性化标签成员 dSH 单独、替换 Daily-Neu、加入基准和旧候选 |
| `traj/`、`traj_dDMV_tj/`、`traj_H256_tj/`、`traj_C800_tj/` | `mftg/diag/traj_eval.py` | 四个日线成员，重训阶段按正常轮数重跑：训练到底、一半步数、最多 6 轮的成员层面对比 |
| `traj_Daily-Neu_t12/`、`traj_dDMV_t12/` | `mftg/diag/traj_eval.py` | 每个种子固定 12 轮：固定轮数与早停长度的对比，逐轮曲线，快照平均 |
| `traj_ens/` | `mftg/diag/traj_export.py` + `mftg/sig_eval.py` | 集成层面：基准和 3 种子候选，日线成员分别取训练到底、一半步数、最多 6 轮 |

```bash
M=mach; G=_merge/mach
python mftg/sig_eval.py --out runs/mftg/_sig_eval/s0_mach \
    NEU4=$M/Daily-Neu+$M/H256+$M/C800+$M/Full-Neu \
    CAND=$G/dDMV9+$G/H256_6+$G/C800_6+$M/fVOLf            CAND+F=$G/dDMV9+$G/H256_6+$G/C800_6+$M/fVOLf+$M/Full-Neu \
    CAND-C=$G/dDMV9+$G/H256_6+$M/fVOLf                    F_for_C=$G/dDMV9+$G/H256_6+$M/fVOLf+$M/Full-Neu \
    F_for_H=$G/dDMV9+$G/C800_6+$M/fVOLf+$M/Full-Neu      CAND3a=$M/dDMV+$M/H256+$M/C800+$M/fVOLf \
    CAND3b=$M/dDMV_s2+$M/H256_s2+$M/C800_s2+$M/fVOLf     CAND3c=$M/dDMV_s3+$M/H256+$M/C800+$M/fVOLf \
    NEU4b=$M/Daily-Neu+$M/H256_s2+$M/C800_s2+$M/Full-Neu
python mftg/sig_eval.py --out runs/mftg/_sig_eval/s0_old_pl \
    NEU4=Daily-Neu+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu \
    PL1_D=e2e/dPL1+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu PL3_D=e2e/dPL3+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu \
    m_D=Daily-Neu m_dPL1=e2e/dPL1 m_dPL3=e2e/dPL3
python mftg/diag/sig_eval_7h.py --out runs/mftg/_sig_eval/s0_old_sh \
    NEU4=Daily-Neu+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu NEU4+SH=Daily-Neu+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu+dSH \
    SH_D=dSH+Daily-Neu-H256+Daily-Neu-CSI800+Full-Neu \
    CANDo=_merge/dDMV9+_merge/H256_6+_merge/C800_6+ms/fVOLf CANDo+SH=_merge/dDMV9+_merge/H256_6+_merge/C800_6+ms/fVOLf+dSH \
    m_D=Daily-Neu m_dSH=dSH

python mftg/diag/traj_eval.py                                  # Daily-Neu_tj 对 mach/Daily-Neu
python mftg/diag/traj_eval.py mach/dDMV_tj mach/dDMV           # H256_tj、C800_tj、dDMV_t12、Daily-Neu_t12 同理
python mftg/diag/traj_export.py
T=_merge/traj
python mftg/sig_eval.py --out runs/mftg/_sig_eval/traj_ens \
    NEU4_FULL=$T/Daily-Neu_FULL+$T/H256_FULL+$T/C800_FULL+mach/Full-Neu NEU4_HALF=… NEU4_CAP6=… \
    CAND3_FULL=$T/dDMV_FULL+$T/H256_FULL+$T/C800_FULL+mach/fVOLf CAND3_HALF=… CAND3_CAP6=… \
    CAND3_pHALF=$T/dDMV_FULL+$T/H256_HALF+$T/C800_HALF+mach/fVOLf CAND3_pCAP6=$T/dDMV_FULL+$T/H256_CAP6+$T/C800_CAP6+mach/fVOLf
```

## 标签与输入的两个实验（2026-12-05）

结论和表格在 TRACKS.md"封顶模型存档、标签与输入的两个实验"。

| 目录 | 脚本 | 内容 |
|---|---|---|
| `slot_noise/` | `mftg/diag/slot_eval.py`、`slot_null_incr.py` | 候选集成的 dDMV 位置换种子（dDMV、dDMV_s2、dDMV_s3）时各指标的差，即噪声线；`null_incr.txt` 是换种子的增量 IC |
| `slot_dDMVm/` | `mftg/diag/slot_eval.py dDMVm` | 风险调整标签的分子先减当日截面中位数（`--vol_dm 1`）的成员放进该位置 |
| `slot_dDMVs/` | `mftg/diag/slot_eval.py dDMVs` | 日线价格输入按个股波动缩放（`--vol_scale 20`）的成员放进该位置 |

## 加因子版：多头端指标与五个实验臂（2026-12-05 至 12-06）

结论和表格在 TRACKS.md"加因子版在 mach 上：因子包、多头端指标、五个实验臂"。

| 目录 | 脚本 | 内容 |
|---|---|---|
| `hinge0/`、`hinge14/` | `mftg/diag/hinge_eval.py`、`hinge_eval.py 14` | 右尾铰链 IC 等多头端指标在已有预测上的检验（5 个风格 / 14 个风格的设计矩阵）：种子噪声线、候选对基准、训练长度和标签实验这些已知对比；`weekly.csv.gz` 逐周，`noise.csv`、`contrasts.csv` |
| `arms_a/` | `mftg/diag/arm_eval.py` | 五个臂的第一组种子：加入候选（ADD）、替换 dDMV 位置（REP）、所有成员同样去风格（PADD）三种形式的逐周指标和配对对比 |
| `arms_abc/` | `mftg/diag/arm_eval.py a _s2 _s3` | 三组种子各自和合并（pool）的结果，噪声线和按规则的判定在 `arms_abc.stdout.log` 末尾 |
| `proj_form/` | `mftg/diag/proj_form.py` | 候选和基准的三种去风格口径：先排名再取残差、对集成打分取残差、成员各自取残差 |
| `mach_factor/` | `mftg/sig_eval.py` | 原有口径下的加因子版：候选、候选 + hR1_9、候选 + hR0_9（对照）、hR1_9 替换 dDMV9、基准，以及三个成员单独 |

```bash
python -W ignore mftg/diag/hinge_eval.py; python -W ignore mftg/diag/hinge_eval.py 14
python -W ignore mftg/diag/arm_eval.py; python -W ignore mftg/diag/arm_eval.py a _s2 _s3
python -W ignore mftg/diag/proj_form.py
M=mach; G=_merge/mach
python mftg/merge_runs.py mach/hR1_9 mach/hR1 mach/hR1_s2 mach/hR1_s3; python mftg/merge_runs.py mach/hR0_9 mach/hR0 mach/hR0_s2 mach/hR0_s3
python mftg/sig_eval.py --out runs/mftg/_sig_eval/mach_factor \
    CAND=$G/dDMV9+$G/H256_6+$G/C800_6+$M/fVOLf FACT=$G/dDMV9+$G/H256_6+$G/C800_6+$M/fVOLf+$G/hR1_9 \
    CAND+hR0=$G/dDMV9+$G/H256_6+$G/C800_6+$M/fVOLf+$G/hR0_9 R_hR1=$G/hR1_9+$G/H256_6+$G/C800_6+$M/fVOLf \
    NEU4=$M/Daily-Neu+$M/H256+$M/C800+$M/Full-Neu m_dDMV9=$G/dDMV9 m_hR1_9=$G/hR1_9 m_hR0_9=$G/hR0_9
```

## 去风格口径对照与逐笔因子臂（2026-12-07）

结论和表格在 TRACKS.md"逐笔因子臂、去风格口径、前向跟踪的准备"。

| 目录 | 脚本 | 内容 |
|---|---|---|
| `conv/` | `mftg/diag/conv_table.py` | 基准、候选、加因子版在两种去风格口径下的逐周指标（`weekly.csv.gz`，列 `conv` = rank / gauss）、候选 − 基准和加因子版 − 候选的配对对比（`contrasts.csv`）、两种口径下的种子噪声线（`noise.csv`） |
| `tick/` | `mftg/diag/tick_eval.py` | 逐笔因子臂：候选 + hT1 对候选 + hR1，三组种子各自和合并，以及所有成员同样去风格的形式；`contrasts_gauss.csv` 是规则用的口径，`contrasts_rank.csv` 只作记录。按规则的判定在 `tick.stdout.log` 里 |
| `fwd/`（还没有） | `mftg/diag/fwd_ledger.py` | 前向跟踪的台账 `ledger.csv`，只追加。第一次运行在 2027-01 初 |

```bash
python -W ignore mftg/diag/conv_table.py
python -W ignore mftg/diag/tick_eval.py
```
