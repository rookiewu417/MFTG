# 多头端诊断脚本（2026-11-29）

一次性的分析脚本，对象是 mach 重训的预测（`runs/mftg/mach`、`runs/mftg/_merge/mach`），输出写在 `runs/mftg/_sig_eval/mach_main/`。都从仓库根目录用 `pixi run python -W ignore mftg/diag/<脚本>` 运行。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `oos_weeks.py` | 样本外逐周的 IC / 中性化 IC / 头部 IC，按 09-10 前后分两段 | `oos_weekly.csv` |
| `head_diag.py` | 每周每个集成 / 成员：打分拆成风格部分和残差，各自的头部 IC、最高和最低一组的超额、最高一组的风格暴露、当周各风格的 IC | `head_weekly.csv.gz` |
| `head_tab.py`、`head_tab2.py` | 上表按时段、按半年、按成员汇总 | 打印 |
| `xfit_tab.py` | 用更早窗口保存的模型预测 2026H2X（预测文件在 `runs/mftg/_xfit/`，由 `train_mftg.py --load_model … --device cpu --amp 0` 生成），同样的指标 | `xfit_weekly.csv` |
| `ep_expo.py` | 每个种子的早停 epoch 与最高一组风格暴露的关系 | `seed_expo.csv` |
| `stale_eval.py` | 旧模型对照：每个样本内窗口用上一个、上两个窗口的模型再预测（`runs/mftg/_xfit/<成员>_lag1|2`），与本窗口模型及几代平均比较 | `stale_weekly.csv.gz`、`stale_eval.stdout.log` |
| `val_style.py` | 每个窗口验证年里各风格的收益，与成员选到的 epoch 的关系；2026H2X 的验证曲线 | 打印 |
| `epoch_check.py` | 每个种子的训练长度与 IC、去风格 IC、头部 IC 的关系（样本内）；2025H2 重训模型在 2026H2X 验证年上的几种早停指标 | `epoch_check_is.csv`、`epoch_check_val26.csv` |

`runs/mftg/_xfit/` 里只入库日志和参数；预测文件和指向存档模型的链接（`_ckpt/`）不入库。

## 训练长度实验与收尾评估（2026-12-04）

对象是 `train_mftg.py --traj` 的结果（`runs/mftg/mach/<成员>_tj`、`<成员>_t12`，每个窗口一个 `<窗口>_traj_pred.npz`）。结论在 TRACKS.md"收尾评估与训练长度实验"。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `traj_eval.py [run] [ref]` | 同一条重训轨迹上不同训练长度的成员：IC、中性化 IC、头部 IC、最高一组的波动率暴露，按周配对、按半年汇总。对比和判定标准写在脚本开头，都早于对应的结果 | `runs/mftg/_sig_eval/traj/`（Daily-Neu_tj）、`traj_<run>/`：`weekly.csv.gz`、`blocks.csv`、`contrasts.csv`、`stdout.log` |
| `traj_export.py` | 把 `*_tj` 的三种长度（训练到底、一半步数、最多 6 轮）写成普通的成员预测文件，供 `sig_eval.py` 组集成 | `runs/mftg/_merge/traj/<成员>_<FULL\|HALF\|CAP6>/`（不入库） |
| `sig_eval_7h.py` | `sig_eval.py` 去掉 2024H1（dSH 没有这个窗口的预测），参数相同 | 同 `sig_eval.py` |

## 封顶模型存档、标签与输入的两个实验（2026-12-05）

结论在 TRACKS.md"封顶模型存档、标签与输入的两个实验"。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `c6_check.py` | 6 轮封顶的 2026H2X 模型（`runs/mftg/mach/*_c6`）：预测与训练长度实验第 6 轮快照的对比 | 打印 |
| `slot_eval.py [成员]` | 候选集成里只换 dDMV 这个位置：新成员（`mach/<成员>`、`mach/<成员>_s2`）对同种子的 dDMV，按周配对；不带参数时只算种子噪声线。判定规则写在脚本开头，早于结果 | `runs/mftg/_sig_eval/slot_noise/`、`slot_<成员>/`：`weekly.csv.gz`、`noise.csv`、`contrasts.csv`、`stdout.log` |
| `slot_null_incr.py` | 原版 dDMV 换一组种子相对集成的增量 IC，作为 `slot_eval.py` 里 `incr_ic` 的对照（结果出来后加的，只作记录） | 打印；`slot_noise/null_incr.txt` |

## 多头端指标与加因子版的实验臂（2026-12-05 至 12-06）

结论在 TRACKS.md"加因子版在 mach 上：因子包、多头端指标、五个实验臂"。三个脚本都用行业 + 14 个风格的设计矩阵 `build/mach/mftg/sty14.npy`（`mftg/build_sty14.py`），与训练用的是同一份。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `hinge_eval.py [14]` | 右尾铰链 IC、头部去风格收益和左尾的对应指标，在已有预测上检验：种子噪声线、是否只是纯 IC 换了个尺度。判读规则写在开头，早于结果；14 个风格的设计和左尾指标是之后加的，开头有注明 | `runs/mftg/_sig_eval/hinge0/`、`hinge14/` |
| `arm_eval.py [a _s2 _s3]` | 加因子版的五个臂（hR0、hR1、hN0、hN1、hN2）和两个事后去风格的对照：加入候选、替换 dDMV 位置、所有成员同样去风格三种形式，逐周配对，四周移动块自助法的标准误。判定规则写在开头，早于任何一个臂的结果；"所有成员同样处理"的形式是看到部分结果后加的，开头有注明 | `runs/mftg/_sig_eval/arms_a/`、`arms_abc/` |
| `proj_form.py` | 同一个集成的三种去风格口径（事后加的，只作描述） | `runs/mftg/_sig_eval/proj_form/` |

## 去风格口径对照、逐笔因子臂、前向跟踪（2026-12-07）

结论在 TRACKS.md"逐笔因子臂、去风格口径、前向跟踪的准备"。这三个脚本的去风格指标用新口径（对正态化的排名取残差）；上面各节的脚本仍是旧口径（对均匀排名取残差），重跑得到原来的数，只有调用 `sig_eval.py` 的 `oos_weeks.py`、`sig_eval_7h.py` 要加 `MFTG_RESID=rank`。

| 脚本 | 做什么 | 输出 |
|---|---|---|
| `conv_table.py` | 基准、候选、加因子版在两种去风格口径下的指标和配对对比；两种口径下的种子噪声线 | `runs/mftg/_sig_eval/conv/`、`conv.stdout.log` |
| `tick_eval.py` | 逐笔因子臂 hT1：候选 + hT1 对候选 + hR1，同种子配对和三组合并。规则和后果写在开头，早于结果 | `runs/mftg/_sig_eval/tick/`、`tick.stdout.log` |
| `fwd_ledger.py [--root fwd] [--block 2026H2F]` | 前向跟踪的台账：冻结的 2026H2X 模型在延长后的面板上的预测，逐周追加；先与已存的 2026H2X 预测对一遍。三个问题、各自的起算日、判定规则和每月的步骤写在开头，早于任何新数据 | `runs/mftg/_sig_eval/fwd/ledger.csv`（第一次运行在 2027-01 初） |

这些脚本开头都把线性代数库限成每个进程一个线程：多进程各开满线程时会慢几十倍，结果不变。
