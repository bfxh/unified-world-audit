# unified-world-audit · 在冻结视觉 token 上预测未来：做到上限了吗？

统一世界表征审计项目 · Stage 43–52（#77–#96）的**负结果 / 审计方法论文 + 三张配图**。

- 问题：给定冻结 DINOv2-small 的当前 4 s 视频窗（8 帧 token，MSR-VTT，旧几何 W8S4），未来 +2 / +4 / +8 s 窗的 token 能不能在潜空间里预测？能到哪、到不了哪？
- 结论：可预测、可复现、但很浅——非线性预测器相对 persist 只有 +.0078 / +.0100 / +.0128 cos。多步展开的瓶颈是训练目标（不是架构）；容量、编码器规模、编码器来源、真 JEPA 自监督、非线性读出全部堵死；**三个天花板一个未破**，且总榜 R² 的 90.8–93.2% 只是在「认出是哪条视频」。

论文正文：[`STAGE43_52_AUDIT_PAPER.md`](STAGE43_52_AUDIT_PAPER.md)（结构化摘要、审计协议 R1–R12、负结果分类学、三个天花板、Stage 52 方差分解、方法学教训、局限、复现索引、F1–F19 速查）。

---

## 图 1 — 总榜与三个天花板

![图 1 总榜与天花板](figures/fig1_scoreboard_ceilings.png)

(A) small 总榜 9 条线（`train_pd` 可部署口径）与两条点线天花板——ridge lag1 **.9334** 与 copy lag4 **.6283**：lag1 九条线挤在 .924–.933 的窄带里，lag4 除 copy 外全部落在 copy 之下。
(B) 相对 copy 的剩余空间关闭率 `(R²−R²_copy)/(1−R²_copy)`：lag1 全为正（ridge +.464 最高），lag2 只剩 e_bridge / bf_77 / bf_cn10 几条微正，**lag4 全为负**（e_bridge .5811 也差 copy 一截）。

## 图 2 — 两币种冲突与多步展开

![图 2 两币种与展开](figures/fig2_two_currencies_rollout.png)

(A) lag4 上「token 级 cos」对「旧记分牌 pooled vmean R²」的散点（Stage 43 系列，15 个点）——**两个币种的排名互不重合**：ss4 的 cos 最高（.7489）但 R² 垫底（.5004）；e_bridge 的 R² 最高（.5795）但 cos 只有 .7421；copy 的 R² 最高（.6273）cos 却最低（.7059）。
(B) 多步展开（rollout 1 → 2 → 4，`train_pd`）：纯单步训练的 #78 orig 从 .9244 掉到 .4526；4 步 loss 微调（ss4 .5015 / e_bridge .5811）把曲线拉回 anchor–ridge 档，但 copy 的 .6283 仍居所有之上。

## 图 3 — between / within 方差分解（Stage 52）

![图 3 between / within 分解](figures/fig3_between_within.png)

(A) lag1 的 `R² = C_between + C_within` 堆叠柱（按 R² 排序）——`C_between` 占 94–98%，`C_within` 只有 +.0132~+.0529；虚线 = 恒等上限 `w_between = .9082`。
(B) 三个 lag 的 `R²_within`（同视频内中心化后）——lag1 为正（ridge +.5763 最高、copy +.2177、persist +.1439）；**lag2 / lag4 全部为负**（最好 ridge −.5108 / −.9034；copy −.7655 / −1.0425；e_bridge −.8322 / −1.6069）。
(C) lag1 按「实现变化量 chg」四分位分层——越难 R² 越低（copy .9846 → .6196），copy 的 SSE 份额从 Q1 的 .0365 集中到 Q4 的 .6018。

---

## 核心数字

| 量 | lag1 (+2 s) | lag2 (+4 s) | lag4 (+8 s) |
|---|---|---|---|
| copy（零学习） | .8757 | .7194 | **.6283**（天花板 ②） |
| persist / anchor | .8620 / .9297 | .7231 | .5758 |
| ridge oracle（线性） | **.9334**（天花板 ①） | .7195 | .5760 |
| #77 trf（1−cos） | .9243 | .7127 | .5708 |
| 43e e_bridge（bridge FT，4 步展开） | .9314 | **.7286** | .5811 |
| 43f bf_77 | .9303 | .7276 | .5840 |
| `w_between`（恒等上限） | .9082 | .9192 | .9282 |
| `R²_within` 最好（ridge） | .5763 | −.5108 | −.9034 |

## 复现

- 配图脚本：[`scripts/make_stage52_figures.py`](scripts/make_stage52_figures.py)（matplotlib，中文字体 Microsoft YaHei）。
- 结果数据：[`runs/stage51_deploy_calib.json`](runs/stage51_deploy_calib.json)（170 KB，Stage 51 的 `train_pd` 主表）与 [`runs/stage52_predictability_decomp.json`](runs/stage52_predictability_decomp.json)（53 KB，Stage 52 的 between/within 分解、配对 Δ、分层、胜负率）。
- 在仓库根目录执行 `python scripts/make_stage52_figures.py` 即重出 `figures/` 下三张图（脚本读 `runs/`、写 `figures/`）。
- 图 2(A) 散点用 Stage 43 系列的 `xfit_pd` 口径（与总榜 B 一致），图 1 / 图 2(B) / 图 3 用 Stage 51 起的 `train_pd` 口径，二者差 ≤.002。
- 完整逐轮表格、boot CI、事故记录见原工程 `STAGE43_TOKEN_PRED_REPORT.md`（§1–§20）与 `STAGE43_46B_PAPER.md`。