# 在冻结视觉 token 上预测未来：做到上限了吗？

**——Stage 43–52 的负结果与一份可复用的审计协议**

**范围**：统一世界表征审计项目 · Stage 43 支线（#77–#82、#84–#87、#89–#96，共 20 轮）。
**性质**：收尾成文。无新实验、无新数字；全部数字引自 `STAGE43_TOKEN_PRED_REPORT.md`（§1–§19）、`STAGE43_46B_PAPER.md`（§4 F1–F19）与 `runs/stage43*.json` … `runs/stage51_deploy_calib.json`、`runs/stage52_predictability_decomp.json`。配图三张：`figures/fig1_scoreboard_ceilings.png`、`figures/fig2_two_currencies_rollout.png`、`figures/fig3_between_within.png`（生成脚本 `scripts/make_stage52_figures.py`）。

---

## 摘要

**问题**：给定冻结 DINOv2-small（ViT-S/14, 384-d）的当前 4 s 视频窗（8 帧 token），未来 +2 / +4 / +8 s 窗的 token 能不能在潜空间里被预测？如果能，这种「在表征空间预测、不重建像素」的 JEPA 式潜空间预测器能不能多步展开、能不能在旧 pooled 记分牌上开出新档位？如果不能，卡在哪？

**方法**：MSR-VTT，旧几何 W8S4（8 帧 @2 fps，步长 2 s）；一个小 transformer（TokPred，d128 / 2L / 4H，0.50M 参数）逐帧 1−cos 回归未来 token，3 seed 集成，by-video bootstrap 500。两个记分币种并行报告：**token-cos**（尺度不变）与**桥回旧记分牌的 pooled vmean R²**（尺度敏感，`train_pd` 可部署口径）。在主线六轮（#77–#82）之上，用 14 轮上限诊断（#84–#96）把「容量 / 编码器规模 / 编码器来源 / 真 JEPA 自监督 / 非线性读出 / 多步展开 / 标定 / 方差归因」逐一堵死。

**结果**：冻结 token 上的未来**真实、可复现、但很浅**——非线性预测器相对 persist 只有 +.0078 / +.0100 / +.0128 cos，相对线性 ridge oracle +.0082 / +.0140 / +.0147。多步展开的瓶颈是**训练目标**而非架构：bridge-friendly loss + 4 步展开微调（`e_bridge`）把一份 lag1 权重同时推到 `.9314 / .7286 / .5795`（train_pd），落在 **anchor–ridge 档**，**三个天花板一个未破**：copy 的 lag4 **.6283**、ridge 的 lag1 **.9334**、token-cos 的 .7489 → 放宽到 d512 也只到 .8439 / .8164 / .7509。容量（predictor 参数 ×13.5）、编码器规模（DINOv2-large）、编码器来源（TimeSformer-K400 / V-JEPA2 ViT-L）全部不涨；真 JEPA 自监督（token 级与像素级）能学不坍塌但学不到有用表征；可部署的 train-fit 仿射标定头与旧 test-xfit 诊断口径逐位等价（lag1/lag2 |Δ|≤.0004，lag4 反高 +.0010~+.0016）。最后把总榜 R² 做逐视频 ANOVA 分解：**目标方差的 90.8–93.2% 是「哪条视频」**（`w_between`，恒等上限）；lag1 的 R² 有 94–98% 是 between，真正可比的 within 余额 `R²_within` 最高只有 ridge **.5763**（copy .2177、persist .1439）；**lag2 / lag4 所有方法的 `R²_within` 全为负**（最好 ridge −.5108 / −.9034）——总榜 .72 / .63 不是预测了变化，而是把视频身份认到了极致。

**结论**：在冻结 DINOv2 token 上，**「预测未来」的天花板由目标本身决定，而不是由模型、容量或损失工程决定**；能被模型学到的、超出「认出视频 + 线性外推」的那部分信号只有 10⁻² cos 量级。本文把这条线「能到哪、到不了哪」连同踩过的坑记录成一份可复用的审计协议 R1–R12。

---

## 1. 引言

世界模型式表征学习（JEPA 及其变体）的核心主张是：在表征空间里预测未来，而不在像素空间重建。要让这一主张变成可检验的定量结论，需要回答三个层次的问题：

1. **可行性**：给定当前窗的冻结视觉 token，未来窗的 token 可预测吗？比平凡基线（拷贝、persist、线性 oracle）好多少？
2. **可扩展性**：如果只差一点，是差在模型容量、编码器、训练目标，还是差在信号本身？
3. **可解释性**：如果不涨，一个高的 R² 到底在衡量什么——是「知道视频接下来怎么变」，还是仅仅「认出了是哪条视频」？

Stage 43–52 是一条围绕这三个问题搭起来的审计线：主线六轮（#77–#82）做「可行性 + 多步展开 + 桥回旧记分牌」；14 轮上限诊断（#84–#96）逐格堵死「可扩展性」的每一种可能；Stage 52（#96）用方差分解回答第 3 个问题。本文是这条线的**负结果与审计方法论文式小结**：不重复详细报告里的逐轮表格，而是把「试过什么、结果是什么、由此能得出什么方法学教训」整理成一篇可独立阅读的文本。

**一句话结论**：这条线把「在冻结 DINOv2 token 上做潜空间未来预测」做到了它的上限——**上限是浅的、可测的、由目标信号本身决定的**，离「可用的世界模型预测器」差一个数量级以上；但过程中沉淀出的十二项审计协议（R1–R12）对任何「潜空间预测」类主张都通用。

---

## 2. 审计协议 R1–R12

这一节是全文方法学核心。每一条都来自这条线上真实踩过的坑（或差点被坑）。

| # | 协议 | 要防的错误 | 本线的实例 |
|---|---|---|---|
| **R1** | **平凡基线先于模型**：copy（同位置抄）/ persist（抄末帧）/ anchor（重叠位抄、非重叠位抄末帧）/ ridge oracle（同输入线性最优，α 在 val 选）四条基线全部入表 | 把「相邻帧本来就相似」误读为预测能力 | cos 标尺：随机配对 ≈.102–.105、常数质心 ≈.313–.316；persist 就有 .8341 / .8041 / .7345 → 只有**增量**有意义（#77） |
| **R2** | **重叠检查**：几何有任何重叠时，重叠位分数是平凡 1.0，主指标只取非重叠位 | 重叠位把分数抬高 | lag1 与输入窗重叠 4 帧（50%），主指标只用 new4；`all8` 仅作对照（#77） |
| **R3** | **两币种并行**：尺度不变的 cos 与尺度敏感的 pooled R² 必须同时报 | 单币种报喜 | 1−cos loss 不控模长 → raw pooled R² 崩到 .54 / .30 / −1.79，cos 却很好（#79） |
| **R4** | **by-video cluster bootstrap**（500 次）报差值 95% CI，CI 不含 0 才算显著 | 行级重抽把同视频 ~3.3 行的相关性当独立样本 | 全文所有「差异显著」都以此为准 |
| **R5** | **可部署标定口径**：输出头只能吃 train 行；test-xfit 只能当诊断上界报 | 用 test 信息调参后当「结果」 | Stage 51 证明 train-fit 384×2 仿射头 ≡ test-xfit（#95） |
| **R6** | **容量对照**：给足参数，看是欠拟合还是过拟合 | 「再加一层就好了」 | d512（参数 ×13.5）只抬 +.0019 / +.0024 / +.0036，best_ep 1–4 → 过拟合先到（#84） |
| **R7** | **公平随机对照**：同构随机编码器 / 随机初始化同构网络，走同一读出协议 | 把「读出器容量」当成「表征质量」 | 真 JEPA 只比同构随机编码器多 +.0040 cal；对 frozen_tok 残差 +.0002 / +.0007 / +.0004（#86 / #87） |
| **R8** | **残差增量审计**：A 在 B 之上的增量，必须做 OOF 残差回归、按视频 5 折 | 特征维度不同时直接比绝对分 | 对 frozen_vmean 残差 +.0144 / +.0070 / +.0005，随机对照恰为 0 → 增量真实但可忽略（#87） |
| **R9** | **坍塌诊断**：验证集对齐 loss、pairwise cos、std_dim、eff_rank 一起看 | 把「坍塌到拷贝解」当成「学得好」 | 像素级 JEPA best_ep = 0、val 1−cos .0016–.0028（cos .997–.998）、eff_rank 1.7–3.3 → 坍塌（#92 / #93） |
| **R10** | **多步展开归因**：回灌一步 vs 直接预测，拆分「失去重叠锚点」与「误差累积」 | 把掉点全算在架构头上 | rollout4 掉点一半来自失去重叠锚点的免费 1.0；4 步 loss FT 把 rollout4 拉回 direct 级（#78 / #79） |
| **R11** | **方差分区恒等上限**：`w_between = SST_between / SST` 是「只猜该视频均值」的 R² 上限；把总量写成 `R² = C_between + C_within` | 把「认出视频」当「预测变化」 | Stage 52：w_between .9082–.9317；lag2/4 within 全负（#96） |
| **R12** | **事故记录**：每个 bug、每次重跑、每个「第一次报错后修」都留档 | 只报结果不报过程 | 见 §7 与 `STAGE43_TOKEN_PRED_REPORT.md` 各节「事故」小节（如 Stage 51 的 N 误用行/视频数、Stage 43c 的 raw R² 崩塌） |

---

## 3. 实验装置

| lag | 对应时间 | 与输入窗重叠 | 主指标 | 行集 S∩valid：train / val / test |
|---|---|---|---|---|
| 1 | +2 s | 重 4 帧（50%） | new4（位置 4..7） | 18,702 / 1,619 / 9,811 |
| 2 | +4 s | 无 | all8 | 12,692 / 1,122 / 6,821 |
| 4 | +8 s | 无 | all8 | 6,085 / 542 / 3,397 |

- **数据 / 特征**：MSR-VTT；冻结 DINOv2-small token（8 帧 × 384-d / 窗）；行集 = Stage 41 的 S 协议（`lw≥2`）∩ `validL`。
- **预测器**：TokPred，d128 / 2L / 4H，0.50M；逐帧 1−cos 回归；零初始化线性头 → 从 anchor 拷贝基线出发；3 seed 集成；早停按 val 主指标。
- **两个记分币种**：**token-cos**（主口径，尺度不变）与 **pooled vmean R²**（把 8 个 token 平均成 384-d 向量、z-score 后算平方误差；`xfit_pd` 为诊断口径，Stage 51 起报 `train_pd` 可部署口径，二者差 ≤.002）。
- **显著性**：by-video bootstrap 500；差值 95% CI 写作 `[lo,hi]`。
- **总榜规模**：small 10 方法 × 3 lag（copy / persist / anchor / ridge / trf77 / cnp / e_bridge / ss4 / bf_cn10 / bf_77）＋ large 5 方法抽查（lg_copy / lg_anchor / lg_persist / lg_cnp / lg_e_bridge）。

---

## 4. 负结果分类学：什么有效、什么无效

把 14 轮上限诊断按「动了什么」归类，一张表看清全局。

| 杠杆 | 轮次 | 问了什么 | 结果 | 判决 |
|---|---|---|---|---|
| **训练目标（loss）** | #79–#82 | 多步展开 + 模长项 + pooled 项写进 loss？ | `e_bridge`（cnp init → 4 步 bridge FT）桥接 **.9314 / .7286 / .5795**；lag2 全表最高；lag4 从 ss4 的 .5004 抬 +.0786；不依赖 cnp 初值；2×lag2 只到 anchor 档 | **✅ 唯一有效杠杆**，但只能到 anchor–ridge 档，代价 token cos −.0068（两币种冲突） |
| **predictor 容量** | #84 | d512（参数 ×13.5）、更深更宽？ | token-cos 天花板 .8439 / .8164 / .7509（+.0019 / +.0024 / +.0036）；best_ep 1–4，过拟合先到 | ⚠️ 弱正项，不是限制 |
| **编码器规模** | #84 Part B | DINOv2-large（1024-d）token 输入+目标？ | 不涨反降：lg_d128 .8407 / .8116 / .7440、lg_d256 .8416 / .8129 / .7454；large 桥接 .9298 / .7258 / .5881 < lg_anchor .9323 / .7325 / .5902 | ❌ 封顶 |
| **large 空间复测桥接** | #85 | 照搬 cnp loss + 4 步 bridge FT？ | lg_e_bridge .9329 / .7339 / .5906（lag1/lag2 过 anchor，lag2 large 全表最高，lag4 打平 ns）；lg_copy lag4 .6413 未破 | ❌ 闭环，不开新档 |
| **真 JEPA 自监督（token 级）** | #86 / #87 / #89 / #90 / #91 | 在线编码器 + EMA + stop-grad，能学出有用表征吗？ | 能学不坍塌，但只比同构随机编码器多 +.0040 cal；对 frozen_tok 残差 +.0002 / +.0007 / +.0004；46c/46d 注意力读出 .8545 / .6833 / .5303 仍低 frozen_vmean；47 扫完 7 个 arm 仍全部低 frozen_vmean（最好 lag1 cp .8337 vs .8732） | ❌ 负判决存活 |
| **真 JEPA 自监督（像素级）** | #92 / #93 | 64×64 帧从零 CNN+时间 Transformer；去坍塌三臂？ | 全部坍塌到拷贝解（best_ep 0–1，val 对齐 .9949–.9998，eff_rank 1.7–3.3）；读出 ≈ 随机 PixEnc（.062–.064 vs .0617），远低 frozen_vmean（−.81） | ❌ 负判决（本预算设定下） |
| **视频预训练编码器** | #94 | TimeSformer-K400 / V-JEPA2 ViT-L 冻结 token？ | raw cos 全线更高（ts .8775 / .8333 / .7891；vj2 ridge .9535 / .9385 / .9241）但**不同币种**（重编码 cos .9535 / .9104 vs 1、shuffled .2878 / .6786 vs .1038）；桥接旧 vmean 崩到 .43–.44 / .37 / .30 | ❌ 不开新档 |
| **标定（输出头）** | #95 | 旧 pd 是 test-xfit 诊断上界，换成可部署的 train-fit？ | train_pd − xfit_pd：lag1/lag2 |Δ|≤.0004，lag4 反高 +.0010~+.0016；排名完全不变；global 2 参数不够（trf77 lag4 −.0317、ss4 lag4 −.0621）；fit_unc sd ≤.0003 | ✅ 收尾：旧表站得住 |
| **方差归因** | #96 | 总榜 R² 里多少是「认出视频」？ | w_between .9082 / .9192 / .9282；lag1 between 份额 94–98%；**lag2/4 所有方法 R²_within 全负**（最好 ridge −.5108 / −.9034） | 中性判决 F19：总 R² .72 / .63 不是预测了变化 |

**读法**：九个杠杆里，只有「训练目标」一项能把数字抬到新位置（且只是把旧基线补平到 anchor–ridge 档），「标定」只是把口径收干净；其余七个方向（容量、编码器规模、编码器来源、两种真 JEPA、读出改进、更深的 predictor、多步展开以外的目标）**一致为负或中性**。这不是「没试够」，而是上限诊断的应有结论：**当所有可调的杠杆都被堵死时，限制就在目标信号本身**。

---

## 5. 三个天花板

### 5.1 总榜（train_pd 可部署口径，small）

| 方法 | lag1 (+2 s) | lag2 (+4 s) | lag4 (+8 s) | 备注 |
|---|---|---|---|---|
| copy（零学习） | .8757 | .7194 | **.6283** | **天花板 ②**（lag4） |
| persist | .8620 | .7231 | .5758 | lag2/4 = anchor |
| anchor | .9297 | .7231 | .5758 | 重叠位抄、非重叠位抄末帧 |
| ridge oracle（线性） | **.9334** | .7195 | .5760 | **天花板 ①**（lag1） |
| #77 trf（1−cos） | .9243 | .7127 | .5708 | 纯单步非线性预测器 |
| 43d cnp（bridge loss） | .9316 | .7253 | .5752 | 单步 + 模长/pooled 项 |
| 43e e_bridge（bridge FT） | .9314 | **.7286** | .5811 | 4 步展开 + bridge loss |
| 43c ss4（4 步 cos FT） | .9253 | .7030 | .5015 | 只会 cos 的 4 步 FT |
| 43f bf_cn10 | .9310 | .7275 | .5801 | 换 init 对照 |
| 43f bf_77 | .9303 | .7276 | **.5840** | 换 init 对照（观察） |

![图 1 总榜与天花板](figures/fig1_scoreboard_ceilings.png)

**图 1**：(A) small 总榜 9 条线（train_pd）与两条点线天花板——ridge lag1 .9334 与 copy lag4 .6283；lag1 九条线挤在 .924–.933 的窄带里，lag4 全部落在 copy 之下（除 copy 自身）。(B) 相对 copy 的剩余空间关闭率 `(R²−R²_copy)/(1−R²_copy)`：lag1 全部为正（ridge +.464 最高），lag2 只剩 e_bridge / bf_77 / bf_cn10 几条微正，**lag4 全部为负**。

**三个未破天花板**：
1. **lag1 ridge .9334** —— 没有任何非线性预测器在 lag1 超过同输入线性 oracle；
2. **lag4 copy .6283** —— 没有任何方法（包括 4 步展开的 e_bridge .5811）在 +8 s 超过「同位置照抄当前窗」；
3. **token-cos 天花板**：40 ep 口径下 ss4 .7489（d512 放宽后 .7509；d256 两档 .7485 / .7491）—— 但注意这是**另一个币种**（见 §5.2）。

**large 空间**（train_pd 抽查）：lag1 lg_e_bridge .9329 最高、lg_cnp .9328、lg_anchor .9323；lag2 lg_e_bridge .7339 最高、lg_anchor .7324、lg_copy .7286；lag4 **lg_copy .6421** > lg_e_bridge .5919 > lg_anchor .5912。large 的 copy 天花板更高（.6421 vs small .6283），其它结论同 small。

### 5.2 两币种冲突与多步展开

![图 2 两币种与展开](figures/fig2_two_currencies_rollout.png)

**图 2**：(A) lag4 上「token 级 cos」对「旧记分牌 pooled vmean R²」的散点（Stage 43 系列，15 个点）——**两个币种的排名互不重合**：ss4 的 cos 最高（.7489）但 R² 垫底（.5004）；e_bridge 的 R² 最高（.5795）但 cos 只有 .7421；copy 的 R² 最高（.6273）cos 却最低（.7059）。虚线 = anchor 的 R²（.5745）与 persist/anchor 的 cos（.7345）；点线 = copy 的 R²（.6273）。(B) 多步展开（rollout 1 → 2 → 4，train_pd）：纯单步训练的 #78 orig 从 .9244 掉到 .4526（退化成 persist 以下）；4 步 loss 微调（ss4 / e_bridge）把曲线拉回 anchor–ridge 档（.5015 / .5811）；copy 以其 .6283 的 lag4 仍居所有之上。

**为什么会冲突（机制）**：1−cos loss 只看方向，不控模长；预测 token 的模长一旦漂移，pooled vmean 的 raw R² 会崩（#79：raw .54 / .30 / −1.79），必须靠 per-dim affine 标定（`pd`）才能把分数拉回来。把模长项（λn=10）与 pooled z-MSE（λp=.5）写进 loss（`cnp`）修好了 raw，但代价是 token cos 掉 −.004~−.012。**每修好一个币种，另一个币种就掉**——帕累托前沿本身摆在那里（F5）。

### 5.3 尝试 × 结果总表（负结果版）

| 尝试 | 轮次 | 最乐观数字 | 距天花板 | 结论 |
|---|---|---|---|---|
| 单步 token 预测（#77） | #77 | cos .8420 / .8140 / .7473 | 超 persist +.0078 / +.0100 / +.0128 | 真实但浅 |
| 单步回灌多步（#78） | #78 | rollout4 .7319（cos） | 退化成 persist | 纯单步只能走一步 |
| 4 步 cos FT（#79 ss4） | #79 | cos .7489 / bridge .5004 | 修好 rollout，桥接仍崩 | 障碍 = 目标，不是架构 |
| bridge-friendly loss（#80 cnp） | #80 | pd .9316 / .7253 / .5738 | lag4 ≈ anchor，远低 copy | 补平到 anchor–ridge 档 |
| loss × 4 步 FT（#81 e_bridge） | #81 | pd .9314 / .7286 / .5795 | 三个天花板未破 | 一套权重单/两/四步全在档内 |
| init / 2×lag2 对照（#82） | #82 | .9304–.9311 / .7275–.7278 / .5786–.5825 | 同档 | 非偶得；4×lag1 展开最优 |
| predictor d512（#84） | #84 | cos .8439 / .8164 / .7509 | +.0019 / +.0024 / +.0036 | 容量弱正 |
| DINOv2-large token（#84） | #84 | cos .8416 / .8129 / .7454 | 不涨反降 | 规模方向封顶 |
| large bridge FT（#85） | #85 | pd .9329 / .7339 / .5906 | lg_copy lag4 .6413 未破 | large 闭环 |
| token 级真 JEPA（#86） | #86 | 对随机 +.0040 cal | — | 学不到有用表征 |
| 读出诊断（#87） | #87 | 残差 +.0144 / +.0070 / +.0005；frozen_tok 残差 +.0002 | — | 增量真实但可忽略 |
| 注意力读出（#89 / #90） | #89 / #90 | .8545 / .6833 / .5303 | 低 frozen_vmean +.0185 / +.0237 / +.0460 | 读出不是瓶颈 |
| token JEPA v2 七臂（#91） | #91 | 最好 lag1 cp .8337 | 低 frozen_vmean −.0393 | 旋钮扫完，负判决存活 |
| 像素级 JEPA（#92 / #93） | #92 / #93 | 读出 ≈ 随机 PixEnc | 低 frozen_vmean −.81 | 坍塌，负判决 |
| 视频预训练编码器（#94） | #94 | ts .8775 / .8333 / .7891；vj2 ridge .9535 / .9385 / .9241 | 换币种；桥接崩到 .43 / .37 / .30 | 不开新档 |
| 可部署标定（#95） | #95 | train_pd ≡ xfit_pd | 排名不变 | 旧表站得住 |

---

## 6. Stage 52：把 R² 拆开看

![图 3 between / within 分解](figures/fig3_between_within.png)

**图 3**：(A) lag1 的 `R² = C_between + C_within` 堆叠柱（按 R² 排序，train_pd）——浅蓝 `C_between` 占 94–98%，红 `C_within` 只有 +.0132~+.0529；虚线 = 恒等上限 `w_between = .9082`（只猜该视频均值）。(B) 三个 lag 的 `R²_within`（同视频内中心化后）——lag1 正值（ridge +.5763 最高、copy +.2177、persist +.1439）；**lag2 / lag4 全部为负**（最好 ridge −.5108 / −.9034；copy −.7655 / −1.0425；e_bridge −.8322 / −1.6069）。(C) lag1 按「实现变化量 chg」四分位分层——越难 R² 越低（copy Q1 .9846 → Q4 .6196），且 copy 的 SSE 份额从 Q1 的 .0365 集中到 Q4 的 .6018。

**分解恒等式**：对 test 集按视频分组做 ANOVA 分解，SST 与 SSE 都正交拆成 between（视频均值之间）与 within（同视频内部）：

\[
R^2 = C_{\text{between}} + C_{\text{within}}, \qquad C_{\text{between}} = w_{\text{between}} \cdot R^2_{\text{between}}, \qquad C_{\text{within}} = w_{\text{within}} \cdot R^2_{\text{within}}
\]

其中 \(w_{\text{between}} = SST_{\text{between}} / SST\) 只依赖数据与 lag，是「恒等预测：只记住每条视频的均值」的 R² 上限。

**核心数字（small，train_pd，test）**：

| 量 | lag1 | lag2 | lag4 |
|---|---|---|---|
| `w_between`（恒等上限） | .9082 | .9192 | .9282 |
| `w_between`（large） | .9120 | .9228 | .9317 |
| lag1 between 份额（方法间） | .9433（ridge，最低）–.9847（persist，最高） | — | — |
| `R²_within` 最好 | ridge **.5763** [.5601,.5926] | ridge **−.5108** [−.5602,−.4667] | ridge **−.9034** [−.9720,−.8410] |
| `R²_within` copy | .2177 [.1920,.2437] | −.7655 [−.8239,−.7131] | −1.0425 [−1.1200,−.9720] |
| `R²_within` e_bridge | .5324 | −.8322 | −1.6069 |
| `C_between / C_within`（ridge） | .8805 / .0529 | — | — |
| `C_between / C_within`（e_bridge） | .8826 / .0489 | — | — |
| `C_between / C_within`（copy） | .8557 / .0200 | — | — |

**配对 Δ 的分解（A − B = ΔC_between + ΔC_within）**：

| 对比 | lag | ΔR² [CI] | ΔC_between | ΔC_within | 读法 |
|---|---|---|---|---|---|
| e_bridge − anchor | 1 | +.0017 [+.0016,+.0019] | +.0004 | +.0013 | 76% 来自 within |
| e_bridge − copy | 1 | +.0557 [+.0526,+.0591] | +.0268 | +.0289 | 对半 |
| ridge − anchor | 1 | +.0037 [+.0029,+.0046] | −.0016 | +.0054 | within 挣来、between 赔出去 |
| trf77 − anchor | 1 | −.0053 [−.0060,−.0047] | −.0077 | +.0023 | between 赔更多 |
| e_bridge − anchor | 2 | +.0055 [+.0047,+.0063] | +.0021 | +.0034 | 62% 来自 within |
| e_bridge − copy | 2 | +.0092 [+.0037,+.0146] | +.0146 | −.0054 | **between 挣、within 赔** |
| ridge − anchor | 2 | −.0036 [−.0089,+.0010] | −.0329 | +.0293 | ns |
| e_bridge − anchor | 4 | +.0053 [+.0034,+.0068] | −.0008 | +.0060 | 全来自 within |
| e_bridge − copy | 4 | −.0472 [−.0552,−.0399] | −.0067 | −.0405 | 输在 within |
| ridge − anchor | 4 | +.0002 [−.0079,+.0089] | −.0563 | +.0565 | ns，抵消 |
| lg_e_bridge − lg_anchor | 1 / 2 / 4 | +.0005 / +.0015 / +.0007 | — | — | large 同向（lag4 ns） |

**三条读法**：
1. **总榜 R² 的绝大部分是「认出是哪条视频」**：`w_between` 在 .908–.932，lag1 的 R² 94–98% 由 between 项贡献；lag2 / lag4 的 R² 虽然还有 .72 / .63，但 `R²_within` **全部为负**——这些分数不是「预测了变化」，而是把视频身份认到了极致（组均值 in-sample，见 §8 局限）。
2. **方法间的小差异主要在 within 侧**：e_bridge 相对 anchor 的 +.0017（lag1）里 76% 来自 within，+.0055（lag2）里 62% 来自 within；而 e_bridge 相对 copy 的 lag2 +.0092 是 between +.0146 与 within −.0054 相加的结果——**同一个总榜差值可以来自完全不同的地方**。
3. **难度分层**：按实现变化量 chg 分层，lag1 的层内 R² 从 Q1 到 Q4 单调下降（copy .9846 → .6196；e_bridge .9810 → .8422）；copy 的误差集中度从 Q1 的 SSE 份额 .0365 升到 Q4 的 .6018——**最难的 25% 样本吃掉 60% 的误差**。逐视频胜负率佐证：e_bridge 对 copy 在 lag2 只在 43.6% 视频上更好、lag4 只有 27.0%；对 anchor 则是 77.1% / 71.1% / 63.1%。

---

## 7. 方法学教训

1. **先问「这个 R² 的上限是多少」，再问「模型能到多少」**。`w_between` 这类恒等上限只需要几行代码就能算，但它能瞬间解释「为什么 lag2 / lag4 上折腾半天只有 ±.005 的差异」——**分母里 90% 以上是平凡的**。
2. **不要用单一币种报喜**。cos 与 R² 在本线里多次给出相反排名（ss4 vs e_bridge vs copy）；凡是尺度敏感的目标（pooled R²）与尺度不变的目标（cos）都要报，且要解释两者的换算关系（标定头）。
3. **「平凡基线赢了」是一个结果，不是失败**。copy 在 lag4 的 .6283 是这条线上最强的「模型」；承认它，比用一个低 .04 的网络声称「预测了未来」诚实得多。
4. **多步展开的掉点要拆因**：rollout4 的退化一半来自失去重叠锚点的免费 1.0，一半来自真正的误差累积；只有拆开才知道该修 loss 还是修架构（结论：修 loss）。
5. **公平随机对照是表征学习的照妖镜**：真 JEPA 只比同构随机编码器多 +.0040 cal，对 frozen_tok 残差 +.0002——不做这个对照，任何「自监督学到了有用表征」的说法都站不住。
6. **标定口径要一步到位**：诊断口径（test-xfit）与可部署口径（train-fit）的差异要逐位核过；本线证明二者等价，但这是验证出来的，不是假设出来的。
7. **把事故写进文档**：Stage 51 的 N 误用、Stage 43c 的 raw R² 崩塌、`fit_unc` 的 1e26 垃圾值——这些记录让后来者能在一小时内定位同类问题。

---

## 8. 局限

- **单数据集**（MSR-VTT）、旧几何 W8S4（lag1 50% 重叠）、单张 RTX 4060 Ti 8GB；每组 3 seed、主体一套超参。
- Stage 44 Part A 只一套超参（更大 d 的 lr / wd / dropout 未重扫）；Part B 只测 d128 / d256 两个 2L-4H 配置。
- Stage 46/47 只做冻结 token 输入、单 lag（+2 s）、20–60 ep、少量超参档；Stage 48/49 只做 64×64、25 ep、单 lag 的像素级 pilot——「像素级从零 JEPA 不行」只在本预算设定下成立。
- Stage 50 只做冻结特征对照（不微调）；ts token = 最后一层 196 patch mean、vj2 token = 16×16 patch mean → lag1 仅 2 个 new token，评测域很小；centered cos 用 test 目标均值 μ（诊断用）。
- Stage 51 只测 per-dim affine（384×2）一种标定形式；large 只抽查 5 行。
- Stage 52 的 between / within 用 test 集**同视频均值做 ANOVA 分区**（组均值 in-sample，不是可观测预测；每视频 ~3.3 行 → `w_between` 略被有限样本抬高，量级 ≤.005–.01）；`R²_within` 可为负；分层只做 small 且 chg 用实现的变化量（事后量）；逐视频胜负率只报占比。
- 对统一世界表征主线的判决没有影响：384 维共享状态仍被绕过；旧表 h0 的 .56 是重叠假象。

---

## 9. 复现索引

- 详细报告：`STAGE43_TOKEN_PRED_REPORT.md`（§1–§19，含全部逐轮表、boot CI、事故记录、复现清单）。
- 论文式小结（本线的「长版」）：`STAGE43_46B_PAPER.md`（§1–§3.12、§4 F1–F19）。
- 审计 / 最终报告：`AUDIT_REPORT.md` §3.22–§3.39、§4 第 11–28 条；`FINAL_REPORT.md` §10–§10.17。
- 逐轮笔记：`runs/STAGE2_4_NOTES.md` #77–#96。
- 关键结果 JSON：`runs/stage43*.json`、`stage44_big.json`、`stage45_large_bridge.json`、`stage46_jepa.json`、`stage46b_probes.json`、`stage46c_probes.json`、`stage46d_attn.json`、`stage47_jepa_v2.json`、`stage48_pixel_jepa.json`、`stage49_pixel_jepa_v2.json`、`stage50_video_enc.json`、`stage51_deploy_calib.json`、`stage52_predictability_decomp.json`。
- 图：`scripts/make_stage52_figures.py` → `figures/fig1_scoreboard_ceilings.png`、`figures/fig2_two_currencies_rollout.png`、`figures/fig3_between_within.png`。
- 大文件：`F:\aiwork\unified-world\stage43_jepa\`、`stage43d\`、`stage43_jepa_large\`、`stage43_bigpred\`、`stage45_large\`、`stage46_jepa\`、`stage47_jepa\`、`stage48_pixels\`、`stage49_pixels\`、`stage50_video_enc\`、`stage51\`、`models_frozen\`。

---

## 附录 A：F1–F19 速查

| 编号 | 轮次 | 一句话 |
|---|---|---|
| F1 | #77 | 冻结 DINOv2 token 上的未来真实、可复现、但浅：非线性预测器相对 persist +.0078 / +.0100 / +.0128 cos，相对 ridge oracle +.0082 / +.0140 / +.0147 |
| F2 | #78 | 纯单步预测器只能无损回灌一次；4 步退化成 persist，掉点一半来自失去重叠锚点 |
| F3 | #79 | token-cos 与 pooled R² 是两个币种；2×lag2 回灌几乎无损，4 步 loss 微调 ss4 把 rollout4 拉回 direct 级 → 障碍是训练目标 |
| F4 | #80 | 把模长与 pooled 均值写进 loss → raw 修好，pd .9316 / .7253 / .5738：补平到 anchor–ridge 档，不是新档位 |
| F5 | #81 | bridge-friendly loss × 4 步 FT 叠加成立：e_bridge .9314 / .7286 / .5795，lag2 全表最高，lag4 超 anchor +.0050；代价 token cos −.0068 |
| F6 | #82 | .5795 不依赖 cnp 初值；2×lag2 + bridge FT 只到 anchor 档 → 4×lag1 展开是最优形态 |
| F7 | #84 | predictor 容量是弱正项：d512（×13.5 参数）只抬 +.0019 / +.0024 / +.0036；过拟合先到 |
| F8 | #84 | DINOv2-large token 不涨反降；容量 / 规模三个方向一致为负 |
| F9 | #85 | large 空间复现 small 结论：lg_e_bridge .9329 / .7339 / .5906；lg_copy lag4 .6413 未破 |
| F10 / F11 | #86 / #87 | 真 JEPA 自监督能学不坍塌、学不到有用表征：只比同构随机编码器多 +.0040 cal；对 frozen_tok 残差 +.0002 / +.0007 / +.0004 |
| F12 | #89 | 注意力池化读出能多读出 +.02~+.03，仍低 frozen_vmean；token 级 flat 读出超不过 384-d frozen_vmean |
| F13 | #90 | AttnProbe 收敛复测：ema_concat_attn .8545 / .6833 / .5303，仍低 frozen_vmean +.0185 / +.0237 / +.0460 |
| F14 | #91 | token JEPA v2 七臂扫完：长训无效、multilag 有害；最好 arm 仍低 frozen_vmean −.0393 |
| F15 | #92 | 像素级 JEPA pilot：坍塌到拷贝解（best_ep=0，cos .997–.998），读出 ≈ 随机 PixEnc |
| F16 | #93 | 像素级 JEPA v2 去坍塌三臂仍全部坍塌；读出 ≈ 随机 PixEnc，远低 frozen_vmean −.81 |
| F17 | #94 | 换视频预训练编码器（TimeSformer / V-JEPA2）：raw cos 更高但是不同币种；桥接旧 vmean 崩到 .43–.44 / .37 / .30 → 不开新档 |
| F18 | #95 | 可部署 train-fit 仿射头 ≡ 旧 xfit 诊断口径；排名完全不变，三个天花板全未破 |
| F19 | #96 | 总榜 R² 的绝大部分是「认出是哪条视频」：w_between .9082–.9317；lag2/4 所有方法 R²_within 全负 → 总 R² .72 / .63 不是预测了变化 |

---

*本文档由 Stage 53（D）收尾成文生成，2026-12-20。配图脚本 `scripts/make_stage52_figures.py`，图数据来自 `runs/stage51_deploy_calib.json` 与 `runs/stage52_predictability_decomp.json`（Stage 43 系列数字手抄自 `STAGE43_TOKEN_PRED_REPORT.md` §4.1 / §4.2）。*