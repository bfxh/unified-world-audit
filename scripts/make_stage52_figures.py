# -*- coding: utf-8 -*-
"""Stage 53 (D) — three paper figures for the negative-results / audit-methods paper.

fig1_scoreboard_ceilings.png : small scoreboard (train_pd, Stage 51) + gap closure vs copy
fig2_two_currencies_rollout.png : (A) token-cos vs pooled-R2 scatter at lag4 (Stage 43 series);
                                  (B) multi-step rollout curves vs baselines
fig3_between_within.png : Stage 52 decomposition — C_between+C_within (lag1), R2_within by lag,
                          and lag1 chg-quartile strata (small)

Data sources: runs/stage51_deploy_calib.json (train_pd), runs/stage52_predictability_decomp.json,
and numbers transcribed from STAGE43_TOKEN_PRED_REPORT.md §4.1 / §4.2 (Stage 43 series, xfit_pd).
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["savefig.bbox"] = "tight"

R51 = json.loads((RUNS / "stage51_deploy_calib.json").read_text(encoding="utf-8"))
R52 = json.loads((RUNS / "stage52_predictability_decomp.json").read_text(encoding="utf-8"))

LAGS = ["1", "2", "4"]
LAGLAB = {"1": "lag1 (+2 s)", "2": "lag2 (+4 s)", "4": "lag4 (+8 s)"}
SMALL_METHODS = ["copy", "anchor", "persist", "ridge", "trf77", "cnp", "e_bridge", "ss4", "bf_cn10", "bf_77"]
BASE_COLORS = {"copy": "#9e9e9e", "persist": "#c7c7c7", "anchor": "#616161", "ridge": "#111111"}
MODEL_COLORS = {"trf77": "#1f77b4", "ss4": "#ff7f0e", "cnp": "#2ca02c", "e_bridge": "#d62728",
                "bf_cn10": "#9467bd", "bf_77": "#8c564b"}
LB = {"copy": "copy（零学习）", "anchor": "anchor（= persist）", "ridge": "ridge oracle（线性）",
      "trf77": "#77 trf（1−cos）", "ss4": "ss4（cos FT）", "cnp": "43d cnp（bridge loss）",
      "e_bridge": "43e e_bridge（bridge FT）", "bf_cn10": "43f bf_cn10", "bf_77": "43f bf_77"}


def r2_train(meth, lag):
    return R51["small"][lag][meth]["train_pd"]["r2"]


# ====================================================================== fig 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.32, 1.0]})
xs = np.arange(3)
for m in SMALL_METHODS:
    if m == "persist":
        continue
    ys = [r2_train(m, L) for L in LAGS]
    if m in MODEL_COLORS:
        ax1.plot(xs, ys, "-o", color=MODEL_COLORS[m], lw=1.9, ms=5.5, label=LB[m], zorder=4)
    else:
        ax1.plot(xs, ys, "-o", color=BASE_COLORS[m], lw=2.0 if m in ("copy", "ridge") else 1.5,
                 ms=5.5, label=LB[m], zorder=5 if m == "ridge" else 3)
ax1.axhline(r2_train("ridge", "1"), color="#111111", ls=":", lw=1.2, zorder=1)
ax1.axhline(r2_train("copy", "4"), color="#9e9e9e", ls=":", lw=1.2, zorder=1)
ax1.text(1.18, r2_train("ridge", "1") + 0.006, f"天花板 ①  ridge lag1 = {r2_train('ridge','1'):.4f}",
         fontsize=9.5, color="#111111")
ax1.text(0.03, r2_train("copy", "4") + 0.006, f"天花板 ②  copy lag4 = {r2_train('copy','4'):.4f}",
         fontsize=9.5, color="#616161")
ax1.annotate("copy  .6283", (2, r2_train("copy", "4")), xytext=(2.06, r2_train("copy", "4") + 0.004),
             fontsize=9, color="#616161", fontweight="bold")
ax1.annotate("e_bridge  .5811", (2, r2_train("e_bridge", "4")), xytext=(2.06, r2_train("e_bridge", "4") - 0.004),
             fontsize=9, color=MODEL_COLORS["e_bridge"])
ax1.annotate("ss4  .5015", (2, r2_train("ss4", "4")), xytext=(1.52, 0.472),
             fontsize=9, color=MODEL_COLORS["ss4"])
ax1.set_xticks(xs)
ax1.set_xticklabels([LAGLAB[L] for L in LAGS])
ax1.set_xlim(-0.08, 2.55)
ax1.set_ylim(0.45, 0.975)
ax1.set_ylabel("pooled vmean R²（small，train_pd 可部署口径）")
ax1.set_title("(A) small 总榜：可部署口径下 9 条线（copy / anchor / ridge / 6 个模型）", fontsize=11.2)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(fontsize=8.2, loc="lower left", ncol=2, frameon=True, framealpha=0.92, edgecolor="none")

order = sorted([m for m in SMALL_METHODS if m != "copy"],
               key=lambda m: -((r2_train(m, "1") - r2_train("copy", "1")) / (1 - r2_train("copy", "1"))))
bar_colors = {"1": "#4c72b0", "2": "#dd8452", "4": "#55a868"}
h = 0.27
ypos = np.arange(len(order))
for j, L in enumerate(LAGS):
    gc = [(r2_train(m, L) - r2_train("copy", L)) / (1 - r2_train("copy", L)) for m in order]
    ax2.barh(ypos + (j - 1) * h, gc, height=h, color=bar_colors[L], label=LAGLAB[L])
ax2.axvline(0, color="k", lw=0.8)
ax2.set_yticks(ypos)
ax2.set_yticklabels(order, fontsize=9)
ax2.invert_yaxis()
ax2.set_xlim(-0.40, 0.54)
ax2.set_xlabel("相对 copy 的剩余空间关闭率  (R² − R²_copy) / (1 − R²_copy)")
ax2.set_title("(B) 相对 copy 的关闭率：lag4 上全部为负", fontsize=11.2)
ax2.legend(fontsize=8.5, frameon=False, loc="lower right")
ax2.grid(axis="x", alpha=0.25)
for i, m in enumerate(order):
    gc = (r2_train(m, "1") - r2_train("copy", "1")) / (1 - r2_train("copy", "1"))
    ax2.text(gc + (0.012 if gc >= 0 else -0.012), i - h, f"{gc:+.3f}", va="center",
             ha="left" if gc >= 0 else "right", fontsize=7.6, color="#2b4a6f")
fig.tight_layout()
fig.savefig(OUT / "fig1_scoreboard_ceilings.png", dpi=200)
plt.close(fig)

# ====================================================================== fig 2
# Stage 43 series numbers transcribed from STAGE43_TOKEN_PRED_REPORT.md §4.1 (token cos, 3-seed ens)
# and §4.2 (pooled R², per-dim affine xfit_pd).  Panel B uses train_pd (Stage 51) where available.
# (name, cos_lag4_all8, r2_lag4_pd, kind)
PTS = [
    ("copy", .7059, .6273, "base"),
    ("anchor", .7345, .5745, "base"),
    ("ridge", .7326, .5766, "base"),
    ("#77 trf", .7473, .5696, "m"),
    ("cn10", .7251, .5745, "hollow"),
    ("cp05", .7276, .5758, "hollow"),
    ("cnp", .7244, .5738, "hollow"),
    ("e_cos", .7440, .5672, "m"),
    ("e_bridge", .7421, .5795, "m"),
    ("bf_cn10", .7418, .5786, "m"),
    ("bf_77 (obs)", .7381, .5825, "obs"),
    ("ss4", .7489, .5004, "m"),
    ("#78 orig", .7319, .4526, "m"),
    ("2×lag2 cos", .7410, .5599, "m"),
    ("2×lag2 bridge", .7401, .5747, "m"),
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
for nm, cx, cy, kind in PTS:
    if kind == "base":
        ax1.scatter(cy, cx, s=52, color="#616161", marker="s", zorder=4)
    elif kind == "obs":
        ax1.scatter(cy, cx, s=52, color="#8c564b", marker="^", zorder=4)
    elif kind == "hollow":
        ax1.scatter(cy, cx, s=52, facecolor="white", edgecolor="#d62728", marker="o", lw=1.4, zorder=4)
    else:
        ax1.scatter(cy, cx, s=52, color="#d62728", marker="o", zorder=4)

ANN = [
    ("copy", "copy", (0.6298, 0.7025), None),
    ("anchor", "anchor", (0.5762, 0.7350), None),
    ("ridge", "ridge", (0.5780, 0.7300), None),
    ("#77 trf", "#77 trf", (0.5565, 0.7500), None),
    ("e_cos", "e_cos", (0.5235, 0.7455), (0.5672, 0.7440)),
    ("e_bridge", "e_bridge", (0.5940, 0.7432), (0.5795, 0.7421)),
    ("bf_cn10", "bf_cn10", (0.5870, 0.7465), (0.5786, 0.7418)),
    ("bf_77 (obs)", "bf_77 (obs)", (0.5885, 0.7372), (0.5825, 0.7381)),
    ("2×lag2 bridge", "2×lag2 bridge", (0.5335, 0.7292), (0.5747, 0.7401)),
    ("2×lag2 cos", "2×lag2 cos", (0.4900, 0.7380), (0.5599, 0.7410)),
    ("ss4", "ss4", (0.5035, 0.7522), None),
    ("#78 orig", "#78 orig", (0.4530, 0.7275), None),
]
for key, txt, xytext, xy in ANN:
    if xy is None:
        ax1.text(xytext[0], xytext[1], txt, fontsize=8.3, color="#333333")
    else:
        ax1.annotate(txt, xy=xy, xytext=xytext, fontsize=8.3, color="#333333",
                     arrowprops=dict(arrowstyle="-", lw=0.7, color="#777777"))
ax1.axvline(.5745, color="#616161", ls="--", lw=1.0)
ax1.axvline(.6273, color="#9e9e9e", ls=":", lw=1.2)
ax1.axhline(.7345, color="#616161", ls="--", lw=1.0)
ax1.text(.6258, 0.7016, "copy .6273", fontsize=7.8, color="#616161", va="bottom", ha="right")
ax1.text(.5728, 0.7016, "anchor .5745", fontsize=7.8, color="#616161", va="bottom", ha="right")
ax1.text(.4560, 0.7352, "persist/anchor cos .7345", fontsize=7.8, color="#616161")
ax1.text(.4465, 0.7185, "空心圆 = 43d cnp 家族（cn10 / cp05 / cnp）\nR² .5738–.5758，cos .7244–.7276",
         fontsize=7.8, color="#8c564b", va="top")
ax1.set_xlim(0.445, 0.645)
ax1.set_ylim(0.700, 0.760)
ax1.set_xlabel("旧记分牌 pooled vmean R²（lag4，per-dim affine 标定）")
ax1.set_ylabel("token 级 cos（lag4 all8）")
ax1.set_title("(A) 两币种冲突（lag4，Stage 43 系列）", fontsize=11.2)
ax1.grid(alpha=0.25)

steps = [1, 2, 4]
curves = [
    ("copy", [r2_train("copy", L) for L in LAGS], "#9e9e9e", ":"),
    ("anchor", [r2_train("anchor", L) for L in LAGS], "#616161", "--"),
    ("ridge", [r2_train("ridge", L) for L in LAGS], "#111111", "-."),
    ("#78 orig（纯单步，无 FT）", [.9244, .6928, .4526], "#8c564b", "-"),
    ("ss4（4 步 cos FT）", [r2_train("ss4", L) for L in LAGS], "#ff7f0e", "-"),
    ("e_bridge（4 步 bridge FT）", [r2_train("e_bridge", L) for L in LAGS], "#d62728", "-"),
]
for nm, ys, col, ls in curves:
    ax2.plot(steps, ys, marker="o", ls=ls, color=col, lw=1.9, ms=5.5, label=nm)
ax2.text(4.09, r2_train("copy", "4") + 0.004, f"{r2_train('copy','4'):.4f}", fontsize=8.4, color="#616161")
ax2.text(4.09, r2_train("e_bridge", "4") + 0.004, f"{r2_train('e_bridge','4'):.4f}", fontsize=8.4, color="#d62728")
ax2.text(4.09, r2_train("anchor", "4") - 0.020, "anchor .5758\nridge  .5760", fontsize=7.8, color="#333333", va="top")
ax2.text(4.09, r2_train("ss4", "4") - 0.004, f"{r2_train('ss4','4'):.4f}", fontsize=8.4, color="#ff7f0e")
ax2.text(4.09, 0.4526 - 0.004, "0.4526", fontsize=8.4, color="#8c564b")
ax2.set_xticks(steps)
ax2.set_xticklabels(["step 1\n(lag1)", "rollout 2\n(lag2)", "rollout 4\n(lag4)"])
ax2.set_xlim(0.8, 4.62)
ax2.set_ylim(0.40, 0.96)
ax2.set_ylabel("pooled vmean R²（small，train_pd）")
ax2.set_title("(B) 多步展开：纯单步 → 4 步退化；多步训练才救得回来", fontsize=11.2)
ax2.grid(axis="y", alpha=0.25)
ax2.legend(fontsize=8.0, loc="lower left", frameon=True, framealpha=0.92, edgecolor="none", ncol=1)
fig.tight_layout(w_pad=2.2)
fig.savefig(OUT / "fig2_two_currencies_rollout.png", dpi=200)
plt.close(fig)

# ====================================================================== fig 3
S52 = R52["small"]
order1 = sorted([m for m in SMALL_METHODS if S52["1"].get(m)], key=lambda m: -S52["1"][m]["r2"])
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0, 0.95]})

x = np.arange(len(order1))
cb = np.array([S52["1"][m]["c_b"] for m in order1])
cw = np.array([S52["1"][m]["c_w"] for m in order1])
ax1.bar(x, cb, color="#9ecae1", edgecolor="#4c72b0", lw=0.6, label="C_between（认出视频）")
ax1.bar(x, cw, bottom=cb, color="#d62728", lw=0.6, label="C_within（预测变化）")
wb = S52["1"]["_sst"]["w_between"]
ax1.axhline(wb, color="#111111", ls="--", lw=1.1)
for i, m in enumerate(order1):
    ax1.text(i, cb[i] + cw[i] + 0.008, f"+{cw[i]:.4f}", ha="center", fontsize=7.4, color="#a50f15")
ax1.set_xticks(x)
ax1.set_xticklabels(order1, rotation=32, ha="right", fontsize=8.6)
ax1.set_ylim(0, 1.30)
ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_ylabel("R² 的份额（lag1，small，train_pd）")
ax1.set_title("(A) lag1：R² 的 94–98% 是 between；within 余额很小", fontsize=11.0)
ax1.grid(axis="y", alpha=0.25)
h1, l1 = ax1.get_legend_handles_labels()
h1.append(Line2D([0], [0], color="#111111", ls="--", lw=1.1))
l1.append(f"恒等上限 w_between = {wb:.4f}（只猜该视频均值）")
ax1.legend(h1, l1, fontsize=7.4, loc="upper left", bbox_to_anchor=(0.0, 1.005), ncol=1,
           frameon=False, handlelength=1.4, labelspacing=0.3)

cols_b = {"1": "#4c72b0", "2": "#dd8452", "4": "#55a868"}
wbar = 0.27
for j, L in enumerate(LAGS):
    vals = [S52[L][m]["r2_w"] for m in order1]
    ax2.bar(x + (j - 1) * wbar, vals, width=wbar, color=cols_b[L], label=LAGLAB[L])
ax2.axhline(0, color="k", lw=0.9)
ax2.set_xticks(x)
ax2.set_xticklabels(order1, rotation=32, ha="right", fontsize=8.6)
ax2.set_ylim(-1.82, 1.36)
ax2.set_ylabel("R²_within（同视频内中心化后）")
ax2.set_title("(B) lag2 / lag4：所有方法 R²_within 全为负", fontsize=11.0)
ax2.legend(fontsize=7.4, loc="upper right", frameon=False, ncol=3, columnspacing=0.9, handlelength=1.3)
ax2.grid(axis="y", alpha=0.25)
ax2.text(0.02, 0.905, "最不坏（最不负）：lag2 ridge −.5108；lag4 ridge −.9034（copy −1.0425、e_bridge −1.6069）",
         transform=ax2.transAxes, fontsize=7.4, va="top", color="#333333")
ax2.text(0.02, 0.850, "lag1 层：ridge +.5763 最高、copy +.2177、persist +.1439",
         transform=ax2.transAxes, fontsize=7.4, va="top", color="#2b4a6f")

q = [1, 2, 3, 4]
strat = R52["strata"]["1"]["methods"]
for m, col, ls in [("copy", "#9e9e9e", "-"), ("anchor", "#616161", "--"), ("ridge", "#111111", "-."),
                   ("e_bridge", "#d62728", "-")]:
    ys = strat[m]["chg_q"]
    ax3.plot(q, ys, marker="o", color=col, ls=ls, lw=1.9, ms=5.5, label=m)
ax3.text(4.06, strat["e_bridge"]["chg_q"][3] + 0.004, f"{strat['e_bridge']['chg_q'][3]:.3f}", fontsize=8, color="#d62728")
ax3.text(4.06, strat["copy"]["chg_q"][3] - 0.006, f"{strat['copy']['chg_q'][3]:.3f}", fontsize=8, color="#9e9e9e")
ax3.set_xticks(q)
ax3.set_xticklabels(["Q1 低", "Q2", "Q3", "Q4 高"])
ax3.set_xlim(0.85, 4.55)
ax3.set_ylim(0.55, 1.16)
ax3.set_xlabel("实现变化量 chg 四分位（lag1，small）")
ax3.set_ylabel("层内 R²（层内均值中心化）")
ax3.set_title("(C) 难度分层：越难 R² 越低，误差越集中", fontsize=11.0)
ax3.legend(fontsize=8.0, loc="lower left", frameon=False)
ax3.grid(axis="y", alpha=0.25)
sh = strat["copy"]["chg_sse_share"]
ax3.text(0.02, 0.975, "copy 的 SSE 份额：Q1 %.3f / Q2 %.3f / Q3 %.3f / Q4 %.3f" % tuple(sh),
         transform=ax3.transAxes, fontsize=7.6, va="top", color="#333333")
fig.tight_layout()
fig.savefig(OUT / "fig3_between_within.png", dpi=200)
plt.close(fig)

print("saved:", *[p.name for p in sorted(OUT.glob("fig*.png"))])