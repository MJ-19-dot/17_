# -*- coding: utf-8 -*-
"""《八仙！》影评分析可视化：情感分布 / 主题分布 / 好差评词云 / 主题关键词"""
import os
import re
import pandas as pd
import numpy as np
import jieba
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from wordcloud import WordCloud

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(os.path.join(OUT, "八仙影评_情感分析.csv"), encoding="utf-8-sig")
tp = pd.read_csv(os.path.join(OUT, "八仙影评_主题分析.csv"), encoding="utf-8-sig")
tw = pd.read_csv(os.path.join(OUT, "八仙影评_主题词表.csv"), encoding="utf-8-sig")
df["命中正向词"] = df["命中正向词"].fillna("").astype(str)
df["命中负向词"] = df["命中负向词"].fillna("").astype(str)
for c in ["清洗后文本", "情感倾向"]:
    df[c] = df[c].astype(str)

POS_C, NEG_C, NEU_C = "#2E86AB", "#C0392B", "#B8B8B8"
names = ["叙事与剧本", "杨戬与人物话题", "横向对比与口碑", "神话母题与救赎", "国漫与本土文化表达"]
short = ["叙事剧本", "杨戬人物", "横评口碑", "神话救赎", "国漫文化"]

# ---------- 1. 情感分布（环形 + 条带） ----------
vc = df["情感倾向"].value_counts().reindex(["正面", "中性", "负面"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6), dpi=220,
                             gridspec_kw={"width_ratios": [1, 1.15]})
wedges, txts, autos = a1.pie(vc.values, labels=[f"{k}\n{v} 条" for k, v in vc.items()],
                             colors=[POS_C, NEU_C, NEG_C], autopct="%1.1f%%", startangle=95,
                             pctdistance=0.79, labeldistance=1.12,
                             wedgeprops=dict(width=0.42, edgecolor="white"),
                             textprops=dict(fontsize=11))
for t in autos:
    t.set_fontsize(10.5); t.set_color("white"); t.set_fontweight("bold")
a1.set_title("情感倾向分布（n=522）", fontsize=14, fontweight="bold", pad=14)

# 各主题内部情感构成（百分比堆叠）
ct0 = pd.crosstab(tp["主题名称"], tp["情感倾向"]).reindex(names).fillna(0)[::-1]
pct = ct0.div(ct0.sum(axis=1), axis=0) * 100
left = np.zeros(len(names))
for sent, c in [("正面", POS_C), ("中性", NEU_C), ("负面", NEG_C)]:
    v = pct[sent].values
    a2.barh(short[::-1], v, left=left, color=c, label=sent, edgecolor="white", height=0.6)
    for i, (x, w) in enumerate(zip(left, v)):
        if w >= 8:
            a2.text(x + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")
    left += v
a2.set_xlim(0, 100)
a2.set_xlabel("主题内部占比（%）", fontsize=10)
a2.set_title("各主题内部的情感构成", fontsize=12.5, pad=12)
a2.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=9.5)
a2.spines[["top", "right"]].set_visible(False)
a2.tick_params(axis="y", labelsize=9.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_情感分布.png"), bbox_inches="tight")
plt.close()

# ---------- 2. 主题分布（总量 + 情感构成） ----------
cnt = tp["主题名称"].value_counts().reindex(names)
ct = pd.crosstab(tp["主题名称"], tp["情感倾向"]).reindex(names).fillna(0)
share = (cnt / cnt.sum() * 100)

fig, ax = plt.subplots(figsize=(11, 6.2), dpi=220)
left = np.zeros(len(names))
colors = {"正面": POS_C, "中性": NEU_C, "负面": NEG_C}
for sent in ["正面", "中性", "负面"]:
    vals = ct[sent].values
    ax.barh(names, vals, left=left, color=colors[sent], label=sent, edgecolor="white", height=0.62)
    left += vals
for i, (n, total) in enumerate(zip(names, cnt.values)):
    ax.text(total + 3, i, f"{total} 条 ({share[n]:.1f}%)", va="center", fontsize=10, color="#333")
ax.set_xlabel("评论条数", fontsize=11)
ax.set_title("五大主题规模与情感构成", fontsize=15, fontweight="bold", pad=12)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", ls=":", alpha=0.4)
ax.set_xlim(0, max(cnt.values) * 1.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_主题分布.png"), bbox_inches="tight")
plt.close()

# ---------- 3. 好评 / 差评 词云对比 ----------
STOP = set("""的 了 在 是 我 有 和 就 不 人 都 一 上 也 很 到 说 要 去 你 会 着 没有
这 那 什么 怎么 因为 所以 但是 而且 还是 只是 可以 觉得 一点 有点 一下 他们 我们
你们 它 他 她 把 被 让 给 从 对 为 以 而 则 又 再 啊 呢 吧 啦 呀 哦 哈 过 得 地
个 部 篇 种 样 时候 真 真的 太 挺 蛮 比较 非常 确实 其实 反正 居然 竟然 简直 似乎
看 看到 看完 片子 影片 电影 作品 就是 不是 完全 这么 那么 这种 那种 还有 一样 一直
一定 一般 好像 估计 整个 全部 所有 其中 之后 之前 当时 现在 后来 然后 于是 知道
为了 不能 最后 很多 不少 一些 所谓 除了 甚至 反而 一部 这部 本片 只能 想要 两个
本来 表达 到底 天上 已经 出来 为什么 自己 那个 其他 看看 应该 感觉 好多 半小时 小时
一个 一是 二是 全是 真是 看来 说到 起来 里面 东西 方式 时候 时候 成了 成为 部分 几个
""".split())
_sw = os.path.join(OUT, ".资产", "cn_stopwords.txt")
if os.path.exists(_sw):
    STOP |= {w.strip() for w in open(_sw, encoding="utf-8").read().split() if w.strip()}
for w in ["八仙", "八仙过海", "钟离权", "汉钟离", "何仙姑", "吕洞宾", "杨戬", "哪吒",
          "国产动画", "国漫", "卖腐", "麦麸", "双男主", "人物弧光", "瞒天过海"]:
    jieba.add_word(w, freq=100000)


def freq_of(texts):
    c = Counter()
    for t in texts:
        c.update([w for w in jieba.lcut(str(t)) if len(w) >= 2 and w not in STOP and not w.isdigit()])
    return c


posf = freq_of(df[df["情感倾向"] == "正面"]["清洗后文本"])
negf = freq_of(df[df["情感倾向"] == "负面"]["清洗后文本"])

fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), dpi=200)
for ax, freq, cmap, title in [(axes[0], posf, "GnBu", "好评（n=%d）高频词" % (df["情感倾向"] == "正面").sum()),
                              (axes[1], negf, "OrRd", "差评（n=%d）高频词" % (df["情感倾向"] == "负面").sum())]:
    wc = WordCloud(font_path=FONT, width=900, height=760, background_color="white",
                   max_words=110, colormap=cmap, collocations=False,
                   prefer_horizontal=0.9, min_font_size=9, margin=3).generate_from_frequencies(freq)
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_好评差评词云对比.png"), bbox_inches="tight")
plt.close()

# ---------- 4. 主题关键词面板 ----------
fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), dpi=200)
palette = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]
for i, name in enumerate(names):
    sub = tw[tw["主题名称"] == name].head(8).iloc[::-1]
    ax = axes[i]
    ax.barh(sub["关键词"], sub["权重"], color=palette[i], alpha=0.88, edgecolor="white")
    ax.set_title(name, fontsize=11.5, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", ls=":", alpha=0.35)
plt.suptitle("五个主题的 Top8 关键词（NMF 权重）", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_主题关键词.png"), bbox_inches="tight")
plt.close()

print("已输出 4 张图：情感分布 / 主题分布 / 好评差评词云对比 / 主题关键词")
print("好评高频词 Top10:", posf.most_common(10))
print("差评高频词 Top10:", negf.most_common(10))
