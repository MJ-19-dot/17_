# -*- coding: utf-8 -*-
"""
《八仙！》豆瓣影评：清洗 -> 中文分词 -> 词频统计 -> 柱状图 + 词云
用法：python3 影评分析_分词词频词云.py
"""
import os
import re
import pandas as pd
import jieba
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from wordcloud import WordCloud

SRC = "/home/user/.doubao/agent_mode/workspace/.sessions/38456862219924738/attachments/baxian.xlsx"
OUT = os.path.dirname(os.path.abspath(__file__))

# 中文字体
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 读取 ----------
df = pd.read_excel(SRC, sheet_name="八仙")
raw_rows = len(df)
df["short"] = df["short"].fillna("").astype(str).str.strip()
df = df[~df["short"].isin(["", "nan", "None"])].copy()

# ---------- 2. 清洗 ----------
def clean(t: str) -> str:
    t = re.sub(r"https?://\S+|www\.\S+", "", t)          # 链接
    t = re.sub(r"@\S+", "", t)                            # @某人
    t = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", t)  # emoji
    t = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", t)      # 只保留中英文数字
    t = re.sub(r"\s+", " ", t)
    return t.strip()

df["clean_text"] = df["short"].map(clean)
df = df[df["clean_text"].str.len() >= 4].copy()          # 剔掉「哎」「2分」这种无效短句

# ---------- 3. 去重 ----------
before = len(df)
df = df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
dup_removed = before - len(df)
df["len"] = df["clean_text"].str.len()
df["comment-time"] = df["comment-time"].fillna("").astype(str)
df["comment-location"] = df["comment-location"].fillna("").astype(str)

# 导出清洗后明细
df[["short", "clean_text", "comment-time", "comment-location", "len"]].rename(
    columns={"short": "原始评论", "clean_text": "清洗后文本",
             "comment-time": "评论时间", "comment-location": "地区", "len": "字数"}
).to_csv(os.path.join(OUT, "八仙影评_清洗后明细.csv"), index=False, encoding="utf-8-sig")

# ---------- 4. 分词 ----------
CUSTOM = ["八仙", "八仙过海", "八仙！", "铁拐李", "汉钟离", "张果老", "吕洞宾",
          "何仙姑", "蓝采和", "韩湘子", "曹国舅", "杨戬", "哪吒", "二郎神", "钟离权",
          "国漫", "国产动画", "动画电影", "建模", "画风", "画面", "特效", "配乐",
          "剧情", "台词", "剪辑", "镜头", "节奏", "改编", "神话", "道教", "东方梦工厂"]
for w in CUSTOM:
    jieba.add_word(w, freq=10000)

STOP = set("""
的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有
这 那 这个 那个 这些 那些 自己 些 什么 怎么 为什么 因为 所以 如果 虽然 但是
而且 或者 以及 还是 只是 已经 可以 可能 应该 需要 觉得 感觉 一点 有点 一下
他们 我们 你们 它 他 她 之 与 其 把 被 让 给 从 对 为 以 于 而 则 即 便 又 再
啊 呢 吧 啦 呀 哦 哈 呗 嘛 么 嗯 呃 哇 着 过 得 地 个 部 篇 种 样 时候 这里 那里
真 真的 太 挺 蛮 比较 非常 特别 十分 确实 其实 反正 居然 竟然 简直 居然 似乎
看 看着 看到 看完 看过 片子 影片 电影 作品 内容 东西 方面 问题 部分 地方 时候
就是 不是 完全 这么 那么 这种 那种 还有 只是 还是 一样 一次 一直 一定 一般
好像 似乎 估计 整个 全部 所有 其中 之后 之前 当时 现在 后来 然后 于是 因为 所以
知道 为了 不能 可以 最后 感觉 觉得 真的 很多 不少 一些 所谓 除了 甚至 反而
""".split())

# 叠加标准中文停用词表（如存在）
_sw = os.path.join(OUT, ".资产", "cn_stopwords.txt")
if os.path.exists(_sw):
    STOP |= {w.strip() for w in open(_sw, encoding="utf-8").read().split() if w.strip()}
# 影评语料里的高频虚词 / 无信息量词
STOP |= set("""一部 这部 本片 片子 影片 电影 真的 感觉 觉得 以为 成为 一种 而是 只有
想要 不断 当然 真是 起来 这样 出来 各种 每个 之间 前面 后面 结果 一切
这次 那次 此时 其他 另外 而且 不过 于是 因此 其实 确实 实在 简直 居然
竟然 甚至 反而 无论 不管 虽然 只是 还是 或者 以及 没 有 都 很 太 更 最
属于 体现 只能 基本 最大 几个 本来 到底 越来越 依然 依旧 一起 整个 大家 个人
期待 希望 重要 直接 最大 唯一 一定 意义 意思 名字 世界 时代 现在 现实 当代
这是 到底 尤其 最终 完全 一段 两个 三个 小时 时候 小时 应该 可能 也许 似乎 简直
""".split())

words_all = []
sent_count = 0
for text in df["clean_text"]:
    for w in jieba.lcut(text):
        w = w.strip()
        if len(w) < 2:            # 单字丢掉（多为虚词/噪音）
            continue
        if w in STOP:
            continue
        if w.isdigit():           # 纯数字（评分数字）
            continue
        words_all.append(w)

freq = Counter(words_all)
freq_df = pd.DataFrame(freq.most_common(300), columns=["词语", "频次"])
freq_df["占比(%)"] = (freq_df["频次"] / len(words_all) * 100).round(2)
freq_df.to_csv(os.path.join(OUT, "八仙影评_词频表.csv"), index=False, encoding="utf-8-sig")

# ---------- 5. 高频词柱状图 ----------
top = freq_df.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 7), dpi=200)
colors = plt.cm.YlGnBu([(i / len(top)) * 0.65 + 0.3 for i in range(len(top))])
ax.barh(top["词语"], top["频次"], color=colors, edgecolor="#2b5c8a", linewidth=0.6)
for y, v in enumerate(top["频次"]):
    ax.text(v + max(top["频次"]) * 0.01, y, str(v), va="center", fontsize=9, color="#333")
ax.set_xlabel("出现次数", fontsize=11)
ax.set_title("《八仙！》豆瓣影评 高频词 Top20", fontsize=15, pad=12, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", linestyle=":", alpha=0.4)
ax.set_xlim(0, max(top["频次"]) * 1.12)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_高频词Top20.png"), bbox_inches="tight")
plt.close()

# ---------- 6. 词云 ----------
wc = WordCloud(
    font_path=FONT_PATH,
    width=1800, height=1100,
    background_color="white",
    max_words=160,
    colormap="viridis",
    prefer_horizontal=0.92,
    collocations=False,
    min_font_size=11,
    margin=4,
).generate_from_frequencies(freq)

fig, ax = plt.subplots(figsize=(12, 7.4), dpi=200)
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
plt.tight_layout(pad=0)
plt.savefig(os.path.join(OUT, "八仙影评_词云.png"), bbox_inches="tight", pad_inches=0.1)
plt.close()

# ---------- 7. 统计输出 ----------
print(f"原始行数: {raw_rows}")
print(f"有效评论(去空/去噪音): {before}")
print(f"去重删除: {dup_removed}  ->  最终唯一评论: {len(df)}")
print(f"总字数: {df['len'].sum()}  平均: {df['len'].mean():.1f}  最长: {df['len'].max()}")
print(f"分词总数: {len(words_all)}  去重词数: {len(freq)}")
print("\nTop30:")
print(freq_df.head(30).to_string(index=False))
