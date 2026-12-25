# -*- coding: utf-8 -*-
"""《八仙！》影评主题分析：TF-IDF + NMF（k=5）"""
import os
import pandas as pd
import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

OUT = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(OUT, "八仙影评_情感分析.csv"), encoding="utf-8-sig")

STOP = set("""的 了 在 是 我 有 和 就 不 人 都 一 上 也 很 到 说 要 去 你 会 着 没有 这 那
这个 那个 什么 怎么 因为 所以 但是 而且 还是 只是 可以 觉得 一点 有点 一下 他们
我们 你们 它 他 她 把 被 让 给 从 对 为 以 而 则 又 再 啊 呢 吧 啦 呀 哦 哈 过
得 地 个 部 篇 种 样 时候 真 真的 太 挺 蛮 比较 非常 确实 其实 反正 居然 竟然
简直 似乎 看 看到 看完 片子 影片 电影 作品 就是 不是 完全 这么 那么 这种 那种
还有 一样 一直 一定 一般 好像 估计 整个 全部 所有 其中 之后 之前 当时 现在
后来 然后 于是 知道 为了 不能 最后 很多 不少 一些 所谓 除了 甚至 反而 一部
这部 本片 只能 想要 两个 本来 表达 到底 天上 没有 已经 出来 为什么 自己 那个
其他 看看 应该""".split())
_sw = os.path.join(OUT, ".资产", "cn_stopwords.txt")
if os.path.exists(_sw):
    STOP |= {w.strip() for w in open(_sw, encoding="utf-8").read().split() if w.strip()}

for w in ["八仙", "八仙过海", "钟离权", "汉钟离", "何仙姑", "吕洞宾", "杨戬", "哪吒",
          "国产动画", "国漫", "卖腐", "麦麸", "双男主", "群像", "人物弧光", "工具人",
          "缝合怪", "瞒天过海", "赛博", "浪浪山", "澳门新葡京"]:
    jieba.add_word(w, freq=100000)

texts = [" ".join(w for w in jieba.lcut(str(t)) if len(w) >= 2 and w not in STOP)
         for t in df["清洗后文本"]]

vec = TfidfVectorizer(token_pattern=r"[^\s]+", min_df=3, max_df=0.5, sublinear_tf=True)
X = vec.fit_transform(texts)
feats = np.array(vec.get_feature_names_out())

K = 5
nmf = NMF(n_components=K, random_state=42, init="nndsvda", max_iter=400,
          beta_loss="kullback-leibler", solver="mu")
W = nmf.fit_transform(X)
H = nmf.components_

NAMES = {}


DROP_DISPLAY = set("一个 小时 好多 感觉 形象 出现 一些 意思 起来 一段 成为 真是 前面 到底 方式 时候 东西".split())
topic_words = {}
for k in range(K):
    words = [feats[i] for i in np.argsort(H[k])[::-1] if feats[i] not in DROP_DISPLAY][:15]
    topic_words[k + 1] = [(w, round(float(H[k][list(feats).index(w)]), 3)) for w in words]

# 按锚点词给主题命名（NMF 的编号会随初始化漂移，不能写死）
ANCHORS = {
    "杨戬与人物话题": ["杨戬", "二郎神", "猴哥", "大圣", "孙悟空", "妈妈", "密码", "反派"],
    "横向对比与口碑": ["哪吒", "浪浪山", "建模", "烂片", "好看", "难看", "动漫", "配音"],
    "神话母题与救赎": ["苍生", "拯救", "吕洞宾", "钟离权", "无心", "何仙姑", "救赎"],
    "国漫与本土文化表达": ["国漫", "中国", "神话", "传统", "国产动画", "文化", "八仙过海"],
}
for k in range(K):
    words = [w for w, _ in topic_words[k + 1]]
    best, score = None, 0
    for name, anc in ANCHORS.items():
        sc = sum(1 for a in anc if a in words)
        if sc > score:
            best, score = name, sc
    NAMES[k + 1] = best if score >= 3 else "叙事与剧本"
# 若出现重名，保留锚点命中最多的那个，其余退回「叙事与剧本」
seen = {}
for k in range(K):
    n = NAMES[k + 1]
    seen.setdefault(n, []).append(k + 1)
for n, ks in seen.items():
    if len(ks) > 1:
        for k in ks[1:]:
            NAMES[k] = "叙事与剧本"

print("=== 主题关键词 ===")
for k in range(K):
    print(f"T{k+1} {NAMES[k+1]}: " + " ".join(w for w, _ in topic_words[k + 1]))

df["主主题"] = W.argmax(axis=1) + 1
df["主题名称"] = df["主主题"].map(NAMES)
df["主题概率"] = W.max(axis=1).round(3)

print("\n=== 主题占比 ===")
share = df["主主题"].value_counts(normalize=True).sort_index()
for k, v in share.items():
    print(f"T{k} {NAMES[int(k)]}: {v*100:.1f}%  ({int((df['主主题']==k).sum())} 条)")

print("\n=== 主题 × 情感倾向 ===")
print(pd.crosstab([df["主主题"], df["主题名称"]], df["情感倾向"]).to_string())

rows = []
for k in range(K):
    for rank, (w, wt) in enumerate(topic_words[k + 1], 1):
        rows.append(dict(主题编号=k + 1, 主题名称=NAMES[k + 1], 排名=rank, 关键词=w, 权重=wt))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "八仙影评_主题词表.csv"), index=False, encoding="utf-8-sig")

df[["清洗后文本", "评论时间", "地区", "字数", "情感倾向", "情感得分",
    "主主题", "主题名称", "主题概率"]].to_csv(
    os.path.join(OUT, "八仙影评_主题分析.csv"), index=False, encoding="utf-8-sig")

np.save(os.path.join(OUT, ".资产", "doc_topic.npy"), W)
print("\n已输出：八仙影评_主题词表.csv / 八仙影评_主题分析.csv")
