# -*- coding: utf-8 -*-
"""《八仙！》影评知识图谱：实体抽取 → Neo4j CSV + Cypher 导入脚本 + 图谱概览图"""
import os
import re
import pandas as pd
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import networkx as nx

OUT = os.path.dirname(os.path.abspath(__file__))
NEO = os.path.join(OUT, "neo4j")
os.makedirs(NEO, exist_ok=True)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(os.path.join(OUT, "八仙影评_情感分析.csv"), encoding="utf-8-sig")
tp = pd.read_csv(os.path.join(OUT, "八仙影评_主题分析.csv"), encoding="utf-8-sig")
df = pd.concat([df, tp[["主主题", "主题名称"]]], axis=1)
for c in ["清洗后文本", "评论时间", "地区", "命中正向词", "命中负向词", "主题名称"]:
    df[c] = df[c].fillna("").astype(str)
df["评论时间"] = df["评论时间"].str.replace(r"\s+", " ", regex=True)

CHARACTERS = {
    "杨戬": ["杨戬", "二郎神", "三只眼", "三眼"],
    "吕洞宾": ["吕洞宾"],
    "钟离权": ["钟离权", "汉钟离", "钟离权", "钟离"],
    "何仙姑": ["何仙姑"],
    "铁拐李": ["铁拐李"],
    "张果老": ["张果老"],
    "蓝采和": ["蓝采和"],
    "韩湘子": ["韩湘子"],
    "曹国舅": ["曹国舅"],
    "孙悟空": ["孙悟空", "大圣", "猴哥", "猴子"],
    "哪吒": ["哪吒"],
    "东华帝君": ["东华帝君", "东华"],
    "玉帝": ["玉帝"],
}
ASPECTS = {
    "剧情叙事": ["故事", "剧情", "剧本", "叙事", "逻辑", "反转", "节奏", "结构", "铺垫", "主线", "结尾"],
    "人物塑造": ["人物", "角色", "人设", "塑造", "群像", "弧光", "主角", "配角", "工具人"],
    "画面建模": ["画面", "建模", "美术", "场景", "特效", "视觉", "分镜", "镜头", "画风", "质感", "色调"],
    "音乐配音": ["配乐", "配音", "音乐", "音效", "BGM", "声音"],
    "台词表演": ["台词", "表演", "演出", "口音", "方言"],
    "卖腐CP": ["卖腐", "麦麸", "CP", "cp", "双男主", "gay", "耽美", "南通"],
    "文化表达": ["文化", "传统", "神话", "国漫", "国产动画", "中国", "改编", "道教", "价值观", "内核", "解构"],
    "主题表达": ["苍生", "拯救", "凡人", "救赎", "宿命", "阶级", "人民", "大义", "小人物"],
}


def match_counts(text, mapping):
    out = {}
    for name, kws in mapping.items():
        c = sum(len(re.findall(k, text)) for k in kws)
        if c > 0:
            out[name] = c
    return out


# ---------- 节点 ----------
reviews = []
for i, r in df.iterrows():
    reviews.append(dict(id=f"r{int(i):04d}", text=r["清洗后文本"], time=r["评论时间"],
                        location=r["地区"], length=int(r["字数"]),
                        sentiment=r["情感倾向"], score=float(r["情感得分"]),
                        topic=r["主题名称"], hits_pos=r["命中正向词"], hits_neg=r["命中负向词"]))
pd.DataFrame(reviews).to_csv(os.path.join(NEO, "nodes_reviews.csv"), index=False, encoding="utf-8")

chars = pd.DataFrame([{"id": f"c{i:03d}", "name": n, "type": "角色"} for i, n in enumerate(CHARACTERS, 1)])
chars.to_csv(os.path.join(NEO, "nodes_characters.csv"), index=False, encoding="utf-8")

asp = pd.DataFrame([{"id": f"a{i:03d}", "name": n, "type": "评价维度"} for i, n in enumerate(ASPECTS, 1)])
asp.to_csv(os.path.join(NEO, "nodes_aspects.csv"), index=False, encoding="utf-8")

topics = df["主题名称"].value_counts().reset_index()
topics.columns = ["name", "doc_count"]
topics.insert(0, "id", [f"t{i:02d}" for i in range(1, len(topics) + 1)])
topics.to_csv(os.path.join(NEO, "nodes_topics.csv"), index=False, encoding="utf-8")

sents = pd.DataFrame([{"id": "s1", "name": "正面"}, {"id": "s2", "name": "中性"}, {"id": "s3", "name": "负面"}])
sents.to_csv(os.path.join(NEO, "nodes_sentiments.csv"), index=False, encoding="utf-8")

# ---------- 关系 ----------
c2id = dict(zip(chars["name"], chars["id"]))
a2id = dict(zip(asp["name"], asp["id"]))
t2id = dict(zip(topics["name"], topics["id"]))
s2id = {"正面": "s1", "中性": "s2", "负面": "s3"}

r_char, r_asp, r_topic, r_sent = [], [], [], []
for row in reviews:
    rid, text = row["id"], row["text"]
    for name, c in match_counts(text, CHARACTERS).items():
        r_char.append(dict(review_id=rid, char_id=c2id[name], char_name=name, count=c))
    for name, c in match_counts(text, ASPECTS).items():
        r_asp.append(dict(review_id=rid, aspect_id=a2id[name], aspect_name=name, count=c))
    r_topic.append(dict(review_id=rid, topic_id=t2id[row["topic"]], topic_name=row["topic"]))
    r_sent.append(dict(review_id=rid, sentiment_id=s2id[row["sentiment"]], sentiment=row["sentiment"]))

pd.DataFrame(r_char).to_csv(os.path.join(NEO, "rels_review_character.csv"), index=False, encoding="utf-8")
pd.DataFrame(r_asp).to_csv(os.path.join(NEO, "rels_review_aspect.csv"), index=False, encoding="utf-8")
pd.DataFrame(r_topic).to_csv(os.path.join(NEO, "rels_review_topic.csv"), index=False, encoding="utf-8")
pd.DataFrame(r_sent).to_csv(os.path.join(NEO, "rels_review_sentiment.csv"), index=False, encoding="utf-8")

# ---------- 导入脚本 ----------
cypher = """// 《八仙！》影评知识图谱 —— Neo4j 导入脚本
// 1) 把 neo4j 目录下所有 csv 复制到 Neo4j 的 import 目录
// 2) 在 Neo4j Browser 里逐段执行

// ---- 约束（只需建一次）----
CREATE CONSTRAINT review_id IF NOT EXISTS FOR (r:Review) REQUIRE r.id IS UNIQUE;
CREATE CONSTRAINT char_id IF NOT EXISTS FOR (c:Character) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT aspect_id IF NOT EXISTS FOR (a:Aspect) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT topic_id IF NOT EXISTS FOR (t:Topic) REQUIRE t.id IS UNIQUE;
CREATE CONSTRAINT sent_id IF NOT EXISTS FOR (s:Sentiment) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT movie_name IF NOT EXISTS FOR (m:Movie) REQUIRE m.name IS UNIQUE;

// ---- 电影节点 ----
MERGE (m:Movie {name: '八仙！'})
SET m.douban_id = '36882191', m.year = '2026', m.platform = '豆瓣';

// ---- 主题节点 + 电影→主题 ----
LOAD CSV WITH HEADERS FROM 'file:///nodes_topics.csv' AS row
MERGE (t:Topic {id: row.id}) SET t.name = row.name, t.doc_count = toInteger(row.doc_count);

MATCH (m:Movie {name: '八仙！'})
MATCH (t:Topic)
MERGE (m)-[:HAS_TOPIC]->(t);

// ---- 情感节点 ----
LOAD CSV WITH HEADERS FROM 'file:///nodes_sentiments.csv' AS row
MERGE (s:Sentiment {id: row.id}) SET s.name = row.name;

// ---- 角色 / 维度节点 ----
LOAD CSV WITH HEADERS FROM 'file:///nodes_characters.csv' AS row
MERGE (c:Character {id: row.id}) SET c.name = row.name, c.type = row.type;

LOAD CSV WITH HEADERS FROM 'file:///nodes_aspects.csv' AS row
MERGE (a:Aspect {id: row.id}) SET a.name = row.name, a.type = row.type;

// ---- 评论节点 ----
LOAD CSV WITH HEADERS FROM 'file:///nodes_reviews.csv' AS row
MERGE (r:Review {id: row.id})
SET r.text = row.text, r.time = row.time, r.location = row.location,
    r.length = toInteger(row.length), r.sentiment = row.sentiment,
    r.score = toFloat(row.score), r.topic = row.topic;

// 电影 → 评论
MATCH (m:Movie {name: '八仙！'}), (r:Review)
MERGE (m)-[:HAS_REVIEW]->(r);

// 评论 → 主题
LOAD CSV WITH HEADERS FROM 'file:///rels_review_topic.csv' AS row
MATCH (r:Review {id: row.review_id}), (t:Topic {id: row.topic_id})
MERGE (r)-[:BELONGS_TO]->(t);

// 评论 → 情感
LOAD CSV WITH HEADERS FROM 'file:///rels_review_sentiment.csv' AS row
MATCH (r:Review {id: row.review_id}), (s:Sentiment {id: row.sentiment_id})
MERGE (r)-[:HAS_SENTIMENT]->(s);

// 评论 → 角色（带提及次数）
LOAD CSV WITH HEADERS FROM 'file:///rels_review_character.csv' AS row
MATCH (r:Review {id: row.review_id}), (c:Character {id: row.char_id})
MERGE (r)-[e:MENTIONS_CHARACTER]->(c)
SET e.count = toInteger(row.count);

// 评论 → 评价维度
LOAD CSV WITH HEADERS FROM 'file:///rels_review_aspect.csv' AS row
MATCH (r:Review {id: row.review_id}), (a:Aspect {id: row.aspect_id})
MERGE (r)-[e:DISCUSSES_ASPECT]->(a)
SET e.count = toInteger(row.count);

// 角色 → 电影
MATCH (c:Character)
MATCH (m:Movie {name: '八仙！'})
MERGE (c)-[:APPEARS_IN]->(m);
"""
open(os.path.join(NEO, "import.cypher"), "w", encoding="utf-8").write(cypher)

# ---------- 可直接粘贴的小样（前 30 条评论） ----------
demo = ["// 小样：无需 LOAD CSV，直接粘贴即可看到图（前 30 条评论）",
        "MERGE (m:Movie {name:'八仙！'}) SET m.douban_id='36882191'"]
for row in reviews[:30]:
    txt = row["text"][:120].replace("'", "’").replace("\\", "")
    demo.append(f"MERGE (r{row['id']}:Review {{id:'{row['id']}'}}) SET r.text='{txt}', "
                f"r.sentiment='{row['sentiment']}', r.score={row['score']}, r.topic='{row['topic']}' "
                f"MERGE (m)-[:HAS_REVIEW]->(r{row['id']})")
for k, (name, kws) in enumerate(CHARACTERS.items(), 1):
    demo.append(f"MERGE (c{k}:Character {{name:'{name}'}})")
    demo.append(f"MERGE (m)-[:HAS_CHARACTER]->(c{k})")
open(os.path.join(NEO, "小样_可直接粘贴.cypher"), "w", encoding="utf-8").write("\n".join(demo))

print("节点：评论", len(reviews), "角色", len(chars), "维度", len(asp), "主题", len(topics))
print("关系：评论-角色", len(r_char), "评论-维度", len(r_asp))
print("实体命中率：含角色 %.1f%%，含维度 %.1f%%" % (
    100 * len({x['review_id'] for x in r_char}) / len(reviews),
    100 * len({x['review_id'] for x in r_asp}) / len(reviews)))

# ---------- 图谱概览图：角色 ↔ 评价维度 共现网络 ----------
from collections import Counter
pair = Counter()
char_in, asp_in = Counter(), Counter()
rev_c, rev_a = defaultdict(set), defaultdict(set)
for x in r_char:
    rev_c[x["review_id"]].add(x["char_name"])
    char_in[x["char_name"]] += 1
for x in r_asp:
    rev_a[x["review_id"]].add(x["aspect_name"])
    asp_in[x["aspect_name"]] += 1
for rid in rev_c:
    for c in rev_c[rid]:
        for a in rev_a[rid]:
            pair[(c, a)] += 1

MINW = 8
G = nx.Graph()
for c, n in char_in.items():
    if n >= 12:
        G.add_node(c, kind="char", size=500 + n * 14)
for a, n in asp_in.items():
    G.add_node(a, kind="aspect", size=600 + n * 9)
for (c, a), w in pair.items():
    if c in G and a in G and w >= MINW:
        G.add_edge(c, a, weight=w)

COLORS = {"char": "#E9A23B", "aspect": "#3D8DAE"}
# 左右分层：左列角色，右列评价维度（按提及量从上到下排）
chars_plot = sorted([n for n in G if G.nodes[n]["kind"] == "char"], key=lambda n: -char_in[n])
asp_plot = sorted([n for n in G if G.nodes[n]["kind"] == "aspect"], key=lambda n: -asp_in[n])
pos = {}
for i, n in enumerate(chars_plot):
    pos[n] = (0.0, 1 - i / max(1, len(chars_plot) - 1) * 0.92)
for i, n in enumerate(asp_plot):
    pos[n] = (1.0, 0.96 - i / max(1, len(asp_plot) - 1) * 0.92)

fig, ax = plt.subplots(figsize=(13, 9.5), dpi=200)
for (c, a), w in pair.items():
    if c in pos and a in pos and w >= MINW:
        ax.plot([pos[c][0], pos[a][0]], [pos[c][1], pos[a][1]],
                color="#9AA5B1", lw=0.5 + w / 10, alpha=0.35 + min(w, 30) / 60, zorder=1)
for n in chars_plot:
    ax.scatter(*pos[n], s=380 + char_in[n] * 26, c=COLORS["char"], alpha=0.92,
               edgecolors="white", linewidths=1.6, zorder=3)
    ax.text(-0.03, pos[n][1], f"{n}（{char_in[n]}）", ha="right", va="center",
            fontsize=12, fontweight="bold", color="#8A5200")
for n in asp_plot:
    ax.scatter(*pos[n], s=420 + asp_in[n] * 14, c=COLORS["aspect"], alpha=0.92,
               edgecolors="white", linewidths=1.6, zorder=3)
    ax.text(1.08, pos[n][1], f"{n}（{asp_in[n]}）", ha="left", va="center",
            fontsize=12, fontweight="bold", color="#1F4E63")
ax.text(-0.03, 1.06, "角色（括号内为提及该角色的评论数）", ha="left", fontsize=12.5, color="#8A5200")
ax.text(1.08, 1.06, "评价维度（括号内为讨论该维度的评论数）", ha="left", fontsize=12.5, color="#1F4E63")
ax.set_title("《八仙！》影评知识图谱：角色 ↔ 评价维度共现关系\n（连线越粗=同一条评论里一起出现的次数越多，仅画共现≥%d次）" % MINW,
             fontsize=15, fontweight="bold", pad=26)
ax.set_xlim(-0.34, 1.72)
ax.set_ylim(-0.08, 1.12)
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "八仙影评_知识图谱概览.png"), bbox_inches="tight")
plt.close()
print("图谱：节点 %d，边 %d" % (G.number_of_nodes(), G.number_of_edges()))
print("最强共现对：", pair.most_common(8))
print("已输出：neo4j/ 目录（节点表 + 关系表 + import.cypher + 小样）与图谱概览图")
