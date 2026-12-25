# -*- coding: utf-8 -*-
"""《八仙！》影评情感分析 v3：分句 + 词典规则（否定/程度）+ 后段加权"""
import os
import re
import pandas as pd
import jieba

OUT = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(OUT, "八仙影评_清洗后明细.csv"), encoding="utf-8-sig")

POS = set("""
好看 精彩 惊艳 喜欢 推荐 震撼 感动 优秀 出色 满分 神作 惊喜 细腻 完整 扎实 流畅
高级 出彩 有趣 好笑 搞笑 过瘾 真诚 用心 突破 进步 绝了 厉害 深刻 有深度 泪目
破防 上头 值得 不虚此行 美感 好听 燃爆 强大 不错 还行 有诚意 巧妙 漂亮 帅
美的 质感 生动 鲜活 有魅力 吸引力 想象力 成熟 克制 圆满 丰厚 密度 好片 佳作
讨喜 高级感 完成度 巧思 惊叹 酣畅 痛快 舒服 享受 治愈 温暖 有温度 浪漫 大气
恢弘 精致 唯美 余味 意犹未尽 二刷 三刷 值回票价 远超预期 超出预期 优于 天花板
爆款 有意思 好玩 好嗑 精准 亮眼 稳 惊喜感 高级感 好玩儿 好懂 惊喜 出彩
诚意 扎实 挺好 好评 五星 四星 神作 神品 顶端 顶配 上乘 用心 顺滑 流畅
真香 好家伙 燃 爽 妙 绝 赞 亲妈 优质 感同身受 共鸣 有共鸣 认可 好笑
帅气 够酷 够强 戳中 共情 点题 高光 有想法 瑕不掩瑜 惊艳 好活 顶尖 顶级
给力 蛮帅 挺好看 挺燃 挺稳 挺完整 挺好 蛮好 远高于 高于 无拘无束 洒脱
精良 精美 有质感 震撼人心 恰到好处 完成度高 有电影感 有想法 有回味
好多了 更好 更好看 更喜欢 惊喜感
叙事清晰 立得住 生动 鲜活 有血有肉 细节 完成 好看 有趣味 新鲜 新意 有想法
""".split())

NEG = set("""
难看 烂片 垃圾 无聊 尴尬 出戏 崩塌 崩坏 强行 套路 敷衍 油腻 割裂 混乱 生硬
扁平 工具人 缝合 缝合怪 蹭 骗 圈钱 失望 糟糕 恶心 稀烂 拉胯 催眠 冗长 拖沓
堆砌 说教 上纲上线 用力过猛 廉价 塑料 单薄 空洞 站不住 尬笑 抄袭 借壳 硬蹭
糊弄 割裂感 不适 突兀 莫名其妙 废话 狗血 低幼 没意思 不值 白瞎 浪费 拉低
掉价 夹生 稀碎 牵强 刻意 崩人设 离谱 无语 劝退 一星 两星 讨嫌 讨厌 反感
漏洞百出 融梗 土味 廉价感 违和 不搭 不知所云 逻辑不通 逻辑混乱 站不住脚
立不住 没立住 笑不出来 尬 硬拗 强行煽情 强行搞笑 刻意煽情 蹭热度 吃相
收割 卖腐 麦麸 水时长 凑时长 圈钱片 劣质 粗糙 粗制滥造 山寨 模板化 流水线
工业糖精 招摇撞骗 莽夫 拉郎配 丑化 沉闷 睡着 疲惫 浮躁 老毛病 不行 潦草
说教 鸡贼 割裂 违和感 平庸 俗套 低级 低俗 尴尬癌 尬住 空转 硬凑 生硬
俗气 塑料感 敷衍了事 拉低 掉分 扣分 减分 可惜 遗憾 崩了 崩盘 崩坏 智障
降智 逻辑硬伤 硬伤 立不住脚 假 空泛 浮夸 用力 过度 平淡
审美疲劳 疲劳 泄气 拼凑 闹剧 小品 段子 流水账 跳戏 不能接受 接受不了 受不了
注水 松垮 松散 立不住 撑不住 没眼看 看不下去 如坐针毡 空洞无物 空洞 接受
勉强 好吵 吵 相似 困境 有问题 糊 尬演 走神 玩手机 坐不住 劝退
工具化 脸谱化 荡然无存 伪神话 套壳 套皮 挂羊头 卖狗肉 啥玩意 普通 平平 概念化
符号化 空洞化 复读 堆料 缝合感 大杂烩 乱炖 混搭 拼盘 东拼西凑
""".split())

POS -= NEG

# 词级安全的单字情感词（分词单元级匹配，不会误伤「二郎神」「杨戬」）
SINGLE_POS = set("美 燃 爽 赞 妙 绝 牛 棒 神 帅 稳 燃".split())
SINGLE_NEG = set("烂 差 俗 空 虚 尬 崩 假 惨 土 油 雷 骗 蹭 糊 烦".split())
POS |= SINGLE_POS
NEG |= SINGLE_NEG
DEG_HIGH = set("非常 特别 十分 极其 超级 超 太 最 格外 尤其 无比 极度 狠狠 过于 实在 相当 巨 贼".split())
DEG_MID = set("很 挺 蛮 比较 颇 更 越".split())
DEG_LOW = set("有点 略微 稍稍 些许 稍微 有些 一点 不太".split())
NEGATOR = set("不 没 无 未 别 莫 非 零 不是 并不 毫不 毫无 称不上 算不上 谈不上 未必 摆脱 告别".split())
CLAUSE_SEP = re.compile(r"[，,。.；;！!？?、…\s]+|但是|不过|可是|然而|只是|可惜|虽然|而且|但|却")

# 把词典里所有多字词注册进分词器，避免「伪神话」被切成「伪/神话」
for _w in (POS | NEG):
    if len(_w) >= 2:
        jieba.add_word(_w, freq=100000)

for w in ["八仙", "八仙过海", "钟离权", "汉钟离", "何仙姑", "吕洞宾", "杨戬", "哪吒",
          "国产动画", "国漫", "上纲上线", "漏洞百出", "融梗", "缝合怪", "用力过猛", "拉郎配"]:
    jieba.add_word(w, freq=100000)


SCORE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*分")


def score_text(text):
    bonus_p = bonus_n = 0.0
    clauses = [c for c in CLAUSE_SEP.split(text) if c and len(c) >= 1]
    p = n = 0.0
    ph, nh = [], []
    for ci, clause in enumerate(clauses):
        weight = 1.0 + 0.3 * (ci / max(1, len(clauses) - 1))   # 后段（结论）权重更高
        toks = [t.strip() for t in jieba.lcut(clause)]
        for i, t in enumerate(toks):
            sgn = 1 if t in POS else (-1 if t in NEG else 0)
            pre_mult = 1.0
            if sgn == 0:                      # 处理「蛮帅」「挺好看」这类粘连词
                for d, m in ([(d, 1.2) for d in DEG_MID] + [(d, 0.6) for d in DEG_LOW]
                             + [(d, 1.5) for d in DEG_HIGH]):
                    if t.startswith(d) and len(t) > len(d):
                        rest = t[len(d):]
                        if rest in POS or rest in NEG:
                            t, sgn, pre_mult = rest, (1 if rest in POS else -1), m
                            break
            flip_pre = 1
            if sgn == 0:                     # 「不好看」「不喜欢」这类被合并的否定词
                for ng in ("不好", "不", "没", "无", "不很"):
                    if t.startswith(ng) and len(t) > len(ng):
                        rest = t[len(ng):]
                        if rest in POS or rest in NEG:
                            t, sgn, flip_pre = rest, (1 if rest in POS else -1), -1
                            break
            if sgn == 0:
                continue
            win = toks[max(0, i - 2):i]
            mult = pre_mult
            if any(w in DEG_HIGH for w in win):
                mult = 1.5
            elif any(w in DEG_MID for w in win):
                mult = 1.2
            elif any(w in DEG_LOW for w in win):
                mult = 0.6
            flip = flip_pre * (-1 if any(w in NEGATOR for w in win) else 1)
            val = sgn * mult * flip * weight
            if val > 0:
                p += val
                ph.append(t + ("(否)" if flip < 0 else ""))
            else:
                n += -val
                nh.append(t + ("(否)" if flip < 0 else ""))
    return p + bonus_p, n + bonus_n, ph, nh


rows = []
for text in df["清洗后文本"].astype(str):
    p, n, ph, nh = score_text(text)
    if p + n == 0:
        label, score = "中性", 0.0
    else:
        score = (p - n) / (p + n)
        label = "正面" if score >= 0.15 else ("负面" if score <= -0.15 else "中性")
    rows.append(dict(正向得分=round(p, 2), 负向得分=round(n, 2), 情感得分=round(score, 3),
                     情感倾向=label,
                     命中正向词="/".join(ph[:8]), 命中负向词="/".join(nh[:8])))

res = pd.DataFrame(rows)
out = pd.concat([df, res], axis=1)
out[["原始评论", "清洗后文本", "评论时间", "地区", "字数", "正向得分", "负向得分",
     "情感得分", "情感倾向", "命中正向词", "命中负向词"]].to_csv(
    os.path.join(OUT, "八仙影评_情感分析.csv"), index=False, encoding="utf-8-sig")

print("样本:", len(out))
print(out["情感倾向"].value_counts().to_string())
print("词典命中率: %.1f%%" % ((out["正向得分"] + out["负向得分"] > 0).mean() * 100))
print("\n=== 抽 36 条自查 ===")
for _, r in out.sample(36, random_state=5).iterrows():
    print(f"[{r['情感倾向']}] {r['情感得分']:>6.2f} +{r['命中正向词'][:18]} -{r['命中负向词'][:18]} :: {r['清洗后文本'][:58]}")
