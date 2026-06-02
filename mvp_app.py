# -*- coding: utf-8 -*-
"""NBA MVP Prediction - Simplified Input Version"""
import streamlit as st, pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import os as _os
# Cross-platform Chinese font
_font_paths = [r'C:\Windows\Fonts\msyh.ttc', 'msyh.ttc']
_font_ok = False
_font_path = None
for _fp in _font_paths:
    if _os.path.exists(_fp):
        try:
            fm.fontManager.addfont(_fp)
            plt.rcParams['font.family'] = fm.FontProperties(fname=_fp).get_name()
            plt.rcParams['axes.unicode_minus'] = False
            _font_ok = True
            _font_path = os.path.abspath(_fp)
            break
        except: pass
if not _font_ok:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
st.set_page_config(page_title='NBA MVP Prediction', layout='wide')

@st.cache_resource
def load_model():
    path = 'mvp_model_simple.pkl'
    with open(path,'rb') as f:
        return pickle.load(f)

model = load_model()
FEATURES = model['feature_cols']
scaler = model['scaler']

LABELS_CN = {
    'pts_per_g':'得分','reb_per_g':'篮板','ast_per_g':'助攻','stl_per_g':'抢断',
    'blk_per_g':'盖帽','tov_per_g':'失误','mp_per_g':'出场时间','gp':'出场数',
    'fg_pct_d':'投篮%','fg3_pct_d':'三分%','ft_pct_d':'罚球%','ts_pct_d':'真实%',
    'efg_pct':'有效命中率','team_win_pct_d':'球队胜率','age':'年龄'
}

def calc_shooting(pts, fgm, fga, fg3m, fg3a, ftm, fta):
    fg_pct = fgm / fga if fga > 0 else 0.0
    fg3_pct = fg3m / fg3a if fg3a > 0 else 0.0
    ft_pct = ftm / fta if fta > 0 else 0.0
    ts_pct = pts / (2 * (fga + 0.44 * fta)) if (fga + 0.44 * fta) > 0 else 0.0
    efg_pct = (fgm + 0.5 * fg3m) / fga if fga > 0 else 0.0
    return fg_pct, fg3_pct, ft_pct, ts_pct, efg_pct

def classify_player(share, gp):
    if gp < 41:
        if share >= 0.05:
            return ("板凳球员", "Bench Player", "#DAA520", "出场数不足<41场，暂列板凳级别")
        else:
            return ("饮水机管理员", "End of Bench", "#808080", "出场数不足，影响力有限")
    tiers = [
        ("MVP级别", "MVP Caliber", 0.20, "#FFD700", "MVP有力竞争者，极大概率进入前三"),
        ("巨星球员", "Superstar", 0.15, "#FF4500", "联盟顶级球星，MVP讨论常客"),
        ("全明星球员", "All-Star", 0.05, "#9370DB", "全明星常客，最佳阵容级别"),
        ("优质首发", "Quality Starter", 0.01, "#3CB371", "可靠首发球员，季后赛拼图"),
        ("板凳球员", "Bench Player", 0.001, "#DAA520", "板凳阵容贡献者，影响力有限"),
        ("饮水机管理员", "End of Bench", -1, "#808080", "需要更多机会证明自己"),
    ]
    for cn, en, thresh, color, desc in tiers:
        if share >= thresh:
            return cn, en, color, desc
    return tiers[-1]

def rescale(score, old_min=5, old_max=100, new_min=55, new_max=99):
    return int(new_min + (score - old_min) * (new_max - new_min) / (old_max - old_min))

def calc_ability_scores(feats):
    scores = {}
    ppg = feats.get("pts_per_g", 0)
    scores["Scoring"] = rescale(min(100, max(5, int(ppg / 24 * 100))))
    rpg = feats.get("reb_per_g", 0)
    scores["Rebounding"] = rescale(min(100, max(5, int(rpg / 8 * 100))))
    apg = feats.get("ast_per_g", 0)
    scores["Playmaking"] = rescale(min(100, max(5, int(apg / 6 * 100))))
    spg = feats.get("stl_per_g", 0)
    bpg = feats.get("blk_per_g", 0)
    def_score = (spg / 1.8 + bpg / 1.8) / 2 * 100
    scores["Defense"] = rescale(min(100, max(5, int(def_score))))
    ts = feats.get("ts_pct_d", 0)
    scores["Efficiency"] = rescale(min(100, max(5, int(ts / 0.60 * 100))))
    gp = feats.get("gp", 0)
    scores["Durability"] = rescale(min(100, max(5, int(gp / 82 * 100))))
    scores["综合评分"] = int(
        scores["Scoring"] * 0.30 + scores["Rebounding"] * 0.10 +
        scores["Playmaking"] * 0.15 + scores["Defense"] * 0.10 +
        scores["Efficiency"] * 0.20 + scores["Durability"] * 0.15
    )
    return scores

def team_advice(feats, share, age):
    team_win = feats.get("team_win_pct_d", 0)
    if share >= 0.20:
        if age <= 27:
            return ("建队核心", "#FFD700", "处于巅峰期且实力超群，应作为球队绝对核心建队。围绕其配置射手和防守悍将，全力冲击总冠军。建议提供顶薪长约锁定未来。")
        elif age <= 32:
            return ("争冠核心", "#FF4500", "仍在巅峰，是争冠窗口期的核心。应抓紧当下，通过交易补强即战力，最大化夺冠窗口。")
        else:
            return ("功勋领袖", "#9370DB", "经验丰富，仍具MVP影响力。可作为更衣室领袖，但需培养接班人。")
    elif share >= 0.05:
        if age <= 25:
            return ("未来之星", "#4CAF50", "年轻有为，已是全明星级别。建议继续培养，给予充足球权，有望成长为MVP级别球员。不宜交易。")
        elif age <= 30:
            return ("优质二当家", "#3CB371", "争冠球队的理想二当家。若有超巨搭档应留下；若球队重建可考虑换取选秀权。")
        else:
            return ("稳定老将", "#DAA520", "经验丰富发挥稳定。合同合理可留下，若有优质报价可考虑交易。")
    elif share >= 0.01:
        if age <= 24:
            return ("潜力新秀", "#2196F3", "展现一定潜力，需时间成长。留在阵中观察发展，暂不急于交易。")
        elif team_win >= 0.55:
            return ("冠军拼图", "#3CB371", "强队中的合格角色球员，是争冠阵容拼图。合同合理应留下维持深度。")
        else:
            return ("交易筹码", "#FF9800", "有一定交易价值但不足以建队。若战绩不佳，建议交易换取选秀权或年轻潜力股。")
    else:
        return ("建议交易", "#F44336", "对球队贡献有限。建议放入交易市场，换取更有价值的球员或选秀权。")

def plot_radar(feats, tier_cn):
    radar_f = ["pts_per_g","reb_per_g","ast_per_g","ts_pct_d","stl_per_g","team_win_pct_d"]
    radar_l = ["得分","篮板","助攻","真实%","抢断","胜率"]
    mvp_m = {"pts_per_g":35,"reb_per_g":14,"ast_per_g":11,"ts_pct_d":0.70,"stl_per_g":2.5,"team_win_pct_d":0.85}
    vals = [min(feats.get(f,0)/mvp_m[f], 1.0) for f in radar_f]
    vals += vals[:1]
    angles = np.linspace(0,2*np.pi,len(radar_f),endpoint=False).tolist()+[0]
    fig,ax = plt.subplots(figsize=(5,5),subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.fill(angles,[1]*len(angles),alpha=0.05,color="white")
    for lv in [0.2,0.4,0.6,0.8]:
        ax.plot(angles,[lv]*len(angles),alpha=0.1,color="gray",lw=0.5)
    ax.fill(angles,vals,alpha=0.25,color="#FF4B4B")
    ax.plot(angles,vals,color="#FF4B4B",lw=2.5)
    ax.scatter(angles[:-1],vals[:-1],color="#FF4B4B",s=40,zorder=5)
    ax.set_xticks(angles[:-1])
    fp = fm.FontProperties(fname=_font_path, size=10) if _font_path else None
    fp_title = fm.FontProperties(fname=_font_path, size=13) if _font_path else None
    ax.set_xticklabels(radar_l, color="white", fontsize=10, fontweight="bold", fontproperties=fp) if fp else None
    ax.set_ylim(0,1)
    ax.set_yticks([0.25,0.5,0.75])
    ax.set_yticklabels(["25%","50%","75%"], color="gray", fontsize=7)
    ax.spines["polar"].set_color("#333")
    ax.set_title(tier_cn + " 能力雷达", color="white", fontsize=13, pad=20, fontweight="bold", fontproperties=fp_title) if fp_title else None
    plt.tight_layout()
    return fig

def generate_nicknames(feats):
    """Generate personalized nicknames based on player stats"""
    nicknames = []
    ppg = feats.get("pts_per_g", 0)
    rpg = feats.get("reb_per_g", 0)
    apg = feats.get("ast_per_g", 0)
    spg = feats.get("stl_per_g", 0)
    bpg = feats.get("blk_per_g", 0)
    tov = feats.get("tov_per_g", 0)
    gp = feats.get("gp", 0)
    fg_pct = feats.get("fg_pct_d", 0)
    fg3_pct = feats.get("fg3_pct_d", 0)
    ft_pct = feats.get("ft_pct_d", 0)
    ts_pct = feats.get("ts_pct_d", 0)
    team_win = feats.get("team_win_pct_d", 0)

    # 三分特工: 3P% >= 38% and 3PA is derived from fg3a/fg3m
    fg3m = feats.get("fg3m", 0)
    fg3a_val = feats.get("fg3a", 0)
    if fg3_pct >= 0.38 and fg3m >= 2.5:
        nicknames.append(("三分特工", "#FF6347", "三分命中率高且高产，外线致命射手"))
    elif fg3_pct >= 0.40:
        nicknames.append(("水花兄弟", "#FF8C00", "三分精准，拉开空间能力出众"))

    # 冲框魔鬼: high FG% + high RPG + relatively low 3PA
    if fg_pct >= 0.55 and rpg >= 8:
        nicknames.append(("内线杀神", "#DC143C", "篮下终结能力顶级，冲击力十足，防守者噩梦"))
    elif fg_pct >= 0.52 and rpg >= 6:
        nicknames.append(("内线制霸", "#FF4500", "擅长篮下得分，高效终结"))

    # 寒冰射手: low FG% and low 3P%
    if fg_pct < 0.42 and fg3_pct < 0.33 and ppg > 10:
        nicknames.append(("寒冰射手", "#87CEEB", "命中率偏低，手感冰冷时杀伤力大减"))

    # 全能战士: balanced stats
    if ppg >= 20 and rpg >= 5 and apg >= 5 and spg >= 1:
        nicknames.append(("全能战士", "#FFD700", "得分篮板助攻抢断样样精通"))
    elif ppg >= 15 and rpg >= 5 and apg >= 5:
        nicknames.append(("瑞士军刀", "#9370DB", "什么都能干，即插即用"))

    # 禁区守护神: high BPG
    if bpg >= 2.0:
        nicknames.append(("擎天白玉柱", "#00CED1", "联盟顶级护框者，对方不敢轻易攻筐"))
    elif bpg >= 1.5:
        nicknames.append(("火锅店老板", "#20B2AA", "盖帽能力出众，专请对手吃火锅"))

    # 神偷: high SPG
    if spg >= 2.0:
        nicknames.append(("老六", "#FFD700", "抢断能力联盟顶级，防守端鬼魅般存在"))
    elif spg >= 1.5:
        nicknames.append(("外线大锁", "#3CB371", "对方后卫的噩梦，锁死你的球星"))

    # 铁人: high GP + high MPG
    mp = feats.get("mp_per_g", 0)
    if gp >= 78 and mp >= 35:
        nicknames.append(("耐杀王", "#808080", "耐操度极高，几乎全勤高强度出战"))
    elif gp >= 75:
        nicknames.append(("劳模", "#696969", "全勤打工人，从不请假"))

    # 助攻大师
    if apg >= 9:
        nicknames.append(("魔术师", "#FF69B4", "顶级组织者，串联全队进攻"))
    elif apg >= 7:
        nicknames.append(("球场大脑", "#BA55D3", "优秀的组织者，球队进攻大脑"))

    # 得分机器
    if ppg >= 30:
        nicknames.append(("人间得分王", "#FF0000", "得分如砍瓜切菜，联盟顶级得分手"))
    elif ppg >= 25:
        nicknames.append(("进攻万花筒", "#FF4500", "得分能力出众，对手防守重点"))

    # 篮板怪兽
    if rpg >= 12:
        nicknames.append(("篮板痴汉", "#8B4513", "篮板统治力极强，制霸禁区"))
    elif rpg >= 10:
        nicknames.append(("篮板痴汉", "#A0522D", "优秀的篮板手，二次进攻机会多"))

    # 效率之王
    if ts_pct >= 0.65:
        nicknames.append(("效率之王", "#FFD700", "真实命中率极高，每次出手都物超所值"))
    elif ts_pct >= 0.60:
        nicknames.append(("高效先生", "#FF8C00", "效率出众，不浪费球权"))

    # 玻璃人
    if gp < 50:
        nicknames.append(("玻璃人", "#A9A9A9", "一碰就碎，伤病名单常驻嘉宾"))

    # 失误大王
    if tov >= 4.0:
        nicknames.append(("球权黑洞", "#FF6347", "球到他手里就回不来了，失误爆炸"))
    elif tov >= 3.0:
        nicknames.append(("黄油手", "#FF8C00", "经常手滑，关键球拿不稳"))

    # 罚球专家
    if ft_pct >= 0.90 and feats.get("fta", 0) >= 3:
        nicknames.append(("埃及罚佬", "#4169E1", "罚球命中率超高，关键时刻值得信赖"))

    # 球队领袖
    if team_win >= 0.70 and ppg >= 20:
        nicknames.append(("常胜将军", "#FFD700", "战绩为王，有他在球队就能赢"))
    elif team_win < 0.30 and ppg >= 15:
        nicknames.append(("空砍群主", "#FF0000", "数据炸裂但赢不了球，独木难支"))

    # Limit to 4 nicknames max
    return nicknames[:4]


PRESETS = {
    '自定义输入': None,
    '--- MVP级别 ---': None,
    'Nikola Jokic (2023-24 MVP)': {'pts_per_g':26.4,'reb_per_g':12.4,'ast_per_g':9.0,'stl_per_g':1.4,'blk_per_g':0.9,'tov_per_g':3.0,'mp_per_g':34.6,'gp':79,'fgm':10.4,'fga':17.9,'fg3m':1.1,'fg3a':2.9,'ftm':4.5,'fta':5.5,'team_wins':57,'team_losses':25,'age':29},
    'Shai Gilgeous-Alexander (2025-26 MVP)': {'pts_per_g':32.7,'reb_per_g':5.0,'ast_per_g':6.4,'stl_per_g':1.7,'blk_per_g':1.0,'tov_per_g':2.5,'mp_per_g':34.3,'gp':76,'fgm':11.3,'fga':21.7,'fg3m':2.0,'fg3a':5.4,'ftm':8.1,'fta':9.0,'team_wins':68,'team_losses':14,'age':26},
    'Giannis Antetokounmpo (2019-20 MVP)': {'pts_per_g':29.5,'reb_per_g':13.6,'ast_per_g':5.6,'stl_per_g':1.0,'blk_per_g':1.0,'tov_per_g':3.7,'mp_per_g':30.4,'gp':63,'fgm':10.9,'fga':19.7,'fg3m':1.4,'fg3a':4.6,'ftm':6.3,'fta':10.0,'team_wins':56,'team_losses':17,'age':25},
    'Stephen Curry (2015-16 MVP)': {'pts_per_g':30.1,'reb_per_g':5.4,'ast_per_g':6.7,'stl_per_g':2.1,'blk_per_g':0.2,'tov_per_g':3.3,'mp_per_g':34.2,'gp':79,'fgm':10.2,'fga':20.2,'fg3m':5.1,'fg3a':11.2,'ftm':5.1,'fta':5.6,'team_wins':73,'team_losses':9,'age':27},
    'LeBron James (2012-13 MVP)': {'pts_per_g':26.8,'reb_per_g':8.0,'ast_per_g':7.3,'stl_per_g':1.7,'blk_per_g':0.9,'tov_per_g':3.0,'mp_per_g':37.9,'gp':76,'fgm':10.1,'fga':17.8,'fg3m':1.4,'fg3a':3.3,'ftm':5.3,'fta':7.0,'team_wins':66,'team_losses':16,'age':28},
    'Kevin Durant (2013-14 MVP)': {'pts_per_g':32.0,'reb_per_g':7.4,'ast_per_g':5.5,'stl_per_g':1.3,'blk_per_g':0.7,'tov_per_g':3.5,'mp_per_g':38.5,'gp':81,'fgm':10.5,'fga':20.8,'fg3m':2.4,'fg3a':6.1,'ftm':8.7,'fta':9.9,'team_wins':59,'team_losses':23,'age':25},
    'Russell Westbrook (2016-17 MVP)': {'pts_per_g':31.6,'reb_per_g':10.7,'ast_per_g':10.4,'stl_per_g':1.6,'blk_per_g':0.4,'tov_per_g':5.4,'mp_per_g':34.6,'gp':81,'fgm':10.2,'fga':24.0,'fg3m':2.5,'fg3a':7.2,'ftm':8.8,'fta':10.4,'team_wins':47,'team_losses':35,'age':28},
    'James Harden (2017-18 MVP)': {'pts_per_g':30.4,'reb_per_g':5.4,'ast_per_g':8.8,'stl_per_g':1.8,'blk_per_g':0.7,'tov_per_g':4.4,'mp_per_g':35.4,'gp':72,'fgm':9.0,'fga':20.1,'fg3m':3.7,'fg3a':10.0,'ftm':8.7,'fta':10.1,'team_wins':65,'team_losses':17,'age':28},
    'Joel Embiid (2022-23 MVP)': {'pts_per_g':33.1,'reb_per_g':10.2,'ast_per_g':4.2,'stl_per_g':1.0,'blk_per_g':1.7,'tov_per_g':3.4,'mp_per_g':34.6,'gp':66,'fgm':11.0,'fga':20.1,'fg3m':1.0,'fg3a':3.0,'ftm':10.0,'fta':11.7,'team_wins':54,'team_losses':28,'age':28},
    '--- 巨星球员 ---': None,
    'Luka Doncic (2023-24)': {'pts_per_g':33.9,'reb_per_g':9.2,'ast_per_g':9.8,'stl_per_g':1.4,'blk_per_g':0.5,'tov_per_g':4.0,'mp_per_g':37.5,'gp':70,'fgm':11.5,'fga':23.6,'fg3m':4.1,'fg3a':10.6,'ftm':6.8,'fta':8.7,'team_wins':50,'team_losses':32,'age':24},
    'Anthony Edwards (2024-25)': {'pts_per_g':27.6,'reb_per_g':5.7,'ast_per_g':4.5,'stl_per_g':1.3,'blk_per_g':0.6,'tov_per_g':3.3,'mp_per_g':36.4,'gp':78,'fgm':9.8,'fga':20.9,'fg3m':3.8,'fg3a':9.3,'ftm':4.2,'fta':5.0,'team_wins':56,'team_losses':26,'age':23},
    'Jayson Tatum (2024-25)': {'pts_per_g':27.0,'reb_per_g':8.7,'ast_per_g':6.0,'stl_per_g':1.1,'blk_per_g':0.5,'tov_per_g':2.9,'mp_per_g':36.5,'gp':72,'fgm':9.3,'fga':20.5,'fg3m':3.6,'fg3a':9.8,'ftm':4.8,'fta':5.9,'team_wins':61,'team_losses':21,'age':26},
    'Donovan Mitchell (2024-25)': {'pts_per_g':24.0,'reb_per_g':4.5,'ast_per_g':4.8,'stl_per_g':1.3,'blk_per_g':0.2,'tov_per_g':2.1,'mp_per_g':31.5,'gp':68,'fgm':8.5,'fga':19.2,'fg3m':3.3,'fg3a':8.7,'ftm':3.7,'fta':4.5,'team_wins':64,'team_losses':18,'age':28},
    'Damian Lillard (2023-24)': {'pts_per_g':24.3,'reb_per_g':4.4,'ast_per_g':7.0,'stl_per_g':1.0,'blk_per_g':0.2,'tov_per_g':2.6,'mp_per_g':35.3,'gp':73,'fgm':7.4,'fga':17.5,'fg3m':3.0,'fg3a':8.5,'ftm':6.5,'fta':7.0,'team_wins':49,'team_losses':33,'age':33},
    '--- 全明星球员 ---': None,
    'Austin Reaves (2024-25)': {'pts_per_g':20.1,'reb_per_g':4.5,'ast_per_g':5.8,'stl_per_g':1.1,'blk_per_g':0.3,'tov_per_g':2.4,'mp_per_g':34.9,'gp':73,'fgm':6.8,'fga':14.8,'fg3m':2.6,'fg3a':7.1,'ftm':3.9,'fta':4.4,'team_wins':50,'team_losses':32,'age':26},
    'Tyrese Haliburton (2024-25)': {'pts_per_g':18.5,'reb_per_g':3.5,'ast_per_g':9.2,'stl_per_g':1.3,'blk_per_g':0.6,'tov_per_g':1.8,'mp_per_g':33.8,'gp':70,'fgm':6.5,'fga':13.8,'fg3m':2.9,'fg3a':7.7,'ftm':2.6,'fta':3.0,'team_wins':44,'team_losses':38,'age':24},
    'Jaylen Brown (2024-25)': {'pts_per_g':22.0,'reb_per_g':5.8,'ast_per_g':4.5,'stl_per_g':1.2,'blk_per_g':0.3,'tov_per_g':2.6,'mp_per_g':35.4,'gp':72,'fgm':8.2,'fga':17.8,'fg3m':1.9,'fg3a':5.6,'ftm':3.7,'fta':4.8,'team_wins':61,'team_losses':21,'age':28},
    'Bam Adebayo (2024-25)': {'pts_per_g':17.5,'reb_per_g':9.8,'ast_per_g':4.3,'stl_per_g':1.2,'blk_per_g':0.7,'tov_per_g':2.2,'mp_per_g':34.5,'gp':71,'fgm':6.8,'fga':13.2,'fg3m':0.3,'fg3a':1.0,'ftm':3.6,'fta':4.8,'team_wins':37,'team_losses':45,'age':27},
}
DEFAULTS = {"pts_per_g":18.0,"reb_per_g":5.0,"ast_per_g":4.0,"stl_per_g":0.8,"blk_per_g":0.5,"tov_per_g":2.0,"mp_per_g":30.0,"gp":65,"fgm":6.5,"fga":14.5,"fg3m":1.5,"fg3a":4.5,"ftm":3.5,"fta":4.5,"team_wins":41,"team_losses":41,"age":26}

# ========== UI ==========
st.title("NBA MVP 预测系统")
st.markdown("*2006-2026 All-Star Data | RF + Logistic + Ridge Ensemble | Input basic stats, auto-derive shooting %*")
st.divider()

with st.sidebar:
    st.header("球员数据输入")
    player_name = st.text_input("球员姓名", placeholder="例如: LeBron James")
    preset_name = st.selectbox("快速加载预设", list(PRESETS.keys()))
    preset_data = PRESETS.get(preset_name)
    if preset_name and preset_name.startswith("---"):
        preset_data = None

    features = {}

    with st.expander("基础数据 (场均)", expanded=True):
        dv = preset_data if preset_data else DEFAULTS
        c1,c2 = st.columns(2)
        features["pts_per_g"] = c1.number_input("场均得分", value=float(dv["pts_per_g"]), format="%.1f")
        features["reb_per_g"] = c2.number_input("场均篮板", value=float(dv["reb_per_g"]), format="%.1f")
        features["ast_per_g"] = c1.number_input("场均助攻", value=float(dv["ast_per_g"]), format="%.1f")
        features["stl_per_g"] = c2.number_input("场均抢断", value=float(dv["stl_per_g"]), format="%.2f")
        features["blk_per_g"] = c1.number_input("场均盖帽", value=float(dv["blk_per_g"]), format="%.2f")
        features["tov_per_g"] = c2.number_input("场均失误", value=float(dv["tov_per_g"]), format="%.2f")
        features["mp_per_g"] = c1.number_input("场均时间", value=float(dv["mp_per_g"]), format="%.1f")
        features["gp"] = c2.number_input("出场数", value=int(dv["gp"]), format="%d")

    with st.expander("投篮数据 (场均)", expanded=True):
        dv = preset_data if preset_data else DEFAULTS
        c3,c4 = st.columns(2)
        features["fgm"] = c3.number_input("投篮命中", value=float(dv["fgm"]), format="%.1f")
        features["fga"] = c4.number_input("投篮出手", value=float(dv["fga"]), format="%.1f")
        features["fg3m"] = c3.number_input("三分命中", value=float(dv["fg3m"]), format="%.1f")
        features["fg3a"] = c4.number_input("三分出手", value=float(dv["fg3a"]), format="%.1f")
        features["ftm"] = c3.number_input("罚球命中", value=float(dv["ftm"]), format="%.1f")
        features["fta"] = c4.number_input("罚球出手", value=float(dv["fta"]), format="%.1f")

    with st.expander("球队 & 个人信息", expanded=True):
        dv = preset_data if preset_data else DEFAULTS
        c5,c6 = st.columns(2)
        features["team_wins"] = c5.number_input("球队胜场", value=int(dv["team_wins"]), format="%d")
        features["team_losses"] = c6.number_input("球队负场", value=int(dv["team_losses"]), format="%d")
        features["age"] = c5.number_input("年龄", value=int(dv["age"]), format="%d")

btn = st.button("开始预测 MVP", type="primary", use_container_width=True)

show_results = btn or (preset_data is not None)

if show_results:
    fg_pct, fg3_pct, ft_pct, ts_pct, efg_pct = calc_shooting(
        features["pts_per_g"], features["fgm"], features["fga"],
        features["fg3m"], features["fg3a"], features["ftm"], features["fta"]
    )
    team_win_pct = features["team_wins"] / (features["team_wins"] + features["team_losses"]) if (features["team_wins"] + features["team_losses"]) > 0 else 0.5

    feat_vec = {
        "pts_per_g": features["pts_per_g"], "reb_per_g": features["reb_per_g"],
        "ast_per_g": features["ast_per_g"], "stl_per_g": features["stl_per_g"],
        "blk_per_g": features["blk_per_g"], "tov_per_g": features["tov_per_g"],
        "mp_per_g": features["mp_per_g"], "gp": features["gp"],
        "fg_pct_d": fg_pct, "fg3_pct_d": fg3_pct, "ft_pct_d": ft_pct,
        "ts_pct_d": ts_pct, "efg_pct": efg_pct,
        "team_win_pct_d": team_win_pct, "age": features["age"]
    }

    arr = np.array([[feat_vec[f] for f in FEATURES]])
    Xs = scaler.transform(arr)

    s_rf = float(np.clip(model["rf_reg"].predict(Xs)[0], 0, 1))
    s_ridge = float(np.clip(model["ridge"].predict(Xs)[0], 0, 1))
    w_p = float(model["lr_clf"].predict_proba(Xs)[0][1])
    t5_p = float(model["rf_clf"].predict_proba(Xs)[0][1])

    blend = 0.40 * s_rf + 0.30 * s_ridge + 0.20 * w_p + 0.10 * t5_p
    blend = float(np.clip(blend, 0, 1))
    gp = features["gp"]
    if gp < 41:
        gp_penalty = max(0.15, gp / 82)
        blend *= gp_penalty
        blend = float(np.clip(blend, 0, 1))

    tier_cn, tier_en, tier_color, tier_desc = classify_player(blend, features["gp"])
    # Only All-Star tier and above can win MVP
    mvp_eligible = tier_cn in ("MVP级别", "巨星球员", "全明星球员")
    if not mvp_eligible:
        blend = 0.0
        w_p = 0.0
        t5_p = 0.0
        s_rf = 0.0
        s_ridge = 0.0
    ability_scores = calc_ability_scores(feat_vec)
    advice_label, advice_color, advice_text = team_advice(feat_vec, blend, features["age"])
    nicknames = generate_nicknames(feat_vec)

    pname = player_name if player_name else (preset_name if preset_data else "自定义球员")

    # ===== ROW 1: Metrics =====
    st.subheader("预测结果: " + pname)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("MVP Share (得票率)", f"{blend:.1%}")
    c2.metric("获奖概率", f"{w_p:.1%}")
    c3.metric("前五概率", f"{t5_p:.1%}")
    c4.metric("RF预测值", f"{s_rf:.1%}", delta=f"Ridge预测:{s_ridge:.1%}")
    st.divider()

    # ===== ROW 2: Tier Card + Radar =====
    ca,cb = st.columns([1, 2])
    with ca:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{tier_color}22,{tier_color}11);
        border:2px solid {tier_color};border-radius:20px;padding:24px;text-align:center;">
        <h1 style="color:{tier_color};margin:0 0 8px;font-size:32px;">{tier_cn}</h1>
        <p style="color:#aaa;font-size:12px;">{tier_en}</p>
        <p style="color:#ccc;font-size:13px;margin:12px 0 0;">{tier_desc}</p>
        </div>""", unsafe_allow_html=True)

        # Nicknames
        if nicknames:
            st.markdown("<p style='color:#888;font-size:12px;margin-top:12px;'>Player Tags:</p>", unsafe_allow_html=True)
            for name, color, desc in nicknames:
                st.markdown(f"""
                <div style="background:{color}22;border:1px solid {color};border-radius:8px;
                padding:6px 10px;margin:4px 0;display:inline-block;margin-right:4px;">
                <span style="color:{color};font-size:13px;font-weight:bold;">{name}</span>
                </div>""", unsafe_allow_html=True)

    with cb:
        fig1 = plot_radar(feat_vec, tier_cn)
        st.pyplot(fig1)
        plt.close()

    st.divider()

    # ===== ROW 3: Ability Scores =====
    st.subheader("能力值面板 (55-99)")
    score_cols = st.columns(4)

    ability_items = [
        ("Scoring", "得分能力"), ("Rebounding", "篮板能力"), ("Playmaking", "组织能力"),
        ("Defense", "防守能力"), ("Efficiency", "投篮效率"), ("Durability", "耐操程度"),
    ]

    for i, (key, label) in enumerate(ability_items):
        score = ability_scores[key]
        sc = "#FFD700" if score >= 95 else "#4CAF50" if score >= 85 else "#FF9800" if score >= 70 else "#F44336"
        score_cols[i % 4].markdown(f"""
        <div style="background:#1a1a2e;border-radius:12px;padding:14px;text-align:center;margin-bottom:8px;">
        <div style="font-size:28px;font-weight:bold;color:{sc};">{score}</div>
        <div style="font-size:12px;color:#999;margin-top:4px;">{label}</div>
        <div style="background:#333;border-radius:3px;height:4px;margin-top:6px;">
        <div style="background:{sc};width:{score}%;height:100%;border-radius:3px;"></div>
        </div></div>""", unsafe_allow_html=True)

    overall = ability_scores["综合评分"]
    oc = "#FFD700" if overall >= 90 else "#4CAF50" if overall >= 80 else "#FF9800" if overall >= 67 else "#F44336"
    st.markdown(f"""
    <div style="background:#1a1a2e;border-radius:12px;padding:16px;text-align:center;margin:8px 0;">
    <span style="font-size:14px;color:#999;">Overall</span>
    <span style="font-size:42px;font-weight:bold;color:{oc};margin-left:16px;">{overall}</span>
    <span style="font-size:14px;color:#666;"> / 99</span>
    </div>""", unsafe_allow_html=True)

    st.divider()

    # ===== ROW 4: Team Advice =====
    st.subheader("球队建议")
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,{advice_color}22,{advice_color}11);
    border-left:5px solid {advice_color};border-radius:12px;padding:20px 24px;margin:8px 0;">
    <h3 style="color:{advice_color};margin:0 0 8px;">{advice_label}</h3>
    <p style="color:#ccc;font-size:15px;line-height:1.6;margin:0;">{advice_text}</p>
    </div>""", unsafe_allow_html=True)

    c_age, c_win, c_status = st.columns(3)
    c_age.metric("年龄", f'{features["age"]}')
    c_win.metric("球队胜率", f"{team_win_pct:.1%}")
    status = "巅峰期" if features["age"] <= 27 else ("当打之年" if features["age"] <= 30 else ("老将" if features["age"] <= 34 else "生涯末期"))
    c_status.metric("生涯阶段", status)

    # Model details
    with st.expander("模型详情 & 命中率推导"):
        st.markdown(f"""
        | Model | MVP Share | Win Prob | Top-5 Prob |
        |-------|-----------|----------|------------|
        | Random Forest | {s_rf:.4f} | - | - |
        | Ridge | {s_ridge:.4f} | - | - |
        | Logistic | - | {w_p:.4f} | - |
        | RF Classifier | - | - | {t5_p:.4f} |
        | **Blended** | **{blend:.4f}** | **{w_p:.4f}** | **{t5_p:.4f}** |
        """)

        deriv = pd.DataFrame({
            "Metric": ["FG%", "3P%", "FT%", "TS%", "eFG%"],
            "Formula": ["FGM/FGA", "3PM/3PA", "FTM/FTA", "PTS/[2(FGA+0.44FTA)]", "(FGM+0.5*3PM)/FGA"],
            "Value": [f"{fg_pct:.3f}", f"{fg3_pct:.3f}", f"{ft_pct:.3f}", f"{ts_pct:.3f}", f"{efg_pct:.3f}"]
        })
        st.dataframe(deriv, hide_index=True, use_container_width=True)

else:
    st.info("在左侧输入球员数据或选择预设，然后点击 **开始预测 MVP**")
    cw1,cw2 = st.columns(2)
    with cw1:
        st.markdown("""
        ### How to Use
        1. 从侧边栏 **选择预设球员** 快速体验
        2. 或 **手动输入** 基础数据 (PPG, RPG, APG等)
        3. **命中率自动推导**: 只需输入命中数/出手数
        4. 点击 **开始预测** 查看MVP概率、能力评分、球队建议
        """)
    with cw2:
        st.markdown("""
        ### Player Tiers
        | Tier | MVP Share | Description |
        |------|-----------|-------------|
        | MVP级别 | >= 20% | MVP竞争者 |
        | 巨星球员 | >= 15% | 联盟顶级 |
        | 全明星球员 | >= 5% | 全明星常客 |
        | 优质首发 | >= 1% | 可靠首发 |
        | 板凳球员 | >= 0.1% | 板凳轮换 |
        | 饮水机管理员 | < 0.1% | 边缘球员 |
        """)
    st.markdown("""
    ---
    ### Model Info
    - **训练数据**: NBA 2005-06 至 2025-26 全明星 + MVP投票
    - **输入特征 (15项)**: PPG, RPG, APG, SPG, BPG, TOV, MPG, GP, FG%, 3P%, FT%, TS%, eFG%, Team Win%, Age
    - **命中率推导**: FG%=FGM/FGA, 3P%=3PM/3PA, FT%=FTM/FTA, TS%=PTS/[2(FGA+0.44FTA)], eFG%=(FGM+0.5*3PM)/FGA
    - **算法**: Random Forest + Logistic Regression + Ridge + RF Classifier
    - **能力值**: 7维度 (得分/篮板/组织/防守/效率/耐操度) 55-99分制
    - **球队建议**: 基于MVP概率 + 年龄 + 球队战绩
    """)

st.divider()
st.caption("NBA MVP Prediction System | Built with Streamlit + scikit-learn | Data: Basketball-Reference.com")

