# -*- coding: utf-8 -*-
"""
Facebook 刪友評分程式 原型 v3.3
假設拿得到完整 Graph API 時的寫法。

設計原則（對應公式文件 v3.3）：
1. 活人用算式，過世的人不進算式：第 0 步先分流。
2. 算式只產出建議清單，絕不自動刪人。executor 預設 DRY_RUN = True，
   要人工確認名單後才可能執行，而且臉書官方 API 本來就不開放刪好友，
   真實情境下 executor 只能輸出清單給使用者手動處理。
3. 憑證只從環境變數讀，不寫進程式、不寫進 log。

執行方式：
    python3 friend_cleanup.py            # 用內建假資料跑 demo
    FB_ACCESS_TOKEN=xxx python3 friend_cleanup.py --live
                                         # 真有完整 API 權限時才走這條
"""

import os
import sys
import json
import math
import urllib.request
from dataclasses import dataclass, field

DRY_RUN = True  # 安全開關：True 時 executor 只印清單，不做任何動作

# ============================================================
# 資料結構：一位朋友在系統裡的樣子
# ============================================================

@dataclass
class PostFeatures:
    """貼文分類器跑完之後的彙總特徵，全部 0 到 1。
    真實版由 classify_posts() 從最近 50 篇貼文算出來；
    demo 版直接給值，方便驗算公式。"""
    oppression: float = 0.0        # O 壓迫感
    extremism: float = 0.0         # E 政治極端度（不分方向）
    pessimism: float = 0.0         # Pe 悲觀度
    obsession: float = 0.0         # 沉迷度（政治文占比 x 頻率）
    nonsense: float = 0.0          # 胡說度（查證失敗率 + 陰謀論 + 自相矛盾）
    derail: float = 0.0            # 萬事政治化
    repeat: float = 0.0            # 重複洗版
    intolerance: float = 0.0       # 不容異議
    spam: float = 0.0              # S 轟炸度
    stake_distance: float = 0.0    # D 利害距離（依議題，在地無關狂推才高）
    knowledge_gap: float = 0.0     # G 在地知識缺口
    advocacy: float = 0.0          # A 倡議強度
    headline_only: float = 0.0     # H 新聞標題型倡議比例

@dataclass
class DeathSignals:
    """過世偵測訊號，全部 0 到 1，算法見 death_confidence()。"""
    subject_is_self: float = 0.0   # 被悼念者就是本人（主詞辨識結果）
    family_or_obituary: float = 0.0
    condolence_surge: float = 0.0  # 7 天內 5 人以上悼念 = 1
    memorialized: float = 0.0      # 帳號轉紀念帳號（證據最強）

@dataclass
class Friend:
    name: str
    manual_status: str = "active"  # active / deceased_confirmed（手動註記，黃金標準）
    i_pos: float = 0.0             # I_pos 正向互動（非政治、雙向、真實生活）
    common_ratio: float = 0.0      # 共同朋友比（已正規化 0 到 1 的分量）
    unique_bridge: float = 0.0     # 唯一橋接度（已正規化 0 到 1 的分量）
    avg_a_mutual: float = 0.0      # 共同朋友的平均互動權重（v3.3 幽靈修正）
    cluster_activity: float = 0.0  # 他所屬關鍵群體的活躍率
    alt_path_factor: float = 1.0   # 替代路徑係數：3 度內 0.5 / 4-5 度 0.8 / 斷線 1.0
    reach: float = 0.0             # R 二度擴散（原始）
    reach_avg_a: float = 0.0       # 可觸及對象的平均活躍度（v3.3）
    features: PostFeatures = field(default_factory=PostFeatures)
    death: DeathSignals = field(default_factory=DeathSignals)
    red_flags: list = field(default_factory=list)    # v3.2 紅線代碼，任一即刪
    yellow_flags: list = field(default_factory=list) # v3.2 黃線代碼，任二即刪

# ============================================================
# 第 0 步：過世分流
# ============================================================

def death_confidence(d: DeathSignals) -> float:
    """C = 0.35 本人為主詞 + 0.30 家屬/訃聞 + 0.20 多人悼念 + 0.15 紀念帳號
    主詞辨識是防誤判核心：他悼念他爸爸，subject_is_self 必須是 0。"""
    return (0.35 * d.subject_is_self
            + 0.30 * d.family_or_obituary
            + 0.20 * d.condolence_surge
            + 0.15 * d.memorialized)

# ============================================================
# 第 2 步：政治瘋狂指數 F
# ============================================================

def madness_index(f: PostFeatures) -> float:
    return (0.30 * f.obsession
            + 0.25 * f.nonsense
            + 0.20 * f.derail
            + 0.15 * f.repeat
            + 0.10 * f.intolerance)

# ============================================================
# v3.1：無知狂推指數 U（乘法，三缺一就不成立）
# ============================================================

def uninformed_pushing(f: PostFeatures) -> float:
    g = f.knowledge_gap
    if f.headline_only >= 0.7:          # 只看標題就推，知識缺口放大
        g = min(1.0, g * 1.2)
    return f.stake_distance * g * f.advocacy

# ============================================================
# 第 1 步：關係價值 V（含 v3.3 有效人數修正）
# ============================================================

def bridge_weighted(fr: Friend) -> float:
    """B_w：人頭先乘活躍度，再算橋。
    共同朋友平均互動 < 0.20 = 幽靈群體，B_w 硬上限 0.25。"""
    common_eff = fr.common_ratio * fr.avg_a_mutual
    unique_eff = fr.unique_bridge * fr.cluster_activity
    b_w = 0.5 * common_eff + 0.5 * unique_eff
    # 上面兩分量在真實版會先做百分位正規化回到 0-1；
    # demo 資料已是正規化分量，這裡用正規化前的相對值示意，
    # 為了讓 demo 數字可讀，將 b_w 以分量上限正規化：
    b_w = min(1.0, b_w * 2)  # 兩分量各乘活躍度後最大值約 0.5，拉回 0-1 尺度
    if fr.avg_a_mutual < 0.20:
        b_w = min(b_w, 0.25)
    return b_w

def relationship_value(fr: Friend, f_index: float) -> dict:
    # I_eff：只有正向互動算保護，瘋狂的人上限 0.30（v3.1）
    i_eff = fr.i_pos * (1 - 0.5 * f_index)
    if f_index >= 0.80:
        i_eff = min(i_eff, 0.30)
    b_final = bridge_weighted(fr) * fr.alt_path_factor
    r_eff = fr.reach * fr.reach_avg_a
    v = 0.35 * i_eff + 0.40 * b_final + 0.25 * r_eff
    return {"i_eff": i_eff, "b_final": b_final, "r_eff": r_eff, "v": v}

# ============================================================
# 第 3-4 步：言語負擔與淨值
# ============================================================

def burden(f: PostFeatures, f_index: float, u: float) -> float:
    b = (0.25 * f.oppression
         + 0.15 * f.extremism
         + 0.10 * f.pessimism
         + 0.30 * f_index
         + 0.20 * u)
    b_eff = b * (1 + 0.3 * f.spam)   # 轟炸乘數
    return min(1.0, b_eff)

# ============================================================
# 第 5 步：決策（順序就是優先級，不可調換）
# ============================================================

def decide(fr: Friend) -> dict:
    # --- 第 0 步：過世分流，優先於一切 ---
    if fr.manual_status == "deceased_confirmed":
        return {"name": fr.name, "decision": "MEMORIAL_永久保留",
                "reason": "手動註記已過世，不進算式"}
    c = death_confidence(fr.death)
    if c >= 0.50:
        return {"name": fr.name, "decision": "FREEZE_凍結待確認",
                "reason": f"過世信心 C={c:.2f}，先凍結，人工確認主詞與來源"}

    # --- 計分 ---
    f_idx = madness_index(fr.features)
    u = uninformed_pushing(fr.features)
    rel = relationship_value(fr, f_idx)
    bdn = burden(fr.features, f_idx, u)
    net = rel["v"] * 100 - bdn * 100

    base = {"name": fr.name, "F": round(f_idx, 2), "U": round(u, 2),
            "V": round(rel["v"], 3), "burden": round(bdn, 3),
            "Net": round(net, 1), "B": round(rel["b_final"], 2),
            "I_eff": round(rel["i_eff"], 2)}

    # --- v3.2 紅線：任一即刪；黃線：任二即刪 ---
    if fr.red_flags:
        return {**base, "decision": "DELETE_直接刪除",
                "reason": f"紅線觸發 {fr.red_flags}，跳過觀察期"}
    if len(fr.yellow_flags) >= 2:
        return {**base, "decision": "DELETE_直接刪除",
                "reason": f"黃線觸發兩條 {fr.yellow_flags}，跳過觀察期"}

    # --- v3.2 瘋狂覆蓋：F 與胡說度雙高且幾乎沒正向互動 ---
    if f_idx >= 0.85 and fr.features.nonsense >= 0.80 and rel["i_eff"] < 0.20 \
            and not (u >= 0.50 and fr.i_pos > 0.10):
        return {**base, "decision": "DELETE_刪除候選",
                "reason": "瘋狂覆蓋條款：F>=0.85、胡說度>=0.80、I_eff<0.20"}

    # --- 一般門檻 ---
    if net < -25 and rel["b_final"] >= 0.70:
        return {**base, "decision": "MUTE_只靜音不刪",
                "reason": "Net 低但他是活的橋，刪了會跟整個群體斷線"}
    if net < -25 and u >= 0.50 and fr.i_pos > 0.10:
        return {**base, "decision": "DOWNGRADE_降級觀察",
                "reason": "在地無關狂推型且有真實互動：先取消追蹤+點頭之交，"
                          "觀察是否繞過降級（私訊/標記/洗版），繞過就進紅線 R1"}
    if net < -25:
        return {**base, "decision": "DELETE_刪除候選", "reason": "Net < -25 且無橋樑保護"}
    if net < 0:
        return {**base, "decision": "UNFOLLOW_取消追蹤觀察30天",
                "reason": "-25 <= Net < 0，觀察期滿複算，I_pos 沒改善就升級處置"}
    return {**base, "decision": "KEEP_保留", "reason": "Net >= 0"}

# ============================================================
# API 層（假設完整權限）：抓資料 -> 特徵 -> 評分
# 真實版的分類器接在 classify_posts，圖計算接在 build_graph_features
# ============================================================

def fetch_all_pages(url: str, token: str) -> list:
    """Graph API 分頁抓取骨架。token 只從環境變數來。"""
    out, next_url = [], url
    while next_url:
        req = urllib.request.Request(
            next_url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out.extend(data.get("data", []))
        next_url = data.get("paging", {}).get("next")
    return out

def classify_posts(posts: list) -> PostFeatures:
    """真實版在這裡接三件事：
    1. NLP 分類器：壓迫感、極端度、悲觀度、萬事政治化、不容異議
       （可用微調過的中文 transformer，或 LLM 批次評分，結果要留每篇的原始分數供人工複核）
    2. 胡說度抽查：抽樣政治主張 -> 查證比對 -> 失敗率；陰謀論與自相矛盾另外計次
    3. 在地知識缺口：只對地方議題貼文評，錯誤類型要分中央/地方權責、地理、政策現況
    原型版回傳空特徵，demo 直接給 PostFeatures。"""
    return PostFeatures()

def build_graph_features(me_id: str, token: str) -> list:
    """真實版在這裡做六度分隔的圖計算：
    - 抓 /me/friends 與每人的 mutual friends，組出以使用者為中心的 2 度圖
    - 用 networkx 算每個朋友拿掉後，各群體最短路徑的變化（替代路徑係數）
    - 路徑強度 P = 路徑上節點 a_j 連乘積，P < 0.10 視同斷線（v3.3）
    - 群體用共同朋友聚類（例如 Louvain）切分，再算群體活躍率
    原型版回傳空清單，demo 用假資料。"""
    return []

def run_live(token: str) -> list:
    friends_raw = fetch_all_pages(
        "https://graph.facebook.com/v21.0/me/friends?fields=name", token)
    results = []
    for raw in friends_raw:
        fr = Friend(name=raw.get("name", raw.get("id", "?")))
        # 真實版：依序填 posts 特徵、圖特徵、過世訊號，再送 decide()
        results.append(decide(fr))
    return results

# ============================================================
# Executor：只印清單。刪好友不在官方 API 範圍內，
# 就算假設完整權限，也保留人工確認這一步。
# ============================================================

def execute(results: list) -> None:
    buckets = {}
    for r in results:
        buckets.setdefault(r["decision"], []).append(r)
    for decision, items in buckets.items():
        print(f"\n== {decision}（{len(items)} 人）==")
        for r in items:
            detail = {k: v for k, v in r.items()
                      if k not in ("name", "decision", "reason")}
            print(f"  {r['name']}  {detail}  -> {r['reason']}")
    if DRY_RUN:
        print("\n[DRY_RUN] 只產出清單，沒有執行任何刪除。")

# ============================================================
# Demo 假資料：對應文件裡的四個試算例 + 三個額外情境
# ============================================================

def demo_friends() -> list:
    return [
        # 1. 真正的活橋：很吵但刪了會斷線 -> 只靜音
        Friend(name="活橋型老同學", i_pos=0.55,
               common_ratio=0.90, unique_bridge=0.90, avg_a_mutual=0.85,
               cluster_activity=0.90, alt_path_factor=1.0,
               reach=0.80, reach_avg_a=0.80,
               features=PostFeatures(oppression=0.6, extremism=0.7,
                                     pessimism=0.5, obsession=0.7,
                                     nonsense=0.4, derail=0.5, repeat=0.6,
                                     intolerance=0.5, spam=0.5)),
        # 2. 低互動偏激 -> 刪除候選
        Friend(name="低互動偏激", i_pos=0.05,
               common_ratio=0.20, unique_bridge=0.10, avg_a_mutual=0.30,
               cluster_activity=0.30, alt_path_factor=0.5,
               reach=0.20, reach_avg_a=0.30,
               features=PostFeatures(oppression=0.9, extremism=0.8,
                                     pessimism=0.6, obsession=0.6,
                                     nonsense=0.5, derail=0.4, repeat=0.5,
                                     intolerance=0.6, spam=0.4)),
        # 3. 在地無關狂推型（使用者描述的類型，數字為假設）-> 降級觀察
        Friend(name="在地無關狂推型", i_pos=0.25,
               common_ratio=0.30, unique_bridge=0.20, avg_a_mutual=0.50,
               cluster_activity=0.50, alt_path_factor=0.5,
               reach=0.30, reach_avg_a=0.50,
               features=PostFeatures(oppression=0.20, extremism=0.85,
                                     pessimism=0.30, obsession=0.95,
                                     nonsense=0.90, derail=0.85, repeat=0.80,
                                     intolerance=0.90, spam=0.70,
                                     stake_distance=0.90, knowledge_gap=0.85,
                                     advocacy=0.95, headline_only=0.85)),
        # 4. 幽靈橋：人頭 60 人但平均互動 0.05 -> 橋垮，刪除候選
        Friend(name="幽靈群體掛名橋", i_pos=0.20,
               common_ratio=0.95, unique_bridge=0.90, avg_a_mutual=0.05,
               cluster_activity=0.08, alt_path_factor=1.0,
               reach=0.30, reach_avg_a=0.08,
               features=PostFeatures(oppression=0.7, extremism=0.7,
                                     pessimism=0.5, obsession=0.7,
                                     nonsense=0.6, derail=0.5, repeat=0.6,
                                     intolerance=0.6, spam=0.6)),
        # 5. 已過世，手動註記 -> 紀念保留（分數再差都不算）
        Friend(name="已過世老友", manual_status="deceased_confirmed",
               i_pos=0.0),
        # 6. 疑似過世：本人為主詞 + 家屬發文 + 悼念暴增 -> 凍結
        Friend(name="疑似過世待確認", i_pos=0.0,
               death=DeathSignals(subject_is_self=1.0, family_or_obituary=1.0,
                                  condolence_surge=1.0, memorialized=0.0)),
        # 7. 普通朋友 -> 保留
        Friend(name="普通朋友", i_pos=0.60,
               common_ratio=0.40, unique_bridge=0.20, avg_a_mutual=0.60,
               cluster_activity=0.60, alt_path_factor=0.5,
               reach=0.40, reach_avg_a=0.60,
               features=PostFeatures(oppression=0.10, extremism=0.20,
                                     pessimism=0.20, obsession=0.10,
                                     nonsense=0.10, derail=0.05, repeat=0.10,
                                     intolerance=0.10, spam=0.20)),
        # 8. 紅線示範：降級後跑去紀念文下推政治 -> 直接刪除
        Friend(name="紅線越界者", i_pos=0.40,
               common_ratio=0.50, unique_bridge=0.40, avg_a_mutual=0.60,
               cluster_activity=0.60, alt_path_factor=0.8,
               reach=0.40, reach_avg_a=0.60,
               features=PostFeatures(oppression=0.30, extremism=0.60,
                                     pessimism=0.30, obsession=0.70,
                                     nonsense=0.60, derail=0.60, repeat=0.50,
                                     intolerance=0.60, spam=0.50),
               red_flags=["R2_污染紀念空間"]),
    ]

def main() -> None:
    token = os.environ.get("FB_ACCESS_TOKEN")
    if "--live" in sys.argv and token:
        results = run_live(token)
    else:
        if "--live" in sys.argv and not token:
            print("沒有 FB_ACCESS_TOKEN，改跑 demo。")
        results = [decide(fr) for fr in demo_friends()]
    execute(results)

if __name__ == "__main__":
    main()
