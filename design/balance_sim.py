#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fei-casino 数值模拟器 v3
============================
目标：① 期望缓慢累积  ② 波动可以高  ③ 约游玩 10h 破产一次

结构
----
* 每日固定工时：大额单据流程长 → 一天处理得少（常规6张/重点1张/高额1张）
  因此各档**日收入同量级**，但 σ 随档位急剧放大 —— 风险真的有代价与回报。
* 资历解锁：累计处理单据数达标才开放更高档位（**跨局保留 = 局间成长**）
* 生活费 F 每日固定扣除；付不起 → 资金链断裂（破产）
* 破产条件：额度 < 最低垫付额

参数：
  F     每日生活费（漂移 = 日收入 - F）
  kp    绩效倍率（整体收入缩放）
  lam   风险厌恶（挑档：日EV - λ·日σ）
"""
import argparse, math, random, statistics as st
from dataclasses import dataclass, field, asdict

@dataclass
class Tier:
    name: str
    lo: int
    hi: int
    p: float        # 绩效比例（占金额）
    u: float        # 上游退回率（不可控）
    q: float        # 玩家判断正确率（可控 → 成长）
    sec: float      # 单张耗时(秒)
    unlock: int     # 累计处理单据数解锁

@dataclass
class P:
    C0: float = 1000.0
    F: float = 100.0
    kp: float = 1.0
    lam: float = 0.15
    s: float = 0.12          # 垫付比例
    l: float = 0.60          # 退回损失率
    work_sec: float = 90.0   # 每日可用于处理单据的工时
    overhead: float = 60.0   # 每日结算/通勤开销(秒)
    K: float = 20000.0       # 生活膨胀系数：F_eff = F * (1 + cap/K)，0=关闭
    tiers: list = field(default_factory=lambda: [
        Tier("常规",    80,  1600, 0.030, 0.06, 0.95,  15,   0),
        Tier("重点",  2000,  8500, 0.055, 0.10, 0.86,  80, 180),
        Tier("高额",  6000, 20000, 0.095, 0.16, 0.74, 146, 520),
    ])

def tier_stats(t: Tier, p: P):
    Ppass = (1 - t.u) * t.q
    w = t.p * p.kp
    ls = p.s * p.l
    ev = Ppass * w - (1 - Ppass) * ls
    e2 = Ppass * w * w + (1 - Ppass) * ls * ls
    sg = math.sqrt(max(0.0, e2 - ev * ev))
    N = max(1, int(round(p.work_sec / t.sec)))
    return dict(Ppass=Ppass, ev=ev, sg=sg, N=N,
                day_ev=N * (t.lo + t.hi) / 2 * ev,
                day_sg=(t.lo + t.hi) / 2 * sg * math.sqrt(N),
                hours=(N * t.sec + p.overhead) / 3600.0)

def run(p: P, seed=None, max_days=4000):
    rng = random.Random(seed)
    cap, days, done, peak = p.C0, 0, 0, p.C0
    s, l, F0, K = p.s, p.l, p.F, p.K
    min_stake = min(t.lo for t in p.tiers) * s
    meta = []
    for t in p.tiers:
        stt = tier_stats(t, p)
        meta.append(dict(t=t, done_req=t.unlock, score=stt["day_ev"] - p.lam * stt["day_sg"], **stt))
    order = sorted(range(len(meta)), key=lambda i: -meta[i]["score"])
    total_hours = 0.0

    def out(ruined):
        return dict(ruined=ruined, days=days, inv=done, hours=total_hours,
                    peak=peak, final=cap)

    while days < max_days:
        # 挑档：已解锁 + 可负担（留两日生活费）+ 分最高；否则退最便宜
        pick = None
        for i in order:
            m = meta[i]
            if done < m["done_req"]:
                continue
            F = F0 * (1 + cap / K) if K > 0 else F0
            if cap - (m["t"].lo + m["t"].hi) / 2 * s >= F * 2:
                pick = i
                break
        if pick is None:
            cand = [i for i in range(len(meta))
                    if done >= meta[i]["done_req"] and cap >= meta[i]["t"].lo * s]
            if not cand:
                return out(True)
            pick = min(cand, key=lambda i: meta[i]["t"].lo)
        m = meta[pick]
        t = m["t"]
        lo, hi, Ppass, pp, N = t.lo, t.hi, m["Ppass"], t.p * p.kp, m["N"]

        for _ in range(N):
            if cap < min_stake:
                return out(True)
            A = (rng.randint(lo, hi) // 10) * 10
            if rng.random() < Ppass:
                cap += A * pp
            else:
                cap -= A * s * l
            if cap > peak:
                peak = cap
            done += 1
            if cap < min_stake:
                return out(True)
        F = F0 * (1 + cap / K) if K > 0 else F0
        cap -= F
        days += 1
        total_hours += m["hours"]
        if cap < min_stake:
            return out(True)
    return out(False)

def eval_p(p: P, n=400, target_h=10.0, max_days=4000):
    res = [run(p, seed=i, max_days=max_days) for i in range(n)]
    hrs = sorted(r["hours"] for r in res)
    q = lambda f: st.quantiles(hrs, n=100)[max(0, min(99, int(f * 100) - 1))]
    return dict(
        mean_h=st.mean(hrs), med_h=st.median(hrs), p10_h=q(0.10), p90_h=q(0.90),
        p_ruin_by_10h=sum(1 for h in hrs if h <= target_h) / len(hrs),
        ruin_rate=sum(1 for r in res if r["ruined"]) / len(res),
        mean_inv=st.mean([r["inv"] for r in res]),
        mean_peak=st.mean([r["peak"] for r in res]),
        mean_final=st.mean([r["final"] for r in res]),
    )

def report(p: P, n=400):
    m = eval_p(p, n)
    print("=" * 70)
    print(f"C0={p.C0:.0f} F={p.F:.0f} K={p.K:.0f} kp={p.kp} λ={p.lam} s={p.s} l={p.l} "
          f"工时={p.work_sec}s 结算={p.overhead}s")
    for t in p.tiers:
        stt = tier_stats(t, p)
        print(f"  {t.name:<4} A={t.lo:>5}-{t.hi:<5} 解锁={t.unlock:>4}张 "
              f"{stt['N']}张/日 P={stt['Ppass']:6.2%} "
              f"日EV={stt['day_ev']:+7.1f} 日σ={stt['day_sg']:7.1f} "
              f"日耗时={stt['N']*t.sec+p.overhead:.0f}s")
    print("-" * 70)
    print(f"  破产时长  均值 {m['mean_h']:.2f}h  中位 {m['med_h']:.2f}h  "
          f"P10 {m['p10_h']:.2f}h  P90 {m['p90_h']:.2f}h")
    print(f"  10h内破产概率 {m['p_ruin_by_10h']:.1%}   总破产率 {m['ruin_rate']:.1%}")
    print(f"  单局单据均值 {m['mean_inv']:.0f} 张   峰值额度均值 {m['mean_peak']:.0f}")
    print("=" * 70)
    return m

def search(target_h=10.0, n=60, max_days=1200):
    best = None
    for F in [88, 94, 100, 110]:
        for K in [0, 8000, 20000, 60000]:
            for kp in [0.70, 0.85, 1.00]:
                for lam in [0.05, 0.15, 0.30]:
                    par = P(F=F, K=K, kp=kp, lam=lam)
                    m = eval_p(par, n=n, target_h=target_h, max_days=max_days)
                    score = abs(math.log(max(m["med_h"], 1e-6) / target_h))
                    if not (0.30 <= m["p_ruin_by_10h"] <= 0.75):
                        score += 1.0
                    if m["mean_peak"] > 60000:      # 不能暴富
                        score += 0.6
                    if best is None or score < best[0]:
                        best = (score, par, m)
    return best

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--target", type=float, default=10.0)
    a = ap.parse_args()
    if a.search:
        print("网格搜索中…")
        score, par, m = search(target_h=a.target, n=60, max_days=1200)
        print(f"\n最优 score={score:.3f}")
        report(par, n=a.n)
        print("参数:", {k: v for k, v in asdict(par).items() if k != "tiers"})
        for t in par.tiers:
            print("   ", t)
    else:
        report(P(), n=a.n)
