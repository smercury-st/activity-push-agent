# -*- coding: utf-8 -*-
"""效果回收与迭代分析（v2.1：圈选版，无匹配度概念）。

核心对比：圈选组 vs 对照组（同规模随机人群）——圈选规则有效性的直接证据。
分规则贡献：每条规则的命中人数、命中用户转化率，用于下一轮方案迭代。
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

import tag_system


def summarize(events: pd.DataFrame) -> dict:
    pushed = len(events)
    recv = int(events["已到达"].sum())
    clk = int(events["已点击"].sum())
    cvt = int(events["已转化"].sum())
    return {
        "推送人数": pushed, "到达人数": recv, "点击人数": clk, "转化人数": cvt,
        "到达率": recv / pushed if pushed else 0.0,
        "点击率": clk / recv if recv else 0.0,
        "点击→转化率": cvt / clk if clk else 0.0,
        "整体转化率": cvt / pushed if pushed else 0.0,
    }


def group_compare(sel_events: pd.DataFrame, ctrl_events: pd.DataFrame | None) -> dict:
    """圈选组 vs 对照组转化对比。"""
    s_rate = sel_events["已转化"].mean() if len(sel_events) else 0.0
    if ctrl_events is None or len(ctrl_events) == 0:
        return {"圈选组转化率": float(s_rate), "对照组转化率": 0.0,
                "提升倍数": float("inf"), "对照组人数": 0}
    c_rate = ctrl_events["已转化"].mean()
    return {"圈选组转化率": float(s_rate), "对照组转化率": float(c_rate),
            "提升倍数": (s_rate / c_rate) if c_rate > 0 else float("inf"),
            "对照组人数": len(ctrl_events)}


def rule_performance(rules: list, rule_masks: dict, df: pd.DataFrame,
                     events: pd.DataFrame) -> pd.DataFrame:
    """分规则贡献：命中人数 / 命中且被推 / 转化数 / 转化率（在推送人群内）。"""
    import tag_system
    conv = set(events.loc[events["已转化"], "用户ID"])
    pushed = set(events["用户ID"])
    rows = []
    for r in rules:
        text = tag_system.rule_text(r)
        mask = rule_masks.get(text)
        hit_ids = set(df.loc[mask.fillna(False), "用户ID"]) if mask is not None else set()
        hit_pushed = hit_ids & pushed
        cvt_n = len(hit_pushed & conv)
        base = len(hit_pushed)
        rows.append({"规则": text, "命中人数": len(hit_ids),
                     "其中被推送": len(hit_pushed), "转化数": cvt_n,
                     "转化率": round(cvt_n / base, 4) if base else 0.0})
    return pd.DataFrame(rows).sort_values("转化率", ascending=False).reset_index(drop=True)


def hitcount_performance(selected_df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """按“命中规则数”分组看转化率——命中越多是否越转化。"""
    if selected_df.empty:
        return pd.DataFrame(columns=["命中规则数", "用户数", "转化率"])
    df = selected_df.merge(events[["用户ID", "已转化"]], on="用户ID", how="inner")
    if df.empty:
        return pd.DataFrame(columns=["命中规则数", "用户数", "转化率"])
    g = (df.groupby("命中规则数")
         .agg(用户数=("用户ID", "count"), 转化率=("已转化", "mean")).reset_index())
    g["转化率"] = g["转化率"].round(4)
    return g


def build_suggestions(summary: dict, rule_perf: pd.DataFrame,
                      group_cmp: dict, plan: dict) -> list:
    lines = []
    if group_cmp.get("提升倍数") != float("inf") and group_cmp.get("提升倍数", 0) >= 1.3:
        lines.append(f'圈选组转化率是随机对照组的 {group_cmp["提升倍数"]:.2f} 倍，'
                     f'圈选规则整体有效，下一轮可沿用主体框架。')
    elif group_cmp.get("对照组人数", 0) > 0:
        lines.append("圈选组较随机对照组提升不明显，建议复核各规则的区分度或收紧核心条件。")
    if rule_perf is not None and not rule_perf.empty:
        best = rule_perf.iloc[0]
        worst = rule_perf.iloc[-1]
        lines.append(f'规则「{best["规则"]}」转化率 {best["转化率"]:.1%} 表现最好，'
                     f'建议下一轮保留该条件，或在并集中扩大该人群的覆盖。')
        if len(rule_perf) > 1 and worst["转化率"] < summary["整体转化率"]:
            lines.append(f'规则「{worst["规则"]}」转化率 {worst["转化率"]:.1%} 低于整体，'
                         f'建议复核取值或改用其他标签。')
    hc = summary.get("整体转化率", 0)
    lines.append(f'整体转化率 {hc:.1%}；若需扩大人群，优先放宽低转化率规则的条件而非删除高转化规则。')
    return lines


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def export_report_excel(summary: dict, group_cmp: dict, rule_perf: pd.DataFrame,
                        hitcount: pd.DataFrame, suggestions: list,
                        plan: dict, selected_df: pd.DataFrame,
                        events: pd.DataFrame, ctrl_events: pd.DataFrame | None) -> bytes:
    buf = io.BytesIO()
    summary_df = pd.DataFrame(list(summary.items()), columns=["指标", "数值"])
    summary_df["数值"] = summary_df["数值"].apply(
        lambda v: f"{v:.4f}" if isinstance(v, float) else v)
    cmp_df = pd.DataFrame([
        ("圈选组转化率", f'{group_cmp.get("圈选组转化率", 0):.4f}'),
        ("对照组转化率（同规模随机）", f'{group_cmp.get("对照组转化率", 0):.4f}'),
        ("提升倍数", "∞" if group_cmp.get("提升倍数") == float("inf")
         else f'{group_cmp.get("提升倍数", 0):.2f}'),
        ("对照组人数", group_cmp.get("对照组人数", 0)),
    ], columns=["对比指标", "数值"])
    groups = plan.get("条件组") or [plan.get("圈选规则") or []]
    groups_txt = " ∪ ".join(
        "(" + " ∩ ".join(tag_system.rule_text(r) for r in g) + ")" for g in groups)
    plan_df = pd.DataFrame({
        "方案名": [plan.get("方案名", "")],
        "条件组（组内∩、组间∪）": [groups_txt],
        "排除规则（补集）": ["；".join(tag_system.rule_text(r) for r in plan.get("排除规则", []))],
        "方案理由": [plan.get("方案理由", "")],
    })
    sugg_df = pd.DataFrame({"序号": range(1, len(suggestions) + 1), "建议": suggestions})
    sheets = {"汇总指标": summary_df, "圈选与对照对比": cmp_df,
              "分规则贡献": rule_perf, "命中规则数分组": hitcount,
              "圈选方案": plan_df, "圈选名单": selected_df,
              "推流事件明细": events}
    if ctrl_events is not None and len(ctrl_events):
        sheets["对照组事件"] = ctrl_events
    sheets["结论与建议"] = sugg_df
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()
