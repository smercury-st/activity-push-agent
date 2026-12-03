# -*- coding: utf-8 -*-
"""通用打标引擎（v2.1：AI 打标兜底路径的规则解释器）。

主流程中用户标签由数据平台导入（已打标数据直接圈选）；本引擎仅在
用户上传原始行为数据时作为兜底：AI（Prompt B）产出打标规则表，
本引擎解释执行。规则类型：
- 等级：字段加权评分 → 高/中/低（负权重=反向）
- 数值：直取 / 字段A÷字段B(×100) / 距今天数
- 类别：直接取字段值（含布尔/等级/时段枚举的直取）
- 多值：取字段值并按分隔符归一（顿号分隔，命中任一即选中）
- 时段：由区间/时间字段推断 早/中/晚
置信度：字段原生 1.0；被缺失填充/部分缺列 0.5；代理推断 0.3。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import data_utils

LEVELS = ["高", "中", "低"]


def _norm(s: pd.Series) -> pd.Series:
    if s.isna().all() or (s.max() == s.min()):
        return pd.Series(0.5, index=s.index)
    return (s - s.min()) / (s.max() - s.min())


def _level(score: float) -> str:
    return "高" if score > 0.66 else ("中" if score > 0.33 else "低")


_PERIODS = {"早": (6, 12), "中": (12, 18), "晚": (18, 24)}
_DT_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _period_from_value(v) -> str:
    s = str(v).strip()
    if s in ("", "未知", "nan", "NaT"):
        return "未知"
    m = re.search(r"[0-2]?\d[:：时]", s)
    if _DT_RE.search(s) and m:  # 时间戳取小时
        h = int(re.match(r"[0-2]?\d", m.group(0)).group(0))
        return _hour_bucket(h)
    try:  # "20-23" 区间
        a, b = (int(x) for x in s.split("-"))
        b = 24 if b == 0 else b
        if a >= b:
            return "未知"
        best, best_ov = "晚", -1.0
        for name, (lo, hi) in _PERIODS.items():
            ov = max(0, min(b, hi) - max(a, lo))
            if ov > best_ov:
                best, best_ov = name, ov
        return best if best_ov > 0 else "未知"
    except ValueError:
        for cn, name in (("早", "早"), ("上午", "早"), ("中", "中"), ("午", "中"), ("下午", "中"), ("晚", "晚"), ("夜", "晚")):
            if cn in s:
                return name
        return "未知"


def _hour_bucket(h: int) -> str:
    if 6 <= h < 12:
        return "早"
    if 12 <= h < 18:
        return "中"
    return "晚"


def _num_series(df: pd.DataFrame, field: str) -> pd.Series | None:
    if field not in df.columns:
        return None
    s = df[field]
    if not pd.api.types.is_numeric_dtype(s):
        s = s.map(data_utils.to_number)
    if s.isna().all():
        return None
    if s.isna().any():
        s = s.fillna(s.median())
    return s


def _days_since(df: pd.DataFrame, field: str) -> pd.Series | None:
    ts = pd.to_datetime(df[field], errors="coerce")
    if ts.isna().all():
        return None
    return (pd.Timestamp.now().normalize() - ts.fillna(ts.median())).dt.days


def tag_users_generic(df: pd.DataFrame, filled_map: dict, rules: dict,
                      dims: list | None = None):
    """解释执行规则表，为每位用户生成标签。

    rules: {标签: 规则}（仅含“可支持”标签）；返回 (tags_long, tags_wide, user_tags)。
    """
    dims = list(dims) if dims else list(rules.keys())
    long_rows: list[dict] = []
    user_tags: dict[str, dict] = {u: {} for u in df["user_id"]}

    for name in dims:
        rule = rules.get(name)
        if not rule:
            continue
        rtype = rule.get("类型", "类别")
        rule_conf = float(rule.get("置信度", 1.0))
        rule_src = rule.get("来源", "规则")

        if rtype == "等级":
            fw = {f: float(w) for f, w in (rule.get("字段权重") or {}).items()}
            series = {f: (s, w) for f, w in fw.items() if (s := _num_series(df, f)) is not None}
            if not series:
                continue
            partial = len(series) < len(fw)
            wsum = sum(abs(w) for _s, w in series.values()) or 1.0
            for i in df.index:
                uid = df.at[i, "user_id"]
                score = sum(abs(w) * (float(s[i]) if w > 0 else 1.0 - float(s[i]))
                            for s, w in series.values()) / wsum
                filled = filled_map.get(uid, set())
                if any(f in filled for f in series) or partial:
                    conf, src = 0.5, "缺失降级"
                else:
                    conf, src = rule_conf, rule_src
                user_tags[uid][name] = (_level(score), min(conf, rule_conf), src)

        elif rtype == "数值":
            formula = rule.get("公式", "直取")
            s = None
            if formula == "直取":
                s = _num_series(df, rule.get("字段", ""))
            elif "/" in str(formula):
                a, b = str(formula).split("/", 1)
                sa, sb = _num_series(df, a.strip()), _num_series(df, b.strip())
                if sa is not None and sb is not None:
                    s = (sa / sb.replace(0, np.nan) * 100).fillna(0).round(1)
            elif formula == "距今天数":
                s = _days_since(df, rule.get("字段", ""))
            if s is None:
                continue
            f = rule.get("字段", "")
            for i in df.index:
                uid = df.at[i, "user_id"]
                conf = 0.5 if f in filled_map.get(uid, set()) else 1.0
                user_tags[uid][name] = (float(s[i]), min(conf, rule_conf), "规则" if conf == 1.0 else "缺失降级")

        elif rtype == "多值":
            f = rule.get("字段", "")
            sep = rule.get("分隔符", "、")
            if f not in df.columns:
                continue
            for i in df.index:
                uid = df.at[i, "user_id"]
                v = df.at[i, f]
                if pd.isna(v) or str(v).strip() in ("", "未知"):
                    user_tags[uid][name] = ("未知", 0.0, "缺失")
                else:
                    vals, seen = [], set()
                    for p in re.split(r"[、,，;；]+", str(v)):
                        p = p.strip()
                        if p and p not in seen:
                            seen.add(p)
                            vals.append(p)
                    conf = 0.5 if f in filled_map.get(uid, set()) else 1.0
                    user_tags[uid][name] = (sep.join(vals), conf, "规则" if conf == 1.0 else "缺失降级")

        elif rtype == "时段":
            f, bf = rule.get("字段", ""), rule.get("备用字段", "")
            bf_num = _num_series(df, bf) if bf else None
            med = float(bf_num.median()) if bf_num is not None else None
            for i in df.index:
                uid = df.at[i, "user_id"]
                if f in df.columns:
                    p = _period_from_value(df.at[i, f])
                    if p != "未知":
                        user_tags[uid][name] = (p, 1.0, "规则")
                        continue
                if bf_num is not None and med is not None:
                    val = "晚" if bf_num[i] >= med else "未知"
                    user_tags[uid][name] = (val, 0.3 if val != "未知" else 0.0, "AI推断(模拟)")
                elif bf in df.columns:
                    p = _period_from_value(df.at[i, bf])
                    user_tags[uid][name] = (p, 0.3, "AI推断(模拟)") if p != "未知" else ("未知", 0.0, "缺失")
                else:
                    user_tags[uid][name] = ("未知", 0.0, "缺失")

        else:  # 类别（含布尔/枚举直取）
            f = rule.get("字段", "")
            if f not in df.columns:
                continue
            for i in df.index:
                uid = df.at[i, "user_id"]
                v = df.at[i, f]
                if pd.isna(v) or str(v).strip() in ("", "未知", "nan"):
                    user_tags[uid][name] = ("未知", 0.0, "缺失")
                else:
                    conf = 0.5 if f in filled_map.get(uid, set()) else 1.0
                    user_tags[uid][name] = (str(v).strip(), conf, "规则" if conf == 1.0 else "缺失降级")

    for uid, tags in user_tags.items():
        for name, (v, c, s) in tags.items():
            long_rows.append({"用户ID": uid, "标签": name, "值": v,
                              "置信度": c, "来源": s})
    tags_long = pd.DataFrame(long_rows)
    wide = rebuild_wide(user_tags, [d for d in dims if d in rules])
    return tags_long, wide, user_tags


def rebuild_wide(user_tags: dict, dims: list) -> pd.DataFrame:
    wide = pd.DataFrame({"用户ID": list(user_tags.keys())})
    for name in dims:
        wide[name] = [user_tags[u].get(name, ("未知", 0.0, ""))[0] for u in wide["用户ID"]]
        wide[f"{name}_置信度"] = [user_tags[u].get(name, ("未知", 0.0, ""))[1] for u in wide["用户ID"]]
    return wide


def rules_to_table(rules: dict) -> pd.DataFrame:
    rows = []
    for name, r in rules.items():
        rtype = r.get("类型", "类别")
        if rtype == "等级":
            detail = "、".join(f"{f}（权重{float(w):+.1f}，{'正向' if float(w) > 0 else '反向'}）"
                               for f, w in (r.get("字段权重") or {}).items())
            detail = f"加权评分：{detail}"
        elif rtype == "数值":
            detail = f'字段「{r.get("字段", "")}」，公式：{r.get("公式", "直取")}'
        elif rtype == "多值":
            detail = f'取字段「{r.get("字段", "")}」，按「{r.get("分隔符", "、")}」拆分归一'
        elif rtype == "时段":
            detail = f'由「{r.get("字段", "")}」推断时段'
            if r.get("备用字段"):
                detail += f'，缺失时用「{r["备用字段"]}」推断'
        else:
            detail = f'直接取字段「{r.get("字段", "")}」的取值'
        rows.append({"标签": name, "类型": rtype, "打标规则": detail})
    return pd.DataFrame(rows)
