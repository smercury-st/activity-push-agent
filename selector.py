# -*- coding: utf-8 -*-
"""规则圈选引擎（v2.2：条件组结构）。

集合运算语义：
- **条件组**：组内规则取**交集**（同时满足）；组与组之间取**并集**（任一组命中即入选）
  例：[年龄 18~50 ∩ 性别=女] ∪ [最常购买品类 包含任一 3C数码]
- **排除规则 = 补集**：从圈选结果中剔除满足条件的人
条件确定 ⇒ 用户集合 100% 确定（无概率成分）。

多值标签为“命中任一即选中”（OR）语义：单元格按分隔符拆成集合，
与目标值集合求交，非空即命中；另做子串兜底以容忍轻微写法差异。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import data_utils
import tag_system

_SPLIT_RE = re.compile(r"[、,，;；/]+")


def _split_multi(s) -> set:
    return {p.strip() for p in _SPLIT_RE.split(str(s)) if p.strip()}


def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    if not pd.api.types.is_numeric_dtype(s):
        s = s.map(data_utils.to_number)
    return s


def apply_rule(df: pd.DataFrame, rule: dict) -> pd.Series:
    """执行单条规则，返回布尔掩码（列缺失时返回全 False）。"""
    tag = tag_system.get_tag(rule["标签"])
    col = rule["标签"]
    if col not in df.columns or tag is None:
        return pd.Series(False, index=df.index)
    op = rule["运算符"]
    t = tag["类型"]
    if t == "数值":
        num = _num_col(df, col)
        if op == "≥":
            return num >= float(rule["值"])
        if op == "≤":
            return num <= float(rule["值"])
        lo = float(rule.get("最小", 0) or 0)
        hi = rule.get("最大")
        hi = np.inf if hi is None else float(hi)
        return (num >= lo) & (num <= hi)
    if t == "多值":
        targets = _split_multi(str(rule["值"]))
        raw = df[col].fillna("").astype(str)
        mask = raw.apply(lambda s: bool(_split_multi(s) & targets))
        if not mask.any():
            pat = "|".join(re.escape(v) for v in targets)
            mask = raw.str.contains(pat, regex=True, na=False)
        return mask if op == "包含任一" else ~mask
    s = df[col].fillna("未知").astype(str).str.strip()
    target = str(rule["值"]).strip()
    # 类别值子串匹配：目标值是单元格值的子串（或反之）即视为相等，
    # 例：条件“武汉”命中单元格“武汉市洪山区”；“男”命中“男”
    eq = s.apply(lambda v: target in v or v in target)
    return eq if op == "等于" else ~eq


def select_users(df: pd.DataFrame, groups: list, exclude_rules: list | None = None) -> dict:
    """执行整套圈选方案。

    groups: 条件组列表 [[rule, ...], ...]（组内交集、组间并集）；
    兼容旧平铺格式 [rule, ...]（视为单一条件组）。
    返回：selected（附 命中规则数/响应倾向）、总数、入选人数、
    规则命中（平铺 + 各组命中）、缺失标签列、规则掩码。
    """
    if groups and isinstance(groups[0], dict):
        groups = [groups]
    exclude_rules = exclude_rules or []
    missing_cols = sorted({r["标签"] for g in groups for r in g
                           if r["标签"] not in df.columns}
                          | {r["标签"] for r in exclude_rules
                             if r["标签"] not in df.columns})

    rule_masks = {}        # 平铺：规则文本 → 掩码（供分规则贡献分析）
    group_hit_counts = {}  # 各组命中人数
    final = pd.Series(False, index=df.index)
    for gi, grp in enumerate(groups):
        masks_in = {tag_system.rule_text(r): apply_rule(df, r) for r in grp}
        rule_masks.update(masks_in)
        gmask = pd.DataFrame(masks_in).all(axis=1)  # 组内交集
        final = final | gmask                        # 组间并集
        group_hit_counts[f"条件组{gi + 1}"] = int(gmask.sum())

    for r in exclude_rules:
        final = final & ~apply_rule(df, r)

    hit = pd.DataFrame(rule_masks)
    hit_count = hit.sum(axis=1) if len(rule_masks) else pd.Series(0, index=df.index)
    n_rules = max(sum(len(g) for g in groups), 1)
    tendency = (0.3 + 0.7 * hit_count / n_rules).clip(0, 1)
    sel = df[final].copy()
    sel["命中规则数"] = hit_count[final].values
    sel["响应倾向"] = tendency[final].round(4).values
    rule_stats = {k: int(v.sum()) for k, v in rule_masks.items()}
    rule_stats.update(group_hit_counts)
    return {"selected": sel.reset_index(drop=True),
            "总数": len(df), "入选人数": int(final.sum()),
            "规则命中": rule_stats, "缺失标签列": missing_cols,
            "规则掩码": rule_masks}
