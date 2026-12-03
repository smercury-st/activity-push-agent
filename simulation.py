# -*- coding: utf-8 -*-
"""推流模拟引擎（v2.1：响应倾向版）。

圈选用户的“响应倾向”= 0.3 + 0.7×(命中规则数/规则数)，命中越多越响应。
概率模型（t 为响应倾向，含 ±5% 随机扰动）：
  P(收到)      = 0.95 ± 扰动
  P(点击|收到) = 0.10 + 0.30*t ± 扰动
  P(转化|点击) = 0.05 + 0.20*t ± 扰动

对照组：从全体未圈选用户中随机抽取同规模人群，响应倾向取随机值
（模拟“不做圈选的随机推送”），用于效果对比。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def iter_batches(selected_df: pd.DataFrame, n_batches: int = 10,
                 seed: int | None = None):
    """按批次生成模拟推流事件（列：批次/用户ID/响应倾向/已到达/已点击/已转化）。"""
    users = selected_df[["用户ID", "响应倾向"]].to_dict("records")
    n_batches = max(1, min(int(n_batches), len(users) or 1))
    splits = np.array_split(range(len(users)), n_batches)
    for bi, idxs in enumerate(splits, 1):
        rng = np.random.default_rng(None if seed is None else [int(seed), bi])
        rows = []
        for i in idxs:
            u = users[i]
            t = float(u["响应倾向"])
            noise = rng.uniform(-0.05, 0.05, 3)
            p_recv = float(np.clip(0.95 + noise[0], 0.50, 1.00))
            p_click = float(np.clip(0.10 + 0.30 * t + noise[1], 0.01, 0.95))
            p_conv = float(np.clip(0.05 + 0.20 * t + noise[2], 0.005, 0.90))
            recv = bool(rng.random() < p_recv)
            click = bool(recv and rng.random() < p_click)
            conv = bool(click and rng.random() < p_conv)
            rows.append({"批次": bi, "用户ID": u["用户ID"], "响应倾向": t,
                         "已到达": recv, "已点击": click, "已转化": conv})
        yield pd.DataFrame(rows)


def build_control_group(df_all: pd.DataFrame, selected_ids: set,
                        n: int, seed: int | None = None) -> pd.DataFrame:
    """从未圈选用户中随机抽取同规模对照组（响应倾向=随机，模拟随机推送）。"""
    rng = np.random.default_rng(seed)
    rest = df_all[~df_all["用户ID"].isin(selected_ids)].copy()
    n = min(n, len(rest))
    if n <= 0:
        return pd.DataFrame(columns=["用户ID", "响应倾向"])
    ctrl = rest.sample(n=n, random_state=rng).copy()
    ctrl["响应倾向"] = rng.uniform(0.1, 0.6, n).round(4)  # 随机推送≈低倾向
    return ctrl.reset_index(drop=True)


def run_all(selected_df: pd.DataFrame, n_batches: int = 10,
            seed: int | None = None) -> pd.DataFrame:
    parts = list(iter_batches(selected_df, n_batches, seed))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
