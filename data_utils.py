# -*- coding: utf-8 -*-
"""数据规范化处理模块（对应设计文档 7.5 节）。

职责：
1. 上传表字段别名归一（中文列名 → 标准字段）
2. user_id 主键校验（缺失时由页面弹窗拦截）
3. 数值字段去单位转数值、缺失填充、异常截尾（winsorize）
4. 类别字段格式归一（性别 / 品类同义词 / 活跃时段）
5. 输出“处理后数据表 + 处理说明列”与结构化处理日志（可导出）
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 字段定义
ALIAS_MAP = {
    "user_id": "user_id", "用户id": "user_id", "用户ID": "user_id",
    "id": "user_id", "uid": "user_id", "用户编号": "user_id",
    "age": "age", "年龄": "age",
    "gender": "gender", "性别": "gender",
    "register_days": "register_days", "注册天数": "register_days",
    "login_count_30d": "login_count_30d", "近30天登录次数": "login_count_30d",
    "登录次数": "login_count_30d", "近30日登录": "login_count_30d",
    "order_count_90d": "order_count_90d", "近90天下单数": "order_count_90d",
    "下单数": "order_count_90d", "下单次数": "order_count_90d", "近90日订单": "order_count_90d",
    "avg_order_amount": "avg_order_amount", "客单价": "avg_order_amount",
    "平均客单价": "avg_order_amount", "平均订单金额": "avg_order_amount",
    "last_active_days": "last_active_days", "最近活跃距今天数": "last_active_days",
    "最近活跃天数": "last_active_days", "距最近活跃天数": "last_active_days",
    "category_pref": "category_pref", "偏好品类": "category_pref",
    "品类偏好": "category_pref", "品类": "category_pref",
    "最近一次购买品类": "category_pref", "最近购买品类": "category_pref",
    "最近一次购买类目": "category_pref", "购买品类": "category_pref",
    "active_hours": "active_hours", "活跃时段": "active_hours",
}

NUMERIC_FIELDS = ["age", "register_days", "login_count_30d",
                  "order_count_90d", "avg_order_amount", "last_active_days"]
CATEGORY_FIELDS = ["gender", "category_pref", "active_hours"]
FIELDS_ALL = ["user_id"] + NUMERIC_FIELDS + CATEGORY_FIELDS

# 字段 → 受影响标签（用于处理日志中的说明）
FIELD_IMPACT = {
    "avg_order_amount": "消费力",
    "order_count_90d": "消费力",
    "login_count_30d": "活跃度/流失风险",
    "last_active_days": "活跃度/流失风险",
    "category_pref": "品类兴趣",
    "active_hours": "活跃时段",
    "age": "—", "gender": "—", "register_days": "—",
}

CATEGORY_SYNONYMS = {
    "数码": "3C", "电子产品": "3C", "电子": "3C", "手机数码": "3C", "3c": "3C",
    "家用电器": "家电", "电器": "家电",
    "护肤": "美妆", "彩妆": "美妆", "化妆品": "美妆",
    "服装": "服饰", "鞋包": "服饰",
    "食品饮料": "食品", "零食": "食品",
}

GENDER_MAP = {"男": "男", "M": "男", "m": "男", "male": "男",
              "女": "女", "F": "女", "f": "女", "female": "女"}

# 中文时段 → 标准“起-止”区间
PERIOD_CN = {"早上": "6-12", "上午": "6-12", "早间": "6-12",
             "下午": "12-18", "午后": "12-18",
             "晚上": "18-24", "晚间": "18-24", "夜间": "18-24", "夜晚": "18-24"}

LOG_COLUMNS = ["user_id", "字段", "原始值", "处理动作", "处理后值", "影响的标签", "置信度调整"]


# ---------------------------------------------------------------- 基础工具
def _log(user_id, field, raw, action, new, impact=None, conf="—"):
    return {"user_id": user_id, "字段": field, "原始值": str(raw),
            "处理动作": action, "处理后值": str(new),
            "影响的标签": impact or FIELD_IMPACT.get(field, "—"), "置信度调整": conf}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """列名别名归一：中文列名 / 大小写变体 → 标准字段名。"""
    rename = {}
    for col in df.columns:
        key = str(col).strip()
        std = ALIAS_MAP.get(key) or ALIAS_MAP.get(key.lower())
        rename[col] = std or col
    return df.rename(columns=rename)


def to_number(v):
    """去单位转数值：'1,200元' → 1200.0；无法解析返回 NaN。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip()
    if s in ("", "-", "无", "缺失", "unknown", "nan", "NaN", "None", "NULL"):
        return np.nan
    s = re.sub(r"[￥¥,，\s]", "", s)
    s = re.sub(r"(元|次|天|岁|件|人|个月)$", "", s)
    try:
        return float(s)
    except ValueError:
        return np.nan


def normalize_category_pref(v) -> str:
    """品类归一：按分隔符拆分、同义词映射、去重。缺失 → 'unknown'。"""
    if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
        return "未知"
    parts = re.split(r"[,，、/|]+", str(v).strip())
    parts = [CATEGORY_SYNONYMS.get(p.strip(), p.strip()) for p in parts if p.strip()]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return ",".join(out) if out else "未知"


def normalize_active_hours(v) -> str:
    """活跃时段归一为“起-止”24h 制。支持 '20:00-23:00'、'晚上' 等写法。"""
    if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
        return "未知"
    s = str(v).strip()
    for cn, rng in PERIOD_CN.items():
        if cn in s:
            return rng
    s = s.replace("：", ":")
    m = re.search(r"(\d{1,2})\s*[-~至到]\s*(\d{1,2})", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        a, b = min(a, 23), min(b, 24)
        if a >= b:
            a, b = b - 1, b if b > 0 else 24
        return f"{a}-{b}"
    m2 = re.match(r"^(\d{1,2})(:00)?$", s)
    if m2:
        h = min(int(m2.group(1)), 21)
        return f"{h}-{min(h + 3, 24)}"
    return "未知"


def normalize_gender(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
        return "未知"
    return GENDER_MAP.get(str(v).strip(), "未知")


def load_upload(fileobj) -> pd.DataFrame:
    """读取上传文件（CSV / Excel），CSV 自动尝试 utf-8-sig 与 gbk。"""
    name = getattr(fileobj, "name", "")
    if name.lower().endswith(".csv"):
        try:
            return pd.read_csv(fileobj, encoding="utf-8-sig")
        except UnicodeDecodeError:
            fileobj.seek(0)
            return pd.read_csv(fileobj, encoding="gbk")
    return pd.read_excel(fileobj)


def informative_columns(df: pd.DataFrame) -> list:
    """返回“有实际信息”的列：整列缺失（全 NaN）或全为“未知”的列不算可用字段。"""
    out = []
    for c in df.columns:
        if c == "处理说明":
            continue
        s = df[c]
        if s.isna().all():
            continue
        if s.astype(str).eq("未知").all():
            continue
        out.append(c)
    return out


def check_primary_key(df: pd.DataFrame):
    """主键校验：df 需先做过列名归一。返回 (是否通过, 提示信息)。"""
    if "user_id" not in df.columns:
        return False, ("检测到上传数据缺少主键列 user_id（用户id）。"
                       "user_id 是唯一必需字段，请核对上传模板后重新上传。")
    return True, ""


# ---------------------------------------------------------------- 主流程
def normalize_data(df_raw: pd.DataFrame):
    """执行完整的数据规范处理。

    返回 (processed_df, log_df, meta, filled_map)：
    - processed_df: 处理后的数据表（含“处理说明”列）
    - log_df:       结构化处理日志（对应文档 7.5 处理说明表）
    - meta:         整列缺失列 / 未识别列 / 行剔除与去重统计
    - filled_map:   {user_id: {被缺失填充的字段}}，供打标算法降置信度
    """
    log_rows: list[dict] = []
    filled_map: dict[str, set] = {}
    df = normalize_columns(df_raw.copy())

    unknown_cols = [c for c in df.columns if c not in FIELDS_ALL]
    missing_columns = [f for f in FIELDS_ALL if f != "user_id" and f not in df.columns]
    for f in missing_columns:
        df[f] = np.nan
        log_rows.append(_log("（全表）", f, "列不存在",
                             "整列缺失 → 保留空值，打标算法自动降级", "NaN",
                             conf="按 7.6 节降级策略（0.5 / 0.3）"))

    # ---- user_id 行级清洗（空值剔除、去重） ----
    dropped = dup = 0
    if "user_id" in df.columns:
        df["user_id"] = df["user_id"].astype(str).str.strip()
        df["user_id"] = df["user_id"].replace({"nan": "", "None": "", "NaN": ""})
        blank = df["user_id"] == ""
        for idx in df.index[blank]:
            log_rows.append(_log("（该行）", "user_id", "为空", "剔除该行", "—", "—", "—"))
        dropped = int(blank.sum())
        df = df[~blank]
        dup_mask = df.duplicated("user_id", keep="first")
        for uid in df.loc[dup_mask, "user_id"]:
            log_rows.append(_log(uid, "user_id", "重复", "去重（保留首条）", uid, "—", "—"))
        dup = int(dup_mask.sum())
        df = df[~dup_mask]

    # ---- 数值字段：转数值 → 缺失填中位数 → 1%/99% 截尾 ----
    for f in NUMERIC_FIELDS:
        raw, conv = df[f], df[f].map(to_number)
        fail = raw.notna() & conv.isna()
        for idx in df.index[fail]:
            uid = df.at[idx, "user_id"]
            log_rows.append(_log(uid, f, raw[idx],
                                 "含单位/非数值 → 转数值失败，按缺失处理", "NaN",
                                 conf="1.0 → 0.5"))
            filled_map.setdefault(uid, set()).add(f)
        if conv.isna().all():
            df[f] = np.nan  # 整列缺失，保留空值交给打标降级
            continue
        med = float(conv.median())
        miss = conv.isna()
        for idx in df.index[miss]:
            uid = df.at[idx, "user_id"]
            log_rows.append(_log(uid, f, "缺失", f"填充中位数 {med:.1f}",
                                 round(med, 2), conf="1.0 → 0.5"))
            filled_map.setdefault(uid, set()).add(f)
        conv = conv.fillna(med)
        lo, hi = float(conv.quantile(0.01)), float(conv.quantile(0.99))
        out = (conv < lo) | (conv > hi)
        for idx in df.index[out]:
            uid = df.at[idx, "user_id"]
            log_rows.append(_log(uid, f, round(float(conv[idx]), 2),
                                 f"异常值截尾至 [{lo:.1f}, {hi:.1f}]",
                                 round(float(np.clip(conv[idx], lo, hi)), 2),
                                 conf="—"))
        conv = conv.clip(lo, hi)
        df[f] = conv.round().astype(int) if f != "avg_order_amount" else conv.round(1)

    # ---- 类别字段 ----
    df["gender"] = df["gender"].map(normalize_gender)

    cp = df["category_pref"]
    ncp = cp.map(normalize_category_pref)
    for idx in df.index:
        old, new = cp[idx], ncp[idx]
        uid = df.at[idx, "user_id"]
        if pd.isna(old) or not str(old).strip():
            log_rows.append(_log(uid, "category_pref", "缺失", "填充 未知",
                                 "未知", conf="1.0 → 0"))
            filled_map.setdefault(uid, set()).add("category_pref")
        elif new != old:
            log_rows.append(_log(uid, "category_pref", old, "同义词/格式归一", new))
    df["category_pref"] = ncp

    ah = df["active_hours"]
    nah = ah.map(normalize_active_hours)
    for idx in df.index:
        old, new = ah[idx], nah[idx]
        uid = df.at[idx, "user_id"]
        if pd.isna(old) or not str(old).strip():
            log_rows.append(_log(uid, "active_hours", "缺失",
                                 "填充 未知（打标时按缺失降级/模拟推断）",
                                 "未知", conf="1.0 → 0.3"))
            filled_map.setdefault(uid, set()).add("active_hours")
        elif new == "未知":
            log_rows.append(_log(uid, "active_hours", old, "无法解析 → 未知",
                                 "未知", conf="1.0 → 0.3"))
        elif new != old:
            log_rows.append(_log(uid, "active_hours", old, "格式归一", new))
    df["active_hours"] = nah

    # ---- 逐行处理说明 ----
    notes: dict[str, list] = {}
    for r in log_rows:
        if r["user_id"] not in ("（全表）", "（该行）"):
            notes.setdefault(r["user_id"], []).append(f'{r["字段"]}：{r["处理动作"]}')
    df["处理说明"] = ["；".join(notes.get(u, [])) or "无" for u in df["user_id"]]

    keep = ([c for c in FIELDS_ALL if c in df.columns]
            + [c for c in df.columns if c not in FIELDS_ALL and c != "处理说明"]
            + ["处理说明"])
    df = df[keep].reset_index(drop=True)
    log_df = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    meta = {"missing_columns": missing_columns, "unknown_cols": unknown_cols,
            "dropped_rows": dropped, "dup_rows": dup}
    return df, log_df, meta, filled_map
