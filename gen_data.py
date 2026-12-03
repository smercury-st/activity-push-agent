# -*- coding: utf-8 -*-
"""生成演示数据（v2.1）。

- generate_labeled_users：全标签版（27 个标签列，模拟数据平台导出的已打标数据）
- generate_users：原始行为版（供 AI 打标兜底演示）
运行：python gen_data.py [数量=1000]
"""
from __future__ import annotations

import io
import pathlib

import numpy as np
import pandas as pd

import tag_system

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

PROVINCE_CITY = ["北京市", "上海市", "广州市", "深圳市", "杭州市", "成都市",
                 "武汉市", "西安市", "南京市", "重庆市", "长沙市", "郑州市"]
DISTRICTS = ["朝阳区", "浦东新区", "天河区", "南山区", "西湖区", "锦江区",
             "洪山区", "雁塔区", "鼓楼区", "渝北区", "岳麓区", "金水区"]
SHOPS = ["华为官方旗舰店", "小米旗舰店", "优衣库旗舰店", "三只松鼠旗舰店",
         "完美日记旗舰店", "耐克旗舰店", "格力官方店", "波司登旗舰店",
         "海尔专卖店", "名创优品旗舰店"]
IPS = ["泰坦尼克号", "霸王别姬", "流浪地球", "琅琊榜", "甄嬛传", "繁花",
       "海贼王", "鬼灭之刃", "原神", "王者荣耀", "黑神话：悟空", "塞尔达传说",
       "三体", "盗墓笔记", "庆余年"]
MALLS = ["万达广场", "银泰城", "龙湖天街", "大悦城", "吾悦广场", "凯德MALL"]


def _region(rng, n):
    idx = rng.integers(0, len(PROVINCE_CITY), n)
    return np.array([f"{PROVINCE_CITY[i]}{DISTRICTS[i]}" for i in idx])


def generate_labeled_users(n: int = 1000, seed: int = 2026, dirty: bool = True) -> pd.DataFrame:
    """全标签版：27 个标签列 × n 行（模拟数据平台导出）。"""
    rng = np.random.default_rng(seed)
    latent = rng.beta(2, 2, n)  # 潜在活跃/消费力
    cats = tag_system.ALL_CATEGORIES
    p_cat = np.array([0.16, 0.10, 0.08, 0.10, 0.12, 0.06, 0.08, 0.08,
                      0.07, 0.04, 0.03, 0.03, 0.02, 0.02, 0.01])
    p_cat = p_cat / p_cat.sum()

    def multi_cat(k):
        return np.array(["、".join(rng.choice(cats, size=k, replace=False, p=p_cat))
                         for _ in range(n)])

    buy30 = rng.poisson(0.3 + 5 * latent).clip(0, 20)
    login30 = rng.poisson(2 + 30 * latent).clip(0, 90)
    days_since = np.expm1(rng.exponential(0.9, n) * (1.15 - latent)).round().astype(int).clip(0, 180)
    region = _region(rng, n)
    # 消费弹性：花钱少→弹性高（价格敏感）
    elast_score = 1 - latent + rng.normal(0, 0.15, n)
    elast = np.where(elast_score > 0.62, "高", np.where(elast_score > 0.35, "中", "低"))
    # 用户状态：由距上次购买天数与购买次数决定
    newflag = rng.random(n) < 0.5
    status = np.where(days_since > 60, "已流失",
              np.where(days_since > 30, "流失预警",
               np.where(days_since > 14, "沉睡",
                np.where(buy30 == 0, np.where(newflag, "新注册", "首购"),
                 np.where(buy30 >= 3, "复购", "首购")))))
    period = rng.choice(["早", "中", "晚"], n, p=[0.2, 0.3, 0.5])
    member = rng.choice(["普通", "高级", "VIP"], n, p=[0.7, 0.22, 0.08])

    df = pd.DataFrame({
        "用户ID": [f"U{i:04d}" for i in range(1, n + 1)],
        "性别": rng.choice(["男", "女", "未知"], n, p=[0.45, 0.5, 0.05]),
        "年龄": np.clip(rng.normal(31, 10, n).round().astype(int), 12, 80),
        "常住地区": region,
        "最近上线地区": np.where(rng.random(n) < 0.85, region, _region(rng, n)),
        "消费弹性": elast,
        "最常购买品类": multi_cat(2),
        "次选购买品类": multi_cat(1),
        "最近一次购买品类": rng.choice(cats, n, p=p_cat),
        "活跃时间": period,
        "最近活跃时间": period,  # 简化：与活跃时间一致
        "30日内购买次数": buy30,
        "30日内登录次数": login30,
        "距上次购买天数": days_since,
        "触达渠道偏好": rng.choice(tag_system.REACH_CHANNELS, n, p=[0.6, 0.15, 0.2, 0.05]),
        "推送权限": np.where(rng.random(n) < 0.94, "开", "关"),
        "退货率": np.clip(rng.exponential(4, n), 0, 60).round(1),
        "仅退款率": np.clip(rng.exponential(2, n), 0, 40).round(1),
        "会员等级": member,
        "用户状态": status,
        "注册天数": rng.integers(5, 2800, n),
        "关注的店铺": np.array(["、".join(rng.choice(SHOPS, size=int(rng.integers(1, 4)), replace=False))
                                for _ in range(n)]),
        "分享率": np.clip(rng.beta(1.5, 8, n) * 100, 0, 100).round(1),
        "下单渠道": rng.choice(tag_system.ORDER_CHANNELS, n,
                               p=[0.18, 0.16, 0.14, 0.12, 0.1, 0.1, 0.08, 0.05, 0.04, 0.03]),
        "喜欢的IP": np.array(["、".join(rng.choice(IPS, size=int(rng.integers(1, 4)), replace=False))
                               for _ in range(n)]),
        "常去商圈/门店": np.array(["、".join(rng.choice(MALLS, size=int(rng.integers(1, 3)), replace=False))
                                   for _ in range(n)]),
        "到店频率": rng.choice(["高", "中", "低"], n, p=[0.15, 0.35, 0.5]),
        "常驻3km内偏好品类": multi_cat(2),
    })
    if not dirty:
        return df
    # 少量脏数据（演示清洗与容错）
    idx = rng.choice(n, size=max(1, int(n * 0.04)), replace=False)
    df.loc[idx, "消费弹性"] = rng.choice(["高 ", "中.", np.nan], len(idx))
    idx = rng.choice(n, size=max(1, int(n * 0.03)), replace=False)
    df.loc[idx, "年龄"] = df.loc[idx, "年龄"] * 10  # 异常值
    idx = rng.choice(n, size=max(1, int(n * 0.03)), replace=False)
    df.loc[idx, "推送权限"] = np.nan
    idx = rng.choice(n, size=max(1, int(n * 0.02)), replace=False)
    df.loc[idx, "最常购买品类"] = np.nan
    return df


# ---------------- 原始行为版（供 AI 打标兜底演示，沿用旧结构） ----------------
TEMPLATE_COLUMNS = ["user_id", "age", "gender", "register_days", "login_count_30d",
                    "order_count_90d", "avg_order_amount", "last_active_days",
                    "category_pref", "active_hours"]


def generate_users(n: int = 500, seed: int = 42, dirty: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent = rng.beta(2, 2, n)
    df = pd.DataFrame({
        "user_id": [f"U{i:04d}" for i in range(1, n + 1)],
        "age": np.clip(rng.normal(30, 9, n).round().astype(int), 16, 70),
        "gender": rng.choice(["男", "女", "未知"], n, p=[0.45, 0.50, 0.05]),
        "register_days": rng.integers(15, 3000, n),
        "login_count_30d": rng.poisson(1 + 25 * latent).clip(0, 60),
        "order_count_90d": rng.poisson(0.2 + 4 * latent).clip(0, 15),
        "avg_order_amount": (np.exp(rng.normal(4.6, 0.7, n)) * (0.6 + latent))
                            .clip(20, 8000).round(1),
        "last_active_days": np.expm1(rng.exponential(0.8, n) * (1.1 - latent))
                            .round().astype(int).clip(0, 200),
        "category_pref": rng.choice(
            ["3C", "家居", "美妆", "服饰", "食品", "母婴", "手机", "家电"],
            n, p=[0.22, 0.16, 0.14, 0.14, 0.12, 0.08, 0.08, 0.06]),
        "active_hours": rng.choice(["8-12", "12-18", "18-24", "20-23", "6-10"],
                                   n, p=[0.15, 0.20, 0.35, 0.20, 0.10]),
    })
    if dirty:
        for col in ("avg_order_amount", "category_pref", "active_hours",
                    "login_count_30d", "age", "last_active_days"):
            df[col] = df[col].astype(object)
        idx = rng.choice(n, size=max(1, int(n * 0.06)), replace=False)
        for i in idx:
            df.loc[i, "avg_order_amount"] = f"{int(df.loc[i, 'avg_order_amount']):,}元"
        df.loc[rng.choice(n, size=max(1, int(n * 0.04)), replace=False), "login_count_30d"] = np.nan
        idx = rng.choice(n, size=max(1, int(n * 0.04)), replace=False)
        for i in idx:
            df.loc[i, "category_pref"] = rng.choice(["数码", "电子产品", "护肤", "零食"])
        df.loc[rng.choice(n, size=max(1, int(n * 0.05)), replace=False), "active_hours"] = "晚上"
    return df


def labeled_template_bytes() -> bytes:
    buf = io.BytesIO()
    df = generate_labeled_users(3, seed=1, dirty=False)
    desc = pd.DataFrame(
        [(t["名称"], t["类型"], "、".join(map(str, t["取值"])) if "取值" in t else t.get("说明", ""))
         for _g, tags in tag_system.TAG_GROUPS for t in tags],
        columns=["标签（列名）", "类型", "取值/说明"])
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="已打标数据模板", index=False)
        desc.to_excel(w, sheet_name="标签说明", index=False)
    return buf.getvalue()


def main(argv: list | None = None):
    import sys
    argv = argv if argv is not None else sys.argv[1:]
    n = int(argv[0]) if argv else 1000
    DATA_DIR.mkdir(exist_ok=True)
    labeled = generate_labeled_users(n)
    labeled_path = DATA_DIR / f"用户标签数据_平台导出{n}条.csv"
    labeled.to_csv(labeled_path, index=False, encoding="utf-8-sig")
    raw = generate_users(500)
    raw_path = DATA_DIR / "用户行为数据_原始500条.csv"
    raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
    tpl = DATA_DIR / "用户标签数据上传模板.xlsx"
    tpl.write_bytes(labeled_template_bytes())
    print(f"generated: {labeled_path.name} rows={n} cols={len(labeled.columns)}")
    print(f"generated: {raw_path.name} rows=500")
    print(f"generated: {tpl.name}")


if __name__ == "__main__":
    main()
