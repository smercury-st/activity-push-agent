# -*- coding: utf-8 -*-
"""茶话弄光谷新店开业案例：武汉本地 1000 人标签数据。

与主标签库口径完全一致（27 标签列），差异：
- 常住地区 / 最近上线地区：全部为武汉市内各区（洪山/江夏/武昌/东湖高新 等，含光谷核心区）
- 常驻3km内偏好品类：本地化茶饮/餐饮相关倾向
输出：data/用户标签数据_茶话弄武汉1000条.csv
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

import tag_system

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# 武汉各区（光谷=东湖高新区为主力区）
WUHAN_DISTRICTS = [
    "武汉市洪山区", "武汉市江夏区", "武汉市武昌区", "武汉市东湖高新区",
    "武汉市江汉区", "武汉市硚口区", "武汉市汉阳区", "武汉市青山区",
    "武汉市东西湖区", "武汉市黄陂区",
]
# 权重：光谷核心三区占大头（新店在光谷）
DIST_P = np.array([0.18, 0.14, 0.12, 0.16, 0.08, 0.06, 0.06, 0.05,
                   0.08, 0.08])
DIST_P = DIST_P / DIST_P.sum()

SHOPS = ["瑞幸咖啡光谷店", "蜜雪冰城光谷店", "茶百道江夏店", "霸王茶姬洪山店",
         "良品铺子光谷店", "周黑鸭武昌店", "CoCo都可光谷店", "书亦烧仙草江夏店"]
IPS = ["鬼灭之刃", "甄嬛传", "流浪地球", "琅琊榜", "繁花", "海贼王",
       "原神", "王者荣耀", "黑神话：悟空", "三体", "庆余年", "时光代理人"]
MALLS = ["光谷步行街", "武汉K11", "江夏永旺", "银泰创意城", "群光广场",
         "武商梦时代", "街道口商圈", "光谷天地"]
# 外卖/本地生活场景品类（与主标签库品类名解耦，体现数据通用性）
CATS = ["奶茶饮品", "蛋糕烘焙", "烧烤", "快餐简餐", "火锅冒菜", "水果生鲜",
        "日用品", "药品", "零食", "午餐晚餐", "早餐夜宵", "鲜花绿植",
        "宠物用品", "数码配件", "美妆个护"]
CAT_P = np.array([0.18, 0.10, 0.12, 0.14, 0.08, 0.08, 0.10, 0.05,
                  0.05, 0.04, 0.03, 0.01, 0.01, 0.005, 0.005])
CAT_P = CAT_P / CAT_P.sum()


def generate_wuhan_users(n: int = 1000, seed: int = 618) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent = rng.beta(2, 2, n)

    def region():
        idx = rng.choice(len(WUHAN_DISTRICTS), n, p=DIST_P)
        return np.array([WUHAN_DISTRICTS[i] for i in idx])

    home = region()
    recent_online = np.where(rng.random(n) < 0.9, home, region())
    buy30 = rng.poisson(0.3 + 5 * latent).clip(0, 20)
    login30 = rng.poisson(2 + 30 * latent).clip(0, 90)
    days_since = np.expm1(rng.exponential(0.9, n) * (1.15 - latent)).round().astype(int).clip(0, 180)

    elast_score = 1 - latent + rng.normal(0, 0.15, n)
    elast = np.where(elast_score > 0.62, "高", np.where(elast_score > 0.35, "中", "低"))
    newflag = rng.random(n) < 0.5
    status = np.where(days_since > 60, "已流失",
              np.where(days_since > 30, "流失预警",
               np.where(days_since > 14, "沉睡",
                np.where(buy30 == 0, np.where(newflag, "新注册", "首购"),
                 np.where(buy30 >= 3, "复购", "首购")))))
    period = rng.choice(["早", "中", "晚"], n, p=[0.2, 0.3, 0.5])
    member = rng.choice(["普通", "高级", "VIP"], n, p=[0.7, 0.22, 0.08])

    def multi_cat(k):
        return np.array(["、".join(rng.choice(CATS, size=k, replace=False, p=CAT_P))
                         for _ in range(n)])

    # 常驻3km内偏好品类：餐饮相关倾向（食品生鲜权重加大），贴近茶饮店场景
    nearby = rng.choice(CATS, n, p=CAT_P)

    df = pd.DataFrame({
        "用户ID": [f"W{i:04d}" for i in range(1, n + 1)],
        "性别": rng.choice(["男", "女", "未知"], n, p=[0.42, 0.53, 0.05]),
        "年龄": np.clip(rng.normal(27, 7, n).round().astype(int), 16, 60),
        "常住地区": home,
        "最近上线地区": np.where(rng.random(n) < 0.9, home, region()),
        "消费弹性": elast,
        "最常购买品类": multi_cat(2),
        "次选购买品类": multi_cat(1),
        "最近一次购买品类": rng.choice(CATS, n, p=CAT_P),
        "活跃时间": period,
        "最近活跃时间": period,
        "30日内购买次数": buy30,
        "30日内登录次数": login30,
        "距上次购买天数": days_since,
        "触达渠道偏好": rng.choice(tag_system.REACH_CHANNELS, n, p=[0.62, 0.13, 0.20, 0.05]),
        "推送权限": np.where(rng.random(n) < 0.95, "开", "关"),
        "退货率": np.clip(rng.exponential(4, n), 0, 60).round(1),
        "仅退款率": np.clip(rng.exponential(2, n), 0, 40).round(1),
        "会员等级": member,
        "用户状态": status,
        "注册天数": rng.integers(5, 2800, n),
        "关注的店铺": np.array(["、".join(rng.choice(SHOPS, size=int(rng.integers(1, 4)), replace=False))
                                for _ in range(n)]),
        "分享率": np.clip(rng.beta(1.5, 8, n) * 100, 0, 100).round(1),
        "下单渠道": rng.choice(tag_system.ORDER_CHANNELS, n,
                               p=[0.20, 0.14, 0.13, 0.12, 0.10, 0.11, 0.08, 0.06, 0.03, 0.03]),
        "喜欢的IP": np.array(["、".join(rng.choice(IPS, size=int(rng.integers(1, 4)), replace=False))
                               for _ in range(n)]),
        "常去商圈/门店": np.array(["、".join(rng.choice(MALLS, size=int(rng.integers(1, 3)), replace=False))
                                   for _ in range(n)]),
        "到店频率": rng.choice(["高", "中", "低"], n, p=[0.22, 0.40, 0.38]),
        "常驻3km内偏好品类": nearby,
    })

    # 少量脏数据（与其他演示数据一致）
    idx = rng.choice(n, size=max(1, int(n * 0.04)), replace=False)
    df.loc[idx, "消费弹性"] = rng.choice(["高 ", "中.", np.nan], len(idx))
    idx = rng.choice(n, size=max(1, int(n * 0.03)), replace=False)
    df.loc[idx, "年龄"] = df.loc[idx, "年龄"] * 10
    idx = rng.choice(n, size=max(1, int(n * 0.03)), replace=False)
    df.loc[idx, "推送权限"] = np.nan
    idx = rng.choice(n, size=max(1, int(n * 0.02)), replace=False)
    df.loc[idx, "最近一次购买品类"] = np.nan
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = generate_wuhan_users(1000)
    out = DATA_DIR / "用户标签数据_茶话弄武汉1000条.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved {out.name}: rows={len(df)} cols={len(df.columns)}")
    print("地区分布 top5:")
    print(df["常住地区"].value_counts().head(5).to_string())
