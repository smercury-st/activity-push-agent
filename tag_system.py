# -*- coding: utf-8 -*-
"""标签体系 v2.1 —— 全局唯一定义。

供三处共用：
1. llm.py 的 prompt 注入（tag_library_text）
2. selector.py 的规则校验与执行（类型决定运算符）
3. gen_data.py 的演示数据生成（列与取值口径）
"""
import re

# 运算符按标签类型自动适配
OPERATORS_BY_TYPE = {
    "等级": ["等于", "不等于"],
    "类别": ["等于", "不等于"],
    "布尔": ["等于", "不等于"],
    "时段": ["等于", "不等于"],
    "数值": ["≥", "≤", "介于"],
    "多值": ["包含任一", "不包含任一"],
}

LEVEL_VALUES = ["高", "中", "低"]
PERIOD_VALUES = ["早", "中", "晚"]
BOOL_VALUES = ["开", "关"]

# 两级品类清单（多值标签统一口径；一级类目用于圈选值）
CATEGORY_TREE = {
    "3C数码": ["手机", "电脑平板", "相机", "耳机音频", "智能穿戴", "游戏设备"],
    "服饰内衣": ["男装", "女装", "内衣家居服", "童装"],
    "鞋靴箱包": ["运动鞋", "皮鞋", "箱包"],
    "美妆个护": ["彩妆", "护肤", "洗护", "香水"],
    "食品生鲜": ["零食", "粮油", "生鲜", "酒水饮料", "滋补保健"],
    "母婴童装": ["奶粉辅食", "纸尿裤", "玩具", "童书"],
    "运动户外": ["运动器械", "健身服饰", "户外露营", "骑行"],
    "家居家装": ["家具", "家纺", "厨具", "收纳清洁"],
    "家用电器": ["大家电", "小家电", "厨电"],
    "图书文娱": ["图书", "乐器", "文创"],
    "珠宝配饰": ["黄金珠宝", "饰品", "钟表眼镜"],
    "宠物用品": ["主粮", "宠物用品", "宠物医疗"],
    "汽车用品": ["汽车用品"],
    "医药健康": ["医药健康"],
    "虚拟充值": ["虚拟充值"],
}
ALL_CATEGORIES = list(CATEGORY_TREE.keys())

ORDER_CHANNELS = ["直播间", "搜索", "推荐流", "常买店铺复购", "购物车",
                  "优惠券落地页", "内容种草", "分享链接", "比价渠道", "线下扫码"]
USER_STATUS = ["新注册", "首购", "复购", "沉睡", "流失预警", "已流失"]
MEMBER_LEVELS = ["普通", "高级", "VIP"]
REACH_CHANNELS = ["App推送", "短信", "小程序订阅消息", "邮件"]

# 标签库：分组 → 标签定义
TAG_GROUPS = [
    ("人口属性", [
        {"名称": "性别", "类型": "类别", "取值": ["男", "女", "未知"]},
        {"名称": "年龄", "类型": "数值", "说明": "0-120；圈选支持“介于”，上限留空=无穷"},
        {"名称": "常住地区", "类型": "类别", "说明": "省/市/区县"},
        {"名称": "最近上线地区", "类型": "类别", "说明": "省/市/区县"},
    ]),
    ("消费能力", [
        {"名称": "消费弹性", "类型": "等级", "取值": LEVEL_VALUES,
         "说明": "对价格的敏感程度，弹性低=不挑价"},
    ]),
    ("品类偏好", [
        {"名称": "最常购买品类", "类型": "多值", "取值": ALL_CATEGORIES},
        {"名称": "次选购买品类", "类型": "多值", "取值": ALL_CATEGORIES},
        {"名称": "最近一次购买品类", "类型": "多值", "取值": ALL_CATEGORIES},
    ]),
    ("活跃行为", [
        {"名称": "活跃时间", "类型": "时段", "取值": PERIOD_VALUES},
        {"名称": "最近活跃时间", "类型": "时段", "取值": PERIOD_VALUES},
        {"名称": "30日内购买次数", "类型": "数值", "说明": "整数"},
        {"名称": "30日内登录次数", "类型": "数值", "说明": "整数"},
        {"名称": "距上次购买天数", "类型": "数值", "说明": "整数，越小越近"},
    ]),
    ("触达", [
        {"名称": "触达渠道偏好", "类型": "类别", "取值": REACH_CHANNELS},
        {"名称": "推送权限", "类型": "布尔", "取值": BOOL_VALUES},
    ]),
    ("风险与价值", [
        {"名称": "退货率", "类型": "数值", "说明": "百分比 0-100"},
        {"名称": "仅退款率", "类型": "数值", "说明": "百分比 0-100"},
        {"名称": "会员等级", "类型": "类别", "取值": MEMBER_LEVELS},
        {"名称": "用户状态", "类型": "类别", "取值": USER_STATUS},
        {"名称": "注册天数", "类型": "数值", "说明": "整数"},
    ]),
    ("社交与内容", [
        {"名称": "关注的店铺", "类型": "多值", "说明": "店铺名，顿号分隔"},
        {"名称": "分享率", "类型": "数值", "说明": "百分比 0-100 = 分享次数/参与可分享活动次数"},
        {"名称": "下单渠道", "类型": "类别", "取值": ORDER_CHANNELS},
        {"名称": "喜欢的IP", "类型": "多值", "说明": "电影/剧集/动漫/小说/游戏名，顿号分隔，命中任一即选中"},
    ]),
    ("线下场景", [
        {"名称": "常去商圈/门店", "类型": "多值", "说明": "商圈或门店名，顿号分隔"},
        {"名称": "到店频率", "类型": "等级", "取值": LEVEL_VALUES, "说明": "按月到店次数分档"},
        {"名称": "常驻3km内偏好品类", "类型": "多值", "取值": ALL_CATEGORIES},
    ]),
]

# 便于按名称查找
TAG_INDEX = {t["名称"]: t for _g, tags in TAG_GROUPS for t in tags}


def get_tag(name: str):
    return TAG_INDEX.get(name)


def tag_library_text() -> str:
    """把标签库渲染为 prompt 注入文本。"""
    lines = []
    for group, tags in TAG_GROUPS:
        items = []
        for t in tags:
            if "取值" in t:
                items.append(f'{t["名称"]}（{t["类型"]}：{"、".join(map(str, t["取值"]))}）')
            else:
                items.append(f'{t["名称"]}（{t["类型"]}：{t.get("说明", "")}）')
        lines.append(f"- {group}：" + "；".join(items))
    return "\n".join(lines)


def validate_rule(rule: dict):
    """校验一条圈选规则的合法性。返回 (ok, 规范化后的规则或错误信息)。"""
    if not isinstance(rule, dict):
        return False, "规则必须是对象"
    name = str(rule.get("标签", "")).strip()
    tag = get_tag(name)
    if not tag:
        return False, f"标签「{name}」不在标签库中"
    op = str(rule.get("运算符", "")).strip()
    if op not in OPERATORS_BY_TYPE[tag["类型"]]:
        return False, f"标签「{name}」类型为{tag['类型']}，不支持运算符「{op}」"
    r = {"标签": name, "运算符": op}
    t = tag["类型"]
    if t == "数值":
        if op == "介于":
            try:
                lo = rule.get("最小", 0)
                r["最小"] = float(lo) if lo is not None else 0.0
                hi = rule.get("最大", None)
                r["最大"] = None if hi in (None, "", "无穷", "∞") else float(hi)
            except (TypeError, ValueError):
                return False, f"标签「{name}」的介于范围必须是数字"
        else:
            try:
                r["值"] = float(rule.get("值"))
            except (TypeError, ValueError):
                return False, f"标签「{name}」是数值标签，值必须是数字"
    else:
        val = rule.get("值")
        if val is None or str(val).strip() == "":
            return False, f"标签「{name}」缺少值"
        r["值"] = str(val).strip()
        if t in ("等级", "时段", "布尔") and r["值"] not in (tag.get("取值") or []):
            return False, f"标签「{name}」取值只能是：{'、'.join(tag['取值'])}"
    return True, r


def rule_text(rule: dict) -> str:
    """规则转可读文本（界面与日志用）。"""
    if rule.get("运算符") == "介于":
        hi = rule.get("最大")
        hi_txt = "∞" if hi is None else hi
        return f'{rule["标签"]} 介于 {rule.get("最小", 0)}~{hi_txt}'
    return f'{rule["标签"]} {rule["运算符"]} {rule.get("值", "")}'


def _clean_str(x, limit=150):
    """None/空值清洗为安全字符串（云端返回 null 时不再显示 None）。"""
    s = "" if x is None else str(x).strip()
    return s[:limit]


def sanitize_plan(plan: dict, df=None):
    """整体校验 AI 生成的方案（条件组结构：组内交集、组间并集）。

    df 传入已导入数据时，额外校验：① 类别/多值标签的取值必须在数据真实取值中
    （子串双向匹配）；② 等级/时段标签的取值必须在枚举内。
    不满足的规则剔除并记录。返回 (规范方案, 错误列表)。
    """
    errors = []
    seen = set()  # 同一标签全方案仅允许一个条件（圈选+排除全局查重）

    # 数据真实取值索引：{标签名: set(去重取值)}——AI 给出的取值必须来自这里
    data_vals = {}
    if df is not None:
        for col in df.columns:
            if col in ("处理说明", "命中规则数", "响应倾向"):
                continue
            ss = df[col].dropna().astype(str)
            ss = ss[~ss.eq("未知")]
            if ss.empty:
                continue
            vals = set()
            for cell in ss:
                vals.update(v.strip() for v in re.split(r"[、,，;；/]+", cell) if v.strip())
            vals.discard("")
            data_vals[col] = vals

    def _sanitize_group(rules_raw, seen=None):
        grp = []
        for rule in rules_raw or []:
            ok, r = validate_rule(rule)
            if not ok:
                errors.append(_clean_str(r, 80) or "无效规则已剔除")
                continue
            if seen is not None and r["标签"] in seen:
                errors.append(f'标签「{r["标签"]}」重复出现，已保留首个条件')
                continue
            # 取值必须存在于数据真实取值中（子串双向匹配，容忍全称/简称）
            vals = data_vals.get(r["标签"])
            if vals:
                tgt = str(r.get("值", "")).strip()
                parts = [p.strip() for p in re.split(r"[、,，;；/]+", tgt) if p.strip()] or [tgt]
                bad = [p for p in parts
                       if p not in vals and not any(p in v or v in p for v in vals)]
                if bad:
                    errors.append(f'标签「{r["标签"]}」的取值「{"、".join(bad)}」'
                                  f'不在数据中（数据实际取值：{"、".join(sorted(vals)[:6])}…），规则已剔除')
                    continue
            if seen is not None:
                seen.add(r["标签"])
            grp.append(r)
        return grp

    raw_groups = plan.get("条件组")
    if not raw_groups:  # 兼容旧平铺格式
        raw_groups = [plan.get("圈选规则") or []]
    groups = []
    for g in raw_groups:
        if isinstance(g, list):
            grp = _sanitize_group(g, seen=set())
            if grp:
                groups.append(grp)
    if not groups:
        errors.append("条件组为空或全部无效")
        return None, errors

    jd = plan.get("活动解读") or {}
    if not isinstance(jd, dict):
        jd = {}
    out = {"方案名": _clean_str(plan.get("方案名"), 30) or "未命名方案",
           "活动解读": {k: _clean_str(v, 80) for k, v in jd.items()},
           "条件组": groups,
           "排除规则": _sanitize_group(plan.get("排除规则"), seen=set())[:3],
           "风险与假设": [_clean_str(x, 80) for x in (plan.get("风险与假设") or [])
                        if _clean_str(x)][:5],
           "方案理由": _clean_str(plan.get("方案理由")),
           "来源": _clean_str(plan.get("来源"))}
    if _clean_str(plan.get("调整说明")):
        out["调整说明"] = _clean_str(plan.get("调整说明"), 120)
    return out, errors


def data_tag_summary(df, max_values: int = 8) -> str:
    """从上传数据中识别标签列及其去重取值，渲染为 prompt 注入文本。

    供 plan/tag-check prompt 使用：告诉 AI 该数据里实际有哪些标签、
    每个标签下有哪些真实取值（替代固定标签库，体现数据通用性）。
    """
    import pandas as pd
    lines = []
    for col in df.columns:
        if col in ("处理说明", "命中规则数", "响应倾向", "用户ID", "user_id"):
            continue  # 主键列不进 prompt（1000 个取值只会浪费 token）
        s = df[col].dropna().astype(str)
        if s.empty or s.eq("未知").all():
            continue
        # 多值列（含分隔符）拆开展开取值
        if pd.api.types.is_numeric_dtype(df[col]):
            snum = df[col].dropna()
            lines.append(f"- {col}（数值型，取值范围 {snum.min()}~{snum.max()}）")
            continue
        if s.str.contains("[、,，;；/]+", regex=True).any():
            vals = set()
            for cell in s.head(500):
                vals.update(v.strip() for v in re.split(r"[、,，;；/]+", cell) if v.strip())
            vals = sorted(vals)
        else:
            vals = sorted(s.unique())
        shown = "、".join(vals)  # 文本型全量列举，不省略
        lines.append(f"- {col}（文本型）：{shown}")
    return chr(10).join(lines)


def data_values_of(df, label: str) -> list:
    """返回数据中该标签列的真实去重取值（多值列拆分；列缺失返回空）。"""
    if df is None or label not in df.columns:
        return []
    s = df[label].dropna().astype(str)
    s = s[~s.eq("未知")]
    vals = set()
    for cell in s.head(800):
        vals.update(v.strip() for v in re.split(r"[、,，;；/]+", cell) if v.strip())
    vals.discard("")
    return sorted(vals)
