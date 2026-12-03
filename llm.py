# -*- coding: utf-8 -*-
"""LLM 调用封装（v2.1：圈选方案生成 / 人数超限迭代 / 标签可行性检查）。

引擎与安全框架沿用：mock（规则引擎，离线默认）/ ollama（本地）/ api（云端 GLM）；
所有真实调用失败自动降级模拟，调用日志供页面展示，云端仅发送活动文本与
字段名/前3行示例，不上传用户明细数据。
"""
from __future__ import annotations

import json
import os
import time

import requests

import tag_system

MODE_MOCK, MODE_OLLAMA, MODE_API = "mock", "ollama", "api"
MODE_LABELS = {
    MODE_MOCK: "模拟 AI（规则引擎，离线可用）",
    MODE_OLLAMA: "Ollama 本地模型（数据不出本机）",
    MODE_API: "云端 API（智谱/DeepSeek/硅基流动/OpenRouter，仅此环节联网）",
}
LABEL2MODE = {v: k for k, v in MODE_LABELS.items()}

# 云端服务商注册表（全部 OpenAI 兼容 /chat/completions）
PROVIDERS = {
    "zhipu": {
        "名称": "智谱（推荐 glm-4-flash：永久免费）",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "推荐模型": ["glm-4-flash", "glm-4-flash-250414", "glm-5.3", "glm-4-plus"],
        "说明": "现有智谱 API Key 直接可用；glm-4-flash 免费、无限量，够本系统全部调用",
    },
    "deepseek": {
        "名称": "DeepSeek 官方（无免费版，低价按量）",
        "base_url": "https://api.deepseek.com/v1",
        "推荐模型": ["deepseek-chat", "deepseek-reasoner"],
        "说明": "需在 DeepSeek 开放平台充值（很便宜）；注意 Coding 类套餐同样不适用于 API",
    },
    "siliconflow": {
        "名称": "硅基流动（部分小模型免费）",
        "base_url": "https://api.siliconflow.cn/v1",
        "推荐模型": ["Qwen/Qwen2.5-7B-Instruct", "zai-org/GLM-4.5-Air",
                    "deepseek-ai/DeepSeek-V3.1"],
        "说明": "注册送额度，部分小模型标记免费；模型名需带机构前缀",
    },
    "openrouter": {
        "名称": "OpenRouter（:free 模型免费，限速严格）",
        "base_url": "https://openrouter.ai/api/v1",
        "推荐模型": ["z-ai/glm-4.5-air:free", "deepseek/deepseek-chat-v3-0324:free",
                    "qwen/qwen3-8b:free"],
        "说明": "模型名带 :free 即免费；每分钟次数限制较严，演示节奏放慢即可",
    },
    "custom": {
        "名称": "自定义（任意 OpenAI 兼容接口）",
        "base_url": "",
        "推荐模型": [],
        "说明": "填接口地址（如 https://xxx/v1）与模型名，兼容 OpenAI 格式即可",
    },
}


# ---------------------------------------------------------------- 传输层（沿用）
def _http_detail(r) -> str:
    try:
        err = r.json().get("error", {})
        code, msg = err.get("code", ""), err.get("message", "")
        return f"[{code}] {msg}" if code else (msg or r.text[:200])
    except Exception:
        return r.text[:200]


def _explain(status: int, detail: str) -> str:
    if status == 429:
        return ("HTTP 429 限流/额度类错误。常见原因：① 账户免费额度已用完；"
                "② 免费档位并发或频率超限；③ 短时间连续点击触发限流。"
                f"平台返回详情：{detail}")
    if status == 401:
        return f"HTTP 401：API Key 无效或格式错误。平台返回详情：{detail}"
    if status in (400, 404):
        return (f"HTTP {status}：请求参数或模型名有误。平台返回详情：{detail}")
    return f"HTTP {status}。平台返回详情：{detail}"


def _ollama_chat(prompt: str, model: str, timeout: int = 40) -> str:
    r = requests.post(
        "http://localhost:11434/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "format": "json", "stream": False},
        timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def _zhipu_chat(prompt: str, model: str, api_key: str = "",
                base_url: str = "", timeout: int = 30) -> str:
    key = api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not key:
        raise RuntimeError("未填写 API Key（也未设置环境变量 ZHIPU_API_KEY）")
    url = (base_url or "https://open.bigmodel.cn/api/paas/v4").rstrip("/") + "/chat/completions"
    last_msg = ""
    for attempt in range(3):  # 429 限流退避重试（2s、5s）
        try:
            r = requests.post(
                url, headers={"Authorization": f"Bearer {key}"},
                json={"model": model or "glm-5.3",
                      "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.2},
                timeout=timeout)
            r.raise_for_status()
            content = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
            if not content or not str(content).strip():
                raise RuntimeError("模型返回空内容（可能被内容策略拦截或模型异常）")
            return content
        except requests.HTTPError as e:
            detail = _http_detail(r)
            last_msg = _explain(r.status_code, detail)
            if r.status_code == 429 and attempt < 2:
                time.sleep(2 + 3 * attempt)
                continue
            raise RuntimeError(last_msg) from e
        except requests.RequestException as e:
            raise RuntimeError(f"网络请求失败（无法连接 API 服务商）：{e}") from e
    raise RuntimeError(last_msg or "未知错误")


# ---------------------------------------------------------------- 调用日志
_CALL_LOG: list[dict] = []


def _log_call(purpose: str, ok: bool, detail: str, elapsed: float, model: str = ""):
    _CALL_LOG.insert(0, {"时间": time.strftime("%H:%M:%S"), "用途": purpose,
                         "状态": "成功" if ok else "失败", "详情": detail[:300],
                         "耗时(秒)": round(elapsed, 1), "模型": model})
    del _CALL_LOG[12:]


def get_call_log() -> list[dict]:
    return list(_CALL_LOG)


def _zhipu_chat_logged(prompt: str, purpose: str, model: str = "", api_key: str = "",
                       timeout: int = 30, base_url: str = "") -> str:
    t0 = time.time()
    try:
        out = _zhipu_chat(prompt, model, api_key, timeout=timeout, base_url=base_url)
        _log_call(purpose, True, "返回 %d 字符" % len(out), time.time() - t0, model)
        return out
    except Exception as e:
        _log_call(purpose, False, _err_brief(e), time.time() - t0, model)
        raise


def _extract_json(content: str) -> dict:
    s = content.strip().replace("```json", "").replace("```", "").strip()
    start, end = s.find("{"), s.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError("输出中未找到 JSON")
    return json.loads(s[start:end])


def _err_brief(e: Exception) -> str:
    msg = str(e).strip() or type(e).__name__
    return f"{type(e).__name__}: {msg[:180]}"


def test_api_connection(model: str, api_key: str = "", base_url: str = "") -> str:
    try:
        reply = _zhipu_chat("请只回复两个字：正常", model, api_key, timeout=15, base_url=base_url)
        return f"连接成功，模型 {model} 可用（回复：{reply[:20]}）"
    except RuntimeError as e:
        return f"连接失败：{e}"


def build_table_summary(df, max_rows: int = 3) -> str:
    import pandas as pd
    cols = []
    for c in df.columns:
        if c == "处理说明":
            continue
        kind = "数值" if pd.api.types.is_numeric_dtype(df[c]) else "文本"
        cols.append(f"{c}（{kind}）")
    sample_lines = []
    for _, r in df.head(max_rows).iterrows():
        pairs = ", ".join(f"{c}={r[c]}" for c in df.columns if c != "处理说明")
        sample_lines.append(pairs)
    return (f"共 {len(df)} 行数据，字段：{'、'.join(cols)}。"
            f"示例数据（前 {len(sample_lines)} 行）：" + " ； ".join(sample_lines))


# ================================================================ Prompt A：圈选方案生成
PLAN_PROMPT = """# 角色
你是一名资深电商平台活动运营专家，精通用户标签体系与人群圈选。
你有 10 年大促与活动推流经验，擅长把活动目标翻译成可执行的标签圈选方案，
懂平衡"精准"与"覆盖"，输出的方案将被程序直接解析执行。

# 任务
根据活动信息，从可用标签库中挑选合适的标签与条件，生成一份人群圈选方案。
方案将用于活动推流：圈中的人群会收到活动推送。

# 活动信息
- 活动目标：{goal}
- 活动简介：{desc}
- 人数目标：约 {target} 人（超出过多会被系统打回要求缩减）
- 数据总人数：{n_users}
- 期望触达占比：{ratio}（人数目标 ÷ 数据总人数）
- 系统策略指令：{strategy}

# 可用标签库（只能从中选择，不得发明不存在的标签）
# ★ 当前数据实际包含的字段与真实取值——圈选条件的取值必须来自这里，与上方标签库冲突时以本节为准
{data_tags}

{tag_library}

# 工作步骤（按此思考，不要输出思考过程）
1. 从目标与简介中提取核心诉求：拉新 / 转化 / 召回 / 清库存 / 品类渗透
2. 挑选最有区分度的标签作为规则；**组内规则 2-4 条为宜**——交集每多一条人数大约折减一半，
   组内规则过多会让圈选人群过小
3. 判断是否需要排除规则（如 推送权限=关 的人推了也收不到，应排除）
4. 数值标签（年龄、次数、退货率等）按需用 ≥/≤/介于 设置门槛
5. **按期望触达占比选择宽紧**：占比越高越宽松（多组并集、少规则、宽条件），
   占比越低越紧缩（单组精确交集、多规则、严门槛）；中间取平衡
   （核心人群一组 + 泛相关一组并集）
6. 写出方案的假设与风险，供人工审核

# 关键规则（违反将被系统自动拒绝）
- 「标签」必须是你上方见过的数据字段名或标签库名；「值」必须来自该字段在数据中的真实取值
  （见"数据实际包含的字段与真实取值"一节），**严禁使用示例中的值或数据中不存在的值**
- 活动目标里提到的商品品类，要对应到数据中实际存在的品类取值（如目标提到"茶饮"，
  数据中的品类是"奶茶饮品"，就应使用"奶茶饮品"而不是字面的"茶饮"）

# 输出格式（仅输出严格 JSON，不要任何多余文字或 Markdown 代码块）
{{"方案名": "...",
  "活动解读": {{"目标人群画像": "...（50字内）", "核心逻辑": "...（50字内）"}},
  "条件组": [
    [{{"标签": "年龄段标签", "运算符": "介于", "最小": 18, "最大": 50}},
     {{"标签": "价格敏感标签", "运算符": "等于", "值": "低"}}],
    [{{"标签": "内容偏好标签", "运算符": "包含任一", "值": "示例值1、示例值2"}}]],
  "排除规则": [{{"标签": "通知权限标签", "运算符": "等于", "值": "关"}}],
  "风险与假设": ["...", "..."],
  "方案理由": "...（100字内）"}}

# 约束
- 条件组 1-3 个、每组 1-4 条规则（总规则数 2-8 条）；排除规则最多 3 条
- **同一条件组内标签不可重复**；跨条件组允许重复（组间并集语义）。排除规则与圈选条件可用同一标签（先圈后剔）
- 圈选人数应尽量接近人数目标（±50% 内），过窄或过宽都会被系统打回调整
- 运算符只能用：等于 / 不等于 / ≥ / ≤ / 介于 / 包含任一 / 不包含任一
- 等级标签值为 高/中/低；时段标签值为 早/中/晚；多值标签值用顿号分隔
- 数值标签的"介于"最大值填 null 表示无穷
- 不确定的内容写进"风险与假设"，不要编造标签库以外的标签"""


def strategy_for_ratio(target: int, n_users: int) -> tuple[str, str]:
    """由期望触达占比得出（占比文本, 策略指令）。"""
    if not n_users:
        return "未知（未导入数据）", "平衡策略：核心人群一组（2-3条交集）+ 泛相关一组并集"
    ratio = target / n_users
    txt = f"{ratio:.0%}"
    if ratio >= 0.5:
        return txt, ("宽松策略：期望触达过半，用多组并集扩大覆盖；组内规则 1-2 条为宜，"
                     "条件放宽（如年龄全区间、只保留核心标签）")
    if ratio >= 0.2:
        return txt, "偏宽松策略：1-2 个条件组并集，组内 1-2 条规则"
    if ratio >= 0.05:
        return txt, "平衡策略：核心人群一组（2-3 条交集）+ 泛相关一组并集"
    return txt, ("紧缩策略：期望占比很低，以单组精确交集为主（3-4 条高区分规则），"
                 "必要时加严格数值门槛")


def _mock_plan(goal: str, desc: str, target: int, n_users: int = 0) -> dict:
    """模拟 AI：按关键词提炼条件组方案（双组并集，保证人群规模）。"""
    text = f"{goal} {desc}"
    cats = []
    for words, cname in ((("3C", "手机", "数码", "电脑", "耳机", "数码配件"), "数码配件"),
                         (("美妆", "护肤", "彩妆", "面膜"), "美妆个护"),
                         (("食品", "零食", "饮料"), "零食"),
                         (("母婴", "婴儿"), "母婴童装"),
                         (("运动", "健身", "户外"), "运动户外"),
                         (("服饰", "服装", "穿搭"), "服饰内衣"),
                         (("家电", "电器"), "家用电器"),
                         (("宠物", ), "宠物用品"),
                         (("奶茶", "茶饮", "咖啡", "蛋糕", "烘焙"), "奶茶饮品"),
                         (("烧烤", "火锅", "快餐", "简餐", "餐"), "快餐简餐"),
                         (("日用品", "日用"), "日用品"),
                         (("药品", "医药", "健康"), "药品")):
        if any(w in text for w in words):
            cats.append(cname)
    price_low = any(w in text for w in ("满减", "秒杀", "优惠", "低价", "特价", "折扣"))
    evening = any(w in text for w in ("晚上", "夜间", "黄金档"))
    ratio = (target / n_users) if n_users else 0.3  # 无数据按平衡处理

    cat_rule = ({"标签": "最常购买品类", "运算符": "包含任一", "值": "、".join(cats[:2])}
                if cats else None)
    if ratio >= 0.5:  # 宽松：两组并集（品类定向一组 + 活跃/价格一组），条件放宽
        g1 = [cat_rule] if cat_rule else [{"标签": "年龄", "运算符": "介于", "最小": 0, "最大": None}]
        if price_low:
            g2 = [{"标签": "消费弹性", "运算符": "不等于", "值": "高"}]
        else:
            g2 = [{"标签": "活跃时间", "运算符": "不等于", "值": "早"}]
        groups = [g1, g2]
    elif ratio < 0.15:  # 紧缩：单组精确交集
        g1 = []
        if cat_rule:
            g1.append(cat_rule)
        g1.append({"标签": "年龄", "运算符": "介于", "最小": 22, "最大": 45})
        g1.append({"标签": "消费弹性", "运算符": "不等于", "值": "高"} if price_low
                  else {"标签": "30日内登录次数", "运算符": "≥", "值": 10})
        g2 = None
    else:  # 平衡：核心一组 + 泛相关一组
        g1 = []
        if cat_rule:
            g1.append(cat_rule)
        if any(w in text for w in ("拉新", "新客", "新用户")):
            g1.append({"标签": "注册天数", "运算符": "≤", "值": 90})
        elif any(w in text for w in ("召回", "沉睡", "回流", "流失")):
            g1.append({"标签": "用户状态", "运算符": "等于", "值": "沉睡"})
        g1.append({"标签": "年龄", "运算符": "介于", "最小": 18, "最大": 50})
        if price_low:
            g2 = [{"标签": "消费弹性", "运算符": "等于", "值": "低"}]
            if evening:
                g2.append({"标签": "活跃时间", "运算符": "等于", "值": "晚"})
        elif cats:
            g2 = [{"标签": "最近一次购买品类", "运算符": "包含任一", "值": "、".join(cats[:2])}]
        else:
            g2 = [{"标签": "用户状态", "运算符": "等于", "值": "复购"}]
    groups = [g1] + ([g2] if g2 else [])
    return {
        "方案名": f"模拟圈选方案（{'宽松' if ratio >= 0.5 else '紧缩' if ratio < 0.15 else '平衡'}策略）",
        "活动解读": {"目标人群画像": "核心：活动品类相关适龄用户；泛相关：价格敏感或近期同类购买用户。",
                 "核心逻辑": "核心人群一组保证精准，泛相关一组并集扩大覆盖，贴近人数目标。"},
        "条件组": groups,
        "排除规则": [{"标签": "推送权限", "运算符": "等于", "值": "关"}],
        "风险与假设": ["模拟 AI 按关键词提炼规则，建议切换云端 GLM 获得更贴合的方案"],
        "方案理由": "从活动信息识别品类与价格信号，用双组并集平衡精准与覆盖。",
        "来源": "规则引擎（模拟AI）",
    }


def _closest_data_values(label: str, wanted: list, df) -> list:
    """从数据列的真实取值中，为 AI 给出的每个期望值找最相近的 1 个真实值（子串/字面重叠）。"""
    import tag_system as _ts
    col_vals = _ts.data_values_of(df, label)
    if not col_vals:
        return []
    out = []
    for w in wanted:
        w = w.strip()
        hit = next((v for v in col_vals if w in v or v in w), None)
        if hit and hit not in out:
            out.append(hit)
    return out


def _finalize_plan(res: dict, df):
    """类目值就近替换为数据真实取值，再统一走 sanitize 校验。"""
    import tag_system as _ts
    if res is None:
        return None
    replaced = []
    if df is not None:
        for key in ("条件组", "排除规则"):
            groups = res.get(key) or []
            groups = [g if isinstance(g, list) else [g] for g in groups]  # 兼容平铺
            for g in groups:
                for r in g:
                    if not isinstance(r, dict):
                        continue
                    tag = _ts.get_tag(r.get("标签", ""))
                    if not tag or tag["类型"] not in ("类别", "多值"):
                        continue
                    vals = _ts.data_values_of(df, r["标签"])
                    if not vals:
                        continue
                    wanted = [p.strip() for p in str(r.get("值", "")).split("、") if p.strip()]
                    bad = [w for w in wanted
                           if not any(w in v or v in w for v in vals)]
                    if bad:
                        good = [w for w in wanted if w not in bad]
                        r["值"] = "、".join(good + vals[:max(0, 2 - len(good))])
                        replaced.append(f'「{r["标签"]}」中 {bad} 替换为数据真实取值')
    res["_取值替换"] = replaced
    ok, errors = _ts.sanitize_plan(res, df)
    ok["_剔除"] = errors
    return ok


def generate_plan(goal: str, desc: str, target: int, mode: str = MODE_MOCK,
                  model: str = "", api_key: str = "", base_url: str = "",
                  n_users: int = 0, prompt_override: str = "",
                  data_tags: str = "", df=None) -> dict:
    """① 生成圈选方案（已通过 sanitize_plan 校验的规范方案 + 剔除记录）。

    n_users：已导入数据的人数（0=未导入），注入 prompt 供数量级估计。
    """
    users_txt = f"{n_users} 人" if n_users else "未导入（按千人级估计）"
    ratio_txt, strategy = strategy_for_ratio(target, n_users)
    if mode in (MODE_OLLAMA, MODE_API):
        try:
            prompt = PLAN_PROMPT.format(goal=goal, desc=desc, target=target,
                                        n_users=users_txt, ratio=ratio_txt,
                                        strategy=strategy,
                                        tag_library=tag_system.tag_library_text(),
                                        data_tags=data_tags or "（未导入，按标签库通用取值估计）")
            if prompt_override.strip():
                prompt = prompt_override
            content = (_ollama_chat(prompt, model) if mode == MODE_OLLAMA
                       else _zhipu_chat_logged(prompt, "① 圈选方案生成", model, api_key, timeout=60, base_url=base_url))
            plan = _extract_json(content)
            plan["来源"] = (f"Ollama 本地模型（{model}）" if mode == MODE_OLLAMA
                          else f"云端 GLM（{model or 'glm-5.3'}）")
            ok, errors = tag_system.sanitize_plan(plan, df)
            if not ok:
                raise ValueError("方案规则全部无效：" + "；".join(map(str, errors)))
            ok["_剔除"] = errors
            return ok
        except Exception as e:
            res = _mock_plan(goal, desc, target, n_users)
            res["来源"] += f"（LLM 调用失败已自动降级：{_err_brief(e)}）"
            return _finalize_plan(res, df)
    res = _mock_plan(goal, desc, target, n_users)
    return _finalize_plan(res, df)


# ================================================================ Prompt C：人数超限迭代
REVISE_PROMPT = """# 角色
你是一名资深电商平台活动运营专家，精通用户标签体系与人群圈选。
你刚生成的圈选方案在真实数据上执行后，圈出人数超出了运营设定的人数目标。
现在需要你根据执行反馈调整方案，把圈选人数收敛到目标以内。

# 原方案（你上一轮生成的）
{previous_plan}

# 执行反馈
- 人数目标：{target} 人
- 实际圈选：{actual} 人（偏差 {excess} 人，{pct}%）
- 期望触达占比：{ratio}（目标 ÷ 数据总人数，占比高偏宽松、低偏紧缩）
- 各规则命中人数（定位过宽/过窄的规则）：
{rule_counts}
- 条件组结构（组内交集、组间并集）：{combine}

# 调整策略（分两种情况）
【超出目标（excess>0）】按优先级：
1. 收紧命中人数最多的规则：区间收窄、等级收严、品类减少
2. 仍超则在组内追加高区分度规则，或删除区分度低的整组
【不足目标（excess<0，人群过窄）】按优先级：
1. 删除组内命中最少的规则（减少交集约束）
2. 放宽区间/等级取值，或把过窄的组替换为更宽的规则
3. 追加一个并集组扩大覆盖（如价格敏感、复购人群）

通用约束：
- 调整幅度克制：把人数收敛到目标的 ±20% 以内，不要一刀切
- 保持与活动目标的相关性，不要为凑人数丢掉核心人群特征

# 输出格式（仅输出严格 JSON，结构与生成方案时完全一致）
{{"方案名": "...",
  "活动解读": {{"目标人群画像": "...", "核心逻辑": "..."}},
  "条件组": [[{{...}}], ...],
  "排除规则": [{{...}}],
  "风险与假设": ["..."],
  "方案理由": "...",
  "调整说明": "...（本次做了什么调整、为什么，80字内）"}}

# 约束
- 运算符、取值规范与生成方案时相同；只能使用标签库中的标签
- 若你认为数据本身人群就少于目标（无法通过缩标签达到），在"调整说明"中说明，不要强行硬造条件"""


def _mock_revise(prev: dict, target: int, actual: int, rule_counts: dict) -> dict:
    """模拟 AI 迭代（双向）：超目标收紧、不足目标扩大。"""
    groups = [[dict(r) for r in g] for g in
              (prev.get("条件组") or [prev.get("圈选规则") or []])]
    changes = []
    if actual < target * 0.8:  # 人数不足：放宽
        all_rules = [(gi, ri, r) for gi, g in enumerate(groups) for ri, r in enumerate(g)]
        all_rules.sort(key=lambda x: rule_counts.get(tag_system.rule_text(x[2]), 0))
        if sum(len(g) for g in groups) > 1 and len(groups) >= 1:
            gi, ri, r = all_rules[0]
            groups[gi].pop(ri)
            if not groups[gi]:
                groups.pop(gi)
            changes.append(f'删除命中最少的规则「{tag_system.rule_text(r)}」以放宽人群')
        else:
            used = {x["标签"] for g in groups for x in g}                 | {x["标签"] for x in prev.get("排除规则", [])}
            cand = next(((t, o, v) for t, o, v in (("消费弹性", "等于", "低"),
                                                   ("用户状态", "等于", "复购"),
                                                   ("30日内购买次数", "≥", 1)) if t not in used), None)
            if cand:
                groups.append([{"标签": cand[0], "运算符": cand[1], "值": cand[2]}])
                changes.append(f"追加并集组「{cand[0]} {cand[1]} {cand[2]}」以扩大人群")
        rules = groups[0]
    else:
        rules = groups[0]
        # 策略1：收窄全部“介于”区间（对交集人数立竿见影）
        for r in rules:
            if r.get("运算符") == "介于":
                lo, hi = r.get("最小", 0), r.get("最大")
                new_lo = float(lo or 0) + 8
                new_hi = None if hi is None else max(new_lo + 6, float(hi) - 8)
                if new_hi is not None and new_hi <= new_lo:
                    continue
                r["最小"], r["最大"] = new_lo, new_hi
                hi_txt = "∞" if new_hi is None else f"{new_hi:g}"
                changes.append(f'「{r["标签"]}」区间收窄为 {new_lo:g}~{hi_txt}')
        # 策略2：加严命中最宽的数值 ≥ 规则
        num_rules = [(i, r) for i, r in enumerate(rules)
                     if r.get("运算符") == "≥" and isinstance(r.get("值"), (int, float))]
        num_rules.sort(key=lambda x: -rule_counts.get(tag_system.rule_text(x[1]), 0))
        if num_rules:
            i, r = num_rules[0]
            old_v = float(r["值"])
            r["值"] = old_v * 2.5
            changes.append(f'「{r["标签"]}」门槛 ≥{old_v:g} 加严至 ≥{r["值"]:g}')
        if not changes:  # 策略3：追加高区分规则（避开已占用标签）
            used = {x["标签"] for g in groups for x in g}                 | {x["标签"] for x in prev.get("排除规则", [])}
            cand = next((t for t in ("30日内登录次数", "30日内购买次数", "注册天数")
                         if t not in used), None)
            if cand:
                rules.append({"标签": cand, "运算符": "≥",
                              "值": 10 if cand == "30日内登录次数" else 2})
                changes.append(f"追加规则「{cand}」门槛")
        groups[0] = rules
    changed = "、".join(changes)
    return {
        "方案名": prev.get("方案名", "迭代方案"),
        "活动解读": prev.get("活动解读", {}),
        "条件组": groups,
        "排除规则": prev.get("排除规则", []),
        "风险与假设": prev.get("风险与假设", []),
        "方案理由": prev.get("方案理由", ""),
        "调整说明": (f"实际圈选 {actual} 人不足目标 {target} 人，{changed}。" if actual < target
                 else f"实际圈选 {actual} 人超出目标 {target} 人，{changed}。"),
        "来源": "规则引擎（模拟AI）",
    }


def revise_plan(previous_plan: dict, target: int, actual: int,
                rule_counts: dict, mode: str = MODE_MOCK,
                model: str = "", api_key: str = "", base_url: str = "",
                n_users: int = 0, leak_note: str = "", prompt_override: str = "",
                df=None) -> dict:
    """② 人数偏差 → AI 迭代重新圈选（返回规范新方案）。

    leak_note：个案回流（客服/舆情漏圈归因）摘要，注入 prompt 作为微观信号参考。
    """
    combine = "；".join(
        "∩".join(tag_system.rule_text(r) for r in g)
        for g in (previous_plan.get("条件组") or [previous_plan.get("圈选规则") or []]))
    if mode in (MODE_OLLAMA, MODE_API):
        try:
            counts_txt = "\n".join(f"- {k} → {v} 人" for k, v in rule_counts.items())
            if leak_note:
                counts_txt += ("\n- 个案回流提示（客服/舆情反馈的漏圈归因，调整时一并参考）：\n"
                               + leak_note)
            prompt = REVISE_PROMPT.format(
                previous_plan=json.dumps(previous_plan, ensure_ascii=False),
                target=target, actual=actual, excess=actual - target,
                pct=round((actual - target) / max(target, 1) * 100, 1),  # 正=超出 负=不足
                ratio=strategy_for_ratio(target, n_users)[0],
                rule_counts=counts_txt or "（无）", combine=combine)
            if prompt_override.strip():
                prompt = prompt_override
            content = (_ollama_chat(prompt, model) if mode == MODE_OLLAMA
                       else _zhipu_chat_logged(prompt, "② 人数超限迭代", model, api_key, timeout=60, base_url=base_url))
            plan = _extract_json(content)
            plan["来源"] = (f"Ollama 本地模型（{model}）" if mode == MODE_OLLAMA
                          else f"云端 GLM（{model or 'glm-5.3'}）")
            ok, errors = tag_system.sanitize_plan(plan, df)
            if not ok:
                raise ValueError("迭代方案规则全部无效")
            ok["_剔除"] = errors
            return ok
        except Exception as e:
            res = _mock_revise(previous_plan, target, actual, rule_counts)
            res["来源"] += f"（LLM 调用失败已自动降级：{_err_brief(e)}）"
            ok, errors = tag_system.sanitize_plan(res, df)
            ok["_剔除"] = errors
            return ok
    res = _mock_revise(previous_plan, target, actual, rule_counts)
    ok, errors = tag_system.sanitize_plan(res, df)
    ok["_剔除"] = errors
    return ok


# ================================================================ Prompt B：标签可行性检查（AI 打标兜底）
TAG_SUPPORT_PROMPT = """你是一名用户数据标签分析师，目前有一份数据【{table_desc}】，我需要从这个数据表中提取以下标签【{tag_list}】，请分析目前已有的数据是否支持生成这些标签：可以则给出打标规则（字段必须使用数据表中的真实名称），不可以则说明缺少什么数据，该标签将被跳过（不生成），不要硬造。

打标规则格式（按标签类型选择）：
- 等级型：{{"类型": "等级", "字段权重": {{"字段名": 0.6}}, "分档": "score>0.66→高, >0.33→中, 否则→低"}}（正数=字段值越大标签值越高，负数=越小越高）
- 数值型：{{"类型": "数值", "字段": "字段名", "公式": "直取" 或 "字段A/字段B" 或 "距今天数"}}
- 类别/多值型：{{"类型": "类别", "字段": "字段名"}} 或 {{"类型": "多值", "字段": "字段名", "分隔符": "、"}}（多值需指明分隔符与同义词归一，如 数码→3C数码）
- 时段型：{{"类型": "时段", "字段": "字段名", "备用字段": "字段名"}}

为保证程序可解析，请仅输出严格 JSON（不要任何多余文字或 Markdown 代码块），格式：
{{"标签评估": [
  {{"标签": "消费弹性", "可支持": true, "原因": "...", "规则": {{"类型": "等级", "字段权重": {{...}}, "分档": "..."}}}},
  {{"标签": "分享率", "可支持": false, "原因": "缺少分享次数与可分享活动次数字段", "规则": null}}]}}"""

# 模拟 AI 的标签→候选字段别名表（列名命中任一即视为可支持）
# 等级标签在原始行为数据上的字段级兜底（列名 → 有向权重）
_LEVEL_FIELD_RULES = {
    "消费弹性": {"avg_order_amount": -0.6, "order_count_90d": -0.4},
    "到店频率": {},
}

_TAG_ALIASES = {
    "性别": ["性别", "gender"], "年龄": ["年龄", "age"],
    "常住地区": ["常住地区", "地区", "常住地"], "最近上线地区": ["最近上线地区", "最近上线位置"],
    "消费弹性": ["消费弹性", "价格敏感度"],
    "最常购买品类": ["最常购买品类", "偏好品类", "category_pref", "常购品类"],
    "次选购买品类": ["次选购买品类", "次常购买品类"],
    "最近一次购买品类": ["最近一次购买品类", "最近购买品类"],
    "活跃时间": ["活跃时间", "活跃时段", "active_hours"],
    "最近活跃时间": ["最近活跃时间", "最近活跃时段"],
    "30日内购买次数": ["30日内购买次数", "近30天购买次数", "近30天下单数", "order_count_30d"],
    "30日内登录次数": ["30日内登录次数", "近30天登录次数", "login_count_30d", "近30日登录"],
    "距上次购买天数": ["距上次购买天数", "距最近购买天数", "最近一次购买时间"],
    "触达渠道偏好": ["触达渠道偏好", "触达渠道", "渠道偏好"],
    "推送权限": ["推送权限", "通知权限", "push_permission"],
    "退货率": ["退货率", "return_rate"], "仅退款率": ["仅退款率", "refund_only_rate"],
    "会员等级": ["会员等级", "会员"], "用户状态": ["用户状态", "user_status", "生命周期"],
    "注册天数": ["注册天数", "register_days"],
    "关注的店铺": ["关注的店铺", "关注店铺", "follow_shops"],
    "分享率": ["分享率", "share_rate", "分享次数"],
    "下单渠道": ["下单渠道", "order_channel", "购买渠道"],
    "喜欢的IP": ["喜欢的IP", "喜欢IP", "favorite_ip", "偏好IP"],
    "常去商圈/门店": ["常去商圈/门店", "常去商圈", "常去门店", "常去店铺"],
    "到店频率": ["到店频率", "visit_frequency"],
    "常驻3km内偏好品类": ["常驻3km内偏好品类", "附近偏好品类", "3km内品类"],
}


def _mock_check_tag_support(tags: list, columns: list) -> dict:
    cols = set(columns)
    result = {}
    for name in tags:
        tag = tag_system.get_tag(name)
        if tag is None:
            result[name] = {"可支持": False, "原因": "标签不在标签库中", "规则": None}
            continue
        alias = _TAG_ALIASES.get(name, [name])
        hit_col = next((c for c in alias if c in cols), None)
        t = tag["类型"]
        if hit_col is None:
            # 等级标签的字段级兜底：无同名列时，用行为字段加权评分生成
            fw = {f: w for f, w in _LEVEL_FIELD_RULES.get(name, {}).items() if f in cols}
            if t == "等级" and fw:
                result[name] = {"可支持": True,
                                "原因": "由行为字段加权评分生成：" + "、".join(fw),
                                "规则": {"类型": "等级", "字段权重": fw,
                                         "分档": "score>0.66→高, >0.33→中, 否则→低"}}
            else:
                result[name] = {"可支持": False,
                               "原因": f"数据表中缺少支撑该标签的字段（需要：{'/'.join(alias[:3])}）",
                               "规则": None}
            continue
        if t == "数值":
            formula = "直取"
            if name == "距上次购买天数" and "购买时间" in hit_col:
                formula = "距今天数"
            rule = {"类型": "数值", "字段": hit_col, "公式": formula}
        elif t == "多值":
            rule = {"类型": "多值", "字段": hit_col, "分隔符": "、"}
        else:
            rule = {"类型": "类别", "字段": hit_col}
        result[name] = {"可支持": True, "原因": f"由字段「{hit_col}」生成", "规则": rule}
    return result


def _sanitize_tag_support(obj: dict, tags: list, columns: list) -> dict:
    cols = set(columns)
    out = {}
    for ev in obj.get("标签评估", []):
        if not isinstance(ev, dict):
            continue
        name = str(ev.get("标签", "")).strip()
        if name not in tags:
            continue
        if not ev.get("可支持", False):
            out[name] = {"可支持": False, "原因": str(ev.get("原因", "字段不足"))[:200], "规则": None}
            continue
        rule = ev.get("规则") or {}
        f = str(rule.get("字段", ""))
        if rule.get("类型") in ("类别", "多值", "数值", "时段") and f in cols:
            out[name] = {"可支持": True, "原因": str(ev.get("原因", ""))[:200], "规则": rule}
        elif rule.get("类型") == "等级":
            fw = {k: float(v) for k, v in (rule.get("字段权重") or {}).items()
                  if k in cols and isinstance(v, (int, float))}
            if fw:
                rule["字段权重"] = fw
                out[name] = {"可支持": True, "原因": str(ev.get("原因", ""))[:200], "规则": rule}
                continue
            out[name] = {"可支持": False, "原因": "AI 规则未引用任何现有字段", "规则": None}
        else:
            out[name] = {"可支持": False, "原因": f"规则字段「{f}」不在数据表中", "规则": None}
    for t in tags:
        if t not in out:
            out[t] = {"可支持": False, "原因": "AI 未返回该标签的评估", "规则": None}
    return out


def check_tag_support(tags: list, columns: list, mode: str = MODE_MOCK,
                      model: str = "", api_key: str = "",
                      table_summary: str = "", base_url: str = "",
                      prompt_override: str = "") -> dict:
    """标签可行性检查：返回 {标签: {可支持, 原因, 规则}}，供 AI 打标兜底。"""
    if mode in (MODE_OLLAMA, MODE_API):
        try:
            prompt = TAG_SUPPORT_PROMPT.format(
                table_desc=table_summary or "、".join(columns), tag_list="、".join(tags))
            if prompt_override.strip():
                prompt = prompt_override
            content = (_ollama_chat(prompt, model) if mode == MODE_OLLAMA
                       else _zhipu_chat_logged(prompt, "② 标签可行性检查", model, api_key, timeout=60, base_url=base_url))
            res = _sanitize_tag_support(_extract_json(content), tags, columns)
            res["_来源"] = (f"Ollama 本地模型（{model}）" if mode == MODE_OLLAMA
                          else f"云端 GLM（{model or 'glm-5.3'}）")
            return res
        except Exception as e:
            res = _mock_check_tag_support(tags, columns)
            res["_来源"] = f"规则引擎（模拟AI，LLM 调用失败已降级：{_err_brief(e)}）"
            return res
    res = _mock_check_tag_support(tags, columns)
    res["_来源"] = "规则引擎（模拟AI）"
    return res


# ================================================================ 个案漏圈归因（客服/舆情回流）
LEAK_PROMPT = """# 角色
你是一名资深用户运营与人群圈选分析师。有用户通过客服投诉或舆情渠道反馈：
"没有收到活动通知，但通过身边人得知并想参与活动"。经反查，这些用户未被圈选进人群包
（即我方漏圈，而非投放平台漏发）。请分析漏圈原因并给出下一轮修正建议。

# 当前圈选方案（条件组：组内交集、组间并集；另有排除规则=补集）
{plan_text}

# 漏圈用户明细（标签数据 + 被哪些条件排除）
{user_rows}

# 分析要求
1. 归因归类：条件过紧（某条规则误伤）/ 标签数据缺失（关键标签为未知）/ 画像偏移（目标人群定义与该群体错位），
   可多类并存并给出各自占比，每类指向具体条件
2. 下一轮修正建议：明确到条件取舍（放宽哪个区间、增加哪个并集组、补充什么数据字段）；
   不要为了极少数个案破坏主方案整体有效性
3. 判断是否建议本轮直接人工补圈（个案少时补圈即可，不必改方案）

# 输出格式（仅输出严格 JSON）
{{"归因": [{{"原因类型": "条件过紧", "涉及条件": "...", "人数": 0, "占比": "0%", "说明": "..."}}],
  "下一轮修正建议": ["...", "..."],
  "是否建议本轮直接补圈": "是/否"}}"""


def _mock_leak_analysis(leak_rows: list, plan: dict) -> dict:
    """模拟 AI 归因：统计漏圈用户被哪些条件排除最多，生成归因与建议。"""
    from collections import Counter
    cnt = Counter()
    for r in leak_rows:
        for rule in r.get("未命中条件", []):
            cnt[rule] += 1
    n = max(len(leak_rows), 1)
    reasons = []
    for rule, c in cnt.most_common(3):
        reasons.append({"原因类型": "条件过紧" if c >= n * 0.5 else "画像偏移",
                        "涉及条件": rule, "人数": c, "占比": f"{c / n:.0%}",
                        "说明": f"该条件将 {c}/{n} 名反馈用户排除在人群包外"})
    missing = sum(1 for r in leak_rows
                  if any(str(v) == "未知" or v is None for v in r.get("标签", {}).values()))
    if missing:
        reasons.append({"原因类型": "标签数据缺失", "涉及条件": "（关键标签为未知）",
                        "人数": missing, "占比": f"{missing / n:.0%}",
                        "说明": "部分用户关键标签缺失，无法参与匹配"})
    suggests = []
    if reasons:
        top = reasons[0]
        suggests.append(f"复核条件「{top['涉及条件']}」：本轮误伤反馈用户，"
                        f"下一轮考虑放宽取值或移入并集组")
    if missing:
        suggests.append("补充采集缺失标签对应的行为数据，减少“未知”用户")
    suggests.append("个案数量少时优先人工补圈，累计成规模再修改主方案")
    return {"归因": reasons, "下一轮修正建议": suggests,
            "是否建议本轮直接补圈": "是" if len(leak_rows) <= 20 else "否",
            "来源": "规则引擎（模拟AI）"}


def analyze_leak(leak_rows: list, plan: dict, mode: str = MODE_MOCK,
                 model: str = "", api_key: str = "", base_url: str = "",
                 prompt_override: str = "") -> dict:
    """个案漏圈归因（客服/舆情回流）。leak_rows: [{用户ID, 标签{...}, 未命中条件[...]}]。

    归因结论供 ④ 效果迭代建议与下一轮 AI 重圈参考（微观信号源，与整体效果并列）。
    """
    if not leak_rows:
        return {"归因": [], "下一轮修正建议": [], "来源": "（无漏圈个案）"}
    if mode in (MODE_OLLAMA, MODE_API):
        try:
            groups = plan.get("条件组") or [plan.get("圈选规则") or []]
            plan_text = " ∪ ".join("(" + " ∩ ".join(tag_system.rule_text(r) for r in g) + ")"
                                   for g in groups)
            rows_txt = chr(10).join(
                f'- {r["用户ID"]}：' + "，".join(f"{k}={v}" for k, v in r["标签"].items())
                + ("；未命中：" + "、".join(r["未命中条件"]) if r.get("未命中条件") else "")
                for r in leak_rows[:30])
            prompt = (prompt_override.strip()
                      or LEAK_PROMPT.format(plan_text=plan_text, user_rows=rows_txt,
                                            n=len(leak_rows)))
            content = (_ollama_chat(prompt, model) if mode == MODE_OLLAMA
                       else _zhipu_chat_logged(prompt, "⑥ 个案漏圈归因", model, api_key,
                                               base_url=base_url))
            res = _extract_json(content)
            res["来源"] = (f"Ollama 本地模型（{model}）" if mode == MODE_OLLAMA
                          else f"云端 GLM（{model or 'glm-5.3'}）")
            res["漏圈人数"] = len(leak_rows)
            return res
        except Exception as e:
            out = _mock_leak_analysis(leak_rows, plan)
            out["来源"] += f"（LLM 调用失败已降级：{_err_brief(e)}）"
            return out
    out = _mock_leak_analysis(leak_rows, plan)
    out["漏圈人数"] = len(leak_rows)
    return out


# ================================================================ 缺失标签值批量推断（沿用）
VALID_TAG_VALUES = {"高", "中", "低", "早", "中", "晚", "开", "关"}

INFER_PROMPT_TMPL = """你是用户运营的标签分析专家。以下用户的部分标签缺失，请根据其可用特征推断指定标签。

推断标签与取值范围：{dims_desc}

用户数据（每行一个用户）：
{user_lines}

仅输出严格 JSON（不要任何多余文字），格式：{{"用户ID": {{"标签": "值", ...}}, ...}}，只输出上述用户，标签和取值必须来自给定范围。"""


def infer_tags_batch(user_rows: list, tags: list, model: str = "",
                     api_key: str = "", max_users: int = 30,
                     base_url: str = "") -> dict | None:
    if not user_rows:
        return {}
    try:
        rows = user_rows[:max_users]
        dims_desc = "；".join(f"{d}" for d in tags)
        user_lines = [f'{r["用户ID"]}（需推断：{r["标签"]}）：'
                      + "，".join(f"{k}={v}" for k, v in r.items() if k not in ("用户ID", "标签"))
                      for r in rows]
        prompt = INFER_PROMPT_TMPL.format(dims_desc=dims_desc, user_lines="\n".join(user_lines))
        content = _zhipu_chat_logged(prompt, "② 缺失标签推断", model, api_key, base_url=base_url)
        data = _extract_json(content)
        result = {}
        for uid, dimvals in data.items():
            if not isinstance(dimvals, dict):
                continue
            ok = {d: str(v).strip() for d, v in dimvals.items()
                  if d in tags and isinstance(v, (str, int, float))
                  and str(v).strip() and len(str(v)) <= 12}
            if ok:
                result[str(uid)] = ok
        return result or None
    except Exception:
        return None


# ================================================================ 分析报告（④ 由 AI 生成）
REPORT_PROMPT = """# 角色
你是一名资深电商活动数据分析师，擅长从推流效果数据中提炼洞察、
给出可执行的下一轮人群圈选迭代建议。你的分析将被活动运营直接采纳。

# 任务
根据以下推流效果数据（圈选组 vs 随机对照组、分规则贡献），写一份简短的效果分析报告。

# 数据
- 圈选方案：{plan_text}
- 圈选组漏斗：推送 {push} 人 → 到达 {recv} 人 → 点击 {click} 人 → 转化 {conv} 人
- 圈选组点击率 {ctr:.1%}，整体转化率 {cvr:.1%}
- 随机对照组（同规模）：转化率 {ctrl:.1%}；圈选提升 {lift} 倍
- 分规则贡献（规则 / 命中人数 / 转化率）：
{rule_rows}
- 命中规则数分组（命中条数 / 用户数 / 转化率）：
{hit_rows}
- 系统规则建议（供参考，可采纳或修正）：{sug_text}
- 个案反查（本轮运营反查的漏圈用户及被排除的条件；来自客服/舆情回流）：
{leak_text}

# 输出要求
- 150-250 字纯文本，分三小段，不要使用 Markdown 代码块、不要罗列原始数字之外的内容
- 本系统圈选条件**没有"权重"概念**（只有条件与交/并/补组合），措辞不要出现"权重/加权"，
  建议要明确到具体条件的取舍（保留/收紧/放宽/增删哪个条件或条件组）
- 第一段：整体效果结论（必须包含圈选组 vs 对照组的对比判断：圈选是否有效）
- 第二段：点出表现最好与最需改进的规则及原因推测
- 第三段：给出 1-3 条下一轮圈选迭代建议（明确到改哪个标签/条件）
- **若"个案反查"不为空**：报告必须包含个案归因内容——说明反查的这些 UID 为什么没被圈入
  （被哪条条件排除、属于条件误伤还是标签缺失）、已做的补救（人工补圈）与下一轮的免疫动作；
  此时个案归因与迭代建议合并为第三段，字数上限放宽到 320 字"""


def _template_report(summary: dict, rule_perf, group_compare: dict,
                     suggestions: list, leak_text: str = "") -> str:
    parts = [
        (f"本次共向 **{summary['推送人数']}** 名圈选用户模拟推送，到达 {summary['到达人数']} 人，"
         f"点击 {summary['点击人数']} 人，转化 {summary['转化人数']} 人；"
         f"点击率 {summary['点击率']:.1%}，整体转化率 {summary['整体转化率']:.1%}。"),
    ]
    if group_compare:
        parts.append(
            f"**圈选 vs 对照**：圈选组转化率 {group_compare.get('圈选组转化率', 0):.1%}，"
            f"对照组（同规模随机人群）{group_compare.get('对照组转化率', 0):.1%}，"
            f"提升 {group_compare.get('提升倍数', 1):.2f} 倍——圈选规则的有效性由此验证。")
    if rule_perf is not None and not rule_perf.empty:
        top = rule_perf.head(3)
        parts.append("表现最好的规则：" + "；".join(
            f'{r["规则"]}（转化率 {r["转化率"]:.1%}）' for _, r in top.iterrows()) + "。")
    if leak_text:
        parts.append("**个案反查归因**（本轮反查的漏圈用户）：\n" + leak_text)
    if suggestions:
        parts.append("**迭代建议**：\n" + "\n".join(f"- {s}" for s in suggestions))
    return "\n\n".join(parts)


def generate_report_text(summary: dict, group_compare: dict, rule_perf, hitcount,
                         suggestions: list, plan: dict, mode: str = MODE_MOCK,
                         model: str = "", api_key: str = "", base_url: str = "",
                         leak_text: str = "", prompt_override: str = "") -> str:
    """④ 效果分析报告：云端/Ollama 真实生成，模拟 AI 与失败场景降级本地模板。

    leak_text：本轮个案反查摘要（漏圈 UID + 被排除条件 + 归因要点），
    非空时 prompt 要求报告必须包含个案归因段。
    返回 (报告文本, 来源说明)。发送内容为汇总统计指标，不含任何用户明细。
    """
    if mode in (MODE_OLLAMA, MODE_API):
        try:
            import tag_system as _ts
            groups = plan.get("条件组") or [plan.get("圈选规则") or []]
            plan_text = " ∪ ".join("(" + " ∩ ".join(_ts.rule_text(r) for r in g) + ")"
                                   for g in groups)
            rule_rows = "\n".join(
                f'- {r["规则"]}：命中 {r["命中人数"]} 人，转化率 {r["转化率"]:.1%}'
                for _, r in (rule_perf.head(6).iterrows()
                             if rule_perf is not None and not rule_perf.empty else []))
            hit_rows = "\n".join(
                f'- 命中 {int(r["命中规则数"])} 条：{r["用户数"]} 人，转化率 {r["转化率"]:.1%}'
                for _, r in (hitcount.iterrows()
                             if hitcount is not None and not hitcount.empty else []))
            lift = group_compare.get("提升倍数", 1)
            prompt = REPORT_PROMPT.format(
                plan_text=plan_text, push=summary["推送人数"], recv=summary["到达人数"],
                click=summary["点击人数"], conv=summary["转化人数"],
                ctr=summary["点击率"], cvr=summary["整体转化率"],
                ctrl=group_compare.get("对照组转化率", 0),
                lift="∞" if lift == float("inf") else f"{lift:.2f}",
                rule_rows=rule_rows or "（无）", hit_rows=hit_rows or "（无）",
                sug_text="；".join(suggestions[:4]) or "（无）",
                leak_text=leak_text or "（本轮无个案反查）")
            if prompt_override.strip():
                prompt = prompt_override
            content = (_ollama_chat(prompt, model) if mode == MODE_OLLAMA
                       else _zhipu_chat_logged(prompt, "④ 效果分析报告", model, api_key,
                                               base_url=base_url))
            text = str(content).strip()[:800]
            if text:
                src = (f"Ollama 本地模型（{model}）" if mode == MODE_OLLAMA
                       else f"云端 GLM（{model or 'glm-5.3'}）")
                return text, src
            raise ValueError("报告内容为空")
        except Exception as e:
            return (_template_report(summary, rule_perf, group_compare, suggestions, leak_text),
                    f"本地模板（云端调用失败已降级：{_err_brief(e)}）")
    return (_template_report(summary, rule_perf, group_compare, suggestions, leak_text),
            "本地模板（模拟 AI）")


def generate_analysis_text(summary: dict, rule_perf, group_compare: dict,
                           suggestions: list) -> str:
    parts = [
        (f"本次共向 **{summary['推送人数']}** 名圈选用户模拟推送，到达 {summary['到达人数']} 人，"
         f"点击 {summary['点击人数']} 人，转化 {summary['转化人数']} 人；"
         f"点击率 {summary['点击率']:.1%}，整体转化率 {summary['整体转化率']:.1%}。"),
    ]
    if group_compare:
        parts.append(
            f"**圈选 vs 对照**：圈选组转化率 {group_compare.get('圈选组转化率', 0):.1%}，"
            f"对照组（同规模随机人群）{group_compare.get('对照组转化率', 0):.1%}，"
            f"提升 {group_compare.get('提升倍数', 1):.2f} 倍——圈选规则的有效性由此验证。")
    if rule_perf is not None and not rule_perf.empty:
        top = rule_perf.head(3)
        parts.append("表现最好的规则：" + "；".join(
            f'{r["规则"]}（转化率 {r["转化率"]:.1%}）' for _, r in top.iterrows()) + "。")
    if suggestions:
        parts.append("**迭代建议**：\n" + "\n".join(f"- {s}" for s in suggestions))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- 默认 Prompt 预览（供页面预填）
def preview_plan_prompt(goal: str, desc: str, target: int, n_users: int = 0,
                        data_tags: str = "") -> str:
    users_txt = f"{n_users} 人" if n_users else "未导入（按千人级估计）"
    ratio_txt, strategy = strategy_for_ratio(target, n_users)
    return PLAN_PROMPT.format(goal=goal, desc=desc, target=target,
                              n_users=users_txt, ratio=ratio_txt,
                              strategy=strategy,
                              tag_library=tag_system.tag_library_text(),
                              data_tags=data_tags or "（未导入，按标签库通用取值估计）")


def preview_revise_prompt(previous_plan: dict, target: int, actual: int,
                          rule_counts: dict, n_users: int = 0) -> str:
    groups = (previous_plan.get("条件组") or [previous_plan.get("圈选规则") or []])
    combine = "；".join("∩".join(tag_system.rule_text(r) for r in g) for g in groups)
    counts_txt = chr(10).join(f"- {k} → {v} 人" for k, v in rule_counts.items())
    return REVISE_PROMPT.format(
        previous_plan=__import__("json").dumps(previous_plan, ensure_ascii=False),
        target=target, actual=actual, excess=actual - target,
        pct=round((actual - target) / max(target, 1) * 100, 1),
        ratio=strategy_for_ratio(target, n_users)[0],
        rule_counts=counts_txt or "（无）", combine=combine)


def preview_tag_support_prompt(tags: list, columns: list, table_summary: str = "") -> str:
    return TAG_SUPPORT_PROMPT.format(
        table_desc=table_summary or "、".join(columns), tag_list="、".join(tags))


def preview_leak_prompt(leak_rows: list, plan: dict) -> str:
    groups = plan.get("条件组") or [plan.get("圈选规则") or []]
    plan_text = " ∪ ".join("(" + " ∩ ".join(tag_system.rule_text(r) for r in g) + ")"
                           for g in groups)
    rows_txt = chr(10).join(
        f'- {r["用户ID"]}：' + "，".join(f"{k}={v}" for k, v in r["标签"].items())
        + ("；未命中：" + "、".join(r["未命中条件"]) if r.get("未命中条件") else "")
        for r in leak_rows[:30])
    return LEAK_PROMPT.format(plan_text=plan_text, user_rows=rows_txt,
                              n=len(leak_rows))


def preview_report_prompt(summary: dict, group_compare: dict, rule_perf, hitcount,
                          suggestions: list, plan: dict, leak_text: str = "") -> str:
    groups = plan.get("条件组") or [plan.get("圈选规则") or []]
    plan_text = " ∪ ".join("(" + " ∩ ".join(tag_system.rule_text(r) for r in g) + ")"
                           for g in groups)
    rule_rows = chr(10).join(
        f'- {r["规则"]}：命中 {r["命中人数"]} 人，转化率 {r["转化率"]:.1%}'
        for _, r in (rule_perf.head(6).iterrows()
                     if rule_perf is not None and not rule_perf.empty else []))
    hit_rows = chr(10).join(
        f'- 命中 {int(r["命中规则数"])} 条：{r["用户数"]} 人，转化率 {r["转化率"]:.1%}'
        for _, r in (hitcount.iterrows()
                     if hitcount is not None and not hitcount.empty else []))
    lift = group_compare.get("提升倍数", 1)
    return REPORT_PROMPT.format(
        plan_text=plan_text, push=summary["推送人数"], recv=summary["到达人数"],
        click=summary["点击人数"], conv=summary["转化人数"],
        ctr=summary["点击率"], cvr=summary["整体转化率"],
        ctrl=group_compare.get("对照组转化率", 0),
        lift="∞" if lift == float("inf") else f"{lift:.2f}",
        rule_rows=rule_rows or "（无）", hit_rows=hit_rows or "（无）",
        sug_text="；".join(suggestions[:4]) or "（无）",
        leak_text=leak_text or "（本轮无个案反查）")
