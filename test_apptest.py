# -*- coding: utf-8 -*-
"""端到端自动化测试（v2.1 圈选版）。

运行：python test_apptest.py
覆盖：规则圈选引擎（交/并/补/数值边界/多值OR）、方案生成与校验、
人数超限 AI 迭代闭环、AI 打标兜底、AppTest 四区块全流程。
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import data_utils  # noqa: E402
import gen_data  # noqa: E402
import llm  # noqa: E402
import selector  # noqa: E402
import simulation  # noqa: E402
import tagging  # noqa: E402
import tag_system  # noqa: E402

LABELED = "data/用户标签数据_平台导出1000条.csv"
RAW = "data/用户行为数据_原始500条.csv"


def test_selector_engine():
    """圈选引擎：交集/并集/排除/数值边界/多值OR。"""
    df = pd.DataFrame({
        "用户ID": ["U1", "U2", "U3", "U4"],
        "消费弹性": ["低", "高", "低", "中"],
        "年龄": [20, 45, 55, 30],
        "最常购买品类": ["3C数码、食品生鲜", "服饰内衣", "美妆个护", "3C数码"],
        "推送权限": ["开", "关", "开", "开"],
        "30日内登录次数": [5, 20, 1, 8],
    })
    r1 = {"标签": "消费弹性", "运算符": "等于", "值": "低"}
    r2 = {"标签": "年龄", "运算符": "介于", "最小": 18, "最大": None}   # 上不封顶
    r3 = {"标签": "最常购买品类", "运算符": "包含任一", "值": "3C数码、运动户外"}
    ex = {"标签": "推送权限", "运算符": "等于", "值": "关"}

    s_and = selector.select_users(df, [[r1, r2, r3]], [])
    assert set(s_and["selected"]["用户ID"]) == {"U1"}, f"组内交集应只选 U1: {set(s_and['selected']['用户ID'])}"
    s_or = selector.select_users(df, [[r1], [r3]], [])
    assert set(s_or["selected"]["用户ID"]) == {"U1", "U3", "U4"}, "组间并集"
    # 混合：(性别∩低弹性) ∪ 品类 → U1 ∪ U4
    sex = {"标签": "性别", "运算符": "等于", "值": "男"}
    s_mix = selector.select_users(df, [[sex, r1], [r3]], [])
    assert set(s_mix["selected"]["用户ID"]) == {"U1", "U4"}
    assert "条件组1" in s_mix["规则命中"] and "条件组2" in s_mix["规则命中"]
    s_ex = selector.select_users(df, [[r3]], [ex])
    assert set(s_ex["selected"]["用户ID"]) == {"U1", "U4"}, "排除（补集）应剔除 U2"
    s_le = selector.select_users(df, [[{"标签": "30日内登录次数", "运算符": "≤", "值": 5}]], [])
    assert set(s_le["selected"]["用户ID"]) == {"U1", "U3"}
    # 缺失列容错
    s_miss = selector.select_users(df, [[{"标签": "会员等级", "运算符": "等于", "值": "VIP"}]], [])
    assert s_miss["入选人数"] == 0 and s_miss["缺失标签列"] == ["会员等级"]
    print("UNIT OK: selector engine (组内∩/组间∪/混合/补/数值/多值/容错)")


def test_plan_and_revision_loop():
    """方案生成（含校验剔除）+ 人数超限 AI 迭代闭环（模拟引擎）。"""
    df = pd.read_csv(LABELED, encoding="utf-8-sig")
    plan = llm.generate_plan("提升618大促期间3C数码品类的下单转化率",
                             "满减+限时秒杀，主打手机/耳机/平板", 300)
    assert 1 <= len(plan["条件组"]) <= 3
    flat = [r for g in plan["条件组"] for r in g]
    assert 3 <= len(flat) <= 6
    for r in flat:
        ok, _ = tag_system.validate_rule(r)
        assert ok, f"生成规则不合法: {r}"

    # 宽紧策略分层：宽松应比紧缩圈到显著更多人（相对比较，不设死区间）
    p_loose = llm.generate_plan("618全民狂欢满减，全品类参与，人人可领券",
                                "全品类满减", 800, n_users=len(df))
    p_tight = llm.generate_plan("小众高价值品类深度试用邀约，仅面向高活跃核心用户定向邀约",
                                "高活跃核心用户定向邀约", 50, n_users=len(df))
    s_loose = selector.select_users(df, p_loose["条件组"], p_loose["排除规则"])
    s_tight = selector.select_users(df, p_tight["条件组"], p_tight["排除规则"])
    assert s_loose["入选人数"] > s_tight["入选人数"], (
        f"宽松 {s_loose['入选人数']} 应多于紧缩 {s_tight['入选人数']}")

    # 标签去重：同一【组内】不可重复（跨组允许——并集语义）；排除规则独立查重
    dup_plan = llm.generate_plan("提升销量", "满减促销", 300)
    dup_plan["条件组"] = [
        [{"标签": "年龄", "运算符": "介于", "最小": 18, "最大": 50},
         {"标签": "年龄", "运算符": "介于", "最小": 20, "最大": 40}],
        [{"标签": "消费弹性", "运算符": "等于", "值": "低"}]]
    dup_plan["排除规则"] = [{"标签": "推送权限", "运算符": "等于", "值": "关"},
                          {"标签": "推送权限", "运算符": "等于", "值": "开"}]
    ok_plan, errs = tag_system.sanitize_plan(dup_plan)
    g0_names = [r["标签"] for r in ok_plan["条件组"][0]]
    excl_names = [r["标签"] for r in ok_plan["排除规则"]]
    assert len(g0_names) == len(set(g0_names)), f"组内去重失败: {g0_names}"
    assert len(excl_names) == len(set(excl_names)), f"排除去重失败: {excl_names}"
    assert any("重复" in str(e) for e in errs), "应记录重复剔除说明"
    # 跨组允许重复：组1和组2都可含年龄
    dup2 = {"方案名": "x", "条件组": [
        [{"标签": "年龄", "运算符": "介于", "最小": 18, "最大": 30}],
        [{"标签": "年龄", "运算符": "介于", "最小": 40, "最大": None}]],
        "排除规则": []}
    ok2, _ = tag_system.sanitize_plan(dup2)
    assert len(ok2["条件组"]) == 2, "跨组同标签应被允许（并集语义）"

    # 构造超员场景：目标很小，迭代后人数应下降
    sel = selector.select_users(df, plan["条件组"], plan["排除规则"])
    small_target = max(10, sel["入选人数"] // 4)
    if sel["入选人数"] > small_target:
        plan2 = llm.revise_plan(plan, small_target, sel["入选人数"], sel["规则命中"])
        assert plan2.get("调整说明"), "迭代方案应附调整说明"
        sel2 = selector.select_users(df, plan2["条件组"], plan2["排除规则"])
        assert sel2["入选人数"] <= sel["入选人数"], "收紧策略下迭代后人数不应增加"
        print(f"UNIT OK: revision loop ({sel['入选人数']} -> {sel2['入选人数']}, target={small_target})")
    else:
        print("UNIT OK: revision loop (skipped, base selection small)")


def test_tagging_fallback():
    """AI 打标兜底：原始数据 → 标签可行性检查 → 通用引擎打标。"""
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    processed, log_df, meta, filled = data_utils.normalize_data(raw)
    cols = data_utils.informative_columns(processed)
    tags = ["消费弹性", "最常购买品类", "活跃时间", "会员等级"]
    support = llm.check_tag_support(tags, cols, mode="mock")
    rules = {t: v["规则"] for t, v in support.items()
             if not t.startswith("_") and v.get("可支持")}
    assert "消费弹性" in rules and "最常购买品类" in rules and "活跃时间" in rules
    assert "会员等级" not in rules, "原始数据无会员字段，应判不可支持（不生成该标签）"
    tags_long, wide, user_tags = tagging.tag_users_generic(processed, filled, rules, list(rules.keys()))
    assert len(tags_long) == 500 * len(rules)
    vals = set(tags_long.loc[tags_long["标签"] == "消费弹性", "值"])
    assert vals <= {"高", "中", "低"}
    print(f"UNIT OK: tagging fallback (tags={len(rules)}, rows={len(tags_long)})")


def test_simulation():
    sel = pd.DataFrame({"用户ID": [f"U{i:03d}" for i in range(100)],
                        "响应倾向": [0.3 + 0.7 * (i % 5) / 4 for i in range(100)]})
    a = simulation.run_all(sel, 10, 7)
    b = simulation.run_all(sel, 10, 7)
    pd.testing.assert_frame_equal(a, b)
    assert not a["已转化"].equals(simulation.run_all(sel, 5, 7)["已转化"])
    ctrl = simulation.build_control_group(
        pd.DataFrame({"用户ID": sel["用户ID"]}), set(sel["用户ID"][:50]), 50, seed=1)
    assert len(ctrl) == 50 and not ctrl["用户ID"].isin(sel["用户ID"][:50]).any()
    print("UNIT OK: simulation + control group")


def st_edit_groups(at):
    pe = at.session_state.get("plan_edit") or {"条件组": []}
    return pe.get("条件组", [])


def test_app_flow():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(pathlib.Path(__file__).parent / "app.py"),
                           default_timeout=180)
    at.run()
    assert not at.exception, f"首次渲染异常: {at.exception}"

    # ① 先导入数据，再生成方案并确认（新顺序：数据在①）
    at.button(key="btn_load_labeled").click().run()
    assert not at.exception and at.session_state["data_ok"]
    at.button(key="btn_plan").click().run()
    assert not at.exception
    assert "plan_draft" in at.session_state
    at.button(key="btn_confirm_plan").click().run()
    assert not at.exception and at.session_state["plan_confirmed"]
    plan = at.session_state["plan"]
    assert len(plan["条件组"]) >= 1 and sum(len(g) for g in plan["条件组"]) >= 3

    # ② 圈选执行
    assert not at.exception, f"圈选执行异常: {at.exception}"
    sel = at.session_state["selection"]
    assert sel["总数"] == 1000
    assert sel["缺失标签列"] == [], "已打标示例应覆盖方案全部标签"

    # 迭代闭环回归：超限 → AI 重圈 → ① 编辑器内容应更新为新方案（修复控件状态粘滞）
    if sel["入选人数"] > int(at.session_state["target_count"]):
        old_rules = [dict(r) for g in st_edit_groups(at) for r in g]
        at.button(key="btn_revise").click().run()
        assert not at.exception, f"迭代异常: {at.exception}"
        new_draft = at.session_state["plan_draft"]
        assert new_draft.get("调整说明"), "迭代方案应附调整说明"
        new_rules = [dict(r) for g in at.session_state["plan_edit"]["条件组"] for r in g]
        assert new_rules != old_rules, "迭代后编辑器规则应发生变化"
        # 迭代后回到未确认状态，重新确认
        at.button(key="btn_confirm_plan").click().run()
        assert not at.exception and at.session_state["plan_confirmed"]
        sel = at.session_state["selection"]

    # ③ 推流（固定种子保证断言可复现）
    at.checkbox(key="sim_random").set_value(False).run()
    at.slider(key="n_batches").set_value(4).run()
    if sel["入选人数"] > 0:
        at.button(key="btn_push").click().run()
        assert not at.exception
        events = at.session_state["events_df"]
        ctrl = at.session_state["ctrl_events"]
        assert len(events) == sel["入选人数"]
        assert len(ctrl) == min(sel["入选人数"], 1000 - sel["入选人数"])
        print("APPTEST OK: selected=%d pushed=%d converted=%d ctrl=%d"
              % (sel["入选人数"], len(events), int(events["已转化"].sum()), len(ctrl)))
    else:
        print("APPTEST OK: selection empty (rules strict), flow rendered without error")


def test_leak_analysis_and_lookup():
    """个案反查：漏圈归因（mock）+ 补圈不重复 + 责任判定数据结构。"""
    import selector as _sel
    df = pd.read_csv(LABELED, encoding="utf-8-sig")
    plan = llm.generate_plan("提升618销量", "3C满减", 300, n_users=1000)
    selr = _sel.select_users(df, plan["条件组"], plan["排除规则"])
    in_pkg = set(selr["selected"]["用户ID"])
    # 构造漏圈个案：取不在包内的前 5 人
    leaks = []
    for uid in [u for u in df["用户ID"] if u not in in_pkg][:5]:
        prow = df[df["用户ID"] == uid].iloc[0]
        misses = []
        for g in plan["条件组"]:
            for r in g:
                if not _sel.apply_rule(df[df["用户ID"] == uid], r).iloc[0]:
                    misses.append(tag_system.rule_text(r))
        leaks.append({"用户ID": uid,
                      "标签": {c: prow[c] for c in ["消费弹性", "年龄", "最常购买品类"]},
                      "未命中条件": misses})
    assert len(leaks) == 5 and all(l["未命中条件"] for l in leaks)
    la = llm.analyze_leak(leaks, plan, mode="mock")
    assert la["归因"] and la["下一轮修正建议"] and la["漏圈人数"] == 5
    assert la["是否建议本轮直接补圈"] in ("是", "否")
    # revise 注入 leak_note 后仍产出合法方案
    note = "；".join(la["下一轮修正建议"][:2])
    p2 = llm.revise_plan(plan, 100, selr["入选人数"], selr["规则命中"],
                         leak_note=note)
    flat = [r for g in p2["条件组"] for r in g]
    for r in flat:
        ok, _ = tag_system.validate_rule(r)
        assert ok
    print(f"UNIT OK: leak analysis (5 cases, {len(la['归因'])} reasons) + revise with note")


if __name__ == "__main__":
    test_selector_engine()
    test_plan_and_revision_loop()
    test_tagging_fallback()
    test_simulation()
    test_leak_analysis_and_lookup()
    test_app_flow()
    print("ALL TESTS PASSED")
