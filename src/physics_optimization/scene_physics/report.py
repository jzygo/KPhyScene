"""One short Markdown table, using paired scenes and excluding fixed bodies."""

from collections import defaultdict
import numpy as np


def metrics(physics):
    original = physics["evaluated_objects"]
    free = [o for o in original if not o["anchored"]]

    def mean(key):
        return float(np.mean([o[key] for o in free])) if free else None

    return dict(
        dynamic_objects=len(free),
        stable_objects=sum(o["stable"] for o in free),
        fallen_objects=sum(o["fallen"] for o in free),
        stable_fraction=mean("stable"),
        fallen_fraction=mean("fallen"),
        mean_max_drift_over_length=mean("max_drift_over_length"),
        mean_max_rotation_deg=mean("max_rotation_deg"),
        pulse_mean_max_drift_over_length=mean("perturb_max_drift_over_length"),
        all_simulated_stable=all(o["stable"] for o in physics["objects"]),
        initial_max_penetration_over_length=physics["metrics"][
            "initial_max_penetration_over_length"
        ],
    )


def write_report(output, results):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["group"]].append(result)
    lines = [
        "# 物理优化前后对比",
        "",
        "源场景的静态 comparison 文件另存于 [comparisons/](comparisons/)，按输入方法／场景分组。",
        "",
        "Baseline 与优化后使用相同的对齐坐标、回收物体、排除列表、墙壁/天花板固定件及碰撞几何；仅优化后执行接触位姿/缩放优化与最多三轮有界静置修正。",
        "",
        "Isaac Sim / PhysX，120 Hz，静置 5 秒，再施加相同小扰动观察 2 秒。稳定条件为最大位移 <0.02L 且最大旋转 <5°；跌落为下降 >0.10L。固定件、回收的辅助物体均不进入原有动态物体指标分母。GIF 只回放前 5 秒。",
        "",
        "| 输入目录 | 完成/输入场景 | 原有动态物体 | 稳定率：前 → 后 | Δ百分点 | 跌落率：前 → 后 | 平均最大位移/L：前 → 后 | 平均最大旋转°：前 → 后 | 扰动位移/L：前 → 后 | 整场达标：前 → 后 | IoU-B：前 → 后 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value, percent=False):
        if value is None:
            return "—"
        return f"{100 * value:.1f}%" if percent else f"{value:.3f}"

    for group, rows in grouped.items():
        complete = [r for r in rows if r["status"] == "complete"]

        def macro(arm, field):
            values = [r[arm][field] for r in complete if r[arm][field] is not None]
            return float(np.mean(values)) if values else None

        def pair(field, percent=False):
            return f"{fmt(macro('baseline', field), percent)} → {fmt(macro('optimized', field), percent)}"

        before, after = (
            macro("baseline", "stable_fraction"),
            macro("optimized", "stable_fraction"),
        )
        delta = (
            f"{100 * (after - before):+.1f}"
            if before is not None and after is not None
            else "—"
        )
        ious = [r["iou_b"] for r in complete if r.get("iou_b") is not None]
        iou = (
            f"{np.mean([s['before'] for s in ious]):.3f} → {np.mean([s['after'] for s in ious]):.3f}"
            if ious
            else "—"
        )
        total = sum(r["baseline"]["dynamic_objects"] for r in complete)
        whole = f"{sum(r['baseline']['all_simulated_stable'] for r in complete)} → {sum(r['optimized']['all_simulated_stable'] for r in complete)}"
        lines.append(
            f"| [{group}]({group}/) | {len(complete)}/{len(rows)} | {total} | {pair('stable_fraction', True)} | {delta} | {pair('fallen_fraction', True)} | {pair('mean_max_drift_over_length')} | {pair('mean_max_rotation_deg')} | {pair('pulse_mean_max_drift_over_length')} | {whole} | {iou} |"
        )
    lines += [
        "",
        "表中指标按场景等权；仅使用前后成对成功场景。整场达标同时要求所有回收辅助物体达标。L 为该输入场景原有物体包围盒对角线中位数，前后保持不变。IoU-B 仅作优化后的独立评分，不参与选择。柔性物体按刚体凸包近似。",
        "",
    ]
    for group, rows in grouped.items():
        complete = [r for r in rows if r["status"] == "complete"]
        fixed = sum(r["coverage"]["fixed_original"] for r in complete)
        recovered = sum(r["coverage"]["recovered"] for r in complete)
        removed = sum(r["coverage"]["excluded"] for r in complete)
        lines.append(
            f"- `{group}`：固定原有物体 {fixed}，回收辅助物体 {recovered}，排除墙装物体 {removed}；前后完全一致。"
        )
    failed = [r for r in results if r["status"] != "complete"]
    if failed:
        lines += ["", "失败场景（未计入前后配对指标）："]
        lines += [
            f"- `{r['group']}/{r['scene_id']}`：{r['error'].splitlines()[-1]}"
            for r in failed
        ]
    path = output / "SUMMARY.md"
    path.write_text("\n".join(lines) + "\n")
    return path
