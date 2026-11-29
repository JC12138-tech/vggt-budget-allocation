"""Compact development-only report and figure; no held-out predictions."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.inference import read_completed
from vggt_budget.planning import read_json, write_json
from vggt_budget.protocol import choose_fixed


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, wall = [], {}
    for scene in ("pipes", "courtyard"):
        folder = ROOT/"outputs/development_v2"/scene
        metadata = read_json(folder/"metadata.json")
        assert metadata["status"] == "completed"
        rows.extend(read_completed(folder/"results.jsonl"))
        wall[scene] = sum(s["wall_seconds"] for s in metadata["sessions"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"], row["views"], row["long_edge"], row.get("detail_long_edge", 0)].append(row)
    grouped = []
    for (scene, views, edge, detail), values in sorted(groups.items()):
        valid = [r for r in values if r["status"] == "ok"]
        item = {"scene": scene, "views": views, "long_edge": edge, "detail_long_edge": detail,
                "attempted": len(values), "valid": len(valid)}
        if valid:
            item.update(abs_rel=mean(r["depth"]["abs_rel"] for r in valid),
                        delta_1_25=mean(r["depth"]["delta_1_25"] for r in valid),
                        auc_30=mean(r["pose_vggt"]["auc_30"] for r in valid),
                        forward_seconds=median(r["inference_seconds"] for r in valid),
                        max_forward_seconds=max(r["inference_seconds"] for r in valid),
                        peak_gib=max(r["peak_allocated_gib"] for r in valid))
        grouped.append(item)
    destination = ROOT/"results/preflight_20261129"
    write_json(destination/"development_grouped.json", grouped)
    budgets = read_json(ROOT/"configs/formal_v1.json")["time_budgets_seconds"]
    choices = choose_fixed(rows, budgets)
    counts = {s: dict(Counter(r["status"] for r in rows if r["scene"] == s)) for s in wall}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, scene in zip(axes, wall):
        for edge, color in ((224, "#2878b5"), (336, "#d97706"), (518, "#8a4daf")):
            points = sorted([r for r in grouped if r["scene"] == scene and r["long_edge"] == edge
                             and r["detail_long_edge"] == 0 and r["valid"]], key=lambda r: r["forward_seconds"])
            ax.plot([r["forward_seconds"] for r in points], [r["abs_rel"] for r in points], "o-", color=color, label=f"R={edge}")
            for row in points:
                ax.annotate(str(row["views"]), (row["forward_seconds"], row["abs_rel"]), xytext=(3, 5), textcoords="offset points", fontsize=8)
        ax.set(title=scene, xlabel="GPU-resident full-forward time (seconds)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Query depth AbsRel (lower is better)")
    axes[1].legend()
    fig.suptitle("Development v2: uniform head-tap cache, native-image inputs")
    fig.text(.5, .02, "Labels: view counts. Quality: mean across subsets; time: median. All-view settings have one subset. OOM excluded.", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .05, 1, .94])
    fig.savefig(destination/"development_tradeoffs.png", dpi=160)
    fig.savefig(destination/"development_tradeoffs.pdf")
    lines = ["# 正式实验前检查结果", "", "这是两个开发场景的 v2 结果，正式留出场景尚未运行模型。历史 pilot 保留原始计时和内存实现，不与新成本混用。", "",
             f"本轮总计 {len(rows)} 个配置，状态：`{counts}`。含模型加载、预热、三次重复、指标和保存，两个场景分别用时 {wall['pipes']/60:.1f} / {wall['courtyard']/60:.1f} 分钟。", "",
             "| 场景 | 图数 | 输入边长 | AbsRel ↓ | 完整前向秒 | 峰值 GiB |", "| --- | --- | --- | --- | --- | --- |"]
    for r in grouped:
        if r["detail_long_edge"] == 0:
            values = f"{r['abs_rel']:.4f} | {r['forward_seconds']:.3f} | {r['peak_gib']:.2f}" if r["valid"] else "OOM | — | —"
            lines.append(f"| {r['scene']} | {r['views']} | {r['long_edge']} | {values} |")
    lines += ["", "固定基线仅由开发场景确定，要求该配置在两场景所有种子上均满足预算：", ""]
    for budget, choice in choices.items():
        lines.append(f"- {budget} 秒："+(f"{choice['requested_views']} 张 × {choice['long_edge']}；开发平均 AbsRel {choice['development_abs_rel']:.4f}。" if choice else "无统一可行配置。"))
    lines += ["", "内存修复扩大可比较范围，并不保证更多图改善准确度；需要正式六场景评价。AUC 已与官方实现核对。细节对照保留为诊断，不参与固定基线选择。", "",
              "正式流程与结论边界见 [协议](FORMAL_PROTOCOL.md)，启动方法见 [简单说明](RUN_FORMAL_ZH.md)。", ""]
    (ROOT/"docs/PREFLIGHT_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print({"wall_seconds": wall, "status_counts": counts, "fixed": choices})


if __name__ == "__main__":
    main()
