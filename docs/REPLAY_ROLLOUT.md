# 历史预约重放与分群证据切换（`replay_rollout`）

本模块在既有射箭馆精排引擎与策略版本库之上，实现“用现有策略发布接口重放历史预约 → 对比新旧排序 → 按各组证据决定切换 → 回执写明各组线上实际版本”的渐进式发布闭环。纯 Python 3.11 标准库，复用 `range_policy_vault`（SQLite WAL + 乐观锁 + 缓存广播）、`ranker_flow` 全管线、`range_ranking_eval`（NDCG@K）与 `wal_store`。

## 1. 入口

| 入口 | 说明 |
|---|---|
| `ReplayRolloutService.run(...)` | 编排核心：截止分区、晚到队列、发布候选、配对重放、漂移重评、分群决策、落库、原子写回执 |
| `CLI replay` | `python -m archery_range_rank.cli replay --history-file ... --candidate-policy-file ... --receipt-path ...` |
| `CLI rollout status` / `rollout receipt` | 查看 `group_rollout_assignments` 中各组实际服务版本 / 最近回执 |
| `POST /api/replay/run` | HTTP 触发一次重放（body 支持内联 `history`/`candidate_policy` 或 `history_file`/`candidate_policy_file`） |
| `GET /api/rollout/groups` | 各组路由版本与决策 |
| `POST /api/rank/lanes`（带 `group`/`cohort`/`segment`） | 在线排道按组解析实际策略版本 |

## 2. 数据契约（`sample_data/replay_history.json`）

```json
{
  "replay_id": "REPLAY-...",
  "eval_cutoff_utc": "2026-12-07T18:00:00Z",
  "group_labels": {"regular": "常规会员组", "...": "..."},
  "group_thresholds": {"novice": {"min_samples": 5}},
  "samples": [
    {
      "sample_id": "HIST-REG-02",
      "group": "regular",
      "arrived_at_utc": "2026-12-06T12:10:00Z",
      "request": { "...": "与 /api/rank/lanes 相同的预约请求" },
      "relevance": {"L-18-B1": 3, "L-30-C1": 1}
    }
  ]
}
```

- `arrived_at_utc` 是样本进入重放 feed 的时刻；`request` 是原始预约（清洗、归一化仍走 `archer_pref_prep`）。
- `relevance` 为历史标注相关性；缺失时该样本不计 NDCG 增益（决策不会凭空宣称质量提升）。
- 候选策略是一份完整 `range_policy` 载荷，通过 `ArcheryRankingPipeline.publish_policy` → `RangePolicyVaultService.publish_policy` 发布，携带 `expected_version` 乐观锁与三模块缓存失效回执。

## 3. 规则与实现映射

| 需求 | 实现 | 测试 |
|---|---|---|
| 用现有发布接口发布候选并重放 | `engine.ReplayRolloutService.run` 调用 `pipeline.publish_policy`；配对重放用 `ranker_flow.rank_request_for_edition` 对任意已存版本跑完整管线（独立 edition 服务实例，不受全局活跃版/广播影响） | `test_shipped_fixture_decides_groups_by_evidence_and_safety`、`test_cli_replay_and_rollout_status`、`test_http_replay_run_and_group_routing` |
| 对比新旧排序 | `comparison.py`：每样本产出双版本 `RankingSnapshot`、NDCG@K（复用评测服务）、Kendall τ、top-k 重合、顺序是否变化；回执 `sample_comparisons` 全量留痕 | `TestRankingComparisonMetrics` + 回执断言 |
| 回执写清各组线上实际版本 | 回执每组 `versions.serving_version/config_hash/routing`，顶层 `group_versions_online`；同时写 `group_rollout_assignments` 表；在线 `rank_request(group=...)` 按表路由，响应 `routing.serving_policy_version` | 同上 + 在线路由断言 |
| 总体好转但新手组样本不足 | 决策以组为单位；`RolloutDecisionConfig.min_samples=5`，`novice` 截止前仅 3 样本 → `HOLD_INSUFFICIENT_EVIDENCE`，保留基线 v1；`overall.mean_ndcg_delta>0` 仅描述总体，不构成全馆齐切的门槛 | 夹具测试 + `test_small_sample_count_holds_even_with_positive_delta` |
| 已收益的组先切换、不等全馆 | 各组独立决策；`SWITCH` 组按 `evidence_score = mean_ΔNDCG·√n + 0.01·win_rate`（再按 Δ、样本数、组名确定性 tie-break）排序写入 `switch_order`；`regular`(#1)、`expert`(#2) 当次即切 v2 | `test_switch_order_ranks_strongest_first` + 夹具断言 |
| 截止后晚到样本留到下次重放 | `engine._partition_samples` 按 cutoff 准入；晚到样本 upsert 进 `replay_late_samples`（QUEUED）；下次运行把 `arrived<=new_cutoff` 的队列样本作为 `carried_from_queue` 准入并标记 ADMITTED | `test_late_samples_carry_to_next_replay` |
| 新版推过禁用弓种靶道的组不得切换 | `comparison.detect_banned_bow_hits` 用靶道 `allowed_bows` 扫描候选版终排（trim 后 top-k）；任一命中即整组 `BLOCKED_BANNED_BOW_LANE`，安全否决优先于样本量/收益，serving 钉在基线 | `test_banned_bow_safety_veto_overrides_positive_evidence` + 夹具 `bow_ban_watch`（5 次命中 `L-18-B2`） |
| 并发发布改基线，旧比较作废、按现用版重评 | 评测后复读活跃版本：若与本次评测基线不一致（候选已发布时以“活跃==候选”为稳定判据，否则以“活跃==基线”），把该轮比较写入 `voided_comparisons`/`replay_attempts`（`VOIDED_BASELINE_CHANGED_CONCURRENT_PUBLISH`），令 `baseline=live` 后用同一候选重评；发布乐观锁冲突（`StalePolicyVersionError`）则刷新基线、重置候选后重试；最多 `max_attempts` 轮 | `test_concurrent_publish_voids_old_comparison_and_reevaluates`（hook 注入第二条共享同一 SQLite 的 pipeline 并发发布 v3） |

## 4. 决策状态机（`decisions.build_group_evidence`）

1. 候选终排存在禁用弓种命中 → `BLOCKED_BANNED_BOW_LANE`（serving=本次基线，`BASELINE_VERSION_PINNED`）。
2. 准入样本数 `< min_samples`（支持 `group_thresholds` 覆盖）→ `HOLD_INSUFFICIENT_EVIDENCE`（serving=基线）。
3. 平均 ΔNDCG ≤ `min_mean_ndcg_delta`，或决定性对战胜率（胜/(胜+负)，平局不计）`< min_win_rate` → `HOLD_NO_POSITIVE_EVIDENCE`（serving=基线）。
4. 否则 → `SWITCH`（serving=候选版，`CANDIDATE_VERSION`），进入 `switch_order` 排序。

阈值默认：`min_samples=5`、`cutoff_k=5`、`min_mean_ndcg_delta=0.0`、`min_win_rate=0.5`、`overlap_k=6`；CLI 与 HTTP 均可覆盖。

## 5. 持久化与回执

同一 SQLite WAL 库新增四张表（`ReplayRolloutStore`）：`replay_runs`（回执 JSON + 摘要）、`replay_attempts`（每轮尝试/作废审计）、`replay_late_samples`（晚到队列）、`group_rollout_assignments`（组→版本路由主键）。回执 JSON 经同目录临时文件 + fsync + `os.replace` 原子写出，含 `receipt_sha256`（对除哈希外的规范化 JSON 取 SHA-256）。

随仓权威产物：`receipts/replay_rollout_receipt.json`（由 `scripts/run_replay_rollout.sh` 用隔离状态库 `.replay_state/rollout.sqlite3` 复现；该目录被 `.gitignore` 的 `*.sqlite3*` 规则忽略）。

## 6. 运行与测试

```bash
python3 scripts/build_replay_fixture.py
bash scripts/run_replay_rollout.sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
/opt/py311/bin/python -m pytest -q   # 或 RUNNING.md 的 .venv/bin/python -m pytest -q
```

当前全套 67 个测试通过（原 54 + 新增 13）。
