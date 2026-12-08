> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 射箭馆靶道预约精排与靶距弓种打散及换靶检修时段重排 (`archery_range_rank`)

基于 Python 3.11 纯标准库构建的射箭馆靶道预约精排与重排引擎，面向射箭馆会员预约大厅与场馆排班调度系统，完成请求清洗兜底、单趟 Welford 特征稳健归一化、数值稳定精排打分与自由能异常弓种拒识、靶距弓种滑动打散与最大余额配额分配、换靶检修半开时段拦截与黄金时段时效加权、策略版本乐观锁与跨模块缓存失效、防篡改台账导出及离线评测。

## 技术特点与运行约束

- **Python 3.11 纯标准库**：零第三方运行时依赖，直接兼容原生 Python 3.11 环境与 `linux/arm64` / `linux/amd64` 容器镜像。
- **模块化分层**：8 个业务子包物理隔离，仅通过公开契约与 `service` 门面通信，依赖关系为严格有向无环图（DAG）。
- **数据持久化**：基于 SQLite WAL（`BEGIN IMMEDIATE` 事务与单调版本号）维护策略版本库，并通过 `os.replace` 原子写入导出终排台账。

## 目录结构

```text
.
├── configs/
│   ├── lane_seed.json          # 靶道物理属性、照度风挡与换靶检修初始数据
│   └── range_policy.json       # 默认靶距配额、温度缩放、自由能阈值与黄金时段策略
├── docs/
│   ├── DESIGN.md               # 系统模块划分、关键边界策略与工程不变式
│   └── SPEC.md                 # 数据契约、数学公式、容限与错误码规范
├── sample_data/
│   ├── archer_requests_mixed.json   # 正常及全角/缺失/异常弓种预约样本
│   ├── eval_relevance_edge.json     # 离线评测标注样本（含空池与全负桶）
│   └── maint_windows_dirty.json     # 含重叠、跨时区与边界贴合的换靶检修窗口
├── src/archery_range_rank/
│   ├── archer_pref_prep/       # 弓种与靶距请求清洗与缺省兜底
│   ├── bow_welford_norm/       # 单趟 Welford 靶道物理特征归一化
│   ├── lane_match_ranker/      # 平移 LogSumExp 精排、温度校准、OOD 拒识与批不变推理
│   ├── distance_div_mix/       # 滑动窗口打散与 Decimal 最大余额配额分配
│   ├── target_maint_rerank/    # 换靶检修半开窗剔除与黄金时段时效加权
│   ├── range_policy_vault/     # 策略换版/回滚乐观锁与 config_hash 广播失效
│   ├── replay_rollout/         # 历史重放对比、截止晚到队列、分群证据切换与回执
│   ├── archery_rank_journal/   # 终排重排台账、哈希链与原子 JSON 导出
│   ├── range_ranking_eval/     # NDCG@K 与分布偏差离线评测探针
│   ├── wal_store.py            # SQLite WAL 连接与事务辅助层
│   ├── ranker_flow.py          # 端到端精排重排编排管线（含按组版本路由）
│   ├── http_server.py          # 标准库 ThreadingHTTPServer JSON API
│   └── cli.py                  # CLI 入口（demo / degraded / rank / policy / eval / replay / rollout / serve）
└── tests/                      # 8 个子包单测与端到端测试套件（含 test_replay_rollout.py）
```

重放夹具与产物：

```text
├── configs/replay_candidate_policy.json   # 待评测候选策略（经现有发布接口入库为新版本）
├── sample_data/replay_history.json         # 历史预约重放 feed（分组、到达时间、截止、相关性标注、晚到样本）
├── scripts/build_replay_fixture.py         # 可复现地生成上述重放夹具
└── receipts/replay_rollout_receipt.json    # 最近一次重放回执（各组实际线上版本与决策证据）
```

## 快速运行

### 1. 运行完整单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 场景演示与退化测试

```bash
# 运行标准预约精排与重排演示
PYTHONPATH=src python3 -m archery_range_rank.cli demo

# 运行脏输入、零方差特征、异常弓种与边界换靶窗口退化验证
PYTHONPATH=src python3 -m archery_range_rank.cli degraded

# 启动 HTTP API 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m archery_range_rank.cli serve --host 0.0.0.0 --port 8000
```

### 3. 历史预约重放与按组证据切换（`replay_rollout`）

`src/archery_range_rank/replay_rollout/` 在既有策略版本库之上实现**重放评测 → 分群证据决策 → 按组路由 → 回执审计**的渐进式发布闭环：

```bash
# 生成（或重新生成）随仓的历史重放样本与候选策略
python3 scripts/build_replay_fixture.py

# 用现有策略发布接口发布候选版，重放历史预约，对比 v1/v2 排序并产出回执
PYTHONPATH=src python3 -m archery_range_rank.cli replay \
  --history-file sample_data/replay_history.json \
  --candidate-policy-file configs/replay_candidate_policy.json \
  --receipt-path receipts/replay_rollout_receipt.json

# 查看各组线上实际使用的版本（来自 group_rollout_assignments）
PYTHONPATH=src python3 -m archery_range_rank.cli rollout status
```

关键规则（回执 `receipts/replay_rollout_receipt.json` 全部留痕）：

- **截止与晚到样本**：样本以 `arrived_at_utc <= eval_cutoff_utc` 准入；截止后晚到的样本写入 SQLite `replay_late_samples` 队列，下次重放（截止前移）自动捞出并标记 `ADMITTED`。
- **新旧排序对比**：每个样本分别在基线版与候选版下跑完整管线，计算带标注 NDCG@K、Kendall τ、top-k 重合与逐样本顺序差异（回执 `sample_comparisons`）。
- **按组独立决策**：各组按自身样本量、均值 NDCG 增益与决定性对战胜率决定 `SWITCH` / `HOLD_INSUFFICIENT_EVIDENCE` / `HOLD_NO_POSITIVE_EVIDENCE`；证据充分且有收益的组按证据强度排序先切换，新手组样本不足时继续留在旧版，不等全馆齐样。
- **禁用弓种安全闸门**：候选版终排（top-k）中只要出现靶道 `allowed_bows` 不含该请求弓种的靶道，整组 `BLOCKED_BANNED_BOW_LANE`，保持基线版本，不得切换。
- **并发基线漂移**：重放期间若有并发发布改变线上活跃版本，本次旧比较作废（回执 `voided_comparisons` 记录），引擎自动以当前现用版为基线重新评测，回执状态为 `RE_EVALUATED_AFTER_BASELINE_CHANGE`。
- **回执即版本台账**：回执逐组写明 `versions.serving_version` / `serving_config_hash` / `routing`，并持久化到 `group_rollout_assignments`；`POST /api/rank/lanes` 请求携带 `group`（或 `cohort`/`segment`）时按该表解析实际服务版本，`GET /api/rollout/groups` 可查。HTTP 侧对应 `POST /api/replay/run`。

随仓夹具的预期结论：`regular`（8 样本）与 `expert`（6 样本）证据充分切换到候选 v2；`novice`（截止前 3 样本）样本不足保留 v1；`bow_ban_watch`（5 个光弓 18m 样本）因候选版持续推送禁光弓的 `L-18-B2` 被安全闸门拦截保留 v1；`HIST-NOV-L1`、`HIST-REG-L1` 两个晚到样本进入下次重放队列。

### 4. Docker Compose 启动与健康检查

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:19415/healthz
curl -fsS http://127.0.0.1:19415/routes
```
