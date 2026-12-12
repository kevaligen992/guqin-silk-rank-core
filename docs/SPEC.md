# 数据契约与接口规范 (`guqin_silk_rank`)

## 1. 核心数据契约

### 1.1 面板与蚕丝弦候选项 (`SoundboardCandidate`)

| 字段名 | 类型 | 约束与说明 |
| --- | --- | --- |
| `instrument_id` | `str` | 古琴编号；非填充记录必填且非空 |
| `bench_id` | `str` | 斫琴坊琴床标识；非填充记录必填 |
| `craft_version` | `str` | 工艺代次编号（如 `tang_v2026_04`） |
| `string_slot` | `int` | 弦位编号，有效范围 `1..7`；其余值按空弦位掩码隔离 |
| `candidate_gauge_id` | `str` | 候选丝弦规格标识；为空时按空弦位掩码隔离 |
| `lacquer_epoch_ms` | `int` | 上漆定音测量毫秒时间戳 |
| `panel_thickness_mm` | `float \| null` | 桐木面板厚度（mm），支持哨兵与空值隔离 |
| `arch_camber_mm` | `float \| null` | 面板拱度（mm） |
| `cavity_volume_cc` | `float \| null` | 共鸣箱有效容积（cc） |
| `silk_strands` | `float \| null` | 蚕丝股数 |
| `twist_turns_per_m` | `float \| null` | 每米捻度（圈/米） |
| `silk_tension_n` | `float \| null` | 实测定音张力（N） |
| `humidity_rh_pct` | `float \| null` | 测量环境相对湿度（%） |
| `overtone_q_factor` | `float \| null` | 泛音品质因数 |
| `sustain_sec` | `float \| null` | 余韵衰减时长（秒） |
| `pickup_accel_g` | `float` | 测振拾音器瞬时加速度（g），默认 `0.0` |
| `wood_grade` | `str` | 面板木质等级，默认 `standard_paulownia`；珍稀等级含 `century_cedar`、`heritage_paulownia`、`ancient_fir` |
| `wood_age_years` | `int` | 材龄（年），须为非负整数 |
| `panel_crack_flag` | `bool` | 面板开裂巡检标志，默认 `false` |
| `is_padding` | `bool` | 批次对齐填充槽位标志，默认 `false` |
| `target_relevance` | `float` | 历史试音参考评分，用于微批监督梯度步进 |

### 1.2 上漆定音时间窗 (`LacquerWindowSpec`)

- 窗口遵循左闭右开语义 `[start_ms, end_ms)`。
- 满足 `start_ms <= lacquer_epoch_ms < end_ms` 的记录进入活性集合。
- 小于 `start_ms` 标记为 `window_too_early`；大于等于 `end_ms` 标记为 `window_expired`。

### 1.3 配置文件规范

- `config/string_gauges.json`：定义基准工艺代次与 1..7 弦位标准湖州生丝规格（股数、捻度、标称张力、弦径与上胶比例）。
- `config/cavity_bounds.json`：定义桐木面板厚度、弧度、腔体容积、张力、湿度、泛音品质因数标准上限与老杉珍稀上限，以及拾音器加速度尖峰阈值与降权系数。

## 2. HTTP 接口契约

所有响应均使用 `application/json; charset=utf-8`。

| 方法与路径 | 状态码 | 说明 |
| --- | --- | --- |
| `GET /healthz` | `200` | 返回 `status`、`service` 与 SQLite `journal_mode` |
| `GET /routes` | `200` | 返回完整路由目录 |
| `POST /guqin/strings/rank` | `200` / `400` / `409` | 接收 `batch_id`、`craft_version`、`micro_batch_size`、可选 `window` 与 `candidates` 数组，返回折叠摘要、修订号、对账报告与精排列表 |
| `GET /guqin/store` | `200` | 返回已登记工艺规则、最近批次幂等回执与各工艺最新检查点 |
| `POST /guqin/shards/retract` | `200` / `400` | 接收 `bench_id`、`craft_version`、`reason` 及可选 `rollback_to_revision`，返回被撤回批次与回滚后修订号 |
| `POST /guqin/rules` | `201` / `400` | 接收 `craft_version`、`description` 及可选 `bounds_version`、`active`，登记或更新工艺版本 |
| `POST /guqin/reconciliations/adjudicate` | `200` / `400` / `404` | 接收 `batch_id`，裁定该批次旧对账是否仍可用于换版，返回 `usable_for_version_change` 与 `reason` |

### 2.1 进件权重提交与对账可用性规则

- 仅当工艺规则已登记且 `active=true` 时，批次步进才会落盘正式权重检查点；`active=false`（停用）与未登记（试制）工艺照常完成折叠、精排与对账并返回报告，但 `official_weight_committed=false` 且正式权重修订号不变。
- 批次回执按 `batch_id` 幂等；已撤回的批次（含重启后）重传一律返回 `409`，不会再次生效。
- 对账比较排名时按 `(弦规, 琴床, 漆期)` 完整身份序列判定，同弦规换首选琴床会以 `same_gauge_bench_swap` 计入 `rank_mismatches` 并列入 `same_gauge_bench_swaps`。
- 每次正式进件提交后刷新该工艺的基准榜摘要（`baseline_rank_digest`/`baseline_revision`）；若基准榜发生变化（`baseline_changed=true`），先前批次对账即不可再用于换版（`prior_reconciliation_usable=false`），可经裁定接口按 `batch_id` 查询。

错误码语义：
- `400 Bad Request`：JSON 解析失败、缺少必填字段、字段类型错误、混合工艺代次或无效窗口参数。
- `409 Conflict`：同一 `batch_id` 携带不同内容摘要重放、撤回批次重传、乐观锁修订号冲突或工艺代次不匹配。

## 3. CLI 命令规范

- `python3 -m guqin_silk_rank demo`：运行包含填充槽、开裂琴坯与百年老杉样本的端到端演示，并输出五态批不变对拍结果 JSON。
- `python3 -m guqin_silk_rank bench --instruments N --batch-size B`：按双尺度探针运行性能与内存测试，输出 `throughput_cps`、`p95_ms`、`peak_kb` 及 `linear_scaling_ratio`。
- `python3 -m guqin_silk_rank fault-replay`：依次演练 `1e9 + delta` 大偏移分片归约、工艺换版清零拦截、幂等重放与摘要冲突、乐观锁冲突以及迟到琴床撤回回滚。
- `python3 -m guqin_silk_rank serve --host H --port P --db PATH`：启动多线程标准库 HTTP 服务。

## 4. 二期契约预留

后续演进将在 `POST /guqin/strings/rank` 响应中向后兼容地新增可选字段 `chord_balance_summary`（七弦联合张力均衡评估）与 `seasonal_calibration_tag`（温湿季节档案标识），并保留现有字段语义不变。
