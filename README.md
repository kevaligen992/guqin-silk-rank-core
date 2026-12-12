> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 古琴桐木斫制琴弦丝质张力择配引擎 (`guqin_silk_rank`)

面向斫琴坊多琴床桐木面板声学测量与湖州生丝琴弦候选项的张力音色择配系统。系统仅依赖 Python 3.11 标准库，支持微批梯度累积、工艺代次状态隔离、离群开裂与传感尖峰拦截、百年老杉高共振长尾保留、SQLite WAL 账本落盘，以及单条/微批/合批/乱序/分片五态批不变验证。

## 本机纯 Python 快速验证与 CLI 探测

无需任何第三方依赖，可直接使用本机 Python 3.11 执行全量单元测试、基准探针与故障演练：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若环境已安装 pytest，也可直接执行
pytest -q

# 运行端到端丝弦择配演示与五态批不变对拍
PYTHONPATH=src python3 -m guqin_silk_rank demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m guqin_silk_rank bench --instruments 600 --batch-size 16

# 运行大偏移归约、工艺换版清零、幂等重放与乐观锁冲突演练
PYTHONPATH=src python3 -m guqin_silk_rank fault-replay

# 启动纯标准库诊断与择配 HTTP 服务
PYTHONPATH=src python3 -m guqin_silk_rank serve --host 127.0.0.1 --port 18559 --db ./luthier_ledger.sqlite3
```

## 子系统架构与数据流

工程采用 `src/guqin_silk_rank/` 分包结构，七个职责独立的业务子包沿单向无环图协作：

1. `paulownia_in`：斫琴坊桐木面板声学与蚕丝弦候选项接入、半开上漆定音窗 `[start_ms, end_ms)` 裁剪、空弦位/填充槽位显式掩码与规范键微批切分。
2. `tension_norm`：工艺代次锁定的面板厚度/弧度/股数/捻度/张力/湿阻特征缩放、缺失哨兵隔离、`1e120`/`1e-120` 极端量级平滑压缩与零方差保护。
3. `warp_shield`：基于 `config/cavity_bounds.json` 物理边界隔离面板开裂与拾音器加速度尖峰，同时保留百年老杉/古桐高共振长尾珍稀琴坯。
4. `overtone_fold`：规范键排序配合 50 位精度 `Decimal` 锚点平移中心矩归约，实现跨琴床分片的可结合、可交换合并，抵御 `1e9 + delta` 大偏移抵消。
5. `timbre_rank`：工艺代次锁定的丝弦音色精排模型，提供微批梯度累积、工艺换版强制清零、L2 梯度范数裁剪与确定性平分决胜排序。
6. `luthier_store`：SQLite WAL 持久化账本，管理工艺版本表、批次幂等去重回执（撤回批次重传含重启后一律拒绝）、乐观锁权重检查点、迟到琴床撤回回滚，以及对账台账与工艺基准榜。
7. `acoustic_diff`：批前/批后精排一致性与分数残差对账（按 `(弦规, 琴床, 漆期)` 身份序列判定，可识别同弦规换首选琴床）、五态等价对拍验证器以及线性扩展基准。

## HTTP 诊断接口概览

- `GET /healthz`：服务存活与 SQLite WAL 日志模式探针。
- `GET /routes`：返回全部已注册接口清单。
- `POST /guqin/strings/rank`：接入候选项批次并完成缩放、降权隔离、微批步进、账本落盘与精排返回；仅登记且启用的工艺会提交正式权重，停用/未登记工艺只产出排名与对账。
- `GET /guqin/store`：查看工艺版本规则、最近批次幂等回执与各工艺最新检查点。
- `POST /guqin/shards/retract`：撤回迟到或异常琴床分片并可选回滚权重修订号。
- `POST /guqin/rules`：注册或更新丝弦择配工艺规则版本。
- `POST /guqin/reconciliations/adjudicate`：裁定指定批次的旧对账是否仍可用于换版。

详细设计与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器化部署

如需在容器内运行 HTTP 服务（宿主机端口 `18559` 映射至容器 `8080`），可在根目录执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18559/healthz
```
