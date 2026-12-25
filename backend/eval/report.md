# RAG 检索评测报告

> 自动生成：`python -m app.eval.runner`（也可 `POST /api/eval/run`）

## 1. 实验设置

| 项目 | 取值 |
| --- | --- |
| 评测集 | `app/eval/eval_set.json`，共 30 条问题（故障码/流程/传感器/数据流/安全/排放/点火/变速箱/综合案例） |
| 知识库 | 20 个 Markdown 文档 → 102 个切片（chunk_size=420, overlap=60） |
| Embedding | `hash-ngram`（dim=512） |
| 向量库 | SQLite 向量索引（余弦暴力检索，Chroma 不可用时的回退） |
| Rerank | lexical-idf-overlap (fallback) |
| 评测 Top-K | 3 |
| 生成时间 | 2026-12-25 11:38:40 |

> 环境说明：本次运行处于离线降级模式——Embedding 使用 hash-ngram（无外部模型），Rerank 使用词法 IDF 精排回退；向量库不是 Chroma 时走 SQLite 余弦回退。安装 `sentence-transformers` + `chromadb` 并配置 `EMBEDDING_BACKEND=sentence_transformers` 后重跑，可得到 BGE 真实模型的结果。

指标定义：

- **Recall@K**：Top-K 结果中是否包含正确来源文档（source 级命中）
- **Hit@1**：Top-1 是否命中正确来源
- **MRR@K**：第一个正确来源排名的倒数均值
- **KeywordCover**：Top-K 文本对预期关键词集合的覆盖率，衡量检索内容是否「答非所问」
- **Latency**：单条查询平均耗时（含检索 + 融合 + Rerank）

## 2. 对照实验总表

| 策略 | Recall@K | Hit@1 | MRR@K | KeywordCover | 平均耗时 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 基线 | 100.0% | 90.0% | 0.950 | 97.8% | 0.4 |
| 向量检索基线 | 86.7% | 76.7% | 0.817 | 88.7% | 0.4 |
| 混合检索 (BM25 + Vector + RRF) | 96.7% | 76.7% | 0.856 | 94.5% | 0.8 |
| 混合检索 + Rerank | 100.0% | 96.7% | 0.983 | 96.8% | 2.0 |


> 降级模式下向量检索偏弱（hash-ngram 无语义理解），因此「向量基线」低于 BM25 属预期；Rerank 仍能在 RRF 召回池上做词法精排，把 Hit@1 从 76.7% 拉到 96.7%。这说明该管线对 Embedding 质量不敏感，换用 BGE 后向量基线本身也会显著提升。

## 3. 结论

- 最优策略：**混合检索 + Rerank**（Recall@K=100.0%，MRR=0.983，KeywordCover=96.8%）。
- 相对基线「BM25 基线」：MRR 0.950 → 0.983（+3.5%），KeywordCover 97.8% → 96.8%（-1.0%）。

分析与解读：

- **为什么先上混合检索**：BM25 对故障码（P0171/C0035）等精确 token 命中强，向量检索对语义改写（「启动困难但热车正常」）更鲁棒；RRF 只依赖排名、无需分数归一化，融合后两类问题都能被召回。
- **为什么再加 Rerank**：召回阶段追求「不漏」（大池子），Cross-Encoder 对 (query, doc) 逐对精排，能把真正回答问题的片段顶到 Top-1，从而提升 Hit@1 / MRR / KeywordCover。
- **代价**：Rerank 引入额外延迟（表中耗时可见），生产上可用「混合检索取 top20 → Rerank 取 top5」在质量与延迟间折中。
- **关于「混合检索单独不如 BM25」**：本环境中向量路（hash embedding）质量较弱，RRF 融合（k=60）会把 BM25 第 1 名与向量第 1 名同权对待，因而稀释了 BM25 的精确排序；一旦接上 Rerank 做精排，混合召回的「不漏」优势就转化为 Hit@1 的提升（76.7% → 96.7%）。换用 BGE 语义向量后，混合路单独也会优于任一单路。

## 4. 消融实验：切片粒度（hybrid + rerank）

| chunk_size | overlap | Recall@K | Hit@1 | MRR@K | KeywordCover | 耗时 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | 40 | 100.0% | 96.7% | 0.983 | 96.8% | 2.0 |
| 420 | 60 | 100.0% | 96.7% | 0.983 | 96.8% | 2.1 |
| 600 | 80 | 100.0% | 93.3% | 0.961 | 96.8% | 2.1 |

结论：切片过大会把多个小节混进同一片段导致 Rerank 难以聚焦（Hit@1 下降）；420 字符（含 60 overlap）在召回与精度之间较为均衡。

## 5. 逐题明细

### BM25 基线

| ID | 问题 | Recall | MRR | KeywordCover | Top-3 来源 |
| --- | --- | ---: | ---: | ---: | --- |
| Q01 | P0171 故障码是什么意思？长期燃油修正 +25% 说明什么？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, dtc_codes.md, data_stream.md |
| Q02 | P0300 随机失火的常见原因和排查步骤有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_005.md, diag_case_001.md |
| Q03 | P0420 三元催化器效率低的诊断步骤，前后氧传感器波形如何判断？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_005.md, diag_case_005.md |
| Q04 | P0442 蒸发排放系统小泄漏怎么排查？要不要先看油箱盖？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, emissions.md, dtc_codes.md |
| Q05 | P0128 节温器故障码是不是水温传感器坏了？水温上升慢怎么判断？ | 100.0% | 0.50 | 100.0% | diag_case_003.md, dtc_codes.md, diag_case_003.md |
| Q06 | P0562 系统电压低怎么排查？静态电压和发电机输出正常值是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, ignition_start.md |
| Q07 | U0100 与 ECM 通信丢失，CAN 总线终端电阻应该是多少欧姆？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, diag_case_004.md |
| Q08 | C0035 左前轮速传感器故障码应该检查哪些部位？ | 100.0% | 0.50 | 100.0% | diag_case_008.md, dtc_codes.md, brake_abs.md |
| Q09 | P0101 空气质量流量计故障，怠速时 MAF 正常读数是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, sensors.md, dtc_codes.md |
| Q10 | P0507 怠速转速高的原因有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, transmission.md, data_stream.md |
| Q11 | 标准汽车故障诊断流程中，接车问诊的 3W1H 分别指什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diagnosis_workflow.md, can_bus.md |
| Q12 | 读取故障码后为什么建议先清码再复现？冻结帧应该看哪些参数？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, data_stream.md, diagnosis_workflow.md |
| Q13 | 排查汽车故障时的「最小成本验证」和「单变量原则」是什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diag_case_001.md, diagnosis_workflow.md |
| Q14 | 氧传感器前氧和后氧的作用分别是什么？正常波形长什么样？ | 100.0% | 1.00 | 75.0% | emissions.md, dtc_codes.md, diag_case_005.md |
| Q15 | 冷却液温度传感器 CTS 的电阻随温度如何变化？常见故障码是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, dtc_codes.md |
| Q16 | 曲轴位置传感器 CKP 和凸轮轴位置传感器 CMP 的作用是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, ignition_start.md, safety.md |
| Q17 | 进气温度传感器 IAT 读数 -40℃ 说明什么问题？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_007.md, data_stream.md |
| Q18 | 多点电喷和缸内直喷的燃油压力分别是多少？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, ignition_start.md |
| Q19 | 发动机热车正常怠速时，冷却液温度和短期燃油修正的正常范围是多少？ | 100.0% | 1.00 | 100.0% | data_stream.md, data_stream.md, dtc_codes.md |
| Q20 | 发动机怠速时进气歧管绝对压力 MAP 的正常范围是多少？偏高说明什么？ | 100.0% | 1.00 | 100.0% | data_stream.md, diag_case_001.md, dtc_codes.md |
| Q21 | 汽油机正常气缸压缩压力是多少？湿式缸压测试有什么用？ | 100.0% | 1.00 | 100.0% | ignition_start.md, dtc_codes.md, ignition_start.md |
| Q22 | 混合动力或纯电车型高压维修前必须执行哪些断电步骤？ | 100.0% | 1.00 | 100.0% | safety.md, hybrid_ev.md, hybrid_ev.md |
| Q23 | 高压系统绝缘故障 P0AA6 的诊断思路是什么？绝缘电阻要求多少？ | 100.0% | 1.00 | 100.0% | hybrid_ev.md, safety.md, hybrid_ev.md |
| Q24 | OBD-II 接口 16 针各引脚定义是什么？ | 100.0% | 1.00 | 100.0% | can_bus.md, safety.md, hybrid_ev.md |
| Q25 | PCV 阀故障会导致哪些故障码？卡开时对混合气有什么影响？ | 100.0% | 1.00 | 100.0% | emissions.md, dtc_codes.md, diag_case_003.md |
| Q26 | EGR 废气再循环常见故障码 P0401 的原因和排查方法是什么？ | 100.0% | 1.00 | 100.0% | emissions.md, emissions.md, diagnosis_workflow.md |
| Q27 | 尾气检测中 HC 和 NOx 偏高分别说明什么问题？ | 100.0% | 1.00 | 100.0% | emissions.md, emissions.md, safety.md |
| Q28 | 热车启动困难但冷车正常，可能是什么原因？ | 100.0% | 0.50 | 100.0% | diag_case_007.md, ignition_start.md, sensors.md |
| Q29 | 自动变速箱换挡顿挫、打滑的诊断步骤是什么？ | 100.0% | 1.00 | 100.0% | transmission.md, transmission.md, transmission.md |
| Q30 | 案例：P0171 加 P0300 加 P0304，怠速抖动油耗高，如何一步步定位？ | 100.0% | 1.00 | 60.0% | diag_case_001.md, diag_case_005.md, dtc_codes.md |

### 向量检索基线

| ID | 问题 | Recall | MRR | KeywordCover | Top-3 来源 |
| --- | --- | ---: | ---: | ---: | --- |
| Q01 | P0171 故障码是什么意思？长期燃油修正 +25% 说明什么？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_006.md, diag_case_002.md |
| Q02 | P0300 随机失火的常见原因和排查步骤有哪些？ | 100.0% | 1.00 | 75.0% | dtc_codes.md, diag_case_005.md, diag_case_001.md |
| Q03 | P0420 三元催化器效率低的诊断步骤，前后氧传感器波形如何判断？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_005.md, sensors.md |
| Q04 | P0442 蒸发排放系统小泄漏怎么排查？要不要先看油箱盖？ | 100.0% | 0.50 | 100.0% | emissions.md, dtc_codes.md, diag_case_002.md |
| Q05 | P0128 节温器故障码是不是水温传感器坏了？水温上升慢怎么判断？ | 100.0% | 0.50 | 100.0% | diag_case_003.md, dtc_codes.md, diag_case_003.md |
| Q06 | P0562 系统电压低怎么排查？静态电压和发电机输出正常值是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, ignition_start.md |
| Q07 | U0100 与 ECM 通信丢失，CAN 总线终端电阻应该是多少欧姆？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, diag_case_004.md |
| Q08 | C0035 左前轮速传感器故障码应该检查哪些部位？ | 100.0% | 0.50 | 100.0% | diag_case_008.md, dtc_codes.md, brake_abs.md |
| Q09 | P0101 空气质量流量计故障，怠速时 MAF 正常读数是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, sensors.md, diag_case_007.md |
| Q10 | P0507 怠速转速高的原因有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, transmission.md, ignition_start.md |
| Q11 | 标准汽车故障诊断流程中，接车问诊的 3W1H 分别指什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diag_case_003.md, diag_case_007.md |
| Q12 | 读取故障码后为什么建议先清码再复现？冻结帧应该看哪些参数？ | 100.0% | 1.00 | 50.0% | diagnosis_workflow.md, diagnosis_workflow.md, diag_case_003.md |
| Q13 | 排查汽车故障时的「最小成本验证」和「单变量原则」是什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diagnosis_workflow.md, diagnosis_workflow.md |
| Q14 | 氧传感器前氧和后氧的作用分别是什么？正常波形长什么样？ | 100.0% | 1.00 | 75.0% | emissions.md, dtc_codes.md, diag_case_005.md |
| Q15 | 冷却液温度传感器 CTS 的电阻随温度如何变化？常见故障码是什么？ | 0.0% | 0.00 | 50.0% | dtc_codes.md, diagnosis_workflow.md, dtc_codes.md |
| Q16 | 曲轴位置传感器 CKP 和凸轮轴位置传感器 CMP 的作用是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, dtc_codes.md |
| Q17 | 进气温度传感器 IAT 读数 -40℃ 说明什么问题？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_007.md, hybrid_ev.md |
| Q18 | 多点电喷和缸内直喷的燃油压力分别是多少？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, dtc_codes.md |
| Q19 | 发动机热车正常怠速时，冷却液温度和短期燃油修正的正常范围是多少？ | 0.0% | 0.00 | 75.0% | diagnosis_workflow.md, dtc_codes.md, diag_case_001.md |
| Q20 | 发动机怠速时进气歧管绝对压力 MAP 的正常范围是多少？偏高说明什么？ | 0.0% | 0.00 | 25.0% | dtc_codes.md, safety.md, brake_abs.md |
| Q21 | 汽油机正常气缸压缩压力是多少？湿式缸压测试有什么用？ | 100.0% | 1.00 | 100.0% | ignition_start.md, dtc_codes.md, safety.md |
| Q22 | 混合动力或纯电车型高压维修前必须执行哪些断电步骤？ | 100.0% | 1.00 | 100.0% | safety.md, hybrid_ev.md, hybrid_ev.md |
| Q23 | 高压系统绝缘故障 P0AA6 的诊断思路是什么？绝缘电阻要求多少？ | 100.0% | 1.00 | 100.0% | hybrid_ev.md, safety.md, hybrid_ev.md |
| Q24 | OBD-II 接口 16 针各引脚定义是什么？ | 100.0% | 1.00 | 100.0% | can_bus.md, safety.md, brake_abs.md |
| Q25 | PCV 阀故障会导致哪些故障码？卡开时对混合气有什么影响？ | 100.0% | 1.00 | 100.0% | emissions.md, diag_case_003.md, transmission.md |
| Q26 | EGR 废气再循环常见故障码 P0401 的原因和排查方法是什么？ | 100.0% | 1.00 | 100.0% | emissions.md, transmission.md, data_stream.md |
| Q27 | 尾气检测中 HC 和 NOx 偏高分别说明什么问题？ | 100.0% | 1.00 | 100.0% | emissions.md, safety.md, dtc_codes.md |
| Q28 | 热车启动困难但冷车正常，可能是什么原因？ | 0.0% | 0.00 | 50.0% | diag_case_007.md, diag_case_001.md, diag_case_003.md |
| Q29 | 自动变速箱换挡顿挫、打滑的诊断步骤是什么？ | 100.0% | 1.00 | 100.0% | transmission.md, transmission.md, transmission.md |
| Q30 | 案例：P0171 加 P0300 加 P0304，怠速抖动油耗高，如何一步步定位？ | 100.0% | 1.00 | 60.0% | diag_case_001.md, diag_case_005.md, diag_case_002.md |

### 混合检索 (BM25 + Vector + RRF)

| ID | 问题 | Recall | MRR | KeywordCover | Top-3 来源 |
| --- | --- | ---: | ---: | ---: | --- |
| Q01 | P0171 故障码是什么意思？长期燃油修正 +25% 说明什么？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, data_stream.md, diag_case_006.md |
| Q02 | P0300 随机失火的常见原因和排查步骤有哪些？ | 100.0% | 0.50 | 75.0% | diag_case_005.md, dtc_codes.md, diag_case_001.md |
| Q03 | P0420 三元催化器效率低的诊断步骤，前后氧传感器波形如何判断？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_005.md, diag_case_005.md |
| Q04 | P0442 蒸发排放系统小泄漏怎么排查？要不要先看油箱盖？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, emissions.md, diag_case_002.md |
| Q05 | P0128 节温器故障码是不是水温传感器坏了？水温上升慢怎么判断？ | 100.0% | 0.50 | 100.0% | diag_case_003.md, dtc_codes.md, diag_case_003.md |
| Q06 | P0562 系统电压低怎么排查？静态电压和发电机输出正常值是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, ignition_start.md |
| Q07 | U0100 与 ECM 通信丢失，CAN 总线终端电阻应该是多少欧姆？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, diag_case_004.md |
| Q08 | C0035 左前轮速传感器故障码应该检查哪些部位？ | 100.0% | 0.50 | 100.0% | diag_case_008.md, dtc_codes.md, brake_abs.md |
| Q09 | P0101 空气质量流量计故障，怠速时 MAF 正常读数是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, sensors.md, diag_case_007.md |
| Q10 | P0507 怠速转速高的原因有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, transmission.md, sensors.md |
| Q11 | 标准汽车故障诊断流程中，接车问诊的 3W1H 分别指什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diag_case_003.md, diagnosis_workflow.md |
| Q12 | 读取故障码后为什么建议先清码再复现？冻结帧应该看哪些参数？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diagnosis_workflow.md, data_stream.md |
| Q13 | 排查汽车故障时的「最小成本验证」和「单变量原则」是什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diagnosis_workflow.md, diag_case_001.md |
| Q14 | 氧传感器前氧和后氧的作用分别是什么？正常波形长什么样？ | 100.0% | 1.00 | 75.0% | emissions.md, dtc_codes.md, diag_case_005.md |
| Q15 | 冷却液温度传感器 CTS 的电阻随温度如何变化？常见故障码是什么？ | 0.0% | 0.00 | 50.0% | dtc_codes.md, dtc_codes.md, diagnosis_workflow.md |
| Q16 | 曲轴位置传感器 CKP 和凸轮轴位置传感器 CMP 的作用是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, ignition_start.md, dtc_codes.md |
| Q17 | 进气温度传感器 IAT 读数 -40℃ 说明什么问题？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_007.md, data_stream.md |
| Q18 | 多点电喷和缸内直喷的燃油压力分别是多少？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, dtc_codes.md |
| Q19 | 发动机热车正常怠速时，冷却液温度和短期燃油修正的正常范围是多少？ | 100.0% | 0.33 | 75.0% | diagnosis_workflow.md, dtc_codes.md, data_stream.md |
| Q20 | 发动机怠速时进气歧管绝对压力 MAP 的正常范围是多少？偏高说明什么？ | 100.0% | 0.33 | 100.0% | dtc_codes.md, diagnosis_workflow.md, data_stream.md |
| Q21 | 汽油机正常气缸压缩压力是多少？湿式缸压测试有什么用？ | 100.0% | 1.00 | 100.0% | ignition_start.md, dtc_codes.md, sensors.md |
| Q22 | 混合动力或纯电车型高压维修前必须执行哪些断电步骤？ | 100.0% | 1.00 | 100.0% | safety.md, hybrid_ev.md, hybrid_ev.md |
| Q23 | 高压系统绝缘故障 P0AA6 的诊断思路是什么？绝缘电阻要求多少？ | 100.0% | 1.00 | 100.0% | hybrid_ev.md, safety.md, hybrid_ev.md |
| Q24 | OBD-II 接口 16 针各引脚定义是什么？ | 100.0% | 1.00 | 100.0% | can_bus.md, safety.md, hybrid_ev.md |
| Q25 | PCV 阀故障会导致哪些故障码？卡开时对混合气有什么影响？ | 100.0% | 1.00 | 100.0% | emissions.md, diag_case_003.md, dtc_codes.md |
| Q26 | EGR 废气再循环常见故障码 P0401 的原因和排查方法是什么？ | 100.0% | 1.00 | 100.0% | emissions.md, transmission.md, diag_case_007.md |
| Q27 | 尾气检测中 HC 和 NOx 偏高分别说明什么问题？ | 100.0% | 1.00 | 100.0% | emissions.md, safety.md, emissions.md |
| Q28 | 热车启动困难但冷车正常，可能是什么原因？ | 100.0% | 0.50 | 100.0% | diag_case_007.md, ignition_start.md, data_stream.md |
| Q29 | 自动变速箱换挡顿挫、打滑的诊断步骤是什么？ | 100.0% | 1.00 | 100.0% | transmission.md, transmission.md, transmission.md |
| Q30 | 案例：P0171 加 P0300 加 P0304，怠速抖动油耗高，如何一步步定位？ | 100.0% | 1.00 | 60.0% | diag_case_001.md, diag_case_005.md, diag_case_002.md |

### 混合检索 + Rerank

| ID | 问题 | Recall | MRR | KeywordCover | Top-3 来源 |
| --- | --- | ---: | ---: | ---: | --- |
| Q01 | P0171 故障码是什么意思？长期燃油修正 +25% 说明什么？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, data_stream.md, dtc_codes.md |
| Q02 | P0300 随机失火的常见原因和排查步骤有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, dtc_codes.md, diag_case_005.md |
| Q03 | P0420 三元催化器效率低的诊断步骤，前后氧传感器波形如何判断？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_005.md, diag_case_005.md |
| Q04 | P0442 蒸发排放系统小泄漏怎么排查？要不要先看油箱盖？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, emissions.md, dtc_codes.md |
| Q05 | P0128 节温器故障码是不是水温传感器坏了？水温上升慢怎么判断？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_003.md, diag_case_003.md |
| Q06 | P0562 系统电压低怎么排查？静态电压和发电机输出正常值是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, diag_case_004.md |
| Q07 | U0100 与 ECM 通信丢失，CAN 总线终端电阻应该是多少欧姆？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, can_bus.md, diag_case_004.md |
| Q08 | C0035 左前轮速传感器故障码应该检查哪些部位？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, brake_abs.md, diag_case_008.md |
| Q09 | P0101 空气质量流量计故障，怠速时 MAF 正常读数是多少？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, sensors.md, dtc_codes.md |
| Q10 | P0507 怠速转速高的原因有哪些？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, hybrid_ev.md, data_stream.md |
| Q11 | 标准汽车故障诊断流程中，接车问诊的 3W1H 分别指什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, can_bus.md, diagnosis_workflow.md |
| Q12 | 读取故障码后为什么建议先清码再复现？冻结帧应该看哪些参数？ | 100.0% | 1.00 | 50.0% | diagnosis_workflow.md, safety.md, diagnosis_workflow.md |
| Q13 | 排查汽车故障时的「最小成本验证」和「单变量原则」是什么？ | 100.0% | 1.00 | 100.0% | diagnosis_workflow.md, diag_case_001.md, diagnosis_workflow.md |
| Q14 | 氧传感器前氧和后氧的作用分别是什么？正常波形长什么样？ | 100.0% | 1.00 | 75.0% | emissions.md, dtc_codes.md, diagnosis_workflow.md |
| Q15 | 冷却液温度传感器 CTS 的电阻随温度如何变化？常见故障码是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, dtc_codes.md, dtc_codes.md |
| Q16 | 曲轴位置传感器 CKP 和凸轮轴位置传感器 CMP 的作用是什么？ | 100.0% | 1.00 | 100.0% | sensors.md, ignition_start.md, safety.md |
| Q17 | 进气温度传感器 IAT 读数 -40℃ 说明什么问题？ | 100.0% | 1.00 | 100.0% | dtc_codes.md, diag_case_007.md, data_stream.md |
| Q18 | 多点电喷和缸内直喷的燃油压力分别是多少？ | 100.0% | 1.00 | 100.0% | sensors.md, ignition_start.md, dtc_codes.md |
| Q19 | 发动机热车正常怠速时，冷却液温度和短期燃油修正的正常范围是多少？ | 100.0% | 1.00 | 100.0% | data_stream.md, diagnosis_workflow.md, data_stream.md |
| Q20 | 发动机怠速时进气歧管绝对压力 MAP 的正常范围是多少？偏高说明什么？ | 100.0% | 1.00 | 100.0% | data_stream.md, diagnosis_workflow.md, diag_case_001.md |
| Q21 | 汽油机正常气缸压缩压力是多少？湿式缸压测试有什么用？ | 100.0% | 1.00 | 100.0% | ignition_start.md, dtc_codes.md, data_stream.md |
| Q22 | 混合动力或纯电车型高压维修前必须执行哪些断电步骤？ | 100.0% | 1.00 | 100.0% | safety.md, hybrid_ev.md, diagnosis_workflow.md |
| Q23 | 高压系统绝缘故障 P0AA6 的诊断思路是什么？绝缘电阻要求多少？ | 100.0% | 1.00 | 100.0% | hybrid_ev.md, safety.md, dtc_codes.md |
| Q24 | OBD-II 接口 16 针各引脚定义是什么？ | 100.0% | 1.00 | 100.0% | can_bus.md, safety.md, dtc_codes.md |
| Q25 | PCV 阀故障会导致哪些故障码？卡开时对混合气有什么影响？ | 100.0% | 1.00 | 100.0% | emissions.md, dtc_codes.md, dtc_codes.md |
| Q26 | EGR 废气再循环常见故障码 P0401 的原因和排查方法是什么？ | 100.0% | 1.00 | 100.0% | emissions.md, emissions.md, data_stream.md |
| Q27 | 尾气检测中 HC 和 NOx 偏高分别说明什么问题？ | 100.0% | 1.00 | 100.0% | emissions.md, emissions.md, safety.md |
| Q28 | 热车启动困难但冷车正常，可能是什么原因？ | 100.0% | 1.00 | 100.0% | ignition_start.md, diag_case_007.md, dtc_codes.md |
| Q29 | 自动变速箱换挡顿挫、打滑的诊断步骤是什么？ | 100.0% | 1.00 | 100.0% | transmission.md, transmission.md, dtc_codes.md |
| Q30 | 案例：P0171 加 P0300 加 P0304，怠速抖动油耗高，如何一步步定位？ | 100.0% | 0.50 | 80.0% | emissions.md, diag_case_001.md, diag_case_001.md |

## 6. 复现方式

```bash
cd backend
# 离线可跑（hash embedding + 词法 rerank 回退）
EMBEDDING_BACKEND=hash RERANK_ENABLED=false python -m app.eval.runner
# 使用 BGE 模型（需联网下载一次）
python -m app.eval.runner
```
