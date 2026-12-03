# Spark/PySpark 基础面试题

> 按常见数据工程、ML 工程面试的综合高频程度排序，并将 Spark on Kubernetes 前置；具体顺序会随公司技术栈变化。  
> 涉及默认配置时，以 **Apache Spark 3.5.x** 为基准，其他版本及云厂商发行版需核对实际配置。代码中默认 `F` 为 `pyspark.sql.functions`。

## 1. 什么是 Shuffle？为什么它经常成为 Spark 的性能瓶颈？

**一句话标准答案**

Shuffle 是为了满足聚合、连接或排序的分布要求，将数据重新分配到不同分区的过程，通常伴随序列化、磁盘读写和网络传输。

**追问第 1 层：哪些操作会触发？宽依赖、窄依赖怎么区分？**

- `groupBy`、`reduceByKey`、`distinct`、`repartition`、全局 `orderBy` 以及非广播 join，通常需要 shuffle。
- 窄依赖的关键是：**每个父分区最多被一个子分区依赖**，不是“每个子分区只能读取一个父分区”。因此，合并多个父分区的 `coalesce` 仍可以是窄依赖。
- RDD 中的 `ShuffleDependency` 对应 shuffle 边界；但不能仅凭 API 名称判断是否新增 shuffle，例如 join 可能使用广播，或复用已有的合适分区方式。

**追问第 2 层：如何减少 Shuffle？怎么验证确实减少了？**

- 提前过滤、裁剪列；先做可合并的局部聚合；合理广播小表；避免重复重分区。
- 执行计划中检查 `Exchange hashpartitioning(...)`、`Exchange rangepartitioning(...)`，再结合 Spark UI 的 Shuffle Read/Write。
- `Sort` 不一定代表 shuffle，`sortWithinPartitions` 只做分区内排序。

**常见误区**

- “Shuffle 只是网络传输。”——本地落盘、spill、排序和 GC 也可能非常昂贵。
- “加 Executor 就能消除 Shuffle。”——增加资源不会改变数据重分布的语义需求。

---

## 2. Spark 从提交计算到执行，Driver、Executor、Job、Stage、Task 分别做什么？

**一句话标准答案**

Driver 负责生成和调度执行计划，Executor 执行 Task；计算通常由 action 触发形成 Job，Job 按 shuffle 依赖划分 Stage，Stage 再按分区生成 Task。

**追问第 1 层：具体由谁负责调度？**

- **Cluster Manager**：分配资源，例如 YARN 或 Kubernetes。
- **DAGScheduler**：根据依赖关系划分 Stage，协调 Stage 的执行。
- **TaskScheduler**：将 Task 调度到 Executor。
- **Executor**：执行 Task，并保存缓存块、shuffle 数据等。

窄依赖操作通常可以在同一个 Stage 内流水线执行，不必每个 transformation 都单独落盘。

**追问第 2 层：一个 action 一定对应一个 Job 吗？Task 数量由什么决定？**

- **不一定一一对应**。广播准备、子查询、AQE 等可能使一个 action 涉及多个 Job。
- 一次 Stage 执行通常对每个待处理分区生成一个 Task；重试、推测执行会增加 Task attempt。
- Executor 数量和 CPU 核数影响的是**同时运行多少 Task**，不是整个 Stage 一共有多少 Task。

**常见误区**

- “一个 Stage 对应一个 Executor。”——Stage 的 Task 可以分布在多个 Executor。
- “Kubernetes/YARN 负责调度 Spark 的每个 Task。”——它们分配容器或 Pod，Task 调度仍由 Spark 完成。

---

## 3. RDD、DataFrame、Dataset 有什么区别？PySpark 应该优先使用哪个？

**一句话标准答案**

RDD 提供底层分布式对象操作，DataFrame 提供带 schema 的关系型计算，Dataset 在 JVM 语言中进一步提供类型化 API；PySpark 处理结构化数据通常优先使用 DataFrame。

**追问第 1 层：Dataset 的“类型安全”具体是什么意思？**

- Scala/Java 的 `Dataset[T]` 通过类型和 Encoder 描述数据，可在部分操作中获得编译期检查。
- Scala 的 DataFrame 本质上是 `Dataset[Row]`。
- **PySpark 没有 Scala/Java 那种类型化 `Dataset[T]` API**；DataFrame 有 schema，不代表列名错误都能在编译期发现。

**追问第 2 层：为什么 PySpark DataFrame 通常比 Python RDD 更适合结构化计算？**

- DataFrame 表达式可以交给 Catalyst 优化，并在 JVM 执行引擎中运行。
- Python RDD 的自定义逻辑往往涉及 Python worker、对象序列化，以及更少的关系型优化机会。
- 需要难以表达为 SQL 的自定义分区级处理时，可以考虑 RDD，但不应仅因“更底层”就默认选择它。

**常见误区**

- “PySpark 的所有计算都在 Python 里逐行执行。”——内置 DataFrame 表达式通常不是。
- “Dataset 一定比 DataFrame 快。”——类型化对象转换和自定义函数也可能带来开销。

---

## 4. Transformation 和 Action 有什么区别？惰性求值到底“惰性”在哪里？

**一句话标准答案**

Transformation 主要记录依赖关系或逻辑计划，action 才触发所需的数据计算，从而让 Spark 有机会整体优化并流水线执行。

**追问第 1 层：哪些是 action？`cache()` 是吗？**

- `select`、`filter`、`join` 是 transformation。
- `count`、`collect`、`show`、实际执行的 `write.save(...)` 等会触发计算。
- `cache()`、`persist()` 通常只是登记缓存意图，之后计算到的分区才会被缓存。
- 惰性不代表所有 API 都完全没有提前工作：schema 推断、文件列举等可能提前发生。

**追问第 2 层：执行 action 后，所有表达式都会计算、所有结果都会保留吗？**

- 不一定。`count()` 可能裁掉不需要的列和表达式；`show()` 可能只读取部分结果分区。
- 未持久化的中间结果**不保证跨 action 自动保留**，后续 action 可能重复计算。

**代码追问**

```python
q = df.filter("x > 0")
q.count()
q.write.mode("overwrite").parquet("/tmp/out")
```

**问题在哪？** `count()` 不是“自动缓存预热”；后续写出可能再次执行上游逻辑。是否缓存，应看复用收益，而不是机械地加 `cache()`。

**常见误区**

- “惰性执行就是等到数据量足够大才执行。”
- “同一个 DataFrame 变量执行过一次，以后就直接读取上次结果。”

---

## 5. Spark 的默认分区数是多少？`repartition` 和 `coalesce` 怎么选？

**一句话标准答案**

Spark 没有统一的默认分区数：输入、RDD 算子和 SQL shuffle 各有规则；`repartition` 通过 shuffle 重分布，`coalesce` 通常不新增 shuffle 地合并分区。

**追问第 1 层：哪些配置分别控制什么？**

- 文件输入：受文件大小、可切分性、`spark.sql.files.maxPartitionBytes` 等影响；该配置在 3.5.x 默认是 **128 MiB**。
- RDD：受来源、父 RDD 分区数、具体算子和 `spark.default.parallelism` 影响。
- SQL/DataFrame shuffle：`spark.sql.shuffle.partitions` 默认 **200**，AQE 可能调整实际执行分区数。
- **一个文件不一定对应一个 Spark 分区**：大文件可能被切分，小文件也可能被组合读取。

**追问第 2 层：减少分区为什么有时反而变慢？**

- `repartition(n)`：可增可减，需要 shuffle，适合重新分布数据。
- DataFrame 的 `coalesce(n)`：主要用于减少分区，成本较低，但不保证均衡。
- 大幅 `coalesce` 可能降低上游流水线并行度，使少数 Task 处理大量数据。

**代码追问**

```python
df.coalesce(1).write.mode("overwrite").parquet("/tmp/out")
```

**问题在哪？** 单个写入 Task 容易成为瓶颈；`repartition(1)` 虽能保留更多上游并行度，最终写出仍然只有一个分区在承担。

**常见误区**

- “默认分区数就是 Executor 核数。”
- “`coalesce` 永远比 `repartition` 快。”
- “`repartition(200, 'key')` 会把一个热点 key 分散到多个分区。”

---

## 6. Broadcast Hash Join、Shuffle Hash Join、Sort Merge Join 有什么区别？Spark 怎么选？

**一句话标准答案**

三者分别通过广播小侧、分区内构建哈希表、分区内排序归并完成连接，Spark 根据连接条件、数据统计、配置、hint 和运行时统计选择策略。

**追问第 1 层：分别适用于什么情况？**

| 策略 | 核心过程 | 主要约束 |
|---|---|---|
| Broadcast Hash Join | 将小侧广播，在 Executor 构建哈希关系并探测 | 广播侧要足够小，且连接类型、等值条件需支持 |
| Shuffle Hash Join | 两侧按 key 对齐分区，在每个分区构建小侧哈希表 | 每个构建分区要能放入可用内存 |
| Sort Merge Join | 两侧按 key 对齐分区、排序，再归并 | 适合较大的可排序等值连接，通常有 shuffle 和排序成本 |

已有满足要求的分布或排序时，部分 Exchange、Sort 可以省略。

**追问第 2 层：写了 `broadcast()`，就一定是 Broadcast Hash Join 吗？**

- 不一定。**非等值连接**可能使用 Broadcast Nested Loop Join。
- Hint 也要受连接类型和实现支持范围限制。
- AQE 可以根据运行时大小，将原来的 Sort Merge Join 改为广播或其他适用策略。

**常见误区**

- “所有 join 默认都是 Sort Merge Join。”
- “Shuffle Hash Join 只要小表总大小能放进内存就安全。”——还要看各分区和同时运行的 Task。
- “加 hint 就不需要看执行计划了。”

---

## 7. 什么是数据倾斜？怎么证明是倾斜，而不是资源不足？

**一句话标准答案**

数据倾斜是数据量或计算量在分区间严重不均，导致少数 Task 成为长尾；应先用任务指标定位，再针对热点 key 或连接方式处理。

**追问第 1 层：看哪些证据？**

- Spark UI 中比较 Task 的耗时、输入记录数、Shuffle Read、spill、GC。
- 少数 Task 数据量远大于中位数，是典型信号。
- 如果数据量接近但某个 Task 特别慢，还要排查节点、磁盘、网络或 GC，不能直接认定为 key 倾斜。

常见成因包括热点 key、聚合中大量 NULL/默认值、输入分布不均，以及单 key 多对多连接膨胀。

**追问第 2 层：加分区、加盐、广播、AQE 分别解决什么？**

- **增加分区**：能缓解一般的大分区，但同一个热点 key 仍会落在同一哈希分区。
- **广播**：小侧可广播时，避免大侧按连接 key 重分布。
- **加盐**：大侧热点记录分配不同盐值，小侧对应热点记录复制到各盐桶，再按 `(key, salt)` 连接。
- **AQE skew join**：对符合条件的倾斜 shuffle 分区进行拆分，并按需复制另一侧数据。

**代码追问**

```python
out = left.repartition(500, "key").join(right, "key")
```

**为什么还可能倾斜？** 增加桶数没有拆开同一个热点 key。

**常见误区**

- 两侧独立随机加盐后直接 join——可能漏匹配。
- 加盐能消除真实的多对多输出爆炸——它只能分摊计算，不能让必要结果凭空减少。
- AQE skew join 能自动解决所有 `groupBy` 和窗口倾斜。

---

## 8. Spark on Kubernetes 与 YARN 有什么核心区别？动态分配和 EKS 部署要注意什么？

**一句话标准答案**

Spark on Kubernetes 将资源申请转为通过 Kubernetes API 管理 Pod；cluster 模式下 Driver 和 Executor 都运行在 Pod 中，但 Spark 的 DAG 和 Task 调度机制不变。

**追问第 1 层：Pod 怎么调度？Dynamic Allocation 如何实现？**

- cluster 模式下，提交端创建 Driver Pod，Driver 再申请 Executor Pod；**Kubernetes scheduler 决定 Pod 落在哪个节点**。
- client 模式下，Driver 可以在集群外，但 Executor 必须能访问它。
- 动态分配由 Spark 根据任务积压、空闲情况等增减 Executor；常见组合是：

```text
spark.dynamicAllocation.enabled=true
spark.dynamicAllocation.shuffleTracking.enabled=true
```

- 原生 Spark 3.5.x 的 Kubernetes 模式**不是直接复用 YARN 的 External Shuffle Service**。Shuffle tracking 会跟踪仍被需要的 shuffle 数据，避免过早移除相关 Executor。
- 其他方案包括优雅下线配合 shuffle 数据迁移，以及支持可靠存储的 shuffle 插件，需核对版本和发行版支持。
- **Shuffle tracking 不是持久化备份**：节点突然丢失，shuffle 数据仍可能需要重算。

**追问第 2 层：Pod template 和云上常见坑是什么？**

- **Pod template**：用于配置卷、亲和性、toleration、ServiceAccount、初始化容器等；Spark 会覆盖部分受其管理的字段，不能假设模板原样生效。
- **镜像与依赖**：Driver/Executor 的 Spark、Python、JDK、Arrow 及连接器版本要兼容；只在 Driver 安装依赖通常不够。
- **CPU request/limit**：`spark.executor.cores` 决定 Spark 的逻辑并发；`spark.kubernetes.executor.request.cores` 控制调度请求；CPU limit 太紧可能造成 throttling。
- **内存与驱逐**：Pod 内存不仅有 JVM heap，还有 Python、native、Arrow 等。`OOMKilled` 与节点内存/磁盘压力导致的 `Evicted` 不是同一回事，应看 Pod events 和容器终止原因。
- **Spot/抢占节点**：Executor 丢失可能触发重算、FetchFailed；Driver 丢失通常导致应用失败，需要外层机制重新提交，不能指望 lineage 自动恢复整个 Driver。
- **EKS**：区分访问 Kubernetes 的 RBAC 与访问 S3 的 IAM 权限，使用适配的 IRSA/Pod Identity 和 SDK；同时关注网络连通性、本地 shuffle 磁盘、跨 AZ 流量及 S3 写入提交机制。

**常见误区**

- “开启 Spark 动态分配，EKS 就一定自动增加节点。”——Executor 扩缩与 Cluster Autoscaler/Karpenter 的节点扩缩是两层机制。
- “换成 Kubernetes 就不需要考虑 shuffle、磁盘和 Executor 内存。”
- “Pod 模板中写了资源配置，最终一定按模板运行。”

---

## 9. `cache()` 和 `persist()` 有什么区别？StorageLevel 怎么选？

**一句话标准答案**

`cache()` 是使用默认存储级别的持久化快捷方式，`persist()` 可指定级别，两者通常都在后续计算时才实际保存数据。

**追问第 1 层：默认级别和常用 StorageLevel 是什么？**

- **RDD `cache()`**：默认 `MEMORY_ONLY`。
- **PySpark DataFrame `cache()`**：Spark 3.0 起默认 `MEMORY_AND_DISK_DESER`。
- `MEMORY_ONLY`：放不下的分区不缓存，之后需要时重算，不是自动全部转磁盘。
- `MEMORY_AND_DISK`：内存放不下时使用磁盘。
- `DISK_ONLY`：节省内存，但读取更慢。
- 序列化存储通常减少对象占用，但增加 CPU 成本；`*_2` 表示额外副本；`OFF_HEAP` 需要相应配置和预算。

注意：Python RDD 的数据本身需要序列化，不能照搬 Scala 对象存储的全部解释；DataFrame 缓存也不是在 Python 中保存一堆 `Row` 对象。

**追问第 2 层：什么时候值得缓存？不用有什么后果？**

- 上游计算昂贵，且结果会被多个 action 或迭代反复使用时，通常值得。
- 最好在过滤、裁剪之后缓存，减少占用。
- 不缓存可能重复计算；只使用一次却缓存，则可能增加存储、GC 和 spill 成本。
- 用完及时 `unpersist()`。

**常见误区**

- “调用 `cache()` 就已经把全部数据读进内存。”
- “执行一次 `show()` 就能保证所有分区都已缓存。”
- “缓存不会丢。”——缓存块丢失后通常依靠 lineage 重算。

---

## 10. Broadcast 变量和 Broadcast Join 是一回事吗？广播阈值与风险是什么？

**一句话标准答案**

Broadcast 变量用于分发供任务读取的共享只读对象，Broadcast Join 是 SQL 物理连接策略，两者不能混为一谈。

**追问第 1 层：API 分别是什么？**

- `sc.broadcast(obj)`：广播 Python 等对象，在任务代码中通过 `.value` 读取。
- `F.broadcast(df)`：给 SQL 优化器广播提示，**不是把 DataFrame 收集成 Python 对象**。
- Broadcast 变量不是跨 Executor 共享的可变全局状态；Python worker 也可能产生额外内存副本。

**追问第 2 层：小于多少会广播？为什么不能随便提高阈值？**

- Spark 3.5.x 的 `spark.sql.autoBroadcastJoinThreshold` 默认是 **10 MiB**。
- 判断依据是优化器的大小估计，不等于压缩后的 Parquet 文件大小，更不等于最终哈希关系的内存占用。
- 显式 broadcast hint 可以超过自动阈值，但仍可能导致 Driver 广播构建失败、Executor 内存不足或广播超时。
- AQE 还有 `spark.sql.adaptive.autoBroadcastJoinThreshold`；关闭自动广播时，要同时检查自适应配置和显式 hint。

**代码追问**

```python
out = large.join(F.broadcast(small), "key")
```

**还要问什么？** `small` 是按什么口径判断“小”的？广播后每个 Executor 的内存是否足够？最终物理策略是什么？

**常见误区**

- “10 MiB 是安全广播的硬上限。”
- “设置自动广播阈值为 `-1`，显式广播 hint 也一定失效。”
- “广播不需要网络传输。”

---

## 11. Driver OOM 和 Executor OOM 的常见原因分别是什么？

**一句话标准答案**

Driver OOM 常见于结果集中和调度元数据过大，Executor OOM 常见于大分区、倾斜、哈希结构、缓存或 Python/native 内存超预算，两者必须分别定位。

**追问第 1 层：如何快速分类？**

- **Driver**：`collect()`、`toPandas()`、大量文件/Task 元数据、过大的本地对象或广播构建。
- **Executor**：热点分区、join 哈希表、`groupByKey`、`collect_list`、整组 Pandas 处理、缓存与执行内存竞争。
- **容器超限**：还可能是 Python worker、Arrow、direct buffer、堆外内存，未必出现 Java heap OOM。

**追问第 2 层：调什么参数？先改代码还是先加内存？**

- 先减少不必要的数据集中、修复倾斜、控制分区大小和单 Task 状态。
- 调整 `spark.executor.memory`、`spark.executor.memoryOverhead`；必要时减少单 Executor 的并发 Task。
- Driver 侧检查 `spark.driver.memory`、`spark.driver.maxResultSize`。
- `maxResultSize` 约束序列化结果大小，不是 Driver 实际内存占用上限；调大或关闭它可能只是移除保护。

**代码追问**

```python
pdf = df.toPandas()
```

**开启 Arrow 就安全了吗？** 不安全。Arrow 可以改善传输与转换效率，但完整结果仍需进入 Driver，并可能膨胀为更大的 Pandas 对象。

**常见误区**

- “OOM 就加 `executor-memory`。”——Driver 问题或容器 overhead 问题不一定因此解决。
- “`memoryOverhead` 会增加 JVM heap。”
- “Executor 核数越多越省资源。”——更多并发 Task 也会增加内存峰值。

---

## 12. AQE 解决了什么问题？为什么开启后仍然可能很慢？

**一句话标准答案**

AQE 使用查询执行中的真实统计信息调整后续物理计划，主要用于合并 shuffle 小分区、调整 join 策略，以及处理符合条件的倾斜连接。

**追问第 1 层：它什么时候做决定？**

- 静态优化主要依赖执行前统计；AQE 可以在 Exchange 等查询阶段完成后取得实际大小，再优化后续执行。
- Spark **3.2 起默认开启 AQE**，总开关为 `spark.sql.adaptive.enabled`。
- 典型变化包括 Sort Merge Join 转 Broadcast Hash Join、合并过小的 shuffle 分区。

**追问第 2 层：为什么不能指望它兜底所有问题？**

- 已经发生的扫描、shuffle 开销不会自动消失。
- Spark 3.5.x 默认倾斜判定需同时超过：**中位分区大小的 5 倍**和 **256 MiB**，还要满足相应优化条件。
- 它不能普遍解决 Python UDF 慢、任意 RDD 逻辑、单 key 巨大聚合状态等问题。
- 执行前的 `explain()` 可能显示 `isFinalPlan=false`；应在 SQL UI 中核对实际查询的最终自适应计划。

**常见误区**

- “开启 AQE 就不用设置合理的初始分区数。”
- “AQE 会自动增加 Executor。”——这是动态资源分配的职责。
- “开了 skew join，所有长尾 Task 都会被拆开。”

---

## 13. `groupByKey`、`reduceByKey`、`aggregateByKey` 有什么区别？DataFrame `groupBy` 也一样慢吗？

**一句话标准答案**

RDD 的 `groupByKey` 收集每个 key 的全部值，`reduceByKey` 和 `aggregateByKey` 可以先做分区内合并；DataFrame 的内置聚合也常有局部聚合优化。

**追问第 1 层：为什么 `reduceByKey` 通常更省？**

- 求和、计数等场景，可以在 map 端先合并，减少 shuffle 记录数。
- `groupByKey` 保留全部值，通常有更高的传输与内存压力。
- `reduceByKey` 的归约函数应满足结合律和交换律，结果类型与输入 value 类型一致。
- `aggregateByKey` 可让累计结果类型不同于输入值，通过 `seqOp`、`combOp` 分别处理分区内与跨分区合并。

**追问第 2 层：DataFrame `groupBy().agg()` 为什么不能直接等同于 RDD `groupByKey`？**

内置 `sum`、`count` 等常生成 partial/final aggregate，先局部聚合再 shuffle；但 `collect_list` 这类需要保存全部值的聚合，仍可能有巨大状态。

**代码追问**

```python
avg = pairs.reduceByKey(lambda a, b: (a + b) / 2)
```

**为什么错？** 两两平均不满足所需的结合律，也没有保留权重。正确做法是累计 `(sum, count)`，最后相除。

**常见误区**

- “凡是名字里有 `groupBy`，都会把原始全部数据原样传输。”
- “各分区平均值再平均，就是全局平均值。”

---

## 14. `row_number`、`rank`、`dense_rank` 有什么区别？窗口函数如何执行？

**一句话标准答案**

`row_number` 为每行生成唯一序号，`rank` 并列后跳号，`dense_rank` 并列后不跳号；窗口执行通常要求按窗口分组重分布，再按指定顺序排序。

**追问第 1 层：相同分数如何排名？为什么去重结果可能不稳定？**

对排序值 `100、100、90`：

- `row_number`：`1、2、3`
- `rank`：`1、1、3`
- `dense_rank`：`1、1、2`

`row_number` 在排序字段完全相同时，谁拿到 1 不保证稳定；需要稳定结果时，应补充业务无关的唯一 tie-breaker，例如唯一 ID。

**追问第 2 层：`Window.partitionBy` 是一个组一个 Task 吗？不写会怎样？**

- 不是。通常先按窗口 key 分布，再在分区内按 key、排序列排序，一个 Spark 分区可以处理多个窗口组。
- 不写 `partitionBy` 的全局窗口通常需要 `SinglePartition`，容易形成瓶颈。
- 窗口内的 `orderBy` 不保证最终 DataFrame 全局有序。
- 对累计聚合，还要区分默认的 `RANGE` frame 与逐行的 `ROWS` frame：排序值相同的行可能一起进入 `RANGE`。

**代码追问**

```python
from pyspark.sql import Window

w = Window.partitionBy("key").orderBy(F.col("ts").desc())
out = df.withColumn("rn", F.row_number().over(w)).filter("rn = 1")
```

**问题在哪？** 同一 key 下如果 `ts` 相同，保留哪行不确定；可增加唯一 ID 作为后续排序条件。

**常见误区**

- 把 `Window.partitionBy`、文件写出的 `partitionBy` 和 Spark 物理分区当成一回事。
- “窗口函数只是 `groupBy` 的另一种写法。”——窗口通常保留原始行。

---

## 15. 为什么优先使用内置函数，而不是 Python UDF？Pandas UDF 能解决所有性能问题吗？

**一句话标准答案**

内置函数更容易参与优化并在执行引擎内高效运行，普通 Python UDF 有 Python 调用和跨进程转换成本，Pandas UDF 用 Arrow 批量传输降低部分开销，但仍不是内置表达式。

**追问第 1 层：具体慢在哪里？**

- 普通标量 Python UDF 通常逐行调用 Python 函数，并承担 JVM/Python 间的数据转换与通信。
- Catalyst 不理解任意 Python 函数的内部语义，难以像内置表达式一样优化。
- Pandas UDF 批量处理数据，若内部使用真正向量化操作，通常更有优势；内部仍然逐行 `.apply()`，收益可能有限。

**追问第 2 层：Pandas UDF 有哪些风险？**

- Arrow、Pandas 对象和中间数组仍消耗内存。
- 按组处理的 `applyInPandas` 等操作，热点大组可能整体进入 Python 内存，普通批次大小限制未必能保护它。
- 还要处理类型、NULL、时区及依赖版本兼容性。

**代码追问**

```python
@F.udf(returnType="long")
def plus_one(x):
    return x + 1

out = df.withColumn("y", plus_one("x"))
```

**问题在哪？** 没必要使用 UDF，且 `x=None` 时可能报错。通常直接写：

```python
out = df.withColumn("y", F.col("x") + 1)
```

**常见误区**

- “用了 Arrow 就没有序列化成本。”
- “Pandas UDF 一定比内置函数快。”
- “SQL 的条件表达式一定能阻止 Python UDF 接收到 NULL。”——不要依赖这种短路假设。

---

## 16. Catalyst 和 Tungsten 分别负责什么？`explain()` 应该怎么看？

**一句话标准答案**

Catalyst 负责 SQL/DataFrame 的分析与计划优化，Tungsten 代表二进制内存布局、降低对象开销和代码生成等执行层优化，两者共同提升结构化计算效率。

**追问第 1 层：从 SQL 到执行计划经过什么阶段？**

大致过程是：

**解析 → 分析解析列与类型 → 逻辑优化 → 物理计划选择 → 执行**

- 逻辑优化包括列裁剪、谓词下推、常量折叠等。
- 物理计划决定实际采用哪种 join、聚合和数据交换方式。
- 基于成本的选择依赖统计信息，不是优化器“天然知道真实数据大小”。

**追问第 2 层：执行计划优先看什么？**

- `explain("extended")`：对比逻辑计划与物理计划。
- `explain("formatted")`：看物理节点及详细属性。
- 重点检查：
  - `Exchange hashpartitioning/rangepartitioning`：shuffle。
  - `BroadcastExchange`：广播，不应与 shuffle Exchange 混为一谈。
  - `PartitionFilters`、`PushedFilters`、`ReadSchema`：分区裁剪、过滤下推、列裁剪。
  - join 策略、partial/final aggregate。
  - `BatchEvalPython`、`ArrowEvalPython`：Python 执行边界。

**常见误区**

- “Tungsten 就是把所有数据放到堆外。”
- “计划里的 `*(2)` 就是 Stage 2。”——通常是 whole-stage codegen 标记，不是调度 Stage ID。
- “`explain()` 显示的估计大小就是真实大小。”

---

## 17. Spark 如何容错？Lineage、缓存和 Checkpoint 分别解决什么问题？

**一句话标准答案**

Spark 利用 lineage 重算丢失分区，缓存减少重复计算，可靠 checkpoint 将结果物化到可靠存储并截断已完成部分的 lineage。

**追问第 1 层：Executor 丢失后发生什么？**

- 缓存块丢失，通常可以沿依赖链重算。
- shuffle 文件丢失，可能触发相关上游分区或 Stage 重新执行。
- 这是数据分区层面的恢复，不代表 Driver 丢失后，整个普通 batch 应用都能自动从中间继续。

**追问第 2 层：什么时候用 checkpoint？与 `localCheckpoint()` 有何区别？**

- 迭代计算、超长 lineage、复杂计划不断增长时，checkpoint 可以限制依赖链和重算范围。
- 可靠 checkpoint 使用 HDFS 等可靠存储；`localCheckpoint()` 依赖 Executor 本地存储，节点丢失时可能无法恢复。
- RDD checkpoint 通常在后续 action 时物化；DataFrame `checkpoint()` 默认 `eager=True`，不能一概说“checkpoint 永远惰性”。

**代码示例**

```python
spark.sparkContext.setCheckpointDir("hdfs:///tmp/spark-checkpoints")
short_df = df.checkpoint(eager=True)
```

**常见误区**

- “`cache()` 会截断 lineage。”
- “`localCheckpoint()` 只是可靠 checkpoint 的更快版本。”
- “Task 有重试，所以外部接口调用天然 exactly-once。”——重试或推测执行可能重复产生副作用，需要幂等或事务设计。

---

## 18. Spark on YARN 中，`executor-memory`、`executor-cores`、`num-executors` 怎么权衡？

**一句话标准答案**

它们分别影响单 Executor 的堆内存、任务并发和 Executor 数量，需要在单 Task 内存、GC、调度开销、资源装箱及总并行度之间取得平衡。

**追问第 1 层：同样总核数，少量大 Executor 与大量小 Executor 有什么差别？**

- 大 Executor：并发多，但多个 Task 共享内存，GC、单进程故障影响和资源装箱问题可能更明显。
- 小 Executor：单进程压力较小，但 JVM、容器、广播副本和调度开销更多。
- 简化地看，同时运行的 Task 上限约为：

```text
Executor 数量 × floor(executor-cores / spark.task.cpus)
```

实际还受可运行任务数和其他资源约束影响，不能固定背“每个 Executor 必须 5 核”。

**追问第 2 层：YARN 容器内存等于 `executor-memory` 吗？Driver 在哪里？**

- 不等于。容器预算还包括 `memoryOverhead`，以及显式配置的堆外内存、PySpark 内存等。
- 未单独配置 Python 内存预算时，Python 进程通常会占用 overhead 预算。
- cluster 模式下，Driver 运行在 ApplicationMaster 容器中；client 模式下，Driver 在提交端。
- 开启动态分配后，`num-executors` 不再表示运行全过程固定不变的数量，还需看 initial/min/max 配置。

**常见误区**

- “`executor-memory` 是每个 CPU 核的内存。”
- “配置了 100 个 Executor，就一定能立即拿到。”
- “YARN client 模式下，Driver 也始终运行在 YARN 容器里。”

---

## 19. 读写 Hive 表和 Parquet，最容易踩哪些基础坑？

**一句话标准答案**

重点是同时管理文件 schema、Metastore schema、分区目录和写入语义，确保兼容演进、有效裁剪、合理文件大小，以及正确的列映射和覆盖范围。

**追问第 1 层：Parquet 支持 schema 演进，为什么还会读错或读失败？**

- 增加兼容列通常较容易处理，旧文件缺失字段可读成 NULL；但改类型、DECIMAL 精度、复杂嵌套结构等不一定兼容。
- `mergeSchema` 默认关闭，开启后也只合并兼容 schema，并可能增加文件元数据读取成本。
- 修改 Hive Metastore schema 不会自动重写旧 Parquet 文件，也不意味着物理类型冲突已解决。
- 直接写分区目录后，Metastore 未必已登记新分区；按表类型和写入方式，可能需要刷新或修复元数据。

**追问第 2 层：为什么写了过滤条件仍扫描很多数据？为什么小文件慢？**

- 分区裁剪优先使用可识别的分区列条件；在分区列上套 Python UDF 等不可下推逻辑，可能阻止裁剪。
- `PartitionFilters` 与 Parquet 的 `PushedFilters` 不是一回事，应分别检查。
- 小文件增加文件列举、打开、元数据和调度成本；应结合目标文件大小控制写入并行度，并定期合并。
- `repartition(n)` 不保证最终恰好生成 n 个文件，尤其还使用目录分区或文件滚动限制时。

**代码追问**

```python
# 假设目标表列顺序是 ["a", "b"]，两列类型相同
df.select("b", "a").write.mode("append").insertInto("target_table")
```

**问题在哪？** `insertInto()` 按**位置**匹配列，而不是按列名；这段代码可能没有异常，却把数据写反。写入前应按目标 schema 重排列并验证类型。

**常见误区**

- “Hive 分区目录存在，Metastore 就一定知道。”
- “`mergeSchema=true` 能修复任意类型冲突。”
- “`overwrite` 总是只覆盖本次涉及的分区。”——必须核对表实现、写入 API，以及静态/动态覆盖配置。
- “小文件问题统一用 `coalesce(1)` 解决。”

---

**官方参考**

- [Spark SQL 性能调优、Join 与 AQE](https://spark.apache.org/docs/3.5.7/sql-performance-tuning.html)
- [Spark 配置与默认值](https://spark.apache.org/docs/3.5.7/configuration.html)
- [RDD 编程指南](https://spark.apache.org/docs/3.5.7/rdd-programming-guide.html)
- [Spark on Kubernetes](https://spark.apache.org/docs/3.5.7/running-on-kubernetes.html)
- [Spark on YARN](https://spark.apache.org/docs/3.5.7/running-on-yarn.html)
- [PySpark DataFrame 缓存](https://spark.apache.org/docs/3.5.7/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.cache.html)
- [Parquet 数据源](https://spark.apache.org/docs/3.5.7/sql-data-sources-parquet.html)
