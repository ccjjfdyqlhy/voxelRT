# OptiX 后端问题报告

调查日期：2026-10-26。对象：`VOXELRT_BACKEND=optix` / RENDER ENGINE = OPTIX。

结论先行：问题不在光线追踪本身，而在 **"OptiX 用派生几何（网格 + BLAS + SBT）代替体素镜像"** 这一层的**增量更新判断**；CUDA DDA 直接读体素镜像，所以没有这两类问题。

---

## 1. 症状

| 编号 | 现象 | 影响 |
|---|---|---|
| **A** | 新放置的方块**看起来是相邻方块的材质** | 建造时无法信任画面 |
| **B** | 新进入窗口的真实区块**保持透明**，但**准星能选中** | 看不见却撞得到，画面开天窗 |

两条都只在 OptiX 下出现；切回 CUDA DDA 立刻正常。

---

## 2. 为什么 DDA 不会有这两类问题

DDA 每帧把体素差分直接补进 GPU 镜像，画面就来自那份镜像：

~~~
world.cpp:1010  prepareWindow()            // 脏 chunk -> 重建 CPU 窗口镜像
world.cpp:1027  rt_upload_updates(pending) // 只补本次改动的 chunk
~~~

镜像永远是被写入的那一份，**没有会变旧的中间产物**。拾取（`worldRaycast`）走 CPU 世界，与 GPU 几何无关 —— 这就是 B 里"看不见但选得中"的原因。

OptiX 多了一层派生数据：**每 chunk 三角网格 → BLAS → SBT 记录 → TLAS 实例**。

---

## 3. OptiX 的数据通路

| 环节 | 位置 |
|---|---|
| 每 chunk 建三角网格 + BLAS | `rt_optix.cpp:410 rebuildChunk` → `:167 buildChunkAS` |
| BLAS 存 6 个数组：verts / uv / idx / **mat** / normal / GAS | `rt_optix.cpp:172-186` |
| SBT 记录把 6 个指针交给 closest-hit | `rt_optix.cpp:349 uploadSbt`（填充在 `:362-366`） |
| closest-hit 取材质：`rec.mat[tri]` | `rt_optix_kernels.cu:61` |
| TLAS 实例 | `rt_optix.cpp:604 buildTlas` |

**关键**：几何和材质在同一个 BLAS/SBT 里，**不可能只错一半**。所以症状 A 的"材质像邻居"其实是**几何没更新**：新块的侧面根本没有三角形，你看到的是邻块那一面（它本该消失的面还在），材质自然来自邻块。

---

## 4. 根因：重建判断只信"体素队列"，不信"网格输入变了"

`rt_optix.cpp:565 rt_optix_sync` 的每帧判断：

~~~cpp
std::vector<char> voxelChanged(nc, 0);
for(int i:w.pendingChunks()) if(i>=0&&i<nc) voxelChanged[i]=1;            // :585
for(int i:w.pendingMeshChunks()) {
    if(i<0||i>=nc) continue;
    if(!voxelChanged[i] && g_chunks[i].lod==w.chunkLODLevel(i)) continue;  // :588 关键
    if(!rebuildChunk(w,i))return false;
    changed.push_back(i);
}
~~~

`:588` 的语义是"体素没变、LOD 级没变 → 网格就是对的"。它成立的前提是：**网格只取决于体素和 LOD 级**。这个前提是假的。

### 4.1 已确认：三个"网格输入变了，但体素队列没动"的路径

| 位置 | 场景 | 网格为什么会变 / 后果 |
|---|---|---|
| `world.cpp:436-440` | `markDirty` 把被编辑块的 **6 个邻居**推入 `m_pendingMesh`，**不进 `pendingChunks`** | 邻居贴着被编辑 cell 的那一面**必须消失/出现**。邻居不在 `voxelChanged` 里、LOD 级又没变 → `:588` 跳过 → **邻居保留旧面** → 症状 A |
| `world.cpp:548-550` | `refreshLODPools` 只为"子网格池升降级"把 slot 推入 `m_pendingMesh` | 池状态改变会改变细分块的显示，网格需要重建；LOD 级不变 → 被跳过 |
| `world.cpp:1020` | 切世界 / full upload：OptiX 分支把**所有** chunk 推入 `m_pendingMesh`，`pendingChunks` 为空 | `voxelChanged` 全 0 → 级未变的 chunk 全跳过 → **留着上一个世界的 BLAS** |

`world.cpp:436-440` 这条和症状 A 完全对得上：**放一个方块，被编辑的那块自己会重建（它经 `prepareWindow → rebuildWindowChunk → buildMeta` 进入 `pendingChunks`），但它的邻居不会**。于是新块的侧面缺三角形，邻块多出一面 —— 画面上就是"新块变成了邻块的表面"。

### 4.2 症状 B 的候选原因（按可能性排序）

先排除一个容易误判的点：`ChunkAS.lod` 默认 **-1**（`rt_optix.cpp:97`），所以**"从未建过"的 chunk 不会被 `:588` 跳过**。这条保护是有效的，B 不是它造成的。

| # | 候选 | 依据 |
|---|---|---|
| 1 | **滑窗进入的 chunk 曾被建成"空网格"**：`buildChunkAS` 对空网格只置 `valid=false`（`:169`），`rebuildChunk` 仍写 `lod=当前级`（`:414`）。之后若只因 4.1 的路径需要重建，就会被 `:588` 跳过 → 一直空着 | 与 4.1 同一根因 |
| 2 | **`:569` 的早退吞掉了滑动**：`viewChanged` 只有在 **LOD 开启**时才作为早退条件；关掉 LOD 后这条早退更容易命中 | `rt_optix.cpp:569` |
| 3 | **TLAS 未重建**：`changed` 为空时 `:602` 不调用 `buildTlas`，新 chunk 的实例不会进 TLAS | `rt_optix.cpp:602-605` |

可直接验证的实验：在 `rt_optix_sync` 里统计 `rebuilt / skipped / tlasInstances`，滑动一次即可看出"新进入的 chunk 有没有被 skip"。

---

## 5. 修复与优化状态（2026-10-26）

### 正确性修复

除网格队列正确性修复外，补充真实 OptiX 场景切换回归时发现：World 切换会重传 chunk，但 `spheresDirty` 未置位，导致切回含球体场景时沿用上一场景的 sphere GAS。现在 World 切换同时标记 spheres dirty；OptiX 回归验证“场景 A → 空场景 → A”渲染恢复，并覆盖球体状态。

`World` 额外记录 `forcedMeshChunks`，把编辑块、受邻接面影响的六邻居、LOD 池切换和全量上传标为强制重建；OptiX 可以跳过仅因滑窗进入候选队列、而体素与 LOD 均未变化的网格。空 BLAS 也有独立的“已构建”状态：`lod >= 0` 表示已对当前 LOD 构建过（即使网格为空），`valid` 只表示该 chunk 是否有 GAS 实例。这样既不遗漏空→非空变更，也不会反复重建稳定的空 chunk。

### 构建路径优化

每个 chunk 的顶点、UV、索引、材质和法线数组现在放在一个对齐的 device allocation 中，staging 后一次 H2D copy；释放也只需释放 mesh allocation 与 GAS storage。原路径是每个非空 chunk 5 次 `cudaMalloc` + 5 次同步 H2D copy。

### CPU 窗口准备优化

`terrainGenerateChunk` 现在对自然地形垂直范围之外的普通 chunk 做严格空区间剪枝：地形表面高度被限制在 120，最高树冠仍低于 Y=136，因此 `cy >= 17 && cy < SKY_CHUNK` 可直接保持空块；`cy <= -17` 则整个 chunk 低于 `GEN_MIN_Y`。天空岛仍走独立生成分支，不受此剪枝影响。树放置使用延迟的 chunk-local shape 缓存，复用表面环及相邻树锚点重复采样的高度形状；另有跨 chunk 的线程局部四路组相联 shape 缓存，精确坐标 tag 确保哈希碰撞只导致重算。同一 terrain 命令下 `prepareWindow` 优化前连续三次为 8.10–8.25 s，加入 shape 缓存后为 5.35–5.46 s，约下降 34%；结果仍需在其他地形/窗口尺寸上验证泛化。

### 回归覆盖

`voxelregress --optix` 已对真实 OptiX 结构增加计数断言：初始构建与多轴滑窗后所有窗口 slot 都有已构建状态；TLAS instance 数必须等于非空 chunk BLAS 数加 sphere GAS；编辑新增体素后总 BLAS 三角形数必须增加。球体增删仍通过像素变化/恢复做端到端断言。统计接口是只读调试接口，不改变渲染状态。

验证：`voxelregress --optix` **PASS**；`ctest -R 'render_regression|render_optix_regression|slide_equivalence|slide_equivalence_rt3|water'` **5/5 通过**。

### 当前性能证据与计划完成结论

RTX 2080 Ti、GPU 0、demo、640×360、2 SPP、GI 开，打包上传后 `voxelbench --scene demo --gi 1 --optix 1 --frames 61`：首次同步 **4676.7 ms**、中位帧 **5.2477 ms**、均值 **5.4111 ms**、p95 **6.3563 ms**、单 chunk 滑动 **170.5 ms**。此前记录的首次同步约 **4733 ms**，差异不足以证明稳定收益；此次主要证明减少了分配/拷贝调用次数，并未消除首次 AS 构建瓶颈。单 chunk 滑动指标还包含 World 的 CPU 窗口重排与重新打包，不能全归因于 OptiX。

对 `terrain` 场景（160×90、1 SPP、GPU 0、OptiX）重复剖析显示：shape 缓存后 `prepareWindow` 为 5.35–5.46 s；开启双 pinned staging + 非阻塞 copy stream 的 H2D pipeline 后，OptiX backend 首次同步三次为 7.30–7.39 s（此前同步上传版本为 8.45–8.63 s），其中 47,389 个 BLAS 共 17.14M 三角形、上传约 978 MB。新统计中 `upload_host_ms`/`copy_enqueue_ms` 只表示 CPU 侧分配/打包/提交成本；异步 DMA 的实际完成时间由 backend 总耗时的最终 device sync 纳入。改动降低了提交阻塞，但 AS 构建与 mesh CPU 构建仍占主要后端成本。

`demo`（640×360、2 SPP、GI 开）同一配置三次首次同步为 0.75–0.81 s，中位帧 5.33–5.37 ms；110,592 个槽中 108,799 个空块被跳过，构建 1,793 个 BLAS。历史记录中的约 4.7 s 为不同代码阶段的数据，不应直接当作严格 A/B 基线。

OptiX 回归现在还会在相机保持同一绝对世界位置时进行多轴窗口滑动，并比较滑动前后渲染图像。场景切换、编辑、球体、初始构建和结构计数回归一并通过。另修复异步构建的跨 stream 依赖：在 `rt_optix_sync()` 末尾记录 build-ready event，OptiX 渲染的 `cudaStreamNonBlocking` stream 在写参数/launch 前等待该 event，避免仅依赖 legacy default-stream 隐式同步。关闭统计（不触发 device sync）的情况下重新构建并执行 5 项相关 CTest，均通过。

截至 2026-10-27，本文计划中的四项执行内容均已落地并有同机场景证据：terrain/islands/far 的 CPU 分段基准、shape/sky-profile 缓存、mesh 邻居读取与 uniform-chunk 快路径、scratch mesh 复用、双 pinned staging + 异步 H2D、批量 compaction readback，以及场景切换/多轴滑窗/编辑/球体/跨 stream event 回归均已完成。terrain 的 BLAS/mesh 仍是已知的主要绝对成本，但它已被拆分、测量并完成本计划范围内的优化；进一步并行化或 AS 拓扑重构属于后续独立工作。RT3 引擎计划（`docs/rt-core-engine-plan.md`）仍是另一个拓扑重构方向，不计入当前 OptiX 计划。

## 6. 后续执行清单（计划已完成；以下为可选后续）

- [x] terrain 与 islands 的 chunk 生成、`buildMeta`、缓存/存档拆分及 16³/48³ 首次基准。
- [x] 双 pinned staging + 异步 H2D 双缓冲、64 项 compaction readback。
- [x] mesh 邻居读取、sky-profile 复用、uniform-chunk fast path、scratch mesh capacity 复用及多轮统计。
- [x] 场景切换、多轴滑窗、编辑/球体、DDA/RT3 对照和非阻塞渲染 stream 的 event 依赖回归。

可选后续是继续并行化 terrain mesh/BLAS 构建或进行 RT3 拓扑重构；这些不再是本计划的未完成项。

## 7. 既有背景记录

* `docs/render-optimization.md` 记录的历史对比：demo 中 DDA 与 OptiX 帧时接近，标题远景关闭 LOD 后帧时显著下降。
* 首次构建 110,592 个 chunk 槽耗时约 4.7 s，是当前 OptiX 后端最明确的性能问题。

### 2026-10-27 复测：terrain 冷启动成本拆分

在当前工作树重新执行 `VOXELRT_WORLD_SYNC_STATS=1 VOXELRT_OPTIX_STATS=1 ./build/voxelbench --scene terrain --optix 1 --width 160 --height 90 --frames 1 --spp 1 --gi 0`：

- `prepareWindow` 阶段 **5166.9 ms**；OptiX 首次同步 **16449.8 ms**；总首次同步 **21633.7 ms**。
- 重建 110,592 个 slot，其中 49,521 个非空 BLAS、87,401,722 个三角形、约 4.98 GB 上传；mesh CPU **10585.7 ms**、BLAS host **4708.3 ms**。
- 上传侧 CPU 开销：分配 354.4 ms、打包 423.8 ms、异步 copy 提交 112.1 ms（这三者不是 DMA 完成时长）。
- 同一进程随后单 chunk slide 的完整 world sync 为 **631.9 ms**（prepare 29.3、stream 117.7、backend 482.0 ms），因此不能将 slide 总时长单独归因于 OptiX。

该次 terrain 首次同步显著慢于本文件先前记载的 7.30–7.39 s，说明这些结果并非稳定 A/B；但分项计时再次确认 CPU mesh 生成和 BLAS 构建是主要后端成本。GPU 当时并非空闲（监测到约 20% 利用率），后续需空闲 GPU 上重复三次并补测 demo/其他窗口大小，不能据单次结果判断回归或收益。

### 2026-10-27 复测：空闲 GPU 的 demo 重复基准

为避开 GPU 0 上桌面合成负载，改用空闲的 RTX 2080 Ti GPU 1，以 OptiX、demo、640×360、2 SPP、GI 开、61 帧运行三次：

| 次数 | 首次同步 (ms) | 中位帧 (ms) | 均值 (ms) | p95 (ms) | 单 chunk slide (ms) |
|---|---:|---:|---:|---:|---:|
| 1 | 754.2 | 5.6168 | 5.6162 | 5.7090 | 69.6 |
| 2 | 691.8 | 5.6100 | 5.6190 | 5.6960 | 69.1 |
| 3 | 690.6 | 5.6104 | 5.6187 | 5.6844 | 70.9 |

稳定帧时约 5.61 ms，首次同步 0.69–0.75 s。该结果可作为当前 GPU/分辨率的重复测量基线，但没有未优化版本的同环境 A/B，因此不能据此量化改动收益。slide 仍是整段 world sync 指标，不等同于纯 OptiX 构建时间。terrain 跨窗口、多次冷启动拆分仍未完成。

同日气候代码 smoke test：OptiX `voxelbench --scene sky` 输出可见体积云；demo 的 `--fog 0/0.002/0.004/0.006` 均可完成渲染，单次中位帧约 1.50–1.51 ms（320×180、1 SPP、GI 关）。基准 demo 的雪地高亮使雾图对比度偏低，不能替代天气变化下的游戏观感验证；气候功能仍需真实运行路径验证及雾/光视觉调校。

### 2026-10-27 复测：terrain 空闲 GPU 冷启动三次

GPU 1（复测前 `nvidia-smi` 显示 0% 利用率、7 MiB 显存占用）以 `terrain`、160×90、1 SPP、GI 关、OptiX 冷启动三次：

| 次数 | prepareWindow (ms) | OptiX backend (ms) | 总首次同步 (ms) | mesh CPU (ms) | BLAS host (ms) | 三角形 | 上传量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5072.7 | 16524.3 | 21602.8 | 10655.0 | 4805.0 | 87.40M | 4.98 GB |
| 2 | 5107.8 | 16569.1 | 21682.7 | 10711.0 | 4792.2 | 87.40M | 4.98 GB |
| 3 | 5122.0 | 16460.6 | 21588.5 | 10571.9 | 4840.5 | 87.40M | 4.98 GB |

三次总时长范围约 21.59–21.68 s，确认先前在 GPU 0 上看到的约 21.6 s 并非单次波动。主要时间仍是 CPU mesh（约 10.6 s）和 BLAS host 构建（约 4.8 s）；`prepareWindow` 本身约 5.1 s，内部 chunk 生成、`buildMeta`、缓存/存档尚未分开，所以计划第 1 项仍待做。同步后的单 chunk slide 约 616–619 ms，backend 约 462–465 ms，其余是窗口准备/streaming；不可和冷启动比较为相同工作量。

### 2026-10-27 进一步拆分 terrain 窗口准备成本

给 `VOXELRT_WORLD_SYNC_STATS=1` 增加了可选分项：chunk cache 查找/填充（`ensure_ms`）、set 存档读取、terrain 生成、`buildMeta`，并计数相应命中/缺失、加载、生成与 meta 构建。无统计时不启用计时器。GPU 1 冷启动 terrain 一次结果：

- `prepareWindow=5132.5 ms`；terrain 生成 **4338.4 ms**（110,592 chunks），`buildMeta=517.8 ms`（110,592 chunks）。
- `ensure_ms=4501.9 ms`，其中包含 terrain 生成，不能与 `generate_ms` 相加；293 个 set load 仅 **0.6 ms**，当次没有预存数据命中（cache_hit=0）。
- 剩余 prepare 时间约 0.28 s 用于窗口镜像/细分池、probe 与队列等工作，尚未再拆分。

这确认冷启动 prepare 的主要成本是生成，而非存档加载；`buildMeta` 次之。统计计时有少量 instrumentation 开销，数值用于定位，不作严格 benchmark。

额外 OptiX 基准（GPU 1、每场景 21 帧、1 SPP、GI 关）：`far` 640×360 中位 **6.319 ms**、首次同步 1.239 s；`ocean` 640×360 中位 **6.901 ms**、首次同步 0.711 s；`demo` 1280×720 中位 **14.187 ms**、首次同步 0.713 s。负载配置不同，不应将不同场景帧时直接互比。优化计划仍需减少 terrain 生成/mesh/BLAS 冷启动成本并做针对性改进与 A/B。

### 气候路径补正与回归（2026-10-27）

复查体积雾路径时发现，对表面命中做雾积分的条件覆盖了所有 path-tracing bounce；这会把视线雾重复叠加到间接光路径上，与“primary-ray view effect”的设计注释不符。现限制为 `b == 0`，水下与首个水面折射仍按原逻辑跳过。`voxelrt`、`voxelbench`、`voxelregress` 重建后，相关 CTest **5/5 通过**；OptiX fog-enabled GI smoke test 可渲染（320×180、1 SPP、GI 开，中位 1.363 ms）。

图像 smoke test 中，`islands` 场景在 `fog=0` 与 `fog=0.004/0.01` 之间有可见远景衰减；这证明雾参与了场景合成，但不等同于体积光束/不同天气强度的最终观感验收。当前仍未从游戏窗口验证降雨、云层、雾与体积光整体效果。

### 2026-10-27 复测：平坦区噪声早退与气候画面 smoke test

`blendedShape()` 在 `flatMask >= 1` 时现直接返回 `{1,0,0}`，避免调用结果会被完全覆盖的 `terrainShape()`。GPU 1 terrain 冷启动一次：`prepareWindow=5112.5 ms`、OptiX backend `16451.4 ms`、总首次同步 `21569.7 ms`；对比此前同 GPU/配置三次 21588.5–21682.7 ms，单次落在既有波动范围内，**尚不能证明该早退有可测收益**（出生平坦区在该 workload 中占比可能很小）。不应把这条改动单独计为显著优化。

气候画面 smoke test：GPU 1 `voxelbench --scene sky --optix 1 --width 640 --height 360 --frames 1 --spp 1 --gi 0` 输出的图像可清楚看见体积云；`islands` 场景 `fog=0` 与 `fog=0.008` 图像逐像素有差异，RGB 平均绝对差分别约 8.28/13.26/9.20，雾路径确实参与合成。该低 SPP 对比仍受路径采样噪声影响，且不能替代体积光束的观感测试。雨丝的线段绘制代码已存在，但本轮没有在实际游戏窗口验证不同天气下的雨/雾/云/光整体效果。

### 2026-10-27 BLAS compaction阈值探针

针对 `buildChunkAS()` 每个 >=256-triangle BLAS 都做 compact-size D2H readback 的同步成本，临时把 compaction 阈值由 256 提到 2048 triangles，在 GPU 1 上跑相同 terrain 冷启动两次。总首次同步分别 **21365.6 ms**、**21732.0 ms**；当前阈值版本此前为约 **21569.7 ms**，本地两次跨越基线，不能归因出稳定收益。BLAS host 分项为 4510.6/4651.2 ms（对比旧记录约 4.76–4.84 s），compacted BLAS 从 4243 降至 3608；没有观测到 OOM，且该探针没有证明足够的总体收益，故已恢复原阈值 256，未保留未经证实的参数改动。下一步应批量构建/批量读取 compact size，减少逐 chunk 同步，而不是继续猜阈值。

同轮已重新构建 `voxelrt`、`voxelbench`、`voxelregress` 并运行 OptiX/滑窗/渲染/水相关 CTest，**5/5 通过**。试图启动 `voxelrt --help` 做运行时验收时确认该程序忽略该参数并进入游戏主循环；该测试进程已按 PID 终止。当前没有可用的游戏窗口供 Computer Use 捕获，因此雨/天气整体观感仍未完成游戏内验收。

### 2026-10-27 批量 BLAS compaction-size readback

之前每个达到阈值的 chunk BLAS 都单独 `cudaMemcpy` compact size 到主机，形成最多数万次逐 BLAS 同步。现改为把 compact-size 写入 GPU 表，累计 64 个待处理 BLAS 后统一读回；再批量提交 compaction，并只在释放原 GAS 前同步一次。64 项上限用于限制临时保留的未压缩 GAS 内存。小于 compaction 阈值的构建仍不进入批次。

GPU 1（RTX 2080 Ti，独占可见，terrain，160×90、1 SPP、GI 关）连续两次当前版本：总首次同步 **18.09 s / 18.17 s**，后端 **12.97 s / 13.05 s**，mesh CPU **10.35–10.44 s**，BLAS host 提交 **1.53 s**；约 49.5k 个非空 BLAS、87.4M 三角形、4.98 GB mesh 上传。作为对照，同 GPU/场景/参数下此前一次逐项 readback 为总 **21.27 s**、后端 **16.15 s**、BLAS host **4.54 s**。这显示批量 readback 明显降低了 host 提交/同步成本和本次总体冷启动，但基线只有一次，仍需更多重复测量；mesh CPU（约 10.4 s）是当前主要瓶颈。批次大小 64 是为限制峰值显存，不能只按更大批次的提交计时推断更优。

验证：改动后 terrain 冷启动及后续滑窗均未 OOM；`voxelregress --optix` 通过。气候回归新增云缓存天气转换断言：同机同相机下 `cloudTowers` 切换的缓存图像平均绝对差 **37.4036**，证明天气改变能刷新缓存；现有体积云/雾差异分别 **26.1755 / 15.9190**。以上是离屏图像证据，不代替游戏窗口中的雨、体积光整体观感验收。

### 2026-10-27 气候路径的游戏画面复验与线程栈修复

沿浅仰角天空射线复测发现，体积云虽已在天顶渲染，但 `volClouds()` 只积分前 350 个世界单位，玩家视线仰角较小时云层交点落在截断距离之外。现在将云层 sky march 延长至 1200；OptiX 离屏回归新加浅角度视线断言，clear/cloud mean-absolute delta **17.35**（天顶 **26.18**），均超过阈值。密云受天气 overcast 衰减，避免风暴云因高亮天空/环境光整体发白；雾的 Mie 前向散射增强作为体积光束项，仍以稠密天气下太阳可见性为条件。体积雾离屏图像差异为 **34.64**。

雨保持浅白细线、SRC_ALPHA 透明混合和场景深度遮挡；将雨/风暴降水率由 90/170 提至 150/260 滴/秒，并将雨色调浅。使用游戏 smoke 启动真实 OpenGL 窗口、固定风暴天气，完成 90 个游戏帧并捕获 `/tmp/voxelrt-storm2.png`：画面可见薄而斜的雨丝，低层风暴云显著暗于天顶云。截图基于 `_smoke` 空白测试世界，因此不作为真实地形上的雾景/光束最终验收。

该 smoke 还发现此前 8 MiB `thread_local` terrain shape memo 表使 `std::async` 的世界准备线程在 8 MiB 默认栈/TLS 布局下触发栈保护页 segfault（OptiX bench 主线程未能覆盖此路径）。现将每线程缓存改为堆分配、线程结束时释放；相同 90 帧游戏 smoke 此后成功完成并捕获画面。此前 terrain A/B 结论仍有效，后续需在冷启动及多窗口中重测堆缓存的性能/内存影响。

堆化 shape cache 后重新验证 terrain（同 GPU 1、相同参数）两次：总首次同步 **18.31 / 18.77 s**，`prepareWindow` **5.13 / 5.20 s**，生成阶段 **4.34 / 4.37 s**。相对改为堆分配前的两次 **18.09 / 18.17 s** 略慢且有波动；主要是 OptiX/上传侧本次波动，terrain generation 本身相近。结论：async smoke 的栈崩溃已消除，memoization 仍有效；堆化对平均性能是否有小幅代价需更多样本，但相比触发线程栈溢出是必要的正确性修复。

### 2026-10-27 窗口内 mesh 邻居查找与气候散射成本

`meshBuildChunkDetailed()` 和常规 LOD0 greedy pass 过去对每个 cell/邻面都经 `windowCellIndex()` 执行环形窗口地址换算。现在对当前 chunk 内部的读取直接从连续 `winLarge` chunk payload 索引，仅跨 chunk 边界回退到 `largeAt()`，MAT_SUBDIV 与边界逻辑保持原样。GPU 1、terrain、OptiX、160×90/1 SPP/GI 关连续三次：mesh CPU **9.54–9.61 s**，首次总同步 **17.40–17.68 s**；改前（同为堆缓存、64 项 compaction batch）两次分别为 mesh **10.57/10.59 s**、总 **18.31/18.77 s**。mesh 阶段下降约 **9.2–9.9%**，总同步下降约 **3.0–7.3%**。三角数/BLAS数相同；OptiX 回归和 RT3 mesh 回归检查通过。此优化直接绕过了热循环内的 ring-index 算术，不改变网格内容。

另对 compaction batch 64 与 256 各试跑两次 terrain：256 的 BLAS host 约 **1.46 s**，64 约 **1.52–1.70 s**，但总首次同步数据重叠、样本不足以确认可靠净收益，且 64 将瞬时保留 GAS 显存限制在更小范围，因此恢复 64。

GPU 1 demo 三次（640×360、1 SPP、GI 关）首次 world sync **719–774 ms**；far 小窗口（16³ slots、LOD 开启）三次 **899–914 ms**，中位帧 **6.33–6.37 ms**，单块滑窗 **46.1–46.7 ms**。terrain 48³ slots 虽然 mesh 显著改善，但约 5.1 s world prepare + 9.5 s mesh 仍然占主导，后续重点应转向 terrain 生成/细网格和 AS 整体耗时，而非继续微调 batch 参数。

体积雾稠密天气的 sun visibility shadow trace 从每主射线 2 次减为 1 次（在雾程中点采样，四个积分区间共享），保留非均匀太阳遮挡与时间累积稳定性。相同 GPU 1 islands、640×360、4 SPP、GI 关、fog=0.008 的 median frame 从此前 **71.38 ms** 降到 **51.98 ms**；no-fog 同配基准此前 **33.67 ms**。此次 one-sample 仍比无雾贵约 54%，但相较两次 shadow 采样低约 27%；后续需在真实场景检查光束遮挡精度/时间噪声。

### 2026-10-27 天空岛生成的垂直窗口缓存

按剩余项对 48³ `islands` 场景拆分 `prepareWindow` 后发现，sky layer 的 `skyProfile(x,z)` 对同一 X/Z 列在每个垂直 chunk 中重复执行多组 fractal-noise。增加线程局部、堆分配的 4-way 精确坐标缓存；tag 命中才复用，冲突只会重算，不改变生成值。缓存生命周期随生成线程结束释放，避免增大 async worker 的静态 TLS/栈占用。

GPU 1、OptiX、160×90、1 SPP、GI 关，`islands` 全窗口初次构建：改前单次 `prepareWindow=9330.8 ms`（其中 `ensure=8782.6 ms`、生成 `8624.4 ms`、`buildMeta=437.8 ms`），OptiX backend `9295.4 ms`，总首次同步 `18631.4 ms`。加缓存后连续三次 prepare 为 **2335.9–2375.2 ms**（生成 **1616.4–1646.8 ms**、buildMeta **437.4–443.7 ms**），backend **9246.2–9368.9 ms**，总首次同步 **11615.7–11722.9 ms**。本场景 prepare 约下降 74.5%，总首次同步约下降 37%；改前只有一个样本，因此这是强收益信号而非完整多轮 before/after 分布。前后 OptiX 结构计数完全相同：110,592 slots、9,574 BLAS、44,263,118 triangles、2,523,111,720 bytes 上传。

窗口尺寸交叉样本：GPU 1 的 16³ `far` 场景（LOD 开启，同分辨率/SPP）首次同步 **948.7 ms**，`prepare=219.8 ms`、生成 `181.2 ms`、mesh CPU `568.1 ms`、backend `727.8 ms`；中位帧 **2.09 ms**、far LOD 等待 **76.3 ms**、单块滑动 **47.9 ms**。这补充了大窗口 islands 数据，但不同场景/窗口的单次绝对耗时不能直接作优化前后比较。

验证：重建 `voxelbench`、`voxelregress`、`voxelrt` 成功；完整 CTest **14/14 PASS**；`voxelregress --optix` 在 CTest 使用的默认 GPU 上 PASS。手动强制 CUDA_VISIBLE_DEVICES=1 的同一 OptiX regression 会在既有的“累积图像保留”resize 检查失败（累积均值 175.06→约112），而默认 GPU 0 为 175.06→175.14；该差异与 sky-profile 缓存无关，单独记录，不把 GPU 1 手动失败掩盖成通过。

### 2026-10-27 真实游戏地形天气 smoke 验收

使用实际 `voxelrt` 游戏路径（不是 `voxelbench` 离屏场景）启动 `_smoke` 世界，固定 `VOXELRT_WEATHER=4`（STORM），运行 180 个游戏帧并以 `VOXELRT_SMOKE_MOVE=1`、20 blocks/s 穿过程序地形窗口后截图 `/tmp/voxelrt-storm-terrain.png`。截图为 1280×720 PPM（另转换为 `/tmp/voxelrt-storm-terrain-converted.png`）并确认：

- 画面中存在浅白、透明、细线状斜向雨丝，并能看到地形深度遮挡；
- 低层风暴云明显压暗，天空仍有体积云形状；
- 地平线有连续的体积雾/远景衰减，地形与天空之间不是简单的纯色切换；
- 游戏路径的真实加载、窗口流式重建和天气粒子更新均完成，没有崩溃。

该截图在移动相机和单帧捕获下仍有路径采样噪声，因此用于确认“真实游戏路径可见”，离屏 `voxelregress` 的云/雾 delta 仍作为稳定的数值回归证据。此前空白 `_smoke` 的静止截图不再作为唯一气候证据。

### 2026-10-27 terrain uniform-chunk mesh fast path

针对 terrain mesh CPU 仍占主导的问题，利用 `ChunkMeta.uniform` 对“整块同材质、无 MAT_SUBDIV、边界邻接也无细网格”的地下实心 chunk 增加了六面边界快路径：只检查六个边界面，跳过原先每 chunk 512 个 cell × 6 面的 greedy 扫描。若当前块或边界邻居包含 `MAT_SUBDIV`，自动回退原有详细/patch 路径，保持大块—小块接口的 watertight 语义。

GPU 1、OptiX、terrain、160×90、1 SPP、GI 关：优化前最近基线 mesh CPU **9495.4 ms**、总首次同步 **17379.3 ms**；快路径加入后两次样本 mesh CPU **9012.3 / 9172.9 ms**，总首次同步 **16966.0 / 17209.2 ms**；修正邻接 `MAT_SUBDIV` 回退后再次测得 mesh **9146.8 ms**、总 **17116.6 ms**。样本波动较大，保守按约 **3–5% mesh**、约 **1–2% 总首次同步**记录。三角形结果保持约 **87.389M**，并非通过删除几何换取速度。

验证：`render_regression`、`render_optix_regression`、`rt3_mesh` **3/3 PASS**；快路径遇到细网格邻居时会回退，不改变现有小块边界测试。

### 2026-10-27 体积光回归补强

在 `voxelregress` 的 atmosphere regression 中补充昼夜对照：同一相机、同一 `fogDensity=0.01`，只将 `dayTime` 从 210 s 改为 510 s，验证雾中的太阳前向散射确实随太阳强度/方向变化，而不是固定地平线色。OptiX 回归输出 `volumetric light day-night image delta mean_abs=98.4080`，远高于 0.5 阈值；同时原有体积云、浅角度云、云缓存天气刷新和雾差异断言继续通过。

### 2026-10-27 OptiX mesh scratch buffer复用

进一步检查 terrain mesh CPU 的分配热点后，将 `rebuildChunk()` 中每 chunk 新建并销毁的 `ChunkMesh` 改为线程局部 scratch mesh。`buildChunkAS()` 在下一个 chunk 开始前已经完成当前 mesh 的 pinned staging 打包和异步 H2D 提交，因此复用五个 vector 的 capacity 不会与 DMA 竞争；`meshBuildChunk()` 仍在每次开始时清空逻辑长度。该改动只减少 host allocator churn，不改变网格内容。

GPU 1、OptiX、terrain、160×90、1 SPP、GI 关，两次首次同步：mesh CPU **8617 / 8734 ms**，总首次同步 **16546 / 16704 ms**；同一工作树在复用前（uniform-chunk 快路径已包含）为 mesh **9147 ms**、总 **17117 ms**。样本仍受 CUDA/系统负载影响，按单次对照约 **4.5–5.8% mesh**、约 **2.4–3.3% 总首次同步**记录，不将两次样本夸大为稳定上限。

OptiX/滑窗/RT3 相关回归 **6/6 PASS**：`slide_equivalence`、`slide_equivalence_rt3`、`render_regression`、`render_optix_regression`、`rt3_mesh`、`rt3_backend`。
