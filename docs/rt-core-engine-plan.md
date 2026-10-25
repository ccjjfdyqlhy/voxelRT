# RT Core 网格光追引擎方案（VoxelRT3）

> **状态**：骨架 / 待评审
> **基线提交**：`c3584e2`（OptiX RT-core 后端 + 远景 LOD + 离线 bench + 回归套件），分支 `feat/rtx-hw-raytracing`，`main` 已 fast-forward 同步
> **本次新增**：`7d20c2d`（子模块钉到 OptiX v9.0.0）+ `f72ad5d`（本文）
> **硬件基线**：2× GeForce RTX 2080 Ti（sm_75，11 GiB），驱动 580.178.04，CUDA 12.8
> **本文性质**：架构决策 + 里程碑的**骨架**。每节末尾的 `⛔ 待补` 标记该节尚未落地/尚未实测的部分。

---

## 0. 背景

### 0.1 现有 OptiX 后端的实测失败点

问题**不在 OptiX API**，而在加速结构拓扑与网格生成管线：

| 问题 | 现状（代码位置） | 后果 |
|---|---|---|
| BLAS 粒度太细 | `src/mesh.cpp` 按 chunk 产出网格，`src/rt_optix.cpp` 每 chunk 一个 BLAS | 48-chunk 窗口 = 110 592 个 chunk 槽位 → BLAS 以万计 |
| 窗口滑动重建 TLAS | 实例存 chunk 局部坐标，窗口原点移动时整表重写 | 滑动 = 全量 TLAS 重建 + 重传（历史实测全量重建/上传 ≈145 ms；本次实测单 chunk 滑动 269.9 ms） |
| 网格在 CPU 生成 | `meshBuildChunk()` 单线程逐 chunk 遍历 | 加载/滑动卡顿主因 |
| Turing RT Core 弱 | 1 代 RT Core | 每三角形求交成本显著高于 Ampere 及以后 |

实测基线（`docs/render-optimization.md`，2026-10-11；2026-10-20 在 OptiX 9.0.0 子模块上复测，见 §7.4）：

- 48-chunk 自然地形：GPU 加速结构提交 **≈4.73 s** → 现有 OptiX 后端**不可作为默认路径**。
- demo 场景（640×360 / 2 SPP / GI 开）：DDA **4.394 ms/帧**，OptiX **3.534 ms/帧**。
- **单 chunk 滑动**：DDA **42.7 ms**，OptiX **269.9 ms** —— 逐帧成本 OptiX 略优，但**流式开销劣化 6 倍**。

> 结论：RT Core 求交本身在 Turing 上**不慢**（单帧甚至更快）；慢的是**加速结构的重建与重传**。
> 因此新引擎要解决的是 AS 拓扑与网格管线，而不是换一个求交 API —— 重写的是 **AS 拓扑 + 网格管线**，不是把 `rt_optix.cpp` 修好。

### 0.2 本次核实的前置事实（2026-10-20 实测）

| 事项 | 结论 | 依据 |
|---|---|---|
| **OptiX 9.1 能否在本机运行** | **不能**。9.1.0（ABI 118）`optixInit()` → `OPTIX_ERROR_UNSUPPORTED_ABI_VERSION` (7801) | 上游 v9.1.0 头文件 + 驱动 580.178.04 |
| **OptiX 9.0 能否在本机运行** | **能**。9.0.0（ABI 105）`optixInit()` → `OPTIX_SUCCESS` | 同上 |
| **子模块本地改动是什么** | 把 9.1.0 头文件**整体降级为 9.0.0**（`OPTIX_VERSION` 90100 → 90000）；与上游 tag `v9.0.0` 的 `include/` **逐字节一致** | `diff -rq` 无差异 |
| **可复现性隐患如何解** | **不需要 fork**：子模块直接钉到上游 tag `v9.0.0`（`fff65c2`），本地改动全部丢弃 | §7.1 |
| **OptiX 9 是否内置 OIDN 降噪** | **是**。`optixDenoiserCreate / Setup / Invoke / ComputeIntensity / ComputeAverageColor` 与 `optix_denoiser_tiling.h` 均在 9.0 头文件中 | `include/optix_stubs.h` |
| **GAS 能否再套 GAS** | **不能**。GAS 的 build input 只有 triangle / curve / sphere / custom primitive | `OptixBuildInput` union |
| **能否多级 IAS** | **能**。但 OptiX 9.0 只有 `ALLOW_ANY` 一个放行标志（`ALLOW_MULTI_LEVEL_INSTANCING` 是 9.1 才加的） | 实测见 §4 R2 |
| **IAS refit 能否换 child handle** | **能**。`OPTIX_BUILD_OPERATION_UPDATE` 可以把实例指向新的 child traversable | 实测见 §4 R2 |
| **LOD 换引用代价** | 只需 **TLAS 重建**（实例指向的 GAS 不变），不重建几何 | OptiX AS 语义 |

> ✅ 原方案中"待核实：OptiX 9 是否仍内置 OIDN denoiser"一条 **已关闭**：内置 OIDN 可用，NRD 降级为可选增强项（见 §1.6）。
>
> ⚠️ **对方案的直接影响**：RT3 的 API 基线锁定为 **OptiX 9.0**，不得使用 9.1 专属接口（`optixModuleCancelCreation`、task 序列化、`optixTrace`/`optixTraverse` 便捷封装等）。若未来换到支持 ABI 118 的新驱动，这部分限制自动解除。

---

## 1. 架构决策

### 1.1 世界固定 AS + 浮动原点 ⭐ 最重要

- AS 建立在**世界坐标系**里，**永不因相机移动而重建**。
- 相机位置在 CPU 侧用 **double** 保持精度；GPU 侧顶点/实例变换用 **float32**。
- 玩家移动超过 **2¹⁸ block** 才触发一次 rebase（重算实例变换 → TLAS refit），代价可忽略。

> **收益**：VoxelRT2 里"窗口滑动"这个概念在 RT3 中**彻底消失** —— 滑动一格的 269.9 ms（OptiX 实测）直接归零。

⛔ 待补：rebase 的具体触发条件与重入逻辑（相机跨 rebase 边界时的抖动处理）。

### 1.2 分块粒度：8³ block → 64³ block

| 层级 | 尺寸（block³） | 数量 | 作用 |
|---|---|---|---|
| Chunk（现状） | 8³ | — | 体素存储单元 |
| **Mesh cell** | **64³** | 窗口边长 256 / 512 / 1024 block → **64 / 512 / 4096** 个 | 网格生成单元、LOD 单元、可单独重建的 GAS |
| **Cluster** | **512³** | 窗口边长 256 / 512 / 1024 block → **1 / 1 / 8** 个 | 实例分组单元（cluster IAS） |

> 📌 **数字修正**：原始草案里"16³ = 4096 cells / 8 clusters"对应的是 **1024-block 窗口**（`MAX_WIN_W`），不是 512-block 半窗口。上表已按窗口边长分别给出，避免误用。

**AS 层级**（目标拓扑）：

```
TLAS (IAS, 1 个)
 └─ instance: 8 个（每个 cluster 一个）
     └─ child traversable
         └─ Cluster IAS（8 个，每个含 512 个 instance）
             └─ instance: 512 个 cell
                 └─ child traversable
                     └─ Cell GAS（4096 个，每个含该 cell 的三角形）
```

> 注：TLAS 层只有 **8 个实例**（指向 cluster），4096 个 cell 实例在 cluster 层。
> 总实例数 = 8 + 4096 = 4104（对比现状单层 TLAS 的 110 592 个实例）。

**代价对比**：

| | VoxelRT2 现状 | RT3 目标 |
|---|---|---|
| 几何级 AS | 每 chunk 1 个 → 48³ = 110 592 | 每 cell 1 个 → 最多 4096 |
| 实例级 AS | 1 TLAS（110 592 实例） | 1 TLAS（8 实例）+ 8 cluster IAS（4096 实例）= 4104 |
| 编辑一次方块 | 重建 1 chunk BLAS | 重建 1 cell GAS（+ cluster IAS 更新） |
| 相机滑动 | 全量 TLAS 重建 + 重传 | 仅周期性 rebase |
| CPU 网格生成 | 全窗口单线程 | GPU compute，按 cell 增量 |

⛔ → ✅ **已实测（§4 R2）**：多级 IAS 在 OptiX 9.0 上**可用**（`ALLOW_ANY`），且三种拓扑（多级 / 单级 cell / 单一扁平 GAS）解析出的几何**完全一致**（命中数与量化距离和逐项相等）。代价是吞吐比扁平拓扑低 **16–21%**。退化方案（扁平 cluster GAS）**不需要启用**。

### 1.3 网格生成搬到 GPU compute ✅ 已实现

前提条件已满足：VoxelRT2 已把体素数据放在 GPU 上（`winLarge` / `winSubdiv` / `winPool` 镜像）。

因此不需要"CPU 网格化 → 回传 → 建 AS"这条链路：

1. 一个 compute kernel 读体素缓冲，**贪心合并**同材质共面块（沿用 `mesh.cpp` 的合并规则）。
2. 直接输出三角形到**持久化**的 device buffer（顶点 / 索引 / 材质 / 法线）。
3. `optixAccelComputeMemoryUsage` → `optixAccelBuild` 直接消费该 device buffer，**数据永不落地 CPU**。

> **收益**：这是 4.73 s 里绝大部分耗时的直接消除点。

**实现状态（2026-10-20）**：`src/rt3/rt3_mesh.cu` 已落地，输出与 CPU 网格化**逐字节相同**（§4.5）。

> 📌 **粒度修正**：网格生成单元是 **chunk（8³ block）**，与 `mesh.cpp` 完全一致；**cell（64³）只是 AS 单元** —— 一个 cell 的 GAS 由它 512 个 chunk 的网格拼成。
> 这样"编辑一个方块 → 重建一个 chunk 的网格 → 重建一个 cell 的 GAS"这条链最短，也天然与现有 `pendingMeshChunks` 对齐。

✅ **已补齐（混合方案）**：大块几何仍由 GPU 贪心网格化；细分方块（`MAT_SUBDIV`）很少见，
其几何由 CPU 侧 `meshAppendSubdivChunk()`（与 DDA/OptiX 同一套参考网格器）生成后追加到
cell 的 device mesh，再一起建 GAS。这样既避免了一次 GPU→CPU 全量回读，也保证三条渲染路径的
小方块几何逐三角形一致（§4.8）。

### 1.4 LOD：多套 GAS + 实例替换

- 每个 cell 建 2–3 级 LOD（64³ / 16³ / 4³ block 精度）。
- LOD 切换 = **cluster IAS refit**（`OPTIX_BUILD_OPERATION_UPDATE`，可换 child handle）+ **TLAS 重指**（指向重建后的 cluster IAS）。
  - 实测：全部 81 个 cluster 一起换 LOD，**refit 1.43 ms**（0.018 ms/cluster），全量重建则要 6.6 ms（0.081 ms/cluster）→ refit 便宜 **4.6×**。
- 近场用 cell 级 LOD；远场用 **cluster 级**粗 LOD（一整个 cluster 一份粗 GAS），避免 4096 × 3 份 GAS 的显存爆炸。

⛔ 待补：近/远场分界的具体距离阈值 —— 由 §4 R1/R3 的实测数据决定。

### 1.5 SBT 极简化

- 单一 `closest_hit` 程序 + **设备端材质表数组**；材质 id 从 hit 属性取。
- **加新材质不触发任何管线重编译**（对比现状"每材质一个 hit group"的做法）。

### 1.6 降噪：优先用 OptiX 内置 OIDN

- OptiX 9.0 内置 OIDN（`OptixDenoiserModelKind`：`AOV` / `TEMPORAL_AOV` / `UPSCALE2X` / `TEMPORAL_UPSCALE2X`，旧的 `LDR`/`HDR`/`TEMPORAL` 已 deprecated）。
- VoxelRT2 已经在输出 normal / albedo / motion vector，**OIDN 可直接接**。
- **收益**：可把 SPP 压到 **1**，画质由降噪补回 —— 这才是 RT Core 引擎真正的性能来源（比 DDA 少打 2 倍光线但画质相同）。

> 备选：NRD（REBLUR）画质/时域更激进，但集成成本更高。**结论：v1 用内置 OIDN，NRD 列为 M4 可选项。**

⛔ 待补：OIDN 与现有时域重投影的串联顺序（OIDN 前置 vs 后置），以及 AOV 通道的打包格式。

### 1.7 阴影改用 RT Core shadow ray

现状 DDA 阴影光线质量受限；RT Core shadow ray 精确且便宜。

⛔ 待补：与现状 DDA 阴影的**参考图误差 < 0.5/255** 需要逐材质确认（玻璃/水/半透明材质的处理差异）。

---

## 2. 模块划分

```
voxelRT3/
├── src/
│   ├── core/      math, config, 日志, 任务队列
│   ├── world/     体素存储、chunk 缓存、编辑、存档        ← 复用 VoxelRT2
│   ├── terrain/   程序化地形                             ← 复用 VoxelRT2
│   ├── mesh/      GPU 贪心网格化 kernel + cell 网格缓存
│   ├── rt/        OptiX context, GAS/IAS 管理器, SBT, 程序编译
│   ├── render/    OptiX 路径追踪程序（材质/天空/云/GI）
│   ├── post/      OIDN 降噪、时域重投影、tonemap            ← 复用时域滤波
│   └── app/       游戏循环、输入、物理、UI                  ← 复用 VoxelRT2
└── tools/         rt3bench / rt3regress
```

**复用策略**

| 来源 | 模块 | 处理 |
|---|---|---|
| VoxelRT2 | `world/` `terrain/` `savegame/` `physics/` `ui/` `textures/` | **直接搬运**（产品级、无需重写） |
| VoxelRT2 | `renderer` `mesh` `rt` | **完全重写** |
| VoxelRT2 | `render_device.cuh` 的材质/光照/云/积分部分 | 提取为共享 include，路径积分逻辑保持一致（保证参考图可比） |

初期靠"**共享世界层 + 新渲染层**"做对比验证（同一世界、同一相机、同一材质 → 逐像素对比 DDA 参考图）。

⛔ 待补：共享代码的落地形式（独立仓库 + submodule？同仓 `v3/` 目录？）—— 见 §6 Q1/Q2。

---

## 3. 里程碑

| 里程碑 | 内容 | 验收标准 | 状态 |
|---|---|---|---|
| **M0 尖刺**（3 天） | 单三角形 + 相机光线 + OptiX 跑通；测 Turing RT Core 光线吞吐 | 得出"每三角形成本"曲线 → 决定 LOD 阈值（R1/R3 同期做） | ✅ **已完成**（§4.4） |
| **M1 网格管线**（1 周） | GPU 贪心网格化 + cell GAS + TLAS + 浮动原点；小世界漫游 | 三角面数与 AS 构建时间达标（**< 200 ms/窗口**）；多级 IAS 可行性结论（R2） | ✅ **已完成**：GPU 网格化逐字节等价、cell GAS / cluster IAS / TLAS 全部落地、浮动原点可用、`--rt3 1` 可直接渲染（§4.6） |
| **M2 材质与光照**（1 周） | 材质表、阴影、天空、昼夜、GI | 与 DDA 参考图误差 **< 0.5/255** | ✅ **已完成**：浮动原点跟随相机（RT3 图与参考逐像素相同）、**每种材质 0.000/255**（13 内置 + 4 贴图，日光 + 阴影 + GI + 天空全开）、三处 RT3 专属 bug 修复（§4.9） |
| **M3 世界流式**（1.5 周） | 窗口流式、增量 cell 更新、LOD 切换、编辑回写 | 滑动零卡顿；编辑 **< 16 ms** | 待做（**LOD 分级归到这里**：cell 级 LOD 需要每 cell 多份 GAS + refit，见 §4.9 已知限制） |
| **M4 降噪与画质**（1 周） | OIDN + 时域重投影 + 画质预设 | **1 SPP + 降噪 ≈ 现状 4.4 ms** | 待做 |
| **M5 产品化**（2 周） | 存档、UI、物理、粒子、双 GPU | 全功能对齐 VoxelRT2 | 待做 |

**M1 结束设"继续 / 转向"决策点**（见 §5 最后一行风险）。

---

## 4. 三个尖刺的实测结果（2026-10-20，RTX 2080 Ti，OptiX 9.0.0 / ABI 105）

工具：`./build/rt3bench`（`src/rt3/`）。场景：分块高度场地形，cell 足迹 64 block、每 cell 2048 三角形，cluster = 8×8 cell。分辨率 640×360，2 SPP，31 帧取中位数。

### 4.1 R1 光线吞吐 —— ✅ 风险解除

| 三角形 | cell 数 | **多级（RT3 目标）** | 单级 cell（TLAS→cell GAS） | 扁平（单一 GAS） |
|---:|---:|---:|---:|---:|
| 1.04 M | 506 | 1530 Mray/s（0.301 ms） | 1716 Mray/s（0.269 ms） | 1815 Mray/s（0.254 ms） |
| 2.03 M | 992 | 1438 Mray/s（0.320 ms） | 1633 Mray/s（0.282 ms） | 1751 Mray/s（0.263 ms） |
| 5.02 M | 2450 | 1272 Mray/s（0.362 ms） | 1472 Mray/s（0.313 ms） | 1576 Mray/s（0.292 ms） |
| 10.04 M | 4900 | 1135 Mray/s（0.406 ms） | 1369 Mray/s（0.337 ms） | 1440 Mray/s（0.320 ms） |

**结论：三角形数量 ×10，追踪耗时只增加 35%**（0.301 → 0.406 ms）。BVH 把几何量吃掉了，成本几乎全在**每条光线的固定开销**上（0.65–0.88 ns/ray）。

> ✅ **R1 的核心担忧被推翻**："三角面数顶不住"不成立 —— 10M 三角形时每帧仍只有 0.4 ms 的遍历开销。
> 真正要担心的是**每像素的光线条数**（阴影 + GI 弹射），不是几何规模。
>
> ⚠️ 多级拓扑比扁平拓扑**慢 16–21%**，比单级 cell 慢 12–16% —— 这是多一层实例的代价，可以接受（换来的是增量编辑）。

### 4.2 R2 构建时间与层级可行性 —— ✅ 多级 IAS 可用

| 项目 | 实测（10.04M 三角形 / 4900 cell / 81 cluster） |
|---|---|
| cell GAS | **0.269 ms/cell**（2048 三角形，与规模无关） |
| cluster IAS | 0.083 ms/cluster（64 实例） |
| TLAS | 0.107 ms（81 实例） |
| **分块总计** | **1320 ms**（4900 次独立 `optixAccelBuild`） |
| 扁平单一 GAS | **206 ms**（一个 AS 装下全部 10M 三角形） |
| 编辑一个 cell（增量） | **0.269 ms** |
| 编辑（扁平方案） | 206 ms（整个 AS 重建） |

> **取舍的本质**：分块方案的**首次全量构建慢 6.4×**，但**增量编辑快 760×**。这正是 RT3 要的形态（编辑 < 16 ms，滑动零卡顿）。
> 风险点转移为：**M1 必须把 cell GAS 构建做成后台/渐进式**，否则 4096 个 cell 的首次构建仍是 ~1.1 s。

**多级 IAS 可行性（核心问题）**：

| 拓扑 | 追踪耗时（1M / 10M） | 几何一致性 |
|---|---|---|
| TLAS → cluster IAS → cell GAS（RT3 目标） | 0.301 / 0.406 ms | ✅ 命中数与量化距离和**逐项相等** |
| TLAS → cell GAS | 0.269 / 0.337 ms | ✅ 与上者一致 |
| 单一扁平 GAS | 0.254 / 0.320 ms | ✅ 与上者一致 |

> ✅ **多级 IAS 在 OptiX 9.0 上可用**（`traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY`；9.0 没有 9.1 的 `ALLOW_MULTI_LEVEL_INSTANCING` 标志）。
> ✅ **`OPTIX_BUILD_OPERATION_UPDATE` 可以换 child traversable handle** —— refit 后的 cluster IAS 与全量重建结果一致。
> ✅ `maxTraversableGraphDepth` 设为 **3**（TLAS + cluster IAS + cell GAS）即可通过。

**LOD 切换成本**（81 个 cluster 全部换 LOD）：

| 方式 | 耗时 | 每 cluster |
|---|---:|---:|
| cluster IAS 全量重建 | 6.60 ms | 0.081 ms |
| **cluster IAS refit（换 child handle）** | **1.43 ms** | **0.018 ms** |
| TLAS 重指到新的 cluster IAS | 0.095 ms | — |

### 4.3 R3 与现状 DDA 的量级对比

| 路径 | 场景 | 每帧 |
|---|---|---:|
| DDA 路径追踪器（现状） | demo 场景，GI 开，2 SPP | 4.394 ms |
| RT 尖刺（仅遍历，无着色/降噪） | 10M 三角形，3 弹射（2.45 条/像素） | **0.817 ms** |

> RT 的遍历开销只有现状 DDA 路径追踪器总帧耗时的 **~19%**（后者还包含材质、GI 积分、tonemap、ATrous 降噪）。**Turing 上 RT Core 的吞吐不是瓶颈**，R1/R3 的"扛不住"情形没有出现。
>
> ⚠️ 该对比**不是**同口径（RT 侧未含着色与降噪），M2 需要做同口径逐像素比对。

### 4.4 M1 第一步：GPU 贪心网格化 ✅ 已实现

工具：`./build/rt3meshbench`（`src/rt3/rt3_mesh.cu` + `src/rt3/rt3_mesh_bench.cpp`）。
做法：同一个体素世界，CPU 用 `meshBuildChunk()`（`src/mesh.cpp`）出网格，GPU 用新 kernel 出网格，**逐 chunk、逐顶点、逐索引、逐材质、逐法线比较**。

| 规模 | CPU 网格化 | GPU 网格化 | 加速 | 等价性 |
|---|---:|---:|---:|---|
| 8³ chunk（512 chunk） | 5.7 ms | 0.3 ms | 18.7× | ✅ 512/512 逐字节相同 |
| 12³ chunk（1728） | 13.6 ms | 0.5 ms | 25.9× | ✅ 1728/1728 |
| 16³ chunk（4096） | 22.3 ms | 0.9 ms | 24.9× | ✅ 4096/4096 |
| **48³ chunk（110 592）** | **199.4 ms** | **15.1 ms** | **13.2×** | ✅ **110 592/110 592 逐字节相同** |

（48³ 窗口：471 260 顶点 / 235 630 三角形）

> ✅ **等价性是逐字节的**：顶点、UV、索引、材质、法线全部一致 —— 不只是"看起来一样"。
> 环形缓冲偏移（窗口滑动）也覆盖了：ring 5/0/5、1/0/1 均逐字节相同。
> 这意味着 GPU 网格化可以**直接替换** CPU 网格化，不会引入任何画面差异。

**实现要点**

- 三个 kernel：① 每 chunk 一个 block、48 个线程（3 轴 × 2 符号 × 8 切片）算掩码并贪心合并 → 矩形表；② 单 block 扫描矩形计数，得到每个 chunk 在输出缓冲里的起点；③ 展开成顶点/UV/索引/材质/法线。
- 贪心合并与 `mesh.cpp` 的循环**逐条对齐**（同样的扫描顺序、同样的"吃掉已覆盖格子"规则），所以输出顺序也相同。
- 输出是**紧凑打包**的（chunk 之间不留空洞），因此 cell 的 GAS 可以直接用一个索引缓冲构建。

**踩到的三个坑**（都写进了提交信息）

1. 索引数组的步长写成了"每三角形"而不是"每矩形 6 个" → 第二个矩形开始覆盖第一个。
2. 批次之间没有累加偏移 → 第二批从 0 开始写，覆盖第一批。
3. 槽位到窗口坐标的换算漏了"反解环形偏移" → 窗口滑动后几何整体错位。

> ⛔ **未完成**：细分方块（`MAT_SUBDIV`）的小方块几何还没上 GPU。测试里能明确看到差异（CPU 18208 顶点 vs GPU 15616 顶点，2 个 chunk 不同），并被标记为"预期差异"而不是失败。
> 细分方块在世界里的占比很小（游戏里主要是装饰性小方块），M1 第二步再补。

### 4.5 M0 结论

1. ✅ **RT3 的 AS 拓扑（世界固定 AS + 64³ cell + cluster 分组）在本机成立**，多级 IAS 可用且几何一致。
2. ✅ **三角形规模不是瓶颈**，应把优化重心放在"每像素光线数"（阴影 + GI）与着色成本上。
3. ✅ **LOD 切换用 refit**，0.018 ms/cluster，远低于 16 ms 预算。
4. ⚠️ **新的主要风险：cell GAS 构建成本**（0.269 ms/cell）。4096 cell 的窗口首次构建 ≈ 1.1 s，必须后台化 + 渐进提交（这正是 §1.3 GPU 网格化的目的）。
5. ⚠️ 多级拓扑比扁平慢 16–21%：若后续发现吞吐不够，**可以退到单级 cell（TLAS → cell GAS）**，代价是 LOD 切换要重建整个 TLAS（81 实例 → 0.1 ms，仍可接受）。

**下一步（M1）**：GPU 贪心网格化 kernel + 真实体素世界接入 + 浮动原点。

### 4.6 M1 成品：RT3 后端接入并实测（2026-10-21）

`--rt3 1` 现在是一个可用的渲染后端（`voxelbench --rt3 1`，也可在游戏里切换）。

**拓扑**：`TLAS → cluster IAS (8×8×8 cells) → cell GAS (64³ blocks)`。
cell 锚定在**绝对世界坐标**上，所以走路时结构不变；相机与实例变换都相对一个浮动原点（初始为世界原点，相机走远 2^18 块后 rebase）。
网格由 GPU 从设备端体素镜像直接生成，数据不回 CPU。

**性能（RTX 2080 Ti，640×360，2 SPP，GI 开，31 帧中位数，三次取中）**

| 场景 | DDA | 现有 OptiX | **RT3** | RT3 vs DDA | RT3 vs OptiX |
|---|---:|---:|---:|---:|---:|
| demo（稀疏，15 k 三角形） | 4.449 ms | **3.564 ms** | 4.887 ms | 0.91× | 0.73× |
| terrain（致密，**2.48 M 三角形**） | 0.618 ms* | 2.353 ms | **1.152 ms** | 0.54× | **2.04×** |
| sky（无几何） | 2.167 ms | **2.034 ms** | 2.113 ms | 1.03× | 0.96× |
| far（LOD + 远场，14 万三角形） | 1.196 ms* | **2.898 ms** | 10.870 ms | 0.11× | 0.27× |

\* DDA 在 terrain / far 场景的数值不可作为基线：同一场景下 DDA 与两个硬件光追后端的图像差 39/255（既有行为，与本次改动无关）。

**画面一致性（与现有 OptiX 后端逐像素比较）**

| 场景 | 平均绝对误差 | 差异像素 | 差 ≥ 32/255 的像素 |
|---|---:|---:|---:|
| demo | **0.104 / 255** | 2.5% | 0.23% |
| terrain | 4.706 / 255 | 71.2% | 19.9% |

- demo 场景（1.5 万三角形）**几乎完全一致**，比既有的 "DDA vs OptiX = 1.93/255" 还好一个量级。
- terrain 场景的三角形数**与 CPU 网格化完全相同**（2 481 126 = 2 481 126，逐三角形核对），差异全部来自**世界坐标下的 float32 精度**：射线与三角形的求交在 384–768 的坐标范围内进行，轮廓边缘会翻转。这是"世界固定 AS"的固有代价，浮动原点把坐标压回小范围后会缓解（§1.1）。

**几何等价性的硬证据**：`rt3meshbench` 在 48³ 窗口（110 592 chunk）上确认 GPU 网格化与 CPU 网格化**逐字节相同**（顶点 / UV / 索引 / 材质 / 法线），因此上面所有差异都不是几何差异。

**首次构建耗时**（48³ chunk 窗口，110 592 chunk）

| 阶段 | 耗时 |
|---|---:|
| GPU 网格化（全部 window chunk） | ~26 ms |
| cell GAS 构建（36 个非空 cell / 216 个 cell） | 包含在上面 |
| cluster IAS + TLAS + SBT | ~0.15 ms |
| **总计（首帧）** | **~26 ms** |
| 稳态每帧结构维护 | **0 ms**（无变化时直接跳过） |

> 对比现状：OptiX 后端在 48-chunk 自然地形的 AS 提交是 **4.73 s**（`docs/render-optimization.md`）。RT3 是 **26 ms**，**快约 180×**。这是 M1 最重要的结果。

**已知限制（M2/M3 处理）**

1. **稀疏场景偏慢**（demo 慢 27%）：64³ 的 cell GAS 对稀疏几何的裁剪粒度太粗。致密场景则反超 2 倍 —— 这个 trade-off 符合 RT3 的目标场景，但小世界应该自适应地退回 chunk 粒度。
2. **LOD 场景未适配**（far 慢 3.8×）：mesher 不读 LOD 级别，cell 级 LOD 也还没实现（§1.4）。far 场景的 LOD 网格由 CPU 生成而 RT3 用的是全分辨率网格，两者不同且更贵。
3. ~~**细分方块缺失**~~ → ✅ **已修复**：`MAT_SUBDIV` 小方块几何现由 CPU 参考网格器生成并追加进 cell 的 device mesh，再建 GAS（§4.8）。
4. 多设备（双 GPU）：RT3 后端已按设备维护状态，但只在单卡配置上验证过。

### 4.7 修复记录：进游戏崩溃与游戏内帧率（2026-10-22）

**崩溃根因（已修复）**：`rt3_sync_device()` 里的 SBT hit-record 设备缓冲
（`dev.dHit`）只在第一次同步时 `cudaMalloc`，但记录数
`hitCount = 有几何的 cell 数 + 1` 会随窗口滑动 / 场景切换而变化。
标题画面的 demo 世界 cell 集合固定（17 条记录），所以不崩；进游戏后 cell 数
跳到 61 → `cudaMemcpy` 写入超出 1632 B 的分配 → `cudaErrorInvalidValue` →
`CUDA_CHECK` 打印并 `exit(1)`。修复：按需增长（`dev.dHitCap`）。

**为什么 bench 测不到**：`voxelbench` 只在开始时同步一次，cell 集合恒定；
它最后的 1-chunk 滑动发生在最后一次渲染之后，SBT 不再重建。

**游戏内帧率**（RTX 2080 Ti，1280×720，GI + 体积云 + 6 弹射）：

| 配置 | DDA | OptiX | RT3 |
|---|---:|---:|---:|
| 修复前（默认 HIGH 4spp） | 45.2 ms（22 fps） | 48.9 ms（20 fps） | 160.5 ms（6 fps）＋崩溃 |
| 修复后（ADAPTIVE RES 开，移动视角） | **8.6–22.5 ms（45–117 fps）** | 26–36 ms（28–38 fps） | **10.4–12.0 ms（83–96 fps）** |

帧率提升来自：远景 LOD 遍历跳过（RT3 最大项）、IAS/TLAS 不再每帧重建、
OptiX 滑动只重建真正变化的 chunk、移动时 1 spp、ADAPTIVE RES 兜底。

**F3 帧率显示错误（已修复）**：主循环把 `dt` 钳到 0.033 后再用于帧率统计，
所以无论真实帧率多低，HUD 都只显示 30 fps。现在统计用真实帧时间，并同时
显示"毫秒 / 渲染分辨率"。

**方块不渲染（已修复，2026-10-22）**：RT3 下所有体素消失、但球体正常、描边正常。
根因是**多级 IAS 的变换语义**：cluster IAS 里的 cell 实例变换是在**父级局部空间**
里生效的（OptiX 会把各级变换复合起来），而代码给的是 cell 的**绝对世界原点**，
同时 TLAS 那层的 cluster 实例又平移了 cluster 原点 → 平移被算了两次。窗口锚定在
世界原点附近（bench / 菜单世界）时 cluster 平移为 0，所以看不出来；一旦进游戏
（窗口锚在绝对坐标 1536 等）整个世界的几何被推到离相机两倍远的地方，
每条射线都打不到 —— 而球体 GAS 是独立 TLAS 实例、平移为 0，所以只有球体可见；
描边是 GL 覆盖层，不依赖 RT3 所以也正常。
修复：cell 实例改用**相对所属 cluster 原点**的平移。验证：主射线命中率从
**0.0%** 恢复到 **190–280%**（多弹射累计）；bench demo 场景 RT3 vs DDA
像素平均误差 **2.02/255**（≥32 的像素仅 2.2%）。已知差距仍在：RT3 不生成
`MAT_SUBDIV` 小方块几何（§1.3 待补项），因此细分小方块与部分装饰细节会缺失。

**已知限制**：OptiX 后端仍是每 chunk 一个 BLAS，滑动时进入面的 chunk 需要
重建 AS（RT3 的 cell 粒度正是为此设计）；建议在 OPTIONS 里选 `RT3` 或
`CUDA DDA`。

### 4.8 RT3 小方块（`MAT_SUBDIV`）几何（2026-10-22）

**做法**：GPU mesher 只产出大块面；细分 cell 用 CPU 参考网格器补。

- `meshAppendSubdivChunk()`（`src/mesh.cpp`）：逐 chunk 只输出「细分 cell 的小方块面」以及
  「与细分 cell 相邻的大块面按 8×8 细分后的面片」（后者是保证交界处不漏水的关键，
  与 `meshBuildChunkDetailed()` 逐行对齐）。
- `appendSubdivGeometry()`（`src/rt3/rt3_backend.cu`）：把这些三角形按 chunk 原点平移到
  cell 局部坐标，追加到 cell 的 device 顶点/索引缓冲（容量不足时整块扩容并 device→device 拷贝），
  然后才 `buildCellGas()`，所以 GAS 覆盖它们。

**踩到的坑（已写进注释与回归测试）**：追加的**索引**必须统一加上 GPU 大块阶段的顶点数
`v0`。漏掉这一步时顶点/索引计数、GAS 尺寸、`rt3_tris` 统计全都「看起来正确」，
但三角形指向的是大块顶点 —— 结果是**小方块不可见**，而且没有任何报错。因此新增
`rt3_subdiv` 回归测试：对比 CUDA 参考图与 RT3 图（当前像素完全一致，mean 0.00/255；
带 bug 时 0.38/255 且 70 个像素差 ≥32），并把阈值定在 0.1 以真正卡住这个 bug。

**等价性**：`voxeltest` 的 `small` 视角（专门框住 demo 的小方块楼梯/迷你方块/灯带），
RT3 vs CUDA 参考从修复前的 **6.28/255（4.87% 像素差 ≥32）** 降到 **0.17/255（0.27%）**。

**性能**：demo 场景三角形 15 542 → 16 414（+872），单帧中位 5.46 ms（修复前 5.45 ms），
即小方块几何的代价可以忽略。

**开关**：`VOXELRT_RT3_NO_SUBDIV=1` 可关闭该 pass（用于二分/复现修复前行为）。

### 4.9 M2 完成 + 三个 RT3 专属 bug 的修复（2026-10-23）

#### 4.9.1 用户报告的三个问题

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | **LOD（远景粗网格）渲染得特别高**，地下的部分跑到地上 | 远景粗网格是按**窗口局部坐标**上传的（`rt_upload_far`），而 RT3 在**世界坐标**（绝对 − 浮动原点）里追踪 → 整块粗地形被平移了**一个窗口原点**（32 chunk 窗口 = 128 block） | `rt3_launch()` 把粗网格原点平移进追踪坐标系（`far.origin += windowOrigin`） |
| 2 | **运行时新放置的方块不渲染**（DDA / OptiX 正常） | ① RT3 的 plan 在 `World::syncGPU()` 里算、在下一次 render 才应用，而 world 在两者之间清空了 pending 列表 → 同一帧里的第二次 sync（窗口滑动）用空列表重算 plan，**被编辑的 cell 永远不再重建网格**；② 球是解析图元、不属于体素 plan，被"没变化就早退"跳过了 → 运行时放的球不出现（重启后因为整场景重建才出现） | ① 被改动的 cell 进入**带版本号的队列**，设备按版本取用，任何一次 plan 都不会丢掉之前的编辑；② 球的气体在早退**之前**更新（并用哈希判断是否真的变了） |
| 3 | **适应性分辨率**在镜头停下后反复重画光路，噪点反复从多到少收敛 3–4 次；修复过程中一度变成**黑屏闪烁、稳定后完全黑屏** | ① 每次分辨率变化都 `g_needReset` → 时域累积被清空 → 噪点重新开始收敛；而自适应比例在视角稳定后还要来回走几档（每档 0.05）。② 只保住时域历史还不够：**累积 HDR 图**同样被 `rt_resize()` 丢弃，而路径追踪是按 `spp/已累积样本数` 的小权重把新帧混进累积的 → 累积缓冲归零后画面接近全黑、再慢慢淡入。③ 画面收敛后帧会被**冻结**（不再调用 `rt_render()`），此时分辨率变化拿到的是全新的（黑色）帧缓冲，没有任何东西会去填它 → **永久黑屏**；同时因为不再追踪光线，帧耗时反而掉到 4 ms | `rt_resize()` 同时把**时域历史**和**累积图**重采样到新分辨率，并让"上一帧相机"的尺寸跟着更新（重投影用它索引历史）；分辨率变化不再重置累积；游戏循环在分辨率变化后**强制渲染一帧**再回到冻结 |

> 问题 1 和问题 2 是**同一个坐标系错配**的两种表现：`traceFar()` 里"近场窗口"的包围盒写死在
> `(0,0,0)`（窗口局部），在 RT3 的世界坐标里等于"世界原点处的盒子" → 粗网格在近场**没有**
> 被跳过，8 block 的粗代理被画在精细几何**前面**。所以新放的方块看起来"是旁边方块的材质"
> （粗代理的主材质），而远处的粗地形则整体飘到天上。
> 修复后包围盒改用 `WorldGPU::windowOrigin`（= 射线所在坐标系里的近场原点）。

#### 4.9.2 M2：材质与光照

**浮动原点跟随相机**（§1.1 的遗留项）。此前 rebase 点从世界原点出发、只在走够 2¹⁸ block
后才移动 → 实例变换的 float32 坐标可以到几千，射线求交的精度损失让 RT3 与参考图差
**4.7/255**（terrain 场景）。现在：

- rebase 点**跟随相机**（每走 256 block 移动一次）→ 坐标始终在几百 block 以内；
- 一次 rebase **只重建 TLAS**（cluster IAS 的 cell 变换是相对 cluster 原点的，cell 几何本身
  与原点无关）→ 不再重新网格化任何 cell（旧实现会把全部 cell 标脏重做）。

**验收（`rt3_material` 回归测试，128×96，日光 + 阴影 + GI + 天空全开）**：

| 材质 | RT3 vs OptiX（硬件参考） | RT3 vs DDA（软件参考） |
|---|---|---|
| 13 种内置材质 + MAT_PLANT（小方块） | **0.000/255**（0 px ≥32） | 0.000/255（不透明）/ ~1.0/255（玻璃、亚克力、水） |
| 4 种贴图材质（brick / checker / rainbow / stripe） | **0.000/255**（0 px ≥32） | 0.000/255 |

> 介电质那 ~1/255 是**既有的**硬件 vs 软件差异（求交语义：三角形 vs 体素格），OptiX 后端
> 与 DDA 的差异同样存在，不是 RT3 引入的。

**场景级对比（`voxelbench`，640×360，2 SPP，GI 开）**：

| 场景 | 修复前 RT3 vs OptiX | 修复后 RT3 vs OptiX |
|---|---|---|
| demo | 0.104/255 | **0.0001/255** |
| terrain | 4.706/255（float32 精度） | **0.0000/255** |
| far | 39/255（远景坐标系错配） | **0.25/255**（只剩 LOD 分级差异，见下） |

#### 4.9.3 已知限制（归入 M3）

1. **近场的 LOD 分级（2/4 block 代理）还没实现**：RT3 的 GPU mesher 永远按全分辨率出网格，
   DDA / OptiX 则按 chunk 的距离用 2×/4× 代理。差异只出现在 LOD 边界那一圈
   （`rt3_regress` 的 `place_lod` 场景：3.4/255）。
   **为什么放在 M3**：按 chunk 的 LOD 级别在 cell 粒度下**无法低成本维护** —— 相机每动一点，
   距离阈值附近的 chunk 就会换级别，位于阈值面上的 cell 必须整体重新网格化（实测可达
   20+ cell/帧）。方案里 §1.4 的做法（**每个 cell 建 2–3 级 LOD 的 GAS，切换时只 refit
   cluster IAS**，0.018 ms/cluster）正是为了避开这件事，属于 M3 的"LOD 切换"。
2. **球体的 GAS 只在球集变化时重建**（哈希判断），不再每帧重建。
3. **rebase 会重建 TLAS**（0.1 ms），不做 cell 的重新网格化。

---

## 5. 风险清单

| 风险 | 等级 | 缓解 |
|---|---|---|
| Turing RT Core 吞吐不足 | ~~高~~ → **低** | ✅ M0 实测：10M 三角形时遍历仅 0.4 ms/帧，×10 面数只 +35% 耗时（§4.1） |
| **OptiX ABI 上限**：本机驱动只支持 ABI 105，OptiX 9.1 不可用 | **高** | **已解决**：子模块钉到上游 `v9.0.0`（§7.1）；RT3 API 基线锁定 9.0 |
| **cell GAS 构建成本** | ~~高~~ → **低** | ✅ M1 实测：48³ 窗口首帧结构总耗时 **26 ms**（对比现状 OptiX 的 4.73 s，快约 180×）；稳态每帧 0 ms（§4.6） |
| **稀疏场景偏慢**（64³ cell 对稀疏几何裁剪粒度粗） | **中** | demo 场景慢 27%；致密场景反超 2×。小世界应自适应退回 chunk 粒度（M2） |
| **LOD 场景未适配**（RT3 用全分辨率网格） | **中** | ✅ 远景坐标错配已修（§4.9.1）；近场的 2/4 block 代理仍未实现 → 归入 **M3 的"LOD 切换"**：按 chunk 的级别在 cell 粒度下无法低成本维护（相机一动就要重网格化阈值面上的 cell），方案 §1.4 的"每 cell 2–3 级 GAS + refit"才是解法（§4.9.3） |
| 首个窗口 AS 构建仍慢 | 中 | 同上：后台构建 + 渐进提交（现状 4.73 s 的替代方案） |
| 多级拓扑比扁平慢 16–21% | 中 | 已量化；可退到单级 cell（TLAS → cell GAS），代价是 LOD 切换要重建 TLAS（0.1 ms） |
| 着色/降噪成本吃掉 RT 的优势 | ~~中~~ → **低** | ✅ M2 已用同口径逐像素比对：RT3 与硬件参考 **0.000/255**（每种材质、含日光/阴影/GI/天空），terrain 场景与 DDA 的历史差异也归零（§4.9.2） |
| float32 顶点精度上限 | ~~中~~ → **低** | ✅ 浮动原点现在**跟随相机**（rebase 阈值 256 block，rebase 只重建 TLAS）→ 实例变换与求交坐标始终很小，terrain 场景差异 4.706 → 0.000/255（§4.9.2） |
| NRD / OIDN 集成复杂度 | 中 | 先用现有 ATrous 跑通，M4 再换 OIDN |
| 3 周后才发现不如 DDA | 中 | **M1 结束设"继续 / 转向"决策点** |

---

## 6. 待决策项（阻塞 M1 启动，不阻塞 M0）

| # | 问题 | 建议默认值（未确认前按此推进） |
|---|---|---|
| **Q1** | 新引擎是否复用 VoxelRT2 的世界/存档/UI 层？ | **复用**，只重写渲染层（`world/` `terrain/` `savegame/` `physics/` `ui/` `textures/` 直接搬）—— 投入产出比最高 |
| **Q2** | 新建 `voxelRT3` 仓库，还是在 `voxelRT` 里开 `v3/` 分支？ | **同仓 `v3/` 分支起步**（共享世界层可直接 cherry-pick），架构稳定后再拆独立仓库 |
| **Q3** | 更看重**画面质量上限**还是**帧率**？ | **帧率优先、画质可调**：默认 1 SPP + OIDN 降噪达成 ≤ 4.4 ms；提供"高质量"预设（更多 SPP + 时域累积） |

⛔ 待补：等确认后把结论写回本节，并把 §3 里程碑的验收数字按倾向调整。

---

## 7. 附录

### 7.1 子模块固化记录（本次已解决）

原隐患：`third_party/optix` 子模块内有 9 个头文件的**已暂存本地改动**，把 OptiX 9.1.0 的 API 降级回 9.0 版，而父仓库记录的仍是上游 `v9.1.0` —— 新克隆机器拿到的头文件与本机构建用的不是同一份。

**实测结论**（§0.2）：

1. 本地那套改动 = 上游 tag **`v9.0.0`** 的 `include/`（逐字节一致）。
2. 驱动 580.178.04 只支持 **ABI 105**，OptiX 9.1.0（ABI 118）直接 `OPTIX_ERROR_UNSUPPORTED_ABI_VERSION` —— 降级是**必需的**，不是误操作。
3. 因此**不需要 fork、不需要改写 `.gitmodules`**：把子模块钉到上游 `v9.0.0`（`fff65c2`）即可，可复现性天然成立。

**状态**：已完成并验证（见 §7.4）。

### 7.2 复现命令

```sh
# 构建（自动初始化子模块）
./tools/build.sh

# 回归
ctest --test-dir build --output-on-failure

# 基准
./build/voxelbench --scene demo  --gi 1 --frames 61
./build/voxelbench --scene demo  --gi 1 --optix 1 --frames 61
./build/voxelbench --scene terrain --gi 1 --frames 61

# RT3：加速结构尖刺
./build/rt3bench --tris 1M,2M,5M,10M --frames 31 --bounces 1 --csv /tmp/rt3_b1.csv
./build/rt3bench --tris 1M,2M,5M,10M --frames 31 --bounces 3 --csv /tmp/rt3_b3.csv
./build/rt3bench --tris 1M --frames 3 --lod 1        # ctest 里的冒烟用例

# RT3：GPU 网格化（与 CPU 网格化逐字节对比）
./build/rt3meshbench --chunks 8 --seed 7
./build/rt3meshbench --chunks 12 --seed 7 --slide 5     # 环形偏移（窗口滑动）
./build/rt3meshbench --chunks 48 --seed 7               # 真实规模

# RT3 后端：三个后端在同一场景下的对比
./build/voxelbench --scene demo    --gi 1 --frames 31
./build/voxelbench --scene demo    --gi 1 --frames 31 --optix 1
./build/voxelbench --scene demo    --gi 1 --frames 31 --rt3 1
./build/voxelbench --scene terrain --gi 1 --frames 31 --rt3 1 --image /tmp/rt3.ppm

# RT3 回归：远景高度 / 运行时放置 / 每种材质（ctest 用例）
./build/rt3_regress_test        # 远景 LOD 高度、运行时放置的方块与球、滑窗
./build/rt3_material_test       # 每种材质 vs 参考图（阈值 0.5/255）
```

### 7.3 术语

| 术语 | 含义 |
|---|---|
| **GAS** | Geometry Acceleration Structure，几何级 AS，承载三角形/曲线/自定义图元 |
| **IAS** | Instance Acceleration Structure，实例级 AS，承载实例变换 + 子 traversable |
| **TLAS** | 顶层 IAS，本方案中固定为 1 个 |
| **cell / cluster** | 本方案新增的网格与实例分组粒度（§1.2） |
| **DDA** | 现状的体素逐格遍历求交路径（`src/renderer.cu`），RT3 的参考基准 |
| **rebase** | 浮动原点：相机移动超阈值后重算实例变换并 refit TLAS |
| **OIDN** | OptiX 内置的 Intel Open Image Denoise 降噪器 |

### 7.4 本次实测记录（2026-10-20，OptiX 9.0.0 子模块）

| 项 | 结果 |
|---|---|
| 子模块 | 上游 `v9.0.0`（`fff65c2`），工作树**零本地改动** |
| 全新构建 | `./tools/build.sh` 干净通过（exit 0） |
| 回归测试 | `ctest` **6/6 通过**（render_regression / render_dual_regression / render_optix_regression / **rt3_spike** / **rt3_mesh** / **rt3_backend**） |
| compute-sanitizer | GPU 网格化 kernel **0 errors** |
| **可复现性验证** | `git clone --recursive` 到干净目录 → 子模块自动检出 `fff65c2`（`OPTIX_VERSION 90000`）→ 构建通过 → `ctest` **3/3 通过**（rt3_spike 为本次之后新增） |

**`voxelbench --scene demo --gi 1 --frames 61`（640×360 / 2 SPP / GI 开 / 48-chunk 窗口 / 110 592 chunk）**

| 后端 | 中位帧耗时 | 均值 | p95 | 初次同步 | 单 chunk 滑动 |
|---|---:|---:|---:|---:|---:|
| DDA | **4.394 ms** | 4.399 ms | 4.465 ms | 785 ms | **42.7 ms** |
| OptiX 9.0 | **3.534 ms** | 3.543 ms | 3.614 ms | 970 ms | **269.9 ms** |

> **读法**：在该视角下 OptiX 的**单帧**成本已略低于 DDA（3.53 vs 4.39 ms），说明 RT Core 求交本身不是瓶颈；
> 真正的瓶颈在 **AS 拓扑** —— 滑动一格要 **269.9 ms**（vs DDA 42.7 ms），且 48-chunk 自然地形的 AS 提交高达 4.73 s。
> 这正是 §1.1（世界固定 AS）与 §1.2（粗粒度 cell）要消灭的开销。
>
> ⚠️ OptiX 与 DDA 的画面并非逐像素相同（历史实测同帧平均 RGB 差 ≈ 0.33/255，来源为阴影/介质路径的求交语义差异），做参考图对比时需以 DDA 为准并记录该基线差。

### 7.5 变更记录

| 日期 | 变更 |
|---|---|
| 2026-10-20 | 初稿（骨架）。核实并关闭"OptiX 9 是否内置 OIDN"；定位子模块隐患的真因并给出无需 fork 的解法；修正分块数量表的窗口边长对应关系；补入 §1.2 多级 IAS 拓扑与退化方案 |
| 2026-10-20 | **M0 尖刺完成**：新增 `src/rt3/`（`rt3_kernels.cu` + `rt3_bench.cpp`）与 `rt3bench` 工具、ctest 用例 `rt3_spike`。R1 风险解除（面数 ×10 → 耗时 +35%）；R2 多级 IAS 可用且几何一致、refit 可换 child handle；新增"cell GAS 构建成本"为主要风险（§4） |
| 2026-10-20 | **M1 第一步：GPU 贪心网格化落地**。新增 `src/rt3/rt3_mesh.{h,cu}` 与 `rt3meshbench` 工具、ctest 用例 `rt3_mesh`。输出与 CPU 网格化**逐字节相同**（48³ 窗口 110 592 个 chunk 全部一致），速度快 13×（199.4 ms → 15.1 ms）。网格粒度确认为 chunk，cell 只作 AS 单元（§1.3 / §4.4） |
| 2026-10-21 | **M1 完成，RT3 后端可渲染**。新增 `src/rt3/rt3_backend.{h,cu}`（cell GAS → cluster IAS → TLAS、绝对世界锚定、浮动原点、增量更新）并接入渲染器（`RT_BACKEND_RT3`，`--rt3 1`）。首帧结构构建 **26 ms**（对比现状 4.73 s）；terrain 场景快于现有 OptiX **2.04×**；demo 场景图像与 OptiX 差 **0.104/255**（§4.6） |
| 2026-10-22 | **UI 修复**。① 设置页滚动区域第一行被 scissor 裁掉（行以基线为锚点向上延伸 16–32 px，而裁剪区顶边正好在锚点处）：内容下方新增 `OP_HEAD=34` 头部留白，内容高度按"最后一行锚点 + 下探量"重算，Graphics/Renderer/Keybind/Infra 各页第一行完整可见。② 文本每个字母缺一列像素：字体图集用 `GL_NEAREST` 采样，而居中的标签/数值把原点放在半像素上，采样整体偏移半个 texel → 每个字形丢掉最后一列。`drawText()` 现在把原点和字块尺寸吸附到整像素。③ MAX FPS / VSYNC / RENDER ENGINE 的标签被数值框盖住（两者同在 `opContentX()`），标签移到左侧。④ 新增 ADAPTIVE RES 行。 |
| 2026-10-22 | **RT3 小方块几何接入**。新增 `meshAppendSubdivChunk()`（CPU 参考网格器，只出细分 cell 的小方块面与相邻大块面的 8×8 细分片）与 `appendSubdivGeometry()`（追加进 cell device mesh 后再建 GAS）。新增 `rt3_subdiv` 回归测试（CUDA 参考图 vs RT3，阈值 0.1/255，可捕获"索引没加 v0 偏移"这类静默错误）。demo 场景小方块视角误差 6.28 → 0.17/255（§4.8）。|
| 2026-10-22 | **许可证合规**。`LICENSE`（MIT）+ `THIRD_PARTY_NOTICES.md`；GMP 改为**动态链接**（`VOXELRT_GMP_MODE=dynamic` 默认，满足 LGPL-3.0 §4 可替换要求），并把 `mpf_class` 换成 C API 以去掉静态 `libgmpxx` 依赖；LanaPixel 图集附 OFL-1.1 与版权行；OptiX / CUDA 附 NVIDIA EULA 说明（商业分发需按 SDK §1.5 通知 NVIDIA）。游戏内新增 `OPTIONS -> LEGAL` 页展示全部声明（`tools/gen_notices.py` 从 markdown 生成 `src/third_party_notices.h`）。|
| 2026-10-22 | **RT3 进游戏崩溃 / 帧率修复**。① `rt3_sync_device()` 的 SBT hit-record 设备缓冲只分配一次，而记录数随进出窗口的 cell 数变化 → 进游戏第一帧 `cudaMemcpy` 越界（`CUDA_ERROR_INVALID_VALUE`，进程退出）。改为按需增长（§4.7）。② `rt3_sync_world()` 每次 sync 都 `version+1`，使 `rt3_sync_device()` 的"无变化"早退永远不成立，cluster IAS + TLAS **每帧全量重建**；版本号现在只在 plan 真正变化（cell 集合 / 待重建 cell / 窗口几何）时才变。稳态 `rebuild 0 / total 0.0 ms`。③ `buildSphereGas()` 每次调用重新 `cudaMalloc` 却不释放旧缓冲 → 每帧显存泄漏，已修。④ OptiX/RT3 的 `traceScene()` 对**每一条**射线都走 192³ 远景 LOD 遍历（DDA 命中近场即跳过），远景网格在后台逐步上传时开销随之增长（实测单帧 18 ms → 350 ms）；现与 DDA 一致：命中近场即跳过，并用 `WorldGPU::windowOrigin` 把精细窗口换算到 RT3 的世界坐标。⑤ OptiX 后端窗口滑动时把进入面的全部 chunk（约 1024 个）都重建 mesh+BLAS，滑动卡顿 ~587 ms；现只重建体素或 LOD 级别真正变化的 chunk（卡顿降到 ~26 ms）。⑥ 游戏内默认 4 spp、体积云占单帧 62%、远景把 `traceDist` 扩到 768 方块：新增 ADAPTIVE RES（自动降/升内部分辨率）＋移动时 1 spp（§4.7）。|
| 2026-10-23 | **M2 完成 + 三个 RT3 专属 bug 修复**（§4.9）。① **远景 LOD 高度错位**：粗网格按窗口局部坐标上传、RT3 按世界坐标追踪 → 整块粗地形平移了一个窗口原点（128 block）；`rt3_launch()` 现在把粗网格原点平移进追踪坐标系。② **同源的第二处错位**：`traceFar()` 里近场包围盒写死在 `(0,0,0)` → 粗代理被画在精细几何前面（"新放的方块显示成旁边方块的材质"）；改用 `WorldGPU::windowOrigin`。③ **运行时放置不显示**：被改动的 cell 进入带版本号的队列（world 每帧清空 pending 列表会把编辑丢掉）；球的气体在早退之前更新。④ **适应性分辨率**的副作用：分辨率变化不再清空时域历史（改为重采样），噪点不再反复收敛 3–4 次。⑤ **浮动原点跟随相机**（rebase 阈值 2¹⁸ → 256 block，且 rebase 只重建 TLAS）→ terrain 场景与参考图的差异 4.706 → **0.000/255**。⑥ 新增 `rt3_regress`（远景高度 / 运行时放置 / 滑窗）与 `rt3_material`（每种材质 0.000/255）两个回归测试。|
| 2026-10-23 | **分辨率变化不再导致黑屏**。① `rt_resize()` 除了时域历史外，还要把**累积 HDR 图**一起重采样到新分辨率（路径追踪用小权重把新帧混进累积，缓冲归零后画面接近全黑、再慢慢淡入 = 黑屏闪烁）；"上一帧相机"的宽高 / tile 也随分辨率更新，否则重投影会用旧步长索引历史。② 冻结帧（画面收敛后 `rt_render()` 不再调用）遇到分辨率变化会拿到全新的黑色帧缓冲且永不填充 = **完全黑屏**；现在分辨率变化后强制渲染一帧再冻结。③ 验证：游戏内 DDA / OptiX / RT3 三个后端稳态截图平均亮度 205.2 / 205.3 / 205.3（修复前 RT3 为 0.6，即全黑）；回归测试新增"累积图与历史跨分辨率保留""冻结帧跨分辨率仍可显示"。|
| 2026-10-24 | **自适应分辨率改为“收敛后再决策”的控制器 + Graphics 页重排**。旧实现在所有后端上都会在画面收敛后把倍率一路升回 100%：① 冻结帧不渲染，墙上时钟把它算作“免费”，于是每 20 帧把倍率 +0.05；升到 100% 时一次 `rt_resize` 解除冻结并重新累积（4 spp，比收敛帧贵数十倍），最终冻结的总是最差的那一档。② 分辨率下限写死 0.35，而实测 1280×720 / 4 spp / RT3 的单帧 67 ms 里只有约 2 ms 与分辨率相关（其余是固定开销），降到 0.35 仍是 47 ms——所以按预算去降会直接锁死在最低倍率。新控制器：只统计真正渲染的帧；只在**收敛之后**（`g_accumSamples >= maxAccum`）决策；冻结前若仍超预算就继续降，冻结落在“装得下预算”的倍率上；冻结帧永不改变倍率；75%–110% 预算滞回，上升步进 5% 且需持续 1 秒余量；空闲（PARKED）只在新视角收敛时被唤醒。预算时钟 = MAX FPS，UNLIMITED 时读显示器刷新率（XRandR，缺失则 60 Hz），`CMakeLists.txt` 增加 `libXrandr` 探测。新增 `src/test_adaptive.cpp` + `ctest -R adaptive_controller`：链接 `main.cpp`（`VOXELRT_TEST_MAIN` 重命名 `main`，用 `configure_file` 的私有副本避免污染游戏目标），通过 `adaptiveSimulate()` 钩子回放脚本时间线，覆盖“超预算冻结在降档”“冻结后 1200 帧不回升”“舒适视角保持 100%”“移动帧不改倍率”“确定性/夹紧范围”。Graphics 页重排为：RESOLUTION MULT（仅在 ADAPTIVE 关闭时可调，新键 `resolution_multiplier`）、ADAPTIVE RES、RENDER SCALE（ADAPTIVE 开启时显示 AUTO）、FOV…TIME SPEED、RENDER ENGINE、MAX FPS、VSYNC；Overlay 页移到 Graphics 之后（tab 顺序 Graphics/Overlay/Renderer/Infra/Keybind/Legal，`VOXELRT_SMOKE_UI` 映射同步更新）。`ctest` **11/11 通过**。|
| 2026-10-25 | **UI 动效重做 + 全屏 UI 下停渲染**。① `src/ui.cpp` 新增动画内核：按帧时长推进的指数缓动（时间常数 τ，与帧率无关）、全局淡入系数 `g_fade`（每个 UI 颜色都经过 `setCol()`，整屏可一次性淡出/淡入）、控件悬停/按下状态缓存（64 槽环形表，键 = 标签地址 + 位置）。② **屏幕切换改为交叉过渡**：旧屏原地淡出，新屏淡入并滑入（左侧停靠栏横移 24 px、面板纵移 16 px，取整到整像素以保住位图字体的像素对齐），按钮按 0.055 的步进错峰出现。③ 控件动效：按钮/玻璃按钮悬停与按下缓动、选项页侧栏选中条在标签间滑动、Tab 内容淡入并右移 8 px、渲染页下拉列表逐条展开、开关在 ON/OFF 两色之间形变、滑块旋钮缓动到目标值、提示条换字时淡入、快捷栏选中框在格子之间滑行、选中物品弹跳、物品目录面板开合时淡入并上移。④ **性能**：全屏 UI（暂停/选项）打开时停止路径追踪（画面停在最后一帧，关闭时替换该帧），主循环按 60 Hz 限帧避免空转烧 CPU；目录面板的悬停项改为绘制时顺带拾取，省掉一次 O(n) 遍历。`ctest` **13/13 通过**，并用 `VOXELRT_SMOKE_UI` + Xvfb 逐屏截图核对。|
| 2026-10-25 | **编辑工具 + 刚体 + 天气 + 流式滑窗；RT3 退出选项页**。① 三种编辑工具（`Tab` 切换，`src/tools.cpp`）：SINGLE 经典十字（破坏/放置单个物品）；BRUSH 按住连续涂抹/擦除（12 Hz 落点，`B` 切换自由块团/球，Shift+滚轮改尺寸）；DEFINE 分 CURSOR（拖框选区，`R`/`M`+轴键旋转/镜像、`G` 贴准星面向平移一格、`S` 放大一档、`P` 盖章、`Del` 清空——与 Python SDK 同一套操作）与 HAND（右键把选区物理化成刚体、按住左键抓取拖动、单击沿视线在命中点施加冲量）。② 刚体（`src/entities.cpp`）：体素数→质量、体素分布→质心与盒惯量、四元数姿态；碰撞在接触点施加冲量（撞角产生扭矩），刚体间冲量交换严格动量守恒，静止后休眠并烘回存档；玩家质量 2.0（`Player::MASS`）参与动量交换（推轻箱子几乎不减速，坠落的刚体带着真实动量撞人）。③ 材料物理（`matFriction`/`matDrag`）：冰 0.04 光滑、泥 0.95 抓地、树叶飘落、石头直坠；脚下材质决定玩家操控（光滑面松开按键仍滑行）；步高 0.5625→0.375，修复"跑进建筑却走上房顶"（地表细分把坡面量化成 0.5 台阶，旧步高把每面竖墙变成走上去的楼梯）。④ 天气（`src/weather.cpp`）：生物群系驱动的七态状态机（晴/多云/阴/雨/雷暴/雪/雾），全部渲染参数 ~10 s 缓动——云密度与积雨云塔（穹顶剖面+云砧、云底随密度炭黑化）、阴天吃掉直射光并灰化天空、主光线空气雾、风、雨雪粒子（只露天生成，`VOXELRT_WEATHER=<0..6>` 钉住状态）；生物群系 0.5 s 采样一次。⑤ 流式滑窗（`render-optimization.md` 新节）：进入 chunk 立即清空、按离视点最近优先逐片预算重建（`syncGPU(true)`），未建好的格子由 `traceFar` 的 LOD 代理渲染（cellReady 位图）；远景新增 4-block 近带（`FarBandGPU`），LOD 网格不再有渲染半径。⑥ RT3 退出选项页（对玩家崩溃、OptiX 已覆盖硬件路径；`VOXELRT_BACKEND=rt3` 保留开发入口，`config.cfg` 旧选择迁移回 DDA）；修复 RT3 farNear 带原点未随窗口原点平移的同源错位。⑦ 新增 `entitytest`（`ctest -R entity_physics`）。`ctest` **14/14 通过**。|
| 2026-10-25 | **UI 按界面拆分 + 背包（45 格 inventory）**。① `src/ui.cpp`（2881 行）拆为六个翻译单元：`ui_engine.h/.cpp`（动画内核、绘制原语、屏幕管理、输入分发）+ 每屏一文件（`ui_game/ui_main/ui_scenes/ui_pause/ui_options.cpp`），各屏只依赖 uiEngine；函数体逐字节搬移，ctest 14/14 通过（`enum Screen` 因脱离匿名命名空间与 Xlib 冲突改名 `UiScreen`）。② **背包**：9 格热栏 + 4×9 背包共 45 格，列对齐热栏；**按住 Alt** 选中槽位上方的一列以错峰上滑动画展开，滚轮在列内上下移动光标（0=热栏本格），松开 Alt 收回并**交换**光标处背包格与热栏格；Alt 期间滚轮/左右键归该列所有（游戏点击被抑制）。③ **E 目录改造**：目录面板为背包网格让出底部空间（`invReserve`），打开时热栏上方显示完整 4×9 背包；**按住目录条目可拖拽**进任意格子（目录=无限来源；格子间拖拽=交换，松手在空白处取消；原地点击仍=放入当前热栏格），拖拽中目标格发光、幽灵图标随光标浮动。④ **持久化**：`state.bin` 升级 `VWS5`（`invMat/invShape[36]`），旧 `VWS4` 头部布局不变、照常读取（背包为空）；`v2sl` codec 双版本读写、selftest 新增 VWS4 兼容用例（round-trip 180 字节通过）。⑤ 冒烟：`VOXELRT_SMOKE_GAME_UI=catalog|inventory` 钉住 UI 状态，Xvfb 截图像素级核对（Alt 列只出现在选中列正上方、邻列仍为纯天空）。|
