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
| **能否多级 IAS** | 头文件明确支持"多级 IAS 层次"（`OptixInstance::sbtOffset` 注释），但实例 child 是否可为 IAS **需实测确认** | §4 R2 |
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

⛔ 待补：**多级 IAS 的可行性实测**（见 §4 R2）。若实例 child 必须是 GAS，退化方案：cluster 用**扁平 GAS**（512 个 cell 的三角形合并进一个 GAS），代价是编辑需重建整个 cluster GAS。

### 1.3 网格生成搬到 GPU compute

前提条件已满足：VoxelRT2 已把体素数据放在 GPU 上（`winLarge` / `winSubdiv` / `winPool` 镜像）。

因此不需要"CPU 网格化 → 回传 → 建 AS"这条链路：

1. 一个 compute kernel 读体素缓冲，**贪心合并**同材质共面块（沿用 `mesh.cpp` 的合并规则）。
2. 直接输出三角形到**持久化**的 device buffer（顶点 / 索引 / 材质 / 法线）。
3. `optixAccelComputeMemoryUsage` → `optixAccelBuild` 直接消费该 device buffer，**数据永不落地 CPU**。

> **收益**：这是 4.73 s 里绝大部分耗时的直接消除点。

⛔ 待补：贪心合并的 kernel 实现细节（与 `mesh.cpp` 现有合并规则逐条对齐的等价性证明 + 逐像素回归对比）。

### 1.4 LOD：多套 GAS + 实例替换

- 每个 cell 建 2–3 级 LOD（64³ / 16³ / 4³ block 精度）。
- LOD 切换 = **重建对应 cluster IAS**（cell 级 LOD）或 **重建 TLAS**（cluster 级 LOD）—— 只改实例引用，几何数据不动，目标 ≤ 1–3 ms。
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

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| **M0 尖刺**（3 天） | 单三角形 + 相机光线 + OptiX 跑通；测 Turing RT Core 光线吞吐 | 得出"每三角形成本"曲线 → 决定 LOD 阈值（R1/R3 同期做） |
| **M1 网格管线**（1 周） | GPU 贪心网格化 + cell GAS + TLAS + 浮动原点；小世界漫游 | 三角面数与 AS 构建时间达标（**< 200 ms/窗口**）；多级 IAS 可行性结论（R2） |
| **M2 材质与光照**（1 周） | 材质表、阴影、天空、昼夜、GI | 与 DDA 参考图误差 **< 0.5/255** |
| **M3 世界流式**（1.5 周） | 窗口流式、增量 cell 更新、LOD 切换、编辑回写 | 滑动零卡顿；编辑 **< 16 ms** |
| **M4 降噪与画质**（1 周） | OIDN + 时域重投影 + 画质预设 | **1 SPP + 降噪 ≈ 现状 4.4 ms** |
| **M5 产品化**（2 周） | 存档、UI、物理、粒子、双 GPU | 全功能对齐 VoxelRT2 |

**M1 结束设"继续 / 转向"决策点**（见 §5 最后一行风险）。

---

## 4. 必须先做的三个尖刺（风险前置）

### R1 光线吞吐 ⛔ 最高优先

- 2080 Ti 上 1M / 5M / 10M 三角形的 traversal 成本。
- **若三角面数顶不住，整个方案要重新设计**（→ 走混合路线）。
- 交付物：`rt3bench --spike throughput` 的曲线 CSV + 结论备忘。

### R2 BLAS 构建时间与层级可行性

- 对比 **cell GAS（64³）** 与 **cluster GAS（512³）** 两种粒度的构建耗时。
- **附带验证**：多级 IAS（TLAS → cluster IAS → cell GAS）是否被 OptiX 9.0 接受；实例 child 为 IAS 时 `maxTraversableGraphDepth` 需要设到多少；cell GAS 更换后 cluster IAS 能否用 `OPTIX_BUILD_OPERATION_UPDATE` refit 而非重建。
- 若多级 IAS 不可行 → 退回扁平 cluster GAS，并接受"编辑需重建 cluster"的代价。

### R3 混合路线判定

- 近场 DDA + 远场网格 RT 的混合方案，量化近/远场分界点。
- Turing 上这可能是**最优解**：近场 DDA 精确且快，远场用 RT Core 摊掉 LOD 成本。

> **倾向**：M0 阶段就把 R1 / R3 一起测。
> **如果 Turing 的 RT Core 扛不住，就不要重写引擎，而是把 VoxelRT2 的 OptiX 后端做细（保留 DDA 主路径）** —— 那样投入产出比高得多。

---

## 5. 风险清单

| 风险 | 等级 | 缓解 |
|---|---|---|
| Turing RT Core 吞吐不足 | **高** | R1 尖刺前置；混合路线（R3）兜底 |
| **OptiX ABI 上限**：本机驱动只支持 ABI 105，OptiX 9.1 不可用 | **高** | **已解决**：子模块钉到上游 `v9.0.0`（§7.1）；RT3 API 基线锁定 9.0 |
| 首个窗口 AS 构建仍慢 | 中 | GPU 网格化 + 后台构建 + 渐进提交 |
| 多级 IAS 不可行 → 编辑需重建 cluster | 中 | R2 实测；退化方案已写明（§1.2） |
| float32 顶点精度上限 | 中 | 浮动原点 + 定期 rebase（§1.1） |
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

# RT3（未来）
./build/rt3bench --spike throughput --tris 1M,5M,10M
./build/rt3regress --dda-compare --tol 0.5/255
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
| 回归测试 | `ctest` **3/3 通过**（render_regression / render_dual_regression / render_optix_regression） |
| **可复现性验证** | `git clone --recursive` 到干净目录 → 子模块自动检出 `fff65c2`（`OPTIX_VERSION 90000`）→ 构建通过 → `ctest` **3/3 通过** |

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
