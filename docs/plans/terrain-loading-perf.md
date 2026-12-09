# 地形 / 区块加载性能：现状、瓶颈与优化计划

调查日期：2026-12-09。分支 `docs/terrain-cave-snow-plan`（与 `main` 同源）。
测试机：i5-12400F（6 物理核 / 12 线程，18 MiB L3），2 × RTX 2080 Ti，CUDA 12.8，PCIe 3.0 x16。

> **测量环境说明**：本机在测量期间有其它构建任务并行运行（load average 4–11）。
> 所有绝对耗时都带有这个噪声；本文以**比值**和**分项占比**为主，绝对值给出区间。
> 复现命令见文末附录。

## 0. TL;DR

三个最大的瓶颈：

1. **chunk 生成完全单线程**（`src/world.cpp:243` `World::ensureChunk` → `terrainGenerateChunk`）。
   一个 32³ 窗口的初次准备要 **1.35 s（窗口顶部对齐地表）～ 4.4 s（窗口底部在地下 16 chunk 的自然地形）**
   纯 CPU 生成；
   窗口滑动时进入窗口的 1024 个 chunk 也要 **56 ms**，而游戏每帧只给 10 ms 预算 →
   **连续 6–14 帧每帧掉 10 ms**，这是 `docs/render-optimization.md` 里说的"帧尖峰"的直接来源。
   实测并行加速比 **4.35×**（6 核，预热线程）。
2. **每次滑窗都要把整块 probe 镜像从 GPU 读回主线程**（`src/world.cpp:796` `rt_read_probes`）。
   默认 32³ 窗口的镜像正好是 256 MiB → 实测 **48.7–58.2 ms 的同步 D2H**，
   和单独测的 "256 MiB pageable D2H = 51.4 ms" 完全吻合。这一段是**纯等待**，
   而且发生在 `prepareWindow()` 里，也就是**主线程**。
3. **GPU 上传量里 84% 是垃圾**。`rt_upload_world`（全量）按窗口尺寸上传：
   `cells` 54 MiB + `subdiv` 216 MiB + `pool` 128 MiB + `meta` 9 MiB ≈ **407 MiB/设备**，
   但实测只有 **0.23%** 的窗口格子真的挂着 sub-grid 槽位，pool 槽位也只用了 18–50%。
   实测全量上传 48³ 窗口 = **76.5 ms**（双设备 814 MiB）。

最该先做的三件事：

| 顺位 | 方案 | 一句话 | 预期收益（32³ 默认窗口） |
| --- | --- | --- | --- |
| 1 | **A. 并行 chunk 生成 + 流式生成搬到工作线程** | 生成是纯函数，直接上线程池 | 初次准备 1.4 s → **0.35 s**；滑动帧尖峰 10 ms → **0 ms** |
| 2 | **B. probe 回读只读"即将离开窗口"的 chunk** | 256 MiB → 8 MiB | 每次滑窗 **-48 ms**（直接消掉一个帧尖峰） |
| 3 | **C. 压缩 subdiv 上传 + 只传已用 pool 槽** | 407 MiB → ~130 MiB | 全量上传 76 ms → **~25 ms** |

---

## 1. 数据来源标注约定

全文每条数字都带来源标记：

- **【旧】** = 来自 `docs/render-optimization.md` 的既有实测（2026-10-11 / 10-25）。
- **【新】** = 本次新测（2026-12-09），命令见附录 A。
- **【推】** = 静态推算（代码路径 + 常量 + 字节数），没有单独计时。

## 2. 现状数据表

### 2.1 窗口准备（初次加载 / `prepareWindow()`）

`voxelbench --scene terrain --window N` + `VOXELRT_WORLD_SYNC_STATS=1`，
读 `world_sync_stats` 那行（埋点定义在 `src/world.cpp:15` `PrepareBreakdown`）。

| 窗口 | chunk 数 | 初次 sync 总计 | prepare | **generate** | build_meta | backend(GPU) | save_load | 单 chunk 生成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16³ | 4 096 | 240.0 ms | 231.4 | **189.1 ms** | 29.4 | 3.1 | 0.11 | 46.2 µs |
| 24³ | 13 824 | 770.7 ms | 738.4 | **609.3 ms** | 83.6 | 9.5 | 0.17 | 44.1 µs |
| 32³（默认） | 32 768 | 1 690–1 795 ms | 1 621–1 726 | **1 346–1 431 ms** | 175–185 | 20.1–21.1 | 0.30–0.46 | 41–46 µs |
| 48³ | 110 592 | 5 537 ms | 5 460 | **4 619 ms** | 542 | 76.5 | 0.81 | 41.8 µs |
| 64³ | 262 144 | 10 685 ms | 10 494 | **8 702 ms** | 1 048 | 189.8 | 1.42 | 33.2 µs |

**generate 占初次准备的 79–85%**，build_meta 占 10–11%，GPU 上传占 1.4–1.8%，存档 I/O **不到 0.03%**。

同一套代码、不同位置（`World::prepareWindow()` 直接计时，**【新】**）：

| 位置（窗口垂直范围固定为 cy -16…15） | 16³ | 32³ | 单 chunk |
| --- | ---: | ---: | ---: |
| 出生点平坦区（`\|x-64\|<240, \|z-90\|<240`，`terrain.cpp:122`） | 327.7 ms | 2 388.7 ms | 72.9 µs |
| 自然地形（山脊，x=1466 z=-1312） | 681.9 ms | **4 405.5 ms** | 134.4 µs |

> 这两行都把窗口压在 `cy -16…15`，**没有一条"必然全空"的带**（`cy ≥ 17` 才免费）。
> `voxelbench --scene terrain` 会把窗口对齐到地表（`winCY = floor((top+12)/8) - 16`），
> 于是 32³ 里有 7 条带落在 `cy ≥ 17` 的免费区，单 chunk 成本降到 **41–46 µs**。
>
> 所以**窗口的垂直位置比水平位置更决定加载时间**：
> 32³ 窗口的初次准备在 **1.35 s（顶部对齐地表）～ 4.4 s（底部埋在地下 16 chunk 的自然地形）** 之间。
> `docs/render-optimization.md` 里"自然地形初次 CPU 窗口准备约 3.61 s"【旧】落在同一区间内
> （该文测的是 48 窗口的离屏压力测试）。
>
> 出生点平坦区**也不是免费的**：那里地表在 Y=0，往下仍然是实心岩层（要跑洞穴噪声），
> 往上 15 条带是空气（见 §2.3）。

### 2.2 窗口滑动（`winCX += 1`，进入 32²=1024 个 chunk）

| 窗口 | 进入 chunk 数 | prepare | generate | build_meta | stream | backend | **单次滑动总计** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16³ | 256 | 8.6 | 10.8 | 1.0 | 12.7 | 1.1 | **23.2 ms** |
| 24³ | 576 | 27.9 | 24.9 | 3.0 | 29.9 | 2.8 | **62.4 ms** |
| 32³ | 1 024 | **48.7–58.2** | 46.0–46.4 | 6.6 | 56.2–56.8 | 4.0–4.2 | **112–122 ms** |
| 48³ | 2 304 | 1.8 | 102.5 | 12.5 | 121.6 | 8.0 | **131.5 ms** |
| 64³ | 4 096 | 3.0 | 135.3 | 17.6 | 165.0 | 13.9 | **185.0 ms** |

两个要点：

- **32³ 的 prepare 突然变成 ~50 ms，48³/64³ 又掉回 2–3 ms。**
  原因：`PROBE_MIRROR_BUDGET = 256 MiB`（`world.cpp:129`），32³ 的 probe 镜像
  `32768 × 512 × 16 B = 268 435 456 B` **正好等于**预算 → 缓存开启；
  48³ 需要 906 MB → 超出预算 → 整个稳定光照缓存被关掉（stderr 会打印
  `world: 110592-chunk window exceeds the probe-cache budget`）。
  32³ 那一档多出来的 ~48 ms 就是 `rebuildWindow()` 里的 `rt_read_probes()`（见 §2.5）。
- 游戏中走的是 `syncGPU(true)`（`main.cpp:4987`），每帧 10 ms 预算
  （`world.cpp:885` `streamWindow(10.f)`），所以 32³ 的一次滑动会被摊到
  **6–14 帧，每帧主线程被吃掉 10 ms**。60 FPS 下 16.7 ms 的帧只剩 6.7 ms 渲染 → 可见卡顿。
  48³/64³ 则是 13–17 帧、每帧 10 ms，外加 prepare 里的 50 ms（32³ 档）。

### 2.3 单 chunk 生成成本（按垂直分层）

**【新】**，把 `src/terrain.cpp` 复制到 `/tmp` 并插入计数器后重编译，
在自然地形（平坦区外）逐 `cy` 采样 16×16 个列：

| chunk-Y | µs/chunk | vnoise2/chunk | vnoise3/chunk | fbm3/chunk | terrainShape/chunk | climateAt/chunk | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ≤ -17 | **0.0** | 0 | 0 | 0 | 0 | 0 | 生成器已有提前返回 |
| -16 | 228.2 | 4 189 | 3 325 | 1 406 | 119.6 | 80.1 | 冷缓存 |
| -15 … -6 | 134–156 | 898 | ~3 350 | ~1 415 | 13.5 | 80.1 | **地下洞穴带，最贵** |
| -5 … -1 | 138–198 | 898 | 2 800–3 350 | 1 165–1 421 | 13.5 | 80.1 | 地下 |
| 0 | 137.7 | 898 | 2 062 | 851 | 13.5 | 80.1 | 地表 |
| 1 … 4 | 80–139 | 898 | 136–1 483 | 48–607 | 13.5 | 80.1 | 地表 + 树 |
| 5 … 16 | **36–47** | 898 | 0 | 0 | 13.5 | 80.1 | **空气层：全白干** |
| ≥ 17 | **0.0** | 0 | 0 | 0 | 0 | 0 | 提前返回 |

读出来的三件事：

1. **地下带（cy -16…-1）是成本大头**：`fbm3` ≈ 1 400 次/chunk = 2 800 次 `vnoise3`
   = 22 736 次 `hashf3`。洞穴是 `fbm3(0.11, 2 oct) + fbm3(0.045, 2 oct)`，
   地层是 `fbm3(0.009, 2 oct)`，**每个实心格子都要重算一遍**。
2. **空气层（cy 5…16）也要 36–47 µs**，但它一个体素都不产出：
   898 次 `vnoise2` 全部花在 `terrainShape`（13.5 次/chunk）+ `climateAt`（**80.1 次/chunk**）上。
   `climateAt` **没有做列级记忆化**（`terrain.cpp:246`），而 `blendedShape` 有（`terrain.cpp:204`）。
3. `blendedShape` 的 4 路组相联记忆表把 196 个列需求压到 13.5 次真实 `terrainShape`，
   已经很有效；**真正的冗余在 `climateAt`**：每 chunk 80 次，其中 62 次是重复计算。

### 2.4 内存

**【新】**，`World::prepareWindow()` 前后读 `/proc/self/status` 的 `VmRSS`：

| 窗口 | RSS 增量 | chunk cache | winLarge | winSubdiv | winMeta | winPool（已分配） | winProbes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32³ | +121.8 MiB | 32 768 × 2 616 B = **81.8 MiB** | 16 MiB | 64 MiB | 2.8 MiB | 128 MiB | 256 MiB |
| 48³ | +371.2 MiB | 110 592 × 2 616 B = **275.9 MiB** | 54 MiB | 216 MiB | 9.3 MiB | 128 MiB | 0（超预算被关） |

- `sizeof(Chunk) = 2616 B`：`cells[512]` + `subdiv[512]`×**4 B** + 两个 vector + 2 个 bool。
  **其中 2 048 B（78%）是 `subdiv` 数组，而它是 chunk 局部的槽位号（0…511）→ int16 就够。**
- `winSubdiv` 是**全局** pool 槽位（0…262 143）→ 必须 int32，216 MiB。
- **实测 48³ 窗口里只有 130 069 / 56 623 104 = 0.2297% 的格子挂着 pool 槽位。**
- pool 槽位实测用量：32³ 用 48 478 / 262 144（18.5%），48³ 用 130 069 / 262 144（49.6%）。
- **`m_cache` 从不淘汰**（`world.cpp` 里只有 `m_cache.clear()` 在 `init()`）：
  玩家每探索一个新 chunk 就永久多占 2 616 B。

### 2.5 GPU 传输

| 路径 | 每次的字节数 | 实测耗时 |
| --- | --- | --- |
| **全量** `rt_upload_world`（`renderer.cu:987`） | 48³：cells 54 + subdiv 216 + pool 128 + meta 9.3 = **407 MiB/设备**，双设备 814 MiB | **76.5 ms**（双设备） |
| **增量** `rt_upload_updates`（`renderer.cu:1063`） | 每 chunk `ChunkUpload` = 4 (slot) + 88 (meta) + 512 (cells) + **2 048 (subdiv)** = **2 652 B**；1 024 chunk → 2.7 MiB/设备 | 4.0–4.2 ms（32³）/ 8.0 ms（48³） |
| **probe 增量** `rt_upload_probes`（`renderer.cu:1099`） | 每 chunk **8 192 B**，且是**每 chunk 一次 `cudaMemcpyAsync`** | 见下 |
| **probe 回读** `rt_read_probes`（`renderer.cu:1144`） | 32³：整块 **256 MiB** D2H + `rt_wait()` | **48.7–58.2 ms** |

独立 CUDA 微基准（**【新】**，`/tmp/ldperf/cuprobe.cu`）：

| 操作 | 耗时 |
| --- | ---: |
| 2 304 次单独的 8 KiB `cudaMemcpyAsync`（现在 probe 上传的做法） | **4.47 ms** |
| 同样 18.9 MiB 一次批量拷贝 | 3.11 ms |
| 100 MiB pageable H2D | 19.1 ms → **5.5 GB/s** |
| **256 MiB pageable D2H** | **51.41 ms** → 5.2 GB/s |
| 256 MiB pinned D2H | 30.85 ms → 8.7 GB/s |

> 256 MiB pageable D2H 的 **51.4 ms** 与 §2.2 里 32³ 滑动多出来的 **~48 ms** 对得上，
> 这就是 `rt_read_probes` 的成本。

### 2.6 存档 I/O

**【新】**，`saves/showcase`（186 个 set 文件、34 MB）：

| 操作 | 实测 |
| --- | ---: |
| `save_set_load_into` 单个 set（263 KB，512 个 chunk 全在） | **1.53 ms** → 摊薄 **3.0 µs/chunk** |
| 16 个 set 连读（6 908 个 chunk 进 cache） | 24.4 ms |
| 一个 32³ 窗口首次要读 64 个 set | **≈ 98 ms**（一次性）→ 占窗口准备的 **~7%** |
| `save_flush`（主线程，重写 2 个 set） | 2.7 ms |

> **结论：存档 set 的 I/O 不是瓶颈。** 一次 set 覆盖 8×8×8 = 512 个 chunk，
> 摊薄后只有 3 µs/chunk，而生成要 40–140 µs/chunk。
> `readSetFile`（`savegame.cpp:183`）用 512 B 的小 `fread`，但 stdio 有缓冲，不是系统调用风暴。

### 2.7 远景 LOD

**【新】**：`terrainLODColumn` = **0.39 µs/列**；默认半径 96 的三条带
（近带 65 536 列 + chunk 带 36 864 列）合计 ≈ **40 ms**，跑在 `std::async` 工作线程上
（`world.cpp:1102` `beginFarLOD`），**不在关键路径上**。

### 2.8 并行加速比（生成本身）

**【新】**，1344 个自然地形 chunk，**预热过工作线程**（见 §4 方案 A 的坑）：

| 线程数 | 1 | 2 | 4 | 6 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 耗时 | 115.7 ms | 52.1 | 33.9 | **26.6（4.35×）** | 22.2（5.2×） |
| **不预热** | 188.6 ms | — | — | — | **145.8（1.29×）** |

> 不预热时并行几乎没有收益，原因见 §4 方案 A：`blendedShape` 的记忆表是
> `thread_local std::unique_ptr<Entry[]>`（`terrain.cpp:215`），每线程 **8 MiB**，
> 首次触碰要付 ~2 000 次缺页。**线程池必须在启动时就把这块内存预触一遍。**

---

## 3. 瓶颈排序

| # | 瓶颈 | 类型 | 量级 | 位置 |
| --- | --- | --- | --- | --- |
| 1 | **chunk 生成单线程**，且流式重建跑在主线程 | CPU 生成 | 32³ 初次 **1.35–4.4 s**；滑动每帧 10 ms 尖峰 | `world.cpp:243` `ensureChunk`、`world.cpp:885` `streamWindow` |
| 2 | **每次滑窗整块 probe 镜像 D2H 回读**（含 `rt_wait()`） | GPU→CPU 同步 | **48–58 ms / 次滑动**（32³ 默认档） | `world.cpp:796` `rt_read_probes`、`renderer.cu:1144` |
| 3 | **上传量 84% 是垃圾**（subdiv 216 MiB + 未用 pool 128 MiB） | GPU 上传 | 全量 407 MiB/设备 → 76.5 ms | `renderer.cu:987` `rt_upload_world` |
| 4 | **probe 增量上传每 chunk 一次 `cudaMemcpyAsync`**，且连全零块也传 | GPU 上传 | 2 304 次调用 = 4.5 ms | `renderer.cu:1099` |
| 5 | **`buildMeta` 的 `dominant()` 每次清零 1 KB 计数数组**（73 次/chunk） | CPU 生成 | 4–7 µs/chunk → 每窗口 175–1 048 ms | `world.cpp:596` `dominant` |
| 6 | **`climateAt` 无列级记忆化**（80 次/chunk，其中 62 次重复） | CPU 生成 | 每 chunk 372 次 `vnoise2` ≈ 2D 噪声总量的 34% | `terrain.cpp:246` |
| 7 | **空气层 chunk（cy 5…16）照常全流程生成** | CPU 生成 | 36–47 µs/chunk 纯浪费 | `terrain.cpp:1045` `generateChunk` |
| 8 | **地下洞穴 3D 噪声逐格重算**（每格 3 次 `fbm3`） | CPU 生成 | 地下带 134–228 µs/chunk | `terrain.cpp:1114` |
| 9 | **`m_cache` 永不淘汰** | 内存 | 48³ 时 276 MiB，且随探索无限增长 | `world.cpp:341` |
| 10 | **`Chunk::subdiv` 用 int32 存 chunk 局部槽位（0…511）** | 内存 | 每块多占 1 024 B | `world.h:61` |
| 11 | 存档 set 读盘 | I/O | 1.53 ms/set，摊薄 3 µs/chunk | `savegame.cpp:183` |
| 12 | 远景 LOD 带宽 | CPU 生成 | 40 ms，异步 | `world.cpp:1102` |

**分类小结**：CPU 生成占初次窗口准备的 79–85%，占一次滑动的 ~45%（`generate` 40% + `build_meta` 6%）；
GPU 上传占初次准备的 1.4–1.8%、滑动的 3–6%；**GPU→CPU 同步回读占滑动的 43%（32³ 档）**；
I/O 可以忽略。

---

## 4. 优化方案

### 方案 A —— 并行 chunk 生成 + 流式生成搬离主线程

**做什么**

1. 新增 `src/terrain_pool.{h,cpp}`：一个固定大小的 worker 池（`N = clamp(hardware_concurrency()-1, 2, 8)`）。
   任务单元 = **生成一个 chunk 的 `Chunk` 内容**，输入 `(cx,cy,cz)`，输出一个填好的 `Chunk`。
   `terrainGenerateChunk` 已经是纯函数（只写 `Chunk`，不碰 `World`），`natMats()` 用的是
   C++11 magic static（只读），`blendedShape` 的记忆表是 `thread_local` 且**按精确坐标打标签**，
   所以结果与线程数、生成顺序**完全无关**。
2. **把 `World::ensureChunk` 拆成两半**：
   - `Chunk* World::ensureChunk(...)` 保留语义，但内部改成：
     先在**主线程**做 cache 查找 / set 文件加载（I/O 仍然是主线程，避免动 `m_cache`），
     再把"生成"这一段 `std::future` 丢给 pool。
   - 更干净的做法：`World` 增加 `ChunkRequest{ cx,cy,cz, std::unique_ptr<Chunk> out }`，
     `rebuildWindowChunk` 改成两段式——`requestChunk(slot)`（入队）+ `applyChunk(slot)`（主线程收结果）。
3. **`streamWindow` 的 10 ms 预算改成"主线程只做收尾"**：
   worker 在后台把 chunk 生成好放进队列，主线程每帧只做
   （a）把完成的 chunk 塞进 `m_cache`、（b）`rebuildWindowChunk` 的打包部分（memcpy + `buildMeta`）、
   （c）增量上传。这样**主线程每帧的额外开销从 10 ms 降到 ~1 ms**。
4. **窗口初次准备**：`prepareWindow()` 先算出所有需要的 chunk 坐标，
   一次性投给 pool（每个 worker 一次拿到一批，避免调度抖动），再按顺序应用。
   注意 `prepareWindow()` 现在**已经在后台线程**跑（`main.cpp:494` 的 `std::async`），
   所以这次改造把"后台但单线程"升级成"后台且多线程"。
5. **预触记忆表**：pool 构造时，每个 worker 先跑一次 dummy chunk 生成，
   把它的 8 MiB `thread_local` 记忆表全部触过一遍（§2.8 的坑）。

**改哪个文件**

- 新增 `src/terrain_pool.h` / `src/terrain_pool.cpp`（约 150 行）。
- 改 `src/world.h`：加 `std::vector<ChunkRequest> m_genQueue;` + pool 成员。
- 改 `src/world.cpp`：`ensureChunk`（:243）、`rebuildWindowChunk`（:726）、
  `rebuildWindow`（:783）、`streamWindow`（:885）、`prepareWindow`（:859）。
- 改 `CMakeLists.txt`：把 `terrain_pool.cpp` 加进 `voxel_core`。
- **不动** `src/terrain.cpp` 的任何生成逻辑（保证画面不变）。

**预期收益**

| 场景 | 现在 | 之后（估） |
| --- | ---: | ---: |
| 32³ 初次准备（顶部对齐地表） | 1.35–1.79 s | **0.35–0.45 s**（4.35×） |
| 32³ 初次准备（自然地形） | 4.4 s | **~1.1 s** |
| 一次滑窗的生成量 | 56 ms（主线程，分 6 帧） | **13 ms 总量，分摊到多帧，主线程 0 ms** |
| 每帧尖峰 | 10 ms | **~1 ms**（只剩打包 + 上传） |

**风险**

- `m_cache` 是 `unordered_map<I64Key, unique_ptr<Chunk>>`，**不是线程安全的**。
  → 铁律：**worker 只产出 `Chunk` 内容，绝不碰 `World`**。所有 cache / 窗口镜像写入留在主线程。
- `prepareWindow()` 现在跑在 `std::async` 的工作线程上，而主线程同时在 `stepLoading()` 里
  调 `g_world.setViewPosition(...)`（`main.cpp:490`）——这是**现存的**竞态。
  改造时顺带把 `prepareWindow` 期间主线程对 World 的写操作挡住（加一个 `m_preparing` 标志）。
- 记忆表 8 MiB/线程 × 8 线程 = 64 MiB 常驻。可以接受，但要在文档里写明。
- 生成顺序变化 → **画面必须完全一样**（见 §6 的哈希校验）。

**验证方法**

- 新增 `tools/bench_terrain.cpp`：同一批 chunk 用 1 线程和 N 线程各生成一遍，
  对**全部 chunk 字节**（`cells` + `subdiv` + `sub`）算 FNV-1a 哈希，两者必须相等；
  同时打印 chunks/s。
- `voxelbench --scene terrain --window 32` 的 `world_sync_stats` 行：`generate_ms` 必须下降约 4×，
  `generated` 计数不变。
- `slideprobe`（`src/test_slide.cpp`）：滑动后的画面必须和"在目标位置重建"一致（逐像素）。
- `voxelregress`：环形打包断言不能变。

---

### 方案 B —— probe 回读只读"即将离开窗口"的 chunk

**做什么**

现在 `rebuildWindow()`（`world.cpp:796`）在每次滑动时把**整个** probe 镜像读回：

```cpp
if(m_probesUploaded && m_probesEnabled)
    rt_read_probes(winProbes.data(), (int)(winProbes.size()/PROBES_PER_CHUNK));
```

但这次滑动真正需要的，只有**马上要离开窗口、并且要写进 `probeCache` 的那些 chunk** 的 probe。
环形位移时这些 slot 是已知的（`oldAX/oldAY/oldAZ` 那段循环已经算出来了）。

改动：

1. `rebuildWindow()` 里先算出**离开集合**（slot 列表 + 对应的绝对 chunk 坐标），
   只对这部分调用新的 `rt_read_probes_slots(dst, chunkCount, slots, n)`。
2. `renderer.cu` 里新增 `rt_read_probes_slots`：只对这些 slot 做一次批量 D2H
   （8 KiB × N 个 slot 打包成一块连续缓冲 → 一次 `cudaMemcpyAsync` + 一次 scatter kernel，
   或者直接 N 次 `cudaMemcpyAsync` 但只针对离开的 slot）。
   32³ 的一次滑动离开 1 024 个 chunk → 8 MiB → **~1.6 ms**（对比现在的 51.4 ms）。
3. **主机端 probe 缓冲改用 `cudaHostAlloc` 固定内存**：D2H 从 51.4 ms → 30.9 ms（pinned 实测）。
   256 MiB 的 pinned 内存是笔账，但可以让"离开集合"路径只用 pinned staging buffer
   （8 MiB 就够），主机镜像保持 pageable。
4. **上传侧对称优化**：`rt_upload_probes` 现在对每个进入的 chunk 传 8 KiB，
   **哪怕这些 probe 全是 0**（刚探索到的地形，cache 里没有缓存值 → 全零）。
   → 在 `rt_upload_probes` 里先在主机侧扫一遍，全零的 slot 直接跳过。
   新地形上这一项的传输量会从 8 MiB/滑动降到 **~0**。
5. **顺手把 `PROBE_MIRROR_BUDGET`（`world.cpp:129`，256 MiB）改成可配置**，
   并把默认值调小（例如 64 MiB → 覆盖到 24³ 窗口）。理由：稳定光照缓存的收益
   远小于它带来的 256 MiB 常驻内存 + 51 ms 滑动尖峰。这个是**取舍**，需要单独确认。

**改哪个文件**：`src/world.cpp`（`rebuildWindow` 的回读点、probeCache 写回）、
`src/renderer.cu`（`rt_read_probes` 附近）、`src/rt_api.h`（新签名）。

**预期收益**

| 场景 | 现在 | 之后 |
| --- | ---: | ---: |
| 32³ 滑动 prepare | 48.7–58.2 ms | **~2 ms** |
| 32³ 滑动总计 | 112–122 ms | **~66 ms** |
| probe 增量上传 | 1 024 × 8 KiB | **~0**（新地形）/ 8 MiB（复用缓存时） |
| 主机常驻 | +256 MiB | 不变（若不动第 5 点） |

**风险**

- 可见 chunk 的**主机** probe 副本会变成"陈旧"的（GPU 侧照常累积）。
  → 需要逐处审计 `winProbes` 的读点：
  `rebuildWindowChunk`（从 `probeCache` 播种，OK）、
  `resetProbes`（清零，OK）、
  `markDirty` / `invalidateLightProbes`（清零，OK）、
  `rt_upload_probes`（把主机副本推给 GPU，**这里要小心**：如果主机副本陈旧，
  把它推回去会**覆盖 GPU 上已经累积好的值**）。
  → **所以上传侧必须改成"只上传 dirty/新的 slot"，不能无条件回推主机副本。**
  这条是本方案最容易出错的地方，必须配一个专门的测试。
- GI 画面会有细微差别（probe 的累积进度不同）→ 用 §6 的 GI 逐像素对比来验收。

**验证方法**

- 新增测试：滑窗 N 次后，比较"GPU 上 probe 的权重和"与"改动前"的差（用 `rt_read_probes` 读回来比）。
- `voxelbench --scene demo --gi 1 --frames 61`：改动前后平均 RGB 差 < 0.5/255。
- `VOXELRT_WORLD_SYNC_STATS=1` 下 32³ 滑动的 `prepare_ms` 必须从 ~50 ms 掉到 < 5 ms。

---

### 方案 C —— 压缩 subdiv 上传 + 只上传已用 pool 槽

**做什么**

现在的上传量（48³ 窗口，每设备）：

| 内容 | 字节 | 实际有用的比例 |
| --- | ---: | --- |
| `winLarge`（cells） | 54 MiB | 100%（这是真正的体素数据） |
| `winSubdiv`（int32/格） | 216 MiB | **0.23%** |
| `winPool`（pool 槽） | 128 MiB | 18–50% |
| `winMeta` | 9.3 MiB | 100% |

三步：

1. **subdiv 改成"稀疏表 + 设备端展开"**。
   主机侧仍然保留 `winSubdiv`（int32，渲染器按格索引），但**上传**时不再传整块：
   - 每个 chunk 只传 `hasSubdiv` 标志 + 一个 `(cellIndex, slot)` 列表
     （48³ 实测平均 **1.18 个格子/chunk** → 每 chunk 约 10 B）。
   - 设备端新增一个 scatter kernel：先把该 chunk 的 512 个 `subdiv` 项置 -1（设备端写，不占 PCIe），
     再把列表里的项写进去。
   - **设备端 `d.subdiv` 的布局不变（还是 int32/格）→ 热路径的 DDA kernel 一行都不用改。**
   - 传输量：216 MiB → **~1.3 MiB**。
2. **pool 只上传已用的槽位**：`rt_upload_world` 现在传 `poolSlots * SUB_CELLS`（128 MiB），
   改成传 `winPoolNum * SUB_CELLS`（48³ 时 65 MiB，32³ 时 24 MiB）。
   注意设备端的 pool 缓冲也要按需增长（`devGrowWorld` 那套）。
3. **增量路径同样受益**：`rt_upload_updates` 的 `ChunkUpload` 从 2 652 B 降到
   512 (cells) + 88 (meta) + ~12 (subdiv 列表) ≈ **612 B/chunk**，4.3× 减少。

**改哪个文件**：`src/renderer.cu`（`rt_upload_world` :987、`rt_upload_updates` :1063、
`scatterChunks` :58）、`src/render_device.cuh`（设备端缓冲描述）、
`src/world.cpp`（提供每个 chunk 的 subdiv 列表；`buildMeta` 已经在遍历这 512 格，
顺手就能收集，**几乎零额外成本**）。

**预期收益**

| 场景 | 现在 | 之后 |
| --- | ---: | ---: |
| 48³ 全量上传（双设备） | 76.5 ms | **~25 ms** |
| 32³ 增量上传（1 024 chunk） | 4.0–4.2 ms | **~2 ms** |
| 每次滑窗的 PCIe 流量 | 2.7 MiB + 8 MiB probe（后者由方案 B 消掉） | **~0.6 MiB** |

**风险**

- 设备端 `subdiv` 的"先清 -1 再写稀疏项"必须和现有语义完全一致：
  现在进入窗口的 chunk 是**整体覆盖**上传的（512 个 int32 全部传），
  稀疏方案必须保证**没传到的格子也是 -1**。清零 kernel 覆盖全部 512 项 → 一致。
- `scatterChunks` 改成两段（清零 + 写稀疏）后，多一个 kernel launch；
  可以合成一个 kernel（同一个 block 里先写 -1 再写列表）。
- 设备端 pool 缓冲"按需增长"意味着显存占用会变，要和 `devGrowWorld` 的失败回退路径对齐。
- **CUDA Compute Sanitizer memcheck 必须 0 error**（`docs/render-optimization.md` 里的既有标准）。

**验证方法**

- `voxelbench --scene demo --golden 1 --image /tmp/a.ppm` 与改动前的 golden 做 **逐字节比较**。
  分块体素（`MAT_SUBDIV`）的场景必须完全一致。
- `voxelregress`：里面就有细分体素的环形打包断言。
- `compute-sanitizer --tool memcheck ./build/voxelbench --scene demo --frames 3`。

---

### 方案 D —— `buildMeta` 的 `dominant()` 清零开销

**做什么**：`world.cpp:596`

```cpp
static uint8_t dominant(const uint8_t* data, int n) {
    int counts[256]{};   // ← 每调用一次清零 1 KB
    ...
}
```

每个 chunk 调用 73 次（1 次 lod8 + 64 次 lod2 + 8 次 lod4），
实测 **26.5 ns/次 → 1.9 µs/chunk 纯 memset**，而 `buildMeta` 整体是 4–7 µs/chunk。
**这就是 buildMeta 的一半。**

改法：只清"真正用到的槽位"。用一个 `uint16_t counts[256]`（不清零）+ 一个
`touched[]` 小列表记录本次用到过的 id，用完只清这几个：

```cpp
uint16_t counts[256];          // 不清零
uint8_t  touched[256]; int nt=0;   // 最多 256 个不同 id
for (...) { uint8_t m=data[i]; if(!m) continue;
           if(!counts[m]) touched[nt++]=m;   // 第一次见到才登记（计数只增不减）
           ... ++counts[m]; }
for(int i=0;i<nt;++i) counts[touched[i]]=0;  // 只清用过的
```

用 `uint16_t` 是因为计数最多 512（一个 chunk 的格子数），int16 够。

**预期收益**：`buildMeta` 4–7 µs/chunk → **2–3 µs/chunk**；
32³ 窗口 175 ms → ~90 ms；64³ 窗口 1 048 ms → ~550 ms。

**风险**：几乎没有。必须保证 `counts` 的溢出不会发生（512 < 65535 ✓），
以及"第一次见到" 的判定正确（`counts[m]==0` 说明没被加过 —— 但如果某个 id 的计数
刚好加到 0 再归零呢？不会：计数只会递增，`m==0` 的空材质本来就跳过）。

**验证方法**：写一个单元测试，用随机 `data` 比对旧 `dominant()` 和新 `dominant()` 的输出（10⁶ 次）。
再加 `voxelregress`（它检查 LOD meta 的语义）。

---

### 方案 E —— `climateAt` 列级记忆化 + 空气层 chunk 提前退出

**做什么（两件事，都是纯 CPU 侧，零风险改动面）**

1. **`climateAt` 加列级记忆化**。
   `climateAt(bx,bz,h)`（`terrain.cpp:246`）现在每 chunk 被调 **80.1 次**，
   其中 62 次是重复列。它内部只做 2 次 `fbm2(3 oct)` = 6 次 `vnoise2`。
   → 照抄 `blendedShape`（`terrain.cpp:204`）那套 4 路组相联 + 精确坐标标签的
   `thread_local` 记忆表（键：`(bx,bz)` + `h`）。
   注意 `h` 参与结果（海拔覆盖 biome），所以键要带上 `h`；
   或者把 `climateAt` 拆成"气候场（只依赖 bx,bz，可缓存）" + "海拔覆盖（在缓存结果上做）"。
   **预期：每 chunk 的 372 次重复 `vnoise2` → ~0。**
2. **空气层 chunk 提前退出**。
   `generateChunk`（`terrain.cpp:1045`）已经算出了 10×10 的 `rs[][]` 形状环，
   里面就有每列的 `h` → `topSolid = floor(h)-1`。
   → 在进入逐列循环前先求 `maxTopSolid`：
   - 若 `c0y > maxTopSolid` 且所有列都不在海平面以下（`SEA_LEVEL`），
     且树的可达范围也不覆盖本 chunk → **本 chunk 全空，直接返回**。
   - 树的部分不能省：树锚点在 `[-TREE_MARGIN, CHUNK+TREE_MARGIN)` 的邻域里，
     树冠可能伸进本 chunk → 树循环要保留（它用 `treeShapeAt`，本来就是懒算的）。
   **预期：空气层（cy 5…16）从 36–47 µs/chunk 降到 ~10 µs/chunk。**

   **注意**：这个提前退出必须和现在的输出**逐格相同**。现在的逻辑里，
   一个全空气 chunk 仍然可能被"水"填满（`SEA_LEVEL > topSolid+1` 的列）、
   或被从邻块伸进来的树填上、或被巨石/植物填上。判据必须把这三种情况都排除掉。

**预期收益**（32³ 窗口，Y 方向 33 个 chunk 带里大约 11 层是空气层）：

| 项 | 现在 | 之后 |
| --- | ---: | ---: |
| 单 chunk 2D 噪声 | 1 096 次 `vnoise2` | ~370 次 |
| 空气层 chunk | 36–47 µs | ~10 µs |
| 32³ 窗口生成 | 1 346–1 431 ms | **~1 050–1 130 ms**（-20%） |

**风险**：地形**必须一模一样**。这是本方案唯一的风险点。
→ 验证：一个"旧生成器 vs 新生成器"的 chunk 内容哈希对比工具，
覆盖多个位置（含海面、含山、含树、含平坦区）。

---

### 方案 F —— chunk cache 淘汰（内存）

**做什么**：`m_cache` 只在 `init()` 里 `clear()`，玩家探索过的每一个 chunk 都永久驻留
（每块 2 616 B）。48³ 窗口本身就 276 MiB，再加上探索过的部分会一直涨。

改法：加一个 LRU 列表，容量 = `2 × 窗口 chunk 数`（32³ → 65 536 块 = 160 MiB）。
淘汰时**只淘汰满足以下全部条件的 chunk**：

- `!c->dirty`（玩家没改过）
- `!c->snapshot`（不是从存档读出来的快照）
- 不在 `touchedSets` 里（还没落盘）
- 不在当前窗口内（否则下一次 `rebuildWindowChunk` 会重新生成）

被淘汰的 chunk 是**纯程序化**的，重新进入窗口时 `terrainGenerateChunk` 会一模一样地重建它
（生成是确定性的），所以画面不受影响，只是多花一次生成时间。

**预期收益**：主机内存从"随探索线性增长"变成"有上界"。48³ 窗口下省 ~110 MiB。

**风险**：如果判定条件写漏了，会**丢掉玩家改动**。
→ 必须有一个测试：改一块 → 触发淘汰 → `save_flush` → 重新读档 → 改动还在。
`voxelregress` 里已经有存档往返的断言，可以扩展。

**风险 2**：淘汰一个"刚好被 `voxelAtSmall` 命中"的 chunk 会导致一次重新生成 → 一次掉帧。
用 LRU + "最近用过的 N 块不淘汰"来缓解。

---

### 方案 G —— 顺手做的小修

- `Chunk::subdiv`（`world.h:61`）存的是 **chunk 局部**槽位（0…511），用 `int16_t` 即可
  → 每块省 1 024 B（48³ 窗口省 108 MiB）。
  注意 `c->subdiv[i]` 的用法要一起改（`world.cpp` 的 `smallAt` / `setSmall` / `setLargeCell` /
  `savegame.cpp` 的 `deserializeChunk` / `world.cpp` 的 `rebuildWindowChunk`）。
- `winSubdiv`（全局 pool 槽位）暂时保持 int32，配合方案 C 的稀疏上传。

---

## 5. 分阶段实施计划

| 阶段 | 内容 | 独立验证指标 | 风险 |
| --- | --- | --- | --- |
| **P0** 基线与工具 | ① 新增 `tools/bench_terrain.cpp`：单 chunk 生成耗时（按 cy 分层）、1 vs N 线程的 chunks/s + 内容哈希、窗口准备/滑动的分项耗时<br>② 在 `VOXELRT_WORLD_SYNC_STATS` 里补上**上传字节数**计数器（full / incremental / probe） | 能复现本文 §2 的所有数字；同一 commit 跑两次差异 < 5% | 无 |
| **P1** 低风险 CPU 优化 | 方案 D（`dominant`）+ 方案 E（`climateAt` 记忆化 + 空气层提前退出） | 32³ 窗口 `generate_ms` -20%；`build_meta_ms` -50%；**生成内容哈希与 P0 完全一致** | 低（E 的提前退出要仔细） |
| **P2** 并行生成 | 方案 A（线程池 + 预触记忆表 + `rebuildWindowChunk` 两段式） | 32³ 初次 `generate_ms` **-70%**（4.35×）；1 线程与 N 线程的**内容哈希一致**；`slideprobe` 逐像素一致 | 中（线程安全 / 现存竞态） |
| **P3** 消除滑动尖峰 | 方案 B（probe 回读只读离开的 chunk + 跳过全零上传） | 32³ 滑动 `prepare_ms` **48 ms → < 5 ms**；滑动总计 **-40%**；GI 逐像素差 < 0.5/255 | 中（probe 上传方向容易搞反） |
| **P4** 上传瘦身 | 方案 C（subdiv 稀疏上传 + 只传已用 pool 槽） | 全量上传字节 **407 → ~130 MiB/设备**；`backend_ms` **-60%**；golden 逐字节一致；memcheck 0 error | 中（设备端 scatter 改动） |
| **P5** 内存 | 方案 F（cache 淘汰）+ 方案 G（`Chunk::subdiv` → int16） | 48³ 窗口 RSS **-150 MiB**；存档往返测试通过 | 中（可能丢改动） |
| **P6** 取舍确认 | 决定 `PROBE_MIRROR_BUDGET` 是否从 256 MiB 调小、是否把默认 `render_distance` 从 32 降到 24 | 给出取舍表，让用户选 | 需要产品决策 |

**每阶段都要跑**：`ctest --test-dir build --output-on-failure`、
`./build/voxelbench --scene demo --gi 1 --frames 61`、
`./build/slideprobe 4`、`./build/voxelregress`、
`compute-sanitizer --tool memcheck ./build/voxelbench --scene demo --frames 3`。

---

## 6. "如何证明变快了、且没改坏"

### 6.1 速度

1. **主指标**：`VOXELRT_WORLD_SYNC_STATS=1` 下的
   `generate_ms` / `build_meta_ms` / `prepare_ms` / `backend_ms` / `total_ms`。
   把 P0 的基线表存进本文档，每次改动后重跑并贴数字。
2. **新工具** `tools/bench_terrain.cpp`：
   - 单 chunk 生成耗时（按 cy 分层，给出表格）
   - 1 / 2 / 4 / 6 线程的 chunks/s + **内容哈希**
   - 窗口准备（`prepareWindow`）与一次滑动的分项耗时
3. **GPU 侧**：在 `world_sync_stats` 里加 `upload_bytes_full` / `upload_bytes_inc` /
   `upload_bytes_probe` 三个计数器（改 `src/renderer.cu` 的三个 upload 函数，
   各加一个全局原子计数器，`rt_upload_stats()` 暴露出来）。
4. **内存**：`/proc/self/status` 的 `VmRSS`（Linux）/ `GetProcessMemoryInfo`（Windows，
   `src/platform.h` 已有）。

### 6.2 没改坏

1. **地形内容逐字节一致**：`tools/bench_terrain.cpp` 里对
   同一批 chunk 的 `cells` + `subdiv` + `sub` 算 FNV-1a，改动前后必须相等。
   采样点要覆盖：出生平坦区、海岸、山脊、树密集区、沙漠。
2. **画面逐字节一致**：`voxelbench --scene demo --golden 1 --image /tmp/x.ppm`
   的 golden PPM 比较（既有标准，见 `docs/render-optimization.md`）。
   GI 关闭时必须**逐字节相同**；GI 开启时允许 < 0.5/255 的平均差（probe 时序会变）。
3. **滑动等价**：`./build/slideprobe 4` —— 滑动后的画面必须与"在目标位置重建"一致（逐像素）。
4. **环形打包一致**：`./build/voxelregress`（含细分体素、跨 X/Y/Z 滑动、存档往返）。
5. **存档往返**：改一块 → `save_flush` → 重新读档 → 改动还在（P5 之后必须仍然成立）。
6. **CUDA 正确性**：`compute-sanitizer --tool memcheck` 跑
   `voxelbench --scene demo --frames 3`，要求 **0 errors**（既有标准）。

---

## 7. 风险与不做的部分

### 7.1 明确**不做**的

| 方案 | 为什么不做 |
| --- | --- |
| **set 文件 mmap / 预读** | 实测摊薄只有 **3.0 µs/chunk**（§2.6），占窗口准备 ~7%。mmap 还要写一套 Windows 路径（`CreateFileMapping`），性价比极低。**先把存档路径的 I/O 从"怀疑"里排除掉就够了。** |
| **把地形生成搬到 GPU** | `hashf2/hashf3` + fBm 是 double 精度、顺序定点求和；GPU 与 CPU 的结果不会逐位相同 → **已存盘的存档地形会变**，v2sl 工具和旧存档全部对不上。风险远大于收益。 |
| **改 chunk 大小（8→16）或改存档格式** | 存档格式一改，旧存档和 `tools/v2sl` 全部作废。为了性能不值得。 |
| **把远景 LOD 带做得更细** | 实测整条带只有 **40 ms** 且在异步线程上（§2.7），不在关键路径。 |
| **把整个世界的地形预生成成缓存文件** | 世界是无限的，磁盘也放不下；而且违背"程序化、按需生成"的设计。 |
| **把 probe 从 float4 压成 4 字节** | 会改变 GI 的收敛行为和画质；收益（省 192 MiB）已经由方案 B 的"只读离开的 chunk"拿到了。 |
| **给存档 set 加压缩（zstd）** | 存档读取不是瓶颈（§2.6），压缩只会把 CPU 时间换成 I/O 时间。 |
| **改 `render_distance` 默认值来"优化"** | 这是产品决策不是优化；要做也在 P6 里跟用户确认，并给出取舍表。 |

### 7.2 有风险、需要在实施时小心的

| 风险 | 说明 | 对策 |
| --- | --- | --- |
| 并行化引入数据竞争 | `m_cache` 是 `unordered_map`，worker 绝不能碰 | worker 只产出 `Chunk` 内容；所有 World 状态写入留在主线程 |
| 现存竞态：`prepareWindow()` 在后台线程跑，主线程同时 `setViewPosition` | `main.cpp:490` vs `main.cpp:494` | 加 `m_preparing` 标志，prepare 期间挡住主线程的 World 写 |
| probe 上传方向搞反 | 主机副本变陈旧后无条件回推会**覆盖 GPU 上已累积的值** | 上传侧改成"只上传 dirty/新 slot"；加专门测试比对 GPU 上的 probe 权重和 |
| `dominant()` 改写引入计数溢出 | 计数最大 512 | 用 `uint16_t`；单元测试 10⁶ 次随机对比 |
| 空气层提前退出改变地形 | 海面 / 树 / 巨石 / 植物四种情况都可能往空气 chunk 里写东西 | 判据必须覆盖四种；用内容哈希对比验收 |
| cache 淘汰丢掉玩家改动 | `dirty` / `snapshot` / `touchedSets` 三个条件漏一个就出事 | 三个条件全查；存档往返测试必须通过 |
| `thread_local` 记忆表 8 MiB/线程 | 8 线程 = 64 MiB 常驻 | 在方案里写明；必要时把桶数从 2¹⁶ 降到 2¹⁴（命中率略降，换 4 MiB） |
| 机器负载影响测量 | 本次测量时 load average 4–11 | 每个数字跑 3 次取区间；对比时用**比值**而不是绝对值 |

---

## 附录 A：复现命令

```sh
cd /home/darkstar/26-the-game/voxelRT2
export PATH=/usr/local/cuda-12.8/bin:$PATH

# §2.1 / §2.2：窗口准备与滑动的分项耗时
for W in 16 24 32 48 64; do
  VOXELRT_WORLD_SYNC_STATS=1 ./build/voxelbench --scene terrain --window $W \
      --frames 2 --spp 1 --gi 0 --gpu 0
done

# §2.3 / §2.8：单 chunk 生成分层成本、并行加速比
#   （把 src/terrain.cpp 复制到 /tmp 并插入计数器 + 预热线程的并行测试）
#   见 §附录 B 的说明；实现放在 tools/bench_terrain.cpp（P0 阶段落地）

# §2.4：内存
#   /proc/self/status 的 VmRSS，World::prepareWindow() 前后各读一次

# §2.5：GPU 传输
#   （a）2304 次 8 KiB cudaMemcpyAsync vs 一次批量拷贝
#   （b）256 MiB pageable / pinned D2H
#   两者都是独立的 CUDA 微基准（/tmp/ldperf/cuprobe.cu, d2h.cu）

# §2.6：存档 I/O
#   save_set_load_into(0,0,0) 计时 + `du -b saves/showcase/set_*.bin`

# §6.2：没改坏
./build/slideprobe 4
./build/voxelregress
./build/voxelbench --scene demo --gi 1 --frames 61 --golden 1 --image /tmp/g.ppm
compute-sanitizer --tool memcheck ./build/voxelbench --scene demo --frames 3
```

## 附录 B：本次调查用的临时工具

全部放在 `/tmp/ldperf/`（**没有进仓库源树**），做法：

- `terrain_counted.cpp`：`src/terrain.cpp` 的副本，插入 `g_n2 / g_n3 / g_fbm2 / g_fbm3 /
  g_shape / g_climate` 六个计数器。
- `stubs.cpp`：`rt_*` 的空实现，让 `world.cpp` / `savegame.cpp` 能在纯 CPU 下链接。
- `probe*.cpp`：分段成本表、并行加速比、内存、存档 I/O 四个探针。
- `cuprobe.cu` / `d2h.cu`：CUDA 传输微基准。

链接方式：`g++ -O3 -I src probe.cpp stubs.cpp build/libvoxel_core.a -lcudart`。
P0 阶段应把这些整理成仓库里的 `tools/bench_terrain.cpp`（见 §5）。

## 附录 C：本文涉及的代码位置速查

| 位置 | 内容 |
| --- | --- |
| `src/world.cpp:15` | `PrepareBreakdown` 埋点结构 |
| `src/world.cpp:129` | `PROBE_MIRROR_BUDGET`（256 MiB） |
| `src/world.cpp:243` | `World::ensureChunk`（cache → set 加载 → 生成，**全同步**） |
| `src/world.cpp:596` | `dominant()`（`int counts[256]{}` 每调用清零 1 KB） |
| `src/world.cpp:726` | `World::rebuildWindowChunk`（进入窗口的每块都走这里） |
| `src/world.cpp:783` | `World::rebuildWindow`（环形位移；:796 是 probe 回读） |
| `src/world.cpp:859` | `World::prepareWindow`（后台线程入口） |
| `src/world.cpp:885` | `World::streamWindow`（**主线程**、每帧 10 ms 预算） |
| `src/world.cpp:1102` | `World::beginFarLOD`（`std::async`，唯一已并行的部分） |
| `src/world.cpp:1220` | `World::syncGPU`（`VOXELRT_WORLD_SYNC_STATS` 埋点输出） |
| `src/terrain.cpp:204` | `blendedShape`（有列级记忆表） |
| `src/terrain.cpp:246` | `climateAt`（**无**记忆化，每 chunk 调 80 次） |
| `src/terrain.cpp:1045` | `generateChunk`（cy ≤ -17 / ≥ 17 已提前返回） |
| `src/savegame.cpp:183` | `readSetFile`（每 chunk 一次 512 B `fread`） |
| `src/renderer.cu:987` | `rt_upload_world`（全量，407 MiB/设备 @48³） |
| `src/renderer.cu:1063` | `rt_upload_updates`（增量，2 652 B/chunk） |
| `src/renderer.cu:1099` | `rt_upload_probes`（每 chunk 一次 8 KiB 拷贝） |
| `src/renderer.cu:1144` | `rt_read_probes`（整块 256 MiB D2H + `rt_wait()`） |
| `src/main.cpp:494` | 加载时的后台 `prepareWindow()` |
| `src/main.cpp:4987` | 游戏主循环的 `syncGPU(true)`（10 ms/帧流式） |
