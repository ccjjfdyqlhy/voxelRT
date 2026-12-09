# 洞穴细节生成：钟乳石 / 洞穴生态 / 分辨率提升

分支 `docs/terrain-cave-snow-plan`。状态：**设计文档，未实现**。

本文的每个数字都来自本仓库（commit `33cba46`）的代码或本机实测。实测方法写在
每节末尾的「怎么测的」里，可以照着复现。

术语约定（沿用仓库既有定义，不要另起一套）：

| 词 | 含义 | 尺寸 | 常量 |
|---|---|---|---|
| 大块 (large block) | 地形的基本单位 | 1.0 | `CHUNK_CELLS = 512` / chunk |
| **中块 (medium block)** | 0.5 单位的方块，= 4×4×4 个小块 | 0.5 | `refineSurfaceCell` 用的粒度 |
| 小块 (small block) | 细分网格里的最小单位 | 0.125 | `SUB_SCALE = 8` |
| sub-grid | 一个大块被细分后的 8×8×8 小块网格 | 512 B | `SUB_CELLS = 512` |

所以「分辨率从大块提高到中块」= 把目前只用在**地表穿越块**上的 0.5 中块细化，推广到
**洞穴壁面**；中块不是第三种粒度，它就是 sub-grid 里对齐的 4×4×4 组。

---

## 0. 摘要

**三个子题的结论：**

1. **钟乳石/石笋** → 落在**已有的 sub-grid（`MAT_SUBDIV`）里**，不新增数据结构。渲染
   DDA、CPU 网格、玩家碰撞、拾取、流体、存档这 6 条路径已经全部认识这一层；新增
   "装饰层"要再写 6 条。几何是「噪声场驱动的锥体 + 重力方向」，锚点用绝对整数坐标
   的 hash 决定，跨 chunk 用**垂直 margin**（不是水平 margin）重新推导，因此不需要额
   外的高度场计算。
2. **洞穴生态** → 需要 6 个新材质，而**自然系 246..255 已经满了**，可用 id 只剩
   `15` 与 `239..245`（其中 15/239 让给雪，本文用 **240..245** 六个）。
   生态贴在**小块**上（跟着中块级的洞壁走，否则洞壁一细化苔藓就穿模），
   发光生物走 `kind = emissive`，会触发光照探针失效。
3. **分辨率提升** → 实测：把一个洞穴 chunk 的**全部洞壁格**（约 50 格）细分，生成耗时
   `0.15 → 0.21 ms/chunk`（+40%），**存档体积 23–29 KiB/chunk = 现在的 46–59 倍**，
   一次 64³ set 从 256 KB 涨到 12.8 MB。**GPU 侧不是瓶颈**（40 万条光线的 DDA 基准，
   0% vs 100% 细分在噪声内）。真正的约束是 **sub-grid 池的容量**（默认 262144 槽 =
   128 MB/份）。

**因此总方案 = 渐进式 + 派生层：**

- 洞穴细节**不落盘**。它是「普通 chunk（大块地形）+ 派生细节层」两层，细节层是普通
  chunk 的**纯函数**，只在玩家附近的 chunk 上计算，存档格式（`VXS2`）、journal、
  `v2sl` **全部不动**。
- 启用范围由**池预算反推**：默认 `subdiv_pool_slots = 262144`，实测已经被地表中块
  细化用掉 18.5%（48 478 槽），每 detail chunk 约 60 个细分格 → 余量够覆盖 3561 个
  chunk ≈ 15³ → **细节半径 7 chunk = 56 block**。
- 玩家在洞里的编辑粒度暂时是 **1.0 大块**（这是已知的功能缺口，见 §4 风险 R6）。

**最大的技术风险**：不是性能，是**「派生层 + 玩家编辑」的交互**——玩家在洞里挖掉一个
大块后，细节层必须重新长回去的部分正好是「被挖掉的那一格」，这要求细节层是普通 chunk
的**纯函数**而不是「第一次生成时的快照」。这个性质一旦破坏（细节被缓存下来、编辑后
不重算），就会出现「挖掉的洞自己长回来」的鬼故事，而且**不会被任何现有测试抓到**。
→ 已按 lead 要求把它变成**三条可执行验收**（`cave_probe --edit-recheck` /
「入口 × 断言」表 / `--plain-materials` 恒为 0），见 §3 的 M1 小节。

---

## 1. 现状

### 1.1 洞穴是怎么挖的

全在 `src/terrain.cpp` 的 `generateChunk()`（1044–1256）里，**纯大块分辨率**：

```cpp
// terrain.cpp:1107-1110  近地表：3D noise 挖出 overhang / 空腔 / 碎石凸起
float carve = (vnoise3(ax*0.045+3.7, ay*0.045+1.3, az*0.045+5.9) - 0.5f) * 3.5f;
if (ay > topSolid + carve) solid = false;

// terrain.cpp:1112-1122  地下：cheese caves + 大型 cavern
if (solid && ay < topSolid - 4) {
    float cave  = fbm3(ax*0.11+13.7, ay*0.11+7.1,  az*0.11+3.3,  2);
    float cave2 = fbm3(ax*0.045+19.1,ay*0.045+11.7,az*0.045+23.9, 2);
    if (cave > 0.62f || (cave2 > 0.72f && ay < topSolid - 8)) solid = false;
}
```

要点：

- 洞穴判定是**逐大块**的：噪声在整数格点 `(ax, ay, az)` 上采样（`ax` 就是格点坐标，
  不是格心），所以**大块 (n,m,k) 的材质 = 场在角点 (n,m,k) 的值**。这一点后面很关键。
- `topSolid` 是该列最高的实心块 Y，由高度场 `blendedShape()` 决定（`terrain.cpp:204`，
  带 thread_local 的 4 路 memo）。
- 洞穴只在 `ay < topSolid - 4` 生效，也就是**地表下 4 块以内不挖洞**（避免地表破洞）。
- **洞穴完全不碰 `MAT_SUBDIV`**：整个 `terrain.cpp` 里只有三处写 `MAT_SUBDIV`：
  `refineSurfaceCell`（地表中块细化，440）、`plantTuft`（草丛，463）、`writeLeafClump`
  （树叶簇，642）。

噪声原语（`terrain.cpp:12-117`）：`ihash2/ihash3`（64-bit 整数格点 hash）、`hashf2/hashf3`
（取高 24 bit → `[0,1)`）、`vnoise2/vnoise3`（value noise，smoothstep 插值）、
`fbm2/fbm3`（倍频）、`ridged2`（山脊）。**全部是纯函数，输入是整数格点坐标，没有
随机数状态，没有 seed**——整个世界没有 seed 这件事，后面的确定性保证都建立在它上面。

### 1.2 `MAT_SUBDIV` / 中块机制

`src/world.h:59-73`：

```cpp
struct Chunk {
    uint8_t              cells[CHUNK_CELLS];   // 材质，或 MAT_SUBDIV
    int32_t              subdiv[CHUNK_CELLS];  // chunk 内的 sub 槽位号，或 -1
    std::vector<uint8_t> sub;                  // N * SUB_CELLS 字节
    std::vector<int32_t> subFree;
    ...
};
```

- `Chunk::allocSlot()`（`world.cpp:37`）从 `sub` 池里分配一个 512 B 的槽位并清零；
  `freeSlot()` 回收。**sub-grid 活在 chunk 本地的池里，所以一个 chunk 序列化后是自包含
  的**（`savegame.cpp:143-150` 的注释就是这么写的）。
- `Chunk::smallAt()`（`world.cpp:52`）：`cells[ci] != MAT_SUBDIV` 直接返回大块材质；
  否则按 `(slz&7, sly&7, slx&7)` 索引进 sub 网格。
- `Chunk::setSmall()`（`world.cpp:62`）：**只能往 `MAT_EMPTY` 的大块里写小块**；写空
  且整个 sub 网格空了就自动回退成 `MAT_EMPTY` 并回收槽位。

**中块就是 sub-grid 里对齐的 4×4×4 组。** `world.cpp:614` 的 `mediumMask()` 把一个
sub-grid 的 8 个对齐 4×4×4 组的占用压成 1 字节（bit `(mz*2+my)*2+mx`），随 sub-grid
一起上传 GPU（`winSubMask`），渲染器用它**一次边界测试跳过整组空的中块**。

现存的「中块级」用法只有 `refineSurfaceCell()`（`terrain.cpp:419-451`）：把地表穿越块
按 2×2 象限切成 4 层 0.5 的中块，每象限的高度由周围 4 列高度的**双线性插值**决定，
因此相邻大块的边界是 C0 连续的（不裂缝）。这是「中块分辨率」的唯一现成范例。

`refineSurfaceCell` 的启用条件（`terrain.cpp:1141-1148`）值得抄下来：

```cpp
if (flat < 0.5f && topSolid >= SEA_LEVEL - 1 &&
    topSolid >= c0y && topSolid < c0y + CHUNK && topSolid <= GEN_MAX_Y) {
    float carveS = (vnoise3(ax*0.045+3.7, topSolid*0.045+1.3, az*0.045+5.9) - 0.5f) * 3.5f;
    if (carveS >= 0.f && carveS < 1.f) { ... }
}
```

`carveS ∈ [0,1)` 恰好等价于「地表那一块没被近地表 carve 掉、且它上面那一块被挖掉了」
——即 carve 带里的凹坑。注释里那句 **"ground under the sea stays sealed (the fluid
fills only plain empty cells, and a subdivided cell must not trap air pockets)"** 是
本任务最重要的硬约束，见 §1.7。

### 1.3 实测基线

用 `build/libvoxel_core.a` 链一个探针程序直接调 `terrainGenerateChunk()` 统计
（方法见文末「怎么测的」）：

**A. subdiv 的真实使用率**

| 场景 | 采样 | subdiv 大块数 | 占比 |
|---|---|---:|---:|
| 随机地表 chunk（800 个，6000×6000 范围） | 生成器 | 6416 | **8.0 格/chunk**（0.5% 的 512 格） |
| ↳ 其中「地表中块细化」贡献 | | 4335 | 5.4 格/chunk，26% 的 chunk 有 |
| ↳ 其中「草丛」贡献 | | 2081 | 2.6 格/chunk，31% 的 chunk 有 |
| 地下 chunk（cy = -2..-14） | 生成器 | **0** | 洞穴完全没用到 subdiv |
| 真实存档 `saves/showcase`（186 个 set 文件） | 存档 | **15** | 67672 个 chunk 里 15 格 |
| 真实存档 `saves/_smoke` | 存档 | **15** | 同上 |
| 真实存档 `saves/_enttest`（实体测试场景） | 存档 | 15605 | 637 个 chunk，4.8% 的格；set 文件 8.3 MB |

**结论：今天的 subdiv 几乎只存在于地表，地下是零。** 而存档里那 15 格几乎全是编辑产生
的（`MAT_GOLD` 等），不是地形产生的——因为被存下来的 chunk 绝大多数是地下深 chunk。

**B. 洞穴的形状统计**（32 个 chunk 一层，X=400 附近）

| chunk 层 (cy) | 空气占比 | 洞壁格（实心且贴空气） | 洞顶格（下方是空气） | 洞底格（上方是空气） |
|---|---:|---:|---:|---:|
| -2 | 8.7% | 90.3 | 44.3 | 44.3 |
| -4 | 22.0% | 44.8 | 8.2 | 10.4 |
| -6 | 27.3% | 51.9 | 16.8 | 9.7 |
| -8 | 19.5% | 52.1 | 19.0 | 10.8 |
| -10 | 29.9% | 59.6 | 25.7 | 12.7 |
| -12 | 22.3% | 49.2 | 9.4 | 12.2 |
| -14 | 23.3% | 40.8 | 8.2 | 12.6 |

**平均：每个洞穴 chunk 约 50 个洞壁格、15 个洞顶格、11 个洞底格。**

**C. 生成耗时**（单线程，`-O2`）

| 场景 | ms/chunk |
|---|---:|
| 地表 chunk（含高度场 + 树） | 0.117 – 0.148 |
| 洞穴 chunk（含 fbm3 挖洞） | 0.142 – 0.203 |
| 洞穴 chunk + 全部洞壁格细分 | **0.188 – 0.227（+30~40%）** |

> 与 [`docs/plans/terrain-loading-perf.md`](terrain-loading-perf.md) §2.3 的独立测量
> 一致：那边按垂直层拆开测，**地下洞穴带 134–156 µs/chunk、地表 137.7 µs/chunk、
> 空气层 36–47 µs/chunk**（空气层一个体素都不产出，全花在 `climateAt` 上）。
> 那边报的「窗口平均 41–46 µs/chunk」是**整个 32³ 窗口的平均**（含大量空气层和
> 提前返回的 chunk），和这里的「单个地表/洞穴 chunk」不是同一个量。
> 洞穴之所以贵：`fbm3(0.11, 2 oct) + fbm3(0.045, 2 oct) + 地层 fbm3(0.009, 2 oct)`
> **每个实心格子都要重算一遍**（≈ 1400 次 fbm3/chunk ≈ 22 736 次 hashf3）。

**D. 内存 / 存档**

| 方案 | 细分格/chunk | 池内存/chunk | 存档/chunk | 相对现在 |
|---|---:|---:|---:|---:|
| 现在（纯大块） | 0 | 0 B | 512 B | 1× |
| 地表中块细化（实测均值） | 8 | 4 KB | 4.5 KB | 9× |
| 洞穴洞壁全部细分 | 50 | 25.6 KB | 26.1 KB | **51×** |
| 整个 chunk 细分 | 512 | 256 KB | 256 KB | **501×** |

一个 set = 512 个 chunk（64³ 大块）：现在 256 KB，洞壁全细分 **13.1 MB**。
`showcase` 场景有 186 个 set → 现在 47 MB，全细分 **2.4 GB**。存档体积是硬约束。

**E. 渲染侧（这是好消息）**

用 `rt_debug_trace()` 做 DDA 微基准：洞区 16³ chunk，光线原点放在真实洞腔里，40 万条
均匀方向随机光线，GPU 1（空闲）：

| 洞壁格细分比例 | 细分格数 | trace 中位耗时 |
|---:|---:|---:|
| 0% | 0 | 6.42 / 6.23 ms |
| 50% | 5974 | 6.27 / 6.14 ms |
| 100% | 12064 | 6.09 / 6.14 ms |

**差异在噪声内（< 2%）。** 原因：
`traceSubCell`（`render_device.cuh:99-189`）只对**真正打到**细分格的射线生效；
空的中块组被 `mediumMask` 一次边界测试跳过（`render_device.cuh:123`）；
sub-grid 只有 512 B，缓存友好。

→ **渲染不是瓶颈，内存/存档/生成时间才是。**

### 1.4 渲染端怎么消化 sub-grid

- `render_device.cuh:326-340`：`traceVoxelsT` 遇到 `MAT_SUBDIV` 就取 `w.subdivIdx[idx]`
  拿到池槽位，调 `traceSubCell`（最多 40 次小块步进，用 `mediumMask` 跳空组）。
- `render_device.cuh:94-97` 的注释明确：`mediumMask` 是「每槽 1 字节的 4×4×4 中块组占用
  掩码」，专门给空气路径用；介质路径（`kMedium`）下这个跳过被编译掉，因为空槽本身是
  出射界面。
- `world.cpp:735-748`（`rebuildWindowChunk`）：把 cache chunk 的 sub-grid **memcpy** 进
  窗口池 `winPool`，同时算 `winSubMask[pool] = mediumMask(src)`。
  **池耗尽时的回退是 `dstCells[i] = lodSubMaterial(src)`——那一格变成一整块实心材料，
  装饰物凭空消失、洞壁长出一块砖。** 这是必须防的失败模式。
- `mesh.cpp:120-145` / `mesh.cpp:209-237`（`meshSmallGrid`）：RT3 后端也吃 sub-grid，
  大块面与小块的接缝会被切成 8×8 小面片保证水密。
- LOD：`buildMeta`（`world.cpp:628`）用 `lodSubMaterial` 把细分格折叠成 dominant 材质，
  LOD ≥ 2 的 chunk 只画 meta 代理 → **细节在远景天然消失，这是我们要的**。

### 1.5 存档格式

`savegame.cpp:143-150` 的 set 文件布局：

```
u32 magic 'VXS2'; i64 sx,sy,sz; u8 present[64];
每个 present 的 chunk:  512 B 大块材质 + 每个 MAT_SUBDIV 格跟 512 B sub 数据
i32 sphereCount; sphereCount * (f64,f64,f64,f32,i32)
[u32 'FLD1' + 512 B 远景代理表]     <- 可选尾段
```

- `serializeChunk`（`savegame.cpp:113`）/ `deserializeChunk`（`127`）：**sub-grid 是
  chunk 自包含的**，序列化时按 cell 顺序追加。
- `blobProxy`（`savegame.cpp:164`）：远景代理把 `MAT_SUBDIV` 折叠成 dominant 材质，
  稀疏植物格算空。
- journal 记录类型（`savegame.cpp:27-29`）：`REC_LARGE(0)` / `REC_SMALL(1)` /
  `REC_SPHERE_ADD/DEL` / `REC_MEDIUM(4)`（对齐的 4×4×4 中块组）/ `REC_WATER_SOURCE`。
  **中块粒度的编辑记录已经存在**（`save_journal_medium`）。
- `World::ensureChunk`（`world.cpp:243-283`）：**chunk 一旦被生成就 `touchedSets.insert`，
  下次 flush 会被写进 set 文件**。所以「生成器多写的东西 = 存档多写的东西」。

### 1.6 材质 id 空间：只剩 8 个空位

`core_types.h:106-113` + `materials.h:14-20`：

**最终分配（lead 已拍板）：**

| 区间 | 用途 | 状态 |
|---|---|---|
| 1..14 | 内建 | **满**（`MAT_COUNT = 15`） |
| **15** | 雪 `SnowLayer` | 已分配（雪方案） |
| 16..219 | 用户纹理材质 | 保留（`textures/*.ppm` 按文件名排序从 16 往上分配） |
| **220..229** | **内建扩展区 v2（10 个，共享池）** | **空**（要用先和雪系协调） |
| 230..238 | 树系 | **满**（Wood..Cactus） |
| **239** | 雪 `WetSnow` | 已分配（雪方案） |
| **240..245** | **洞穴系（本文，6 个）** | **空 → 本文占用** |
| 246..255 | 自然系 v1 | **满员**（Gravel..Permafrost），**物理上无法扩容** |

> **材质 id 是单字节，255 是 uint8 天花板** → 「再多加几个 id」不是可选项。
> 唯一的扩容路径是从纹理区里切一块出来（见下面的 220..229）。

**为什么是 220..229 而不是别的段**：用户纹理按**文件名排序**从 16 往上分配
（`textures.cpp:102` 的 `std::sort`，`tex_mat(i) = MAT_TEX_BASE + i`，
`textures.h:35`）→ **保留纹理区顶端 10 个不改变任何 ≤204 个纹理的用户已有的 id**，
用户纹理上限从 214 降到 204（`MAX_TEX = MAT_TEX_MAX - MAT_TEX_BASE + 1`，
`core_types.h:111`）。
→ **内建材质绝不能放进 16..219**（那个区间的边界取决于用户 `textures/` 目录里
有多少个文件，会撞车）。
→ **连带后果**：`materials.cpp:300` 的 `idReserved()` 目前拒绝 `16..229`，
**如果把 `MAT_TEX_MAX` 从 229 降到 219，它的纹理区间判定也要跟着改**，
否则 220..229 会被当成纹理区拒掉。**这条由雪方案改 `materials.h` 时一并处理。**

> ✅ **与雪材质方案（[`docs/plans/snow-material.md`](snow-material.md)）的 id 分配已
> 对齐确认**（两边不重叠）：

> | id | 归属 | 用途 |
> |---:|---|---|
> | 15 | 雪 | 薄雪层 `SnowLayer`（depth 0.5） |
> | 239 | 雪 | 湿雪 `WetSnow` |
> | **240..245** | **洞穴系（本文）** | `Calcite` / `Flowstone` / `CaveMoss` / `GlowFungus` / `CaveLichen` / `CaveOre` |

> `materials.cpp:300` 的 `idReserved()` 只拒绝 `id <= 0`、`MAT_SUBDIV` 和纹理区
> `16..229` → **240..245 可以直接从 `materials.cfg` 用起来，不需要改任何 C++**。
> `materials.h:15-18` 和 `materials.cpp:368`（生成的 cfg 头注释）里那句
> 「16..245 is reserved for texture materials」是错的（`MAT_TEX_MAX = 229`），
> 由**雪方案 P0 统一改**（两处措辞必须一致），最终版：
>
> ```
> # id-map: v2
> #   1..14    built-ins (never move - existing saves reference them)
> #   10       SUBDIV marker, not a material
> #   15       SnowLayer - the thin snow layer (a free slot next to the built-ins)
> #   16..229  reserved for texture materials (textures/*.ppm)
> #   230..238 the tree series (trunks + per-species foliage)
> #   239      WetSnow - the snow series' second entry
> #   240..245 the cave series (Calcite, Flowstone, CaveMoss, GlowFungus, CaveLichen, CaveOre)
> #   246..255 the natural series shipped with the game
> ```
>
> **老用户的 `materials.cfg` 不会被自动重写**（用户可能有自己的自定义材质）。
> 做法：生成的头部带 `# id-map: v2` 标记行；`materials_load()` 读到文件但没看到这行时，
> **只往 stderr 打一行提示**（不重写）。解析器本来就忽略注释 → 老文件功能上完全正常，
> 只是注释过时。

三个坑：

- `ui_game.cpp:55` 的过滤 `if (d->id < 246 && d->id >= MAT_TREE_BASE + 9) continue;`
  正好把 239..245 排除在物品目录之外。**但这个过滤其实可以去掉**：
  `buildCatalog` 遍历的是 `materialAt(i)`（`materials.cpp:201`），它**只返回已定义的
  材质** → 没人定义的空段根本不会出现在循环里。→ 删掉这一行即可，
  或者改成只挡 `d->id == 239`（树系原本预留的第 10 个位置）。
  另外洞穴材质要进目录还得满足 `d->natural` → **`natural = 1`**。
  （这一行由雪方案 P0 一起改，因为对方也在动 `ui_game.cpp`。）
- **纹理 id 是按文件名排序分配的**（`textures.h`）。加一个 `calcite.ppm` 会把
  checker/rainbow/stripe 的 id 全部后移 → **旧存档里引用纹理材质的方块会变成别的
  材质**。所以「用纹理做洞穴材质」这条路有存档兼容性陷阱，不能随便用。
  （顺带：`materials.cpp:300` 的 `idReserved()` 直接拒绝纹理区 → **纹理材质的光学
  参数根本不能在 `materials.cfg` 里改** → 「给洞穴配一张程序化纹理」这条路走不通，
  只能走材质表字段或纯色 id。）
- **`tools/v2sl/constants.py` 的 `mat_name()` 有个现成的坑**：它的纹理回退
  `if m >= MAT_TEX_BASE: return "Texture%d"` **没有用 `MAT_TEX_MAX` 收边**。
  实测 `mat_name(240)` 现在返回 **"Texture224"** → 洞穴系必须加进
  `constants.py` 的 `MATERIAL_NAMES`（加了就好，`MATERIAL_NAMES` 的查询在前），
  顺手把那个回退改成 `MAT_TEX_BASE <= m <= MAT_TEX_MAX` 更干净。
  另外 `v2sl/scene.py:527` 的 `range(1, C.MAT_COUNT)` **只覆盖 1..14**
  → 不只是洞穴系，**树系 230..238 和自然系 246..255 现在也没被 `v2sl info` 统计**
  （旧场景里放过树的方块数是看不见的）。→ 改成对 `cells`/`sub` 做一次 `Counter`
  （O(n)，覆盖全部 id），一并修好。

### 1.7 流体的硬约束

`terrain.cpp:1139-1140` 那条注释不是随口写的，它背后是三条机制：

1. **自然水体只填普通空格**：`terrain.cpp:1162-1181` 的填水循环条件是
   `ch.cells[idx] != MAT_EMPTY` 就跳过 → **一个 `MAT_SUBDIV` 格拿不到水** → 海面破洞。
2. **流体粒子模拟跑在 0.125 粒度**（`physics/fluid.cpp:185-189` 的 `smallMat` 走
   `World::voxelAtSmall`）→ 它其实**看得见** subdiv 格里的内容。
3. 但 `convertSources`（`fluid.cpp:220-250`）把**玩家放置的水源**大块整个换成粒子
   （`w.setLargeAbs(..., MAT_EMPTY)`）——如果那个大块是 subdiv 格，这会直接把它清空。
   自然海/湖不是水源，不受影响。

结论：**任何细分方案都必须保证「细分格不与自然水体相交」，或者让填水逻辑认识 subdiv。**
本方案选前者（更便宜，且不改流体）。

---

## 2. 设计

### 2.0 三条总原则

**原则 1：装饰物是体素，不是新数据结构。**

钟乳石、苔藓、发光菌全部用**已有的 sub-grid 格式**（`MAT_SUBDIV` + 8×8×8 小块）
表达——**复用格式，不复用存储位置**（存储位置由原则 2 决定：放在派生层，不落盘）。
理由：这一层已经有完整的 6 条通路——

| 通路 | 位置 | 已支持 MAT_SUBDIV？ |
|---|---|---|
| 渲染 DDA | `render_device.cuh:326` | ✓ `traceSubCell` |
| RT3 网格 | `mesh.cpp:120,253` | ✓ `meshSmallGrid` |
| 玩家碰撞 | `physics/player.cpp:63` → `World::voxelAtSmall` | ✓ |
| 拾取 | `world.cpp:1416` → `traceSubCPU` | ✓ |
| 流体 | `physics/fluid.cpp:185` → `voxelAtSmall` | ✓ |
| 存档 | `savegame.cpp:113-141` | ✓ |

新增一个「装饰层」结构的话，上面 6 条**每一条都要再写一遍**，外加一个新的 GPU 相交
路径（解析图元 or 展开成三角形）和一份新的存档段。收益（几百 KB 的装饰描述符）远小于
代价。**唯一的例外是「洞壁的中块细化」——它不是装饰物，而是地形的第二层分辨率**，所以
它需要单独一条通路（见 §2.3）。

**原则 2：洞穴细节是「派生层」，不落盘。**

普通 chunk（`cells`/`subdiv`/`sub`）保持今天的样子，**存档格式一字不改**。洞穴细节是
普通 chunk + 地形场的**纯函数**，只在玩家附近的 chunk 上算出来。

这条原则带来三个直接好处：

- **存档体积不变**（§1.3-D 的 51× 问题消失）。
- **`v2sl` 不用改**（`tools/v2sl/codec.py:176` 的格式描述一字不用动）。
- **重载后世界一致**：细节是纯函数 → 同一个普通 chunk 永远算出同一个细节。

代价：玩家在洞里改不动细节（粒度是 1.0 大块），见 §4 风险 R6。

**原则 3：确定性 = 「纯函数 + 绝对整数坐标」。**

生成器**没有 seed**（`terrain.cpp` 里没有任何随机数状态），整张地图是坐标的纯函数。
所以「不同机器同一 seed 一致」在本仓库等价于「同一坐标给同一结果」。细节层必须遵守
同一条：所有 hash 的输入是**绝对整数坐标**，所有噪声用 `double` 格点坐标
（`vnoise3` 的输入是 double，格点用 `floor` 取整，所以离原点 100 万格也不掉精度）。

---

### 2.1 子题 1：钟乳石 / 石笋

#### 2.1.1 数据表示

不新增结构。装饰物 = **普通 chunk 里的 `MAT_SUBDIV` 格**，sub-grid 里放小块的材质 id。

- 洞顶锚点：实心格 `(ax,ay,az)`，其**下方**是空气。
- 洞底锚点：实心格 `(ax,ay,az)`，其**上方**是空气。
- 装饰体占 1..4 个大块（沿重力方向），每个大块里放一个**半径随高度收缩的圆盘**，
  圆盘用 8×8 的小块栅格化（判小块中心到盘轴的距离）。

#### 2.1.2 算法

```
# 输入：普通 chunk 的 cells[]（已含地形），坐标 (ax,ay,az) 绝对整数
# 阶段 A：找锚点（每个 chunk 只看自己 + 垂直 margin）
for each column (ax,az) of the chunk:
  for ay in [c0y - Lmax, c0y + CHUNK):        # 垂直 margin = Lmax
     if not caveSolid(ax,ay,az): continue     # 锚点必须是实心
     if caveSolid(ax,ay-1,az): continue       # 洞顶：下方必须是空气
     roll = hashf3(ax*7+1, ay*13+5, az*11+3) # 每格的 hash（便宜，先做）
     if roll > density(ax,ay,az): continue    # 密度场（粗网格 fbm3，便宜）
     ... 见阶段 B

# 阶段 B：生长（锚点决定整根钟乳石）
seed = ihash3(ax, ay, az)
len  = 1 + (seed % Lmax)                     # 长度 1..4 大块
r0   = 0.9 + 0.5 * ((seed>>8) % 100)/100.0   # 根部半径（小块单位）
dir  = -1 (洞顶/钟乳石) 或 +1 (洞底/石笋)
for t in 1..len:
     # 轴线随高度摆动：低频 3D noise，绝对坐标 → 确定性
     wob = vnoise3(ax*0.3 + t*0.7, ay*0.3, az*0.3) - 0.5
     cx  = ax + 0.5 + wob*0.35
     cz  = az + 0.5 + (vnoise3(ax*0.3+11, ay*0.3+5, az*0.3+7)-0.5)*0.35
     r   = max(0.18, r0 * (1 - (t-1)/len) + 0.12)   # 锥形收缩
     cell = (ax, ay + dir*t, az)
     if cell 不在本 chunk 内: continue           # 邻居 chunk 自己会长
     if cells[cell] != MAT_EMPTY: break          # 撞到岩石就停
     把 cell 变成 MAT_SUBDIV，sub-grid 里画圆盘(中心 (cx,cz), 半径 r)
```

**几个关键点：**

- **重力方向 = ±Y**，世界是轴对齐的（没有倾斜的重力），所以方向性只有 6 种，Y 是主要的。
- **密度场** `density()` 用**粗网格**（每 4 个大块一次）采 `fbm3`，让钟乳石成簇出现
  （成洞成柱），而不是均匀撒盐。粗网格 → 每 chunk 只有 2×3×2 = 12 次采样。
- **锚点判定要 `caveSolid()`**：这是一个**纯函数**，输入 (ax,ay,az)，内部复刻
  `terrain.cpp:1107-1122` 的 carve/cave 判定（需要该列的 `topSolid`，同一 chunk 的列
  已知）。
- **垂直 margin 的巧妙之处**：树的 margin 是**水平**的（`TREE_MARGIN = 3`，
  `terrain.cpp:1219-1224`），所以每个 chunk 要多算 6 圈的高度场 → 很贵。而钟乳石的
  margin 是**垂直**的：需要上方 `Lmax` 格的洞顶判定，而那几格**在同一列**里，
  `topSolid(ax,az)` 已经算过了 → **不需要额外的高度场计算**。这是把 margin 设计成
  垂直方向换来的最大好处。

#### 2.1.3 确定性保证

- 所有 hash 的输入是**绝对整数坐标**（`hashf3(ax*7+1, ay*13+5, az*11+3)`），
  和 `writeLeafClump`（`terrain.cpp:596-598` 的注释「Absolute small-slot coordinates
  feed the hash, so the pattern is identical no matter which chunk stamps the
  tree」）用的是同一套路。
- 所有噪声用 `double` 格点坐标，`vnoise3` 内部 `floor` 取整 → 离原点任意远都不掉精度。
- **跨 chunk 一致性**：锚点 `(ax,ay,az)` 的整根钟乳石由**锚点自己**决定（长度、半径、
  摆动都是 `seed` 的函数），所以两个相邻 chunk 对同一根钟乳石算出的形状**逐小块相同**；
  各自只写自己范围内的部分（`terrain.cpp:1219-1224` 的树就是这么处理的）。
  **代价**：chunk 边界处不能截断——所以生长时遇到 `cells[cell] != MAT_EMPTY` 就 `break`，
  保证钟乳石不会伸进岩石里造成两侧不一致。

#### 2.1.4 性能预算

| 项 | 估算 | 实测/推导依据 |
|---|---|---|
| 锚点候选 | 64 列 × (8 + 4) 层 = 768 次 | 洞顶/洞底格实测 15+11 = 26/chunk（垂直 margin 里再多几层） |
| 每候选的 hash | 768 × ~2 ns | `hashf3` 一次整数乘加 |
| 密度场 | 12 次 `fbm3(2 oct)` ≈ 0.4 µs | 粗网格 |
| 真正通过密度+hash 的锚点 | ~4 个/chunk（26 × 15%） | 目标密度 |
| 每个锚点的洞判定 | 4 × 5 次 `caveSolid` ≈ 4 × 5 × 45 ns = 0.9 µs | 每次 = 2 个 fbm3(2 oct) = 32 次 hash3 |
| 栅格化 | 4 × 2.5 格 × 64 小块 = 640 次写 ≈ 0.5 µs | 8×8 圆盘判定 |
| **合计** | **≈ 2–4 µs/chunk** | 相对 0.15 ms/chunk 的生成耗时可忽略 |

**存储**：每个装饰体占 1..4 个 `MAT_SUBDIV` 格 → 4 个装饰体 ≈ **10 格/chunk = 5 KB/chunk**。

#### 2.1.5 存档兼容

装饰物写进普通 chunk 的 sub-grid → **自动进存档**（`serializeChunk` 已经会写）。
这意味着**钟乳石会进存档**，存档会变大（5 KB/chunk，仅限有洞穴的 chunk）。

这里有个**必须注意的交互**：普通 chunk 的 `cells[ci]` 会变成 `MAT_SUBDIV`，
那么 `serializeChunk` 写出去的存档里这一格就是 `MAT_SUBDIV` + 512 B sub 数据，
**普通 chunk 的原始材质（石头）就丢了**。重载后这一格是 subdiv，**里面的内容是存档里的
那份** → 装饰物保住了 ✓，但「洞壁的原始大块材质」也变成了「装饰物那一小块一小块的
材质」。

如果洞顶那一格本来是石头、现在被钟乳石占了（sub-grid 里 90% 是石头 + 10% 是钟乳石），
存档里存的就是这个混合网格 → 重载后**逐小块完全一致** ✓（因为存档存的就是小块）。
→ **没问题**，但要注意：**普通 chunk 的 `cells[ci]` 从「石头」变成「MAT_SUBDIV」之后，
`columnBlock()` 决定的那个材质就只存在于 sub-grid 里了**。这与今天地表中块细化的行为
一致（`refineSurfaceCell` 也把 `cells[idx]` 改成 `MAT_SUBDIV`）。

**但这引出了 §2.3 的核心矛盾**：如果洞壁的中块细化也进存档，存档就是 51×；
如果只有装饰物进存档（5 KB/chunk），存档是 10×。两者都不可接受 →
**所以 §2.3 采用「派生层」：连装饰物也不落盘。**

> **注意与原则 2 的一致性**：装饰物最终**不写进普通 chunk**，而是写进 §2.3.3 的
> 派生层。§2.1 描述的是「装饰物在数据上长什么样」（sub-grid 里的一组小块），
> §2.3.3 描述的是「这些小块放在哪里」（派生层，不落盘）。
> 如果装饰物真的写进了普通 chunk，它就会随存档落盘 → 存档 +10× → 违反原则 2。

---

### 2.2 子题 2：洞穴内部生态

#### 2.2.1 需要哪些新材质

自然系 246..255 已满；`15` 和 `239` 已让给雪材质方案（双方已确认，见 §1.6 的
协调表），所以本文用 **240..245（6 个）**：

| id | 名字 | kind | 用途 | 备注 |
|---:|---|---|---|---|
| 240 | `Calcite` | diffuse | 钟乳石/石笋主体 | 浅灰白，微暖 |
| 241 | `Flowstone` | diffuse | 流石/石幔（壁面薄壳） | 带一点湿润的高光 |
| 242 | `CaveMoss` | diffuse | 洞壁苔藓 | 深绿，`plant = 1` |
| 243 | `GlowFungus` | **emissive** | 发光菌 | `emission ≈ 2.5`，青绿色 |
| 244 | `CaveLichen` | diffuse | 地衣（贴壁） | 灰绿 |
| 245 | `CaveOre` | diffuse | 洞穴矿石 / 矿囊 | 偏红偏金；矿囊复用同一个 id 即可 |

**岩浆（lava）不在第一版里**：它既是发光体又可能是流体，动流体系统是另一个工程。
第一版用 `CaveOre` 的暖色 + `GlowFungus` 的冷色对比来表达「地下有热源」。

**要改的地方**：

| 文件 | 改什么 | 谁改 |
|---|---|---|
| `materials.cfg` | 6 个 `[Cave*]` 段（`id = 240..245`，`natural = 1`） | **洞穴 M3** |
| `materials.cpp:buildDefaults()` | 6 个默认定义（没有 cfg 时也能用） | **洞穴 M3** |
| `materials.cpp:300` `idReserved()` | **不用改**（240..245 不在拒绝区） | — |
| `materials.h:15-18` + `materials.cpp:368` | id 区间注释改对（加 `# id-map: v2`）+ 老 cfg 只提示不重写；**`MAT_TEX_MAX` 229 → 219 时 `idReserved()` 的纹理区间判定要跟着改** | 雪方案 P0 |
| `ui_game.cpp:55` 的过滤 | **删掉**（`materialAt()` 只返回已定义材质，空段进不了循环）→ 洞穴系只要 `natural = 1` 就自动进目录 | 雪方案 P0 |
| `tools/v2sl/constants.py` | `MATERIAL_NAMES` 加 6 条（240..245）+ `mat_name()` 的纹理回退加 `MAT_TEX_MAX` 上界 | 雪方案 P0 |
| `tools/v2sl/scene.py:527` | `range(1, MAT_COUNT)` → 对 `cells`/`sub` 做 `Counter`（顺带修好树系/自然系也不统计的老问题） | 雪方案 P0 |

**归属说明（lead 拍板）**：`ui_game.cpp` / `constants.py` / `scene.py` / `materials.h`
这四处**全部由雪方案 P0 一次改完**（它本来就在动这几个文件），洞穴系只提供
6 个 id↔名字的对应。**洞穴 M3 不碰 `ui_game.cpp`。**

**id ↔ 名字的对应（双方已确认，snow-material 代改 `constants.py` 时按这个顺序写）：**

| id | 名字 | id | 名字 |
|---:|---|---:|---|
| 240 | `Calcite` | 243 | `GlowFungus` |
| 241 | `Flowstone` | 244 | `CaveLichen` |
| 242 | `CaveMoss` | 245 | `CaveOre` |

AGENTS.md 明确要求 `src/materials.h` 与 `tools/v2sl/constants.py` 两边同步，
self-test 会抓不一致。

> **`materials.h:17-18` 有一句自相矛盾的话**：「16..245 is reserved for texture
> materials」，但 `core_types.h:110` 的 `MAT_TEX_MAX = 229`、`materials.cfg` 的头注释
> 和 `ui_game.cpp:55` 都把 240..245 当成空段。**用 240..245 之前先把这句文档改对**
> （否则下一个人会以为那里能放纹理）。

**结论：cave series 用 240..245，6 个材质，够第一版**（15 和 239 已确认归雪）。
长期解法见 §4 风险 R4。

#### 2.2.2 分布：深度 + 湿度 + 离水距离

三个场相乘：

```
depth   = (surfaceY - ay) / 64          # 0..1，深度归一
humidity= fbm3(ax*0.02+5, ay*0.02+9, az*0.02+3, 3)   # 洞内湿度（慢变）
waterDist = 到最近水体的距离（格）      # 由普通 chunk 的 MAT_WATER 邻域算
```

| 生态 | 规则 | 贴在哪里 |
|---|---|---|
| 苔藓 `CaveMoss` | 深度 < 0.35（浅层）**且** 湿度 > 0.55 **且** 离水 < 12 | 洞壁的**小块**（厚 1–2 小块） |
| 地衣 `CaveLichen` | 深度 < 0.6 **且** 湿度 > 0.45 | 洞壁小块，稀疏（10% 覆盖） |
| 发光菌 `GlowFungus` | 深度 > 0.5 **且** 湿度 < 0.6（干燥深洞） | 洞底的小块簇（3–6 个小块） |
| 矿囊 `Geode` / 矿石 `CaveOre` | 深度 > 0.3，密度极低（每 chunk 0–1 个） | 实心洞壁格内部（把一小块换成矿石） |
| 流石 `Flowstone` | 湿度 > 0.7（湿洞） | 洞壁的 1–2 小块厚壳，贴着壁面 |

**「贴在大块表面」还是「占小块」？→ 必须占小块。**

理由：洞壁一旦做了中块细化（§2.3），壁面就不再是大块的平面了。如果苔藓贴在大块
表面（像今天的 `columnBlock` 那样给整格换一个材质），它会浮在洞壁前面 0.5 格的位置，
或者穿进被细化出来的岩石里。**苔藓必须跟着洞壁的细分一起走** → 写进同一份 sub-grid。

**这带来一条硬依赖：生态层必须和洞壁细化层共用同一份 sub-grid，而且顺序是
「先细化洞壁 → 再在上面贴苔藓/菌类」。** 所以两者必须放在同一个模块里，不能分开实现。

#### 2.2.3 发光生物与光照

`GlowFungus` 用 `kind = emissive` + `emission ≈ 2.5`。这会触发：

- `World::invalidateLightProbes()`（`world.h`）——但那是**编辑**路径。
- 派生层里的发光块**不是编辑**，它们在每次窗口重建时重新算出来 → **探针缓存必须
  在 detail 变化时失效**。这是 M1 阶段要补的一个点（`rebuildWindowChunk` 里，
  如果该 chunk 的 detail 变了 → `invalidateLightProbes` 该 chunk 的探针）。
- 光照探针是每大块一个（`PROBE_GRID = 8`），一个洞里 3–5 个发光菌 → 探针会有可见的
  局部照明 ✓ 这正是想要的效果。

**性能注意**：emissive 体素会进 `MaterialGPU` 的 emission 项，路径追踪的漫反射弹射会
被点亮 → 洞里的 GI 开销会上升。发光强度别调太高（`MAT_LIGHT` 是 9.0，洞里用 2.0–3.0）。

#### 2.2.4 性能预算

| 项 | 估算 |
|---|---|
| 湿度场（每 chunk 采一次 fbm3(3 oct)） | 0.1 µs |
| 苔藓/地衣：遍历洞壁格，每格 1 次 hash | 50 × 2 ns = 0.1 µs |
| 贴苔藓：每格写 1–2 个小块 | 50 × 2 = 100 次写 ≈ 0.1 µs |
| 发光菌：洞底格 11 个 × hash | 0.1 µs |
| **合计** | **< 1 µs/chunk**（相对 0.15 ms 可忽略） |

**存储**：生态只占**已经在细分里的格**（洞壁格），**不增加细分格数** → 存储成本 ≈ 0。
（如果想在**没被细分**的洞壁上贴苔藓，就得把那个格也细分 → +1 格/生态位置。设计上
规定：**生态只贴在已细分的洞壁格上**。）

---

### 2.3 子题 3：从大块到中块

#### 2.3.1 现状：什么时候会有 `MAT_SUBDIV`

只有三处（`terrain.cpp`）：

| 位置 | 触发条件 | 频率 |
|---|---|---|
| `refineSurfaceCell`（440） | 地表穿越块，且 `carveS ∈ [0,1)` | 5.4 格/chunk，26% 的地表 chunk |
| `plantTuft`（463） | 生物群系有草、hash 通过 | 2.6 格/chunk，31% 的地表 chunk |
| `writeLeafClump`（642） | 树的树冠格 | 树附近 |

**地下 = 0。** 实测存档里 67672 个 chunk 只有 15 个 subdiv 格（§1.3-A）。

#### 2.3.2 洞壁的中块细化：算法

**目标**：把洞壁从 1.0 的阶梯变成 0.5 的阶梯，且**相邻大块之间水密**（不裂缝）。

**关键观察**（§1.1）：现有洞穴判定是 `fbm3(ax*0.11, ay*0.11, az*0.11, 2) > 0.62`，
噪声在**整数格点**上采样 → **大块 (n,m,k) 的"实心/空"= 场在角点 (n,m,k) 的值**。
这意味着**角点采样天然是跨大块共享的** → 用角点投票做中块判定就自动水密。

**连续场**（把阈值化的判定换成连续的标量）：

```cpp
// 场的定义：> 0 表示实心，< 0 表示在洞里
float caveField(int64_t ax, int64_t ay, int64_t az, int topSolid) {
    float c1 = fbm3(ax*0.11+13.7,  ay*0.11+7.1,  az*0.11+3.3,  2);
    float c2 = fbm3(ax*0.045+19.1, ay*0.045+11.7, az*0.045+23.9, 2);
    // 阈值化 -> 连续化：阈值处过零
    float f1 = (c1 - 0.62f) * 1.6f;              // 主洞
    float f2 = (c2 - 0.72f) * 1.6f;              // 大 cavern
    // 大 cavern 只在深层生效，且随深度渐入（避免深度处出现硬边界）
    float w  = clampf((topSolid - 8 - (float)ay) / 6.0f, 0.f, 1.f);
    return fmaxf(f1, f2 * w);
}
```

**中块占据（角点投票）**：

```
# 一个大块有 2x2x2 = 8 个中块（每个 0.5 = 4x4x4 小块）
# 每个中块的 8 个角点落在整数格点上（共享）
# 判定：中块是空气 <=> 8 个角点里 >= 4 个在洞里
for each medium cell (mx,my,mz) in 0..1:
    corners = 8 个角点的 caveField 值
    nAir = count(corner < 0)
    mediumIsAir = (nAir >= 4)
```

**为什么用角点投票而不是中块中心采样**：中块中心在大块内部（如 0.25 / 0.75），
**相邻大块的中块中心不重合** → 两侧对同一处的判定可能不同 → 出现 0.5 宽的**裂缝**
（两侧都空、但场说是实心 → 洞壁上穿了一个洞）。角点是大块之间**共享**的
（每个角点值被 8 个大块共用）→ 两侧算出来的角点值完全一样 → **不会出现贯穿的洞**。
代价是「洞最多向外膨胀 0.5」（角点投票把边界往外推），视觉上像风化侵蚀，
正好是洞穴该有的样子。

**代价控制**：把 `caveField` 的阈值往下调一点（比如 `c1 - 0.58`）可以把平均膨胀
拉回来，但那是调参，先按 0.62 做，视觉上再调。

**角点值从哪来**：需要在**每个大块的 9×9×9 个角点**上求 `caveField`。
- 方案 A：直接求场 → 729 次/_chunk × ~45 ns = **33 µs/chunk**。
- 方案 B：从**普通 chunk 的 cells[]** 取角点值 → 需要 1 格的 halo（邻居 chunk 的
  cells），但**零额外噪声计算**。halo 的代价是窗口边缘要多生成一层邻居 chunk。

**推荐方案 B**，理由：
1. 零噪声开销（普通 chunk 已经算过 512 次了）；
2. **普通 chunk 就是「角点采样」的场** → 细节层和普通层天然一致（不会出现
   「普通 chunk 说实心、细节层说在洞里」的矛盾）；
3. halo 只要 1 格，而窗口重建本来就会生成邻居 chunk（`ensureChunk` 有缓存）。

方案 B 的实现要点：**大块 (n,m,k) 的 8 个角点值 = 普通 chunk 及其 8 邻居在
(n..n+1, m..m+1, k..k+1) 的 cells[]**。所以一个 chunk 的中块细化需要它自己 + 26 个
邻居（3×3×3）的 1 格 halo。取法：`cells` 索引 `(z*CHUNK+y)*CHUNK+x`，
halo 坐标 `x-1..x+1` → 需要邻居 chunk 的 `cells[0..7]` 边界。

**水密性检查（重要，别搞反）**：相邻大块 A、B 共享的那张面上，
A 的中块 (mx=1,·,·) 和 B 的中块 (mx=0,·,·) **各用 8 个角点，其中 4 个是共享面
(x=n+1) 上的角点，另外 4 个各自朝外**。

- 两个中块**可能一个实心一个空气** → 共享面上出现**半中块宽的错位**。
  这不是「裂缝」，是「台阶」——洞壁在这一步是 0.5 的台阶，而这正是我们要的分辨率。
- **真正的裂缝**（两侧都是空气、但场说是实心 → 洞壁被穿了个洞）**不会出现**：
  共享面上的 4 个角点两侧算出来的值完全一样，投票不会一边 4:4 一边 5:3。

结论：**角点投票给出的是「0.5 台阶的洞壁」，可能有半中块的错位，但没有贯穿的洞。**
这与今天地表中块细化的观感一致（`refineSurfaceCell` 也有半块的错位，只是它用双线性
插值把错位压到 C0）。

**如果要做到完全 C0**（像 `refineSurfaceCell` 那样）：用**面心插值**——共享面上的
4 个中块面片的材质由该面 4 个角点的**双线性插值**决定，两侧必然一致 →
严格的 C0。代价是每个中块面的判定要 4 次插值（可以缓存）。
**建议：先做角点投票（简单），如果看到错位再升级到面心插值。**

#### 2.3.3 派生层（统一机制）

洞壁细化 + 装饰物 + 生态，三者共用一套机制：

```
普通 chunk (cells/subdiv/sub)          派生层 (detail)
  ├─ 大块材质（洞是整块挖的）           ├─ 洞壁的 2x2x2 中块占据
  ├─ 编辑（玩家挖的）                  ├─ 钟乳石/石笋的小块几何
  └─ 存档 / journal / v2sl              ├─ 苔藓/菌类/矿石的小块
                                        └─ 只在玩家附近计算，永不落盘
```

**存储**（新增，不改 `Chunk` 的持久化部分）：

```cpp
// world.h，World 的私有成员
struct ChunkDetail {
    std::vector<uint8_t> sub;      // N * SUB_CELLS
    std::vector<int32_t> slot;     // 512 项，-1 = 该格无细节
};
std::unordered_map<I64Key, ChunkDetail, I64Hash> m_detail;
```

**为什么放 `World` 而不是 `Chunk`**：`Chunk` 在 cache 里，数量随探索线性增长（几万到
几十万）。如果 detail 挂在 `Chunk` 上，就得给每个 cache chunk 加 512×4 B 的 slot 表，
即使它没有 detail。放 `World` 的旁表，**只给"细节半径"内的 chunk 建 detail**，
离开半径就 erase → 内存有界。

**读路径**（必须全部走同一套，否则 CPU 和 GPU 会不一致）：

| 入口 | 现状 | 要改成 |
|---|---|---|
| `World::largeAtLocal` | 读 cache 的 `cells[]` | 若该格有 detail → 返回 `MAT_SUBDIV` |
| `World::subGridAtLocal` | 读 cache 的 `sub[]` | 若该格有 detail → 返回 detail 的 sub-grid |
| `World::voxelAtSmall` | `c->smallAt(...)` | detail 优先，其次普通 sub-grid |
| `World::largeCellEmpty` / `smallRegionEmpty` | 同上 | 同上 |
| `World::rebuildWindowChunk` | 拷贝普通 sub-grid 进池 | **合并 detail** 后拷贝，并重算 `mediumMask` |

**合并规则**（detail 生成器直接产出最终 sub-grid，不需要事后合并）：

```
for each large cell ci of the chunk:
    plain = 普通 chunk 的 cells[ci]
    if plain == MAT_SUBDIV:      # 玩家编辑过的格
        base = 普通 sub-grid        # 玩家的小块
        detail 该格**不生成**（玩家的编辑优先）   # 见 §4 R6
    elif plain is 实心 and 该格是洞壁格:
        base = 全部填 plain 的材质
        按角点投票把 8 个中块里的「在洞里」的挖成空气
    elif plain == MAT_EMPTY and 该格在装饰体内:
        base = 全空
        画装饰体的小块
    else:
        continue                   # 无 detail
    在 base 上贴生态（苔藓/菌类/矿石），只写空槽
```

**窗口重建的合并**：`rebuildWindowChunk`（`world.cpp:730-748`）现在把普通 sub-grid
memcpy 进 `winPool`。改成：**先把 detail 的 sub-grid 写进池槽位**（detail 存在时），
普通 sub-grid 作为基底。没有 detail 的格照旧。

**`mediumMask`**：detail 的 sub-grid 也必须算 `mediumMask`（`world.cpp:614`）并写进
`winSubMask[pool]`，否则渲染器不会跳过空的中块组 → 浪费。

**CPU 侧存压缩版**（§2.3.4 的内存账）：上面伪代码里的 `base` 是 512 B/格，但洞壁的
中块占据只有 **8 bit**，装饰体是稀疏小块集合 → CPU 旁表存
「8 bit 中块占据 + 装饰体小块列表」，**只在 `rebuildWindowChunk` 拷贝进 `winPool`
之前展开成 512 B**。渲染器和池格式完全不变，CPU 内存从 105 MB 降到 ~2 MB。

#### 2.3.4 渐进式方案与预算

**核心约束是 sub-grid 池**（`core_types.h:58-59`）：

```
MAX_SUBDIV_CAP  = 1 << 20   // 上限
DEFAULT_SUBDIV = 1 << 18   // 262144 槽 = 128 MB / 份（host + 每 device）
```

每个 detail chunk 需要的槽位：

| 内容 | 细分格/chunk |
|---|---:|
| 洞壁中块细化（全部洞壁格） | 50 |
| 装饰体（4 根 × 2.5 格） | 10 |
| **合计** | **60** |

**但池不是空的**：`terrain-loading-perf.md` §2.4 实测 32³ 窗口已经用掉
**48 478 / 262 144 槽（18.5%）**（地表中块细化 + 草丛 + 树叶簇），
48³ 窗口用掉 130 069（49.6%）。所以可用余量是：

```
(262144 - 48478) / 60 = 3561 个 chunk = 15.3³  →  细节半径 7 chunk = 56 block
```

**这就是「渐进式」的第一层：按距离启用，而且距离必须由池的余量反推，不能拍脑袋。**
三个可调的旋钮：

| 旋钮 | 作用 | 默认 |
|---|---|---|
| `cave_detail` | 0 = 关，1 = 中块洞壁，2 = 中块 + 装饰 + 生态 | 1 |
| `cave_detail_radius` | 细节半径（chunk），上限由池余量反推 | 7 |
| `subdiv_pool_slots` | 池容量（已有） | 262144 |

> 顺带一个可观测性建议：`terrain-loading-perf.md` §2.5 指出全量 `rt_upload_world`
> 每次要传 **407 MiB/设备**（双设备 814 MiB，76.5 ms），而实测只有 **0.2297%** 的
> 窗口格子真的挂着 pool 槽位。洞穴细节会把「有槽位的格子」的比例从 0.23% 提到
> 细节半径内的 ~12%（60/512），**池的上传量会明显上涨** → M4 必须同时做
> `terrain-loading-perf.md` 方案 C（只上传已用槽位），否则滑窗会变慢。

**第二层：按内容裁剪。** 离玩家远的 chunk 只做「洞壁中块细化」（50 格），
近的才做装饰 + 生态（60 格）。或者反过来：**只有玩家看得到的洞壁才细化**。

**第三层：按洞穴层裁剪。** 洞穴只在 `ay < topSolid - 4`（§1.1），
所以浅层地表 chunk 根本不会有 detail → 细节半径内的「非洞穴 chunk」开销为 0。

**内存账（半径 7，3561 个 chunk）**：

| 项 | 大小 | 备注 |
|---|---:|---|
| CPU 旁表，sub-grid 展开版（3561 × 60 格 × 512 B） | **105 MB** | 不可接受 |
| CPU 旁表，**中块压缩版**（3561 × 60 格 × 8 bit + 装饰列表） | **≈ 3 MB** | ✓ |
| 窗口池（host，`winPool` 已分配） | 128 MB | 已有 |
| 窗口池（device × 2） | 256 MB | 已有 |

**所以「detail 的 sub-grid 压缩」不是可选项，是必选项。** 理由：

- 洞壁的中块占据**只有 8 bit/格**（2×2×2 个中块的占据），装饰体是少量小块的稀疏集合
  → 一个 chunk 的 detail 压到 **~100 B** 是完全可能的（展开成 512 B/格只是给池看的）。
- **渲染器只认 512 B 的池格式** → 压缩必须在「进池之前」解开：CPU 侧存压缩版，
  `rebuildWindowChunk` 里展开进 `winPool`。代价是一个 8×8×8 的展开器（~30 行）。
- 对比：`terrain-loading-perf.md` §2.4 实测 32³ 窗口的 RSS 增量是 **+121.8 MiB**。
  展开版会把它翻倍 → 不可接受；压缩版只加 3 MB → 无感。

另外两个降本手段：

1. **把 `cave_detail_radius` 默认降到 6** → 13³ = 2197 chunk → 池占用 132k 槽，
   加上已有的 48k → 180k / 262k ✓（留 30% 余量）。
2. **装饰 + 生态只在更近处生成**（半径 3 = 24 block）→ 装饰相关的槽位只有 ~500 个。

**存档账**：detail 不落盘 → **存档体积完全不变**（§2.0 原则 2）。

**生成时间账**：

| 项 | ms/chunk | 说明 |
|---|---:|---|
| 角点投票的 halo 读取 | 0.005 | 27 个邻居 chunk 的 1 格 halo（已缓存则近乎免费） |
| 8 个中块的投票 | 0.002 | 每格 8 次符号判断 |
| 写 sub-grid（50 格 × 512 B = 25 KB） | 0.010 | memset + 局部写 |
| 装饰体（§2.1.4） | 0.003 | |
| 生态（§2.2.4） | 0.001 | |
| **合计** | **≈ 0.02 ms/chunk** | 相对普通生成的 0.15 ms **+13%** |

**滑窗时的额外开销**：一次滑动重建 2304 个进入 chunk（`render-optimization.md` 的
实测数字），其中只有细节半径内的会算 detail（≈ 600 个）→ **+12 ms**，
被 `streamWindow` 的 **10 ms/帧**预算摊平 → 多花 1–2 帧 ✓ 可接受。

**GPU 侧**：§1.3-E 实测 40 万光线，0% vs 100% 细分在噪声内 → **不需要改渲染器**。
唯一要改的是 `rebuildWindowChunk` 里多写一次 `winSubMask[pool] = mediumMask(detail)`。

#### 2.3.5 存档兼容策略

| 场景 | 影响 |
|---|---|
| 旧存档加载 | **无影响**：存档格式没变，只是加载后洞穴看起来多了细节（呈现层变化，不是数据变化） |
| 新存档被旧版游戏读 | **无影响**：set 文件格式没变 |
| `v2sl` | **不用改**：`tools/v2sl/codec.py:176` 的格式描述一字不动 |
| journal | **不用改**：detail 不是编辑 |
| `v2sl render`（voxelshot） | 走游戏自己的加载路径 → 会显示 detail ✓ 与游戏一致 |
| 远景代理 `blobProxy` | detail 不在存档里 → 远景看不到 detail ✓ 符合 LOD 设计 |

**唯一的语义变化**：玩家在洞里**挖掉一个大块**后，重载游戏，那个洞**还在**
（因为普通 chunk 的编辑进了 journal/set）✓。但玩家**在洞壁上做的小块级编辑**
（如果 sub-topic 1 允许）——见 §2.1，装饰体在 detail 层，**玩家改不了**。
→ 这就是 §4 R6。

---

## 3. 里程碑

每个阶段都能独立落地、独立验证。**M1 之前不动任何 C++ 源码。**

### M0 — 基线与工具（本文档 + 一个离线探针）

- 产出：`docs/plans/cave-detail-generation.md`（本文档）。
- 工具：`tools/cave_probe.cpp`（新建，可执行）+ CMake 目标 `cave_probe`。
  **四个模式**（后面每个里程碑的验收都靠它）：

  | 模式 | 做什么 | 谁用 |
  |---|---|---|
  | `--stats` | 洞穴体积 / 洞壁格数 / 洞顶洞底格数 / subdiv 使用率 / 生成耗时 / 序列化后的大小 | M0 基线 |
  | `--hash` | 对一个坐标范围算出 detail 并打印**逐 chunk 的哈希**（不打印内容） | 确定性验收（M1/M2） |
  | `--edit-recheck` | 在洞里挖掉一个格 → 重算 detail → 报告该格是否被"长回来" | 防线 ① 的验收 |
  | `--plain-materials` | 扫描普通 chunk（大块 + sub-grid）里出现的材质 id 直方图 | 防线 ③ 的验收 |

- **验收**：
  - `--stats` 能复现本文 §1.3 的全部数字（表格逐项对上）。
  - 同一坐标范围跑两次，`--stats` 和 `--hash` 的输出逐字节相同
    （确定性的第一道防线）。

### M1 — 洞穴连续场 + 中块级洞壁细化（派生层骨架）

范围：**只有洞壁的中块细化，没有装饰物，没有生态。**

- 新增 `src/cave_detail.{h,cpp}`：
  - `caveField()`（连续场）、`mediumOccupancy()`（角点投票）。
  - `detailBuild(const Chunk& plain, ...) -> ChunkDetail`。
- `World` 增加 `m_detail` 旁表 + 读路径改造（`largeAtLocal` / `subGridAtLocal` /
  `voxelAtSmall` / `largeCellEmpty` / `smallRegionEmpty`）。
- `rebuildWindowChunk` 合并 detail 进池 + 重算 `mediumMask`。
- detail 的**生命周期**：进入细节半径时构建，离开时 erase；玩家编辑该 chunk 时
  标脏重建。
- `config_fields.h` 加 `cave_detail`（0/1/2）与 `cave_detail_radius`。
- **验收**：
  1. 洞壁在 0.5 分辨率下可见（截图对比，`voxelbench --scene terrain --image`）。
  2. **存档体积不变**：跑一遍生成 → flush → 比较 set 文件的字节数，前后完全一致。
  3. `python3 -m v2sl.selftest` 通过；`ctest` 全绿。
  4. 生成耗时 +< 0.03 ms/chunk；滑窗时每帧 < 16 ms。
  5. DDA 基准（40 万光线）相对基线 < +3%。
  6. **水密性**：随机取 100 个洞壁格，检查其 6 邻域的 detail sub-grid 在共享面上
     不出现「两侧都空但场说是实心」的贯穿洞（新写一个断言）。

#### M1 的硬约束：三条防线的**可执行**验收（D3 拍板的前提）

§4 R3 的三条防线不是"注意事项"，是**必须由测试证明的语义**。现有测试全都抓不到
"洞自己长回来"，所以每条防线配一个可跑的断言：

| 防线 | 可执行验收 | 放在哪 |
|---|---|---|
| **① detail 是普通 chunk 的纯函数**（不是生成快照） | `cave_probe --edit-recheck`：在洞里挑一个洞壁大块 → 记下普通 chunk 的 id → 改成 `MAT_EMPTY` → 重算 detail → **断言该格在 detail 里仍然是空气**；再挖一个相邻格 → 重算 → **断言第一个格仍然没有被填回去**。反向再验一次：**从零重建**普通 chunk（不走编辑路径）→ 重算 detail → 与「编辑后重算」的结果**逐字节相同** → 证明 detail 不依赖历史。 | `cave_probe` 的 `--edit-recheck` 模式 + 一个 `cave_detail_test` 单测 |
| **② 所有改普通 chunk 的路径都标脏** | detail 记录带一个 `epoch`（每次重算 +1）和一个 `stale` 标志。对**每一条**改普通 chunk 的入口各做一次：① `World::setLargeAbs` ② `World::setSmallAbs` ③ `Chunk::setLargeCell`（被 ① 调用，但单测要直接打）④ journal 回放（`save_journal_step` 走 ①②，**要单独确认回放路径也标脏**）⑤ `ensureChunk` 从 set 文件载入（**载入的 chunk 必须重新算 detail，不能沿用缓存的**）⑥ `src/tools.cpp` 的游戏内编辑层。**每条之后断言 `stale == true` 且旧 detail 被丢弃**。 | `cave_detail_test` 里一张「入口 × 断言」的表，**漏一条就红** |
| **③ detail 不得放进 `terrainGenerateChunk`** | 两道检查：**(a) 静态**——`src/terrain.cpp` 里不得出现 detail 的 API（`caveField` / `detailBuild` / cave 系的材质 id）；**(b) 行为**——`cave_probe --plain-materials`：跑遍一片洞穴区，**普通 chunk（大块 + sub-grid）里 cave 系材质（240..245）的出现次数必须恒为 0**。这条同时保证了「存档里不会出现洞穴系材质」（与"detail 不落盘"一致）。 | (a) 一条 grep 断言；(b) `cave_probe --plain-materials` |

> **(b) 是这三条里最值钱的一条**：它把"生成器不许碰 detail"这条架构约定变成了
> 一个数字（恒为 0），而不是一句注释。将来谁在 `generateChunk` 里加一行洞穴装饰，
> 这个断言立刻红。

### M2 — 钟乳石 / 石笋

- 锚点搜索（垂直 margin）、密度场、锥形生长、圆盘栅格化。
- 洞壁细化 + 装饰体**共用同一份 detail sub-grid**（先细化后贴装饰）。
- **验收**：
  1. 洞里有钟乳石和石笋，形状不是完美圆锥（轴线有摆动）。
  2. **确定性**：同一坐标在两次独立运行 / 两个存档里，detail 的 sub-grid 逐字节相同
     （用 `cave_probe` 的哈希模式比对）。
  3. **跨 chunk 接缝**：相邻 chunk 边界处的钟乳石连续，无错位（写一个自动检查：
     边界两侧的 detail 几何拼起来与单独算的一致）。
  4. 不与水体相交：洞里的水潭附近不出现悬空的钟乳石（§1.7 约束）。
  5. 玩家站在钟乳石下面会被挡住（碰撞测试）。

### M3 — 洞穴生态

- 6 个 cave series 材质（240..245）+ `materials.cfg` + `materials.cpp` +
  `ui_game.cpp:55` 过滤 + `tools/v2sl/constants.py`。
- 分布场：深度 + 湿度 + 离水距离。
- 发光菌 → 探针失效路径。
- **验收**：
  1. 浅湿洞有苔藓、深干洞有发光菌、深洞有矿囊/矿石。
  2. 发光菌**真的照亮洞壁**（截图里能看到洞壁被染上青绿色）。
  3. 新材质出现在物品栏（`buildCatalog` 的过滤已放开）。
  4. `v2sl find --material CaveMoss --scene <s>` 能找到苔藓，
     `v2sl info` 的统计里能看到 CaveMoss（→ `constants.py` 的 `MATERIAL_NAMES`
     和 `scene.py:527` 的遍历都要改，见 §2.2.1 的表）。
  5. `python3 -m v2sl.selftest` 通过（常量两边同步）。
  6. 存档体积仍然不变。
  7. `mat_name(240)` 不再返回 "Texture224"（`constants.py` 的纹理回退要收边）。
  8. **在纹理 id 的清单机制落地前，不往 `textures/` 里加任何 `.ppm`**
     （`tex_load_all()` 按文件名排序分配 id → 新文件会移动已有纹理的 id，
     旧存档里的纹理方块会变成别的材质，见 §4 R4）。

### M4 — 渐进式与性能

- 细节半径 / 分级裁剪（远处只做洞壁、近处才做装饰生态）。
- 池预算的反推与保护：池即将耗尽时**停止新增 detail**（而不是让
  `rebuildWindowChunk` 走 `pool<0` 的回退分支把洞壁变成实心砖）。
- detail sub-grid 的压缩存储（CPU 旁表 134 MB → ~2 MB）。
- **验收**：
  1. 池占用率 < 80%（加一个统计输出）。
  2. 滑窗/传送无卡顿（每帧 < 16 ms）。
  3. CPU 内存增量 < 100 MB。
  4. 低配模式（`--lowspec`）下同样不炸。

### M5（可选）— 装饰落盘 + 细粒度编辑

只有在 M2/M3 站稳、并且**确实需要**玩家编辑装饰时才做：

- set 文件加一个**可选尾段** `'VCD1'`（照抄 `'FLD1'` 的模式，`savegame.cpp:23`）：
  每 chunk 的中块占据（1 B/格 = 512 B/chunk）+ 装饰列表。
  → 存档从 512 B/chunk 涨到 ~1 KB/chunk（2×），可接受。
- journal 加 `REC_SUBGRID`（521 B/条）记录被编辑的整格。
- `tools/v2sl/codec.py` + `tools/v2sl/verify_format.cpp` 同步更新
  （AGENTS.md 要求两边一致，self-test 会交叉验证）。
- **验收**：`v2sl` 的 Python 读端与 C++ 验证器对每一个体素一致（self-test 的既有断言）。

---

## 4. 风险

### R1 存档兼容性 —— 低

detail 不落盘 → 存档格式零改动。旧存档加载后**看起来变了**（洞穴多了细节），
但数据没变、`v2sl` 不受影响。

**唯一的真实风险**是 M5：加尾段后旧版 `v2sl` 读到未知的尾段会怎样？
→ **已核实：不会有问题。** Python 端 `tools/v2sl/codec.py:220-259` 读完球体列表
就结束，**从不检查文件是否读完**（它连现有的 `'FLD1'` 段都不读）；C++ 端
`savegame.cpp:228` 读完 `'FLD1'` 之后同样不再检查。
→ **加一个 `'VCD1'` 可选尾段对现有 v2sl 是向后兼容的**，M5 的可行性因此很高。
（反过来：新的 v2sl 读旧存档时也要容忍没有该尾段 → 读不到就当没有细节。）

### R2 性能悬崖 —— 中

- **detail 的计算在滑窗路径上**：`streamWindow` 的预算是 10 ms/帧（`world.cpp:897`）。
  如果 detail 算得太慢，滑动会掉帧。→ M1 的验收里必须量「每帧最坏耗时」。
- **池耗尽的静默退化**：`world.cpp:741-744`，池满时那一格变成
  `lodSubMaterial(src)` = **一整块实心材料** → 洞壁凭空长出一块砖，装饰物消失。
  **必须在 M4 加保护**：池占用 > 80% 时停止新增 detail（并且 detail 的存在与否
  必须是「整块有/整块无」，不能半块有）。
- **光照探针**：detail 里的发光菌变化 → 探针必须失效 → 否则洞里的光是「旧的」。
  M3 要覆盖。

### R3 「派生层 + 编辑」的语义 —— **最高**

这是本方案的核心风险，具体形态：

> 玩家在洞里挖掉一个大块 → 普通 chunk 变了 → detail 必须重算 →
> **如果 detail 被缓存下来不重算，那个洞会自己长回来。**

防线：
1. **detail 必须是普通 chunk + 地形场的纯函数**（不是「生成时的快照」）。
2. 任何改动普通 chunk 的路径（`setLargeAbs` / `setSmallAbs` / `setLargeCell` /
   journal 回放 / `ensureChunk` 加载存档）**必须把对应 chunk 的 detail 标脏**。
   → 建议加一个断言测试：随机挖一个洞里的方块 → 强制重算 detail → 那一格仍然是空的。
3. detail 的生命周期要明确：**detail 只在「普通 chunk 已确定」之后计算**。
   → 这意味着 detail **不能在 `terrainGenerateChunk` 里算**（那时普通 chunk 还在被
   后续的树/水/植被修改）。必须在普通 chunk 完全写完之后算，即
   `ensureChunk` 返回之后 / `rebuildWindowChunk` 里。

> **注意：树和草今天是在 `generateChunk` 里直接写进普通 chunk 的**（`stampTree`）。
> 如果 detail 在 `generateChunk` 之后算，就不会和树打架 ✓。但如果将来有人把洞里的
> 装饰也放进 `generateChunk`，就会踩这个坑 → **在代码注释里写死这条规则**。

**这三条防线已按 lead 的要求落成可执行验收**（不是"注意事项"）→ 见
§3「M1 的硬约束：三条防线的可执行验收」：防线 ① = `cave_probe --edit-recheck`
（挖掉的格子不许长回来 + 从零重建与编辑后重算逐字节相同）；防线 ② = 一张
「入口 × 断言」的表（6 条改普通 chunk 的路径各打一次）；防线 ③ = 一条 grep 断言
+ `cave_probe --plain-materials`（普通 chunk 里 cave 系材质恒为 0）。
**D3 的前提就是这三条验收全绿。**

### R4 材质 id 空间 —— 中（**已缓解**）

**lead 已拍板**（§1.6 的最终分配）：

- `15` / `239` → 雪；`240..245` → 洞穴系（本文）；**`220..229` → 内建扩展区 v2**
  （10 个，**共享池**：雪系和洞穴系要用得先协调）。
- 自然系 246..255 **满员且无法扩容**（id 是单字节，255 是 uint8 天花板）。
- 扩容手段：从纹理区顶端切 10 个出来（`MAT_TEX_MAX` 229 → 219），
  **不改变任何 ≤204 个纹理的用户已有的 id**。

**剩下的约束（仍然有效）：**

- **不能改已有 id**（id 存在存档和 journal 里）。
- **内建材质绝不能放进 16..219**：用户纹理按文件名排序从 16 往上分配
  （`textures.cpp:102`），那个区间的边界取决于用户的 `textures/` 目录有多少文件。
- **不能随便加纹理**：`tex_load_all()` **按文件名排序**分配 id
  （`tex_mat(i) = MAT_TEX_BASE + i`，`textures.h:35`）→ 新增一个 `.ppm` 会把后面所有
  纹理的 id 后移 → 旧存档里引用纹理材质的方块变成别的材质。**这是个现存的地雷**：
  现在 `textures/` 只有 4 个文件（brick/checker/rainbow/stripe → 16..19），
  谁加一个 `cave.ppm` 就会把 checker 变成 18、rainbow 19、stripe 20。
  → **在下面这套机制落地之前，不要往 `textures/` 里加任何文件。**
- `materials.cpp:300` 的 `idReserved()` 的纹理区间判定必须跟着 `MAT_TEX_MAX` 走
  （否则 220..229 会被拒）→ 雪方案 P0 改 `materials.h` 时一并处理。

**下一层扩容（备选，优先级低于 220..229）**：给纹理 id 分配加一份固定清单。

```
textures/manifest.txt      # 一行一个文件名，顺序 = id 顺序（16, 17, ...）
```

- id = `MAT_TEX_BASE + 清单里的下标` → **新增纹理只追加，永远不移动已有 id**。
- 兼容性：老存档按「排序」分配 → set 文件的 magic 区分（`'VXS2'` = 排序规则，
  `'VXS3'` = 清单规则）→ **每个 set 文件按自己的 magic 选解码规则**，混色的场景也没问题。
- 收益：16..219 这 204 个位置从此可以合法地当作装饰性材质用（洞里的晶体、
  发光苔藓的纹理、岩浆表面……），而且不会破坏任何存档。
- 代价：一次存档格式版本升级 + `v2sl` 的 codec 同步 + 一份 manifest 的维护约定。

**在清单机制落地之前**：洞穴系只能用纯色 id（本文的 6 个）；
要纹理就得先把 `tex_load_all()` 改成清单规则 + 升 set magic。

### R5 AGENTS.md 的硬约束 —— 低，但必须逐条核对

| AGENTS.md 的约束 | 本方案怎么满足 |
|---|---|
| 「坐标必须精确」 | detail 的所有 hash 用**绝对整数坐标**；噪声用 `double` 格点。跨 chunk 一致性靠「锚点决定整根装饰」 |
| 「编辑要写进 journal.bin，别的都不动」 | detail **不是编辑**，不写 journal；玩家的编辑照旧走 `REC_LARGE` / `REC_SMALL` / `REC_MEDIUM` |
| 「`v2sl` 不用改也能用」 | 存档格式零改动 ✓；但**新材质 id 必须同步 `tools/v2sl/constants.py`**（AGENTS.md 明确要求，self-test 会抓） |
| 「未知但合理的 id 视为不透明」 | detail 不引入新 id ✓ |
| 「`bake` 不会烤没存过的 chunk」 | detail 不进存档 → bake 的行为不变 ✓ |
| 「close the game before editing」 | 不变 ✓ |
| 「render 走绝对方块坐标」 | 不变 ✓ |

**一个容易被忽略的**：AGENTS.md 说「Only *visited* chunks are stored」，
但 `ensureChunk`（`world.cpp:280`）在**生成**时就 `touchedSets.insert` →
**生成过的 chunk 全部会被存盘**。这意味着「detail 不落盘」是**必须的**，
否则光是把洞穴细化就会让存档涨 51 倍（§1.3-D）。

### R6 玩家在洞里的编辑粒度 —— **功能缺口，需明说**

detail 层不可编辑（M1–M4），所以：

- 玩家能**挖掉整个大块**（`REC_LARGE`）✓ 洞会保持被挖开（因为普通 chunk 变了，
  detail 重算后不会长回来）。
- 玩家**不能**只挖掉钟乳石的一半（`setSmall` 要求目标格是 `MAT_EMPTY`，
  而 detail 格在普通 chunk 里是实心的 → 拒绝）。→ 玩家只能把钟乳石连着的那个大块
  整块挖掉。
- **后果**：洞里挖洞的最小粒度是 **1.0 大块**，而不是 0.125。这在"洞穴探索"的
  体验里是可以接受的（大部分挖洞游戏也是整块挖），但和"洞壁有 0.5 的细节"放在一起
  会有点违和。
- **缓解**（M5）：把被编辑的 detail 格**冻结**进普通 chunk（写成 `MAT_SUBDIV` +
  完整的 512 B sub-grid），并用新的 `REC_SUBGRID` 记录。代价是存档变大 + journal
  变复杂。

**在 M1 的文档/提交说明里必须写清楚这个限制**，不要让玩家以为能精细挖洞。

### R7 洞壁中块化会让洞「变大」 —— 低

角点投票最多把洞壁向外推 0.5（§2.3.2）→ 洞穴的**视觉体积**比普通 chunk 大。
- 对存档无影响（普通 chunk 不变）。
- 对「玩家能走进去的地方」有影响：碰撞用的是 detail → 玩家能在普通 chunk 说是实心的
  地方站进去（0.5 的薄壁被挖穿了）。→ **洞壁必须至少 1 个中块厚**，否则会打穿。
  → 实现时加一条约束：**洞壁格只在「该格 6 邻域的空气占比 ≥ 1/6」时参与细化**，
  避免薄壁被打穿。

### R8 「洞穴生态」的深度/湿度场和现有气候场不一致 —— 低

`climateAt()`（`terrain.cpp:246`）是 2D 的（按列），洞内湿度是 3D 的，两套系统。
→ 建议洞内湿度**独立**定义（§2.2.2 的 3D fbm3），不要试图复用 `Climate`，
否则 `Climate` 结构要加字段，而它被 `weather.cpp` 等处使用。

---

## 附：怎么测的

本文的数字来自三个临时探针（**没有进仓库**，用 `/tmp` 编译）：

1. **生成器统计**：链 `build/libvoxel_core.a`，直接调 `terrainGenerateChunk()`，
   统计 cells[] 里的 `MAT_SUBDIV` 数、sub-grid 占用、空气/实心比例、洞壁/洞顶/洞底
   格数；`std::chrono::steady_clock` 计耗时。
   链接时用 `-Wl,--unresolved-symbols=ignore-all` 跳过 `rt_*` 渲染符号。
2. **存档统计**：Python 直接解析 `saves/*/set_*.bin`
   （`VXS2` → `present[64]` → 每个 chunk 512 B + 每个 `MAT_SUBDIV` 格 512 B）。
3. **DDA 微基准**：链 `build/libvoxel_game.a`，用 `rt_debug_trace()` 在一个真实的洞腔
   原点发 40 万条随机方向光线，比较「0% / 50% / 100% 洞壁细分」三种情况的中位耗时。
   **必须用空闲的 GPU**（本机 GPU 0 有其它负载时噪声 ±20%）。

复现 M0 的探针时，请把这些脚本一并放进 `tools/`，这样数字可复现。
