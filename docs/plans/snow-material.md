# 雪材质：光学与物理设计

分支：`docs/terrain-cave-snow-plan`。本文只做**设计与调查**，不含代码改动。

结论先行：

* 雪的视觉签名拆成 5 条：**高反照率但低对比**（多次散射扁平化）、**掠射白化**（宽镜面光泽）、
  **晶体闪烁**（高频微面元）、**薄层透光**（厚度相关的透射）、**冷色阴影**（天光偏蓝）。
  除了"薄层透光"需要"厚度"之外，其余全部可以做成**纯解析、无额外光线、无后端差异**的
  着色模型；厚度在本仓库有两条来源：**材质 id**（光学）与**中块几何**（轮廓/物理）。
* **厚度方案：A 与 B 结合，各管各的。**
  光学厚度 = **材质表里的常数**（`depth` + `sigma`），因此雪在三条渲染后端
  （DDA / OptiX / RT3）上逐像素一致，不需要任何探测；
  几何厚度 = **中块（0.5 单位）雪层**，它负责轮廓、台阶、玩家下陷深度和存档。
  **不做"每体素可变雪厚"**——那要新增逐体素数组 + 改存档格式，而材质 id 已经能表达
  "薄雪 / 厚雪 / 压实雪"三种状态。
* 物理上，雪 = **低摩擦但不是冰**：靠"状态"而不是"速度"表达差异。现有
  `matFriction(id)` 标量**够用**，因为状态被编码进了材质 id；**不做随速度变化的摩擦**。
* 最小可落地版本（P0+P1）：**只改材质表 + 着色器 + 物理参数**，不碰地形生成、不碰存档格式。
  P0 让现有的 `MAT_SNOW` 立刻"像雪"，P1 让"踩上去"的手感对。

---

## 1. 现状

### 1.1 材质表（`src/materials.h` / `src/materials.cpp`）

`MaterialDef`（`materials.h:26`）当前字段：

| 字段 | 语义 | 现状 |
|---|---|---|
| `kind` | `MK_DIFFUSE / MK_METAL / MK_DIELECTRIC / MK_EMISSIVE`（`core_types.h:141`） | 4 种，**没有"颗粒介质"这一类** |
| `color[3]` | 表面反照率；同时是 dielectric 的逐面太阳染色 | 漫反射材质的唯一光学参数 |
| `icon[3]` | UI 图标 / 碎屑颜色 | 与光学无关 |
| `tint[3]` | metal: 逐次反射染色；dielectric: 逐次穿越染色 | **漫反射材质完全没用**（闲置槽位） |
| `ior` | 折射率 | 漫反射材质闲置 |
| `frost` | dielectric 的折射抖动（0 = 透明） | 漫反射材质闲置 |
| `emission` | 自发光强度 | — |

**关键结论**：`tint` / `ior` / `frost` 三个字段在漫反射分支上是**完全闲置**的，
而雪恰好需要"透射染色 / 折射率"这两样东西（第三样"微面元抖动"另有更好的载体，见 §2.3）。
复用 `tint`（透射染色）和 `ior`（推出 F0 = 1.8%）可以做到 **GPU 表只扩一个 `float4`**。

物理侧（`materials.cpp`）：`matFriction(id)` / `matDrag(id)` 是两个 `switch`，
返回标量；`MAT_SNOW` 目前 `friction = 0.45`、`drag = 0.30`。
`MAT_NAT_BASE + 8`（Ice，254）是"最滑"的那个（`friction = 0.04`）。

材质 id 空间（`core_types.h:109-113`，**已按 lead 的决定更新，见 §5 风险 7**）：

```
1..14    内建（Quartz..Water），永不移动
15       SnowLayer —— 薄雪层（雪）
16..219  纹理材质（textures/*.ppm 按文件名排序占用；上限 204 张）
220..229 内建扩展区 v2（共享池：雪 / 洞穴系 / 以后的新自然材质）
230..238 树系（Wood 230 .. Cactus 238，共 9 个）
239      WetSnow —— 湿雪（雪）
240..245 洞穴系 v1（Calcite..CaveOre，共 6 个）
246..255 自然系 v1（Gravel..Permafrost）——  10 个全满
```

**为什么 246..255 扩不了**：存档里材质 id 是**单字节**
（`savegame.cpp` 的 journal 记录 `jput(mat)`，`mat` 是 `uint8_t`），
**255 就是天花板**，没有更高的 id 可分。

**为什么 220..229 划出来是安全的**：纹理 id 是 `textures.cpp` **按文件名排序从
`MAT_TEX_BASE`(16) 往上**分配的（`tex_load_all()`），仓库里默认只有 4 张纹理。
保留顶端 10 个**不改变任何 ≤204 张纹理的用户已有的 id**（他们的 brick 还是 16、
checker 还是 17…）。唯一受影响的是"目录里有 >204 张 .ppm"的用户，实际不存在。
代价：用户纹理上限从 214 降到 **204**（`MAX_TEX` 214 → 204）。

**本分支的 id 分配（与洞穴系对齐）**：

| id | 归属 | 用途 |
|---|---|---|
| 15 | 雪 | `SnowLayer`（薄雪层 / 松雪，depth 0.5） |
| 239 | 雪 | `WetSnow`（湿雪 / 脏雪，P4 用） |
| 240..245 | 洞穴系 v1 | Calcite / Flowstone / CaveMoss / GlowFungus / CaveLichen / CaveOre |
| **220..229** | **共享池** | 内建扩展区 v2：10 个位置，雪与洞穴系**要申请**，优先给已经进存档的分支 |

> `materials.h:15-18` 现在写的是"16..245 is reserved for texture materials"，
> 这与 `core_types.h:110` 的 `MAT_TEX_MAX = 229` **自相矛盾**。
> 改成新布局时，这句话要一起改（见附表与 §2.3.6）。

GPU 打包（`core_types.h:158`）：`MaterialGPU` = 4 个 `float4` = **64 字节**：

```c
float4 albedo;   // rgb 表面色，w 未用
float4 emission; // rgb 自发光色，w = 强度
float4 optical;  // x ior, y frost, z MatKind, w MatFlags 位
float4 tint;     // rgb metal 反射 / dielectric 穿越染色
```

`MatFlags`（`core_types.h:147`）只用了 4 位（`SOLID/LIQUID/PLANT/NATURAL`），
**还有 4 位空闲**。

打包路径：`materials_gpu_table()`（`materials.cpp:487`）→ `renderer.cu:631` 一次性
`cudaMalloc(256 * sizeof(MaterialGPU))` + `cudaMemcpy`。**只在设备初始化时上传一次**，
所以扩字段的运行时成本为 0；代价是改 `materials.cfg` 仍需重启（现状如此）。

`materials.cfg` 的格式：一个 `[Section]` 一个材质，键有
`id / kind / color / icon_color / tint / ior / frost / emission / solid / liquid / plant / natural`。
未知键会打警告并跳过（`materials.cpp:351`）。

### 1.2 着色器（`src/render_device.cuh`）

三条后端（DDA / OptiX / RT3）**共用同一个 `renderPixel` / `tracePath`**
（`render_device.cuh:3107` / `2521`），所以着色改动只写一遍。

漫反射分支（`render_device.cuh:2809` 起）目前是**纯 Lambertian**：

```c
float3 albedo = albedoFor(w, m, hit.uv);
direct = albedo * sky.sunCol * (ndl * sky.sunI * cSh) * sun;   // 太阳 + 阴影行进
L += T * albedo * amb;                                          // 天空环境项 (+4 射线 AO)
T = T * albedo;                                                 // 漫反射弹射
```

**没有镜面瓣、没有粗糙度、没有次表面散射、没有法线扰动。**
漫反射法线 `nl` 就是体素的面法线（`hit.n`），**永远不会被扰动**。

dielectric 分支（`render_device.cuh:2699` 起）已经有 Fresnel、折射、
`frost` 抖动（`2761`）、`tint` 逐次染色（`2776`）。
**太阳阴影行进**（`2833`）已经支持"半透明介质"：水穿过时按 Beer-Lambert 的水深 `tw` 衰减，
玻璃/亚克力穿过时按 `ts` 染色。这是雪可以复用的骨架（见 §2.6）。

**denoiser 的 feature buffer**：`oAlbedo = albedoFor(w, m, hit.uv)`（`2670`）在**第一次命中**时写入，
`oNormal = hit.n`（`2667`）。ATrous 的权重函数 `atrousW()`（`renderer.cu:174`）用
颜色差 + 法线夹角 + **反照率差**三个特征。所以：

* 雪的**反照率必须写进 feature buffer**（否则雪/岩的边界会被抹平）；
* **闪烁用的扰动法线绝不能进 feature buffer**（否则 denoiser 会把闪烁当成几何边缘）。

### 1.3 物理（`src/physics/*`）

* 玩家：`player.cpp` 的 `groundFriction()`（`player.cpp:244`）读脚下的体素 → `matFriction(m)`。
  然后是一个**硬开关**：`if (gf < 0.5f)` 用 `1.5 + 9*gf` 的速率混合速度，否则用 `24`（几乎瞬时）。
  `MAT_SNOW = 0.45` 落在开关的**低摩擦一侧** → 雪地上会滑一点点。
* 刚体：`rigid.cpp:711` / `759`，接触摩擦 `0.5*(matFriction(body) + matFriction(world))`，
  另有一次地面摩擦衰减 `k = min(1, fric*9*dt)`。
* 求解器：`solver.cpp` 的 `phys::materialPhysics(mat)` 把 `matFriction`/`matDrag` 打包成
  `MaterialPhysics{friction, restitution, drag, density}`，`density` 对固体一律 2.0。
* 流体：`fluid.cpp` 的粒子系统只认 `MAT_WATER` 和 `MAT_SAND`
  （`fluid.cpp:233`、`:264`），沙走"落沙"格子 CA（`stepSand`），水走球-粒子。
  源头是 `World::waterSources`（玩家放的水块），自然水体不是源头。
* 碎屑：`debris.cpp` → `phys::stepDebris`。
* **刚体没有任何塑性/形变概念**：`VoxelBody.cells` 是刚性的 `uint8_t` 数组，
  质量/惯量是盒模型。

### 1.4 地形 / 天气 / 编辑层

* 极地生物群系：`terrain.cpp:343`（ICE_SHEET，`depth<=1` → `MAT_SNOW`）、
  `:347`（TUNDRA，`depth==0` → 冷则 `MAT_SNOW`）、`:367`（PEAK，`h>=92` → `MAT_SNOW`）。
  **雪现在是整块（1.0 单位）的 `MAT_SNOW`。**
* **地表细化**：`terrain.cpp:419` 的 `refineSurfaceCell()` 已经会把"地表穿越的大块"
  拆成 0.5 单位的中块层（每层 4×4 小块），层数由双线性插值的列高决定。
  但它只在 `terrain.cpp:1141` 的条件
  `flat < 0.5f && topSolid >= SEA_LEVEL - 1` 下启用 —— **雪地/冻土目前不享受地表细化**。
* 中块的加速结构现成：`world.cpp:614` 的 `mediumMask()`（8 个 4×4×4 组的占用位图），
  渲染器的 `traceSubCell()`（`render_device.cuh:99`）据此跳空组。
* 存档：sub-grid 在 chunk-local pool 里，`Chunk::sub` + `Chunk::subdiv[]`，
  `serializeChunk()`（`savegame.cpp:113`）自包含地写进 set 文件 → **中块雪的存档零成本**。
* 天气：`weather.cpp` 有 `W_SNOW`（冷过云 + 降雪，降水率 60/s），
  `precip = 2`；极地群系的天气权重里雪占 0.30。
  **天气系统没有"温度"输出**，所以目前无法驱动融化。
* 降水粒子：`main.cpp:1693` 的 `weatherPrecip()` 生成雪粒子（`-1.6` 的下落速度，
  尺寸 0.09，寿命 7 s）。
* 编辑层：物品目录在 `ui_game.cpp:22` 的 `CATALOG_BUILTIN`，
  放置尺寸 `BSIZE_LARGE(1.0) / BSIZE_MEDIUM(0.5) / BSIZE_SMALL(0.125)`（`main.cpp:1155`）——
  **玩家已经能放 0.5 厚的雪块**。

### 1.5 三张钩子表：现在有什么 / 缺什么

| 层 | 现在提供的钩子（位置） | 缺什么 |
|---|---|---|
| 材质表 | `MaterialDef` 的 4 个光学字段（`materials.h:26`）；`matFriction`/`matDrag`（`materials.cpp:234`）；`materials.cfg` 的可编辑格式（`materials.cpp:306`）；`materials_gpu_table`（`materials.cpp:487`） | 没有"颗粒介质"这一类；没有镜面/粗糙度；没有次表面参数；没有"光学厚度"；`tint`/`ior`/`frost` 在漫反射分支闲置 |
| 着色器 | 纯 Lambert 漫反射（`render_device.cuh:2809`）；dielectric 的 Fresnel/折射/`frost`/`tint`（`:2699`）；半透明阴影行进（水深 `tw` + 染色 `ts`，`:2833`）；feature buffer 的 albedo/normal（`:2667`、`:2670`）；ATrous 的三特征权重（`renderer.cu:174`）；`vnoise3`/`fbm3` 程序噪声（`render_device.cuh:580`） | 没有漫反射的镜面瓣；没有法线扰动；没有次表面项；漫反射的阴影行进只会"挡住"太阳，不会"穿过"半透明介质 |
| 物理 | `matFriction`/`matDrag` 两个标量（`materials.cpp:234`）；`phys::materialPhysics`（`solver.cpp:36`）；玩家的地面摩擦读取（`player.cpp:244`）；刚体接触的 Coulomb 摩擦（`rigid.cpp:711`、`:759`）；流体的水/沙两套行为（`fluid.cpp:220`、`:405`） | 摩擦没有"状态"维度（压实/松雪）；没有下陷；刚体没有塑性；流体不认雪；天气没有温度 |


---

## 2. 光学设计

### 2.1 雪的视觉本质 → 渲染器里的落点

| 物理事实 | 渲染器里的表现 | 实现手段 | 成本 |
|---|---|---|---|
| 高反照率 0.8~0.9 | 亮 | `color` | 0 |
| 致密细颗粒介质 → 多次散射 → **明暗对比变平** | 阴影里的雪不像石头那么黑， terminator 变软 | **wrap diffuse**：`(ndl + w)/(1+w)`，`w=0.35` | 1 次加法 |
| 前向散射 → **掠射角白化** | 远处/侧看的雪边缘发亮发白 | **宽镜面瓣**（GGX，roughness 0.45，F0 由 ior=1.31 推出 = 1.8%） | 1 次 GGX |
| 冰晶取向随机 → **闪烁/ glitter** | 阳光下的雪有星星点点的亮斑 | **哈希微法线 + 窄 GGX**（roughness 0.06）+ 距离淡出 | 1 次哈希 + 1 次 GGX |
| 薄处透光 → **薄雪边缘发亮、厚雪不透** | 雪堆的迎光边缘半透明 | **厚度相关的透射项**：`albedo*tint*exp(-sigma*depth)*max(0,-ndl)` | 1 次 exp |
| 多次散射吸收红光 → **阴影偏蓝** | 阴影里的雪是蓝的 | 天光环境项本来就是蓝的；直射项保持中性 | 0 |

**没有一项需要新的光线**：没有阴影射线、没有探测、没有体积积分。
这是把"厚度"做成**材质常数**（而不是几何测量）的直接回报。

### 2.2 厚度：A / B / 两者结合

`MAT_SNOW` 现在是整块（1.0 单位）的实心方块，"薄雪盖在草地上"和"厚雪堆"完全一样。
三种候选：

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **A. 整块雪** | `MAT_SNOW` 填满一格 | 零改动 | 厚度恒为 1，薄/厚无区别；没有轮廓层 |
| **B. 中块雪层** | 地面材质 + N 层 0.5 的 `MAT_SNOW` 中块 | 厚度进几何 → 轮廓、台阶、物理、存档全都免费；`refineSurfaceCell` 已有 | 光学上要**测**厚度（探针）才有"薄厚不同"；三条后端的探针实现不同 → 像素一致性风险 |
| **C. 每体素可变雪厚** | 新增逐体素数组 | 最灵活 | 新数组 + 改存档格式 + GPU 上传 + 同步；为了一个材质 id 已经能表达的状态 |

**决策：B + A 结合，厚度由两条来源分工负责。**

1. **光学厚度 = 材质 id**（`MaterialDef::depth`，单位 = 世界单位）。
   透射率 = `exp(-sigma * depth)`，纯解析，三条后端逐像素一致。
   → 需要两个雪材质：**厚雪**（`MAT_SNOW = 13`，depth 1.0）与**薄雪层**（新 id 15，depth 0.5）。
2. **几何厚度 = 中块层**（B）：地形生成在极地群系把地表穿越大块拆成
   "下层地面 + 上层雪"，雪层 0.5 或 1.0 单位厚（层数由局部列高决定：
   山脊露地、洼地积雪）。它负责**轮廓**（半级台阶）、**玩家下陷深度**和**存档**，
   光学上与材质的 `depth` 对齐（0.5 层用 id 15，1.0 层用 id 13）。
3. **拒绝 C**：状态（松雪 / 压实雪）用**材质 id 表达**就够了
   （`SnowLayer` → 压实后变成 `Snow`），不需要逐体素状态数组。

> 为什么不干脆"几何即厚度、渲染器去测"？
> 因为测厚度要么加探测（DDA 里多一次行进，且 OptiX/RT3 的网格路径要另写一份，
> `rt3_material_test` 要求 RT3 与 OptiX 的平均误差 < 0.5/255），
> 要么把厚度塞进阴影行进（会牵扯 `traceScene` 的 medium 语义，
> DDA 的"走出介质"与 OptiX 的"进出两个面"在记账上不一致，见 §5 风险 4）。
> 材质常数把这两类风险全部消掉，代价只是"同一个 id 的雪厚度固定"——
> 而这正好和"薄雪层 / 厚雪块"两个 id 一一对应。

### 2.3 新增字段的完整定义

#### 2.3.1 `MaterialDef`（`src/materials.h`）

```c
struct MaterialDef {
    ... 现有字段 ...
    // ---- 光学 v2：颗粒介质（granular media）
    float sigma  = 0.f;   // 颗粒体的消光系数，1/世界单位。0 = 不是颗粒介质
    float depth  = 0.f;   // 光学厚度，世界单位（整块雪 1.0，半层雪 0.5）
    float sheen  = 0.f;   // 掠射光泽强度（宽镜面瓣的倍率）
    float sparkle= 0.f;   // 晶体闪烁强度（微面元法线抖动幅度）
    float wrap   = 0.f;   // 漫反射 wrap（多次散射导致的 terminator 软化），0 = 纯 Lambert
};
```

语义与单位：

* `sigma`：**艺术夸张值**。真实雪对可见光的消光系数约 10³~10⁴ /m（平均自由程 ~0.1~1 mm），
  0.5 m 厚的雪光学深度是 10³ 量级 → 物理上**完全不透明**。游戏里需要"薄雪能透光"，
  所以取 **3.0 /单位**，比物理值小约 3000 倍。取 3.0 时：0.5 层透射 `exp(-1.5)=0.223`，
  1.0 块 `exp(-3)=0.0498`，两者 **4.5 倍**的对比——刚好能在截图里读出来，
  又不至于让厚雪块"发亮"。
* `depth`：**必须与几何厚度一致**，否则透射项和轮廓会互相打脸。
  写错时的表现是"薄雪层看起来比厚雪块还厚"，很容易在对比图里发现。
* `sheen`：镜面瓣整体倍率。0 = 纯 Lambert（其余材质保持现状）。
* `sparkle`：微法线抖动幅度，同时决定"闪烁密度"。
* `wrap`：`ndl_wrap = (ndl + w) / (1 + w)`，`w=0` 时严格等于 Lambert；
  `w=0.35` 时 terminator 外扩 `asin(0.35) ≈ 20.5°`，
  且 `ndl=1` 处仍严格等于 1（**峰值亮度不变**，只是把暗部抬起来）。

结构体从 80 字节涨到 100 字节（256 项的表 = 25 KB），无影响。

#### 2.3.2 `MaterialGPU`（`src/core_types.h`）

> `MaterialGPU` **不在** `renderer.h` 里：`renderer.h` 现在只是个伞形头
> （`#include "core_types.h" / "atmo.h" / "rt_api.h"`），真正的结构体在 `core_types.h:158`。
> 改它的时候记得 `rt_api.h` 的 `WorldGPU::mats`（`rt_api.h:134`）是指向它的指针，
> 类型变了不需要改 `rt_api.h`，但 `src/rt3/rt3_backend.cu` 与 `rt3_mesh_bench.cu`
> 各自持有 `MaterialGPU` 数组，编译期会一起报。

```c
struct MaterialGPU {
    float4 albedo;   // rgb 表面色，w = 漫反射 wrap（0 = 无 wrap；旧代码写 1，必须改成 0）
    float4 emission; // rgb 自发光色，w = 强度
    float4 optical;  // x ior, y frost, z MatKind, w MatFlags 位
    float4 tint;     // rgb metal 反射 / dielectric 穿越 / 颗粒介质透射染色
    float4 media;    // x sigma, y depth, z sheen, w sparkle
};
```

* **64 → 80 字节**，GPU 表 16 KB → 20 KB（一次性上传，无运行时成本）。
* `albedo.w` 原本就是"未用"槽位，用来放 `wrap`（**注意：`legacyMaterial()` 里所有
  `make_float4(r,g,b,1.f)` 的 `w` 都要改成 0**，否则老路径会得到 wrap=1 的诡异着色）。
* `optical.w` 的 `MatFlags` 增加一位：

```c
MF_GRANULAR = 1 << 4,  // 颗粒介质：启用 wrap / sheen / sparkle / 透射项
```

  4 个空闲位用掉 1 个，还剩 3 个。**开关用标志位**（着色器里一次整数位测试，
  比浮点比较更省），判定规则自动派生，见 §2.3.3。

#### 2.3.3 `materials_gpu_table()`（`src/materials.cpp:487`）

```c
m.albedo = make_float4(d.color[0], d.color[1], d.color[2], d.wrap);   // ← w 改成 wrap
m.media = make_float4(d.sigma, d.depth, d.sheen, d.sparkle);          // ← 新增
```

* **未定义 id 的兜底**（`materials.cpp` 末尾那段循环）必须同步改：
  `albedo.w = 0`、`media = (0,0,0,0)`、`optical.w` 不带 `MF_GRANULAR`。
* `flags` 的组装处（`m.optical = make_float4(d.ior, d.frost, kind, flags)`）
  要加上 `MF_GRANULAR`。**判定规则：`kind == MK_DIFFUSE && sigma > 0` ⇒ 颗粒介质**，
  打包时自动置位——不新增 `MaterialDef` 字段、也不新增配置键，少一处可能不一致的地方。
  代价：想单独关掉消光（`sigma = 0`）会连同 wrap / sheen / sparkle 一起关掉；
  接受这个代价（它们本来就是一个整体），换来"配置里只有一个真相"。
  → 结论：**自动判定，不加字段、不加键**。

#### 2.3.4 上传路径

`renderer.cu:631` 用的是 `256 * sizeof(MaterialGPU)`，**扩字段自动跟随**，
`renderer.cu` 不需要改。RT3 后端从同一个 `d.mats` 取表（`rt3_backend.cu:825`），
`rt3_mesh_bench.cpp:170` 自己建表 → 也要跟着 `materials_gpu_table()` 走，自动一致。

#### 2.3.5 `materials.cfg` 的新键

```
# Optical keys (v2):
#   sheen      0..N   grazing specular strength (granular media)
#   sparkle    0..N   crystal glitter strength (granular media)
#   wrap       0..1   diffuse wrap, softens the terminator (granular media)
#   sigma      0..N   extinction of the granular body, 1/unit
#   depth      0..N   optical thickness of the granular body, world units
```

`applySection()`（`materials.cpp:306`）加 5 个分支；`writeDefaultFile()`
（`materials.cpp:368`）的表头注释 + 每材质的输出加同样的 5 行（仅在非 0 时输出，
和 `frost`/`emission` 的写法一致）。

#### 2.3.6 `materials.cfg` 的表头与"老文件"问题

生成的表头里有 id 区间说明，而**用户磁盘上已有的 `materials.cfg` 不会被更新**：
`materials_load()`（`materials.cpp:439`）只在文件**缺失**时调 `writeDefaultFile()`。
所以老用户的 cfg 里那段区间注释会一直是旧的（"16..245 保留给纹理"之类）。

**决策：只提示，不重写。**

* 生成的头部加一个**版本标记行**（`# id-map: v2`），以及**最终版**区间表：

```
# id-map: v2
#   1..14    built-ins (never move - existing saves reference them)
#   10       SUBDIV marker, not a material
#   15       SnowLayer - the thin snow layer (a free slot next to the built-ins)
#   16..219  reserved for texture materials (textures/*.ppm, up to 204 of them)
#   220..229 built-in extension zone v2 (shared pool; ask before taking one)
#   230..238 the tree series (trunks + per-species foliage)
#   239      WetSnow - the snow series' second entry
#   240..245 the cave series v1 (Calcite, Flowstone, CaveMoss, GlowFungus, CaveLichen, CaveOre)
#   246..255 the natural series v1 shipped with the game
```

  （`materials.h:14-18` 的头注释用同一张表；两边措辞必须一致。）
* `materials_load()` 读到文件但**没看到** `# id-map: v2` 时，往 stderr 打**一行**提示：
  `materials.cfg 的 id 区间注释已过期（15=SnowLayer, 239=WetSnow, 240..245=洞穴系）；
   删除该文件可重新生成`；
* **绝不自动重写文件** —— 用户的 `materials.cfg` 里有他们的自定义材质，
  重写会把它们抹掉。解析器本来就忽略注释，所以老文件**功能上完全正常**，
  只是注释过时。

同一份区间表在**三处**必须一致：`src/materials.h:15-18` 的头注释、
`src/materials.cpp:368` 的生成模板、以及仓库根目录里现存的 `materials.cfg`。
（本分支上 `materials.h` / `materials.cpp` / `materials.cfg` 的这三处由我统一改，
洞穴系那一侧不要动，避免两边改同一段文本。）

### 2.4 参数表

| 键 | `Snow`（13，厚雪/压实雪） | `SnowLayer`（15，**新**，薄雪层/松雪） | 为什么 |
|---|---|---|---|
| `kind` | diffuse | diffuse | 颗粒介质是漫反射的**子类**，不新开 `MatKind`（kind 是热路径上的分支；`MK_*` 只有 4 个，扩一个要改所有 `kind ==` 判断） |
| `color` | `0.88 0.91 0.96` | `0.91 0.94 0.98` | 干雪实测反照率 0.80~0.90；新雪粉最亮最白，压实雪略暗略灰。**比现在的 0.92/0.94/0.97 略降**，现在的值偏亮偏蓝，没有"雪的粗糙感" |
| `icon_color` | `0.86 0.90 0.96` | `0.90 0.93 0.98` | UI 图标跟 albedo 走，但压实雪要能一眼看出区别 |
| `ior` | `1.31` | `1.31` | **真雪的折射率**（冰 = 1.31）。推出 F0 = ((1-1.31)/(1+1.31))² = **1.8%**，正好是雪/冰在正入射的镜面反射率 |
| `tint` | `0.86 0.95 1.00` | `0.86 0.95 1.00` | **穿过雪体的光的颜色**：红光在雪里被优先吸收 → 透射光偏蓝。这是"雪阴影偏蓝"的物理来源 |
| `frost` | `0` | `0` | **不复用**（见 §5 风险 5） |
| `sheen` | `0.30` | `0.45` | 宽镜面瓣的倍率；松雪粉的晶体更松散 → 掠射更亮 |
| `sparkle` | `0.45` | `0.85` | 闪烁幅度；松雪粉闪得厉害，压实雪几乎不闪 |
| `wrap` | `0.35` | `0.45` | terminator 外扩 20°/27°；松雪粉更"平" |
| `sigma` | `3.0` | `3.0` | 消光系数（艺术值，见 §2.3.1）。两者相同 → 薄/厚的差异**只**来自 `depth`，模型干净 |
| `depth` | `1.00` | `0.50` | 整块 vs 半层。透射率 0.0498 vs 0.223（**4.5 倍**）。**必须与几何厚度一致**（压实脚印是有意的例外，见 §3.2） |
| `solid / natural` | 1 / 1 | 1 / 1 | 都是自然系固体 |
| `matFriction` | **0.45** | **0.30** | 厚雪/压实雪抓地；松雪粉更滑（踩上去先陷再滑） |
| `matDrag` | 0.30 | 0.30 | 雪天空气阻力（现有值，够用） |
| `matSink`（新） | **0.05** | **0.22** | 下陷深度（世界单位）。压实雪几乎不下陷，松雪粉陷进去 22 cm |

### 2.5 着色模型（伪代码）

在 `tracePath()` 的漫反射分支里，`kind != MK_METAL && kind != MK_DIELECTRIC` 之后：

```c
const bool gran = (unsigned)md->optical.w & MF_GRANULAR;
if (!gran) { /* 现有代码一字不动 */ }
else {
    const float ior    = md->optical.x;        // 复用：1.31 → F0
    const float wrapv  = md->albedo.w;         // 复用：0..1
    const float sigma  = md->media.x, depth = md->media.y;
    const float sheen  = md->media.z, spark   = md->media.w;
    const float3 V    = -ray.d;                // 指向相机的方向

    // 1) 多次散射 → 扁平化：wrap 后的余弦
    const float ndlw = clampf((ndl + wrapv) / (1.f + wrapv), 0.f, 1.f);

    // 2) 掠射白化：宽 GGX 镜面瓣，F0 由 ior 推出
    const float F0 = sqr((1.f - ior) / (1.f + ior));          // 1.31 → 0.018
    float3 spec = ggx(nl, V, sky.sunDir, 0.45f) * F0 * sheen
                * sky.sunCol * sky.sunI * sun;                // sun = 阴影可见性

    // 3) 晶体闪烁：位置哈希的微法线 + 窄 GGX
    //    哈希必须量化到 0.25 单位网格，否则 DDA/OptiX/RT3 之间 1 ulp 的
    //    命中点差异会翻成完全不同的微法线 → 三后端像素不一致
    uint32_t hs = hash3(floorf(hit.pos * 4.f));
    float3 nm = norm3(nl + (rnd3(hs) - 0.5f) * spark);
    //    距离淡出：footprint 超过"晶簇尺寸"后闪烁应当并入平均光泽
    const float foot = len3(hit.pos - opts.camPos) * opts.pixAngle;
    const float sfade = 1.f / (1.f + sqr(foot / 0.25f));
    spec += ggx(nm, V, sky.sunDir, 0.06f) * F0 * spark * sfade
          * sky.sunCol * sky.sunI * sun;

    // 4) 薄层透光（背光面）：厚度相关的透射
    //    注意：**不乘 sun**（背光时阴影射线被雪体本身挡住，sun = 0，
    //    乘上去会把透射项整个抹掉）。代价：树荫里的雪边缘也会发光（v1 接受）。
    const float trans = expf(-sigma * depth);
    float3 sss = albedo * tint * trans * fmaxf(0.f, -ndl) * sky.sunCol * sky.sunI;

    // 5) 合成
    direct = albedo * sky.sunCol * (ndlw * sky.sunI * cSh) * sun + spec + sss;
}
```

要点：

* **不新增任何光线**。闪烁复用漫反射那一条阴影射线（阴影可见性当成近似的镜面可见性，
  抖动幅度只有几度，误差可忽略）。
* **透射项不乘阴影可见性**（见上面代码里的注释）：背光面的阴影射线被雪体本身挡住，
  `sun = 0`，乘上去等于没有次表面。代价是"树荫里的雪边缘也会发光"，
  v1 接受；要修就得给透射项单独发一条阴影射线（代价 +1 条光线，P4 再考虑）。
* **阴影行进完全不动**：雪在阴影行进里仍然是"不透明遮挡物"。
  这意味着雪下面的地面是**全黑**的——这是 v1 的已知取舍（"薄雪透出地面色"要等 P4 的半透射）。
* **环境项**：`L += T * albedo * amb` 不变。天光本来就是蓝的，
  雪的"蓝阴影"由它自然给出；直射项保持中性（阳光下的雪是白的）。
* **feature buffer**：`oAlbedo` 仍写平直 albedo；`oNormal` 仍写几何法线 `hit.n`
  （**闪烁的微法线不进 feature buffer**，否则 denoiser 会把闪烁当成边缘保护而放大它）。

### 2.6 雪与"半透明阴影行进"的关系（为 P4 铺路）

渲染器已经有"太阳穿过介质"的骨架（`render_device.cuh:2833`）：水按 Beer-Lambert 的水深 `tw` 衰减，
玻璃按 `ts` 染色。雪的透射可以套同一个骨架：

* 太阳阴影射线从着色点出发，**走进雪体**（背光面）→ 记录在雪里走过的距离 `dSnow`；
* 透射 = `exp(-sigma * dSnow)`，染色 = `tint`；
* 这比"材质常数 depth"更精确（它测的是**沿太阳方向**的实际厚度），
  但代价是：阴影行进要认识"颗粒介质"这种非电介质，
  而 DDA 的 `traceScene(..., medium)` 语义是"同材质即内部面、走出时报告出射面"，
  OptiX/RT3 的网格路径则是"进一个面 + 出一个面"，**两边的记账不同**。
  → **P4 才做，且必须先解决记账一致性**（见 §5 风险 4）。

### 2.7 雪能用纹理材质 / 程序化噪声吗？

**不能把雪做成纹理材质。** `textures/*.ppm` 对应的 id（16..219）**根本不在材质表里**：
`tex_load_all()`（`textures.cpp:88`）只加载像素，`materials.cpp` 没有为这些 id 建 `MaterialDef`
（GPU 表里它们走"未定义 → quartz 兜底"），而 `materials.cfg` 的解析器
`idReserved()`（`materials.cpp:300`）**明确拒绝纹理区间的 id**（现在 16..219，
外加内建扩展区 220..229）。
→ 纹理材质拿不到 `sigma/depth/sheen/sparkle/wrap`，也就无法是颗粒介质。

**而且纹理是错的工具**：雪的关键细节（晶体闪烁）是**亚像素**的（真实的雪晶 ~1 mm，
一个体素是 125 mm），而 `textures/` 里的是像素画（最近邻采样，`render_device.cuh:2155`），
贴一张噪声图只会得到"糊掉的噪点"，既不闪也没有高频信息。

**程序化细节的正确位置是着色器**：

* 闪烁的微法线：位置哈希 + 窄 GGX（§2.5），量化到 0.25 单位网格；
* 大尺度的雪面起伏（风蚀的 sastrugi、雪檐）：渲染器里已经有 `vnoise3`/`fbm3`
  （`render_device.cuh:580`、`:592`），P2 之后可以拿来扰动**几何**（不是法线），
  让雪面不是一块死板；
* 想要"脏雪""被风吹实的雪"这类变体：**在 `materials.cfg` 里加新的 section**
  （比如 `[DirtySnow] id = 239`），而不是加纹理 —— 这正是材质表设计的用意。

### 2.8 与大气/天光的耦合（`src/atmo.h`）

* **环境项**：`L += T * albedo * amb`，`amb = sky.ambientSky`（Eclipse 模型）
  或一个昼夜插值的半球色（`render_device.cuh:2936`）。
  **雪的"蓝阴影"直接来自这里** —— 天光本身就是蓝的，雪的高反照率把它原样放大。
  v1 不需要额外处理。
* **雾**：`atmo.h` 的 `AtmoParams::snowStorm` 已经在雪暴里给大气加冷色偏
  （`render_device.cuh:2422` 的 `stormTint = lerp3(..., (0.70,0.85,1.05), snowStorm)`）。
  这是现成的钩子：雪暴里的空气本身就有蓝灰色散射，雪在这种环境里应该是**偏冷**的，
  不需要额外改。
* **次表面与天光**：v1 的透射项只由**太阳**驱动
  （`albedo*tint*exp(-sigma*depth)*max(0,-ndl)*sunCol*sunI`）。
  天光其实也会进雪体再从边缘出来（`amb * exp(-sigma*depth) * max(0,-ndl)`），
  这是 P4 的加项（一次乘加，代价可忽略，但它让"阴天里的雪堆边缘"也有透光感）。
* **注意耦合的反面**：雪的 albedo 高（0.9）→ 雪地会把大量天光弹回天空，
  形成"雪原比地面亮"的环境光反馈。渲染器的 GI + 探针缓存（`world.cpp` 的 probe）
  会自然处理这一点，**不需要特判**。

### 2.9 怎么验证"看起来像雪"

#### (a) 离线对比图（`src/test_render.cpp` + `build/cmpppm.py`）

`src/test_render.cpp` 已经能写 PPM（`/tmp/rt_<name>.ppm`），`build/cmpppm.py` 给出
平均误差和 ≥32 的像素数。改造方案：

1. 在 `w.buildDemo()` 之后加一个 **snow 场景**：
   * 一块 16×16 的雪地（大块 `MAT_SNOW`，另外一小块用中块 `MAT_SNOW_LAYER` 铺 0.5 层）；
   * 一堵 1.0 厚的雪墙（背光面 → 检验透射项）；
   * 一块压实雪（`MAT_SNOW`）和一块松雪（`MAT_SNOW_LAYER`）并排（检验薄厚差异）；
   * 相机高度 1.6 单位、太阳高度角 12°（低太阳 → 掠射光泽 + 背光边缘）。
2. 渲染前后各存一张，`cmpppm.py` 报告差异；同时**人工看图**——
   数字只能证明"变了"，"像不像雪"要看图。

#### (b) 三后端一致性（`src/rt3/rt3_material_test.cpp`）

把 `MAT_SNOW` 和新的 `MAT_SNOW_LAYER` 加进 `kBuiltin[]`（`rt3_material_test.cpp:42`）。
判据（该文件 `:224`）：**RT3 vs OptiX 平均误差 < 0.5/255 且 ≥32 的像素 ≤ 2 个**。
这是"新字段没有引入后端差异"的回归闸门。
→ **闪烁的哈希必须量化**（§2.5），否则这一条必挂。

#### (c) 数值断言（新增 `src/test_snow.cpp`，或并进 `voxelwatertest`）

在同一张 128×96 的雪地截图上做统计（用 `rt_pixels()` 读回）：

| 断言 | 阈值 | 检验的东西 |
|---|---|---|
| 正入射处（`ndl≈1`）的亮度 / 参考 Lambert 白（albedo 0.88） | 1.00 ~ 1.06 | wrap 不改变峰值 |
| `ndl=0` 处的亮度 / 峰值 | **≥ 0.20**（Lambert 是 0） | 扁平化生效 |
| 掠射 80° 的亮度 / 正入射（同场景同太阳） | **≥ 1.15**（含天光项，阈值保守） | 掠射白化生效 |
| 雪面像素亮度的**标准差** / 同亮度平面白面 | **≥ 3×** | 闪烁生效 |
| 雪面亮度的 **P99 / 中位数** | **≥ 3×** | 闪烁不是均匀噪声，是稀疏亮斑 |
| 背光面的亮度：薄层(0.5) / 厚块(1.0) | **≥ 3×**（模型给 4.5×） | 厚度透射生效 |
| 薄层与厚块的 `depth` 与几何厚度一致 | 相等 | `depth` 不许写错 |

#### (d) 物理断言（并进 `src/physics/test_particle_physics.cpp` 或新测试）

| 断言 | 阈值 |
|---|---|
| 站在 `SnowLayer` 上时，脚底陷入地面的距离 | 0.20 ~ 0.24 单位 |
| 站在 `Snow`（压实）上时 | ≤ 0.06 单位 |
| 松雪上的水平滑行距离（5 u/s 起步、松手） | 0.8 ~ 1.6 单位（冰是 ~2.7，冰块 `friction 0.04`） |
| 压实雪上的滑行距离 | 0.3 ~ 0.8 单位 |
| 松雪中的水平速度上限 | ≤ 行走速度的 0.8 倍（阻力生效） |

---

## 3. 物理设计

### 3.1 摩擦："低摩擦但不是冰"

现状：`matFriction(MAT_SNOW) = 0.45` → 玩家控制走 `gf < 0.5` 的低摩擦分支，
速率 `1.5 + 9*0.45 = 5.55 /s`（时间常数 0.18 s），5 u/s 松手后滑行 ≈ `v·τ = 0.9` 单位。
冰（`MAT_ICE`, friction 0.04）→ 速率 1.86 /s（τ = 0.54 s）→ 滑行 ≈ 2.7 单位。
**所以现在"雪 vs 冰"已经能区分，但"松雪 vs 压实雪"不能**——因为标量只按 id 给一个数。

**设计决策：**

1. **不引入随速度变化的摩擦**（`matFriction(id, speed)`）。
   理由：雪的手感差异来自**状态**（松/实/冰），不来自速度；
   而"状态"用材质 id 表达后，`matFriction` 保持成一个**纯函数**，物理热路径
   （`matFriction` 在 `rigid.cpp` / `player.cpp` 的接触循环里每帧调用几万次）
   完全不受影响。真要按速度调，最省事的做法是让**上层的接触求解**用不同的
   `c.friction`，而不是改材质的固有属性。
2. **新增两个雪材质，把"状态"编码进 id**：
   * `Snow`（13，厚/压实）：`friction 0.45`、`sink 0.05`
   * `SnowLayer`（15，松/薄）：`friction 0.30`、`sink 0.22`
   两者都远高于冰（0.04）→ "滑，但不自由滑" ✔。
3. **玩家脚下材质要读"最上面那一层"**：现在的 `groundFriction()`
   （`player.cpp:244`）读 `p.pos.y - 0.06` 处的体素。
   玩家站在 0.5 厚的雪层上时，脚在雪层**内部** → 读到的就是雪 ✔；
   但陷进雪里之后这个采样点仍在雪里 ✔；站在压实雪上读到 `Snow` ✔。
   → **现有代码天然正确，不用改**。

### 3.2 下陷与压实

**下陷（v1 就要做）**：现在雪是实心体素，玩家站在上面像站在石头上。要"踩上去轻微下陷"，
需要允许玩家**进入**颗粒介质。

* 新增 `matSinkDepth(id)`（host 侧，0 = 不陷）：`Snow` 0.05、`SnowLayer` 0.22。
* `player.cpp` 的 `moveAxis()`（`player.cpp:116`）：碰撞求解遇到**软**材质时，
  不把玩家推出格子，而是把脚底停在 `cellTop - sinkDepth`；
  水平方向**不阻挡**（推着雪走），只施加阻力。
* 可下陷深度受**实际雪层厚度**限制：玩家物理本来就读体素，
  向下量一下脚下还是不是雪即可（最多 4 个小格 = 0.5 单位）。
* **阻力**：脚下在颗粒介质里时，`wishSpeed *= (1 - 0.30 * softFraction)`，
  并加一个水平阻尼 `v.xz -= v.xz * (2.0 * softFraction) * dt`。
  → 走在松雪里比走在石头上慢约 25%，且"推得动但费劲"。
* **落地**：陷进雪里时垂直速度应该被"吸住"而不是弹一下 → 落雪时的垂直阻尼更大。

**压实 / 脚印（P3）**：

* 状态仍然用材质 id 表达：`SnowLayer`（松）→ 压实后变成 `Snow`（实）。
  **不需要新的逐体素数组**，也不需要改存档格式：体素里本来就存着材质 id，
  写进去就随 chunk 序列化走了。
* 触发：玩家在 `SnowLayer` 上静止/行走累计超过阈值后，把脚下那一格（或 2×2 格）
  的材质改成 `Snow`。写入用 `save_journal_small()`（`savegame.h:96`，已存在）。
* **代价**：一步一脚印 = 每步一条 journal 记录。走 1000 步压实约 200 格 ≈ 4 KB。
  journal 在存档时会被 bake 进 set 文件（`savegame.cpp` 的 `writeSetMerged`），
  所以不会无限增长。**但**这是 P3 才引入的写放大，要在压测里盯住。
* 视觉：压实后的格子换成 `Snow` → 更暗（0.91→0.88）、**闪烁大幅减少**（0.85→0.45）、
  摩擦更高 → **脚印在画面里看得见**，走路路线会"压出一条更实更哑光的道"。
* **有意的不一致**：压实把 0.5 层的雪按厚雪（`depth = 1.0`）着色，
  于是压实处**比周围更不透明**——这正是"压实"该有的样子；
  代价是这里 `depth` 与几何厚度不再相等（§2.3.1 的规则被有意打破一次）。
  **不为此再开一个材质 id**：雪分到的只有 **15 和 239** 两个（240..245 归洞穴系），
  239 留给"湿雪/脏雪"这种真正需要的变体。

### 3.3 融化与结冰

现状：`weather.cpp` **没有温度输出**；`terrain.cpp` 的 `Climate::temp` 是**地形生成期**的
气候场（0..1），不是运行时温度。要驱动融化必须先补一个运行时温度。

**P4 方案：**

1. `WeatherSystem` 增加 `float temperature`（摄氏度，-25 ~ +30），
   和其它输出一样在 `update()` 里按 biome + 天气混合：
   极地群系基准 -8℃，`W_SNOW` 时 -15℃，晴天 +5℃；温带 +18℃……
   `atmo.h` 的 `AtmoParams` 已经有 `snowStorm` 之类的字段，可以顺手加一个 `temperature`。
2. **融化**：一个慢速的"融化 pass"，每 0.5 s 处理玩家附近（半径 40 格，
   和流体模拟的 `ACTIVE_RADIUS` 一致）的雪格子：
   `temperature > 0` 时按 `rate = (T - 0) * k`（例如 0.02 格/s）把雪变成水。
   → **必须限制在玩家附近**，否则全世界每帧扫一遍。
3. **落到流体系统**：融化的水写成 `MAT_WATER` 的**小格**。
   现有的流体模拟以**大格**为源（`fluid.cpp:220` 的 `convertSources`：一个大格 = 512 个粒子），
   半格厚的雪层融掉只有 64 个小格 → 直接注册成水源会把整个大格变成 512 个水粒子，
   **淹掉整块地**。所以：
   * P4 先做成"融掉的雪变成静态水体（不流动）"——简单、不会淹地形；
   * v4 再把流体模拟的源粒度从"大格"降到"小格"（`PARTICLES_PER_BLOCK` 已经是最小粒子，
     只是源的登记单位太大），让融水能顺着地形流走。
4. **结冰**：`temperature < 0` 时把水格变成 `MAT_ICE`（254，电介质）。
   现有的 `MAT_ICE` 是 `MK_DIELECTRIC`，会折射——冻湖表面会像玻璃一样反光，
   这个观感其实是对的，但**成本高**（每像素多两次折射界面）。
   P4 可以先用 `MAT_SNOW` 代替（不折射的"白冰"），或者接受折射。

### 3.4 刚体（雪堆）

* 现状：`VoxelBody.surfaceMat` = 体素数最多的那个材质 → 雪堆的摩擦/阻力
  **自动**来自 `matFriction`/`matDrag` ✔ 不用改。
* **密度**：`phys::materialPhysics()`（`solver.cpp:36`）对固体一律 `density = 2.0`，
  而雪的密度只有水的 1/3 → 雪堆会像石头一样沉进水里。
  P4 加一个 `matDensity(id)`：雪 0.6（相对于石头 2.0），其余不变。
* **塑性**：刚体**没有任何形变概念**（`cells` 是刚性数组，惯量是盒模型）。
  能做的"便宜塑性"是**压实**：一次大冲量（着地）之后，把刚体的体素从
  `SnowLayer` 改写成 `Snow`（`b.cells` 是可写的 `uint8_t` 数组），
  刚体因此变硬、摩擦变大、视觉上变暗。**几何不变形**。
  真正的"雪堆被砸扁"需要逐体素应变状态 → 归到 P5。
* **雪堆进流体**：流体模拟只认水/沙。雪堆浮起来需要 `fluidForceOnAABB`
  （`fluid.cpp`）用正确的密度 → 依赖上一条的 `matDensity`。

### 3.5 风吹雪 / 雪崩

**v1 不做，理由**：风吹雪需要 (a) 一个能搬运雪的风场、(b) 雪粒的质量交换、
(c) 地形坡度上的临界角判定。现有粒子系统（`particles.h` / `debris.cpp`）有位置/速度/寿命，
但**没有与体素的耦合**（雪粒不会堆积）。
雪崩更麻烦：需要一个"雪层沿坡面滑动"的连续介质。
→ 列入 P5，前提是 P2 的"雪层厚度"已经能表达（否则风搬不动厚度不同的雪）。

---

## 4. 最小版本 vs 完整路线

### P0 — 光学 v1（只改材质表 + 着色器）

**做什么**

1. `MaterialDef` 加 5 个字段；`MaterialGPU` 加 1 个 `float4`；`MatFlags` 加 `MF_GRANULAR`。
2. `materials.cpp`：默认值、`applySection()` 的 5 个新键、`writeDefaultFile()` 的输出、
   `materials_gpu_table()` 的打包（**含 `albedo.w` 与兜底项的修改**）。
3. `render_device.cuh`：漫反射分支加颗粒分支（wrap / sheen / sparkle / 透射）。
   `legacyMaterial()` 的 `albedo.w` 全部改成 0。
4. `MAT_SNOW` 的参数换成 §2.4 的值；新增 `MAT_SNOW_LAYER = 15`（`depth 0.5` 等）；
   `WetSnow = 239` 留给 P4（湿雪：`depth` 同 15、`sparkle` 降到 0.15、`sheen` 提高到 0.60、
   `sigma` 降到 1.5 —— 湿雪更亮、更少闪、透光更多）。
5. **id 区间重排 + 文本三处对齐**（§2.3.6）：`MAT_TEX_MAX` 229 → **219**
   （`MAX_TEX` 214 → 204）、新增 `MAT_EXT_BASE/MAX`（220..229 内建扩展区 v2）、
   `idReserved()` 额外拒绝 220..229、`catTabOf()` 给 220..229 一个归属；
   `materials.h:15-18`、`materials.cpp:368` 的生成模板、仓库根的 `materials.cfg`
   三处用**同一张区间表**；生成的头部加 `# id-map: v2` 标记行，
   `materials_load()` 见到老文件打一行 stderr 提示（**不重写用户的文件**）。
6. **v2sl 侧同步**（`tools/v2sl/`）：`constants.py` 的 `MAT_COUNT = 16` + 新 id 的名字 +
   `mat_name()` 的纹理回退加 `MAT_TEX_MAX` 上界；`scene.py` 的 `info()` 统计改用 `Counter`
   （现在的 `range(1, MAT_COUNT)` 连**树系和自然系**都统计不到）。

**不做什么**：不动地形（雪还是整块）、不动物理、不动存档格式。

**验收**

* `rt3_material_test` 把 `MAT_SNOW` / `MAT_SNOW_LAYER` 加进 `kBuiltin[]`，
  RT3 vs OptiX 平均误差 < 0.5/255（**这条不过就不算完成**）。
* §2.9(c) 的 7 条数值断言全过。
* `test_render` 的新 snow 场景出图，人工确认"白得发灰、有光泽、阳光里有闪点、
  背光边缘微微透亮"，而不是"一块白板"。
* **其它材质的像素必须逐字节不变**（`cmpppm.py` 对比改造前后的 demo 场景：
  0 个像素差异，因为颗粒分支被 `MF_GRANULAR` 标志关掉了）。
* `python3 -m v2sl.selftest` 通过（改了 `constants.py`）；
  `v2sl info` 的材质统计现在要**能数到树系/自然系/洞穴系**
  （改之前只数 1..14）。

**性能**：只加 GGX 与哈希，估 **+3~6%**（用 `voxelbench --scene demo` 背靠背测，
  取 61 帧中位数；雪场景另测）。

### P1 — 物理 v1（参数 + 下陷 + 阻力）

**做什么**

1. `matFriction` / `matDrag` 加 `MAT_SNOW_LAYER` 的分支；新增 `matSinkDepth(id)`。
2. `player.cpp`：软材质碰撞（可下陷）、下陷深度受实际雪层厚度限制、
   水平阻力与移速惩罚、落雪时的垂直阻尼。
3. `ui_game.cpp`：`MAT_SNOW_LAYER` 加进 `CATALOG_BUILTIN`（id 15 < `MAT_TREE_BASE`，
   自然系那个循环会跳过它，**必须手写一条**）。

**验收**：§2.9(d) 的 5 条断言；`particletest` 全绿。

### P2 — 地形 v1.5（薄雪层 + 几何厚度）

**做什么**

1. `terrain.cpp`：极地群系的 `columnBlock()` 改成返回**地面材质**
   （ICE_SHEET → 冰/冻土，TUNDRA → 冻土，PEAK → 花岗岩/玄武岩），
   雪的厚度交给新的 `refineSnowCell()`（`refineSurfaceCell()` 的变体）：
   * 局部列高决定地面占几层，剩下的层填雪；
   * 0.5 层 → `MAT_SNOW_LAYER`，1.0 层 → `MAT_SNOW`，0 层（露地）→ 只有地面。
   * **地表高度不变**（雪填在穿越大块内部，上表面仍是块顶）→ LOD 无缝。
2. 打开 `terrain.cpp:1141` 的细化条件对极地群系（现在只有 `topSolid >= SEA_LEVEL - 1`
   的干燥陆地参与）。
3. `terrainLODColumn()`（`terrain.cpp:1280`）的极地表面材质改成对应的雪材质。

**验收**：极地群系的截图里能看到**半级台阶**和**厚薄不一的雪**（山脊露地、洼地厚雪）；
存档大小变化 < 30%（sub-grid 的代价）；`v2sl` 能正确读出新存档。

### P3 — 压实 / 脚印

**做什么**：脚下格子 `SnowLayer → Snow`（`save_journal_small`），材质 id 表达状态。
**验收**：走一圈后截图上有一条**更暗、更哑光**的路径；重进游戏路径仍在（存档生效）；
journal 增长 < 10 KB / 1000 步。

### P4 — 半透射 / 融化 / 结冰 / 堆雪

**做什么**

1. **半透射**（"薄雪透出地面色"）：雪的漫反射分支按比例 `alpha` 让一部分光
   **继续穿进雪体**（沿用 dielectric 分支的 medium 机制），路径在雪里走过的距离
   `dIn` 决定透射 `exp(-sigma*dIn)` → 0.5 层的雪能看见下面的草，1.0 的雪块看不见。
   **前置**：必须先解决 §5 风险 4 的记账一致性（DDA 的"出射面" vs 网格的"进+出两个面"）。
2. `WeatherSystem.temperature`；融化 pass（限半径）；融水 → `MAT_WATER`。
3. `matDensity`；雪堆进流体；流体源的粒度降到小格。

### P5 — 塑性 / 风 / 雪崩

刚体的压实改写；风吹雪；雪崩。

---

## 5. 风险

1. **路径追踪下的成本**：颗粒分支给每次漫反射命中加 2 次 GGX + 1 次哈希 + 1 次 exp。
   估 +3~6%（雪密集的场景更高）。缓解：GGX 只在 `MF_GRANULAR` 时算；
   闪烁的距离淡出让远处的像素只算宽瓣（可以在淡出后直接跳过窄瓣）。
2. **闪烁与降噪器的对抗**：ATrous 的半径 4 会把稀疏亮斑抹平。
   → 闪烁必须靠**时间累积**保住（`cam.blend`），单帧 1 spp 的"干净模式"下闪烁会偏弱；
   闪烁的微法线**不进 feature buffer**（否则 denoiser 会把它当边缘保护而放大）。
3. **闪烁与三后端一致性**：命中点的 1 ulp 差异会让哈希翻转 → 微法线完全不同 → 像素差巨大。
   → **哈希必须量化**（`floor(hit.pos * 4)`），并且 `rt3_material_test` 必须把雪加进 `kBuiltin[]`。
4. **厚度测量（若走 P4 的"几何厚度"路线）**：`traceScene(..., medium)` 的语义在 DDA 与
   OptiX/RT3 之间不同（DDA 报告"出射面"，网格路径报告"进一个面 + 出一个面"），
   记账不一致会让三后端分叉。**这就是为什么 v1 用材质常数而不是几何测量。**
5. **`frost` 字段的语义冲突**：`frost` 现在是"电介质的折射抖动"（Ice 用 0.03）。
   把雪的"晶体法线抖动"塞进 `frost` 会让同一个键在不同 `kind` 下含义不同，
   用户改 `materials.cfg` 时非常容易踩坑。→ **不复用 `frost`，新增 `sparkle` 键**。
   代价是 `MaterialDef` 多一个字段（无运行时成本）。
6. **存档兼容**：
   * 新 id 15 不与任何现存存档冲突（1..14 是内建，16+ 是纹理）。
     但 `MAT_COUNT` 从 15 变成 16 → `tools/v2sl/constants.py` 必须同步
     （`scene.py` 用 `range(1, MAT_COUNT)` 遍历内建材质，漏改会漏掉新材质）。
   * `materials.cfg` 的默认输出会多出 `[SnowLayer]` 段；**用户的旧 `materials.cfg`
     没有这一段** → 内建默认值必须存活（`applySection` 覆盖的是"存在的 section"，
     缺失的 section 保持内建值 ✔ 这条已经满足）。
   * 老用户的 `materials.cfg` 里那段 id 区间注释**不会自动更新**
     （`writeDefaultFile` 只在文件缺失时写一次）→ 只打一行 stderr 提示，
     **绝不重写用户的文件**（§2.3.6）。
   * `Chunk::sub` 的序列化不变（中块雪的存档零成本）✔。
7. **材质 id 空间 —— 已决（lead 拍板）**，本条从"风险"降级为"已执行的决策 + 遗留动作"：

   **决定**：**不扩 246..255**，改为从纹理区高位划出 **220..229 = 内建扩展区 v2**
   （10 个位置），用户纹理上限 214 → **204**（`MAT_TEX_MAX` 229 → **219**，
   `MAX_TEX` 214 → **204**）。

   * **246..255 物理上扩不了**：存档里材质 id 是单字节（`uint8_t`），255 是天花板。
   * **220..229 安全**：纹理 id 从 16 按文件名排序往上分配，默认只有 4 张；
     保留顶端 10 个**不改变任何 ≤204 张纹理的用户已有的 id**。
   * **绝不用"用户纹理数之上"的空位放内建材质**：那个位置取决于用户 `textures/`
     目录的文件数，用户多放几张 `.ppm` 就撞车。
   * **归属**：15 = 雪（`SnowLayer`）、239 = 雪（`WetSnow`）、240..245 = 洞穴系 v1；
     **220..229 是共享池**，雪与洞穴系要用得先协调，优先给**已经进存档的分支**。
   * **雪的预算**：2 个专属（15 / 239）+ 10 个共享（220..229）→ 够用
     （薄/厚 + 湿 + 将来可能的"风蚀雪""雪壳"）。

   **遗留动作（P0 必须一起做，漏了会出事）**：
   * `MAT_TEX_MAX` 229 → **219**（`core_types.h:110`；`MAX_TEX` 是推导出来的，自动变 204）；
   * `idReserved()`（`materials.cpp:300`）**必须同时拒绝 220..229** —— 否则
     `materials.cfg` 里的用户材质能占用扩展区的 id，将来内建材质上线就撞车
     （注意方向：改完 `MAT_TEX_MAX = 219` 之后 220..229 **不再**被当成纹理区，
     是"放行"而不是"拒掉"，所以要**显式**加一段保留判定）；
     顺带把 `applySection()` 的报错文案（`materials.cpp:311`）从
     "textures 16..%d" 改成同时提到内建扩展区；
   * `ui_game.cpp:152` 的 `catTabOf()` 要给 220..229 一个归属（现在它们会落到
     `CT_BLOCKS`）；`ui_game.cpp:55` 的过滤按 lead 的决定**删掉**；
   * `tools/v2sl/constants.py` 的 `MAT_TEX_MAX` 同步改成 219，
     否则 `mat_name()` 的收边（§5 风险 6）与游戏侧不一致；
   * `materials.h` / `materials.cfg` 的 id 区间文本三处对齐（§2.3.6）。
8. **地形改动的连锁**：P2 的 `refineSnowCell()` 会让极地群系的每个地表穿越大块
   都变成 `MAT_SUBDIV` → 每格多 512 字节的 sub-grid（存档 + 内存）。
   同时 `buildMeta()`（`world.cpp:628`）的 `lodSubMaterial()` 会把 sub-grid 的
   **多数材质**当作该格的 LOD 代理 → 雪地的远景代理会变成"多数派材质"，
   需要确认代理的选取不会把薄雪层判成地面。
9. **雪下的地面是全黑的**：v1 里雪不透明 → 雪下的地面既看不见也不受光。
   P4 的半透射一旦上线，玩家会**看见**雪下的草地——而那块草地此刻处在雪投下的
   硬阴影里（阴影行进不认颗粒介质），会渲染成**纯黑**。
   → **P4 必须同时让阴影行进穿过雪体**（用同一套 `exp(-sigma*d)` 衰减），
   否则"透过雪看见的地面"是一块黑板。这两件事必须在同一个提交里做。

---

## 附：改动点清单（按文件）

| 文件 | 改动 | 阶段 |
|---|---|---|
| `src/core_types.h` | `MaterialGPU` 加 `float4 media`；`albedo.w` 改为 wrap；`MatFlags` 加 `MF_GRANULAR`；`MAT_SNOW_LAYER = 15`；`MAT_COUNT` 15→16；**`MAT_TEX_MAX` 229 → 219**（`MAX_TEX` 自动 214 → 204）；新增 `MAT_EXT_BASE = 220` / `MAT_EXT_MAX = 229`（内建扩展区 v2）；纹理区注释改成新布局 | P0 |
| `src/materials.h` | `MaterialDef` 加 5 个 float；`matIsGranular()` / `matSinkDepth()` 声明 | P0/P1 |
| `src/materials.cpp` | 默认值（`Snow`/`SnowLayer`）；`rebuildFlagTable` 加 granular 表；`applySection` 加 5 个键；`writeDefaultFile` 输出新键；`materials_gpu_table` 打包 `media` + `albedo.w` + 兜底项；**`idReserved()` 额外拒绝 220..229**（改完 `MAT_TEX_MAX = 219` 后它们是"放行"，要显式保留）+ 报错文案提到扩展区 | P0 |
| `src/render_device.cuh` | `legacyMaterial()` 的 `albedo.w` 归零；漫反射分支加颗粒分支（wrap/GGX/闪烁/透射）；闪烁哈希量化 | P0 |
| `src/renderer.cu` | **无需改**（`256 * sizeof(MaterialGPU)` 自动跟随） | — |
| `src/physics/physics.h` | `Player` 增加软地面状态（或在 `player.cpp` 里用局部量） | P1 |
| `src/physics/player.cpp` | 软材质碰撞、下陷深度、水平阻力、移速惩罚 | P1 |
| `src/physics/solver.h` | `MaterialPhysics` 加 `sink` / `density` 的颗粒分支 | P1/P4 |
| `src/terrain.cpp` | `columnBlock()` 的极地分支返回地面材质；新增 `refineSnowCell()`；打开极地的地表细化；`terrainLODColumn()` 的表面材质 | P2 |
| `src/ui_game.cpp` | ①**删掉** `buildCatalog()` 里的 `d->id < 246 && d->id >= MAT_TREE_BASE + 9` 过滤行：`materialAt(i)` 只返回已定义的材质，空段 239..245 根本进不了循环，那行是多余的；②`CATALOG_BUILTIN` 加 `MAT_SNOW_LAYER`（id 15）——删掉过滤后 239 以后的材质只要 `natural = 1` 就会自动进目录；③`catTabOf()`（`:152`）给 220..229 一个归属（现在会落到 `CT_BLOCKS`） | P1/P4 |
| `src/rt3/rt3_material_test.cpp` | `kBuiltin[]` 加雪的两个 id | P0 |
| `src/test_render.cpp` | 新增 snow 场景 | P0 |
| `tools/v2sl/constants.py` | `MAT_COUNT = 16`；加 `MAT_SNOW_LAYER = 15` / `MAT_WET_SNOW = 239` / 洞穴系 6 条（240..245）；**`MAT_TEX_MAX` 229 → 219**（与游戏侧同步）；**`mat_name()` 的纹理回退加上 `MAT_TEX_MAX` 上界**（现在 `mat_name(240)` 返回 "Texture224"） | P0 |
| `tools/v2sl/scene.py` | `info()` 的材质统计不要用 `range(1, C.MAT_COUNT)`（只覆盖 1..14，**树系 230..238 和自然系 246..255 同样被漏掉**）——改成对 `cells` / `sub` 做一次 `Counter`，O(n) 且覆盖全部 id | P0 |
| `src/materials.h` | 修正头部注释里的 id 区间（"16..245 is reserved for texture materials" 与 `MAT_TEX_MAX = 229` 矛盾；240..245 其实没人用） | P0 |
| `materials.cfg` | 生成的表头注释 + 新段（同一处区间描述也要一起改） | P0 |
| `AGENTS.md` / `docs/` | id 区间的描述 | P0 |
