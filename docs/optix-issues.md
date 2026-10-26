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

## 5. 建议的修复（未实施，等你确认）

1. **把"网格是否需要重建"变成显式状态**：`World` 给每个窗口 slot 一个 `m_meshDirty` 位，`markDirty` 时对本块 + 6 邻居置位，`rt_optix_sync` 取走并清零。`pendingChunks` 继续只给 DDA 做体素上传，两个语义彻底分开。
2. **最小补丁（可先上）**：`:588` 同时要求 `g_chunks[i].valid`；并让 `markDirty` 的邻居进入一个"只重网格"的姐妹队列。
3. **滑动清空 slot 时显式失效 OptiX 侧**：`clearWindowSlot` 对应 `g_chunks[slot].valid = false`，保证进入的 chunk 必定重建一次。
4. **`:569` 的早退不要依赖 `lodEnabled`**：`viewChanged` 应无条件参与判断。
5. **`:602` 在实例数变化时也要 `buildTlas`**，即使 `changed` 为空。

---

## 6. 验证方案

现在 `ctest` 里**没有 OptiX 的编辑/滑动回归**（`rt3_regress_test` 是 RT3 的，`voxelregress --optix` 只比静态帧）。建议补：

1. **放置回归**：`emptyWorld` → 某 cell 放 `MAT_GOLD` → `syncGPU()` → 固定相机 `voxelbench --optix 1 --image` 出图，与 DDA 同机位逐像素比较；断言新块和它的邻居都出现、材质正确。
2. **滑动回归**：`test_slide` 加 `--optix` 变体：滑动后断言 TLAS 实例数等于 `winChunksX*winChunksY*winChunksZ`，并抽样新进入的 chunk 断言 `g_chunks[i].valid`。
3. **切场景回归**：两个场景来回切，断言切换后 TLAS 里的实例来自新场景（比较若干 chunk 的 `gas` 句柄是否变化）。

---

## 7. 顺带记录：性能与已知代价

* 本次实测（RTX 2080 Ti，`voxelbench --scene demo --gi 1 --frames 61`，640x360，2spp）：**DDA 3.27 ms / OptiX 4.77 ms** —— 小场景 DDA 更快，与 `docs/render-optimization.md` 一致。
* 标题画面 + 远景 LOD 是另一回事：`far_lod_radius 512` 时两种后端都很重。本次改动关掉标题场景的 LOD 后，同一份配置 **33 ms（30fps）→ 11.2 ms（89fps）**。
* `optixAccelBuild` 首次构建大窗口要数秒（`docs/render-optimization.md` 记录 48-chunk 自然地形约 4.73 s），OptiX 仍不宜作为默认后端。
