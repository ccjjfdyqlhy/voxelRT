# 统一粒子物理：怎么玩、怎么验证

物理实现全部在 `src/physics/`。玩家、碎屑、刚体、水和沙共用一个固定 120 Hz 的
`phys::PhysicsWorld`（`src/physics/physics_world.cpp`）和同一个冲量求解器
（`src/physics/solver.cpp`）。

## 构建与启动

```bash
cmake -S . -B build
cmake --build build --target voxelrt -j
./build/voxelrt
```

## 控制台命令（游戏内按 `T` 或 `/`）

坐标是**绝对大方块坐标**；`stats` 会打印玩家当前绝对坐标，可以据此就近放东西。

| 命令 | 作用 |
|---|---|
| `water <x> <y> <z>` | 放一个**大水块**。下一 tick 它变成 512 个 1/8 大小的水粒子，随后摊开。 |
| `sand <x> <y> <z>` | 放一个**大沙块**。下一 tick 变成 512 个小沙粒，按落沙规则堆成有坡度的沙堆。 |
| `bodies spawn` | 在准星命中点上方生成一个 2×2×2 的金刚石刚体（可直接推/抓/丢）。 |
| `bodies` | 列出当前刚体；`bodies clear` 清空。 |
| `fluid` | 显示小格子数、粒子数、水源数、tick 数。 |
| `fluid clear` | 清掉流体粒子和它们写出的小格子（水源保留，可重新放置）。 |
| `weather clear` | 钉住晴天；`weather auto` 恢复自动天气。晴天累计 120 秒后水粒子蒸发。 |

示例（先 `stats` 看玩家坐标，假设在 `161 0 136` 附近）：

```
water 161 5 136
sand  161 5 136
bodies spawn
fluid
```

## 用工具交互

1. **放大块水/沙**：选中水或沙，`Shift`+滚轮切到 **large**，右键放在地面。
   大块会在下一 tick 变成 512 个小粒子。
2. **做刚体**：`Tab` 切到 **DEFINE**，`B` 切到 **HAND**；先用 CURSOR 拖一个盒子
   （`Tab` 切回 CURSOR），再切 HAND 右键把选区物理化。或者直接控制台 `bodies spawn`。
3. **抓/推**：HAND 模式下按住左键拖动刚体；单击（几乎不移动鼠标）沿视线在命中点施加冲量；
   把刚体丢进水坑里可以看浮力/阻力。
4. **观察**：`fluid` 看粒子数；`stats` 看刚体/流体/粒子预算。
   水面最终会停止（低摩擦 + 休眠），沙堆会保留一个坡度而不是摊平。

## 性能

粒子流体仍以 120 Hz 更新，但水在落定约 2 秒后会休眠；所有粒子都睡着时
`FluidSim::tick` 提前返回，不再做空间哈希、粒子对和体素化。因此重水世界
（例如 `555`，1200 万格自然水 + 17 个水源）在 1280×720、`render_scale 1.0`、
原光线质量下，稳态可到约 86 FPS；刚进世界的前 1–2 秒水还在落定，会低一些。

## 无头验证

```bash
ctest -R "water_physics|entity_physics|particle_physics" --output-on-failure
./build/particletest
```

`particletest` 覆盖：

- 玩家/静态接触的动量账本；
- 一个大水块 = 512 个小粒子，质量/动量守恒；
- 120 Hz：一个 120 Hz tick 推进一步，一个 60 Hz 帧推进两步；
- 水摊得比沙宽、沙堆得比水高（临界形状）；
- 晴天水粒子蒸发、沙不蒸发；
- 81 个水源时 8192 粒子预算生效。
