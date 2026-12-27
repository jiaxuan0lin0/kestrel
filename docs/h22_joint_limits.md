# H22 项目关节限位

按用户于 2026-10-28 明确的规则，关节限位统一使用以下范围：

| 关节 | 软范围：策略位置指令 | 硬范围：PhysX 止挡 |
|---|---:|---:|
| 小指 CMC | 0°～15° | 0°～25° |
| 食指、中指、无名指、小指 MCP FE | −10°～84° | −10°～90° |

四指 MCP FE 的软、硬下限继续保持 −10°。小指 CMC 的硬上限扩大到
25°，位置指令仍裁剪到 15°；软、硬上限之间保留 10° 的余量。
其余关节使用已保存的 Wave v3.0.11 表。原始固件表及厂商资产保持原样，
项目覆盖值由 `manipulation/h22_joint_limits.py` 单独定义。

当前 profile 是 `wave_v3.0.11_cmc_soft15_hard25_mcp_min_minus10_v2`。
Contact、Grasp、PoseSearch 共用同一个动作项：

1. hard 表写入 PhysX 和 `joint_pos_limits`。
2. soft 表写入 `soft_joint_pos_limits`，并作为控制器的标量 `command_joint_limits`。
3. reset 后保持这两张表；观测仍用标量 soft 范围做归一化。

## 侧摆关节的耦合软限位（可选，main 默认关闭）

代码在 main 上，但训练默认不用（用户 2026-11-08：“上传到 Main，但是先不要把 main 改成带耦合的约束”）。
用户 2026-11-05 先要求“保留原来的硬限位，然后我们的软限位改成耦合表”，同日在比较后决定训练回到标量限位：
从 Contact 热启动在耦合下训练会停在错误的抓取上（213、211），而 D 的最终策略在模拟固件裁剪下回放仍有
98.5 %（不裁剪 98.8 %）。因此可部署性用“模拟固件裁剪回放”检查，不在训练中加耦合。

开启方式：`env_cfg.actions.hand.coupled_side_soft_limits = True`（`H22MITActionCfg`）。关闭时动作项、
PoseSearch 和 checkpoint 合同使用标量软范围。不论开关，控制器都先把持有的目标投影进当前指令范围再加增量
（anti-windup），前馈“顶牛”计量读取控制步结束时的实测关节、该处的软范围和投影后的目标：标量范围下这只在
持有的目标超出范围时起作用（reset 时实测关节在软范围外）。这与 HR 训练时一致（2026-11-06 起 SAPG 线上的
所有训练都如此，5079fea）；2026-11-09 并入 HR 前，main 只在开启耦合时投影。

固件 v3.0.11 中，拇指 CMC、拇指 MCP 和四指 MCP 的 FE/AA 由两个电机差动驱动。每个 AA 关节
（`DIFFERENTIAL_DIFFERENCE`）有一张 180 行的 `{y_min, y_max}` 表；控制器按同一对 FE 关节的实测角度查表，
裁剪 AA 的位置指令：

- 下标 `x = degrees(FE) + 49`，每度一行；`x < 0` 用第 0 行，`x >= 179` 用第 179 行，其余在相邻两行之间线性插值；
- 查得的范围再与 AA 自身的标量软范围（±18°）取交集。

主要约束：拇指 CMC AA 的正向上限在 FE = −5° 时约 2.5°，FE 55°～75° 时为 18°，FE = 105° 时约 7°；
食指 MCP AA 的正向上限在 FE ≤ 40° 时约 7°～11°；无名指、小指 MCP AA 的负向下限在 FE ≤ 40° 时约 −2°～−4°；
拇指 MCP 与中指 MCP 在其 FE 范围内不受耦合限制。

表格存于 `assets/robots/h22_wave/joint_limits/wave_v3.0.11_coupled_side_tables.json`（由
`libwave_control_plugin.so` 解码，布局取自 `libcontrolmain.a` 的 `hand.cpp.o`，含两者的 sha256），实现见
`manipulation/h22_coupled_limits.py`。开启后：

1. 每个控制步，动作项按实测关节计算 `command_joint_limits_at`，控制器把累加目标裁剪到这个范围，
   被裁掉的请求照旧计入 over-limit 成本，前馈“顶牛”计量读取同一范围。范围随实测 FE 移动；因为控制器总是先把
   持有的目标投影进当前范围再加增量，零动作不会因为范围缩小被记为超限请求。
2. 每个物理步，发给执行器的 AA 目标再按当时实测的 FE 裁剪一次，与固件 `limitCommand` 一致；持有的目标不变。
3. reset 指令按其自身 FE 校验耦合范围；PoseSearch 的关节范围合法性和放置预压指令
   （`calibrate_starts.py`、`derive_dataset_starts.py`）都使用耦合范围。`validate_pose_pool.py` 仍按标量
   范围裁剪：开启前需要把它的 `commandable()` 改成耦合裁剪。现有 PoseSearch 起始表是在标量裁剪下生成的，
   开启耦合后 reset 指令校验会拒绝其中超出耦合范围的预压指令（2026-11-08 的 64 env 实测：
   `check_hand_limits.py --stage pose_search --coupled_side_limits` 在 reset 时报错；Contact 开启后通过）。
   PoseSearch 开启前需先用耦合裁剪重新生成起始表（`calibrate_starts.py`、`derive_dataset_starts.py`）。
4. 硬限位（PhysX 止挡）不变；前馈力矩和接触仍可把关节推到软、硬限位之间，与单关节软限位的处理相同。
   真机固件在 AA 实测超出耦合范围 3° 以上时上报 Warning 级故障码 0x0501（不急停）。
5. checkpoint 合同改用 profile `wave_v3.0.11_cmc_soft15_hard25_mcp_min_minus10_coupled_side_v3`，并记录耦合表
   （来源、sha256、规则），开启与关闭训练出的模型互相拒绝加载。

checkpoint 合同记录 profile、关节顺序和两张完整表（开启耦合时另加耦合表记录）。范围不一致时拒绝加载；
不增加旧模型兼容。旧实验继续使用原冻结代码及资产。

CPU 验证：

```bash
python -m pytest -q tests/kestrel/core/test_joint_limits.py \
  tests/kestrel/core/test_mechanical_stops.py \
  tests/kestrel/core/test_coupled_soft_limits.py
```

计算节点真实仿真验证：

```bash
python tests/kestrel/core/check_hand_limits.py --stage contact \
  --num_envs 64 --device cuda:0 --viz none --report /tmp/contact_limits.json
```

`--stage` 也支持 `grasp` 和 `pose_search`。检查包含 PhysX 硬限位读回、
软限位缓存、指令饱和、有限状态以及 reset 后范围保留；侧摆关节默认饱和在标量软范围，加
`--coupled_side_limits` 时开启耦合软限位并检查饱和在实测 FE 下的耦合范围。
