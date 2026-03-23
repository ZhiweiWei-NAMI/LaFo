# PDDL Generators Reference

本文档记录 `pddl-generators` 仓库中各个 generator 的参数含义和调用方法。  
用于后续封装为 Python 函数供 Problem 批量生成使用。

---

## 1. zenotravel

**可执行文件**: `pddl-generators/zenotravel/ztravel`

**用法**:
```bash
./ztravel [-n|-s|-t|-c|-u] <seed> <#cities> <#planes> <#people> [distance]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-n/-s/-t/-c/-u` | 输出格式选项 (可选) |
| `seed` | 随机种子 |
| `#cities` | 城市数量 |
| `#planes` | 飞机数量 |
| `#people` | 乘客数量 |
| `distance` | 距离参数 (可选) |

**示例**:
```bash
./ztravel 42 5 2 8
```

---

## 2. ferry

**可执行文件**: `pddl-generators/ferry/ferry`

**用法**:
```bash
./ferry -l <num> -c <num> [-s <num>]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-l <num>` | 地点数量 (locations, 最小 1) |
| `-c <num>` | 汽车数量 (cars) |
| `-s <num>` | 随机种子 (可选) |

**示例**:
```bash
./ferry -l 5 -c 3 -s 42
```

---

## 3. gripper

**可执行文件**: `pddl-generators/gripper/gripper`

**用法**:
```bash
./gripper -n <num>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-n <num>` | 球的数量 (balls, 最小 1) |

**示例**:
```bash
./gripper -n 10
```

---

## 4. logistics

**可执行文件**: `pddl-generators/logistics/logistics`

**用法**:
```bash
./logistics -a <num> -c <num> -s <num> -p <num> [-t <num>] [-r <num>]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-a <num>` | 飞机数量 (airplanes) |
| `-c <num>` | 城市数量 (cities, 最小 1) |
| `-s <num>` | 城市大小 (city size, 最小 1) |
| `-p <num>` | 包裹数量 (packages, 最小 1) |
| `-t <num>` | 卡车数量 (可选, 默认=城市数, 每城市至少1辆) |
| `-r <num>` | 随机种子 (可选, 最小 1) |

**示例**:
```bash
./logistics -a 2 -c 3 -s 2 -p 5 -r 42
```

---

## 5. rovers

**可执行文件**: `pddl-generators/rovers/rovgen`

**用法**:
```bash
./rovgen [-s|-t|-n|-u|-f <filename>] <seed> <#rovers> <#waypoints> <#objectives> <#cameras> <#n-goals>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-s/-t/-n/-u` | 输出格式选项 |
| `-f <filename>` | 输出文件名 |
| `seed` | 随机种子 |
| `#rovers` | 探测器数量 |
| `#waypoints` | 路径点数量 |
| `#objectives` | 目标数量 |
| `#cameras` | 相机数量 |
| `#n-goals` | 目标数量 |

**示例**:
```bash
./rovgen 42 2 6 3 2 5
```

---

## 6. satellite

**可执行文件**: `pddl-generators/satellite/satgen`

**用法**:
```bash
./satgen [-T <d>|-u|-s|-t|-n|-c] <seed> <#satellites> <#instruments> <#modes> <#targets> <#observations>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `seed` | 随机种子 |
| `#satellites` | 卫星数量 |
| `#instruments` | 每卫星最大仪器数 |
| `#modes` | 模式数量 |
| `#targets` | 目标数量 |
| `#observations` | 观测数量 |

**示例**:
```bash
./satgen 42 3 3 4 10 6
```

---

## 7. blocksworld

**可执行文件**: `pddl-generators/blocksworld/blocksworld` (shell 脚本)

**用法**:
```bash
./blocksworld <ops> <num_blocks> <seed>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `ops` | 操作类型 (3 或 4) |
| `num_blocks` | 积木数量 (最大 200) |
| `seed` | 随机种子 |

**示例**:
```bash
./blocksworld 4 10 42
```

---

## 8. hanoi

**可执行文件**: `pddl-generators/hanoi/hanoi`

**用法**:
```bash
./hanoi -n <num>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-n <num>` | 圆盘数量 (discs) |

**示例**:
```bash
./hanoi -n 5
```

---

## 9. visitall

**可执行文件**: `pddl-generators/visitall/grid`

**用法**:
```bash
./grid -n <num> [-r <num>] [-u <num>] [-s <num>]
# 或
./grid -x <num> -y <num> [-r <num>] [-u <num>] [-s <num>]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-n <num>` | 正方形网格大小 |
| `-x <num>` | 矩形网格宽度 |
| `-y <num>` | 矩形网格高度 |
| `-r <num>` | 目标状态中格子的比例 (ratio) |
| `-u <num>` | 不可用位置数量 (随机分布) |
| `-s <num>` | 随机种子 (可选) |

**示例**:
```bash
./grid -n 5 -r 100 -s 42
```

---

## 10. grid

**可执行文件**: `pddl-generators/grid/grid`

**用法**:
```bash
./grid -x <num> -y <num> -t <num> -k <num> -l <num> [-p <num>] [-s <num>]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-x <num>` | X 方向大小 (最小 1) |
| `-y <num>` | Y 方向大小 (最小 1) |
| `-t <num>` | 钥匙+锁类型数量 (最小 1) |
| `-k <num>` | 钥匙数量向量 (十进制) |
| `-l <num>` | 锁数量向量 (十进制) |
| `-p <num>` | 目标中提及钥匙的概率 (默认 100) |
| `-s <num>` | 随机种子 (可选) |

**示例**:
```bash
./grid -x 4 -y 4 -t 2 -k 3 -l 3 -s 42
```

---

## 11. mprime

**可执行文件**: `pddl-generators/mprime/mprime`

**用法**:
```bash
./mprime -l <num> -f <num> -s <num> -v <num> -c <num> [-r <num>]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-l <num>` | 地点数量 (locations, 最小 2) |
| `-f <num>` | 最大燃料量 (max fuel, 最小 1) |
| `-s <num>` | 最大空间 (max space, 最小 1) |
| `-v <num>` | 车辆数量 (vehicles, 最小 1) |
| `-c <num>` | 货物数量 (cargos, 最小 1) |
| `-r <num>` | 随机种子 (可选) |

**示例**:
```bash
./mprime -l 5 -f 10 -s 5 -v 2 -c 3 -r 42
```

---

## 12. tpp

**可执行文件**: `pddl-generators/tpp/tpp`

**用法**:
```bash
./tpp [-s <num>] [-p <num>] [-m <num>] [-t <num>] [-d <num>] [-l <num>] file
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-s <num>` | 随机种子 |
| `-p <num>` | 产品数量 (默认 2) |
| `-m <num>` | 市场数量 (默认 4) |
| `-t <num>` | 卡车数量 (默认 2) |
| `-d <num>` | 仓库数量 (默认 2) |
| `-l <num>` | 货物最大级别 (默认 10) |
| `file` | 输出文件名 |

**示例**:
```bash
./tpp -s 42 -p 3 -m 5 -t 2 -d 2 output.pddl
```

---

## 13. transport

**可执行文件**: `pddl-generators/transport/city-generator.py` (Python 脚本)

**用法**:
```bash
python city-generator.py <nodes> <size^(1/2)> <degree> <mindistance> <trucks> <packages> <seed>
# 也有 two-cities-generator.py, three-cities-generator.py
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `nodes` | 节点数量 |
| `size^(1/2)` | 尺寸平方根 |
| `degree` | 节点度数 |
| `mindistance` | 最小距离 |
| `trucks` | 卡车数量 |
| `packages` | 包裹数量 |
| `seed` | 随机种子 |

**示例**:
```bash
python city-generator.py 10 5 3 2 2 5 42
```

---

## 14. elevators

**可执行文件**: `pddl-generators/elevators/generate.py` (Python 脚本)

**用法**:
```bash
python generate.py [--seed SEED] [--output OUTPUT] <areas> <area_size> <passengers> <fast_elevators> <slow_elevators>
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `areas` | 区域数量 |
| `area_size` | 区域大小 (楼层数) |
| `passengers` | 乘客数量 |
| `fast_elevators` | 快速电梯数量 |
| `slow_elevators` | 慢速电梯数量 |
| `--seed` | 随机种子 (可选) |
| `--output` | 输出文件 (可选) |

**示例**:
```bash
python generate.py --seed 42 2 6 5 2 1
```

---

## 15. driverlog

**可执行文件**: `pddl-generators/driverlog/dlgen`

**用法**:
```bash
./dlgen [-u|-s|-t|-n|-h] <seed> <#junctions> <#drivers> <#packages> <#trucks> [distance]
```

**参数说明**:
| 参数 | 含义 |
|------|------|
| `-u/-s/-t/-n/-h` | 输出格式选项 |
| `seed` | 随机种子 |
| `#junctions` | 路口数量 |
| `#drivers` | 司机数量 |
| `#packages` | 包裹数量 |
| `#trucks` | 卡车数量 |
| `distance` | 距离上限 (可选, 正数时启用) |

**示例**:
```bash
./dlgen 42 6 2 4 2
```

---

## 未找到 Generator 的 Domain

以下 domain 在 `pddl-generators` 中没有对应的 generator：

- **depot**: 无对应 generator
- **parking**: 无 Makefile (可能需要其他方式)

这些 domain 需要使用 IPC 原始的 problem 文件，或寻找其他 generator 来源。

---

## 调用模式总结

| Domain | 可执行文件 | 输出方式 |
|--------|-----------|----------|
| zenotravel | ztravel | stdout |
| ferry | ferry | stdout |
| gripper | gripper | stdout |
| logistics | logistics | stdout |
| rovers | rovgen | stdout / -f file |
| satellite | satgen | stdout |
| blocksworld | blocksworld | stdout |
| hanoi | hanoi | stdout |
| visitall | grid | stdout |
| grid | grid | stdout |
| mprime | mprime | stdout |
| tpp | tpp | 需要 file 参数 |
| transport | city-generator.py | stdout |
| elevators | generate.py | stdout / --output |
| driverlog | dlgen | stdout |
