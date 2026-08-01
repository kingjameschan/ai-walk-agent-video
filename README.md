# AI 从零学习走路

这是一个独立的 MuJoCo + PPO 实验项目。三维人形机器人被限制在前后平面内运动，策略控制 8 个关节：左右肩、髋、膝和踝；身体整体的水平、垂直和平面俯仰 3 个自由度不受直接驱动。

8 个动作直接控制肩、髋、膝和踝的关节扭矩。主奖励采用 MuJoCo 双足行走任务的成熟结构：存活奖励加真实前进速度，再扣除控制代价；左右脚的前后位置、世界坐标离地高度、接触节奏和支撑脚稳定性只作为辅助信号。策略还能观察一个 0.90 秒周期的 `sin/cos` 相位时钟。

训练课程先学站立，再用相位 PD “训练轮”帮助策略体验左右换脚，之后把辅助扭矩连续衰减到 0。每次更新的辅助强度都会写入 manifest；最终验收必须在 `assist_strength=0` 下完成，因此最终动作仍由 PPO 策略独立输出，不是预设关节动画。

`--fixed-target-speed` 续训可配合 `--forward-reward-scale`、`--gait-reward-scale` 和 `--assist-start/--assist-end` 分别训练平衡、推进与脱辅；这些参数都会写入 manifest。

## 视频口径

训练时并行运行多个物理环境。每完成一次 PPO 策略更新，系统都用相同测试种子运行当前策略并保存完整状态轨迹。最终视频严格按更新时间连接所有测试，不删除失败版本，也不只挑选成功片段。

因此视频展示的是**每个策略版本的完整演化**，不是把所有并行训练环境的每个物理步实时录屏。`manifest.json` 保存训练步数、checkpoint 哈希、测试指标和状态轨迹路径，可追溯每一段画面。

V3 完整尝试版不按固定播放时长或米数截断普通策略：

- 普通行走策略完成 30 次有效交替落脚后，在该自然动作节点结束；米数不参与结束判定。
- 未完成策略一直展示到机器人完整摔倒并物理静止，或连续 5 秒无有效步态/无有效前进而进入死锁。
- 最终策略以可见的 10 米终点线作为整期挑战结局。
- 120 秒仅是防止仿真异常无限运行的内部 guard；触发会阻断产出，不会作为视频结局。
- 相邻策略使用画面叠化，不插入黑屏。

B站成片：[我让AI从零学会走路，它却先学会了作弊](https://www.bilibili.com/video/BV1BQGM6XEfP)

## 环境安装

```powershell
cd D:\ai_walk_agent_video
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PPO 的 MLP 很小，主要瓶颈是 CPU 上的 MuJoCo 并行物理，因此默认使用 CPU 版 PyTorch。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

短训练和完整训练：

```powershell
.\.venv\Scripts\python.exe src\train_and_record.py --run-id smoke --total-steps 16384 --n-envs 2 --n-steps 256 --probe-seconds 2
.\.venv\Scripts\python.exe src\train_and_record.py --run-id full
```

只重新渲染现有训练：

```powershell
.\.venv\Scripts\python.exe src\train_and_record.py --render-only runs\full
```

将每个 checkpoint 重新回放为一次完整尝试（最多 2 个 worker）：

```powershell
.\.venv\Scripts\python.exe src\replay_single_attempts.py runs\full_learning_process `
  --run-id full_learning_process_complete_attempt_v3 --workers 2
```

最终视频位于：

```text
runs\<run-id>\output\humanoid_learns_to_walk_full.mp4
```

视频为 1280x720、25fps、无旁白和无音乐，只包含仿真画面、训练进度与客观测试指标。
