UnifiedArticulation100K 的 32 物体 Particulate 推理及 GIF 可视化

代码目录：/home/jizy/project/phys_world/checkpoints/Particulate/vis
结果目录：/data/jizy/phys_world_outputs/particulate
数据根目录：/data2/jizy/phys_world_data_2/joint_data/UnifiedArticulation100K
Python：/home/jizy/anaconda3/envs/env/bin/python

运行（在 Particulate 仓库根目录）：
CUDA_VISIBLE_DEVICES=3 /home/jizy/anaconda3/envs/env/bin/python -u vis/run_unified.py

分阶段运行或断点续跑：
CUDA_VISIBLE_DEVICES=3 /home/jizy/anaconda3/envs/env/bin/python -u vis/run_unified.py --stage infer
/home/jizy/anaconda3/envs/env/bin/python -u vis/render_gifs.py --workers 2
/home/jizy/anaconda3/envs/env/bin/python vis/validate_outputs.py

抽样方式：
固定随机种子 42，从 manifest.jsonl 中 usable=true（字段缺失时要求 ready）、motion_components>0 的物体分层无放回抽样。
Compat200 7 个、PartNeXt 7 个、cached 6 个、hy3d 6 个、physxnet 6 个。
样本不根据预测效果筛选；预测为静态的样本也保留。selection.json 保存原始索引行、类别、抽样配额和索引 SHA256。

推理方式：
使用统一 CachedMotion 加载器装配 q=0 交付姿态；模型只接收合并的静态几何。
不向模型提供数据集部件标签、关节类型、轴、轴心、限位或运动层级。
主模型和 PartField 都从本地权重加载，PartField 每批只加载一次。沿用 conda env 的 torch 2.4.0+cu118，无需新环境。
默认 16384 个解码采样点，PartField 全局输入点数保持上游的 40000。
超过 60000 面的网格使用 VTK quadric decimation 减面，以控制锐边采样成本；每个 metadata.json 记录原始和输入面数。
减面仅依赖几何。推理及可视化采用同一份减面后的网格，不将标签错误映射回未减面网格。
使用上游非 strict 面部件后处理，允许单个连通几何被预测为多个部件。
Compat200、PartNeXt、hy3d 按已交付 Z-up 处理，不再次应用 source_to_object。
canonical 标注明确给出 up_axis 时优先采用；未明确声明的 cached、PhysXNet 使用原生 +Y-up 假设并旋转到 +Z-up。
各对象的坐标处理依据和旋转矩阵都保存在 metadata.json；之后按上游逻辑归一化到最长边 1。

运动与渲染：
动画完全使用模型预测的部件、运动层级、关节类型、轴/Plucker 坐标和运动范围。
所有预测可动分量共用 phase=(1-cos(2*pi*frame/48))/2，从各自范围下限同步运动到上限再返回。
旋转范围使用弧度，平移范围使用模型归一化物体单位。未人为放大运动或替换预测限位。
父子变换使用 D_child = D_parent @ S_child，使父关节带动所有子孙。一个部件同时具有旋转和平移时，两分量都驱动。
仅保留可见部件及其预测祖先上的运动分量；无几何、也不影响任何可见部件的未使用查询不属于展示对象。
每个 GIF 为 640x640、48 帧、12 fps、4 秒无缝往返循环。颜色区分可动部件，灰色表示模型预测的静态部件。
VTK EGL 离屏渲染；固定相机按完整运动范围取景，不随帧移动或缩放。
GIF 使用交替的 80/90 ms 帧时长，适配 GIF 的 10 ms 时间精度，总时长仍为 4 秒。
画面右上角包含帧号，避免 GIF 编码器合并临近静止姿态而破坏逐帧对齐。

结果文件：
index.html：本地可打开的 32 GIF 图库及元数据链接。
overview_all32.gif：全部 32 物体同步播放，8 列 4 行，2048x1024。
contact_sheet.png：32 物体运动上限姿态的静态总览。
gifs/*.gif：各物体独立 GIF。
previews/*.png：各物体运动上限姿态预览。
objects/<编号_来源_哈希>/prediction.npz：输入网格、面部件标签、完整预测关节参数与层级。
objects/<...>/segmented.glb：着色的静态分割网格。
objects/<...>/metadata.json：来源、坐标处理、面数、预测计数、运动范围和推理耗时。
objects/<...>/motion_controls.npz：每帧 phase、所有可动分量的控制值及部件世界变换矩阵。
objects/<...>/render.json：渲染参数及各可见部件的最大顶点位移。
summary.json / summary.csv：汇总结果。
validation_report.json：32 个样本的文件、网格、数值、同步关节控制、GIF 帧数/时长和实际图像变化检查。
inference.log / render.log：运行日志。

主程序可选参数见 --help，包括 --dataset、--output、--count、--seed、--num-points、--max-faces、--stage。
可单独调整渲染脚本的 --frames、--fps、--size、--workers，无需重复模型推理。
