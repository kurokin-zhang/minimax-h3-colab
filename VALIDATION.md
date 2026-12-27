# 验证记录

核查日期：2026-12-28（Asia/Shanghai）。

## 已执行

- 使用Hugging Face API读取三个固定revision的文件元数据，记录精确大小与LFS SHA256；没有下载模型权重。
- 在本机Python 3.12.2检查所有Python源码及notebook代码单元语法；notebook不含执行输出或令牌。
- 执行6个离线验证：CPU RAM不足打印实值、缺GPU早停、不传音频VAE且普通attention、非法帧网格早停、未确认Drive配额不下载、远程元数据不符不下载。
- 用uv为Linux x86_64/Python3.12解析并固定完整依赖版本。依赖解析不是Colab安装成功证据。
- 已从固定stable-diffusion.cpp文档核对H3 `vid_gen`、CPU文本编码器、普通attention和省略音频VAE路径；不使用llama.cpp命令。
- 本地硬件报告为Windows、RTX2070 8GiB、sm75，不是Colab资源。未在本地运行H3。
- 协调者在用户可见原生Chrome确认Colab已登录并显示PRO；这不是CLI认证、余额或GPU分配证明。

## 尚未执行或确认

- 尚未核实本账户剩余计算单元与实际分配GPU/CPU RAM/磁盘。
- 尚未在Colab编译固定运行时、下载模型或运行H3生成。
- 没有成片，没有云端 `SUCCESS.json`；最终真实生成目标尚未达成。

只有本次Colab诊断输出、构建日志、生成日志及无音轨视频，才可用来更新上述状态。不能把本文件的离线检查当作T4已经跑通。
