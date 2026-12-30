# 中美 AI 算力与电力约束：60,000 次系统动力学玻璃盒沙盘

本仓库是 B 站频道 **「人AI鱼工作室」** L3 硬核推演视频的配套开源沙盘与源码。

- **原视频（Bilibili）**：https://www.bilibili.com/video/BV1Wj2yzAEBa/
- **在线直接试玩（GitHub Pages）**：https://Holo-dataanalyst.github.io/us-china-ai-power-vs-compute/
- **本地离线运行**：下载 `index.html`，双击用任意现代浏览器打开即可（100% 离线单文件）。

## 文件清单

| 文件 | 说明 |
|---|---|
| `index.html` | 100% 离线单文件交互式玻璃盒沙盘（因果回路图 + 动态模拟曲线 + 情景 A-F 切换 + 参数滑块） |
| `02_US_CHINA_3AXIS_SFD_V2_1.mdl` | Vensim 系统动力学模型源码 |
| `03_us_china_3axis_sim_mc_v2_1.py` | 60,000 次公共随机数（CRN）蒙特卡洛仿真脚本（Python 3） |
| `04_SFD_V2_1_MC60000_CRN_RESULTS.md` | 60,000 次蒙特卡洛仿真统计结果表 |

## 本地复现

```bash
python 03_us_china_3axis_sim_mc_v2_1.py
```

## License

MIT License — 欢迎自由下载、改参数、Fork 与二次验证，2027 年回来对答案！
