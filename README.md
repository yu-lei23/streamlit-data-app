# 数据与文本处理工作台

> 学号：20258121048　姓名：喻磊
> 基于 **Streamlit** 的在线数据处理 Web 应用，可直接部署到 Streamlit Community Cloud。

## 一、功能概览

| 模块 | 功能 |
|------|------|
| 📋 数据概览 | 行列数、缺失率、重复行、字段类型、描述统计、数据预览 |
| 🧹 数据清洗 | 去重、缺失值填充（中位数/均值/众数）、删除缺失行、IQR 异常值处理、导出 CSV |
| 🔎 筛选与聚合 | 条件筛选、分组聚合（求和/均值/计数/最值）、透视表、结果导出 |
| 📈 可视化 | 柱状图、折线图、饼图、散点图、直方图、箱线图（Plotly 交互图表） |
| 🔤 文本分析 | jieba 分词、停用词过滤、Top N 词频表、词频柱状图、词云、导出词频 |
| 💬 情感分析 | 逐行情感打分（snownlp，失败自动降级为词典法）、正面/中性/负面判定、分布图、导出结果 |

内置示例数据：`data/orders.csv`（60 条订单）、`data/comments.txt`（20 条商品评论），打开即可体验。

## 二、项目结构

```
streamlit数据文本处理/
├── app.py                  # 主程序（全部功能）
├── requirements.txt        # 依赖清单
├── README.md               # 说明文档
├── .gitignore              # Git 忽略规则
├── .streamlit/
│   └── config.toml         # 主题与服务器配置
└── data/
    ├── orders.csv          # 示例表格数据
    └── comments.txt        # 示例文本数据
```

## 三、本地运行

```bash
# 1. 安装依赖
python -m pip install -r requirements.txt

# 2. 启动应用
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

## 四、部署到 Streamlit Community Cloud

### 1. 上传代码到 GitHub

**方式 A：网页上传（无需安装 Git，推荐）**

1. 登录 GitHub，点击右上角 **+ → New repository**，仓库名例如 `streamlit-data-text-app`，选择 **Public**；
2. 创建后点击 **Add file → Upload files**；
3. 把本项目**全部文件与文件夹**拖入（`app.py`、`requirements.txt`、`README.md`、`.gitignore`、`.streamlit/`、`data/`）；
4. 填写提交说明，点击 **Commit changes** 完成上传。

> 注意：`.streamlit` 是隐藏文件夹，Windows 资源管理器需开启“显示隐藏的项目”。

**方式 B：命令行上传（已安装 Git）**

```bash
cd streamlit数据文本处理
git init
git add .
git commit -m "feat: 数据与文本处理工作台"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

### 2. 在 Streamlit Cloud 创建应用

1. 打开 <https://share.streamlit.io> 并用 GitHub 账号登录；
2. 点击 **Create app**（或 New app）；
3. 依次选择：
   - Repository：刚才的仓库
   - Branch：`main`
   - Main file path：`app.py`
   - （可选）Advanced settings 里选择 Python 3.11
4. 点击 **Deploy**，等待 1–3 分钟构建完成。

### 3. 获取并提交域名

部署成功后，页面地址形如：

```
https://<应用名>-<随机串>.streamlit.app
```

这就是需要提交的**最终域名**，可以把它连同本地截图一起提交。

### 4. 常见问题

| 问题 | 解决 |
|------|------|
| 构建失败 `ModuleNotFoundError` | 检查 `requirements.txt` 是否包含该库，提交后云端会自动重新构建 |
| 中文显示为方框 | 本项目图表使用 Plotly（浏览器渲染），词云使用 HTML，不依赖服务器字体 |
| 修改代码后页面没变化 | 在 Cloud 页面右上角点击 **Reboot app** |
| 仓库是私有的 | Streamlit Cloud 首次连接时需要授权访问私有仓库 |

## 五、说明

- 所有数据处理都在当前浏览器会话内完成，不会上传到第三方服务器保存；
- 上传文件仅在内存中解析，刷新页面即释放；
- 情感分析优先使用 `snownlp`，若环境中缺少该库会自动切换为内置词典法，保证应用可用。
