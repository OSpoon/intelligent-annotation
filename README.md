# Intelligent Annotation

基于 MLX-VLM 的智能图像标注工具，使用视觉语言模型自动检测和标注图像中的目标对象，并生成带有边界框的 JSON 格式输出。

## 特性

- 🎯 **自动目标检测**：使用 Qwen3-VL 模型智能识别图像中的指定对象
- 📦 **边界框标注**：自动生成规范化的 bbox 坐标（0-1000 范围）
- 🎨 **可视化展示**：实时显示标注结果，支持多目标不同颜色
- ⚡ **性能监控**：切面编程方式记录模型加载和推理耗时
- 🔧 **健壮解析**：自动修复和验证模型输出的 JSON 数据
- 🍎 **macOS 优化**：针对 Apple Silicon 优化的 MLX 框架

## 系统要求

- **操作系统**：macOS（推荐 Apple Silicon）
- **Python**：>= 3.13
- **依赖管理**：uv（推荐）或 pip

## 快速开始

### 1. 安装依赖

使用 uv（推荐）：

```bash
# 安装 uv（如果还没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 同步项目依赖
uv sync
```

或使用 pip：

```bash
pip install -e .
```

### 2. 下载模型

使用提供的脚本下载预训练模型：

```bash
# 方式 1：使用 shell 脚本（推荐）
chmod +x download.sh
./download.sh

# 方式 2：手动下载
export HF_ENDPOINT=https://hf-mirror.com  # 国内用户加速
uv tool install "huggingface-hub[cli,hf_xet]"
hf download mlx-community/Qwen3-VL-4B-Thinking-8bit --local-dir=checkpoints
```

**环境变量说明**：

- `HF_ENDPOINT`：Hugging Face 镜像地址（国内推荐 `https://hf-mirror.com`）
- `HF_TOKEN`：访问私有模型时需要的认证令牌
- `TOKENIZERS_PARALLELISM`：已自动设置为 `false` 避免 fork 警告

### 3. 准备测试图片

将待标注图片放入 `assets/` 目录：

```bash
mkdir -p assets
# 将你的图片复制到 assets/ 目录
cp your_image.jpg assets/image1.jpg
```

### 4. 运行标注

```bash
python main.py
```

## 使用方法

### 基础用法

```python
from PIL import Image
from main import main

# 加载图片
images = [Image.open("./assets/image1.jpg")]

# 定义检测任务
prompt = "Review if there are traffic police in the image. Report bbox coordinates in JSON format."

# 执行标注
result = main(images, prompt)
print(result)
```

### 自定义检测对象

修改 `prompt` 来检测不同的目标：

```python
# 检测医生
prompt = "Review whether there is a doctor in the image. Report bbox coordinates in JSON format."

# 检测车辆
prompt = "Detect all vehicles in the image. Report bbox coordinates in JSON format."

# 检测多类对象
prompt = "Find all people and cars in the image. Report bbox coordinates in JSON format."
```

### 调整生成参数

在 `main.py` 中修改推理参数：

```python
response_text = generate_response(
    model,
    processor,
    config,
    images,
    prompt,
    max_tokens=1000,    # 最大生成长度
    temperature=0.7     # 温度系数（0-1，越低越确定）
)
```

## 输出格式

模型返回标准化的 JSON 格式：

```json
[
  {
    "bbox_2d": [100, 200, 300, 400],
    "label": "traffic police"
  },
  {
    "bbox_2d": [500, 150, 700, 350],
    "label": "person"
  }
]
```

**坐标说明**：

- `bbox_2d`: `[x1, y1, x2, y2]` 格式
- 坐标范围：0-1000（规范化坐标）
- 实际像素坐标 = (坐标值 / 1000) × 图片尺寸

## 项目结构

```
intelligent-annotation/
├── main.py              # 主程序入口
├── utils.py             # 工具函数（绘图、解析）
├── timing.py            # 性能计时装饰器
├── download.sh          # 模型下载脚本
├── pyproject.toml       # 项目配置和依赖
├── README.md            # 项目文档
├── assets/              # 测试图片目录
│   └── image1.jpg
└── checkpoints/         # 模型权重目录
    ├── config.json
    ├── model.safetensors
    └── ...
```

## 核心函数说明

### `load_model(model_path: str)`

加载 MLX-VLM 模型、处理器和配置。

- **参数**：模型路径（默认 `./checkpoints`）
- **返回**：(model, processor, config) 元组
- **性能**：自动记录加载耗时

### `generate_response(...)`

生成模型响应并返回文本结果。

- **参数**：
  - `model`, `processor`, `config`：模型组件
  - `images`：图片列表
  - `prompt`：检测提示词
  - `max_tokens`：最大生成长度（默认 1000）
  - `temperature`：采样温度（默认 0.7）
- **返回**：模型生成的文本

### `plot_bounding_boxes(image, bounding_boxes)`

在图片上绘制边界框并显示。

- **参数**：
  - `image`：PIL Image 对象
  - `bounding_boxes`：边界框列表或 JSON 字符串
- **效果**：弹出窗口显示标注结果

## 性能监控

项目使用切面编程（AOP）方式自动记录关键步骤耗时：

```
INFO:__main__:Starting model loading...
INFO:__main__:Model loading completed in 2.45s
INFO:__main__:Starting response generation...
INFO:__main__:Response generation completed in 3.78s
INFO:__main__:Parsed 1 bounding box(es) in 0.003s
```

## 故障排查

### 1. 模型未找到

**错误**：`FileNotFoundError: [Errno 2] No such file or directory: './checkpoints/config.json'`

**解决**：确保已下载模型到 `checkpoints/` 目录

```bash
./download.sh
```

### 2. PyTorch/Torchvision 缺失

**错误**：`ImportError: AutoVideoProcessor requires the PyTorch library`

**解决**：依赖已包含在 `pyproject.toml` 中，重新安装：

```bash
uv sync
```

### 3. 模型返回否定结果

**现象**：输出 "There are no traffic police in the image."

**说明**：这是正常行为，模型未检测到目标时会返回描述性文本而非 JSON。程序会自动处理并返回 `ERROR_MESSAGE`。

### 4. JSON 解析错误

**错误**：`SyntaxError: unterminated string literal`

**解决**：使用 `json_repair` 库自动修复格式问题（已集成）

### 5. Tokenizer 警告

**警告**：`Avoid using tokenizers before the fork`

**解决**：已在代码中设置 `TOKENIZERS_PARALLELISM=false`，可忽略

## 开发指南

### 代码质量

项目使用以下工具保证代码质量：

```bash
# 类型检查
mypy main.py utils.py

# 代码格式化和 lint
ruff check .
ruff format .
```

### 添加新功能

1. **新增计时功能**：使用 `@timing_logger` 装饰器

```python
from timing import timing_logger

@timing_logger("new operation")
def your_function():
    # your code
    pass
```

2. **扩展检测类型**：修改 `prompt` 模板或创建预设

3. **自定义可视化**：修改 `utils.py` 中的 `plot_bounding_boxes` 函数

## 环境变量参考

| 变量名                   | 说明                  | 默认值                                    | 示例                    |
| ------------------------ | --------------------- | ----------------------------------------- | ----------------------- |
| `HF_ENDPOINT`            | Hugging Face 镜像地址 | -                                         | `https://hf-mirror.com` |
| `HF_TOKEN`               | 访问令牌              | -                                         | `hf_xxxxxxxxxxxxx`      |
| `TOKENIZERS_PARALLELISM` | Tokenizer 并行化      | `false`                                   | `false`                 |
| `MODEL_ID`               | 模型仓库 ID           | `mlx-community/Qwen3-VL-4B-Thinking-8bit` | -                       |
| `LOCAL_DIR`              | 模型保存路径          | `checkpoints`                             | `./models`              |

## 技术栈

- **MLX-VLM**：Apple Silicon 优化的视觉语言模型框架
- **Qwen3-VL**：阿里巴巴通义千问视觉语言模型
- **PIL/Pillow**：图像处理
- **json-repair**：自动修复不规范的 JSON
- **PyTorch/Torchvision**：视频处理依赖

## 许可证

MIT License
