# 恢复 RagRag

公开仓库支持从零运行小样例、下载固定语料并重建报告检索。GitHub 私有 Release 保存历史运行、处理后的数据、PDF/OCR 素材、向量索引、付费 embedding 与重排缓存。约 1.90 GB 的 `alltxt.zip` 由恢复脚本从 FinGLM 上游下载，并比对原始 SHA-256。入口见 [公开仓库](https://github.com/Sanssssssssssssssss/RagRag) 和 [历史快照](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。

## 从公开源码重建

Windows PowerShell 环境使用 Git、Python 3.13 和 [uv 0.13.3 或兼容版本](https://github.com/astral-sh/uv/releases/tag/0.13.3)。从仓库根目录运行：

```powershell
.\scripts\bootstrap.ps1
.\.venv\Scripts\python.exe scripts/demo_offline.py
```

下列命令从上游下载约 1.90 GB 的 FinGLM TXT 归档，验证 SHA-256，并下载固定提交的 CFQA 文件。别名清单从报告原文提取，扫描全库需要一些时间。安装和数据下载需要网络，检索命令使用本地索引。

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/build_archive_aliases.py --output runs/my-aliases --workers 2
.\.venv\Scripts\ragrag.exe archive-search '金达威2020年无形资产是多少？' --aliases runs/my-aliases/aliases.json --output runs/my-search.json
```

CFQA 标签、预处理范围和校验值见 [数据说明](DATA.md)。公开报告中的 `runs/...` 路径指向历史快照解包后的同名路径。

## 恢复完整历史状态

准备 Python 3.13、支持 Zstandard 的 `tar`、`curl`、Git 和 GitHub CLI。登录对私有快照有读取权限的 GitHub 账号，选择尚不存在的目标目录。解压验证时，下载与恢复文件会同时占用磁盘，建议预留至少 30 GB。

```powershell
git clone https://github.com/Sanssssssssssssssss/RagRag.git RagRag-source
Set-Location RagRag-source
gh auth status
python scripts/restore_snapshot.py ..\RagRag-restored
Set-Location ..\RagRag-restored
.\scripts\bootstrap.ps1
```

恢复程序下载 GitHub 分卷和 FinGLM 原包，先用公开源码中的 SHA-256 校验恢复清单，再逐个校验下载文件和解出的文件。目标目录需要是新路径，恢复结束后再运行测试与检索。手工下载时，将 `snapshot.json`、所有 `.tar.zst` 分卷和 `alltxt.zip` 放在同一目录，然后传 `--downloads`。恢复的是归档当天的源码和运行结果，GitHub 主仓库的 README 和演示脚本可从公开仓库单独取用。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\ragrag.exe archive-search '金达威2020年无形资产是多少？' --aliases runs/longrun-20261021/archive-aliases-v6/aliases.json --output runs/restored-search.json
.\.venv\Scripts\python.exe scripts/audit_pressure_results.py --root runs/pressure-20261023 --output runs/restored-pressure-audit.json --experiment capacity-continuation --experiment cache-transfer --experiment arrivals --experiment input-v1 --experiment input-constraints-v2
```

`.venv`、包下载缓存、字节码和常规词法缓存按需重建。Haystack 检出固定提交 `072bf84be8cdd1fe1e0f821ae84e6e89e20d2a07`。OCR 另用 `runs/longrun-20261021/ocr-environment.txt` 重建环境。快照已保留 RapidOCR 的三个 ONNX 模型和 `.cache/ocr-tessdata`，使用 `uv venv --allow-existing .venv-ocr --python 3.13`，再用 `uv pip install --python .venv-ocr/Scripts/python.exe -r runs/longrun-20261021/ocr-environment.txt` 安装依赖。需要 Tesseract 的旧实验还要求 `tesseract` 在 `PATH` 中。

真实生成和新的模型调用使用你自己的 `.env.local` 配置。以仓库中的 `.env.example` 为模板，凭据保存在你设备上。`RAGRAG_CACHE_ONLY=1` 只对 embedding 和重排的缓存读取生效，`ask`、`agent`、`archive-ask` 和 `archive-calculate` 仍可能调用生成服务。示例和上述恢复核验无需模型密钥。
