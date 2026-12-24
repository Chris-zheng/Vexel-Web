# 用安装包安装 Vexel（0.8.0b7 起推荐）

从 0.8.0b7 起，Vexel 有 macOS 和 Windows 的安装包：不用装 Python，不用命令行，三个模块（液滴、SEM、荧光细胞）都在里面。下面两种情况仍用各模块说明里的“命令行安装（uv）”：

- Intel 芯片的 Mac，或 Linux；
- 要在这台电脑上**训练自己的模型**（需要 PyTorch，安装包里没有）。在线 GPU 训练（Modal）安装包可以用。

## 1. 你会收到的文件

| 文件 | 用于 |
| :-- | :-- |
| `Vexel-0.8.0b7-macos-arm64.dmg` | Apple 芯片（M1 及以后）的 Mac，macOS 14 或更新 |
| `Vexel-0.8.0b7-windows-x64-setup.exe` | Windows 10 / 11（64 位）安装程序，不需要管理员权限 |
| `Vexel-0.8.0b7-windows-x64-portable.zip` | Windows 免安装版：解压即用，适合不能装软件的电脑 |
| `SHA256SUMS.txt` | 以上文件的校验值 |

核对文件完整（推荐）：在放文件的文件夹里打开终端或 PowerShell：

- macOS：`shasum -a 256 -c SHA256SUMS.txt --ignore-missing`（你下载的那个文件应显示 OK）
- Windows：`Get-FileHash .\Vexel-0.8.0b7-windows-x64-setup.exe`，与 `SHA256SUMS.txt` 里的值对比

## 2. macOS

1. 双击 `.dmg`，把 **Vexel** 拖进“应用程序”文件夹。
2. 第一次打开：测试版**还没有签名**，macOS 会提示“无法验证开发者”或“已阻止打开”。
   - 先双击 Vexel 一次（会被拦下），然后打开 **系统设置 → 隐私与安全性**，在下方点 **仍要打开**，再确认一次。以后就能正常打开。
   - 或者在“终端”里运行一次：`xattr -dr com.apple.quarantine /Applications/Vexel.app`
3. 打开后先选模块。命令行工具在 `/Applications/Vexel.app/Contents/MacOS/vexel-cli`（例如 `… vexel-cli fluo rerun 结果.summary.json`）。

## 3. Windows

1. 双击 `setup.exe`。测试版**还没有签名**，可能出现“Windows 已保护你的电脑”：点 **更多信息 → 仍要运行**。
2. 默认装在你自己的用户目录（`%LOCALAPPDATA%\Programs\Vexel`），不需要管理员。安装时可以勾选“添加到 PATH”，之后在 PowerShell 里直接用 `vexel-cli …`。
3. 从开始菜单打开 Vexel。
4. 免安装版：把 `.zip` 解压到任意文件夹，双击 `Vexel.exe`。

杀毒软件拦截时，请截图发给我们，并暂时把 Vexel 的文件夹加入白名单。

## 4. 荧光细胞的深度学习模型（可选）

经典方法不需要任何额外组件。要用 **InstanSeg** 或 **StarDist** 分割，模型要另外装（它们需要 PyTorch 或 TensorFlow，所以不在安装包里），并且要联网：

1. 先装 uv：海外网络按 [液滴内测说明 1A](README.md#1a-海外网络) 第 1 步；中国大陆网络按 [1B](README.md#1b-中国大陆网络) 装 uv 并设置好镜像（**一定要设镜像**：InstanSeg 约 600 MB，StarDist 约 1.6 GB，都要下载）。
2. 关闭并重新打开终端，运行：
   - macOS：`/Applications/Vexel.app/Contents/MacOS/vexel-cli fluo models --install instanseg`
   - Windows：`& "$env:LOCALAPPDATA\Programs\Vexel\vexel-cli.exe" fluo models --install instanseg`
   - StarDist 把 `instanseg` 换成 `stardist`。
3. 回到 Vexel，③ 分析 的分割方法里就能选它们。模型在第一次使用时下载权重。在我们的 Mac（M5 Pro）上，512×512 的图 InstanSeg 约 10 秒，StarDist 约 50 秒（大部分是启动 TensorFlow）。

窗口里缺模型时，会显示这台电脑上应运行的完整命令。

**CellSAM** 仅限非商业学术用途，需要接受条款并填写 DeepCell 的访问令牌，默认不启用，见荧光内测说明第 5 节。

## 5. 升级与卸载

- **升级**：直接装新版本（macOS 把新的 Vexel 拖进“应用程序”替换旧的）。设置、标定记录、训练好的模型在 `~/.vexel`（Windows：`C:\Users\你的用户名\.vexel`），会保留。
- **以前用 uv 装过**：两种可以同时存在。只想留安装包版，就运行 `uv tool uninstall vexel`。
- **卸载**：macOS 把 Vexel 从“应用程序”拖到废纸篓；Windows 在 设置 → 应用 里卸载。`~/.vexel` 不会被删，不需要时手动删除。

## 6. 打不开时

请把提示的截图发给我们。能打开但有问题时，用 **帮助 → 诊断包** 生成一个 zip 一起发来（里面没有你的图像）。
