# GitHub 连接与提交

仓库：<https://github.com/pkkkkkkkk/asr-fa-thesis>。顶层 `main` 统一管理完整工程源码，`engines/llama.cpp/`（ASR 与默认 `llama-fa` 后端）与 `engines/qwen3-asr-cpp/`（原 FA 基线引擎）均以普通目录纳入版本管理。

## 服务器认证

服务器使用仓库专用的 ED25519 deploy key，GitHub 标题为 `aup-asr-fa-thesis`，仅对本仓库授予写入权限。公钥指纹：

```text
SHA256:V5nxqPVrTiO2OUDCgU5Dzwdw9/rmU/1orRVDnI7Er/A
```

私钥与已验证的 GitHub 主机公钥保存在服务器顶层 `.git/keys/` 内（由 `.gitignore` 排除）。私钥仅在服务器生成和使用，本机 GitHub 凭据仅用于登记公钥。

服务器使用 SSH 443 端口。仓库级 `core.sshCommand` 指定了经 DNS 查询、SSH 主机公钥和实际认证核验的 GitHub 地址；主机公钥来自 GitHub 官方 `/meta` 接口并开启严格校验，保持全局 SSH 与系统 DNS 配置原状。

远程地址为 `git@github.com:pkkkkkkkk/asr-fa-thesis.git`。若未来网络路由或 IP 变化，应重新查询 `ssh.github.com`、核对主机公钥后更新仓库级连接配置，并保持主机公钥严格校验。仓库设置中的 Deploy keys 可独立撤销该服务器公钥。

## 日常操作

在服务器项目根目录执行：

```bash
git status
git diff
git add <本次要提交的源码或配置路径>
git commit -m "说明本次改动"
git push origin main
```

引擎代码改动均在根目录统一提交。提交前检查 `.gitignore` 与暂存清单，确保模型、录音、运行环境、构建产物、私钥及原 Git 历史备份留在忽略范围。

构建及无模型检查按根目录 README 执行。修改源码后的提交号与实际构建出的二进制分别登记；性能、设备执行与质量结论均以对应实测与审计记录为准。
