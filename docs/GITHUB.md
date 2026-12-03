# GitHub 连接与提交

仓库：<https://github.com/pkkkkkkkk/asr-fa-thesis>。顶层 `main` 统一管理完整工程源码，两个引擎是普通目录。

## 服务器认证

服务器使用仓库专用的 ED25519 deploy key，GitHub 标题为 `aup-asr-fa-thesis`，仅对本仓库授予写入权限。公钥指纹：

```text
SHA256:V5nxqPVrTiO2OUDCgU5Dzwdw9/rmU/1orRVDnI7Er/A
```

私钥与已验证的 GitHub 主机公钥保存在服务器顶层 `.git/keys/` 内，未纳入提交。私钥只在服务器生成和使用，本机已有 GitHub 凭据仅用于为该仓库登记公钥，没有复制到服务器或写入工程。

服务器使用 SSH 443 端口。由于当时的系统 DNS 解析受限，仓库级 `core.sshCommand` 指定了经 DNS 查询、SSH 主机公钥和实际认证核验的 GitHub 地址；主机公钥来自 GitHub 官方 `/meta` 接口，严格校验开启。未修改全局 SSH 或系统 DNS 配置。

远程地址为 `git@github.com:pkkkkkkkk/asr-fa-thesis.git`。如果未来该地址的网络路由或 IP 发生变化，应重新查询 `ssh.github.com` 并核对主机公钥后更新仓库级连接配置；不要关闭主机公钥校验。仓库设置中的 Deploy keys 可独立撤销该服务器公钥。

## 日常操作

在服务器项目根目录执行：

```bash
git status
git diff
git add <本次要提交的源码或配置路径>
git commit -m "说明本次改动"
git push origin main
```

改动引擎代码也在根目录提交，不再单独进入引擎仓库操作。提交前检查 `.gitignore` 和暂存清单；模型、录音、运行环境、构建结果、私钥及原 Git 历史备份都不上传。

构建及无模型检查按根目录 README 执行。修改源码后的提交号与实际构建出的二进制分别记录，不能只凭提交或推送成功认定性能、设备执行或质量已验证。
