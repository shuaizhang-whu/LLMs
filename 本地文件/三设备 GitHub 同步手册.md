# LLMs 三设备 GitHub 操作手册

仓库为 [shuaizhang-whu/LLMs](https://github.com/shuaizhang-whu/LLMs)。已有仓库可以直接跳到对应设备章节。Git 命令逐条执行，任一步报错先停下来处理；不要继续提交或推送。

| 设备 | 日常分支 | 操作章节 |
| --- | --- | --- |
| lab | `lab-3090` | 第 2 节 |
| sirius A40 | `sirius-A40` | 第 3 节 |
| uranus | `uranus-3090` | 第 4 节 |

一轮同步的顺序是**三台各自保存并推送自己的改动 → lab 统一合入并发布 `main` → A40 和 uranus 把最终版本同步回本地及各自的 GitHub 分支**。lab 完成发布时已经处在最终版本。哪台本轮没有改动，可以跳过那台的提交和上传阶段。

## 1. 从零开始使用 Git 和 GitHub

### 1.1 初始化仓库和设置提交身份

`git init` 在本地创建 Git 仓库。对于已经存在的 LLMs 仓库，新设备应使用下一节的 `git clone`，这样能直接获得已有历史和分支。

下面是**全新项目**的初始化示例。在 GitHub 创建一个空仓库，进入本地新项目目录，把示例 URL 换成你自己的仓库地址。先写好 `.gitignore`，排除权重、原始数据集、大文件和本地凭据，再暂存。

```bash
# 在当前目录初始化 Git，主分支命名为 main
git init -b main

# 设置当前仓库的提交者，替换为自己的名字和 GitHub 邮箱
git config user.name "你的名字"
git config user.email "你的 GitHub 邮箱"

# 暂存新项目文件，并核对首次提交清单
git add -A
git diff --cached --name-status

# 创建第一次提交
git commit -m "初始化项目"

# 将 GitHub 仓库登记为远端 origin
git remote add origin https://github.com/你的用户名/你的新仓库.git

# 首次推送 main，并设置远端跟踪关系
git push -u origin main
```

### 1.2 克隆已有仓库和切换分支

任选一条与设备匹配的克隆命令。在已有的 `~/LLMs` 目录里可直接使用各设备章节，无需重新克隆。

```bash
# 在 lab 首次克隆时，直接检出 lab-3090
git clone -b lab-3090 https://github.com/shuaizhang-whu/LLMs.git ~/LLMs

# 在 A40 首次克隆时，直接检出 sirius-A40
git clone -b sirius-A40 https://github.com/shuaizhang-whu/LLMs.git ~/LLMs

# 在 uranus 首次克隆时，直接检出 uranus-3090
git clone -b uranus-3090 https://github.com/shuaizhang-whu/LLMs.git ~/LLMs
```

在已克隆的仓库里，可以用 `git switch lab-3090` 切换到已有的本地分支。若本地还没有该分支、但远端已有，可先 `git fetch origin`，再用 `git switch --track origin/lab-3090` 建立跟踪分支。要从当前提交新建工作分支，可用 `git switch -c feature/demo`，首次上传用 `git push -u origin feature/demo`。`git switch` 会更新工作区文件，切换前用 `git status -sb` 检查未提交的改动。

### 1.3 日常命令速查

| 命令 | 用途 |
| --- | --- |
| `git status -sb` | 查看当前分支、与上游的差距以及待提交文件。 |
| `git branch -vv` | 查看本地分支及其跟踪的远端分支。 |
| `git remote -v` | 查看 `origin` 指向哪个 GitHub 仓库。 |
| `git diff` / `git diff --cached` | 分别查看未暂存改动、已暂存且即将提交的改动。 |
| `git add -A` | 暂存整个仓库的新增、修改和删除。文件改名也包含在内。 |
| `git commit -m "说明"` | 把已暂存改动存为本地提交。 |
| `git fetch origin` | 获取远端提交并刷新 `origin/main` 等引用，工作区文件保持原样。 |
| `git pull --ff-only` | 获取并快进到当前分支的上游。两边历史已分叉时会停止，先检查两边提交。 |
| `git merge --no-edit origin/main` | 将已获取的远端 `main` 合入当前分支，更新工作区。适合需要保留双方提交的情况。 |
| `git push origin lab-3090` | 将本地 `lab-3090` 的提交上传到 GitHub 同名分支。 |
| `git log -5 --oneline` | 查看最近五条提交。 |

`pull` = 获取远端提交并整合进当前分支，`push` = 上传本地已提交的内容。平时只更新当前分支的上游时，可用 `git pull --ff-only`。本仓库做跨设备整合时，使用下文的 `fetch` 加指定分支的 `merge`，可以清楚看到合入的是哪一个分支。

## 2. lab 服务器（lab-3090）

### 2.1 提交并上传 lab 的本地改动

```bash
# 进入本机的 LLMs 仓库，检查本地改动
cd ~/LLMs
git status -sb

# 切到 lab 的设备分支
git switch lab-3090

# 暂存整库改动并核对清单。有实验正在写文件时，用第 5 节的排除命令替换下一行
git add -A
git diff --cached --name-status

# 保存 lab 的本地改动。若没有待提交改动，跳过这一条
git commit -m "同步 lab-3090 的代码和结果"

# 将本地提交上传到 GitHub 的 lab-3090 分支
git push origin lab-3090
```

若设备分支推送报 `non-fast-forward`，在当前设备分支执行 `git fetch origin`，再用 `git merge --no-edit origin/lab-3090` 合入远端已有的提交。解决冲突后重推。正在写入的实验文件若阻止合并，按第 5 节处理。

### 2.2 合并本轮各设备的更新并发布 main

等 A40 和 uranus 完成各自的上传后，在 lab 执行。保持在 `lab-3090`。只合入本轮要纳入的设备分支。

```bash
# 从 GitHub 获取所有设备分支和 main 的最新提交
git fetch origin

# 合入远端 lab 分支已有的提交
git merge --no-edit origin/lab-3090

# 合入 GitHub 当前的 main
git merge --no-edit origin/main

# 依次合入 A40 和 uranus 的提交，出现冲突就停下处理
git merge --no-edit origin/sirius-A40
git merge --no-edit origin/uranus-3090

# 查看提交，确认合并已完成
git log -5 --oneline

# 先上传整合后的 lab 分支，再用同一提交更新 main
git push origin lab-3090
git push origin lab-3090:main
```

两次推送成功后，lab 本地和 GitHub 的 `lab-3090` 都已包含本轮最终结果。若有人抢先更新了 `main`，最后一条会拒绝非快进推送。用 `git fetch origin` 刷新后，再 `git merge --no-edit origin/main`，处理好冲突再重推设备分支和 `main`。若 GitHub 启用了主分支保护并拒绝直接更新，从 `lab-3090` 向 `main` 发起拉取请求（PR）。[Git push 文档](https://git-scm.com/docs/git-push)

## 3. A40 服务器（sirius-A40）

### 3.1 提交并上传本地改动

先完成本节，把设备分支推到 GitHub，再让 lab 执行第 2.2 节。

```bash
# 进入本机的 LLMs 仓库，检查本地改动
cd ~/LLMs
git status -sb

# 切到 A40 服务器 的设备分支
git switch sirius-A40

# 暂存整库改动并核对清单。有实验正在写文件时，用第 5 节的排除命令替换下一行
git add -A
git diff --cached --name-status

# 保存 A40 服务器 的本地改动。若没有待提交改动，跳过这一条
git commit -m "同步 sirius-A40 的代码和结果"

# 将本地提交上传到 GitHub 的 sirius-A40 分支
git push origin sirius-A40
```

若设备分支推送报 `non-fast-forward`，在当前设备分支执行 `git fetch origin`，再用 `git merge --no-edit origin/sirius-A40` 合入远端已有的提交。解决冲突后重推。正在写入的实验文件若阻止合并，按第 5 节处理。

### 3.2 等 lab 更新 main 后，同步本地及设备分支

先保存待提交改动，然后在本机执行。若本地实验文件仍在写入且阻止快进，等文件停止更新后再同步。

```bash
# 回到本机仓库并确认工作区状态
cd ~/LLMs
git status -sb

# 切到本机设备分支
git switch sirius-A40

# 获取 lab 整合后的最终 main
git fetch origin

# 将本地 sirius-A40 快进到 main，同时更新项目文件
git merge --ff-only origin/main

# 将同步后的设备分支上传到 GitHub
git push origin sirius-A40
```

如快进提示分叉，用 `git log --oneline origin/main..HEAD` 查看本地还有哪些提交未进入 `main`。需要纳入的提交先推到 `sirius-A40`，让 lab 再整合一轮。若提示文件会被覆盖，按第 5 节处理。

## 4. uranus 服务器（uranus-3090）

### 4.1 提交并上传本地改动

先完成本节，把设备分支推到 GitHub，再让 lab 执行第 2.2 节。

```bash
# 进入本机的 LLMs 仓库，检查本地改动
cd ~/LLMs
git status -sb

# 切到 uranus 服务器 的设备分支
git switch uranus-3090

# 暂存整库改动并核对清单。有实验正在写文件时，用第 5 节的排除命令替换下一行
git add -A
git diff --cached --name-status

# 保存 uranus 服务器 的本地改动。若没有待提交改动，跳过这一条
git commit -m "同步 uranus-3090 的代码和结果"

# 将本地提交上传到 GitHub 的 uranus-3090 分支
git push origin uranus-3090
```

若设备分支推送报 `non-fast-forward`，在当前设备分支执行 `git fetch origin`，再用 `git merge --no-edit origin/uranus-3090` 合入远端已有的提交。解决冲突后重推。正在写入的实验文件若阻止合并，按第 5 节处理。

### 4.2 等 lab 更新 main 后，同步本地及设备分支

先保存待提交改动，然后在本机执行。若本地实验文件仍在写入且阻止快进，等文件停止更新后再同步。

```bash
# 回到本机仓库并确认工作区状态
cd ~/LLMs
git status -sb

# 切到本机设备分支
git switch uranus-3090

# 获取 lab 整合后的最终 main
git fetch origin

# 将本地 uranus-3090 快进到 main，同时更新项目文件
git merge --ff-only origin/main

# 将同步后的设备分支上传到 GitHub
git push origin uranus-3090
```

如快进提示分叉，用 `git log --oneline origin/main..HEAD` 查看本地还有哪些提交未进入 `main`。需要纳入的提交先推到 `uranus-3090`，让 lab 再整合一轮。若提示文件会被覆盖，按第 5 节处理。

## 5. 实验还在写日志或结果

**排除正在写入的文件，只提交其他改动**。下面用 lab 本轮的四个文件作为可复制示例。A40 或后续实验应将路径换成 `git status -sb` 显示的实际文件。路径里的 `:(exclude)` 是本次暂存的排除规则。

```bash
# 暂存整库改动，跳过四个正在更新的实验文件
git add -A -- . \
  ':(exclude)Projects/TurnAhead/results/e6_telecom_solo_qwen32_main_invariant_v1.launch.log' \
  ':(exclude)Projects/TurnAhead/results/e6_telecom_solo_qwen32_main_invariant_v1/attempts/telecom_658_r0_raw_8010d7117f8c44ce8ab0d90858c44688.json' \
  ':(exclude)Projects/TurnAhead/results/e6_telecom_solo_qwen32_main_invariant_v1/in_progress.json' \
  ':(exclude)Projects/TurnAhead/results/server_eval_invariant_20261127_094951_OxAvi7.log'

# 确认正在写的文件没有进入本轮提交
git diff --cached --name-status
```

如果之前已经把其中某个文件暂存了，这次排除不会取消旧暂存。用 `git restore --staged -- '实际文件路径'` 取消该文件的暂存，保留工作区里的内容，再核对并提交。若仅需长期隐藏本机未跟踪的临时文件，可把路径写入 `.git/info/exclude`。已跟踪的文件不会因为加入忽略规则而停止被 Git 跟踪。[Git ignore 文档](https://git-scm.com/docs/gitignore)

`git push` 只上传提交，实验继续写未提交的文件一般不会阻止推送。若 `git merge` 或 `git switch` 提示 `would be overwritten`，是因为操作要改到本机文件。可以先把已提交的改动推到设备分支，由另一台工作区合适的设备整合。正在跑实验的设备等文件停止更新后再同步本地。不要用强制切换、`reset --hard` 或把仍在写入的文件整批 stash 来绕开检查。

## 6. AA-SVD 提示 adding embedded git repository

今天的 `warning: adding embedded git repository: Projects/AA-SVD` 是 **嵌套 Git 仓库警告**。外层 Git 可能只暂存一个指向内层提交的条目（gitlink，模式 `160000`）。其他设备拉取外层仓库时，拿不到该条目对应的源码。先在报警的设备检查。[Git add 文档](https://git-scm.com/docs/git-add)

```bash
# 查看 AA-SVD 在索引中是一个 gitlink，还是逐个跟踪源码文件
git ls-files --stage -- Projects/AA-SVD
```

- 若看到一行 `160000 ... Projects/AA-SVD`，且只是这次误暂存、`HEAD` 中尚未跟踪该目录，运行 `git restore --staged -- Projects/AA-SVD` 撤销误暂存。源码和内层仓库仍在本地。
- 若已经提交过 `160000`，并确认要移除该引用，运行 `git rm --cached -- Projects/AA-SVD`。若接下来要纳入源码，按下方操作后再统一提交。
- 若看到许多 `100644` 或 `100755` 源码文件，说明外层按普通文件跟踪。不要把这些文件从索引里批量移除。本次在 lab 的索引检查到 39 个 `100644` 文件。A40 的状态要在 A40 上查。

如果要让 **AA-SVD 源码随 LLMs 一起同步**，在对应设备先确认 `Projects/AA-SVD/.git` 是独立克隆留下的 **目录**，且前面已经处理误暂存的 gitlink。将内层 Git 元数据备份到仓库外，然后按普通目录暂存。若目标备份名已存在，先换一个未使用的名字。若 `.git` 是文件，先检查它指向的工作树或子模块配置。

```bash
# 移走内层 Git 元数据并保留备份，源码仍在原目录
mv -- Projects/AA-SVD/.git ~/AA-SVD.git.backup

# 按普通项目目录暂存
git add -A -- Projects/AA-SVD

# 确认看到逐个源码文件，再走正常提交和推送步骤
git ls-files --stage -- Projects/AA-SVD
```

如果本轮 AA-SVD 只留在本机，撤销误暂存后，把原本未跟踪的 `/Projects/AA-SVD/` 加到 `.git/info/exclude`，再继续其他文件的提交。

## 7. 其他常见报错速查

| 报错或现象 | 处理 |
| --- | --- |
| `CONFLICT` / `unmerged files` | 先用 `git diff --name-only --diff-filter=U` 查看冲突。修改后用 `git add -- '实际路径'` 标记解决，确认清单为空，再用 `git merge --continue` 完成当前合并。确认要保留删除时，用 `git rm -- '实际路径'`。 |
| `TurnAhead/research_runs/` 有大量冲突 | 先区分实际运行的代码和实验源码快照，确认冲突是否由目录改名引起。普通 `A` 是已暂存的新增文件。先对照两边差异，再决定是否可以批量处理。 |
| `Author identity unknown` | 用 `git config user.name "你的名字"` 和 `git config user.email "你的 GitHub 邮箱"` 配置当前仓库，然后重做提交。提交失败后看到 `Everything up-to-date`，说明那次尝试没有新提交可推。 |
| `Connection timed out during banner exchange` | 先用 `git remote -v` 检查远端地址，用 `git config --get core.sshCommand` 检查仓库的 SSH 代理设置。网络恢复后可以重试原推送。 |
| 已跟踪的大文件仍出现在暂存中 | `.gitignore` 只影响未跟踪文件。若确认要让某文件退出版本管理，用 `git rm --cached -- '实际路径'` 并加入忽略规则。当前设备上的副本会保留，其他设备更新时原有跟踪副本可能被移除，仍需使用的先备份。此操作不清除历史提交中的大文件。 |

lab 的代理持续握手超时时，此前验证过 SSH 443 直连。下面以推送 lab 设备分支为例，临时绕过仓库配置的代理，仍使用已有 GitHub 主机密钥作校验：

```bash
# 本次改用 SSH 443 推送 lab-3090，原远端和代理配置保留
GIT_SSH_COMMAND='ssh -o ProxyCommand=none -o HostKeyAlias=github.com -o ConnectTimeout=10' \
  git push ssh://git@ssh.github.com:443/shuaizhang-whu/LLMs.git lab-3090
```

## 8. 确认同步成功

```bash
# 直接查看 GitHub 上 main 和三个设备分支的提交 ID
git ls-remote --heads origin main lab-3090 sirius-A40 uranus-3090

# 查看本机当前分支与最后一条提交
git branch --show-current
git log -1 --oneline
```

本轮已同步的分支应指向相同提交，前提是期间没有新增提交。仍在实验、尚未同步回本地的设备临时落后是正常的。
