# 让工作站通过 SSH 操作小车旁边的电脑

目的：Claude 在工作站上通过 SSH 登录小车旁边的电脑（下称“小车电脑”），在那里运行脚本；
小车电脑再通过网线连小车。链路是：

```text
工作站 --SSH（Wi-Fi/局域网）--> 小车电脑 --网线 192.168.2.x--> 小车 Jetson
```

用密钥登录，因为 Claude 不能替人输入密码。公钥就在本仓库的
[`docs/ssh/rosmaster_pc_ed25519.pub`](ssh/rosmaster_pc_ed25519.pub)，私钥只留在工作站上。

> 机械臂要动的步骤，必须有人在小车旁边看着并确认之后才执行。远程只做不动机械臂的
> 部分：采集、预检、跑测试、看日志。

## 0. 准备

- 小车电脑拉取本仓库的 `demo/hand-delivery` 分支，下面的命令要用里面的公钥文件。
- 小车电脑同时连两条网：网线接小车（`car-mode.cmd`，192.168.2.10），Wi-Fi 或另一块
  网卡接到工作站也能访问的网络。`car-mode.cmd` 不给有线网卡设网关，默认路由仍走
  Wi-Fi，两条网可以同时用。
- 下面的命令都在小车电脑上，用**管理员身份**打开 Windows PowerShell 运行。

## 1. 安装并启动 OpenSSH 服务

```powershell
Get-WindowsCapability -Online -Name OpenSSH.Server*
```

如果显示 `State : NotPresent`，安装它（需要联网，可能要几分钟）：

```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
```

启动服务，并设成开机自动启动：

```powershell
Start-Service sshd
```

```powershell
Set-Service -Name sshd -StartupType Automatic
```

第一次启动后才会生成 `C:\ProgramData\ssh\` 和其中的配置文件，所以下一步要在启动之后做。

## 2. 放行防火墙

安装时一般会自动建好规则，先检查：

```powershell
Get-NetFirewallRule -Name *OpenSSH-Server* | Select-Object Name, Enabled, Profile
```

有一条 `Enabled` 为 `True` 就行。如果什么都没有，手动建一条：

```powershell
New-NetFirewallRule -Name sshd -DisplayName 'OpenSSH Server (sshd)' -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22
```

如果规则的 `Profile` 只有 `Private`，而 Wi-Fi 被 Windows 标成了“公用网络”，连接会被
挡住。用 `Get-NetConnectionProfile` 查看网络类型，按你的情况决定是把 Wi-Fi 设为专用
网络，还是让规则也覆盖公用网络。

## 3. 加入工作站的公钥

先确认登录小车电脑用的账户是不是管理员（“设置 → 账户 → 你的信息”下面会写“管理员”）。
两种情况放的位置不同。

先设好仓库路径（改成小车电脑上的实际路径），并读出公钥：

```powershell
$repo = 'C:\Projects\rosmaster_m3_control'
$key = (Get-Content "$repo\docs\ssh\rosmaster_pc_ed25519.pub" -Raw).Trim()
```

**管理员账户**：Windows 的 OpenSSH 只认这个文件，并且要求只有 Administrators 和
SYSTEM 能访问它（下面用 SID 写，中文系统也适用）：

```powershell
$file = 'C:\ProgramData\ssh\administrators_authorized_keys'
if (-not (Test-Path $file) -or -not (Select-String -Path $file -SimpleMatch $key -Quiet)) { Add-Content -Path $file -Value $key -Encoding ascii }
icacls.exe $file /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F'
```

**普通账户**：

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
Add-Content -Path "$env:USERPROFILE\.ssh\authorized_keys" -Value $key -Encoding ascii
```

## 4. 把默认 shell 改成 PowerShell（建议）

Windows 的 OpenSSH 默认进 cmd。仓库里的命令都按 PowerShell 写，改一下更顺：

```powershell
New-ItemProperty -Path 'HKLM:\SOFTWARE\OpenSSH' -Name DefaultShell -Value 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -PropertyType String -Force
```

然后重启服务：

```powershell
Restart-Service sshd
```

## 5. 告诉 Claude 这几项

```powershell
whoami
Get-NetIPConfiguration | Select-Object InterfaceAlias, IPv4Address
```

需要的是：

- `whoami` 输出里反斜杠后面的用户名；
- Wi-Fi（或接工作站那条网）的 IPv4 地址，不是 192.168.2.10；
- 账户是否管理员。

Claude 会在工作站的 `~/.ssh/config` 里加一条 `rosmaster-pc`，然后只运行
`hostname`、`ping 192.168.2.4` 这类无害命令来验证。

## 可选

- **防止睡眠**：小车电脑睡眠后 SSH 会断。工作期间可以在“设置 → 系统 → 电源”里把插电
  时的睡眠设为“从不”。
- **关闭密码登录**：确认密钥登录可用后，在 `C:\ProgramData\ssh\sshd_config` 里设
  `PasswordAuthentication no`，再 `Restart-Service sshd`。只剩密钥能登录。
- **第二跳到 Jetson**：要让 Claude 也能启动小车上的 rosbridge 和相机，可以把同一个
  公钥加到 Jetson 的 `jetson` 账户。这会改动小车上的账户配置（不是原厂代码），是否
  要做由你决定。在小车电脑上运行，按提示由你输入 Jetson 的密码：

  ```powershell
  Get-Content "$repo\docs\ssh\rosmaster_pc_ed25519.pub" | ssh jetson@192.168.2.4 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
  ```

  之后工作站可以用 `ssh -J rosmaster-pc jetson@192.168.2.4` 经小车电脑直接登录 Jetson。
- **不在同一个网络**：工作站和小车电脑不在同一个局域网，或者网络挡了 22 端口时，可以
  两边都装 Tailscale 之类的组网工具，用它分配的地址连接。

## 撤销

在小车电脑上删掉 `administrators_authorized_keys`（或 `authorized_keys`）里以
`rosmaster-control workstation` 结尾的那一行，工作站就再也登录不了。工作站上的私钥是
`C:\Users\<用户>\.ssh\rosmaster_pc_ed25519`，不需要时可以一起删掉。
