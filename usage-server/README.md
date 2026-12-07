# 使用统计接收端

Worker 只接受 `POST /usage`，请求体为 JSON，且只含以下三个字段：

| 字段 | 值 |
| --- | --- |
| `device_id` | 64 位小写十六进制。由客户端从 Windows 设备标识派生，仅用于本应用。 |
| `session_id` | 32 位小写十六进制。同一次打开和退出使用同一个随机值。 |
| `duration_seconds` | 打开时为 `null`；正常退出时为非负整数秒。 |

写入成功返回 `204`。同一设备和会话只占一行；第一次收到退出时长后，重试或晚到的打开请求都不会改变它。`null` 表示只收到打开上报，`0` 表示已收到正常退出上报、会话不足一秒。Worker 不读取 IP，也不记录请求日志；D1 不存原始 Windows 标识、时间戳或其他字段。

## 部署

部署者安装 Node.js 后，在 `usage-server` 目录运行：

```powershell
npx wrangler login
npx wrangler d1 create starrail-gold-farm-usage
Copy-Item wrangler.example.toml wrangler.toml
```

在本地 `wrangler.toml` 中填入上一步显示的 D1 数据库 ID，再建表并部署：

```powershell
npx wrangler d1 execute starrail-gold-farm-usage --remote --file schema.sql
npx wrangler deploy
```

把部署输出的 HTTPS 地址加上 `/usage`，例如 `https://starrail-gold-farm-usage.<子域名>.workers.dev/usage`。在 GitHub 仓库的 **Settings → Secrets and variables → Actions → Variables** 下，把该地址设为仓库变量 `USAGE_ENDPOINT`，之后发布 Release 时会自动写入安装包。本地打包时可直接填写 `pyproject.toml` 中的 `usage_endpoint`。上报地址会随安装包分发，请勿在其中放密钥。请按 Cloudflare 套餐支持情况对 `POST /usage` 设置边缘限流；不要启用该 Worker 的请求日志或日志导出。Cloudflare 边缘仍会处理连接所需的信息。

## 查看统计与清理数据

在 Cloudflare 控制台的 D1 查询界面执行以下 SQL。Worker 不提供公开查询接口。

```sql
SELECT COUNT(DISTINCT device_id) AS opened_devices,
       COUNT(*) AS sessions,
       COUNT(duration_seconds) AS completed_sessions,
       TOTAL(duration_seconds) AS total_duration_seconds,
       AVG(duration_seconds) AS average_duration_seconds,
       MIN(duration_seconds) AS min_duration_seconds,
       MAX(duration_seconds) AS max_duration_seconds
FROM usage_sessions;
```

设备数是已收到上报的不同设备标识数；时长只统计已收到正常退出上报的会话。写入接口是公开的，这些数字适用于估计。数据库没有日期，无法按行龄清理或回查历史趋势。建议先定明细保留期，再按批次归档必要的汇总值并清理明细。若仍需要累计设备数，清理前只保留独立设备编号用于去重；不要把各期设备数直接相加。Cloudflare D1 的恢复窗口仍按套餐设置生效。
