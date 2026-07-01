# 样本文档收集计划

> 领域：网络运维
> 目标：50+ 篇技术文档，用于验证 RAG Pipeline
> 原则：优先公开、权威、可追溯的数据源，不用硬编码或合成数据

---

## 1. 数据源清单

### 1.1 Cisco 网络故障排查

| 文档 | 来源 | URL |
|------|------|-----|
| Cisco IOS 故障排查指南 | Cisco Documentation | https://www.cisco.com/c/en/us/support/ios-nx-os-software/ios-15-4m-t/products-installation-guides-list.html |
| Cisco ASA 防火墙排错 | Cisco Documentation | https://www.cisco.com/c/en/us/support/security/asa-5500-series-next-generation-firewalls/products-troubleshooting-guides-list.html |
| BGP 故障排查 | Cisco Documentation | — |
| OSPF 邻居建立失败的排查 | Cisco Documentation | — |

### 1.2 Juniper TechLibrary

| 文档 | 来源 | URL |
|------|------|-----|
| Junos 故障排查手册 | Juniper TechLibrary | https://www.juniper.net/documentation/ |
| MX Series 路由器排错 | Juniper TechLibrary | — |

### 1.3 Linux 网络诊断

| 文档 | 来源 | URL |
|------|------|-----|
| man tcpdump | Linux man-pages | 本地 `man tcpdump` 或 https://www.tcpdump.org/manpages/ |
| man ss | Linux man-pages | — |
| man nmap | Nmap Documentation | https://nmap.org/book/man.html |
| Wireshark 用户指南 | Wireshark Wiki | https://www.wireshark.org/docs/wsug_html_chunked/ |
| Linux 网络配置指南 | kernel.org | https://www.kernel.org/doc/Documentation/networking/ |

### 1.4 RFC 关键篇

| 文档 | 来源 | URL |
|------|------|-----|
| RFC 792 — ICMP | IETF | https://www.rfc-editor.org/rfc/rfc792 |
| RFC 768 — UDP | IETF | https://www.rfc-editor.org/rfc/rfc768 |
| RFC 793 — TCP | IETF | https://www.rfc-editor.org/rfc/rfc793 |
| RFC 4271 — BGP-4 | IETF | https://www.rfc-editor.org/rfc/rfc4271 |
| RFC 2328 — OSPF v2 | IETF | https://www.rfc-editor.org/rfc/rfc2328 |

### 1.5 开源工具文档

| 文档 | 来源 | URL |
|------|------|-----|
| Prometheus 网络监控 | Prometheus Docs | https://prometheus.io/docs/ |
| Grafana 网络仪表盘 | Grafana Docs | https://grafana.com/docs/ |
| Ansible 网络自动化 | Ansible Docs | https://docs.ansible.com/ |

---

## 2. 收集规则

1. **格式要求**：Markdown 或纯文本。PDF 要先转 Markdown。
2. **版权合规**：仅收集公开可自由使用的技术文档。RFC 和开源项目文档天然合规。
3. **大小限制**：单篇不超过 50KB，超过的按章节拆分。
4. **元数据**：每篇文档头部包含 YAML front matter：

```yaml
---
title: "Cisco IOS 故障排查指南"
source: "Cisco Documentation"
source_url: "https://www.cisco.com/..."
category: "troubleshooting"
tags: ["cisco", "ios", "bgp", "ospf"]
date_collected: "2025-01-15"
---
```

5. **去重**：导入时按 `source_path`（规范化路径）唯一标识文档，`content_hash` (SHA-256) 检测内容变更。

---

## 3. 目标分布

| 子领域 | 篇数 | 说明 |
|--------|------|------|
| 路由协议排错（BGP/OSPF/EIGRP） | 10-12 | Cisco + Juniper + RFC |
| 网络安全（防火墙/VPN/ACL） | 8-10 | Cisco ASA + 通用 |
| Linux 网络诊断 | 10-12 | tcpdump/ss/nmap/Wireshark |
| 网络监控与可观测 | 8-10 | Prometheus + Grafana |
| 网络自动化 | 5-8 | Ansible + 通用 |
| 基础协议（TCP/UDP/ICMP/DNS） | 8-10 | RFC + Linux |
| **合计** | **50-62** | — |
