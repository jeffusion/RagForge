# OSPF Neighbor Troubleshooting

Use `show ip ospf neighbor` to verify adjacency state before changing timers.

```text
router ospf 10
 network 10.0.0.0 0.0.0.255 area 0
```

Check MTU, area ID, authentication, and hello/dead intervals when neighbors stay in EXSTART.
