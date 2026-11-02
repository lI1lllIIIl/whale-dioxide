# 来源与验证范围

核对日期：2026-10-31。当前依赖分发物及传递依赖由 package-lock.json 锁定；sources.json 的 Git commit 用于标记核对参考源，不代表 npm 分发物与该 Git 树完全相同。

- [Mineflayer 官方 API](https://github.com/PrismarineJS/mineflayer/blob/5a252e6d258882b042e60e21c37d552cdf3b3380/docs/api.md) 和 [类型声明](https://github.com/PrismarineJS/mineflayer/blob/5a252e6d258882b042e60e21c37d552cdf3b3380/index.d.ts)：状态、区块、背包、dig、craft、place、equip、窗口与事件接口。
- [Pathfinder 官方实现](https://github.com/PrismarineJS/mineflayer-pathfinder/tree/b07a419a4181d242bc4b9f8648a4f624e587c18f)：goto、setGoal、Movements、寻路搜索预算和移动选项。当前配置禁止寻路挖掘、搭塔及放置脚手架。
- [官方 OpenAI 工具调用说明](https://developers.openai.com/api/docs/guides/function-calling) 与 [Chat Completions 请求定义](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)：用于模型传输适配器的 function tools、参数字符串与对应结果消息。它不代表所有兼容服务具有相同行为，也未指定 OpenAI 模型。
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)：运行时资源与文件持久化边界。

未完成：真实服务器连接、真实寻路/技能/取消、模型端点兼容性、跨维度、长期生存和完整通关。本次静态与核心测试结果应与后续游戏验收分开记录。

旧 STEVE-1、JARVIS-VLA、MineRL/MineStudio 来源记录见 legacy/visual-v1/docs/sources.md，不再作为当前架构依赖。
