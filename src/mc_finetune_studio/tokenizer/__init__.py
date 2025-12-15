"""
方块字符串 <-> token 的转换。

基础思想与上游一致：
- 训练/推理使用“universal”方块字符串作为词表 key
- 输入可以是某个 Minecraft 版本的方块状态字符串（例如 `minecraft:oak_stairs[facing=north]`）
  通过 PyMCTranslate 转换到 universal，再映射到 token
"""

