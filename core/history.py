# -*- coding: utf-8 -*-
"""标注撤销历史（Ctrl+Z）。

只保存「动作发生前」的状态快照，由各标注模块决定快照内容
（检测框 / 多边形 / 旋转框列表），最多保留 ``limit`` 步，
避免在几千张图的标注过程中无限占用内存。
"""


class UndoHistory:
    """定长后进先出快照栈。"""

    def __init__(self, limit=60):
        self._limit = max(1, int(limit))
        self._items = []

    def clear(self):
        self._items.clear()

    def push(self, snapshot):
        """记录一次动作前的快照（超出上限时丢弃最旧的一步）。"""
        self._items.append(snapshot)
        if len(self._items) > self._limit:
            del self._items[0]

    def pop(self):
        """取出并移除最近一次快照；没有历史时返回 None。"""
        if not self._items:
            return None
        return self._items.pop()

    def can_undo(self):
        return bool(self._items)

    def __len__(self):
        return len(self._items)
