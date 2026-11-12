# Copyright (C) 2026 pdnguyen of HCMC University of Technology VNU-HCM
#
# BkitTEvSim release
# Source Code License Grant: The authors hereby grant to Licensee
# personal permission to use and modify the Licensed Source Code
# for the sole purpose of studying while attending the course CO3007.
#
# PriorityQueue - A generic stable auxiliary priority queue.
#
"""
PriorityQueue - A generic stable auxiliary priority queue.

Provides a stable priority-based interface using ordered insertion.
Supports both Event objects (using timestamp for priority) and generic items
with explicit priority values.
"""
from __future__ import annotations
from typing import Generic, TypeVar, Optional, List, Tuple
import bisect
import math
from ..core.event import Event

T = TypeVar('T')


class PriorityQueue(Generic[T]):
    """
    Stable auxiliary priority queue using ordered insertion.
    
    Items are kept in ascending priority and insertion order.
    """
    
    def __init__(self, bucket_width: float = 1.0):
        self._sequence = 0
        self._items: List[Tuple[float, int, int, T]] = []
    
    def push(self, item: T, priority: float = None, sequence: int = None) -> None:
        """Push an item with optional priority."""
        if isinstance(item, Event):
            if math.isnan(item.timestamp):
                raise ValueError("Event timestamp cannot be NaN")
            priority = item.timestamp
        elif priority is None:
            priority = self._sequence

        if math.isnan(priority):
            raise ValueError("Queue priority cannot be NaN")

        insertion_sequence = self._sequence
        tie_breaker = insertion_sequence if sequence is None else sequence
        bisect.insort(
            self._items,
            (priority, tie_breaker, insertion_sequence, item),
        )
        self._sequence += 1
    
    def pop(self) -> Optional[T]:
        """Pop the highest priority item."""
        if self._items:
            return self._items.pop(0)[3]
        return None
    
    def peek(self) -> Optional[T]:
        """Peek at the highest priority item without removing."""
        if self._items:
            return self._items[0][3]
        return None
    
    def peek_priority(self) -> Optional[float]:
        """Peek at the priority of the highest priority item."""
        if self._items:
            return self._items[0][0]
        return None

    def peek_sequence(self) -> Optional[Tuple[int, int]]:
        """Peek at the stable event ordering key."""
        if self._items and isinstance(self._items[0][3], Event):
            return self._items[0][1:3]
        return None
    
    def is_empty(self) -> bool:
        return not self._items
    
    def size(self) -> int:
        return len(self._items)
    
    def clear(self) -> None:
        self._items.clear()