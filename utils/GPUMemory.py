import torch

import time
import threading

class GPUMemoryMonitor:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.monitoring = False
        self.thread = None
        self.max_allocated=0
        self.sum_allocated=0

    def start(self):
        """开始监控GPU内存使用情况"""
        self.monitoring = True
        self.thread = threading.Thread(target=self._monitor_loop)
        self.thread.daemon = True
        self.thread.start()

    def stop(self):
        """停止监控"""
        self.monitoring = False
        print(f"使用最大内存使用为：{self.max_allocated:.2f} GB,总内存为：{self.sum_allocated:.2f} GB")
        if self.thread:
            self.thread.join(timeout=1.0)

    def _monitor_loop(self):
        """监控循环"""
        while self.monitoring:
            self.print_memory_usage()
            time.sleep(self.interval)

    def print_memory_usage(self):
        """打印GPU内存使用情况"""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**3  # GB
                cached = torch.cuda.memory_reserved(i) / 1024**3  # GB
                if allocated>self.max_allocated:
                    self.max_allocated=allocated
                    self.sum_allocated=allocated+cached
                    print(f"GPU {i}: 已分配 {allocated:.2f} GB, 缓存 {cached:.2f} GB")
                    print("-" * 50,"\n")
        else:
            print("CUDA不可用")
