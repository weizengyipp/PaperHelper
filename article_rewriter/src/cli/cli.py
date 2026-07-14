import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)


class CommandLineInterface:
    def __init__(self, config):
        self.config = config
    
    def print_banner(self):
        banner = """
╔════════════════════════════════════════════════════════════════╗
║                  Article Rewriter MVP                         ║
║              文章改写工具 - 多轮对抗改写 + 本地相似度校验       ║
║              工作流程：本地文件 → 结构分析 → 多轮改写 → 校验输出  ║
╚════════════════════════════════════════════════════════════════╝
"""
        print(banner)
    
    def get_local_file_path(self) -> Optional[str]:
        print("\n请输入本地文章文件路径（支持 .txt 文件）：")
        print("提示：可以直接拖放文件到终端，或输入完整路径")
        file_path = input("> ").strip()
        
        if not file_path:
            print("❌ 错误：文件路径不能为空")
            return None
        
        file_path = file_path.strip('"').strip("'")
        
        if not os.path.isabs(file_path):
            file_path = os.path.abspath(file_path)
        
        if not os.path.exists(file_path):
            print(f"❌ 错误：文件不存在：{file_path}")
            return None
        
        if not os.path.isfile(file_path):
            print(f"❌ 错误：不是有效文件：{file_path}")
            return None
        
        if not file_path.endswith('.txt'):
            print(f"⚠️ 警告：文件格式非 .txt，请确保文件编码为 UTF-8")
        
        return file_path
    
    def show_progress(self, step: str, details: str = ""):
        print(f"\n[{step}] {details}")
    
    def show_result(self, similarity: float, filepath: str, rounds: int, elapsed_time: float):
        print("\n" + "="*60)
        print("改写完成！")
        print("="*60)
        print(f"最终相似度：{similarity:.2%}")
        print(f"达标状态：{'✓ 达标（≤30%）' if similarity <= 0.3 else '✗ 未达标（>30%）'}")
        print(f"迭代轮次：{rounds} 轮")
        print(f"处理耗时：{elapsed_time:.1f} 秒")
        print(f"输出文件：{filepath}")
        print("="*60)
    
    def show_error(self, message: str):
        print(f"\n❌ 错误：{message}")
    
    def ask_continue(self) -> bool:
        print("\n是否继续处理下一篇文章？(y/n)")
        choice = input("> ").strip().lower()
        return choice == "y" or choice == "yes"