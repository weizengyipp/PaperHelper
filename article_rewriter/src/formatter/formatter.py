import logging
import os
from datetime import datetime
from typing import Dict

logger = logging.getLogger(__name__)


class MarkdownFormatter:
    def __init__(self, config):
        self.config = config
        self.output_dir = config.get("output", {}).get("output_dir", "data/output")
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info(f"MarkdownFormatter initialized - output_dir: {self.output_dir}")

    def format(self, content: str, skeleton: Dict = None, metadata: Dict = None) -> str:
        logger.info("=" * 50)
        logger.info("Starting Markdown formatting")
        logger.info(f"Input content length: {len(content)}")
        logger.info(f"Skeleton available: {skeleton is not None}")
        logger.info(f"Metadata available: {metadata is not None}")
        logger.info("=" * 50)
        
        lines = content.strip().split("\n")
        logger.info(f"Total lines in content: {len(lines)}")
        
        formatted_lines = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            if not line:
                formatted_lines.append("")
                continue
            
            if i == 0 and skeleton and skeleton.get("title"):
                logger.info(f"Adding title: {skeleton['title'][:50]}...")
                formatted_lines.append(f"# {skeleton['title']}")
                formatted_lines.append("")
                continue
            
            if len(line) < 30 and i > 0 and lines[i-1].strip() == "" and line.isupper():
                formatted_lines.append(f"## {line}")
                logger.info(f"Added section heading: {line}")
            else:
                formatted_lines.append(line)
        
        formatted_content = "\n".join(formatted_lines)
        logger.info(f"Formatted content length: {len(formatted_content)}")
        
        if metadata:
            logger.info(f"Adding metadata section with {len(metadata)} items")
            metadata_section = "\n".join([f"- {k}: {v}" for k, v in metadata.items()])
            formatted_content = f"---\n{metadata_section}\n---\n\n{formatted_content}"
        
        logger.info("Markdown formatting completed")
        return formatted_content

    def save(self, content: str, filename: str = None) -> str:
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rewritten_{timestamp}.md"
        
        filepath = os.path.join(self.output_dir, filename)
        logger.info(f"Saving formatted content to: {filepath}")
        logger.info(f"Content length to save: {len(content)}")
        
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            
            logger.info(f"Formatted content saved successfully to: {filepath}")
            
            file_size = os.path.getsize(filepath)
            logger.info(f"File size: {file_size} bytes")
            
            return filepath
        except Exception as e:
            logger.error(f"Failed to save file: {str(e)}")
            logger.error(f"Exception type: {type(e).__name__}")
            return ""